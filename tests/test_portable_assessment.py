"""Shared scoring preserves frozen judgments across installed/local boundaries."""

import asyncio
import json
from pathlib import Path

import pytest
from aiohttp import web
from assessment_cases import CapturedJudge, cases, spec_for
from provider_cases import model, payload, policy, response, server

from seldon_compiler.assessment import JudgeResponse, JudgmentError, LocalJudge, Scorer
from seldon_compiler.evaluation import assess
from seldon_compiler.judge_controls import run_controls
from seldon_compiler.local_provider import LocalProvider, ProviderCallError
from seldon_compiler.local_state import (
    LocalRunStore,
    LocalStateError,
    ResourceReserve,
    RunLimits,
)
from seldon_compiler.local_transport import LocalTransport


class Judge:
    def __init__(self, captured):
        self.captured = captured
        self.roles = []

    async def invoke(self, model_id, payload, *, role, operation_id, protect_qualification):
        self.roles.append(role)
        output = await self.captured.call(
            model_id,
            payload,
            operation=operation_id,
            protect_qualification=protect_qualification,
        )
        return JudgeResponse(output, cost_usd=0.001, elapsed_ms=12)


def scorer(options=None, **kwargs):
    options = options or {}
    spec = spec_for(options)
    return Scorer(
        spec,
        judge_model=spec.calls[0].model,
        judge_pin="frozen-pin",
        judge=Judge(CapturedJudge(options)),
        **kwargs,
    )


def test_deterministic_evaluation_does_not_require_an_unused_judge():
    async def scenario():
        spec = spec_for({"legacy": True}).model_copy(update={"evaluator": "exact", "rubric": None})
        target = Scorer(spec, judge=None, judge_model=None, judge_pin=None)
        assert (await target.evaluate(spec.inputs, {"count": 3}, {"count": 3}))["passed"]
        assert target.costs == [] and target.latencies == []

    asyncio.run(scenario())


def test_semantic_evaluation_requires_an_explicit_judge_when_dispatched():
    async def scenario():
        target = Scorer(spec_for({}), judge=None, judge_model=None, judge_pin=None)
        with pytest.raises(ValueError, match="judge_not_configured"):
            await target.score_result(target.spec.inputs, {"count": 3})
        assert target.costs == [] and target.latencies == []

    asyncio.run(scenario())


@pytest.mark.parametrize("name,semantics,options", list(cases()))
def test_frozen_judgment_payloads_and_results(name, semantics, options):
    expected = json.loads(Path(__file__).with_name("assessment_goldens.json").read_text())[name]

    async def scenario():
        target = scorer(options, semantics=semantics, workload_fidelity=True)
        try:
            if options.get("withheld"):
                value = await assess(
                    target,
                    target.spec.inputs,
                    {"count": 3},
                    semantic_only=True,
                    withhold_expected=True,
                    replicate="control:0:known_good",
                )
            else:
                value = await target.score_result(target.spec.inputs, {"count": 3})
            assert {"result": value} == {"result": expected["result"]}
        except JudgmentError as exc:
            assert str(exc) == expected["error"]
        calls = target.judge.captured.calls
        assert len(calls) == len(expected["calls"])
        for actual, frozen in zip(calls, expected["calls"], strict=True):
            # Hosted model-specific reasoning options remain a private adapter concern.
            frozen["payload"].pop("reasoning_effort", None)
            assert actual["payload"] == frozen["payload"]
            assert actual["model"] == frozen["model"]
            assert actual["operation"].startswith(
                "judge:v1:" if options.get("legacy") else "judge:v2:"
            )
        assert target.judge.roles == ["judge"] * len(calls)
        assert target.costs == expected["costs"]
        assert target.latencies == expected["latencies"]

    asyncio.run(scenario())


def test_explicit_judge_identity_cache_and_parallel_calibration():
    async def scenario():
        target = scorer(calibration_concurrency=8)
        first = await target.score_result(target.spec.inputs, {"count": 3})
        assert await target.score_result(target.spec.inputs, {"count": 3}) == first
        assert len(target.judge.captured.calls) == 1
        pairs = [({"text": "a" * n}, {"count": n}) for n in range(20)]
        evidence = await target.calibrate(pairs, reference_quality=0, quality_floor=0.95)
        assert evidence["examples"] == 20 and evidence["pass_fail_consistency"] == 1
        calls = target.judge.captured.calls
        assert len(calls) == 41 and len({c["operation"] for c in calls}) == 41
        other = Scorer(
            target.spec,
            judge=target.judge,
            judge_model="other-judge",
            judge_pin="frozen-pin",
        )
        await other.score_result(target.spec.inputs, {"count": 3})
        assert calls[0]["operation"] != calls[-1]["operation"]

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "error",
    [
        LocalStateError("cost_limit"),
        ProviderCallError("provider_http_failed", dispatched=True),
        asyncio.CancelledError(),
    ],
)
def test_controls_propagate_budget_and_cancellation(error, monkeypatch):
    async def failing(*args, **kwargs):
        raise error

    monkeypatch.setattr("seldon_compiler.evaluation.assess", failing)

    async def scenario():
        with pytest.raises(type(error)):
            await run_controls(scorer(), [({"text": "aaa"}, {"count": 3})])

    asyncio.run(scenario())


def test_local_search_cannot_claim_the_confirmation_pool():
    async def scenario():
        target = Scorer(
            spec_for({}),
            judge=LocalJudge(None, pool="confirmation"),
            judge_model="custom",
            judge_pin="pin",
        )
        target.protect_qualification = True
        with pytest.raises(LocalStateError, match="protected_pool_misuse"):
            await target.score_result(target.spec.inputs, {"count": 3})

    asyncio.run(scenario())


def test_local_judge_spends_only_explicit_confirmation_authority(tmp_path):
    calls = []

    async def handler(request):
        calls.append(await request.json())
        return web.json_response(response())

    async def scenario():
        async with server(handler) as endpoint:
            provider = LocalProvider([model(endpoint)], policy(endpoint, allow_loopback_http=True))
            limits = RunLimits(max_calls=1, max_output_tokens=64, max_seconds=30, max_concurrency=1)
            async with LocalRunStore(tmp_path / "run", identity="a" * 64, limits=limits) as state:
                await state.protect("confirmation", ResourceReserve(calls=1, output_tokens=64))
                transport = LocalTransport(provider, state)
                with pytest.raises(LocalStateError, match="call_limit"):
                    await LocalJudge(transport).invoke(
                        "custom",
                        payload(),
                        role="judge",
                        operation_id="search",
                        protect_qualification=True,
                    )
                assert not calls
                result = await LocalJudge(transport, pool="confirmation").invoke(
                    "custom",
                    payload(),
                    role="judge",
                    operation_id="confirm",
                    protect_qualification=False,
                )
                assert result.output == {"label": "positive"} and len(calls) == 1
                assert (await state.available(pool="confirmation")).calls == 0
                await state.release("confirmation")

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "kind,error,code",
    [
        ("semantic", JudgmentError, "invalid_judgment"),
        ("json", ValueError, "invalid_provider_output"),
        ("refusal", ValueError, "provider_refusal"),
        ("length", ValueError, "provider_output_truncated"),
    ],
)
def test_local_invalid_paid_judgment_retains_accounting(tmp_path, kind, error, code):
    async def handler(request):
        raw = response({"scores": [True], "feedback": "Invalid score."})
        if kind == "json":
            raw["choices"][0]["message"]["content"] = "invalid JSON"
        elif kind == "refusal":
            raw["choices"][0]["message"]["refusal"] = "declined"
        elif kind == "length":
            raw["choices"][0]["finish_reason"] = "length"
        return web.json_response(raw)

    async def scenario():
        async with server(handler) as endpoint:
            configured = model(endpoint).model_copy(update={"max_output_tokens": 2048})
            provider = LocalProvider([configured], policy(endpoint, allow_loopback_http=True))
            limits = RunLimits(
                max_calls=4, max_output_tokens=4096, max_seconds=30, max_concurrency=2
            )
            async with LocalRunStore(tmp_path / "run", identity="a" * 64, limits=limits) as state:
                target = Scorer(
                    spec_for({}),
                    judge=LocalJudge(LocalTransport(provider, state)),
                    judge_model="custom",
                    judge_pin="pin",
                )
                with pytest.raises(error, match=code):
                    await target.score_result(target.spec.inputs, {"count": 3})
                usage = await state.usage()
                assert usage.calls == 1 and usage.output_tokens == 4
                assert usage.known_cost_usd is None
                assert target.costs == [None] and len(target.latencies) == 1
                assert target.cache == {}

    asyncio.run(scenario())


def test_real_local_judge_records_and_replays_without_spend(tmp_path):
    calls = []

    async def handler(request):
        calls.append(await request.json())
        return web.json_response(response({"scores": [5], "feedback": "Correct."}))

    async def scenario():
        async with server(handler) as endpoint:
            configured = model(endpoint).model_copy(update={"max_output_tokens": 2048})
            provider = LocalProvider([configured], policy(endpoint, allow_loopback_http=True))
            limits = RunLimits(
                max_calls=4, max_output_tokens=4096, max_seconds=30, max_concurrency=2
            )
            async with LocalRunStore(tmp_path / "run", identity="a" * 64, limits=limits) as state:
                judge = LocalJudge(LocalTransport(provider, state))
                first = Scorer(spec_for({}), judge=judge, judge_model="custom", judge_pin="pin")
                assert (await first.score_result(first.spec.inputs, {"count": 3}))["passed"]
                assert first.costs == [None]
                assert len(first.latencies) == 1
            async with LocalRunStore(tmp_path / "run", identity="a" * 64, limits=limits) as state:
                second = Scorer(
                    spec_for({}),
                    judge=LocalJudge(LocalTransport(provider, state)),
                    judge_model="custom",
                    judge_pin="pin",
                )
                assert (await second.score_result(second.spec.inputs, {"count": 3}))["passed"]
                assert second.latencies == [] and second.costs == []
                assert (await state.usage()).calls == 1
                assert len(calls) == 1

    asyncio.run(scenario())

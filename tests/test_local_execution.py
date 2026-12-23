"""Actual runtime execution uses private durable attempts and honest replay timing."""

import asyncio

import pytest
from aiohttp import web
from provider_cases import model, policy, response, server

from seldon_compiler.compile_contract import FrozenSemantics
from seldon_compiler.contracts import FunctionSpec, Plan, Step
from seldon_compiler.local_execution import LocalBatch
from seldon_compiler.local_provider import LocalProvider, ProviderCallError
from seldon_compiler.local_state import LocalRunStore, LocalStateError, RunLimits
from seldon_compiler.local_transport import LocalTransport


@pytest.mark.parametrize("failure", [False, True])
def test_runtime_execution_and_crash_replay_never_reissue_requests(
    tmp_path, function_spec, failure
):
    calls = []
    spec = FunctionSpec.model_validate(
        function_spec.model_dump()
        | {"calls": [function_spec.calls[0].model_dump() | {"max_tokens": 64}]}
    )
    plan = Plan(
        version="function-plan-v3",
        steps=[Step(id="answer", op="llm", call="classify", model="custom")],
    )
    example = {"input": {"text": "different input"}, "group": "g"}

    async def scenario():
        async def handler(request):
            calls.append(await request.json())
            if failure:
                return web.Response(status=503)
            assert "different input" in str(calls[-1])
            return web.json_response(response({"category": "answer"}))

        async with server(handler) as endpoint:
            target = model(endpoint)
            provider = LocalProvider([target], policy(endpoint, allow_loopback_http=True))
            limits = RunLimits(
                max_calls=4, max_output_tokens=256, max_seconds=60, max_concurrency=2
            )
            for replay in (False, True):
                async with LocalRunStore(
                    tmp_path / "run", identity="a" * 64, limits=limits
                ) as state:
                    batch = LocalBatch(
                        spec,
                        LocalTransport(provider, state),
                        state,
                        FrozenSemantics(),
                        {"custom": target},
                    )
                    await batch.ensure(
                        plan,
                        [example],
                        "search:1",
                        timing=False,
                        existing_only=False,
                        terminal_jobs=None,
                    )
                    if failure:
                        with pytest.raises(LocalStateError if replay else ProviderCallError):
                            await batch.execute(
                                plan,
                                example,
                                "search:1",
                                asyncio.Event(),
                                score=True,
                                terminal_jobs=None,
                            )
                    else:
                        execution, cost = await batch.execute(
                            plan,
                            example,
                            "search:1",
                            asyncio.Event(),
                            score=True,
                            terminal_jobs=None,
                        )
                        assert execution.output == {"category": "answer"} and execution.calls == 1
                        assert execution.timing_available is (not replay)
                        assert cost is None
                        assert execution.attempt_accounting["complete"] is False
                    assert (await state.usage()).calls == 1
            assert len(calls) == 1

    asyncio.run(scenario())


def test_failed_pipeline_keeps_settled_subtotal_with_unpriced_sibling(tmp_path, function_spec):
    from decimal import Decimal

    from seldon_compiler.assessment import ExecutionFailure
    from seldon_compiler.local_models import ModelPrices

    async def scenario():
        calls = []

        async def handler(request):
            calls.append(await request.json())
            return web.json_response(response({"wrong_field": "value"}))

        async with server(handler) as endpoint:
            known = model(endpoint).model_copy(
                update={
                    "id": "priced",
                    "prices": ModelPrices(
                        input_per_million=1,
                        output_per_million=1,
                        source="fixture",
                        observed_at="2026-11-30T00:00:00Z",
                    ),
                }
            )
            unknown = model(endpoint).model_copy(update={"id": "unpriced"})
            provider = LocalProvider([known, unknown], policy(endpoint, allow_loopback_http=True))
            source = function_spec.model_dump()
            source["calls"] = [
                {**source["calls"][0], "id": key, "model": key, "max_tokens": 64}
                for key in ("priced", "unpriced")
            ]
            source["bindings"] = [
                {**source["bindings"][0], "call": key} for key in ("priced", "unpriced")
            ]
            spec = FunctionSpec.model_validate(source)
            plan = Plan(
                version="function-plan-v3",
                fallback=False,
                steps=[
                    Step(id=key, op="llm", call=key, model=key) for key in ("priced", "unpriced")
                ],
            )
            limits = RunLimits(
                max_calls=4, max_output_tokens=256, max_seconds=60, max_concurrency=2
            )
            async with LocalRunStore(tmp_path / "run", identity="c" * 64, limits=limits) as state:
                batch = LocalBatch(
                    spec, LocalTransport(provider, state), state, FrozenSemantics(), provider.models
                )
                with pytest.raises(ExecutionFailure) as failure:
                    await batch.execute(
                        plan,
                        {"input": {"text": "input"}, "group": "g"},
                        "failure",
                        asyncio.Event(),
                        score=False,
                        terminal_jobs=None,
                    )
                assert len(calls) == 2
                assert failure.value.charge == float(Decimal(13) / 1000000)
                assert failure.value.charge_upper is None

    asyncio.run(scenario())


def test_waiting_for_a_concurrency_slot_does_not_consume_the_program_deadline(
    tmp_path, function_spec, monkeypatch
):
    """Rows queued behind the concurrency limit must not time out before dispatch.

    With concurrency 1, slow upstream answers and a short program deadline, the
    earlier implementation started each row's 55 s deadline before the row
    acquired a slot, so queued rows timed out with an in-flight sibling and the run
    stopped on an unresolved attempt.

    The timings keep wide margins on both sides so a slow CI runner cannot flip
    the result: one call uses a fifth of the deadline, while the queue as a whole
    takes well over the deadline, so counting queue time would still fail.
    """
    import seldon_compiler.local_execution as local_execution

    spec = FunctionSpec.model_validate(
        function_spec.model_dump()
        | {"calls": [function_spec.calls[0].model_dump() | {"max_tokens": 64}]}
    )
    plan = Plan(
        version="function-plan-v3",
        steps=[Step(id="answer", op="llm", call="classify", model="custom")],
    )
    rows, upstream_seconds, deadline_seconds = 8, 0.3, 1.5
    # One row alone has 1.2 s of slack; the serial queue overruns the deadline by 0.9 s.
    assert rows * upstream_seconds > deadline_seconds + 0.5
    assert deadline_seconds > upstream_seconds * 4
    examples = [{"input": {"text": f"input {i}"}, "group": f"g{i}"} for i in range(rows)]
    monkeypatch.setattr(local_execution, "PROGRAM_DEADLINE_SECONDS", deadline_seconds)

    async def scenario():
        async def handler(request):
            await asyncio.sleep(upstream_seconds)
            return web.json_response(response({"category": "answer"}))

        async with server(handler) as endpoint:
            target = model(endpoint)
            provider = LocalProvider([target], policy(endpoint, allow_loopback_http=True))
            limits = RunLimits(
                max_calls=16, max_output_tokens=1024, max_seconds=60, max_concurrency=1
            )
            async with LocalRunStore(tmp_path / "run", identity="b" * 64, limits=limits) as state:
                batch = LocalBatch(
                    spec,
                    LocalTransport(provider, state),
                    state,
                    FrozenSemantics(),
                    {"custom": target},
                )
                await batch.ensure(
                    plan,
                    examples,
                    "search:1",
                    timing=False,
                    existing_only=False,
                    terminal_jobs=None,
                )
                results = await asyncio.gather(
                    *(
                        batch.execute(
                            plan, e, "search:1", asyncio.Event(), score=True, terminal_jobs=None
                        )
                        for e in examples
                    )
                )
                assert [r[0].output for r in results] == [{"category": "answer"}] * rows
                assert (await state.usage()).unresolved_attempts == 0

    asyncio.run(scenario())


def test_request_the_candidate_cannot_express_fails_that_row_without_dispatch(
    tmp_path, function_spec
):
    """A pre-dispatch refusal is a candidate failure (hosted fallback parity), not a run stop."""
    from seldon_compiler.assessment import ExecutionFailure as Failure
    from seldon_compiler.local_models import LocalModel

    gliner = LocalModel(
        id="gliner",
        upstream_model="fastino/gliner2.5-multi-v1",
        endpoint="https://api.fastino.ai/v1/chat/completions",
        protocol="fastino_gliner",
        capabilities=("extract",),
        native_modes=("legacy", "spans"),
        context_length=4096,
        max_output_tokens=4096,
        revision="operator-revision",
    )
    spec = FunctionSpec.model_validate(
        function_spec.model_dump()
        | {"calls": [function_spec.calls[0].model_dump() | {"max_tokens": 64}]}
    )
    plan = Plan(
        version="function-plan-v3",
        steps=[
            Step(
                id="answer",
                op="extract",
                model="gliner",
                call="classify",
                inputs=["input#/text"],
                config={"mode": "spans", "labels": {"person": "person"}},
            )
        ],
    )
    example = {"input": {"text": "   "}, "group": "g"}

    async def scenario():
        limits = RunLimits(max_calls=4, max_output_tokens=256, max_seconds=60, max_concurrency=1)
        provider = LocalProvider([gliner], policy("https://api.fastino.ai"))
        async with LocalRunStore(tmp_path / "run", identity="c" * 64, limits=limits) as state:
            batch = LocalBatch(
                spec, LocalTransport(provider, state), state, FrozenSemantics(), {"gliner": gliner}
            )
            with pytest.raises(Failure):
                await batch.execute(
                    plan, example, "search:1", asyncio.Event(), score=True, terminal_jobs=None
                )
            usage = await state.usage()
            assert usage.calls == 0 and usage.unresolved_attempts == 0

    asyncio.run(scenario())

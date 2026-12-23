"""The public entrypoint compiles through HTTP, real runtime and durable local state."""

import asyncio

import pytest
from aiohttp import web
from provider_cases import model, policy, response, server

from seldon_compiler.compile import compile
from seldon_compiler.compile_contract import CompileRequest
from seldon_compiler.contracts import digest
from seldon_compiler.local_provider import LocalProvider
from seldon_compiler.local_state import LocalRunStore


@pytest.mark.parametrize("priced", [False, True])
def test_local_compile_measures_actual_pipeline_and_replays_without_calls(
    tmp_path, function_spec, priced
):
    async def scenario():
        dispatched = []

        async def handler(request):
            payload = await request.json()
            dispatched.append(payload)
            # This boundary replaces the external model only; execution, scoring,
            # scheduling, final reporting and persistence remain real.
            content = payload["messages"][-1]["content"]
            return web.json_response(
                response({"category": "billing" if "bill" in content else "other"})
            )

        async with server(handler) as endpoint:
            models = [
                model(endpoint).model_copy(update={"id": key}) for key in ("reference", "custom")
            ]
            if priced:
                from seldon_compiler.local_models import ModelPrices

                prices = ModelPrices(
                    input_per_million="0.01",
                    output_per_million="0.02",
                    source="operator",
                    observed_at="2026-01-01T00:00:00Z",
                )
                models = [m.model_copy(update={"prices": prices}) for m in models]
            provider = LocalProvider(models, policy(endpoint, allow_loopback_http=True))
            spec = function_spec.model_copy(
                update={
                    "calls": [c.model_copy(update={"max_tokens": 64}) for c in function_spec.calls]
                }
            )
            request = CompileRequest.model_validate(
                {
                    "spec": spec.model_dump(mode="json"),
                    "preferences": {"objective": "cost" if priced else "quality", "gepa": False},
                    "limits": {
                        "max_calls": 2000,
                        "max_output_tokens": 1000000,
                        "max_seconds": 300,
                        "max_concurrency": 4,
                    },
                    "roles": {"candidates": ["custom"]},
                    "dataset": {
                        "inputs": [
                            {
                                "input": {"text": f"{'bill' if i % 2 else 'support'} item {i}"},
                                "group": f"independent-{i}",
                                "family": "normal",
                            }
                            for i in range(280)
                        ]
                    },
                }
            )
            identity = digest(request.model_dump(mode="json"))
            events = []

            async def event(value):
                events.append(value)

            async with LocalRunStore(
                tmp_path / "run", identity=identity, limits=request.limits
            ) as state:
                result = await compile(
                    request, provider=provider, state_store=state, on_event=event
                )
                before = await state.usage()
                assert result.status == "completed"
                timing = [
                    a.evidence["timing"] for a in result.alternatives if a.evidence.get("timing")
                ]
                assert len(timing) == 1
                assert timing[0]["passes"] == 1 and timing[0]["paired_samples"] == 20
                assert result.report["runtime_policy"] == "parallel-evaluation-v1"
                assert result.request_digest == identity
                assert result.spec is not None
                assert any(a.eligible for a in result.alternatives)
                assert all(a.evidence["samples"] > 0 for a in result.alternatives)
                learned = [
                    a for a in result.alternatives if any(step.op == "llm" for step in a.plan.steps)
                ]
                assert learned
                if priced:
                    assert all(a.evidence["candidate"]["cost"] is not None for a in learned)
                    assert all(a.evidence["candidate"]["cost"] > 0 for a in learned)
                else:
                    assert all(a.evidence["candidate"]["cost"] is None for a in learned)
                    assert all(
                        a.evidence["candidate"]["cost"] in (None, 0) for a in result.alternatives
                    )
                assert before.calls == len(dispatched) > 0
                assert (before.known_cost_usd is not None) is priced
                assert await state.checkpoint("round_closed:v1:0:0")
            calls = len(dispatched)
            async with LocalRunStore(
                tmp_path / "run", identity=identity, limits=request.limits
            ) as state:
                replayed = await compile(request, provider=provider, state_store=state)
                after = await state.usage()
            assert replayed == result
            assert after.calls == before.calls
            assert len(dispatched) == calls
            assert events

    asyncio.run(scenario())


def test_labeled_compile_uses_generation_proposals_judge_and_feedback(tmp_path, function_spec):
    import copy
    import json

    from seldon_compiler.generation import FAMILIES
    from seldon_compiler.local_models import ModelPrices

    async def scenario():
        seen = set()

        async def handler(request):
            wire = await request.json()
            system = wire["messages"][0]["content"]
            try:
                body = json.loads(wire["messages"][-1]["content"])
            except (ValueError, TypeError):
                body = None
            if isinstance(body, dict) and "batch" in body and "count" in body:
                seen.add("generation")
                output = {
                    "examples": [
                        {
                            "input": {
                                "text": (
                                    f"generated {'positive' if i % 2 else 'negative'} "
                                    f"{body['batch']}-{i}"
                                )
                            },
                            "group": f"generated-{body['batch']}-{i}",
                            "family": FAMILIES[i % len(FAMILIES)],
                        }
                        for i in range(body["count"])
                    ]
                }
            elif "SELDON_EVALUATION_JUDGE" in system:
                seen.add("judge")
                output = {
                    "scores": [5] * len(body["criteria"]),
                    "feedback": "Matches declared rule",
                    "unresolved": False,
                }
            elif isinstance(body, dict) and "parent" in body:
                seen.add("feedback")
                assert body["component_registry"]["version"] == "semantic-components-v6"
                child = copy.deepcopy(body["parent"])
                child["steps"][0].update(
                    instruction_mode="append_instruction",
                    prompt="Check the classification rule carefully.",
                )
                output = {"plans": [child]}
            elif isinstance(body, dict) and "editable" in body:
                seen.add("reflection")
                output = {
                    "components": {
                        key: value + " Apply the rule exactly."
                        for key, value in body["components"].items()
                    }
                }
            elif isinstance(body, dict) and "plan_schema" in body:
                seen.add("construction")
                assert body["component_registry"]["version"] == "semantic-components-v6"
                output = {
                    "plans": [
                        {
                            "version": "function-plan-v2",
                            "fallback": True,
                            "steps": [
                                {
                                    "id": "classify",
                                    "op": "llm",
                                    "model": "custom",
                                    "call": "classify",
                                    "instruction_mode": "append_instruction",
                                    "prompt": "Apply the stated rule precisely.",
                                }
                            ],
                        }
                    ]
                }
            elif wire.get("response_format", {}).get("type") == "json_schema" and isinstance(
                body, list
            ):
                seen.add("audit")
                output = {"duplicate_groups": []}
            else:
                seen.add("execution")
                output = {"answer": "positive" in wire["messages"][-1]["content"]}
            return web.json_response(response(output))

        async with server(handler) as endpoint:
            prices = ModelPrices(
                input_per_million="0.01",
                output_per_million="0.02",
                source="operator",
                observed_at="2026-01-01T00:00:00Z",
            )
            models = [
                model(endpoint).model_copy(
                    update={
                        "id": key,
                        "context_length": 65536,
                        "max_output_tokens": 8192,
                        "prices": prices,
                    }
                )
                for key in ("reference", "custom")
            ]
            provider = LocalProvider(models, policy(endpoint, allow_loopback_http=True))
            data = function_spec.model_dump(mode="json")
            data["calls"][0]["max_tokens"] = 64
            data["output_schema"] = {
                "type": "object",
                "properties": {"answer": {"type": "boolean"}},
                "required": ["answer"],
            }
            data["evaluation"] = {
                "instructions": "Answer true exactly when the input contains positive.",
                "criteria": ["Follow the declared classification rule"],
                "metric": "binary_f1",
                "positive_label": True,
                "negative_label": False,
                "prediction_path": "/answer",
                "examples": [
                    {
                        "input": {
                            "text": f"{'positive' if i % 2 else 'negative'} label {role}-{i}"
                        },
                        "expected": bool(i % 2),
                        "group": f"{role}-{i}",
                        "role": role,
                    }
                    for role, count in (("training", 32), ("development", 20), ("confirmation", 20))
                    for i in range(count)
                ],
            }
            request = CompileRequest.model_validate(
                {
                    "spec": data,
                    "preferences": {"objective": "quality", "gepa": True},
                    "limits": {
                        "max_calls": 3000,
                        "max_output_tokens": 10000000,
                        "max_seconds": 300,
                        "max_concurrency": 4,
                        "max_cost_usd": "100",
                    },
                    "roles": {
                        "candidates": ["custom"],
                        "generation": "custom",
                        "construction": "custom",
                        "reflection": "custom",
                        "judge": "custom",
                    },
                }
            )
            async with LocalRunStore(
                tmp_path / "labeled",
                identity=digest(request.model_dump(mode="json")),
                limits=request.limits,
            ) as state:
                result = await compile(request, provider=provider, state_store=state)
                assert result.alternatives
                assert any(a.eligible for a in result.alternatives)
                assert {
                    "generation",
                    "construction",
                    "reflection",
                    "feedback",
                    "execution",
                    "judge",
                } <= seen
                assert await state.checkpoint("feedback_round:v1:0")
                assert await state.checkpoint("development_batch:v1")
                usage = await state.usage()
                assert usage.known_cost_usd is not None
                assert usage.unresolved_attempts == 0
                assert usage.calls <= request.limits.max_calls

    asyncio.run(scenario())


@pytest.mark.parametrize("failed_role", ["candidate", "judge"])
def test_unknown_provider_dispatch_cannot_resume_as_a_new_call(
    tmp_path, function_spec, failed_role
):
    from seldon_compiler.local_provider import ProviderCallError
    from seldon_compiler.local_state import LocalStateError

    async def scenario():
        calls = []

        async def handler(request):
            wire = await request.json()
            calls.append(wire)
            if (
                failed_role == "candidate"
                or "SELDON_RUBRIC_JUDGE" in wire["messages"][0]["content"]
            ):
                return web.Response(status=503)
            return web.json_response(response({"category": "sample"}))

        async with server(handler) as endpoint:
            models = [
                model(endpoint).model_copy(update={"id": key, "max_output_tokens": 2048})
                for key in ("reference", "custom")
            ]
            provider = LocalProvider(models, policy(endpoint, allow_loopback_http=True))
            data = function_spec.model_dump(mode="json")
            data["calls"][0]["max_tokens"] = 64
            if failed_role == "judge":
                data["evaluator"] = "rubric"
                data["rubric"] = {
                    "judge_model": "reference",
                    "criteria": ["Classify the input"],
                    "checks": [],
                }
            request = CompileRequest.model_validate(
                {
                    "spec": data,
                    "preferences": {"objective": "quality", "gepa": False},
                    "limits": {
                        "max_calls": 1000,
                        "max_output_tokens": 1000000,
                        "max_seconds": 300,
                        "max_concurrency": 1,
                    },
                    "roles": {
                        "candidates": ["custom"],
                        "judge": "reference" if failed_role == "judge" else None,
                    },
                    "dataset": {
                        "inputs": [
                            {"input": {"text": f"case {i}"}, "group": str(i)} for i in range(280)
                        ]
                    },
                }
            )
            identity = digest(request.model_dump(mode="json"))
            async with LocalRunStore(
                tmp_path / "uncertain", identity=identity, limits=request.limits
            ) as state:
                with pytest.raises((ProviderCallError, LocalStateError)):
                    await compile(request, provider=provider, state_store=state)
                assert (await state.usage()).unresolved_attempts > 0
                assert await state.checkpoint("compile_result") is None
                if failed_role == "judge":
                    assert "SELDON_RUBRIC_JUDGE" in calls[-1]["messages"][0]["content"]
            before = len(calls)
            async with LocalRunStore(
                tmp_path / "uncertain", identity=identity, limits=request.limits
            ) as state:
                with pytest.raises(LocalStateError, match="unresolved_attempt"):
                    await compile(request, provider=provider, state_store=state)
            assert len(calls) == before

    asyncio.run(scenario())


def test_local_publication_restores_latest_authoritative_stage(tmp_path, function_spec):
    from seldon_compiler.compile import _Publication
    from seldon_compiler.local_state import RunLimits
    from seldon_compiler.search import candidates

    async def scenario():
        _, candidate = candidates(function_spec, ["custom"])
        limits = RunLimits(max_calls=10, max_output_tokens=1000, max_seconds=30, max_concurrency=1)
        async with LocalRunStore(
            tmp_path / "publication", identity=digest("publication"), limits=limits
        ) as state:
            initial = [
                {"plan_digest": candidate.digest, "report": {"measurement_status": "incomplete"}}
            ]
            latest = [
                {"plan_digest": candidate.digest, "report": {"measurement_status": "complete"}}
            ]
            await state.checkpoint("old-ref", {"alternatives": initial, "metadata": {}})
            await state.checkpoint(
                "new-ref",
                {"alternatives": latest, "metadata": {"outcomes": {"actual": "held_out"}}},
            )
            await state.checkpoint("local_publication:initial", {"ref": "old-ref"})
            await state.checkpoint(
                "report_publication:final:" + candidate.digest, {"ref": "new-ref"}
            )
            publication = _Publication(function_spec, state, {})
            assert await publication.restore([candidate]) == (latest, "new-ref")
            assert publication.metadata() == {"outcomes": {"actual": "held_out"}}
            final = [
                {
                    "plan_digest": candidate.digest,
                    "report": {"measurement_status": "complete", "timing": {"paired_samples": 30}},
                }
            ]
            await state.checkpoint(
                "final_evidence", {"outcome": "completed", "evidence": {"alternatives": final}}
            )
            assert (await publication.restore([candidate]))[0] == final

    asyncio.run(scenario())


def test_no_executable_alternative_cannot_be_exported(tmp_path, function_spec):
    from seldon_compiler.artifact_export import ExportError, export_artifact
    from seldon_compiler.compile_contract import LocalConfiguration

    async def scenario():
        async def handler(request):
            wire = await request.json()
            # Candidate output cannot satisfy the declared schema. Its fallback
            # works, which must not become evidence that the candidate works.
            value = {"category": "reference"} if wire["model"] == "reference" else {"invalid": True}
            return web.json_response(response(value))

        async with server(handler) as endpoint:
            models = [
                model(endpoint).model_copy(update={"id": key, "upstream_model": key})
                for key in ("reference", "custom")
            ]
            config = LocalConfiguration(
                models=tuple(models), network=policy(endpoint, allow_loopback_http=True)
            )
            provider = LocalProvider(models, config.network)
            spec = function_spec.model_dump(mode="json")
            spec["calls"][0].update(
                max_tokens=64,
                messages=[{"role": "user", "content": "Return the declared classification."}],
            )
            spec["bindings"] = []
            request = CompileRequest.model_validate(
                {
                    "spec": spec,
                    "preferences": {"objective": "quality", "gepa": False},
                    "limits": {
                        "max_calls": 2000,
                        "max_output_tokens": 1000000,
                        "max_seconds": 120,
                        "max_concurrency": 4,
                    },
                    "roles": {"candidates": ["custom"]},
                    "dataset": {
                        "inputs": [
                            {"input": {"text": f"case {i}"}, "group": str(i)} for i in range(280)
                        ]
                    },
                }
            )
            async with LocalRunStore(
                tmp_path / "none",
                identity=digest(request.model_dump(mode="json")),
                limits=request.limits,
            ) as state:
                result = await compile(request, provider=provider, state_store=state)
                assert result.status == "no_alternative"
                assert not any(a.eligible for a in result.alternatives)
                assert (await state.usage()).calls > 0
            candidate_id = result.alternatives[0].candidate_id if result.alternatives else "absent"
            with pytest.raises(ExportError, match="candidate_not_eligible"):
                export_artifact(
                    request, result, config, candidate_id=candidate_id, output=tmp_path / "artifact"
                )
            assert not (tmp_path / "artifact").exists()

    asyncio.run(scenario())


@pytest.mark.parametrize("concurrency", [1, 4])
def test_early_call_limit_returns_durable_partial_report(tmp_path, function_spec, concurrency):
    async def scenario():
        calls = []
        two_entered = asyncio.Event()

        async def handler(request):
            calls.append(await request.json())
            if len(calls) == 2:
                two_entered.set()
            await asyncio.sleep(0.05)
            return web.json_response(response({"category": "sample"}))

        async with server(handler) as endpoint:
            models = [
                model(endpoint).model_copy(update={"id": key}) for key in ("reference", "custom")
            ]
            provider = LocalProvider(models, policy(endpoint, allow_loopback_http=True))
            spec = function_spec.model_dump(mode="json")
            spec["calls"][0]["max_tokens"] = 64
            request = CompileRequest.model_validate(
                {
                    "spec": spec,
                    "preferences": {"objective": "quality", "gepa": False},
                    "limits": {
                        "max_calls": 2,
                        "max_output_tokens": 10000,
                        "max_seconds": 60,
                        "max_concurrency": concurrency,
                    },
                    "roles": {"candidates": ["custom"]},
                    "dataset": {
                        "inputs": [
                            {"input": {"text": f"case {i}"}, "group": str(i)} for i in range(280)
                        ]
                    },
                }
            )
            identity = digest(request.model_dump(mode="json"))
            async with LocalRunStore(
                tmp_path / "partial", identity=identity, limits=request.limits
            ) as state:
                reserve = state.reserve
                reservations = 0

                async def ordered_reserve(*args, **kwargs):
                    nonlocal reservations
                    reservations += 1
                    if reservations > 2:
                        await two_entered.wait()
                    return await reserve(*args, **kwargs)

                state.reserve = ordered_reserve
                result = await compile(request, provider=provider, state_store=state)
                usage = await state.usage()
                assert len(calls) == 2
                assert usage.unresolved_attempts == 0
                assert result.status == "partial"
                assert result.stop_reason == "call_limit"
                assert not result.alternatives
                assert result.report["stage"] == "reference"
                assert result.report["usage"]["calls"] == usage.calls <= 2
                assert result.report["usage"]["known_cost_usd"] is None
                assert await state.checkpoint("compile_result") == result.model_dump(mode="json")
            before = len(calls)
            async with LocalRunStore(
                tmp_path / "partial", identity=identity, limits=request.limits
            ) as state:
                assert await compile(request, provider=provider, state_store=state) == result
            assert len(calls) == before

    asyncio.run(scenario())

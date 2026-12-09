"""Local native compilation fixes found by the native-kernel expansion experiment.

Each case stopped every local compilation that configured a native candidate.
"""

import asyncio

import pytest
from aiohttp import web
from provider_cases import model, policy, response, server

from seldon_compiler.assessment import ExecutionFailure
from seldon_compiler.compile_contract import FrozenSemantics
from seldon_compiler.components import registry
from seldon_compiler.contracts import FunctionSpec, Plan, Step
from seldon_compiler.frozen_options import SPECIALIST_FEEDBACK_ADMISSION
from seldon_compiler.local_execution import LocalBatch
from seldon_compiler.local_models import LocalModel
from seldon_compiler.local_provider import LocalProvider
from seldon_compiler.local_state import LocalRunStore, RunLimits
from seldon_compiler.local_transport import LocalTransport
from seldon_compiler.preparation import candidate_primitives


def gliner(endpoint="https://api.fastino.ai", context_length=4096):
    return LocalModel(
        id="gliner",
        upstream_model="fastino/gliner2.5-multi-v1",
        endpoint=f"{endpoint}/v1/chat/completions",
        protocol="fastino_gliner",
        capabilities=("extract",),
        native_modes=("legacy", "spans"),
        context_length=context_length,
        max_output_tokens=4096,
        revision="operator-revision",
    )


def test_local_native_primitives_carry_a_pin_for_proposal_registries():
    """The construction role's registry reads ``qualified_pin``; locals raised KeyError."""
    jev = LocalModel(
        id="jev",
        upstream_model="jev-1.13.0",
        endpoint="https://api.typesafe.ai/v1/systemone",
        protocol="system_one",
        capabilities=("choice",),
        native_modes=("legacy",),
        native_answers=("choice",),
        context_length=32768,
        max_output_tokens=2048,
        revision="operator-revision",
    )
    primitives = candidate_primitives(["jev"], {"jev": jev})
    assert primitives[0]["qualified_pin"] == "operator-revision"
    entries = registry(["nano"], primitives, version=SPECIALIST_FEEDBACK_ADMISSION["registry"])
    assert any(c.get("qualified_pin") == "operator-revision" for c in entries["components"])


def _spec(function_spec):
    return FunctionSpec.model_validate(
        function_spec.model_dump()
        | {"calls": [function_spec.calls[0].model_dump() | {"max_tokens": 64}]}
    )


def test_waiting_for_a_slot_does_not_consume_the_program_deadline(
    tmp_path, function_spec, monkeypatch
):
    """Rows queued behind ``max_concurrency`` used to time out before dispatch."""
    import seldon_compiler.local_execution as local_execution

    spec = _spec(function_spec)
    plan = Plan(
        version="function-plan-v3",
        steps=[Step(id="answer", op="llm", call="classify", model="custom")],
    )
    examples = [{"input": {"text": f"input {i}"}, "group": f"g{i}"} for i in range(3)]
    monkeypatch.setattr(local_execution, "PROGRAM_DEADLINE_SECONDS", 1.0)

    async def scenario():
        async def handler(request):
            await asyncio.sleep(0.6)
            return web.json_response(response({"category": "answer"}))

        async with server(handler) as endpoint:
            target = model(endpoint)
            provider = LocalProvider([target], policy(endpoint, allow_loopback_http=True))
            limits = RunLimits(
                max_calls=8, max_output_tokens=512, max_seconds=60, max_concurrency=1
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
                assert [r[0].output for r in results] == [{"category": "answer"}] * 3
                assert (await state.usage()).unresolved_attempts == 0

    asyncio.run(scenario())


def test_native_request_refused_before_dispatch_fails_only_that_row(tmp_path, function_spec):
    """A ``token_limit`` refusal (nothing sent) is a candidate failure, not a run stop."""
    calls = []
    spec = _spec(function_spec)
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
    example = {"input": {"text": "Ada Lin " * 400}, "group": "g"}

    async def scenario():
        async def handler(request):
            calls.append(1)
            return web.json_response({})

        async with server(handler) as endpoint:
            target = gliner(endpoint, context_length=128)
            provider = LocalProvider([target], policy(endpoint, allow_loopback_http=True))
            limits = RunLimits(
                max_calls=4, max_output_tokens=8192, max_seconds=60, max_concurrency=1
            )
            async with LocalRunStore(tmp_path / "run", identity="c" * 64, limits=limits) as state:
                batch = LocalBatch(
                    spec,
                    LocalTransport(provider, state),
                    state,
                    FrozenSemantics(),
                    {"gliner": target},
                )
                with pytest.raises(ExecutionFailure):
                    await batch.execute(
                        plan, example, "search:1", asyncio.Event(), score=True, terminal_jobs=None
                    )
                usage = await state.usage()
                assert usage.calls == 0 and usage.unresolved_attempts == 0

    asyncio.run(scenario())
    assert calls == []

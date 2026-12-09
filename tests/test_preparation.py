"""Local preparation preserves group isolation before any paid search."""

import asyncio

import pytest
from provider_cases import model, policy

from seldon_compiler.compile_contract import CompileRequest
from seldon_compiler.local_provider import LocalProvider
from seldon_compiler.local_state import LocalRunStore
from seldon_compiler.local_transport import LocalTransport
from seldon_compiler.preparation import prepare


@pytest.mark.parametrize("invalid", [False, True])
@pytest.mark.parametrize("input_policy", [None, "input-admission-v1"])
def test_supplied_groups_are_frozen_without_hidden_generation(
    tmp_path, function_spec, invalid, input_policy
):
    async def scenario():
        spec = function_spec.model_dump()
        spec["calls"][0]["max_tokens"] = 64
        rows = [
            {"input": {"text": f"scenario {i}"}, "group": f"g{i}", "family": "ordinary"}
            for i in range(280)
        ]
        if invalid:
            rows[-1]["input"] = rows[0]["input"]
        request = CompileRequest.model_validate(
            {
                "spec": spec,
                "preferences": {"objective": "quality", "gepa": False},
                "roles": {"candidates": ["custom"]},
                "limits": {
                    "max_calls": 1000,
                    "max_output_tokens": 100000,
                    "max_seconds": 60,
                    "max_concurrency": 2,
                },
                "dataset": {"inputs": rows},
            }
        )
        request = request.model_copy(
            update={
                "semantics": request.semantics.model_copy(
                    update={"input_admission_policy": input_policy}
                )
            }
        )
        endpoint = "https://inference.example/v1/chat/completions"
        models = [
            model(endpoint),
            model(endpoint).model_copy(update={"id": "reference"}),
        ]
        provider = LocalProvider(models, policy(endpoint))
        async with LocalRunStore(
            tmp_path / "run", identity="a" * 64, limits=request.limits
        ) as state:
            if invalid:
                expected = "provided_input_invalid" if input_policy else "duplicate_scenario_groups"
                with pytest.raises(ValueError, match=expected):
                    await prepare(request, LocalTransport(provider, state), state)
            else:
                prepared = await prepare(request, LocalTransport(provider, state), state)
                assert [
                    len(prepared.train),
                    len(prepared.development),
                    len(prepared.final),
                ] == [
                    160,
                    40,
                    80,
                ]
                assert not (
                    {e["group"] for e in prepared.train} & {e["group"] for e in prepared.final}
                )
                assert len(prepared.space) >= 2
                assert [len(v) for v in prepared.screens] == [32, 80, 160]
            assert (await state.usage()).calls == 0

    asyncio.run(scenario())


@pytest.mark.parametrize("kind", ["choice", "extract"])
def test_native_capabilities_enter_shared_recipes_without_chat_substitution(
    tmp_path, function_spec, kind
):
    from test_native_journey import native_case

    from seldon_compiler.recipes import predefined
    from seldon_compiler.search import candidates

    async def scenario():
        request, config = native_case(function_spec, "https://inference.example/native", kind)
        provider = LocalProvider(list(config.models), config.network)
        async with LocalRunStore(
            tmp_path / "native", identity="b" * 64, limits=request.limits
        ) as state:
            prepared = await prepare(request, LocalTransport(provider, state), state)
            assert prepared.primitives[0]["kind"] == kind
            assert any(s.op == kind for p in prepared.space for s in p.steps)
            assert not any(
                s.op == "llm" and s.model == "native" for p in prepared.space for s in p.steps
            )
            # The same production recipes, fed the same capabilities and frozen
            # policy, produce the native candidates admitted by preparation.
            shared = predefined(
                prepared.spec,
                [],
                prepared.primitives,
                extended=True,
                chunking=True,
                contexts=prepared.contexts,
                null_policy=True,
                span_contract=request.semantics.span_recipes,
                fit=prepared.fit,
            )
            shared_digests = {p.digest for p in candidates(prepared.spec, [], extra=shared)}
            assert all(
                p.digest in shared_digests
                for p in prepared.space
                if any(s.op == kind for s in p.steps)
            )
            assert (await state.usage()).calls == 0

    asyncio.run(scenario())


@pytest.mark.parametrize("version", [None, "generation-plan-v2", "generation-plan-v3"])
def test_generation_plan_is_frozen_before_dispatch_and_reused_on_resume(
    tmp_path, function_spec, monkeypatch, version
):
    from test_compile_contract import configuration
    from test_compile_contract import request as make_request

    from seldon_compiler import generation_planning
    from seldon_compiler.contracts import digest

    request = make_request(function_spec)
    frozen = request.model_dump(mode="json")
    if version is None:
        frozen["semantics"].pop("generation_plan_version")
    else:
        frozen["semantics"]["generation_plan_version"] = version
    request = CompileRequest.model_validate(frozen)
    identity = digest(request.model_dump(mode="json"))
    plans = []

    async def pause(*args, generation_plan, **kwargs):
        plans.append(generation_plan)
        raise RuntimeError("paused_before_generation")

    monkeypatch.setattr("seldon_compiler.preparation.generate_native", pause)

    async def scenario():
        config = configuration()
        models = [
            m.model_copy(update={"context_length": 65536, "max_output_tokens": 8192})
            for m in config.models
        ]
        provider = LocalProvider(models, config.network)
        async with LocalRunStore(
            tmp_path / "freeze", identity=identity, limits=request.limits
        ) as state:
            with pytest.raises(RuntimeError, match="paused_before_generation"):
                await prepare(request, LocalTransport(provider, state), state)
            assert (await state.usage()).calls == 0
            saved = await state.checkpoint("generation_plan:v1:" + identity)
            assert saved == plans[0]
            assert saved["version"] == (version or "generation-plan-v1")
        monkeypatch.setattr(
            generation_planning,
            "build",
            lambda *a, **kw: pytest.fail("rebuilt frozen plan"),
        )
        async with LocalRunStore(
            tmp_path / "freeze", identity=identity, limits=request.limits
        ) as state:
            with pytest.raises(RuntimeError, match="paused_before_generation"):
                await prepare(request, LocalTransport(provider, state), state)
            assert plans[1] == plans[0]
            assert (await state.usage()).calls == 0

    asyncio.run(scenario())


def test_simple_dataset_sizes_local_generation_from_the_task(tmp_path, function_spec, monkeypatch):
    from test_compile_contract import configuration
    from test_compile_contract import request as make_request

    from seldon_compiler.contracts import digest

    frozen = make_request(function_spec).model_dump(mode="json")
    frozen["semantics"].update(
        generation_version="dataset-v7", generation_plan_version="generation-plan-v4"
    )
    request = CompileRequest.model_validate(frozen)
    calls = []

    async def pause(spec, total, *args, generation_plan, minimum_total, version, **kwargs):
        calls.append((total, minimum_total, version, generation_plan["version"]))
        raise RuntimeError("paused_before_generation")

    monkeypatch.setattr("seldon_compiler.preparation.generate_native", pause)

    async def scenario():
        config = configuration()
        models = [
            m.model_copy(update={"context_length": 65536, "max_output_tokens": 8192})
            for m in config.models
        ]
        provider = LocalProvider(models, config.network)
        async with LocalRunStore(
            tmp_path / "simple",
            identity=digest(request.model_dump(mode="json")),
            limits=request.limits,
        ) as state:
            with pytest.raises(RuntimeError, match="paused_before_generation"):
                await prepare(request, LocalTransport(provider, state), state)

    asyncio.run(scenario())
    assert calls == [(120, 3, "dataset-v7", "generation-plan-v4")]


@pytest.mark.parametrize(
    ("dataset", "plan"),
    [("dataset-v7", "generation-plan-v3"), ("dataset-v6", "generation-plan-v4")],
)
def test_simple_dataset_and_scenario_plan_are_frozen_together(function_spec, dataset, plan):
    from test_compile_contract import request as make_request

    frozen = make_request(function_spec).model_dump(mode="json")
    frozen["semantics"].update(generation_version=dataset, generation_plan_version=plan)
    with pytest.raises(ValueError, match="generation_plan_invalid"):
        CompileRequest.model_validate(frozen)

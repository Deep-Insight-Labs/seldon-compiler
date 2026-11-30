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
def test_supplied_groups_are_frozen_without_hidden_generation(tmp_path, function_spec, invalid):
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
        endpoint = "https://inference.example/v1/chat/completions"
        models = [model(endpoint), model(endpoint).model_copy(update={"id": "reference"})]
        provider = LocalProvider(models, policy(endpoint))
        async with LocalRunStore(
            tmp_path / "run", identity="a" * 64, limits=request.limits
        ) as state:
            if invalid:
                with pytest.raises(ValueError, match="duplicate_scenario_groups"):
                    await prepare(request, LocalTransport(provider, state), state)
            else:
                prepared = await prepare(request, LocalTransport(provider, state), state)
                assert [len(prepared.train), len(prepared.development), len(prepared.final)] == [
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

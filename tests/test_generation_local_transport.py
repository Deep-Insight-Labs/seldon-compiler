"""Shared generation crosses real HTTP and SQLite, including interrupted replay."""

import asyncio
import json

import pytest
from aiohttp import web
from provider_cases import model, policy, response, server
from seldon_runtime.output_budget import resolve

from seldon_compiler.contracts import canonical, digest
from seldon_compiler.generation import FAMILIES, generate_native, input_identity
from seldon_compiler.local_models import LocalModel
from seldon_compiler.local_provider import LocalProvider, ProviderCallError, prepare_request
from seldon_compiler.local_state import LocalRunStore, LocalStateError, RunLimits
from seldon_compiler.local_transport import LocalTransport


@pytest.mark.parametrize("version", ["dataset-v4", "dataset-v5", "dataset-v6"])
@pytest.mark.parametrize("fail_audit", [False, True])
def test_generation_uses_customer_endpoint_and_never_reissues_paid_work(
    tmp_path, function_spec, version, fail_audit
):
    calls = []

    async def scenario():
        async def handler(request):
            payload = await request.json()
            calls.append(payload)
            assert payload["model"] == "uncatalogued-deployment"
            assert (await state.usage()).calls >= len(calls)
            if payload["response_format"]["type"] == "json_object":
                data = json.loads(payload["messages"][1]["content"])
                output = {
                    "examples": [
                        {
                            "group": f"independent-{data['batch']}-{i}",
                            "family": FAMILIES[i % len(FAMILIES)],
                            "input": {"text": f"Situation {data['batch'] * 10 + i}"},
                        }
                        for i in range(data["count"])
                    ]
                }
            else:
                if fail_audit:
                    return web.Response(status=429)
                output = {"duplicate_groups": []}
            return web.json_response(response(output))

        async with server(handler) as endpoint:
            target = LocalModel.model_validate(
                model(endpoint).model_dump() | {"context_length": 65536, "max_output_tokens": 8192}
            )
            provider = LocalProvider([target], policy(endpoint, allow_loopback_http=True))
            limits = RunLimits(
                max_calls=16, max_output_tokens=100000, max_seconds=60, max_concurrency=4
            )
            identity = digest({"spec": function_spec.model_dump(), "version": version})

            async def generate(state):
                transport = LocalTransport(provider, state)

                class Adapter:
                    async def call(self, model, payload, *, operation):
                        receipt = await transport.invoke(
                            model, payload, role="input_generation", operation_id=operation
                        )
                        return receipt.response.output

                async def progress(value):
                    assert value

                def request_bytes(payload):
                    wire = prepare_request(target, payload)
                    return len(canonical(wire).encode()) + 256 * len(wire["messages"])

                options = {}
                if version == "dataset-v6":
                    from seldon_compiler.generation_planning import build

                    options["generation_plan"] = build(
                        function_spec,
                        function_spec,
                        lambda payload: resolve(
                            payload,
                            target,
                            "bounded_8192",
                            body=lambda value, _: value,
                            estimator_for=lambda _: None,
                        ),
                    )
                return await generate_native(
                    function_spec,
                    20,
                    Adapter(),
                    progress,
                    run_id=identity,
                    resolve_model=lambda: target.id,
                    classify_failure=lambda error: "fatal",
                    request_bytes=request_bytes,
                    version=version,
                    **options,
                )

            async with LocalRunStore(tmp_path / "run", identity=identity, limits=limits) as state:
                if fail_audit:
                    with pytest.raises(ProviderCallError):
                        await generate(state)
                else:
                    rows = await generate(state)
                    assert len(rows) == len({input_identity(row["input"]) for row in rows}) == 20
                before = await state.usage()
                assert before.known_cost_usd is None  # No price becomes a fabricated zero.
                assert before.calls == len(calls)
                assert bool(before.unresolved_attempts) is fail_audit
            dispatches = len(calls)
            async with LocalRunStore(tmp_path / "run", identity=identity, limits=limits) as state:
                if fail_audit:
                    with pytest.raises(LocalStateError, match="unresolved_attempt"):
                        await generate(state)
                else:
                    assert await generate(state) == rows
                after = await state.usage()
                assert after.calls == before.calls
                assert after.output_tokens == before.output_tokens
                assert after.unresolved_attempts == before.unresolved_attempts
            assert len(calls) == dispatches

    asyncio.run(scenario())

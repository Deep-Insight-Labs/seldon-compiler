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
from seldon_compiler.local_provider import (
    LocalProvider,
    ProviderCallError,
    prepare_request,
)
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
                max_calls=16,
                max_output_tokens=100000,
                max_seconds=60,
                max_concurrency=4,
            )
            identity = digest({"spec": function_spec.model_dump(), "version": version})

            async def generate(state):
                transport = LocalTransport(provider, state)

                class Adapter:
                    async def call(self, model, payload, *, operation):
                        receipt = await transport.invoke(
                            model,
                            payload,
                            role="input_generation",
                            operation_id=operation,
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


@pytest.mark.parametrize("second_outlier", [False, True])
def test_v3_received_truncation_preserves_real_receipts_and_resume(
    tmp_path, function_spec, second_outlier
):
    from decimal import Decimal

    from test_budgeted_generation import resolver, training

    from seldon_compiler.generation_planning import build
    from seldon_compiler.preparation import _Calls, _generation_failure

    calls, reports = [], []
    plan = build(
        function_spec,
        training(function_spec, ["evidence " * 1700]),
        resolver,
        version="generation-plan-v3",
    )
    assert (plan["batch_size"], plan["output_tokens"]) == (3, 8192)
    truncated = {0, 1, 2, 79, 80} if second_outlier else {0, 1, 2, 79}

    async def scenario():
        async def handler(request):
            payload = await request.json()
            calls.append(payload)
            if "SELDON_GENERATE_GROUPS" in payload["messages"][0]["content"]:
                data = json.loads(payload["messages"][1]["content"])
                assert payload["max_tokens"] == 8192
                if data["batch"] in truncated:
                    return web.json_response(
                        {
                            "choices": [
                                {
                                    "message": {"content": '{"examples":['},
                                    "finish_reason": "length",
                                }
                            ],
                            "usage": {"prompt_tokens": 9, "completion_tokens": 8192},
                        }
                    )
                return web.json_response(
                    response(
                        {
                            "examples": [
                                {
                                    "group": "provider-batch-label",
                                    "family": FAMILIES[(data["batch"] + i) % 5],
                                    "input": {"text": f"Independent {data['batch']}-{i}"},
                                }
                                for i in range(data["count"])
                            ]
                        }
                    )
                )
            return web.json_response(response({"duplicate_groups": []}))

        async with server(handler) as endpoint:
            target = LocalModel.model_validate(
                model(endpoint).model_dump()
                | {
                    "context_length": 131072,
                    "max_output_tokens": 8192,
                    "prices": {
                        "input_per_million": "1",
                        "output_per_million": "2",
                        "currency": "USD",
                        "source": "offline fixture only",
                        "observed_at": "2026-12-01T00:00:00Z",
                    },
                }
            )
            provider = LocalProvider([target], policy(endpoint, allow_loopback_http=True))
            limits = RunLimits(
                max_calls=128,
                max_output_tokens=2000000,
                max_cost_usd=1,
                max_seconds=60,
                max_concurrency=4,
            )
            identity = digest({"plan": plan, "second_outlier": second_outlier})

            async def run(state):
                async def report(value):
                    reports.append(value)

                return await generate_native(
                    function_spec,
                    80,
                    _Calls(LocalTransport(provider, state), "input_generation"),
                    report,
                    run_id=identity,
                    resolve_model=lambda: target.id,
                    classify_failure=_generation_failure,
                    request_bytes=lambda payload: len(canonical(payload).encode()),
                    version="dataset-v6",
                    minimum_total=80,
                    generation_plan=plan,
                )

            async with LocalRunStore(
                tmp_path / "outlier", identity=identity, limits=limits
            ) as state:
                rows = await run(state)
                assert len(rows) == 80
                if second_outlier:
                    retained = next(r for r in reports if r.get("generated_attempts") == 92)
                    assert retained["examples"] == 81
                    assert retained["generation_singleton_replacements"] == 2
                before = await state.usage()
                assert before.calls == len(calls)
                assert before.unresolved_attempts == 0
                assert before.output_tokens >= len(truncated) * 8192
                expected = sum(
                    Decimal(9 + 2 * (8192 if index in truncated else 4)) / 1000000
                    for index in range(len(calls))
                )
                assert before.known_cost_usd == expected > 0
                assert before.accounted_cost_usd == before.known_cost_usd
                assert before.calls <= limits.max_calls
                dispatches = len(calls)
            async with LocalRunStore(
                tmp_path / "outlier", identity=identity, limits=limits
            ) as state:
                assert await run(state) == rows
                after = await state.usage()
                assert after.calls == before.calls
                assert after.known_cost_usd == before.known_cost_usd
                assert after.output_tokens == before.output_tokens
                assert after.unresolved_attempts == 0
            assert len(calls) == dispatches

    asyncio.run(scenario())

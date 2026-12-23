"""Opt-in local failure policies; defaults keep the reviewed stop-the-run behaviour."""

import asyncio
from decimal import Decimal

import pytest
from aiohttp import web
from provider_cases import model, payload, policy, response, server

from seldon_compiler.local_models import ModelPrices, NetworkPolicy
from seldon_compiler.local_provider import LocalProvider, ProviderCallError
from seldon_compiler.local_state import LocalRunStore, RunLimits
from seldon_compiler.local_transport import LocalTransport

PRICES = ModelPrices(
    input_per_million=1, output_per_million=2, source="operator", observed_at="2026-11-30T00:00:00Z"
)


def store(path):
    limits = RunLimits(max_calls=8, max_output_tokens=512, max_seconds=60, max_concurrency=2)
    return LocalRunStore(path / "run", identity="d" * 64, limits=limits)


def transport(endpoint, db, **network):
    target = model(endpoint, prices=PRICES)
    return LocalTransport(
        LocalProvider([target], policy(endpoint, allow_loopback_http=True, **network)), db
    )


async def call(t, n=0):
    return await t.invoke("custom", payload(), role="candidate", operation_id=f"execute:{n}")


def test_default_policies_do_not_change_configuration_identity():
    base = NetworkPolicy(allowed_origins=("https://example.com",))
    assert set(base.model_dump(mode="json")) == {
        "allowed_origins",
        "allowed_networks",
        "allow_loopback_http",
        "ca_file",
        "timeout_seconds",
        "response_max_bytes",
    }
    opted = NetworkPolicy(
        allowed_origins=("https://example.com",),
        received_error_policy="fail_row",
        usage_overrun_policy="record",
        connect_retries=2,
    ).model_dump(mode="json")
    assert opted["received_error_policy"] == "fail_row" and opted["connect_retries"] == 2
    with pytest.raises(ValueError):
        NetworkPolicy(allowed_origins=("https://example.com",), connect_retries=9)


def test_received_http_error_can_fail_the_row_and_keep_the_bound_charged(tmp_path):
    calls = []

    async def handler(request):
        calls.append(1)
        return web.json_response({"error": "no_available_provider"}, status=502)

    async def scenario():
        async with server(handler) as endpoint:
            async with store(tmp_path) as db:
                t = transport(endpoint, db, received_error_policy="fail_row")
                receipt = await call(t)
                assert receipt.response.error == "provider_http_failed"
                assert receipt.response.output is None and receipt.cost_usd is None
                usage = await db.usage()
                assert usage.unresolved_attempts == 0 and usage.stop_reason is None
                assert usage.accounted_cost_usd == receipt.cost_bound_usd > 0
                assert (await call(t)).replayed  # never resent
            async with store(tmp_path) as db:
                assert (
                    await call(transport(endpoint, db, received_error_policy="fail_row"))
                ).replayed
        assert len(calls) == 1

    asyncio.run(scenario())


def test_received_http_error_still_stops_by_default(tmp_path):
    async def handler(request):
        return web.Response(status=502)

    async def scenario():
        async with server(handler) as endpoint, store(tmp_path) as db:
            with pytest.raises(ProviderCallError):
                await call(transport(endpoint, db))
            assert (await db.usage()).unresolved_attempts == 1

    asyncio.run(scenario())


def test_usage_overrun_can_be_recorded_without_stopping(tmp_path):
    async def handler(request):
        return web.json_response(response(usage={"prompt_tokens": 9, "completion_tokens": 65}))

    async def scenario():
        async with server(handler) as endpoint, store(tmp_path) as db:
            t = transport(endpoint, db, usage_overrun_policy="record")
            receipt = await call(t)
            assert receipt.cost_usd == Decimal("0.000139")
            usage = await db.usage()
            assert usage.stop_reason is None and usage.output_tokens == 65
            await call(t, 1)  # the run continues

    asyncio.run(scenario())


def test_connection_failure_before_dispatch_is_retried_when_enabled(tmp_path, monkeypatch):
    import seldon_compiler.local_provider as local_provider

    original = local_provider.LocalProvider._invoke_once
    failures = []

    async def flaky(self, *args, **kwargs):
        if not failures:
            failures.append(1)
            raise ProviderCallError("provider_connection_failed", dispatched=False)
        return await original(self, *args, **kwargs)

    monkeypatch.setattr(local_provider.LocalProvider, "_invoke_once", flaky)
    monkeypatch.setattr(local_provider, "CONNECT_RETRY_SECONDS", 0)

    async def handler(request):
        return web.json_response(response())

    async def scenario():
        async with server(handler) as endpoint, store(tmp_path) as db:
            receipt = await call(transport(endpoint, db, connect_retries=1))
            assert receipt.response.error is None and failures == [1]

    asyncio.run(scenario())

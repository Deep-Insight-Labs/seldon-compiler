"""Real HTTP → durable admission → settlement → restart; no paid provider calls."""

import asyncio
import contextvars
import threading
from decimal import Decimal

import pytest
from aiohttp import web
from provider_cases import model, payload, policy, response, server

from seldon_compiler.local_models import ModelPrices, SecretReference
from seldon_compiler.local_provider import LocalProvider, ProviderCallError
from seldon_compiler.local_state import LocalRunStore, LocalStateError, RunLimits
from seldon_compiler.local_transport import LocalTransport


def limits(**changes):
    return RunLimits(
        **{
            "max_calls": 4,
            "max_output_tokens": 256,
            "max_seconds": 60,
            "max_concurrency": 2,
        }
        | changes
    )


def state(path, **changes):
    return LocalRunStore(path / "run", identity="a" * 64, limits=limits(**changes))


def provider(endpoint, *, priced=True, **changes):
    prices = (
        ModelPrices(
            input_per_million=1,
            output_per_million=2,
            source="operator",
            observed_at="2026-11-30T00:00:00Z",
        )
        if priced
        else None
    )
    return LocalProvider(
        [model(endpoint, prices=prices, **changes)],
        policy(endpoint, allow_loopback_http=True),
    )


async def invoke(transport, **changes):
    return await transport.invoke(
        "custom", payload(**changes), role="reference", operation_id="reference:0"
    )


def test_real_dispatch_commits_before_io_then_replays_without_spend(tmp_path):
    calls = []

    async def scenario():
        async with state(tmp_path) as db:

            async def handler(request):
                calls.append(await request.json())
                # The real request boundary observes durable exposure before responding.
                usage = await db.usage()
                assert usage.calls == 1 and usage.output_tokens == 64
                assert usage.known_cost_usd is None
                return web.json_response(response())

            async with server(handler) as endpoint:
                config = provider(endpoint)
                transport = LocalTransport(config, db)
                first = await invoke(transport)
                assert not first.replayed
                assert first.response.output == {"label": "positive"}
                assert first.cost_usd == Decimal("0.000017")
                assert (await invoke(transport)).replayed
                with pytest.raises(LocalStateError, match="operation_identity_mismatch"):
                    await invoke(transport, temperature=0.2)
                assert (await db.usage()).known_cost_usd == first.cost_usd
        async with state(tmp_path) as db:
            replay = await invoke(LocalTransport(config, db))
            assert replay.replayed and replay.response == first.response
            assert (await db.usage()).calls == 1
        assert len(calls) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("failure", ["invalid_json", "schema", "refusal", "length"])
@pytest.mark.parametrize("known_usage", [True, False])
def test_failed_answer_settles_usage_and_replays_without_resending(tmp_path, failure, known_usage):
    calls = []

    async def scenario():
        raw = response()
        choice = raw["choices"][0]
        if failure == "invalid_json":
            choice["message"]["content"] = "not JSON"
        elif failure == "schema":
            choice["message"]["content"] = '{"wrong":true}'
        elif failure == "refusal":
            choice["message"]["refusal"] = "declined"
        else:
            choice["finish_reason"] = "length"
        if not known_usage:
            raw.pop("usage")

        async def handler(request):
            calls.append(await request.json())
            return web.json_response(raw)

        requested = {
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "answer",
                    "schema": {
                        "type": "object",
                        "properties": {"label": {"type": "string"}},
                        "required": ["label"],
                        "additionalProperties": False,
                    },
                },
            }
        }
        async with server(handler) as endpoint:
            config = provider(endpoint)
            async with state(tmp_path) as db:
                first = await invoke(LocalTransport(config, db), **requested)
                expected = {
                    "refusal": "provider_refusal",
                    "length": "provider_output_truncated",
                }.get(failure, "invalid_provider_output")
                assert first.response.error == expected and first.response.output is None
                assert first.cost_usd == (Decimal("0.000017") if known_usage else None)
                usage = await db.usage()
                assert usage.accounted_cost_usd == (
                    Decimal("0.000017") if known_usage else Decimal("0.00832")
                )
            async with state(tmp_path) as db:
                replay = await invoke(LocalTransport(config, db), **requested)
                assert replay.replayed and replay.response == first.response
                assert (await db.usage()).calls == 1
        assert len(calls) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["http_error", "drop", "cancel"])
def test_ambiguous_dispatch_retains_exposure_and_blocks_restart(tmp_path, mode):
    calls = []

    async def scenario():
        received = asyncio.Event()
        release = asyncio.Event()

        async def handler(request):
            calls.append(await request.json())
            received.set()
            if mode == "http_error":
                return web.Response(status=429)
            if mode == "drop":
                request.transport.close()
                return web.Response()
            await release.wait()
            return web.json_response(response())

        async with server(handler) as endpoint:
            config = provider(endpoint)
            async with state(tmp_path) as db:
                task = asyncio.create_task(invoke(LocalTransport(config, db)))
                await asyncio.wait_for(received.wait(), 2)
                if mode == "cancel":
                    task.cancel()
                try:
                    with pytest.raises(
                        asyncio.CancelledError if mode == "cancel" else ProviderCallError
                    ):
                        await task
                finally:
                    release.set()
                usage = await db.usage()
                assert usage.unresolved_attempts == 1
                assert usage.known_cost_usd is None
                assert usage.accounted_cost_usd == Decimal("0.00832")
                assert usage.output_tokens == 64
            async with state(tmp_path) as db:
                with pytest.raises(LocalStateError, match="unresolved_attempt"):
                    await invoke(LocalTransport(config, db))
            assert len(calls) == 1

    asyncio.run(scenario())


def test_definite_no_dispatch_releases_holds_without_retry(tmp_path, monkeypatch):
    monkeypatch.delenv("MISSING_LOCAL_KEY", raising=False)

    async def scenario():
        config = provider(
            "http://127.0.0.1:1/v1/chat/completions",
            credential=SecretReference(env="MISSING_LOCAL_KEY"),
        )
        async with state(tmp_path) as db:
            transport = LocalTransport(config, db)
            with pytest.raises(ProviderCallError, match="credential_unavailable"):
                await invoke(transport)
            usage = await db.usage()
            assert usage.calls == 1 and usage.output_tokens == 0
            assert usage.accounted_cost_usd == 0 and usage.unresolved_attempts == 0
            with pytest.raises(LocalStateError, match="operation_not_sent"):
                await invoke(transport)

    asyncio.run(scenario())


@pytest.mark.parametrize("priced", [False, True])
def test_missing_usage_never_becomes_free(tmp_path, priced):
    async def handler(request):
        return web.json_response(response(usage={}))

    async def scenario():
        async with server(handler) as endpoint, state(tmp_path) as db:
            receipt = await invoke(LocalTransport(provider(endpoint, priced=priced), db))
            assert receipt.cost_usd is None
            usage = await db.usage()
            assert usage.output_tokens == 64 and usage.known_cost_usd is None
            assert usage.accounted_cost_usd == (Decimal("0.00832") if priced else None)

    asyncio.run(scenario())


def test_money_limit_requires_prices_before_dispatch(tmp_path):
    async def scenario():
        async with state(tmp_path, max_cost_usd=1) as db:
            transport = LocalTransport(
                provider("http://127.0.0.1:1/v1/chat/completions", priced=False), db
            )
            with pytest.raises(LocalStateError, match="price_required"):
                await invoke(transport)
            assert (await db.usage()).calls == 0

    asyncio.run(scenario())


def test_actual_usage_overrun_is_persisted_before_stopping(tmp_path):
    async def handler(request):
        return web.json_response(response(usage={"prompt_tokens": 9, "completion_tokens": 65}))

    async def scenario():
        async with server(handler) as endpoint, state(tmp_path) as db:
            transport = LocalTransport(provider(endpoint), db)
            with pytest.raises(LocalStateError, match="usage_bound_exceeded"):
                await invoke(transport)
            usage = await db.usage()
            assert usage.output_tokens == 65 and usage.known_cost_usd == Decimal("0.000139")
            assert usage.stop_reason == "usage_bound_exceeded"
            assert (await invoke(transport)).replayed
            with pytest.raises(LocalStateError, match="usage_bound_exceeded"):
                await transport.invoke(
                    "custom", payload(), role="reference", operation_id="reference:1"
                )

    asyncio.run(scenario())


def test_run_deadline_cancels_http_and_preserves_unknown_charge(tmp_path):
    async def scenario():
        release = asyncio.Event()
        received = asyncio.Event()

        async def handler(request):
            received.set()
            await release.wait()
            return web.json_response(response())

        async with server(handler) as endpoint, state(tmp_path, max_seconds=0.5) as db:
            task = asyncio.create_task(invoke(LocalTransport(provider(endpoint), db)))
            try:
                await asyncio.wait_for(received.wait(), 2)
                with pytest.raises(TimeoutError):
                    await asyncio.wait_for(task, 2)
            finally:
                release.set()
            usage = await db.usage()
            assert usage.unresolved_attempts == 1 and usage.accounted_cost_usd > 0
            assert usage.remaining_seconds == 0 and usage.stop_reason == "time_limit"

    asyncio.run(scenario())


def test_reflected_credentials_never_reach_persisted_receipt(tmp_path, monkeypatch):
    secret = 'customer"secret\\value'
    monkeypatch.setenv("LOCAL_REFLECTION_KEY", secret)

    async def handler(request):
        assert request.headers["Authorization"] == "Bearer " + secret
        return web.json_response(response({"leak": secret}))

    async def scenario():
        async with server(handler) as endpoint, state(tmp_path) as db:
            transport = LocalTransport(
                provider(endpoint, credential=SecretReference(env="LOCAL_REFLECTION_KEY")),
                db,
            )
            with pytest.raises(ProviderCallError, match="provider_response_rejected"):
                await invoke(transport)
            assert (await db.usage()).unresolved_attempts == 1
        assert secret.encode() not in (tmp_path / "run/state.sqlite3").read_bytes()

    asyncio.run(scenario())


def test_cancelled_duplicate_claim_cannot_release_live_dispatch(tmp_path, monkeypatch):
    caller = contextvars.ContextVar("transport_test_caller")
    loser_claim_started, release_loser = threading.Event(), threading.Event()
    calls = []

    async def scenario():
        first_reserved = asyncio.Event()
        both_reserved = asyncio.Event()
        received = asyncio.Event()
        release_http = asyncio.Event()

        async def handler(request):
            calls.append(await request.json())
            received.set()
            await release_http.wait()
            return web.json_response(response())

        async with server(handler) as endpoint, state(tmp_path) as db:
            original_reserve, transaction = db.reserve, db._transaction

            async def synchronized_reserve(*args, **kwargs):
                attempt = await original_reserve(*args, **kwargs)
                if caller.get() == "winner":
                    first_reserved.set()
                    await both_reserved.wait()
                else:
                    both_reserved.set()
                    await received.wait()
                return attempt

            def delayed_losing_claim(function, *args):
                if function.__name__ == "sent" and caller.get() == "loser":
                    loser_claim_started.set()
                    if not release_loser.wait(5):
                        raise AssertionError("test did not release losing claim")
                return transaction(function, *args)

            monkeypatch.setattr(db, "reserve", synchronized_reserve)
            monkeypatch.setattr(db, "_transaction", delayed_losing_claim)
            transport = LocalTransport(provider(endpoint), db)

            async def named_invoke(name):
                caller.set(name)
                return await invoke(transport)

            winner = asyncio.create_task(named_invoke("winner"))
            loser = None
            try:
                await asyncio.wait_for(first_reserved.wait(), 2)
                loser = asyncio.create_task(named_invoke("loser"))
                assert await asyncio.to_thread(loser_claim_started.wait, 5)
                loser.cancel()
                await asyncio.sleep(0)
                release_loser.set()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(loser, 2)
                usage = await db.usage()
                assert usage.output_tokens == 64
                assert usage.accounted_cost_usd == Decimal("0.00832")
                assert usage.known_cost_usd is None
                release_http.set()
                receipt = await asyncio.wait_for(winner, 2)
                assert receipt.cost_usd == Decimal("0.000017")
                assert (await db.usage()).known_cost_usd == receipt.cost_usd
                assert len(calls) == 1
            finally:
                release_loser.set()
                release_http.set()
                await asyncio.gather(
                    *(task for task in (winner, loser) if task is not None),
                    return_exceptions=True,
                )

    asyncio.run(scenario())


def test_delayed_dispatch_commit_cannot_restart_expired_deadline(tmp_path, monkeypatch):
    calls = []

    async def handler(request):
        calls.append(await request.json())
        return web.json_response(response())

    async def scenario():
        async with server(handler) as endpoint, state(tmp_path, max_seconds=0.25) as db:
            mark_sent = db.mark_sent

            async def delayed_return(operation_id):
                await mark_sent(operation_id)
                # Admission committed while time remained; returning it does not
                # grant the provider a new copy of the earlier time allowance.
                await asyncio.sleep(0.35)

            monkeypatch.setattr(db, "mark_sent", delayed_return)
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(invoke(LocalTransport(provider(endpoint), db)), 2)
            assert calls == []
            usage = await db.usage()
            assert usage.output_tokens == 0
            assert usage.accounted_cost_usd == 0
            assert usage.unresolved_attempts == 0
            assert usage.stop_reason == "time_limit"

    asyncio.run(scenario())


def test_receipt_persistence_failure_blocks_more_dispatch(tmp_path, monkeypatch):
    calls = []

    async def handler(request):
        calls.append(await request.json())
        return web.json_response(response())

    async def scenario():
        async with server(handler) as endpoint, state(tmp_path) as db:
            transport = LocalTransport(provider(endpoint), db)

            async def reject_receipt(*args, **kwargs):
                raise LocalStateError("state_value_too_large")

            monkeypatch.setattr(db, "complete", reject_receipt)
            with pytest.raises(LocalStateError, match="state_value_too_large"):
                await invoke(transport)
            assert (await db.usage()).unresolved_attempts == 1
            with pytest.raises(LocalStateError, match="unresolved_attempt"):
                await transport.invoke(
                    "custom", payload(), role="candidate", operation_id="candidate:1"
                )
            assert len(calls) == 1

    asyncio.run(scenario())


def test_cancelled_receipt_commit_preserves_completed_evidence(tmp_path, monkeypatch):
    async def handler(request):
        return web.json_response(response())

    async def scenario():
        async with server(handler) as endpoint, state(tmp_path) as db:
            transport = LocalTransport(provider(endpoint), db)
            original = db.complete

            async def commit_then_cancel(*args, **kwargs):
                await original(*args, **kwargs)
                raise asyncio.CancelledError

            monkeypatch.setattr(db, "complete", commit_then_cancel)
            with pytest.raises(asyncio.CancelledError):
                await invoke(transport)
            assert (await db.usage()).unresolved_attempts == 0
            assert (await invoke(transport)).replayed

    asyncio.run(scenario())


def test_transport_respects_pool_cutoff_and_confirmation_can_dispatch(tmp_path):
    from seldon_compiler.local_state import ResourceReserve

    calls = []

    async def handler(request):
        calls.append(await request.json())
        return web.json_response(response())

    async def scenario():
        async with server(handler) as endpoint, state(tmp_path, max_calls=1) as db:
            await db.protect("confirmation", ResourceReserve(calls=1, output_tokens=64))
            transport = LocalTransport(provider(endpoint, priced=False), db)
            with pytest.raises(LocalStateError, match="call_limit"):
                await transport.invoke("custom", payload(), role="candidate", operation_id="search")
            assert calls == []
            receipt = await transport.invoke(
                "custom",
                payload(),
                role="candidate",
                operation_id="confirm",
                pool="confirmation",
            )
            assert receipt.response.output == {"label": "positive"}
            assert receipt.cost_usd is None
            assert len(calls) == 1
            with pytest.raises(LocalStateError, match="call_limit"):
                await transport.invoke(
                    "custom",
                    payload(),
                    role="candidate",
                    operation_id="confirm:next",
                    pool="confirmation",
                )
            assert len(calls) == 1

    asyncio.run(scenario())


def test_repeated_cancel_waits_for_uncertain_settlement_and_blocks_replay(tmp_path, monkeypatch):
    calls = []

    async def scenario():
        received, release_http = asyncio.Event(), asyncio.Event()
        settling, release_settlement = asyncio.Event(), asyncio.Event()

        async def handler(request):
            calls.append(await request.json())
            received.set()
            await release_http.wait()
            return web.json_response(response())

        async with server(handler) as endpoint:
            config = provider(endpoint)
            async with state(tmp_path) as db:
                original = db.mark_uncertain

                async def blocked_settlement(operation):
                    settling.set()
                    await release_settlement.wait()
                    await original(operation)

                monkeypatch.setattr(db, "mark_uncertain", blocked_settlement)
                task = asyncio.create_task(invoke(LocalTransport(config, db)))
                try:
                    await asyncio.wait_for(received.wait(), 2)
                    task.cancel()
                    await asyncio.wait_for(settling.wait(), 2)
                    task.cancel()
                    await asyncio.sleep(0)
                    assert not task.done()
                    task.cancel()
                    await asyncio.sleep(0)
                    assert not task.done()
                finally:
                    release_settlement.set()
                    release_http.set()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, 2)
                usage = await db.usage()
                assert usage.unresolved_attempts == 1
                assert usage.accounted_cost_usd == Decimal("0.00832")
            async with state(tmp_path) as db:
                with pytest.raises(LocalStateError, match="unresolved_attempt"):
                    await invoke(LocalTransport(config, db))
            assert len(calls) == 1

    asyncio.run(scenario())

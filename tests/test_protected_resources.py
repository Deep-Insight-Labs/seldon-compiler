"""Confirmation resources survive restarts and cannot be consumed by search."""

import asyncio
from decimal import Decimal

import pytest

from seldon_compiler.local_state import (
    LocalRunStore,
    LocalStateError,
    ResourceReserve,
    RunLimits,
)


def store(path, *, clock=lambda: 100, priced=True):
    return LocalRunStore(
        path,
        identity="a" * 64,
        clock=clock,
        limits=RunLimits(
            max_calls=4,
            max_output_tokens=40,
            max_seconds=60,
            max_concurrency=4,
            max_cost_usd=Decimal("4") if priced else None,
        ),
    )


def reserve(db, operation, *, pool=None, priced=True):
    return db.reserve(
        operation,
        role="candidate",
        model="custom",
        request_digest="b" * 64,
        max_output_tokens=10,
        cost_bound_usd=Decimal("1") if priced else None,
        pool=pool,
    )


@pytest.mark.parametrize("priced", [False, True])
def test_search_cannot_consume_confirmation_and_restart_does_not_refill(tmp_path, priced):
    allocation = ResourceReserve(
        calls=2, output_tokens=20, cost_usd=Decimal("2") if priced else None, seconds=10
    )

    async def scenario():
        async with store(tmp_path, priced=priced) as db:
            await db.protect("confirmation", allocation)
            await reserve(db, "search:0", priced=priced)
            await reserve(db, "search:1", priced=priced)
            with pytest.raises(LocalStateError, match="call_limit"):
                await reserve(db, "search:2", priced=priced)
            await reserve(db, "confirm:0", pool="confirmation", priced=priced)
            await db.mark_sent("confirm:0")
            await db.complete(
                "confirm:0", output={}, output_tokens=4, cost_usd=Decimal("0.5") if priced else None
            )
        async with store(tmp_path, priced=priced) as db:
            await db.protect("confirmation", allocation)
            remaining = await db.available(pool="confirmation")
            assert remaining.calls == 1 and remaining.output_tokens == 16
            assert remaining.cost_usd == (Decimal("1.5") if priced else None)
            assert (
                await reserve(db, "confirm:0", pool="confirmation", priced=priced)
            ).state == "completed"
            with pytest.raises(LocalStateError, match="operation_identity_mismatch"):
                await reserve(db, "confirm:0", priced=priced)
            await reserve(db, "confirm:1", pool="confirmation", priced=priced)
            with pytest.raises(LocalStateError, match="call_limit"):
                await reserve(db, "confirm:2", pool="confirmation", priced=priced)

    asyncio.run(scenario())


def test_protection_is_atomic_immutable_and_release_does_not_resurrect(tmp_path):
    async def scenario():
        async with store(tmp_path) as db:
            allocation = ResourceReserve(calls=3, output_tokens=30, cost_usd=3)
            outcomes = await asyncio.gather(
                db.protect("confirmation", allocation),
                db.protect("timing", allocation),
                return_exceptions=True,
            )
            assert sum(isinstance(v, LocalStateError) for v in outcomes) == 1
            winner = "confirmation" if not isinstance(outcomes[0], Exception) else "timing"
            with pytest.raises(LocalStateError, match="reserve_identity_mismatch"):
                await db.protect(winner, ResourceReserve(calls=1, output_tokens=10, cost_usd=1))
            await reserve(db, "one", pool=winner)
            with pytest.raises(LocalStateError, match="reserve_in_use"):
                await db.release(winner)
            await db.not_sent("one")
            await db.release(winner)
            await db.protect(winner, allocation)  # Replay cannot recreate released authority.
            assert (await db.available()).calls == 3
            with pytest.raises(LocalStateError, match="reserve_released"):
                await reserve(db, "two", pool=winner)

    asyncio.run(scenario())


def test_reserved_wall_time_and_uncertain_charge_remain_protected(tmp_path):
    now = [100]

    async def scenario():
        async with store(tmp_path, clock=lambda: now[0]) as db:
            await db.protect(
                "confirmation", ResourceReserve(calls=2, output_tokens=20, cost_usd=2, seconds=15)
            )
            now[0] = 148
            assert (await db.available()).seconds == 0
            with pytest.raises(LocalStateError, match="protected_time_limit"):
                await reserve(db, "search")
            await reserve(db, "confirm", pool="confirmation")
            await db.mark_sent("confirm")
        async with store(tmp_path, clock=lambda: now[0]) as db:
            assert (await db.usage()).unresolved_attempts == 1
            with pytest.raises(LocalStateError, match="reserve_in_use"):
                await db.release("confirmation")
            with pytest.raises(LocalStateError, match="unresolved_attempt"):
                await reserve(db, "new", pool="confirmation")

    asyncio.run(scenario())


def test_v1_upgrade_preserves_deadline_checkpoint_and_sent_exposure(tmp_path):
    import sqlite3

    async def scenario():
        async with store(tmp_path) as db:
            await reserve(db, "sent-before-upgrade")
            await db.mark_sent("sent-before-upgrade")
            await db.checkpoint("shortlist", {"plans": ["opaque-plan"]})
        # Reproduce the previous writer's schema without pool tables. Existing
        # records come from the real producer so migration cannot hide lost data.
        with sqlite3.connect(tmp_path / "state.sqlite3") as previous:
            previous.execute("UPDATE run SET version=1")
            previous.execute("DROP TABLE reserves")
            previous.execute("DROP TABLE attempt_pools")
            deadline = previous.execute("SELECT deadline FROM run").fetchone()[0]
        for _ in range(2):
            async with store(tmp_path) as db:
                usage = await db.usage()
                assert usage.calls == 1 and usage.output_tokens == 10
                assert usage.accounted_cost_usd == Decimal("1")
                assert usage.unresolved_attempts == 1
                assert await db.checkpoint("shortlist") == {"plans": ["opaque-plan"]}
                with pytest.raises(LocalStateError, match="unresolved_attempt"):
                    await reserve(db, "sent-before-upgrade")
        with sqlite3.connect(tmp_path / "state.sqlite3") as upgraded:
            assert upgraded.execute("SELECT version,deadline FROM run").fetchone() == (2, deadline)

    asyncio.run(scenario())

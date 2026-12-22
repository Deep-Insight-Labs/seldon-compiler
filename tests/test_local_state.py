"""Real SQLite boundaries for bounded, resumable local provider attempts."""

import asyncio
from decimal import Decimal

import pytest

from seldon_compiler.local_state import LocalRunStore, LocalStateError, RunLimits


def limits(**changes):
    return RunLimits(
        max_calls=3, max_output_tokens=30, max_seconds=60, max_concurrency=2
    ).model_copy(update=changes)


def store(path, **kwargs):
    return LocalRunStore(path, identity="a" * 64, limits=limits(), **kwargs)


def reserve(db, operation="reference:0", **kwargs):
    return db.reserve(
        operation,
        role="reference",
        model="customer-model",
        max_output_tokens=10,
        request_digest=kwargs.pop("request_digest", "c" * 64),
        **kwargs,
    )


def test_completed_attempt_and_checkpoint_survive_restart_without_new_spend(tmp_path):
    async def scenario():
        async with store(tmp_path) as db:
            await reserve(db, cost_bound_usd=Decimal("0.2"))
            await db.mark_sent("reference:0")
            await db.complete(
                "reference:0", output={"answer": "yes"}, output_tokens=4, cost_usd=Decimal("0.03")
            )
            assert await db.checkpoint("round", {"candidate": "opaque-plan"}) == {
                "candidate": "opaque-plan"
            }
            assert await db.checkpoint("round", {"candidate": "later-plan"}) == {
                "candidate": "opaque-plan"
            }
        async with store(tmp_path) as db:
            attempt = await reserve(db, cost_bound_usd=Decimal("0.2"))
            assert attempt.state == "completed" and attempt.output == {"answer": "yes"}
            usage = await db.usage()
            assert usage.calls == 1 and usage.output_tokens == 4
            assert usage.known_cost_usd == Decimal("0.03")
            assert await db.checkpoint("round") == {"candidate": "opaque-plan"}

    asyncio.run(scenario())


def test_database_failure_stops_new_admission_but_keeps_receipt_settlement(tmp_path):
    async def scenario():
        async with store(tmp_path) as db:
            await reserve(db)
            await db.mark_sent("reference:0")
            with pytest.raises(LocalStateError, match="local_state_unavailable"):
                await db._call(lambda: db._db.execute("SELECT * FROM missing_state_table"))
            await db.complete("reference:0", output={}, output_tokens=2, cost_usd=None)
            with pytest.raises(LocalStateError, match="local_state_unavailable"):
                await reserve(db, "candidate:1")
            assert (await reserve(db)).state == "completed"

    asyncio.run(scenario())


def test_sent_unknown_on_restart_retains_exposure_and_blocks_new_work(tmp_path):
    async def scenario():
        async with store(tmp_path) as db:
            await reserve(db, cost_bound_usd=Decimal("0.2"))
            await db.mark_sent("reference:0")
        async with store(tmp_path) as db:
            usage = await db.usage()
            assert usage.calls == 1 and usage.output_tokens == 10
            assert usage.unresolved_attempts == 1
            assert usage.known_cost_usd is None
            assert usage.accounted_cost_usd == Decimal("0.2")
            for operation in ["reference:0", "reference:1"]:
                with pytest.raises(LocalStateError, match="unresolved_attempt"):
                    await reserve(db, operation, cost_bound_usd=Decimal("0.2"))

    asyncio.run(scenario())


def test_reserved_before_send_can_resume_but_cannot_be_sent_twice(tmp_path):
    async def scenario():
        async with store(tmp_path) as db:
            await reserve(db)
        async with store(tmp_path) as db:
            assert (await reserve(db)).state == "reserved"
            assert (await db.usage()).calls == 1
            await db.mark_sent("reference:0")
            with pytest.raises(LocalStateError, match="attempt_already_sent"):
                await db.mark_sent("reference:0")

    asyncio.run(scenario())


def test_concurrent_reservations_cannot_exceed_shared_limits(tmp_path):
    async def scenario():
        async with store(tmp_path) as db:
            results = await asyncio.gather(
                *(reserve(db, f"candidate:{i}") for i in range(8)), return_exceptions=True
            )
            assert sum(not isinstance(item, Exception) for item in results) == 2
            assert (await db.usage()).calls == 2
            assert all(
                str(item) == "concurrency_limit" for item in results if isinstance(item, Exception)
            )

    asyncio.run(scenario())


def test_unknown_price_stays_unknown_and_unknown_usage_holds_full_bound(tmp_path):
    async def scenario():
        async with store(tmp_path) as db:
            await reserve(db)
            await db.mark_sent("reference:0")
            await db.complete(
                "reference:0", output={"answer": "yes"}, output_tokens=None, cost_usd=None
            )
            usage = await db.usage()
            assert usage.known_cost_usd is None and usage.accounted_cost_usd is None
            assert usage.output_tokens == 10 and usage.unresolved_attempts == 0

    asyncio.run(scenario())


def test_monetary_budget_requires_known_bounds_and_counts_cumulative_holds(tmp_path):
    async def scenario():
        async with LocalRunStore(
            tmp_path, identity="a" * 64, limits=limits(max_cost_usd=Decimal("0.3"))
        ) as db:
            with pytest.raises(LocalStateError, match="price_required"):
                await reserve(db)
            await reserve(db, cost_bound_usd=Decimal("0.2"))
            with pytest.raises(LocalStateError, match="cost_limit"):
                await reserve(db, "candidate:1", cost_bound_usd=Decimal("0.2"))
            assert (await db.usage()).calls == 1

    asyncio.run(scenario())


def test_usage_bound_breach_is_persisted_before_stopping(tmp_path):
    async def scenario():
        async with store(tmp_path) as db:
            await reserve(db, cost_bound_usd=Decimal("0.2"))
            await db.mark_sent("reference:0")
            with pytest.raises(LocalStateError, match="usage_bound_exceeded"):
                await db.complete(
                    "reference:0",
                    output={"answer": "yes"},
                    output_tokens=12,
                    cost_usd=Decimal("0.4"),
                )
            usage = await db.usage()
            assert usage.output_tokens == 12 and usage.known_cost_usd == Decimal("0.4")
        async with store(tmp_path) as db:
            with pytest.raises(LocalStateError, match="usage_bound_exceeded"):
                await reserve(db, "candidate:1")

    asyncio.run(scenario())


def test_limits_and_deadline_do_not_reset_on_restart(tmp_path):
    clock = [100.0]

    async def scenario():
        async with store(tmp_path, clock=lambda: clock[0]) as db:
            await reserve(db)
        clock[0] = 161
        async with store(tmp_path, clock=lambda: clock[0]) as db:
            assert (await db.usage()).remaining_seconds == 0
            with pytest.raises(LocalStateError, match="time_limit"):
                await db.mark_sent("reference:0")
        with pytest.raises(LocalStateError, match="run_identity_mismatch"):
            async with LocalRunStore(tmp_path, identity="a" * 64, limits=limits(max_calls=10)):
                pass

    asyncio.run(scenario())


def test_single_writer_and_changed_operation_identity_fail_closed(tmp_path):
    async def scenario():
        async with store(tmp_path) as db:
            with pytest.raises(LocalStateError, match="run_locked"):
                async with store(tmp_path):
                    pass
            await reserve(db)
            with pytest.raises(LocalStateError, match="operation_identity_mismatch"):
                await db.reserve(
                    "reference:0",
                    role="judge",
                    model="customer-model",
                    max_output_tokens=10,
                    request_digest="c" * 64,
                )
        with pytest.raises(LocalStateError, match="run_identity_mismatch"):
            async with LocalRunStore(tmp_path, identity="b" * 64, limits=limits()):
                pass

    asyncio.run(scenario())


def test_settlement_is_idempotent_but_conflicting_receipts_are_rejected(tmp_path):
    async def scenario():
        async with store(tmp_path) as db:
            await reserve(db)
            await db.mark_sent("reference:0")
            receipt = dict(output={"answer": "yes"}, output_tokens=3, cost_usd=None)
            await db.complete("reference:0", **receipt)
            await db.complete("reference:0", **receipt)
            with pytest.raises(LocalStateError, match="receipt_conflict"):
                await db.complete("reference:0", **{**receipt, "output_tokens": 4})
            assert (await db.usage()).output_tokens == 3

    asyncio.run(scenario())


def test_changed_payload_cannot_reuse_an_existing_operation(tmp_path):
    async def scenario():
        async with store(tmp_path) as db:
            await reserve(db)
            with pytest.raises(LocalStateError, match="operation_identity_mismatch"):
                await reserve(db, request_digest="d" * 64)

    asyncio.run(scenario())


def test_nested_entry_does_not_release_the_existing_writer(tmp_path):
    async def scenario():
        db = store(tmp_path)
        async with db:
            with pytest.raises(LocalStateError, match="run_already_open"):
                async with db:
                    pass
            assert (await db.usage()).calls == 0
            with pytest.raises(LocalStateError, match="run_locked"):
                async with store(tmp_path):
                    pass

    asyncio.run(scenario())


def test_wall_clock_rollback_cannot_replenish_budget(tmp_path):
    clock = [100.0]

    async def scenario():
        async with store(tmp_path, clock=lambda: clock[0]) as db:
            clock[0] = 110
            assert (await db.usage()).remaining_seconds <= 50
            clock[0] = 105
            assert (await db.usage()).remaining_seconds == 0
            assert (await db.usage()).stop_reason == "clock_rollback"
            with pytest.raises(LocalStateError, match="clock_rollback"):
                await reserve(db)
        async with store(tmp_path, clock=lambda: clock[0]) as db:
            assert (await db.usage()).stop_reason == "clock_rollback"
            with pytest.raises(LocalStateError, match="clock_rollback"):
                await reserve(db)

    asyncio.run(scenario())


def test_rejected_time_admission_stays_exhausted_and_accepts_late_settlement(tmp_path):
    clock = [100.0]

    async def scenario():
        async with store(tmp_path, clock=lambda: clock[0]) as db:
            await reserve(db, cost_bound_usd=Decimal("0.2"))
            await db.mark_sent("reference:0")
            clock[0] = 161
            with pytest.raises(LocalStateError, match="time_limit"):
                await reserve(db, "candidate:1", cost_bound_usd=Decimal("0.2"))
            assert (await db.usage()).stop_reason == "time_limit"
            await db.complete(
                "reference:0", output={"answer": "yes"}, output_tokens=3, cost_usd=Decimal("0.03")
            )
            receipt = await reserve(db, cost_bound_usd=Decimal("0.2"))
            assert receipt.state == "completed" and receipt.output == {"answer": "yes"}
            assert (await db.usage()).known_cost_usd == Decimal("0.03")
        clock[0] = 120
        async with store(tmp_path, clock=lambda: clock[0]) as db:
            assert (await db.usage()).remaining_seconds == 0
            assert (await db.usage()).stop_reason == "time_limit"
            with pytest.raises(LocalStateError, match="time_limit"):
                await reserve(db, "candidate:2")
        clock[0] = 170
        async with store(tmp_path, clock=lambda: clock[0]) as db:
            assert (await reserve(db, cost_bound_usd=Decimal("0.2"))).state == "completed"
            with pytest.raises(LocalStateError, match="time_limit"):
                await reserve(db, "candidate:2")

    asyncio.run(scenario())


def test_failed_concurrency_admission_cannot_erase_observed_clock_progress(tmp_path):
    clock = [100.0]

    async def scenario():
        async with store(tmp_path, clock=lambda: clock[0]) as db:
            await reserve(db, "candidate:0")
            await reserve(db, "candidate:1")
            clock[0] = 110
            with pytest.raises(LocalStateError, match="concurrency_limit"):
                await reserve(db, "candidate:2")
        clock[0] = 105
        async with store(tmp_path, clock=lambda: clock[0]) as db:
            assert (await db.usage()).stop_reason == "clock_rollback"
            with pytest.raises(LocalStateError, match="clock_rollback"):
                await reserve(db, "candidate:2")

    asyncio.run(scenario())


def test_clock_rollback_remains_stopped_after_clock_catches_up(tmp_path):
    clock = [100.0]

    async def scenario():
        async with store(tmp_path, clock=lambda: clock[0]) as db:
            clock[0] = 110
            await db.usage()
            clock[0] = 105
            assert (await db.usage()).stop_reason == "clock_rollback"
        clock[0] = 115
        async with store(tmp_path, clock=lambda: clock[0]) as db:
            with pytest.raises(LocalStateError, match="clock_rollback"):
                await reserve(db)

    asyncio.run(scenario())


def test_matching_completed_receipt_is_readable_while_another_attempt_is_uncertain(tmp_path):
    async def scenario():
        async with store(tmp_path) as db:
            await reserve(db)
            await db.mark_sent("reference:0")
            await db.complete("reference:0", output="retained", output_tokens=2, cost_usd=None)
            await reserve(db, "candidate:1")
            await db.mark_sent("candidate:1")
            await db.mark_uncertain("candidate:1")
            receipt = await reserve(db)
            assert receipt.state == "completed" and receipt.output == "retained"
            usage = await db.usage()
            assert usage.calls == 2 and usage.output_tokens == 12
            with pytest.raises(LocalStateError, match="unresolved_attempt"):
                await reserve(db, "candidate:2")
            with pytest.raises(LocalStateError, match="operation_identity_mismatch"):
                await reserve(db, request_digest="d" * 64)

    asyncio.run(scenario())


def test_completed_calls_and_actual_tokens_remain_cumulative(tmp_path):
    async def scenario():
        async with store(tmp_path / "calls") as db:
            for index in range(3):
                operation = f"candidate:{index}"
                await reserve(db, operation)
                await db.mark_sent(operation)
                await db.complete(operation, output=index, output_tokens=2, cost_usd=None)
            with pytest.raises(LocalStateError, match="call_limit"):
                await reserve(db, "candidate:next")
            assert (await db.usage()).calls == 3
        async with LocalRunStore(
            tmp_path / "tokens", identity="a" * 64, limits=limits(max_output_tokens=15)
        ) as db:
            await reserve(db)
            await db.mark_sent("reference:0")
            await db.complete("reference:0", output="ok", output_tokens=7, cost_usd=None)
            with pytest.raises(LocalStateError, match="output_token_limit"):
                await reserve(db, "candidate:1")
            await db.reserve(
                "candidate:1",
                role="candidate",
                model="customer-model",
                request_digest="e" * 64,
                max_output_tokens=8,
            )
            assert (await db.usage()).output_tokens == 15

    asyncio.run(scenario())


def test_concurrent_monetary_reservations_never_oversubscribe_the_run(tmp_path):
    async def scenario():
        async with LocalRunStore(
            tmp_path,
            identity="a" * 64,
            limits=limits(
                max_cost_usd=Decimal("0.3"), max_calls=10, max_output_tokens=100, max_concurrency=10
            ),
        ) as db:
            results = await asyncio.gather(
                *(reserve(db, f"candidate:{i}", cost_bound_usd=Decimal("0.1")) for i in range(8)),
                return_exceptions=True,
            )
            assert sum(not isinstance(value, Exception) for value in results) == 3
            assert all(
                str(value) == "cost_limit" for value in results if isinstance(value, Exception)
            )
            assert (await db.usage()).accounted_cost_usd == Decimal("0.3")

    asyncio.run(scenario())


def test_cancellation_drains_committed_thread_before_releasing_writer(tmp_path, monkeypatch):
    import threading

    committed, release = threading.Event(), threading.Event()
    db = store(tmp_path)
    transaction = db._transaction

    def delayed_commit(function, *args):
        result = transaction(function, *args)
        committed.set()
        if not release.wait(5):
            raise AssertionError("test did not release committed transaction")
        return result

    monkeypatch.setattr(db, "_transaction", delayed_commit)

    async def owner():
        async with db:
            await reserve(db)

    async def scenario():
        task = asyncio.create_task(owner())
        try:
            assert await asyncio.to_thread(committed.wait, 5)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
            with pytest.raises(LocalStateError, match="run_locked"):
                async with store(tmp_path):
                    pass
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        async with store(tmp_path) as recovered:
            assert (await recovered.usage()).calls == 1
            assert (await reserve(recovered)).state == "reserved"
            assert (await recovered.usage()).calls == 1

    asyncio.run(scenario())


def test_fresh_process_lock_and_abrupt_crash_preserve_sent_exposure(tmp_path):
    import json
    import subprocess
    import sys

    script = """
import asyncio, json, os, sys
from decimal import Decimal
from seldon_compiler.local_state import LocalRunStore, LocalStateError, RunLimits
limits = RunLimits(max_calls=3,max_output_tokens=30,max_seconds=60,max_concurrency=2)
async def main():
    try:
        async with LocalRunStore(sys.argv[1],identity="a"*64,limits=limits) as db:
            await db.reserve("opaque-operation",role="reference",model="customer-model",
                             request_digest="f"*64,max_output_tokens=10,cost_bound_usd=Decimal("0.2"))
            await db.mark_sent("opaque-operation")
            print(json.dumps({"status":"sent"}),flush=True)
            await asyncio.to_thread(sys.stdin.readline)
            os._exit(23)
    except LocalStateError as error:
        print(json.dumps({"error":error.code}),flush=True)
asyncio.run(main())
"""
    command = [sys.executable, "-I", "-c", script, str(tmp_path)]
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        # The child has committed mark_sent before acknowledging readiness.
        import selectors

        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ)
            assert selector.select(timeout=10), "child failed to acknowledge the sent attempt"
        assert json.loads(process.stdout.readline()) == {"status": "sent"}
        contender = subprocess.run(command, input="", capture_output=True, text=True, timeout=10)
        assert contender.returncode == 0, contender.stderr
        assert json.loads(contender.stdout) == {"error": "run_locked"}
        _, error = process.communicate(input="crash\n", timeout=10)
        assert process.returncode == 23, error
    finally:
        if process.poll() is None:
            process.kill()
        process.communicate()

    async def recover():
        async with store(tmp_path) as db:
            usage = await db.usage()
            assert usage.calls == 1 and usage.output_tokens == 10
            assert usage.accounted_cost_usd == Decimal("0.2")
            assert usage.known_cost_usd is None and usage.unresolved_attempts == 1
            with pytest.raises(LocalStateError, match="unresolved_attempt"):
                await reserve(db, "new-work")

    asyncio.run(recover())


@pytest.mark.parametrize(
    "broken_clock, reason", [(90.0, "clock_rollback"), (float("nan"), "invalid_clock")]
)
@pytest.mark.parametrize("settlement", ["complete", "not_sent", "mark_uncertain"])
def test_settlement_and_inspection_survive_clock_fault(tmp_path, broken_clock, reason, settlement):
    clock = [100.0]

    async def scenario():
        async with store(tmp_path, clock=lambda: clock[0]) as db:
            await reserve(db, cost_bound_usd=Decimal("0.2"))
            await db.mark_sent("reference:0")
            clock[0] = broken_clock
            if settlement == "complete":
                await db.complete(
                    "reference:0", output="retained", output_tokens=2, cost_usd=Decimal("0.03")
                )
            else:
                await getattr(db, settlement)("reference:0")
            usage = await db.usage()
            assert usage.stop_reason == reason and usage.remaining_seconds == 0
            assert usage.calls == 1
            await db.checkpoint("report", {"status": "partial"})
            with pytest.raises(LocalStateError, match=reason):
                await reserve(db, "new-work")
        async with store(tmp_path, clock=lambda: clock[0]) as db:
            usage = await db.usage()
            assert usage.stop_reason == reason and usage.remaining_seconds == 0
            assert await db.checkpoint("report") == {"status": "partial"}
            if settlement == "complete":
                receipt = await reserve(db, cost_bound_usd=Decimal("0.2"))
                assert receipt.state == "completed" and receipt.output == "retained"
                assert usage.known_cost_usd == Decimal("0.03")
            elif settlement == "not_sent":
                assert usage.output_tokens == 0 and usage.accounted_cost_usd == 0
            else:
                assert usage.output_tokens == 10 and usage.accounted_cost_usd == Decimal("0.2")
                assert usage.unresolved_attempts == 1
            with pytest.raises(LocalStateError, match=reason):
                await reserve(db, "new-work")

    asyncio.run(scenario())


@pytest.mark.parametrize("broken_clock", [float("nan"), float("inf"), None])
def test_new_run_requires_valid_initial_clock(tmp_path, broken_clock):
    async def scenario():
        with pytest.raises(LocalStateError, match="invalid_clock"):
            async with store(tmp_path, clock=lambda: broken_clock):
                pass

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "broken_clock, reason", [(90.0, "clock_rollback"), (float("nan"), "invalid_clock")]
)
def test_clock_fault_stops_reserved_dispatch_even_after_clock_recovers(
    tmp_path, broken_clock, reason
):
    clock = [100.0]

    async def scenario():
        async with store(tmp_path, clock=lambda: clock[0]) as db:
            await reserve(db)
            clock[0] = broken_clock
            with pytest.raises(LocalStateError, match=reason):
                await db.mark_sent("reference:0")
            clock[0] = 110.0
            with pytest.raises(LocalStateError, match=reason):
                await db.mark_sent("reference:0")
            assert (await db.usage()).remaining_seconds == 0
        async with store(tmp_path, clock=lambda: clock[0]) as db:
            with pytest.raises(LocalStateError, match=reason):
                await db.mark_sent("reference:0")
            assert (await db.usage()).stop_reason == reason

    asyncio.run(scenario())

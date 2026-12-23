"""Single-writer local checkpoints and conservative provider-attempt accounting.

Every method that touches SQLite is awaited and runs off the event loop. The caller
must persist ``mark_sent`` before provider I/O. A recovered sent attempt is unknown,
never an invitation to retry it. This is per-run accounting, not a shared wallet.
Clock faults permanently stop admission, but never prevent settlement or inspection.
"""

from __future__ import annotations

import asyncio
import fcntl
import json
import logging
import math
import os
import re
import sqlite3
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, StrictInt


class RunLimits(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    max_calls: StrictInt = Field(gt=0)
    max_output_tokens: StrictInt = Field(gt=0)
    max_seconds: float = Field(gt=0, allow_inf_nan=False)
    max_concurrency: StrictInt = Field(gt=0)
    max_cost_usd: Decimal | None = Field(default=None, gt=0, allow_inf_nan=False)


class ResourceReserve(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    calls: StrictInt = Field(ge=0)
    output_tokens: StrictInt = Field(ge=0)
    cost_usd: Decimal | None = Field(default=None, ge=0, allow_inf_nan=False)
    seconds: float = Field(default=0, ge=0, allow_inf_nan=False)


@dataclass(frozen=True)
class ResourceAvailability:
    calls: int
    output_tokens: int
    cost_usd: Decimal | None
    seconds: float
    concurrency: int


class LocalStateError(ValueError):
    """Safe, stable local error code; no file paths or provider content."""

    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


@dataclass(frozen=True)
class Attempt:
    operation_id: str
    state: str
    output: Any = None


@dataclass(frozen=True)
class UsageSnapshot:
    calls: int
    output_tokens: int
    known_cost_usd: Decimal | None
    accounted_cost_usd: Decimal | None
    unresolved_attempts: int
    remaining_seconds: float
    stop_reason: str | None


def _json(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if len(encoded.encode()) > 8 * 1024 * 1024:
        raise LocalStateError("state_value_too_large")
    return encoded


def _money(value):
    if value is None:
        return None
    try:
        value = Decimal(str(value))
    except Exception:
        raise LocalStateError("invalid_usage") from None
    if not value.is_finite() or value < 0:
        raise LocalStateError("invalid_usage")
    return value


class LocalRunStore:
    """Use as an async context manager; one process owns a run until close.

    Checkpoints are first-writer-wins, matching the shared round-state seam. Local
    files contain private run data; credentials and endpoint config are never inputs
    to this store. Linux/macOS are the initial supported local runner platforms.
    """

    def __init__(self, directory, *, identity: str, limits: RunLimits, clock: Callable = time.time):
        if not re.fullmatch(r"[0-9a-f]{64}", identity):
            raise LocalStateError("invalid_run_identity")
        self.directory = Path(directory)
        self.identity = identity
        self.limits = RunLimits.model_validate(limits.model_dump())
        self.clock = clock
        self._lock = threading.RLock()
        self._fd = None
        self._db = None
        self._entered = False
        self._storage_failed = False
        self._monotonic_deadline = None
        self._remaining_seconds = 0.0

    async def _offload(self, function, *args):
        task = asyncio.create_task(asyncio.to_thread(function, *args))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            # SQLite may have committed already. Drain it before closing/recovering.
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    continue
            if not task.cancelled():
                task.exception()
            raise

    async def __aenter__(self):
        if self._entered:
            raise LocalStateError("run_already_open")
        self._entered = True
        try:
            await self._offload(self._open)
        except BaseException:
            try:
                await self._offload(self._close)
            finally:
                self._entered = False
            raise
        return self

    async def __aexit__(self, *_):
        try:
            await self._offload(self._close)
        finally:
            self._entered = False

    def _now(self):
        now = self.clock()
        if not isinstance(now, (int, float)) or not math.isfinite(now):
            raise LocalStateError("invalid_clock")
        return now

    def _open(self):
        try:
            self._open_database()
        except (OSError, sqlite3.Error):
            logging.getLogger(__name__).exception(
                "local_state_open_failed",
                extra={"operation": "local_state_open_failed", "run_id": self.identity},
            )
            raise LocalStateError("local_state_unavailable") from None

    def _open_database(self):
        with self._lock:
            if self._db is not None:
                raise LocalStateError("run_already_open")
            self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            if self.directory.is_symlink():
                raise LocalStateError("invalid_run_directory")
            metadata = self.directory.stat()
            if metadata.st_uid != os.getuid() or metadata.st_mode & 0o077:
                raise LocalStateError("private_run_directory_required")
            self._fd = os.open(
                self.directory / "writer.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600
            )
            try:
                fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(self._fd)
                self._fd = None
                raise LocalStateError("run_locked") from None
            path = self.directory / "state.sqlite3"
            descriptor = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            os.close(descriptor)
            self._db = sqlite3.connect(path, timeout=5, check_same_thread=False)
            self._db.row_factory = sqlite3.Row
            self._db.execute("PRAGMA synchronous=FULL")
            self._db.executescript(
                "CREATE TABLE IF NOT EXISTS run (singleton INTEGER PRIMARY KEY CHECK(singleton=1),"
                "version INTEGER NOT NULL, identity TEXT NOT NULL, limits TEXT NOT NULL,"
                "deadline REAL NOT NULL, last_seen REAL NOT NULL, stop_reason TEXT);"
                "CREATE TABLE IF NOT EXISTS attempts (operation_id TEXT PRIMARY KEY,"
                "role TEXT NOT NULL, request_digest TEXT NOT NULL,"
                "model TEXT NOT NULL, output_bound INTEGER NOT NULL,"
                "cost_bound TEXT, state TEXT NOT NULL,"
                "output TEXT, output_tokens INTEGER, cost TEXT);"
                "CREATE TABLE IF NOT EXISTS checkpoints "
                "(key TEXT PRIMARY KEY, value TEXT NOT NULL);"
                "CREATE TABLE IF NOT EXISTS reserves "
                "(name TEXT PRIMARY KEY, allocation TEXT NOT NULL, released INTEGER NOT NULL);"
                "CREATE TABLE IF NOT EXISTS attempt_pools "
                "(operation_id TEXT PRIMARY KEY, name TEXT NOT NULL);"
            )
            with self._db:
                row = self._db.execute("SELECT * FROM run WHERE singleton=1").fetchone()
                limits = self.limits.model_dump_json()
                now = None
                if row is None:
                    now = self._now()
                    deadline = now + self.limits.max_seconds
                    self._db.execute(
                        "INSERT INTO run VALUES (1,2,?,?,?,?,NULL)",
                        (self.identity, limits, deadline, now),
                    )
                elif row["version"] not in {1, 2}:
                    raise LocalStateError("unsupported_state_version")
                elif row["identity"] != self.identity or row["limits"] != limits:
                    raise LocalStateError("run_identity_mismatch")
                # Old readers must refuse state whose protected pools they cannot enforce.
                self._db.execute("UPDATE run SET version=2 WHERE singleton=1")
                self._monotonic_deadline = None
                self._db.execute("UPDATE attempts SET state='uncertain' WHERE state='sent'")
                self._observe_time(now)

    def _close(self):
        with self._lock:
            if self._db is not None:
                self._db.close()
                self._db = None
            if self._fd is not None:
                os.close(self._fd)
                self._fd = None

    def _transaction(self, function, *args):
        with self._lock:
            if self._db is None:
                raise LocalStateError("run_closed")
            try:
                # Clock authority survives rejection of the requested operation.
                # Otherwise a rolled-back admission could restore an exhausted budget.
                with self._db:
                    self._db.execute("BEGIN IMMEDIATE")
                    self._observe_time()
                with self._db:
                    self._db.execute("BEGIN IMMEDIATE")
                    return function(*args)
            except sqlite3.Error:
                # Unknown commit outcome: this process cannot admit more work.
                # Reopen reconciles any surviving sent attempt conservatively.
                self._storage_failed = True
                logging.getLogger(__name__).exception(
                    "local_state_transaction_failed",
                    extra={"operation": "local_state_transaction_failed", "run_id": self.identity},
                )
                raise LocalStateError("local_state_unavailable") from None

    async def _call(self, function, *args):
        return await self._offload(self._transaction, function, *args)

    def _observe_time(self, now=None):
        run = self._db.execute("SELECT * FROM run WHERE singleton=1").fetchone()
        try:
            now = self._now() if now is None else now
        except LocalStateError as exc:
            if exc.code != "invalid_clock":
                raise
            self._db.execute(
                "UPDATE run SET stop_reason=coalesce(stop_reason,'invalid_clock') WHERE singleton=1"
            )
            self._remaining_seconds = 0
            return
        if self._monotonic_deadline is None:
            self._monotonic_deadline = time.monotonic() + max(0, run["deadline"] - now)
        rollback = now < run["last_seen"]
        remaining = max(0, min(run["deadline"] - now, self._monotonic_deadline - time.monotonic()))
        reason = "clock_rollback" if rollback else "time_limit" if remaining <= 0 else None
        self._db.execute(
            "UPDATE run SET last_seen=?,stop_reason=coalesce(stop_reason,?) WHERE singleton=1",
            (max(now, run["last_seen"]), reason),
        )
        self._remaining_seconds = (
            0
            if rollback or run["stop_reason"] in {"time_limit", "clock_rollback", "invalid_clock"}
            else remaining
        )

    def _usage(self):
        run = self._db.execute("SELECT * FROM run WHERE singleton=1").fetchone()
        rows = self._db.execute("SELECT * FROM attempts").fetchall()
        output_tokens = sum(
            (row["output_tokens"] if row["output_tokens"] is not None else row["output_bound"])
            if row["state"] != "not_sent"
            else 0
            for row in rows
        )
        accounted = [
            _money(row["cost"] if row["cost"] is not None else row["cost_bound"])
            for row in rows
            if row["state"] != "not_sent"
        ]
        actual = [_money(row["cost"]) for row in rows if row["state"] != "not_sent"]
        return UsageSnapshot(
            calls=len(rows),
            output_tokens=output_tokens,
            known_cost_usd=sum(actual, Decimal(0)) if all(v is not None for v in actual) else None,
            accounted_cost_usd=sum(accounted, Decimal(0))
            if all(v is not None for v in accounted)
            else None,
            unresolved_attempts=sum(row["state"] == "uncertain" for row in rows),
            remaining_seconds=self._remaining_seconds,
            stop_reason=run["stop_reason"],
        )

    async def usage(self) -> UsageSnapshot:
        return await self._call(self._usage)

    @staticmethod
    def _reserve_name(name):
        if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", name):
            raise LocalStateError("invalid_reserve_name")

    def _pool_remaining(self, row):
        allocation = ResourceReserve.model_validate_json(row["allocation"])
        attempts = self._db.execute(
            "SELECT a.* FROM attempts a JOIN attempt_pools p USING(operation_id) WHERE p.name=?",
            (row["name"],),
        ).fetchall()
        tokens = sum(
            (a["output_tokens"] if a["output_tokens"] is not None else a["output_bound"])
            for a in attempts
            if a["state"] != "not_sent"
        )
        costs = [
            _money(a["cost"] if a["cost"] is not None else a["cost_bound"])
            for a in attempts
            if a["state"] != "not_sent"
        ]
        return ResourceReserve(
            calls=max(0, allocation.calls - len(attempts)),
            output_tokens=max(0, allocation.output_tokens - tokens),
            cost_usd=(
                max(Decimal(0), allocation.cost_usd - sum(costs, Decimal(0)))
                if allocation.cost_usd is not None and all(c is not None for c in costs)
                else None
            ),
            seconds=allocation.seconds,
        )

    def _available(self, pool=None):
        if pool is not None:
            self._reserve_name(pool)
        usage = self._usage()
        rows = self._db.execute("SELECT * FROM reserves").fetchall()
        own = next((r for r in rows if r["name"] == pool), None)
        if pool is not None and own is None:
            raise LocalStateError("reserve_missing")
        if own is not None and own["released"]:
            raise LocalStateError("reserve_released")
        held = [self._pool_remaining(r) for r in rows if not r["released"] and r["name"] != pool]
        calls = max(0, self.limits.max_calls - usage.calls - sum(r.calls for r in held))
        tokens = max(
            0,
            self.limits.max_output_tokens
            - usage.output_tokens
            - sum(r.output_tokens for r in held),
        )
        money = (
            max(
                Decimal(0),
                self.limits.max_cost_usd
                - usage.accounted_cost_usd
                - sum((r.cost_usd or Decimal(0) for r in held), Decimal(0)),
            )
            if self.limits.max_cost_usd is not None and usage.accounted_cost_usd is not None
            else None
        )
        if own is not None:
            remaining = self._pool_remaining(own)
            calls, tokens = min(calls, remaining.calls), min(tokens, remaining.output_tokens)
            if remaining.cost_usd is not None:
                money = remaining.cost_usd if money is None else min(money, remaining.cost_usd)
        seconds = max(0, usage.remaining_seconds - sum(r.seconds for r in held))
        pending = self._db.execute(
            "SELECT count(*) FROM attempts WHERE state IN ('reserved','sent')"
        ).fetchone()[0]
        return ResourceAvailability(
            calls, tokens, money, seconds, max(0, self.limits.max_concurrency - pending)
        )

    async def available(self, pool=None) -> ResourceAvailability:
        """Inspect remaining authority; unknown price is never represented as zero."""
        return await self._call(self._available, pool)

    async def protect(self, name: str, allocation: ResourceReserve):
        """Freeze a named allocation once; replay cannot refill or revive it."""
        self._reserve_name(name)
        allocation = ResourceReserve.model_validate(allocation.model_dump())
        encoded = allocation.model_dump_json()

        def protect():
            existing = self._db.execute("SELECT * FROM reserves WHERE name=?", (name,)).fetchone()
            if existing:
                if existing["allocation"] != encoded:
                    raise LocalStateError("reserve_identity_mismatch")
                return
            self._can_continue()
            available = self._available()
            if allocation.calls > available.calls:
                raise LocalStateError("call_limit")
            if allocation.output_tokens > available.output_tokens:
                raise LocalStateError("output_token_limit")
            if allocation.seconds > available.seconds:
                raise LocalStateError("protected_time_limit")
            if self.limits.max_cost_usd is not None:
                if allocation.cost_usd is None or available.cost_usd is None:
                    raise LocalStateError("price_required")
                if allocation.cost_usd > available.cost_usd:
                    raise LocalStateError("cost_limit")
            self._db.execute("INSERT INTO reserves VALUES (?,?,0)", (name, encoded))

        await self._call(protect)

    async def release(self, name: str):
        self._reserve_name(name)

        def release():
            if self._db.execute("SELECT 1 FROM reserves WHERE name=?", (name,)).fetchone() is None:
                raise LocalStateError("reserve_missing")
            if self._db.execute(
                "SELECT 1 FROM attempts a JOIN attempt_pools p USING(operation_id) "
                "WHERE p.name=? AND a.state IN ('reserved','sent','uncertain') LIMIT 1",
                (name,),
            ).fetchone():
                raise LocalStateError("reserve_in_use")
            self._db.execute("UPDATE reserves SET released=1 WHERE name=?", (name,))

        await self._call(release)

    def _can_continue(self):
        if self._storage_failed:
            raise LocalStateError("local_state_unavailable")
        usage = self._usage()
        if usage.stop_reason:
            raise LocalStateError(usage.stop_reason)
        if usage.unresolved_attempts:
            raise LocalStateError("unresolved_attempt")
        if usage.remaining_seconds <= 0:
            raise LocalStateError("time_limit")
        return usage

    async def reserve(
        self,
        operation_id,
        *,
        role,
        model,
        request_digest,
        max_output_tokens,
        cost_bound_usd=None,
        pool=None,
    ) -> Attempt:
        if not all(isinstance(v, str) and 0 < len(v) <= 256 for v in (operation_id, role, model)):
            raise LocalStateError("invalid_operation")
        if type(max_output_tokens) is not int or max_output_tokens <= 0:
            raise LocalStateError("invalid_usage")
        if not isinstance(request_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", request_digest):
            raise LocalStateError("invalid_request_identity")
        bound = _money(cost_bound_usd)
        if pool is not None:
            self._reserve_name(pool)

        def reserve():
            existing = self._db.execute(
                "SELECT * FROM attempts WHERE operation_id=?", (operation_id,)
            ).fetchone()
            if existing:
                existing_pool = self._db.execute(
                    "SELECT name FROM attempt_pools WHERE operation_id=?", (operation_id,)
                ).fetchone()
                if (existing_pool[0] if existing_pool else None) != pool:
                    raise LocalStateError("operation_identity_mismatch")
                if (
                    existing["role"],
                    existing["model"],
                    existing["request_digest"],
                    existing["output_bound"],
                    _money(existing["cost_bound"]),
                ) != (role, model, request_digest, max_output_tokens, bound):
                    raise LocalStateError("operation_identity_mismatch")
                if existing["state"] == "completed":
                    # Evidence reads spend nothing and remain available after cutoff
                    # or when a different operation has an uncertain outcome.
                    return Attempt(
                        operation_id,
                        "completed",
                        json.loads(existing["output"]),
                    )
            usage = self._can_continue()
            if existing:
                if existing["state"] == "sent":
                    raise LocalStateError("attempt_already_sent")
                if existing["state"] == "not_sent":
                    raise LocalStateError("operation_not_sent")
                return Attempt(operation_id, existing["state"])
            available = self._available(pool)
            if available.seconds <= 0:
                raise LocalStateError("protected_time_limit")
            if available.concurrency <= 0:
                raise LocalStateError("concurrency_limit")
            if available.calls < 1:
                raise LocalStateError("call_limit")
            if max_output_tokens > available.output_tokens:
                raise LocalStateError("output_token_limit")
            if self.limits.max_cost_usd is not None:
                if bound is None or usage.accounted_cost_usd is None:
                    raise LocalStateError("price_required")
                if available.cost_usd is None or bound > available.cost_usd:
                    raise LocalStateError("cost_limit")
            elif available.cost_usd is not None and (bound is None or bound > available.cost_usd):
                raise LocalStateError("price_required" if bound is None else "cost_limit")
            self._db.execute(
                "INSERT INTO attempts VALUES (?,?,?,?,?,?,'reserved',NULL,NULL,NULL)",
                (
                    operation_id,
                    role,
                    request_digest,
                    model,
                    max_output_tokens,
                    str(bound) if bound is not None else None,
                ),
            )
            if pool is not None:
                self._db.execute("INSERT INTO attempt_pools VALUES (?,?)", (operation_id, pool))
            return Attempt(operation_id, "reserved")

        return await self._call(reserve)

    async def mark_sent(self, operation_id):
        def sent():
            self._can_continue()
            pool = self._db.execute(
                "SELECT name FROM attempt_pools WHERE operation_id=?", (operation_id,)
            ).fetchone()
            if self._available(pool[0] if pool else None).seconds <= 0:
                raise LocalStateError("protected_time_limit")
            cursor = self._db.execute(
                "UPDATE attempts SET state='sent' WHERE operation_id=? AND state='reserved'",
                (operation_id,),
            )
            if cursor.rowcount != 1:
                raise LocalStateError("attempt_already_sent")

        await self._call(sent)

    async def mark_uncertain(self, operation_id):
        def uncertain():
            row = self._db.execute(
                "SELECT state FROM attempts WHERE operation_id=?", (operation_id,)
            ).fetchone()
            if row is not None and row["state"] == "completed":
                return  # A cancelled waiter may have drained a successful receipt commit.
            if row is None or row["state"] not in {"sent", "uncertain"}:
                raise LocalStateError("invalid_attempt_transition")
            self._db.execute(
                "UPDATE attempts SET state='uncertain' WHERE operation_id=?", (operation_id,)
            )

        await self._call(uncertain)

    async def not_sent(self, operation_id):
        """Release token/money holds only on definitive pre-dispatch evidence."""

        def not_sent():
            row = self._db.execute(
                "SELECT state FROM attempts WHERE operation_id=?", (operation_id,)
            ).fetchone()
            if row is None or row["state"] not in {"reserved", "sent", "not_sent"}:
                raise LocalStateError("invalid_attempt_transition")
            self._db.execute(
                "UPDATE attempts SET state='not_sent',output_tokens=0,cost='0' "
                "WHERE operation_id=?",
                (operation_id,),
            )

        await self._call(not_sent)

    async def complete(self, operation_id, *, output, output_tokens, cost_usd, allow_overrun=False):
        if output_tokens is not None and (type(output_tokens) is not int or output_tokens < 0):
            raise LocalStateError("invalid_usage")
        cost = _money(cost_usd)
        encoded = _json(output)

        def complete():
            row = self._db.execute(
                "SELECT * FROM attempts WHERE operation_id=?", (operation_id,)
            ).fetchone()
            if row is None or row["state"] not in {"sent", "completed"}:
                raise LocalStateError("invalid_attempt_transition")
            if row["state"] == "completed":
                if (row["output"], row["output_tokens"], _money(row["cost"])) != (
                    encoded,
                    output_tokens,
                    cost,
                ):
                    raise LocalStateError("receipt_conflict")
                return False
            breach = (output_tokens is not None and output_tokens > row["output_bound"]) or (
                cost is not None
                and row["cost_bound"] is not None
                and cost > Decimal(row["cost_bound"])
            )
            self._db.execute(
                "UPDATE attempts SET state='completed',output=?,output_tokens=?,cost=? "
                "WHERE operation_id=?",
                (encoded, output_tokens, str(cost) if cost is not None else None, operation_id),
            )
            if breach and allow_overrun:
                # The actual charge is recorded above and counts against every
                # later admission; only the run stop is waived (opt-in policy).
                return False
            if breach:
                self._db.execute(
                    "UPDATE run SET stop_reason='usage_bound_exceeded' WHERE singleton=1"
                )
            return breach

        if await self._call(complete):
            raise LocalStateError("usage_bound_exceeded")

    async def checkpoint(self, key: str, value: dict | None = None) -> dict | None:
        if not isinstance(key, str) or not 0 < len(key) <= 512:
            raise LocalStateError("invalid_checkpoint")
        encoded = _json(value) if value is not None else None

        def checkpoint():
            if encoded is not None:
                self._db.execute("INSERT OR IGNORE INTO checkpoints VALUES (?,?)", (key, encoded))
            row = self._db.execute("SELECT value FROM checkpoints WHERE key=?", (key,)).fetchone()
            return json.loads(row["value"]) if row else None

        return await self._call(checkpoint)

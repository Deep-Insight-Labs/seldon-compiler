"""Execute an already-planned search round through deployment-owned I/O.

This is the existing compiler's post-planning lifecycle, not a standalone compile
entrypoint. Planning, evidence measurement and durable authority retain their own
contracts. A saved decision never grants permission to spend again.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

from .contracts import Plan, canonical, digest
from .search import Measurement


def evidence_version(rows) -> str:
    """Identity of the evidence view a decision used: order-independent."""
    return digest(sorted((asdict(m) for m in rows), key=canonical))


@dataclass
class RoundRecord:
    round_id: str
    members: list[str]
    evidence_version: str
    state: str = "planned"  # planned | dispatched | reconciling | closed
    terminal: dict[str, str] = field(default_factory=dict)
    incomplete: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DispatchResult:
    pending: bool
    jobs: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class RoundOutcome:
    reason: str | None = None
    pending: bool = False


class RoundState(Protocol):
    """Await atomic first-writer checkpoints; tests replace this authority directly."""

    async def checkpoint(self, key: str, value: dict | None = None) -> dict | None: ...

    def cutoff(self) -> str | None: ...


class RoundExecution(Protocol):
    """Await execution at this seam; adapters own admission, deadlines and receipts.

    ``ensure`` reconciles stable operation identities rather than redispatching
    sent/unknown work; existing_only forbids creating work after a cutoff.
    ``measure`` reads completed evidence on replay and enforces the enclosing
    deployment's time budget (including its provider admission deadline).
    """

    async def authorize(self, planned: dict, members: list[Plan]) -> list[str]: ...

    async def ensure(self, members: list[Plan], *, existing_only: bool) -> DispatchResult: ...

    async def measure(self, plan: Plan) -> Measurement: ...


class RoundObserver(Protocol):
    """Await publication/progress in lifecycle order; tests replace this seam."""

    async def waiting(self, jobs: list[str]) -> None: ...

    async def started(self, plan: Plan, mode: str, current: list[Measurement]) -> None: ...

    async def completed(
        self, plan: Plan, measured: Measurement, mode: str, current: list[Measurement]
    ) -> None: ...

    async def timed_out(self, plan: Plan) -> None: ...


async def execute_round(
    round_id: str,
    planned: dict,
    *,
    current: list[Measurement],
    eligible: list[Plan],
    space: list[Plan],
    durable: bool,
    state: RoundState,
    execution: RoundExecution,
    observer: RoundObserver,
) -> RoundOutcome:
    """Reauthorize, reconcile and harvest a frozen round before closing evidence.

    Mutates the caller's current evidence and candidate lists exactly as the hosted
    coordinator does. A completed round reconstructs missing in-memory evidence
    through ``measure``. A dispatch-refused round has no authorized measurements;
    replay returns its recorded refusal without entering that execution path.
    """
    for raw in planned.get("plans", []):
        restored = Plan.model_validate(raw)
        if restored.digest not in {p.digest for p in space}:
            space.append(restored)
        if restored.digest not in {p.digest for p in eligible}:
            eligible.append(restored)
    members = [next(p for p in eligible if p.digest == key) for key in planned["round"]["members"]]
    modes = {item["candidate"]: item["mode"] for item in planned["snapshot"]["selection"]}
    closed = await state.checkpoint(f"round_closed:v1:{round_id}") if durable else None
    incomplete = closed.get("incomplete") if closed is not None else None
    if isinstance(incomplete, str) and incomplete.startswith("dispatch_refused:"):
        # Measurement can create jobs when no cached evidence exists. A refusal
        # closed before dispatch, so reconstruction must never reach that path.
        return RoundOutcome(reason=incomplete.removeprefix("dispatch_refused:"))
    if durable and closed is None:
        dispatched = await state.checkpoint(f"round_dispatched:v1:{round_id}")
        if dispatched is None and not state.cutoff():
            refused = await execution.authorize(planned, members)
            if refused:
                await state.checkpoint(
                    f"round_closed:v1:{round_id}",
                    RoundRecord(
                        round_id,
                        planned["round"]["members"],
                        planned["round"]["evidence_version"],
                        state="closed",
                        incomplete="dispatch_refused:" + refused[0],
                    ).as_dict(),
                )
                return RoundOutcome(reason=refused[0])
        dispatched_work = await execution.ensure(members, existing_only=bool(state.cutoff()))
        if dispatched is None:
            await state.checkpoint(
                f"round_dispatched:v1:{round_id}", {"jobs": len(dispatched_work.jobs)}
            )
        if dispatched_work.pending:
            await observer.waiting(dispatched_work.jobs)
            return RoundOutcome(pending=True)
    terminal = {}
    for plan in members:
        if plan.digest in {m.key for m in current}:
            continue
        mode = modes.get(plan.digest, "round_member")
        await observer.started(plan, mode, current)
        try:
            measured = await execution.measure(plan)
        except TimeoutError:
            await observer.timed_out(plan)
            return RoundOutcome(reason="insufficient_time")
        current.append(measured)
        terminal[plan.digest] = "measured_with_failures" if measured.failures else "measured"
        await observer.completed(plan, measured, mode, current)
    if durable and closed is None:
        await state.checkpoint(
            f"round_closed:v1:{round_id}",
            RoundRecord(
                round_id,
                planned["round"]["members"],
                planned["round"]["evidence_version"],
                state="closed",
                terminal=terminal,
                incomplete=state.cutoff(),
            ).as_dict()
            | {"closed_evidence_version": evidence_version(current)},
        )
    if state.cutoff():
        if durable:
            await state.checkpoint("report_resource_cutoff", {"reason": state.cutoff()})
        return RoundOutcome(reason="report_cutoff")
    return RoundOutcome()

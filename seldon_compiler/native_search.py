"""Production native round orchestration, shared by hosted and local adapters.

Research controllers stay in their private adapters. This loop freezes the same
native planner decisions and closes each complete evidence round before planning
another; deployment ports own only live resources, events and persistence.
"""

from __future__ import annotations

from typing import Protocol

from . import planning
from .contracts import Plan
from .round_execution import RoundOutcome, RoundRecord, execute_round
from .search import archive_frontier
from .selection import is_direct


class RoundPlanning(Protocol):
    async def begin(self, round_id: str) -> None: ...
    async def available(self) -> tuple[planning.Available, dict]: ...
    async def bounds(self, unmeasured: list[Plan]) -> dict[str, planning.ResourceBound]: ...
    async def planned(self, round_id: str, snapshot: dict) -> None: ...
    async def stopped(self, round_id: str, reason: str, snapshot: dict) -> None: ...
    async def pending(self, round_id: str, reason: str) -> None: ...


async def search_rounds(
    fidelity,
    *,
    space,
    eligible,
    current,
    reference,
    policy,
    versions,
    report_mode,
    quality_reliable,
    seed,
    durable,
    state,
    execution,
    observer,
    planning_io: RoundPlanning,
    scheduler=planning,
) -> RoundOutcome:
    round_index = 0
    while True:
        if state.cutoff():
            return RoundOutcome(reason="report_cutoff")
        round_id = f"{fidelity}:{round_index}"
        round_key = f"round:v1:{round_id}"
        await planning_io.begin(round_id)
        planned = await state.checkpoint(round_key) if durable else None
        if planned is None:
            stopped = await state.checkpoint(f"search_stop:v1:{round_id}") if durable else None
            if stopped:
                return RoundOutcome(reason=stopped["reason"])
            available, resources = await planning_io.available()
            measured = {m.key for m in current}
            bounds = await planning_io.bounds([p for p in eligible if p.digest not in measured])
            chosen, selection, admissions, full = scheduler.form_batch(
                eligible,
                current,
                reference,
                policy,
                bounds,
                available,
                report_mode=report_mode,
                quality_reliable=quality_reliable,
                seed=seed,
            )
            snapshot = scheduler.build_snapshot(
                round_id=round_id,
                evidence=current,
                reference=reference,
                remaining=list(bounds),
                bounds=bounds,
                available=available,
                resources=resources,
                policy=policy,
                report_mode=report_mode,
                quality_reliable=quality_reliable,
                exhaustive_screen=full,
                chosen=chosen,
                selection=selection,
                admissions=admissions,
                versions=versions,
                seed=seed,
            )
            if not chosen:
                reason = scheduler.stop_reason(admissions, bounds)
                if reason == planning.PENDING and durable and resources.get("live_jobs"):
                    await planning_io.pending(round_id, reason)
                    return RoundOutcome(pending=True)
                if reason == planning.PENDING:
                    reason = planning.NO_AFFORDABLE_CANDIDATE
                if durable:
                    await state.checkpoint(
                        f"search_stop:v1:{round_id}",
                        {"reason": reason, "snapshot": snapshot},
                    )
                await planning_io.stopped(round_id, reason, snapshot)
                return RoundOutcome(reason=reason)
            planned = {
                "round": RoundRecord(round_id, chosen, snapshot["evidence_version"]).as_dict(),
                "snapshot": snapshot,
            }
            if durable:
                planned = await state.checkpoint(round_key, planned)
            await planning_io.planned(round_id, planned["snapshot"])
        outcome = await execute_round(
            round_id,
            planned,
            current=current,
            eligible=eligible,
            space=space,
            durable=durable,
            state=state,
            execution=execution,
            observer=observer,
        )
        if outcome.pending or outcome.reason is not None:
            return outcome
        round_index += 1


def promote_screen(
    eligible,
    current,
    reference,
    *,
    task_mode,
    selection_v2,
    reporting,
    final_screen,
    promotion_limit=8,
):
    """The production bounded task promotion rule, including every direct baseline."""
    keep = {m.key for m in archive_frontier(current) if not m.failures}
    if selection_v2 and reporting and task_mode:

        def screen_rank(m):
            return (
                m.quality is None,
                -(m.quality if m.quality is not None else 0),
                bool(m.failures),
                m.cost if m.cost is not None else float("inf"),
                m.key,
            )

        screened = [m for m in current if m.key != reference.digest]
        promoted = {m.key for m in sorted(screened, key=screen_rank)[:promotion_limit]}
        measured = {m.key for m in screened}
        eligible = [
            p
            for p in eligible
            if p.digest in promoted
            or p.digest not in measured
            or is_direct(p, reference)
            or (len(p.steps) == 1 and p.steps[0].op in {"choice", "extract"})
        ]
    return [
        p
        for p in eligible
        if reporting or not final_screen or p.digest in keep or is_direct(p, reference)
    ]

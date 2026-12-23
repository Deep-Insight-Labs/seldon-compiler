"""Bounded, replayable feedback rounds shared by the compiler and acceptance tests."""

from dataclasses import asdict, dataclass, field

from seldon_runtime.conditional import canonical_graph
from seldon_runtime.provider_error import ProviderError

from . import planning as opt
from .contracts import Plan, digest
from .search import Measurement


@dataclass
class FeedbackResult:
    measurements: list[Measurement] = field(default_factory=list)
    reason: str = "feedback_complete"
    # Money a refused feedback step needed beyond what was live when it stopped on
    # ``insufficient_money`` (USD string), or ``None``. Diagnostic only.
    shortfall_usd: str | None = None


def _shortfall(bound, live):
    """USD a refused step lacked, when both its bound and live money are known."""
    if bound.money is None:
        return None
    gap = bound.money - live.money
    return str(gap) if gap > 0 else None


def _identity(plan):
    return (
        digest(canonical_graph(plan))
        if plan.version == "function-plan-v5"
        else opt.execution_identity(plan, "feedback", {})
    )


async def run_feedback(
    plans,
    history,
    train,
    development,
    *,
    measure,
    propose,
    templates,
    observations,
    available,
    pipeline_bound,
    candidate_bound,
    checkpoint,
    rank,
    emit,
    admit=None,
    simulated=None,
    eligible=None,
    on_parent_measured=None,
    on_child_measured=None,
    keep_partial=False,
    validation_role="development",
    indexed_templates=False,
):
    """Close two rounds of <=2 parents and <=2 children with live authorization.

    Callbacks are the worker's real measurement, budget, durable checkpoint and
    proposal seams. Saved decisions never substitute for spending authorization.
    The caller's available resources must exclude protected confirmation reserves.

    ``admit`` (conditional-generation-v2) returns a rejection reason for any v5
    child, whichever path wrote it (Q07); rejected children are never measured.
    ``simulated(child)`` is true for templates whose training outcome is already
    known from baseline observations, so only development is measured (B01).

    ``eligible(measurement)`` optionally replaces the legacy zero-failure gate.
    Async ``on_parent_measured`` and ``on_child_measured`` are awaited before
    closing checkpoints and on replay; observers must persist idempotently.
    Parent callbacks receive training/development measurements and round/parent
    indices. Child callbacks receive the parent, child, development measurement
    and those same indices. Runs without callbacks keep their checkpoint bytes.

    ``validation_role="training"`` uses an explicitly training-role second panel
    for study feedback validation. Its groups and input digests must be disjoint
    from reflection training; validation mistakes never enter proposal evidence.
    Its validation callback phase is ``search:feedback-validation``; the default
    keeps ``search:development``. Neither panel is relabeled.

    ``indexed_templates=True`` calls the synchronous template callback as
    ``templates(parent, round_index=r, parent_index=p)``. Fixed parent positions
    let resumed rounds reuse their intended slots after closed parents are skipped.
    The default retains ``templates(parent)`` and unchanged checkpoint values.
    """
    # Async observers persist idempotent numeric evidence before the corresponding
    # checkpoint closes. Tests replace these explicit seams, never private imports.
    accepts_parent = eligible or (lambda m: not m.failures)
    result = FeedbackResult()
    if type(indexed_templates) is not bool:
        raise ValueError("feedback_indexed_templates_invalid")
    if validation_role not in {"development", "training"}:
        raise ValueError("feedback_validation_role_invalid")
    validation_phase = (
        "search:feedback-validation" if validation_role == "training" else "search:development"
    )
    train = [row for row in train if row.get("role", "training") == "training"]
    if validation_role == "training":
        development = [row for row in development if row.get("role") == "training"]
        training_inputs = {digest(row["input"]) for row in train}

        def groups(rows):
            return {
                row.get("group", row.get("group_id"))
                if row.get("group", row.get("group_id")) is not None
                else digest(row["input"])
                for row in rows
            }

        if groups(train) & groups(development) or training_inputs & {
            digest(row["input"]) for row in development
        }:
            raise ValueError("feedback_validation_overlap")
    else:
        development = [
            row for row in development if row.get("role", "development") == "development"
        ]
    if not train or not development:
        result.reason = "feedback_missing_support"
        return result
    for round_index in range(2):
        round_key = f"feedback_round:v1:{round_index}"
        decision = await checkpoint(round_key)
        if decision is None:
            if len(plans) >= 64:
                result.reason = "candidate_limit"
                break
            latest = {m.key: m for m in [*history, *result.measurements]}
            eligible_measurements = [
                m
                for m in rank(list(latest.values()))
                if accepts_parent(m) and m.samples and m.quality is not None
            ]
            by_digest = {p.digest: p for p in plans}
            parents = [by_digest[m.key] for m in eligible_measurements if m.key in by_digest][:2]
            decision = await checkpoint(
                round_key, {"parents": [p.model_dump(mode="json") for p in parents]}
            )
        for parent_index, parent_value in enumerate(decision["parents"]):
            parent = Plan.model_validate(parent_value)
            key = f"{round_key}:parent:{parent_index}"
            closed = await checkpoint(key + ":closed")
            if closed:
                if on_parent_measured is not None:
                    saved_parent = await checkpoint(key + ":parent_measurements")
                    if saved_parent is not None:
                        await on_parent_measured(
                            parent,
                            Measurement(**saved_parent["training"]),
                            Measurement(**saved_parent["development"]),
                            round_index,
                            parent_index,
                        )
                restored_measurements = {
                    item["key"]: Measurement(**item) for item in closed["measurements"]
                }
                known = {p.digest for p in plans}
                for item in closed["plans"]:
                    restored = Plan.model_validate(item)
                    if on_child_measured is not None and restored.digest in restored_measurements:
                        await on_child_measured(
                            parent,
                            restored,
                            restored_measurements[restored.digest],
                            round_index,
                            parent_index,
                        )
                    if restored.digest not in known:
                        plans.append(restored)
                        known.add(restored.digest)
                result.measurements.extend(Measurement(**item) for item in closed["measurements"])
                continue
            frozen = await checkpoint(key + ":children")
            # A resumed frozen child set must restore its parent measurements too;
            # observers own idempotent manifest writes and in-memory target caching.
            if frozen is not None and on_parent_measured is not None:
                saved_parent = await checkpoint(key + ":parent_measurements")
                if saved_parent is not None:
                    await on_parent_measured(
                        parent,
                        Measurement(**saved_parent["training"]),
                        Measurement(**saved_parent["development"]),
                        round_index,
                        parent_index,
                    )
            if frozen is None:
                if len(plans) >= 64:
                    result.reason = "candidate_limit"
                    return result
                preparation = await checkpoint(key + ":preparation")
                if preparation is None:
                    live = await available()
                    preparation_bound = pipeline_bound(parent, len(train), len(development))
                    refused = opt.authorize_dispatch([preparation_bound], live)
                    if refused:
                        result.reason = refused[0]
                        if result.reason == opt.INSUFFICIENT_MONEY:
                            result.shortfall_usd = _shortfall(preparation_bound, live)
                        await emit(
                            kind="unavailable",
                            parent=parent,
                            reason=result.reason,
                            round_index=round_index,
                        )
                        return result
                    await checkpoint(key + ":preparation", {"authorized": True})
                training_measurement = await measure(parent, train, "search:feedback-training")
                development_measurement = await measure(parent, development, validation_phase)
                if on_parent_measured is not None:
                    await checkpoint(
                        key + ":parent_measurements",
                        {
                            "training": asdict(training_measurement),
                            "development": asdict(development_measurement),
                        },
                    )
                    await on_parent_measured(
                        parent,
                        training_measurement,
                        development_measurement,
                        round_index,
                        parent_index,
                    )
                recorded = observations(parent, "search:feedback-training")
                if validation_role == "training":
                    recorded = [
                        item
                        for item in recorded
                        if item.get("input") in training_inputs
                        and item.get("role", "training") == "training"
                    ]
                typed = (
                    templates(parent, round_index=round_index, parent_index=parent_index)
                    if indexed_templates
                    else templates(parent)
                )
                try:
                    suggested = await propose(parent, train, recorded, round_index, parent_index)
                except (ValueError, TimeoutError, ProviderError) as exc:
                    # informed-optimizer-v1 amendment 4 (opt-in): a failed proposal
                    # call ends feedback but keeps the children already measured.
                    # Without this, the caller's exception path discarded them; the
                    # first paid sample lost a 0.891 development child this way.
                    if not keep_partial or str(exc) == "provider_capacity":
                        raise
                    result.reason = getattr(exc, "code", None) or str(exc) or type(exc).__name__
                    await emit(
                        kind="unavailable",
                        parent=parent,
                        reason=result.reason,
                        round_index=round_index,
                    )
                    return result
                # Include a structural template and a feedback proposal when both
                # exist; no paid proposal is silently displaced by two templates.
                interleaved = []
                for index in range(max(len(typed), len(suggested))):
                    if index < len(typed):
                        interleaved.append(typed[index])
                    if index < len(suggested):
                        interleaved.append(suggested[index])
                seen = {_identity(plan) for plan in plans}
                children = []
                for child in interleaved:
                    from seldon_runtime.attempt_bound import _step_attempts
                    from seldon_runtime.conditional import max_path

                    if any(step.over for step in child.steps):
                        continue
                    primary = (
                        max_path(
                            child, lambda step, child=child: _step_attempts(step, child.version)
                        )
                        if child.version == "function-plan-v5"
                        else sum(_step_attempts(step, child.version) for step in child.steps)
                    )
                    if primary > 5:
                        continue
                    identity = _identity(child)
                    if identity in seen:
                        continue
                    reason = admit(child) if admit is not None else None
                    if reason:
                        seen.add(identity)
                        await emit(
                            kind="rejected",
                            parent=parent,
                            plan=child,
                            reason=reason,
                            round_index=round_index,
                        )
                        continue
                    seen.add(identity)
                    children.append(child)
                    if len(children) == min(2, 64 - len(plans)):
                        break
                frozen = await checkpoint(
                    key + ":children", {"plans": [p.model_dump(mode="json") for p in children]}
                )
            completed, children = [], []
            for raw in frozen["plans"]:
                child = Plan.model_validate(raw)
                child_closed = await checkpoint(key + ":child:" + child.digest)
                if child_closed:
                    measurement = Measurement(**child_closed["measurement"])
                    if on_child_measured is not None:
                        await on_child_measured(
                            parent, child, measurement, round_index, parent_index
                        )
                    result.measurements.append(measurement)
                    completed.append(measurement)
                    children.append(child)
                    if child.digest not in {p.digest for p in plans}:
                        plans.append(child)
                    continue
                live = await available()
                child_bound = None
                try:
                    child_bound = candidate_bound(child, len(train) + len(development))
                    refused = opt.authorize_dispatch([child_bound], live)
                except ValueError as exc:
                    if str(exc) != "feedback_child_allowance_exceeded":
                        raise
                    refused = [str(exc)]
                if refused:
                    result.reason = refused[0]
                    if result.reason == opt.INSUFFICIENT_MONEY and child_bound is not None:
                        result.shortfall_usd = _shortfall(child_bound, live)
                    await emit(
                        kind="unavailable",
                        parent=parent,
                        reason=result.reason,
                        round_index=round_index,
                    )
                    return result
                if child.digest not in {p.digest for p in plans}:
                    plans.append(child)
                await emit(
                    kind="candidate",
                    parent=parent,
                    plan=child,
                    reason="feedback_child",
                    round_index=round_index,
                )
                if not (simulated is not None and simulated(child)):
                    await measure(child, train, "search:feedback-training")
                measurement = await measure(child, development, validation_phase)
                result.measurements.append(measurement)
                completed.append(measurement)
                children.append(child)
                if on_child_measured is not None:
                    await on_child_measured(parent, child, measurement, round_index, parent_index)
                await checkpoint(
                    key + ":child:" + child.digest, {"measurement": asdict(measurement)}
                )
                await emit(
                    kind="completed",
                    parent=parent,
                    plan=child,
                    measurement=measurement,
                    reason="feedback_child",
                    round_index=round_index,
                )
            await checkpoint(
                key + ":closed",
                {
                    "plans": [p.model_dump(mode="json") for p in children],
                    "measurements": [asdict(m) for m in completed],
                },
            )
    return result

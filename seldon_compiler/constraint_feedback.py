"""Frozen constraint feedback targets and numeric-only binding evidence.

Targets use training measurements; child deltas use development measurements.
Neither representation retains inputs, outputs, labels or arbitrary task fields.
"""

import math

from .search import ConstraintBounds, _constraint_interval, _constraint_limits, _constraint_metrics
from .task_metrics import CONSTRAINT_DIRECTIONS, metric_spec


def eligible_parent(measurement):
    """D4: terminal comparable evidence with at most one percent execution failures."""
    task = measurement.task_evaluation
    comparable = (
        task.get("role") == "development"
        and bool(task.get("comparable", task.get("complete", False)))
        if task is not None
        else not measurement.unresolved
    )
    return bool(
        comparable
        and measurement.samples > 0
        and _finite(measurement.quality)
        and measurement.execution_failures / measurement.samples <= 0.01
    )


def _finite(value):
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _number(value):
    return round(value, 6) if _finite(value) else None


def constraint_status(point, bound, limit, minimum):
    if not _finite(point) or not _finite(limit):
        return "unresolved"
    if (point < limit) if minimum else (point > limit):
        return "violated"
    if not _finite(bound):
        return "unresolved"
    return "met" if ((bound >= limit) if minimum else (bound <= limit)) else "tight"


def _resolved_limits(constraint, baseline):
    limits, missing = _constraint_limits(constraint, baseline)
    # Relative constraints remain visible when the reference has no metric.
    if missing:
        if constraint.reference_min_ratio is not None:
            limits.append((None, True))
        if constraint.reference_max_ratio is not None:
            limits.append((None, False))
    return limits


def constraint_entries(measurement, reference, preferences, evaluation):
    """One numeric entry per declared limit, using the same widened bounds as selection."""
    metrics = _constraint_metrics(measurement)
    baseline = _constraint_metrics(reference) if reference is not None else {}
    bounds = ConstraintBounds(evaluation=evaluation, selection_uncertainty=True)
    entries = []
    for constraint in preferences.metric_constraints:
        limits = _resolved_limits(constraint, baseline)
        point = metrics.get(constraint.metric)
        interval = _constraint_interval(measurement, constraint.metric, bounds)
        for limit, minimum in limits:
            bound = (interval or {}).get("lower" if minimum else "upper")
            headroom = None
            if _finite(point) and _finite(limit):
                headroom = point - limit if minimum else limit - point
            entries.append(
                {
                    "metric": constraint.metric,
                    "direction": CONSTRAINT_DIRECTIONS.get(constraint.metric),
                    "limit": _number(limit),
                    "limit_kind": "minimum" if minimum else "maximum",
                    "parent_value": _number(point),
                    "bound_95": _number(bound),
                    "bound_side": "lower" if minimum else "upper",
                    "headroom": _number(headroom),
                    "status": constraint_status(point, bound, limit, minimum),
                }
            )
    return entries


def target_block(measurement, reference, preferences, evaluation):
    """Training-only proposer target; fail closed on an accidentally held-out measurement."""
    task = measurement.task_evaluation or {}
    if task.get("role") != "training":
        raise ValueError("feedback_target_requires_training")
    if reference is not None and (reference.task_evaluation or {}).get("role") != "training":
        raise ValueError("feedback_target_requires_training")
    metric = metric_spec(evaluation.metric)
    return {
        "evidence_role": "training",
        "examples": (task.get("support") or {}).get("examples"),
        "objective": {
            "metric": evaluation.metric,
            "direction": metric.direction,
            "parent_value": _number(task.get("primary_objective", task.get("objective_score"))),
            "goal": "raise" if metric.direction == "higher" else "lower",
        },
        "constraints": constraint_entries(measurement, reference, preferences, evaluation),
    }


def binding_records(
    training, development, child, reference, preferences, evaluation, *, reference_development=None
):
    """Numeric records for a parent (child=None) or a measured child's development deltas.

    ``constraint_delta`` is child minus parent in natural metric units; binding
    uses direction-normalized deterioration. ``objective_delta`` is likewise in
    natural units and direction-normalized only for the binding decision.
    """
    metric = metric_spec(evaluation.metric)
    entries = constraint_entries(training, reference, preferences, evaluation)
    parent_metrics = _constraint_metrics(development)
    child_metrics = _constraint_metrics(child) if child is not None else {}
    parent_objective = (development.task_evaluation or {}).get("primary_objective")
    child_objective = (child.task_evaluation or {}).get("primary_objective") if child else None
    # Earlier task formats store the same natural-unit objective under objective_score.
    if parent_objective is None:
        parent_objective = (development.task_evaluation or {}).get("objective_score")
    if child is not None and child_objective is None:
        child_objective = (child.task_evaluation or {}).get("objective_score")
    objective_delta = (
        child_objective - parent_objective
        if _finite(parent_objective) and _finite(child_objective)
        else None
    )
    improvement = (
        (objective_delta if metric.direction == "higher" else -objective_delta)
        if objective_delta is not None
        else None
    )
    development_baseline = (
        _constraint_metrics(reference_development) if reference_development is not None else {}
    )
    development_limits = [
        limit
        for constraint in preferences.metric_constraints
        for limit in _resolved_limits(constraint, development_baseline)
    ]
    records = []
    for entry, (limit, minimum) in zip(entries, development_limits, strict=True):
        before, after = parent_metrics.get(entry["metric"]), child_metrics.get(entry["metric"])
        delta = after - before if _finite(before) and _finite(after) else None
        deterioration = (-delta if minimum else delta) if delta is not None else None
        crossed = bool(
            delta is not None
            and _finite(limit)
            and ((before >= limit > after) if minimum else (before <= limit < after))
        )
        records.append(
            {
                "kind": "child" if child is not None else "parent",
                "objective_family": metric.family,
                "objective_metric": evaluation.metric,
                "constraint_metric": entry["metric"],
                "limit_kind": entry["limit_kind"],
                "limit": _number(limit),
                "parent_training_status": entry["status"],
                "objective_delta": _number(objective_delta),
                "constraint_delta": _number(delta),
                "crossed_limit": crossed,
                "binding": bool(
                    _finite(limit)
                    and improvement is not None
                    and improvement >= 0.01 - 1e-12
                    and (crossed or (deterioration is not None and deterioration >= 0.01 - 1e-12))
                ),
            }
        )
    return records

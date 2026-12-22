"""Opt-in optimizer-gaps-v1 selection; callers freeze inputs before search/repair.

The job owns durable checkpoints and metered execution. No helper changes legacy
selection or exposes its final development repair evidence to a planner.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Awaitable, Callable
from copy import deepcopy
from dataclasses import dataclass, replace

from seldon_runtime.provider_error import ProviderError

from .contracts import Plan, canonical, digest
from .search import Measurement
from .selection import UNKNOWN, WORSE, difference, quality, quality_label
from .task_metrics import MIN_GROUPS, MIN_POSITIVE_LABELS, evaluate_task

LOG = logging.getLogger(__name__)
PANEL_VERSION = "gap-development-panel-v1"
Measure = Callable[[Plan, list[dict], str], Awaitable[Measurement]]


def _cohort(row):
    evidence = row.task_evaluation or {}
    return tuple(evidence.get(k) for k in ("cohort", "role", "metric_definition"))


def _terminal(row):
    """Terminal failures count in quality; unfinished/not-measured rows cannot establish a tie."""
    evidence = row.task_evaluation or {}
    coverage = evidence.get("coverage") or {}
    terminal_failures = coverage.get("execution_failures", 0) + coverage.get(
        "invalid_predictions", 0
    )
    return bool(
        evidence.get("role") == "development"
        and evidence.get("comparable")
        and not coverage.get("unresolved", 0)
        and not coverage.get("missing_labels", 0)
        and coverage.get("total", row.samples) == row.samples
        and row.unresolved <= terminal_failures
    )


def _finite(value):
    return value if value is not None and math.isfinite(value) else math.inf


def paired_order(rows, reference, context):
    """Order leader-anchored 2-point paired ties; unknown and worse keep their recorded labels."""
    rows = list(rows)
    if len({r.key for r in rows}) != len(rows):
        raise ValueError("gap_duplicate_selection_program")

    def cost_key(row):
        return (_finite(row.cost), _finite(row.p95_ms), row.key)

    known, unknown, labels = [], [], {}
    for row in rows:
        comparable = (
            reference is not None
            and _terminal(reference)
            and _terminal(row)
            and quality(reference) is not None
            and quality(row) is not None
            and _cohort(row) == _cohort(reference)
        )
        labels[row.key] = quality_label(row, reference, context) if comparable else (UNKNOWN, None)
        (known if comparable and labels[row.key][0] != UNKNOWN else unknown).append(row)
    remaining = sorted(known, key=lambda row: (-quality(row), *cost_key(row)))
    ordered = []
    while remaining:
        leader = remaining[0]
        tied = [leader]
        for candidate in remaining[1:]:
            interval = difference(candidate, leader, context)
            if interval and interval.get("lower") is not None and interval["lower"] >= -0.02:
                tied.append(candidate)
        ordered.extend(sorted(tied, key=cost_key))
        keys = {row.key for row in tied}
        remaining = [row for row in remaining if row.key not in keys]
    good = [row for row in ordered if labels[row.key][0] != WORSE]
    worse = [row for row in ordered if labels[row.key][0] == WORSE]
    return [*good, *sorted(unknown, key=cost_key), *worse], labels


def freeze_panel(development, *, max_rows=64):
    """Copy whole labeled development groups in manifest order; checkpoint before search."""
    if type(max_rows) is not int or not 0 < max_rows <= 64:
        raise ValueError("gap_development_row_limit")
    examples, groups, identities = list(development), {}, set()
    for example in examples:
        if example.get("role") != "development" or "expected" not in example:
            raise ValueError("gap_labeled_development_required")
        if not isinstance(example.get("group"), str) or not example["group"]:
            raise ValueError("gap_development_group_required")
        identity = digest(example["input"])
        if identity in identities:
            raise ValueError("gap_duplicate_development_input")
        identities.add(identity)
        groups.setdefault(example["group"], []).append(example)
    chosen, count = set(), 0
    for group, members in groups.items():
        if count + len(members) > max_rows:
            break
        chosen.add(group)
        count += len(members)
    selected = deepcopy([e for e in examples if e["group"] in chosen])
    cohort = digest(
        [
            {
                "input": digest(e["input"]),
                "group": e["group"],
                "label": e["expected"],
                "weight": e.get("weight", 1),
                "value": e.get("value"),
                "role": "development",
            }
            for e in selected
        ]
    )
    panel = {
        "version": PANEL_VERSION,
        "rows": selected,
        "row_ids": [digest(e["input"]) for e in selected],
        "cohort": cohort,
        "row_limit": max_rows,
    }
    return {**panel, "digest": digest(panel)}


def freeze_shortlist(plans):
    """The caller checkpoints this exact order before acquiring any repair evidence."""
    plans = tuple(plans)
    if len(plans) > 4 or len({p.digest for p in plans}) != len(plans):
        raise ValueError("gap_shortlist_limit_or_duplicate")
    return plans


@dataclass(frozen=True)
class RepairResult:
    candidates: tuple[Measurement, ...]
    reference: Measurement | None
    labels: dict
    summary: dict
    original: tuple[Measurement, ...]


def _metric_definition(context, semantics):
    if context.evaluation is None:
        return None
    return evaluate_task(
        context.evaluation,
        [],
        cohort="definition",
        role="development",
        semantics=semantics,
        selection=True,
    )["metric_definition"]


def _matches(measurement, plan, panel, definition):
    return bool(
        measurement.key == plan.digest
        and measurement.samples == len(panel["rows"])
        and _cohort(measurement) == (panel["cohort"], "development", definition)
    )


def _cause(measurement, plan, panel, definition):
    if not _matches(measurement, plan, panel, definition):
        return "unmatched_development_evidence"
    if not _terminal(measurement):
        return "incomplete_panel"
    if quality(measurement) is None:
        return "insufficient_development_support"
    if set((measurement.task_evaluation or {}).get("group_stats", {})) != {
        e["group"] for e in panel["rows"]
    }:
        return "unpaired_development_evidence"
    return None


def _unknown(measurement, cause, count):
    if measurement is None:
        return None
    evidence = {
        **(measurement.task_evaluation or {}),
        "comparable": False,
        "gap_repair_cause": cause,
    }
    return replace(
        measurement, task_evaluation=evidence, unresolved=max(measurement.unresolved, count)
    )


async def repair_shortlist(
    plans,
    reference,
    panel,
    measure: Measure,
    *,
    existing=(),
    context,
    semantics="evaluation-semantics-v2",
):
    """Await bounded development repair and preserve original evidence.

    ``measure(plan, rows, phase)`` must await the actual Measurement and reuse
    exact per-row development receipts before sending missing rows. The job's
    existing durable ``measure``/``remote_one`` is that seam: keep its original
    search:development/reference:development phases so settled rows are not
    bought again. WorkPending/cancellation propagate for durable resume.
    """
    if panel.get("version") != PANEL_VERSION or panel.get("digest") != digest(
        {k: v for k, v in panel.items() if k != "digest"}
    ):
        raise ValueError("gap_frozen_panel_changed")
    if freeze_panel(panel["rows"], max_rows=panel["row_limit"]) != panel:
        raise ValueError("gap_frozen_panel_changed")
    plans = freeze_shortlist(plans)
    if reference.digest in {p.digest for p in plans}:
        raise ValueError("gap_reference_in_shortlist")
    original = tuple(existing)
    definition = _metric_definition(context, semantics)
    groups = {e["group"] for e in panel["rows"]}
    binary = getattr(context.evaluation, "metric", None) in {"binary_f1", "value_weighted_recall"}
    positives = sum(
        canonical(e["expected"]) == canonical(getattr(context.evaluation, "positive_label", None))
        for e in panel["rows"]
    )
    supported = (
        definition is not None
        and len(groups) >= MIN_GROUPS
        and (not binary or positives >= MIN_POSITIVE_LABELS)
    )
    measured, summary = {}, {}
    for program in [reference, *plans]:
        candidates = [m for m in original if m.key == program.digest]
        prior = next(
            (m for m in candidates if _matches(m, program, panel, definition) and _terminal(m)),
            None,
        )
        retained = prior or (candidates[-1] if candidates else None)
        reused = prior is not None
        cause, requested = None, 0
        if not supported:
            cause = "insufficient_development_support"
        elif prior is None:
            if program is not reference and summary[reference.digest]["cause"]:
                cause = "reference_unavailable"
            else:
                requested = len(panel["rows"])
                try:
                    retained = await measure(
                        program,
                        deepcopy(panel["rows"]),
                        "reference:development" if program is reference else "search:development",
                    )
                except (ProviderError, TimeoutError) as exc:
                    cause = exc.code if isinstance(exc, ProviderError) else "dependency_timeout"
                    LOG.warning(
                        "gap_selection_repair_unavailable",
                        extra={
                            "operation": "gap_selection_repair_failed",
                            "entity_id": program.digest,
                            "correlation_id": str(context.seed),
                            "error_type": type(exc).__name__,
                        },
                    )
                except ValueError as exc:
                    if str(exc) not in {
                        "budget_exhausted",
                        "insufficient_money",
                        "insufficient_attempts",
                        "insufficient_time",
                        "unknown_resource_bound",
                        "qualification_reserved",
                        "attempt_limit",
                        "provider_capacity",
                        "phase_budget_exhausted",
                        "gap_phase_money_exhausted",
                    }:
                        raise
                    cause = str(exc)
                    LOG.warning(
                        "gap_selection_repair_unavailable",
                        extra={
                            "operation": "gap_selection_repair_failed",
                            "entity_id": program.digest,
                            "correlation_id": str(context.seed),
                            "error_type": type(exc).__name__,
                        },
                    )
        if cause is None:
            if not isinstance(retained, Measurement):
                raise TypeError("gap_measurement_result_required")
            cause = _cause(retained, program, panel, definition)
        unfinished = 0
        if cause == "incomplete_panel" and retained is not None:
            coverage = (retained.task_evaluation or {}).get("coverage") or {}
            unfinished = max(
                retained.unresolved,
                coverage.get("unresolved", 0),
                len(panel["rows"]) - retained.samples,
                1,
            )
        elif cause and cause != "insufficient_development_support":
            unfinished = len(panel["rows"])
        measured[program.digest] = _unknown(retained, cause, unfinished) if cause else retained
        summary[program.digest] = {
            "cause": cause,
            "row_budget": len(panel["rows"]),
            "requested_rows": requested,
            "reused_aggregate": reused,
            "unfinished_rows": unfinished,
        }
    own_reference = measured[reference.digest]
    labels = {}
    for program in plans:
        own = measured[program.digest]
        cause = summary[program.digest]["cause"]
        reference_cause = summary[reference.digest]["cause"]
        labels[program.digest] = (
            quality_label(own, own_reference, context)
            if own is not None and not cause and not reference_cause
            else (UNKNOWN, None)
        )
    return RepairResult(
        tuple(measured[p.digest] for p in plans if measured[p.digest] is not None),
        own_reference,
        labels,
        summary,
        original,
    )

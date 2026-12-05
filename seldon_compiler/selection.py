"""report-selection-v2: quality-first ordering, quality labels and paired ties.

Implements the recorded product decisions D1, D2 and D4 and the evidence rules
E01, E03 and E07 of the selection-integrity plan. Runs without a frozen
``selection_contract`` never reach this module, so their recorded ordering is
unchanged. Labels change ordering and presentation only; activation stays an
explicit user decision.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .task_metrics import CONFIDENCE, paired_bootstrap, ranking_quality

ROLE_PRIORITY = {"development": 3, "confirmation": 2, "training": 1}
WORSE, NOT_WORSE, UNKNOWN = "worse", "not_worse", "unknown"


@dataclass(frozen=True)
class SelectionContext:
    """Frozen inputs a v2 selection needs beyond Measurements."""

    evaluation: object | None = None
    seed: str = "selection"
    classes: tuple | None = None
    # constraint-bounds-v1: metric constraints are met only on their 95% bound.
    constraint_bounds: bool = False
    selection_uncertainty: bool = False
    # Research-only; unmarked runs retain the recorded ordering.
    gap_ordering: bool = False
    specialist_inclusion: bool = False

    def bounds(self):
        """``ConstraintBounds`` for preference checks, or ``None`` (point rules)."""
        if not self.constraint_bounds or self.evaluation is None:
            return None
        from .search import ConstraintBounds

        return ConstraintBounds(
            evaluation=self.evaluation,
            classes=self.classes,
            selection_uncertainty=self.selection_uncertainty,
        )


def _finite(value):
    return value if value is not None and math.isfinite(value) else float("inf")


def _role(row):
    return (row.task_evaluation or {}).get("role")


def complete(row):
    """Every scheduled input reached a terminal, scored outcome (E01)."""
    return not row.failures and not row.execution_failures and not row.unresolved


def role_matched_best(rows):
    """E03: development evidence is authoritative; training never replaces it."""
    best = {}
    for row in rows:
        prior = best.get(row.key)
        rank = (
            ROLE_PRIORITY.get(_role(row), 0),
            complete(row),
            row.samples,
            row.fidelity,
        )
        if prior is None or rank > prior[0]:
            best[row.key] = (rank, row)
    return {key: value[1] for key, value in best.items()}


def quality(row):
    """Ranking quality: primary-path utility for task evidence, else point quality."""
    if row.task_evaluation:
        return ranking_quality(row.task_evaluation)
    return row.quality


def _cohort(row):
    task = row.task_evaluation or {}
    return (task.get("cohort"), task.get("role"), task.get("metric_definition"))


def comparable_cohort(rows, reference=None):
    """Rows sharing the most common comparable development cohort (with the reference)."""
    groups = {}
    for row in rows:
        if quality(row) is None:
            continue
        task = row.task_evaluation
        if task is not None:
            if task.get("role") != "development" or not task.get("comparable", True):
                continue
            key = _cohort(row)
        else:
            if row.unresolved >= row.samples:
                continue
            key = (row.cohort, row.samples, row.fidelity)
        groups.setdefault(key, []).append(row)
    if not groups:
        return []
    if reference is not None:
        target = (
            _cohort(reference)
            if reference.task_evaluation
            else (reference.cohort, reference.samples, reference.fidelity)
        )
        if target in groups:
            return groups[target]
    _, members = max(groups.items(), key=lambda item: (len(item[1]), str(item[0])))
    return members


def paired_evidence_compatible(left, right, evaluation):
    """Match frozen evaluator and scheduled support, including terminal failures."""
    from .task_metrics import _definition_v1, _definition_v2, _definition_v3

    if evaluation is None or not left or not right:
        return False
    for field in ("version", "metric_definition", "role", "cohort"):
        if not left.get(field) or left[field] != right.get(field):
            return False
    definitions = {
        "task-evaluation-v1": _definition_v1,
        "task-evaluation-v2": _definition_v2,
        "task-evaluation-v3": _definition_v3,
    }
    definition = definitions.get(left["version"])
    if definition is None or left["metric_definition"] != definition(evaluation):
        return False
    if (
        left["role"] not in ROLE_PRIORITY
        or left.get("support") != right.get("support")
        or left.get("classes") != right.get("classes")
    ):
        return False
    a, b = left.get("group_stats"), right.get("group_stats")
    if not a or not b or a.keys() != b.keys():
        return False
    for task in (left, right):
        coverage, support = task.get("coverage") or {}, task.get("support") or {}
        total = coverage.get("total")
        if (
            not task.get("comparable")
            or not isinstance(total, int)
            or total <= 0
            or coverage.get("unresolved", 0)
            or coverage.get("missing_labels", 0)
            or support.get("examples") != total
            or support.get("groups") != len(a)
        ):
            return False
    return all(a[key].get("t") is not None and a[key].get("t") == b[key].get("t") for key in a)


def difference(left, right, context, *, alpha=1 - CONFIDENCE):
    """Paired group bootstrap of ``left - right`` ranking utility; ``None`` if unpaired."""
    a, b = left.task_evaluation or {}, right.task_evaluation or {}
    if context.evaluation is None or not a.get("group_stats") or not b.get("group_stats"):
        return None
    if a.get("cohort") != b.get("cohort"):
        return None
    if context.specialist_inclusion and not paired_evidence_compatible(a, b, context.evaluation):
        return None
    return paired_bootstrap(
        context.evaluation,
        a["group_stats"],
        b["group_stats"],
        seed=f"{context.seed}:{left.key}:{right.key}",
        classes=context.classes,
        alpha=alpha,
    )


def tied(left, right, context):
    """E07: a quality difference not distinguishable from zero is a tie."""
    interval = difference(left, right, context)
    if interval is None or interval.get("lower") is None:
        qa, qb = quality(left), quality(right)
        return qa is not None and qb is not None and qa == qb
    return interval["lower"] <= 0 <= interval["upper"]


def compare(leader, row, context):
    """Leader-minus-row evidence; unpaired rows tie only at exact equality.

    Equivalence (the whole interval within +/-0.02) takes precedence over a
    directional difference. ``unpaired`` is not a statistical evidence label;
    report boundaries render it as null.
    """
    interval = difference(leader, row, context)
    if interval is None or interval.get("lower") is None or interval.get("upper") is None:
        left, right = quality(leader), quality(row)
        return (
            "equivalent"
            if not context.specialist_inclusion and left is not None and left == right
            else "unpaired"
        )
    lower, upper = interval["lower"], interval["upper"]
    if -0.02 <= lower and upper <= 0.02:
        return "equivalent"
    if lower > 0:
        return "better"
    if upper < 0:
        return "worse"
    return "inconclusive"


def quality_label(candidate, reference, context):
    """D2: ``worse`` only when the upper bound of candidate-minus-reference < 0."""
    if reference is None or quality(candidate) is None or quality(reference) is None:
        return UNKNOWN, None
    if candidate.task_evaluation is None:
        if candidate.cohort != reference.cohort or candidate.samples != reference.samples:
            return UNKNOWN, None
        # Unlabeled evaluators have no paired interval here; a point estimate below
        # the reference is not evidence of being worse.
        return NOT_WORSE, None
    if _cohort(candidate)[0] != _cohort(reference)[0]:
        return UNKNOWN, None
    interval = difference(candidate, reference, context)
    if interval is None or interval.get("upper") is None:
        return UNKNOWN, interval
    return (WORSE if interval["upper"] < 0 else NOT_WORSE), interval


def _calls(plan):
    if plan is None:
        return math.inf
    return sum(step.op in {"llm", "choice", "extract"} for step in plan.steps)


def declares_preferences(preferences):
    return bool(
        preferences.quality is not None
        or preferences.max_cost_ratio is not None
        or preferences.max_latency_ratio is not None
        or preferences.max_cost_per_1000 is not None
        or preferences.max_p95_ms is not None
        or preferences.metric_constraints
    )


def has_quality_floor(preferences, evaluation):
    if preferences is None:
        return False
    if preferences.quality is not None:
        return True
    metric = getattr(evaluation, "metric", None)
    return any(
        c.metric == metric and (c.minimum is not None or c.reference_min_ratio is not None)
        for c in preferences.metric_constraints
    )


def order(rows, reference, plans, preferences, context):
    """Full D1/D2/E07 ordering with labels. Returns ``(ordered, labels)``."""
    from .search import objective_rank, preference_failures

    by_plan = {p.digest: p for p in plans}

    def tie_key(row):
        return (
            _finite(row.cost),
            _finite(row.p95_ms),
            _calls(by_plan.get(row.key)),
            row.key,
        )

    cohort = comparable_cohort([*rows, *([reference] if reference else [])], reference)
    in_cohort = {row.key for row in cohort if row.key != getattr(reference, "key", None)}
    ranked = [row for row in rows if row.key in in_cohort]
    unknown = [row for row in rows if row.key not in in_cohort]
    labels = {}
    for row in rows:
        labels[row.key] = (
            quality_label(row, reference, context) if row.key in in_cohort else (UNKNOWN, None)
        )

    def quality_first(items):
        remaining = sorted(items, key=lambda r: (-quality(r), *tie_key(r)))
        result = []
        while remaining:
            leader = remaining[0]
            cluster = [
                r
                for r in remaining
                if r is leader
                or (
                    compare(leader, r, context) == "equivalent"
                    if context.selection_uncertainty
                    else tied(leader, r, context)
                )
            ]
            result.extend(sorted(cluster, key=tie_key))
            remaining = [r for r in remaining if r not in cluster]
        return result

    constrained = preferences is not None and declares_preferences(preferences)
    meeting = (
        [
            row
            for row in ranked
            if not preference_failures(row, reference, preferences, bounds=context.bounds())
        ]
        if constrained
        else ranked
    )
    below = [row for row in ranked if row not in meeting]
    if has_quality_floor(preferences, context.evaluation):
        # D1/D3: with a declared floor, plans meeting it follow the declared objective.
        ordered = sorted(meeting, key=lambda r: objective_rank(r, preferences))
    else:
        ordered = quality_first(meeting)
    # Plans below a declared preference follow, still quality first.
    if context.bounds() is not None and constrained:
        # constraint-bounds-v1: when nothing meets a bound, plans whose point
        # estimate still meets every preference precede outright violations, so a
        # high-quality program far outside a limit is never listed first.
        point_meeting = [r for r in below if not preference_failures(r, reference, preferences)]
        ordered += quality_first(point_meeting)
        ordered += quality_first([r for r in below if r not in point_meeting])
    else:
        ordered += quality_first(below)
    # Quality-unknown plans: complete programs before failing ones (E01).
    unknown = sorted(unknown, key=lambda r: (not complete(r), *tie_key(r)))
    good = [r for r in ordered if labels[r.key][0] != WORSE]
    worse = [r for r in ordered if labels[r.key][0] == WORSE]
    # D2: a worse plan is never listed first; worse plans follow every other plan.
    return [*good, *unknown, *worse], labels


def candidate_rows(measurements, reference, plans):
    """Shared shortlist eligibility and authoritative development reference."""
    original = next((p for p in plans if p.digest == reference.key), None)
    original_steps = getattr(original, "steps", None)
    allowed = {
        p.digest
        for p in plans
        if original_steps is None or getattr(p, "steps", None) != original_steps
    }
    rows = [
        row
        for row in role_matched_best(
            r for r in measurements if r.key != reference.key and r.key in allowed and r.samples > 0
        ).values()
    ]
    primary = [r for r in rows if r.primary_successes > 0]
    if primary:
        rows = primary
    # B07: judge plans against the reference measured on their own role and
    # cohort. Callers pass the training reference; against it every development
    # row was not comparable and preferences were never applied (R7b).
    own = role_matched_best(r for r in measurements if r.key == reference.key).get(reference.key)
    if own is not None and _role(own) == "development":
        reference = own
    return rows, reference


def is_direct(plan, original=None):
    """Model substitution preserves the reference workflow, including its kernels."""
    if original is None:
        return bool(plan.steps) and all(step.op == "llm" and not step.prompt for step in plan.steps)

    def structure(value):
        data = value.model_dump(mode="json")
        data.pop("fallback", None)
        # These versions share sequential semantics; graph versions remain distinct.
        if data.get("version") in {"function-plan-v1", "function-plan-v2"}:
            data["version"] = "sequential"
        for step in data["steps"]:
            if step["op"] == "llm":
                step.pop("model", None)
        return data

    return bool(plan.steps) and structure(plan) == structure(original)


def best_direct(measurements, reference, plans, preferences, context):
    """Best eligible direct program under the same order, excluding the reference."""
    original = next((plan for plan in plans if plan.digest == reference.key), None)
    direct = [plan for plan in plans if is_direct(plan, original)]
    keys = {plan.digest for plan in direct}
    rows, own_reference = candidate_rows(
        [row for row in measurements if row.key in keys or row.key == reference.key],
        reference,
        direct,
    )
    ordered, _ = order(rows, own_reference, direct, preferences, context)
    return ordered[0] if ordered else None


def select(
    measurements,
    reference,
    plans,
    *,
    preferences,
    context,
    limit=3,
):
    """Shortlist the pick, best direct (opt-in), cost and latency extrema.

    The new contract reserves four slots to retain every mandatory role when
    they are different programs. Historical runs retain the three-slot budget.
    """
    measurements = list(measurements)
    rows, reference = candidate_rows(measurements, reference, plans)
    if not rows:
        return [], {}
    if context.gap_ordering:
        from .gap_selection import paired_order

        ordered, labels = paired_order(rows, reference, context)
    else:
        ordered, labels = order(rows, reference, plans, preferences, context)
    chosen = ordered[:1]
    if context.selection_uncertainty:
        limit = max(4, limit)
        direct = best_direct(measurements, reference, plans, preferences, context)
        if direct is not None and direct not in chosen:
            chosen.append(direct)
            # Direct-only primary filtering can retain a failed direct program
            # absent from the wider pool. Publish it for comparison without
            # changing the primary-proven pick or the eligible ordering.
            if direct not in ordered:
                _, direct_labels = order([direct], reference, plans, preferences, context)
                ordered.append(direct)
                labels.update(direct_labels)
    pool = [r for r in rows if complete(r)] or rows
    for axis in (
        lambda r: (_finite(r.cost), _finite(r.p95_ms), r.key),
        lambda r: (_finite(r.p95_ms), _finite(r.cost), r.key),
    ):
        winner = min(pool, key=axis)
        if winner not in chosen and len(chosen) < limit:
            chosen.append(winner)
    for row in ordered:
        if row not in chosen and len(chosen) < limit:
            chosen.append(row)
    position = {row.key: index for index, row in enumerate(ordered)}
    chosen.sort(key=lambda r: position[r.key])
    return chosen, labels


def recommendation(labels):
    """D2: no alternative is recommended when every published one is ``worse``."""
    values = [label for label, _ in labels]
    if values and all(label == WORSE for label in values):
        return "none"
    return "available" if values else "none"

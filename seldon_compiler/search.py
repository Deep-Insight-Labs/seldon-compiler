"""Complete-program measurements and constrained selection; no predicted passes."""

from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass

from seldon_runtime.contracts import reference_plan

from .contracts import FunctionSpec, Plan, Policy, canonical


@dataclass(frozen=True)
class Measurement:
    key: str
    quality: float | None
    cost: float | None
    p95_ms: float | None
    samples: int
    groups: int
    failures: int = 0
    critical_failures: int = 0
    # AC-E06: ``critical_failures`` (the gate) split by cause, with the report's rules.
    critical_semantic_failures: int = 0
    critical_unresolved: int = 0
    critical_execution_failures: int = 0
    lower_quality: float | None = None
    fidelity: int = 0
    upper_quality: float | None = None
    p50_ms: float | None = None
    primary_successes: int = 0
    execution_failures: int = 0
    unresolved: int = 0
    passed: int | None = None
    cohort: str | None = None
    task_evaluation: dict | None = None
    # report-selection-v2: share of executions answered by failure fallback.
    fallback_rate: float | None = None


def _terminal(task):
    """report-selection-v2 payloads count failures as wrong answers (``comparable``).

    Requiring ``complete`` there let one reference execution failure in 625 rows
    mark every plan ``task_quality_not_comparable`` (R7), so no constraint was judged.
    """
    return task.get("comparable") if "comparable" in task else task.get("complete")


def task_comparable(row, reference, *, require_development=True):
    left, right = row.task_evaluation, reference.task_evaluation
    if left is None and right is None:
        return True
    if not left or not right or not _terminal(left) or not _terminal(right):
        return False
    return (
        left.get("role") == right.get("role")
        and (not require_development or left.get("role") == "development")
        and left.get("metric_definition") == right.get("metric_definition")
        and left.get("cohort") == right.get("cohort")
        and row.fidelity == reference.fidelity
        and row.samples == reference.samples
    )


@dataclass(frozen=True)
class ConstraintBounds:
    """constraint-bounds-v1: judge metric constraints on one-sided 95% bounds.

    ``evaluation`` selects the metric family for the group statistics.
    """

    evaluation: object
    classes: tuple | None = None
    selection_uncertainty: bool = False


def exact_ratio_bound(groups, metric, minimum):
    """One-sided 95% Clopper-Pearson bound at Kish effective group size.

    Group denominator mass, rather than row count or weight units, determines
    effective support. Scaling all weights leaves this bound unchanged. Missing
    support and non-ratio metrics provide no bound.
    """
    ratio = {
        "precision": ("tp", ("tp", "fp")),
        "recall": ("tp", ("tp", "fn")),
        "false_positive_rate": ("fp", ("fp", "tn")),
    }.get(metric)
    if ratio is None or not groups:
        return None
    numerator, denominators = ratio
    values = [
        (group.get(numerator, 0.0), *(group.get(key, 0.0) for key in denominators))
        for group in groups.values()
    ]
    if any(
        not isinstance(v, int | float) or not math.isfinite(v) or v < 0
        for row in values
        for v in row
    ):
        return None
    scale = max(v for row in values for v in row)
    if not scale:
        return None
    # Normalize before summing/squaring: finite, large customer weights must not
    # overflow or turn the effective sample size into NaN.
    normalized = [(row[0] / scale, math.fsum(v / scale for v in row[1:])) for row in values]
    if any(k > d for k, d in normalized):
        return None
    total = math.fsum(d for _, d in normalized)
    if not total:
        return None
    effective = total * total / math.fsum(d * d for _, d in normalized)
    proportion = min(1.0, math.fsum(k for k, _ in normalized) / total)
    successes = proportion * effective
    from scipy.stats import beta

    if minimum:
        return (
            0.0 if successes <= 0 else float(beta.ppf(0.05, successes, effective - successes + 1))
        )
    return (
        1.0
        if successes >= effective
        else float(beta.ppf(0.95, successes + 1, effective - successes))
    )


def _constraint_limits(constraint, baseline_metrics):
    """``(limit, is_minimum)`` pairs plus reasons a reference ratio is unusable."""
    limits = [(constraint.minimum, True), (constraint.maximum, False)]
    missing = []
    baseline = baseline_metrics.get(constraint.metric)
    for ratio, minimum in (
        (constraint.reference_min_ratio, True),
        (constraint.reference_max_ratio, False),
    ):
        if ratio is not None:
            if baseline is None:
                missing.append(constraint.metric + "_reference_unavailable")
            else:
                limits.append((baseline * ratio, minimum))
    return [(v, m) for v, m in limits if v is not None], missing


def _constraint_interval(row, metric, bounds):
    task = row.task_evaluation or {}
    groups = task.get("group_stats")
    if not groups:
        return None
    from .task_metrics import metric_bootstrap, metric_spec

    interval = metric_bootstrap(
        bounds.evaluation,
        groups,
        metric,
        seed=f"constraint:{row.key}:{task.get('cohort')}:{metric}",
        classes=bounds.classes,
    )
    if bounds.selection_uncertainty and metric_spec(bounds.evaluation.metric).family in {
        "binary",
        "set",
        "spans",
        "records",
    }:
        exact_lower = exact_ratio_bound(groups, metric, True)
        exact_upper = exact_ratio_bound(groups, metric, False)
        if exact_lower is not None and exact_upper is not None:
            interval = dict(interval or {})
            lower, upper = interval.get("lower"), interval.get("upper")
            interval["lower"] = min(lower, exact_lower) if lower is not None else exact_lower
            interval["upper"] = max(upper, exact_upper) if upper is not None else exact_upper
            interval["method"] = "group_bootstrap_kish_exact"
    return interval


def _constraint_metrics(row):
    """Primary-path metrics under report-selection-v2 (a failed negative is a false
    positive, E02), matching the group statistics the bounds resample."""
    task = row.task_evaluation or {}
    return task.get("primary_metrics") or task.get("metrics", {})


def confidently_violates(row, reference, policy, bounds):
    """True when even the favourable bound is outside a metric constraint.

    Uses whatever role the row was measured on (feedback parents usually only
    have training evidence). Missing group statistics are never a violation.
    """
    baseline_metrics = _constraint_metrics(reference)
    for constraint in policy.metric_constraints:
        limits, _ = _constraint_limits(constraint, baseline_metrics)
        if not limits:
            continue
        interval = _constraint_interval(row, constraint.metric, bounds)
        if not interval or interval.get("lower") is None:
            continue
        for limit, minimum in limits:
            if (interval["upper"] < limit) if minimum else (interval["lower"] > limit):
                return True
    return False


def preference_failures(row, reference, policy, *, require_development=True, bounds=None):
    """Named reasons are evidence findings, not new deployment vetoes.

    With ``bounds`` (constraint-bounds-v1) a metric constraint that its point
    estimate meets must also be met by the one-sided 95% bound on the
    unfavourable side: upper for a maximum, lower for a minimum.
    """
    failures = []
    if not task_comparable(row, reference, require_development=require_development):
        failures.append("task_quality_not_comparable")
    quality = row.quality if policy.acceptance == "point" else row.lower_quality
    if policy.quality is not None and (quality is None or quality < policy.quality):
        failures.append("quality_below_target")
    for name, current, absolute, relative, baseline in (
        (
            "cost",
            row.cost,
            policy.max_cost_per_1000 / 1000 if policy.max_cost_per_1000 is not None else None,
            policy.max_cost_ratio,
            reference.cost,
        ),
        (
            "latency",
            row.p95_ms,
            policy.max_p95_ms,
            policy.max_latency_ratio,
            reference.p95_ms,
        ),
    ):
        if absolute is not None and (
            current is None or not math.isfinite(current) or current > absolute
        ):
            failures.append(name + "_above_absolute_target")
        if relative is not None and (
            current is None
            or baseline is None
            or not math.isfinite(current)
            or not math.isfinite(baseline)
            or current > baseline * relative
        ):
            failures.append(name + "_above_relative_target")
    metrics = _constraint_metrics(row)
    baseline_metrics = _constraint_metrics(reference)
    for constraint in policy.metric_constraints:
        value = metrics.get(constraint.metric)
        limits, missing = _constraint_limits(constraint, baseline_metrics)
        failures.extend(missing)
        if value is None or not math.isfinite(value):
            failures.append(constraint.metric + "_unavailable")
        elif any((value < limit if minimum else value > limit) for limit, minimum in limits):
            failures.append(constraint.metric + "_outside_target")
        elif bounds is not None and limits:
            interval = _constraint_interval(row, constraint.metric, bounds)
            if not interval or interval.get("lower") is None or interval.get("upper") is None:
                failures.append(constraint.metric + "_bound_unavailable")
            elif any(
                (interval["lower"] < limit if minimum else interval["upper"] > limit)
                for limit, minimum in limits
            ):
                failures.append(constraint.metric + "_bound_outside_target")
    return failures


def objective_rank(row, policy):
    cost = row.cost if row.cost is not None and math.isfinite(row.cost) else float("inf")
    latency = row.p95_ms if row.p95_ms is not None and math.isfinite(row.p95_ms) else float("inf")
    if policy.objective == "quality":
        quality = (
            row.quality if row.quality is not None and math.isfinite(row.quality) else -float("inf")
        )
        return (-quality, cost, latency, row.key)
    # Measured quality breaks ties on the objective before noisy latency or the
    # digest does: equal-cost programs used to be ordered by their hash.
    measured = row.quality is not None and math.isfinite(row.quality)
    quality = -row.quality if measured else float("inf")
    if policy.objective == "cost":
        return (cost, quality, latency, row.key)
    return (latency, cost, quality, row.key)


def meets_slo(row: Measurement, reference: Measurement, policy: Policy) -> bool:
    if reference.failures or row.failures or row.critical_failures or row.samples <= 0:
        return False
    values = [row.cost, row.p95_ms, reference.cost, reference.p95_ms]
    if any(v is None or not math.isfinite(v) or v < 0 for v in values):
        return False
    timing_policy = policy.model_copy(update={"quality": None, "metric_constraints": []})
    return not preference_failures(row, reference, timing_policy)


def qualify(row: Measurement, reference: Measurement, policy: Policy, *, bounds=None) -> bool:
    if row.task_evaluation and row.quality is None:
        return False
    return not preference_failures(row, reference, policy, bounds=bounds) and meets_slo(
        row, reference, policy
    )


def select_candidate(rows: list[Measurement], reference: Measurement, policy: Policy):
    feasible = [r for r in rows if r.key != reference.key and qualify(r, reference, policy)]
    return min(feasible, key=lambda r: objective_rank(r, policy), default=None)


def archive_frontier(rows: list[Measurement]):
    def dominates(a, b):
        if (
            a.quality is None
            or b.quality is None
            or a.cost is None
            or a.p95_ms is None
            or b.cost is None
            or b.p95_ms is None
        ):
            return False
        if (
            not task_comparable(a, b)
            or a.failures
            or b.failures
            or a.critical_failures
            or b.critical_failures
            or a.fidelity != b.fidelity
        ):
            return False
        return (
            a.quality >= b.quality
            and a.cost <= b.cost
            and a.p95_ms <= b.p95_ms
            and (a.quality > b.quality or a.cost < b.cost or a.p95_ms < b.p95_ms)
        )

    return [r for r in rows if not any(dominates(other, r) for other in rows)]


def role_matched_reference(history, row, reference):
    """The reference measured on the same task cohort and role as ``row`` (B07)."""
    task = row.task_evaluation or {}
    for candidate in history:
        if candidate.key != reference.key or not candidate.task_evaluation:
            continue
        other = candidate.task_evaluation
        if (
            other.get("cohort") == task.get("cohort")
            and other.get("role") == task.get("role")
            and candidate.fidelity == row.fidelity
            and candidate.samples == row.samples
        ):
            return candidate
    return reference


def finalists(
    history,
    reference,
    policy,
    plans,
    limit=4,
    *,
    selection_v2=False,
    bounds=None,
    exclude_violations=False,
):
    """Best completed fidelity per program; feasibility precedes objective rank.

    Incomplete later screens never erase useful completed measurements. Reserve
    one slot for a direct baseline and one uncertain alternative when available.
    Under report-selection-v2 each program's evidence is chosen by role first
    (development is authoritative, E03) and qualified against the reference
    measured on the same role and cohort, never across roles (B07).

    constraint-bounds-v1 (``bounds``): qualification uses bounded constraints,
    programs whose evidence confidently violates a constraint rank after every
    other program and never take the uncertain slot, and ``exclude_violations``
    (feedback parents) drops them entirely.
    """
    if selection_v2:
        from .selection import role_matched_best

        best = role_matched_best(r for r in history if r.key != reference.key)
        references = {
            key: role_matched_reference(history, row, reference) for key, row in best.items()
        }
    else:
        best, references = {}, {}
        for row in history:
            if row.key == reference.key:
                continue
            prior = best.get(row.key)
            if prior is None or (not row.failures, row.fidelity) > (
                not prior.failures,
                prior.fidelity,
            ):
                best[row.key] = row

    def qualifies(row):
        return qualify(row, references.get(row.key, reference), policy, bounds=bounds)

    violations = {
        key: bounds is not None
        and confidently_violates(row, references.get(key, reference), policy, bounds)
        for key, row in best.items()
    }

    def rank(row):
        return (
            not qualifies(row),
            violations[row.key],
            bool(row.failures or row.critical_failures),
            objective_rank(row, policy),
            -row.fidelity,
            row.key,
        )

    ordered = sorted(best.values(), key=rank)
    if exclude_violations:
        ordered = [r for r in ordered if not violations[r.key]]
    from .selection import is_direct

    original = next((p for p in plans if p.digest == reference.key), None)
    direct = {p.digest for p in plans if is_direct(p, original)}
    chosen = ordered[:1]
    for pool in (
        [r for r in ordered if r.key in direct and qualifies(r)],
        [
            r
            for r in ordered
            if not r.failures
            and not r.critical_failures
            and not qualifies(r)
            and not violations[r.key]
        ],
        ordered,
    ):
        for row in pool:
            if row not in chosen and len(chosen) < limit:
                chosen.append(row)
            if pool is not ordered:
                break
    return chosen


def original_plan(spec: FunctionSpec) -> Plan:
    return reference_plan(spec)


def candidates(
    spec: FunctionSpec, smaller_models: list[str], *, extra: list[Plan] = ()
) -> list[Plan]:
    """Bounded deterministic coverage before optional model-proposed recipes."""
    plans = [original_plan(spec)]
    for model in smaller_models[:3]:
        plans.append(
            reference_plan(
                spec,
                model_overrides={c.id: model for c in spec.calls},
                version="function-plan-v1",
            )
        )
    if smaller_models:
        for assignment in itertools.product(*[[c.model, smaller_models[0]] for c in spec.calls]):
            plans.append(
                reference_plan(
                    spec,
                    model_overrides={c.id: m for c, m in zip(spec.calls, assignment, strict=True)},
                    version="function-plan-v1",
                )
            )
    # Legal recipes are interleaved by topology. No dataset/task names enter construction.
    grouped = {}
    for plan in extra:
        grouped.setdefault(tuple(s.op for s in plan.steps), []).append(plan)
    for group in itertools.zip_longest(*grouped.values()):
        plans.extend(p for p in group if p is not None)
    plans = [
        p
        if p.version in {"function-plan-v3", "function-plan-v4", "function-plan-v5"}
        else p.model_copy(update={"version": "function-plan-v2"})
        for p in plans
    ]
    plans = [plans[0]] + [
        # Reference credentials are not hosted dependencies. Measure independent
        # replacements without adding an implicit incumbent fallback. Explicit
        # proposed fallback graphs still face managed pin/activation checks.
        p.model_copy(update={"fallback": spec.reference_binding is None})
        for p in plans[1:]
        if p.digest != plans[0].digest
    ]
    return list({p.digest: p for p in plans}.values())[:64]


def feature_values(plan: Plan):
    values = {}
    for i in range(16):
        step = plan.steps[i] if i < len(plan.steps) else None
        values[f"s{i}_op"] = step.op if step else "inactive"
        values[f"s{i}_model"] = (
            step.model if step and step.op in {"llm", "choice", "extract"} else None
        )
        values[f"s{i}_prompt"] = (
            ("refined" if step.prompt else "original")
            if step and step.op in {"llm", "choice"}
            else None
        )
        values[f"s{i}_inputs"] = canonical(step.inputs) if step else None
        for key, operators, default in (
            ("top_k", {"retrieve_candidates"}, 3),
            ("size", {"chunk_text"}, 4096),
            ("overlap", {"chunk_text"}, 128),
            ("casefold", {"normalize_text"}, True),
            ("unique", {"resolve_links", "exact_links"}, False),
            ("mode", {"extract", "choice"}, "legacy"),
            ("operator", {"compare"}, "eq"),
            ("path", {"map", "filter"}, ""),
            ("key", {"lookup"}, ""),
            ("fields", {"object", "assemble_records", "project_records"}, []),
            ("equals", {"filter"}, None),
        ):
            value = step.config.get(key, default) if step and step.op in operators else None
            values[f"s{i}_{key}"] = (
                (float(value) if type(value) in {int, float} else canonical(value))
                if value is not None
                else None
            )
    return values


def next_candidate(
    plans: list[Plan],
    observed: list[Measurement],
    reference: Measurement,
    policy: Policy,
    *,
    seed: int,
    exhaustive: bool,
    report_mode: bool = False,
    quality_reliable: bool = True,
    allowed: set[str] | None = None,
    diagnostics: dict | None = None,
    monetary_required: bool = True,
):
    """SMAC RF acquisition at one fidelity; predictions only schedule work.

    ``allowed`` restricts which remaining candidates may be chosen (for example the
    affordable subset) while ``plans`` stays the surrogate's encoding domain.
    ``diagnostics`` only records why the surrogate did or did not choose; passing it
    never changes the choice.
    """
    if not monetary_required:
        if (
            policy.objective == "cost"
            or policy.max_cost_per_1000 is not None
            or policy.max_cost_ratio is not None
        ):
            raise ValueError("price_required")
        if not report_mode:
            raise ValueError("physical_resources_require_report_mode")
    done = {r.key for r in observed}
    remaining = [
        p for p in plans if p.digest not in done and (allowed is None or p.digest in allowed)
    ]
    if not remaining:
        return None, "space_exhausted"
    rng = random.Random(seed + len(done))
    if exhaustive or (report_mode and not quality_reliable):
        return remaining[0], "complete_screen"
    if len(done) % 5 == 4:
        return rng.choice(remaining), "seeded_exploration"
    usable = [
        r
        for r in observed
        if not r.failures
        and r.quality is not None
        and (r.cost is not None or not monetary_required)
        and r.p95_ms is not None
        and (not r.task_evaluation or r.task_evaluation.get("complete"))
    ]
    if len(usable) < 4 or len({r.fidelity for r in usable}) != 1:
        return remaining[0], "warm_start"
    try:
        import numpy as np
        from ConfigSpace import (
            CategoricalHyperparameter,
            Configuration,
            ConfigurationSpace,
            Constant,
            InCondition,
            UniformFloatHyperparameter,
        )
        from scipy.stats import norm
        from smac.model.random_forest.random_forest import RandomForest

        features = {p.digest: feature_values(p) for p in plans}
        for index in range(16):
            filters = [p for p in plans if index < len(p.steps) and p.steps[index].op == "filter"]
            literals = [p.steps[index].config.get("equals") for p in filters]
            numeric = any(type(value) in {int, float} for value in literals)
            if None in literals or (
                numeric and any(type(value) not in {int, float} for value in literals)
            ):
                # Equality literals have JSON types; null is an active value, not
                # an inactive feature. Keep healthy legacy numeric domains intact.
                for plan, value in zip(filters, literals, strict=True):
                    features[plan.digest][f"s{index}_equals"] = canonical(value)
        cs = ConfigurationSpace(seed=seed)
        for key in next(iter(features.values())):
            options = {v[key] for v in features.values() if v[key] is not None}
            if not options:
                continue
            if len(options) == 1:
                parameter = Constant(key, next(iter(options)))
            elif all(isinstance(v, float) for v in options):
                parameter = UniformFloatHyperparameter(key, lower=min(options), upper=max(options))
            else:
                parameter = CategoricalHyperparameter(key, choices=sorted(options))
            cs.add(parameter)
            if any(v[key] is None for v in features.values()):
                parent = key.split("_", 1)[0] + "_op"
                allowed = sorted({v[parent] for v in features.values() if v[key] is not None})
                cs.add(InCondition(parameter, cs[parent], allowed))
        encoded = {
            k: Configuration(
                cs,
                values={name: value for name, value in v.items() if value is not None},
            ).get_array()
            for k, v in features.items()
        }
        x = np.array([encoded[r.key] for r in usable])
        predictions = {}
        for metric in ("quality", "cost", "p95_ms") if monetary_required else ("quality", "p95_ms"):
            model = RandomForest(
                cs,
                seed=seed,
                n_trees=32,
                min_samples_leaf=1,
                ratio_features=1.0,
                cross_trees_variance=True,
                n_jobs=1,
            )
            model.train(x, np.array([getattr(r, metric) for r in usable]))
            mean, variance = model.predict(np.array([encoded[p.digest] for p in remaining]))
            predictions[metric] = (
                mean.ravel(),
                np.sqrt(np.maximum(variance.ravel(), 1e-10)),
            )
        (q, qs), (lat, ls) = predictions["quality"], predictions["p95_ms"]
        if monetary_required:
            c, csd = predictions["cost"]
        if diagnostics is not None:
            diagnostics["surrogate"] = "fitted"
        if report_mode:
            # Soft multiobjective acquisition: predictions schedule measurement only.
            # No feasible/infeasible boundary or reference-relative threshold is used.
            cost_target = policy.max_cost_per_1000 / 1000 if policy.max_cost_per_1000 else None
            if policy.max_cost_ratio is not None and reference.cost is not None:
                relative = reference.cost * policy.max_cost_ratio
                cost_target = min(cost_target, relative) if cost_target is not None else relative
            latency_target = policy.max_p95_ms
            if policy.max_latency_ratio is not None and reference.p95_ms is not None:
                relative = reference.p95_ms * policy.max_latency_ratio
                latency_target = (
                    min(latency_target, relative) if latency_target is not None else relative
                )
            axes = [
                (
                    -q,
                    qs,
                    2 if policy.objective == "quality" else 1,
                    -policy.quality if policy.quality is not None else None,
                ),
                *(
                    [(c, csd, 2 if policy.objective == "cost" else 1, cost_target)]
                    if monetary_required
                    else []
                ),
                (lat, ls, 2 if policy.objective == "latency" else 1, latency_target),
            ]
            utility = np.zeros(len(remaining))
            for predicted, uncertainty, weight, target in axes:
                scale = max(float(np.ptp(predicted)), float(np.mean(uncertainty)), 1e-9)
                utility += weight * (np.min(predicted) - predicted + uncertainty) / scale
                if target is not None:
                    # A bounded soft preference, never a zero-probability exclusion.
                    utility -= np.clip((predicted - target) / scale, 0, 1)
            return remaining[int(np.argmax(utility))], "smac_report_acquisition"
        cost_limit = (
            reference.cost * policy.max_cost_ratio
            if policy.max_cost_ratio is not None
            else float("inf")
        )
        latency_limit = (
            reference.p95_ms * policy.max_latency_ratio
            if policy.max_latency_ratio is not None
            else float("inf")
        )
        if policy.max_cost_per_1000:
            cost_limit = min(cost_limit, policy.max_cost_per_1000 / 1000)
        if policy.max_p95_ms:
            latency_limit = min(latency_limit, policy.max_p95_ms)
        feasibility = (
            (norm.cdf((q - policy.quality) / qs) if policy.quality is not None else np.ones(len(q)))
            * norm.cdf((cost_limit - c) / csd)
            * norm.cdf((latency_limit - lat) / ls)
        )
        best = select_candidate(usable, reference, policy)
        if best:
            mean, sd = (
                (-q, qs)
                if policy.objective == "quality"
                else (c, csd)
                if policy.objective == "cost"
                else (lat, ls)
            )
            target = (
                -best.quality
                if policy.objective == "quality"
                else best.cost
                if policy.objective == "cost"
                else best.p95_ms
            )
            z = (target - mean) / sd
            utility = (target - mean) * norm.cdf(z) + sd * norm.pdf(z)
        else:
            utility = 1 + qs
        scores = feasibility * utility / np.maximum(c * max(1, usable[0].samples), 1e-6)
        return remaining[int(np.argmax(scores))], "smac_rf_acquisition"
    except (ImportError, ValueError, RuntimeError, ArithmeticError) as exc:
        if diagnostics is not None:
            diagnostics.update(
                surrogate="unavailable" if isinstance(exc, ImportError) else "fit_failed",
                error_type=type(exc).__name__,
            )
        return remaining[0], "surrogate_unavailable_round_robin"

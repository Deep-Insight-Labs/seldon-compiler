"""Development qualification of conditional candidates (section 4.4, Q03-Q05, Q09, Q10).

A plan is *conditional* as a structural fact. It is *meaningfully conditional*
only when both development routes have support, its executed behavior differs
from each direct baseline it routes between, and a paired group-clustered
bootstrap shows it beats every comparator: each baseline and the mixture of
baselines at its observed route rates. Confirmation never reaches this module.
"""

from __future__ import annotations

from seldon_runtime.conditional import LEARNED_OPS

from .conditional_candidates import route_baselines
from .contracts import canonical
from .task_metrics import (
    CONFIDENCE,
    MIN_GROUPS,
    NON_INFERIORITY_MARGIN,
    mixture_groups,
    paired_bootstrap,
)

QUALIFICATION_VERSION = "conditional-qualification-v1"
MAX_RATE_DRIFT = 0.3


def inherits_reference_control(plan, reference):
    """Learned tuning keeps source control only when every graph edge/kernel matches."""

    def control(value):
        data = value.model_dump(mode="json")
        data.pop("fallback", None)
        for step in data["steps"]:
            if step["op"] in LEARNED_OPS:
                for field in ("model", "prompt", "messages", "instruction_mode", "output_schema"):
                    step.pop(field, None)
        return data

    return bool(plan.steps) and control(plan) == control(reference)


def requires_qualification(plan, spec):
    """New routing needs comparator evidence; inherited source control flow does not.

    Model/prompt tuning still faces normal task, failure and resource constraints.
    It cannot claim a newly learned routing gain. Direct-baseline classification
    remains separate: appended instructions are not direct model substitution.
    """
    from .search import original_plan

    return plan.version == "function-plan-v5" and not inherits_reference_control(
        plan, original_plan(spec)
    )


def _dev(measurement):
    task = (measurement or {}) and measurement.task_evaluation
    if not task or task.get("role") != "development" or not task.get("group_stats"):
        return None
    return task


def answering_step(observation, plan):
    """The learned step whose output the plan returned for this row."""
    learned = {step.id for step in plan.steps if step.op in LEARNED_OPS}
    path = [step for step in observation.get("path") or [] if step in learned]
    return path[-1] if path else None


def _measured_alternatives(digests, measurements):
    measured = []
    for value in sorted(digests):
        task = _dev(measurements.get(value))
        if task is None:
            continue
        measured.append(
            {
                "plan_digest": value,
                "metric": (task.get("objective") or {}).get("metric"),
                "development_objective": task.get("primary_objective", task.get("objective_score")),
                "comparable": bool(task.get("comparable", task.get("complete"))),
            }
        )
    return measured


def route_counts(observations, plan):
    counts = {}
    for observation in observations:
        if "elapsed_ms" not in observation or observation.get("not_measured"):
            continue
        step = answering_step(observation, plan)
        if step is None:
            continue
        entry = counts.setdefault(step, {"rows": 0, "groups": set(), "weight": 0.0})
        entry["rows"] += 1
        entry["groups"].add(observation.get("group"))
        entry["weight"] += float(observation.get("weight", 1))
    return {
        step: {"rows": v["rows"], "groups": len(v["groups"]), "weight": v["weight"]}
        for step, v in counts.items()
    }


def qualify(
    plan,
    spec,
    plans,
    measurements,
    observations,
    *,
    objective,
    admitted,
    seed,
    baseline_observations=None,
    training_rate=None,
    classes=None,
):
    """Return the qualification record for one v5 plan measured on development."""
    reasons = []
    record = {
        "version": QUALIFICATION_VERSION,
        "structurally_conditional": True,
        "meaningfully_conditional": False,
        "state": "not_qualified",
        "reasons": reasons,
        "comparators": [],
    }
    evaluation = spec.evaluation
    candidate = _dev(measurements.get(plan.digest))
    routes = route_baselines(plan, spec, plans)
    baselines = {step: baseline for step, baseline in routes.items()}
    distinct = {b.digest for b in baselines.values()}
    if candidate is None or evaluation is None or not evaluation.metric:
        record["state"] = "incomplete_evidence"
        reasons.append("development_task_evidence_missing")
        return record
    if len(distinct) < 2:
        record["state"] = "incomplete_comparators"
        reasons.append("route_baselines_unidentified")
        return record
    counts = route_counts(observations, plan)
    record["routes"] = {
        step: {**value, "baseline": baselines.get(step).digest if baselines.get(step) else None}
        for step, value in counts.items()
    }
    total = sum(v["rows"] for v in counts.values()) or 1
    rates = {step: v["rows"] / total for step, v in counts.items()}
    record["route_rates"] = rates
    if training_rate is not None:
        strong_steps = [s for s in rates if s not in {"cheap", "cheap_result"}]
        observed = sum(rates[s] for s in strong_steps)
        record["training_escalation_rate"] = training_rate
        record["development_escalation_rate"] = observed
        if abs(observed - training_rate) > MAX_RATE_DRIFT:
            reasons.append("unstable_route_rate")
    # R04: every record names the measured alternatives the user keeps, so a
    # degenerate or route-equivalent candidate still shows what it was compared to.
    record["measured_alternatives"] = _measured_alternatives(distinct, measurements)
    executed = [step for step, value in counts.items() if value["rows"]]
    if len(executed) < 2:
        record["state"] = "degenerate"
        reasons.append("single_route_on_development")
        return record
    if any(counts[step]["groups"] < MIN_GROUPS for step in executed):
        record["state"] = "degenerate"
        reasons.append("route_isolates_few_groups")
        return record
    comparator_tasks = {}
    for step, baseline in baselines.items():
        task = _dev(measurements.get(baseline.digest))
        if task is None or task.get("cohort") != candidate.get("cohort"):
            record["state"] = "incomplete_comparators"
            reasons.append("comparator_development_evidence_missing")
            return record
        comparator_tasks[baseline.digest] = task
    if baseline_observations is not None:
        mine = {
            o["input"]: canonical(o.get("prediction")) for o in observations if "prediction" in o
        }
        for digest_value in distinct:
            theirs = {
                o["input"]: canonical(o.get("prediction"))
                for o in baseline_observations.get(digest_value, [])
                if "prediction" in o
            }
            if mine and all(theirs.get(k) == v for k, v in mine.items()):
                record["state"] = "route_equivalent"
                reasons.append("indistinguishable_from_direct_baseline")
                return record
    if (candidate.get("support") or {}).get("status") == "insufficient_support":
        record["state"] = "insufficient_support"
        reasons.append("insufficient_development_support")
        return record
    alpha = (1 - CONFIDENCE) / max(1, admitted)
    record["alpha"] = alpha
    mixture_rates = []
    mixture_stats = []
    for step, rate in rates.items():
        baseline = baselines.get(step)
        if baseline is None:
            continue
        mixture_rates.append(rate)
        mixture_stats.append(comparator_tasks[baseline.digest]["group_stats"])
    comparators = [
        (f"direct:{digest_value[:12]}", digest_value, comparator_tasks[digest_value]["group_stats"])
        for digest_value in sorted(distinct)
    ]
    if mixture_stats:
        comparators.append(("mixture", None, mixture_groups(mixture_stats, mixture_rates)))
    quality_objective = objective == "quality"
    passed = True
    for name, digest_value, stats in comparators:
        interval = paired_bootstrap(
            evaluation,
            candidate["group_stats"],
            stats,
            seed=f"{seed}:{plan.digest}:{name}",
            classes=classes,
            alpha=alpha,
        )
        lower = interval.get("lower") if interval else None
        threshold = 0 if quality_objective else -NON_INFERIORITY_MARGIN
        ok = lower is not None and lower > threshold
        record["comparators"].append(
            {
                "name": name,
                "plan_digest": digest_value,
                "difference": interval,
                "rule": "superiority" if quality_objective else "non_inferiority",
                "threshold": threshold,
                "passed": ok,
            }
        )
        passed = passed and ok
    if not passed:
        reasons.append(
            "does_not_beat_every_comparator"
            if quality_objective
            else "fails_non_inferiority_margin"
        )
    if passed and not quality_objective:
        mine = measurements.get(plan.digest)
        strongest = max(
            (measurements.get(d) for d in distinct),
            key=lambda m: (m.cost if objective == "cost" else m.p95_ms) or 0,
        )
        axis = "cost" if objective == "cost" else "p95_ms"
        if getattr(mine, axis) is None or getattr(mine, axis) >= getattr(strongest, axis):
            passed = False
            reasons.append(f"not_better_on_{axis}")
    if passed and "unstable_route_rate" not in reasons:
        record["state"] = "qualified"
        record["meaningfully_conditional"] = True
    return record

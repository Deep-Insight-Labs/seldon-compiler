"""Shared comparison reports and shortlist/confirmation/timing finalization.

Publication adapters own storage, hosted revision identity and activation. Frozen
options carry algorithm versions; no platform row or service is needed here.
"""

import math
import random
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Protocol

from .contracts import Plan, SearchPreferences, digest
from .report_metrics import (
    EXECUTION_POLICY,
    SEARCH_SCOPE_FINDING,
    _has_timing,
    _report_measurement,
    apply_timing,
    comparison_report,
    constant_output,
    constant_output_v2,
    outcome_index,
    serving_models,
    task_classes,
    task_evaluations_complete,
    timing_order,
)
from .selection import (
    SelectionContext,
    compare,
    difference,
    is_direct,
    order,
    paired_evidence_compatible,
    quality,
)

MAX_TIMING_SAMPLES = 30
PRIMARY_CONTEXT_REFUSED = "primary_context_refused"


STANDARD_RUNTIME_POLICY = "parallel-evaluation-v1"


def standard_runtime_policy(policy):
    """New quality/cost runs use paired timing; latency requirements retain tails."""
    if (
        policy.objective != "latency"
        and policy.max_p95_ms is None
        and policy.max_latency_ratio is None
    ):
        return STANDARD_RUNTIME_POLICY
    return None


def standard_timing_profile():
    """Exact production F profile, before deployment concurrency caps."""
    return {
        "arm": "F",
        "samples": 20,
        "passes": 1,
        "concurrency": 4,
        "submission_concurrency": 8,
        "calibration_concurrency": 8,
        "dependency_wakeups": True,
    }


@dataclass(frozen=True)
class ReportOptions:
    identity: str
    preferences: dict = field(default_factory=dict)
    workload_fidelity: bool = False
    selection_v2: bool = False
    task_metrics: bool = False
    semantics: str | None = None
    constraint_bounds: bool = False
    selection_uncertainty: bool = False
    specialist_inclusion: bool = False
    best_direct_frozen: bool = False
    best_direct: str | None = None
    selection_evidence: dict | None = None
    task_proof: dict | None = None
    input_admission: dict | None = None


@dataclass(frozen=True)
class FinalizationOptions:
    report: ReportOptions
    fixture: bool = False
    timing_profile: dict | None = None
    runtime_policy: str | None = None
    runtime_experiment: dict | None = None
    initial_development: bool = False


@dataclass
class ComputedAlternatives:
    alternatives: list[dict]
    outcomes: dict
    recommendation: Any = None


@dataclass
class FinalizedReports:
    outcome: str
    alternatives: list[dict]
    evidence: dict | None = None
    plans: list = field(default_factory=list)
    reference_observations: list = field(default_factory=list)
    candidate_observations: dict = field(default_factory=dict)


class ReportPublication(Protocol):
    async def restore(self, plans) -> tuple[list[dict], Any] | None: ...
    async def publish(
        self, plans, observations, reference, *, options, **kwargs
    ) -> tuple[list[dict], Any]: ...
    def metadata(self) -> dict: ...
    def conformance(self, final, selected, plans) -> dict: ...
    async def close(self, outcome, evidence=None) -> Any: ...


def _number(value):
    return value if value is not None and math.isfinite(value) else float("inf")


def select_report_alternatives(
    measurements,
    reference,
    plans,
    *,
    quality_reliable=True,
    limit=3,
    preferences=None,
    selection=None,
):
    """Select distinct extrema from a comparable frontier, never apply an SLO gate.

    Quality is compared only within one compatible cohort: the same evaluator,
    inputs and fidelity, shared by the most programs (at least two). Programs
    outside that cohort neither win nor lose on quality, and unknown quality never
    dominates measured quality. Without such a cohort only cost and p95 compete.
    An unreliable evaluator still ranks programs it judged on the same inputs, so
    a cheaper program never hides one it scored higher; the quality leader then
    follows the cost and latency extrema instead of leading.
    Deployment eligibility is decided using actual primary execution evidence.

    ``selection`` (a ``selection.SelectionContext``) applies report-selection-v2:
    quality-first ordering without a floor, quality labels and paired ties.
    """
    if selection is not None:
        from .selection import select

        chosen, _ = select(
            measurements,
            reference,
            plans,
            preferences=preferences,
            context=selection,
            limit=limit,
        )
        return chosen
    original = next((p for p in plans if p.digest == reference.key), None)
    original_steps = getattr(original, "steps", None)
    # A serialization-version change alone is not a replacement implementation.
    allowed = {
        p.digest
        for p in plans
        if original_steps is None or getattr(p, "steps", None) != original_steps
    }
    candidates = [
        row
        for row in measurements
        if row.key != reference.key and row.key in allowed and row.samples > 0
    ]
    best = {}
    for row in candidates:
        prior = best.get(row.key)
        if prior is None or (row.fidelity, row.samples) > (prior.fidelity, prior.samples):
            best[row.key] = row
    rows = list(best.values())
    if not rows:
        return []
    primary = [r for r in rows if r.primary_successes > 0]
    if primary:
        rows = primary
    keys = {r.key for r in rows}
    quality = _quality_cohort(candidates, keys)

    def coordinates(r, with_quality):
        return ((-quality[r.key],) if with_quality else ()) + (
            _number(r.cost),
            _number(r.p95_ms),
        )

    def same_support(a, b):
        return a.cohort == b.cohort and a.samples == b.samples and a.fidelity == b.fidelity

    def dominates(a, b):
        # Cost and latency follow the quality rule: different inputs are not a win.
        if not same_support(a, b):
            return False
        # Quality is an axis only between programs measured in the same cohort; a
        # program whose quality is not comparable is not evidence of being worse.
        if quality and (a.key in quality) != (b.key in quality):
            return False
        with_quality = a.key in quality and b.key in quality
        ac, bc = coordinates(a, with_quality), coordinates(b, with_quality)
        # An unknown metric is not evidence of a worse implementation.
        return (
            all(math.isfinite(v) for v in (*ac, *bc))
            and all(x <= y for x, y in zip(ac, bc, strict=True))
            and any(x < y for x, y in zip(ac, bc, strict=True))
        )

    frontier = [r for r in rows if not any(dominates(other, r) for other in rows)]

    def tie(r):
        return (_number(r.cost), _number(r.p95_ms), r.key)

    chosen = []
    ranked = [r for r in frontier if r.key in quality]
    leader = min(ranked, key=lambda r: (-quality[r.key], *tie(r))) if ranked else None
    if leader and quality_reliable:
        chosen.append(leader)
    for axis in (tie, lambda r: (_number(r.p95_ms), _number(r.cost), r.key)):
        winner = min(frontier, key=axis)
        if winner not in chosen:
            chosen.append(winner)
    if leader and leader not in chosen:
        chosen.append(leader)
    for row in sorted(frontier, key=tie):
        if row not in chosen:
            chosen.append(row)
    if preferences and any(row.task_evaluation for row in rows):
        from .search import objective_rank, preference_failures, task_comparable

        complete = [
            row for row in rows if task_comparable(row, reference) and row.quality is not None
        ]
        meeting = [row for row in complete if not preference_failures(row, reference, preferences)]
        # Findings remain available even when no preference-satisfying winner exists.
        ordered = sorted(meeting, key=lambda row: objective_rank(row, preferences))
        ordered += [
            row
            for row in sorted(complete, key=lambda row: objective_rank(row, preferences))
            if row not in ordered
        ]
        ordered += [row for row in chosen if row not in ordered]
        return ordered[:limit]
    thresholds = preferences and (
        preferences.quality is not None
        or preferences.max_cost_ratio is not None
        or preferences.max_latency_ratio is not None
        or preferences.max_cost_per_1000 is not None
        or preferences.max_p95_ms is not None
        or preferences.metric_constraints
        or preferences.objective == "quality"
    )
    if not thresholds:
        return chosen[:limit]

    from .search import objective_rank, preference_failures

    def meets(row):
        return same_support(row, reference) and not preference_failures(row, reference, preferences)

    meeting = sorted(
        (row for row in rows if meets(row)), key=lambda row: objective_rank(row, preferences)
    )
    ordered = []
    for row in [*meeting, *chosen]:
        if row not in ordered:
            ordered.append(row)
    return ordered[:limit]


def _quality_cohort(measurements, keys):
    """Return {program: quality} for the compatible cohort shared by the most programs."""
    cohorts = {}
    for row in measurements:
        if row.key not in keys or row.unresolved >= row.samples or row.quality is None:
            continue
        task = row.task_evaluation
        if task and (not task.get("complete") or task.get("role") != "development"):
            continue
        members = cohorts.setdefault(
            (row.cohort, row.samples, row.fidelity, (task or {}).get("metric_definition")), {}
        )
        members[row.key] = row.quality
    if not cohorts:
        return {}
    _, members = max(
        cohorts.items(),
        key=lambda item: (len(item[1]), item[0][1], item[0][2], str(item[0][0])),
    )
    return members if len(members) >= 2 else {}


def target_attainment(report, preferences):
    candidate = report.get("candidate", {})
    reference = report.get("reference", {})
    paired = report.get("paired", {})
    origins = report.get("input_provenance", [])
    source = origins[0] if len(origins) == 1 else "mixed" if origins else "synthetic"
    samples = min(candidate.get("samples", 0), reference.get("samples", 0))
    entries = []

    def add(name, threshold, value, *, lower=True, comparable=True, count=samples):
        if threshold is None:
            return
        if value is None or not isinstance(value, (float, int)) or not math.isfinite(value):
            status = "not_measured"
        elif not comparable:
            status = "not_comparable"
        elif count < 20:
            status = "insufficient_samples"
        else:
            status = "met" if (value <= threshold if lower else value >= threshold) else "missed"
        entries.append(
            {
                "target": name,
                "value": value,
                "threshold": threshold,
                "status": status,
                "samples": count,
                "evidence_source": source,
                "timing_conditions": report.get("timing"),
            }
        )

    comparable = report.get("comparability", {})
    add(
        "quality",
        preferences.get("quality"),
        candidate.get("quality"),
        lower=False,
        comparable=bool(report.get("quality_reliable"))
        and comparable.get("quality") != "not_comparable",
    )
    cost = candidate.get("cost")
    add(
        "max_cost_per_1000",
        preferences.get("max_cost_per_1000"),
        cost * 1000 if cost is not None else None,
    )
    timing_count = min(candidate.get("timing_samples", 0), reference.get("timing_samples", 0))
    add("max_p95_ms", preferences.get("max_p95_ms"), candidate.get("p95_ms"), count=timing_count)
    add(
        "max_cost_ratio",
        preferences.get("max_cost_ratio"),
        paired.get("cost_ratio"),
        comparable=comparable.get("cost") != "not_comparable",
        count=paired.get("samples", 0),
    )
    add(
        "max_latency_ratio",
        preferences.get("max_latency_ratio"),
        paired.get("p95_ratio"),
        comparable=comparable.get("latency") != "not_comparable",
        count=timing_count,
    )
    task = report.get("task_evaluation") or {}
    for constraint in preferences.get("metric_constraints", []):
        metric = constraint["metric"]
        value = (task.get("metrics") or {}).get(metric)
        if value is None and (report.get("task_metric") or {}).get("name") == metric:
            value = report["task_metric"].get("score")
        for boundary, lower in (("minimum", False), ("maximum", True)):
            add(
                f"{metric}.{boundary}",
                constraint.get(boundary),
                value,
                lower=lower,
                comparable=bool(task.get("complete")),
            )
    return entries


def annotate_selection(options, spec, alternatives):
    if not options.selection_uncertainty or not alternatives:
        return
    from .report_metrics import _report_measurement, task_classes
    from .search import Measurement

    frozen = options.selection_evidence or {}

    context = SelectionContext(
        evaluation=spec.evaluation if spec.evaluation and spec.evaluation.metric else None,
        seed=options.identity,
        classes=tuple(task_classes(spec) or ()) or None,
        constraint_bounds=options.constraint_bounds,
        selection_uncertainty=True,
        specialist_inclusion=options.specialist_inclusion,
    )

    def measurement(alternative, role="development"):
        report = alternative["report"]
        if role == "development":
            saved = frozen.get("measurements", {}).get(alternative["plan_digest"])
            if saved is not None:
                return Measurement(**saved)
        task = report.get(f"{role}_evaluation")
        metrics = report["candidate"]
        if role == "development" and not isinstance(task, dict):
            # Older/provisional rubric reports have no separate development
            # snapshot. Held-out quality is not a substitute for that evidence.
            metrics = {**metrics, "quality": None}
        return _report_measurement(
            alternative["plan_digest"],
            metrics,
            task if isinstance(task, dict) else None,
        )

    measurements = [measurement(a) for a in alternatives]
    plans = [Plan.model_validate(a["program"]) for a in alternatives]
    from .search import original_plan

    original = original_plan(spec)
    direct_keys = {p.digest for p in plans if is_direct(p, original)}
    reference_report = alternatives[0]["report"]
    reference = _report_measurement(
        reference_report["reference"].get("key", "reference"),
        reference_report["reference"],
        reference_report.get("reference_development_evaluation"),
    )
    if frozen.get("reference") is not None:
        reference = Measurement(**frozen["reference"])
    ordered_direct, _ = order(
        [m for m in measurements if m.key in direct_keys],
        reference,
        plans,
        SearchPreferences.model_validate(options.preferences),
        context,
    )
    direct = ordered_direct[0] if ordered_direct else None
    if options.best_direct_frozen:
        direct = next((m for m in measurements if m.key == options.best_direct), None)
    pick = measurements[0]
    added = None
    if direct is not None:
        qa, qb = quality(pick), quality(direct)
        interval = difference(pick, direct, context)
        bounded = (
            interval and interval.get("lower") is not None and interval.get("upper") is not None
        )
        comparable = (
            not context.specialist_inclusion
            or context.evaluation is None
            or paired_evidence_compatible(
                pick.task_evaluation, direct.task_evaluation, context.evaluation
            )
        )
        added = {
            "estimate": qa - qb if comparable and qa is not None and qb is not None else None,
            "development_interval": {k: interval[k] for k in ("lower", "upper")}
            if bounded
            else None,
            "calibrated": False,
            "confirmation_difference": None,
        }
        direct_alternative = next(a for a in alternatives if a["plan_digest"] == direct.key)
        left = alternatives[0]["report"].get("confirmation_evaluation")
        right = direct_alternative["report"].get("confirmation_evaluation")
        if (
            isinstance(left, dict)
            and isinstance(right, dict)
            and left.get("cohort") is not None
            and left.get("cohort") == right.get("cohort")
            and left.get("metric_definition") == right.get("metric_definition")
            and left.get("complete")
            and right.get("complete")
            and (
                not context.specialist_inclusion
                or (
                    left.get("role") == "confirmation"
                    and paired_evidence_compatible(left, right, context.evaluation)
                )
            )
        ):
            a, b = (
                quality(measurement(alternatives[0], "confirmation")),
                quality(measurement(direct_alternative, "confirmation")),
            )
            if a is not None and b is not None:
                added["confirmation_difference"] = a - b
    for index, (alternative, measured) in enumerate(zip(alternatives, measurements, strict=True)):
        verdict = compare(measured, measurements[index - 1], context) if index else None
        verdict = None if verdict == "unpaired" else verdict
        if context.specialist_inclusion and verdict == "equivalent":
            interval = difference(measured, measurements[index - 1], context)
            if interval and interval.get("lower") == interval.get("upper") == 0:
                finding = (
                    "Observed agreement in this sample does not establish population equivalence."
                )
                findings = alternative["report"].setdefault("findings", [])
                if finding not in findings:
                    findings.append(finding)
        alternative["ranking_evidence"] = verdict
        alternative["role"] = (
            "pick"
            if index == 0
            else "best_direct"
            if direct and measured.key == direct.key
            else "alternative"
        )
        alternative["report"].update(
            ranking_evidence=verdict,
            best_direct_is_pick=(direct.key == pick.key) if direct else None,
            added_value_over_best_direct=added,
        )


def label_alternatives(options, spec, alternatives, *, annotator=None):
    """D2: label each alternative against the reference; worse is never first."""
    from .selection import WORSE, SelectionContext, quality_label, recommendation

    context = SelectionContext(
        evaluation=spec.evaluation if spec.evaluation and spec.evaluation.metric else None,
        seed=options.identity,
        classes=tuple(task_classes(spec) or ()) or None,
        specialist_inclusion=options.specialist_inclusion,
    )
    labels = []
    for alternative in alternatives:
        report = alternative["report"]
        candidate = _report_measurement(
            alternative["plan_digest"], report["candidate"], report.get("development_evaluation")
        )
        reference = _report_measurement(
            report["reference"].get("key", "reference"),
            report["reference"],
            report.get("reference_development_evaluation"),
        )
        if report.get("development_evaluation") is None:
            # Unlabeled evaluators compare on the same scored inputs only.
            comparable = report.get("comparability", {}).get("quality") == "comparable"
            label, interval = ("not_worse" if comparable else "unknown"), None
        else:
            label, interval = quality_label(candidate, reference, context)
        if (
            context.specialist_inclusion
            and candidate.task_evaluation is not None
            and interval is None
        ):
            report.setdefault("comparability", {})["quality"] = "not_comparable"
            for field in ("quality_delta", "objective_delta"):
                if field in report.get("paired", {}):
                    report["paired"][field] = None
            finding = (
                "Quality comparison is unavailable because paired evaluation evidence "
                "is missing or incompatible."
            )
            if finding not in report.setdefault("findings", []):
                report["findings"].append(finding)
        report["quality_relative_to_reference"] = label
        report["quality_interval"] = interval
        alternative["quality_relative_to_reference"] = label
        labels.append((label, interval))
    ordered = [a for a in alternatives if a["quality_relative_to_reference"] != WORSE] + [
        a for a in alternatives if a["quality_relative_to_reference"] == WORSE
    ]

    if options.selection_uncertainty:
        # The shortlist already applied eligibility and quality ordering. A
        # presentation-only direct baseline must never displace its frozen pick.
        ordered = alternatives
    (annotator or annotate_selection)(options, spec, ordered)
    return ordered, recommendation(labels)


def refuses_every_customer_input(value):
    total = value.get("customer_total", 0) if value else 0
    return total > 0 and value.get("customer_refused", 0) == total


def timing_sample(rows, repeat):
    """Select a deterministic rotating subset for each serial timing pass."""
    values = list(rows)
    random.Random(repeat).shuffle(values)
    return values[:MAX_TIMING_SAMPLES]


def build_alternative_reports(
    spec,
    plans,
    observations,
    reference_observations,
    *,
    options,
    pins,
    quality_reliable,
    provenance,
    findings=(),
    existing=None,
    coverages=None,
    development=None,
    reference_quality=None,
    conditional=None,
    comparison=None,
    labeler=None,
):
    """Compute actual comparison and executable-evidence eligibility, without publication."""
    from .search import original_plan

    compare_reports = comparison or comparison_report
    label_reports = labeler or label_alternatives
    alternatives = []
    outcomes = {}
    existing = existing or {}
    coverages = coverages or {}
    gate_on_coverage = options.workload_fidelity
    reference_digest = original_plan(spec).digest
    # Mirrors assess_execution: only reference-agreement evaluators need its answer.
    agreement = not spec.evaluation and spec.evaluator != "rubric"
    for plan in plans:
        candidate_observations = observations.get(plan.digest, [])
        paired_reference = (
            reference_observations.get(plan.digest, [])
            if isinstance(reference_observations, dict)
            else reference_observations
        )
        plan_provenance = (
            provenance.get(plan.digest, "search") if isinstance(provenance, dict) else provenance
        )

        fidelity = options.workload_fidelity
        selection_v2 = options.selection_v2
        evidence = compare_reports(
            candidate_observations,
            paired_reference,
            quality_reliable=quality_reliable,
            provenance=plan_provenance,
            findings=findings,
            agreement=agreement,
            workload_fidelity=fidelity,
            task_metric_name=spec.evaluation.metric if spec.evaluation else None,
            positive_label=getattr(spec.evaluation, "positive_label", None),
            include_confirmation=plan_provenance == "held_out",
            evaluation=spec.evaluation if options.task_metrics or selection_v2 else None,
            **(
                {
                    "selection_v2": True,
                    "semantics": options.semantics,
                    "development": (development or {}).get(plan.digest),
                    "classes": task_classes(spec),
                    "reference_quality": reference_quality,
                }
                if selection_v2
                else {}
            ),
        )
        if options.task_proof is not None:
            evidence["task_proof"] = dict(options.task_proof)
        if options.input_admission is not None:
            evidence["input_admission"] = dict(options.input_admission)
        if options.task_metrics:
            from .contracts import SearchPreferences
            from .search import Measurement, preference_failures

            def measured(side, task_key, *, evidence=evidence, plan=plan):
                metrics = evidence[side]
                return Measurement(
                    key=plan.digest if side == "candidate" else reference_digest,
                    quality=metrics["quality"],
                    cost=metrics["cost"],
                    p95_ms=metrics["p95_ms"],
                    samples=metrics["samples"],
                    groups=0,
                    task_evaluation=evidence.get(task_key),
                )

            from .search import ConstraintBounds

            evidence["unmet_preferences"] = preference_failures(
                measured("candidate", "task_evaluation"),
                measured("reference", "reference_task_evaluation"),
                SearchPreferences.model_validate(options.preferences),
                require_development=False,
                # constraint-bounds-v1: report the same bounded finding selection used.
                bounds=ConstraintBounds(
                    evaluation=spec.evaluation,
                    classes=tuple(task_classes(spec) or ()) or None,
                    selection_uncertainty=options.selection_uncertainty,
                )
                if options.constraint_bounds and spec.evaluation and spec.evaluation.metric
                else None,
            )
        if conditional:
            record = conditional.get(plan.digest)
            if record is not None:
                evidence["conditional"] = record
                evidence["findings"].append(
                    "Meaningfully conditional on development: both routes executed and it beat "
                    "each direct baseline and their route-rate mixture."
                    if record.get("meaningfully_conditional")
                    else "Structurally conditional only: " + ", ".join(record.get("reasons") or [])
                )
            elif any(not r.get("meaningfully_conditional") for r in conditional.values()):
                evidence["findings"].append(
                    "No conditional candidate qualified on development; unconditional "
                    "alternatives are retained."
                )
        outcomes[plan.digest] = {
            "provenance": plan_provenance,
            **outcome_index(candidate_observations, paired_reference, agreement=agreement),
        }
        if spec.reference_binding:
            evidence["reference"].update(
                funding_source="customer", price_basis="list_price_estimate"
            )
            evidence["candidate"].update(funding_source="seldon", price_basis="seldon_price")
        supplied = {digest(e.input): e for e in spec.evaluation.examples} if spec.evaluation else {}
        measured_inputs = {o["input"] for o in candidate_observations}
        evidence["input_provenance"] = sorted(
            {
                supplied[key].input_origin if key in supplied else "synthetic"
                for key in measured_inputs
            }
        )
        evidence["label_provenance"] = sorted(
            {
                supplied[key].label_origin if key in supplied else "reference"
                for key in measured_inputs
            }
        )
        evidence["evidence_sources"] = {
            "recorded": sum(
                key in supplied and supplied[key].input_origin == "recorded"
                for key in measured_inputs
            ),
            "corrected": sum(
                key in supplied
                and supplied[key].input_origin == "recorded"
                and supplied[key].label_origin == "human"
                for key in measured_inputs
            ),
            "uploaded": sum(
                key in supplied and supplied[key].input_origin == "uploaded"
                for key in measured_inputs
            ),
            "synthetic": sum(
                key not in supplied or supplied[key].input_origin == "synthetic"
                for key in measured_inputs
            ),
        }
        if (
            "reference" in evidence["label_provenance"]
            and "recorded" in evidence["input_provenance"]
        ):
            evidence["quality_basis"] = "agreement_with_reference"
        elif evidence["label_provenance"] == ["human"]:
            evidence["quality_basis"] = "independent_labels"

        evidence["attainment"] = target_attainment(evidence, options.preferences)
        evidence["candidate"]["key"] = plan.digest
        evidence["reference"]["key"] = reference_digest
        evidence["evaluation_mode"] = "independent" if spec.evaluation else spec.evaluator
        evidence["evaluation"] = spec.evaluation.model_dump() if spec.evaluation else None
        from seldon_runtime.executor import validate_inputs

        valid = True
        try:
            validate_inputs(spec, spec.inputs, plan)
        except ValueError:
            valid = False
            evidence["findings"].append("Program or source bindings are invalid.")
        prior = existing.get(plan.digest)
        eligible = (
            bool(prior and prior.get("deployment_eligible"))
            or evidence["candidate"]["primary_successes"] > 0
        )
        required = serving_models(plan, spec)
        eligible = eligible and valid and all(m in pins for m in required)
        if plan.digest in coverages:
            evidence["admission_coverage"] = coverages[plan.digest]
            if gate_on_coverage and refuses_every_customer_input(coverages[plan.digest]):
                eligible = False
                evidence["ineligible_reason"] = PRIMARY_CONTEXT_REFUSED
                evidence["findings"].append(
                    "The primary path refuses every supplied input before dispatch."
                )
        if any(step.over for step in plan.steps) and not (
            plan.digest in coverages and coverages[plan.digest].get("chunking_exercised")
        ):
            eligible = False
            if not evidence.get("ineligible_reason"):
                evidence["ineligible_reason"] = "chunking_unexercised"
            evidence["findings"].append(
                "Chunked programs must be measured on an input that was split."
            )
        if (
            constant_output_v2(
                candidate_observations,
                paired_reference,
                spec.evaluation if options.task_metrics else None,
                semantics=options.semantics,
            )
            if selection_v2
            else constant_output(candidate_observations, paired_reference)
        ):
            eligible = False
            evidence["ineligible_reason"] = "constant_output"
            evidence["findings"].append(
                "The program returned constant predictions on a panel requiring varied outputs."
            )
        alternatives.append(
            {
                "plan_digest": plan.digest,
                "deployment_eligible": eligible,
                "program": plan.model_dump(),
                "report": evidence,
            }
        )
    recommendation = None
    if options.selection_v2:
        alternatives, recommendation = label_reports(options, spec, alternatives)
    return ComputedAlternatives(alternatives, outcomes, recommendation)


async def finalize_reports(
    spec,
    space,
    history,
    reference,
    reference_train,
    final,
    measure,
    observations,
    *,
    options: FinalizationOptions,
    publication: ReportPublication,
    remaining,
    quality_reliable,
    checkpoint=None,
    measurement_allowed=True,
    can_measure=lambda: True,
    cutoff_reason=lambda: "provider_capacity",
    selection_context=None,
    reference_quality=None,
    conditional=None,
    conditional_diagnostics=None,
    judge_controls=None,
    selector=None,
    timing_executor=None,
    sampler=None,
    selection_frozen=None,
) -> FinalizedReports:
    """Run the shared shortlist, confirmation and paired timing algorithm.

    ``measure`` and publication/checkpoint methods are async and awaited. The
    caller binds the confirmation budget pool before entering this phase.
    """
    experiment = options.timing_profile
    runtime_policy = options.runtime_policy
    passes = experiment["passes"] if experiment else 3

    def sample_for(repeat):
        rows = (sampler or timing_sample)(final, repeat)
        return rows[: experiment["samples"]] if experiment else rows

    report_options = options.report
    durable = checkpoint is not None
    frozen = await checkpoint("report_shortlist") if durable else None
    if frozen is None:
        from .contracts import SearchPreferences

        chosen = (selector or select_report_alternatives)(
            history,
            reference_train,
            space,
            quality_reliable=quality_reliable,
            limit=3,
            preferences=SearchPreferences.model_validate(report_options.preferences),
            selection=selection_context,
        )
        frozen = {"plans": [m.key for m in chosen]}
        if selection_context is not None and selection_context.selection_uncertainty:
            from .selection import best_direct, candidate_rows

            direct = best_direct(
                history,
                reference_train,
                space,
                SearchPreferences.model_validate(report_options.preferences),
                selection_context,
            )
            frozen["best_direct"] = direct.key if direct is not None else None
            _, selection_reference = candidate_rows(history, reference_train, space)
            frozen["selection_evidence"] = {
                "measurements": {measurement.key: asdict(measurement) for measurement in chosen},
                "reference": asdict(selection_reference),
            }
        if durable:
            frozen = await checkpoint("report_shortlist", frozen)
    if "best_direct" in frozen:
        report_options = replace(
            report_options, best_direct_frozen=True, best_direct=frozen["best_direct"]
        )
    if "selection_evidence" in frozen:
        report_options = replace(report_options, selection_evidence=frozen["selection_evidence"])
    if selection_frozen is not None:
        selection_frozen(frozen)
    plans = [next(p for p in space if p.digest == key) for key in frozen["plans"]]
    if not plans:
        await publication.close("no_executable_alternative")
        return FinalizedReports("no_executable_alternative", [], plans=plans)

    def retained(plan):
        values = [
            (phase, obs)
            for (key, phase), obs in observations.items()
            if key == plan.digest
            and phase.startswith(("search:", "reference:train", "reference:dev"))
        ]
        return max(
            values, key=lambda item: ("development" in item[0], len(item[1])), default=(None, [])
        )[1]

    # A resumed coordinator must never replace completed held-out reports with
    # its earlier search snapshot. The run result is the authoritative publication.
    saved = await publication.restore(plans)
    if saved is not None:
        alternatives, evidence_ref = saved
    else:
        alternatives, evidence_ref = await publication.publish(
            plans,
            {p.digest: retained(p) for p in plans},
            retained(reference),
            options=report_options,
            quality_reliable=quality_reliable,
            provenance="search",
            findings=[SEARCH_SCOPE_FINDING],
            development={p.digest: (retained(p), retained(reference)) for p in plans}
            if options.initial_development
            else None,
            reference_quality=reference_quality,
            conditional=conditional,
        )
    existing = {a["plan_digest"]: a for a in alternatives}
    selected = {}
    ref_final = []
    timing_refs = []
    timing_candidates = {p.digest: [] for p in plans}
    timing_plans = plans
    completed = False

    async def save(stage):
        nonlocal alternatives, evidence_ref, existing

        if durable and await checkpoint("report_publication:" + stage):
            return
        findings = [SEARCH_SCOPE_FINDING]
        if not completed:
            findings.append("Held-out or timing measurement is incomplete.")
        alternatives, evidence_ref = await publication.publish(
            plans,
            {p.digest: selected.get(p.digest, retained(p)) for p in plans},
            {p.digest: ref_final if p.digest in selected else retained(reference) for p in plans},
            options=report_options,
            quality_reliable=quality_reliable,
            provenance={p.digest: "held_out" if p.digest in selected else "search" for p in plans},
            findings=findings,
            existing=existing,
            # R01: held-out publications keep their development evaluation.
            development={p.digest: (retained(p), retained(reference)) for p in plans},
            reference_quality=reference_quality,
            conditional=conditional,
            conformance=publication.conformance(final, selected, plans),
        )
        existing = {a["plan_digest"]: a for a in alternatives}
        if durable:
            await checkpoint("report_publication:" + stage, {"ref": evidence_ref})

    def allowed():
        return measurement_allowed and can_measure() and remaining() > 0

    if allowed():
        await measure(reference, final, "reference:final")
        ref_final = observations.get((reference.digest, "reference:final"), [])
        for plan in plans:
            if not allowed():
                break
            await measure(plan, final, "final")
            heldout = observations.get((plan.digest, "final"), [])
            # A cutoff before any held-out input ran leaves the search report intact.
            if any(not o.get("not_measured") for o in heldout):
                selected[plan.digest] = heldout
                await save("final:" + plan.digest)
        if experiment:
            pick = next((a for a in alternatives if a.get("role") == "pick"), alternatives[0])
            timing_plans = [p for p in plans if p.digest == pick["plan_digest"]]
        # Timing evidence is shared reference execution, without judge calls.
        for repeat in range(passes):
            if not allowed():
                break
            sample = sample_for(repeat)
            # A refused/uncertain reference is not retried as a timing measurement.
            blocked = {o["input"].split(":", 1)[1] for o in timing_refs if "elapsed_ms" not in o}
            answered = {
                o["input"] for o in ref_final if "elapsed_ms" in o and o["input"] not in blocked
            }
            ref_sample = [e for e in sample if digest(e["input"]) in answered]
            arm_calls = []
            if ref_sample:
                arm_calls.append((reference, ref_sample, f"timing:original:{repeat}"))
            arm_calls.extend((plan, sample, f"timing:candidate:{repeat}") for plan in timing_plans)
            ordered_arms = timing_order(arm_calls, report_options.identity, repeat)
            if experiment and timing_executor is not None:
                await timing_executor(measure, ordered_arms, allowed=allowed)
            else:
                for plan, rows, phase in ordered_arms:
                    if not allowed():
                        break
                    await measure(plan, rows, phase, timing=True)
            timing_refs.extend(
                {**o, "input": f"{repeat}:{o['input']}"}
                for o in observations.get((reference.digest, f"timing:original:{repeat}"), [])
            )
            for plan in timing_plans:
                timing_candidates[plan.digest].extend(
                    {**o, "input": f"{repeat}:{o['input']}"}
                    for o in observations.get((plan.digest, f"timing:candidate:{repeat}"), [])
                )
        completed = all(p.digest in selected for p in plans) and all(
            len(timing_candidates[p.digest]) == sum(len(sample_for(i)) for i in range(passes))
            for p in timing_plans
        )
    if not can_measure():
        # Keep the most recently published evidence. Capacity or budget exhaustion
        # does not authorize another attempt, judge, timing pass or report downgrade.
        reason = cutoff_reason() or "provider_capacity"
        if durable:
            await checkpoint("report_resource_cutoff", {"reason": reason})
        await publication.close(reason)
        return FinalizedReports(
            reason,
            alternatives,
            plans=plans,
            reference_observations=ref_final,
            candidate_observations=selected,
        )
    completed = (
        completed
        and len(timing_refs) == sum(len(sample_for(i)) for i in range(passes))
        and all(_has_timing(o) for o in timing_refs)
        and all(_has_timing(o) for values in timing_candidates.values() for o in values)
    )
    if runtime_policy and completed:
        # A complete timing comparison needs the same identities on both sides.
        expected_inputs = {f"0:{digest(e['input'])}" for e in sample_for(0)}
        completed = (
            len(expected_inputs) == len(sample_for(0))
            and {o["input"] for o in timing_refs} == expected_inputs
            and all(
                {o["input"] for o in timing_candidates[p.digest]} == expected_inputs
                for p in timing_plans
            )
        )
    # Publish complete status only together with the final timing overlay.
    # Overlay timing statistics only from complete paired execution measurements.
    # Never overwrite the immutable revision snapshot created from primary proof.
    for alternative in alternatives:
        candidate_times = timing_candidates[alternative["plan_digest"]]
        report = alternative["report"]
        if experiment and alternative["plan_digest"] not in {p.digest for p in timing_plans}:
            report["timing"] = None
            report["findings"].append(
                "Latency observations come from quality evaluation; dedicated timing "
                "covers the selected candidate and original only."
            )
        else:
            paired_samples = apply_timing(report, candidate_times, timing_refs, passes=passes)
            report["timing"] = {
                "passes": passes if completed else None,
                "paired_samples": paired_samples,
                "concurrency": experiment["concurrency"] if experiment else 1,
                "scope": "worker_host",
                "includes_fallback": True,
            }
            if experiment:
                report["findings"].append(
                    "One paired timing pass measures the selected candidate and original. "
                    "Tail latency is descriptive."
                )
        if completed:
            report["findings"] = [
                finding
                for finding in report["findings"]
                if finding != "Held-out or timing measurement is incomplete."
            ]
            if (
                report["quality_reliable"]
                and all(
                    report[side]["samples"] == len(final) and not report[side]["unresolved"]
                    for side in ("candidate", "reference")
                )
                and task_evaluations_complete(report)
            ):
                report["measurement_status"] = "complete"
        elif report["measurement_status"] == "complete":
            report["measurement_status"] = "incomplete"

    for alternative in alternatives:
        alternative["report"]["attainment"] = target_attainment(
            alternative["report"], report_options.preferences
        )
    evidence = {
        "version": EXECUTION_POLICY,
        "execution_policy": EXECUTION_POLICY,
        **({"runtime_policy": runtime_policy} if runtime_policy else {}),
        **(
            {"runtime_experiment": options.runtime_experiment}
            if experiment and not runtime_policy
            else {}
        ),
        "alternatives": alternatives,
        "fixture": options.fixture,
        "synthetic_only": all(a["report"]["synthetic_only"] for a in alternatives),
        # Diagnostics for every conditional candidate, including unpublished ones
        # (rejected features and gates, route pairing and qualification records).
        **({"conditional": conditional_diagnostics} if conditional_diagnostics else {}),
        # AC-J01: label-anchored judge controls (evaluation-semantics-v2 only).
        **({"judge_controls": judge_controls} if judge_controls else {}),
        # Timing changes no verdict: the latest publication's outcome index stands.
        **publication.metadata(),
    }

    outcome = (
        "completed"
        if completed and all(a["report"]["measurement_status"] == "complete" for a in alternatives)
        else "partially_measured"
    )
    await publication.close(outcome, evidence)
    return FinalizedReports(outcome, alternatives, evidence, plans, ref_final, selected)

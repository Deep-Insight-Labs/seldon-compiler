"""Pure report evidence, costs and cohort comparison; persistence stays in the platform."""

import math
from collections import Counter
from statistics import mean

from .contracts import SELECTION_CONTRACT, digest
from .evaluators import lower_bound

EXECUTION_POLICY = "comparison-report-v1"
OUTCOMES_VERSION = "report-outcomes-v1"
SEARCH_SCOPE_FINDING = (
    "Best observed among evaluated candidates; unavailable or incompletely screened programs "
    "are excluded from ranking."
)
# Codes that refuse work before it is measured: they are not program failures.
# Work refused before any send: the program was not measured on that input.
NOT_MEASURED = frozenset(
    {"provider_capacity", "budget_exhausted", "qualification_reserved", "run_deadline_unsent"}
)


def report_mode(row):
    return row.get("budgets", {}).get("execution_policy") == EXECUTION_POLICY


def resource_cutoff(code, phase, *, contract=False):
    """Return the reason report measurement must stop, or None to continue.

    Capacity exhaustion stops shared reference and qualification phases. A search
    candidate that exhausts its own bounded admission recovery becomes unavailable
    without suppressing independent candidates. A refused allocation reservation stops
    final held-out and timing work. During search, in-flight upper-bound holds
    can refuse a reservation transiently, and search already stops on its own
    remaining-money check, so held-out measurement is not abandoned there.
    Under the optimizer correctness contract, provider access/quota failures and
    a charge-bound breach also stop new dispatch; legacy runs are unchanged.
    """
    if code == "provider_capacity":
        return None if phase.startswith("search:") else code
    if contract and code in {"provider_access", "provider_quota", "charge_bound_breach"}:
        return code
    if code == "budget_exhausted" and (
        phase in {"reference:final", "final"} or phase.startswith("timing:")
    ):
        return code
    return None


def timing_order(arms, seed, repeat):
    """Rotate arm order by a persisted seed so no arm keeps the first position."""
    if not arms:
        return []
    start = int(digest({"timing_seed": str(seed)})[:8], 16) % len(arms)
    shift = (start + repeat) % len(arms)
    return [*arms[shift:], *arms[:shift]]


def percentile(values, fraction):
    values = sorted(values)
    return values[min(len(values) - 1, math.ceil(fraction * len(values)) - 1)] if values else None


def _complete_mean(values):
    """Unknown charges keep the full-cohort mean unknown; never drop their rows."""
    values = list(values)
    return mean(values) if values and all(value is not None for value in values) else None


def quality_interval(scored):
    """Wilson bounds over example groups; a group passes only if every member passed.

    Unresolved judgments fail their group, like failed ones. Observations recorded
    before groups were kept carry no ``group`` and yield no interval.
    """
    if not scored or any("group" not in o for o in scored):
        return None, None
    groups = {}
    for o in scored:
        groups[o["group"]] = min(groups.get(o["group"], 1), int(o.get("passed") is True))
    scores = list(groups.values())
    return lower_bound(scores), 1 - lower_bound([1 - s for s in scores])


def route_evidence(executions):
    """R03: per-route rows, groups, attempts, cost and P50/P95/P99; never NaN."""
    routes = {}
    for o in executions:
        if not o.get("path"):
            continue
        routes.setdefault("/".join(o["path"]), []).append(o)
    result = {}
    for path, rows in sorted(routes.items()):
        timed = [o["elapsed_ms"] for o in rows if o.get("timing_available", True)]
        latency = timed if len(timed) == len(rows) else []
        result[path] = {
            "rows": len(rows),
            "weight": sum(float(o.get("weight", 1)) for o in rows),
            "groups": len({o.get("group") for o in rows}),
            "model_attempts": sum(int(o.get("model_attempts", 0)) for o in rows) or None,
            "cost": _complete_mean(o.get("cost") for o in rows),
            "p50_ms": percentile(latency, 0.5),
            "p95_ms": percentile(latency, 0.95),
            "p99_ms": percentile(latency, 0.99),
            "escalations": sum(bool(o.get("escalation_used")) for o in rows),
            "fallbacks": sum(bool(o.get("fallback")) for o in rows),
        }
    return result


def all_attempt_cost(observations):
    """E01: mean charge per measured request, including failed and unresolved ones.

    Failed executions contribute their settled charge; unresolved attempts their
    upper bound. Requests a resource cutoff never dispatched are excluded.
    """
    measured = [o for o in observations if not o.get("not_measured")]
    if not measured:
        return None, None
    lower, upper, unknown = attempt_cost_bounds(measured)
    return upper / len(measured) if upper is not None else None, unknown


def attempt_cost_bounds(observations):
    """Known settled charges plus outstanding exposure, once per logical request.

    A multi-step failure may have both settled charges and unknown attempts. Old
    observations without financial evidence have no finite upper bound; absence
    of a receipt does not prove that execution was free.
    """
    lower, exposure, unknown, missing = 0.0, 0.0, False, False
    for observation in observations:
        known = observation.get("attempt_usd")
        if known is None and "attempt_upper_usd" not in observation and "elapsed_ms" in observation:
            known = observation.get("cost")
        upper = observation.get("attempt_upper_usd")
        if (
            known is None or observation.get("attempt_accounting_complete") is False
        ) and upper is None:
            # A known settled subtotal does not price an unpriced or unresolved
            # sibling attempt. Keep its lower bound, but never report it as free.
            missing = unknown = True
        if known is not None:
            lower += float(known)
        if upper is not None:
            exposure += float(upper)
            unknown |= upper > 0
    return lower, None if missing else lower + exposure, unknown


def critical_kind(observation, excluded=frozenset()):
    """AC-E06: ``semantic``, ``unresolved`` or ``execution`` for a critical failure.

    One rule for search measurements and reports: an execution failure never
    dispatched an answer, an unresolved result executed without a verdict, and a
    semantic failure is an executed answer judged wrong. Passing, non-critical,
    unmeasured and reference-excluded observations return None.
    """
    if not observation.get("critical") or observation.get("not_measured"):
        return None
    if "elapsed_ms" not in observation:
        return "execution"
    if observation.get("input") in excluded:
        return None
    passed = observation.get("passed")
    return "semantic" if passed is False else "unresolved" if passed is None else None


def critical_counts(observations, excluded=frozenset()):
    kinds = Counter(critical_kind(o, excluded) for o in observations)
    return {
        "critical_failures": kinds["semantic"],
        "critical_unresolved": kinds["unresolved"],
        "critical_execution_failures": kinds["execution"],
    }


def metrics(observations, excluded=frozenset(), *, workload_fidelity=False, selection_v2=False):
    """Summarize measured observations; ``excluded`` inputs execute but are never scored."""
    observations = [o for o in observations if not o.get("not_measured")]
    executions = [o for o in observations if "elapsed_ms" in o]
    timed = [o for o in executions if o.get("timing_available", True)]
    # Omitting recovered executions would bias the cohort toward faster paths.
    latency = [o["elapsed_ms"] for o in timed] if len(timed) == len(executions) else []
    scored = [o for o in observations if o["input"] not in excluded]
    measured = [o for o in scored if o.get("passed") is not None]
    # E02 (selection v2): a fallback answer is the original workflow's, so the
    # candidate's own quality counts it as a failure.
    passed = sum(
        o.get("passed") is True and not (selection_v2 and o.get("fallback")) for o in scored
    )
    unresolved = len(scored) - len(measured)
    # v2 does not attach a group interval: one pass inside a group is not the group.
    if workload_fidelity:
        lower = upper = None
        interval_status = "unavailable"
    else:
        lower, upper = quality_interval(scored)
        interval_status = None
    cost_lower, cost_upper, unknown = attempt_cost_bounds(observations)
    attempts = len(observations)
    primary = [o for o in executions if not o.get("fallback")]
    primary_judged = [o for o in primary if o.get("passed") is not None]
    primary_passed = sum(o.get("passed") is True for o in primary_judged)
    paths = Counter("/".join(o["path"]) for o in executions if o.get("path"))
    escalations = sum(bool(o.get("escalation_used")) for o in executions)
    fallbacks = sum(bool(o.get("fallback")) for o in executions)
    return {
        "samples": len(observations),
        "passed": passed,
        "unresolved": unresolved,
        "excluded": len(observations) - len(scored),
        # Unresolved judgments remain in the denominator: they are never passes.
        "quality": passed / len(scored) if measured else None,
        "possible_pass": (passed + unresolved) / len(scored) if scored else None,
        "quality_lower": lower if measured and not workload_fidelity else None,
        "quality_upper": upper if measured and not workload_fidelity else None,
        "interval_status": interval_status,
        "attempt_cost": cost_lower / attempts if attempts and not unknown else None,
        "cost_lower": cost_lower if attempts else None,
        "cost_upper": cost_upper if attempts else None,
        "primary_coverage": len(primary) / len(observations) if observations else None,
        "primary_pass_rate": primary_passed / len(primary_judged) if primary_judged else None,
        "cost": _complete_mean(o.get("cost") for o in executions),
        "p50_ms": percentile(latency, 0.5),
        "p95_ms": percentile(latency, 0.95),
        "p99_ms": percentile(latency, 0.99),
        "timing_samples": len(timed),
        "latency_status": "unavailable_recovered_execution"
        if len(timed) != len(executions)
        else "complete",
        "execution_samples": len(executions),
        "execution_failures": len(observations) - len(executions),
        "refusals": sum(o.get("error") == "refused" for o in observations),
        "fallback_uses": fallbacks,
        "escalation_uses": escalations,
        "path_counts": dict(paths),
        "path_rates": {path: count / len(executions) for path, count in paths.items()},
        "escalation_rate": escalations / len(executions) if executions else None,
        "fallback_rate": fallbacks / len(executions) if executions else None,
        "primary_successes": sum(not o.get("fallback") for o in executions),
        **critical_counts(observations, excluded),
        # AC-J03: matched the authoritative expected answer, failed the judge.
        "judge_disagreements": sum(bool(o.get("judge_disagreement")) for o in scored),
        **(_selection_cost(observations, executions) if selection_v2 else {}),
        **dropped_quotations(executions),
    }


def dropped_quotations(executions):
    """D-3: quotations a drop-mode ``align_spans`` step omitted, so misses are visible.

    Empty for programs without such a step, which keeps their metrics unchanged.
    """
    rows = [o for o in executions if "dropped_quotations" in o]
    if not rows:
        return {}
    quoted = sum(o.get("quoted_records", 0) for o in rows)
    dropped = sum(o["dropped_quotations"] for o in rows)
    return {
        "dropped_quotation_rate": dropped / quoted if quoted else 0.0,
        "rows_with_drops": sum(o["dropped_quotations"] > 0 for o in rows),
        **(
            {"repaired_contexts": sum(o.get("repaired_contexts", 0) for o in rows)}
            if any("repaired_contexts" in o for o in rows)
            else {}
        ),
    }


def _selection_cost(observations, executions):
    cost, unknown = all_attempt_cost(observations)
    return {
        "cost": cost,
        "cost_basis": "all_attempts",
        "routes": route_evidence(executions) or None,
        **({"attempt_cost": None} if unknown else {}),
    }


def _ratio(numerator, denominator):
    return numerator / denominator if numerator is not None and denominator else None


def unanswered_inputs(candidate, reference, agreement):
    """Inputs excluded from scoring: agreement evaluators need a reference answer.

    Both lists must already exclude ``not_measured`` observations.
    """
    if not agreement:
        return frozenset()
    answered = {o["input"] for o in reference if "elapsed_ms" in o}
    return frozenset({o["input"] for o in [*candidate, *reference]} - answered)


def outcome_index(candidate, reference, *, agreement=False):
    """Per-input verdicts with exactly the ``metrics``/``comparison_report`` rules.

    Keys are input digests; values are ``pass``, ``fail``, ``unresolved`` or
    ``excluded``. Inputs stopped by a resource cutoff are absent, as in ``metrics``.
    No input, output or feedback content is included.
    """
    candidate = [o for o in candidate if not o.get("not_measured")]
    reference = [o for o in reference if not o.get("not_measured")]
    unanswered = unanswered_inputs(candidate, reference, agreement)

    def verdict(observation):
        if observation["input"] in unanswered:
            return "excluded"
        passed = observation.get("passed")
        return "pass" if passed is True else "fail" if passed is False else "unresolved"

    return {
        "candidate": {o["input"]: verdict(o) for o in candidate},
        "reference": {o["input"]: verdict(o) for o in reference},
    }


def length_agreement(observations):
    """Agreement on the same scored cohort, split by whether chunking ran."""
    if not any("chunked" in observation for observation in observations):
        return None

    def bucket(rows):
        scored = [row for row in rows if row.get("passed") is not None]
        passed = sum(row.get("passed") is True for row in scored)
        return {"samples": len(rows), "agreement": passed / len(scored) if scored else None}

    executed = [row for row in observations if "elapsed_ms" in row]
    conflicts = sum(
        row.get("error") == "merge_conflict" or row.get("code") == "merge_conflict"
        for row in observations
    )
    return {
        "within_budget": bucket([row for row in observations if row.get("chunked") is False]),
        "chunked": bucket([row for row in observations if row.get("chunked") is True]),
        "merge_conflict_rate": conflicts / len(observations) if observations else None,
        "fallback_rate": (
            sum(bool(row.get("fallback")) for row in executed) / len(executed) if executed else None
        ),
    }


CONSTANT_OUTPUT_MINIMUM = 8


def constant_output(candidate, reference):
    """True when every primary answer is identical while the reference varies.

    Such a program ignores its input, so no judge or sample size makes it an
    implementation of the function. Observations without output digests predate
    this check and are not evidence either way.
    """
    answers = {
        o["input"]: o["output_digest"]
        for o in candidate
        if "output_digest" in o and "elapsed_ms" in o and not o.get("fallback")
    }
    if len(answers) < CONSTANT_OUTPUT_MINIMUM or len(set(answers.values())) != 1:
        return False
    expected = {
        o["output_digest"] for o in reference if o["input"] in answers and "output_digest" in o
    }
    return len(expected) > 1


def constant_minimum(count):
    """E04: the minimum scales with the cohort so small cohorts are still checked."""
    return max(2, min(CONSTANT_OUTPUT_MINIMUM, math.ceil(count / 2)))


def constant_output_v2(candidate, reference, evaluation=None, *, semantics=None):
    """Constant answers on the projected label (labeled) or value-semantic output.

    Labeled cohorts: ineligible only when the projected prediction is constant
    while labels vary, so a correct constant answer stays eligible. Unlabeled
    cohorts: the reference must show >= 2 distinct outputs, each on >= 2 inputs.
    """
    from .task_metrics import project_prediction, project_prediction_v2, semantic_key

    primary = [
        o for o in candidate if "elapsed_ms" in o and not o.get("fallback") and "prediction" in o
    ]
    if evaluation is not None and evaluation.metric and any("label" in o for o in primary):
        projected, labels = set(), set()
        for o in primary:
            if "label" not in o:
                continue
            try:
                value = (
                    project_prediction_v2(evaluation, o["prediction"])
                    if semantics in {"evaluation-semantics-v2", "evaluation-semantics-v3"}
                    else project_prediction(evaluation, o["prediction"])
                )
                projected.add(repr(semantic_key(value)))
            except (ValueError, TypeError):
                continue
            labels.add(repr(semantic_key(o["label"])))
        count = sum("label" in o for o in primary)
        return count >= constant_minimum(count) and len(projected) == 1 and len(labels) > 1
    answers = {
        o["input"]: (
            repr(semantic_key(o["prediction"])) if "prediction" in o else o.get("output_digest")
        )
        for o in candidate
        if "elapsed_ms" in o and not o.get("fallback") and ("output_digest" in o)
    }
    if len(answers) < constant_minimum(len(answers)) or len(set(answers.values())) != 1:
        return False
    from collections import Counter

    seen = Counter(
        repr(semantic_key(o["prediction"])) if "prediction" in o else o.get("output_digest")
        for o in reference
        if o["input"] in answers and "output_digest" in o
    )
    return sum(count >= 2 for count in seen.values()) >= 2


def comparison_report(
    candidate,
    reference,
    *,
    quality_reliable,
    provenance,
    findings=(),
    agreement=False,
    workload_fidelity=False,
    task_metric_name=None,
    positive_label=None,
    include_confirmation=False,
    evaluation=None,
    selection_v2=False,
    semantics=None,
    development=None,
    classes=None,
    reference_quality=None,
    _selection_metrics=False,
):
    """Compare paired observations. ``agreement`` evaluators need a reference answer.

    Under report-selection-v2, ``development`` supplies the (candidate, reference)
    development observations so a held-out publication keeps its development
    evaluation separate from the confirmation evaluation (R01).
    """
    if selection_v2:
        return _comparison_report_v2(
            candidate,
            reference,
            quality_reliable=quality_reliable,
            provenance=provenance,
            findings=findings,
            agreement=agreement,
            workload_fidelity=workload_fidelity,
            include_confirmation=include_confirmation,
            evaluation=evaluation,
            semantics=semantics,
            development=development,
            classes=classes,
            reference_quality=reference_quality,
        )
    customer_inputs = (
        {digest(example.input) for example in evaluation.examples} if evaluation else set()
    )
    # Preserve input provenance even when customer cases were not measured. A
    # labeled cohort is not synthetic merely because other phases generated data.
    synthetic_only = not any(
        "label" in observation or observation["input"] in customer_inputs
        for observation in [*candidate, *reference]
    )
    task_left = task_right = None
    if evaluation is not None and evaluation.metric:
        from .task_metrics import evaluate_task

        roles = {o.get("role") for o in candidate if "label" in o}
        role = (
            "confirmation"
            if include_confirmation
            else "development"
            if "development" in roles
            else "training"
            if "training" in roles
            else "development"
        )

        def labeled(rows):
            return [
                dict(o, **({"status": "not_measured"} if o.get("not_measured") else {}))
                for o in rows
                if "label" in o and o.get("role") == role
            ]

        candidate_labels, reference_labels = labeled(candidate), labeled(reference)

        def cohort(rows):
            return digest(
                [
                    {k: o.get(k) for k in ("input", "label", "group", "weight", "value", "role")}
                    for o in rows
                ]
            )

        task_left = evaluate_task(
            evaluation, candidate_labels, cohort=cohort(candidate_labels), role=role
        )
        task_right = evaluate_task(
            evaluation, reference_labels, cohort=cohort(reference_labels), role=role
        )
        quality_reliable = True
    not_measured = sum(bool(o.get("not_measured")) for o in candidate)
    reference_not_measured = sum(bool(o.get("not_measured")) for o in reference)
    candidate = [o for o in candidate if not o.get("not_measured")]
    reference = [o for o in reference if not o.get("not_measured")]
    unanswered = unanswered_inputs(candidate, reference, agreement)
    left, right = (
        metrics(
            candidate,
            unanswered,
            workload_fidelity=workload_fidelity,
            selection_v2=_selection_metrics,
        ),
        metrics(
            reference,
            unanswered,
            workload_fidelity=workload_fidelity,
            selection_v2=_selection_metrics,
        ),
    )
    if task_left is not None:
        for target, task in ((left, task_left), (right, task_right)):
            target.update(
                quality=task["objective_score"],
                quality_lower=None,
                quality_upper=None,
                interval_status="unavailable",
            )
    refs = {o["input"]: o for o in reference}
    pairs = [
        (o, refs[o["input"]])
        for o in candidate
        if o["input"] in refs and "elapsed_ms" in o and "elapsed_ms" in refs[o["input"]]
    ]
    scored_candidate = {o["input"] for o in candidate} - unanswered
    compatible_quality = (
        quality_reliable
        and scored_candidate
        and scored_candidate == set(refs) - unanswered
        and not left["unresolved"]
        and not right["unresolved"]
    )
    if task_left is not None:
        compatible_quality = (
            task_left["complete"]
            and task_right["complete"]
            and task_left["cohort"] == task_right["cohort"]
            and left["quality"] is not None
            and right["quality"] is not None
        )
    cost_reference = _complete_mean(r.get("cost") for _, r in pairs)
    timing_pairs = (
        pairs
        if all(
            c.get("timing_available", True) and r.get("timing_available", True) for c, r in pairs
        )
        else []
    )
    p50_reference = percentile([r["elapsed_ms"] for _, r in timing_pairs], 0.5)
    p95_reference = percentile([r["elapsed_ms"] for _, r in timing_pairs], 0.95)
    missing = (
        not candidate
        or not reference
        or left["unresolved"]
        or right["unresolved"]
        or not_measured
        or reference_not_measured
    )
    messages = list(findings)
    if any(o.get("timing_available") is False for o in (*candidate, *reference)):
        missing = True
        messages.append(
            "Full-request latency is unavailable for recovered executions; "
            "recovery time is not latency."
        )
    if left.get("rows_with_drops"):
        messages.append(
            f"May miss entities: {left['dropped_quotation_rate']:.1%} of quotations could "
            f"not be placed in the source and were dropped ({left['rows_with_drops']} "
            + ("row" if left["rows_with_drops"] == 1 else "rows")
            + ")."
        )
    if not_measured:
        messages.append(
            f"Measurement stopped at a resource limit; {not_measured} "
            + ("input was" if not_measured == 1 else "inputs were")
            + " not measured."
        )
    if reference_not_measured:
        messages.append(
            f"Measurement stopped at a resource limit; {reference_not_measured} reference "
            + ("input was" if reference_not_measured == 1 else "inputs were")
            + " not measured."
        )
    if left["excluded"]:
        messages.append(
            f"{left['excluded']} of {left['samples']} inputs "
            + ("was" if left["excluded"] == 1 else "were")
            + " excluded from evaluator scoring because the reference LLM did not answer"
            + (" or was not measured." if reference_not_measured else ".")
        )
    if left["unresolved"] or right["unresolved"] or not candidate or not reference:
        messages.append("Some measurements or judgments are unresolved.")
    if (
        left["execution_samples"] < left["samples"] or right["execution_samples"] < right["samples"]
    ) and not _selection_metrics:
        messages.append(
            "Cost and latency cover successful executions; "
            "failed or unresolved execution charges are excluded."
        )
    elif left["execution_samples"] < left["samples"]:
        messages.append(
            "Cost covers every attempt, including failed executions at their settled "
            "charge and unresolved attempts at their upper bound."
        )
    if not quality_reliable:
        messages.append("Evaluation is unreliable; observed pass rates do not establish quality.")
    if left["critical_failures"]:
        messages.append(f"{left['critical_failures']} critical semantic failures were observed.")
    if left.get("judge_disagreements"):
        messages.append(
            f"{left['judge_disagreements']} outputs matched the supplied expected answer "
            "but failed the judge; review the evaluation instructions."
        )
    if left.get("critical_unresolved"):
        messages.append(f"{left['critical_unresolved']} critical results could not be evaluated.")
    if left.get("critical_execution_failures"):
        messages.append(f"{left['critical_execution_failures']} critical inputs failed to execute.")
    skipped = []
    for observation in (*candidate, *reference):
        for criterion in observation.get("not_applicable") or []:
            if criterion not in skipped:
                skipped.append(criterion)
    if skipped:
        messages.append(
            "Criteria not applicable to the output contract: " + "; ".join(skipped) + "."
        )
    same_inputs = bool(pairs) and len(pairs) == left["samples"] == right["samples"]
    metric_rows = [
        {
            "predicted": o.get("prediction"),
            "expected": o.get("label"),
            "weight": o.get("weight", 1),
            "status": "missing_label" if "label" not in o else None,
        }
        for o in candidate
        if "label" in o and (include_confirmation or o.get("role") != "confirmation")
    ]
    measured_metric = None
    if task_metric_name and metric_rows and task_left is None:
        from .task_metrics import task_metric

        measured_metric = task_metric(metric_rows, task_metric_name, positive_label)
    if task_left is not None:
        measured_metric = {
            "name": evaluation.metric,
            "score": task_left["objective_score"],
            **task_left["metrics"],
        }
        missing = missing or not task_left["complete"] or not task_right["complete"]
    return {
        **(
            {"task_evaluation": task_left, "reference_task_evaluation": task_right}
            if task_left is not None
            else {}
        ),
        "execution_policy": EXECUTION_POLICY,
        "measurement_status": "unreliable"
        if not quality_reliable
        else "incomplete"
        if missing
        or provenance != "held_out"
        or "Held-out or timing measurement is incomplete." in findings
        else "complete",
        "quality_reliable": quality_reliable,
        "provenance": provenance,
        "reference": right,
        "candidate": left,
        "paired": {
            "samples": len(pairs),
            "cost_ratio": _ratio(_complete_mean(c.get("cost") for c, _ in pairs), cost_reference),
            "p50_ratio": _ratio(
                percentile([c["elapsed_ms"] for c, _ in timing_pairs], 0.5), p50_reference
            ),
            "p95_ratio": _ratio(
                percentile([c["elapsed_ms"] for c, _ in timing_pairs], 0.95), p95_reference
            ),
            "quality_delta": left["quality"] - right["quality"] if compatible_quality else None,
        },
        "findings": list(dict.fromkeys(messages)),
        "failures": [
            {
                "input_digest": o["input"],
                "feedback": o.get("feedback") or "Could not evaluate."
                if o.get("passed") is None
                else o.get("feedback") or "Does not pass the evaluation.",
                "critical": bool(o.get("critical")),
            }
            for o in candidate
            if o.get("passed") is not True and o["input"] not in unanswered
        ][:5],
        "synthetic_only": synthetic_only,
        "comparability": {
            "quality": "comparable" if same_inputs and compatible_quality else "not_comparable",
            "cost": "comparable"
            if same_inputs and cost_reference is not None
            else "not_comparable",
            "latency": "comparable"
            if same_inputs and p95_reference is not None
            else "not_comparable",
        },
        **({"task_metric": measured_metric} if measured_metric else {}),
        **(
            {"length_agreement": buckets}
            if (buckets := length_agreement([o for o in candidate if o["input"] not in unanswered]))
            else {}
        ),
    }


def _cohort_digest(rows):
    return digest(
        [
            {k: o.get(k) for k in ("input", "label", "group", "weight", "value", "role")}
            for o in rows
        ]
    )


def _task_rows(rows, role):
    return [
        dict(o, **({"status": "not_measured"} if o.get("not_measured") else {}))
        for o in rows
        if "label" in o and o.get("role") == role
    ]


def _comparison_report_v2(
    candidate,
    reference,
    *,
    quality_reliable,
    provenance,
    findings,
    agreement,
    workload_fidelity,
    include_confirmation,
    evaluation,
    semantics,
    development,
    classes,
    reference_quality,
):
    """report-selection-v2 evidence: separate roles, primary-path quality, all-attempt cost."""
    from .task_metrics import evaluate_task, ranking_quality

    report = comparison_report(
        candidate,
        reference,
        quality_reliable=quality_reliable,
        provenance=provenance,
        findings=findings,
        agreement=agreement,
        workload_fidelity=workload_fidelity,
        evaluation=evaluation if evaluation is not None and not evaluation.metric else None,
        _selection_metrics=True,
    )
    report["selection_contract"] = SELECTION_CONTRACT
    messages = list(report["findings"])
    missing = report["measurement_status"] != "complete"
    if evaluation is not None and evaluation.metric:
        dev_candidate, dev_reference = development or (candidate, reference)

        def scored(rows, role):
            labeled = _task_rows(rows, role)
            return evaluate_task(
                evaluation,
                labeled,
                cohort=_cohort_digest(labeled),
                role=role,
                semantics=semantics,
                selection=True,
                classes=classes,
            )

        roles = {o.get("role") for o in dev_candidate if "label" in o}
        role = "development" if "development" in roles or not roles else "training"
        left_task, right_task = scored(dev_candidate, role), scored(dev_reference, role)
        report["development_evaluation"] = left_task
        report["reference_development_evaluation"] = right_task
        # The legacy fields stay populated with the selection evidence.
        report["task_evaluation"] = left_task
        report["reference_task_evaluation"] = right_task
        confirmation = "not_supplied"
        if include_confirmation and any(
            o.get("role") == "confirmation" for o in candidate if "label" in o
        ):
            confirmation = scored(candidate, "confirmation")
            report["reference_confirmation_evaluation"] = scored(reference, "confirmation")
        report["confirmation_evaluation"] = confirmation
        report["candidate"]["quality"] = ranking_quality(left_task)
        report["reference"]["quality"] = ranking_quality(right_task)
        for side in ("candidate", "reference"):
            report[side].update(quality_lower=None, quality_upper=None)
            report[side]["interval_status"] = "unavailable"
        comparable = (
            left_task.get("comparable")
            and right_task.get("comparable")
            and left_task["cohort"] == right_task["cohort"]
            and report["candidate"]["quality"] is not None
            and report["reference"]["quality"] is not None
        )
        report["paired"]["quality_delta"] = (
            report["candidate"]["quality"] - report["reference"]["quality"] if comparable else None
        )
        report["comparability"]["quality"] = "comparable" if comparable else "not_comparable"
        # AC-S05: the raw metric difference in label units, candidate minus reference,
        # with its direction; quality_delta stays the higher-is-better utility delta.
        if "objective" in left_task:

            def primary_value(task):
                return task.get("primary_objective", task["objective"]["value"])

            report["paired"]["objective_delta"] = (
                primary_value(left_task) - primary_value(right_task) if comparable else None
            )
            report["paired"]["objective_direction"] = left_task["objective"]["direction"]
        report["task_metric"] = {
            "name": evaluation.metric,
            "score": left_task["objective_score"],
            **left_task["metrics"],
        }
        for task in (left_task, right_task):
            if (task.get("support") or {}).get("status") == "insufficient_support" and role in {
                "development",
                "confirmation",
            }:
                support = task["support"]
                messages.append(
                    "Insufficient labeled support to rank on "
                    f"{evaluation.metric}: {support.get('positive_labels', 'n/a')} positive "
                    f"labels across {support['groups']} groups."
                )
                break
        if left_task.get("coverage", {}).get("fallback"):
            messages.append(
                f"{left_task['coverage']['fallback']} labeled rows were answered by failure "
                "fallback and count as failures of the candidate."
            )
        # R06: complete only when every required task evaluation is complete.
        required = [left_task, right_task]
        if isinstance(confirmation, dict):
            required.append(confirmation)
        missing = missing or not all(
            task["complete"] and task.get("comparable", True) for task in required
        )
        # Labeled evidence is quality-reliable by construction.
        report["quality_reliable"] = True
        report["measurement_status"] = (
            "incomplete"
            if missing
            or provenance != "held_out"
            or "Held-out or timing measurement is incomplete." in findings
            else "complete"
        )
    elif reference_quality is not None and agreement:
        # E08: the reference is scored against its own stability re-run, so it
        # faces the same sampling noise as an identical-model candidate.
        report["reference"]["quality"] = reference_quality
        report["reference"]["quality_source"] = "stability_rerun"
        if (
            report["paired"]["quality_delta"] is not None
            and report["candidate"]["quality"] is not None
        ):
            report["paired"]["quality_delta"] = report["candidate"]["quality"] - reference_quality
        messages.append("Reference quality is its agreement with an independent re-run of itself.")
    report["findings"] = list(dict.fromkeys(messages))
    return report


def task_evaluations_complete(report):
    """R06: a report is complete only when every required task evaluation is."""
    if report.get("selection_contract") is None:
        return True
    required = [
        report.get("development_evaluation"),
        report.get("reference_development_evaluation"),
    ]
    confirmation = report.get("confirmation_evaluation")
    if isinstance(confirmation, dict):
        required.append(confirmation)
    return all(
        task is None or (task.get("complete") and task.get("comparable", True)) for task in required
    )


def _has_timing(observation):
    return "elapsed_ms" in observation and observation.get("timing_available", True)


def apply_timing(report, candidate_times, timing_refs, *, passes=3):
    """Overlay full-request timing, returning the number of measured pairs.

    A recovered execution preserves quality/cost but lacks full-request latency.
    Dropping it from the quantiles would bias the cohort toward faster paths.
    """
    recovered = any(o.get("timing_available") is False for o in (*candidate_times, *timing_refs))
    for side, values in (("candidate", candidate_times), ("reference", timing_refs)):
        executions = [o for o in values if "elapsed_ms" in o]
        timed = [o for o in values if _has_timing(o)]
        available = len(timed) == len(executions)
        latency = timed if available else []
        report[side]["timing_samples"] = len(timed)
        report[side]["latency_status"] = (
            "complete" if available else "unavailable_recovered_execution"
        )
        report[side]["p99_ms"] = percentile([o["elapsed_ms"] for o in latency], 0.99)
        report[side]["p50_ms"] = percentile([o["elapsed_ms"] for o in latency], 0.5)
        pass_p95s = [
            percentile(
                [o["elapsed_ms"] for o in latency if o["input"].startswith(f"{repeat}:")],
                0.95,
            )
            for repeat in range(passes)
        ]
        report[side]["p95_ms"] = max((v for v in pass_p95s if v is not None), default=None)
    ref_by_input = {o["input"]: o for o in timing_refs if _has_timing(o)}
    measured_pairs = [o for o in candidate_times if _has_timing(o) and o["input"] in ref_by_input]
    paired_times = [] if recovered else measured_pairs
    paired_p95s = []
    for repeat in range(passes):
        subset = [o for o in paired_times if o["input"].startswith(f"{repeat}:")]
        if subset:
            paired_p95s.append(
                (
                    percentile([o["elapsed_ms"] for o in subset], 0.95),
                    percentile([ref_by_input[o["input"]]["elapsed_ms"] for o in subset], 0.95),
                )
            )
    max_ref = max((r for _, r in paired_p95s), default=None)
    report["paired"]["p95_ratio"] = max(c for c, _ in paired_p95s) / max_ref if max_ref else None
    report["paired"]["p50_ratio"] = _ratio(
        percentile([o["elapsed_ms"] for o in paired_times], 0.5),
        percentile([ref_by_input[o["input"]]["elapsed_ms"] for o in paired_times], 0.5),
    )
    report.setdefault("comparability", {})["latency"] = (
        "comparable"
        if not recovered
        and measured_pairs
        and len(measured_pairs) == len(candidate_times) == len(timing_refs)
        else "not_comparable"
    )
    if recovered:
        finding = (
            "Full-request latency is unavailable for recovered executions; "
            "recovery time is not latency."
        )
        if finding not in report.setdefault("findings", []):
            report["findings"].append(finding)
    return len(measured_pairs)


def serving_models(plan, spec):
    return {step.model for step in plan.steps if step.model} | (
        {call.model for call in spec.calls} if plan.fallback else set()
    )


def task_classes(spec):
    from .task_metrics import declared_classes

    evaluation = spec.evaluation
    if evaluation is None or evaluation.metric != "macro_f1":
        return None
    return declared_classes(spec.output_schema, evaluation.prediction_path)


def _report_measurement(key, metrics, task):
    from .search import Measurement

    return Measurement(
        key=key,
        quality=metrics.get("quality"),
        cost=metrics.get("cost"),
        p95_ms=metrics.get("p95_ms"),
        samples=metrics.get("samples", 0),
        groups=0,
        failures=metrics.get("execution_failures", 0),
        execution_failures=metrics.get("execution_failures", 0),
        unresolved=metrics.get("unresolved", 0),
        primary_successes=metrics.get("primary_successes", 0),
        task_evaluation=task,
    )

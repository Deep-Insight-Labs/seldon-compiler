"""Shared production execution/scoring aggregation and replayable batch evidence.

The hosted worker and local coordinator supply real execution and evidence stores.
No queue, SQL, catalog or hosted run-row shape is part of this phase contract.
"""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from statistics import mean
from typing import Protocol

from seldon_runtime.executor import Execution
from seldon_runtime.provider_error import ProviderError

from .assessment import ExecutionFailure, Scorer, failure_details
from .contracts import FunctionSpec, Plan, digest
from .evaluators import lower_bound
from .execution_assessment import assess_execution, execution_cost_evidence
from .search import Measurement
from .selection import SelectionContext


@dataclass(frozen=True)
class MeasurementOptions:
    reporting: bool = True
    contract: bool = True
    preassessed: bool = False
    task_mode: bool = False
    selection_v2: bool = True
    workload_fidelity: bool = True
    task_metrics: bool = True
    conditional_workflows: bool = True
    span_grounding: bool = True
    semantics: str = "evaluation-semantics-v3"
    track_terminal_jobs: bool = False
    parallel_timing: bool = False
    drain_terminal_errors: bool = False


@dataclass
class MeasurementState:
    expected: dict = field(default_factory=dict)
    outcomes: dict = field(default_factory=dict)
    failures_seen: set = field(default_factory=set)
    mismatches: list = field(default_factory=list)
    remote_scores: dict = field(default_factory=dict)
    observations: dict = field(default_factory=dict)
    diagnostic: bool = False
    report_cutoff: str | None = None


class BatchExecution(Protocol):
    async def ensure(
        self,
        plan: Plan,
        rows: list[dict],
        phase: str,
        *,
        timing: bool,
        existing_only: bool,
        terminal_jobs: dict | None,
    ) -> None:
        """Await batch admission/submission, or return for inline execution."""
        ...

    async def execute(
        self,
        plan: Plan,
        example: dict,
        phase: str,
        capacity_stop: asyncio.Event,
        *,
        score: bool,
        terminal_jobs: dict | None,
    ) -> tuple[Execution, float | None] | None:
        """Await one full runtime execution and its observed cost; never fabricated evidence."""
        ...


class AggregateStore(Protocol):
    async def load(self, key: str) -> dict | None:
        """Await authoritative completed evidence, including observations and scorer usage."""
        ...

    async def save(self, key: str, value: dict) -> None:
        """Persist immutable complete evidence before returning."""
        ...


EXECUTION_DEADLINE_MS = 55000
TIMEOUT_CODES = frozenset({"execution_timeout", "timeout", "deadline_exceeded"})


def timing_observation(observed_ms, *, outcome, bound_ms=EXECUTION_DEADLINE_MS) -> dict:
    """Keep observed time and the conservative failure bound side by side (AC-08.4)."""
    deadline = outcome in TIMEOUT_CODES or (observed_ms is not None and observed_ms >= bound_ms)
    return {
        "observed_ms": observed_ms,
        "bound_ms": bound_ms,
        "censor": "deadline_timeout" if deadline else "failed_before_deadline",
        "deadline_timeout": deadline,
    }


async def gather_measurements(awaitables):
    """Drain child sessions before coordinator lease/engine cleanup, even on cancellation."""
    tasks = [asyncio.create_task(item) for item in awaitables]
    pending = asyncio.gather(*tasks)
    try:
        return await asyncio.shield(pending)
    except BaseException:
        for task in tasks:
            if not task.done():
                task.cancel()
        drained = asyncio.gather(*tasks, return_exceptions=True)
        while not drained.done():
            try:
                await asyncio.shield(drained)
            except asyncio.CancelledError:
                continue
        if pending.done() and not pending.cancelled():
            pending.exception()
        raise


def task_failure_observation(example, *, code, not_measured=False):
    """Preserve labeled cohort identity even when execution or assessment stops."""
    return {
        "input": digest(example["input"]),
        "group": example["group"],
        "label": example["expected"],
        "weight": example.get("weight", 1),
        "value": example.get("value"),
        "role": example.get("role"),
        "status": "not_measured"
        if not_measured
        else ("unresolved" if code == "evaluation_unresolved" else "execution_failure"),
    }


async def measure_batch(
    plan: Plan,
    rows: list[dict],
    phase: str,
    *,
    spec: FunctionSpec,
    reference: Plan,
    scorer: Scorer,
    options: MeasurementOptions,
    state: MeasurementState,
    execution: BatchExecution,
    aggregates: AggregateStore | None = None,
    selection_context: SelectionContext | None = None,
    timing: bool = False,
    run_id: str = "local",
    failure_classifier: Callable = failure_details,
    assess: Callable = assess_execution,
    cost_evidence: Callable = execution_cost_evidence,
    transform: Callable | None = None,
) -> Measurement:
    expected, outcomes = state.expected, state.outcomes
    failures_seen, mismatches = state.failures_seen, state.mismatches
    remote_scores, report_observations = state.remote_scores, state.observations
    diagnostic, report_cutoff = state.diagnostic, state.report_cutoff
    reporting, contract = options.reporting, options.contract
    task_mode, selection_v2, semantics = options.task_mode, options.selection_v2, options.semantics
    try:
        aggregate_key = "aggregate:" + digest([plan.digest, [e["input"] for e in rows], phase])
        cached = await aggregates.load(aggregate_key) if aggregates is not None else None
        if cached:
            expected.update(cached["expected"])
            outcomes.update(cached["outcomes"])
            diagnostic = diagnostic or cached["diagnostic"]
            failures_seen.update(cached["failures_seen"])
            if reporting and cached.get("report_cutoff"):
                report_cutoff = cached["report_cutoff"]
            elif (
                reporting
                and not phase.startswith("search:")
                and "provider_capacity" in cached["failures_seen"]
            ):
                # Aggregates saved before cutoff reasons were recorded.
                report_cutoff = "provider_capacity"
            scorer.costs.extend(cached["judge_costs"])
            scorer.latencies.extend(cached["judge_latencies"])
            mismatches.extend(cached["mismatches"][: max(0, 8 - len(mismatches))])
            if reporting:
                report_observations[(plan.digest, phase)] = cached.get("report_observations", [])
            return Measurement(**cached["measurement"])
        results = []
        observations = []
        group_scores = {}
        failures = 0
        critical_failures = 0
        # AC-E06: the same split as report_execution.critical_kind.
        critical_split = {"semantic": 0, "unresolved": 0, "execution": 0}
        judge_cost_start = len(scorer.costs)
        judge_latency_start = len(scorer.latencies)

        capacity_stop = asyncio.Event()
        capacity_failure = None
        cutoff_code = None

        terminal_jobs = {} if options.track_terminal_jobs else None

        async def measured(e):
            nonlocal diagnostic, capacity_failure, cutoff_code
            try:
                return e, await execution.execute(
                    plan, e, phase, capacity_stop, score=not timing, terminal_jobs=terminal_jobs
                )
            except (ValueError, TimeoutError, ProviderError) as exc:
                if isinstance(exc, getattr(execution, "terminal_exceptions", ())):
                    if options.drain_terminal_errors:
                        # Local paid siblings already in flight must settle before
                        # an admission cutoff ends this phase. Do not fabricate a
                        # candidate observation from the terminal adapter error.
                        return e, exc
                    raise
                code = exc.code if isinstance(exc, ExecutionFailure) else str(exc)
                candidate_capacity = reporting and phase.startswith("search:")
                if str(exc) == "provider_capacity" and not candidate_capacity:
                    capacity_stop.set()
                    capacity_failure = exc
                if reporting:
                    from .report_metrics import resource_cutoff

                    stop = resource_cutoff(
                        failure_classifier(exc)["code"]
                        if contract and isinstance(exc, ProviderError)
                        else code,
                        phase,
                        contract=bool(contract),
                    )
                    if stop:
                        capacity_stop.set()
                        cutoff_code = cutoff_code or stop
                failures_seen.add(code)
                logging.getLogger(__name__).warning(
                    "prompt_measurement_failed run=%s phase=%s input=%s "
                    "error_type=%s provider_code=%s cause_code=%s",
                    run_id,
                    phase,
                    digest(e["input"]),
                    type(exc).__name__,
                    (exc.upstream_code or exc.code)
                    if isinstance(exc, ProviderError)
                    else exc.code
                    if isinstance(exc, ExecutionFailure)
                    else None,
                    failure_classifier(exc).get("cause_code"),
                )
                if plan.digest == reference.digest:
                    details = (
                        {"outcome": exc.outcome, "code": exc.code}
                        if isinstance(exc, ExecutionFailure)
                        else failure_classifier(exc)
                    )
                    outcomes[digest(e["input"])] = details
                    diagnostic = diagnostic or details["outcome"] == "refused"
                if not reporting:
                    return e, None
                from .report_metrics import NOT_MEASURED

                return e, {
                    "error": details["outcome"]
                    if plan.digest == reference.digest
                    else failure_classifier(exc)["outcome"],
                    # Capacity or funding refused the work: the program was not measured.
                    "not_measured": code in NOT_MEASURED,
                    # Typed cause keeps unknown dispatch distinct from failure (W5).
                    **({"code": failure_classifier(exc)["code"]} if contract else {}),
                    **(
                        {"attempt_accounting_complete": exc.accounting_complete}
                        if getattr(exc, "accounting_complete", None) is not None
                        else {}
                    ),
                    # E01: a failed execution's settled charge is still its cost.
                    **(
                        {"attempt_usd": exc.charge}
                        if options.workload_fidelity and getattr(exc, "charge", None) is not None
                        else {}
                    ),
                    **(
                        {"attempt_upper_usd": exc.charge_upper}
                        if options.workload_fidelity and getattr(exc, "charge_upper", None)
                        else {}
                    ),
                    **(
                        {"observed_ms": exc.observed_ms}
                        if contract and getattr(exc, "observed_ms", None) is not None
                        else {}
                    ),
                }

        await execution.ensure(
            plan,
            rows,
            phase,
            timing=timing,
            existing_only=bool(report_cutoff),
            terminal_jobs=terminal_jobs,
        )
        pairs = (
            [await measured(e) for e in rows]
            if timing and not options.parallel_timing
            else await gather_measurements(measured(e) for e in rows)
        )
        terminal = next((value for _, value in pairs if isinstance(value, BaseException)), None)
        if terminal is not None:
            raise terminal
        if capacity_stop.is_set():
            if not reporting:
                raise capacity_failure or ValueError("provider_capacity")
            report_cutoff = report_cutoff or cutoff_code or "provider_capacity"
        for example, value in pairs:
            if value is None or isinstance(value, dict):
                observations.append(
                    {
                        "input": digest(example["input"]),
                        "group": example["group"],
                        "passed": None,
                        "critical": example.get("critical", False),
                        "error": value.get("error", "failed") if value else "failed",
                        **(
                            task_failure_observation(
                                example,
                                code=value.get("code", "execution_failure")
                                if value
                                else "execution_failure",
                                not_measured=bool(value.get("not_measured"))
                                if value
                                else reporting and capacity_stop.is_set(),
                            )
                            if task_mode and example.get("labeled")
                            else {}
                        ),
                        # A short-circuited input after a cutoff was never dispatched.
                        "not_measured": bool(value.get("not_measured"))
                        if value
                        else reporting and capacity_stop.is_set(),
                        **(
                            {
                                "attempt_usd": value["attempt_usd"],
                                **(
                                    {
                                        "attempt_accounting_complete": value[
                                            "attempt_accounting_complete"
                                        ]
                                    }
                                    if "attempt_accounting_complete" in value
                                    else {}
                                ),
                            }
                            if value and "attempt_usd" in value
                            else {}
                        ),
                        **(
                            {"attempt_upper_usd": value["attempt_upper_usd"]}
                            if value and "attempt_upper_usd" in value
                            else {}
                        ),
                        **(
                            {
                                "code": value.get("code"),
                                "timing": timing_observation(
                                    value.get("observed_ms"), outcome=value.get("code")
                                ),
                            }
                            if contract and value and value.get("code")
                            else {}
                        ),
                    }
                )
                failures += 1
                critical_failures += int(bool(example.get("critical")))
                if example.get("critical") and not observations[-1].get("not_measured"):
                    critical_split["execution"] += 1
                group_scores[example["group"]] = 0
                continue
            result, cost = value

            financial_evidence = cost_evidence(result, cost)
            if plan.digest == reference.digest and phase.startswith("reference:"):
                expected[digest(example["input"])] = result.output
                outcomes.setdefault(digest(example["input"]), {"outcome": "answered"})
            disagreement = False
            try:
                if timing:
                    score, feedback, not_applicable = 1.0, "", []
                elif options.preassessed:
                    key = (plan.digest, digest(example["input"]), phase)
                    score = remote_scores[key]
                    feedback = remote_scores.get((*key, "feedback"), "")
                    not_applicable = remote_scores.get((*key, "not_applicable"), [])
                elif reporting:
                    assessment = await assess(
                        scorer,
                        result,
                        cost,
                        {
                            "example": example,
                            "reference": plan.digest == reference.digest
                            and phase.startswith("reference:"),
                            "expected": expected.get(digest(example["input"])),
                            "task_metrics": task_mode,
                            "semantics": semantics,
                            "span_grounding": options.span_grounding,
                        },
                        report_mode=True,
                    )
                    score, feedback = assessment["score"], assessment["feedback"]
                    not_applicable = assessment.get("not_applicable", [])
                    disagreement = bool(assessment.get("judge_disagreement"))
                else:
                    assessment = await scorer.score_result(
                        example["input"], result.output, expected.get(digest(example["input"]))
                    )
                    score, feedback = float(assessment["passed"]), assessment["feedback"]
                    not_applicable = assessment.get("not_applicable", [])
            except ValueError as exc:
                if str(exc) != "qualification_reserved":
                    raise
                if task_mode and example.get("labeled"):
                    observations.append(
                        {
                            **task_failure_observation(example, code="evaluation_unresolved"),
                            "passed": None,
                            "error": "qualification_reserved",
                            **financial_evidence,
                            "elapsed_ms": result.elapsed_ms,
                            "critical": example.get("critical", False),
                        }
                    )
                failures += 1
                critical_failures += int(bool(example.get("critical")))
                critical_split["unresolved"] += int(bool(example.get("critical")))
                group_scores[example["group"]] = 0
                continue
            unresolved_score = score is None
            grounding_status = None
            if (
                options.span_grounding
                and task_mode
                and spec.evaluation.metric == "span_f1"
                and example.get("labeled")
                and not timing
            ):
                from .task_metrics import example_verdict, span_source

                try:
                    source_text = span_source(spec.evaluation, example["input"])
                except ValueError:
                    grounding_status = "unresolved"
                else:
                    verdict, _ = example_verdict(
                        spec.evaluation, result.output, example["expected"], source_text=source_text
                    )
                    if verdict is None:
                        grounding_status = "invalid_prediction"
            if reporting:
                observations.append(
                    {
                        "input": digest(example["input"]),
                        "group": example["group"],
                        "passed": bool(score) if score is not None and not timing else None,
                        **financial_evidence,
                        "elapsed_ms": result.elapsed_ms,
                        **(
                            {"timing_available": getattr(result, "timing_available", True)}
                            if options.task_metrics or options.conditional_workflows
                            else {}
                        ),
                        "fallback": result.fallback_used,
                        **(
                            {
                                "path": list(result.path),
                                "escalation_used": result.escalation_used,
                                "prediction": result.output,
                            }
                            if options.conditional_workflows
                            else {}
                        ),
                        "output_digest": digest(result.output),
                        # span-recipes-v2 drop mode: counts only, never quotation text.
                        **(
                            {
                                "quoted_records": result.diagnostics["quoted_records"],
                                "dropped_quotations": result.diagnostics["dropped_quotations"],
                                **(
                                    {"repaired_contexts": result.diagnostics["repaired_contexts"]}
                                    if "repaired_contexts" in result.diagnostics
                                    else {}
                                ),
                            }
                            if getattr(result, "diagnostics", None)
                            else {}
                        ),
                        **(
                            {"chunked": bool(result.chunked)}
                            if plan.version == "function-plan-v4"
                            else {}
                        ),
                        "feedback": feedback,
                        "critical": example.get("critical", False),
                        **({"status": grounding_status} if grounding_status else {}),
                        **({"not_applicable": not_applicable} if not_applicable else {}),
                        **({"judge_disagreement": True} if disagreement else {}),
                        **(
                            {
                                "prediction": result.output,
                                "label": example["expected"],
                                "weight": example.get("weight", 1),
                                "role": example.get("role"),
                                **({"value": example.get("value")} if task_mode else {}),
                            }
                            if "expected" in example
                            else {}
                        ),
                    }
                )
                if score is None:
                    failures += 1
                    score = 0.0
            if score < 1 and len(mismatches) < 8:
                mismatches.append(
                    {
                        "phase": phase,
                        "family": example.get("family"),
                        "input": example["input"],
                        "actual": result.output,
                        "reference_output" if scorer.independent else "expected": expected.get(
                            digest(example["input"])
                        ),
                        "feedback": feedback,
                    }
                )
            critical_failures += int(bool(example.get("critical")) and score < 1)
            if example.get("critical") and score < 1:
                critical_split["unresolved" if unresolved_score else "semantic"] += 1
            group_scores[example["group"]] = min(group_scores.get(example["group"], 1), score)
            elapsed = result.elapsed_ms
            if (options.task_metrics or options.conditional_workflows) and not getattr(
                result, "timing_available", True
            ):
                elapsed = None
            results.append((score, cost, elapsed))
        # Never turn an interrupted/replayed request into a fast full-request sample,
        # or compute an apparently complete percentile from only the remaining rows.
        times = sorted(r[2] for r in results) if all(r[2] is not None for r in results) else []
        # Report ranking compares programs only on inputs they were actually measured
        # on: refused (not measured) inputs leave the denominator and the cohort.
        skipped = (
            {o["input"] for o in observations if o.get("not_measured")} if reporting else set()
        )
        task_evaluation = None
        if task_mode and not timing:
            from .task_metrics import evaluate_task

            labeled_observations = [o for o in observations if "label" in o]
            roles = {o.get("role") for o in labeled_observations}
            role = next(iter(roles)) if len(roles) == 1 else "mixed"
            task_cohort = digest(
                [
                    {
                        "input": o["input"],
                        "group": o["group"],
                        "label": o["label"],
                        "weight": o.get("weight", 1),
                        "value": o.get("value"),
                        "role": o.get("role"),
                    }
                    for o in labeled_observations
                ]
            )
            task_evaluation = evaluate_task(
                spec.evaluation,
                labeled_observations,
                cohort=task_cohort,
                role=role,
                **(
                    {
                        "semantics": semantics,
                        "selection": True,
                        "classes": selection_context.classes,
                    }
                    if selection_v2
                    else {}
                ),
            )
        from .report_metrics import all_attempt_cost
        from .task_metrics import ranking_quality

        measured_cost = (
            mean(r[1] for r in results)
            if results and (reporting or not failures) and all(r[1] is not None for r in results)
            else None
        )
        if selection_v2 and reporting:
            measured_cost = all_attempt_cost(observations)[0]
        if any(o.get("attempt_accounting_complete") is False for o in observations):
            measured_cost = None
        if selection_v2 and reporting and not task_evaluation:
            # E02: a fallback answer is not the candidate's own quality.
            primary_scores = [
                float(o.get("passed") is True and not o.get("fallback"))
                for o in observations
                if not o.get("not_measured")
            ]
        measurement = Measurement(
            plan.digest,
            (
                ranking_quality(task_evaluation)
                if selection_v2
                else task_evaluation["objective_score"]
            )
            if task_evaluation
            else (
                sum(primary_scores) / max(1, len(primary_scores))
                if selection_v2 and reporting
                else sum(r[0] for r in results) / max(1, len(rows) - len(skipped))
            ),
            measured_cost,
            times[min(len(times) - 1, math.ceil(0.95 * len(times)) - 1)]
            if times and (reporting or not failures)
            else None,
            len(rows),
            len({e["group"] for e in rows}),
            failures=failures,
            critical_failures=critical_failures,
            critical_semantic_failures=critical_split["semantic"],
            critical_unresolved=critical_split["unresolved"],
            critical_execution_failures=critical_split["execution"],
            lower_quality=None if task_evaluation else lower_bound(list(group_scores.values())),
            fidelity=len(rows),
            upper_quality=None
            if task_evaluation
            else 1 - lower_bound([1 - x for x in group_scores.values()]),
            task_evaluation=task_evaluation,
            **(
                {
                    "p50_ms": times[min(len(times) - 1, math.ceil(0.5 * len(times)) - 1)]
                    if times
                    else None,
                    "primary_successes": sum(
                        "elapsed_ms" in o and not o.get("fallback") for o in observations
                    ),
                    "execution_failures": sum(
                        "elapsed_ms" not in o and not o.get("not_measured") for o in observations
                    ),
                    "unresolved": sum(o.get("passed") is None for o in observations)
                    if not timing
                    else 0,
                    "passed": sum(o.get("passed") is True for o in observations),
                    **(
                        {
                            "fallback_rate": sum(bool(o.get("fallback")) for o in executed)
                            / len(executed)
                            if (executed := [o for o in observations if "elapsed_ms" in o])
                            else None
                        }
                        if selection_v2
                        else {}
                    ),
                    "cohort": digest(
                        [
                            scorer.spec.digest,
                            sorted(
                                digest(e["input"])
                                for e in rows
                                if digest(e["input"]) not in skipped
                            ),
                        ]
                    ),
                }
                if reporting
                else {}
            ),
        )
        if transform is not None:
            measurement = transform(measurement, observations, plan, rows, phase)
        if reporting:
            report_observations[(plan.digest, phase)] = observations
        if aggregates is not None:
            identities = {digest(e["input"]) for e in rows}
            await aggregates.save(
                aggregate_key,
                {
                    "measurement": asdict(measurement),
                    **(
                        {"report_observations": observations, "report_cutoff": cutoff_code}
                        if reporting
                        else {}
                    ),
                    "expected": {k: v for k, v in expected.items() if k in identities},
                    "outcomes": {k: v for k, v in outcomes.items() if k in identities},
                    "diagnostic": diagnostic,
                    "failures_seen": sorted(failures_seen),
                    "judge_costs": scorer.costs[judge_cost_start:],
                    "judge_latencies": scorer.latencies[judge_latency_start:],
                    "mismatches": mismatches[:8],
                },
            )
        return measurement

    finally:
        state.diagnostic, state.report_cutoff = diagnostic, report_cutoff

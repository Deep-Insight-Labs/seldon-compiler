"""Portable execution assessment preserves frozen metrics and unresolved evidence.

Scorers are awaited. Optional synchronous verdict and failure-classification
adapters preserve caller-specific semantics without importing platform services.
"""

from dataclasses import asdict

from seldon_runtime.deadline import AdmissionFailure
from seldon_runtime.provider_error import ProviderError

from .assessment import failure_details
from .contracts import digest


def execution_cost_evidence(execution, cost):
    """Observed money stays unknown until every physical attempt is settled."""
    accounting = execution.attempt_accounting
    if accounting is None:
        return {"cost": cost}
    return {
        "cost": accounting["known_usd"] if accounting["complete"] else None,
        "attempt_usd": accounting["known_usd"],
        "attempt_upper_usd": accounting["unknown_upper_usd"],
        "attempt_accounting_complete": accounting["complete"],
    }


async def assess_execution(
    scorer,
    execution,
    cost,
    payload,
    *,
    report_mode=False,
    verdict=None,
    failure_classifier=None,
    terminal_exceptions=(),
):
    """Keep executable evidence when a report judgment cannot be resolved."""
    classify_failure = failure_classifier or failure_details
    assessment = None
    error = None
    example = payload["example"]
    if payload.get("task_metrics") and example.get("labeled") and payload.get("score", True):
        from .task_metrics import evaluate_task, project_prediction

        evaluation = scorer.spec.evaluation
        observation = {
            "label": example["expected"],
            "input": digest(example["input"]),
            "group": example.get("group") or digest(example["input"]),
            "fallback": execution.fallback_used,
            "prediction": execution.output,
            "weight": example.get("weight", 1),
            "value": example.get("value"),
        }
        if payload.get("span_grounding") and evaluation.metric == "span_f1":
            from .task_metrics import span_source

            try:
                observation["source_text"] = span_source(evaluation, example["input"])
            except ValueError:
                return {
                    "outcome": "answered",
                    "execution": asdict(execution),
                    "cost": cost,
                    "score": None,
                    "feedback": "Source context is unavailable.",
                    "not_applicable": [],
                    "assessment_error": "span_source_unavailable",
                    "judge_costs": [],
                    "judge_latencies": [],
                }
        measured = evaluate_task(
            evaluation,
            [observation],
            cohort=digest(example["input"]),
            role=example.get("role"),
            **(
                {"semantics": payload["semantics"]}
                if payload.get("semantics")
                in {"evaluation-semantics-v2", "evaluation-semantics-v3"}
                else {}
            ),
        )
        if payload.get("semantics") in {"evaluation-semantics-v2", "evaluation-semantics-v3"}:
            # AC-S07: labeled ``passed`` is the metric's own per-example verdict.
            from .task_metrics import example_verdict

            override = verdict(example["input"], execution.output) if verdict is not None else None
            outcome, _ = (
                override
                if override is not None
                else example_verdict(
                    evaluation,
                    execution.output,
                    example["expected"],
                    source_text=observation.get("source_text"),
                    semantics=payload.get("semantics"),
                )
            )
            correct = bool(outcome)
        else:
            try:
                correct = digest(project_prediction(evaluation, execution.output)) == digest(
                    example["expected"]
                )
            except ValueError:
                correct = False
        # Per-item correctness is diagnostic only; cohort scoring owns the objective.
        return {
            "outcome": "answered",
            "execution": asdict(execution),
            "cost": cost,
            "score": float(correct) if measured["complete"] else None,
            "feedback": "Labeled task outcome",
            "not_applicable": [],
            "assessment_error": None if measured["complete"] else "invalid_prediction",
            "judge_costs": [],
            "judge_latencies": [],
        }
    try:
        if payload.get("score", True):
            expected = execution.output if payload["reference"] else payload["expected"]
            if (
                report_mode
                and not getattr(scorer, "independent", False)
                and getattr(getattr(scorer, "spec", None), "evaluator", None) != "rubric"
                and expected is None
            ):
                raise ValueError("evaluation_expected_required")
            assessment = await scorer.score_result(
                payload["example"]["input"], execution.output, expected
            )
    except terminal_exceptions:
        raise
    except (ValueError, TimeoutError, ProviderError) as exc:
        if isinstance(exc, AdmissionFailure):
            raise
        if not report_mode:
            raise
        error = (
            str(exc)
            if str(exc)
            in {
                "evaluation_unreliable",
                # The judge answered but could not decide; not an execution failure.
                "evaluation_unresolved",
                "evaluation_expected_required",
                "qualification_reserved",
                # AC-E04: no applicable criterion is an unresolved judgment.
                "no_applicable_criteria",
            }
            else classify_failure(exc)["code"]
        )
    return {
        "outcome": "answered",
        "execution": asdict(execution),
        "cost": cost,
        "score": float(assessment["passed"]) if assessment is not None else None,
        "feedback": assessment["feedback"] if assessment is not None else "Could not evaluate.",
        "not_applicable": (assessment or {}).get("not_applicable", []),
        **({"judge_disagreement": True} if (assessment or {}).get("judge_disagreement") else {}),
        "assessment_error": error,
        "judge_costs": scorer.costs,
        "judge_latencies": scorer.latencies,
    }

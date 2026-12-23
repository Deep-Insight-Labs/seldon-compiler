"""Reporting retains uncertainty and separates selection from held-out evidence."""

import pytest

from seldon_compiler.contracts import EvaluationFunction
from seldon_compiler.report_metrics import (
    apply_timing,
    comparison_report,
    constant_output_v2,
    metrics,
)


@pytest.fixture
def observation():
    def make(identity, **updates):
        return {
            "input": identity,
            "group": identity,
            "passed": True,
            "elapsed_ms": 10,
            "cost": 1,
            "fallback": False,
            **updates,
        }

    return make


def test_report_v2_includes_failed_charge_and_unknown_exposure_once(observation):
    rows = [
        observation("success", attempt_usd=1),
        {"input": "failed", "passed": False, "attempt_usd": 3},
        {"input": "unresolved", "passed": None, "attempt_upper_usd": 2},
        {"input": "never-sent", "not_measured": True},
    ]
    legacy = metrics(rows)
    current = metrics(rows, selection_v2=True)
    assert legacy["cost"] == 1
    assert current["cost"] == 2
    assert current["cost_lower"] == 4
    assert current["cost_upper"] == 6
    assert current["attempt_cost"] is None
    assert current["samples"] == 3
    assert current["execution_failures"] == 2
    assert current["quality"] == pytest.approx(1 / 3)


def test_missing_price_stays_unknown_instead_of_zero_or_dropping_the_request(observation):
    result = metrics([observation("priced"), observation("unpriced", cost=None)], selection_v2=True)
    assert result["samples"] == 2
    assert result["cost"] is None
    assert result["cost_lower"] == 1
    assert result["cost_upper"] is None
    assert result["attempt_cost"] is None


def test_fallback_changes_primary_quality_only_under_frozen_v2_semantics(observation):
    rows = [observation("primary"), observation("fallback", fallback=True)]
    assert metrics(rows)["quality"] == 1
    result = metrics(rows, selection_v2=True)
    assert result["quality"] == 0.5
    assert result["fallback_rate"] == 0.5
    assert result["primary_successes"] == 1


def test_development_selection_keeps_held_out_failure_separate(observation):
    evaluation = EvaluationFunction(instructions="Compare the label.", metric="exact_match")

    def cohort(role, correct):
        return [
            observation(
                f"{role}-{index}",
                role=role,
                weight=1,
                label={"answer": index % 2},
                prediction={"answer": index % 2 if correct else 1 - index % 2},
                passed=correct,
            )
            for index in range(16)
        ]

    development = cohort("development", True)
    report = comparison_report(
        cohort("confirmation", False),
        cohort("confirmation", True),
        quality_reliable=True,
        provenance="held_out",
        evaluation=evaluation,
        selection_v2=True,
        semantics="evaluation-semantics-v2",
        include_confirmation=True,
        development=(development, development),
    )
    assert report["selection_contract"] == "report-selection-v2"
    assert report["development_evaluation"]["role"] == "development"
    assert report["confirmation_evaluation"]["role"] == "confirmation"
    assert report["development_evaluation"]["objective_score"] == 1
    assert report["confirmation_evaluation"]["objective_score"] == 0
    assert report["candidate"]["quality"] == 1
    assert report["paired"]["quality_delta"] == 0


def test_recovered_execution_makes_latency_unknown_without_losing_quality(observation):
    rows = [observation("case")]
    report = comparison_report(rows, rows, quality_reliable=True, provenance="held_out")
    measured_pairs = apply_timing(
        report,
        [observation("0:case", timing_available=False)],
        [observation("0:case", elapsed_ms=20)],
    )
    assert measured_pairs == 0
    assert report["candidate"]["quality"] == 1
    assert report["candidate"]["p95_ms"] is None
    assert report["paired"]["p95_ratio"] is None
    assert report["comparability"]["latency"] == "not_comparable"


def test_constant_output_rejects_ignored_inputs_but_allows_correct_constant_labels(observation):
    evaluation = EvaluationFunction(instructions="Compare the label.", metric="exact_match")
    candidate = [
        observation(str(index), label={"answer": index % 2}, prediction={"answer": 0})
        for index in range(8)
    ]
    assert constant_output_v2(candidate, [], evaluation, semantics="evaluation-semantics-v2")
    correct_constant = [{**row, "label": {"answer": 0}} for row in candidate]
    assert not constant_output_v2(
        correct_constant, [], evaluation, semantics="evaluation-semantics-v2"
    )

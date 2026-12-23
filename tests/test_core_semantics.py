"""Historical behavior must survive extraction and future local-runner work."""

import pytest
from pydantic import ValidationError
from seldon_runtime.program_validation import validate_program

from seldon_compiler.contracts import EvaluationFunction, Plan, Policy, SearchPreferences, Step
from seldon_compiler.search import (
    archive_frontier,
    candidates,
    next_candidate,
    qualify,
    select_candidate,
    task_comparable,
)
from seldon_compiler.task_metrics import evaluate_task


def test_measured_tradeoffs_choose_by_objective_without_discarding_alternatives(measurement):
    reference = measurement("reference", quality=1, cost=1, latency=1000)
    cheap = measurement("cheap", cost=0.1, latency=900)
    fast = measurement("fast", cost=0.2, latency=100)
    dominated = measurement("dominated", quality=0.9, cost=0.3, latency=950)
    rows = [cheap, fast, dominated]
    assert select_candidate(rows, reference, Policy()).key == "cheap"
    assert select_candidate(rows, reference, Policy(objective="latency")).key == "fast"
    assert {row.key for row in archive_frontier(rows)} == {"cheap", "fast"}


@pytest.mark.parametrize("objective", ["cost", "latency", "quality"])
def test_legacy_qualification_rejects_unknown_cost_even_without_cost_preferences(
    measurement, objective
):
    reference = measurement("reference", quality=1, cost=1, latency=1000)
    unknown = measurement("unknown", cost=None)
    policy = SearchPreferences(objective=objective)
    assert not qualify(unknown, reference, policy)
    assert select_candidate([unknown], reference, policy) is None
    assert unknown.cost is None


@pytest.mark.parametrize("fields", [{"critical_failures": 1}, {"failures": 1}])
def test_fast_cheap_but_failed_candidate_cannot_qualify(measurement, fields):
    reference = measurement("reference", quality=1, cost=1, latency=1000)
    failed = measurement("failed", quality=1, cost=0.001, latency=1, **fields)
    assert not qualify(failed, reference, Policy())


def test_candidates_are_valid_unique_and_do_not_mutate_the_source(function_spec):
    before = function_spec.model_dump()
    plans = candidates(function_spec, ["custom-small", "custom-small", "custom-fast"])
    assert len({plan.digest for plan in plans}) == len(plans)
    assert plans[0].steps[0].model == "reference"
    assert {step.model for plan in plans for step in plan.steps} == {
        "reference",
        "custom-small",
        "custom-fast",
    }
    for plan in plans:
        validate_program(plan, function_spec)
        assert Plan.model_validate(plan.model_dump()).digest == plan.digest
    assert function_spec.model_dump() == before
    invalid = Plan(steps=[Step(id="wrong", op="llm", model="custom", call="missing")])
    with pytest.raises(ValueError, match="unknown_call"):
        validate_program(invalid, function_spec)


def test_scheduler_does_not_reschedule_measured_candidates(function_spec, measurement):
    plans = candidates(function_spec, ["custom-small", "custom-fast"])
    reference = measurement(plans[0].digest, quality=1, cost=1, latency=1000)
    chosen, reason = next_candidate(
        plans, [reference], reference, Policy(), seed=7, exhaustive=True
    )
    assert chosen.digest != reference.key
    assert reason == "complete_screen"
    measured = [measurement(plan.digest) for plan in plans]
    assert next_candidate(plans, measured, reference, Policy(), seed=7, exhaustive=True) == (
        None,
        "space_exhausted",
    )


def test_metric_versions_preserve_numeric_equality_and_frozen_definition(observations):
    evaluation = EvaluationFunction(instructions="Score it.", metric="exact_match")
    data = observations([(3, 3), (3, 3.0), (3, 4), (3, 300)])
    legacy = evaluate_task(evaluation, data, cohort="c", role="development")
    current = evaluate_task(
        evaluation, data, cohort="c", role="development", semantics="evaluation-semantics-v2"
    )
    assert legacy["objective_score"] == 0.25
    assert current["objective_score"] == 0.5
    assert legacy["metric_definition"] != current["metric_definition"]
    binary = EvaluationFunction(instructions="Score it.", metric="binary_f1", positive_label=True)
    empty = evaluate_task(binary, [], cohort="c", role="development")
    # Existing v1 definition from historical fixtures; changing it invalidates evidence reuse.
    assert empty["metric_definition"] == (
        "a2308b15f18c307001fc47ee92b4b83c73f39be4f4a68ce268514f3bec29e5f6"
    )


def test_selection_cannot_compare_different_cohorts(measurement):
    evidence = {
        "complete": True,
        "role": "development",
        "metric_definition": "frozen-metric",
        "cohort": "one",
    }
    reference = measurement("reference", task_evaluation=evidence)
    same = measurement("same", task_evaluation=dict(evidence))
    other = measurement("other", task_evaluation={**evidence, "cohort": "two"})
    assert task_comparable(same, reference)
    assert not task_comparable(other, reference)


def test_policy_roundtrip_retains_legacy_omission_and_rejects_invalid_constraints():
    legacy = Policy().model_dump()
    assert "metric_constraints" not in legacy
    assert Policy.model_validate(legacy).model_dump() == legacy
    assert Policy(metric_constraints=[]).model_dump()["metric_constraints"] == []
    with pytest.raises(ValidationError, match="metric_constraint_out_of_range"):
        Policy(metric_constraints=[{"metric": "precision", "minimum": 1.1}])

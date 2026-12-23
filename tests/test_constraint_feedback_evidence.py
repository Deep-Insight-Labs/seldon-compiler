"""Constraint guidance keeps training targets and awaits numeric evidence persistence."""

from dataclasses import replace
from decimal import Decimal

import pytest

from seldon_compiler.constraint_feedback import eligible_parent, target_block
from seldon_compiler.contracts import EvaluationFunction, SearchPreferences
from seldon_compiler.feedback_admission import (
    admitted_usd,
    baseline_record,
    ceiling_reached,
    measured_bound_usd,
)
from seldon_compiler.feedback_evidence import FeedbackEvidence, new_section
from seldon_compiler.search import Measurement


def measured(role="development", execution_failures=0):
    return Measurement(
        key="parent",
        quality=1.0,
        cost=None,
        p95_ms=10,
        samples=200,
        groups=200,
        execution_failures=execution_failures,
        task_evaluation={
            "role": role,
            "comparable": True,
            "primary_metrics": {"precision": 1},
            "primary_objective": 1,
            "group_stats": {str(i): {"tp": 1, "fp": 0} for i in range(30)},
        },
    )


def test_targets_keep_conservative_bounds_and_forbid_heldout():
    evaluation = EvaluationFunction(instructions="Labels", metric="binary_f1", positive_label=True)
    preferences = SearchPreferences(metric_constraints=[{"metric": "precision", "minimum": 0.95}])
    training = measured("training")
    target = target_block(training, training, preferences, evaluation)
    assert target["constraints"][0]["status"] == "tight"
    assert target["constraints"][0]["bound_95"] == pytest.approx(0.905, abs=0.001)
    with pytest.raises(ValueError, match="feedback_target_requires_training"):
        target_block(measured(), training, preferences, evaluation)
    assert eligible_parent(measured(execution_failures=2))
    assert not eligible_parent(measured(execution_failures=3))
    assert not eligible_parent(training)


@pytest.mark.asyncio
async def test_evidence_waits_for_persistence_and_guidance_keeps_training_role(function_spec):
    evaluation = EvaluationFunction(instructions="Labels", metric="binary_f1", positive_label=True)
    spec = function_spec.model_copy(update={"evaluation": evaluation})
    section = new_section(evaluation)
    persisted = []

    async def persist(value):
        persisted.append(value["records"].copy())

    training, development = measured("training"), measured()
    evidence = FeedbackEvidence(
        spec, SearchPreferences(), training, [development], section, persist
    )
    await evidence.parent_measured(None, training, development, 0, 0)
    assert len(persisted) == 1
    assert evidence.guidance(0, 0)["target"]["evidence_role"] == "training"
    child = replace(development, key="child")
    await evidence.child_measured(None, type("Plan", (), {"digest": "child"})(), child, 0, 0)
    assert len(persisted) == 2
    assert set(section["records"]) == {"0:0:parent", "0:0:child"}


def test_feedback_admission_preserves_unknown_and_frozen_cumulative_ceiling():
    assert measured_bound_usd(None, 2, 1, 10) is None
    assert admitted_usd(None, Decimal("4")) == Decimal("4")
    assert admitted_usd(Decimal("5"), Decimal("4")) == Decimal("4")
    frozen = baseline_record("measured-reference-bound-v1", "3", "10", ".3")
    assert not ceiling_reached("5.99", frozen["baseline_usd"], frozen["ceiling_usd"])
    assert ceiling_reached("6", frozen["baseline_usd"], frozen["ceiling_usd"])

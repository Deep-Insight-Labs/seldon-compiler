"""Conditional search preserves typed candidates and its training/qualification boundary."""

import json
from pathlib import Path

import pytest
from conditional_cases import conditional_case
from seldon_runtime.executor import execute

from seldon_compiler.conditional_candidates import templates
from seldon_compiler.conditional_gates import baseline_evidence
from seldon_compiler.conditional_qualification import qualify
from seldon_compiler.contracts import EvaluationFunction, digest
from seldon_compiler.feature_catalog import build_catalog
from seldon_compiler.recipes import validate_program


def test_historical_candidate_digests_and_heldout_isolation():
    spec, plans, training, observations = conditional_case()
    expected = json.loads(Path(__file__).with_name("conditional_goldens.json").read_text())
    candidates = templates(spec, plans, training, observations)
    assert [p.digest for p in candidates] == expected
    assert {"input_route", "cheap_result", "validated", "nested_cheap"} <= {
        p.steps[0].id for p in candidates
    }
    for plan in candidates:
        validate_program(plan, spec)
    training.append({"input": {"HELDOUT_SECRET": True}, "role": "confirmation"})
    assert [p.digest for p in templates(spec, plans, training, observations)] == expected


@pytest.mark.asyncio
async def test_real_nested_escalation_executes_all_three_routes():
    spec, plans, training, observations = conditional_case()
    plan = next(
        p for p in templates(spec, plans, training, observations) if p.steps[0].id == "nested_cheap"
    )
    visited = []

    async def provider(model, payload):
        visited.append(model)
        return {"label": model != "strong"}

    result = await execute(
        plan, spec, {"flag": True}, provider, contract="optimizer-correctness-v5"
    )
    assert visited == ["cheap", "medium", "strong"]
    assert result.output == {"label": False}
    assert result.escalation_used


def test_gate_evidence_excludes_development_and_unlabeled_training():
    evaluation = EvaluationFunction(
        instructions="Match labels.",
        metric="binary_f1",
        positive_label=True,
        prediction_path="/label",
    )
    rows = [
        {"input": {"flag": True}, "expected": True, "group": "train", "role": "training"},
        {"input": {"flag": False}, "expected": False, "group": "dev", "role": "development"},
        {"input": {"flag": None}, "group": "unlabeled", "role": "training"},
    ]
    observed = [
        {"input": digest(row["input"]), "elapsed_ms": 1, "prediction": {"label": True}}
        for row in rows
    ]
    evidence = baseline_evidence(evaluation, rows, observed, v2=True)
    assert set(evidence.stats) == {digest(rows[0]["input"])}
    assert set(evidence.verdicts) == set(evidence.outputs) == set(evidence.stats)


def test_opaque_source_is_not_a_feature_and_missing_development_is_not_qualified():
    rows = [
        {"input": {"text": "x" * 2048 + str(i), "flag": i % 2 == 0}, "group": str(i)}
        for i in range(16)
    ]
    catalog = {feature.pointer: feature for feature in build_catalog(rows)["features"]}
    assert catalog["/text"].reason == "opaque_text"
    assert catalog["/flag"].kind == "boolean"
    spec, plans, training, observations = conditional_case()
    plan = templates(spec, plans, training, observations)[0]
    record = qualify(plan, spec, plans, {}, [], objective="quality", admitted=True, seed="test")
    assert record["state"] == "incomplete_evidence"
    assert not record["meaningfully_conditional"]

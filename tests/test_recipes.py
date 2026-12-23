"""Actual executable alternatives retain historical construction and digest order."""

import json
from pathlib import Path

import pytest
from recipe_cases import recipe_case
from seldon_runtime.output_budget import ContextOverflow
from seldon_runtime.program_validation import validate_program

from seldon_compiler.construction import label_definitions
from seldon_compiler.context_fit import ChunkFit, corpus_rows, step_fits
from seldon_compiler.contracts import canonical
from seldon_compiler.recipes import chunked_recipes, predefined
from seldon_compiler.strict_schema import require_strict_stages


@pytest.mark.parametrize("kind", ["decomposition", "spans", "chunking"])
def test_historical_recipe_digests_and_valid_programs(kind):
    case = recipe_case(kind)
    expected = json.loads(Path(__file__).with_name("recipe_goldens.json").read_text())[kind]
    plans = predefined(**case)
    assert [plan.digest for plan in plans] == expected
    for plan in plans:
        validate_program(plan, case["spec"])
    operators = {step.op for plan in plans for step in plan.steps}
    if kind == "decomposition":
        assert {"choice", "llm", "object"} <= operators
        assert any(len(plan.steps) >= 3 for plan in plans)
    elif kind == "spans":
        assert "align_spans" in operators
    else:
        assert "chunk_text" in operators
        assert any(step.over for plan in plans for step in plan.steps)


def test_context_fit_uses_the_injected_wire_admission_for_real_requests():
    case = recipe_case("chunking")
    spec, models = case["spec"], case["models"]
    calls = []

    def resolve(payload, target, policy):
        calls.append((payload, target, policy))
        if len(canonical(payload).encode()) > target["maximum_bytes"]:
            raise ContextOverflow()
        return payload, 1, 1

    targets = {models[0]: {"maximum_bytes": 9000}}
    fit = ChunkFit(targets, "context_measured_v2", corpus_rows(spec), resolve_payload=resolve)
    plans = chunked_recipes(spec, models, [], {}, fit=fit)
    assert plans and calls
    assert all(target is targets[models[0]] for _, target, _ in calls)
    assert {policy for _, _, policy in calls} == {"context_measured_v2"}
    assert any("messages" in payload for payload, _, _ in calls)
    for plan in plans:
        validate_program(plan, spec)
        assert any(step.over for step in plan.steps)
    direct = next(step for plan in predefined(**case) for step in plan.steps if step.op == "llm")
    assert not step_fits(
        spec, direct, targets[models[0]], [spec.inputs], policy=fit.policy, resolve_payload=resolve
    ).fits


def test_missing_admission_callback_cannot_claim_context_fit():
    with pytest.raises(TypeError, match="resolve_payload"):
        ChunkFit({}, "context_measured_v2")


def test_label_definitions_require_complete_unambiguous_instruction_evidence():
    schema = {"properties": {"category": {"type": "string", "enum": ["yes", "no"]}}}
    assert label_definitions(
        [{"content": "yes: Evidence supports the claim.\nno: Evidence contradicts the claim."}],
        schema,
    ) == {
        "category": {"yes": "Evidence supports the claim", "no": "Evidence contradicts the claim"}
    }
    assert label_definitions([{"content": "yes: Supported."}], schema) is None
    assert (
        label_definitions([{"content": "yes: Supported.\nyes: Repeated.\nno: Refuted."}], schema)
        is None
    )


def test_structural_candidates_keep_strict_intermediate_schemas():
    plans = predefined(**recipe_case("decomposition"))
    structured = [plan for plan in plans if len(plan.steps) >= 3]
    assert structured
    for plan in structured:
        require_strict_stages(plan)

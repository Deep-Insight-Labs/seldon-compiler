"""Independent deterministic checks must not promote a reference answer to truth."""

import pytest

from seldon_compiler.contracts import FunctionSpec
from seldon_compiler.evaluation import (
    deterministic_assessment,
    example_expectations,
    mechanical_preflight,
    validate_evaluation,
)


@pytest.fixture
def evaluated_spec(function_spec):
    def make(*, checks=(), output_schema=None, **definition):
        data = function_spec.model_dump()
        data["evaluation"] = {
            "instructions": "Classify according to the supplied task.",
            "checks": list(checks),
            **definition,
        }
        if output_schema is not None:
            data["output_schema"] = output_schema
        return FunctionSpec.model_validate(data)

    return make


def test_invalid_check_binding_is_rejected_before_judging(evaluated_spec):
    spec = evaluated_spec(checks=[{"kind": "enum", "path": "", "allowed": ["question"]}])
    with pytest.raises(ValueError, match="invalid_evaluation_check"):
        validate_evaluation(spec)


def test_schema_and_enum_failures_do_not_need_a_model(evaluated_spec):
    spec = evaluated_spec(
        checks=[{"kind": "enum", "path": "/category", "allowed": ["question", "complaint"]}]
    )
    validate_evaluation(spec)
    assert deterministic_assessment(spec, spec.inputs, {"category": "question"}) is None
    assert "schema" in deterministic_assessment(spec, spec.inputs, {})
    assert "not allowed" in deterministic_assessment(spec, spec.inputs, {"category": "other"})


def test_v2_distinguishes_absent_expected_paths_without_raising_evaluator_errors(evaluated_spec):
    spec = evaluated_spec(
        checks=[{"kind": "exact", "path": "/category"}],
        output_schema={"type": "object", "properties": {"category": {"type": "string"}}},
    )
    assert (
        deterministic_assessment(
            spec, spec.inputs, {}, {}, expected_supplied=True, semantics="evaluation-semantics-v2"
        )
        is None
    )
    failure = deterministic_assessment(
        spec,
        spec.inputs,
        {},
        {"category": "question"},
        expected_supplied=True,
        semantics="evaluation-semantics-v2",
    )
    assert "presence differs" in failure
    with pytest.raises(ValueError, match="missing_binding"):
        deterministic_assessment(spec, spec.inputs, {}, {}, expected_supplied=True)


def test_reference_answer_is_not_authoritative_under_v2(evaluated_spec):
    spec = evaluated_spec(expected_role="reference_answer")
    actual, teacher = {"category": "question"}, {"category": "complaint"}
    assert (
        deterministic_assessment(
            spec,
            spec.inputs,
            actual,
            teacher,
            expected_supplied=True,
            semantics="evaluation-semantics-v2",
        )
        is None
    )
    assert "differs" in deterministic_assessment(
        spec, spec.inputs, actual, teacher, expected_supplied=True
    )


def test_explicit_null_expectation_is_distinct_from_missing_label(evaluated_spec, function_spec):
    missing = evaluated_spec(examples=[{"input": function_spec.inputs}])
    supplied = evaluated_spec(examples=[{"input": function_spec.inputs, "expected": None}])
    assert example_expectations(missing, function_spec.inputs) == (None, False, [])
    assert example_expectations(supplied, function_spec.inputs) == (None, True, [])
    assert example_expectations(supplied, {"text": "different"}) == (None, False, [])


def test_preflight_checks_operators_independently_of_reference_correctness(evaluated_spec):
    spec = evaluated_spec(checks=[{"kind": "enum", "path": "/category", "allowed": ["question"]}])
    result = mechanical_preflight(
        spec,
        [(spec.inputs, {"category": "incorrect-reference"})],
        semantics="evaluation-semantics-v2",
    )
    assert result == {"tested": 2, "passed": 2, "untested_checks": []}

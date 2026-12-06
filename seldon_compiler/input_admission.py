"""Versioned input admission shared by local and hosted compiler preparation."""

import re

POLICY = "input-admission-v1"


def summarize(*, source, generated_attempts, supplied_rows, retained_rows, rejections):
    """Count attempted row slots separately from retained, audited inputs."""
    if not isinstance(rejections, dict) or any(
        not isinstance(key, str)
        or not re.fullmatch(r"(?:\$[a-z]+|[a-zA-Z][a-zA-Z0-9_]{0,63}):[a-z][a-z0-9_]{0,127}", key)
        for key in rejections
    ):
        raise ValueError("input_admission_summary_invalid")
    counts = (generated_attempts, supplied_rows, retained_rows, *rejections.values())
    if source not in {"supplied", "generated"} or any(
        type(value) is not int or value < 0 for value in counts
    ):
        raise ValueError("input_admission_summary_invalid")
    if (
        retained_rows > generated_attempts + supplied_rows
        or (source == "generated" and supplied_rows != 0)
        or (source == "supplied" and generated_attempts != 0)
    ):
        raise ValueError("input_admission_summary_invalid")
    return {
        "policy": POLICY,
        "source": source,
        "generated_attempts": generated_attempts,
        "supplied_rows": supplied_rows,
        "rejected_rows": sum(rejections.values()),
        "retained_rows": retained_rows,
        "rejections": dict(rejections),
    }


def validate_summary(value):
    keys = {
        "policy",
        "source",
        "generated_attempts",
        "supplied_rows",
        "rejected_rows",
        "retained_rows",
        "rejections",
    }
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError("input_admission_summary_invalid")
    expected = summarize(**{key: value[key] for key in keys - {"policy", "rejected_rows"}})
    if expected != value:
        raise ValueError("input_admission_summary_invalid")
    return expected


def validate_policy(value):
    if value is not None and value != POLICY:
        raise ValueError("input_admission_policy_unsupported")
    return value


class InputAdmissionError(ValueError):
    """A supplied row is invalid; diagnostics contain indices and contract IDs only."""

    code = "provided_input_invalid"

    def __init__(self, row_index, failure, *, input_source="dataset"):
        if input_source not in {"dataset", "evaluation_examples"}:
            raise ValueError("input_admission_source_invalid")
        self.detail = {
            "input_source": input_source,
            "row_index": row_index,
            "check_id": failure["check_id"],
            "reason": failure["reason"],
            "paths": list(failure.get("paths", [])),
        }
        super().__init__(self.code)


def inspect_input(spec, inputs, *, policy):
    """Return bounded, content-free failures without executing the workflow."""
    if validate_policy(policy) is None:
        return []
    if not isinstance(inputs, dict):
        return [{"check_id": "$input", "reason": "input_object_required", "paths": []}]
    from seldon_runtime.executor import validate_inputs
    from seldon_runtime.input_checks import InputCheckError

    try:
        # The runtime checks the schema/invariants once, then verifies original
        # external bindings and expanded requests without executing providers.
        validate_inputs(spec, inputs)
    except InputCheckError as exc:
        return exc.failures
    except ValueError as exc:
        reason = (
            str(exc)
            if str(exc)
            in {"missing_binding", "expanded_request_too_large", "invalid_function_inputs"}
            else "input_bindings"
        )
        return [{"check_id": "$bindings", "reason": reason, "paths": ["input#"]}]
    return []


def validate_evaluation_inputs(spec, *, policy):
    """Inspect all labeled inputs locally; never inspect or transmit their labels."""
    if validate_policy(policy) is None or spec.evaluation is None:
        return
    for index, example in enumerate(spec.evaluation.examples):
        failures = inspect_input(spec, example.input, policy=policy)
        if failures:
            raise InputAdmissionError(index, failures[0], input_source="evaluation_examples")


def validate_provided_inputs(spec, rows, *, policy):
    """Reject supplied invalid rows before evaluator inference or any provider I/O.

    The zero-based row index and first failing check identify what to repair.
    Historical requests without the policy retain their original preparation.
    """
    if validate_policy(policy) is None or rows is None:
        return
    from .generation import input_identity

    examples = spec.evaluation.examples if spec.evaluation is not None else []
    excluded = {input_identity(example.input) for example in examples}
    excluded_groups = {example.group for example in examples if example.group is not None}
    seen_inputs = set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not isinstance(row.get("group"), str) or not row["group"]:
            raise InputAdmissionError(index, {"check_id": "$dataset", "reason": "group_required"})
        if row["group"] in excluded_groups:
            raise InputAdmissionError(
                index, {"check_id": "$dataset", "reason": "evaluation_group_overlap"}
            )
        failures = inspect_input(spec, row.get("input"), policy=policy)
        if failures:
            raise InputAdmissionError(index, failures[0])
        identity = input_identity(row["input"], exact=True)
        if identity in seen_inputs:
            raise InputAdmissionError(index, {"check_id": "$dataset", "reason": "duplicate_input"})
        seen_inputs.add(identity)
        if input_identity(row["input"]) in excluded:
            raise InputAdmissionError(
                index, {"check_id": "$dataset", "reason": "evaluation_input_overlap"}
            )

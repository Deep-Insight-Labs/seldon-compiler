"""Frozen readers preserve pre-extraction serialized values and reject unknown markers."""

import json
from pathlib import Path

import pytest

from seldon_compiler import frozen_options as frozen
from seldon_compiler.contracts import canonical


def test_pre_extraction_frozen_reader_bytes():
    cases = json.loads((Path(__file__).parent / "fixtures" / "frozen_options.json").read_text())
    for case in cases:
        reader = getattr(frozen, case["reader"])
        if "error" in case:
            with pytest.raises(ValueError) as failure:
                reader(*case["args"], **case["kwargs"])
            assert str(failure.value) == case["error"], case
        else:
            assert canonical(reader(*case["args"], **case["kwargs"])) == case["canonical"], case


@pytest.mark.parametrize(
    "field,reader,error",
    [
        ("optimizer_contract_version", "optimizer_contract", "optimizer_contract_unsupported"),
        ("selection_contract", "selection_contract", "selection_contract_unsupported"),
        ("constraint_bounds", "constraint_bounds", "constraint_bounds_unsupported"),
        ("selection_uncertainty", "selection_uncertainty", "selection_uncertainty_unsupported"),
        (
            "constraint_guided_feedback",
            "constraint_guided_feedback",
            "constraint_guided_feedback_unsupported",
        ),
        ("feedback_proposal", "feedback_proposal", "feedback_proposal_unsupported"),
        ("structural_proposal", "structural_proposal", "structural_proposal_unsupported"),
        ("span_recipes", "span_recipes", "span_recipes_unsupported"),
        ("instruction_envelope", "instruction_envelope", "instruction_envelope_unsupported"),
        ("conditional_generation", "conditional_generation", "conditional_generation_unsupported"),
    ],
)
def test_unknown_frozen_marker_is_rejected(field, reader, error):
    with pytest.raises(ValueError, match=f"^{error}$"):
        getattr(frozen, reader)({"budgets": {field: "unsupported-future-version"}})


@pytest.mark.parametrize("value", [True, -1, 2**63, 1.5, "1", None])
def test_invalid_seed_cannot_silently_change_search(value):
    with pytest.raises(ValueError, match="^optimizer_seed_invalid$"):
        frozen.optimizer_seed({"budgets": {"optimizer_seed": value}})


@pytest.mark.parametrize("semantics", [None, "evaluation-semantics-v1", "evaluation-semantics-v2"])
def test_current_contract_requires_its_frozen_evaluation_semantics(semantics):
    with pytest.raises(ValueError, match="^evaluation_semantics_unsupported$"):
        frozen.evaluation_semantics(
            {
                "budgets": {
                    "optimizer_contract_version": "optimizer-correctness-v8",
                    "evaluation_semantics": semantics,
                }
            }
        )


def test_feedback_admission_requires_exact_production_dictionary_and_returns_copy():
    value = dict(frozen.SPECIALIST_FEEDBACK_ADMISSION)
    read = frozen.feedback_admission_value(value)
    read["cap_fraction"] = 0.5
    assert value["cap_fraction"] == 0.3
    for invalid in (value | {"cap_fraction": 0.5}, value | {"extra": True}, {"version": "future"}):
        with pytest.raises(ValueError, match="^feedback_admission_unsupported$"):
            frozen.feedback_admission_value(invalid)


def test_revision_rendering_reads_only_the_immutable_snapshot():
    assert frozen.revision_instruction_envelope(None) is None
    assert frozen.revision_instruction_envelope(
        {"instruction_envelope": "instruction-envelope-v1"}
    ) == ("instruction-envelope-v1")
    with pytest.raises(ValueError, match="^instruction_envelope_unsupported$"):
        frozen.revision_instruction_envelope({"instruction_envelope": "future"})

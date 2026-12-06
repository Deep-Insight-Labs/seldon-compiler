"""Real evaluator inference preserves authored scope and frozen production prompts."""

import asyncio
import json
from copy import deepcopy
from pathlib import Path

import pytest
from inference_cases import inference_case

from seldon_compiler.contracts import EvaluationFunction, digest
from seldon_compiler.evaluator_inference import (
    BoundaryClarification,
    EvaluationClarification,
    infer_evaluator,
)


class Transport:
    def __init__(self, result):
        self.result = result
        self.calls = []

    async def call(self, model, payload, **options):
        self.calls.append((model, deepcopy(payload), options))
        return self.result


@pytest.mark.parametrize("kind", ["pending", "rubric", "edited"])
def test_real_inference_keeps_frozen_prompts_and_explicit_model(kind):
    source, response = inference_case(kind)
    transport = Transport(response)
    result = asyncio.run(
        infer_evaluator(source, transport, model="explicit-inference-model", task_metrics=True)
    )
    model, payload, options = transport.calls[0]
    expected = json.loads(Path(__file__).with_name("inference_goldens.json").read_text())[kind]
    assert digest(payload) == expected
    assert model == "explicit-inference-model"
    assert "CUSTOMER_SAMPLE_SECRET" not in json.dumps(payload)
    assert result["rubric"]["judge_model"] == "explicit-inference-model"
    assert result["evaluation_pending"] is False
    assert options["operation"] == (
        "preview:evaluator:v1" if kind == "rubric" else "preview:evaluation:v1"
    )
    if kind == "edited":
        assert result["evaluation"]["metric"] == "binary_f1"
        assert result["evaluation"]["positive_label"] == "yes"
        assert EvaluationFunction.model_validate(result["evaluation"]).examples == (
            EvaluationFunction.model_validate(source["evaluation"]).examples
        )


def test_completed_source_never_resolves_or_dispatches_an_inference_model():
    source = {"evaluator": "exact", "evaluation_pending": False}

    def forbidden(*args):
        raise AssertionError("completed evaluator dispatched")

    assert (
        asyncio.run(infer_evaluator(source, None, model="unused", resolve_model=forbidden))
        is source
    )


@pytest.mark.parametrize("kind", ["pending", "rubric"])
def test_new_input_policy_keeps_confirmation_facts_out_of_inference_and_restores_examples(kind):
    source, response = inference_case(kind)
    source["evaluation"] = EvaluationFunction.model_validate(
        {
            "instructions": "Evaluate the authored classification",
            "metric": "exact_match",
            "prediction_path": "/category",
            "examples": [
                {
                    "input": {"text": "TRAINING_INPUT_SENTINEL"},
                    "expected": "TRAINING_LABEL_SENTINEL",
                    "role": "training",
                    "group": "training",
                },
                {
                    "input": {"text": "CONFIRMATION_INPUT_SENTINEL"},
                    "expected": "CONFIRMATION_LABEL_SENTINEL",
                    "role": "confirmation",
                    "group": "confirmation",
                },
            ],
        }
    ).model_dump()
    original = deepcopy(source)
    for policy in (None, "input-admission-v1"):
        transport = Transport(response)
        result = asyncio.run(
            infer_evaluator(
                source,
                transport,
                model="explicit-model",
                task_metrics=True,
                **({"input_admission_policy": policy} if policy else {}),
            )
        )
        serialized = json.dumps(transport.calls[0][1])
        if policy is not None:
            assert "CONFIRMATION_INPUT_SENTINEL" not in serialized
            assert "CONFIRMATION_LABEL_SENTINEL" not in serialized
            assert "TRAINING_LABEL_SENTINEL" not in serialized
        elif kind == "rubric":
            assert "CONFIRMATION_INPUT_SENTINEL" in serialized
        assert (
            EvaluationFunction.model_validate(result["evaluation"]).examples
            == EvaluationFunction.model_validate(original["evaluation"]).examples
        )
        assert source == original


def test_model_resolution_seam_is_used_for_dispatch_and_frozen_rubric():
    source, response = inference_case()
    transport, resolved = Transport(response), []

    def resolve_model(requested):
        resolved.append(requested)
        return "bound-model"

    result = asyncio.run(
        infer_evaluator(source, transport, model="requested-model", resolve_model=resolve_model)
    )
    assert resolved == ["requested-model", "requested-model"]
    assert transport.calls[0][0] == result["rubric"]["judge_model"] == "bound-model"


def test_provider_response_cannot_authorize_context_relaxation_or_fabricate_examples():
    source, response = inference_case()
    response["evaluation"].update(
        span_context_policy="hint", examples=[{"input": "invented", "expected": "invented"}]
    )
    result = asyncio.run(infer_evaluator(source, Transport(response), model="judge"))
    assert result["evaluation"]["examples"] == []
    assert EvaluationFunction.model_validate(result["evaluation"]).span_context_policy == "strict"


@pytest.mark.parametrize("kind", ["ambiguous", "unsegmented"])
def test_ambiguous_inference_returns_existing_clarification_contract(kind):
    source, _ = inference_case()
    expected = EvaluationClarification
    if kind == "unsegmented":
        source["inputs"] = {"message": "Classify this variable instruction."}
        source["bindings"][0]["source"] = "input#/message"
        expected = BoundaryClarification
    with pytest.raises(expected, match="needs_input") as caught:
        asyncio.run(infer_evaluator(source, Transport({"clarification": True}), model="judge"))
    assert caught.value.preview_issues[0]["code"] == (
        "instruction_boundary" if kind == "unsegmented" else "evaluation_ambiguity"
    )

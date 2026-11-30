"""Supported inference sources without customer data or platform model defaults."""

from seldon_compiler.contracts import FunctionSpec


def inference_case(kind="pending"):
    spec = FunctionSpec(
        calls=[
            {
                "id": "classify",
                "model": "reference",
                "messages": [
                    {"role": "system", "content": "Return category yes or no."},
                    {"role": "user", "content": "{{text}}"},
                ],
            }
        ],
        inputs={"text": "CUSTOMER_SAMPLE_SECRET"},
        bindings=[
            {"call": "classify", "message": 1, "placeholder": "{{text}}", "source": "input#/text"}
        ],
        output_schema={
            "type": "object",
            "properties": {"category": {"type": "string", "enum": ["yes", "no"]}},
            "required": ["category"],
        },
    )
    source = spec.model_dump()
    response = {
        "evaluation": {
            "instructions": "Check classification",
            "criteria": ["Follows authored rules"],
            "checks": [{"kind": "schema"}],
        }
    }
    if kind == "rubric":
        source.update(evaluator="rubric", rubric=None)
        response = {
            "evaluator": "rubric",
            "rubric": {"criteria": ["Follows authored rules"], "checks": []},
        }
    else:
        source["evaluation_pending"] = True
    if kind == "edited":
        source["evaluation"] = {
            "instructions": "Check the authored classification boundary",
            "metric": "binary_f1",
            "positive_label": "yes",
            "prediction_path": "/category",
            "examples": [{"input": {"text": "held-out"}, "expected": "yes"}],
        }
    return source, response

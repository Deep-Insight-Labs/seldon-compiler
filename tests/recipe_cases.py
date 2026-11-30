"""Public structural cases used to freeze pre-extraction candidate identities."""

from seldon_compiler.contracts import FunctionSpec


def recipe_case(kind):
    fields = {"decision": {"type": "boolean"}, "summary": {"type": "string"}}
    primitives = [{"kind": "choice", "model": "custom-choice"}]
    text = "Ada works at Example Company."
    if kind == "spans":
        fields = {
            "mentions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                        "label": {"type": "string", "enum": ["person", "company"]},
                        "start": {"type": "integer"},
                        "end": {"type": "integer"},
                    },
                    "required": ["text", "label", "start", "end"],
                    "additionalProperties": False,
                },
            }
        }
        primitives = [{"kind": "extract", "model": "custom-extract", "modes": ["spans", "records"]}]
    elif kind == "chunking":
        fields = {"decision": {"type": "boolean"}}
        text = "Evidence from a customer document. " * 2000
    elif kind != "decomposition":
        raise ValueError(kind)
    spec = FunctionSpec.model_validate(
        {
            "calls": [
                {
                    "id": "task",
                    "model": "reference",
                    "messages": [
                        {
                            "role": "system",
                            "content": "Return the requested facts from the source.",
                        },
                        {"role": "user", "content": "{{text}}"},
                    ],
                }
            ],
            "inputs": {"text": text},
            "input_schema": {"type": "object", "properties": {"text": {"type": "string"}}},
            "bindings": [
                {"call": "task", "message": 1, "placeholder": "{{text}}", "source": "input#/text"}
            ],
            "output_schema": {
                "type": "object",
                "properties": fields,
                "required": list(fields),
                "additionalProperties": False,
            },
            "evaluator": "records",
        }
    )
    return {
        "spec": spec,
        "models": ["custom-llm"],
        "primitives": primitives,
        "span_contract": "span-recipes-v2",
        "chunking": kind == "chunking",
        "contexts": {primitive["model"]: 4096 for primitive in primitives},
    }

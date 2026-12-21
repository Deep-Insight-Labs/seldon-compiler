"""Planner registry; execution validators are owned by seldon-runtime."""

from seldon_runtime.components import (  # noqa: F401 (compatibility exports)
    CATALOG,
    CONFIG_FIELDS,
    DECISIONS,
    LINKS,
    MENTIONS,
    NULL_POLICIES,
    PAIRS,
    RETRIEVAL,
    SEMANTIC_IO,
    STRING,
    collection,
    reject_incompatible_schema,
    semantic_contract,
    validate_label_descriptions,
    validate_native,
)
from seldon_runtime.semantic import OPERATORS

from .contracts import digest

REGISTRY_VERSION = "semantic-components-v3"


STUDY_PRIMITIVE_REGISTRY_VERSION = "semantic-components-v4"


def study_primitive_contract(primitive, targets):
    """Describe configured adapter modes once for native and informed planners."""
    from decimal import Decimal

    from seldon_runtime.native_schema import NATIVE_CONTRACT_ERRORS

    source = {"type": "array", "prefixItems": [STRING], "minItems": 1, "maxItems": 1}
    record_field = {
        "type": "object",
        "properties": {"type": {"enum": ["string", ["string", "null"], ["null", "string"]]}},
        "required": ["type"],
    }

    def schema_object(kind, properties):
        return {
            "type": "object",
            "properties": {"type": {"const": kind}, **properties},
            "required": ["type", *properties],
        }

    record = schema_object(
        "object",
        {
            "properties": {
                "type": "object",
                "minProperties": 1,
                "additionalProperties": record_field,
            }
        },
    )
    records = schema_object(
        "object",
        {
            "properties": {
                "type": "object",
                "minProperties": 1,
                "additionalProperties": schema_object("array", {"items": record}),
            }
        },
    )
    configs = {
        "spans": {
            "mode": {"const": "spans"},
            "labels": {
                "type": "object",
                "minProperties": 1,
                "maxProperties": 32,
                "propertyNames": {"minLength": 1},
                "additionalProperties": {"type": "string", "maxLength": 1024},
            },
        },
        "records": {
            "mode": {"const": "records"},
            "schema": {
                **records,
                "description": "Bounded JSON Schema: an object of arrays of records whose "
                "fields are strings or nullable strings. Field descriptions belong in this "
                "schema's record properties. Remote references and regex are unsupported.",
            },
            "null_policy": {"enum": sorted(NULL_POLICIES)},
        },
        "pairs": {"mode": {"const": "pairs"}},
    }
    descriptions = {
        "spans": "Extract labeled quotations from one source string, with exact half-open "
        "Unicode codepoint offsets. No free-form step prompt or messages are accepted.",
        "records": "Extract related records from one source string under config.schema; "
        "at most 32 records per collection. No free-form step prompt or messages are accepted.",
        "pairs": "Decide whether each retrieved mention/candidate pair identifies the same "
        "entity, using the original instructions and step.prompt. This is pair matching, "
        "not an arbitrary label-classification config. Inputs include the retrieval result.",
    }
    outputs = {
        "spans": SEMANTIC_IO["align_spans"][1],
        "records": {"type": "object", "description": "Validated against config.schema."},
        "pairs": DECISIONS,
    }
    failures = sorted(
        NATIVE_CONTRACT_ERRORS
        | {
            "invalid_provider_output",
            "invalid_primitive_configuration",
            "provider_unavailable",
            "provider_access",
            "provider_quota",
            "rate_limited",
            "upstream_unavailable",
            "provider_invalid_request",
            "upstream_context_refused",
            "span_limit",
            "record_limit",
        }
    )
    modes = {}
    for mode in primitive.get("modes", []):
        if mode not in configs or (mode == "pairs") != (primitive["kind"] == "choice"):
            raise ValueError("primitive_description_mode_unsupported")
        properties = configs[mode]
        modes[mode] = {
            "description": descriptions[mode],
            "config_schema": {
                "type": "object",
                "properties": properties,
                "required": [key for key in properties if key != "null_policy"],
                "additionalProperties": False,
            },
            "input_schema": source
            if mode != "pairs"
            else {
                "type": "array",
                "prefixItems": [RETRIEVAL],
                "minItems": 1,
            },
            "output_schema": outputs[mode],
            "max_paid_calls": 3 if mode == "pairs" else 1,
            "failure_classes": failures,
            "max_input_bytes": 262144,
        }
    target = next((t for t in targets if t.model_id == primitive["model"]), None)

    def price(field):
        value = getattr(target, field, None)
        return str(Decimal(str(value)).normalize()) if value is not None else None

    return {
        "description": "Non-generative specialist model; only configured modes are available.",
        "editable": ["prompt"] if primitive["kind"] == "choice" else ["labels", "schema"],
        "mode_contracts": modes,
        "cost": {
            "input_usd_per_million_tokens": price("input_price"),
            "output_usd_per_million_tokens": price("output_price"),
            "request_cost": "Sum observed input/output tokens times these tariffs / 1,000,000 "
            "over all calls; pairs are batched at 64 (at most 160 pairs, 3 calls). "
            "Fallback and retries add their own charges; null prices are unavailable.",
        },
        "failure_behavior": "Invalid output is not a successful specialist answer; "
        "the program's enabled original-model fallback may execute and incurs its own cost.",
    }


def registry(models, primitives, *, extended=True, version=None, prices=None, targets=()):
    """Component registry for planner payloads.

    ``version="semantic-components-v5"`` (frozen by feedback-admission-v1) adds the
    primitive semantic contracts; ``prices`` maps a primitive model to its pinned
    per-million-token prices and context. Study v4 keeps its frozen targets-based
    descriptions. V7 additionally exposes reference-workflow span-review operators.
    Otherwise the v2-v6 bytes are unchanged.
    """
    from seldon_runtime.semantic import (
        CHUNK_OPERATORS,
        NATIVE_KERNEL_OPERATORS,
        NEW_OPERATORS,
        SPAN_REVIEW_OPERATORS,
    )

    result = []
    for op, (arity, keys) in OPERATORS.items():
        # Recipe-only (native-kernels-v1); frozen planner payloads stay unchanged.
        if op in NATIVE_KERNEL_OPERATORS:
            continue
        if op in SPAN_REVIEW_OPERATORS and version != "semantic-components-v7":
            continue
        if not extended and op in NEW_OPERATORS | CHUNK_OPERATORS:
            continue
        contract = semantic_contract(op)
        shown = keys if extended else keys - {"unit"}
        if not extended and op == "chunk_text":
            contract["config_schema"]["properties"].pop("unit", None)
        result.append(
            {
                "operator": op,
                "version": 1,
                "arity": arity,
                "configuration": sorted(shown),
                "learned": False,
                "max_paid_calls": 0,
                "editable": [],
                **contract,
            }
        )
    # Existing data-only kernels remain part of the advertised search language.
    for op, arity, output in (
        ("copy", 1, {}),
        ("parse_json", 1, {}),
        ("object", None, {"type": "object"}),
        ("map", 1, {"type": "array"}),
        ("filter", 1, {"type": "array"}),
        ("lookup", 1, {}),
        ("compare", 2, {"type": "boolean"}),
        ("decimal_sum", 1, STRING),
        ("decimal_add", 2, STRING),
        ("decimal_multiply", 2, STRING),
    ):
        result.append(
            {
                "operator": op,
                "version": 1,
                "arity": arity,
                "input_schema": {"type": "array", "maxItems": arity or 16},
                "output_schema": output,
                "learned": False,
                "max_paid_calls": 0,
                "editable": [],
                "max_input_bytes": 262144,
                "max_output_bytes": 262144,
            }
        )
    result.extend(
        {
            "operator": "llm",
            "version": 1,
            "model": model,
            "learned": True,
            "max_paid_calls": 1,
            "editable": ["prompt"],
        }
        for model in models
    )
    described = extended and version in {
        PRIMITIVE_REGISTRY_VERSION,
        "semantic-components-v6",
        "semantic-components-v7",
    }
    study_described = version == STUDY_PRIMITIVE_REGISTRY_VERSION
    for primitive in primitives:
        entry = {
            "operator": primitive["kind"],
            "version": 1,
            "model": primitive["model"],
            "qualified_pin": primitive["qualified_pin"],
            "modes": primitive.get("modes", ["legacy"]),
            "learned": True,
            "max_paid_calls": 3 if "pairs" in primitive.get("modes", []) else 1,
            "editable": ["prompt"]
            if primitive["kind"] == "choice"
            else ["label_descriptions", "record_field_descriptions"],
        }
        if described:
            entry.update(primitive_contract(primitive, (prices or {}).get(primitive["model"])))
            if (
                version in {"semantic-components-v6", "semantic-components-v7"}
                and primitive["kind"] == "choice"
            ):
                from copy import deepcopy

                entry = deepcopy(entry)
                entry["editable"] = []
                entry["full_context_editable"] = ["prompt"]
                questions = entry["mode_contracts"]["questions"]
                questions["editable"] = []
                questions["full_context_editable"] = ["/prompt"]
                questions["constraints"].append(
                    "With view=bindings, prompt is ignored and must be omitted; "
                    "edit /prompt only with view=full (the default)."
                )
        elif study_described:
            entry.update(study_primitive_contract(primitive, targets))
        result.append(entry)
    if study_described:
        name = STUDY_PRIMITIVE_REGISTRY_VERSION
    elif described:
        name = version
    else:
        name = REGISTRY_VERSION if extended else "semantic-components-v2"
    return {"version": name, "components": result, "digest": digest(result)}


PRIMITIVE_REGISTRY_VERSION = "semantic-components-v5"


SPAN_LABELS = {
    "type": "object",
    "minProperties": 1,
    "maxProperties": 32,
    "propertyNames": {"minLength": 1},
    "additionalProperties": {"type": "string", "maxLength": 1024},
}


RECORD_FIELD = {
    "type": "object",
    "properties": {
        "type": {"enum": ["string", ["string", "null"], ["null", "string"]]},
        "description": {"type": "string"},
    },
    "required": ["type"],
}


RECORD_SCHEMA = {
    "type": "object",
    "properties": {
        "type": {"const": "object"},
        "properties": {
            "type": "object",
            "minProperties": 1,
            "additionalProperties": {
                "type": "object",
                "properties": {
                    "type": {"const": "array"},
                    "items": {
                        "type": "object",
                        "properties": {
                            "type": {"const": "object"},
                            "properties": {
                                "type": "object",
                                "minProperties": 1,
                                "additionalProperties": RECORD_FIELD,
                            },
                        },
                        "required": ["type", "properties"],
                    },
                },
                "required": ["type", "items"],
            },
        },
    },
    "required": ["type", "properties"],
}


SPAN_OUTPUT = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "id": STRING,
            "document_id": STRING,
            "start": {"type": "integer"},
            "end": {"type": "integer"},
            "text": STRING,
            "label": STRING,
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        },
        "required": ["id", "document_id", "start", "end", "text", "label"],
    },
}


ONE_TEXT = {"type": "array", "prefixItems": [STRING], "minItems": 1, "maxItems": 1}


PRIMITIVE_MODES = {
    ("extract", "spans"): {
        "description": (
            "Returns every span of the single text input that matches one of the "
            "configured labels, with exact codepoint offsets. Each label maps to a "
            "short description of what the label means."
        ),
        "config_schema": {
            "type": "object",
            "properties": {"mode": {"const": "spans"}, "labels": SPAN_LABELS},
            "required": ["mode", "labels"],
            "additionalProperties": False,
        },
        "input_schema": ONE_TEXT,
        "output_schema": SPAN_OUTPUT,
        "paid_calls": 1,
        "editable": ["/config/labels/*"],
        "constraints": [
            "exactly one input, a string",
            "no prompt, messages or instruction",
            "label names stay fixed after creation; their descriptions may change",
        ],
    },
    ("extract", "records"): {
        "description": (
            "Fills the configured record schema from the single text input: each "
            "top-level property is an array of objects whose fields are strings. "
            "Field descriptions guide what each field should contain."
        ),
        "config_schema": {
            "type": "object",
            "properties": {
                "mode": {"const": "records"},
                "schema": RECORD_SCHEMA,
                "null_policy": {"enum": sorted(NULL_POLICIES)},
            },
            "required": ["mode", "schema"],
            "additionalProperties": False,
        },
        "input_schema": ONE_TEXT,
        "output_schema": {
            "description": "An object matching config.schema; at most 32 items per array."
        },
        "paid_calls": 1,
        "editable": ["/config/schema/properties/*/items/properties/*/description"],
        "constraints": [
            "exactly one input, a string",
            "no prompt, messages or instruction",
            "null_policy empty_string:v1 maps missing values to empty strings",
        ],
    },
    ("choice", "pairs"): {
        "description": (
            "Decides, for each mention and candidate pair produced by a "
            "retrieve_candidates step, whether the mention refers to the candidate. "
            "It reads the step's messages (the original call plus its instruction) "
            "as context."
        ),
        "config_schema": {
            "type": "object",
            "properties": {"mode": {"const": "pairs"}},
            "required": ["mode"],
            "additionalProperties": False,
        },
        "input_schema": {
            "type": "array",
            "prefixItems": [RETRIEVAL],
            "minItems": 1,
            "maxItems": 32,
        },
        "output_schema": DECISIONS,
        "paid_calls": 3,
        "editable": ["/prompt"],
        "constraints": [
            "first input is a retrieve_candidates output",
            "at most 160 pairs, sent in batches of 64 (one paid call per batch)",
        ],
    },
    # Available whenever the primitive is configured (``validate_native`` does not
    # gate these on ``modes``); production recipes already build them.
    ("choice", "questions"): {
        "description": (
            "Answers one constrained question per output field from the step's "
            "messages (the original call plus its instruction, or only the step "
            "inputs with view bindings): a choice among listed options, or a boolean."
        ),
        "config_schema": {
            "type": "object",
            "properties": {
                "questions": {
                    "type": "object",
                    "minProperties": 1,
                    "maxProperties": 128,
                    "additionalProperties": {
                        "oneOf": [
                            {
                                "type": "object",
                                "properties": {
                                    "type": {"const": "choice"},
                                    "options": {
                                        "type": "array",
                                        "minItems": 1,
                                        "maxItems": 128,
                                        "uniqueItems": True,
                                        "items": STRING,
                                    },
                                },
                                "required": ["type", "options"],
                                "additionalProperties": False,
                            },
                            {
                                "type": "object",
                                "properties": {"type": {"const": "boolean"}},
                                "required": ["type"],
                                "additionalProperties": False,
                            },
                        ]
                    },
                },
                "view": {"enum": ["full", "bindings"]},
            },
            "required": ["questions"],
            "additionalProperties": False,
        },
        "input_schema": {"type": "array", "maxItems": 32},
        "output_schema": {
            "description": "An object with one answer per question: an option string or a boolean."
        },
        "paid_calls": 1,
        "editable": ["/prompt"],
        "constraints": ["omit config.mode", "question names are output field names"],
    },
    ("extract", "classification"): {
        "description": (
            "Classifies the step's messages into one label per string enum field of "
            "config.schema. label_descriptions gives one description for every label "
            "of every field."
        ),
        "config_schema": {
            "type": "object",
            "properties": {
                "schema": {
                    "type": "object",
                    "description": "an object schema whose properties are string enums",
                },
                "label_descriptions": {
                    "type": "object",
                    "additionalProperties": {
                        "type": "object",
                        "additionalProperties": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 1024,
                        },
                    },
                },
                "view": {"enum": ["full", "bindings"]},
            },
            "required": ["schema"],
            "additionalProperties": False,
        },
        "input_schema": {"type": "array", "maxItems": 32},
        "output_schema": {"description": "An object with one label per field of config.schema."},
        "paid_calls": 1,
        "editable": ["/config/label_descriptions/*/*"],
        "constraints": [
            "omit config.mode",
            "label_descriptions covers exactly the enum labels of each field",
        ],
    },
}


ALWAYS_AVAILABLE_MODES = {"choice": ("questions",), "extract": ("classification",)}


PRIMITIVE_DESCRIPTIONS = {
    "extract": (
        "Specialist extraction model, not an LLM: it cannot follow instructions or "
        "reason across inputs. Use it to pull grounded text from one input; combine "
        "it with kernels or an llm step for anything else."
    ),
    "choice": (
        "Specialist decision model, not an LLM: it answers constrained questions "
        "and returns only the decided values."
    ),
}


PRIMITIVE_FAILURES = {
    "extract": [
        "invalid_primitive_configuration",
        "primitive_mode_unqualified",
        "unsupported_native_prompt",
        "unsupported_native_schema",
        "invalid_primitive_source",
        "input_limit",
        "invalid_provider_output",
        "invalid_grounded_span",
        "record_limit",
        "native_output_schema_mismatch",
    ],
    "choice": [
        "invalid_primitive_configuration",
        "primitive_mode_unqualified",
        "pair_limit",
        "invalid_provider_output",
        "native_output_schema_mismatch",
    ],
}


def primitive_prices(primitives, targets):
    """Pinned per-million-token prices and context per configured primitive model."""
    prices = {}
    for primitive in primitives:
        for target in targets:
            if primitive["model"] == target.model_id or primitive["model"] in target.aliases:
                prices[primitive["model"]] = {
                    "input_usd_per_million_tokens": str(target.input_price),
                    "output_usd_per_million_tokens": str(target.output_price),
                    "context_tokens": target.context_length,
                }
                break
    return prices


def primitive_contract(primitive, price=None):
    """Semantic fields for one configured primitive (v5 registry entries)."""
    kind = primitive["kind"]
    names = [*primitive.get("modes", []), *ALWAYS_AVAILABLE_MODES[kind]]
    modes = {
        mode: PRIMITIVE_MODES[(kind, mode)] for mode in names if (kind, mode) in PRIMITIVE_MODES
    }
    contract = {
        "description": PRIMITIVE_DESCRIPTIONS[kind],
        "mode_contracts": modes,
        "failure_classes": PRIMITIVE_FAILURES[kind],
        "fallback": "a failed row falls back to the original call when fallback is enabled",
    }
    if price is not None:
        contract["pricing"] = price
    return contract

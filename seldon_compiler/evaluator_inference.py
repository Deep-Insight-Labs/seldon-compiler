"""Shared evaluator inference with explicit model binding and unchanged authored scope."""

from collections.abc import Callable
from typing import Protocol

from .contracts import EvaluationFunction, Rubric, canonical


class InferenceTransport(Protocol):
    async def call(self, model: str, payload: dict, *, operation: str) -> dict:
        """Await the decoded model response; caller transport owns timeouts and retries."""
        ...


def input_shape(value):
    """Reveal available bindings without promoting sample facts into the evaluator."""
    if isinstance(value, dict):
        return {key: input_shape(child) for key, child in value.items()}
    if isinstance(value, list):
        return [input_shape(value[0])] if value else []
    return type(value).__name__


class BoundaryClarification(ValueError):
    def __init__(self, bindings):
        super().__init__("needs_input")
        self.preview_issues = [
            {
                "code": "instruction_boundary",
                "call": b["call"],
                "message_index": b["message"],
                "placeholder": b["placeholder"],
                "choices": [],
                "message": "Separate fixed task instructions from example data in this message. "
                "Bind only the variable data before inferring a rubric.",
            }
            for b in bindings
            if b["source"] == "input#/message"
        ]


class EvaluationClarification(ValueError):
    def __init__(self):
        super().__init__("needs_input")
        self.preview_issues = [
            {
                "code": "evaluation_ambiguity",
                "choices": [],
                "message": "Clarify how success should be assessed in the Evaluation editor.",
            }
        ]


def independent_inference_prompt():
    return (
        "SELDON_INFER_EVALUATION_FUNCTION: Define how to evaluate the original JSON-output task. "
        "Return JSON {evaluation:{instructions:string,criteria:[1 to 6 strings],checks:[]}}. "
        "Instructions are a concise plain-language description for the developer. Criteria must "
        "derive only from authored task instructions and schema, including completeness. "
        "Never make facts in example data global rules. If evaluation.instructions is supplied, "
        "it is the user's requested evaluation edit; preserve the original task and schema. "
        "Contradictions or material ambiguity return {clarification:true}; do not silently change "
        "task obligations. Supported bounded checks (angle brackets are placeholders, never "
        "literal values): {kind:schema}, "
        "{kind:collection,path:<output array path>,min_items:0,max_items:1000}, "
        "{kind:spans,path:<output array path>,source_path:<input text path>,text_field:<item "
        "string field>,start_field:<item integer field>,end_field:<item integer field>}, "
        "{kind:quotes,path:<output array path>,source_field:<item string field>,quote_field:"
        "<item string field>,sources:{<source name>:<input text path>},min_items:0,"
        "max_items:1000}, {kind:enum,path:<output scalar path>,allowed:[values]}. "
        "binding_paths lists every valid path: output_paths gives each output JSON pointer with "
        "its type and, for arrays, item_fields; input_text_paths gives the input text pointers. "
        "Copy paths and field names exactly from binding_paths. Omit a check when no listed "
        "path fits it; {kind:schema} alone is valid. "
        "Enum checks address scalar fields only. Do not emit an enum check for a field inside "
        "an array item when the output schema already declares the same enum; the schema check "
        "enforces that constraint. "
        "Use only existing schema field names and input bindings. Span offsets are half-open "
        "Unicode codepoints in original source text; do not normalize. Mechanical grounding does "
        "not establish completeness or semantic labels. Use semantic criteria for these. "
        "Comparisons exact/records/decimal require user-supplied expected outputs and cannot "
        "be generated as a substitute for a source-based semantic evaluator. No executable code. "
        "Do not generate examples, judge identity or new task requirements."
    )


_MAX_BINDING_PATHS = 64


def binding_paths(output_schema, inputs):
    """List addressable check paths so inference never has to guess a pointer.

    Derived only from the schema and input shapes; carries no example values.
    """

    def escape(key):
        return str(key).replace("~", "~0").replace("/", "~1")

    outputs = []

    def walk(schema, path):
        if len(outputs) >= _MAX_BINDING_PATHS or not isinstance(schema, dict):
            return
        kind = schema.get("type")
        if path:
            entry = {"path": path, "type": kind}
            if "enum" in schema:
                entry["enum"] = schema["enum"]
            if kind == "array":
                items = schema.get("items", {})
                entry["item_fields"] = {
                    name: field.get("type")
                    for name, field in sorted((items.get("properties") or {}).items())
                    if isinstance(field, dict)
                }
            outputs.append(entry)
        if kind == "object" or "properties" in schema:
            for name, child in sorted((schema.get("properties") or {}).items()):
                walk(child, f"{path}/{escape(name)}")

    walk(output_schema or {}, "")
    texts = []

    def strings(value, path):
        if len(texts) >= _MAX_BINDING_PATHS:
            return
        if isinstance(value, str):
            texts.append(path)
        elif isinstance(value, dict):
            for key, child in sorted(value.items()):
                strings(child, f"{path}/{escape(key)}")

    strings(inputs or {}, "")
    return {"output_paths": outputs, "input_text_paths": texts}


_ITEM_STEPS = frozenset({"*", "-", "items"})


def _projected_schema_at(schema, path):
    """Resolve a model-written field path through object collections for validation only.

    Common array-item notations (/a/*/b, /a/-/b, /a/items/b, /a[]/b, /a[].b) step into
    the item schema unless the item declares a property of that name. This is used
    only to recognise a duplicate of a declared enum; every other check keeps its
    original path and still fails closed in validation.
    """
    if not isinstance(path, str):
        return {}
    path = path.replace("[].", "/").replace("[]", "/")
    for part in path.split("/")[1:]:
        key = part.replace("~1", "/").replace("~0", "~")
        if schema.get("type") == "array" and (
            key == ""
            or (key in _ITEM_STEPS and key not in schema.get("items", {}).get("properties", {}))
        ):
            schema = schema.get("items", {})
            continue
        while schema.get("type") == "array" and not key.isdigit():
            schema = schema.get("items", {})
        schema = (
            schema.get("items", {})
            if schema.get("type") == "array" and key.isdigit()
            else schema.get("properties", {}).get(key, {})
        )
    return schema


def _without_schema_redundant_checks(definition, output_schema):
    """Drop only generated checks that exactly duplicate a declared schema constraint."""
    value = dict(definition or {})
    checks = []
    for check in value.get("checks", []):
        if check.get("kind") == "schema" and check.get("path"):
            # A schema check always validates the whole output; a generated path on it
            # carries no meaning and would otherwise make preview fail.
            check = {k: v for k, v in check.items() if k != "path"}
        if check.get("kind") == "enum":
            target = _projected_schema_at(output_schema, check.get("path", ""))
            declared = target.get("enum") if isinstance(target, dict) else None
            if declared is not None and {canonical(v) for v in declared} == {
                canonical(v) for v in check.get("allowed", [])
            }:
                # JSON Schema validation already enforces this for every array item.
                continue
        checks.append(check)
    value["checks"] = checks
    return value


def inference_required(source):
    return bool(
        source.get("evaluation_pending")
        or (source.get("evaluator") == "rubric" and not source.get("rubric"))
    )


async def infer_evaluator(
    source,
    transport: InferenceTransport,
    *,
    model: str,
    task_metrics=False,
    resolve_model: Callable[[str], str] | None = None,
    input_admission_policy=None,
):
    """Only new auto drafts or explicitly requested, as-yet-unbuilt rubrics enter here."""
    from .input_admission import validate_policy

    private_examples = validate_policy(input_admission_policy) is not None
    if not inference_required(source):
        return source

    def bound_model():
        value = resolve_model(model) if resolve_model is not None else model
        if not isinstance(value, str) or not value.strip():
            raise ValueError("evaluation_model_required")
        return value

    inference_source = {**source, "inputs": input_shape(source.get("inputs", {}))}
    if private_examples and isinstance(inference_source.get("evaluation"), dict):
        # Inference needs the authored task, not labeled training/holdout facts.
        # Keep the full original source locally for the returned configuration.
        inference_source["evaluation"] = {
            key: value for key, value in inference_source["evaluation"].items() if key != "examples"
        }
    if source.get("evaluation_pending"):
        inference_source["binding_paths"] = binding_paths(
            source.get("output_schema"), source.get("inputs", {})
        )
    # Whole-message substitution may include task instructions. Never erase them
    # by replacing the only authored message with its type. This context is not
    # authority to freeze sample-specific facts into a semantic rubric.
    unsegmented = source.get("wire_mode", "messages") == "messages" and any(
        b["source"] == "input#/message" for b in source.get("bindings", [])
    )
    if unsegmented:
        inference_source["unsegmented_user_message"] = source["inputs"].get("message", "")
        # Restore the original position too: later user instructions can qualify
        # earlier messages. A detached excerpt loses that ordering relationship.
        inference_source["calls"] = [
            {**call, "messages": [dict(message) for message in call["messages"]]}
            for call in source["calls"]
        ]
        for binding in source.get("bindings", []):
            if binding["source"] == "input#/message":
                call = next(c for c in inference_source["calls"] if c["id"] == binding["call"])
                call["messages"][binding["message"]]["content"] = source["inputs"]["message"]
        inference_source["boundary_notice"] = (
            "This message varies in full and may mix instructions and data. "
            "Do not turn its example-specific facts into rubric criteria."
        )
    if source.get("evaluation_pending"):
        # The compatibility default is not a developer-selected evaluator.
        inference_source.pop("evaluator", None)
        inference_source.pop("rubric", None)
    independent = bool(source.get("evaluation_pending"))
    edited = source.get("evaluation")
    if independent and edited:
        # The authored evaluator description is edit intent, not a candidate prompt.
        inference_source["evaluation"] = {"instructions": edited["instructions"]}
    result = await transport.call(
        bound_model(),
        {
            "messages": [
                {
                    "role": "system",
                    "content": (
                        independent_inference_prompt()
                        if independent
                        else (
                            "SELDON_INFER_EVALUATOR: Select an evaluator for the original "
                            "JSON-output task. "
                            "Prefer exact for decisions/IDs, records for unordered complete "
                            "record sets, decimal "
                            "for numeric workflows. Use rubric for semantic writing with "
                            "multiple valid phrasings. "
                            "Do not change the task or output schema. Return JSON {evaluator: "
                            "exact|records|decimal|rubric, "
                            "rubric: null OR {criteria:[1 to 6 requirements],checks:[]}}. "
                            "For rubric, derive every criterion from instructions. For memo "
                            "synthesis use exactly four criteria: factual "
                            "support, instruction compliance, disagreement preservation and "
                            "recommendation usefulness. Define general requirements, never "
                            "facts from a particular example. Inputs below describe types, "
                            "not task facts. "
                            "Checks must use only these data shapes: "
                            "{kind:collection,path:/outputArray,min_items:0,max_items:1000}, "
                            "or "
                            "{kind:quotes,path:/outputArray,min_items:2,max_"
                            "items:4,source_field:memo,quote_field:quote,"
                            "sources:{sourceName:/inputField}}. Quote sources must be input "
                            "text fields. "
                            "Enforce explicitly requested quote counts and verbatim source "
                            "requirements. No code. "
                            "If the requested rubric cannot be inferred faithfully return "
                            "{unsupported:true}. "
                            "Preserve an explicitly requested evaluator."
                        )
                    ),
                },
                {
                    "role": "user",
                    "content": canonical(inference_source),
                },
            ],
            "response_format": {"type": "json_object"},
            "max_tokens": 2048,
        },
        operation="preview:evaluation:v1" if independent else "preview:evaluator:v1",
    )
    if independent:
        if result.get("unsupported") or result.get("clarification"):
            if unsegmented:
                raise BoundaryClarification(source.get("bindings", []))
            raise EvaluationClarification()
        definition = result.get("evaluation")
        if definition is None and result.get("evaluator") in {
            "exact",
            "records",
            "decimal",
            "rubric",
        }:
            # Compatibility with existing replayed inference receipts: retain the actual
            # inferred criteria, never introduce task-specific rules from example data.
            old_rubric = result.get("rubric") or {}
            definition = {
                "instructions": "; ".join(old_rubric.get("criteria", []))
                or "Check compliance with the original instructions and completeness "
                "of required information.",
                "criteria": old_rubric.get(
                    "criteria",
                    [
                        "Satisfies the original instructions, including completeness of "
                        "required information."
                    ],
                ),
                "checks": old_rubric.get("checks", []),
            }
        fixed_instructions = any(
            message["role"] in {"system", "developer"} and message["content"].strip()
            for call in source["calls"]
            for message in call["messages"]
        )
        if unsegmented and (
            result.get("evaluator") == "rubric"
            or (not fixed_instructions and result.get("evaluation"))
        ):
            raise BoundaryClarification(source.get("bindings", []))
        # A model cannot grant authority to relax context from task instructions.
        if isinstance(definition, dict):
            definition = {k: v for k, v in definition.items() if k != "span_context_policy"}
        definition = EvaluationFunction.model_validate(
            {
                **_without_schema_redundant_checks(definition, source["output_schema"]),
                "examples": (edited or {}).get("examples", []),
                **(
                    {
                        k: v
                        for k, v in (edited or {}).items()
                        if k
                        in {
                            "metric",
                            "positive_label",
                            "prediction_path",
                            "prediction_map",
                            "span_context_policy",
                        }
                    }
                    if task_metrics
                    else {}
                ),
            }
        )
        criteria = definition.criteria or [
            "Satisfies the original instructions, including completeness of required information."
        ]
        return {
            **source,
            "evaluation_pending": False,
            "evaluator": "rubric",
            "evaluation": definition.model_dump(),
            "rubric": Rubric(judge_model=bound_model(), criteria=criteria).model_dump(),
        }
    kind = result.get("evaluator")
    if kind == "rubric" and unsegmented:
        raise BoundaryClarification(source.get("bindings", []))
    if kind not in {"exact", "records", "decimal", "rubric"} or result.get("unsupported"):
        raise ValueError("unsupported_evaluator")
    if not source.get("evaluation_pending") and kind != source["evaluator"]:
        raise ValueError("unsupported_evaluator")
    value = {**source, "evaluation_pending": False, "evaluator": kind}
    if kind == "rubric":
        value["rubric"] = Rubric.model_validate(
            {
                **(result.get("rubric") or {}),
                "judge_model": bound_model(),
            }
        ).model_dump()
    else:
        value.pop("rubric", None)
    return value

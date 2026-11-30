"""Strict structured-output compatibility of llm stage schemas (structural-proposal-v3).

``executor.step_payload`` sends every stage ``output_schema`` with ``strict: true``.
The pinned compiler models are OpenAI models on Azure OpenAI, whose strict mode
requires, at every object node, ``type: "object"``, ``additionalProperties: false``
and every property in ``required``, with an object root. Composition keywords
(``allOf``, ``not``, ``dependentRequired``, ``dependentSchemas``, ``if``/``then``/
``else``) are documented as unsupported for every model. A schema can hold at most
1,000 enum values, and one string enum with more than 250 values at most 15,000
characters. Sources and the evidence behind the keyword choice are recorded in
``Implementation_Plans/QA/seldon_functions_span_program_production_gaps_work_log.md``.

Keywords the documentation lists as "not supported" but which the provider accepts
in practice (``minLength``, ``maxItems``: used by the shipped span recipe on every
research call) are not rejected here. The check is a pre-spend guard against the
failures that are certain, not a full re-implementation of provider validation.
"""

UNSUPPORTED_KEYWORDS = frozenset(
    {"allOf", "not", "dependentRequired", "dependentSchemas", "if", "then", "else"}
)
MAX_ENUM_VALUES = 1000
LARGE_ENUM = 250
LARGE_ENUM_CHARACTERS = 15000


def _types(node):
    value = node.get("type")
    return set(value) if isinstance(value, list) else {value} if value is not None else set()


def _children(node):
    for key in ("properties", "$defs", "definitions"):
        values = node.get(key)
        if isinstance(values, dict):
            yield from (v for v in values.values() if isinstance(v, dict))
    for key in ("items", "additionalProperties"):
        value = node.get(key)
        if isinstance(value, dict):
            yield value
    for key in ("prefixItems", "anyOf"):
        values = node.get(key)
        if isinstance(values, list):
            yield from (v for v in values if isinstance(v, dict))


def strict_compatible(schema):
    """Sorted, unique violation codes; an empty list means strict-compatible."""
    if not isinstance(schema, dict):
        return ["root_type_missing"]
    found, enum_values = set(), 0
    if "type" not in schema:
        found.add("root_type_missing")
    elif _types(schema) != {"object"}:
        found.add("root_not_object")
    stack = [(schema, True)]
    while stack:
        node, root = stack.pop()
        for keyword in UNSUPPORTED_KEYWORDS & set(node):
            found.add("unsupported_keyword:" + keyword)
        enum = node.get("enum")
        if isinstance(enum, list):
            enum_values += len(enum)
            strings = [v for v in enum if isinstance(v, str)]
            if len(strings) > LARGE_ENUM and sum(map(len, strings)) > LARGE_ENUM_CHARACTERS:
                found.add("enum_limit")
        if "object" in _types(node) or "properties" in node:
            if "type" not in node and not root:
                found.add("object_type_missing")
            if node.get("additionalProperties") is not False:
                found.add("additional_properties_not_false")
            properties = node.get("properties") or {}
            required = node.get("required") or []
            if not isinstance(required, list) or set(required) != set(properties):
                found.add("required_mismatch")
        stack.extend((child, False) for child in _children(node))
    if enum_values > MAX_ENUM_VALUES:
        found.add("enum_limit")
    return sorted(found)


def add_object_types(schema):
    """The one deterministic fix: ``type: "object"`` where ``properties`` has no type.

    Returns a new schema; the input is never mutated and nothing else changes.
    """
    if not isinstance(schema, dict):
        return schema
    result = {}
    for key, value in schema.items():
        if key in {"properties", "$defs", "definitions"} and isinstance(value, dict):
            result[key] = {k: add_object_types(v) for k, v in value.items()}
        elif key in {"items", "additionalProperties"} and isinstance(value, dict):
            result[key] = add_object_types(value)
        elif key in {"prefixItems", "anyOf"} and isinstance(value, list):
            result[key] = [add_object_types(v) for v in value]
        else:
            result[key] = value
    if "properties" in result and "type" not in result:
        result = {"type": "object", **result}
    return result


def fix_stage_schemas(raw):
    """Apply ``add_object_types`` to every llm step's ``output_schema`` of a raw plan."""
    if not isinstance(raw, dict) or not isinstance(raw.get("steps"), list):
        return raw
    steps = []
    for step in raw["steps"]:
        if (
            isinstance(step, dict)
            and step.get("op") == "llm"
            and isinstance(step.get("output_schema"), dict)
        ):
            step = {**step, "output_schema": add_object_types(step["output_schema"])}
        steps.append(step)
    return {**raw, "steps": steps}


def require_strict_stages(plan):
    """Raise ``strict_schema_incompatible:<first code>`` for an llm stage schema."""
    for step in plan.steps:
        if step.op == "llm" and step.output_schema:
            codes = strict_compatible(step.output_schema)
            if codes:
                raise ValueError("strict_schema_incompatible:" + codes[0])
    require_kernel_outputs(plan)


# Fields every grounded span record carries (``semantic.normalize_spans``).
SPAN_RECORD_FIELDS = frozenset({"id", "document_id", "start", "end", "text", "label"})


def require_kernel_outputs(plan):
    """Reject a declared span-kernel output schema the kernel's records cannot satisfy.

    Found while implementing v3: both A17 proposals declared closed ``align_spans``
    records without ``document_id``. Once their stage schemas were strict-compatible,
    every row would have spent a model call, failed the kernel's output check and
    paid for the original-workflow fallback. Only this provable case is rejected.
    """
    for step in plan.steps:
        if step.op not in {"align_spans", "merge_spans"} or not step.output_schema:
            continue
        items = step.output_schema.get("items")
        if (
            isinstance(items, dict)
            and items.get("additionalProperties") is False
            and not SPAN_RECORD_FIELDS <= set(items.get("properties") or {})
        ):
            raise ValueError("kernel_output_schema_incompatible")

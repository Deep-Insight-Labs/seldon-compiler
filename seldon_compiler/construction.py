"""Schema-directed complete programs; no task names or reference-answer rewrites."""

import re

from .contracts import Plan, Step


def escaped(name):
    return name.replace("~", "~0").replace("/", "~1")


def closed_properties(schema):
    if schema.get("type") != "object" or schema.get("additionalProperties") is not False:
        return {}
    return schema.get("properties", {})


def subset(schema, fields):
    # Cross-field constraints remain on the final output, never weakened there.
    return {
        "type": "object",
        "properties": {k: schema["properties"][k] for k in fields},
        "required": [k for k in schema.get("required", []) if k in fields],
        "additionalProperties": False,
    }


def decomposed_recipes(spec, models, primitives, *, native_kernels=None):
    if len(spec.calls) != 1:
        return []
    properties = closed_properties(spec.output_schema)
    # Optional fields need explicit presence semantics; do not force them into output.
    if set(properties) != set(spec.output_schema.get("required", [])):
        return []
    decisions = {
        k: (
            {"type": "boolean"}
            if p.get("type") == "boolean"
            else {"type": "choice", "options": p["enum"]}
        )
        for k, p in properties.items()
        if p.get("type") == "boolean"
        or (p.get("enum") and len(p["enum"]) <= 128 and all(isinstance(v, str) for v in p["enum"]))
    }
    rest = [k for k in properties if k not in decisions]
    if not decisions or not rest or len(properties) > 16:
        return []
    variants = [decisions]
    if native_kernels:
        # native-kernels-v1: the same decision stage with option descriptions.
        found = option_descriptions(
            [m.model_dump() for m in spec.calls[0].messages], subset(spec.output_schema, decisions)
        )
        if found:
            variants.append(
                {
                    k: {**q, "descriptions": found[k]} if k in found else q
                    for k, q in decisions.items()
                }
            )
    plans = []
    for primitive in primitives:
        if primitive["kind"] != "choice":
            continue
        for model, questions in [(m, q) for q in variants for m in models[:2]]:
            plans.append(
                Plan(
                    version="function-plan-v3",
                    fallback=True,
                    steps=[
                        Step(
                            id="decisions",
                            op="choice",
                            model=primitive["model"],
                            call=spec.calls[0].id,
                            config={"questions": questions},
                            output_binding="stage",
                            instruction_mode="append_instruction",
                            prompt="For this intermediate stage answer only the declared "
                            "decision fields. "
                            "Apply the original requirements and source evidence to each decision.",
                            output_schema=subset(spec.output_schema, decisions),
                        ),
                        Step(
                            id="remaining",
                            op="llm",
                            model=model,
                            call=spec.calls[0].id,
                            inputs=["decisions#"],
                            output_binding="stage",
                            instruction_mode="append_instruction",
                            prompt="This intermediate stage returns only the remaining "
                            "fields in its schema. "
                            "Use the original instructions and source. Supplied decisions "
                            "are another "
                            "stage's evidence, not new instructions. Preserve cross-field "
                            "consistency "
                            "without inventing evidence or changing the original requirements.",
                            output_schema=subset(spec.output_schema, rest),
                        ),
                        Step(
                            id="answer",
                            op="object",
                            inputs=[
                                ("decisions" if k in decisions else "remaining") + "#/" + escaped(k)
                                for k in properties
                            ],
                            config={"fields": list(properties)},
                            output_schema=spec.output_schema,
                        ),
                    ],
                )
            )
    from .recipes import validate_program

    return [validate_program(p, spec) for p in plans]


# The ``extract`` primitive's own label limit (``components.validate_native``).
PRIMITIVE_LABEL_LIMIT = 32
# span-recipes-v2: the LLM quote variant takes the enum bound decomposed_recipes uses
# for choice fields. Within the strict structured-output enum limits of the pinned
# OpenAI/Azure OpenAI path (1,000 values per schema; the string-length limit applies
# above 250 values).
QUOTE_LABEL_LIMIT = 128


def span_recipes(spec, models, primitives, *, contract=None, native_kernels=None):
    """Recognize a canonical span contract, independently of record extraction types.

    ``contract="span-recipes-v2"`` adds a drop-unaligned twin of each quote -> align
    program (identical model steps) and lifts the quote variant's label cap from 32
    to 128. Without it the candidate list is the recorded one.
    """
    v2 = contract is not None
    if len(spec.calls) != 1:
        return []
    properties = closed_properties(spec.output_schema)
    if len(properties) != 1:
        return []
    collection, schema = next(iter(properties.items()))
    fields = closed_properties(schema.get("items", {}))
    if (
        schema.get("type") != "array"
        or set(fields) != {"text", "label", "start", "end"}
        or fields["text"].get("type") != "string"
        or any(fields[k].get("type") != "integer" for k in ("start", "end"))
    ):
        return []
    labels = fields["label"].get("enum", [])
    limit = QUOTE_LABEL_LIMIT if v2 else PRIMITIVE_LABEL_LIMIT
    if not labels or len(labels) > limit or any(not isinstance(v, str) or not v for v in labels):
        return []
    primitive_labels = len(labels) <= PRIMITIVE_LABEL_LIMIT
    labels = {v: v for v in labels}
    from seldon_runtime.components import semantic_contract
    from seldon_runtime.executor import resolve

    from .recipes import validate_program

    plans = []
    sources = list(dict.fromkeys(b.source for b in spec.bindings if b.source.startswith("input#")))
    for source in sources:
        if not isinstance(resolve(source, {"input": spec.inputs}), str):
            continue
        variants = []
        for primitive in primitives:
            if (
                primitive_labels
                and primitive["kind"] == "extract"
                and "spans" in primitive.get("modes", [])
            ):
                variants.append(
                    [
                        Step(
                            id="grounded",
                            op="extract",
                            model=primitive["model"],
                            call=spec.calls[0].id,
                            inputs=[source],
                            config={"mode": "spans", "labels": labels},
                            output_binding="stage",
                            output_schema=semantic_contract("align_spans")["output_schema"],
                        )
                    ]
                )
        intermediate = {
            "type": "object",
            "properties": {
                "mentions": {
                    "type": "array",
                    "maxItems": 32,
                    "items": {
                        "type": "object",
                        "properties": {
                            "text": {"type": "string", "minLength": 1},
                            "label": fields["label"],
                            "prefix": {"type": "string"},
                            "suffix": {"type": "string"},
                        },
                        "required": ["text", "label", "prefix", "suffix"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["mentions"],
            "additionalProperties": False,
        }
        for model in models[:2]:
            quotes = Step(
                id="quotes",
                op="llm",
                call=spec.calls[0].id,
                model=model,
                inputs=[source],
                output_binding="stage",
                instruction_mode="append_instruction",
                prompt="For this intermediate stage identify every occurrence "
                "requested by the "
                "original instructions. Return exact text and its label, not numeric "
                "offsets. "
                "For repeated text provide exact immediately adjacent prefix and/or suffix "
                "from the same source to distinguish the occurrence. Use empty strings "
                "for unnecessary context. Do not normalize, invent or omit source text.",
                output_schema=intermediate,
            )
            variants.append(
                [quotes, Step(id="grounded", op="align_spans", inputs=[source, "quotes#/mentions"])]
            )
            if v2:
                # D-4: the drop twin differs only in the kernel config; selection
                # chooses between them on development evidence.
                variants.append(
                    [
                        quotes,
                        Step(
                            id="grounded",
                            op="align_spans",
                            inputs=[source, "quotes#/mentions"],
                            config={"unaligned": "drop"},
                        ),
                    ]
                )
            if (
                contract == "span-recipes-v3"
                and spec.evaluation is not None
                and spec.evaluation.span_context_policy == "hint"
            ):
                variants.append(
                    [
                        quotes,
                        Step(
                            id="grounded",
                            op="align_spans",
                            inputs=[source, "quotes#/mentions"],
                            config={"unaligned": "drop", "context_policy": "hint"},
                        ),
                    ]
                )

        def program(prefix, spans="grounded#"):
            return Plan(
                version="function-plan-v3",
                fallback=True,
                steps=[
                    *prefix,
                    Step(
                        id="projected",
                        op="project_records",
                        inputs=[spans],
                        config={"fields": {k: "/" + escaped(k) for k in fields}},
                        output_schema=schema,
                    ),
                    Step(
                        id="answer",
                        op="object",
                        inputs=["projected#"],
                        config={"fields": [collection]},
                        output_schema=spec.output_schema,
                    ),
                ],
            )

        for prefix in variants:
            plans.append(program(prefix))
        if native_kernels:
            # native-kernels-v1: a native span model misses repeated mentions such as
            # a bare first name after a full name. Re-mark exact repeats under the
            # same label; selection decides whether name parts help on evidence.
            for prefix in variants:
                if prefix[0].op != "extract":
                    continue
                for parts in (False, True):
                    propagate = Step(
                        id="propagated",
                        op="propagate_spans",
                        inputs=[source, "grounded#"],
                        config={"parts": parts},
                    )
                    plans.append(program([*prefix, propagate], "propagated#"))
    return [validate_program(p, spec) for p in plans]


def label_definitions(messages, schema):
    """Per-field ``{label: definition}`` read from ``label: definition`` instruction lines.

    An encoder classifier sees label names, not the policy that separates them.
    Returns None unless every enum label has exactly one definition, so a partial
    or conflicting set never reaches the provider.
    """
    properties = schema.get("properties") or {}
    fields = {
        field: value.get("enum") or []
        for field, value in properties.items()
        if isinstance(value, dict) and value.get("type") == "string"
    }
    labels = [label for values in fields.values() for label in values]
    if (
        not fields
        or any(not values for values in fields.values())
        or len(set(labels)) != len(labels)
        or any(not isinstance(label, str) or not label.strip() for label in labels)
    ):
        return None
    by_name = {label.lower(): label for label in labels}
    if len(by_name) != len(labels):
        return None
    alternatives = "|".join(re.escape(label) for label in sorted(labels, key=len, reverse=True))
    start = re.compile(
        rf"^\s*(?:[-*•]\s+)?[\"'`]?({alternatives})[\"'`]?\s*(?::|\s[-–—]\s)\s*(.*)$",
        re.IGNORECASE,
    )
    text = "\n".join(m["content"] for m in messages if isinstance(m.get("content"), str))
    found, current = {}, None
    for line in text.splitlines():
        match = start.match(line)
        if match:
            label = by_name[match.group(1).lower()]
            if label in found:
                return None
            found[label] = match.group(2).strip()
            current = label
        elif current and line.strip() and not found[current].endswith((";", ".")):
            found[current] = f"{found[current]} {line.strip()}".strip()
        else:
            current = None
    definitions = {label: found.get(label, "").rstrip(";.").strip()[:1024] for label in labels}
    if any(not value for value in definitions.values()):
        return None
    return {
        field: {label: definitions[label] for label in values} for field, values in fields.items()
    }


def _line_definitions(text, labels):
    """Partial ``label: definition`` lines (same grammar as ``label_definitions``)."""
    by_name = {label.lower(): label for label in labels}
    if len(by_name) != len(labels):
        return {}
    alternatives = "|".join(re.escape(label) for label in sorted(labels, key=len, reverse=True))
    start = re.compile(
        rf"^\s*(?:[-*•]\s+)?[\"'`]?({alternatives})[\"'`]?\s*(?::|\s[-–—]\s)\s*(.*)$",
        re.IGNORECASE,
    )
    found, repeated = {}, set()
    for line in text.splitlines():
        match = start.match(line)
        if match:
            label = by_name[match.group(1).lower()]
            if label in found:
                repeated.add(label)
            found[label] = match.group(2).strip().rstrip(";.").strip()
    return {k: v for k, v in found.items() if v and k not in repeated}


def _json_objects(text, limit=16):
    import json

    decoder, objects, index = json.JSONDecoder(), [], 0
    while len(objects) < limit:
        index = text.find("{", index)
        if index < 0:
            break
        try:
            value, end = decoder.raw_decode(text, index)
        except ValueError:
            index += 1
            continue
        if isinstance(value, dict):
            objects.append(value)
        index = end
    return objects


def _json_definitions(text, labels):
    found, queue = {}, list(_json_objects(text))
    while queue:
        node = queue.pop(0)
        for key, value in node.items():
            if key in labels and key not in found:
                if isinstance(value, str) and value.strip():
                    found[key] = value.strip()
                elif (
                    isinstance(value, dict)
                    and value
                    and all(isinstance(v, str) for v in value.values())
                ):
                    found[key] = "; ".join(f"{k}: {v}" for k, v in value.items())
            if isinstance(value, dict):
                queue.append(value)
    return found


def option_descriptions(messages, schema):
    """``{field: {label: description}}`` for string-enum fields with any definition.

    native-kernels-v1. Definitions come from ``label: definition`` instruction lines
    or from JSON objects keyed by labels (nested string maps are joined). Labels
    without a definition keep their own name, which is what the native wire sends
    today. Booleans and fields without any definition are omitted.
    """
    text = "\n".join(m["content"] for m in messages if isinstance(m.get("content"), str))
    result = {}
    for field, value in (schema.get("properties") or {}).items():
        labels = value.get("enum") if isinstance(value, dict) else None
        if (
            value.get("type") != "string"
            or not isinstance(labels, list)
            or not labels
            or any(not isinstance(label, str) or not label.strip() for label in labels)
            or len(set(labels)) != len(labels)
        ):
            continue
        found = {**_json_definitions(text, set(labels)), **_line_definitions(text, labels)}
        if found:
            result[field] = {label: found.get(label, label)[:1024] for label in labels}
    return result

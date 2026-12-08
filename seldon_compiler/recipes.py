"""Bounded typed constructors; proposal text cannot become executable source."""

from seldon_runtime.program_validation import validate_program
from seldon_runtime.semantic import OPERATORS, validate_config

from .contracts import FunctionSpec, Plan, Step


def _walk_strings(value, found):
    if isinstance(value, str):
        found.append(value)
    elif isinstance(value, dict):
        for item in value.values():
            _walk_strings(item, found)
    elif isinstance(value, list):
        for item in value:
            _walk_strings(item, found)


def longest_input_tokens(spec):
    from seldon_runtime.output_budget import assumed_token_count

    found = []
    _walk_strings(spec.inputs, found)
    if spec.evaluation:
        for example in spec.evaluation.examples:
            _walk_strings(example.input, found)
    return max((assumed_token_count(text) for text in found), default=0)


def _string_leaf(schema, depth=0):
    if depth > 16 or not isinstance(schema, dict):
        return False
    if schema.get("type") == "string":
        return True
    children = [*(schema.get("properties") or {}).values(), schema.get("items") or {}]
    return any(_string_leaf(child, depth + 1) for child in children)


def records_config(spec, *, null_policy=False):
    """Native records extraction config.

    AC-X05 (optimizer-correctness-v6 only): a provider ``null`` at a non-nullable
    string field becomes "" through the declared ``empty_string:v1`` policy
    instead of failing the schema. Nullable fields (type lists with null) are
    never rewritten, and v5 plans keep their exact config and digest.
    """
    config = {"mode": "records", "schema": spec.output_schema}
    if null_policy and _string_leaf(spec.output_schema):
        config["null_policy"] = "empty_string:v1"
    return config


def chunk_sources(spec):
    """String input bindings a chunk step may split, in binding order."""
    from seldon_runtime.executor import resolve

    sources = []
    for binding in spec.bindings:
        if not binding.source.startswith("input#"):
            continue
        if isinstance(resolve(binding.source, {"input": spec.inputs}), str):
            sources.append(binding.source)
    return list(dict.fromkeys(sources))


def chunk_overlap(size):
    overlap = min(128, max(1, size // 8))
    return 0 if overlap >= size else overlap


def chunked_recipes(spec, models, primitives, contexts, *, null_policy=False, fit=None):
    """Split inputs that exceed a native model's budget. Evaluation decides.

    ``fit`` (a ``context_fit.ChunkFit``) is set only for runs that froze
    ``chunk_fit_contract: admission-v1``: chunk sizes are then derived per model
    by dry-running admission. Without it the legacy fixed-overhead formula and
    its exact plan digests are kept.
    """
    if fit is not None:
        from .context_fit import fitted_chunked_recipes

        return fitted_chunked_recipes(spec, models, primitives, fit, null_policy=null_policy)
    if len(spec.calls) != 1 or not contexts:
        return []
    sources = chunk_sources(spec)
    if not sources:
        return []
    native = [
        contexts[item["model"]]
        for item in primitives
        if item["model"] in contexts and isinstance(contexts[item["model"]], int)
    ]
    if not native:
        return []
    # Reserve the same 2,048 output tokens admission uses, plus template overhead.
    budget = min(value - 2048 - 256 for value in native)
    if budget < 256 or longest_input_tokens(spec) <= budget:
        return []
    return chunk_plans(spec, models, primitives, min(16384, budget), null_policy=null_policy)


def chunk_plans(spec, models, primitives, size, *, null_policy=False, overlap=None):
    """Chunked programs for ``primitives`` and ``models[0]`` at one chunk ``size``."""
    call = spec.calls[0]
    sources = chunk_sources(spec)
    if not sources:
        return []
    overlap = chunk_overlap(size) if overlap is None else overlap
    properties = spec.output_schema.get("properties", {})
    choices = properties and all(
        item.get("enum") or item.get("type") == "boolean" for item in properties.values()
    )
    plans = []
    chunk = Step(
        id="chunks",
        op="chunk_text",
        inputs=[sources[0]],
        config={
            "size": size,
            "overlap": overlap,
            "unit": "tokens",
            **(
                {"token_boundary": "utf8-v2"}
                if spec.output_token_policy == "context_measured_v3"
                else {}
            ),
        },
    )
    if choices:
        questions = {
            key: {"type": "boolean"}
            if item.get("type") == "boolean"
            else {"type": "choice", "options": item["enum"]}
            for key, item in properties.items()
        }
        rules = ["all_agree"]
        if all(item.get("type") == "boolean" for item in properties.values()):
            rules.append("any_true")
        if all(isinstance(item.get("enum"), list) and item["enum"] for item in properties.values()):
            rules.append("union")
        declared = [
            item["enum"]
            for item in properties.values()
            if item.get("x-order") == "declared" and isinstance(item.get("enum"), list)
        ]
        for primitive in primitives:
            if primitive["kind"] != "choice":
                continue
            for rule in rules:
                order = declared[0] if rule == "max_ordinal" else None
                if rule == "max_ordinal" and not order:
                    continue
                plans.append(
                    Plan(
                        version="function-plan-v4",
                        fallback=True,
                        steps=[
                            chunk,
                            Step(
                                id="labels",
                                op="choice",
                                model=primitive["model"],
                                call=call.id,
                                over="chunks#",
                                max_chunks=16,
                                inputs=[sources[0]],
                                output_binding="stage",
                                config={"questions": questions, "view": "bindings"},
                                output_schema=spec.output_schema,
                            ),
                            Step(
                                id="answer",
                                op="merge_labels",
                                inputs=["labels#"],
                                config={
                                    "rule": rule,
                                    **({"order": order} if order else {}),
                                },
                                output_schema=spec.output_schema,
                            ),
                        ],
                    )
                )
            if declared:
                plans.append(
                    Plan(
                        version="function-plan-v4",
                        fallback=True,
                        steps=[
                            chunk,
                            Step(
                                id="labels",
                                op="choice",
                                model=primitive["model"],
                                call=call.id,
                                over="chunks#",
                                max_chunks=16,
                                inputs=[sources[0]],
                                output_binding="stage",
                                config={"questions": questions, "view": "bindings"},
                                output_schema=spec.output_schema,
                            ),
                            Step(
                                id="answer",
                                op="merge_labels",
                                inputs=["labels#"],
                                config={"rule": "max_ordinal", "order": declared[0]},
                                output_schema=spec.output_schema,
                            ),
                        ],
                    )
                )
    for primitive in primitives:
        if primitive["kind"] != "extract" or "spans" not in primitive.get("modes", []):
            continue
        labels = {
            key: (item.get("description") or key)[:1024]
            for key, item in properties.items()
            if item.get("type") == "string"
        }
        if not labels:
            continue
        plans.append(
            Plan(
                version="function-plan-v4",
                fallback=True,
                steps=[
                    chunk,
                    Step(
                        id="mentions",
                        op="extract",
                        model=primitive["model"],
                        call=call.id,
                        over="chunks#",
                        max_chunks=16,
                        inputs=[sources[0]],
                        output_binding="stage",
                        config={"mode": "spans", "labels": labels},
                    ),
                    Step(id="answer", op="merge_spans", inputs=[sources[0], "mentions#"]),
                ],
            )
        )
    for primitive in primitives:
        if primitive["kind"] != "extract" or "records" not in primitive.get("modes", []):
            continue
        fields = {
            key: "array" if item.get("type") == "array" else "scalar"
            for key, item in properties.items()
        }
        if not fields:
            continue
        plans.append(
            Plan(
                version="function-plan-v4",
                fallback=True,
                steps=[
                    chunk,
                    Step(
                        id="rows",
                        op="extract",
                        model=primitive["model"],
                        call=call.id,
                        over="chunks#",
                        max_chunks=16,
                        inputs=[sources[0]],
                        output_binding="stage",
                        config=records_config(spec, null_policy=null_policy),
                    ),
                    Step(
                        id="answer",
                        op="merge_records",
                        inputs=["rows#"],
                        config={"fields": fields},
                        output_schema=spec.output_schema,
                    ),
                ],
            )
        )
    if models and sources:
        plans.append(
            Plan(
                version="function-plan-v4",
                fallback=True,
                steps=[
                    chunk,
                    Step(
                        id="evidence",
                        op="llm",
                        model=models[0],
                        call=call.id,
                        over="chunks#",
                        max_chunks=16,
                        inputs=[sources[0]],
                        output_binding="stage",
                        instruction_mode="append_instruction",
                        prompt=(
                            "Quote only facts in this section that the original "
                            "instructions need. Return JSON {quotes: [string]}."
                        ),
                        output_schema={
                            "type": "object",
                            "properties": {
                                "quotes": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "maxItems": 8,
                                }
                            },
                            "required": ["quotes"],
                            "additionalProperties": False,
                        },
                    ),
                    Step(
                        id="answer",
                        op="llm",
                        model=models[0],
                        call=call.id,
                        inputs=["evidence#"],
                        instruction_mode="append_instruction",
                        prompt="Answer the original output contract from the quoted evidence only.",
                        output_schema=spec.output_schema,
                    ),
                ],
            )
        )
    # The evidence reducer above is only legal for an LLM. Drop invalid drafts.
    kept = []
    for plan in plans:
        if any(step.op in {"llm", "choice", "extract"} and not step.model for step in plan.steps):
            continue
        try:
            kept.append(validate_program(plan, spec))
        except ValueError:
            continue
    return kept


def predefined(
    spec: FunctionSpec,
    models: list[str],
    primitives: list[dict],
    *,
    extended=True,
    chunking=False,
    contexts=None,
    null_policy=False,
    span_contract=None,
    fit=None,
    native_kernels=None,
):
    """``span_contract`` is the run's frozen span-recipe contract (``optimizer.span_recipes``).

    ``native_kernels="native-kernels-v1"`` adds propagation twins of native span
    programs and a described-option choice program; ``None`` keeps the recorded list.

    ``fit`` is the run's ``context_fit.ChunkFit`` when it froze chunk fit; native
    models that cannot fit even a minimal chunk request are left out entirely.
    """
    if fit is not None:
        primitives = fit.admissible_primitives(spec, primitives)
    plans = []
    if len(spec.calls) != 1:
        # Typed workflow cuts: preserve preceding calls and try pure reductions
        # of their declared outputs. Qualification still judges the whole task.
        final_properties = spec.output_schema.get("properties", {})
        for cut in range(1, len(spec.calls)):
            producer = spec.calls[cut - 1]
            properties = (
                (producer.response_format or {})
                .get("json_schema", {})
                .get("schema", {})
                .get("properties", {})
            )
            for model in [None, *models[:2]]:
                prefix = [
                    Step(id=c.id, op="llm", call=c.id, model=model or c.model)
                    for c in spec.calls[:cut]
                ]
                for name, schema in properties.items():
                    ref = producer.id + "#/" + name.replace("~", "~0").replace("/", "~1")
                    if schema.get("type") == "array" and len(final_properties) == 1:
                        field, output = next(iter(final_properties.items()))
                        if output.get("type") == "string" and schema.get("items", {}).get(
                            "type"
                        ) in {"string", "number", "integer"}:
                            plans.append(
                                Plan(
                                    version="function-plan-v2",
                                    steps=[
                                        *prefix,
                                        Step(
                                            id="reduction",
                                            op="decimal_sum",
                                            inputs=[ref],
                                        ),
                                        Step(
                                            id="answer",
                                            op="object",
                                            inputs=["reduction#"],
                                            config={"fields": [field]},
                                        ),
                                    ],
                                    fallback=True,
                                )
                            )
        return [validate_program(p, spec) for p in plans]
    call = spec.calls[0]
    sources = list(dict.fromkeys(b.source for b in spec.bindings if b.source.startswith("input#")))
    # Identity and validated JSON parsing are cheap mandatory alternatives.
    for binding in spec.bindings:
        if binding.source.startswith("input#"):
            plans.extend(
                [
                    Plan(
                        steps=[Step(id="answer", op="copy", inputs=[binding.source])],
                        fallback=True,
                    ),
                    Plan(
                        steps=[Step(id="answer", op="parse_json", inputs=[binding.source])],
                        fallback=True,
                    ),
                ]
            )
    properties = spec.output_schema.get("properties", {})
    choices = properties and all(
        p.get("enum") or p.get("type") == "boolean" for p in properties.values()
    )
    for primitive in primitives:
        if primitive["kind"] == "extract":
            modes = primitive.get("modes", [])
            from seldon_runtime.native_schema import structured_schema

            try:
                native_schema = structured_schema(spec.output_schema)
            except ValueError:
                native_schema = None
            sources = list(
                dict.fromkeys(b.source for b in spec.bindings if b.source.startswith("input#"))
            )
            for source in sources:
                from seldon_runtime.executor import resolve

                if not isinstance(resolve(source, {"input": spec.inputs}), str):
                    continue
                if native_schema and "records" in modes:
                    plans.append(
                        Plan(
                            version="function-plan-v3",
                            fallback=True,
                            steps=[
                                Step(
                                    id="answer",
                                    op="extract",
                                    model=primitive["model"],
                                    call=call.id,
                                    inputs=[source],
                                    config=records_config(spec, null_policy=null_policy),
                                    output_schema=spec.output_schema,
                                )
                            ],
                        )
                    )
                if native_schema and "spans" in modes:
                    labels = {
                        field["name"]: field["description"]
                        for fields in native_schema["structures"].values()
                        for field in fields
                    }
                    for model in models[:2]:
                        plans.append(
                            Plan(
                                version="function-plan-v3",
                                fallback=True,
                                steps=[
                                    Step(
                                        id="mentions",
                                        op="extract",
                                        model=primitive["model"],
                                        call=call.id,
                                        inputs=[source],
                                        output_binding="stage",
                                        config={"mode": "spans", "labels": labels},
                                        output_schema={
                                            "type": "array",
                                            "maxItems": 32,
                                            "items": {"type": "object"},
                                        },
                                    ),
                                    Step(
                                        id="answer",
                                        op="llm",
                                        model=model,
                                        call=call.id,
                                        inputs=["mentions#"],
                                        instruction_mode="append_instruction",
                                        prompt=(
                                            "Use the grounded mentions as evidence. Preserve "
                                            "each explicitly stated relationship in the "
                                            "original source. Never pair fields by list "
                                            "position. Return the complete original output schema."
                                        ),
                                        output_schema=spec.output_schema,
                                    ),
                                ],
                            )
                        )
                        # A separate legal topology asks for grounded relation IDs
                        # and assembles values in code. Independent entity arrays
                        # are never zipped into records. Complete-output evaluation
                        # remains authoritative for semantic association mistakes.
                        if len(native_schema["structures"]) == 1:
                            collection, fields = next(iter(native_schema["structures"].items()))
                            names = [field["name"] for field in fields]
                            if "id" not in names:
                                relation_schema = {
                                    "type": "object",
                                    "properties": {
                                        "relations": {
                                            "type": "array",
                                            "maxItems": 32,
                                            "items": {
                                                "type": "object",
                                                "properties": {
                                                    "id": {"type": "string"},
                                                    **{
                                                        name: {"type": ["string", "null"]}
                                                        for name in names
                                                    },
                                                },
                                                "required": ["id", *names],
                                                "additionalProperties": False,
                                            },
                                        }
                                    },
                                    "required": ["relations"],
                                    "additionalProperties": False,
                                }
                                plans.append(
                                    Plan(
                                        version="function-plan-v3",
                                        fallback=True,
                                        steps=[
                                            plans[-1].steps[0],
                                            Step(
                                                id="relations",
                                                op="llm",
                                                model=model,
                                                call=call.id,
                                                inputs=["mentions#"],
                                                output_binding="stage",
                                                instruction_mode="append_instruction",
                                                prompt=(
                                                    "Identify relationships required by "
                                                    "the original instructions. Return "
                                                    "intermediate relations, "
                                                    "each with a unique id and fields "
                                                    + ", ".join(names)
                                                    + ". Values must be supplied mention IDs, "
                                                    "or null for absent information. "
                                                    "Do not invent IDs, zip lists or "
                                                    "assume nearby mentions are related. "
                                                    "Preserve each relationship per person."
                                                ),
                                                output_schema=relation_schema,
                                            ),
                                            Step(
                                                id="records",
                                                op="assemble_records",
                                                inputs=[
                                                    "mentions#",
                                                    "relations#/relations",
                                                ],
                                                config={"fields": names},
                                            ),
                                            Step(
                                                id="answer",
                                                op="object",
                                                inputs=["records#"],
                                                config={"fields": [collection]},
                                                output_schema=spec.output_schema,
                                            ),
                                        ],
                                    )
                                )
        if primitive["kind"] == "choice" and choices:
            questions = {
                k: {"type": "boolean"}
                if p.get("type") == "boolean"
                else {"type": "choice", "options": p["enum"]}
                for k, p in properties.items()
            }
            plans.append(
                Plan(
                    steps=[
                        Step(
                            id="answer",
                            op="choice",
                            model=primitive["model"],
                            call=call.id,
                            config={"questions": questions},
                        )
                    ],
                    fallback=True,
                )
            )
            plans.extend(answer_type_plans(primitive, call, properties, questions))
            if native_kernels:
                from .construction import option_descriptions

                found = option_descriptions(
                    [m.model_dump() for m in call.messages], spec.output_schema
                )
                if found:
                    described = {
                        k: {**q, "descriptions": found[k]} if k in found else q
                        for k, q in questions.items()
                    }
                    plans.append(
                        Plan(
                            steps=[
                                Step(
                                    id="answer",
                                    op="choice",
                                    model=primitive["model"],
                                    call=call.id,
                                    config={"questions": described},
                                )
                            ],
                            fallback=True,
                        )
                    )
            if chunking and sources:
                plans.append(
                    Plan(
                        version="function-plan-v3",
                        steps=[
                            Step(
                                id="answer",
                                op="choice",
                                model=primitive["model"],
                                call=call.id,
                                inputs=sources[:1],
                                config={"questions": questions, "view": "bindings"},
                            )
                        ],
                        fallback=True,
                    )
                )
        # Flat enum fields only, and only with the instructions' label definitions:
        # bare label names collapse an encoder classifier onto one answer.
        if (
            primitive["kind"] == "extract"
            and spec.output_schema.get("type") == "object"
            and properties
            and all(p.get("type") == "string" for p in properties.values())
        ):
            from seldon_runtime.gliner_normalize import (
                CONSTRAINED_CLASSIFICATION_MODELS,
            )

            from .construction import label_definitions

            descriptions = label_definitions(
                [m.model_dump() for m in call.messages], spec.output_schema
            )
            # Descriptions need constrained classification; elsewhere the request
            # would be refused before dispatch, so the candidate is never built.
            if (
                descriptions
                and primitive.get("upstream_model", primitive["model"])
                in CONSTRAINED_CLASSIFICATION_MODELS
            ):
                plans.append(
                    Plan(
                        steps=[
                            Step(
                                id="answer",
                                op="extract",
                                model=primitive["model"],
                                call=call.id,
                                config={
                                    "schema": spec.output_schema,
                                    "label_descriptions": descriptions,
                                },
                            )
                        ],
                        fallback=True,
                    )
                )
    plans.extend(linking_recipes(spec, models, primitives, extended=extended))
    if extended:
        from .construction import decomposed_recipes, span_recipes

        plans.extend(
            span_recipes(
                spec, models, primitives, contract=span_contract, native_kernels=native_kernels
            )
        )
        plans.extend(decomposed_recipes(spec, models, primitives, native_kernels=native_kernels))
    if chunking:
        plans.extend(
            chunked_recipes(
                spec,
                models,
                primitives,
                contexts or {},
                null_policy=null_policy,
                fit=fit,
            )
        )
    return plans


# Frozen ``noul`` threshold for v1 plans (capability-registry 2.5). Threshold
# search is out of scope.
NOUL_THRESHOLD = 0.5


def answer_type_plans(primitive, call, properties, questions):
    """``noul`` and ``score`` alternatives to the plain choice plan (AC-C3).

    Only primitives annotated with card ``answers`` (capability runs) get them, so
    legacy runs and models whose card lists neither type are unchanged. A boolean
    field becomes a ``noul`` question with threshold 0.5; a string enum declared
    as ordered (``x-order: declared``) with at most the card's ``max_levels``
    values becomes a ``score`` question.
    """
    answers = set(primitive.get("answers", ()))
    plans = []
    if "noul" in answers and any(q["type"] == "boolean" for q in questions.values()):
        noul = {
            key: {"type": "noul", "threshold": NOUL_THRESHOLD} if q["type"] == "boolean" else q
            for key, q in questions.items()
        }
        plans.append(noul)
    cap = primitive.get("max_levels", 10)
    ordered = {
        key
        for key, item in properties.items()
        if item.get("x-order") == "declared"
        and isinstance(item.get("enum"), list)
        and 2 <= len(item["enum"]) <= cap
        and all(isinstance(level, str) and level for level in item["enum"])
        and len(set(item["enum"])) == len(item["enum"])
    }
    if "score" in answers and ordered:
        plans.append(
            {
                key: {
                    "type": "score",
                    "levels": list(properties[key]["enum"]),
                    "reduce": "nearest_level",
                }
                if key in ordered
                else q
                for key, q in questions.items()
            }
        )
    return [
        Plan(
            steps=[
                Step(
                    id="answer",
                    op="choice",
                    model=primitive["model"],
                    call=call.id,
                    config={"questions": config},
                )
            ],
            fallback=True,
        )
        for config in plans
    ]


def validate_proposal(
    value,
    spec,
    allowed_models,
    primitives=(),
    *,
    extended=True,
    strict_schemas=False,
    effective_native_edits=False,
):
    """``strict_schemas`` (structural-proposal-v3) rejects llm stage schemas the
    provider's strict structured-output mode would refuse. ``Plan`` validation itself
    is unchanged, so every stored plan still loads."""
    from seldon_runtime.semantic import NEW_OPERATORS

    plan = Plan.model_validate(value)
    if strict_schemas:
        from .strict_schema import require_strict_stages

        require_strict_stages(plan)
    calls = {c.id for c in spec.calls}
    native = {p["model"]: p for p in primitives}
    for step in plan.steps:
        if not extended and step.op in NEW_OPERATORS:
            raise ValueError("unsupported_component")
        if step.op == "generated_kernel":
            # Plan checks configuration; validate_program below authorizes the
            # revision and bound schemas through the installed research runtime.
            continue
        if step.op in {"choice", "extract", "llm"}:
            if step.call not in calls:
                raise ValueError("unsupported_component")
            if step.op == "llm" and step.model not in allowed_models:
                raise ValueError("unsupported_component")
            if step.op != "llm" and (
                step.model not in native or native[step.model]["kind"] != step.op
            ):
                raise ValueError("unsupported_component")
            if step.op != "llm":
                from seldon_runtime.components import validate_native

                validate_native(step, native[step.model])
                if effective_native_edits and step.config.get("view") == "bindings" and step.prompt:
                    raise ValueError("ignored_native_prompt")
            # Structural search can compose models and kernels; prompt changes belong
            # to the separately metered refinement arm.
            if step.instruction_mode == "replacement_messages":
                raise ValueError("unexpected_prompt_mutation")
        else:
            # The runtime validates arity/types; unknown configuration keys cannot
            # smuggle code or network operations into a proposal.
            allowed = {
                "copy": set(),
                "parse_json": set(),
                "object": {"fields"},
                "lookup": {"key"},
                "compare": {"operator"},
                "filter": {"path", "equals"},
                "map": {"path"},
                "decimal_sum": set(),
                "decimal_add": set(),
                "decimal_multiply": set(),
            }
            if step.op in OPERATORS:
                validate_config(step.op, step.inputs, step.config)
            elif step.op in {"branch", "merge", "return"}:
                if step.config:
                    raise ValueError("unsupported_kernel_configuration")
            elif set(step.config) - allowed[step.op]:
                raise ValueError("unsupported_kernel_configuration")
    return validate_program(
        plan.model_copy(
            update={
                "fallback": True,
                "version": plan.version
                if plan.version in {"function-plan-v3", "function-plan-v4", "function-plan-v5"}
                else "function-plan-v2",
            }
        ),
        spec,
    )


_LINK_STATUSES = {"matched", "no_match", "ambiguous"}
_MENTION_TEXT_KEYS = {
    "text",
    "mention",
    "mention_text",
    "surface",
    "surface_form",
    "phrase",
    "span",
}
_CATALOG_NAME_KEYS = {
    "name",
    "title",
    "label",
    "canonical_name",
    "entity_name",
    "display_name",
}


def _escaped(key):
    return "/" + key.replace("~", "~0").replace("/", "~1")


def _id_like(key):
    return key == "id" or key.endswith(("_id", "Id")) or key in {"key", "uid"}


def _unique_key(rows, accept):
    """The one key every row carries as a non-empty string and ``accept`` admits."""
    keys = [
        key
        for key in rows[0]
        if accept(key) and all(isinstance(r.get(key), str) and r[key] for r in rows)
    ]
    if len(keys) > 1 and "id" in keys and accept is _id_like:
        return "id"
    return keys[0] if len(keys) == 1 else None


def link_roles(rows):
    """AC-E11: structural mention/catalog roles of a record array, by field shape.

    Returns ``{"mentions": {...}, "catalog": {...}}`` projections onto the kernel
    field names (``id``/``text`` and ``id``/``name``); absent roles are omitted.
    Only arrays of at most 32 records can be projected (``project_records``).
    """
    if not rows or len(rows) > 32 or not all(isinstance(r, dict) for r in rows):
        return {}
    identity = _unique_key(rows, _id_like)
    if identity is None:
        return {}
    roles = {}
    text = _unique_key(rows, lambda k: k != identity and k in _MENTION_TEXT_KEYS)
    if text:
        roles["mentions"] = {"id": _escaped(identity), "text": _escaped(text)}
    name = _unique_key(
        rows,
        lambda k: k != identity and (k in _CATALOG_NAME_KEYS or k.endswith("_name")),
    )
    if name:
        catalog = {"id": _escaped(identity), "name": _escaped(name)}
        if all(
            isinstance(r.get("aliases"), list) and all(isinstance(a, str) for a in r["aliases"])
            for r in rows
        ):
            catalog["aliases"] = "/aliases"
        roles["catalog"] = catalog
    return roles


def link_output_roles(fields):
    """Map output item fields onto ``mention_id``/``candidate_id``/``status``.

    The status field is the one whose enum is a subset of the link statuses (or is
    named ``status``); of the other two, the one naming a mention is the mention.
    """
    if set(fields) == {"mention_id", "candidate_id", "status"}:
        return {
            "mention_id": "mention_id",
            "candidate_id": "candidate_id",
            "status": "status",
        }
    if len(fields) != 3:
        return None
    status = [
        key
        for key, item in fields.items()
        if isinstance(item.get("enum"), list) and set(item["enum"]) <= _LINK_STATUSES
    ] or [key for key in fields if key == "status" or key.endswith("_status")]
    if len(status) != 1:
        return None
    rest = [key for key in fields if key != status[0]]
    mention = [key for key in rest if "mention" in key.lower()]
    if len(mention) != 1:
        return None
    candidate = next(key for key in rest if key != mention[0])
    return {"mention_id": mention[0], "candidate_id": candidate, "status": status[0]}


def linking_recipes(spec, models, primitives, *, extended=False):
    """Schema-directed search hints; only complete-output evaluation can qualify them.

    With ``extended`` (AC-E11), record arrays whose fields are renamed are
    recognized by structure and lowered onto the linking kernels through
    ``project_records`` on the inputs and the output; the canonical shapes keep
    their exact plans.
    """
    if len(spec.calls) != 1:
        return []
    from seldon_runtime.executor import resolve

    call = spec.calls[0]
    arrays, sources, projections = {}, [], {}
    for binding in spec.bindings:
        if not binding.source.startswith("input#"):
            continue
        value = resolve(binding.source, {"input": spec.inputs})
        if isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
            if all("id" in v and "text" in v for v in value):
                arrays["mentions"] = binding.source
            if all("id" in v and "name" in v for v in value):
                arrays["catalog"] = binding.source
            if extended:
                for role, fields in link_roles(value).items():
                    if role not in arrays:
                        arrays[role] = binding.source
                        projections[role] = fields
        elif isinstance(value, str):
            sources.append(binding.source)
    if "catalog" not in arrays:
        return []
    properties = spec.output_schema.get("properties", {})
    if len(properties) != 1:
        return []
    field, collection = next(iter(properties.items()))
    fields = collection.get("items", {}).get("properties", {})
    output_roles = link_output_roles(fields) if extended else None
    canonical_output = set(fields) == {"mention_id", "candidate_id", "status"}
    if collection.get("type") != "array" or not (canonical_output or output_roles):
        return []
    from seldon_runtime.components import CATALOG, MENTIONS

    lowered = []
    for role, schema in (("mentions", MENTIONS), ("catalog", CATALOG)):
        if role in projections:
            lowered.append(
                Step(
                    id=f"{role}_projected",
                    op="project_records",
                    inputs=[arrays[role]],
                    config={"fields": projections[role]},
                    output_schema={**schema, "maxItems": 32},
                )
            )
            arrays[role] = f"{role}_projected#"
    variants = [(list(lowered), arrays["mentions"])] if "mentions" in arrays else []
    # Extracted-mention variants never read the caller's mention array.
    catalog_lowered = [s for s in lowered if s.id == "catalog_projected"]
    for source in sources[:1]:
        for primitive in primitives:
            if primitive["kind"] == "extract" and "spans" in primitive.get("modes", []):
                variants.append(
                    (
                        [
                            *catalog_lowered,
                            Step(
                                id="mentions",
                                op="extract",
                                call=call.id,
                                model=primitive["model"],
                                inputs=[source],
                                output_binding="stage",
                                config={
                                    "mode": "spans",
                                    "labels": {
                                        "organization": "An organization named in the source"
                                    },
                                },
                                output_schema={
                                    "type": "array",
                                    "maxItems": 32,
                                    "items": {"type": "object"},
                                },
                            ),
                        ],
                        "mentions#",
                    )
                )
    plans = []
    decision_schema = {
        "type": "array",
        "maxItems": 160,
        "items": {
            "type": "object",
            "properties": {"id": {"type": "string"}, "match": {"type": "boolean"}},
            "required": ["id", "match"],
            "additionalProperties": False,
        },
    }
    for prefix, mention_ref in variants:
        finish = [Step(id="answer", op="object", inputs=["links#"], config={"fields": [field]})]
        if output_roles and not canonical_output:
            # AC-E11: rename kernel link fields to the caller's output fields.
            finish = [
                Step(
                    id="renamed",
                    op="project_records",
                    inputs=["links#"],
                    config={
                        "fields": {name: "/" + kernel for kernel, name in output_roles.items()}
                    },
                    output_schema={
                        "type": "array",
                        "maxItems": 32,
                        "items": collection.get("items", {}),
                    },
                ),
                Step(
                    id="answer",
                    op="object",
                    inputs=["renamed#"],
                    config={"fields": [field]},
                ),
            ]
        if any(step.op == "extract" for step in prefix):
            if not models:
                continue
            # Grounded span hashes identify internal evidence, not the caller's
            # output identities. Preserve the original task when lowering them.
            finish = [
                Step(
                    id="answer",
                    op="llm",
                    model=models[0],
                    call=call.id,
                    inputs=[mention_ref, "links#"],
                    instruction_mode="append_instruction",
                    prompt=(
                        "Return the original output contract using the supplied grounded "
                        "mentions and resolved links as evidence. Internal mention IDs are "
                        "source-span hashes, not application IDs. Map them to the identities "
                        "requested by the original instructions using source positions and "
                        "text. Preserve catalog IDs, no-match and ambiguity. Do not expose "
                        "internal hashes unless requested."
                    ),
                    output_schema=spec.output_schema,
                )
            ]
        plans.append(
            Plan(
                version="function-plan-v3",
                fallback=True,
                steps=[
                    *prefix,
                    Step(
                        id="links",
                        op="exact_links",
                        inputs=[mention_ref, arrays["catalog"]],
                    ),
                    *finish,
                ],
            )
        )
        for top_k in (1, 3, 5):
            retrieve = Step(
                id="retrieval",
                op="retrieve_candidates",
                inputs=[mention_ref, arrays["catalog"]],
                config={"top_k": top_k},
            )
            decisions = [
                Step(
                    id="decisions",
                    op="choice",
                    model=p["model"],
                    call=call.id,
                    inputs=["retrieval#", mention_ref, arrays["catalog"]],
                    output_binding="stage",
                    config={"mode": "pairs"},
                    output_schema=decision_schema,
                )
                for p in primitives
                if p["kind"] == "choice" and "pairs" in p.get("modes", [])
            ]
            decisions.extend(
                Step(
                    id="decisions",
                    op="llm",
                    model=model,
                    call=call.id,
                    inputs=["retrieval#", mention_ref, arrays["catalog"]],
                    output_binding="stage",
                    instruction_mode="append_instruction",
                    prompt=(
                        "For every candidate pair return its exact id and a boolean match, "
                        "judged against the original instructions and catalog. Return a JSON "
                        "array. Never invent IDs or omit pairs."
                    ),
                    output_schema=decision_schema,
                )
                for model in models[:2]
            )
            for decision in decisions:
                plans.append(
                    Plan(
                        version="function-plan-v3",
                        fallback=True,
                        steps=[
                            *prefix,
                            retrieve,
                            decision,
                            Step(
                                id="links",
                                op="resolve_links",
                                inputs=["retrieval#", "decisions#"],
                            ),
                            *finish,
                        ],
                    )
                )
    return [validate_program(p, spec) for p in plans]

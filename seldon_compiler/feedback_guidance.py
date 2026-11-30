"""Balanced binary training evidence within the frozen eight-example / 32 KiB budget."""

import copy

from .contracts import canonical, digest
from .task_metrics import _row_stats, pointer_value, project_prediction_v2, values_equal

TARGET_NOTE = (
    " The user message includes `target`: the declared objective and each metric "
    "constraint with the parent's measured training value, its one-sided 95% bound, "
    "the headroom to the limit and a status (met, tight, violated, unresolved). A plan "
    "that raises the objective but leaves a constraint outside its limit will not be "
    "selected."
)
BALANCED_NOTE = (
    " `training_feedback` shows each error type in equal share plus correct rows on the "
    "side a constraint protects (kind near_miss); `evidence_summary` gives each error "
    "type's observed count against its opportunities, including types never observed."
)
SCOPE_NOTE = (
    " Scope for this search: keep the parent's steps exactly (same step ids, ops, inputs, "
    "calls, config and output schema; do not add or remove steps). Change only each "
    "step's appended instruction (instruction_mode append_instruction with a prompt)."
)


# instructions-or-primitive-v1 (feedback-admission-v1, D11). SCOPE_NOTE forbade
# every structure change, so a Luna parent could never become a GLiNER or Jev
# child even with the primitives advertised.
SCOPE_NOTE_PRIMITIVE_V1 = (
    " Scope for this search: keep the parent's steps (same step ids, ops, models, "
    "inputs, calls, config and output schema; do not remove steps) and change each "
    "step's appended instruction (instruction_mode append_instruction with a prompt). "
    "You may also make at most one specialist edit with a component_registry primitive: "
    "insert one extract or choice step whose output becomes one extra input of exactly "
    "one existing step, or replace one llm step with an extract or choice step that keeps "
    "its id, inputs, output schema and links. A function-plan-v1 or v2 parent's child "
    "with such an edit may use version function-plan-v3 (required for stage steps). For "
    "a primitive step the parent already has, change only the fields its mode contract "
    "lists as editable."
)
PRIMITIVE_OPS = frozenset({"extract", "choice"})
SCOPE_VIOLATION = "feedback_scope_violation"
PRIMITIVE_EDIT_INVALID = "feedback_primitive_edit_invalid"
LINKS = ("next", "predicate", "true_next", "false_next", "incoming", "bind_call")
UPGRADES = frozenset(
    {("function-plan-v3", "function-plan-v1"), ("function-plan-v3", "function-plan-v2")}
)


def _references(inputs, step_id):
    """Inputs of a consumer that refer to ``step_id`` (``step#`` or ``step#/path``)."""
    return [value for value in inputs if value.split("#", 1)[0] == step_id]


def _strip_editable(step, primitive_models):
    """A step dump without instruction text and, for primitives, editable descriptions."""
    data = step.model_dump()
    data.pop("instruction_mode", None)
    data.pop("prompt", None)
    if data["op"] in PRIMITIVE_OPS and data.get("model") in primitive_models:
        config = copy.deepcopy(data.get("config") or {})
        if isinstance(config.get("labels"), dict):
            config["labels"] = sorted(config["labels"])
        if isinstance(config.get("label_descriptions"), dict):
            config["label_descriptions"] = {
                field: sorted(labels) if isinstance(labels, dict) else labels
                for field, labels in config["label_descriptions"].items()
            }
        schema = config.get("schema")
        if config.get("mode") == "records" and isinstance(schema, dict):
            for collection in (schema.get("properties") or {}).values():
                record = collection.get("items") if isinstance(collection, dict) else None
                for field in ((record or {}).get("properties") or {}).values():
                    if isinstance(field, dict):
                        field.pop("description", None)
        data["config"] = config
    return data


def primitive_scope_violation(parent, child, spec, primitives):
    """``None`` when ``child`` is in the instructions-or-primitive-v1 scope.

    Otherwise ``feedback_scope_violation`` (an edit outside the rule) or
    ``feedback_primitive_edit_invalid`` (an in-shape primitive edit whose model or
    config the configured adapters reject). Plan-level fields are inherited by the
    caller before this check, so only an explicit change can differ.
    """
    from .components import validate_native

    def instruction_only(step):
        return step.instruction_mode in {"original_call_ref", "append_instruction"}

    def normalized(step):
        data = _strip_editable(step, by_model)
        if data.get("output_schema") == spec.output_schema:
            data["output_schema"] = None
        return data

    by_model = {p["model"]: p for p in primitives}
    if child.model_dump(exclude={"steps", "version"}) != parent.model_dump(
        exclude={"steps", "version"}
    ):
        return SCOPE_VIOLATION
    # Stage steps and the spans/records/pairs modes need a semantic plan: a v1/v2
    # parent's primitive child may move to v3, and only with a primitive edit.
    upgraded = child.version != parent.version
    if upgraded and (child.version, parent.version) not in UPGRADES:
        return SCOPE_VIOLATION
    if not all(instruction_only(s) for s in [*parent.steps, *child.steps]):
        return SCOPE_VIOLATION
    before = {s.id: s for s in parent.steps}
    after = {s.id: s for s in child.steps}
    if set(before) - set(after):
        return SCOPE_VIOLATION
    added = [s for s in child.steps if s.id not in before]
    common = [s.id for s in child.steps if s.id in before]
    if common != [s.id for s in parent.steps]:
        return SCOPE_VIOLATION
    substituted = [i for i in common if before[i].op == "llm" and after[i].op in PRIMITIVE_OPS]
    if len(added) + len(substituted) > 1 or (upgraded and not added and not substituted):
        return SCOPE_VIOLATION
    edited = [*added, *(after[i] for i in substituted)]
    for step in edited:
        capability = by_model.get(step.model)
        if step.op not in PRIMITIVE_OPS:
            return SCOPE_VIOLATION
        if capability is None or capability["kind"] != step.op:
            return PRIMITIVE_EDIT_INVALID
        try:
            validate_native(step, capability)
        except (ValueError, KeyError, TypeError):
            return PRIMITIVE_EDIT_INVALID
    new = added[0] if added else None
    consumers = []
    rewired = []
    for step_id in common:
        old, current = before[step_id], after[step_id]
        if step_id in substituted:
            keep = (
                "inputs",
                "call",
                "output_schema",
                "output_binding",
                "over",
                "max_chunks",
                *LINKS,
            )
            if any(normalized(old).get(k) != normalized(current).get(k) for k in keep):
                return SCOPE_VIOLATION
            continue
        expected, actual = normalized(old), normalized(current)
        if new is not None:
            extra = _references(current.inputs, new.id)
            if extra:
                if len(extra) != 1:
                    return SCOPE_VIOLATION
                consumers.append(step_id)
                actual["inputs"] = [v for v in current.inputs if v not in extra]
            if current.next == new.id and old.next != new.id:
                rewired.append(step_id)
                actual["next"] = old.next
                if new.next != old.next:
                    return SCOPE_VIOLATION
        if expected != actual:
            return SCOPE_VIOLATION
    if new is not None:
        if len(consumers) != 1:
            return SCOPE_VIOLATION
        graph = parent.version == "function-plan-v5"
        if graph and (
            len(rewired) != 1 or any(getattr(new, k) is not None for k in LINKS if k != "next")
        ):
            return SCOPE_VIOLATION
        if not graph and (rewired or any(getattr(new, k) is not None for k in LINKS)):
            return SCOPE_VIOLATION
    return None


def explicit_scope_violation(parent, raw, spec):
    """Classify attempted structure changes even when the result is not a valid Plan."""
    if not isinstance(raw, dict) or not isinstance(raw.get("steps"), list):
        return False  # General proposal validation owns malformed envelopes.
    if len(raw["steps"]) != len(parent.steps):
        return True
    for original, proposed in zip(parent.steps, raw["steps"], strict=True):
        if not isinstance(proposed, dict):
            return False
        frozen = original.model_dump()
        for name, value in proposed.items():
            if name in {"instruction_mode", "prompt"}:
                continue
            expected = frozen.get(name, getattr(original, name, None))
            if name == "output_schema":
                value = None if value == spec.output_schema else value
                expected = None if expected == spec.output_schema else expected
            if value != expected:
                return True
    return False


def structure_preserving(parent, child, spec):
    """Only instruction mode/text may change; enforce all graph fields, including ids."""

    def frozen(plan):
        data = plan.model_dump()
        for step in data["steps"]:
            if step["instruction_mode"] not in {"original_call_ref", "append_instruction"}:
                return None
            step.pop("instruction_mode", None)
            step.pop("prompt", None)
            if step.get("output_schema") == spec.output_schema:
                step["output_schema"] = None
        return data

    original, proposed = frozen(parent), frozen(child)
    return original is not None and original == proposed


def _ordinal_flip(evaluation, prediction):
    entries = evaluation.prediction_map
    if not entries:
        return True
    try:
        value = (
            pointer_value(prediction, evaluation.prediction_path)
            if evaluation.prediction_path
            else prediction
        )
    except ValueError:
        return False
    for index, entry in enumerate(entries):
        if values_equal(value, entry.source):
            return any(
                not values_equal(entries[i].target, entry.target)
                for i in (index - 1, index + 1)
                if 0 <= i < len(entries)
            )
    return False


def balanced_evidence(
    evaluation,
    rows,
    observations,
    target,
    *,
    round_index=0,
    parent_index=0,
    parent_key="",
    semantics=None,
):
    """Production observations are keyed by exact input digest; held-out rows never enter."""
    rows = [r for r in rows if r.get("role", "training") == "training"]
    by_input = {o["input"]: o for o in observations}
    protects = {
        ("precision", "minimum"): "positive_side",
        ("false_positive_rate", "maximum"): "positive_side",
        ("recall", "minimum"): "negative_side",
        ("value_weighted_recall", "minimum"): "negative_side",
    }
    sides = sorted(
        {
            protects[(c["metric"], c["limit_kind"])]
            for c in target.get("constraints", [])
            if (c["metric"], c["limit_kind"]) in protects
        }
    )
    buckets = {name: [] for name in ("false_positive", "false_negative", "technical_failure")}
    near = {side: [] for side in sides}
    positive_count = 0
    for row in rows:
        observed = by_input.get(digest(row["input"]), {})
        label = row.get("expected")
        positive = values_equal(label, evaluation.positive_label)
        positive_count += positive
        if (
            "expected" not in row
            or "prediction" not in observed
            or observed.get("execution_failure")
            or observed.get("fallback")
            or observed.get("status")
            in {"execution_failure", "invalid_prediction", "unresolved", "not_measured"}
        ):
            buckets["technical_failure"].append(row)
            continue
        try:
            prediction = project_prediction_v2(evaluation, observed["prediction"])
            stats, correct, _ = _row_stats(
                evaluation, prediction, label, 1, row.get("value"), v2=True, semantics=semantics
            )
        except (ValueError, TypeError):
            buckets["technical_failure"].append(row)
            continue
        if not correct:
            buckets["false_positive" if stats["fp"] else "false_negative"].append(row)
        elif _ordinal_flip(evaluation, observed["prediction"]):
            side = "negative_side" if positive else "positive_side"
            if side in near:
                near[side].append(row)
    salt = f"{parent_key}:{round_index}:{parent_index}"
    queues = [(("error", name), members) for name, members in buckets.items()] + [
        (("near_miss", side), members) for side, members in near.items()
    ]
    queues = [
        (
            key,
            sorted(
                members,
                key=lambda row: digest(
                    {"cgs-evidence": f"{salt}:{key[1]}", "input": digest(row["input"])}
                ),
            ),
        )
        for key, members in queues
        if members
    ]
    examples, shown, seen = [], {}, set()
    while len(examples) < 8 and any(queue for _, queue in queues):
        for (kind, name), queue in queues:
            while queue:
                row = queue.pop(0)
                key = digest(row["input"])
                if key in seen:
                    continue
                observed = by_input.get(key, {})
                example = {
                    "input": row["input"],
                    "expected": row.get("expected"),
                    "actual": observed.get("prediction"),
                    "kind": kind,
                    "error_type": name,
                }
                if name == "technical_failure":
                    example["error"] = "execution_failure"
                if len(canonical([*examples, example]).encode()) > 32768:
                    continue
                examples.append(example)
                seen.add(key)
                shown[name] = shown.get(name, 0) + 1
                break
            if len(examples) == 8:
                break
    return examples, {
        "training_rows": len(rows),
        "error_types": {
            name: {
                "observed": len(members),
                "opportunities": (
                    positive_count
                    if name == "false_negative"
                    else len(rows) - positive_count
                    if name == "false_positive"
                    else len(rows)
                ),
                "shown": shown.get(name, 0),
            }
            for name, members in buckets.items()
        },
        "near_misses": {
            side: {"available": len(members), "shown": shown.get(side, 0)}
            for side, members in near.items()
        },
    }

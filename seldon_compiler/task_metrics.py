"""Labeled-example roles and the v1 task-metric registry.

Search scores training and development only. Confirmation is held for the final
report, so those inputs never enter generation, proposal or refinement payloads.
"""

import math as _math
import re as _re
from dataclasses import dataclass as _dataclass
from decimal import Decimal as _Decimal
from decimal import InvalidOperation as _InvalidOperation

from seldon_runtime.json_pointer import pointer_value

from .contracts import digest

ROLES = ("training", "development", "confirmation")
NOT_APPLICABLE = "not_applicable_to_output_contract"
VALUE_SEMANTICS = frozenset({"evaluation-semantics-v2", "evaluation-semantics-v3"})
STRICT_BINARY_SEMANTICS = "evaluation-semantics-v3"


def explicit_binary_classes(evaluation, *, semantics=None):
    """Only v3's explicitly closed binary domain rejects third-class values."""
    return (
        semantics == STRICT_BINARY_SEMANTICS
        and evaluation.metric in {"binary_f1", "value_weighted_recall"}
        and {"positive_label", "negative_label"} <= evaluation.model_fields_set
    )


def _binary_member(evaluation, label):
    return any(
        values_equal(label, declared)
        for declared in (evaluation.positive_label, evaluation.negative_label)
    )


def validate_binary_classes(evaluation, *, semantics=None):
    """Validate new closed binary definitions without reinterpreting frozen v1/v2."""
    if evaluation is None or not explicit_binary_classes(evaluation, semantics=semantics):
        return
    if values_equal(evaluation.positive_label, evaluation.negative_label):
        raise ValueError("binary_classes_equal")
    if any(not _binary_member(evaluation, _get(e, "expected")) for e in evaluation.examples):
        raise ValueError("binary_label_outside_classes")


def _get(example, key):
    if isinstance(example, dict):
        return example.get(key)
    return getattr(example, key, None)


def _group(example):
    group = _get(example, "group")
    if isinstance(group, str) and group:
        return group
    return digest(_get(example, "input"))


def _targets(count):
    if count < 3:
        return {"training": count, "development": 0, "confirmation": 0}
    confirmation = max(1, round(count * 0.2))
    development = max(1, round(count * 0.2))
    training = count - confirmation - development
    return {"training": training, "development": development, "confirmation": confirmation}


def _stratum(examples, evaluation):
    """Classification stratum of one group; ``None`` when labels are not classes."""
    metric = getattr(evaluation, "metric", None)
    labels = [_get(e, "expected") for e in examples]
    if metric in {"binary_f1", "value_weighted_recall"}:
        from .contracts import canonical

        positive = canonical(getattr(evaluation, "positive_label", None))
        return "positive" if any(canonical(label) == positive for label in labels) else "negative"
    if metric in {"macro_f1", "exact_match"} and all(
        type(label) in {str, bool, int} for label in labels
    ):
        from .contracts import canonical

        return min(canonical(label) for label in labels) if labels else None
    return None


def assign_roles(examples, seed, *, stratify=None):
    """Split whole groups. Explicit roles win when each group has exactly one.

    ``stratify`` (an EvaluationFunction, report-selection-v2 only) splits each
    label stratum separately so every role receives positive support when the
    data allows. Groups stay disjoint and explicit roles still win.
    """
    grouped, members = {}, {}
    for example in examples:
        grouped.setdefault(_group(example), set()).add(_get(example, "role"))
        members.setdefault(_group(example), []).append(example)
    conflicting = [group for group, roles in grouped.items() if len({r for r in roles if r}) > 1]
    if conflicting:
        raise ValueError("conflicting_example_roles")
    explicit = {
        group: next(iter(roles - {None})) for group, roles in grouped.items() if roles - {None}
    }
    if explicit and len(explicit) == len(grouped):
        roles = explicit
        support = None
    else:
        ordered = sorted(grouped, key=lambda group: digest({"seed": str(seed), "group": group}))
        strata = {}
        for group in ordered:
            key = _stratum(members[group], stratify) if stratify is not None else None
            strata.setdefault(key, []).append(group)
        roles = {}
        confirmation = 0
        for key in sorted(strata, key=lambda value: (value is None, str(value))):
            stratum = strata[key]
            targets = _targets(len(stratum))
            cursor = 0
            for role in ROLES:
                for group in stratum[cursor : cursor + targets[role]]:
                    roles[group] = explicit.get(group, role)
                cursor += targets[role]
            confirmation += targets["confirmation"]
        # An explicit role still overrides its group after the default slice.
        roles.update(explicit)
        support = "insufficient_confirmation_support" if confirmation == 0 else None
    return {"roles": roles, "support": support}


def role_label_counts(examples, roles, evaluation):
    """Per-role labeled support shown in the quote (E06)."""
    from .contracts import canonical

    positive = canonical(getattr(evaluation, "positive_label", None))
    binary = getattr(evaluation, "metric", None) in {"binary_f1", "value_weighted_recall"}
    counts = {role: {"examples": 0, "groups": set(), "positive": 0} for role in ROLES}
    for example in examples:
        role = roles.get(_group(example))
        if role not in counts:
            continue
        counts[role]["examples"] += 1
        counts[role]["groups"].add(_group(example))
        if binary and canonical(_get(example, "expected")) == positive:
            counts[role]["positive"] += 1
    return {
        role: {
            "examples": value["examples"],
            "groups": len(value["groups"]),
            **({"positive_labels": value["positive"]} if binary else {}),
        }
        for role, value in counts.items()
    }


def measurement_rows(spec, seed, *, stratify=False):
    """Labeled examples as measurement rows, split by role. Empty when unlabeled."""
    evaluation = getattr(spec, "evaluation", None)
    if evaluation is None or not evaluation.metric or not evaluation.examples:
        return None
    assigned = assign_roles(evaluation.examples, seed, stratify=evaluation if stratify else None)
    rows = {"training": [], "development": [], "confirmation": []}
    for example in evaluation.examples:
        group = _group(example)
        rows[assigned["roles"][group]].append(
            {
                "group": group,
                "family": "ordinary",
                "input": example.input,
                "expected": example.expected,
                "labeled": True,
                **({"value": example.value} if example.value is not None else {}),
                "weight": example.weight if example.weight is not None else 1,
                "role": assigned["roles"][group],
            }
        )
    return rows


def search_examples(examples, seed, *, stratify=None):
    """Training and development rows. Confirmation never enters search payloads."""
    assigned = assign_roles(examples, seed, stratify=stratify)
    kept = []
    for example in examples:
        if assigned["roles"][_group(example)] != "confirmation":
            kept.append(example)
    return kept, assigned


def _weight(row):
    weight = row.get("weight", 1)
    return weight if isinstance(weight, int | float) and weight > 0 else 1


def _counts(rows, positive=None):
    """Scored rows contribute; failures and missing labels never become a negative."""
    scored, failures, missing = [], 0, 0
    for row in rows:
        status = row.get("status")
        if status == "execution_failure":
            failures += 1
        elif status == "missing_label" or "expected" not in row:
            missing += 1
        else:
            scored.append(row)
    return scored, failures, missing


def exact_match(rows):
    scored, failures, missing = _counts(rows)
    total = sum(_weight(row) for row in scored)
    matched = sum(_weight(row) for row in scored if row.get("predicted") == row.get("expected"))
    return {
        "name": "exact_match",
        "score": matched / total if total else None,
        "execution_failures": failures,
        "missing_labels": missing,
    }


def binary_f1(rows, positive):
    scored, failures, missing = _counts(rows)
    tp = fp = fn = tn = 0.0
    for row in scored:
        weight = _weight(row)
        predicted, expected = row.get("predicted") == positive, row.get("expected") == positive
        if predicted and expected:
            tp += weight
        elif predicted:
            fp += weight
        elif expected:
            fn += weight
        else:
            tn += weight
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    if precision is None and recall is None:
        f1 = None
    elif not precision or not recall:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {
        "name": "binary_f1",
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "execution_failures": failures,
        "missing_labels": missing,
        "true_negative": tn,
    }


def task_metric(rows, metric, positive=None):
    if metric == "exact_match":
        return exact_match(rows)
    if metric == "binary_f1":
        return binary_f1(rows, positive)
    raise ValueError("task_metric_unsupported")


def _equal(left, right):
    """JSON equality must not identify booleans with numbers."""
    from .contracts import canonical

    return canonical(left) == canonical(right)


def project_prediction(evaluation, prediction):
    path = evaluation.prediction_path
    if path:
        for token in path[1:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if isinstance(prediction, dict):
                if token not in prediction:
                    raise ValueError("prediction_path_missing")
                prediction = prediction[token]
            elif isinstance(prediction, list) and token.isdigit() and str(int(token)) == token:
                try:
                    prediction = prediction[int(token)]
                except IndexError as exc:
                    raise ValueError("prediction_path_missing") from exc
            else:
                raise ValueError("prediction_path_type")
    if evaluation.prediction_map:
        for entry in evaluation.prediction_map:
            if _equal(prediction, entry.source):
                return entry.target
        raise ValueError("prediction_mapping_missing")
    return prediction


def evaluate_task(
    evaluation,
    observations,
    *,
    cohort,
    role,
    semantics=None,
    selection=False,
    classes=None,
):
    """Authoritative deterministic task score; never fills missing predictions.

    Callers supply the frozen labeled cohort, including failed/unmeasured rows.
    Synthetic observations must be excluded by the caller. A score with incomplete
    coverage is diagnostic only and cannot establish an automatic winner.

    ``semantics="evaluation-semantics-v2"`` selects value equality, the metric
    registry and the ``task-evaluation-v2`` payload. ``selection`` (report-
    selection-v2) adds primary-path scoring, support and group statistics while
    keeping the frozen equality semantics. Without either, v1 is byte-identical.
    """
    from seldon_runtime.research_kernels import active

    runtime = active()
    if runtime is not None:
        return runtime.evaluate_task(
            evaluation,
            observations,
            cohort=cohort,
            role=role,
            semantics=semantics,
            selection=selection,
            classes=classes,
        )
    validate_binary_classes(evaluation, semantics=semantics)
    if semantics in VALUE_SEMANTICS or selection:
        return _evaluate_task_v2(
            evaluation,
            observations,
            cohort=cohort,
            role=role,
            v2=semantics in VALUE_SEMANTICS,
            selection=selection,
            classes=classes,
            semantics=semantics,
        )
    return _evaluate_task_v1(evaluation, observations, cohort=cohort, role=role)


def _evaluate_task_v1(evaluation, observations, *, cohort, role):
    import math
    from decimal import Decimal

    coverage = {
        "total": len(observations),
        "scored": 0,
        "execution_failures": 0,
        "invalid_predictions": 0,
        "missing_labels": 0,
        "unresolved": 0,
    }
    scored = []
    for row in observations:
        weight = row.get("weight", 1)
        if (
            isinstance(weight, bool)
            or not isinstance(weight, int | float)
            or not math.isfinite(weight)
            or weight <= 0
        ):
            raise ValueError("invalid_example_weight")
        value = row.get("value")
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError("invalid_example_value")
        if "label" not in row:
            coverage["missing_labels"] += 1
            continue
        status = row.get("status")
        if status == "execution_failure" or row.get("execution_failure"):
            coverage["execution_failures"] += 1
            continue
        if status in {"unresolved", "not_measured"} or "prediction" not in row:
            coverage["unresolved"] += 1
            continue
        if evaluation.metric == "value_weighted_recall" and value is None:
            coverage["missing_labels"] += 1
            continue
        try:
            prediction = project_prediction(evaluation, row["prediction"])
            # A string "false" is not a valid negative boolean prediction.
            if evaluation.metric in {"binary_f1", "value_weighted_recall"}:

                def kind(value):
                    return "number" if type(value) in {int, float} else type(value)

                if kind(prediction) != kind(evaluation.positive_label) or kind(
                    row["label"]
                ) != kind(evaluation.positive_label):
                    raise ValueError("prediction_label_type")
            # Canonicalization rejects non-JSON and non-finite predictions.
            _equal(prediction, row["label"])
        except (ValueError, TypeError):
            coverage["invalid_predictions"] += 1
            continue
        # Finite JSON numbers may still overflow binary-float sums/products.
        # Decimal arithmetic keeps weighted ratios finite before JSON conversion.
        scored.append(
            (
                prediction,
                row["label"],
                Decimal(str(weight)),
                Decimal(str(value)) if value is not None else None,
            )
        )
    coverage["scored"] = len(scored)
    total_weight = sum(row[2] for row in scored)
    matched = sum(w for p, label, w, _ in scored if _equal(p, label))
    metrics = {"exact_match": float(matched / total_weight) if total_weight else None}
    if evaluation.metric in {"binary_f1", "value_weighted_recall"}:
        tp = fp = fn = tn = caught_value = total_value = Decimal(0)
        for prediction, label, weight, value in scored:
            predicted, expected = (
                _equal(prediction, evaluation.positive_label),
                _equal(label, evaluation.positive_label),
            )
            if predicted and expected:
                tp += weight
            elif predicted:
                fp += weight
            elif expected:
                fn += weight
            else:
                tn += weight
            if expected and value is not None:
                total_value += weight * value
                caught_value += weight * value if predicted else 0
        metrics.update(
            precision=float(tp / (tp + fp)) if tp + fp else None,
            recall=float(tp / (tp + fn)) if tp + fn else None,
            binary_f1=float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else None,
            value_weighted_recall=float(caught_value / total_value) if total_value else None,
        )
    definition = {
        k: evaluation.model_dump().get(k)
        for k in ("metric", "positive_label", "prediction_path", "prediction_map")
    }
    return {
        "version": "task-evaluation-v1",
        "source": "labeled_outcomes",
        "metric_definition": digest(definition),
        "cohort": cohort,
        "role": role,
        "metrics": metrics,
        "objective_score": metrics[evaluation.metric],
        "complete": bool(observations) and coverage["scored"] == coverage["total"],
        "coverage": coverage,
        "interval_status": "unavailable",
    }


def refinement_rows(rows, *, role, seed, limit):
    """Seeded labeled-first sampling without borrowing confirmation support."""
    eligible = [r for r in rows if r.get("role", role) == role]
    return sorted(
        eligible,
        key=lambda r: (
            not r.get("labeled", False),
            digest({"seed": str(seed), "input": r["input"]}),
        ),
    )[:limit]


def training_spec(spec, seed, *, stratify=False):
    """A provider-facing optimization view never includes held-out examples."""
    if not spec.evaluation:
        return spec
    roles = assign_roles(
        spec.evaluation.examples, seed, stratify=spec.evaluation if stratify else None
    )["roles"]
    training = [e for e in spec.evaluation.examples if roles[_group(e)] == "training"]
    return spec.model_copy(
        update={"evaluation": spec.evaluation.model_copy(update={"examples": training})}
    )


# --------------------------------------------------------------------------
# evaluation-semantics-v2 and report-selection-v2 scoring.
#
# Every metric reduces each labeled row to additive per-group statistics. The
# objective, the group-clustered bootstrap and the route-rate mixture comparator
# all read the same statistics, so paired comparisons never re-execute programs.
# --------------------------------------------------------------------------

TASK_EVALUATION_V2 = "task-evaluation-v2"
TASK_EVALUATION_V3 = "task-evaluation-v3"
_DECIMAL_STRING = _re.compile(r"^-?\d+(\.\d+)?$")
_ABSENT = object()

# D4 statistical constants of report-selection-v2. Changing one requires a new
# selection contract version so quotes and frozen runs stay reproducible.
CONFIDENCE = 0.95
BOOTSTRAP_DRAWS = 1000
MIN_POSITIVE_LABELS = 5
MIN_GROUPS = 5
NON_INFERIORITY_MARGIN = 0.02


@_dataclass(frozen=True)
class MetricSpec:
    name: str
    direction: str  # "higher" | "lower"
    range: str  # "unit" | "nonnegative"
    family: str


METRICS = {
    "exact_match": MetricSpec("exact_match", "higher", "unit", "exact"),
    "binary_f1": MetricSpec("binary_f1", "higher", "unit", "binary"),
    "value_weighted_recall": MetricSpec("value_weighted_recall", "higher", "unit", "binary"),
    "within_tolerance": MetricSpec("within_tolerance", "higher", "unit", "numeric"),
    "mean_absolute_error": MetricSpec("mean_absolute_error", "lower", "nonnegative", "numeric"),
    "macro_f1": MetricSpec("macro_f1", "higher", "unit", "class"),
    "set_f1": MetricSpec("set_f1", "higher", "unit", "set"),
    "field_accuracy": MetricSpec("field_accuracy", "higher", "unit", "object"),
    "record_f1": MetricSpec("record_f1", "higher", "unit", "records"),
    "span_f1": MetricSpec("span_f1", "higher", "unit", "spans"),
}
# Constraint-only metrics reported alongside an objective.
CONSTRAINT_DIRECTIONS = {
    **{name: spec.direction for name, spec in METRICS.items()},
    "precision": "higher",
    "recall": "higher",
    "false_positive_rate": "lower",
}


def metric_spec(name):
    try:
        return METRICS[name]
    except KeyError:
        raise ValueError("task_metric_unsupported") from None


def semantic_key(value, *, decimal_strings=False):
    """Comparison identity only; never used for digests or program identity.

    JSON numbers compare by exact decimal value (3 == 3.0 == 3e0, -0.0 == 0).
    Booleans never equal numbers and strings never equal numbers, except that
    the ``decimal`` evaluator also reads plain decimal strings as numbers.
    """
    if isinstance(value, bool):
        return ("b", value)
    if value is None:
        return ("z",)
    if isinstance(value, int | float):
        if isinstance(value, float) and not _math.isfinite(value):
            raise ValueError("non_finite_value")
        number = _Decimal(str(value))
        return ("n", "0" if number == 0 else str(number.normalize()))
    if isinstance(value, str):
        if decimal_strings and _DECIMAL_STRING.match(value):
            number = _Decimal(value)
            return ("n", "0" if number == 0 else str(number.normalize()))
        return ("s", value)
    if isinstance(value, list):
        return ("l", tuple(semantic_key(v, decimal_strings=decimal_strings) for v in value))
    if isinstance(value, dict):
        return (
            "o",
            tuple(
                sorted(
                    (k, semantic_key(v, decimal_strings=decimal_strings)) for k, v in value.items()
                )
            ),
        )
    raise ValueError("unsupported_evaluator_value")


def values_equal(left, right, *, v2=True, decimal_strings=False):
    if not v2:
        return _equal(left, right)
    return semantic_key(left, decimal_strings=decimal_strings) == semantic_key(
        right, decimal_strings=decimal_strings
    )


def _is_number(value):
    return type(value) in {int, float} and _math.isfinite(value)


def declared_classes(output_schema, prediction_path):
    """Enum classes at the projected prediction path, if declared."""
    schema = output_schema or {}
    for token in (prediction_path or "")[1:].split("/") if prediction_path else []:
        token = token.replace("~1", "/").replace("~0", "~")
        schema = (schema.get("properties") or {}).get(token) or {}
    values = schema.get("enum")
    return list(values) if isinstance(values, list) else None


def _schema_at(output_schema, prediction_path):
    schema = output_schema or {}
    for token in (prediction_path or "")[1:].split("/") if prediction_path else []:
        token = token.replace("~1", "/").replace("~0", "~")
        if schema.get("type") == "array" and token.isdigit():
            schema = schema.get("items") or {}
        else:
            schema = (schema.get("properties") or {}).get(token) or {}
    return schema


def _schema_type(schema):
    kind = schema.get("type")
    if isinstance(kind, list):
        kinds = [k for k in kind if k != "null"]
        kind = kinds[0] if len(kinds) == 1 else None
    return kind


def suggest_task_metric(output_schema, prediction_path=None):
    """AC-P03: a deterministic metric suggestion for the projected output type.

    Returns the ``EvaluationFunction`` metric parameters to preselect, or None when
    the type has no labeled metric (free text). A suggestion never becomes part of
    a draft until the user saves it.
    """
    schema = _schema_at(output_schema, prediction_path)
    kind = _schema_type(schema)
    values = schema.get("enum")
    if kind == "boolean":
        return {"metric": "binary_f1", "positive_label": True, "negative_label": False}
    if isinstance(values, list) and values:
        if len(values) == 2:
            # The first declared value is the positive class; the user can swap it.
            return {"metric": "binary_f1", "positive_label": values[0], "negative_label": values[1]}
        return {"metric": "macro_f1"}
    if kind == "integer":
        return {"metric": "within_tolerance", "absolute_tolerance": 0}
    if kind == "number":
        return {"metric": "mean_absolute_error"}
    if kind == "array":
        items = schema.get("items") or {}
        if isinstance(items.get("enum"), list):
            return {"metric": "set_f1"}
        if _schema_type(items) == "object":
            properties = items.get("properties") or {}
            if all(_schema_type(properties.get(f) or {}) == "integer" for f in ("start", "end")):
                return {"metric": "span_f1"}
            return {"metric": "record_f1"}
        return None
    if kind == "object":
        return {"metric": "field_accuracy"}
    return None


def _numeric_leaves(schema, depth=0):
    if depth > 16 or not isinstance(schema, dict):
        return False
    if _schema_type(schema) in {"number", "integer"}:
        return True
    children = [*(schema.get("properties") or {}).values(), schema.get("items") or {}]
    return any(_numeric_leaves(child, depth + 1) for child in children)


def suggest_judge_profile(output_schema, evaluation=None):
    """AC-J02: ``verify_derived`` when numbers lack an authoritative comparison.

    A judge re-solving a derived number without reasoning is the weakest check;
    labeled metrics and exact/records/decimal checks already compare numbers.
    """
    if not _numeric_leaves(output_schema or {}):
        return "standard"
    if evaluation is not None:
        if getattr(evaluation, "metric", None):
            return "standard"
        # Saved expected answers cover only their own inputs; generated search
        # inputs are still judged, so they do not count as a comparison here.
        if any(c.kind in {"exact", "records", "decimal"} for c in evaluation.checks):
            return "standard"
    return "verify_derived"


def project_prediction_v2(evaluation, prediction):
    if evaluation.prediction_path:
        prediction = pointer_value(prediction, evaluation.prediction_path)
    threshold = evaluation.prediction_threshold
    if threshold is not None:
        if not _is_number(prediction):
            raise ValueError("prediction_label_type")
        score = _Decimal(str(prediction))
        bound = _Decimal(str(threshold.value))
        positive = {
            "ge": score >= bound,
            "gt": score > bound,
            "le": score <= bound,
            "lt": score < bound,
        }[threshold.operator]
        return evaluation.positive_label if positive else evaluation.negative_label
    if evaluation.prediction_map:
        for entry in evaluation.prediction_map:
            if values_equal(prediction, entry.source):
                return entry.target
        raise ValueError("prediction_mapping_missing")
    return prediction


def _kind(value):
    return "number" if type(value) in {int, float} else type(value)


def _class_key(value, v2):
    from .contracts import canonical

    if v2 and _is_number(value):
        number = _Decimal(str(value)).normalize()
        if number == number.to_integral_value():
            return canonical(int(number))
        return canonical(float(number))
    return canonical(value)


def _empty(value, evaluation):
    return evaluation.empty_values == "equivalent" and (value is None or value == "")


def _offset_slice(text, start, end, unit):
    if not (isinstance(start, int) and isinstance(end, int)) or isinstance(start, bool):
        raise ValueError("invalid_span")
    if isinstance(end, bool) or start < 0 or end < start:
        raise ValueError("invalid_span")
    if unit == "utf16":
        encoded = text.encode("utf-16-le")
        if 2 * end > len(encoded):
            raise ValueError("invalid_span")
        try:
            return encoded[2 * start : 2 * end].decode("utf-16-le")
        except UnicodeDecodeError as exc:
            raise ValueError("invalid_span") from exc
    if end > len(text):
        raise ValueError("invalid_span")
    return text[start:end]


def span_source(evaluation, inputs):
    """Resolve only the declared source for the metric's own output path."""
    path = evaluation.span_source_path
    checks = {
        check.source_path
        for check in evaluation.checks
        if check.kind == "spans"
        and (check.path or "") == (evaluation.prediction_path or "")
        and check.source_path is not None
    }
    if len(checks) > 1 or (path is not None and checks and checks != {path}):
        raise ValueError("ambiguous_span_source")
    if path is None:
        path = next(iter(checks), None)
    if path is None:
        raise ValueError("span_source_required")
    try:
        source = pointer_value(inputs, path)
    except ValueError:
        raise ValueError("span_source_unavailable") from None
    if not isinstance(source, str):
        raise ValueError("span_source_unavailable")
    return source


def _spans(evaluation, value, *, source_text=None, unit=None):
    if not isinstance(value, list):
        raise ValueError("prediction_label_type")
    result = []
    for item in value:
        if not isinstance(item, dict):
            raise ValueError("prediction_label_type")
        start = item.get(evaluation.span_start_field)
        end = item.get(evaluation.span_end_field)
        label = item.get(evaluation.span_label_field)
        if not isinstance(start, int) or not isinstance(end, int) or isinstance(start, bool):
            raise ValueError("invalid_span")
        if isinstance(end, bool) or start < 0 or end <= start:
            raise ValueError("invalid_span")
        if source_text is not None:
            text = _offset_slice(source_text, start, end, unit or evaluation.offset_unit)
            quoted = item.get("text")
            if quoted is not None and quoted != text:
                raise ValueError("ungrounded_span")
        result.append((start, end, canonical_label(label)))
    return result


def canonical_label(value):
    from .contracts import canonical

    return canonical(value)


def _span_matches(gold, predicted, mode):
    """One-to-one matching: exact identity, or largest overlap then earliest."""
    if mode == "exact":
        remaining = list(gold)
        matched = 0
        for span in predicted:
            if span in remaining:
                remaining.remove(span)
                matched += 1
        return matched
    pairs = []
    for gi, (gs, ge, gl) in enumerate(gold):
        for pi, (ps, pe, pl) in enumerate(predicted):
            overlap = min(ge, pe) - max(gs, ps)
            if gl == pl and overlap > 0:
                pairs.append((-overlap, gs, ps, gi, pi))
    used_g, used_p, matched = set(), set(), 0
    for _, _, _, gi, pi in sorted(pairs):
        if gi not in used_g and pi not in used_p:
            used_g.add(gi)
            used_p.add(pi)
            matched += 1
    return matched


def _char_coverage(gold, predicted):
    gold_chars = {(i, label) for s, e, label in gold for i in range(s, e)}
    predicted_chars = {(i, label) for s, e, label in predicted for i in range(s, e)}
    gold_positions = {i for i, _ in gold_chars}
    predicted_positions = {i for i, _ in predicted_chars}
    return (
        len(gold_chars & predicted_chars),
        len(gold_chars),
        len(predicted_positions - gold_positions),
        len(predicted_positions),
    )


def _record_key(evaluation, record, v2):
    if evaluation.record_key:
        return semantic_key([pointer_value(record, p, default=None) for p in evaluation.record_key])
    return semantic_key(record) if v2 else canonical_label(record)


def _record_fields(evaluation, gold):
    if evaluation.fields:
        return list(evaluation.fields)
    names = set()
    for record in gold:
        if isinstance(record, dict):
            names.update("/" + key.replace("~", "~0").replace("/", "~1") for key in record)
    return sorted(names)


def _row_stats(
    evaluation, prediction, label, weight, value, *, v2, source_text=None, semantics=None
):
    """Return (stats, verdict, extras) for one valid prediction, or raise ValueError."""
    spec = metric_spec(evaluation.metric)
    w = _Decimal(str(weight))
    decimal_strings = False
    if spec.family == "exact":
        equal = values_equal(prediction, label, v2=v2)
        return {"m": w if equal else _Decimal(0), "t": w}, equal, {}
    if spec.family == "binary":
        positive = evaluation.positive_label
        if explicit_binary_classes(evaluation, semantics=semantics):
            if not _binary_member(evaluation, prediction) or not _binary_member(evaluation, label):
                raise ValueError("prediction_label_outside_classes")
        elif _kind(prediction) != _kind(positive) or _kind(label) != _kind(positive):
            raise ValueError("prediction_label_type")
        values_equal(prediction, label, v2=v2)
        predicted = values_equal(prediction, positive, v2=v2)
        expected = values_equal(label, positive, v2=v2)
        stats = {
            "tp": w if predicted and expected else _Decimal(0),
            "fp": w if predicted and not expected else _Decimal(0),
            "fn": w if expected and not predicted else _Decimal(0),
            "tn": w if not predicted and not expected else _Decimal(0),
            "m": w if predicted == expected else _Decimal(0),
            "t": w,
        }
        if expected and value is not None:
            amount = _Decimal(str(value))
            stats["tv"] = w * amount
            stats["cv"] = w * amount if predicted else _Decimal(0)
        return stats, predicted == expected, {}
    if spec.family == "numeric":
        if not _is_number(prediction) or not _is_number(label):
            raise ValueError("prediction_label_type")
        error = _Decimal(str(prediction)) - _Decimal(str(label))
        absolute = abs(error)
        # Tolerance is additive: absolute + relative * |label| (label 0 needs 0).
        tolerance = _Decimal(str(evaluation.absolute_tolerance or 0)) + _Decimal(
            str(evaluation.relative_tolerance or 0)
        ) * abs(_Decimal(str(label)))
        within = absolute <= tolerance
        return (
            {
                "m": w if within else _Decimal(0),
                "t": w,
                "ae": w * absolute,
                "e": w * error,
            },
            within,
            {"absolute_error": absolute},
        )
    if spec.family == "class":
        if type(prediction) not in {str, int, bool} or type(label) not in {str, int, bool}:
            raise ValueError("prediction_label_type")
        p, g = _class_key(prediction, v2), _class_key(label, v2)
        stats = {"m": w if p == g else _Decimal(0), "t": w}
        if p == g:
            stats[f"{g}|tp"] = w
        else:
            stats[f"{p}|fp"] = w
            stats[f"{g}|fn"] = w
        return stats, p == g, {"class_keys": {p: prediction, g: label}}
    if spec.family == "set":
        if not isinstance(prediction, list) or not isinstance(label, list):
            raise ValueError("prediction_label_type")
        if any(isinstance(v, dict | list) for v in [*prediction, *label]):
            raise ValueError("prediction_label_type")
        predicted = [semantic_key(v) for v in prediction]
        gold = {semantic_key(v) for v in label}
        unique = set(predicted)
        stats = {
            "tp": w * len(unique & gold),
            "fp": w * len(unique - gold),
            "fn": w * len(gold - unique),
            "x": w if unique == gold else _Decimal(0),
            "t": w,
            "dup": w * (len(predicted) - len(unique)),
        }
        return stats, unique == gold, {}
    if spec.family == "object":
        if not isinstance(prediction, dict) or not isinstance(label, dict):
            raise ValueError("prediction_label_type")
        fields = evaluation.fields or sorted(
            "/" + key.replace("~", "~0").replace("/", "~1") for key in label
        )
        stats, correct_all = {"t": w}, True
        for field in fields:
            gold = pointer_value(label, field, default=_ABSENT)
            got = pointer_value(prediction, field, default=_ABSENT)
            if gold is _ABSENT and got is _ABSENT:
                correct = True
            elif _empty(None if gold is _ABSENT else gold, evaluation) and _empty(
                None if got is _ABSENT else got, evaluation
            ):
                correct = True
            elif gold is _ABSENT or got is _ABSENT:
                correct = False
            else:
                correct = values_equal(got, gold, v2=v2, decimal_strings=decimal_strings)
            stats[f"{field}|c"] = w if correct else _Decimal(0)
            stats[f"{field}|t"] = w
            correct_all = correct_all and correct
        stats["all"] = w if correct_all else _Decimal(0)
        return stats, correct_all, {}
    if spec.family == "records":
        if not isinstance(prediction, list) or not isinstance(label, list):
            raise ValueError("prediction_label_type")
        if any(not isinstance(r, dict) for r in [*prediction, *label]):
            raise ValueError("prediction_label_type")
        fields = _record_fields(evaluation, label)

        def projected(record):
            if not evaluation.fields:
                return semantic_key(record) if v2 else canonical_label(record)
            return semantic_key([pointer_value(record, f, default=None) for f in fields])

        stats = {"t": w}
        if evaluation.record_key:
            gold_by_key = {_record_key(evaluation, r, v2): r for r in label}
            seen, tp, fp = set(), 0, 0
            for record in prediction:
                key = _record_key(evaluation, record, v2)
                gold = gold_by_key.get(key)
                if gold is None or key in seen:
                    fp += 1
                    continue
                seen.add(key)
                if projected(record) == projected(gold):
                    tp += 1
                else:
                    fp += 1
                for field in fields:
                    if field in evaluation.record_key:
                        continue
                    a = pointer_value(record, field, default=None)
                    b = pointer_value(gold, field, default=None)
                    equal = values_equal(a, b, v2=v2) or (
                        _empty(a, evaluation) and _empty(b, evaluation)
                    )
                    stats[f"{field}|c"] = stats.get(f"{field}|c", _Decimal(0)) + (
                        w if equal else _Decimal(0)
                    )
                    stats[f"{field}|t"] = stats.get(f"{field}|t", _Decimal(0)) + w
            fn = len(label) - tp
        else:
            from collections import Counter

            gold = Counter(projected(r) for r in label)
            got = Counter(projected(r) for r in prediction)
            tp = sum((gold & got).values())
            fp = sum(got.values()) - tp
            fn = sum(gold.values()) - tp
        stats.update(tp=w * tp, fp=w * fp, fn=w * fn)
        return stats, fp == 0 and fn == 0, {}
    if spec.family == "spans":
        gold = _spans(evaluation, label)
        predicted = _spans(evaluation, prediction, source_text=source_text)
        tp = _span_matches(gold, predicted, evaluation.span_match)
        covered, gold_chars, over, predicted_chars = _char_coverage(gold, predicted)
        stats = {
            "tp": w * tp,
            "fp": w * (len(predicted) - tp),
            "fn": w * (len(gold) - tp),
            "gc": w * covered,
            "gt": w * gold_chars,
            "os": w * over,
            "ps": w * predicted_chars,
            "t": w,
        }
        return stats, tp == len(gold) == len(predicted), {}
    raise ValueError("task_metric_unsupported")


def _failure_stats(evaluation, label, weight, value, *, v2):
    """Primary-path failure: the row counts as wrong on every metric axis."""
    spec = metric_spec(evaluation.metric)
    w = _Decimal(str(weight))
    if spec.family in {"exact", "numeric"}:
        return {"t": w, "m": _Decimal(0)} | (
            {"unscorable": w} if evaluation.metric == "mean_absolute_error" else {}
        )
    if spec.family == "binary":
        expected = values_equal(label, evaluation.positive_label, v2=v2)
        stats = {"fn": w if expected else _Decimal(0), "fp": _Decimal(0) if expected else w}
        stats["t"] = w
        if expected and value is not None:
            stats["tv"] = w * _Decimal(str(value))
        return stats
    if spec.family == "class":
        return {"t": w, f"{_class_key(label, v2)}|fn": w}
    if spec.family == "set":
        count = len({semantic_key(v) for v in label}) if isinstance(label, list) else 0
        return {"t": w, "fn": w * count}
    if spec.family == "object":
        fields = evaluation.fields or (
            sorted("/" + k.replace("~", "~0").replace("/", "~1") for k in label)
            if isinstance(label, dict)
            else []
        )
        return {"t": w, **{f"{field}|t": w for field in fields}}
    if spec.family in {"records", "spans"}:
        return {"t": w, "fn": w * (len(label) if isinstance(label, list) else 0)}
    return {"t": w}


def _add(target, stats):
    for key, value in stats.items():
        target[key] = target.get(key, 0) + value


def _ratio(numerator, denominator):
    if not denominator:
        return None
    return numerator / denominator


def _f1(tp, fp, fn):
    denominator = 2 * tp + fp + fn
    return _ratio(2 * tp, denominator)


def metrics_from_stats(evaluation, stats, *, classes=None):
    """Exact-arithmetic metrics from summed statistics (Decimal or float)."""
    metric = evaluation.metric
    spec = metric_spec(metric)
    get = stats.get
    zero = 0
    result = {}
    if spec.family in {"exact", "binary", "numeric", "class"}:
        result["exact_match"] = _ratio(get("m", zero), get("t", zero))
    if spec.family == "binary":
        tp, fp, fn, tn = (get(k, zero) for k in ("tp", "fp", "fn", "tn"))
        result.update(
            precision=_ratio(tp, tp + fp),
            recall=_ratio(tp, tp + fn),
            binary_f1=_f1(tp, fp, fn),
            value_weighted_recall=_ratio(get("cv", zero), get("tv", zero)),
            false_positive_rate=_ratio(fp, fp + tn),
        )
    elif spec.family == "numeric":
        total = get("t", zero)
        result.update(
            within_tolerance=_ratio(get("m", zero), total),
            mean_absolute_error=None if get("unscorable", zero) else _ratio(get("ae", zero), total),
            bias=_ratio(get("e", zero), total),
        )
    elif spec.family == "class":
        keys = set()
        for key in stats:
            if "|" in key:
                keys.add(key.rsplit("|", 1)[0])
        if classes:
            keys |= {_class_key(value, True) for value in classes}
        per_class, scores = {}, []
        for key in sorted(keys):
            tp, fp, fn = (get(f"{key}|{k}", zero) for k in ("tp", "fp", "fn"))
            if not tp and not fp and not fn:
                per_class[key] = {"status": "unsupported"}
                continue
            f1 = _f1(tp, fp, fn)
            per_class[key] = {
                "precision": _ratio(tp, tp + fp),
                "recall": _ratio(tp, tp + fn),
                "f1": f1,
                "support": tp + fn,
            }
            scores.append(f1 if f1 is not None else 0)
        result["macro_f1"] = sum(scores) / len(scores) if scores else None
        result["per_class"] = per_class
    elif spec.family == "set":
        tp, fp, fn = (get(k, zero) for k in ("tp", "fp", "fn"))
        result.update(
            precision=_ratio(tp, tp + fp),
            recall=_ratio(tp, tp + fn),
            set_f1=_f1(tp, fp, fn),
            exact_set_rate=_ratio(get("x", zero), get("t", zero)),
            duplicate_predictions=get("dup", zero),
        )
    elif spec.family == "object":
        fields = sorted({key.rsplit("|", 1)[0] for key in stats if key.endswith("|t")})
        correct = sum((get(f"{f}|c", zero) for f in fields), zero)
        total = sum((get(f"{f}|t", zero) for f in fields), zero)
        result.update(
            field_accuracy=_ratio(correct, total),
            all_fields_rate=_ratio(get("all", zero), get("t", zero)),
            per_field={f: _ratio(get(f"{f}|c", zero), get(f"{f}|t", zero)) for f in fields},
        )
    elif spec.family == "records":
        tp, fp, fn = (get(k, zero) for k in ("tp", "fp", "fn"))
        fields = sorted({key.rsplit("|", 1)[0] for key in stats if key.endswith("|t")})
        result.update(
            precision=_ratio(tp, tp + fp),
            recall=_ratio(tp, tp + fn),
            record_f1=_f1(tp, fp, fn),
            per_field={f: _ratio(get(f"{f}|c", zero), get(f"{f}|t", zero)) for f in fields},
        )
    elif spec.family == "spans":
        tp, fp, fn = (get(k, zero) for k in ("tp", "fp", "fn"))
        result.update(
            precision=_ratio(tp, tp + fp),
            recall=_ratio(tp, tp + fn),
            span_f1=_f1(tp, fp, fn),
            char_coverage={
                "gold_character_recall": _ratio(get("gc", zero), get("gt", zero)),
                "over_selected_characters": get("os", zero),
                "over_selected_rate": _ratio(get("os", zero), get("ps", zero)),
            },
        )
    return result


def _to_json(value, overflow):
    if isinstance(value, dict):
        return {k: _to_json(v, overflow) for k, v in value.items()}
    if isinstance(value, _Decimal):
        number = float(value)
        if not _math.isfinite(number):
            overflow.append(True)
            return None
        return number
    if isinstance(value, float) and not _math.isfinite(value):
        overflow.append(True)
        return None
    return value


def objective_utility(task_evaluation):
    """Higher-is-better ranking value for any task-evaluation payload."""
    if not task_evaluation:
        return None
    if task_evaluation.get("version") == TASK_EVALUATION_V2 or "objective_utility" in (
        task_evaluation
    ):
        return task_evaluation.get("objective_utility")
    return task_evaluation.get("objective_score")


def ranking_quality(task_evaluation):
    """Selection-v2 ranking value: primary-path utility, never with thin support."""
    if not task_evaluation:
        return None
    if "primary_utility" not in task_evaluation:
        return objective_utility(task_evaluation)
    # Training cohorts are never ranked for nomination, so the D4 support minimum
    # applies only to development and confirmation evidence.
    if (
        task_evaluation.get("role") in {"development", "confirmation"}
        and (task_evaluation.get("support") or {}).get("status") == "insufficient_support"
    ):
        return None
    if not task_evaluation.get("comparable", task_evaluation.get("complete")):
        return None
    return task_evaluation.get("primary_utility")


def _utility(evaluation, value):
    if value is None:
        return None
    return -value if metric_spec(evaluation.metric).direction == "lower" else value


def _definition_v2(evaluation):
    return digest({"version": TASK_EVALUATION_V2, **evaluation.metric_parameters()})


def _definition_v3(evaluation):
    return digest({"version": TASK_EVALUATION_V3, **evaluation.metric_parameters()})


def _definition_v1(evaluation):
    return digest(
        {
            k: evaluation.model_dump().get(k)
            for k in ("metric", "positive_label", "prediction_path", "prediction_map")
        }
    )


def _evaluate_task_v2(
    evaluation, observations, *, cohort, role, v2, selection, classes, semantics=None
):
    coverage = {
        "total": len(observations),
        "scored": 0,
        "execution_failures": 0,
        "invalid_predictions": 0,
        "missing_labels": 0,
        "unresolved": 0,
        **({"fallback": 0} if selection else {}),
    }
    valid_stats, primary_stats, groups = {}, {}, {}
    positives, negatives = 0, 0
    positive_groups = set()
    max_error = None
    binary = metric_spec(evaluation.metric).family == "binary"
    for index, row in enumerate(observations):
        weight = row.get("weight", 1)
        if (
            isinstance(weight, bool)
            or not isinstance(weight, int | float)
            or not _math.isfinite(weight)
            or weight <= 0
        ):
            raise ValueError("invalid_example_weight")
        value = row.get("value")
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not _math.isfinite(value)
            or value < 0
        ):
            raise ValueError("invalid_example_value")
        if "label" not in row:
            coverage["missing_labels"] += 1
            continue
        group = row.get("group") or row.get("input") or f"row:{index}"
        label = row["label"]
        if explicit_binary_classes(evaluation, semantics=semantics) and not _binary_member(
            evaluation, label
        ):
            # Invalid gold cannot become negative support or a false-positive penalty.
            coverage["missing_labels"] += 1
            continue
        if binary:
            if values_equal(label, evaluation.positive_label, v2=v2):
                positives += 1
                positive_groups.add(group)
            else:
                negatives += 1
        status = row.get("status")
        failed = None
        if status == "execution_failure" or row.get("execution_failure"):
            coverage["execution_failures"] += 1
            failed = "execution_failure"
        elif status == "invalid_prediction":
            coverage["invalid_predictions"] += 1
            failed = "invalid_prediction"
        elif status in {"unresolved", "not_measured"} or "prediction" not in row:
            coverage["unresolved"] += 1
            continue
        elif evaluation.metric == "value_weighted_recall" and value is None:
            coverage["missing_labels"] += 1
            continue
        stats = None
        if failed is None:
            try:
                prediction = (
                    project_prediction_v2(evaluation, row["prediction"])
                    if v2
                    else project_prediction(evaluation, row["prediction"])
                )
                stats, _, extras = _row_stats(
                    evaluation,
                    prediction,
                    label,
                    weight,
                    value,
                    v2=v2,
                    source_text=row.get("source_text"),
                    semantics=semantics,
                )
            except (ValueError, TypeError, _InvalidOperation):
                coverage["invalid_predictions"] += 1
                failed = "invalid_prediction"
            else:
                coverage["scored"] += 1
                _add(valid_stats, stats)
                if "absolute_error" in extras:
                    max_error = max(max_error or 0, extras["absolute_error"])
        if selection and failed is None and row.get("fallback"):
            # E02: a fallback answer is the original workflow's, not the candidate's.
            coverage["fallback"] += 1
            failed = "fallback"
        group_stats = groups.setdefault(group, {})
        if failed is not None:
            failure = _failure_stats(evaluation, label, weight, value, v2=v2)
            _add(primary_stats, failure)
            _add(group_stats, failure)
        else:
            _add(primary_stats, stats)
            _add(group_stats, stats)
    overflow = []
    standard = metrics_from_stats(evaluation, valid_stats, classes=classes)
    if max_error is not None:
        standard["max_error"] = max_error
    metrics = _to_json(standard, overflow)
    objective_value = metrics.get(evaluation.metric)
    spec = metric_spec(evaluation.metric)
    complete = bool(observations) and coverage["scored"] == coverage["total"]
    result = {
        "version": TASK_EVALUATION_V3
        if semantics == STRICT_BINARY_SEMANTICS
        else TASK_EVALUATION_V2
        if v2
        else "task-evaluation-v1",
        "source": "labeled_outcomes",
        "metric_definition": _definition_v3(evaluation)
        if semantics == STRICT_BINARY_SEMANTICS
        else _definition_v2(evaluation)
        if v2
        else _definition_v1(evaluation),
        "cohort": cohort,
        "role": role,
        "metrics": {
            k: v for k, v in metrics.items() if k not in {"per_class", "per_field", "char_coverage"}
        },
        "objective_score": objective_value,
        "complete": complete,
        "coverage": coverage,
        "interval_status": "unavailable",
    }
    for key in ("per_class", "per_field", "char_coverage"):
        if key in metrics:
            result[key] = metrics[key]
    if v2:
        result["objective"] = {
            "metric": evaluation.metric,
            "value": objective_value,
            "direction": spec.direction,
        }
        result["objective_utility"] = _utility(evaluation, objective_value)
    if overflow:
        result["numeric_status"] = "numeric_overflow"
    if selection:
        primary = _to_json(metrics_from_stats(evaluation, primary_stats, classes=classes), [])
        result["primary_metrics"] = {
            k: v for k, v in primary.items() if k not in {"per_class", "per_field", "char_coverage"}
        }
        result["primary_objective"] = primary.get(evaluation.metric)
        result["primary_utility"] = _utility(evaluation, primary.get(evaluation.metric))
        # Comparable: every scheduled labeled row has a terminal outcome. Failures
        # count as wrong answers instead of shrinking the cohort (E01/E02/R05).
        result["comparable"] = (
            bool(observations) and not coverage["unresolved"] and not coverage["missing_labels"]
        )
        support = {"examples": len(observations), "groups": len(groups)}
        sufficient = len(groups) >= MIN_GROUPS
        if binary:
            support.update(
                positive_labels=positives,
                negative_labels=negatives,
                positive_groups=len(positive_groups),
            )
            sufficient = sufficient and positives >= MIN_POSITIVE_LABELS
        if result["primary_objective"] is None:
            sufficient = False
        support["status"] = "sufficient" if sufficient else "insufficient_support"
        result["support"] = support
        result["group_stats"] = {
            str(group): {k: float(v) for k, v in stats.items()} for group, stats in groups.items()
        }
        if classes:
            result["classes"] = [_class_key(c, v2) for c in classes]
    return result


def example_verdict(evaluation, prediction, label, *, v2=True, source_text=None, semantics=None):
    """Per-example pass/fail under the metric's own rule; ``None`` when invalid."""
    try:
        projected = (
            project_prediction_v2(evaluation, prediction)
            if v2
            else project_prediction(evaluation, prediction)
        )
        _, verdict, extras = _row_stats(
            evaluation,
            projected,
            label,
            1,
            None,
            v2=v2,
            source_text=source_text,
            semantics=semantics,
        )
    except (ValueError, TypeError, _InvalidOperation):
        return None, {}
    return bool(verdict), extras


# ------------------------------------------------------------ bootstrap


def _seed_value(seed):
    return int(digest({"bootstrap_seed": str(seed)})[:8], 16)


def _objective_from_flat(evaluation, stats, classes=None):
    value = metrics_from_stats(evaluation, stats, classes=classes).get(evaluation.metric)
    if value is None:
        return None
    value = float(value)
    return _utility(evaluation, value) if _math.isfinite(value) else None


def paired_bootstrap(
    evaluation,
    left_groups,
    right_groups=None,
    *,
    seed,
    draws=BOOTSTRAP_DRAWS,
    classes=None,
    right_evaluation=None,
    alpha=1 - CONFIDENCE,
):
    """Seeded group-clustered bootstrap of utility (or left-minus-right utility).

    Both sides resample the same groups, so the difference is paired. Returns
    ``{"lower", "upper", "estimate", "undefined"}`` with one-sided 95% bounds, or
    ``None`` when the groups differ or there are none.
    """
    import numpy as np

    groups = sorted(left_groups)
    if not groups or (right_groups is not None and sorted(right_groups) != groups):
        return None
    keys = sorted(
        {k for g in groups for k in left_groups[g]}
        | ({k for g in groups for k in right_groups[g]} if right_groups is not None else set())
    )
    index = {k: i for i, k in enumerate(keys)}

    def matrix(stats_by_group):
        values = np.zeros((len(groups), len(keys)))
        for row, group in enumerate(groups):
            for key, value in stats_by_group[group].items():
                values[row, index[key]] = value
        return values

    left = matrix(left_groups)
    right = matrix(right_groups) if right_groups is not None else None
    rng = np.random.default_rng(_seed_value(seed))
    picks = rng.integers(0, len(groups), size=(draws, len(groups)))
    counts = np.stack([np.bincount(row, minlength=len(groups)) for row in picks])
    left_sums = counts @ left
    right_sums = counts @ right if right is not None else None
    other = right_evaluation or evaluation

    def estimate(sums, metric_evaluation):
        return _objective_from_flat(
            metric_evaluation, {k: float(sums[i]) for k, i in index.items()}, classes
        )

    values, undefined = [], 0
    for draw in range(draws):
        a = estimate(left_sums[draw], evaluation)
        if right_sums is not None:
            b = estimate(right_sums[draw], other)
            if a is None or b is None:
                undefined += 1
                continue
            values.append(a - b)
        elif a is None:
            undefined += 1
        else:
            values.append(a)
    point_left = estimate(left.sum(axis=0), evaluation)
    point = point_left
    if right is not None:
        point_right = estimate(right.sum(axis=0), other)
        point = (
            point_left - point_right if point_left is not None and point_right is not None else None
        )
    if not values or undefined > (1 - CONFIDENCE) * draws:
        return {"lower": None, "upper": None, "estimate": point, "undefined": undefined}
    values.sort()
    lower = values[max(0, int(_math.floor(alpha * len(values))))]
    upper = values[min(len(values) - 1, int(_math.ceil((1 - alpha) * len(values))) - 1)]
    return {
        "lower": lower,
        "upper": upper,
        "estimate": point,
        "undefined": undefined,
        "draws": draws,
        "level": 1 - alpha,
        "method": "paired_group_bootstrap" if right is not None else "group_bootstrap",
    }


def metric_bootstrap(
    evaluation,
    groups,
    metric,
    *,
    seed,
    draws=BOOTSTRAP_DRAWS,
    classes=None,
    alpha=1 - CONFIDENCE,
):
    """Seeded group-clustered bootstrap of one reported metric (constraint-bounds-v1).

    Unlike ``paired_bootstrap`` this scores ``metric`` itself (for example
    ``false_positive_rate``), not the objective's utility. ``evaluation`` only
    selects the metric family. Returns one-sided ``lower``/``upper`` bounds at
    ``1 - alpha`` or ``None`` bounds when too many draws are undefined; ``None``
    when there are no groups. Zero observed events bound at zero (a known limit).
    """
    import numpy as np

    names = sorted(groups or {})
    if not names:
        return None
    keys = sorted({k for g in names for k in groups[g]})
    index = {k: i for i, k in enumerate(keys)}
    values = np.zeros((len(names), len(keys)))
    for row, name in enumerate(names):
        for key, value in groups[name].items():
            values[row, index[key]] = value

    def score(sums):
        value = metrics_from_stats(
            evaluation, {k: float(sums[i]) for k, i in index.items()}, classes=classes
        ).get(metric)
        if value is None:
            return None
        value = float(value)
        return value if _math.isfinite(value) else None

    rng = np.random.default_rng(_seed_value(seed))
    picks = rng.integers(0, len(names), size=(draws, len(names)))
    counts = np.stack([np.bincount(row, minlength=len(names)) for row in picks])
    sampled, undefined = [], 0
    for sums in counts @ values:
        value = score(sums)
        if value is None:
            undefined += 1
        else:
            sampled.append(value)
    point = score(values.sum(axis=0))
    if not sampled or undefined > (1 - CONFIDENCE) * draws:
        return {"lower": None, "upper": None, "estimate": point, "undefined": undefined}
    sampled.sort()
    return {
        "lower": sampled[max(0, int(_math.floor(alpha * len(sampled))))],
        "upper": sampled[min(len(sampled) - 1, int(_math.ceil((1 - alpha) * len(sampled))) - 1)],
        "estimate": point,
        "undefined": undefined,
        "draws": draws,
        "level": 1 - alpha,
        "method": "group_bootstrap",
    }


def mixture_groups(baselines, rates):
    """Route-rate mixture of baseline group statistics (no provider calls)."""
    groups = set.intersection(*(set(stats) for stats in baselines))
    result = {}
    for group in groups:
        combined = {}
        for stats, rate in zip(baselines, rates, strict=True):
            for key, value in stats[group].items():
                combined[key] = combined.get(key, 0.0) + rate * value
        result[group] = combined
    return result

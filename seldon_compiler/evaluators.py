"""Whole-output agreement; no model judge may weaken the frozen schema."""

from collections import Counter
from decimal import Decimal
from math import sqrt

from .contracts import canonical


def normalized(value):
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return (type(value).__name__, value)
    if isinstance(value, (int, float)):
        return ("number", Decimal(str(value)).normalize())
    if isinstance(value, list):
        return tuple(normalized(v) for v in value)
    if isinstance(value, dict):
        return tuple(sorted((k, normalized(v)) for k, v in value.items()))
    raise ValueError("unsupported_evaluator_value")


def evaluate(kind, actual, expected, *, semantics=None):
    if semantics in {"evaluation-semantics-v2", "evaluation-semantics-v3"}:
        return evaluate_v2(kind, actual, expected)
    if kind == "exact":
        return float(canonical(actual) == canonical(expected))
    if kind == "decimal":
        return float(normalized(actual) == normalized(expected))
    if kind == "records":
        # Sorting fields independently would destroy employment associations.
        if isinstance(actual, list) and isinstance(expected, list):
            return float(Counter(map(canonical, actual)) == Counter(map(canonical, expected)))
        if (
            isinstance(actual, dict)
            and isinstance(expected, dict)
            and actual.keys() == expected.keys()
        ):
            return float(all(evaluate("records", actual[k], expected[k]) for k in actual))
        return evaluate("exact", actual, expected)
    raise ValueError("unsupported_evaluator")


def evaluate_v2(kind, actual, expected):
    """Value equality (3 == 3.0); ``decimal`` also equates plain decimal strings."""
    from .task_metrics import semantic_key

    decimal = kind == "decimal"

    def key(value):
        return semantic_key(value, decimal_strings=decimal)

    if kind in {"exact", "decimal"}:
        return float(key(actual) == key(expected))
    if kind == "records":
        if isinstance(actual, list) and isinstance(expected, list):
            return float(Counter(map(key, actual)) == Counter(map(key, expected)))
        if (
            isinstance(actual, dict)
            and isinstance(expected, dict)
            and actual.keys() == expected.keys()
        ):
            return float(all(evaluate_v2("records", actual[k], expected[k]) for k in actual))
        return evaluate_v2("exact", actual, expected)
    raise ValueError("unsupported_evaluator")


def lower_bound(group_scores):
    """Conservative Wilson lower bound on all-correct independent scenario groups."""
    if not group_scores:
        return None
    n = len(group_scores)
    p = sum(s == 1 for s in group_scores) / n
    z = 1.96
    return (p + z * z / (2 * n) - z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)

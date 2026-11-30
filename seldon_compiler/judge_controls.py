"""Label-anchored judge controls (evaluation-semantics-v2, AC-J01).

Repeatability calibration shows that a judge agrees with itself, not that it can
tell a right answer from a wrong one. Customer examples with an authoritative
expected answer give both controls for free:

- known-good: the expected output itself, which a reliable judge passes;
- known-bad: one deterministic, schema-valid perturbation of it, which a
  reliable judge fails.

The judge sees neither the expected answer nor the label: controls are judged
``semantic_only`` with saved expectations withheld, exactly as the judge sees
an unlabeled search input. Confirmation-role examples never enter controls.

Thresholds are frozen in optimizer-correctness-v6 (judge-controls-v1).
"""

from __future__ import annotations

import copy

from jsonschema import Draft202012Validator

from .contracts import canonical

JUDGE_CONTROLS_VERSION = "judge-controls-v1"
CONTROL_LIMIT = 20
MINIMUM_CONTROLS = 10
MINIMUM_RATE = 0.9
# Recursion bound for perturbation search over nested outputs.
_DEPTH = 16


def control_pairs(spec, seed):
    """Up to 20 ``(input, expected)`` pairs from training and development roles."""
    evaluation = getattr(spec, "evaluation", None)
    if evaluation is None or evaluation.expected_role != "authoritative":
        return []
    labeled = [e for e in evaluation.examples if "expected" in e.model_fields_set]
    if not labeled:
        return []
    from .task_metrics import _group, assign_roles

    roles = assign_roles(labeled, seed)["roles"]
    pairs = [(e.input, e.expected) for e in labeled if roles[_group(e)] != "confirmation"]
    return pairs[:CONTROL_LIMIT]


def _kind(schema):
    kind = schema.get("type")
    if isinstance(kind, list):
        kinds = [k for k in kind if k != "null"]
        kind = kinds[0] if len(kinds) == 1 else None
    return kind


def _candidates(value, schema, path=(), required=False, depth=0):
    """Yield ``(path, replacement)`` single-edit perturbations in document order."""
    if depth > _DEPTH or not isinstance(schema, dict):
        return
    allowed = schema.get("enum")
    keys = [canonical(a) for a in allowed] if isinstance(allowed, list) else []
    if len(keys) > 1 and canonical(value) in keys:
        # Next allowed value, cyclically; compared canonically so 1 != True.
        yield path, allowed[(keys.index(canonical(value)) + 1) % len(allowed)]
        return
    kind = _kind(schema)
    if isinstance(value, bool):
        if kind == "boolean":
            yield path, not value
        return
    if isinstance(value, int) and kind == "integer":
        yield path, value + 1
        return
    if isinstance(value, int | float) and kind in {"number", "integer"}:
        yield path, value * 1.1 + 1
        return
    if isinstance(value, dict):
        properties = schema.get("properties") or {}
        needed = set(schema.get("required") or [])
        for key in [*properties, *sorted(set(value) - set(properties))]:
            if key in value:
                yield from _candidates(
                    value[key], properties.get(key, {}), (*path, key), key in needed, depth + 1
                )
        return
    if isinstance(value, list):
        if required and value:
            yield path, value[:-1]
        items = schema.get("items") or {}
        for index, item in enumerate(value):
            yield from _candidates(item, items, (*path, index), False, depth + 1)


def _replace(document, path, replacement):
    if not path:
        return replacement
    document = copy.deepcopy(document)
    target = document
    for token in path[:-1]:
        target = target[token]
    target[path[-1]] = replacement
    return document


def perturb(expected, schema):
    """The first schema-valid single-edit perturbation, or None.

    Integer +1; number x1.1+1; enum to the next allowed value; boolean negated;
    the last item of a required array dropped. Perturbations that fail the
    output schema are skipped.
    """
    validator = Draft202012Validator(schema or {})
    for path, replacement in _candidates(expected, schema or {}):
        changed = _replace(expected, path, replacement)
        if canonical(changed) != canonical(expected) and validator.is_valid(changed):
            return changed
    return None


def control_calls(spec, seed):
    """Judge calls the controls can dispatch; priced in the quote."""
    pairs = control_pairs(spec, seed)
    bad = sum(perturb(expected, spec.output_schema) is not None for _, expected in pairs)
    return len(pairs) + min(bad, CONTROL_LIMIT)


def _rate(count, total):
    return count / total if total else None


def summarize(good, bad):
    """``good``/``bad`` are lists of judge verdicts (True pass, False fail, None unresolved)."""
    good_n, bad_n = len(good), len(bad)
    good_rate = _rate(sum(v is True for v in good), good_n)
    bad_rate = _rate(sum(v is False for v in bad), bad_n)
    unreliable = any(
        n >= MINIMUM_CONTROLS and rate < MINIMUM_RATE
        for n, rate in ((good_n, good_rate), (bad_n, bad_rate))
    )
    status = (
        "unreliable"
        if unreliable
        else "insufficient"
        if min(good_n, bad_n) < MINIMUM_CONTROLS
        else "reliable"
    )
    return {
        "version": JUDGE_CONTROLS_VERSION,
        "status": status,
        "known_good": {
            "n": good_n,
            "passed": sum(v is True for v in good),
            "unresolved": sum(v is None for v in good),
            "pass_rate": good_rate,
        },
        "known_bad": {
            "n": bad_n,
            "failed": sum(v is False for v in bad),
            "unresolved": sum(v is None for v in bad),
            "fail_rate": bad_rate,
        },
        "thresholds": {"minimum_rate": MINIMUM_RATE, "minimum_n": MINIMUM_CONTROLS},
    }


async def _run_controls(scorer, pairs, *, assess, unresolved):
    """Judge every control once; unresolved judgments count against reliability."""

    async def verdict(inputs, output, replicate):
        try:
            result = await assess(
                scorer,
                inputs,
                output,
                semantic_only=True,
                withhold_expected=True,
                replicate=replicate,
            )
        except ValueError as exc:
            if not unresolved(exc):
                raise
            return None
        return bool(result["passed"])

    good, bad = [], []
    for index, (inputs, expected) in enumerate(pairs[:CONTROL_LIMIT]):
        good.append(await verdict(inputs, expected, f"control:{index}:known_good"))
    perturbed = [
        (index, inputs, changed)
        for index, (inputs, expected) in enumerate(pairs[:CONTROL_LIMIT])
        if (changed := perturb(expected, scorer.spec.output_schema)) is not None
    ]
    for index, inputs, changed in perturbed[:CONTROL_LIMIT]:
        bad.append(await verdict(inputs, changed, f"control:{index}:known_bad"))
    return summarize(good, bad)


async def run_controls(scorer, pairs):
    """Only judgment defects count as unresolved; budgets and provider failures propagate."""
    from .assessment import JudgmentError

    async def assess(_, *args, **kwargs):
        return await scorer._assess(*args, **kwargs)

    return await _run_controls(
        scorer, pairs, assess=assess, unresolved=lambda exc: isinstance(exc, JudgmentError)
    )

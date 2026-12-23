"""dataset-v7: a small synthetic dataset that almost always completes.

Earlier versions generated 280 inputs, asked a model to delete semantic duplicates
and failed the run when fewer than the target survived. Live studies showed that
the duplicate audit removed about half of every dataset, so most runs failed
(dataset-v6: 1 of 20). This version keeps only the deterministic steps:

1. Generate about 120 inputs (60 for long or structured inputs). Each row carries
   a one-line scenario, and later batches see the earlier lines, so the model can
   avoid repeating itself instead of a later step deleting repeats.
2. Drop malformed rows and exact or normalized duplicates. No model judges
   duplicates.
3. Use whatever exists. Splits shrink in proportion to the inputs produced; the run
   fails only when there are fewer inputs than nonempty splits.

The report states the actual sample sizes, so a short dataset reads as a less
certain report, not a failed run.
"""

import asyncio
import math
import random
from collections import Counter

from seldon_runtime.output_budget import assumed_token_count

from .contracts import digest
from .generation_planning import (
    FAMILIES,
    SCENARIO_CONTEXT_VERSION,
    request,
    scenario_line,
    settled_truncation,
    validate,
)

VERSION = "dataset-v7"
SAMPLING_VERSION = "simple-dataset-v1"
PLAN_VERSION = SCENARIO_CONTEXT_VERSION
# (train, development, selection, calibration, final), as in every other layout.
STANDARD_SIZES = (60, 20, 0, 0, 40)
# Long documents, nested records and multi-call workflows cost more per input.
COMPACT_SIZES = (30, 10, 0, 0, 20)
COMPACT_INPUT_TOKENS = 1000
# Below this many final inputs the report cannot separate quality differences.
COMPARISON_FLOOR = 20
CRITICAL_FAMILIES = frozenset({"conflicting"})


def compact(spec):
    return (
        len(spec.calls) > 1
        or any(isinstance(value, (dict, list)) for value in spec.inputs.values())
        or assumed_token_count(spec.inputs) > COMPACT_INPUT_TOKENS
    )


def target_sizes(spec):
    return COMPACT_SIZES if compact(spec) else STANDARD_SIZES


def minimum_rows(sizes):
    """One row for every split that the layout uses."""
    return sum(1 for size in sizes if size)


def sampling(sizes):
    """The frozen quote contract; the worker recomputes and compares it."""
    sizes = [int(size) for size in sizes]
    return {
        "version": SAMPLING_VERSION,
        "target_sizes": sizes,
        "minimum_sizes": [1 if size else 0 for size in sizes],
        "max_generated_rows": 2 * sum(sizes),
    }


def scaled_sizes(sizes, available):
    """Shrink every used split in proportion; each keeps at least one row."""
    sizes = tuple(sizes)
    if (
        len(sizes) != 5
        or any(type(size) is not int or size < 0 for size in sizes)
        or type(available) is not int
    ):
        raise ValueError("insufficient_evidence")
    total = sum(sizes)
    if available >= total:
        return sizes
    if available < minimum_rows(sizes):
        raise ValueError("insufficient_evidence")
    shares = [size * available / total for size in sizes]
    result = [
        max(1, math.floor(share)) if size else 0 for size, share in zip(sizes, shares, strict=True)
    ]
    while sum(result) > available:
        # Only possible after the one-row floor; take from the largest split.
        index = max((i for i, n in enumerate(result) if n > 1), key=lambda i: (result[i], -i))
        result[index] -= 1
    while sum(result) < available:
        index = max(
            (i for i, size in enumerate(sizes) if size),
            key=lambda i: (shares[i] - result[i], -i),
        )
        result[index] += 1
    return tuple(result)


def split(rows, sizes, seed):
    """Shuffle, interleave families, then deal rows so every split gets the mix."""
    from .generation import distinct

    rows = list(rows)
    if len(distinct(rows, exact=True)) != len(rows):
        raise ValueError("insufficient_evidence")
    sizes = scaled_sizes(sizes, len(rows))
    pool = list(rows)
    random.Random(seed).shuffle(pool)
    families = {}
    for row in pool:
        families.setdefault(row.get("family"), []).append(row)
    ordered = []
    while any(families.values()):
        for members in families.values():
            if members:
                ordered.append(members.pop(0))
    result = [[] for _ in sizes]
    for row in ordered[: sum(sizes)]:
        index = min(
            (i for i, size in enumerate(sizes) if len(result[i]) < size),
            key=lambda i: (len(result[i]) / sizes[i], i),
        )
        result[index].append(row)
    return result


def _admit(spec, examples, count, policy, rejections):
    """Keep valid rows; a bad row never discards its batch."""
    from .generation import follows_input_contract
    from .input_admission import inspect_input

    admitted = []
    if len(examples) < count:
        rejections["$row:missing_generated_row"] += count - len(examples)
    for item in examples[:count]:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("input"), dict)
            or set(item["input"]) != set(spec.inputs)
            or item.get("family") not in FAMILIES
        ):
            rejections["$row:invalid_generated_row"] += 1
            continue
        failures = inspect_input(spec, item["input"], policy=policy) if policy else []
        if not failures and not follows_input_contract(spec, item["input"]):
            failures = [{"check_id": "$schema", "reason": "input_schema"}]
        if failures:
            # Count by the first failed check; never record source values.
            rejections[f"{failures[0]['check_id']}:{failures[0]['reason']}"] += 1
            continue
        admitted.append(
            {
                "input": item["input"],
                "family": item["family"],
                "scenario": scenario_line(item.get("scenario")),
            }
        )
    return admitted


async def generate(
    spec,
    total,
    transport,
    report,
    *,
    run_id,
    resolve_model,
    classify_failure,
    generation_plan,
    concurrency=4,
    excluded=(),
    excluded_identities=(),
    sampling_seed=None,
    minimum_total=None,
    task_proof_policy=None,
    input_admission_policy=None,
):
    """Await metered calls; at most 2x target inputs, stop when the target is met.

    Failures that leave no answer for a batch (malformed output, received refusals,
    transient provider errors) count and are replaced by new batches. Unknown
    dispatch, cancellation and coordinator yields stay fatal after sibling results
    are reported, so durable replay never resends an ambiguous call.
    """
    from .generation import MalformedBatch, input_identity
    from .input_admission import validate_policy as validate_input_policy
    from .task_proof import summary
    from .task_proof import validate_policy as validate_proof_policy

    validate(generation_plan, spec)
    if generation_plan["version"] != PLAN_VERSION:
        raise ValueError("generation_plan_invalid")
    best_effort = validate_proof_policy(task_proof_policy) is not None
    input_policy = validate_input_policy(input_admission_policy)
    minimum = 1 if minimum_total is None else minimum_total
    if type(total) is not int or total < 0 or type(minimum) is not int or minimum < 1:
        raise ValueError("dataset_policy_invalid")
    if total == 0:
        return []
    seed = run_id if sampling_seed is None else sampling_seed
    model = resolve_model()
    excluded_ids = {input_identity(r["input"]) for r in excluded} | set(excluded_identities)
    seen = set(excluded_ids)
    # Scenario lines steer later batches only; dataset rows keep the usual fields.
    rows, lines, rejections = [], [], Counter()
    attempts = batch = failures = refusals = truncation_replacements = 0
    batch_size = generation_plan["batch_size"]
    idle_waves = 0
    stop_reason = "target_met"

    async def call(number, count, scenarios, family_counts):
        payload = request(
            generation_plan,
            count=count,
            batch=number,
            seed=seed,
            family_counts=family_counts,
            scenarios=scenarios,
        )
        value = await transport.call(model, payload, operation=f"dataset:v7:generate:{number}")
        examples = value.get("examples") if isinstance(value, dict) else None
        if not isinstance(examples, list):
            raise MalformedBatch()
        return _admit(spec, examples, count, input_policy, rejections)

    while len(rows) < total:
        if idle_waves >= 2:
            stop_reason = "novelty_exhausted"
            break
        if attempts >= 2 * total:
            stop_reason = "generation_limit"
            break
        jobs = []
        for _ in range(max(1, min(concurrency, 4))):
            remaining = min(total - len(rows) - sum(n for _, n in jobs), 2 * total - attempts)
            if remaining <= 0:
                break
            count = min(batch_size, remaining)
            jobs.append((batch, count))
            attempts += count
            batch += 1
        scenarios = [line for line in lines if line]
        family_counts = dict(Counter(r["family"] for r in rows))
        results = await asyncio.gather(
            *(call(n, c, scenarios, family_counts) for n, c in jobs), return_exceptions=True
        )
        fatal, added, answered = None, 0, False
        for (number, requested), value in zip(jobs, results, strict=True):
            if isinstance(value, BaseException):
                if not isinstance(value, Exception):
                    fatal = fatal or value
                    continue
                disposition = (
                    "transient" if isinstance(value, MalformedBatch) else classify_failure(value)
                )
                if disposition == "fatal":
                    fatal = fatal or value
                    continue
                failures += 1
                refusals += int(disposition == "refusal")
                if getattr(value, "code", None) == "provider_output_truncated":
                    if requested == 1 and not settled_truncation(value):
                        fatal = fatal or ValueError("generation_input_too_large")
                    elif requested == 1:
                        truncation_replacements += 1
                    batch_size = max(1, min(batch_size, requested // 2))
                continue
            answered = True
            for index, row in enumerate(value):
                key = input_identity(row["input"])
                if key in seen or len(rows) >= total:
                    continue
                seen.add(key)
                added += 1
                lines.append(row["scenario"])
                rows.append(
                    {
                        "input": row["input"],
                        "family": row["family"],
                        "group": digest({"seed": str(seed), "batch": number, "row": index}),
                        "critical": row["family"] in CRITICAL_FAMILIES,
                    }
                )
        # Failed batches are bounded by the attempt ceiling; only answered waves
        # without a new input show that the generator has run out of situations.
        if added:
            idle_waves = 0
        elif answered:
            idle_waves += 1
        await report(
            {
                "stage": "generating",
                "examples": len(rows),
                "target": total,
                "generated_attempts": attempts,
                "generation_failures": failures,
                "generation_refusals": refusals,
                "generation_truncation_replacements": truncation_replacements,
                "generation_version": VERSION,
                "input_rejections": dict(rejections),
            }
        )
        if fatal is not None:
            raise fatal
    if best_effort:
        await report(
            {
                "examples": len(rows),
                "task_proof": summary(total, len(rows), stop_reason=stop_reason),
            }
        )
    else:
        await report(
            {
                "dataset_generation": {
                    "generation_version": VERSION,
                    "target_rows": total,
                    "minimum_rows": minimum,
                    "accepted_rows": len(rows),
                    "generated_rows": attempts,
                    "stop_reason": stop_reason,
                    "target_met": len(rows) == total,
                    "family_counts": dict(Counter(r["family"] for r in rows)),
                }
            }
        )
    if len(rows) < (1 if best_effort else minimum):
        raise ValueError("provider_refusal" if refusals and not rows else "insufficient_evidence")
    return rows

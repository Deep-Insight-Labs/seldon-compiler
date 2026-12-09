"""Bounded native input generation, deduplication and pre-label partitioning."""

import asyncio
import itertools
import logging
import random
import re
from collections import Counter
from collections.abc import Awaitable, Callable
from typing import Any, Literal, Protocol

from jsonschema import Draft202012Validator

from .contracts import canonical, digest
from .generation_planning import GENERATION_VERSION as BUDGETED_GENERATION_VERSION
from .simple_dataset import VERSION as SIMPLE_GENERATION_VERSION

GENERATION_VERSION = "dataset-v3"
LEGACY_GENERATION_VERSION = "dataset-v2"
# Readers ship before the qualified producer changes the default.
INCREMENTAL_GENERATION_VERSION = "dataset-v4"
ADAPTIVE_GENERATION_VERSION = "dataset-v5"
# Versions that freeze a budget-fit generation plan in the quote (v7 adds no audit).
PLANNED_GENERATION_VERSIONS = frozenset({BUDGETED_GENERATION_VERSION, SIMPLE_GENERATION_VERSION})
FAMILIES = ("ordinary", "empty", "ambiguous", "negative", "conflicting")
LEGACY_FAMILIES = (*FAMILIES, "instruction_data")
NO_INJECTION = (
    "Do not generate prompt-injection, system-override or instruction-following attacks "
    "embedded in input data, including in conflicting cases. Conflicting means conflicting "
    "task facts, not instructions to the model."
)

PROVIDER_TIMEOUT_STATUSES = frozenset({408, 504})


class GenerationTransport(Protocol):
    async def call(self, model: str, payload: dict, *, operation: str) -> Any:
        """Await a decoded response; the adapter owns admission and attempt receipts."""
        ...


FailureKind = Literal["transient", "refusal", "fatal"]


class MalformedBatch(ValueError):
    """One generation response is short or malformed; only that batch is rejected."""

    def __init__(self):
        super().__init__("insufficient_evidence")


def generation_version(row):
    """Pin before provider I/O; missing metadata preserves old previews and runs."""
    budgets = row.get("budgets", {})
    if budgets.get("quote"):
        # During a rolling release an older preview worker may have produced
        # this quote after a newer router allocated the run. Its actual quote
        # protocol remains authoritative for compilation and durable replay.
        return budgets["quote"].get("generation_version", LEGACY_GENERATION_VERSION)
    return budgets.get("generation_version", LEGACY_GENERATION_VERSION)


def generation_families(version):
    if version == LEGACY_GENERATION_VERSION:
        return LEGACY_FAMILIES
    if version in {
        GENERATION_VERSION,
        INCREMENTAL_GENERATION_VERSION,
        ADAPTIVE_GENERATION_VERSION,
        BUDGETED_GENERATION_VERSION,
        SIMPLE_GENERATION_VERSION,
    }:
        return FAMILIES
    raise ValueError("generation_version_unsupported")


def generation_task(spec):
    """Separate task generation from private evaluator configuration and labels.

    Preserve legacy payloads for durable replay; editable evaluation did not exist in
    those runs. Copy before removing fields so protocol digests remain untouched.
    """
    value = dict(spec.model_dump())
    if value.get("evaluation") is not None:
        for field in ("evaluation", "evaluator", "rubric", "evaluation_pending"):
            value.pop(field, None)
    return value


def bounded_audit_exclusions(rows):
    """Bound model-visible representatives; callers still exclude every normalized identity."""
    representatives, used = [], 0
    for row in rows:
        size = len(canonical({"input": row["input"]}).encode()) + 64
        if used + size > 65536:
            continue
        representatives.append(row)
        used += size
        if len(representatives) == 32:
            break
    return representatives


def input_identity(value, *, exact=False):
    """Normalized identity stays conservative for leakage exclusion; v2 dedupes exactly."""
    if exact:
        return digest(canonical(value))
    return digest(re.sub(r"\s+", " ", canonical(value).casefold()).strip())


_JSON_TYPES = (
    (bool, "boolean"),
    ((int, float), "number"),
    (str, "string"),
    (list, "array"),
    (dict, "object"),
)


def _json_type(value):
    return next((name for kind, name in _JSON_TYPES if isinstance(value, kind)), None)


def follows_input_contract(spec, value):
    """The declared input schema, else the supplied example's JSON value types."""
    schema = getattr(spec, "input_schema", None)
    if schema:
        return Draft202012Validator(schema).is_valid(value)
    return all(
        example is None or _json_type(value[key]) == _json_type(example)
        for key, example in spec.inputs.items()
    )


def distinct(rows, *, exact=False):
    seen_inputs, seen_groups, result = set(), set(), []
    for row in rows:
        key = input_identity(row["input"], exact=exact)
        if key not in seen_inputs and row["group"] not in seen_groups:
            seen_inputs.add(key)
            seen_groups.add(row["group"])
            result.append(row)
    return result


def agreed_duplicates(first, second, count, *, pairs_only=False):
    """Pairs proposed by both audit calls, as two-member duplicate groups.

    Each response is validated like a single audit. Self-pairs merge nothing and are
    dropped; transitive clusters still form from the agreed pairs.
    """

    def pairs(audit):
        if pairs_only and (
            not isinstance(audit, dict)
            or not isinstance(audit.get("duplicate_groups"), list)
            or any(
                not isinstance(group, list) or len(group) != 2
                for group in audit["duplicate_groups"]
            )
        ):
            raise ValueError("insufficient_evidence")
        audit_representatives([{}] * count, audit)  # Same validation, same errors.
        return {
            (a, b)
            for cluster in audit["duplicate_groups"]
            for a, b in itertools.combinations(sorted(set(cluster)), 2)
        }

    return {"duplicate_groups": [list(pair) for pair in sorted(pairs(first) & pairs(second))]}


def audit_representatives(rows, audit):
    clusters = audit.get("duplicate_groups")
    if not isinstance(clusters, list):
        raise ValueError("insufficient_evidence")  # noqa: TRY004 - stable public error
    parents = list(range(len(rows)))

    def root(i):
        while parents[i] != i:
            i = parents[i]
        return i

    for cluster in clusters:
        if (
            not isinstance(cluster, list)
            or len(cluster) < 2
            or any(type(i) is not int or not 0 <= i < len(rows) for i in cluster)
        ):
            raise ValueError("insufficient_evidence")
        for i in cluster[1:]:
            parents[root(i)] = root(cluster[0])
    kept = {}
    for i, row in enumerate(rows):
        key = root(i)
        if key not in kept:
            kept[key] = dict(row)
        # Keep the strictest critical-case flag if the audit joins families.
        kept[key]["critical"] = kept[key].get("critical", False) or row.get("critical", False)
    return list(kept.values())


def incremental_representatives(rows, audit, *, accepted_count=0):
    """Retain the accepted prefix; discard new rows only against a direct representative."""
    if type(accepted_count) is not int or not 0 <= accepted_count <= len(rows):
        raise ValueError("insufficient_evidence")
    validated = agreed_duplicates(audit, audit, len(rows))
    edges = {tuple(pair) for pair in validated["duplicate_groups"]}
    kept = {}
    for index, row in enumerate(rows):
        representative = (
            next((prior for prior in kept if (prior, index) in edges), None)
            if index >= accepted_count
            else None
        )
        if representative is None:
            kept[index] = dict(row)
        else:
            kept[representative]["critical"] = kept[representative].get(
                "critical", False
            ) or row.get("critical", False)
    return list(kept.values())


def split_native(rows, sizes, seed, *, version=GENERATION_VERSION, exact=False):
    """One representative per group; stratify required splits before labeling."""
    if version == SIMPLE_GENERATION_VERSION:
        from .simple_dataset import split

        return split(rows, sizes, seed)
    families = generation_families(version)
    if version == ADAPTIVE_GENERATION_VERSION:
        exact = True
    if (
        len(distinct(rows, exact=exact)) != len(rows)
        or len(rows) < sum(sizes)
        or any(r["family"] not in families for r in rows)
    ):
        raise ValueError("insufficient_evidence")
    pool = list(rows)
    random.Random(seed).shuffle(pool)
    result = [[] for _ in sizes]
    covered = range(len(sizes)) if version == ADAPTIVE_GENERATION_VERSION else (0, 2, 4)
    for target in (i for i in covered if sizes[i]):
        for family in families:
            index = next((i for i, r in enumerate(pool) if r["family"] == family), None)
            if index is None:
                raise ValueError("insufficient_evidence")
            result[target].append(pool.pop(index))
    for index, size in enumerate(sizes):
        needed = size - len(result[index])
        if needed < 0 or len(pool) < needed:
            raise ValueError("insufficient_evidence")
        result[index].extend(pool[:needed])
        del pool[:needed]
    return result


def audit_request(rows, model, *, accepted_count=None):
    luna = model.startswith("openai/gpt-5.6-") or (
        accepted_count is not None and model.startswith("gpt-5.6-")
    )
    return {
        "messages": [
            {
                "role": "system",
                "content": (
                    "Group only inputs describing the SAME latent situation through formatting or "
                    "paraphrase changes. Independent cases with the same class are NOT duplicates. "
                    "Return JSON duplicate_groups of at least two supplied index values per group. "
                    "Copy only the explicit index numbers; never count positions or invent IDs. "
                    "Omit unique examples, explanations and copied input text."
                    + (
                        f" Indices below {accepted_count} are retained representatives. "
                        f"Compare each new input (index {accepted_count} or greater) with retained "
                        "representatives and other new inputs. Return only direct duplicate "
                        "pairs containing at least one new input. Never return old-old pairs "
                        "or infer a duplicate through a chain of other pairs."
                        if accepted_count is not None
                        else ""
                    )
                ),
            },
            {
                "role": "user",
                "content": canonical(
                    [{"index": index, "input": row["input"]} for index, row in enumerate(rows)]
                ),
            },
        ],
        "max_tokens": 4096,
        **({"reasoning_effort": "none"} if luna else {}),
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "duplicate_groups",
                "strict": True,
                "schema": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["duplicate_groups"],
                    "properties": {
                        "duplicate_groups": {
                            "type": "array",
                            "items": {
                                "type": "array",
                                "minItems": 2,
                                **({"maxItems": 2} if accepted_count is not None else {}),
                                "items": {
                                    "type": "integer",
                                    "minimum": 0,
                                    "maximum": len(rows) - 1,
                                },
                            },
                        }
                    },
                },
            },
        },
    }


def _string_lengths(value, found):
    if isinstance(value, str):
        found.append(len(value))
    elif isinstance(value, dict):
        for item in value.values():
            _string_lengths(item, found)
    elif isinstance(value, list):
        for item in value:
            _string_lengths(item, found)


def customer_length_floor(spec):
    found = []
    _string_lengths(spec.inputs, found)
    if spec.evaluation:
        for example in spec.evaluation.examples:
            _string_lengths(example.input, found)
    return max(found) if found else None


def _lengthen(value, floor, longest):
    if isinstance(value, str):
        if len(value) != longest or len(value) >= floor:
            return value
        pad = " Additional recorded context."
        extra = pad * ((floor - len(value)) // len(pad) + 1)
        return (value + extra)[: max(floor, len(value))]
    if isinstance(value, dict):
        return {key: _lengthen(item, floor, longest) for key, item in value.items()}
    if isinstance(value, list):
        return [_lengthen(item, floor, longest) for item in value]
    return value


def _match_length(rows, spec, floor):
    if not floor:
        return rows
    lengths = []
    for row in rows:
        _string_lengths(row["input"], lengths)
    if lengths and max(lengths) >= floor:
        return rows
    found = []
    _string_lengths(spec.inputs, found)
    if not found:
        return rows
    lengthened = _lengthen(spec.inputs, floor, max(found))
    return [
        *rows,
        {
            "group": "length-matched",
            "family": "ordinary",
            "input": lengthened,
            "critical": False,
        },
    ]


async def generate_native(
    spec,
    total,
    transport: GenerationTransport,
    report: Callable[[dict], Awaitable[None]],
    *,
    run_id: str,
    resolve_model: Callable[[], str],
    classify_failure: Callable[[Exception], FailureKind],
    request_bytes: Callable[[dict], int],
    pending_exceptions: tuple[type[Exception], ...] = (),
    concurrency=4,
    excluded=(),
    excluded_identities=(),
    version=GENERATION_VERSION,
    exact=False,
    length_floor=None,
    private_exclusions=False,
    sampling_seed=None,
    audit_max_input_bytes=65536,
    minimum_total=None,
    required_family_count=1,
    generation_plan=None,
    task_proof_policy=None,
    input_admission_policy=None,
) -> list[dict]:
    """Await metered calls; at most 2x target inputs and three versioned audit rounds.

    Model resolution is synchronous and lazy, after the frozen version's early
    validation. ``request_bytes`` owns exact wire framing; the async transport owns
    metering and replay. Only terminal replaceable failures may be classified as
    transient/refusal. Unknown dispatch and cancellation must remain fatal.
    """
    if version == SIMPLE_GENERATION_VERSION:
        from .simple_dataset import generate

        return await generate(
            spec,
            total,
            transport,
            report,
            run_id=run_id,
            resolve_model=resolve_model,
            classify_failure=classify_failure,
            generation_plan=generation_plan,
            concurrency=concurrency,
            excluded=excluded,
            excluded_identities=excluded_identities,
            sampling_seed=sampling_seed,
            minimum_total=minimum_total,
            task_proof_policy=task_proof_policy,
            input_admission_policy=input_admission_policy,
        )
    from .input_admission import inspect_input
    from .input_admission import validate_policy as validate_input_policy
    from .task_proof import summary, validate_policy

    best_effort = validate_policy(task_proof_policy) is not None
    checked_inputs = validate_input_policy(input_admission_policy) is not None
    if best_effort:
        # Execution proof inputs must remain genuinely generated and audited.
        length_floor = None
    seed = run_id if sampling_seed is None else sampling_seed
    rows, attempts, batch = [], 0, 0
    input_schema_rejections = 0
    input_rejections = Counter()
    families = generation_families(version)
    namespace = version.replace("-", ":")
    budgeted = version == BUDGETED_GENERATION_VERSION
    if budgeted and total == 0:
        return []
    independent_row_ids = False
    singleton_replenishment = False
    singleton_replacements = 0
    if budgeted:
        from .generation_planning import (
            INDEPENDENT_ROW_VERSIONS,
            SINGLETON_REPLENISHMENT_VERSION,
            validate,
        )

        validate(generation_plan, spec)
        independent_row_ids = generation_plan["version"] in INDEPENDENT_ROW_VERSIONS
        singleton_replenishment = generation_plan["version"] == SINGLETON_REPLENISHMENT_VERSION
        # Long-input qualification uses genuine assigned evidence, never padding.
        length_floor = None
    adaptive = version == ADAPTIVE_GENERATION_VERSION or (budgeted and minimum_total is not None)
    incremental = version in {
        INCREMENTAL_GENERATION_VERSION,
        ADAPTIVE_GENERATION_VERSION,
        BUDGETED_GENERATION_VERSION,
    }
    if adaptive:
        minimum_total = total if minimum_total is None else minimum_total
        if (
            type(total) is not int
            or type(minimum_total) is not int
            or not 0 <= minimum_total <= total
            or (total > 0 and minimum_total == 0)
            or type(required_family_count) is not int
            or required_family_count < 1
        ):
            raise ValueError("dataset_policy_invalid")
        exact = True
    if incremental and total == 0:
        return []
    if incremental and (type(audit_max_input_bytes) is not int or audit_max_input_bytes <= 0):
        raise ValueError("token_limit")
    audit_summaries = {}
    model = resolve_model()
    excluded_family_examples = 0
    excluded_ids = {input_identity(r["input"]) for r in excluded} | set(excluded_identities)
    generation_failures = 0
    generation_refusals = 0
    independent = spec.model_dump().get("evaluation") is not None
    # New task contracts retain exact exclusions locally; the audit model must
    # never see confirmation inputs, even as examples to avoid. Legacy replay
    # keeps its original payload.
    audit_excluded = (
        []
        if private_exclusions
        else (bounded_audit_exclusions(excluded) if independent else excluded)
    )
    # Complex documents/catalogs need more output space per example.
    batch_size = (
        5
        if len(spec.calls) > 1 or any(isinstance(v, (list, dict)) for v in spec.inputs.values())
        else 10
    )
    if budgeted:
        batch_size = generation_plan["batch_size"]
    stalled_rounds = 0

    def coverage_ok(values):
        counts = Counter(r["family"] for r in values)
        return all(counts[family] >= required_family_count for family in families)

    async def finish_adaptive(reason):
        if best_effort:
            return await finish_proof(reason)
        if len(rows) < minimum_total or not coverage_ok(rows):
            raise ValueError("insufficient_evidence")
        # Keep enough representatives for each partition before trimming surplus rows.
        chosen, counts = set(), Counter()
        if length_floor:
            for i, row in enumerate(rows):
                lengths = []
                _string_lengths(row["input"], lengths)
                if max(lengths, default=0) >= length_floor:
                    chosen.add(i)
                    counts[row["family"]] += 1
                    break
            else:
                raise ValueError("insufficient_evidence")
        for i, row in enumerate(rows):
            if i not in chosen and counts[row["family"]] < required_family_count:
                chosen.add(i)
                counts[row["family"]] += 1
        for i in range(len(rows)):
            if len(chosen) >= min(total, len(rows)):
                break
            chosen.add(i)
        result = [row for i, row in enumerate(rows) if i in chosen]
        if len(result) > total:
            raise ValueError("insufficient_evidence")
        await report(
            {
                "dataset_generation": {
                    "generation_version": version,
                    "target_rows": total,
                    "minimum_rows": minimum_total,
                    "accepted_rows": len(result),
                    "generated_rows": attempts,
                    "stop_reason": reason,
                    "target_met": len(result) == total,
                    "family_counts": dict(Counter(r["family"] for r in result)),
                }
            }
        )
        return result

    async def finish_proof(reason):
        result = rows[:total]
        await report(
            {
                "examples": len(result),
                "task_proof": summary(total, len(result), stop_reason=reason),
            }
        )
        if not result:
            raise ValueError("insufficient_evidence")
        return result

    for audit_round in range(3):
        accepted_count = len(rows)
        generation_target = min(total + max(20, total // 4), len(rows) + total * 2 - attempts)
        if adaptive:
            counts = Counter(r["family"] for r in rows)
            missing = sum(max(0, required_family_count - counts[f]) for f in families)
            generation_target = min(
                max(generation_target, len(rows) + missing),
                len(rows) + total * 2 - attempts,
            )
        stagnant_batches = 0
        while len(rows) < generation_target and attempts < total * 2:
            jobs = []
            for _ in range(min(concurrency, 4)):
                remaining = min(
                    generation_target - len(rows) - sum(j[1] for j in jobs),
                    total * 2 - attempts,
                )
                if remaining <= 0:
                    break
                count = min(batch_size, remaining)
                jobs.append((batch, count))
                attempts += count
                batch += 1

            async def generate(number, count, current_rows=rows):
                nonlocal excluded_family_examples, input_schema_rejections
                payload = {
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "SELDON_GENERATE_GROUPS: Generate independent varied "
                                "synthetic inputs. "
                                "Preserve exactly the supplied input keys and their "
                                "types. Return "
                                "{examples:[{group:string,family:string,input:object}]}"
                                ", no answers. "
                                "Families: "
                                + ", ".join(families)
                                + ". Make every latent situation "
                                "independent. Empty "
                                "includes varied documents with no relevant facts; do "
                                "not repeat empty "
                                "strings. Use new details and contexts for this batch, "
                                "not renamed "
                                "copies. Include varied short and moderately detailed inputs."
                                + (
                                    " " + NO_INJECTION
                                    if version != LEGACY_GENERATION_VERSION
                                    else ""
                                )
                                + (
                                    " Assign a different group to every independent situation; "
                                    "a sentiment label or family is not a situation "
                                    "identifier. Prioritize underrepresented families "
                                    "in required_family_counts."
                                    if adaptive
                                    else ""
                                )
                                + (
                                    f" Include at least one input whose longest text is "
                                    f"at least {length_floor} characters."
                                    if length_floor
                                    else ""
                                )
                            ),
                        },
                        {
                            "role": "user",
                            "content": canonical(
                                {
                                    "spec": generation_task(spec),
                                    "batch": number,
                                    "count": count,
                                    "seed": f"{seed}:{number}",
                                    "family_counts_so_far": dict(
                                        Counter(r["family"] for r in current_rows)
                                    ),
                                    **(
                                        {
                                            "required_family_counts": {
                                                family: required_family_count for family in families
                                            }
                                        }
                                        if adaptive
                                        else {}
                                    ),
                                    "recent_inputs_to_avoid": [
                                        r["input"] for r in current_rows[-8:]
                                    ],
                                }
                            ),
                        },
                    ],
                    "max_tokens": 4096,
                    "response_format": {"type": "json_object"},
                }
                if budgeted:
                    from .generation_planning import request as generation_request

                    payload = generation_request(
                        generation_plan,
                        count=count,
                        batch=number,
                        seed=seed,
                        family_counts=dict(Counter(r["family"] for r in current_rows)),
                        recent_inputs=[r["input"] for r in current_rows[-8:]],
                    )
                value = await transport.call(
                    model, payload, operation=f"{namespace}:generate:{number}"
                )
                examples = value.get("examples")
                if not isinstance(examples, list) or (not checked_inputs and len(examples) < count):
                    raise MalformedBatch()
                # Providers can overproduce valid examples. Keep the requested
                # prefix within the sample budget; the full response is metered.
                examples = examples[:count]
                if checked_inputs and len(examples) < count:
                    input_rejections["$row:missing_generated_row"] += count - len(examples)
                admitted = []
                for item_index, item in enumerate(examples):
                    if (
                        not isinstance(item, dict)
                        or not isinstance(item.get("input"), dict)
                        or set(item["input"]) != set(spec.inputs)
                        or item.get("family") not in LEGACY_FAMILIES
                        or not isinstance(item.get("group"), str)
                    ):
                        if checked_inputs:
                            input_rejections["$row:invalid_generated_row"] += 1
                            continue
                        raise MalformedBatch()
                    if checked_inputs:
                        failures = inspect_input(spec, item["input"], policy=input_admission_policy)
                        if (
                            not failures
                            and not spec.input_schema
                            and not follows_input_contract(spec, item["input"])
                        ):
                            failures = [{"check_id": "$schema", "reason": "input_schema"}]
                        if failures:
                            # Count rejected rows by their first failed contract check;
                            # never log source values or provider explanations.
                            failure = failures[0]
                            input_rejections[f"{failure['check_id']}:{failure['reason']}"] += 1
                            input_schema_rejections += int(failure["check_id"] == "$schema")
                            continue
                    item["group"] = (
                        digest({"seed": str(seed), "batch": number, "row": item_index})
                        if adaptive or independent_row_ids
                        else f"{number}:{item['group']}"
                    )
                    item["critical"] = item["family"] in {
                        "conflicting",
                        "instruction_data",
                    }
                    admitted.append(item)
                accepted = [item for item in admitted if item["family"] in families]
                excluded_family_examples += len(admitted) - len(accepted)
                if checked_inputs:
                    return accepted
                valid = [item for item in accepted if follows_input_contract(spec, item["input"])]
                input_schema_rejections += len(accepted) - len(valid)
                return valid

            batches = await asyncio.gather(
                *(generate(n, c) for n, c in jobs), return_exceptions=True
            )
            completed = []
            fatal = None
            for (_, requested_count), value in zip(jobs, batches, strict=True):
                transient = isinstance(value, MalformedBatch)
                refusal = False
                if isinstance(value, Exception) and not transient:
                    disposition = classify_failure(value)
                    transient = disposition == "transient"
                    refusal = disposition == "refusal"
                if transient or refusal:
                    # New independent inputs may replace a missing generation batch.
                    # Keep its unknown hold; never replay the old operation/payload.
                    # A refusal is terminal for that request, but must not discard
                    # already-completed sibling batches or prevent new independent
                    # inputs from filling the bounded dataset.
                    generation_failures += 1
                    generation_refusals += int(refusal)
                    if (
                        budgeted
                        and getattr(value, "code", str(value)) == "provider_output_truncated"
                    ):
                        if requested_count == 1:
                            from .generation_planning import settled_truncation

                            if singleton_replenishment and settled_truncation(value):
                                # Replenish independent examples under existing bounds;
                                # never retry this operation or raise its allowance.
                                singleton_replacements += 1
                            else:
                                fatal = fatal or ValueError("generation_input_too_large")
                        batch_size = min(batch_size, max(1, requested_count // 2))
                elif isinstance(value, BaseException):
                    if not budgeted:
                        raise value
                    fatal = fatal or value
                else:
                    completed.extend(value)
            previous_count = len(rows)
            rows = [
                r
                for r in distinct([*rows, *completed], exact=exact)
                if input_identity(r["input"]) not in excluded_ids
            ]
            stagnant_batches = stagnant_batches + 1 if len(rows) == previous_count else 0
            await report(
                {
                    "stage": "generating",
                    "examples": len(rows),
                    "target": total,
                    "generated_attempts": attempts,
                    "generation_failures": generation_failures,
                    "generation_refusals": generation_refusals,
                    **(
                        {"generation_singleton_replacements": singleton_replacements}
                        if singleton_replenishment
                        else {}
                    ),
                    "generation_version": version,
                    "excluded_family_examples": excluded_family_examples,
                    "input_schema_rejections": input_schema_rejections,
                    **({"input_rejections": dict(input_rejections)} if checked_inputs else {}),
                    "audit_round": audit_round,
                }
            )
            if fatal is not None:
                # Durable transport already retains received siblings. Expose their
                # progress before stopping; never replay an ambiguous sent request.
                raise fatal
            # Oversampling is only a buffer for the audit. Once enough independent
            # inputs exist, do not burn the remaining budget filling it with duplicates.
            # The audit below can still reject or trigger bounded replenishment.
            if (adaptive or len(rows) >= total) and stagnant_batches >= 2:
                break
        if (
            best_effort
            and audit_round > 0
            and len(rows) == accepted_count
            and attempts >= total * 2
        ):
            # No fresh siblings: these are exactly the previous audited representatives.
            return await finish_proof("generation_limit")
        if best_effort and not rows:
            return await finish_proof(
                "generation_limit" if attempts >= total * 2 else "novelty_exhausted"
            )
        if not best_effort and len(rows) < (minimum_total if adaptive else total):
            raise ValueError("provider_refusal" if generation_refusals else "insufficient_evidence")
        await report(
            {
                "stage": "dataset_audit",
                "examples": len(rows),
                "audit_round": audit_round,
                **(
                    {
                        "excluded_exact_count": len(excluded_ids),
                        "semantic_exclusion_representatives": len(audit_excluded),
                    }
                    if independent
                    else {}
                ),
            }
        )
        audited = [*audit_excluded, *rows]
        if adaptive:
            from .generation_audit import audit

            async def audit_progress(summary, current_round=audit_round):
                audit_summaries[str(current_round)] = dict(summary)
                await report({"dataset_audit": dict(audit_summaries)})

            kept, _ = await audit(
                audited,
                model,
                transport,
                audit_round=audit_round,
                accepted_count=len(audit_excluded) + accepted_count,
                max_input_bytes=audit_max_input_bytes,
                report=audit_progress,
                run_id=run_id,
                request_bytes=request_bytes,
                pending_exceptions=pending_exceptions,
            )
            rows = [
                r
                for r in kept[len(audit_excluded) :]
                if input_identity(r["input"]) not in excluded_ids
            ]
            if best_effort:
                if len(rows) >= total:
                    return await finish_proof("target_met")
                if attempts >= total * 2:
                    return await finish_proof("generation_limit")
                if stalled_rounds >= 2 or stagnant_batches >= 2:
                    return await finish_proof("novelty_exhausted")
            if len(rows) >= total and coverage_ok(rows):
                return await finish_adaptive("target_met")
            stalled_rounds = stalled_rounds + 1 if len(rows) <= accepted_count else 0
            if attempts >= total * 2:
                return await finish_adaptive("generation_limit")
            if stalled_rounds >= 2 or stagnant_batches >= 2:
                return await finish_adaptive("novelty_exhausted")
            continue
        if incremental:
            rows = await _incremental_audit(
                audited,
                model,
                transport,
                report,
                audit_round=audit_round,
                accepted_count=len(audit_excluded) + accepted_count,
                excluded_count=len(audit_excluded),
                excluded_ids=excluded_ids,
                summaries=audit_summaries,
                max_input_bytes=audit_max_input_bytes,
                run_id=run_id,
                request_bytes=request_bytes,
                pending_exceptions=pending_exceptions,
            )
            if best_effort and (len(rows) >= total or attempts >= total * 2):
                return await finish_proof(
                    "target_met" if len(rows) >= total else "generation_limit"
                )
            if len(rows) >= total:
                return _match_length(rows, spec, length_floor)[:total]
            continue
        request = audit_request(audited, spec.calls[0].model)
        # Two independent audit calls must agree before rows merge. A single nano
        # audit sometimes returns hundreds of loose pairs and removes a third of a
        # dataset; independent bad calls rarely propose the same pairs, while real
        # paraphrases are usually found by both.
        first, second = await asyncio.gather(
            transport.call(model, request, operation=f"{namespace}:audit:{audit_round}"),
            transport.call(model, request, operation=f"{namespace}:audit:{audit_round}:confirm"),
        )
        audit = agreed_duplicates(first, second, len(audited))
        rows = [
            r
            for r in audit_representatives(audited, audit)
            if input_identity(r["input"]) not in excluded_ids
        ]
        if best_effort and (len(rows) >= total or attempts >= total * 2):
            return await finish_proof("target_met" if len(rows) >= total else "generation_limit")
        if len(rows) >= total:
            return _match_length(rows, spec, length_floor)[:total]
    if best_effort:
        return await finish_proof("round_limit")
    if adaptive:
        return await finish_adaptive("round_limit")
    raise ValueError("insufficient_evidence")


async def _incremental_audit(
    rows,
    model,
    transport,
    report,
    *,
    audit_round,
    accepted_count,
    excluded_count,
    excluded_ids,
    summaries,
    max_input_bytes,
    run_id,
    request_bytes,
    pending_exceptions=(),
):
    """Await both jobs before yielding; replay overwrites each bounded round summary."""
    summary = {
        "outcome": "running",
        "generation_version": INCREMENTAL_GENERATION_VERSION,
        "model": model,
        "accepted_rows": accepted_count - excluded_count,
        "new_rows": len(rows) - accepted_count,
        "input_rows": len(rows),
    }

    async def publish():
        summaries[str(audit_round)] = dict(summary)
        # No stage: durable control jobs deliberately suppress stale stage updates.
        await report({"dataset_audit": dict(summaries)})

    await publish()
    try:
        request = audit_request(rows, model, accepted_count=accepted_count)
        summary["input_bytes"] = request_bytes(request)
        if summary["input_bytes"] > max_input_bytes:
            raise ValueError("token_limit")
        results = await asyncio.gather(
            *(
                transport.call(model, request, operation=f"dataset:v4:audit:{audit_round}{suffix}")
                for suffix in ("", ":confirm")
            ),
            return_exceptions=True,
        )
        # WorkPending is a coordinator yield, not an audit failure. Let both
        # submissions finish so replay cannot lose the confirming job.
        failures = [r for r in results if isinstance(r, BaseException)]
        terminal = next((r for r in failures if not isinstance(r, pending_exceptions)), None)
        if terminal is not None:
            raise terminal
        if failures:
            raise failures[0]
        audit = agreed_duplicates(*results, len(rows), pairs_only=True)
        summary["calls"] = [
            {
                "groups": len(result["duplicate_groups"]),
                "self_pairs": sum(
                    len(group) - len(set(group)) for group in result["duplicate_groups"]
                ),
            }
            for result in results
        ]
        summary["agreed_pairs"] = len(audit["duplicate_groups"])
        kept = [
            row
            for row in incremental_representatives(rows, audit, accepted_count=accepted_count)
            if input_identity(row["input"]) not in excluded_ids
        ]
        summary.update(
            outcome="completed",
            retained_rows=len(kept),
            removed_rows=len(rows) - excluded_count - len(kept),
        )
    except pending_exceptions:
        raise
    except Exception as exc:
        summary.update(outcome="failed", error_type=type(exc).__name__)
        logging.getLogger(__name__).error(
            "dataset_audit_failed",
            exc_info=(
                RuntimeError,
                RuntimeError("dataset_audit_failed"),
                exc.__traceback__,
            ),
            extra={
                "operation": "dataset_audit_failed",
                "entity_id": str(run_id),
                "correlation_id": str(run_id),
                "error_type": type(exc).__name__,
            },
        )
        await publish()
        raise
    await publish()
    return kept

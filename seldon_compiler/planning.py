"""Shared production scheduling, resource admission and decision replay.

The private worker and local compiler consume the same functions. Historical
monetary admission rejects unknown prices. Explicit physical-only report runs
bound attempts, output tokens and time without inventing a monetary allowance.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from decimal import ROUND_UP, Decimal

from seldon_runtime.conditional import CONDITIONAL_VERSION, max_path

from .contracts import Plan, Policy, digest
from .round_execution import evidence_version

SCHEDULER_VERSION = "round-scheduler-v1"
SNAPSHOT_VERSION = "decision-snapshot-v1"
EXECUTION_IDENTITY_VERSION = "execution-identity-v1"
ROUND_SIZE = 4
SEED = 7
MAX_OPTIMIZER_SEED = 2**31 - 1
# Deterministic kernels still occupy worker time; never price them as free.
LOCAL_SECONDS_PER_INPUT = 0.1
MONEY_UNIT = Decimal("0.000001")

# Stable admission and scheduling reasons persisted in decision snapshots.
ALREADY_MEASURED = "already_measured"
PENDING = "pending"
INCOMPATIBLE_EVIDENCE = "incompatible_evidence"
INSUFFICIENT_MONEY = "insufficient_money"
INSUFFICIENT_ATTEMPTS = "insufficient_attempts"
INSUFFICIENT_OUTPUT_TOKENS = "insufficient_output_tokens"
INSUFFICIENT_TIME = "insufficient_time"
PROVIDER_CAPACITY = "provider_capacity"
INITIALIZATION_REQUIRED = "initialization_required"
INSUFFICIENT_USABLE_HISTORY = "insufficient_usable_history"
QUALITY_UNRELIABLE = "quality_unreliable"
MODEL_FIT_FAILED = "model_fit_failed"
SPACE_EXHAUSTED = "space_exhausted"
NO_AFFORDABLE_CANDIDATE = "no_affordable_candidate"
UNKNOWN_RESOURCE_BOUND = "unknown_resource_bound"
BATCH_CAPACITY = "batch_capacity"
# Deterministic primary-reason order when several constraints fail.
CONSTRAINT_ORDER = (
    UNKNOWN_RESOURCE_BOUND,
    INSUFFICIENT_MONEY,
    INSUFFICIENT_ATTEMPTS,
    INSUFFICIENT_OUTPUT_TOKENS,
    INSUFFICIENT_TIME,
)
SNAPSHOT_FIELDS = (
    "version",
    "round_id",
    "evidence_version",
    "evidence",
    "reference",
    "remaining",
    "bounds",
    "resources",
    "usable_history",
    "quality_reliable",
    "report_mode",
    "exhaustive",
    "policy",
    "seed",
    "chosen",
    "selection",
    "admission",
    "versions",
)


def program_cost_bound(plan, spec, model_costs):
    """Conservative priced path plus fallback; absent model bounds stay unknown.

    Values are non-negative upper charges per provider attempt, not observed means.
    The caller must account for the largest admissible payload of each model.
    """
    from decimal import Decimal, InvalidOperation

    from seldon_runtime.attempt_bound import _step_attempts

    models = {step.model for step in plan.steps if step.model}
    if plan.fallback:
        models.update(call.model for call in spec.calls)
    costs = {}
    for model in models:
        try:
            cost = Decimal(str(model_costs[model]))
        except (KeyError, InvalidOperation, ValueError):
            return None
        if not cost.is_finite() or cost < 0:
            return None
        costs[model] = cost

    def priced(step):
        return costs.get(step.model, Decimal(0)) * _step_attempts(step, plan.version)

    primary = (
        max_path(plan, priced)
        if plan.version == CONDITIONAL_VERSION
        else sum((priced(step) for step in plan.steps), Decimal(0))
    )
    fallback = (
        sum((costs[call.model] for call in spec.calls), Decimal(0)) if plan.fallback else Decimal(0)
    )
    return primary + fallback


def library_versions() -> dict:
    """Pinned versions of the libraries that influence a scheduling decision."""
    from importlib import metadata

    versions = {}
    for name in ("smac", "ConfigSpace", "numpy", "scipy", "scikit-learn"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "unavailable"
    return versions


def money_value(value) -> Decimal:
    return Decimal(str(value)).quantize(MONEY_UNIT, rounding=ROUND_UP)


@dataclass(frozen=True)
class ResourceBound:
    attempts: int
    usd: str | None
    seconds: float | None
    provider_calls: int
    output_tokens: int | None = None

    @property
    def money(self) -> Decimal | None:
        return Decimal(self.usd) if self.usd is not None else None


@dataclass(frozen=True)
class Available:
    attempts: int
    usd: str | None
    seconds: float
    # Holds that a live sibling job can still settle; never counted as free funds.
    settling_usd: str = "0"
    monetary_required: bool = True
    output_tokens: int | None = None
    # Known configured prices permit cost objectives even without a USD ceiling.
    # The physical budget still authorizes every dispatch; absent money stays None.
    cost_evidence_available: bool = False

    @property
    def money(self) -> Decimal | None:
        return Decimal(self.usd) if self.usd is not None else None


def scheduling_basis(cost, p95_ms, canary_forecast):
    """Choose scheduling forecasts without replacing incomplete measurements.

    Canary values are observed on a different, earlier sample. They may fund a
    forecast, never a report statistic or a substitute for per-call reservations.
    """

    def usable(value):
        if isinstance(value, bool) or value is None:
            return None
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return number if math.isfinite(number) and number >= 0 else None

    canary_forecast = canary_forecast if isinstance(canary_forecast, dict) else {}
    samples = canary_forecast.get("measured_samples")
    observed = (
        canary_forecast.get("basis") == "observed_canaries" and type(samples) is int and samples > 0
    )
    catalog = (
        canary_forecast.get("basis") == "catalog_upper_estimate"
        and type(samples) is int
        and samples == 0
    )
    result = {}
    for name, measured in (("cost", cost), ("p95_ms", p95_ms)):
        value = usable(measured)
        source = "reference_measurement" if value is not None else "unavailable"
        if value is None and (observed or catalog):
            value = usable(canary_forecast.get(name))
            if value is not None:
                source = "observed_canary_forecast" if observed else "catalog_upper_estimate"
        result[name] = value
        result[name + "_basis"] = source
    result["canary_samples"] = samples if observed else 0
    return result


def candidate_bound(
    plan: Plan,
    spec,
    inputs: int,
    *,
    unit_cost,
    p95_ms,
    inflight: int,
    judge_cost=0,
    judge_seconds=0,
    model_costs=None,
    execution_cost=None,
) -> ResourceBound:
    """Conservative per-candidate request, money and time bound for one screen.

    Reuses the existing 2x reference-cost allowance and the declared call bound
    (primary calls plus fallback). Unknown reference cost/latency stays unknown.
    """
    from seldon_runtime.attempt_bound import program_attempt_bound

    calls = program_attempt_bound(plan, spec)
    judged = bool(judge_cost or judge_seconds)
    attempts = inputs * (calls + int(judged))
    scale = calls / max(1, len(spec.calls))
    waves = math.ceil(inputs / max(1, inflight))
    if calls == 0:
        usd = Decimal(0)
        seconds = inputs * LOCAL_SECONDS_PER_INPUT
    else:
        usd = (
            money_value(Decimal(str(unit_cost)) * 2 * Decimal(str(max(1.0, scale))) * inputs)
            if unit_cost is not None and math.isfinite(unit_cost)
            else None
        )
        seconds = (
            waves * float(p95_ms) / 1000 * max(1.0, scale)
            if p95_ms is not None and math.isfinite(p95_ms)
            else None
        )
    if plan.version == "function-plan-v5":
        per_input = program_cost_bound(plan, spec, model_costs or {})
        usd = money_value(per_input * inputs) if per_input is not None else None
        if execution_cost is not None:
            usd = money_value(execution_cost)
    if usd is not None and judged:
        usd = money_value(usd + Decimal(str(judge_cost)) * inputs)
    if seconds is not None and judged:
        seconds += waves * float(judge_seconds)
    from seldon_runtime.research_kernels import bound as kernel_bound

    kernel_usd, kernel_seconds = kernel_bound(plan, inputs)
    if usd is not None:
        usd += kernel_usd
    if seconds is not None:
        seconds += kernel_seconds
    return ResourceBound(attempts, str(usd) if usd is not None else None, seconds, calls)


def constraints(bound: ResourceBound, available: Available) -> list[str]:
    """Every failed constraint; equality with a declared bound is admitted."""
    failed = []
    if bound.seconds is None or (
        available.monetary_required and (bound.money is None or available.money is None)
    ):
        failed.append(UNKNOWN_RESOURCE_BOUND)
    if not available.monetary_required and (
        type(bound.output_tokens) is not int
        or bound.output_tokens < 0
        or type(available.output_tokens) is not int
        or available.output_tokens < 0
        or type(bound.attempts) is not int
        or bound.attempts < 0
        or bound.seconds is None
        or not math.isfinite(bound.seconds)
        or bound.seconds < 0
        or not math.isfinite(available.seconds)
    ):
        failed.append(UNKNOWN_RESOURCE_BOUND)
    if (
        available.monetary_required
        and bound.money is not None
        and available.money is not None
        and bound.money > available.money
    ):
        failed.append(INSUFFICIENT_MONEY)
    if bound.attempts > available.attempts:
        failed.append(INSUFFICIENT_ATTEMPTS)
    if (
        bound.output_tokens is not None
        and available.output_tokens is not None
        and bound.output_tokens > available.output_tokens
    ):
        failed.append(INSUFFICIENT_OUTPUT_TOKENS)
    if bound.seconds is not None and (available.seconds <= 0 or bound.seconds > available.seconds):
        failed.append(INSUFFICIENT_TIME)
    return [c for c in CONSTRAINT_ORDER if c in failed]


def admission(bound: ResourceBound, available: Available) -> dict:
    failed = constraints(bound, available)
    transient = (
        failed == [INSUFFICIENT_MONEY]
        and Decimal(available.settling_usd) > 0
        and bound.money <= available.money + Decimal(available.settling_usd)
    )
    return {
        "admitted": not failed,
        "constraints": failed,
        "primary": (PENDING if transient else failed[0]) if failed else None,
        "transient": transient,
    }


def subtract(available: Available, bound: ResourceBound) -> Available:
    return Available(
        available.attempts - bound.attempts,
        str(available.money - (bound.money or 0)) if available.money is not None else None,
        available.seconds - (bound.seconds or 0),
        available.settling_usd,
        available.monetary_required,
        available.output_tokens - bound.output_tokens
        if available.output_tokens is not None and bound.output_tokens is not None
        else None,
        available.cost_evidence_available,
    )


def exhaustive(bounds: dict[str, ResourceBound], available: Available) -> bool:
    """Price only unmeasured, nonpending candidates; measured work is not future work."""
    if not bounds:
        return False
    if any(constraints(b, available) for b in bounds.values()):
        return False
    return (
        sum(b.attempts for b in bounds.values()) <= available.attempts
        and (
            not available.monetary_required
            or sum((b.money for b in bounds.values()), Decimal(0)) <= available.money
        )
        and (
            available.output_tokens is None
            or (
                all(b.output_tokens is not None for b in bounds.values())
                and sum(b.output_tokens for b in bounds.values()) <= available.output_tokens
            )
        )
        and sum(b.seconds for b in bounds.values()) < available.seconds
    )


def bypass_reason(mode: str, diagnostics: dict | None = None) -> str | None:
    """Why the surrogate did not choose; selection and admission are separate fields."""
    return {
        "warm_start": INSUFFICIENT_USABLE_HISTORY,
        "seeded_exploration": INITIALIZATION_REQUIRED,
        "space_exhausted": SPACE_EXHAUSTED,
        "surrogate_unavailable_round_robin": (
            MODEL_FIT_FAILED
            if (diagnostics or {}).get("surrogate") == "fit_failed"
            else "surrogate_unavailable"
        ),
    }.get(mode)


def form_batch(
    plans: list[Plan],
    evidence,
    reference,
    policy: Policy,
    bounds: dict[str, ResourceBound],
    available: Available,
    *,
    report_mode: bool,
    quality_reliable: bool,
    seed: int = SEED,
    limit: int = ROUND_SIZE,
    collect_diagnostics: bool = True,
):
    """Choose up to ``limit`` affordable candidates with cumulative reservations.

    ``plans`` is the full eligible space (surrogate encoding domain). ``bounds``
    covers exactly the remaining (unmeasured, nonpending) candidates, in order.
    Pure: the live scheduler and snapshot replay call it with identical inputs.
    """
    from .search import next_candidate

    if not available.monetary_required:
        if not available.cost_evidence_available and (
            policy.objective == "cost"
            or policy.max_cost_per_1000 is not None
            or policy.max_cost_ratio is not None
        ):
            raise ValueError("price_required")
        if not report_mode:
            raise ValueError("physical_resources_require_report_mode")
    measured = {m.key for m in evidence}
    admissions = {key: admission(bound, available) for key, bound in bounds.items()}
    full = exhaustive(bounds, available)
    chosen, selection, left = [], [], available
    while len(chosen) < limit:
        allowed = {
            key
            for key, bound in bounds.items()
            if key not in chosen and key not in measured and not constraints(bound, left)
        }
        if not allowed:
            break
        diagnostics = {} if collect_diagnostics else None
        plan, mode = next_candidate(
            plans,
            evidence,
            reference,
            policy,
            seed=seed,
            exhaustive=full,
            report_mode=report_mode,
            quality_reliable=quality_reliable,
            allowed=allowed,
            diagnostics=diagnostics,
            **(
                {"monetary_required": False}
                if not (available.monetary_required or available.cost_evidence_available)
                else {}
            ),
        )
        if plan is None:
            break
        chosen.append(plan.digest)
        selection.append(
            {
                "candidate": plan.digest,
                "mode": mode,
                "surrogate_bypass": bypass_reason(mode, diagnostics)
                or (QUALITY_UNRELIABLE if mode == "complete_screen" and not full else None),
                "surrogate": (diagnostics or {}).get("surrogate"),
            }
        )
        left = subtract(left, bounds[plan.digest])
    for key in bounds:
        if admissions[key]["admitted"] and key not in chosen:
            admissions[key] = {**admissions[key], "deferred": BATCH_CAPACITY}
    return chosen, selection, admissions, full


def stop_reason(admissions: dict, bounds: dict) -> str:
    if not bounds:
        return SPACE_EXHAUSTED
    if any(a.get("transient") for a in admissions.values()):
        return PENDING
    return NO_AFFORDABLE_CANDIDATE


def build_snapshot(
    *,
    round_id: str,
    evidence,
    reference,
    remaining: list[str],
    bounds: dict[str, ResourceBound],
    available: Available,
    resources: dict,
    policy: Policy,
    report_mode: bool,
    quality_reliable: bool,
    exhaustive_screen: bool,
    chosen: list[str],
    selection: list[dict],
    admissions: dict,
    versions: dict,
    seed: int = SEED,
) -> dict:
    usable = [
        r
        for r in evidence
        if not r.failures
        and (
            r.cost is not None
            or not (available.monetary_required or available.cost_evidence_available)
        )
        and r.p95_ms is not None
    ]

    def encoded(value):
        result = asdict(value)
        if result.get("output_tokens") is None:
            result.pop("output_tokens", None)
        if result.get("monetary_required") is True:
            result.pop("monetary_required")
        if result.get("cost_evidence_available") is False:
            result.pop("cost_evidence_available")
        return result

    return {
        "version": SNAPSHOT_VERSION,
        "round_id": round_id,
        "evidence_version": evidence_version(evidence),
        "evidence": [asdict(m) for m in evidence],
        "reference": asdict(reference),
        "remaining": list(remaining),
        "bounds": {k: encoded(v) for k, v in bounds.items()},
        "resources": {**resources, "available": encoded(available)},
        "usable_history": len(usable),
        "quality_reliable": quality_reliable,
        "report_mode": report_mode,
        "exhaustive": exhaustive_screen,
        "policy": policy.model_dump(mode="json"),
        "seed": seed,
        "chosen": list(chosen),
        "selection": list(selection),
        "admission": admissions,
        "versions": versions,
    }


def replay_decision(snapshot: dict, plans: list[Plan]):
    """Reproduce a decision from retained evidence alone: no ledger, no provider I/O."""
    from .search import Measurement

    if (snapshot.get("versions") or {}).get("scheduler") == "llm-sequential-v1":
        raise ValueError("sequential_replay_requires_retained_action")
    missing = [k for k in SNAPSHOT_FIELDS if snapshot.get(k) is None]
    resources = snapshot.get("resources") or {}
    if missing or not resources.get("available") or not snapshot.get("versions"):
        raise ValueError("replay_evidence_incomplete")
    for key in ("contract", "scheduler", "evidence", "libraries"):
        if not snapshot["versions"].get(key):
            raise ValueError("replay_evidence_incomplete")
    by_id = {p.digest: p for p in plans}
    bounds = {}
    for key in snapshot["remaining"]:
        value = snapshot["bounds"].get(key)
        if value is None or key not in by_id:
            # Never guess an omitted affordability input.
            raise ValueError("replay_evidence_incomplete")
        bounds[key] = ResourceBound(**value)
    evidence = [Measurement(**m) for m in snapshot["evidence"]]
    if evidence_version(evidence) != snapshot["evidence_version"]:
        raise ValueError("replay_evidence_incomplete")
    chosen, selection, admissions, full = form_batch(
        plans,
        evidence,
        Measurement(**snapshot["reference"]),
        Policy.model_validate(snapshot["policy"]),
        bounds,
        Available(**resources["available"]),
        report_mode=snapshot["report_mode"],
        quality_reliable=snapshot["quality_reliable"],
        seed=snapshot["seed"],
    )
    return {
        "chosen": chosen,
        "selection": selection,
        "admission": admissions,
        "exhaustive": full,
        "matches": chosen == snapshot["chosen"]
        and [s["mode"] for s in selection] == [s["mode"] for s in snapshot["selection"]]
        and admissions == snapshot["admission"],
    }


def authorize_dispatch(member_bounds: list[ResourceBound], live: Available) -> list[str]:
    """Recheck live authority before dispatching a frozen round (AC-00.4)."""
    total = ResourceBound(
        sum(b.attempts for b in member_bounds),
        str(sum((b.money or Decimal(0) for b in member_bounds), Decimal(0)))
        if all(b.money is not None for b in member_bounds)
        else None,
        sum(b.seconds or 0 for b in member_bounds)
        if all(b.seconds is not None for b in member_bounds)
        else None,
        0,
        sum(b.output_tokens for b in member_bounds)
        if all(b.output_tokens is not None for b in member_bounds)
        else None,
    )
    return constraints(total, live)


def without_reserve(available: Available, reserved: list[ResourceBound]) -> Available:
    """B06: what feedback and template children may spend after the development reserve."""
    for bound in reserved:
        available = subtract(available, bound)
    return available


def admit_in_rank_order(
    ordered: list[tuple[str, ResourceBound | None]], available: Available
) -> tuple[list[str], list[str]]:
    """B06: admit a development batch in rank order, partially when funds run out.

    ``ordered`` is ``(digest, bound)`` with the reference first; a ``None`` bound
    is already measured (cached) and is always admitted. A program that does not
    fit is skipped and later, cheaper programs may still be admitted.
    """
    left, chosen, skipped = available, [], []
    for key, bound in ordered:
        if bound is None or not authorize_dispatch([bound], left):
            chosen.append(key)
            if bound is not None:
                left = subtract(left, bound)
        else:
            skipped.append(key)
    return chosen, skipped


def execution_identity(plan: Plan, spec_digest: str, pins: dict) -> str:
    """Canonical execution identity: invariant to consistent internal step renames.

    Prompts, label descriptions, schemas, bindings, models and pins all remain
    part of the identity. Legacy plan digests and revision references are kept.
    """
    names = {step.id: f"s{index}" for index, step in enumerate(plan.steps)}

    def rename(ref: str) -> str:
        root, sep, path = ref.partition("#")
        return f"{names.get(root, root)}{sep}{path}"

    steps = []
    for step in plan.steps:
        value = step.model_dump(mode="json")
        value["id"] = names[step.id]
        value["inputs"] = [rename(r) for r in step.inputs]
        steps.append(value)
    if plan.version == "function-plan-v5":
        from seldon_runtime.conditional import canonical_graph

        steps = canonical_graph(plan)["steps"]
    models = sorted({s.model for s in plan.steps if s.model})
    return digest(
        {
            "version": EXECUTION_IDENTITY_VERSION,
            "plan_version": plan.version,
            "fallback": plan.fallback,
            "max_items": plan.max_items,
            "steps": steps,
            "spec": spec_digest,
            "pins": {m: pins.get(m) for m in models},
        }
    )


def deduplicate(plans: list[Plan], spec_digest: str, pins: dict) -> list[Plan]:
    """Merge only execution-equivalent plans; the first legacy digest is retained."""
    seen, result = set(), []
    for plan in plans:
        identity = execution_identity(plan, spec_digest, pins)
        if identity not in seen:
            seen.add(identity)
            result.append(plan)
    return result

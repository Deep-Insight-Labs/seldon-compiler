"""The shared production scheduler admits cumulative bounds and replays evidence."""

from dataclasses import replace

import pytest

from seldon_compiler import planning
from seldon_compiler.contracts import Policy
from seldon_compiler.search import candidates


@pytest.fixture
def planning_case(function_spec, measurement):
    plans = candidates(function_spec, ["small", "fast", "third"])
    reference = measurement(plans[0].digest, quality=1, cost=1, latency=1000)
    remaining = plans[1:]
    bounds = {p.digest: planning.ResourceBound(2, "0.400000", 1, 1) for p in remaining}
    available = planning.Available(4, "0.900000", 10)
    return plans, reference, bounds, available


def test_real_scheduler_reserves_cumulative_bounds_and_replays_without_io(planning_case):
    plans, reference, bounds, available = planning_case
    policy = Policy()
    chosen, selection, admissions, full = planning.form_batch(
        plans,
        [reference],
        reference,
        policy,
        bounds,
        available,
        report_mode=True,
        quality_reliable=True,
    )
    assert len(chosen) == 2
    assert len(set(chosen)) == 2
    assert sum(bounds[key].attempts for key in chosen) <= available.attempts
    assert sum(bounds[key].money for key in chosen) <= available.money
    assert not full
    assert planning.authorize_dispatch([bounds[key] for key in chosen], available) == []
    assert planning.authorize_dispatch(
        [bounds[key] for key in chosen], replace(available, usd="0.700000")
    ) == [planning.INSUFFICIENT_MONEY]
    snapshot = planning.build_snapshot(
        round_id="0:0",
        evidence=[reference],
        reference=reference,
        remaining=list(bounds),
        bounds=bounds,
        available=available,
        resources={},
        policy=policy,
        report_mode=True,
        quality_reliable=True,
        exhaustive_screen=full,
        chosen=chosen,
        selection=selection,
        admissions=admissions,
        versions={
            "contract": "optimizer-correctness-v1",
            "scheduler": planning.SCHEDULER_VERSION,
            "evidence": "fixture-evidence",
            "libraries": {"test": "fixed"},
        },
    )
    assert planning.replay_decision(snapshot, plans)["matches"]
    snapshot["bounds"].pop(chosen[0])
    with pytest.raises(ValueError, match="replay_evidence_incomplete"):
        planning.replay_decision(snapshot, plans)


@pytest.mark.parametrize("field", ["usd", "seconds"])
def test_unknown_bound_never_becomes_free_or_dispatchable(planning_case, field):
    _, _, bounds, available = planning_case
    unknown = replace(next(iter(bounds.values())), **{field: None})
    assert planning.admission(unknown, available)["primary"] == planning.UNKNOWN_RESOURCE_BOUND
    assert planning.authorize_dispatch([unknown], available) == [planning.UNKNOWN_RESOURCE_BOUND]
    assert not planning.exhaustive({"unknown": unknown}, available)
    assert getattr(unknown, field) is None


def test_candidate_forecast_keeps_unknown_price_and_measured_evidence_separate(function_spec):
    plan = candidates(function_spec, ["small"])[1]
    bound = planning.candidate_bound(
        plan,
        function_spec,
        4,
        unit_cost=None,
        p95_ms=500,
        inflight=2,
    )
    assert bound.usd is None and bound.attempts > 0
    basis = planning.scheduling_basis(
        None,
        None,
        {"basis": "catalog_upper_estimate", "measured_samples": 0, "cost": 1, "p95_ms": 500},
    )
    assert basis["cost"] == 1 and basis["cost_basis"] == "catalog_upper_estimate"
    assert basis["canary_samples"] == 0


def test_pending_holds_remain_unavailable_and_ranked_admission_skips_unaffordable(planning_case):
    _, _, _, available = planning_case
    expensive = planning.ResourceBound(2, "1.000000", 1, 1)
    cheap = planning.ResourceBound(2, "0.400000", 1, 1)
    held = replace(available, settling_usd="0.200000")
    assert planning.admission(expensive, held)["primary"] == planning.PENDING
    chosen, skipped = planning.admit_in_rank_order(
        [("cached", None), ("expensive", expensive), ("cheap-a", cheap), ("cheap-b", cheap)], held
    )
    assert chosen == ["cached", "cheap-a", "cheap-b"] and skipped == ["expensive"]


def test_identity_preserves_model_and_pins_but_ignores_consistent_step_renames(function_spec):
    plan = candidates(function_spec, ["small"])[1]
    renamed = plan.model_copy(
        update={"steps": [plan.steps[0].model_copy(update={"id": "renamed"}), *plan.steps[1:]]}
    )
    pins = {plan.steps[0].model: "revision-one"}
    assert planning.execution_identity(
        plan, function_spec.digest, pins
    ) == planning.execution_identity(renamed, function_spec.digest, pins)
    assert planning.deduplicate([plan, renamed], function_spec.digest, pins) == [plan]
    assert planning.execution_identity(
        plan, function_spec.digest, pins
    ) != planning.execution_identity(
        plan, function_spec.digest, {plan.steps[0].model: "revision-two"}
    )

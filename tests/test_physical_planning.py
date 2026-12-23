"""Unknown-price search uses the existing scheduler with explicit physical authority."""

from dataclasses import replace

import pytest

from seldon_compiler import planning
from seldon_compiler.contracts import SearchPreferences
from seldon_compiler.search import candidates


def test_physical_round_is_cumulative_and_replays_without_inventing_usd(function_spec, measurement):
    plans = candidates(function_spec, ["small", "fast", "third"])
    reference = measurement(plans[0].digest, cost=None)
    bounds = {p.digest: planning.ResourceBound(2, None, 1, 1, output_tokens=10) for p in plans[1:]}
    available = planning.Available(10, None, 10, monetary_required=False, output_tokens=20)
    policy = SearchPreferences(objective="quality")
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
    assert all(bounds[key].usd is None for key in chosen)
    assert planning.authorize_dispatch([bounds[k] for k in chosen], available) == []
    assert planning.authorize_dispatch(list(bounds.values()), available) == [
        "insufficient_output_tokens"
    ]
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
            "contract": "optimizer-correctness-v8",
            "scheduler": planning.SCHEDULER_VERSION,
            "evidence": "fixture",
            "libraries": {"fixture": "1"},
        },
    )
    assert snapshot["resources"]["available"]["usd"] is None
    assert snapshot["resources"]["available"]["monetary_required"] is False
    assert planning.replay_decision(snapshot, plans)["matches"]


def test_physical_mode_requires_real_token_time_bounds_and_refuses_cost_objective(
    function_spec, measurement
):
    available = planning.Available(10, None, 10, monetary_required=False, output_tokens=20)
    bound = planning.ResourceBound(2, None, 1, 1, output_tokens=10)
    assert planning.constraints(replace(bound, output_tokens=None), available) == [
        planning.UNKNOWN_RESOURCE_BOUND
    ]
    assert planning.constraints(replace(bound, seconds=None), available) == [
        planning.UNKNOWN_RESOURCE_BOUND
    ]
    assert planning.constraints(bound, planning.Available(10, "1", 10)) == [
        planning.UNKNOWN_RESOURCE_BOUND
    ]
    plans = candidates(function_spec, ["small"])
    reference = measurement(plans[0].digest, cost=None)
    with pytest.raises(ValueError, match="price_required"):
        planning.form_batch(
            plans,
            [reference],
            reference,
            SearchPreferences(objective="cost"),
            {plans[1].digest: bound},
            available,
            report_mode=True,
            quality_reliable=True,
        )


def test_default_monetary_snapshot_keeps_historical_field_shape(function_spec, measurement):
    plans = candidates(function_spec, ["small"])
    reference = measurement(plans[0].digest)
    bounds = {plans[1].digest: planning.ResourceBound(2, "0.1", 1, 1)}
    available = planning.Available(10, "1", 10)
    snapshot = planning.build_snapshot(
        round_id="0:0",
        evidence=[reference],
        reference=reference,
        remaining=list(bounds),
        bounds=bounds,
        available=available,
        resources={},
        policy=SearchPreferences(),
        report_mode=True,
        quality_reliable=True,
        exhaustive_screen=True,
        chosen=[],
        selection=[],
        admissions={},
        versions={},
    )
    assert set(snapshot["bounds"][plans[1].digest]) == {
        "attempts",
        "usd",
        "seconds",
        "provider_calls",
    }
    assert set(snapshot["resources"]["available"]) == {"attempts", "usd", "seconds", "settling_usd"}


def test_physical_search_uses_measured_quality_without_requiring_cost(function_spec, measurement):
    from seldon_compiler.search import next_candidate

    plans = [candidates(function_spec, [])[0]]
    for index in range(7):
        plans.extend(candidates(function_spec, [f"candidate-{index}"])[1:])
    plans = list({plan.digest: plan for plan in plans}.values())
    observed = [
        measurement(plan.digest, quality=0.6 + index * 0.05, cost=None, latency=100 + index)
        for index, plan in enumerate(plans[:5])
    ]
    diagnostics = {}
    chosen, mode = next_candidate(
        plans,
        observed,
        observed[0],
        SearchPreferences(objective="quality"),
        seed=7,
        exhaustive=False,
        report_mode=True,
        monetary_required=False,
        diagnostics=diagnostics,
    )
    assert chosen in plans[5:]
    assert mode != "warm_start"
    assert diagnostics["surrogate"] in {"fitted", "unavailable", "fit_failed"}
    assert all(item.cost is None for item in observed)


def test_priced_objective_does_not_require_inventing_a_usd_budget(function_spec, measurement):
    plans = candidates(function_spec, ["small"])
    reference = measurement(plans[0].digest, cost=0.1)
    available = planning.Available(
        10, None, 10, monetary_required=False, output_tokens=100, cost_evidence_available=True
    )
    bounds = {plans[1].digest: planning.ResourceBound(2, "0.01", 1, 1, output_tokens=20)}
    chosen, selection, admissions, full = planning.form_batch(
        plans,
        [reference],
        reference,
        SearchPreferences(objective="cost"),
        bounds,
        available,
        report_mode=True,
        quality_reliable=True,
    )
    assert chosen == [plans[1].digest]
    assert planning.subtract(available, bounds[chosen[0]]).money is None
    assert planning.subtract(available, bounds[chosen[0]]).cost_evidence_available
    snapshot = planning.build_snapshot(
        round_id="0:0",
        evidence=[reference],
        reference=reference,
        remaining=list(bounds),
        bounds=bounds,
        available=available,
        resources={},
        policy=SearchPreferences(objective="cost"),
        report_mode=True,
        quality_reliable=True,
        exhaustive_screen=full,
        chosen=chosen,
        selection=selection,
        admissions=admissions,
        versions={
            "contract": "optimizer-correctness-v8",
            "scheduler": planning.SCHEDULER_VERSION,
            "evidence": "fixture",
            "libraries": {"fixture": "1"},
        },
    )
    assert snapshot["resources"]["available"]["usd"] is None
    assert planning.replay_decision(snapshot, plans)["matches"]

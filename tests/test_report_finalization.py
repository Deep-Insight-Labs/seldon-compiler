"""Actual reports and held-out/timing finalization with publication-only adapters."""

import asyncio
from copy import deepcopy

from seldon_compiler.contracts import digest
from seldon_compiler.report_finalization import (
    FinalizationOptions,
    ReportOptions,
    build_alternative_reports,
    finalize_reports,
)
from seldon_compiler.search import Measurement, candidates


def observed(rows, *, cost=None, latency=10):
    return [
        {
            "input": digest(row["input"]),
            "group": digest(row["input"]),
            "passed": True,
            "cost": cost,
            "elapsed_ms": latency,
            "output_digest": digest(row["input"]),
            "role": row.get("role", "development"),
        }
        for row in rows
    ]


def test_report_builder_preserves_unknown_cost_and_real_executability(function_spec):
    reference, candidate = candidates(function_spec, ["custom-small"])
    rows = [{"input": {"text": "a"}}, {"input": {"text": "b"}}]
    evidence = observed(rows)
    built = build_alternative_reports(
        function_spec,
        [candidate],
        {candidate.digest: evidence},
        evidence,
        options=ReportOptions(identity="run"),
        pins={"custom-small": "pin", "reference": "ref-pin"},
        quality_reliable=True,
        provenance="held_out",
    )
    alternative = built.alternatives[0]
    assert alternative["plan_digest"] == candidate.digest
    assert alternative["program"] == candidate.model_dump()
    assert alternative["deployment_eligible"] is True
    assert alternative["report"]["candidate"]["cost"] is None
    assert alternative["report"]["reference"]["key"] == reference.digest
    assert built.outcomes[candidate.digest]["provenance"] == "held_out"


class Publication:
    def __init__(self, spec, pins):
        self.spec, self.pins = spec, pins
        self.latest = None
        self.saved = []
        self.closures = []

    async def restore(self, plans):
        return (deepcopy(self.latest), "retained") if self.latest is not None else None

    async def publish(self, plans, candidates, reference, *, options, **kwargs):
        kwargs.pop("conformance", None)
        built = build_alternative_reports(
            self.spec, plans, candidates, reference, options=options, pins=self.pins, **kwargs
        )
        self.latest = deepcopy(built.alternatives)
        self.saved.append(deepcopy(built.alternatives))
        return built.alternatives, "opaque-publication"

    def metadata(self):
        return {}

    def conformance(self, final, selected, plans):
        return {}

    async def close(self, outcome, evidence=None):
        self.closures.append((outcome, deepcopy(evidence)))


def test_finalization_freezes_shortlist_and_measures_actual_paired_timing(function_spec):
    reference, candidate = candidates(function_spec, ["custom-small"])
    rows = [
        {"input": {"text": "a"}, "role": "confirmation"},
        {"input": {"text": "b"}, "role": "confirmation"},
    ]
    observations = {
        (candidate.digest, "search:development"): observed(rows),
        (reference.digest, "reference:train"): observed(rows),
    }
    history = [Measurement(candidate.digest, 1, None, 10, 2, 2, primary_successes=2)]
    reference_train = Measurement(reference.digest, 1, None, 20, 2, 2, primary_successes=2)
    publication = Publication(function_spec, {"custom-small": "pin", "reference": "ref-pin"})
    checkpoints, calls = {}, []

    async def checkpoint(key, value=None):
        if value is not None:
            checkpoints.setdefault(key, deepcopy(value))
        return deepcopy(checkpoints.get(key))

    async def measure(plan, sample, phase, **kwargs):
        calls.append((plan.digest, phase, kwargs.get("timing", False)))
        observations[(plan.digest, phase)] = observed(
            sample, latency=20 if plan is reference else 10
        )

    options = FinalizationOptions(
        report=ReportOptions(
            identity="run",
            preferences={
                "objective": "quality",
                "quality": None,
                "max_cost_ratio": None,
                "max_latency_ratio": None,
            },
        ),
        timing_profile={"samples": 2, "passes": 1, "concurrency": 1},
        runtime_policy="parallel-evaluation-v1",
    )
    result = asyncio.run(
        finalize_reports(
            function_spec,
            [reference, candidate],
            history,
            reference,
            reference_train,
            rows,
            measure,
            observations,
            options=options,
            publication=publication,
            checkpoint=checkpoint,
            remaining=lambda: 60,
            quality_reliable=True,
        )
    )
    assert checkpoints["report_shortlist"]["plans"] == [candidate.digest]
    assert [phase for _, phase, timing in calls if not timing] == ["reference:final", "final"]
    assert {phase for _, phase, timing in calls if timing} == {
        "timing:original:0",
        "timing:candidate:0",
    }
    assert result.outcome == "completed"
    assert result.alternatives[0]["report"]["timing"]["paired_samples"] == 2
    assert result.alternatives[0]["report"]["candidate"]["cost"] is None
    assert publication.closures[-1][0] == "completed"


def test_resource_cutoff_keeps_published_search_evidence_and_never_dispatches(function_spec):
    reference, candidate = candidates(function_spec, ["custom-small"])
    rows = [{"input": {"text": "a"}}, {"input": {"text": "b"}}]
    observations = {
        (candidate.digest, "search:development"): observed(rows),
        (reference.digest, "reference:train"): observed(rows),
    }
    publication = Publication(function_spec, {"custom-small": "pin", "reference": "pin"})

    async def forbidden(*args, **kwargs):
        raise AssertionError("cutoff dispatched")

    result = asyncio.run(
        finalize_reports(
            function_spec,
            [reference, candidate],
            [Measurement(candidate.digest, 1, None, 10, 2, 2, primary_successes=2)],
            reference,
            Measurement(reference.digest, 1, None, 20, 2, 2),
            rows,
            forbidden,
            observations,
            options=FinalizationOptions(report=ReportOptions(identity="run")),
            publication=publication,
            remaining=lambda: 60,
            quality_reliable=True,
            can_measure=lambda: False,
            cutoff_reason=lambda: "budget_exhausted",
        )
    )
    assert result.outcome == "budget_exhausted"
    assert len(publication.saved) == 1
    assert publication.closures == [("budget_exhausted", None)]
    assert result.alternatives[0]["report"]["input_provenance"] == ["synthetic"]


def test_standard_timing_profile_preserves_latency_objective_exception():
    from seldon_compiler.contracts import SearchPreferences
    from seldon_compiler.report_finalization import standard_runtime_policy, standard_timing_profile

    assert (
        standard_runtime_policy(SearchPreferences(objective="quality")) == "parallel-evaluation-v1"
    )
    assert standard_runtime_policy(SearchPreferences(objective="latency")) is None
    assert standard_runtime_policy(SearchPreferences(max_p95_ms=100)) is None
    assert standard_runtime_policy(SearchPreferences(max_latency_ratio=0.8)) is None
    assert standard_timing_profile() == {
        "arm": "F",
        "samples": 20,
        "passes": 1,
        "concurrency": 4,
        "submission_concurrency": 8,
        "calibration_concurrency": 8,
        "dependency_wakeups": True,
    }

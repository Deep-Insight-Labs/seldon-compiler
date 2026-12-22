"""Production batch measurement shares execution, scoring and durable evidence semantics."""

import asyncio
import json
from dataclasses import asdict
from pathlib import Path

import pytest
from measurement_cases import measurement_case

from seldon_compiler.contracts import canonical
from seldon_compiler.measurement import MeasurementOptions, MeasurementState, measure_batch


class Batch:
    def __init__(self, execute):
        self.execute = execute
        self.ensures = []

    async def ensure(self, plan, rows, phase, **kwargs):
        self.ensures.append((plan.digest, phase, kwargs["existing_only"]))


class Aggregates:
    def __init__(self):
        self.values = {}

    async def load(self, key):
        return self.values.get(key)

    async def save(self, key, value):
        self.values.setdefault(key, value)


OPTIONS = MeasurementOptions(
    reporting=True,
    contract=True,
    task_mode=True,
    selection_v2=True,
    workload_fidelity=True,
    task_metrics=True,
    conditional_workflows=True,
    span_grounding=True,
    semantics="evaluation-semantics-v3",
)


def test_measured_results_and_observations_match_pre_extraction_goldens():
    cases = json.loads((Path(__file__).parent / "fixtures" / "measurement_phase.json").read_text())

    async def scenario():
        for kind, expected in cases.items():
            case = measurement_case(kind)
            state = MeasurementState()
            measured = await measure_batch(
                case["plan"],
                case["rows"],
                "search:structural",
                spec=case["spec"],
                reference=case["reference"],
                scorer=case["scorer"],
                options=OPTIONS,
                state=state,
                execution=Batch(case["one"]),
                selection_context=case["selection_context"],
            )
            assert (
                canonical(
                    {
                        "measurement": asdict(measured),
                        "observations": state.observations[
                            (case["plan"].digest, "search:structural")
                        ],
                    }
                )
                == expected
            )

    asyncio.run(scenario())


def test_cached_aggregate_restores_evidence_without_execution_or_reassessment():
    async def scenario():
        case, aggregates = measurement_case(), Aggregates()
        state = MeasurementState()
        args = dict(
            spec=case["spec"],
            reference=case["reference"],
            scorer=case["scorer"],
            options=OPTIONS,
            state=state,
            aggregates=aggregates,
            selection_context=case["selection_context"],
        )
        first = await measure_batch(
            case["plan"], case["rows"], "search:structural", execution=Batch(case["one"]), **args
        )

        async def forbidden(*args, **kwargs):
            raise AssertionError("cached evidence dispatched work")

        second_state = MeasurementState()
        args["state"] = second_state
        second = await measure_batch(
            case["plan"], case["rows"], "search:structural", execution=Batch(forbidden), **args
        )
        assert second == first
        assert second_state.observations == state.observations
        assert second_state.mismatches == state.mismatches

    asyncio.run(scenario())


def test_cancellation_drains_all_started_batch_executions():
    async def scenario():
        case = measurement_case()
        started = asyncio.Event()
        active = 0

        async def execute(*args, **kwargs):
            nonlocal active
            active += 1
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                active -= 1

        task = asyncio.create_task(
            measure_batch(
                case["plan"],
                case["rows"],
                "search:structural",
                spec=case["spec"],
                reference=case["reference"],
                scorer=case["scorer"],
                options=OPTIONS,
                state=MeasurementState(),
                execution=Batch(execute),
                selection_context=case["selection_context"],
            )
        )
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert active == 0

    asyncio.run(scenario())


def test_unpriced_execution_keeps_unknown_cost_with_real_quality_and_latency():
    async def scenario():
        case = measurement_case()

        async def unpriced(*args, **kwargs):
            result, _ = await case["one"](*args, **kwargs)
            return result, None

        measured = await measure_batch(
            case["plan"],
            case["rows"],
            "search:structural",
            spec=case["spec"],
            reference=case["reference"],
            scorer=case["scorer"],
            options=OPTIONS,
            state=MeasurementState(),
            execution=Batch(unpriced),
            selection_context=case["selection_context"],
        )
        assert measured.cost is None
        assert measured.quality is not None and measured.p95_ms is not None

    asyncio.run(scenario())


def test_terminal_local_admission_error_is_not_candidate_failure():
    class UnknownDispatch(ValueError):
        pass

    async def scenario():
        case = measurement_case()

        async def fail(*args, **kwargs):
            raise UnknownDispatch("uncertain_attempt")

        batch = Batch(fail)
        batch.terminal_exceptions = (UnknownDispatch,)
        state = MeasurementState()
        with pytest.raises(UnknownDispatch, match="uncertain_attempt"):
            await measure_batch(
                case["plan"],
                case["rows"],
                "search:structural",
                spec=case["spec"],
                reference=case["reference"],
                scorer=case["scorer"],
                options=OPTIONS,
                state=state,
                execution=batch,
                selection_context=case["selection_context"],
            )
        assert not state.observations
        assert not state.failures_seen

    asyncio.run(scenario())


def test_parallel_timing_runs_real_execution_arms_concurrently_without_scoring():
    async def scenario():
        case = measurement_case()
        active = peak = 0

        async def execute(*args, **kwargs):
            nonlocal active, peak
            assert kwargs["score"] is False
            active += 1
            peak = max(active, peak)
            try:
                await asyncio.sleep(0.01)
                return await case["one"](*args, **kwargs)
            finally:
                active -= 1

        measured = await measure_batch(
            case["plan"],
            case["rows"],
            "timing:candidate:0",
            spec=case["spec"],
            reference=case["reference"],
            scorer=case["scorer"],
            options=MeasurementOptions(parallel_timing=True),
            state=MeasurementState(),
            execution=Batch(execute),
            timing=True,
        )
        assert peak == len(case["rows"])
        assert active == 0 and measured.samples == len(case["rows"])

    asyncio.run(scenario())


def test_failed_mixed_price_attempt_preserves_lower_and_unknown_upper():
    from seldon_compiler.assessment import ExecutionFailure
    from seldon_compiler.report_metrics import attempt_cost_bounds

    async def scenario():
        case = measurement_case()

        async def failed(*args, **kwargs):
            error = ExecutionFailure("failed", "output_schema", charge=0.2)
            error.accounting_complete = False
            raise error

        state = MeasurementState()
        await measure_batch(
            case["plan"],
            case["rows"][:1],
            "search:mixed",
            spec=case["spec"],
            reference=case["reference"],
            scorer=case["scorer"],
            options=OPTIONS,
            state=state,
            execution=Batch(failed),
            selection_context=case["selection_context"],
        )
        observed = state.observations[(case["plan"].digest, "search:mixed")]
        assert attempt_cost_bounds(observed) == (0.2, None, True)

    asyncio.run(scenario())

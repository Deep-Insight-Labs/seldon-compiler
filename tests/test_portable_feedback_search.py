"""Shared feedback rounds dispatch real proposals and replay completed work."""

import asyncio
from copy import deepcopy

import pytest
from feedback_cases import feedback_case, instruction_child

from seldon_compiler.feedback import propose_feedback
from seldon_compiler.feedback_search import run_feedback
from seldon_compiler.planning import Available, ResourceBound
from seldon_compiler.search import Measurement


def test_feedback_rounds_validate_real_children_and_replay_without_dispatch():
    case = feedback_case()
    plans = [case["parent"]]
    checkpoints, calls, measurements = {}, [], []
    train = [row for row in case["rows"] if row["role"] == "training"]
    development = [row for row in case["rows"] if row["role"] == "development"]

    def measured(plan):
        return Measurement(plan.digest, 0.8, 0.01, 10, 2, 2)

    async def checkpoint(key, value=None):
        if value is not None:
            checkpoints.setdefault(key, deepcopy(value))
        return deepcopy(checkpoints.get(key))

    async def measure(plan, rows, phase):
        assert all(
            row["role"] == ("training" if "training" in phase else "development") for row in rows
        )
        measurements.append((plan.digest, phase))
        return measured(plan)

    async def propose(parent, rows, observations, round_index, parent_index):
        class Transport:
            async def call(self, model, payload, **kwargs):
                assert model == "reflection-role"
                calls.append(kwargs["operation"])
                return {
                    "plans": [
                        instruction_child(
                            parent, f"Refine {round_index}:{parent_index}"
                        ).model_dump()
                    ]
                }

        return await propose_feedback(
            case["spec"],
            parent,
            rows,
            observations,
            Transport(),
            case["models"],
            [],
            model="reflection-role",
            round_index=round_index,
            parent_index=parent_index,
            objective="quality",
        )

    async def available():
        return Available(100, "10", 100)

    async def emit(**event):
        pass

    async def run():
        return await run_feedback(
            plans,
            [measured(case["parent"])],
            train,
            development,
            measure=measure,
            propose=propose,
            templates=lambda parent: [],
            observations=lambda *_: [],
            available=available,
            pipeline_bound=lambda *_: ResourceBound(10, "1", 1, 1),
            candidate_bound=lambda *_: ResourceBound(2, ".1", 1, 1),
            checkpoint=checkpoint,
            rank=lambda values: values,
            emit=emit,
        )

    async def scenario():
        result = await run()
        assert result.reason == "feedback_complete"
        assert len(result.measurements) == 3 and len(plans) == 4
        before = (list(calls), list(measurements), deepcopy(checkpoints))
        replay = await run()
        assert replay == result
        assert (calls, measurements, checkpoints) == before

    asyncio.run(scenario())
    assert len(calls) == 3 and len(set(calls)) == 3


def test_unknown_pipeline_cost_refuses_before_measurement_or_proposal():
    case = feedback_case()

    async def forbidden(*args, **kwargs):
        raise AssertionError("unfunded dispatch")

    async def checkpoint(key, value=None):
        return value

    async def available():
        return Available(100, "10", 100)

    async def emit(**event):
        assert event["reason"] == "unknown_resource_bound"

    async def scenario():
        return await run_feedback(
            [case["parent"]],
            [Measurement(case["parent"].digest, 0.8, 0.01, 10, 2, 2)],
            [{"input": 1, "role": "training"}],
            [{"input": 2, "role": "development"}],
            measure=forbidden,
            propose=forbidden,
            templates=lambda _: [],
            observations=lambda *_: [],
            available=available,
            pipeline_bound=lambda *_: ResourceBound(2, None, 1, 1),
            candidate_bound=forbidden,
            checkpoint=checkpoint,
            rank=lambda values: values,
            emit=emit,
        )

    assert asyncio.run(scenario()).reason == "unknown_resource_bound"


def test_training_validation_overlap_refuses_before_checkpoint():
    case = feedback_case()

    async def forbidden(*args, **kwargs):
        raise AssertionError("overlap reached callback")

    with pytest.raises(ValueError, match="feedback_validation_overlap"):
        asyncio.run(
            run_feedback(
                [case["parent"]],
                [],
                [{"input": 1, "role": "training"}],
                [{"input": 1, "role": "training"}],
                measure=forbidden,
                propose=forbidden,
                templates=forbidden,
                observations=forbidden,
                available=forbidden,
                pipeline_bound=forbidden,
                candidate_bound=forbidden,
                checkpoint=forbidden,
                rank=forbidden,
                emit=forbidden,
                validation_role="training",
            )
        )

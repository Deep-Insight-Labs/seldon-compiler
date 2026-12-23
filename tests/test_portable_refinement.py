"""Actual GEPA and task-metric refinement through awaited customer seams."""

import asyncio

import pytest
from seldon_runtime.executor import Execution

from seldon_compiler.contracts import EvaluationFunction, FunctionSpec, Plan, Step, digest
from seldon_compiler.local_state import LocalStateError
from seldon_compiler.refinement import apply_texts, editable_texts, refine, refine_task


def case():
    spec = FunctionSpec(
        calls=[
            {
                "id": "original",
                "model": "reference",
                "messages": [
                    {"role": "system", "content": "Return an answer field."},
                ],
            }
        ],
        inputs={},
        output_schema={"type": "object"},
    )
    parent = Plan(steps=[Step(id="answer", op="llm", model="customer", call="original")])
    train = [{"group": f"train{i}", "input": {"text": f"training {i}"}} for i in range(4)]
    dev = [{"group": f"dev{i}", "input": {"text": f"development {i}"}} for i in range(4)]
    expected = {digest(row["input"]): {"answer": "correct"} for row in train + dev}
    return spec, parent, train, dev, expected


async def reflect(value, proposal):
    return {"components": {key: "Return corrected JSON." for key in value["editable"]}}


def test_real_gepa_preserves_structure_and_bounded_work():
    async def scenario():
        spec, parent, train, dev, expected = case()
        executions, proposals = [], []

        async def execute(plan, item, phase):
            executions.append((item["group"], phase))
            correct = "corrected" in (plan.steps[0].prompt or "")
            return Execution({"answer": "correct" if correct else "wrong"}, 1, 1), 0

        async def record_reflection(value, proposal):
            proposals.append(proposal)
            return await reflect(value, proposal)

        frozen = spec.digest
        children = await refine(parent, spec, train, dev, expected, execute, record_reflection)
        assert children and len(children) <= 2
        assert len(executions) <= 64 and len(proposals) <= 2
        assert spec.digest == frozen and parent.steps[0].prompt is None
        for child in children:
            assert child.steps[0].model == "customer"
            assert child.steps[0].call == "original"
            assert child.steps[0].instruction_mode == "append_instruction"

    asyncio.run(scenario())


@pytest.mark.parametrize("seam", ["pending_exceptions", "terminal_exceptions"])
def test_real_gepa_propagates_explicit_control_flow_before_another_call(seam):
    class Pending(ValueError):
        pass

    failure = (
        Pending("work_pending") if seam == "pending_exceptions" else LocalStateError("cost_limit")
    )

    async def scenario():
        spec, parent, train, dev, expected = case()
        seen = []

        async def execute(*args):
            seen.append(True)
            raise failure

        with pytest.raises(type(failure)) as caught:
            await refine(
                parent, spec, train, dev, expected, execute, reflect, **{seam: (type(failure),)}
            )
        assert caught.value is failure and len(seen) == 1

    asyncio.run(scenario())


def test_real_gepa_cancellation_drains_async_cleanup_before_return():
    async def scenario():
        spec, parent, train, dev, expected = case()
        entered, cleaning, release, finished = (asyncio.Event() for _ in range(4))
        executions = []

        async def execute(*args):
            executions.append(True)
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                cleaning.set()
                await release.wait()
                finished.set()

        task = asyncio.create_task(refine(parent, spec, train, dev, expected, execute, reflect))
        try:
            await asyncio.wait_for(entered.wait(), 5)
            task.cancel()
            await asyncio.wait_for(cleaning.wait(), 5)
            assert not task.done()
            task.cancel()  # Repeated cancellation must not detach settlement.
            await asyncio.sleep(0)
            assert not task.done()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
        assert finished.is_set() and len(executions) == 1

    asyncio.run(scenario())


def test_task_refinement_isolates_labels_and_propagates_budget():
    async def scenario():
        spec, parent, _, _, _ = case()
        spec = spec.model_copy(
            update={
                "evaluation": EvaluationFunction(
                    instructions="Classify",
                    metric="binary_f1",
                    positive_label=True,
                    prediction_path="/decision",
                )
            }
        )
        train = [{"input": {"id": "train"}, "expected": True, "labeled": True, "role": "training"}]
        dev = [
            {
                "input": {"id": f"dev{i}", "n": i},
                "expected": i < 3,
                "labeled": True,
                "role": "development",
            }
            for i in range(8)
        ]
        dev.append(
            {
                "input": {"id": "confirmation"},
                "expected": True,
                "labeled": True,
                "role": "confirmation",
            }
        )

        async def execute(plan, item, phase):
            assert item["role"] != "confirmation"
            n = item["input"].get("n", 0)
            return Execution({"decision": n < 4 if plan.steps[0].prompt else n == 0}, 1, 1), 0

        async def propose(value, proposal):
            assert all(row["input"]["id"] == "train" for row in value["feedback"])
            return await reflect(value, proposal)

        assert (
            len(await refine(parent, spec, train, dev, {}, execute, propose, task_metrics=True))
            == 1
        )

        async def unavailable(*args):
            raise LocalStateError("cost_limit")

        with pytest.raises(LocalStateError, match="cost_limit"):
            await refine_task(
                parent,
                spec,
                train,
                dev,
                unavailable,
                propose,
                terminal_exceptions=(LocalStateError,),
            )

    asyncio.run(scenario())


def test_editable_fields_keep_only_declared_additive_instructions():
    _, parent, *_ = case()
    child = apply_texts(parent, {"answer": "Preserve original rules."})
    assert editable_texts(child) == {"answer": "Preserve original rules."}
    assert child.steps[0].instruction_mode == "append_instruction"
    for texts in ({"unexpected": "text"}, {"answer": ""}, {"answer": "x" * 16385}):
        with pytest.raises(ValueError, match="invalid_prompt_mutation"):
            apply_texts(parent, texts)

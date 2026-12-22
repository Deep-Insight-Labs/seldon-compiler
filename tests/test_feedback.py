"""Real feedback reflection keeps scope, frozen bytes and bounded repair."""

import asyncio
import json
from copy import deepcopy
from pathlib import Path

import pytest
from feedback_cases import feedback_case, instruction_child

from seldon_compiler.contracts import canonical, digest
from seldon_compiler.feedback import feedback_payload, propose_feedback
from seldon_compiler.feedback_guidance import structure_preserving


@pytest.mark.parametrize("kind", ["legacy", "references", "guided", "primitive", "native"])
def test_historical_payload_and_training_boundary(kind):
    case = feedback_case(kind)
    payload = feedback_payload(**case)
    goldens = json.loads(Path(__file__).with_name("feedback_goldens.json").read_text())
    assert digest(payload) == goldens[kind]
    body = json.loads(payload["messages"][1]["content"])
    assert "HELD_OUT_SECRET" not in canonical(payload)
    assert len(body["training_feedback"]) == 8
    assert len(canonical(body["training_feedback"]).encode()) <= 32768
    if kind in {"guided", "primitive", "native"}:
        assert sum(example["kind"] == "near_miss" for example in body["training_feedback"]) == 4


def test_narrow_feedback_preserves_structure_and_reports_refused_changes():
    case = feedback_case()
    parent = case["parent"]
    valid = instruction_child(parent)
    invalid = parent.model_copy(
        update={"steps": [parent.steps[0].model_copy(update={"model": "reference"})]}
    )
    refused, calls = [], []

    class Transport:
        async def call(self, model, payload, **kwargs):
            calls.append(model)
            return {"plans": [invalid.model_dump(), valid.model_dump(), valid.model_dump()]}

    async def scenario():
        async def on_invalid(*value):
            refused.append(value)

        return await propose_feedback(
            **case,
            transport=Transport(),
            primitives=[],
            model="reflection-role",
            round_index=0,
            parent_index=0,
            constraint_guided={"target": {"constraints": []}},
            on_invalid=on_invalid,
        )

    result = asyncio.run(scenario())
    assert [plan.digest for plan in result] == [valid.digest]
    assert structure_preserving(parent, valid, case["spec"])
    assert calls == ["reflection-role"]
    assert [reason for _, reason in refused] == ["feedback_scope_violation"]


@pytest.mark.parametrize("pending_operation", ["initial", "repair"])
def test_pending_feedback_reuses_frozen_request_before_bounded_novelty_repair(pending_operation):
    case = feedback_case()
    parent, child = case["parent"], instruction_child(case["parent"])
    records, calls, refused = {}, [], []
    pending = False

    class Pending(RuntimeError):
        pass

    async def checkpoint(key, value=None):
        if value is not None:
            records.setdefault(key, deepcopy(value))
        return deepcopy(records.get(key))

    class Transport:
        async def call(self, model, payload, *, operation, **kwargs):
            nonlocal pending
            assert model == "reflection-role" and kwargs["protect_qualification"]
            assert records[operation + ":request"] == {"payload": payload}
            calls.append((operation, canonical(payload)))
            repair = operation.endswith(":novelty-repair")
            if not pending and repair == (pending_operation == "repair"):
                pending = True
                raise Pending()
            return {"plans": [(child if repair else parent).model_dump()]}

    def duplicate(plan, accepted):
        if plan.digest == parent.digest:
            raise ValueError("execution_duplicate_candidate")

    async def on_invalid(*value):
        refused.append(value)

    async def run(payload):
        return await propose_feedback(
            **case,
            transport=Transport(),
            primitives=[],
            model="reflection-role",
            round_index=0,
            parent_index=0,
            payload=payload,
            checkpoint=checkpoint,
            validate_extra=duplicate,
            on_invalid=on_invalid,
        )

    async def scenario():
        with pytest.raises(Pending):
            await run(feedback_payload(**case))
        changed = feedback_payload(**case)
        changed["messages"][0]["content"] += " Later live context."
        return await run(changed)

    result = asyncio.run(scenario())
    assert [plan.digest for plan in result] == [child.digest]
    for operation, _ in calls:
        assert len({body for name, body in calls if name == operation}) == 1
    assert len(records) == 2
    assert len(calls) == (3 if pending_operation == "initial" else 4)
    assert all(reason == "execution_duplicate_candidate" for _, reason in refused)


def test_initial_provider_error_propagates_without_hidden_retry():
    case = feedback_case()
    calls = []

    class Transport:
        async def call(self, *args, **kwargs):
            calls.append(kwargs)
            raise TimeoutError()

    with pytest.raises(TimeoutError):
        asyncio.run(
            propose_feedback(
                **case,
                transport=Transport(),
                primitives=[],
                model="reflection-role",
                round_index=0,
                parent_index=0,
            )
        )
    assert len(calls) == 1

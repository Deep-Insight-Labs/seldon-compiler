"""The real structural proposer dispatches explicit roles and bounds repair work."""

import asyncio
import json
from copy import deepcopy
from pathlib import Path

import pytest
from wheel_probe import make_structural_plan

from seldon_compiler.contracts import digest
from seldon_compiler.proposals import proposal_payload, propose_programs


class Transport:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    async def call(self, model, payload, **options):
        self.calls.append((model, deepcopy(payload), options))
        result = self.responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


@pytest.fixture
def structural_plan(function_spec):
    return make_structural_plan(function_spec)


def run_proposals(spec, transport, *, repair=True, **options):
    events, approvals = [], []

    async def emit(event):
        events.append(event)

    async def allow_repair():
        approvals.append(True)
        return repair

    result = asyncio.run(
        propose_programs(
            spec,
            ["candidate"],
            [],
            transport,
            emit,
            allow_repair,
            model="proposal-role",
            contract="structural-proposal-v3",
            **options,
        )
    )
    return result, events, approvals


def invalid_plan(spec):
    return {
        "steps": [{"id": "answer", "op": "llm", "call": spec.calls[0].id, "model": "unapproved"}]
    }


def test_structural_repair_keeps_typed_program_and_uses_only_explicit_model(
    function_spec, structural_plan
):
    transport = Transport(
        {"plans": [invalid_plan(function_spec)]}, {"plans": [structural_plan.model_dump()]}
    )
    result, events, approvals = run_proposals(function_spec, transport)
    assert [plan.digest for plan in result] == [structural_plan.digest]
    assert approvals == [True]
    assert [model for model, _, _ in transport.calls] == ["proposal-role", "proposal-role"]
    assert [options["operation"] for _, _, options in transport.calls] == [
        "propose:structures:v2",
        "propose:repair:v2",
    ]
    assert all(options["protect_qualification"] for _, _, options in transport.calls)
    assert [event.kind for event in events] == ["rejected", "candidate"]
    assert events[-1].creation_method == "model_repair"
    assert len(result[0].steps) == 2


def test_repair_refusal_never_dispatches_a_second_call(function_spec):
    transport = Transport({"plans": [invalid_plan(function_spec)]})
    result, events, approvals = run_proposals(function_spec, transport, repair=False)
    assert result == [] and approvals == [True]
    assert len(transport.calls) == 1
    assert [event.kind for event in events] == ["rejected"]


def test_repair_failure_preserves_already_valid_candidates(function_spec, structural_plan):
    transport = Transport(
        {"plans": [structural_plan.model_dump(), invalid_plan(function_spec)]}, TimeoutError()
    )
    result, events, _ = run_proposals(function_spec, transport)
    assert [plan.digest for plan in result] == [structural_plan.digest]
    assert len(transport.calls) == 2
    assert events[-1].reason == "structural_repair_unavailable"


def test_initial_timeout_is_unavailable_and_does_not_retry(function_spec):
    transport = Transport(TimeoutError())
    result, events, approvals = run_proposals(function_spec, transport)
    assert not result and not approvals
    assert len(transport.calls) == 1
    assert events[0].reason == "structural_proposal_unavailable"


def test_explicit_model_is_required_before_dispatch(function_spec):
    transport = Transport()

    async def unused(*args):
        raise AssertionError("no callback should run")

    with pytest.raises(ValueError, match="proposal_model_required"):
        asyncio.run(propose_programs(function_spec, [], [], transport, unused, unused, model=None))
    assert not transport.calls


@pytest.mark.parametrize(
    "contract", [None, "structural-proposal-v2", "structural-proposal-v3", "structural-proposal-v4"]
)
def test_production_prompt_bytes_remain_frozen(function_spec, contract):
    expected = json.loads(Path(__file__).with_name("proposal_goldens.json").read_text())
    assert (
        digest(proposal_payload(function_spec, ["candidate"], [], guidance=contract))
        == expected[contract or "legacy"]
    )

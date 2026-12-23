"""The real search-round lifecycle preserves decisions across coordinator replay."""

import asyncio
from copy import deepcopy

import pytest

from seldon_compiler.round_execution import DispatchResult, RoundRecord, execute_round
from seldon_compiler.search import candidates


class State:
    def __init__(self, events, *, records=None, cutoff=None):
        self.events = events
        self.records = deepcopy(records or {})
        self.reason = cutoff

    def cutoff(self):
        return self.reason

    async def checkpoint(self, key, value=None):
        self.events.append(("read" if value is None else "write", key))
        if value is not None:
            self.records.setdefault(key, deepcopy(value))
        return deepcopy(self.records.get(key))


class Execution:
    def __init__(self, events, measurement, *, pending=False, refused=(), timeout=False):
        self.events, self.measurement = events, measurement
        self.pending, self.refused, self.timeout = pending, list(refused), timeout
        self.job_ids = ["evaluation-job-alpha", "evaluation-job-omega"]

    async def authorize(self, planned, members):
        self.events.append(("authorize", tuple(p.digest for p in members)))
        return self.refused

    async def ensure(self, members, *, existing_only):
        self.events.append(("ensure", existing_only))
        return DispatchResult(pending=self.pending, jobs=self.job_ids[: len(members)])

    async def measure(self, plan):
        self.events.append(("measure", plan.digest))
        if self.timeout:
            raise TimeoutError
        return self.measurement(plan.digest, cost=None)


class Observer:
    def __init__(self, events):
        self.events = events

    async def waiting(self, jobs):
        self.events.append(("waiting", tuple(jobs)))

    async def started(self, plan, mode, current):
        self.events.append(("started", plan.digest, len(current)))

    async def completed(self, plan, measured, mode, current):
        self.events.append(("completed", plan.digest, len(current)))
        assert current[-1] is measured

    async def timed_out(self, plan):
        self.events.append(("timeout", plan.digest))


@pytest.fixture
def round_case(function_spec, measurement):
    plans = candidates(function_spec, ["small", "fast"])[1:3]
    planned = {
        "round": RoundRecord("0:0", [p.digest for p in plans], "frozen-evidence").as_dict(),
        "snapshot": {"selection": [{"candidate": p.digest, "mode": "warm_start"} for p in plans]},
    }
    events = []
    state = State(events)
    execution = Execution(events, measurement)
    observer = Observer(events)
    return plans, planned, events, state, execution, observer


def run(case, *, current=None, durable=True, eligible=None, space=None):
    plans, planned, _, state, execution, observer = case
    current = [] if current is None else current
    result = asyncio.run(
        execute_round(
            "0:0",
            planned,
            current=current,
            eligible=list(plans) if eligible is None else eligible,
            space=list(plans) if space is None else space,
            durable=durable,
            state=state,
            execution=execution,
            observer=observer,
        )
    )
    return result, current


def test_round_reauthorizes_then_dispatches_harvests_every_member_and_closes(round_case):
    plans, _, events, state, _, _ = round_case
    result, current = run(round_case)
    assert not result.pending and result.reason is None
    assert events == [
        ("read", "round_closed:v1:0:0"),
        ("read", "round_dispatched:v1:0:0"),
        ("authorize", tuple(p.digest for p in plans)),
        ("ensure", False),
        ("write", "round_dispatched:v1:0:0"),
        ("started", plans[0].digest, 0),
        ("measure", plans[0].digest),
        ("completed", plans[0].digest, 1),
        ("started", plans[1].digest, 1),
        ("measure", plans[1].digest),
        ("completed", plans[1].digest, 2),
        ("write", "round_closed:v1:0:0"),
    ]
    closed = state.records["round_closed:v1:0:0"]
    assert closed["state"] == "closed"
    assert closed["members"] == [p.digest for p in plans]
    assert closed["evidence_version"] == "frozen-evidence"
    assert closed["terminal"] == {p.digest: "measured" for p in plans}
    assert closed["closed_evidence_version"]
    assert all(m.cost is None for m in current)


def test_closed_round_replay_never_redispatches_or_rewrites_its_record(round_case):
    run(round_case)
    _, _, events, state, _, _ = round_case
    closed = deepcopy(state.records["round_closed:v1:0:0"])
    events.clear()
    result, current = run(round_case)
    assert not result.pending and len(current) == 2
    assert not any(e[0] in {"authorize", "ensure", "write"} for e in events)
    assert state.records["round_closed:v1:0:0"] == closed


def test_pending_round_persists_dispatch_before_yield_and_resumes_without_new_authorization(
    round_case,
):
    _, _, events, state, execution, _ = round_case
    execution.pending = True
    result, current = run(round_case)
    assert result.pending and not current
    assert events[-2:] == [
        ("write", "round_dispatched:v1:0:0"),
        ("waiting", tuple(execution.job_ids)),
    ]
    assert set(execution.job_ids).isdisjoint(round_case[1]["round"]["members"])
    assert "round_closed:v1:0:0" not in state.records
    execution.pending = False
    events.clear()
    result, current = run(round_case)
    assert not result.pending and len(current) == 2
    assert not any(e[0] == "authorize" for e in events)
    assert "round_closed:v1:0:0" in state.records


def test_reduced_live_authority_closes_without_dispatch(round_case):
    _, _, events, state, execution, _ = round_case
    execution.refused = ["insufficient_money"]
    result, current = run(round_case)
    assert result.reason == "insufficient_money" and not current
    assert not any(e[0] in {"ensure", "measure"} for e in events)
    assert (
        state.records["round_closed:v1:0:0"]["incomplete"] == "dispatch_refused:insufficient_money"
    )
    assert "closed_evidence_version" not in state.records["round_closed:v1:0:0"]


def test_cutoff_harvests_only_existing_work_then_records_incomplete_close(round_case):
    _, _, events, state, _, _ = round_case
    state.reason = "provider_capacity"
    result, current = run(round_case)
    assert result.reason == "report_cutoff" and len(current) == 2
    assert ("ensure", True) in events
    assert not any(e[0] == "authorize" for e in events)
    assert state.records["round_closed:v1:0:0"]["incomplete"] == "provider_capacity"
    assert state.records["report_resource_cutoff"] == {"reason": "provider_capacity"}


def test_timeout_preserves_unclosed_round_for_recovery(round_case):
    _, _, events, state, execution, _ = round_case
    execution.timeout = True
    result, current = run(round_case)
    assert result.reason == "insufficient_time" and not current
    assert events[-1][0] == "timeout"
    assert "round_closed:v1:0:0" not in state.records


def test_legacy_round_has_no_durable_side_effects(round_case):
    _, _, events, state, _, _ = round_case
    result, current = run(round_case, durable=False)
    assert result.reason is None and len(current) == 2
    assert not state.records
    assert not any(e[0] in {"read", "write", "ensure", "authorize"} for e in events)


def test_replay_restores_plans_before_dispatch_and_skips_already_harvested_members(
    round_case, measurement
):
    plans, planned, events, _, _, _ = round_case
    planned["plans"] = [p.model_dump() for p in plans]
    eligible, space = [], []
    current = [measurement(plans[0].digest)]
    result, current = run(round_case, current=current, eligible=eligible, space=space)
    assert result.reason is None and len(current) == 2
    assert eligible == plans and space == plans
    assert ("measure", plans[0].digest) not in events


def test_crash_after_refusal_close_replays_refusal_without_entering_measurement(round_case):
    _, _, events, state, execution, _ = round_case
    execution.refused = ["insufficient_money"]
    checkpoint = state.checkpoint

    async def crash_after_commit(key, value=None):
        result = await checkpoint(key, value)
        if value is not None and key == "round_closed:v1:0:0":
            raise RuntimeError("coordinator_crashed_after_commit")
        return result

    state.checkpoint = crash_after_commit
    with pytest.raises(RuntimeError, match="coordinator_crashed_after_commit"):
        run(round_case)
    closed = deepcopy(state.records["round_closed:v1:0:0"])
    state.checkpoint = checkpoint
    # Later capacity does not grant a refused frozen round new dispatch authority.
    execution.refused = []
    events.clear()
    result, current = run(round_case)
    assert result.reason == "insufficient_money" and not result.pending
    assert not current
    assert events == [("read", "round_closed:v1:0:0")]
    assert state.records["round_closed:v1:0:0"] == closed
    assert "round_dispatched:v1:0:0" not in state.records

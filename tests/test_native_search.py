"""Native hosted/local search shares durable planning and complete-round ordering."""

import asyncio

from seldon_compiler import planning
from seldon_compiler.contracts import SearchPreferences
from seldon_compiler.native_search import promote_screen, search_rounds
from seldon_compiler.round_execution import DispatchResult
from seldon_compiler.search import candidates


class IO:
    def __init__(self, plans, measurement):
        self.values = {}
        self.events = []
        self.plans = plans
        self.measurement = measurement
        self.refused = []

    async def checkpoint(self, key, value=None):
        if value is not None:
            self.events.append(("save", key))
            self.values.setdefault(key, value)
        return self.values.get(key)

    def cutoff(self):
        return None

    async def begin(self, round_id):
        self.events.append(("begin", round_id))

    async def available(self):
        return planning.Available(100, "100", 100), {"live_jobs": 0}

    async def bounds(self, unmeasured):
        return {p.digest: planning.ResourceBound(1, "0.1", 1, 1) for p in unmeasured}

    async def planned(self, round_id, snapshot):
        self.events.append(("planned", round_id))

    async def stopped(self, round_id, reason, snapshot):
        self.events.append(("stopped", reason))

    async def pending(self, round_id, reason):
        self.events.append(("pending", reason))

    async def authorize(self, planned, members):
        self.events.append(("authorize", tuple(p.digest for p in members)))
        return self.refused

    async def ensure(self, members, *, existing_only):
        self.events.append(("ensure", tuple(p.digest for p in members)))
        return DispatchResult(False, ["different-job-id"])

    async def measure(self, plan):
        self.events.append(("measure", plan.digest))
        return self.measurement(plan.digest)

    async def started(self, *args):
        pass

    async def completed(self, *args):
        pass

    async def timed_out(self, *args):
        pass

    async def waiting(self, *args):
        pass


async def run(io, plans, current):
    return await search_rounds(
        0,
        space=plans,
        eligible=plans,
        current=current,
        reference=current[0],
        policy=SearchPreferences(objective="quality"),
        versions={},
        report_mode=True,
        quality_reliable=True,
        seed=7,
        durable=True,
        state=io,
        execution=io,
        observer=io,
        planning_io=io,
    )


def test_planning_closes_complete_round_before_next_decision_and_replays(
    function_spec, measurement
):
    async def scenario():
        plans = candidates(function_spec, ["small", "fast", "third"])
        current = [measurement(plans[0].digest)]
        io = IO(plans, measurement)
        assert (await run(io, plans, current)).reason == planning.SPACE_EXHAUSTED
        assert {m.key for m in current} == {p.digest for p in plans}
        assert io.events.index(("save", "round_closed:v1:0:0")) < io.events.index(("begin", "0:1"))
        assert io.events.index(("save", "round:v1:0:0")) < next(
            i for i, e in enumerate(io.events) if e[0] == "ensure"
        )
        dispatched = len([e for e in io.events if e[0] == "ensure"])
        restored = [measurement(plans[0].digest)]
        assert (await run(io, plans, restored)).reason == planning.SPACE_EXHAUSTED
        assert len([e for e in io.events if e[0] == "ensure"]) == dispatched
        assert restored == current

    asyncio.run(scenario())


def test_refused_round_does_not_dispatch_on_initial_run_or_replay(function_spec, measurement):
    async def scenario():
        plans = candidates(function_spec, ["small"])
        io = IO(plans, measurement)
        io.refused = [planning.INSUFFICIENT_MONEY]
        for _ in range(2):
            result = await run(io, plans, [measurement(plans[0].digest)])
            assert result.reason == planning.INSUFFICIENT_MONEY
        assert not any(e[0] in {"ensure", "measure"} for e in io.events)

    asyncio.run(scenario())


def test_screen_promotion_keeps_direct_baselines(function_spec, measurement):
    plans = candidates(function_spec, ["small", "fast", "third"])
    current = [measurement(p.digest, quality=0.5 + index * 0.1) for index, p in enumerate(plans)]
    assert (
        promote_screen(
            plans,
            current,
            plans[0],
            task_mode=True,
            selection_v2=True,
            reporting=True,
            final_screen=False,
            promotion_limit=1,
        )
        == plans
    )

"""Synthetic frozen judge vectors; no provider calls or customer data."""

import copy

from seldon_compiler.contracts import FunctionSpec


def cases():
    for name, semantics, options in [
        ("legacy", None, {"legacy": True}),
        ("independent_v1", None, {}),
        ("independent_v2", "evaluation-semantics-v2", {}),
        ("independent_v3", "evaluation-semantics-v3", {}),
        ("withheld", "evaluation-semantics-v2", {"withheld": True}),
        ("verify_derived", "evaluation-semantics-v2", {"verify": True}),
        ("invalid", None, {"result": {"scores": [True], "feedback": "Invalid."}}),
        ("unresolved", None, {"result": {"unresolved": True}}),
        (
            "not_applicable_v1",
            None,
            {"result": {"scores": ["not_applicable_to_output_contract"], "feedback": "N/A"}},
        ),
        (
            "not_applicable_v2",
            "evaluation-semantics-v2",
            {"result": {"scores": ["not_applicable_to_output_contract"], "feedback": "N/A"}},
        ),
    ]:
        yield name, semantics, options


def spec_for(options):
    model = "openai/gpt-5.6-fixture" if options.get("verify") else "fixture-judge"
    data = {
        "calls": [
            {
                "id": "count",
                "model": model,
                "messages": [{"role": "system", "content": "Count the letter a in the text."}],
            }
        ],
        "inputs": {"text": "aaa"},
        "output_schema": {
            "type": "object",
            "required": ["count"],
            "properties": {"count": {"type": "integer"}},
        },
        "evaluator": "rubric",
        "rubric": {"judge_model": model, "criteria": ["The count is correct."]},
    }
    if not options.get("legacy"):
        data["evaluation"] = {
            "instructions": "Count accurately.",
            "criteria": ["The count is correct."],
            "checks": [{"kind": "schema"}],
            "examples": [{"input": {"text": "aaa"}, "expected": {"count": 3}}]
            if options.get("withheld")
            else [],
            **({"judge_profile": "verify_derived"} if options.get("verify") else {}),
        }
    return FunctionSpec.model_validate(data)


class CapturedJudge:
    def __init__(self, options):
        self.pins = {spec_for(options).calls[0].model: "frozen-pin"}
        self.receipts, self.calls = [], []
        self.result = options.get(
            "result", {"scores": [5], "feedback": "The count is correct.", "unresolved": False}
        )

    async def call(self, model, payload, **kwargs):
        self.calls.append(copy.deepcopy({"model": model, "payload": payload, **kwargs}))
        self.receipts.append({"charge": "0.001", "latency_ms": 12})
        return copy.deepcopy(self.result)


async def capture(scorer_factory, assess):
    results = {}
    for name, semantics, options in cases():
        spec = spec_for(options)
        judge = CapturedJudge(options)
        scorer = scorer_factory(spec, judge, semantics=semantics, workload_fidelity=True)
        try:
            if options.get("withheld"):
                value = await assess(
                    scorer,
                    spec.inputs,
                    {"count": 3},
                    semantic_only=True,
                    withhold_expected=True,
                    replicate="control:0:known_good",
                )
            else:
                value = await scorer.score_result(spec.inputs, {"count": 3})
            outcome = {"result": value}
        except ValueError as exc:
            outcome = {"error": str(exc)}
        results[name] = {
            "calls": judge.calls,
            **outcome,
            "costs": scorer.costs,
            "latencies": scorer.latencies,
        }
    return results

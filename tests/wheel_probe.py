"""Run with ``python -I tests/wheel_probe.py`` after installing a compiler wheel.

This proves the extracted core's installed boundary, not standalone compilation.
It needs no pytest, private source checkout, platform configuration or services.
"""

import asyncio
import importlib.abc
import json
import pkgutil
import runpy
import sys
from importlib.metadata import distribution
from pathlib import Path

FORBIDDEN = frozenset(
    {"seldon", "sqlalchemy", "celery", "redis", "workos", "stripe", "azure", "boto3"}
)


class RejectPlatform(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in FORBIDDEN:
            raise AssertionError("private dependency: " + fullname)


def make_function_spec():
    """Use the supported structured-output producer contract, including bindings."""
    from seldon_compiler.contracts import FunctionSpec

    return FunctionSpec.model_validate(
        {
            "calls": [
                {
                    "id": "classify",
                    "model": "reference",
                    "messages": [{"role": "user", "content": "Classify {{text}}"}],
                }
            ],
            "inputs": {"text": "A customer question"},
            "bindings": [
                {
                    "call": "classify",
                    "message": 0,
                    "placeholder": "{{text}}",
                    "source": "input#/text",
                }
            ],
            "output_schema": {
                "type": "object",
                "properties": {"category": {"type": "string"}},
                "required": ["category"],
            },
        }
    )


def structural_cases():
    """Run frozen recipe identities from distributable public fixtures."""
    from seldon_runtime.program_validation import validate_program

    from seldon_compiler.contracts import digest
    from seldon_compiler.proposals import proposal_payload
    from seldon_compiler.recipes import predefined
    from seldon_compiler.strict_schema import require_strict_stages

    directory = Path(__file__).parent
    recipe_case = runpy.run_path(str(directory / "recipe_cases.py"))["recipe_case"]
    goldens = json.loads((directory / "recipe_goldens.json").read_text())
    for kind, expected in goldens.items():
        case = recipe_case(kind)
        plans = predefined(**case)
        assert [plan.digest for plan in plans] == expected
        assert plans
        for plan in plans:
            validate_program(plan, case["spec"])
            if kind == "decomposition" and len(plan.steps) >= 3:
                require_strict_stages(plan)
    proposal_goldens = json.loads((directory / "proposal_goldens.json").read_text())
    for contract, expected in proposal_goldens.items():
        payload = proposal_payload(
            make_function_spec(),
            ["candidate"],
            [],
            guidance=None if contract == "legacy" else contract,
        )
        assert digest(payload) == expected
    return sorted(goldens)


def make_structural_plan(spec):
    """A valid typed two-stage proposal, shared by unit and installed-artifact tests."""
    from seldon_compiler.contracts import Plan, Step

    return Plan(
        version="function-plan-v3",
        fallback=True,
        steps=[
            Step(
                id="draft",
                op="llm",
                model="candidate",
                call=spec.calls[0].id,
                output_binding="stage",
                instruction_mode="append_instruction",
                prompt="Return the requested category.",
                output_schema={**spec.output_schema, "additionalProperties": False},
            ),
            Step(id="answer", op="copy", inputs=["draft#"]),
        ],
    )


async def structural_repair():
    """Exercise actual async proposal validation and its one authorized repair."""
    from seldon_compiler.proposals import propose_programs

    spec = make_function_spec()
    repaired = make_structural_plan(spec)
    events, calls, approvals = [], [], []

    class Transport:
        async def call(self, model, payload, **options):
            assert model == "explicit-construction-role"
            assert options["protect_qualification"] is True
            calls.append(options["operation"])
            if len(calls) == 1:
                return {"plans": [{"steps": [{"id": "bad", "op": "unknown"}]}]}
            assert len(calls) == 2
            return {"plans": [repaired.model_dump()]}

    async def emit(event):
        events.append(event)

    async def allow_repair():
        approvals.append(True)
        return True

    result = await propose_programs(
        spec,
        ["candidate"],
        [],
        Transport(),
        emit,
        allow_repair,
        model="explicit-construction-role",
        contract="structural-proposal-v3",
    )
    assert [plan.digest for plan in result] == [repaired.digest]
    assert [event.kind for event in events] == ["rejected", "candidate"]
    assert calls == ["propose:structures:v2", "propose:repair:v2"]
    assert approvals == [True]
    return len(result)


async def reflection_and_judgment():
    from seldon_compiler.assessment import JudgeResponse, Scorer
    from seldon_compiler.contracts import digest
    from seldon_compiler.feedback import feedback_payload, propose_feedback
    from seldon_compiler.frozen_options import optimizer_contract

    fixtures = runpy.run_path(str(Path(__file__).with_name("feedback_cases.py")))
    goldens = json.loads(Path(__file__).with_name("feedback_goldens.json").read_text())
    for kind, expected in goldens.items():
        assert digest(feedback_payload(**fixtures["feedback_case"](kind))) == expected
    case = fixtures["feedback_case"]()
    child = fixtures["instruction_child"](case["parent"])

    class Reflection:
        async def call(self, model, payload, **kwargs):
            assert model == "customer-reflection" and kwargs["protect_qualification"]
            return {"plans": [child.model_dump()]}

    reflected = await propose_feedback(
        **case,
        transport=Reflection(),
        primitives=[],
        model="customer-reflection",
        round_index=0,
        parent_index=0,
    )
    assert [plan.digest for plan in reflected] == [child.digest]
    spec_data = make_function_spec().model_dump()
    spec_data["evaluation"] = {
        "instructions": "Check the category.",
        "criteria": ["The category answers the original task."],
        "checks": [{"kind": "schema"}],
    }
    spec = type(case["spec"]).model_validate(spec_data)

    class Judge:
        async def invoke(self, model, payload, **kwargs):
            assert model == "customer-judge" and kwargs["role"] == "judge"
            return JudgeResponse({"scores": [5], "feedback": "Correct."}, None, 12)

    scorer = Scorer(spec, judge_model="customer-judge", judge_pin="revision-1", judge=Judge())
    assert (await scorer.score_result(spec.inputs, {"category": "question"}))["passed"]
    assert scorer.costs == [None] and scorer.latencies == [0.012]
    assert optimizer_contract({}) is None
    try:
        optimizer_contract({"budgets": {"optimizer_contract_version": "future"}})
    except ValueError as error:
        assert str(error) == "optimizer_contract_unsupported"
    else:
        raise AssertionError("unknown frozen semantics accepted")
    return len(reflected)


def main():
    if not sys.flags.isolated:
        raise SystemExit("Run this probe with python -I.")
    sys.meta_path.insert(0, RejectPlatform())
    installed = distribution("seldon-compiler")
    origin = json.loads(installed.read_text("direct_url.json") or "{}")
    assert not origin.get("dir_info", {}).get("editable"), "install the built wheel"

    import seldon_compiler

    imported_modules = sorted(
        module.name for module in pkgutil.iter_modules(seldon_compiler.__path__)
    )
    for module in imported_modules:
        importlib.import_module("seldon_compiler." + module)
    assert {
        "planning",
        "recipes",
        "construction",
        "strict_schema",
        "context_fit",
        "components",
        "events",
        "proposals",
        "local_models",
        "local_provider",
        "local_state",
        "local_transport",
        "generation",
        "generation_audit",
    } <= set(imported_modules)

    from seldon_runtime.program_validation import validate_program

    from seldon_compiler.contracts import Plan, Policy, SearchPreferences, Step
    from seldon_compiler.evaluation import deterministic_assessment, validate_evaluation
    from seldon_compiler.evaluators import evaluate
    from seldon_compiler.gap_selection import paired_order
    from seldon_compiler.report_metrics import comparison_report
    from seldon_compiler.round_execution import RoundRecord, evidence_version
    from seldon_compiler.search import Measurement, candidates, qualify, select_candidate
    from seldon_compiler.selection import SelectionContext
    from seldon_compiler.task_metrics import semantic_key

    spec = make_function_spec()
    evaluated_data = spec.model_dump()
    evaluated_data["evaluation"] = {
        "instructions": "Check the category.",
        "checks": [{"kind": "enum", "path": "/category", "allowed": ["question"]}],
    }
    evaluated = type(spec).model_validate(evaluated_data)
    validate_evaluation(evaluated)
    assert deterministic_assessment(evaluated, spec.inputs, {"category": "question"}) is None
    assert deterministic_assessment(evaluated, spec.inputs, {"category": "other"}) is not None
    plans = candidates(spec, ["custom-small", "custom-fast"])
    assert len(plans) == len({plan.digest for plan in plans}) == 3
    for plan in plans:
        validate_program(plan, spec)
        assert Plan.model_validate(plan.model_dump()).digest == plan.digest
    bad = Plan(steps=[Step(id="bad", op="llm", model="custom", call="missing")])
    try:
        validate_program(bad, spec)
    except ValueError as error:
        assert str(error) == "unknown_call"
    else:
        raise AssertionError("invalid candidate accepted")

    reference = Measurement(plans[0].digest, 1, 1, 1000, 80, 80)
    cheap = Measurement(plans[1].digest, 0.99, 0.1, 900, 80, 80)
    fast = Measurement(plans[2].digest, 0.99, 0.2, 100, 80, 80)
    round_record = RoundRecord("round-1", [cheap.key], evidence_version([reference]))
    assert round_record.as_dict()["state"] == "planned"
    assert evidence_version([cheap, fast]) == evidence_version([fast, cheap])
    assert select_candidate([cheap, fast], reference, Policy()).key == cheap.key
    assert select_candidate([cheap, fast], reference, Policy(objective="latency")).key == fast.key
    unknown = Measurement("unknown", 1, None, 100, 80, 80)
    assert not qualify(unknown, reference, SearchPreferences(objective="quality"))
    assert unknown.cost is None
    assert evaluate("exact", "yes", "yes") == 1
    assert evaluate("exact", "yes", "no") == 0
    assert semantic_key(1) != semantic_key("1")
    assert paired_order([], reference, SelectionContext())[0] == []
    observed = [{"input": "case", "passed": True, "cost": 0.1, "elapsed_ms": 10}]
    report = comparison_report(
        observed,
        [{**observed[0], "cost": 1}],
        quality_reliable=True,
        provenance="held_out",
        selection_v2=True,
    )
    assert report["selection_contract"] == "report-selection-v2"
    assert report["candidate"]["cost"] == 0.1
    recipe_cases = structural_cases()
    repaired_candidates = asyncio.run(structural_repair())
    feedback_candidates = asyncio.run(reflection_and_judgment())
    generation_case = runpy.run_path(str(Path(__file__).with_name("generation_cases.py")))[
        "exercise_generation"
    ]
    generated_datasets = asyncio.run(generation_case(spec))
    assert not FORBIDDEN.intersection(sys.modules)
    print(
        json.dumps(
            {
                "compiler": installed.version,
                "core_wheel_probe": "passed",
                "imported_modules": imported_modules,
                "recipe_cases": recipe_cases,
                "repaired_candidates": repaired_candidates,
                "feedback_candidates": feedback_candidates,
                "explicit_judge": "passed",
                "generated_datasets": generated_datasets,
            }
        )
    )


if __name__ == "__main__":
    main()

"""Direct model substitution retains the declared reference workflow exactly."""

from seldon_compiler.contracts import FunctionSpec, Plan
from seldon_compiler.native_search import promote_screen
from seldon_compiler.search import candidates, original_plan
from seldon_compiler.selection import is_direct


def spec():
    return FunctionSpec.model_validate(
        {
            "inputs": {},
            "output_schema": {"type": "object"},
            "calls": [
                {
                    "id": name,
                    "model": "large",
                    "messages": [{"role": "user", "content": name}],
                }
                for name in ("validate", "augment")
            ],
            "reference_program": {
                "version": "function-plan-v2",
                "steps": [
                    {"id": name, "op": "llm", "call": name, "model": "large"}
                    for name in ("validate", "augment")
                ]
                + [
                    {
                        "id": "result",
                        "op": "object",
                        "inputs": ["validate#", "augment#"],
                        "config": {"fields": ["validation", "augmentation"]},
                    }
                ],
            },
        }
    )


def test_direct_candidates_preserve_postprocessing_and_source():
    source = spec()
    original = original_plan(source)
    plans = candidates(source, ["small"])
    assert len(plans) == 4  # original, both small and each single-stage substitution
    assert all(is_direct(plan, original) for plan in plans)
    assert all(plan.steps[-1] == original.steps[-1] for plan in plans)
    assert {tuple(s.model for s in p.steps[:2]) for p in plans} == {
        ("large", "large"),
        ("small", "small"),
        ("large", "small"),
        ("small", "large"),
    }
    assert source.reference_program.steps[0].model == "large"
    assert not is_direct(plans[1])  # compatibility behavior without a reference


def test_changed_kernel_or_routing_is_not_direct():
    original = original_plan(spec())
    value = original.model_dump(mode="json")
    value["steps"][-1]["config"]["fields"].reverse()
    assert not is_direct(Plan.model_validate(value), original)
    value = original.model_dump(mode="json")
    value["steps"][0].update(prompt="additional task", instruction_mode="append_instruction")
    assert not is_direct(Plan.model_validate(value), original)
    value = original.model_dump(mode="json")
    value["steps"][-1]["inputs"].reverse()
    assert not is_direct(Plan.model_validate(value), original)


def test_final_screen_keeps_direct_workflow_with_deterministic_nodes():
    original = original_plan(spec())
    direct = candidates(spec(), ["small"])[1]
    assert promote_screen(
        [direct],
        [],
        original,
        task_mode=False,
        selection_v2=False,
        reporting=False,
        final_screen=True,
    ) == [direct]


def test_new_registry_is_explicit_and_historical_registries_omit_review_ops():
    from seldon_runtime.semantic import SPAN_REVIEW_OPERATORS

    from seldon_compiler.components import registry

    for version in [None, *(f"semantic-components-v{i}" for i in range(2, 7))]:
        result = registry([], [], version=version)
        assert not SPAN_REVIEW_OPERATORS.intersection(c["operator"] for c in result["components"])
    result = registry([], [], version="semantic-components-v7")
    assert result["version"] == "semantic-components-v7"
    assert SPAN_REVIEW_OPERATORS.issubset(c["operator"] for c in result["components"])


def test_reference_workflow_is_visible_to_proposal_and_feedback_planners():
    import json

    from seldon_compiler.feedback import feedback_payload
    from seldon_compiler.proposals import proposal_payload

    source = spec()
    proposal = proposal_payload(source, ["small"], [])
    feedback = feedback_payload(
        source, original_plan(source), [], [], ["small"], "cost", primitives=[]
    )
    for payload in (proposal, feedback):
        body = json.loads(payload["messages"][1]["content"])
        task = body.get("spec", body.get("task"))
        assert task["reference_program"] == source.reference_program.model_dump(mode="json")
        assert body["component_registry"]["version"] == "semantic-components-v7"
    explicit = proposal_payload(
        source, ["small"], [], component_registry_version="semantic-components-v6"
    )
    assert (
        json.loads(explicit["messages"][1]["content"])["component_registry"]["version"]
        == "semantic-components-v6"
    )


def test_frozen_reference_registry_requires_known_marker():
    import pytest

    from seldon_compiler.frozen_options import reference_program_registry

    assert reference_program_registry({}) is None
    assert (
        reference_program_registry(
            {"budgets": {"reference_program_registry": "semantic-components-v7"}}
        )
        == "semantic-components-v7"
    )
    with pytest.raises(ValueError, match="reference_program_registry_unsupported"):
        reference_program_registry({"budgets": {"reference_program_registry": "future"}})


def test_context_fit_defers_unobserved_deterministic_call_input_to_dispatch():
    from seldon_compiler.context_fit import step_fits

    raw = spec().model_dump(mode="json")
    raw["reference_program"]["version"] = "function-plan-v3"
    raw["calls"][1]["messages"][0]["content"] = "repair {{payload}}"
    raw["bindings"] = [
        {"call": "augment", "message": 0, "placeholder": "{{payload}}", "source": "repair_json#"}
    ]
    raw["reference_program"]["steps"].insert(
        1, {"id": "repair_json", "op": "encode_json", "inputs": ["validate#"]}
    )
    source = FunctionSpec.model_validate(raw)

    def resolve(*args, **kwargs):
        raise AssertionError("no invented intermediate may be priced")

    result = step_fits(
        source,
        source.reference_program.steps[2],
        object(),
        [source.inputs],
        policy="context_measured_v3",
        resolve_payload=resolve,
    )
    assert result.fits and result.reason == "unverifiable"


def test_exported_reference_artifact_executes_in_fresh_installed_process(tmp_path):
    import subprocess
    import sys

    from seldon_runtime.contracts import reference_plan
    from test_compile_contract import configuration, request

    from seldon_compiler.artifact_export import export_artifact
    from seldon_compiler.compile_contract import CompiledAlternative, CompileResult
    from seldon_compiler.contracts import digest

    raw = spec().model_dump(mode="json")
    for call in raw["calls"]:
        call.update(model="reference", max_tokens=64)
    for step in raw["reference_program"]["steps"][:2]:
        step["model"] = "reference"
    raw["calls"][1]["messages"][0]["content"] = "augment {{value}}"
    raw["bindings"] = [
        {"call": "augment", "message": 0, "placeholder": "{{value}}", "source": "validate#/value"}
    ]
    source = FunctionSpec.model_validate(raw)
    requested = request(source)
    plan = reference_plan(source, model_overrides={"validate": "custom", "augment": "custom"})
    result = CompileResult(
        request_digest=digest(requested.model_dump(mode="json")),
        status="completed",
        spec=source,
        alternatives=(
            CompiledAlternative(
                candidate_id="measured", plan=plan, eligible=True, evidence={"samples": 12}
            ),
        ),
    )
    output = tmp_path / "artifact"
    exported = export_artifact(
        requested, result, configuration(), candidate_id="measured", output=output
    )
    assert exported.manifest.spec.reference_program == source.reference_program
    script = """
import asyncio,json,sys
from seldon_runtime.artifact import load_artifact,RuntimeBinding
artifact=load_artifact(sys.argv[1]);seen=[]
async def invoke(payload):
    seen.append(payload["messages"][0]["content"])
    return {"value":"ok"}
result=asyncio.run(artifact.run({},bindings={"custom":RuntimeBinding(artifact.manifest.models["custom"],invoke)}))
assert result.output=={"validation":{"value":"ok"},"augmentation":{"value":"ok"}}
assert result.calls==2 and seen==["validate","augment ok"]
print("exported reference artifact passed")
"""
    completed = subprocess.run(
        [sys.executable, "-I", "-c", script, str(output)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "exported reference artifact passed" in completed.stdout


def test_optimizer_contract_rejects_unknown_reference_registry_before_dispatch():
    import pytest

    from seldon_compiler.frozen_options import optimizer_contract

    with pytest.raises(ValueError, match="reference_program_registry_unsupported"):
        optimizer_contract(
            {
                "budgets": {
                    "optimizer_contract_version": "optimizer-correctness-v8",
                    "reference_program_registry": "future",
                }
            }
        )


def test_explicit_v6_feedback_prices_preserve_frozen_payload_bytes():
    from feedback_cases import feedback_case

    from seldon_compiler.contracts import digest
    from seldon_compiler.feedback import feedback_payload

    case = feedback_case("native")
    case.update(
        component_registry_version="semantic-components-v6",
        registry_prices={
            "custom-choice": {
                "input_usd_per_million_tokens": "1",
                "output_usd_per_million_tokens": "2",
                "context_tokens": 8192,
            }
        },
    )
    # Captured from the pre-change feedback implementation with these exact inputs.
    assert (
        digest(feedback_payload(**case))
        == "037ed09b23abd228e46475b4bd2b7788da78b5009973b7db9a8d2870a6f6d103"
    )

"""Source control flow is a direct baseline, not a newly learned routing claim."""

import asyncio
import subprocess
import sys
from types import SimpleNamespace

import pytest
from aiohttp import web
from provider_cases import model, policy, response, server

from seldon_compiler.compile import _qualify_conditionals, compile
from seldon_compiler.compile_contract import CompileRequest
from seldon_compiler.conditional_qualification import requires_qualification
from seldon_compiler.contracts import FunctionSpec, Plan, SearchPreferences, digest
from seldon_compiler.local_provider import LocalProvider
from seldon_compiler.local_state import LocalRunStore
from seldon_compiler.search import Measurement, candidates, original_plan, qualify
from seldon_compiler.selection import is_direct


def source():
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "boolean"}},
        "required": ["answer"],
    }
    return FunctionSpec.model_validate(
        {
            "evaluation": {
                "instructions": "Return the reviewed answer.",
                "metric": "binary_f1",
                "positive_label": True,
                "negative_label": False,
                "prediction_path": "/answer",
            },
            "calls": [
                {
                    "id": "classify",
                    "model": "reference",
                    "max_tokens": 64,
                    "messages": [{"role": "user", "content": "Classify {{text}}"}],
                }
            ],
            "inputs": {"text": "positive seed", "review": True, "empty": {"answer": False}},
            "bindings": [
                {
                    "call": "classify",
                    "message": 0,
                    "placeholder": "{{text}}",
                    "source": "input#/text",
                }
            ],
            "output_schema": schema,
            "reference_program": {
                "version": "function-plan-v5",
                "steps": [
                    {
                        "id": "gate",
                        "op": "branch",
                        "predicate": {"operator": "eq", "source": "input#/review", "value": True},
                        "true_next": "classify",
                        "false_next": "skip",
                    },
                    {
                        "id": "classify",
                        "op": "llm",
                        "call": "classify",
                        "model": "reference",
                        "next": "joined",
                    },
                    {"id": "skip", "op": "copy", "inputs": ["input#/empty"], "next": "joined"},
                    {
                        "id": "joined",
                        "op": "merge",
                        "incoming": {"classify": "classify#", "skip": "skip#"},
                        "output_schema": schema,
                        "next": "done",
                    },
                    {"id": "done", "op": "return", "inputs": ["joined#"]},
                ],
            },
        }
    )


def changed_route(plan):
    value = plan.model_dump(mode="json")
    value["steps"][0]["predicate"]["value"] = False
    return Plan.model_validate(value)


def test_inherited_conditional_is_not_nominated_as_new_routing():
    spec = source()
    reference, direct = candidates(spec, ["custom"])
    novel = changed_route(direct)
    prompt_raw = direct.model_dump(mode="json")
    prompt_raw["steps"][1].update(
        prompt="Follow the classification rule carefully.", instruction_mode="append_instruction"
    )
    prompted = Plan.model_validate(prompt_raw)
    assert not is_direct(prompted, reference)
    assert not requires_qualification(prompted, spec)
    assert not requires_qualification(reference, spec)
    assert not requires_qualification(direct, spec)
    assert requires_qualification(novel, spec)
    task = {"role": "development", "group_stats": {"one": {"tp": 1}}}
    history = [
        Measurement(plan.digest, 1, 1, 1, 20, 20, task_evaluation=task)
        for plan in [reference, direct, prompted, novel]
    ]
    retained, records = _qualify_conditionals(
        spec,
        [reference, direct, prompted, novel],
        history,
        history[0],
        {},
        SearchPreferences(),
        7,
        SimpleNamespace(classes=None),
        {},
    )
    assert {row.key for row in retained} == {reference.digest, direct.digest, prompted.digest}
    assert set(records) == {novel.digest}
    assert records[novel.digest]["reasons"] == ["route_baselines_unidentified"]
    assert not records[novel.digest]["meaningfully_conditional"]
    # Skipping routing novelty never grants quality or resource qualification.
    poor = Measurement(direct.digest, 0.1, 2, 1, 20, 20)
    assert not qualify(
        poor,
        Measurement(reference.digest, 1, 1, 1, 20, 20),
        SearchPreferences(quality=0.99),
    )
    assert not qualify(
        Measurement(direct.digest, 1, 2, 1, 20, 20),
        Measurement(reference.digest, 1, 1, 1, 20, 20),
        SearchPreferences(max_cost_ratio=0.9),
    )


def test_local_full_compile_retains_faithful_conditional_model_substitution(tmp_path):
    async def scenario():
        seen = []

        async def handler(request):
            payload = await request.json()
            seen.append(payload)
            return web.json_response(
                response({"answer": "positive" in payload["messages"][-1]["content"]})
            )

        async with server(handler) as endpoint:
            models = [
                model(endpoint).model_copy(update={"id": key}) for key in ["reference", "custom"]
            ]
            provider = LocalProvider(models, policy(endpoint, allow_loopback_http=True))
            raw = source().model_dump(mode="json")
            raw["evaluation"] = {
                "instructions": "Return true only for positive reviewed input.",
                "metric": "binary_f1",
                "positive_label": True,
                "negative_label": False,
                "prediction_path": "/answer",
                "examples": [
                    {
                        "input": {
                            "text": f"{'positive' if i % 2 else 'negative'} {role}-{i}",
                            "review": i % 3 != 0,
                            "empty": {"answer": False},
                        },
                        "expected": bool(i % 2 and i % 3),
                        "group": f"{role}-{i}",
                        "role": role,
                    }
                    for role, count in [("training", 32), ("development", 20), ("confirmation", 20)]
                    for i in range(count)
                ],
            }
            requested = CompileRequest.model_validate(
                {
                    "spec": raw,
                    "preferences": {"objective": "quality", "gepa": False},
                    "limits": {
                        "max_calls": 2000,
                        "max_output_tokens": 1000000,
                        "max_seconds": 300,
                        "max_concurrency": 4,
                    },
                    "roles": {"candidates": ["custom"]},
                    "dataset": {
                        "inputs": [
                            {
                                "input": {
                                    "text": f"auxiliary {i}",
                                    "review": bool(i % 2),
                                    "empty": {"answer": False},
                                },
                                "group": f"aux-{i}",
                                "family": "normal",
                                "expected": False,
                                "labeled": True,
                                "role": "confirmation",
                            }
                            for i in range(80)
                        ]
                    },
                }
            )
            async with LocalRunStore(
                tmp_path / "run",
                identity=digest(requested.model_dump(mode="json")),
                limits=requested.limits,
            ) as state:
                result = await compile(requested, provider=provider, state_store=state)
                assert result.status == "completed", (result.stop_reason, result.report)
                original = original_plan(result.spec)
                direct = [
                    a for a in result.alternatives if a.eligible and is_direct(a.plan, original)
                ]
                assert direct
                assert any(
                    a.plan.version == "function-plan-v5" and a.plan.steps[1].model == "custom"
                    for a in direct
                )
                assert all(
                    not a.evidence.get("conditional", {}).get("meaningfully_conditional")
                    for a in direct
                )
                assert all(
                    "Meaningfully conditional" not in " ".join(a.evidence.get("findings", []))
                    for a in direct
                )
                from seldon_compiler.artifact_export import export_artifact
                from seldon_compiler.compile_contract import LocalConfiguration

                artifact_dir = tmp_path / "artifact"
                export_artifact(
                    requested,
                    result,
                    LocalConfiguration(models=tuple(models), network=provider.network),
                    candidate_id=direct[0].candidate_id,
                    output=artifact_dir,
                )
                program = """
import asyncio, sys
from seldon_runtime.artifact import RuntimeBinding, load_artifact
artifact = load_artifact(sys.argv[1])
seen = []
async def invoke(payload):
    seen.append(payload)
    return {"answer": "positive" in payload["messages"][-1]["content"]}
bindings = {key: RuntimeBinding(value, invoke) for key, value in artifact.manifest.models.items()}
for review in (True, False):
    inputs = {"text": "positive fresh", "review": review, "empty": {"answer": False}}
    result = asyncio.run(artifact.run(inputs, bindings=bindings))
    assert result.output == {"answer": review}
    assert result.calls == int(review) and not result.fallback_used
assert len(seen) == 1
"""
                installed = await asyncio.to_thread(
                    subprocess.run,
                    [sys.executable, "-I", "-c", program, str(artifact_dir)],
                    cwd=tmp_path,
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                )
                assert installed.returncode == 0, installed.stderr
                assert await state.checkpoint("development_batch:v1")
                usage = await state.usage()
                assert usage.calls == len(seen) > 0 and usage.unresolved_attempts == 0
                assert usage.calls <= requested.limits.max_calls

    asyncio.run(scenario())


@pytest.mark.parametrize("mutation", ["messages", "output_schema"])
def test_learned_tuning_preserves_control_without_becoming_a_direct_baseline(mutation):
    spec = source()
    original = original_plan(spec)
    value = original.model_dump(mode="json")
    if mutation == "messages":
        value["steps"][1].update(
            instruction_mode="replacement_messages",
            messages=[{"role": "user", "content": "Apply the declared review rule."}],
        )
    else:
        value["steps"][1]["output_schema"] = spec.output_schema
    candidate = Plan.model_validate(value)
    assert not is_direct(candidate, original)
    assert not requires_qualification(candidate, spec)


@pytest.mark.parametrize("mutation", ["edges", "deterministic_schema", "learned_config"])
def test_inherited_control_exception_keeps_edges_kernels_and_configuration_exact(mutation):
    spec = source()
    value = original_plan(spec).model_dump(mode="json")
    if mutation == "edges":
        value["steps"][0].update(true_next="skip", false_next="classify")
    elif mutation == "deterministic_schema":
        value["steps"][2]["output_schema"] = {"type": "object"}
    else:
        value["steps"][1]["config"] = {"view": "full"}
    assert requires_qualification(Plan.model_validate(value), spec)

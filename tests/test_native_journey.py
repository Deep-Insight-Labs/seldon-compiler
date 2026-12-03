"""Native candidates cross real CLI, HTTP, accounting, export and runtime boundaries."""

import asyncio
import json
import os
from pathlib import Path

import pytest
from aiohttp import web
from compile_cases import local_case
from provider_cases import response, server
from test_cli_journey import command

from seldon_compiler.compile_contract import CompileRequest, LocalConfiguration
from seldon_compiler.local_models import LocalModel


def native_case(function_spec, endpoint, kind):
    requested, configured = local_case(function_spec, endpoint)
    raw = requested.model_dump(mode="json")
    schema = raw["spec"]["output_schema"]
    schema["additionalProperties"] = False
    if kind == "choice":
        schema["properties"]["category"]["enum"] = ["billing", "other"]
    else:
        item = {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "label": {"type": "string", "enum": ["person"]},
                "start": {"type": "integer"},
                "end": {"type": "integer"},
            },
            "required": ["text", "label", "start", "end"],
            "additionalProperties": False,
        }
        raw["spec"]["output_schema"] = {
            "type": "object",
            "properties": {"entities": {"type": "array", "items": item}},
            "required": ["entities"],
            "additionalProperties": False,
        }
        raw["spec"]["inputs"] = {"text": "Ada case"}
        for i, row in enumerate(raw["dataset"]["inputs"]):
            row["input"]["text"] = f"{'Ada' if i % 2 else 'Bo'} case {i}"
    raw["roles"] = {"candidates": ["native"]}
    raw["limits"]["max_calls"] = 4000
    native = LocalModel(
        id="native",
        upstream_model="system-one-test" if kind == "choice" else "fastino/gliner2.5-multi-v1",
        endpoint=endpoint,
        protocol="system_one" if kind == "choice" else "fastino_gliner",
        capabilities=(kind,),
        native_modes=("legacy",) if kind == "choice" else ("spans",),
        native_answers=("choice", "boolean") if kind == "choice" else (),
        revision="fixture-v1",
        context_length=16384,
        max_output_tokens=256,
    )
    return CompileRequest.model_validate(raw), LocalConfiguration(
        models=(configured.models[0], native), network=configured.network
    )


@pytest.mark.parametrize("kind", ["choice", "extract"])
def test_native_cli_compile_select_export_runtime(tmp_path, function_spec, kind):
    async def scenario():
        calls = []

        async def handler(request):
            wire = await request.json()
            calls.append(wire)
            if "questions" in wire:
                text = wire["state"]["messages"][-1]["content"]
                category = "billing" if "bill" in text else "other"
                return web.json_response(
                    {
                        "answers": {"category": {"choice": category}},
                        "usage": {"input_tokens": 9, "output_tokens": 4},
                    }
                )
            text = wire["messages"][-1]["content"]
            if kind == "choice":
                return web.json_response(
                    response({"category": "billing" if "bill" in text else "other"})
                )
            name = "Ada" if "Ada" in text else "Bo"
            # Native extraction receives the source; the reference receives its prompt.
            span = {"text": name, "start": 0, "end": len(name)}
            if "schema" in wire:
                return web.json_response(
                    {
                        "result": {"entities": {"person": [span]}},
                        "usage": {"input_tokens": 9, "output_tokens": 4},
                    }
                )
            return web.json_response(response({"entities": [{**span, "label": "person"}]}))

        async with server(handler) as endpoint:
            requested, configured = native_case(function_spec, endpoint, kind)
            request_file, config_file = (
                tmp_path / "request.json",
                tmp_path / "models.json",
            )
            request_file.write_text(requested.model_dump_json())
            config_file.write_text(configured.model_dump_json())
            env = os.environ.copy()
            env.pop("PYTHONPATH", None)
            run = tmp_path / "run"
            options = ("--config", str(config_file), "--run-dir", str(run))
            code, stdout, stderr = await command(
                tmp_path,
                env,
                "-m",
                "seldon_compiler.cli",
                "compile",
                "--request",
                str(request_file),
                *options,
            )
            assert code == 0, (stdout, stderr)
            result = json.loads(stdout)
            full_result = json.loads((run / "result.json").read_text())
            native = [
                a
                for a in full_result["alternatives"]
                if a["eligible"] and any(s["op"] == kind for s in a["plan"]["steps"])
            ]
            assert native, full_result
            assert any(wire.get("model") == configured.models[-1].upstream_model for wire in calls)
            before = len(calls)
            code, resumed, errors = await command(
                tmp_path,
                env,
                "-m",
                "seldon_compiler.cli",
                "resume",
                *options,
            )
            assert code == 0, errors
            assert json.loads(resumed) == result and len(calls) == before
            output = tmp_path / "artifact"
            code, stdout, stderr = await command(
                tmp_path,
                env,
                "-m",
                "seldon_compiler.cli",
                "export",
                *options,
                "--candidate",
                native[0]["candidate_id"],
                "--output",
                str(output),
            )
            assert code == 0, (stdout, stderr)
            raw = (output / "manifest.json").read_bytes()
            assert endpoint.encode() not in raw
            probe = Path(__file__).with_name("runtime_native_probe.py")
            code, stdout, stderr = await command(
                tmp_path,
                env,
                str(probe),
                str(output),
                endpoint,
                kind,
                python=os.environ.get("SELDON_TEST_RUNTIME_PYTHON"),
            )
            assert code == 0, (stdout, stderr)
            outputs = json.loads(stdout)["outputs"]
            assert outputs[0] != outputs[1]
            assert len(calls) == before + 2

    asyncio.run(scenario())


def test_native_candidate_failure_keeps_paid_receipt_and_fallback_evidence(tmp_path, function_spec):
    from seldon_compiler.contracts import Plan, Step
    from seldon_compiler.local_execution import LocalBatch
    from seldon_compiler.local_models import ModelPrices
    from seldon_compiler.local_provider import LocalProvider
    from seldon_compiler.local_state import LocalRunStore
    from seldon_compiler.local_transport import LocalTransport

    async def scenario():
        calls = []

        async def handler(request):
            wire = await request.json()
            calls.append(wire)
            if "questions" in wire:
                return web.json_response(
                    {
                        "answers": {"category": {"choice": "invalid"}},
                        "usage": {"input_tokens": 9, "output_tokens": 4},
                    }
                )
            return web.json_response(response({"category": "billing"}))

        async with server(handler) as endpoint:
            requested, config = native_case(function_spec, endpoint, "choice")
            prices = ModelPrices(
                input_per_million="1",
                output_per_million="2",
                source="test",
                observed_at="2026-12-04T00:00:00Z",
            )
            models = [m.model_copy(update={"prices": prices}) for m in config.models]
            provider = LocalProvider(models, config.network)
            plan = Plan(
                version="function-plan-v2",
                fallback=True,
                steps=[
                    Step(
                        id="answer",
                        op="choice",
                        model="native",
                        call="classify",
                        config={
                            "questions": {
                                "category": {"type": "choice", "options": ["billing", "other"]}
                            }
                        },
                    )
                ],
            )
            row = {"input": {"text": "bill please"}}
            async with LocalRunStore(
                tmp_path / "failed", identity="c" * 64, limits=requested.limits
            ) as state:
                transport = LocalTransport(provider, state)
                batch = LocalBatch(
                    requested.spec, transport, state, requested.semantics, transport.models
                )
                await batch.ensure(
                    plan, [row], "test", timing=False, existing_only=False, terminal_jobs=None
                )
                result, cost = await batch.execute(
                    plan, row, "test", asyncio.Event(), score=True, terminal_jobs=None
                )
                assert result.fallback_used and result.output == {"category": "billing"}
                assert cost == pytest.approx(0.000034)
                usage = await state.usage()
                assert usage.calls == len(calls) == 2
                assert usage.unresolved_attempts == 0
                replay, replay_cost = await batch.execute(
                    plan, row, "test", asyncio.Event(), score=True, terminal_jobs=None
                )
                assert replay.fallback_used and replay_cost == cost and len(calls) == 2

    asyncio.run(scenario())

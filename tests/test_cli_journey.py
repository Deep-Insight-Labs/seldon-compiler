"""Real installed CLI -> HTTP/SQLite compilation -> explicit runtime artifact handoff."""

import asyncio
import json
import os
import stat
import sys
from pathlib import Path

from aiohttp import web
from compile_cases import local_case
from provider_cases import response, server


async def command(tmp_path, env, *args, python=None):
    process = await asyncio.create_subprocess_exec(
        python or sys.executable,
        "-I",
        *args,
        cwd=tmp_path,
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=180)
    except BaseException:
        process.kill()
        await process.wait()
        raise
    return process.returncode, stdout.decode(), stderr.decode()


def test_installed_cli_compile_resume_inspect_export_and_runtime(tmp_path, function_spec):
    async def scenario():
        secret = 'synthetic-cli-credential"with\\escaping'
        calls = []

        async def handler(request):
            assert request.headers["Authorization"] == "Bearer " + secret
            payload = await request.json()
            calls.append(payload)
            content = payload["messages"][-1]["content"]
            return web.json_response(
                response({"category": "billing" if "bill" in content else "other"})
            )

        async with server(handler) as endpoint:
            requested, configured = local_case(
                function_spec, endpoint, credential_env="COMPILER_TEST_KEY"
            )
            request_file, config_file = tmp_path / "request.json", tmp_path / "models.json"
            request_file.write_text(requested.model_dump_json())
            config_file.write_text(configured.model_dump_json())
            env = os.environ.copy()
            env.pop("PYTHONPATH", None)
            env["COMPILER_TEST_KEY"] = secret
            # The actual provider must not inherit a broken ambient proxy.
            env["HTTP_PROXY"] = env["HTTPS_PROXY"] = "http://127.0.0.1:1"
            run = tmp_path / "run"
            code, stdout, stderr = await command(
                tmp_path,
                env,
                "-m",
                "seldon_compiler.cli",
                "compile",
                "--request",
                str(request_file),
                "--config",
                str(config_file),
                "--run-dir",
                str(run),
            )
            assert code == 0, (stdout, stderr)
            compiled = json.loads(stdout)
            assert compiled["status"] == "completed"
            eligible = [value for value in compiled["alternatives"] if value["eligible"]]
            assert eligible and calls
            assert stat.S_IMODE(run.stat().st_mode) == 0o700
            before = len(calls)
            for operation in ("resume", "inspect"):
                status, text, errors = await command(
                    tmp_path,
                    env,
                    "-m",
                    "seldon_compiler.cli",
                    operation,
                    "--config",
                    str(config_file),
                    "--run-dir",
                    str(run),
                )
                assert status == 0, (text, errors)
                assert json.loads(text) == compiled
                assert len(calls) == before
            output = tmp_path / "artifact"
            status, text, errors = await command(
                tmp_path,
                env,
                "-m",
                "seldon_compiler.cli",
                "export",
                "--config",
                str(config_file),
                "--run-dir",
                str(run),
                "--candidate",
                eligible[0]["candidate_id"],
                "--output",
                str(output),
            )
            assert status == 0, (text, errors)
            assert json.loads(text)["status"] == "exported"
            assert len(calls) == before
            raw = (output / "manifest.json").read_bytes()
            assert endpoint.encode() not in raw
            assert b"COMPILER_TEST_KEY" not in raw
            for path in (*run.iterdir(), output / "manifest.json"):
                if path.is_file():
                    contents = path.read_bytes()
                    assert secret.encode() not in contents
                    assert json.dumps(secret)[1:-1].encode() not in contents
            assert secret not in stdout + stderr + text + errors
            probe = Path(__file__).with_name("runtime_cli_probe.py")
            status, text, errors = await command(
                tmp_path,
                env,
                str(probe),
                str(output / "manifest.json"),
                endpoint,
                python=os.environ.get("SELDON_TEST_RUNTIME_PYTHON"),
            )
            assert status == 0, (text, errors)
            assert json.loads(text)["outputs"] == [{"category": "billing"}, {"category": "other"}]
            assert len(calls) == before + 2
            assert secret not in text + errors

            # A configured credential reflected into customer input is rejected
            # before creating run files or making any additional request.
            value = requested.model_dump(mode="json")
            value["spec"]["calls"][0]["messages"][0]["content"] += " " + secret
            request_file.write_text(json.dumps(value))
            status, text, errors = await command(
                tmp_path,
                env,
                "-m",
                "seldon_compiler.cli",
                "compile",
                "--request",
                str(request_file),
                "--config",
                str(config_file),
                "--run-dir",
                str(tmp_path / "unsafe"),
            )
            assert status == 2
            assert json.loads(text)["error"] == "credential_in_data"
            assert not (tmp_path / "unsafe").exists()
            assert len(calls) == before + 2
            assert secret not in text + errors

    asyncio.run(scenario())


def test_cli_sigint_drains_and_resume_does_not_replay_unknown_attempt(tmp_path, function_spec):
    import signal
    import sqlite3

    async def scenario():
        arrived, release = asyncio.Event(), asyncio.Event()
        calls = []

        async def handler(request):
            calls.append(await request.json())
            arrived.set()
            await release.wait()
            return web.json_response(response({"category": "other"}))

        async with server(handler) as endpoint:
            requested, configured = local_case(function_spec, endpoint)
            request_file, config_file = tmp_path / "request.json", tmp_path / "models.json"
            request_file.write_text(requested.model_dump_json())
            config_file.write_text(configured.model_dump_json())
            env = os.environ.copy()
            env.pop("PYTHONPATH", None)
            run = tmp_path / "cancelled-run"
            process = await asyncio.create_subprocess_exec(
                sys.executable,
                "-I",
                "-m",
                "seldon_compiler.cli",
                "compile",
                "--request",
                str(request_file),
                "--config",
                str(config_file),
                "--run-dir",
                str(run),
                cwd=tmp_path,
                env=env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                await asyncio.wait_for(arrived.wait(), timeout=30)
                process.send_signal(signal.SIGINT)
                stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=30)
                assert process.returncode == 130, (stdout, stderr)
                assert json.loads(stdout)["error"] == "cancelled"
                saved = json.loads((run / "result.json").read_text())
                assert saved["status"] == "cancelled"
                assert saved["report"]["unfinished_measurements"] is True
                before = len(calls)

                def exposure():
                    with sqlite3.connect(
                        (run / "state.sqlite3").as_uri() + "?mode=ro", uri=True
                    ) as connection:
                        return connection.execute(
                            "SELECT operation_id, state, output_bound, cost_bound "
                            "FROM attempts ORDER BY operation_id"
                        ).fetchall()

                retained = exposure()
                assert any(row[1] == "uncertain" and row[2] > 0 for row in retained)
                status, text, errors = await command(
                    tmp_path,
                    env,
                    "-m",
                    "seldon_compiler.cli",
                    "resume",
                    "--config",
                    str(config_file),
                    "--run-dir",
                    str(run),
                )
                assert status == 4, (text, errors)
                assert json.loads(text)["error"] == "unresolved_attempt"
                assert len(calls) == before
                assert exposure() == retained
            finally:
                release.set()
                if process.returncode is None:
                    process.kill()
                    await process.wait()

    asyncio.run(scenario())


def test_cli_resource_cutoff_saves_inspectable_partial_report(tmp_path, function_spec):
    async def scenario():
        calls = []

        async def handler(request):
            payload = await request.json()
            calls.append(payload)
            content = payload["messages"][-1]["content"]
            return web.json_response(
                response({"category": "billing" if "bill" in content else "other"})
            )

        async with server(handler) as endpoint:
            requested, configured = local_case(function_spec, endpoint)
            requested = requested.model_copy(
                update={
                    "limits": requested.limits.model_copy(
                        update={"max_calls": 2, "max_concurrency": 1}
                    )
                }
            )
            request_file, config_file = tmp_path / "request.json", tmp_path / "models.json"
            request_file.write_text(requested.model_dump_json())
            config_file.write_text(configured.model_dump_json())
            env = os.environ.copy()
            env.pop("PYTHONPATH", None)
            run = tmp_path / "bounded-run"
            code, stdout, stderr = await command(
                tmp_path,
                env,
                "-m",
                "seldon_compiler.cli",
                "compile",
                "--request",
                str(request_file),
                "--config",
                str(config_file),
                "--run-dir",
                str(run),
            )
            assert code == 4, (stdout, stderr)
            summary = json.loads(stdout)
            assert summary["status"] == "partial"
            assert summary["stop_reason"] == "call_limit"
            assert not any(item["eligible"] for item in summary["alternatives"])
            saved = json.loads((run / "result.json").read_text())
            assert saved["status"] == "partial" and saved["report"]
            assert saved["report"]["stage"]
            assert saved["report"]["stop_reason"] == "call_limit"
            assert saved["report"]["usage"]["calls"] <= 2
            assert isinstance(saved["report"]["measurements"], list)
            assert isinstance(saved["report"]["observations"], list)
            assert len(calls) <= 2
            before = len(calls)
            code, stdout, stderr = await command(
                tmp_path,
                env,
                "-m",
                "seldon_compiler.cli",
                "inspect",
                "--config",
                str(config_file),
                "--run-dir",
                str(run),
            )
            assert code == 4, (stdout, stderr)
            assert json.loads(stdout) == summary
            assert len(calls) == before

    asyncio.run(scenario())

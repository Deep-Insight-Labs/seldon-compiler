"""Installed CLI contracts; actual optimizer journey is exercised separately."""

import json
import subprocess
import sys

from test_compile_contract import configuration, request

from seldon_compiler.cli import main


def files(tmp_path, function_spec):
    requested, configured = tmp_path / "request.json", tmp_path / "models.json"
    requested.write_text(request(function_spec).model_dump_json())
    configured.write_text(configuration().model_dump_json())
    return requested, configured


def test_installed_module_has_all_commands_without_platform_imports(tmp_path):
    result = subprocess.run(
        [sys.executable, "-I", "-m", "seldon_compiler.cli", "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    for command in ("validate", "compile", "resume", "inspect", "export"):
        assert command in result.stdout


def test_validate_checks_real_contract_without_creating_run(tmp_path, function_spec, capsys):
    requested, configured = files(tmp_path, function_spec)
    assert main(["validate", "--request", str(requested), "--config", str(configured)]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["status"] == "valid"
    assert len(output["request_digest"]) == 64
    assert sorted(p.name for p in tmp_path.iterdir()) == ["models.json", "request.json"]


def test_invalid_input_has_safe_machine_error_without_content(tmp_path, function_spec, capsys):
    requested, configured = files(tmp_path, function_spec)
    requested.write_text('{"customer-private-content": ')
    assert main(["validate", "--request", str(requested), "--config", str(configured)]) == 2
    output = capsys.readouterr()
    assert "customer-private-content" not in output.out + output.err
    assert json.loads(output.out)["error"] == "input_invalid"


def test_export_requires_explicit_candidate_and_output(capsys):
    assert main(["export", "--run-dir", "/unused", "--config", "/unused"]) == 2
    assert json.loads(capsys.readouterr().out)["error"] == "arguments_invalid"


def test_examples_jsonl_is_frozen_before_request_identity(tmp_path, function_spec, capsys):
    from seldon_compiler.compile_contract import CompileRequest
    from seldon_compiler.contracts import digest

    requested, configured = files(tmp_path, function_spec)
    examples = tmp_path / "examples.jsonl"
    rows = [{"input": {"text": "provided sample"}, "group": "sample-one"}]
    examples.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    assert (
        main(
            [
                "validate",
                "--request",
                str(requested),
                "--config",
                str(configured),
                "--examples",
                str(examples),
            ]
        )
        == 0
    )
    value = json.loads(requested.read_text())
    value["dataset"]["inputs"] = rows
    expected = CompileRequest.model_validate(value)
    assert json.loads(capsys.readouterr().out)["request_digest"] == digest(
        expected.model_dump(mode="json")
    )

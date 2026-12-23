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


def test_every_failure_explains_its_code_without_echoing_content(tmp_path, function_spec, capsys):
    requested, configured = files(tmp_path, function_spec)
    requested.write_text('{"customer-private-content": ')
    assert main(["validate", "--request", str(requested), "--config", str(configured)]) == 2
    output = json.loads(capsys.readouterr().out)
    assert output["message"] != "The operation did not complete."
    assert "customer-private-content" not in output["message"]


def test_unconfigured_role_model_keeps_its_specific_code(tmp_path, function_spec, capsys):
    requested, configured = files(tmp_path, function_spec)
    value = request(function_spec).model_dump(mode="json")
    value["roles"]["candidates"] = ["not-in-config"]
    requested.write_text(json.dumps(value))
    assert main(["validate", "--request", str(requested), "--config", str(configured)]) == 2
    output = json.loads(capsys.readouterr().out)
    assert output["error"] == "model_not_configured"
    assert "model configuration" in output["message"]


def test_supplied_example_count_errors_are_named_before_any_run_state(
    tmp_path, function_spec, capsys
):
    # The configured endpoint is unreachable, so reaching the provider would fail differently.
    requested, configured = files(tmp_path, function_spec)
    for count, code in ((279, "insufficient_evidence"), (281, "unexpected_extra_groups")):
        examples = tmp_path / f"examples-{count}.jsonl"
        examples.write_text(
            "".join(
                json.dumps({"input": {"text": f"sample {i}"}, "group": f"g-{i}"}) + "\n"
                for i in range(count)
            )
        )
        arguments = ["--request", str(requested), "--config", str(configured)]
        arguments += ["--examples", str(examples)]
        run = tmp_path / f"run-{count}"
        for command in (["validate"], ["compile", "--run-dir", str(run)]):
            assert main([*command, *arguments]) == 2
            output = json.loads(capsys.readouterr().out)
            assert output["error"] == code
            assert "docs/cli.md" in output["message"]
        assert not run.exists()


def test_provider_http_failure_reports_only_its_status_code(monkeypatch, capsys):
    from seldon_compiler import cli
    from seldon_compiler.local_provider import ProviderCallError

    def rejected(_args):
        raise ProviderCallError("provider_http_failed", dispatched=True, upstream_status=401)

    monkeypatch.setattr(cli, "_run", rejected)
    assert main(["inspect", "--config", "/unused", "--run-dir", "/unused"]) == 3
    output = json.loads(capsys.readouterr().out)
    assert output["error"] == "provider_http_failed"
    assert output["detail"] == {"upstream_status": 401}


def test_export_requires_explicit_candidate_and_output(capsys):
    assert main(["export", "--run-dir", "/unused", "--config", "/unused"]) == 2
    assert json.loads(capsys.readouterr().out)["error"] == "arguments_invalid"


def test_examples_jsonl_is_frozen_before_request_identity(tmp_path, function_spec, capsys):
    from seldon_compiler.compile_contract import CompileRequest
    from seldon_compiler.contracts import digest

    requested, configured = files(tmp_path, function_spec)
    examples = tmp_path / "examples.jsonl"
    # 280 single-row groups exactly fill the default 160/40/80 layout.
    rows = [{"input": {"text": f"provided sample {i}"}, "group": f"sample-{i}"} for i in range(280)]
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

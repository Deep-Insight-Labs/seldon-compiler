"""Local run files are bounded, private, and independent of credential rotation."""

import os
import stat

import pytest
from test_compile_contract import configuration, request

from seldon_compiler.local_models import SecretReference
from seldon_compiler.run_files import FileError, read_json, run_identity, write_json


def test_identity_ignores_credential_reference_but_freezes_model_and_network(function_spec):
    requested, config = request(function_spec), configuration()
    changed = config.model_copy(
        update={
            "models": tuple(
                m.model_copy(update={"credential": SecretReference(env="ROTATED_KEY")})
                for m in config.models
            )
        }
    )
    assert run_identity(requested, config) == run_identity(requested, changed)
    changed = config.model_copy(
        update={"network": config.network.model_copy(update={"timeout_seconds": 30})}
    )
    assert run_identity(requested, config) != run_identity(requested, changed)


def test_atomic_file_private_permissions_and_round_trip(tmp_path):
    target = tmp_path / "request.json"
    write_json(target, {"version": "fixture", "count": 1})
    assert read_json(target) == {"version": "fixture", "count": 1}
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    write_json(target, {"count": 2})
    assert read_json(target) == {"count": 2}
    assert [p.name for p in tmp_path.iterdir()] == ["request.json"]


@pytest.mark.parametrize("content", ['{"x":1,"x":2}', '{"x":NaN}', "[" * 2000])
def test_duplicate_nonfinite_or_excessive_nesting_rejected(tmp_path, content):
    target = tmp_path / "input.json"
    target.write_text(content)
    with pytest.raises(FileError):
        read_json(target)


def test_symlink_oversize_and_nonregular_rejected(tmp_path):
    outside = tmp_path / "outside"
    outside.write_text("{}")
    target = tmp_path / "input.json"
    target.symlink_to(outside)
    with pytest.raises(FileError):
        read_json(target)
    with pytest.raises(FileError):
        write_json(target, {"replace": True})
    assert outside.read_text() == "{}"
    target.unlink()
    target.write_bytes(b" " * 1025)
    with pytest.raises(FileError):
        read_json(target, limit=1024)
    target.unlink()
    os.mkfifo(target)
    with pytest.raises(FileError):
        read_json(target)


def test_marked_secret_guard_checks_plain_strings_and_keys_without_requiring_unused_keys(
    monkeypatch,
):
    from seldon_compiler.run_files import assert_no_secrets

    config = configuration()
    models = tuple(
        m.model_copy(update={"credential": SecretReference(env="CUSTOMER_KEY")})
        for m in config.models
    )
    monkeypatch.delenv("CUSTOMER_KEY", raising=False)
    assert_no_secrets({"safe": True}, models)
    secret = 'synthetic-quote"and\\slash-token'
    monkeypatch.setenv("CUSTOMER_KEY", secret)
    for value in ({"nested": [secret]}, {secret: "reflected-key"}):
        with pytest.raises(FileError, match="credential_in_data"):
            assert_no_secrets(value, models)


def test_jsonl_reader_keeps_order_and_rejects_invalid_rows(tmp_path):
    from seldon_compiler.run_files import read_jsonl

    path = tmp_path / "examples.jsonl"
    path.write_text('{"input":{"text":"a"},"group":"one"}\n{"input":{"text":"b"}}\n')
    assert [row["input"]["text"] for row in read_jsonl(path)] == ["a", "b"]
    for content in (
        '{"input":{},"input":{}}\n',
        '{"input":{"value":NaN}}\n',
        '{"input":{}}\nnot-json\n',
        '{"input":{}}\n\n',
        "[]\n",
        '{"text":"unwrapped"}\n',
    ):
        path.write_text(content)
        with pytest.raises(FileError, match="input_invalid"):
            read_jsonl(path)
    path.write_text('{"input":{}}\n' * 3)
    with pytest.raises(FileError):
        read_jsonl(path, max_rows=2)
    with pytest.raises(FileError):
        read_jsonl(path, limit=5)

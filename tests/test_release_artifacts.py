"""Source-distribution validation must use the archive's probe and golden inputs."""

import asyncio
import io
import runpy
import tarfile
from pathlib import Path

import pytest


@pytest.fixture
def verifier():
    return runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "verify_artifacts.py"))


def archive(path, files):
    with tarfile.open(path, "w:gz") as output:
        for name, content in files.items():
            data = content.encode()
            info = tarfile.TarInfo("seldon_compiler-0.1.0.dev0/tests/" + name)
            info.size = len(data)
            output.addfile(info, io.BytesIO(data))
    return path


def test_source_probe_uses_archived_files_without_checkout_substitution(tmp_path, verifier):
    files = {name: "archived " + name for name in verifier["PROBE_FILES"]}
    artifact = archive(tmp_path / "compiler.tar.gz", files)
    probe = verifier["source_probe"](artifact, tmp_path / "extracted")
    assert probe.name == "wheel_probe.py"
    assert {p.name: p.read_text() for p in probe.parent.iterdir()} == files


@pytest.mark.parametrize("missing", ["recipe_goldens.json", "generation_cases.py"])
def test_source_probe_rejects_missing_golden_even_when_present_in_checkout(
    tmp_path, verifier, missing
):
    assert missing in verifier["PROBE_FILES"]
    files = {name: "archived " + name for name in verifier["PROBE_FILES"]}
    del files[missing]
    artifact = archive(tmp_path / "compiler.tar.gz", files)
    with pytest.raises(ValueError, match="compiler_probe_fixture_missing:" + missing):
        verifier["source_probe"](artifact, tmp_path / "extracted")


def test_installed_generation_probe_runs_real_function_spec(function_spec):
    helper = runpy.run_path(str(Path(__file__).with_name("generation_cases.py")))
    result = asyncio.run(helper["exercise_generation"](function_spec))
    assert result == {"dataset-v4": 20, "dataset-v5": 20}

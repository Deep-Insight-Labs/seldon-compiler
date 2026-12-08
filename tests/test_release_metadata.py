"""Release metadata binds exact public source and distribution bytes without local paths."""

import hashlib
import io
import json
import runpy
import tarfile
import zipfile
from pathlib import Path

import pytest


@pytest.fixture
def metadata_script():
    return runpy.run_path(
        str(Path(__file__).parents[1] / "scripts/release_metadata.py")
    )


@pytest.fixture
def distributions(tmp_path):
    metadata = b"Name: seldon-compiler\nVersion: 0.1.0.dev0\nRequires-Dist: seldon-runtime==0.1.1.dev2\n\n"
    wheel = tmp_path / "seldon_compiler-0.1.0.dev0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("seldon_compiler-0.1.0.dev0.dist-info/METADATA", metadata)
    source = tmp_path / "seldon_compiler-0.1.0.dev0.tar.gz"
    with tarfile.open(source, "w:gz") as archive:
        entry = tarfile.TarInfo("seldon_compiler-0.1.0.dev0/PKG-INFO")
        entry.size = len(metadata)
        archive.addfile(entry, io.BytesIO(metadata))
    (tmp_path / "sbom.cdx.json").write_text(
        json.dumps(
            {
                "bomFormat": "CycloneDX",
                "specVersion": "1.6",
                "metadata": {
                    "component": {"name": "seldon-compiler", "version": "0.1.0.dev0"}
                },
                "components": [{"name": "seldon-runtime", "version": "0.1.1.dev2"}],
            }
        )
    )
    return tmp_path


def test_provenance_hashes_exact_artifacts_and_records_only_public_identity(
    metadata_script, distributions
):
    value = metadata_script["provenance"](distributions, "a" * 40)
    assert value["source"]["revision"] == "a" * 40
    assert value["compiler_version"] == "0.1.0.dev0"
    assert value["runtime_version"] == "0.1.1.dev2"
    assert value["attestation"] == "unsigned"
    assert len(value["artifacts"]) == 3
    for item in value["artifacts"]:
        data = (distributions / item["name"]).read_bytes()
        assert item["sha256"] == hashlib.sha256(data).hexdigest()
        assert item["bytes"] == len(data)
    assert str(distributions) not in json.dumps(value)


def test_provenance_rejects_unpinned_source_or_duplicate_distributions(
    metadata_script, distributions
):
    with pytest.raises(ValueError):
        metadata_script["provenance"](distributions, "main")
    (distributions / "duplicate.whl").write_bytes(b"not-a-wheel")
    with pytest.raises(ValueError):
        metadata_script["provenance"](distributions, "a" * 40)


def test_sbom_removes_only_local_file_references_and_preserves_licenses_graph_hashes(
    metadata_script, tmp_path
):
    value = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.6",
        "components": [
            {
                "name": "seldon-compiler",
                "version": "0.1.0.dev0",
                "hashes": [{"alg": "SHA-256", "content": "a" * 64}],
                "licenses": [{"license": {"id": "Elastic-2.0"}}],
                "externalReferences": [
                    {"type": "distribution", "url": "file:///private/build/wheel.whl"},
                    {"type": "vcs", "url": "https://github.com/example/public"},
                ],
            }
        ],
        "dependencies": [{"ref": "compiler", "dependsOn": ["runtime"]}],
    }
    path = tmp_path / "sbom.cdx.json"
    path.write_text(json.dumps(value))
    metadata_script["sanitize_sbom"](path)
    expected = value.copy()
    expected["components"][0]["externalReferences"].pop(0)
    assert json.loads(path.read_text()) == expected
    assert "/private/build" not in path.read_text()


def test_provenance_refuses_inventory_of_a_different_runtime(
    metadata_script, distributions
):
    path = distributions / "sbom.cdx.json"
    value = json.loads(path.read_text())
    value["components"][0]["version"] = "0.1.1.dev1"
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="sbom_identity_mismatch"):
        metadata_script["provenance"](distributions, "a" * 40)


def test_release_revision_must_be_on_main(metadata_script, tmp_path):
    # Review gap closure D2: published versions are immutable, so a release
    # revision must already be on main (runtime dev4/dev5 were not).
    import subprocess

    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=tmp_path, check=True, capture_output=True, text=True
        ).stdout.strip()

    git("init", "-q", "-b", "main")
    git(
        "-c",
        "user.email=t@example.com",
        "-c",
        "user.name=t",
        "commit",
        "-q",
        "--allow-empty",
        "-m",
        "base",
    )
    on_main = git("rev-parse", "HEAD")
    git("checkout", "-q", "-b", "feature")
    git(
        "-c",
        "user.email=t@example.com",
        "-c",
        "user.name=t",
        "commit",
        "-q",
        "--allow-empty",
        "-m",
        "feature",
    )
    off_main = git("rev-parse", "HEAD")
    metadata_script["require_on_main"](on_main, repository=tmp_path, main="main")
    with pytest.raises(ValueError, match="release_revision_not_on_main"):
        metadata_script["require_on_main"](off_main, repository=tmp_path, main="main")

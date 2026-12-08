"""Record unsigned build evidence for exact public source and distribution bytes.

CycloneDX inventories a separate installed compiler[search] environment. Local
installation locations are not provenance: remove only file-scheme references,
retaining package identities, dependencies, licenses and artifact hashes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import tarfile
import zipfile
from email.parser import BytesParser
from pathlib import Path

REPOSITORY = "https://github.com/Deep-Insight-Labs/seldon-compiler"


def _revision(value):
    if not re.fullmatch(r"[0-9a-f]{40}", value):
        raise ValueError("exact_source_revision_required")


def require_on_main(
    revision: str, *, repository: Path = Path("."), main: str = "origin/main"
):
    """Refuse a release revision that ``main`` does not contain.

    Published versions are immutable; a release cut from a feature branch leaves
    main without the code consumers pin. CI builds pull requests, so the check is
    opt-in (``--require-on-main``) and part of the release procedure.
    """
    _revision(revision)
    result = subprocess.run(
        ["git", "merge-base", "--is-ancestor", revision, main],
        cwd=repository,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise ValueError("release_revision_not_on_main")


def sanitize_sbom(path: Path):
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict) or value.get("bomFormat") != "CycloneDX":
        raise ValueError("cyclonedx_sbom_required")

    def visit(node):
        if isinstance(node, dict):
            if "externalReferences" in node:
                node["externalReferences"] = [
                    item
                    for item in node["externalReferences"]
                    if not str(item.get("url", "")).lower().startswith("file:")
                ]
            for child in node.values():
                visit(child)
        elif isinstance(node, list):
            for child in node:
                visit(child)

    visit(value)
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")


def _identity(data):
    metadata = BytesParser().parsebytes(data)
    version = metadata.get("Version", "")
    if metadata.get("Name", "").replace(
        "_", "-"
    ) != "seldon-compiler" or not re.fullmatch(r"[a-zA-Z0-9.+_-]+", version):
        raise ValueError("compiler_distribution_required")
    pins = [
        re.fullmatch(r"seldon-runtime\s*==\s*([a-zA-Z0-9.+_-]+)", requirement)
        for requirement in metadata.get_all("Requires-Dist", [])
    ]
    runtime = [match.group(1) for match in pins if match]
    if len(runtime) != 1:
        raise ValueError("exact_runtime_pin_required")
    return version, runtime[0]


def provenance(directory: Path, revision: str):
    _revision(revision)
    wheels, sources = list(directory.glob("*.whl")), list(directory.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sources) != 1:
        raise ValueError("one_wheel_and_sdist_required")
    with zipfile.ZipFile(wheels[0]) as wheel:
        names = [
            name for name in wheel.namelist() if name.endswith(".dist-info/METADATA")
        ]
        if len(names) != 1:
            raise ValueError("compiler_metadata_required")
        identity = _identity(wheel.read(names[0]))
    with tarfile.open(sources[0], "r:gz") as source:
        entries = [
            entry
            for entry in source.getmembers()
            if entry.name.count("/") == 1 and entry.name.endswith("/PKG-INFO")
        ]
        if len(entries) != 1 or not entries[0].isfile():
            raise ValueError("compiler_metadata_required")
        stream = source.extractfile(entries[0])
        assert stream is not None
        with stream:
            if _identity(stream.read()) != identity:
                raise ValueError("distribution_identity_mismatch")
    sbom = directory / "sbom.cdx.json"
    inventory = json.loads(sbom.read_bytes())
    if inventory.get("bomFormat") != "CycloneDX":
        raise ValueError("cyclonedx_sbom_required")
    components = [
        *inventory.get("components", []),
        inventory.get("metadata", {}).get("component", {}),
    ]
    installed = {
        item.get("name", "").replace("_", "-"): item.get("version")
        for item in components
    }
    if (installed.get("seldon-compiler"), installed.get("seldon-runtime")) != identity:
        raise ValueError("sbom_identity_mismatch")
    artifacts = []
    for artifact in sorted([*wheels, *sources, sbom]):
        content = artifact.read_bytes()
        artifacts.append(
            {
                "name": artifact.name,
                "bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
            }
        )
    return {
        "version": "compiler-build-provenance-v1",
        "attestation": "unsigned",
        "source": {"repository": REPOSITORY, "revision": revision},
        "compiler_version": identity[0],
        "runtime_version": identity[1],
        "sbom_scope": (
            "clean compiler[search] environment including its installer; no build/test tooling"
        ),
        "artifacts": artifacts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, default=Path("dist"))
    parser.add_argument("--revision", required=True)
    parser.add_argument(
        "--require-on-main",
        action="store_true",
        help="refuse a revision that origin/main does not contain (release builds)",
    )
    args = parser.parse_args()
    _revision(args.revision)
    if args.require_on_main:
        require_on_main(args.revision)
    sanitize_sbom(args.dist / "sbom.cdx.json")
    value = provenance(args.dist, args.revision)
    (args.dist / "provenance.json").write_text(json.dumps(value, indent=2) + "\n")


if __name__ == "__main__":
    main()

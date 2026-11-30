"""Exercise release distributions in clean environments outside the checkout.

An explicit runtime wheel supports local development while that exact dependency
is unpublished. It never establishes independently installable release evidence.
"""

import argparse
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROBE_FILES = (
    "wheel_probe.py",
    "recipe_cases.py",
    "recipe_goldens.json",
    "proposal_goldens.json",
    "feedback_cases.py",
    "feedback_goldens.json",
    "generation_cases.py",
)


def source_probe(artifact: Path, destination: Path) -> Path:
    """Use the sdist's own probe and fixtures; checkout files cannot mask omissions."""
    destination.mkdir()
    with tarfile.open(artifact, "r:gz") as archive:
        for name in PROBE_FILES:
            matches = [m for m in archive.getmembers() if m.name.endswith("/tests/" + name)]
            if len(matches) != 1 or not matches[0].isfile():
                raise ValueError("compiler_probe_fixture_missing:" + name)
            source = archive.extractfile(matches[0])
            assert source is not None
            with source:
                (destination / name).write_bytes(source.read())
    return destination / "wheel_probe.py"


def verify(artifact: Path, runtime_wheel: Path | None) -> None:
    artifact = artifact.resolve()
    if not artifact.is_file() or not artifact.name.endswith((".whl", ".tar.gz")):
        raise ValueError("compiler_distribution_required")
    candidates = [str(artifact)]
    if runtime_wheel is not None:
        runtime_wheel = runtime_wheel.resolve()
        if not runtime_wheel.is_file() or runtime_wheel.suffix != ".whl":
            raise ValueError("runtime_wheel_required")
        # pip validates its metadata against the compiler's exact runtime pin.
        candidates.append(str(runtime_wheel))
    with tempfile.TemporaryDirectory(prefix="seldon-compiler-install-") as temporary:
        directory = Path(temporary)
        subprocess.run(
            [sys.executable, "-m", "venv", str(directory / "venv")],
            check=True,
            timeout=60,
        )
        python = directory / "venv/bin/python"
        subprocess.run(
            [
                str(python),
                "-m",
                "pip",
                "--isolated",
                "install",
                "--index-url",
                "https://pypi.org/simple/",
                *candidates,
            ],
            cwd=directory,
            check=True,
            timeout=300,
        )
        probe = (
            source_probe(artifact, directory / "probe")
            if artifact.name.endswith(".tar.gz")
            else ROOT / "tests/wheel_probe.py"
        )
        subprocess.run(
            [str(python), "-I", str(probe)],
            cwd=directory,
            check=True,
            timeout=60,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("distributions", type=Path, nargs="+")
    parser.add_argument("--runtime-wheel", type=Path)
    args = parser.parse_args()
    for distribution in args.distributions:
        verify(distribution, args.runtime_wheel)

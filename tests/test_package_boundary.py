"""Check the installed artifact, including imports hidden behind lazy branches."""

import ast
import json
import subprocess
import sys
from importlib.metadata import distribution
from pathlib import Path

import seldon_compiler

FORBIDDEN = frozenset(
    {"seldon", "sqlalchemy", "celery", "redis", "workos", "stripe", "azure", "boto3"}
)


def test_installed_source_closure_contains_no_platform_imports():
    root = Path(seldon_compiler.__file__).parent
    files = list(root.rglob("*.py"))
    assert files
    for path in files:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and not node.level:
                imports = [node.module or ""]
            elif isinstance(node, ast.Import):
                imports = [alias.name for alias in node.names]
            else:
                continue
            assert not FORBIDDEN.intersection(name.split(".")[0] for name in imports), path.name


def test_installed_wheel_contains_only_public_package():
    installed = distribution("seldon-compiler")
    origin = json.loads(installed.read_text("direct_url.json") or "{}")
    assert not origin.get("dir_info", {}).get("editable"), "test the built wheel"
    files = installed.files
    assert files
    assert not any(str(path).startswith("seldon/") for path in files)
    assert all(
        str(path).startswith("seldon_compiler/")
        or ".dist-info/" in str(path)
        or str(path).endswith(".pyc")
        or str(path) == "../../../bin/seldon-compiler"
        for path in files
    )


def test_fresh_installed_wheel_probe(tmp_path):
    probe = Path(__file__).with_name("wheel_probe.py")
    completed = subprocess.run(
        [sys.executable, "-I", str(probe)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    evidence = json.loads(completed.stdout)
    assert evidence["core_wheel_probe"] == "passed"
    assert {
        "planning",
        "recipes",
        "proposals",
        "local_provider",
        "local_state",
        "local_transport",
        "assessment",
        "feedback_search",
        "frozen_options",
        "judge_controls",
    } <= set(evidence["imported_modules"])
    assert evidence["recipe_cases"] == ["chunking", "decomposition", "spans"]
    assert evidence["repaired_candidates"] == 1
    assert evidence["feedback_candidates"] == 1
    assert evidence["explicit_judge"] == "passed"

"""The documented no-API-key demo keeps working against the installed CLI and runtime."""

import os
import subprocess
import sys
from pathlib import Path

DEMO = Path(__file__).resolve().parents[1] / "examples" / "offline_demo.py"


def test_offline_demo_compiles_exports_and_runs(tmp_path):
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, str(DEMO), str(tmp_path / "demo")],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert "eligible alternatives: 1" in result.stdout
    assert "Quality relative to the original: not_worse" in result.stdout
    assert '[{"category": "billing"}, {"category": "technical"}]' in result.stdout
    assert (tmp_path / "demo" / "artifact" / "manifest.json").is_file()

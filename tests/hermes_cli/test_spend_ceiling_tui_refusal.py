"""`hermes chat --tui` cannot carry the one-shot spend ceiling: the real CLI refuses the flags before
the TUI starts instead of launching it without the requested protection."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("flags", [["--max-budget-usd", "0.05"], ["--max-budget-usd", "0.05", "--require-pricing"]])
def test_tui_refuses_spend_ceiling_flags_before_launch(tmp_path, flags):
    home = tmp_path / "home"
    (home / ".hermes").mkdir(parents=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("HERMES_")}
    env.update(HOME=str(home), HERMES_HOME=str(home / ".hermes"))
    proc = subprocess.run([sys.executable, "-m", "hermes_cli.main", "chat", "--tui", "-q", "hi", *flags],
                          cwd=tmp_path, env={**env, "PYTHONPATH": str(REPO)}, stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, encoding="utf-8", timeout=120, check=False)
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert "Unsupported --tui options: " + ", ".join(f for f in flags if f.startswith("--")) in proc.stderr
    assert "No session was started" in proc.stderr
    assert "Preparing the isolated Hermes runtime" not in proc.stdout + proc.stderr  # the TUI never started

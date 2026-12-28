"""A gateway with collection off still removes desktop markers without loading its UI stack."""
import subprocess
import sys
from pathlib import Path

from tests.fixtures.child_env import hermes_child_env


def test_opt_out_removes_onboarding_latch_without_desktop_import(tmp_path):
    latch = tmp_path / "telemetry" / "shared_metrics" / "desktop_onboarding" / "old.json"
    latch.parent.mkdir(parents=True)
    latch.write_text("{}", encoding="utf-8")
    probe = subprocess.run(
        [sys.executable, "-c", """
import sys
from unittest.mock import patch
from hermes_cli.observability import shared_metrics_process

with patch("hermes_cli.observability.shared_metrics_update._collection_on", return_value=False):
    shared_metrics_process.begin_process("gateway")
assert "hermes_cli.observability.shared_metrics_desktop" not in sys.modules
"""],
        cwd=Path(__file__).resolve().parents[2],
        env=hermes_child_env(("PATH", "SYSTEMROOT", "TEMP", "TMP"), HERMES_HOME=str(tmp_path)),
        capture_output=True, text=True, timeout=60, check=False,
    )
    assert probe.returncode == 0, probe.stdout + probe.stderr
    assert not latch.exists()

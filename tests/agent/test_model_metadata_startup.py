"""Importing metadata must leave provider discovery to the first actual lookup."""
import subprocess
import sys
from pathlib import Path

from tests.fixtures.child_env import hermes_child_env


def test_provider_enumeration_waits_for_url_fallback(tmp_path):
    # Other tests may already have initialized the registry. Probe a fresh interpreter.
    probe = subprocess.run(
        [sys.executable, "-c", """
from types import SimpleNamespace
from unittest.mock import Mock
import providers

profile = SimpleNamespace(name="example", aliases=(), get_hostname=lambda: "example.test")
providers.list_providers = Mock(return_value=[profile])
providers.profile_for_host = Mock(return_value=None)
from agent import model_metadata as metadata

providers.list_providers.assert_not_called()
assert metadata._infer_provider_from_url("https://example.test/v1") == "example"
assert metadata._infer_provider_from_url("https://api.openai.com/v1") == "openai"
providers.list_providers.assert_called_once_with()
providers.list_providers.return_value = []
assert metadata._infer_provider_from_url("https://example.test/v1") is None
"""],
        cwd=Path(__file__).resolve().parents[2],
        env=hermes_child_env(("PATH", "SYSTEMROOT", "TEMP", "TMP"), HERMES_HOME=str(tmp_path)),
        capture_output=True, text=True, timeout=60, check=False,
    )
    assert probe.returncode == 0, probe.stdout + probe.stderr

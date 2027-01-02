"""A native ``nemo_relay`` that crashes on import must not take the Hermes process down (#176141)."""
from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

import pytest

from agent import relay_runtime
from hermes_cli.doctor_config import _check_relay_plugins

REPO = Path(__file__).resolve().parents[2]

# Runs in a child: without the guard the import kills whichever process performs it.
_HOST = """
import subprocess, sys
sys.path[:0] = sys.argv[1:]
from agent import relay_runtime, turn_preload
from hermes_cli.relay_plugin_migrate import relay_plugin_payload_from_legacy_env

probes, run = [], subprocess.run
subprocess.run = lambda *a, **k: probes.append(a) or run(*a, **k)
turn_preload.preload_first_turn_modules()
hosts = [relay_runtime.HOST_REGISTRY.for_profile(key) for key in ("one", "two")]
assert all(isinstance(host, relay_runtime.NoopRelayRuntime) for host in hosts), hosts
assert "crashed" in hosts[0].reason
try:
    relay_plugin_payload_from_legacy_env({})
except ModuleNotFoundError:
    print("alive", sum("import nemo_relay" in str(a) for a in probes))
"""


def _fake_package(root: Path, source: str) -> str:
    package = root / "fake" / "nemo_relay"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(source, encoding="utf-8")
    return str(package.parent)


def test_a_crashing_binding_leaves_the_process_running_without_relay(tmp_path):
    fake = _fake_package(tmp_path, "import faulthandler\nfaulthandler._read_null()\n")
    proc = subprocess.run([sys.executable, "-c", _HOST, fake, str(REPO)], cwd=tmp_path, stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, encoding="utf-8", timeout=120, check=False)
    assert proc.stdout.split() == ["alive", "1"], (proc.returncode, proc.stderr[-2000:])


@pytest.mark.parametrize("probe_times_out", [False, True])
def test_doctor_still_reports_a_broken_install(tmp_path, monkeypatch, capsys, probe_times_out):
    """Only a crash means "not available here": any other failure keeps its own error and its warning."""
    for name in [name for name in sys.modules if name.split(".")[0] == "nemo_relay"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(_fake_package(tmp_path, "raise ImportError('invalid ELF header')\n"))
    importlib.invalidate_caches()
    relay_runtime._nemo_relay_crash_code.cache_clear()
    if probe_times_out:
        def expired(cmd, **kwargs):
            raise subprocess.TimeoutExpired(cmd, 15)
        monkeypatch.setattr(relay_runtime.subprocess, "run", expired)
    try:
        _check_relay_plugins(False)
    finally:
        relay_runtime._nemo_relay_crash_code.cache_clear()
    output = capsys.readouterr().out
    assert "invalid ELF header" in output
    assert "not available on this platform" not in output

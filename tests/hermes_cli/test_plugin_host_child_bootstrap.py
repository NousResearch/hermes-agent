"""Invariant tests: ``hermes_cli.plugin_host_child`` must bootstrap PM dependencies before third-party imports.

In a PM install, ``PluginHost`` and ``plugin_host_profiles`` spawn the bare store interpreter as
``sys.executable -P -m hermes_cli.plugin_host_child`` with a rebuilt child ``PYTHONPATH`` containing
only the repository root. Until ``hermes_bootstrap`` runs and activates the committed dependency
environment, third-party packages (such as ``ruamel.yaml``) are not importable.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

from hermes_cli.plugin_host_wire import Channel

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _bare_pm_env(tmp_path: Path) -> dict[str, str]:
    """Environment for ``python -S -P`` where third-party site-packages are unavailable until
    ``hermes_bootstrap`` is imported (simulating a bare PM store interpreter)."""
    shim_dir = tmp_path / "bootstrap_shim"
    shim_dir.mkdir(exist_ok=True)
    (shim_dir / "hermes_bootstrap.py").write_text(
        "import site\nsite.main()\n",
        encoding="utf-8",
    )
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    env = {
        key: os.environ[key]
        for key in ("PATH", "LANG", "LC_ALL", "TZ", "SYSTEMROOT")
        if key in os.environ
    }
    env.update(
        HOME=str(tmp_path),
        USERPROFILE=str(tmp_path),
        HERMES_HOME=str(home),
        HERMES_PLUGIN_HOST_LOG_LEVEL="WARNING",
        PYTHONPATH=os.pathsep.join([str(shim_dir), str(_REPO_ROOT)]),
    )
    return env


def test_plugin_host_child_bootstraps_before_third_party_imports(tmp_path):
    """Launching ``python -S -P -m hermes_cli.plugin_host_child`` completes the ``hello`` handshake
    when third-party dependencies only become importable after ``hermes_bootstrap`` runs."""
    env = _bare_pm_env(tmp_path)
    proc = subprocess.Popen(
        [sys.executable, "-S", "-P", "-m", "hermes_cli.plugin_host_child"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        cwd=str(tmp_path / "home"),
        bufsize=0,
    )
    assert proc.stdout is not None and proc.stdin is not None and proc.stderr is not None
    channel = Channel(proc.stdout, proc.stdin, lambda _method, _params: None, name="test-bootstrap").start()
    try:
        info = channel.call("hello", {}, timeout=15)
        assert isinstance(info, dict) and info.get("pid") == proc.pid
    except Exception:
        stderr = proc.stderr.read().decode("utf-8", "replace")
        raise AssertionError(f"plugin_host_child failed to start under bare interpreter:\n{stderr}")
    finally:
        channel.close("test done")
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def test_plugin_host_child_extract_profiles_bootstraps_before_third_party_imports(tmp_path):
    """``--extract-profiles`` succeeds under a bare interpreter where only ``hermes_bootstrap``
    activates third-party dependencies."""
    plugin_dir = tmp_path / "empty_provider"
    plugin_dir.mkdir()
    (plugin_dir / "__init__.py").write_text("", encoding="utf-8")

    env = _bare_pm_env(tmp_path)
    done = subprocess.run(
        [
            sys.executable,
            "-S",
            "-P",
            "-m",
            "hermes_cli.plugin_host_child",
            "--extract-profiles",
            str(plugin_dir),
            "_test_empty_provider",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        env=env,
        cwd=str(tmp_path / "home"),
        timeout=30,
        check=False,
    )
    assert done.returncode == 0, f"stderr:\n{done.stderr.decode('utf-8', 'replace')}"
    payload = json.loads(done.stdout.decode("utf-8"))
    assert payload == {"profiles": []}

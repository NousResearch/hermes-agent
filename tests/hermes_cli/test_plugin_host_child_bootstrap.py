"""``hermes_cli.plugin_host_child`` boots on a bare store interpreter.

In a PM install both spawn sites (``PluginHost`` and ``plugin_host_profiles._extract``) run
``sys.executable -P -m hermes_cli.plugin_host_child`` with only the repository on ``PYTHONPATH``, so
no third-party package is importable until ``hermes_bootstrap`` activates the committed environment.
A dependency imported before that killed every secondary profile's plugin host (#174894).
"""
import json
import subprocess
import sys

import pytest

from tests.bots import test_bot_mode_dm_entry as bare_entry

committed_home = bare_entry.committed_home  # a real committed generation, the only way to the packages


@pytest.mark.platforms("any")  # a real child interpreter: import paths and activation are per-OS
@pytest.mark.parametrize("mode", ["host", "extract"])
def test_plugin_host_child_activates_dependencies_before_importing_them(tmp_path, committed_home, mode):
    _home, env = committed_home
    env["PYTHONPATH"] = str(bare_entry.REPO)
    plugin_dir = tmp_path / "provider"
    plugin_dir.mkdir()
    (plugin_dir / "__init__.py").write_text("", encoding="utf-8")
    args = ["--extract-profiles", str(plugin_dir), "_test_bare_provider"] if mode == "extract" else []

    # -S: no site-packages, as in the store interpreter. A host whose stdin is closed boots, then exits 0.
    done = subprocess.run([sys.executable, "-S", "-P", "-m", "hermes_cli.plugin_host_child", *args],
                          stdin=subprocess.DEVNULL, capture_output=True, env=env, cwd=tmp_path,
                          timeout=120, check=False)

    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    if mode == "extract":
        assert json.loads(done.stdout) == {"profiles": []}

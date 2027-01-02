"""A login or API-key change saved beside another process's setting must keep both."""
import subprocess
import sys

import hermes_yaml as yaml
import pytest

from tests.waiting import wait_until

_SETTINGS = 40
_SCRIPT = f"""
import sys, time
from pathlib import Path
role, home = sys.argv[1], Path(sys.argv[2])
from hermes_cli.auth import _reset_config_provider, _update_config_for_provider
from hermes_cli.config_backend import write_config_key
from hermes_cli.credential_lifecycle import _scrub_config_yaml_mirrors
(home / f"ready_{{role}}").touch()
while not (home / "go").exists():
    time.sleep(0.005)
if role == "settings":
    for i in range({_SETTINGS}):
        write_config_key(home / "config.yaml", f"probe.k{{i}}", i)
    (home / "done").touch()
else:
    turn = 0
    while not (home / "done").exists():
        if role == "login":
            _update_config_for_provider("nous", f"https://example.com/{{turn}}")
            _reset_config_provider()
        else:
            assert _scrub_config_yaml_mirrors(f"key-{{turn}}", f"key-{{turn + 1}}")
        turn += 1
    assert turn
"""


@pytest.mark.parametrize("writer", ["login", "api_key"])
def test_account_saves_keep_settings_another_process_saves(tmp_path, monkeypatch, writer):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    config = tmp_path / "config.yaml"
    config.write_text(
        "# my note\nmodel:\n  default: a/b\nauxiliary:\n  vision:\n    api_key: key-0  # rotated\n", encoding="utf-8")
    procs = {role: subprocess.Popen([sys.executable, "-c", _SCRIPT, role, str(tmp_path)], stdin=subprocess.DEVNULL)
             for role in ("settings", writer)}
    wait_until(lambda: all((tmp_path / f"ready_{role}").exists() or p.poll() is not None
                           for role, p in procs.items()), timeout=120)
    (tmp_path / "go").touch()
    assert [p.wait(timeout=120) for p in procs.values()] == [0, 0]
    text = config.read_text(encoding="utf-8-sig")
    assert yaml.safe_load(text)["probe"] == {f"k{i}": i for i in range(_SETTINGS)}
    assert "# my note" in text and "# rotated" in text

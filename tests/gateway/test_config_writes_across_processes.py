"""Two gateway processes saving different settings at the same moment must both keep their change."""
import subprocess
import sys

import hermes_yaml as yaml

from tests.waiting import wait_until

_WRITER = """
import sys, time
from pathlib import Path
from types import SimpleNamespace
name, home = sys.argv[1], Path(sys.argv[2])
if name == "slash":
    from gateway.slash_commands_model import GatewayModelCommandsMixin
    runner = type("Runner", (GatewayModelCommandsMixin,), {})()
    save = lambda i: runner._save_gateway_config_key(f"probe_slash.k{i}", i)
else:
    from gateway.session_tui_config import _write_profile_config
    connection = SimpleNamespace(authority=SimpleNamespace(profile_id=str(home)))
    def save(i):
        def edit(cfg):
            cfg.setdefault("probe_toggle", {})[f"k{i}"] = i
            return True, ()
        return _write_profile_config(connection, edit)
assert save("warm")  # imports done: from "go" on, both processes only save
(home / f"ready_{name}").touch()
while not (home / "go").exists():
    time.sleep(0.005)
assert all(save(i) for i in range(40))
"""


def test_two_processes_saving_different_settings_keep_both(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("model:\n  default: a/b\n", encoding="utf-8")
    writers = {name: subprocess.Popen([sys.executable, "-c", _WRITER, name, str(tmp_path)], stdin=subprocess.DEVNULL)
               for name in ("slash", "toggle")}
    wait_until(lambda: all((tmp_path / f"ready_{name}").exists() or p.poll() is not None
                           for name, p in writers.items()), timeout=120)
    (tmp_path / "go").touch()
    assert [p.wait(timeout=120) for p in writers.values()] == [0, 0]
    saved = yaml.safe_load((tmp_path / "config.yaml").read_text(encoding="utf-8-sig"))
    assert {k: len(saved.get(k, {})) for k in ("probe_slash", "probe_toggle")} == {"probe_slash": 41, "probe_toggle": 41}

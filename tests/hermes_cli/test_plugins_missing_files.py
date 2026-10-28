"""An installed plugin whose folder was deleted stays visible and removable.

Before: ``plugins list`` omitted it and ``remove`` answered "No plugin named", while ``plugins.enabled``, the
install record and any sign-in still named it.
"""

from __future__ import annotations

import json

import pytest
import hermes_yaml as yaml

from hermes_cli import plugins_cmd
from tui_gateway import server

_SOURCE = "https://github.com/example/plugins#gone"


@pytest.fixture
def home(tmp_path, monkeypatch):
    hermes_home = tmp_path / "hermes-home"
    plugins = hermes_home / "plugins"
    (plugins / "present").mkdir(parents=True)
    # disk-cleanup is bundled: its deleted override leaves the bundled copy, which still loads.
    (plugins / ".install-metadata.json").write_text(json.dumps({
        "gone": {"source": _SOURCE}, "present": {"source": "https://github.com/example/present"},
        "disk-cleanup": {"source": "https://github.com/example/disk-cleanup"},
    }), encoding="utf-8")
    (hermes_home / "config.yaml").write_text(yaml.safe_dump(
        {"plugins": {"enabled": ["disk-cleanup", "gone", "keep-me", "present"], "disabled": []}}), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    return hermes_home


def test_list_shows_an_enabled_plugin_whose_files_are_gone(home, capsys):
    plugins_cmd.cmd_list(type("A", (), {"json": True})())
    rows = json.loads(capsys.readouterr().out)

    assert [(row["name"], row["source"]) for row in rows if row["status"] == "missing"] == [("gone", _SOURCE)]


def test_remove_forgets_a_plugin_whose_files_are_gone(home):
    (home / "auth.json").write_text(json.dumps(
        {"providers": {}, "plugin_oauth": {"gone:acme": {"access_token": "a"}, "present:acme": {"access_token": "b"}}}),
        encoding="utf-8")

    resp = server.handle_request({"id": "1", "method": "plugins.manage",
                                  "params": {"action": "remove", "name": "gone"}})

    assert resp["result"]["ok"] is True
    assert "gone" not in json.loads((home / "plugins" / ".install-metadata.json").read_text(encoding="utf-8"))
    enabled = yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))["plugins"]["enabled"]
    assert enabled == ["disk-cleanup", "keep-me", "present"]
    # A later install under the same name must not inherit the sign-in.
    assert set(json.loads((home / "auth.json").read_text(encoding="utf-8"))["plugin_oauth"]) == {"present:acme"}

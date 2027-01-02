"""An installed plugin whose folder was deleted stays visible and removable.

Before: ``plugins list`` omitted it and ``remove`` answered "No plugin named", while ``plugins.enabled``, the
install record and any sign-in still named it.
"""

from __future__ import annotations

import json

import pytest
import hermes_yaml as yaml

from hermes_cli import plugins_cmd
from hermes_cli.profiles_run_elsewhere import mark_profile_run_elsewhere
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


@pytest.mark.parametrize("disabled", [[], ["gone"]])
def test_missing_memory_provider_is_selected_without_an_enabled_entry(home, capsys, disabled):
    (home / "config.yaml").write_text(yaml.safe_dump(
        {"memory": {"provider": "gone"}, "plugins": {"disabled": disabled}}), encoding="utf-8")
    plugins_cmd.cmd_list(type("A", (), {"json": True, "enabled": True})())
    rows = json.loads(capsys.readouterr().out)

    assert [row["name"] for row in rows if row["status"] == "missing"] == ([] if disabled else ["gone"])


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


@pytest.mark.parametrize("record", [{"catalog": {"name": "catalog-entry"}}, {"catalog_name": "catalog-entry"}])
def test_remove_refuses_while_the_missing_plugin_runs_a_profile_under_its_catalog_name(home, record):
    metadata = home / "plugins" / ".install-metadata.json"
    metadata.write_text(json.dumps({"gone": {"source": _SOURCE, **record}}), encoding="utf-8")
    (home / "profiles" / "work").mkdir(parents=True)
    mark_profile_run_elsewhere("work", "catalog-entry", root=home)
    before = metadata.read_bytes(), (home / "config.yaml").read_bytes()

    assert "'work'" in plugins_cmd.dashboard_remove_user_plugin("gone").get("error", "")
    assert (metadata.read_bytes(), (home / "config.yaml").read_bytes()) == before
    assert plugins_cmd.dashboard_remove_user_plugin("gone", force=True)["ok"] is True


def test_a_deleted_install_leaves_a_working_plugin_that_shares_its_name_on(home, tmp_path, monkeypatch):
    # A project plugin has the deleted install's name; an installed one has the older name of another (google-meet).
    for tree in (tmp_path / ".hermes" / "plugins" / "gone", home / "plugins" / "google_meet"):
        tree.mkdir(parents=True)
        (tree / "plugin.yaml").write_text(f"name: {tree.name}\nversion: '1.0'\n", encoding="utf-8")
    (home / "plugins" / ".install-metadata.json").write_text(
        json.dumps({"gone": {"source": _SOURCE}, "google-meet": {"source": _SOURCE}}), encoding="utf-8")
    (home / "config.yaml").write_text(
        yaml.safe_dump({"plugins": {"enabled": ["gone", "google-meet", "google_meet"], "disabled": []}}), encoding="utf-8")
    monkeypatch.setenv("HERMES_ENABLE_PROJECT_PLUGINS", "1")
    monkeypatch.chdir(tmp_path)

    assert plugins_cmd.dashboard_remove_user_plugin("gone")["ok"] is False
    assert plugins_cmd.dashboard_remove_user_plugin("google-meet")["ok"] is True
    enabled = yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))["plugins"]["enabled"]
    assert enabled == ["gone", "google_meet"]

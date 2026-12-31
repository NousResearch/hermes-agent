"""A profile a plugin runs elsewhere is not renamed or cloned on this host.

The marker is kept under the profile's name, so it does not follow a renamed or copied home: the
host would then serve that home and load the env file the backend elsewhere writes. The command
line, the dashboard routes and the gateway's ``profiles.create`` refuse instead (#171439).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from hermes_cli import profiles
from hermes_cli import profiles_run_elsewhere as pre
from hermes_cli.profile_cmd import cmd_profile
from hermes_cli.subcommands.profile import build_profile_parser


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A Hermes root with the profiles ``ops`` (marked) and ``dev``."""
    home = tmp_path / ".hermes"
    for folder in (home, home / "profiles" / "ops", home / "profiles" / "dev"):
        folder.mkdir(parents=True)
        (folder / "config.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_TUI_GATEWAY_URL", raising=False)
    pre.mark_profile_run_elsewhere("ops", "sandbox-plugin")
    return home


@pytest.fixture
def client(root):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from hermes_cli import web_server
    with TestClient(web_server.app, raise_server_exceptions=False) as c:
        c.headers["Authorization"] = f"Bearer {web_server._SESSION_TOKEN}"
        yield c


def _hermes_profile(*argv: str) -> None:
    parser = argparse.ArgumentParser()
    build_profile_parser(parser.add_subparsers(), cmd_profile=cmd_profile)
    args = parser.parse_args(["profile", *argv])
    args.func(args)


def _names(root: Path) -> list[str]:
    return sorted(entry.name for entry in (root / "profiles").iterdir() if not entry.name.startswith("."))


def _served() -> list[str]:
    return [name for name, _home in profiles.profiles_to_serve(True)]


def test_rename_refuses_a_marked_profile_until_the_marker_is_cleared(root, capsys):
    with pytest.raises(SystemExit) as refused:
        _hermes_profile("rename", "ops", "free")
    said = capsys.readouterr().out
    assert refused.value.code == 1
    assert "Cannot rename" in said and "sandbox-plugin" in said
    assert _names(root) == ["dev", "ops"] and _served() == ["default", "dev"]

    pre.clear_profile_run_elsewhere("ops", "sandbox-plugin")
    _hermes_profile("rename", "ops", "free")
    assert _names(root) == ["dev", "free"]


def test_rename_refuses_a_name_whose_marker_outlived_its_profile(root, client, capsys):
    """The marker would cover the home that takes the name: the host would stop serving it, and
    would then refuse to rename it back."""
    _hermes_profile("delete", "ops", "--yes")
    assert _names(root) == ["dev"] and pre.run_elsewhere("ops")
    capsys.readouterr()

    with pytest.raises(SystemExit) as refused:
        _hermes_profile("rename", "dev", "ops")
    said = capsys.readouterr().out
    assert refused.value.code == 1
    assert "Cannot rename a profile to 'ops'" in said and "sandbox-plugin" in said
    answer = client.patch("/api/profiles/dev", json={"new_name": "ops"})
    assert answer.status_code == 409, answer.text
    assert _names(root) == ["dev"] and _served() == ["default", "dev"]

    pre.clear_profile_run_elsewhere("ops", "sandbox-plugin")
    _hermes_profile("rename", "dev", "ops")
    assert _names(root) == ["ops"] and _served() == ["default", "ops"]


@pytest.mark.parametrize("home, options", [
    (".", ["--clone-from", "ops"]),
    (".", ["--clone-from", "ops", "--clone-all"]),
    ("profiles/ops", ["--clone"]),
])
def test_create_refuses_to_clone_a_marked_profile(root, monkeypatch, capsys, home, options):
    monkeypatch.setenv("HERMES_HOME", str(root / home))
    with pytest.raises(SystemExit) as refused:
        _hermes_profile("create", "copy", "--no-alias", *options)
    said = capsys.readouterr().out
    assert refused.value.code == 1
    assert "Cannot clone" in said and "sandbox-plugin" in said
    assert _names(root) == ["dev", "ops"]


def test_a_profile_beside_a_marked_one_is_still_cloned_and_renamed(root):
    profiles.create_profile("copy", clone_from="dev", clone_config=True, no_alias=True)
    profiles.rename_profile("copy", "moved")
    assert _names(root) == ["dev", "moved", "ops"]


def test_the_dashboard_answers_409_for_a_marked_profile(root, client):
    renamed = client.patch("/api/profiles/ops", json={"new_name": "free"})
    cloned = client.post("/api/profiles", json={"name": "copy", "clone_from": "ops"})
    for answer in (renamed, cloned):
        assert answer.status_code == 409, answer.text
        assert "sandbox-plugin" in answer.json()["detail"]
    assert _names(root) == ["dev", "ops"]


def test_a_marked_default_profile_still_takes_a_display_name(root, client):
    """Naming the default profile moves nothing, so its marker still covers it."""
    pre.mark_profile_run_elsewhere("default", "sandbox-plugin")
    answer = client.patch("/api/profiles/default", json={"new_name": "Main"})
    assert answer.status_code == 200, answer.text
    assert pre.home_runs_elsewhere(root)


def test_the_gateway_reports_a_refused_clone_as_a_refusal(root):
    """4062 with a type every client knows: a terminal then says nothing was made, not "may have"."""
    from hermes_cli.profile_provision import refusal_from
    from tui_gateway import server

    error = server._methods["profiles.create"](
        1, {"name": "copy", "clone_from": "ops", "no_alias": True})["error"]
    assert error["code"] == 4062 and error["data"]["type"] == "ValueError"
    assert "sandbox-plugin" in str(refusal_from(error["data"]))
    assert _names(root) == ["dev", "ops"]

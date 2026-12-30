"""``PATCH /api/profiles/{name}`` with ``display_name`` (#113941): a presentation-only label for
ANY profile. The id, directory and wrappers never move, and a Bot Mode title (which every roster
surface shows over ``display_name``) follows the edit through the ui_meta revision counter."""

from __future__ import annotations

from pathlib import Path

import hermes_yaml as yaml
import pytest

from hermes_cli.profiles import create_profile, get_profile_dir, read_profile_meta


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """A real dashboard app against an isolated HOME / HERMES_HOME."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr("hermes_cli.profiles.check_alias_collision", lambda name: "skip")
    import hermes_state
    from starlette.testclient import TestClient
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app
    monkeypatch.setattr(hermes_state, "DEFAULT_DB_PATH", home / "state.db")
    create_profile("giles", no_alias=True)
    return TestClient(app, headers={_SESSION_HEADER_NAME: _SESSION_TOKEN})


def _yaml(profile: str) -> dict:
    return yaml.safe_load((get_profile_dir(profile) / "profile.yaml").read_text(encoding="utf-8")) or {}


def _write_yaml(profile: str, data: dict) -> None:
    (get_profile_dir(profile) / "profile.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")


def test_named_profile_gets_a_display_name_without_moving(client):
    giles = get_profile_dir("giles")

    resp = client.patch("/api/profiles/giles", json={"display_name": "  Rupert Giles "})

    assert resp.status_code == 200, resp.text
    assert resp.json()["name"] == "giles"
    assert resp.json()["display_name"] == "Rupert Giles"
    assert giles.is_dir() and get_profile_dir("giles") == giles
    assert read_profile_meta(giles)["display_name"] == "Rupert Giles"
    # No Bot Mode title to keep in step: none is invented.
    assert "ui_meta" not in _yaml("giles")


def test_bot_title_follows_the_display_name_and_bumps_its_revision(client):
    _write_yaml("giles", {"display_name": "Rupert Giles", "_ui_meta_revisions": {"hermes-bots": 4},
                          "ui_meta": {"hermes-bots": {"title": "Rupert Giles", "color": "#6B7F3A"}}})

    resp = client.patch("/api/profiles/giles", json={"display_name": "Giles"})

    assert resp.status_code == 200, resp.text
    data = _yaml("giles")
    assert data["display_name"] == "Giles"
    assert data["ui_meta"]["hermes-bots"] == {"title": "Giles", "color": "#6B7F3A"}
    # A Bots editor still holding revision 4 now loses its CAS and re-reads.
    assert data["_ui_meta_revisions"]["hermes-bots"] == 5
    row = next(p for p in client.get("/api/profiles").json()["profiles"] if p["name"] == "giles")
    assert (row["display_name"], row["bot_title"]) == ("Giles", "Giles")


def test_empty_display_name_clears_it_and_leaves_the_title(client):
    _write_yaml("giles", {"display_name": "Giles", "_ui_meta_revisions": {"hermes-bots": 2},
                          "ui_meta": {"hermes-bots": {"title": "Giles"}}})

    resp = client.patch("/api/profiles/giles", json={"display_name": ""})

    assert resp.status_code == 200, resp.text
    data = _yaml("giles")
    assert "display_name" not in data
    assert data["ui_meta"]["hermes-bots"]["title"] == "Giles"
    assert data["_ui_meta_revisions"]["hermes-bots"] == 2


@pytest.mark.parametrize("field", ["display_name", "new_name"])
def test_default_profile_display_name_also_moves_its_bot_title(client, field):
    home = get_profile_dir("default")
    (home / "profile.yaml").write_text(
        yaml.safe_dump({"ui_meta": {"hermes-bots": {"title": "Hermes Prime"}}}), encoding="utf-8")

    resp = client.patch("/api/profiles/default", json={field: "Main"})

    assert resp.status_code == 200, resp.text
    assert (resp.json()["name"], resp.json()["display_name"]) == ("default", "Main")
    data = yaml.safe_load((home / "profile.yaml").read_text(encoding="utf-8"))
    assert (data["display_name"], data["ui_meta"]["hermes-bots"]["title"]) == ("Main", "Main")


@pytest.mark.parametrize(("body", "status"), [
    ({"display_name": "x" * 65}, 400),
    ({}, 400),
    ({"new_name": "  "}, 400),
])
def test_rejected_bodies_change_nothing(client, body, status):
    resp = client.patch("/api/profiles/giles", json=body)

    assert resp.status_code == status, resp.text
    assert get_profile_dir("giles").is_dir()
    assert read_profile_meta(get_profile_dir("giles"))["display_name"] == ""


def test_display_name_for_a_missing_profile_is_404(client):
    assert client.patch("/api/profiles/ghost", json={"display_name": "Boo"}).status_code == 404

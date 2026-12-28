"""`hermes profile delete` refuses to silently destroy hosted group chats.

A profile whose ``state.db`` is the authority for live hosted rooms holds the room
records, their event logs and the Desktop's group mirror inside its directory — one
delete removed them for every member on every machine, with no warning and no export
(#incident 2026-12-28). The gate: list the rooms, refuse the delete (even under
``--yes``) until ``--force-with-rooms`` is passed, and export the room logs beside the
tombstone before any forced rmtree so the history survives the profile.
"""

import json
from pathlib import Path

import pytest

from hermes_cli import profiles
from hermes_cli.profiles import create_profile, delete_profile
from hermes_cli.profiles_remove import ProfileOwnsRoomsError, live_rooms_in_profile


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    (tmp_path / ".hermes").mkdir()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    for stub in ("_cleanup_gateway_service", "_maybe_unregister_gateway_service", "_stop_profile_backends"):
        monkeypatch.setattr(profiles, stub, lambda *a, **k: None)
    return tmp_path


def _seed_room(profile_dir: Path, *, live: bool = True) -> None:
    """One hosted room (live or disbanded) with one logged event, through the real
    storage layer — the same seeding shape as tests/persistence_sqlite/hosted."""
    from persistence import ProfileScope
    from persistence.sqlite import SQLiteBackend

    scope = ProfileScope(profile_dir=profile_dir, name=profile_dir.name)
    backend = SQLiteBackend({scope.hermes_home_key: profile_dir / "state.db"})
    store = backend.open(scope)
    store.ready()
    rooms = store.hosted_rooms
    rooms.create_room(placement="profile", room_id="room-1", name="Design",
                      members=[{"member_id": "m1", "profile": "p1"}],
                      authority_gateway_id="gw", now=100.0)
    rooms.append_event(placement="profile", room_id="room-1", event_id="ev-1",
                       kind="message.user", actor={"kind": "user", "id": "desktop"},
                       payload={"text": "hello"}, authority_gateway_id="gw",
                       authority_epoch=1, now=150.0)
    if not live:
        rooms.disband_room(placement="profile", room_id="room-1",
                           expected_gateway_id="gw", expected_epoch=1, now=300.0)
    backend.close()


def test_delete_is_refused_while_the_profile_hosts_live_rooms(home):
    profile_dir = create_profile("host", no_alias=True)
    _seed_room(profile_dir, live=True)

    with pytest.raises(ProfileOwnsRoomsError) as exc:
        delete_profile("host", yes=True)

    assert "Design" in str(exc.value)
    assert exc.value.rooms[0]["room_id"] == "room-1"
    # Refused before any teardown: the profile is exactly as it was.
    assert profile_dir.exists()
    assert live_rooms_in_profile(profile_dir)


def test_forced_delete_exports_the_room_logs_beside_the_tombstone(home):
    profile_dir = create_profile("host", no_alias=True)
    _seed_room(profile_dir, live=True)

    delete_profile("host", yes=True, force_with_rooms=True)

    assert not profile_dir.exists()
    exports = list((profile_dir.parent / ".deleted").glob("host-rooms-*.json"))
    assert len(exports) == 1, "the room logs must land beside the tombstone before the rmtree"
    payload = json.loads(exports[0].read_text())
    assert payload["profile"] == "host"
    assert [room["room_id"] for room in payload["rooms"]] == ["room-1"]
    assert "ev-1" in [event["event_id"] for event in payload["events"]]


def test_disbanded_rooms_do_not_gate_the_delete(home):
    profile_dir = create_profile("host", no_alias=True)
    _seed_room(profile_dir, live=False)  # disbanded_at set: the room is already gone

    delete_profile("host", yes=True)

    assert not profile_dir.exists()
    assert not list((profile_dir.parent / ".deleted").glob("host-rooms-*.json")), (
        "nothing was at risk, so nothing is exported")


def test_room_scan_is_best_effort(home):
    profile_dir = create_profile("host", no_alias=True)
    # No state.db at all: an older or never-started profile is not gated.
    assert live_rooms_in_profile(profile_dir) == []

    (profile_dir / "state.db").write_text("not a database", encoding="utf-8")
    assert live_rooms_in_profile(profile_dir) == [], "an unreadable store must not block deletes"


def test_cli_flag_reaches_delete_profile(home, monkeypatch):
    from hermes_cli import profile_cmd

    seen = {}

    def fake_delete(name, yes=False, force_with_rooms=False):
        seen.update(name=name, force_with_rooms=force_with_rooms)
        return Path("/nowhere")

    monkeypatch.setattr("hermes_cli.profiles.delete_profile", fake_delete)
    args = type("Args", (), {"profile_name": "host", "yes": True, "force_with_rooms": True})()
    profile_cmd._profile_delete(args)

    assert seen == {"name": "host", "force_with_rooms": True}


# ── DELETE /api/profiles/{name} — the 409 and the override ───────────────────


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """The dashboard client harness from test_web_profiles_off_loop: one TestClient
    context (one portal) authorized against the live session token."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from hermes_cli import profiles as profiles_mod

    d = profiles_mod.get_profile_dir("host")
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.yaml").write_text("{}\n")

    from hermes_cli import web_server

    with TestClient(web_server.app, raise_server_exceptions=False) as c:
        c.headers["Authorization"] = f"Bearer {web_server._SESSION_TOKEN}"
        yield c


def test_rest_delete_of_a_room_host_refuses_with_409(client, monkeypatch):
    from hermes_cli import profiles as profiles_mod

    def fake_delete(name, yes=False, force_with_rooms=False):
        raise ProfileOwnsRoomsError(
            name, Path("/nowhere"), [{"room_id": "room-1", "name": "Design"}])

    monkeypatch.setattr(profiles_mod, "delete_profile", fake_delete)

    resp = client.delete("/api/profiles/host")

    assert resp.status_code == 409, resp.text
    assert "Design" in resp.json()["detail"]


def test_rest_delete_passes_the_override_to_delete_profile(client, monkeypatch):
    from hermes_cli import profiles as profiles_mod

    seen = {}

    def fake_delete(name, yes=False, force_with_rooms=False):
        seen["force_with_rooms"] = force_with_rooms
        return Path("/gone/host")

    monkeypatch.setattr(profiles_mod, "delete_profile", fake_delete)

    resp = client.delete("/api/profiles/host", params={"force_with_rooms": "true"})

    assert resp.status_code == 200, resp.text
    assert resp.json()["ok"] is True
    assert seen["force_with_rooms"] is True

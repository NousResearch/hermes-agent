"""``POST /api/profiles/sessions/locate``: which agents hold these chats, in one request.

The Webapp drops a pin, an unsent text or a restored tab on ``missing``, so a store that was not
read (absent, corrupt, locked, behind this version, run elsewhere, half deleted) must never lead to it.
"""

import json
import sqlite3
from contextlib import closing

import pytest

from hermes_cli import isolated_scope
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session

PATH = "/api/profiles/sessions/locate"
_ADDED_COLUMN = ("async_delegations", "owner_execution_id")


@pytest.fixture(autouse=True)
def _reset_scope():
    yield
    isolated_scope._LAUNCH_PROFILE = None


def _seed(home, *session_ids):
    with open_persistence(profile_scope(home=home)) as db:
        for session_id in session_ids:
            seed_session(db, session_id, "cli")
            seed_messages(db, session_id, {"role": "user", "content": "hi"})


@pytest.fixture
def homes(_isolate_hermes_home):
    from hermes_constants import get_hermes_home

    root = get_hermes_home()
    homes = {"default": root, **{name: root / "profiles" / name for name in ("alpha", "worker")}}
    for home in homes.values():
        home.mkdir(parents=True, exist_ok=True)
        (home / "config.yaml").write_text("{}\n", encoding="utf-8")
    _seed(homes["default"], "mine", "copied")
    _seed(homes["alpha"], "alphas")
    _seed(homes["worker"], "workers", "copied")
    return homes


@pytest.fixture
def client(homes):
    from starlette.testclient import TestClient

    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    c = TestClient(app)
    c.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return c


def _locate(client, *ids):
    response = client.post(PATH, json={"ids": list(ids)})
    assert response.status_code == 200, response.text
    return response.json()


def test_names_every_holder_and_what_no_agent_has(client, homes):
    with closing(sqlite3.connect(homes["worker"] / "state.db")) as conn:
        conn.execute("UPDATE sessions SET archived = 1 WHERE id = 'workers'")
        conn.commit()

    body = _locate(client, "mine", "copied", "workers", "gone", "gone", "mine")

    assert body == {"found": {"mine": ["default"], "copied": ["default", "worker"], "workers": ["worker"]},
                    "missing": ["gone"], "agents": ["default", "alpha", "worker"], "errors": []}


def test_answers_as_the_by_id_read_does(client):
    for sid in ("mine", "copied", "workers", "work", "gone", "%", "a/b"):
        by_id = [name for name in ("default", "alpha", "worker") if client.get(
            f"/api/sessions/{sid.replace('%', '%25').replace('/', '%2F')}", params={"profile": name}).status_code == 200]
        assert _locate(client, sid)["found"].get(sid, []) == by_id, sid


@pytest.mark.parametrize("ids", [["x"] * 201, ["x" * 201], [""], [1], "x", None])
def test_refuses_what_it_would_have_to_cut_short(client, ids):
    assert client.post(PATH, json={"ids": ids}).status_code == 422


def test_needs_the_session_token(client):
    del client.headers["X-Hermes-Session-Token"]
    assert client.post(PATH, json={"ids": ["mine"]}).status_code == 401


def _absent(path, _monkeypatch):
    path.unlink()


def _empty(path, _monkeypatch):
    path.write_bytes(b"")


def _corrupt(path, _monkeypatch):
    with open(path, "r+b") as fh:
        fh.seek(100)
        fh.write(b"\xde\xad\xbe\xef" * 900)


def _behind(path, _monkeypatch):
    table, column = _ADDED_COLUMN
    with closing(sqlite3.connect(path)) as conn:
        conn.execute(f"ALTER TABLE {table} DROP COLUMN {column}")
        conn.commit()


@pytest.mark.parametrize("harm", [_absent, _empty, _corrupt, _behind])
def test_an_unread_store_is_an_error_and_is_left_as_it_was(client, homes, monkeypatch, harm):
    path = homes["alpha"] / "state.db"
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.execute("PRAGMA journal_mode=DELETE")
    harm(path, monkeypatch)
    before = path.read_bytes() if path.exists() else None

    body = _locate(client, "alphas", "workers", "gone")

    assert body["found"] == {"workers": ["worker"]}
    assert body["missing"] == []
    assert body["agents"] == ["default", "worker"]
    assert [err["profile"] for err in body["errors"]] == ["alpha"]
    assert str(homes["alpha"]) not in json.dumps(body)
    assert (path.read_bytes() if path.exists() else None) == before


def test_a_by_id_read_makes_a_store_that_lags_readable_again(client, homes, monkeypatch):
    """The Webapp asks such an agent once by id, then locates again."""
    _behind(homes["alpha"] / "state.db", monkeypatch)
    assert _locate(client, "gone")["missing"] == []

    response = client.get("/api/sessions/gone", params={"profile": "alpha"})
    assert (response.status_code, response.json()) == (404, {"detail": "Session not found"})
    body = _locate(client, "gone", "alphas")
    assert body["missing"] == ["gone"] and body["found"] == {"alphas": ["alpha"]} and body["errors"] == []


def test_a_locked_store_is_an_error(client, homes):
    path = homes["alpha"] / "state.db"
    with closing(sqlite3.connect(path, isolation_level=None)) as holder:
        holder.execute("PRAGMA journal_mode=DELETE")
        holder.execute("BEGIN EXCLUSIVE")
        body = _locate(client, "alphas", "gone")
    assert body["missing"] == [] and body["found"] == {}
    assert [err["profile"] for err in body["errors"]] == ["alpha"]


def test_a_half_deleted_agent_keeps_its_chats_from_reading_as_missing(client, homes):
    from hermes_constants import mark_named_profile_deleted

    mark_named_profile_deleted(homes["alpha"], incomplete=True)
    body = _locate(client, "alphas", "gone")
    assert body["missing"] == [] and "alpha" not in body["agents"]
    assert [err["profile"] for err in body["errors"]] == ["alpha"]


def test_an_agent_run_elsewhere_is_an_error(client, monkeypatch):
    from hermes_cli import profiles

    monkeypatch.setattr(profiles, "without_profiles_run_elsewhere",
                        lambda served: [entry for entry in served if entry[0] != "alpha"])
    body = _locate(client, "alphas", "gone")
    assert body["missing"] == [] and [err["profile"] for err in body["errors"]] == ["alpha"]


def test_a_failed_agent_listing_proves_nothing_missing(client, monkeypatch):
    from hermes_cli import profiles

    def broken(*_args, **_kwargs):
        raise OSError("unreadable")

    monkeypatch.setattr(profiles, "profiles_to_serve", broken)
    assert _locate(client, "workers")["missing"] == []


def test_rows_are_what_the_by_id_read_answers_for_each_holder(client):
    body = client.post(PATH, json={"ids": ["copied", "gone"], "rows": True}).json()
    assert "rows" not in _locate(client, "copied")
    assert body["rows"] == {"copied": {name: client.get("/api/sessions/copied", params={"profile": name}).json()
                                       for name in ("default", "worker")}}


def test_the_profile_list_says_the_gateway_can_locate(client):
    assert client.get("/api/profiles").json()["locate_sessions"] is True


def test_an_isolated_backend_answers_for_its_own_agent_only(client, homes, monkeypatch):
    from hermes_constants import mark_named_profile_deleted

    mark_named_profile_deleted(homes["alpha"], incomplete=True)
    monkeypatch.setenv("HERMES_HOME", str(homes["worker"]))
    assert isolated_scope.record_launch_scope(isolated=True, desktop_owned=False) == "worker"

    body = _locate(client, "mine", "copied")
    assert body == {"found": {"copied": ["worker"]}, "missing": ["mine"], "agents": ["worker"], "errors": []}

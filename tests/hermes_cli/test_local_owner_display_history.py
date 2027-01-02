"""Regression for #119819: REST history must follow a bound local owner's reset target.

The runtime owns a stable logical id while a canonical reset moves its transcript
into a new physical row. These exercise the real HTTP readers against committed
SQLite state; one step patches the resume resolver to change between validation
and read.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest_asyncio
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_read import session_row, transcript_rows
from tests.fixtures.storage_seed import seed_messages, seed_session


async def _mutate(fixture, operation, payload):
    from gateway.session_mutations import mutate_session

    row = session_row(fixture.db, fixture.ref.session_id)
    return await mutate_session(fixture.authority, fixture.owner, fixture.ref, {
        "session_id": fixture.ref.session_id,
        "request_id": operation,
        "expected_revision": row["runtime_revision"],
        "expected_generation": row["runtime_generation"],
        "operation": operation,
        "payload": payload,
    })


@pytest_asyncio.fixture
async def reset_history(tmp_path, monkeypatch):
    # A linked worktree's Git metadata can live under the operator's protected
    # Hermes home. This fixture never runs an updater; keep its marker probe in
    # tmp_path too, without bypassing the real-home I/O guard.
    monkeypatch.setattr("hermes_cli._early_recovery.interrupted_pull_marker", lambda root: tmp_path / "update-pull")
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionActor as Principal
    from gateway.session_local import create_local_session
    from hermes_cli.web_routers.sessions import manage_router

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(run, "_load_gateway_config", lambda: {"platform_toolsets": {"cli": []}})
    store = SessionStore(home / "sessions", GatewayConfig())
    db = store.persistence
    runner = SimpleNamespace(
        session_store=store, _session_db=db, adapters={}, _draining=False,
        _evict_cached_agent=lambda route: None,
    )
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    try:
        authority = await initialize_session_authority(runner, profile_id="default", instance_id="history-test")
        # No turn executor, LLM, service, or listener is needed for these reads.
        authority._schedule = lambda ref: None
        owner = Principal("history-owner", "default", frozenset({
            "session:create", "session:read", "session:submit", "session:control",
        }), "native")
        ref = create_local_session(authority, owner, {
            "request_id": "history", "source": "gui", "cwd": str(tmp_path),
            "model": "fixture", "toolsets": [],
        })
        fixture = SimpleNamespace(db=db, authority=authority, owner=owner, ref=ref)
        seed_messages(db, ref.session_id, *[
            {"role": "user", "content": "ENDED_PARENT_ASK"},
            {"role": "assistant", "content": "ENDED_PARENT_ANSWER"},
        ])
        fixture.parent_rows = transcript_rows(db, ref.session_id)
        reset = await _mutate(fixture, "reset", {})
        fixture.child = reset["target_session_id"]
        seed_messages(db, fixture.child, *[
            {"role": "user" if index % 2 == 0 else "assistant", "content": f"CURRENT_CHILD_{index}"}
            for index in range(8)
        ])
        fixture.child_rows = transcript_rows(db, fixture.child)
        fixture.logical = ref.session_id
        parent = session_row(db, fixture.logical)
        assert parent is not None and parent["end_reason"] == "session_reset"
        assert db.lineage.resolve_resume_target(fixture.logical) == fixture.logical
        assert db.bindings.validate_lineage(db.bindings.receipt(fixture.logical)) == fixture.child
        # Prove the canonical runtime already serves the child under the logical id.
        snapshot = await authority.attach(owner, ref)
        assert [row["row_id"] for row in snapshot.history] == _ids(fixture.child_rows)
        assert _ids(fixture.parent_rows) == [1, 2]
        assert _ids(fixture.child_rows) == list(range(3, 11))
        app = FastAPI()
        app.include_router(manage_router)
        # Observe HTTP errors rather than letting a store exception escape TestClient.
        with TestClient(app, raise_server_exceptions=False) as client:
            fixture.client = client
            yield fixture
    finally:
        store.close_all_db_handles()


def _ids(rows):
    return [row["id"] for row in rows]


def test_bound_readers_and_cursor(reset_history, monkeypatch):
    t = reset_history
    base = f"/api/sessions/{t.logical}"
    first = t.client.get(base + "/messages", params={"limit": 3, "order": "latest"}).json()
    assert _ids(first["messages"]) == _ids(t.child_rows[-3:])
    second = t.client.get(base + "/messages", params={"limit": 3, "before_cursor": first["pagination"]["next_cursor"]}).json()
    assert _ids(second["messages"]) == _ids(t.child_rows[-6:-3])
    timeline = t.client.get(base + "/timeline").json()
    assert [x["row_id"] for x in timeline["entries"]] == [x["id"] for x in t.child_rows if x["role"] == "user"]
    around = t.client.get(base + "/messages/around", params={"row_id": t.child_rows[0]["id"]})
    assert first["session_id"] == second["session_id"] == timeline["session_id"] == t.logical
    assert around.status_code == 200
    assert around.json()["session_id"] == t.logical
    assert _ids(around.json()["messages"]) == _ids(t.child_rows)
    single = t.client.get(base + f"/messages/{t.child_rows[0]['id']}")
    assert single.status_code == 200 and single.json()["message"]["content"] == "CURRENT_CHILD_0"
    assert single.json()["session_id"] == t.logical

    from gateway.session_local import create_local_session
    from hermes_cli.web_routers import sessions
    from persistence.authority.bindings import local_session_id
    from persistence.conversation.sessions import NewSession
    from tests.contracts.authority.test_bindings_contract import make_binding

    logical = str(local_session_id("default", "user-1", "untracked"))
    binding = make_binding(logical, route="untracked-route", request_id="untracked")
    t.db.bindings.reserve(epoch=t.authority.epoch, binding=binding, owner=None)
    receipt = t.db.bindings.receipt(logical)
    t.db.sessions.create(NewSession(session_id="untracked-child", source="cli", parent_session_id=logical,
        session_key=binding.route, chat_id=logical, user_id="user-1", profile_name="default"))
    t.db.sessions.end(logical, reason="compression")
    row_id, = seed_messages(t.db, "untracked-child", {"role": "user", "content": "UNTRACKED_CHILD"})
    for path in ("messages", "timeline", f"messages/around?row_id={row_id}", f"messages/{row_id}"):
        response = t.client.get(f"/api/sessions/{logical}/{path}")
        assert response.status_code == 200
        assert "UNTRACKED_CHILD" in response.text
    assert t.db.bindings.receipt(logical) == receipt
    raw_holder(t.db)._execute_write(lambda conn: conn.execute("UPDATE sessions SET profile_name = ? WHERE id = ?", ("other-profile", "untracked-child")))
    for path in ("messages", "timeline", f"messages/around?row_id={row_id}", f"messages/{row_id}"):
        assert t.client.get(f"/api/sessions/{logical}/{path}").status_code == 404

    ref = create_local_session(t.authority, t.owner, {
        "request_id": "same-id", "source": "gui", "cwd": str(Path.home()),
        "model": "fixture", "toolsets": [],
    })
    same = ref.session_id
    row_id, = seed_messages(t.db, same, {"role": "user", "content": "VALIDATED"})
    validated = False
    original_bound = sessions._bound_local_target
    lineage_type = type(t.db.lineage)
    original_resolve = lineage_type.resolve_resume_target

    def bound(store, sid, owner):
        nonlocal validated
        result = original_bound(store, sid, owner)
        if sid == same:
            validated = True
        return result

    def rotated(lineage, sid):
        if validated and sid == same:
            return t.child
        return original_resolve(lineage, sid)

    with monkeypatch.context() as patch:
        patch.setattr(sessions, "_bound_local_target", bound)
        patch.setattr(lineage_type, "resolve_resume_target", rotated)
        for path in ("messages", "timeline", f"messages/around?row_id={row_id}", f"messages/{row_id}"):
            validated = False
            response = t.client.get(f"/api/sessions/{same}/{path}")
            assert response.status_code == 200
            assert validated
            assert "VALIDATED" in response.text
            assert "CURRENT_CHILD" not in response.text


def test_unbound_reset_and_foreign_profile(reset_history):
    t = reset_history
    seed_session(t.db, "legacy-parent", source="gui")
    parent_id, = seed_messages(t.db, "legacy-parent", {"role": "user", "content": "LEGACY_PARENT"})
    t.db.sessions.end("legacy-parent", reason="session_reset")
    seed_session(t.db, "legacy-child", source="gui", parent_session_id="legacy-parent", model_config={"_reset_from": "legacy-parent"})
    seed_messages(t.db, "legacy-child", {"role": "user", "content": "LEGACY_CHILD"})
    page = t.client.get("/api/sessions/legacy-parent/messages").json()
    assert _ids(page["messages"]) == [parent_id]
    raw_holder(t.db)._execute_write(lambda conn: conn.execute("UPDATE sessions SET profile_name = ? WHERE id = ?", ("other-profile", t.child)))
    paths = ("messages", "timeline", f"messages/around?row_id={t.child_rows[0]['id']}", f"messages/{t.child_rows[0]['id']}")
    for path in paths:
        assert t.client.get(f"/api/sessions/{t.logical}/{path}").status_code == 404
    raw_holder(t.db)._execute_write(lambda conn: conn.execute("UPDATE sessions SET profile_name = CASE id WHEN ? THEN ? ELSE ? END WHERE id IN (?, ?)", (t.child, "default", "other-profile", t.child, t.logical)))
    for path in paths:
        assert t.client.get(f"/api/sessions/{t.logical}/{path}").status_code == 404

    from persistence.authority.bindings import local_session_id
    from persistence.conversation.sessions import NewSession
    from tests.contracts.authority.test_bindings_contract import make_binding

    logical = str(local_session_id("default", "user-1", "foreign-ancestor"))
    binding = make_binding(logical, route="foreign-ancestor", request_id="foreign-ancestor")
    epoch = t.db.runtime.begin_epoch(instance_id="foreign-ancestor")
    t.db.bindings.reserve(epoch=epoch, binding=binding, owner=None)
    parent = logical
    for child, profile in (("foreign-middle", "other-profile"), ("same-tip", "default")):
        t.db.sessions.create(NewSession(session_id=child, source="cli", parent_session_id=parent,
            session_key=binding.route, chat_id=logical, user_id="user-1", profile_name=profile))
        t.db.sessions.end(parent, reason="compression")
        t.db.bindings.adopt_untracked_compression(epoch=epoch, session_id=logical, expected=t.db.bindings.receipt(logical))
        if child == "foreign-middle":
            foreign_id, = seed_messages(t.db, child, {"role": "user", "content": "FOREIGN_ANCESTOR"})
        parent = child
    for path in ("messages?include_compacted=true", "timeline", f"messages/around?row_id={foreign_id}", f"messages/{foreign_id}"):
        assert t.client.get(f"/api/sessions/{logical}/{path}").status_code == 404

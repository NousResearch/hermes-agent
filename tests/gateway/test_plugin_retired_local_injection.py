"""Plugin wakes restore closed local conversations without reopening a viewer (#150831).

Real gateway processes, websocket clients, loaded plugins and SQLite admission ledgers; only the
model is a loopback fixture. A restart must not change the destination, history or profile boundary.
"""
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
import asyncio
import json
from pathlib import Path
import sqlite3
import threading

import pytest
import pytest_asyncio

from tests.gateway.fixtures.local_recovery_probe import Model, child_env, daemon
from tests.gateway.test_cli_plugin_command_in_gateway import _Wire
from tests.gateway.test_plugin_keyless_inject import _probe_plugin, admissions, keyless_gateway, landed_once, noted
from tests.gateway.test_plugin_origin_injection_authority import _context, _plugin_rows, _publish
from tests.gateway.test_pre_command_in_gateway import _ProfileWire
from tests.gateway.test_unified_gateway_native_live import planned_stop
from tests.waiting import async_wait_until, wait_until


def _stored(home, session_id):
    with sqlite3.connect(home / "state.db") as db:
        return db.execute("SELECT session_key, end_reason FROM sessions WHERE id=?", (session_id,)).fetchone()


@contextmanager
def _environment(tmp_path):
    root = Path(__file__).resolve().parents[2]
    home, user, work, log = (tmp_path / name for name in ("state", "user", "work", "inject.jsonl"))
    for directory in (home, user, work):
        directory.mkdir(mode=0o700)
    _probe_plugin(home, log)
    peer = ThreadingHTTPServer(("127.0.0.1", 0), Model)
    peer.requests = []
    peer.blocked, peer.release = threading.Event(), threading.Event()
    thread = threading.Thread(target=peer.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{peer.server_port}/v1"
    (home / "config.yaml").write_text(json.dumps({
        "gateway": {"multiplex_profiles": False},
        "model": {"provider": "custom", "default": "plugin-model", "base_url": url},
        "auxiliary": {"title_generation": {"enabled": False}},
        "plugins": {"enabled": ["probe-inj"], "entries": {"probe-inj": {"allow_gateway_injection": True}}},
    }))
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
               OPENAI_API_KEY="loopback-only", OPENAI_BASE_URL=url, PYTHONUNBUFFERED="1")
    try:
        yield root, home, work, log, env, peer
    finally:
        peer.release.set()
        peer.shutdown()
        peer.server_close()
        thread.join(timeout=5)


def _close_target(wire, home, work, peer, source, text="PROMISE_CONTEXT"):
    target = wire.call("session.create", request_id="target", source=source, toolsets=[], cwd=str(work))
    sid = target["session_id"]
    wire.call("prompt.submit", session_id=sid, input_id="warm", text=text)
    assert landed_once(home, peer, text) == sid
    key = _stored(home, sid)[0]
    closed = wire.call("session.detach", session_id=sid, subscription_id=target["subscription_id"],
                       end_reason="tui_shutdown")
    assert closed["detached"] is True
    assert _stored(home, sid)[1] == "tui_shutdown"
    return sid, key


def _follow_up(wire, home, work, log, peer, sid, key):
    controller = wire.call("session.create", request_id="controller", source="gui", toolsets=[],
                           cwd=str(work))["session_id"]
    # No target-session read/resume RPC may restore the target before injection.
    wire.call("slash.exec", session_id=controller, command=f"/inj-key {key} FOLLOW_UP")
    assert noted(log, "keyed", "FOLLOW_UP") is True
    assert landed_once(home, peer, "FOLLOW_UP") == sid
    request = next(r for r in peer.requests if any(m.get("content") == "FOLLOW_UP" for m in r["messages"]))
    assert "RECOVERY_ACK_PROMISE_CONTEXT" in json.dumps(request["messages"])
    resumed = wire.call("session.resume", session_id=sid)
    assert "RECOVERY_ACK_FOLLOW_UP" in json.dumps(resumed["messages"])

    # A restored conversation still uses the FIFO: a second wake cannot interrupt its current turn.
    wire.call("prompt.submit", session_id=sid, input_id="busy", text="BLOCK_STARTED")
    assert peer.blocked.wait(20)
    wire.call("slash.exec", session_id=controller, command=f"/inj-key {key} QUEUED_FOLLOW_UP")
    assert noted(log, "keyed", "QUEUED_FOLLOW_UP") is True
    wait_until(lambda: admissions(home, "QUEUED_FOLLOW_UP") == [(sid, "queued")], timeout=20,
               what="the follow-up queued behind the running turn")
    peer.release.set()
    assert landed_once(home, peer, "QUEUED_FOLLOW_UP") == sid
    resumed = wire.call("session.resume", session_id=sid)
    history = json.dumps(resumed["messages"])
    assert "RECOVERY_ACK_FOLLOW_UP" in history and "RECOVERY_ACK_QUEUED_FOLLOW_UP" in history


@pytest.mark.platforms("any")
@pytest.mark.parametrize("source", ["cli", "tui", "gui"])
@pytest.mark.parametrize("restart", [False, True])
def test_plugin_wakes_a_closed_conversation_without_a_viewer(tmp_path, source, restart):
    with _environment(tmp_path) as (root, home, work, log, env, peer):
        with daemon(root, home, env, barrier=False) as (proc, desc):
            wire = _Wire(home, desc)
            try:
                sid, key = _close_target(wire, home, work, peer, source)
                if not restart:
                    _follow_up(wire, home, work, log, peer, sid, key)
            finally:
                wire.close()
                assert planned_stop(home, proc, desc) == 0
        if restart:
            with daemon(root, home, env, barrier=False) as (proc, desc):
                wire = _Wire(home, desc)
                try:
                    _follow_up(wire, home, work, log, peer, sid, key)
                finally:
                    wire.close()
                    assert planned_stop(home, proc, desc) == 0


@pytest.mark.platforms("any")
def test_retired_injection_preserves_profile_isolation_across_a_b_a(tmp_path):
    with keyless_gateway(tmp_path, beta=True) as (desc, home, work, log, peer):
        beta_home, beta_log = (home / "profiles" / "beta").resolve(), tmp_path / "beta.jsonl"
        alpha, beta = _Wire(home, desc), _ProfileWire(home, desc, beta_home)
        try:
            a_sid, a_key = _close_target(alpha, home, work, peer, "gui", "ALPHA_CONTEXT")
            b_sid, b_key = _close_target(beta, beta_home, work, peer, "gui", "BETA_CONTEXT")
            a_control = alpha.call("session.create", request_id="control", source="gui", toolsets=[],
                                   cwd=str(work))["session_id"]
            b_control = beta.call("session.create", request_id="control", source="gui", toolsets=[],
                                  cwd=str(work))["session_id"]
            for wire, control, target, output, text in (
                (alpha, a_control, b_key, log, "ALPHA_TO_BETA"),
                (beta, b_control, a_key, beta_log, "BETA_TO_ALPHA"),
            ):
                wire.call("slash.exec", session_id=control, command=f"/inj-key {target} {text}")
                assert noted(output, "keyed", text) is False
                assert admissions(home, text) == [] and admissions(beta_home, text) == []
            for wire, control, own_home, own_log, sid, key, text, foreign in (
                (alpha, a_control, home, log, a_sid, a_key, "ALPHA_WAKE", "BETA_CONTEXT"),
                (beta, b_control, beta_home, beta_log, b_sid, b_key, "BETA_WAKE", "ALPHA_CONTEXT"),
                (alpha, a_control, home, log, a_sid, a_key, "ALPHA_AGAIN", "BETA_CONTEXT"),
            ):
                wire.call("slash.exec", session_id=control, command=f"/inj-key {key} {text}")
                assert noted(own_log, "keyed", text) is True
                assert landed_once(own_home, peer, text) == sid
                request = next(r for r in peer.requests if any(m.get("content") == text for m in r["messages"]))
                assert foreign not in json.dumps(request["messages"])
        finally:
            alpha.close()
            beta.close()


@pytest_asyncio.fixture
async def retired_target(tmp_path, monkeypatch):
    from tests.gateway.test_local_closed_retirement import _close, _create, _owner

    runner, authority, db = await _owner(tmp_path, monkeypatch)
    try:
        ref = _create(authority)
        key = authority.sessions[ref.session_id].route
        await _close(authority, ref)
        await async_wait_until(lambda: ref.session_id not in authority.sessions, timeout=10,
                               what="the closed conversation leaving memory")
        ctx, manager = _context(tmp_path)
        _publish(runner, manager)
        yield runner, authority, ref.session_id, key, ctx
    finally:
        db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("damage", ["missing", "malformed", "profile", "route", "suspended", "policy"])
async def test_invalid_stored_identity_is_refused_without_restoring(tmp_path, retired_target, damage):
    from tests.fixtures.storage_holder import policy_key, raw_holder

    runner, authority, sid, key, ctx = retired_target
    db = authority.persistence
    meta_key = policy_key(sid)
    receipt = json.loads(db.state_meta.get(meta_key))
    if damage == "profile":
        receipt["profile_id"] = str(tmp_path / "other-profile")
    elif damage == "route":
        receipt["route"] += ":wrong"
    elif damage == "policy":
        receipt["policy"]["cwd"] = "relative/path"
    if damage == "suspended":
        assert runner.session_store.suspend_session(key)
    elif damage == "missing":
        raw_holder(db)._write_sql("DELETE FROM state_meta WHERE key=?", (meta_key,))
    else:
        value = "{}" if damage == "malformed" else json.dumps(receipt)
        db.state_meta.set(meta_key, value)
    assert await asyncio.to_thread(ctx.inject_message, "REFUSED", session_key=key) is False
    assert await runner._dispatch_plugin_message_injection(
        session_key=key, content="REFUSED", plugin_id="desk", plugin_home=tmp_path) is False
    assert sid not in authority.sessions
    assert _plugin_rows(authority, sid, "REFUSED") == []


@pytest.mark.asyncio
@pytest.mark.parametrize("restart", [False, True])
async def test_plugin_wake_retires_again_without_a_viewer(retired_target, monkeypatch, restart):
    from gateway import session_retirement

    runner, authority, sid, key, ctx = retired_target
    if restart:
        from gateway.run_runtime import _retire_profile_authority
        from gateway.session_authority import initialize_session_authority

        assert await _retire_profile_authority(authority, hand_off=True)
        authority = await initialize_session_authority(
            runner, profile_id=authority.profile_id, instance_id="successor", persistence=authority.persistence)
        assert sid not in authority.sessions and sid not in authority.retired_routes
    replies = []

    async def turn(event):
        replies.append(event.text)
        return "ok"

    monkeypatch.setattr(runner, "_handle_message", turn)
    monkeypatch.setattr(session_retirement, "RESTORED_IDLE_S", 0.05)
    assert await asyncio.to_thread(ctx.inject_message, "FOLLOW_UP", session_key=key) is True
    # A resume or read RPC would arm the timer itself and mask a missed retirement.
    await async_wait_until(
        lambda: [row.status for row in _plugin_rows(authority, sid, "FOLLOW_UP")] == ["terminal"],
        timeout=10, what="one terminal plugin turn without a viewer")
    await async_wait_until(lambda: sid not in authority.sessions, timeout=5,
                           what="the restored conversation to retire after the turn")
    assert replies == ["FOLLOW_UP"]
    assert [row.status for row in _plugin_rows(authority, sid, "FOLLOW_UP")] == ["terminal"]


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["drain", "retire", "unserve", "suspend"])
async def test_plugin_wake_rechecks_owner_after_adoption(tmp_path, retired_target, monkeypatch, change):
    from gateway import session_local_adoption

    runner, authority, sid, key, _ctx = retired_target
    read, release = threading.Event(), threading.Event()
    due = session_local_adoption._due

    def hold_result(owner, session_id):
        result = due(owner, session_id)
        read.set()
        assert release.wait(10)
        return result

    monkeypatch.setattr(session_local_adoption, "_due", hold_result)
    dispatch = asyncio.create_task(runner._dispatch_plugin_message_injection(
        session_key=key, content="REFUSED", plugin_id="desk", plugin_home=tmp_path))
    try:
        await async_wait_until(read.is_set, timeout=5, what="the off-loop adoption read")
        if change == "drain":
            runner._draining = True
        elif change == "retire":
            authority.retiring = True
        elif change == "unserve":
            runner.session_authority = None
        else:
            assert runner.session_store.suspend_session(key)
    finally:
        release.set()
    assert await asyncio.wait_for(dispatch, 10) is False
    assert _plugin_rows(authority, sid, "REFUSED") == []
    assert sid not in authority.sessions

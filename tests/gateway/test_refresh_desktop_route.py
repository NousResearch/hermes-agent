"""The Desktop/Webapp route to /refresh: a hosted local session's ``slash.exec`` runs the gateway
handler for its own session, and its next turn rebuilds the stored system prompt.

Two seams are covered:

* ``gateway.run`` daemon (real process, real store, loopback model): ``session.create`` ->
  ``prompt.submit`` -> ``slash.exec refresh`` -> edit the profile's SOUL.md -> the next turn's
  request carries the new prompt text, with history and session id untouched. The profile-wide
  ``/refresh all`` is refused with the hint (its confirm is a messaging-chat mechanism), and the
  ``/refresh <prefix>`` form resolves through the real store.
* the serving profile's own store: the epoch row lands in the profile the session is hosted by and
  nowhere else (``gateway.multiplex_profiles`` is what makes that a question at all).

The marker contract (a prompt-source file edited between turns) is
tests/agent/test_session_prompt_refresh.py's; the daemon harness is
tests/gateway/test_session_read_commands.py's.
"""

import asyncio
import json
import sqlite3
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

import gateway.run as gateway_run
from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource
from tests.gateway.fixtures.local_recovery_probe import Model, child_env, daemon, rpc, websocket

SOUL_V1 = "You are the desktop refresh fixture. Soul revision one."
SOUL_V2 = "You are the desktop refresh fixture. Soul revision two."


def _epoch(home: Path, session_id: str) -> int | None:
    """The ``prompt_refresh.epoch:<sid>`` row this profile's store holds (None: no store there)."""
    db_path = home / "state.db"
    if not db_path.exists():
        return None
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as db:
        row = db.execute("SELECT value FROM state_meta WHERE key=?",
                         (f"prompt_refresh.epoch:{session_id}",)).fetchone()
    return int(row[0]) if row else 0


def _system(request: dict) -> str:
    first = request["messages"][0]
    assert first["role"] == "system", first["role"]
    content = first["content"]
    return "".join(part.get("text", "") for part in content) if isinstance(content, list) else str(content)


async def _settle(ws, sid: str, ack: str) -> None:
    """Wait until the turn that produced ``ack`` is finished, as a client polling the session sees it."""
    deadline = time.monotonic() + 60
    while True:
        snap = (await rpc(ws, "session.resume", session_id=sid))["result"]
        if not snap["running"] and not snap["pending"] and ack in json.dumps(snap["messages"]):
            return
        assert time.monotonic() < deadline, ("turn never settled", snap)
        await asyncio.sleep(.1)


@pytest.mark.platforms("linux")
def test_hosted_desktop_session_refreshes_its_own_stored_prompt(tmp_path):
    root = Path(__file__).resolve().parents[2]
    home, user, project = tmp_path / "state", tmp_path / "user", tmp_path / "project"
    home.mkdir(mode=0o700)
    user.mkdir()
    project.mkdir()
    peer = ThreadingHTTPServer(("127.0.0.1", 0), Model)
    peer.requests = []
    peer.blocked, peer.release = threading.Event(), threading.Event()
    thread = threading.Thread(target=peer.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{peer.server_port}/v1"
    config = json.dumps({"gateway": {"multiplex_profiles": False},
                         "model": {"provider": "custom", "default": "refresh-model", "base_url": url},
                         "auxiliary": {"title_generation": {"enabled": False}},
                         "platform_toolsets": {"cli": []}})
    (home / "config.yaml").write_text(config, encoding="utf-8")
    (home / "SOUL.md").write_text(SOUL_V1, encoding="utf-8")
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
               OPENAI_API_KEY="loopback-only", OPENAI_BASE_URL=url, PYTHONUNBUFFERED="1")
    out: dict = {}

    async def probe(desc):
        async with websocket(home, desc) as ws:
            created = await rpc(ws, "session.create", request_id="refresh", source="cli", toolsets=[],
                                cwd=str(project))
            sid = created["result"]["session_id"]
            await rpc(ws, "prompt.submit", session_id=sid, input_id="warm", text="WARM_REFRESH")
            await _settle(ws, sid, "RECOVERY_ACK_WARM_REFRESH")
            out["stored"] = _system(peer.requests[-1])
            # The profile-wide form asks in a chat: refused here, with the hint naming what runs.
            out["all"] = await rpc(ws, "slash.exec", session_id=sid, command="refresh all")
            out["prefix"] = await rpc(ws, "slash.exec", session_id=sid, command=f"refresh {sid[:8]}")
            out["epoch_after_prefix"] = await asyncio.to_thread(_epoch, home, sid)
            # The operator's update lands after the request was recorded; the next turn rebuilds.
            (home / "SOUL.md").write_text(SOUL_V2, encoding="utf-8")
            out["bare"] = await rpc(ws, "slash.exec", session_id=sid, command="refresh")
            out["epoch_after_bare"] = await asyncio.to_thread(_epoch, home, sid)
            await rpc(ws, "prompt.submit", session_id=sid, input_id="after", text="AFTER_REFRESH")
            await _settle(ws, sid, "RECOVERY_ACK_AFTER_REFRESH")
            out["rebuilt"] = _system(peer.requests[-1])
            resumed = (await rpc(ws, "session.resume", session_id=sid))["result"]
            out["history"] = json.dumps(resumed["messages"])
            out["sid"] = sid
    try:
        with daemon(root, home, env, barrier=False) as (proc, desc):
            asyncio.run(probe(desc))
    finally:
        peer.release.set()
        peer.shutdown()
        peer.server_close()
        thread.join(timeout=5)
    sid = out["sid"]
    # The stored prompt came from disk, and the first turn ran on it.
    assert "Soul revision one" in out["stored"], out["stored"]
    # /refresh all is refused on this surface; the hint says where it does run.
    assert out["all"]["error"]["message"] == "unsupported_command", out["all"]
    assert "hermes sessions refresh-prompts" in json.dumps(out["all"]), out["all"]
    # /refresh <prefix> resolves through the serving profile's real store and names the session.
    assert "Context refreshed" in out["prefix"]["result"]["output"], out["prefix"]
    assert "Context refreshed" in out["prefix"]["result"]["output"], out["prefix"]
    # Bare /refresh targets the session the command was typed in (the id the desktop route handed over).
    assert "Context refreshed" in out["bare"]["result"]["output"], out["bare"]
    # Two requests landed on the profile's state_meta, each one epoch above the last.
    assert out["epoch_after_prefix"] == 1 and out["epoch_after_bare"] == 2, out
    # The next turn rebuilt the prompt from the current SOUL.md and skill, and kept the history.
    assert "Soul revision two" in out["rebuilt"] and "Soul revision one" not in out["rebuilt"], out["rebuilt"]
    assert "WARM_REFRESH" in out["history"] and "AFTER_REFRESH" in out["history"], out["history"]


@pytest.mark.platforms("linux")
def test_refresh_while_a_turn_runs_is_refused_visibly_and_writes_nothing(tmp_path):
    """Busy means busy (2026-12-18 live dogfood): a session with a running turn answers EVERY /refresh
    form with the busy error — no epoch row lands while the turn holds the prompt, and the profile-wide
    form wears the busy text rather than its idle-path "confirm it in a chat" hint."""
    root = Path(__file__).resolve().parents[2]
    home, user, project = tmp_path / "state", tmp_path / "user", tmp_path / "project"
    home.mkdir(mode=0o700)
    user.mkdir()
    project.mkdir()
    peer = ThreadingHTTPServer(("127.0.0.1", 0), Model)
    peer.requests = []
    peer.blocked, peer.release = threading.Event(), threading.Event()
    thread = threading.Thread(target=peer.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{peer.server_port}/v1"
    config = json.dumps({"gateway": {"multiplex_profiles": False},
                         "model": {"provider": "custom", "default": "refresh-model", "base_url": url},
                         "auxiliary": {"title_generation": {"enabled": False}},
                         "platform_toolsets": {"cli": []}})
    (home / "config.yaml").write_text(config, encoding="utf-8")
    (home / "SOUL.md").write_text(SOUL_V1, encoding="utf-8")
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
               OPENAI_API_KEY="loopback-only", OPENAI_BASE_URL=url, PYTHONUNBUFFERED="1")
    out: dict = {}

    async def probe(desc):
        async with websocket(home, desc) as ws:
            created = await rpc(ws, "session.create", request_id="refresh-busy", source="cli", toolsets=[],
                                cwd=str(project))
            sid = created["result"]["session_id"]
            await rpc(ws, "prompt.submit", session_id=sid, input_id="block", text="BLOCK_STARTED")
            assert peer.blocked.wait(30), "the model never received the blocking turn"
            out["epoch_before"] = await asyncio.to_thread(_epoch, home, sid)
            out["bare"] = await rpc(ws, "slash.exec", session_id=sid, command="refresh")
            out["prefix"] = await rpc(ws, "slash.exec", session_id=sid, command=f"refresh {sid[:8]}")
            out["all"] = await rpc(ws, "slash.exec", session_id=sid, command="refresh all")
            out["epoch_while_busy"] = await asyncio.to_thread(_epoch, home, sid)
            peer.release.set()
            await _settle(ws, sid, "RECOVERY_ACK_BLOCK_STARTED")
            # The refusal was the busy state, not the command: idle, the same bare form runs.
            out["idle"] = await rpc(ws, "slash.exec", session_id=sid, command="refresh")
            out["epoch_after_idle"] = await asyncio.to_thread(_epoch, home, sid)
            out["sid"] = sid
    try:
        with daemon(root, home, env, barrier=False) as (proc, desc):
            asyncio.run(probe(desc))
    finally:
        peer.release.set()
        peer.shutdown()
        peer.server_close()
        thread.join(timeout=5)
    sid = out["sid"]
    busy = "Agent is running — `/refresh` can't run mid-turn"
    for form in ("bare", "prefix", "all"):
        reply = out[form]
        assert "error" not in reply, (form, reply)
        assert busy in reply["result"]["output"], (form, reply)
        # (c) the idle-path /refresh-all hint was NOT served mid-turn.
        assert "hermes sessions refresh-prompts" not in json.dumps(reply), (form, reply)
        assert "Confirm" not in json.dumps(reply), (form, reply)
    # (a) no epoch row was written while the turn ran: the store is byte-for-byte where it was.
    assert not out["epoch_before"], out["epoch_before"]
    assert not out["epoch_while_busy"], out["epoch_while_busy"]
    # Once the session is idle the same command queues its one epoch, naming this session.
    assert "Context refreshed" in out["idle"]["result"]["output"], out["idle"]
    assert "Context refreshed" in out["idle"]["result"]["output"], out["idle"]
    assert out["epoch_after_idle"] == 1, out["epoch_after_idle"]


@pytest.mark.asyncio
async def test_the_refresh_epoch_lands_in_the_serving_profiles_store_only(tmp_path):
    """Under ``gateway.multiplex_profiles`` one process serves several profile homes: the handler opens
    the store of the profile scope it runs in, so the epoch belongs to the session's own profile."""
    alpha, beta = tmp_path / "alpha", tmp_path / "beta"
    for home in (alpha, beta):
        home.mkdir(mode=0o700)
    runner = object.__new__(gateway_run.GatewayRunner)
    runner.session_store = None
    runner.config = None
    runner._session_db_handles = {}
    runner._session_db_handles_lock = threading.Lock()
    event = MessageEvent(text="/refresh", source=SessionSource(
        platform=Platform.TELEGRAM, user_id="user-fixture", chat_id="555000111", user_name="fixture", chat_type="dm"))
    with gateway_run._profile_runtime_scope(beta):
        reply = await runner._handle_refresh_command(event, session_id="sess-beta-1")
    assert "Context refreshed" in reply, reply
    assert _epoch(beta, "sess-beta-1") == 1, _epoch(beta, "sess-beta-1")
    assert not _epoch(alpha, "sess-beta-1"), _epoch(alpha, "sess-beta-1")

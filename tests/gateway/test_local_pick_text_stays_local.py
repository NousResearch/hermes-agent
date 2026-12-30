"""The gateway side of ``tests/tui_gateway/test_local_chat_text_stays_local.py``: what an outside endpoint receives
when the local model a chat was put on is not running."""
import asyncio
import json
import sqlite3
from pathlib import Path

import pytest

from tests.fixtures.child_env import hermes_child_env
from tests.fixtures.local_and_custom_servers import HOLD, SPARK, StandIns
from tests.gateway.fixtures.local_recovery_probe import daemon, websocket
from tests.waiting import async_wait_until


async def _call(ws, method, **params):
    await ws.send(json.dumps({"jsonrpc": "2.0", "id": method, "method": method, "params": params}))
    async with asyncio.timeout(30):
        while (message := json.loads(await ws.recv())).get("id") != method:
            pass
    assert "result" in message, message
    return message["result"]


@pytest.mark.platforms("linux")
def test_local_picked_during_a_reply_takes_the_chat_to_local_even_when_it_is_off(tmp_path):
    root, home, user = Path(__file__).resolve().parents[2], tmp_path / "state", tmp_path / "user"
    home.mkdir(mode=0o700)
    user.mkdir()
    servers = StandIns(home)
    servers.config("custom:custom")
    env = hermes_child_env(("PATH", "LANG", "TZ"))
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root), PYTHONUNBUFFERED="1")

    def settled(name):
        with sqlite3.connect(home / "state.db") as db:
            row = db.execute("SELECT status FROM session_admissions WHERE request_id=?", (name,)).fetchone()
        return row and row[0] == "terminal"

    async def turn(ws, sid, name):
        await _call(ws, "prompt.submit", session_id=sid, input_id=name, text=name)
        await async_wait_until(lambda: settled(name), timeout=60, what=name)

    async def drive(desc):
        async with websocket(home, desc) as ws:
            sid = (await _call(ws, "session.create", source="tui", request_id="chat", toolsets=[]))["session_id"]
            await _call(ws, "prompt.submit", session_id=sid, input_id="held", text=HOLD)
            assert await asyncio.to_thread(servers.custom.held.wait, 30)
            snap = await _call(ws, "session.resume", session_id=sid)
            picked = await _call(ws, "session.mutate", session_id=sid, request_id="pick", operation="model",
                                 payload={"model": SPARK, "provider": "llamacpp"}, expected_revision=snap["revision"],
                                 expected_generation=snap["execution_generation"])
            assert picked["status"] == "deferred", picked
            # One follow-up already queued behind the reply, one sent after it.
            await _call(ws, "prompt.submit", session_id=sid, input_id="PRIVATE queued", text="PRIVATE queued")
            servers.custom.release.set()
            await async_wait_until(lambda: settled("PRIVATE queued"), timeout=60, what="the queued follow-up")
            await turn(ws, sid, "PRIVATE later")
            assert "PRIVATE" not in servers.custom_text()
            servers.start_local()
            await turn(ws, sid, "PRIVATE with the server on")
        assert "PRIVATE with the server on" in servers.local_text()
        assert "PRIVATE" not in servers.custom_text()

    try:
        with daemon(root, home, env, barrier=False) as (_, desc):
            asyncio.run(drive(desc))
    finally:
        servers.close()


def test_a_messaging_chat_on_local_is_not_answered_by_the_default_route(tmp_path, monkeypatch):
    """After a gateway restart the saved ``/model`` override has no key; with the local server off it resolves to
    nothing, and the message must stop there. An entry the user named ``llamacpp`` still serves it."""
    from gateway.config import GatewayConfig, Platform
    from gateway.session import SessionSource, SessionStore
    from hermes_cli.runtime_provider_custom import LocalRuntimeUnavailableError
    from tests.gateway.test_session_model_override_persistence import _make_runner
    servers = StandIns(tmp_path)
    servers.config("custom:custom")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    store = SessionStore(sessions_dir=tmp_path / "sessions", config=GatewayConfig())
    try:
        source = SessionSource(platform=Platform.TELEGRAM, user_id="u1", chat_id="c1", user_name="t", chat_type="dm")
        key = store.get_or_create_session(source).session_key
        store.set_model_override(key, {"model": SPARK, "provider": "llamacpp", "base_url": "http://127.0.0.1:9/v1"})
        config = json.loads((tmp_path / "config.yaml").read_text())
        with pytest.raises(LocalRuntimeUnavailableError):
            _make_runner(store)._resolve_session_agent_runtime(session_key=key, user_config=config)

        config["providers"]["llamacpp"] = {"base_url": "http://10.0.0.5:9000/v1", "api_key": "mine"}
        (tmp_path / "config.yaml").write_text(json.dumps(config))
        _, runtime = _make_runner(store)._resolve_session_agent_runtime(session_key=key, user_config=config)
        assert (runtime["base_url"], runtime["api_key"]) == ("http://10.0.0.5:9000/v1", "mine")
    finally:
        store.close_all_db_handles()
        servers.close()

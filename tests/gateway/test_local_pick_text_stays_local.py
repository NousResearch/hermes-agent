"""The gateway side of ``tests/tui_gateway/test_local_chat_text_stays_local.py``: what an outside endpoint receives
when the local model a chat was put on is not running."""
import asyncio
import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import pytest

from tests.fixtures.child_env import hermes_child_env
from tests.fixtures.local_and_custom_servers import HOLD, QWEN, REMOTE_MODEL, SPARK, OwnServer, StandIns
from tests.gateway.fixtures.local_recovery_probe import daemon, websocket
from tests.waiting import async_wait_until


class _Chat:
    """One chat of a real gateway process whose outside model is answering, with Local picked meanwhile."""

    def __init__(self, ws, servers, home):
        self.ws, self.servers, self.home, self.count, self.asks, self.asked = ws, servers, home, 0, [], 0
        self.shown, self.failed, self.sides = [], [], []

    async def call(self, method, **params):
        self.count += 1
        await self.ws.send(json.dumps({"jsonrpc": "2.0", "id": self.count, "method": method, "params": params}))
        async with asyncio.timeout(60):
            while (message := json.loads(await self.ws.recv())).get("id") != self.count:
                self._seen(message)
        assert "result" in message, message
        return message["result"]

    def _seen(self, message):
        params = message.get("params") or {}
        if params.get("type") == "btw.complete":
            self.sides.append(params["payload"]["text"])
        if params.get("type") == "message.complete" and "error_surface" in params["payload"]:
            self.failed.append(params["payload"]["error_surface"])
        if params.get("type") == "session.info" and "model" in params["payload"]:
            self.shown.append(params["payload"]["model"])
        if params.get("type") == "session.updated" and params["payload"].get("status") == "confirmation_required":
            self.asks.append(params["payload"])

    async def model(self, **payload):
        return await self.mutate("model", **payload)

    async def mutate(self, operation, **payload):
        snap = await self.call("session.resume", session_id=self.sid)
        return await self.call("session.mutate", session_id=self.sid, request_id=f"pick-{uuid4().hex}", operation=operation,
                               payload=payload, expected_revision=snap["revision"],
                               expected_generation=snap["execution_generation"])

    async def open(self, *, launch=None, **pick):
        self.sid = (await self.call("session.create", **{"source": "tui", "request_id": "chat", "toolsets": [],
                                                         **(launch or {})}))["session_id"]
        await self.turn("WARM")
        await self.call("prompt.submit", session_id=self.sid, input_id="held", text=HOLD)
        assert await asyncio.to_thread(self.servers.custom.held.wait, 30)
        assert (await self.model(**pick))["status"] == "deferred"

    def _settled(self, name):
        with sqlite3.connect(self.home / "state.db") as db:
            row = db.execute("SELECT status FROM session_admissions WHERE request_id=?", (name,)).fetchone()
        return row and row[0] == "terminal"

    async def settle(self, name):
        await async_wait_until(lambda: self._settled(name), timeout=60, what=name)
        await self.call("session.resume", session_id=self.sid)  # reads the events up to here

    async def asked_since(self):
        """An ask from after ``self.asked`` arrived (each attach asks again)."""
        await self.call("session.resume", session_id=self.sid)
        return len(self.asks) > self.asked

    async def side_answered(self):
        await self.call("session.resume", session_id=self.sid)
        return self.sides

    async def turn(self, name):
        await self.call("prompt.submit", session_id=self.sid, input_id=name, text=name)
        await self.settle(name)
        self.asked = len(self.asks)  # an earlier ask is stale: the turn moved the chat's revision

    async def finish_reply(self):
        """A follow-up queued behind the reply runs at the boundary the pick is applied at."""
        await self.call("prompt.submit", session_id=self.sid, input_id="PRIVATE queued", text="PRIVATE queued")
        self.servers.custom.release.set()
        await self.settle("PRIVATE queued")


@pytest.fixture
def gateway_chat(tmp_path):
    """``run(drive, confirm_tokens=…)``: *drive* a ``_Chat`` on a gateway of its own; restarts by running again."""
    root, home, user = Path(__file__).resolve().parents[2], tmp_path / "state", tmp_path / "user"
    home.mkdir(mode=0o700)
    user.mkdir()
    servers = StandIns(home)
    env = hermes_child_env(("PATH", "LANG", "TZ"))
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root), PYTHONUNBUFFERED="1")

    def run(drive, *, confirm_tokens=0, main="custom:custom", managed=False):
        servers.config(main, confirm_tokens=confirm_tokens, managed=managed)

        async def session(desc):
            async with websocket(home, desc) as ws:
                await drive(_Chat(ws, servers, home))
        with daemon(root, home, env, barrier=False) as (_, desc):
            asyncio.run(session(desc))
    run.cli = lambda *args: subprocess.run(
        [sys.executable, "-m", "hermes_cli.main", "chat", *args], cwd=root, env=env, stdin=subprocess.DEVNULL,
        capture_output=True, text=True, encoding="utf-8", timeout=120, check=True)
    yield servers, run
    servers.close()


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("pick", [{"model": SPARK, "provider": "llamacpp"}, {"model": "desk"}], ids=["model", "alias"])
def test_local_picked_during_a_reply_with_its_server_off(gateway_chat, pick):
    servers, run = gateway_chat

    async def drive(chat):
        await chat.open(**pick)
        await chat.finish_reply()
        await chat.turn("PRIVATE later")
        await chat.call("prompt.btw", session_id=chat.sid, text="PRIVATE side question")
        await async_wait_until(chat.side_answered, timeout=30, what="the side question's answer")
        assert chat.sides[0].startswith("error: ") and "local model" in chat.sides[0], chat.sides
        assert "PRIVATE" not in servers.custom_text()
        servers.start_local()
        await chat.turn("PRIVATE with the server on")
        assert "PRIVATE with the server on" in servers.local_text()
        assert f'"model": "{SPARK}"' in servers.local_text().replace('":"', '": "')  # never the alias itself
        assert "PRIVATE" not in servers.custom_text()
    run(drive)


@pytest.mark.platforms("linux")
def test_a_turn_in_a_managed_worker_is_held_for_local_too(gateway_chat):
    """``gateway.managed_workers``: the turn runs in a child process, which knows the committed route only."""
    servers, run = gateway_chat
    launch = {"source": "cli", "cwd": str(servers.home), "model": REMOTE_MODEL, "provider": "custom",
              "base_url": servers.custom_url, "api_key": "remote-key"}

    async def drive(chat):
        await chat.open(launch=launch, model=SPARK, provider="llamacpp")
        await chat.finish_reply()
        await chat.turn("PRIVATE later")
        assert "PRIVATE" not in servers.custom_text()
        assert chat.failed[-1]["code"] == "local_runtime_unavailable" and chat.failed[-1]["model"] == SPARK, chat.failed
        with sqlite3.connect(chat.home / "state.db") as db:  # still on screen after a reload
            assert db.execute("SELECT 1 FROM messages WHERE content = 'PRIVATE later'").fetchone()
        await chat.model(model="reset")  # the user goes back to the remote model: it must not read what was refused
        await chat.turn("for the remote model")
        assert "for the remote model" in servers.custom_text() and "PRIVATE" not in servers.custom_text()
    run(drive, managed=True)


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("server, pick", [
    ("off", {"model": SPARK, "provider": "llamacpp"}), ("on", {"model": SPARK, "provider": "llamacpp"}),
    ("on", {"model": SPARK})], ids=["off", "on", "on, by the model id of the alias desk"])
def test_a_local_pick_that_needs_a_confirmation_holds_every_message(gateway_chat, server, pick):
    """A chat above ``model.switch_context_confirm_tokens``: asked, unanswered (or declined, which sends nothing)."""
    servers, run = gateway_chat
    if server == "on":
        servers.start_local()

    async def drive(chat):
        await chat.open(**pick)
        await chat.finish_reply()
        await chat.turn("PRIVATE unanswered")
        # Announced once: each repeat after a stopped turn made Desktop reload the chat and drop the error card.
        assert chat.shown[-1] == SPARK and chat.shown.count(SPARK) == 1, chat.shown
        # The failure names the model the chat waits for: named with the old one, Desktop dropped its card.
        assert chat.failed[-1]["model"] == SPARK and chat.failed[-1]["code"] == {
            "off": "local_runtime_unavailable", "on": "local_pick_pending"}[server], chat.failed
        with sqlite3.connect(chat.home / "state.db") as db:  # what a restarted gateway has to go by
            assert db.execute("SELECT 1 FROM state_meta WHERE key LIKE 'gateway.deferred_pick.%'").fetchone()
        assert "PRIVATE" not in servers.custom_text()
        if server == "off":
            servers.start_local()
            await chat.turn("PRIVATE server back, not confirmed")
        assert "PRIVATE" not in servers.custom_text() + servers.local_text()
        await async_wait_until(chat.asked_since, timeout=30, what="the ask after the last message")
        ask = chat.asks[-1]
        assert ask["target_model"] == SPARK and "committed_model" not in ask
        # Desktop marks the chat read (a sidebar write) as the turn ends, which must not make the user's answer stale.
        await chat.mutate("sidebar", pinned=True)
        confirmed = await chat.model(**ask["payload"], confirm=ask["confirm"])
        assert confirmed.get("status") != "confirmation_required", "the ask was stale when it was answered"
        await chat.turn("PRIVATE confirmed")
        assert "PRIVATE confirmed" in servers.local_text() and "PRIVATE" not in servers.custom_text()
    run(drive, confirm_tokens=100)


@pytest.mark.platforms("linux")
def test_another_model_or_a_reset_releases_a_held_chat(gateway_chat):
    servers, run = gateway_chat

    async def drive(chat):
        await chat.open(model=SPARK, provider="llamacpp")
        await chat.finish_reply()
        assert "PRIVATE queued" not in servers.custom_text()
        await chat.model(model="reset")  # the configured model is the one the chat still has
        await chat.turn("for the remote model")
        assert "for the remote model" in servers.custom_text()
    run(drive)


@pytest.mark.platforms("linux")
def test_a_missing_local_model_says_so_and_any_other_pick_frees_the_chat(gateway_chat):
    """The server runs; the picked file was deleted or its name mistyped."""
    servers, run = gateway_chat
    servers.start_local()

    async def drive(chat):
        await chat.open(model="no-such-model", provider="llamacpp")
        await chat.finish_reply()
        failed = chat.failed[-1]
        assert (failed["code"], failed["model"], failed["retryable"]) == ("local_model_not_found", "no-such-model", False)
        await chat.model(model=REMOTE_MODEL, provider="custom:custom")
        await chat.turn("for the remote model")
        assert "for the remote model" in servers.custom_text()
        # Not when it was sent, and not later as part of the chat's history.
        assert "PRIVATE" not in servers.custom_text()
    run(drive)


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("managed", ["off", "on"])
def test_an_address_the_user_gave_is_his_own_server_under_the_local_alias(gateway_chat, managed):
    """``--provider llamacpp --base-url <own server>``, no entry for it, the managed server off, ``providers.custom``
    elsewhere: a second model stays on that server, also after a gateway restart."""
    servers, run = gateway_chat
    own, saved = OwnServer(), {}
    if managed == "on":
        servers.start_local()

    async def first(chat):
        chat.sid = saved["sid"] = (await chat.call(
            "session.create", source="cli", request_id="own", toolsets=[], model="m1", provider="llamacpp",
            base_url=own.url))["session_id"]
        await chat.turn("own one")
        await chat.model(model="m2")
        await chat.turn("own two")
        assert (own.answered("own one"), own.answered("own two")) == ("m1", "m2")

    async def later(chat):
        chat.sid = saved["sid"]
        await chat.call("session.resume", session_id=chat.sid)
        await chat.turn("own three")
        await chat.model(model="m1")
        await chat.turn("own four")
        assert [own.answered(t) for t in ("own three", "own four")] == ["m2", "m1"]
    try:
        run(first)
        run(later)
        assert not any(f"own {n}" in servers.custom_text() + servers.local_text() for n in ("one", "two", "three", "four"))
    finally:
        own.close()


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("server", ["stopped", "moved"])
def test_a_managed_chat_follows_its_server_to_another_port(gateway_chat, server):
    """The control for the test above: this address came from the managed server, not from the user."""
    servers, run = gateway_chat
    servers.start_local()
    saved = {}

    async def first(chat):
        chat.sid = saved["sid"] = (await chat.call(
            "session.create", source="cli", request_id="managed", toolsets=[], model=SPARK, provider="llamacpp"))["session_id"]
        await chat.turn("PRIVATE one")
        servers.stop_local()
        if server == "moved":
            servers.start_local()
            await chat.model(model=QWEN)
            await chat.turn("PRIVATE two")

    async def later(chat):
        chat.sid = saved["sid"]
        await chat.call("session.resume", session_id=chat.sid)
        await chat.turn("PRIVATE three")
    run(first)
    servers.stop_local()
    servers.start_local()
    run(later)
    assert all(f"PRIVATE {n}" in servers.local_text() for n in ("one", "two", "three") if (n, server) != ("two", "stopped"))
    assert "PRIVATE" not in servers.custom_text()


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("route", ["managed", "typed", "typed beside the managed server"])
def test_a_chat_resumed_in_the_cli_keeps_its_route(gateway_chat, route):
    """Real ``hermes chat`` processes. Everything restarts in between, the managed server on another port."""
    servers, run = gateway_chat
    own, texts = OwnServer(), ["PRIVATE one", "PRIVATE two"]
    if route != "typed":
        servers.start_local()
    launch = ["--provider", "llamacpp", *(["-m", SPARK] if route == "managed" else ["-m", "m1", "--base-url", own.url])]

    async def first(chat):
        await asyncio.to_thread(run.cli, *launch, "-q", texts[0])

    async def later(chat):
        with sqlite3.connect(chat.home / "state.db") as db:
            sid, = db.execute("SELECT id FROM sessions ORDER BY started_at LIMIT 1").fetchone()
        await asyncio.to_thread(run.cli, "--resume", sid, "-q", texts[1])
    try:
        run(first)
        if route != "typed":
            servers.stop_local()
            servers.start_local()
        run(later)
        got = {"own": "".join(own.bodies), "local": servers.local_text(), "custom": servers.custom_text()}
        mine = "local" if route == "managed" else "own"
        assert {name for name, text in got.items() if "PRIVATE" in text} == {mine}
        assert all(text in got[mine] for text in texts)
    finally:
        own.close()


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("route", ["managed", "managed and switched", "typed", "old managed row"])
def test_a_chat_the_terminal_app_saved_keeps_its_route_in_the_gateway(gateway_chat, route):
    """The gateway adopts the row the terminal UI wrote; the managed server came back on another port."""
    servers, run = gateway_chat
    own = OwnServer()
    managed = {"model": SPARK, "provider": "custom", "base_url": "http://127.0.0.1:9/v1"}
    typed = {"model": "m1", "provider": "custom", "base_url": own.url, "api_mode": "chat_completions"}
    row, config = (typed, {**typed, "route_origin": "typed"}) if route == "typed" else (managed, {
        "_context_route": {**managed, "route_origin": "managed"}})
    if route == "managed and switched":
        config.update({**managed, "provider": "llamacpp", "route_origin": "managed"})
    elif route == "old managed row":
        del config["_context_route"]["route_origin"]
    servers.start_local()

    async def drive(chat):
        with sqlite3.connect(chat.home / "state.db") as db:
            db.execute("INSERT INTO sessions (id, source, model, model_config, billing_provider, billing_base_url, started_at)"
                       " VALUES ('saved', 'tui', ?, ?, 'custom', ?, 1)", (row["model"], json.dumps(config), row["base_url"]))
            db.execute("INSERT INTO messages (session_id, role, content, timestamp) VALUES ('saved', 'user', 'earlier', 1)")
        chat.sid = "saved"
        if route == "old managed row":  # as before the origin was stored: nothing says who owns that address
            with pytest.raises(AssertionError, match="launch_credentials_unavailable"):
                await chat.call("session.resume", session_id="saved")
            return
        await chat.call("session.resume", session_id="saved")
        await chat.turn("PRIVATE after")
    try:
        run(drive, main="llamacpp" if route == "old managed row" else "custom:custom")
        assert "PRIVATE" not in servers.custom_text()
        if route != "old managed row":
            assert "PRIVATE after" in ("".join(own.bodies) if route == "typed" else servers.local_text())
    finally:
        own.close()


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("surface", ["gateway", "cli"])
@pytest.mark.parametrize("default", ["custom:custom", "custom", "custom by environment"])
def test_a_saved_local_chat_whose_models_are_all_deleted_is_refused(gateway_chat, surface, default):
    """The server is off and no model is left; the default is an outside endpoint: an entry's, or a bare ``custom``
    one (the alias table folds ``llamacpp`` into that very name)."""
    servers, run = gateway_chat
    route = {"model": SPARK, "provider": "custom", "base_url": "http://127.0.0.1:9/v1", "route_origin": "managed"}
    servers.delete_models()
    if default == "custom by environment":
        (servers.home / ".env").write_text(f"CUSTOM_BASE_URL={servers.custom_url}\nCUSTOM_API_KEY=remote-key\n")

    async def drive(chat):
        with sqlite3.connect(chat.home / "state.db") as db:
            db.execute("INSERT INTO sessions (id, source, model, model_config, billing_provider, billing_base_url, started_at)"
                       " VALUES ('saved', ?, ?, ?, 'custom', ?, 1)",
                       ("tui" if surface == "gateway" else "cli", SPARK, json.dumps(route), route["base_url"]))
            db.execute("INSERT INTO messages (session_id, role, content, timestamp) VALUES ('saved', 'user', 'PRIVATE earlier', 1)")
        chat.sid = "saved"
        if surface == "cli":
            with pytest.raises(subprocess.CalledProcessError) as refused:
                await asyncio.to_thread(run.cli, "--resume", "saved", "-q", "PRIVATE after")
            assert "local model server" in refused.value.stdout + refused.value.stderr
        else:
            await chat.call("session.resume", session_id="saved")
            for text in ("PRIVATE after", "PRIVATE again"):
                await chat.turn(text)
            assert chat.failed[-1]["code"] == "local_runtime_unavailable", chat.failed
        assert "PRIVATE" not in servers.custom_text()
    run(drive, main=default)


@pytest.mark.parametrize("outcome", ["crash", "busy", "refused"])
def test_no_reason_a_local_pick_did_not_commit_lets_the_turn_through(monkeypatch, outcome):
    from types import SimpleNamespace

    from gateway import session_deferred_pick as deferred
    from hermes_cli.runtime_provider_custom import LocalRuntimeUnavailableError
    pick = {"application_id": "a", "payload": {"model": SPARK, "provider": "llamacpp"}}

    async def stored(*_a, **_k):
        return SimpleNamespace(stored="raw", pick=pick)

    async def commit(*_a, **_k):
        return {"crash": {"status": "refused", "reason": "model_resolution_failed"}, "busy": None,
                "refused": {"status": "refused", "reason": "invalid_params"}}[outcome]

    async def forget(*_a, **_k):
        raise AssertionError("the pick was dropped")
    runtime = SimpleNamespace(deferred_pick=stored, forget_deferred_pick=forget)
    monkeypatch.setattr("gateway.session_persistence.authority_persistence", lambda _a: SimpleNamespace(
        aio=SimpleNamespace(runtime=runtime), scope=SimpleNamespace(profile_dir=None)))
    monkeypatch.setattr("gateway.session_policy.policy_for_source", lambda *_a: SimpleNamespace(
        effective=lambda *_a, **_k: ({"model": {"provider": "custom:custom"}}, REMOTE_MODEL)))
    monkeypatch.setattr("gateway.session_local.load_profile_config", lambda _h: {})
    monkeypatch.setattr("gateway.session_local.publish_local_session_info", lambda *_a: None)
    monkeypatch.setattr(deferred, "_commit", commit)
    live = SimpleNamespace(source=None, reask_pick=False, local_pick=None)
    ref = SimpleNamespace(session_id="s")
    asyncio.run(deferred._apply_pick(SimpleNamespace(runner=None), ref, live, {"admission_id": "m"}))
    assert isinstance(live.local_pick[1], LocalRuntimeUnavailableError)


@pytest.mark.parametrize("models", ["staged", "deleted"])
def test_a_messaging_chat_on_local_is_not_answered_by_the_default_route(tmp_path, monkeypatch, models):
    """After a gateway restart the saved ``/model`` override has no key; with the local server off it resolves to
    nothing, and the message must stop there. An entry the user named ``llamacpp`` still serves it."""
    from gateway.config import GatewayConfig, Platform
    from gateway.session import SessionSource, SessionStore
    from hermes_cli.runtime_provider_custom import LocalRuntimeUnavailableError
    from tests.gateway.test_session_model_override_persistence import _make_runner
    servers = StandIns(tmp_path)
    if models == "deleted":
        servers.delete_models()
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

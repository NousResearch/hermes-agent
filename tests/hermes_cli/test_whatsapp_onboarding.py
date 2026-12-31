import asyncio
import contextlib
import os
import threading
import time
from pathlib import Path

import pytest
import hermes_cli.config as _cfg_mod
import hermes_cli.web_models as _web_models
import hermes_cli.web_routers.messaging as _rt_messaging
import hermes_cli.web_server_messaging as _web_server_messaging


class _FakeProc:
    def __init__(self, lines=None, returncode=0):
        self.stdout = iter(lines or [])
        self._returncode = returncode
        self.terminated = False
        self.killed = False
        self.pid = 12345

    def poll(self):
        return None if not self.terminated and not self.killed else self._returncode

    def wait(self, timeout=None):
        return self._returncode

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.killed = True








def test_apply_whatsapp_onboarding_saves_pairing_policy(monkeypatch):
    from hermes_cli import web_server as ws

    saved = {}
    removed = []
    enabled = []

    monkeypatch.setattr(_cfg_mod, "save_env_value", lambda key, value: saved.setdefault(key, value))
    monkeypatch.setattr(_cfg_mod, "remove_env_value", lambda key: removed.append(key))
    monkeypatch.setattr(_web_server_messaging, "_write_platform_enabled", lambda platform, value: enabled.append((platform, value)))
    monkeypatch.setattr(
        _web_server_messaging,
        "_restart_gateway_after_whatsapp_onboarding",
        lambda profile=None: {"restart_started": True, "restart_pid": 12345},
    )

    record = _web_server_messaging._WhatsAppOnboardingSession(
        proc=None,
        mode="bot",
        allowed_users="",
        session_path="/tmp/session",
        expires_at="2099-01-01T00:00:00Z",
        expires_at_ts=time.time() + 600,
        status="connected",
    )
    _web_server_messaging._whatsapp_onboarding_sessions.clear()
    _web_server_messaging._whatsapp_onboarding_sessions["pairing"] = record

    result = asyncio.run(
        _rt_messaging.apply_whatsapp_onboarding(
            "pairing",
            _web_models.WhatsAppOnboardingApply(mode="bot", allowed_users=""),
        )
    )

    assert result["ok"] is True
    assert saved["WHATSAPP_MODE"] == "bot"
    assert saved["WHATSAPP_DM_POLICY"] == "pairing"
    assert saved["WHATSAPP_ENABLED"] == "true"
    assert "WHATSAPP_ALLOWED_USERS" not in removed
    assert enabled == [("whatsapp", True)]
    assert "pairing" not in _web_server_messaging._whatsapp_onboarding_sessions


def test_start_whatsapp_onboarding_existing_creds_returns_linked_account(monkeypatch, tmp_path):
    from hermes_cli import web_server as ws

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    (session_dir / "creds.json").write_text(
        '{"me":{"id":"15551234567:1@s.whatsapp.net","name":"Hermes Bot"}}',
        encoding="utf-8",
    )

    old_proc = _FakeProc(returncode=1)
    old_record = _web_server_messaging._WhatsAppOnboardingSession(
        proc=old_proc,
        mode="bot",
        allowed_users="",
        session_path=str(session_dir),
        expires_at="2099-01-01T00:00:00Z",
        expires_at_ts=time.time() + 600,
    )
    _web_server_messaging._whatsapp_onboarding_sessions.clear()
    _web_server_messaging._whatsapp_onboarding_sessions["old"] = old_record
    monkeypatch.setattr(_web_server_messaging, "_whatsapp_session_path", lambda: session_dir)
    monkeypatch.setattr(ws.secrets, "token_urlsafe", lambda size: "existing-creds")

    result = asyncio.run(
        _rt_messaging.start_whatsapp_onboarding(
            _web_models.WhatsAppOnboardingStart(mode="self-chat", allowed_users="")
        )
    )

    assert result["pairing_id"] == "existing-creds"
    assert result["status"] == "connected"
    assert result["qr_payload"] is None
    assert result["account_id"] == "15551234567:1@s.whatsapp.net"
    assert result["account_name"] == "Hermes Bot"
    assert result["account_phone"] == "15551234567"
    assert old_record.status == "cancelled"
    assert old_proc.terminated is True
    assert _web_server_messaging._whatsapp_onboarding_sessions["existing-creds"].account_phone == "15551234567"
    _web_server_messaging._whatsapp_onboarding_sessions.clear()


def test_whatsapp_identity_fails_closed_without_live_self_chat(monkeypatch, tmp_path):
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    (session_dir / "creds.json").write_text(
        '{"me":{"id":"15551234567:1@s.whatsapp.net","name":"Hermes Bot"}}',
        encoding="utf-8",
    )

    async def _no_probe(port, token, session_path):
        # The adapter is not ready, so the bridge must not even be probed.
        raise AssertionError("bridge must not be probed when the adapter is not connected")

    monkeypatch.setattr(_rt_messaging, "_whatsapp_served_session_dir", lambda: session_dir)
    monkeypatch.setattr(_rt_messaging, "_profile_scope", lambda profile: contextlib.nullcontext(None))
    monkeypatch.setattr(_rt_messaging, "_whatsapp_bridge_endpoint", lambda session_path: (3000, "token"))
    monkeypatch.setattr(_rt_messaging, "_live_whatsapp_bridge", _no_probe)
    monkeypatch.setattr(
        _rt_messaging,
        "_platform_payloads",
        lambda scoped_dir, entries: [{
            "gateway_running": True,
            "state": "connected",
            "whatsapp_setup": {"mode": "bot"},
        }],
    )
    result = asyncio.run(_rt_messaging.get_whatsapp_identity())
    assert result == {
        "connected": False,
        "account_id": None,
        "account_name": None,
        "account_phone": None,
        "reason": "adapter_not_connected",
    }


def test_whatsapp_identity_fails_closed_for_lid_self_chat(monkeypatch, tmp_path):
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    (session_dir / "creds.json").write_text(
        '{"me":{"id":"15551234567890:1@lid","name":"Hermes Self Chat"}}',
        encoding="utf-8",
    )

    async def _no_probe(port, token, session_path):
        # A lid JID carries no phone, so the adapter is not ready: no probe may happen.
        raise AssertionError("bridge must not be probed when the adapter is not connected")

    monkeypatch.setattr(_rt_messaging, "_whatsapp_served_session_dir", lambda: session_dir)
    monkeypatch.setattr(_rt_messaging, "_profile_scope", lambda profile: contextlib.nullcontext(None))
    monkeypatch.setattr(_rt_messaging, "_whatsapp_bridge_endpoint", lambda session_path: (3000, "token"))
    monkeypatch.setattr(_rt_messaging, "_live_whatsapp_bridge", _no_probe)
    monkeypatch.setattr(
        _rt_messaging,
        "_platform_payloads",
        lambda scoped_dir, entries: [{
            "gateway_running": True,
            "state": "connected",
            "whatsapp_setup": {"mode": "self-chat"},
        }],
    )

    result = asyncio.run(_rt_messaging.get_whatsapp_identity())

    assert result == {
        "connected": False,
        "account_id": None,
        "account_name": None,
        "account_phone": None,
        "reason": "adapter_not_connected",
    }


def test_whatsapp_identity_returns_live_self_chat_account(monkeypatch, tmp_path):
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    (session_dir / "creds.json").write_text(
        '{"me":{"id":"15551234567:1@s.whatsapp.net","name":"Hermes Bot"}}',
        encoding="utf-8",
    )

    async def _live_probe(port, token, session_path):
        return True, ""

    monkeypatch.setattr(_rt_messaging, "_whatsapp_served_session_dir", lambda: session_dir)
    monkeypatch.setattr(_rt_messaging, "_profile_scope", lambda profile: contextlib.nullcontext(None))
    monkeypatch.setattr(_rt_messaging, "_whatsapp_bridge_endpoint", lambda session_path: (3000, "token"))
    monkeypatch.setattr(_rt_messaging, "_live_whatsapp_bridge", _live_probe)
    monkeypatch.setattr(
        _rt_messaging,
        "_platform_payloads",
        lambda scoped_dir, entries: [{
            "gateway_running": True,
            "state": "connected",
            "whatsapp_setup": {"mode": "self-chat"},
        }],
    )
    result = asyncio.run(_rt_messaging.get_whatsapp_identity())
    assert result == {
        "connected": True,
        "account_id": "15551234567:1@s.whatsapp.net",
        "account_name": "Hermes Bot",
        "account_phone": "15551234567",
        "reason": None,
    }


def test_whatsapp_identity_fails_closed_when_transport_disconnected(monkeypatch, tmp_path):
    # Reviewer regression: the adapter payload looks fully ready (running gateway, connected
    # state, self-chat, phone identity) but the bridge's own /health says the transport is
    # down — identity must stay closed and name the bridge rung that failed.
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    (session_dir / "creds.json").write_text(
        '{"me":{"id":"15551234567:1@s.whatsapp.net","name":"Hermes Bot"}}',
        encoding="utf-8",
    )

    async def _disconnected(port, token, session_path):
        return False, "bridge_disconnected"

    monkeypatch.setattr(_rt_messaging, "_whatsapp_served_session_dir", lambda: session_dir)
    monkeypatch.setattr(_rt_messaging, "_profile_scope", lambda profile: contextlib.nullcontext(None))
    monkeypatch.setattr(_rt_messaging, "_whatsapp_bridge_endpoint", lambda session_path: (3000, "token"))
    monkeypatch.setattr(_rt_messaging, "_live_whatsapp_bridge", _disconnected)
    monkeypatch.setattr(
        _rt_messaging,
        "_platform_payloads",
        lambda scoped_dir, entries: [{
            "gateway_running": True,
            "state": "connected",
            "whatsapp_setup": {"mode": "self-chat"},
        }],
    )
    result = asyncio.run(_rt_messaging.get_whatsapp_identity())
    assert result == {
        "connected": False,
        "account_id": None,
        "account_name": None,
        "account_phone": None,
        "reason": "bridge_disconnected",
    }


def test_whatsapp_identity_fails_closed_when_bridge_endpoint_unresolved(monkeypatch, tmp_path):
    # An unresolvable (port, token) pair is never guessed at: the route closes without probing.
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    (session_dir / "creds.json").write_text(
        '{"me":{"id":"15551234567:1@s.whatsapp.net","name":"Hermes Bot"}}',
        encoding="utf-8",
    )

    async def _no_probe(port, token, session_path):
        raise AssertionError("bridge must not be probed when the endpoint is unresolved")

    def _unresolvable(session_path):
        raise ValueError("Bridge port record is not a port number")

    monkeypatch.setattr(_rt_messaging, "_whatsapp_served_session_dir", lambda: session_dir)
    monkeypatch.setattr(_rt_messaging, "_profile_scope", lambda profile: contextlib.nullcontext(None))
    monkeypatch.setattr(_rt_messaging, "_whatsapp_bridge_endpoint", _unresolvable)
    monkeypatch.setattr(_rt_messaging, "_live_whatsapp_bridge", _no_probe)
    monkeypatch.setattr(
        _rt_messaging,
        "_platform_payloads",
        lambda scoped_dir, entries: [{
            "gateway_running": True,
            "state": "connected",
            "whatsapp_setup": {"mode": "self-chat"},
        }],
    )
    result = asyncio.run(_rt_messaging.get_whatsapp_identity())
    assert result == {
        "connected": False,
        "account_id": None,
        "account_name": None,
        "account_phone": None,
        "reason": "bridge_endpoint_unresolved",
    }


@pytest.mark.parametrize("creds_in_custom", [True, False])
def test_whatsapp_identity_binds_custom_session_path(monkeypatch, tmp_path, creds_in_custom):
    # extra.session_path moves the session: the identity read AND the session the probe is
    # bound to must both follow the adapter-resolved dir, not the onboarding default.
    custom = tmp_path / "custom"
    custom.mkdir()
    if creds_in_custom:
        (custom / "creds.json").write_text(
            '{"me":{"id":"15559999999:1@s.whatsapp.net","name":"Custom Session"}}',
            encoding="utf-8",
        )
    else:
        standard = tmp_path / "platforms" / "whatsapp" / "session"
        standard.mkdir(parents=True)
        (standard / "creds.json").write_text(
            '{"me":{"id":"15551234567:1@s.whatsapp.net","name":"Hermes Bot"}}',
            encoding="utf-8",
        )
    config = {"platforms": {"whatsapp": {"extra": {"session_path": str(custom)}}}}
    monkeypatch.setattr(_rt_messaging, "load_config", lambda: config)
    monkeypatch.setattr(_rt_messaging, "_profile_scope", lambda profile: contextlib.nullcontext(None))
    monkeypatch.setattr(_rt_messaging, "_whatsapp_bridge_endpoint", lambda session_path: (3000, "token"))
    monkeypatch.setattr(
        _rt_messaging,
        "_platform_payloads",
        lambda scoped_dir, entries: [{
            "gateway_running": True,
            "state": "connected",
            "whatsapp_setup": {"mode": "self-chat"},
        }],
    )
    probed = {}

    async def _live_probe(port, token, session_path):
        probed["session_path"] = session_path
        return True, ""

    monkeypatch.setattr(_rt_messaging, "_live_whatsapp_bridge", _live_probe)

    result = asyncio.run(_rt_messaging.get_whatsapp_identity())

    assert result["connected"] is creds_in_custom
    if creds_in_custom:
        assert result["reason"] is None
        assert result["account_id"] == "15559999999:1@s.whatsapp.net"
        # The probe was bound to the adapter-resolved custom dir (abspath'd like the adapter does).
        assert probed["session_path"] == Path(os.path.abspath(custom))
    else:
        # Creds only in the standard dir never leak in; the adapter rung already fails closed,
        # so no bridge probe happened at all.
        assert result == {
            "connected": False,
            "account_id": None,
            "account_name": None,
            "account_phone": None,
            "reason": "adapter_not_connected",
        }
        assert probed == {}


@pytest.mark.parametrize("content", ["null", "[]", '"str"', "123", "{}", "garbage{"])
def test_whatsapp_linked_account_non_object_credentials_fail_closed(tmp_path, content):
    # Any valid-JSON-but-not-an-object creds.json (and malformed JSON) is no account evidence.
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    (session_dir / "creds.json").write_text(content, encoding="utf-8")
    assert _rt_messaging._whatsapp_linked_account_from_session(session_dir) == (None, None, None)


def test_whatsapp_bridge_endpoint_pidfile_binds_spawn_port(tmp_path):
    # Line 3 of bridge.pid is the --port the adapter serving THIS session spawned with.
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    (session_dir / "bridge.pid").write_text("12345\n1700000000\n4567\n", encoding="utf-8")
    (session_dir / ".bridge-token").write_text("bridge-secret", encoding="utf-8")
    assert _rt_messaging._whatsapp_bridge_endpoint(session_dir) == (4567, "bridge-secret")


def test_whatsapp_bridge_endpoint_falls_back_to_standalone_resolution(tmp_path, monkeypatch):
    # No pidfile: the read-only standalone resolution (default 3000 here, via the scoped home).
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    (session_dir / ".bridge-token").write_text("bridge-secret", encoding="utf-8")
    monkeypatch.setattr(_rt_messaging, "load_config", dict)
    monkeypatch.setattr(_rt_messaging, "get_hermes_home", lambda: tmp_path / "home")
    assert _rt_messaging._whatsapp_bridge_endpoint(session_dir) == (3000, "bridge-secret")


def test_whatsapp_bridge_endpoint_bad_port_record_propagates(tmp_path, monkeypatch):
    # A corrupt bridge_port record must surface, not silently probe a default port.
    home = tmp_path / "home"
    (home / "platforms" / "whatsapp").mkdir(parents=True)
    (home / "platforms" / "whatsapp" / "bridge_port").write_text("not-a-port", encoding="utf-8")
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    monkeypatch.setattr(_rt_messaging, "load_config", dict)
    monkeypatch.setattr(_rt_messaging, "get_hermes_home", lambda: home)
    with pytest.raises(ValueError):
        _rt_messaging._whatsapp_bridge_endpoint(session_dir)


class _LiveBridgeStub:
    """A real local HTTP stub of the bridge: HMAC /auth-proof plus a bearer-guarded /health
    whose JSON is driven by the mutable ``state`` dict, served by aiohttp on 127.0.0.1:0."""

    def __init__(self, token: str):
        from aiohttp import web
        from plugins.platforms.whatsapp.adapter import _bridge_auth_proof

        state = self.state = {"status": "connected", "session": ""}
        stub_token = token

        async def auth_proof(request):
            challenge = request.headers.get("X-Hermes-Bridge-Challenge", "")
            return web.json_response({"authProof": _bridge_auth_proof(stub_token, challenge)})

        async def health(request):
            if request.headers.get("Authorization") != f"Bearer {stub_token}":
                return web.json_response({"error": "unauthorized"}, status=401)
            return web.json_response(state)

        app = web.Application()
        app.router.add_get("/auth-proof", auth_proof)
        app.router.add_get("/health", health)
        self._runner = web.AppRunner(app)
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self.port = None

    def _serve(self):
        from aiohttp import web

        asyncio.set_event_loop(self._loop)
        self._loop.run_until_complete(self._runner.setup())
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        self._loop.run_until_complete(site.start())
        self.port = self._runner.addresses[0][1]
        self._loop.run_forever()

    def start(self):
        self._thread.start()
        for _ in range(500):
            if self.port is not None:
                return self
            time.sleep(0.01)
        raise AssertionError("bridge stub never started listening")

    def stop(self):
        if self.port is None:
            return
        asyncio.run_coroutine_threadsafe(self._runner.cleanup(), self._loop).result(timeout=5)
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5)


def test_live_whatsapp_bridge_verdicts(tmp_path):
    # End-to-end over real HTTP: the HMAC challenge flow, the bearer guard, the session
    # comparison and every fail-closed verdict, against a live aiohttp stub.
    token = "unit-test-bridge-token"
    session_path = tmp_path / "session"
    session_path.mkdir()
    stub = _LiveBridgeStub(token).start()
    try:
        stub.state.update(status="connected", session=str(session_path))
        assert asyncio.run(_rt_messaging._live_whatsapp_bridge(stub.port, token, session_path)) == (True, "")
        stub.state["status"] = "connecting"
        assert asyncio.run(_rt_messaging._live_whatsapp_bridge(stub.port, token, session_path)) == (False, "bridge_disconnected")
        stub.state.update(status="connected", session=str(tmp_path / "other-session"))
        assert asyncio.run(_rt_messaging._live_whatsapp_bridge(stub.port, token, session_path)) == (False, "bridge_foreign_session")
        assert asyncio.run(_rt_messaging._live_whatsapp_bridge(stub.port, "wrong-token", session_path)) == (False, "bridge_unauthenticated")
        assert asyncio.run(_rt_messaging._live_whatsapp_bridge(stub.port, "", session_path)) == (False, "bridge_token_missing")
    finally:
        stub.stop()
    # The stub is gone: a refused connection carries no identity evidence either way.
    assert asyncio.run(_rt_messaging._live_whatsapp_bridge(stub.port, token, session_path)) == (False, "bridge_unreachable")






@pytest.mark.parametrize("lines,returncode,expected", [
    # The bridge names the cause before exiting 1; the exit code must not replace it.
    (['{"event":"error","error":"passkey_required"}\n'], 1, "hermes whatsapp --passkey-browser"),
    (['{"event":"error","error":"logged_out","reason":401}\n'], 1, "logged_out"),
    # No streamed cause: the exit reason is all the dashboard can show.
    (['{"event":"qr","qr":"payload"}\n'], 1, "exited with code 1"),
    ([], 0, "exited before pairing completed"),
])
def test_whatsapp_pairing_watcher_keeps_streamed_error(monkeypatch, lines, returncode, expected):
    monkeypatch.setattr(_rt_messaging, "release_process_group_once_empty", lambda *a, **kw: None)
    proc = _FakeProc(lines=lines, returncode=returncode)
    record = _web_server_messaging._WhatsAppOnboardingSession(
        proc=proc, mode="bot", allowed_users="", session_path="/nonexistent/session",
        expires_at="2099-01-01T00:00:00Z", expires_at_ts=time.time() + 600,
    )
    monkeypatch.setitem(_rt_messaging._whatsapp_onboarding_sessions, "watch", record)
    _rt_messaging._watch_whatsapp_pairing("watch", proc)
    assert record.status == "error"
    assert expected in record.error

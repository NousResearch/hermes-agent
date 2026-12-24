"""Tests for the Raft channel adapter."""

import asyncio
import json
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from plugins.platforms.raft.adapter import (
    ACTIVITY_DRAIN_SCHEMA,
    ACTIVITY_EVENT_SCHEMA,
    ActivityQueue,
    BRIDGE_TOKEN_HEADER,
    DEFAULT_PATH,
    RaftAdapter,
    _has_content_field,
    _env_enablement,
    interactive_setup,
    register,
)

RAFT_CHANNEL_SCHEMA = "raft-channel-wake.v1"
FUTURE_RAFT_CHANNEL_SCHEMA = "raft-channel-wake.v2"


def _make_config(**extra):
    data = {
        "bridge_token": "bridge-secret",
        "runtime_session": "default",
        "port": 0,
    }
    data.update(extra)
    return PlatformConfig(enabled=True, extra=data)


def _make_adapter(**extra):
    return RaftAdapter(_make_config(**extra))


def _create_app(adapter: RaftAdapter) -> web.Application:
    # Mirror connect(): client_max_size enforces the cap on chunked bodies.
    app = web.Application(client_max_size=adapter._max_body_bytes)
    app.router.add_get("/health", adapter._handle_health)
    app.router.add_post(adapter._path, adapter._handle_wake)
    app.router.add_post("/activity", adapter._handle_activity)
    app.router.add_get("/activity/drain", adapter._handle_activity_drain)
    return app


def _activity_event(event_id: str, **overrides):
    event = {
        "schema": ACTIVITY_EVENT_SCHEMA,
        "eventId": event_id,
        "sessionId": "session-1",
        "hookEventName": "PreToolUse",
        "status": "ok",
        "occurredAt": "2026-06-16T06:00:00Z",
        "toolName": "execute_code",
    }
    event.update(overrides)
    return event


class TestRaftWakePayload:
    def test_detects_content_fields(self):
        assert _has_content_field({"text": "hello"}) is True
        assert _has_content_field({"nested": {"messages": []}}) is True
        assert _has_content_field({"eventId": "evt-1", "messageId": "msg-1"}) is False


class TestRaftWakeHttp:


    @pytest.mark.asyncio
    async def test_rejects_content_bearing_payload(self):
        adapter = _make_adapter()
        adapter.set_message_handler(AsyncMock())
        adapter.handle_message = AsyncMock()

        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as client:
            resp = await client.post(
                DEFAULT_PATH,
                json={"eventId": "wake-1", "text": "do work"},
                headers={BRIDGE_TOKEN_HEADER: "bridge-secret"},
            )
            assert resp.status == 400
            body = await resp.json()

        assert body == {"ok": False, "error": "content_not_allowed"}
        adapter.handle_message.assert_not_called()


    @pytest.mark.parametrize("blank", [None, "   "])
    def test_unset_bridge_token_is_unset_not_a_guessable_token(self, blank):
        """A null/blank YAML token must reach connect()'s auto-generated one, never authorize "None"."""
        adapter = _make_adapter(bridge_token=blank)
        assert adapter._bridge_token == ""
        assert not adapter._authorized(SimpleNamespace(headers={BRIDGE_TOKEN_HEADER: str(blank)}))


class TestRaftActivityHttp:
    @pytest.mark.asyncio
    async def test_activity_endpoint_auth_validation_and_drain(self):
        adapter = _make_adapter()
        adapter._activity_queue = ActivityQueue(cap=2)

        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as client:
            unauthorized = await client.post("/activity", json=_activity_event("evt-1"))
            assert unauthorized.status == 401

            unknown = await client.post(
                "/activity",
                json={**_activity_event("evt-1"), "transcript_path": "/tmp/session.jsonl"},
                headers={BRIDGE_TOKEN_HEADER: "bridge-secret"},
            )
            assert unknown.status == 400

            for event_id in ["evt-1", "evt-2", "evt-3"]:
                resp = await client.post(
                    "/activity",
                    json=_activity_event(event_id),
                    headers={BRIDGE_TOKEN_HEADER: "bridge-secret"},
                )
                assert resp.status == 202

            drain = await client.get(
                "/activity/drain?max=10",
                headers={BRIDGE_TOKEN_HEADER: "bridge-secret"},
            )
            assert drain.status == 200
            body = await drain.json()

        assert body["schema"] == ACTIVITY_DRAIN_SCHEMA
        assert body["dropped"] == 1
        assert [event["eventId"] for event in body["events"]] == ["evt-2", "evt-3"]


class TestBodySize:
    """The wake/activity endpoints enforced max_body_bytes only via the
    Content-Length header; a Transfer-Encoding: chunked request
    (content_length=None) bypassed the cap entirely and read the full body,
    bounded only by aiohttp's implicit 1 MiB default. Mirrors
    gateway/platforms/webhook.py's TestBodySize."""

    @pytest.mark.asyncio
    async def test_wake_chunked_oversized_payload_rejected(self):
        adapter = _make_adapter(max_body_bytes=100)
        adapter.set_message_handler(AsyncMock())
        adapter.handle_message = AsyncMock()

        async def _chunked_body():
            payload = json.dumps({"eventId": "x" * 500}).encode("utf-8")
            for i in range(0, len(payload), 64):
                yield payload[i : i + 64]
                await asyncio.sleep(0)

        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as client:
            resp = await client.post(
                DEFAULT_PATH,
                data=_chunked_body(),
                headers={
                    BRIDGE_TOKEN_HEADER: "bridge-secret",
                    "Content-Type": "application/json",
                },
            )
            assert resp.status == 413
            body = await resp.json()

        assert body == {"ok": False, "error": "payload_too_large"}
        adapter.handle_message.assert_not_awaited()


class TestRaftConfig:


    def test_interactive_setup_keeps_existing_profile_when_not_reconfigured(
        self, monkeypatch, tmp_path
    ):
        env_path = tmp_path / ".env"
        env_path.write_text("RAFT_PROFILE=existing\n", encoding="utf-8")
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        monkeypatch.setenv("RAFT_PROFILE", "existing")
        monkeypatch.setattr("builtins.input", lambda _prompt: "n")

        interactive_setup()

        assert env_path.read_text(encoding="utf-8") == "RAFT_PROFILE=existing\n"
        assert os.environ["RAFT_PROFILE"] == "existing"


# ---------------------------------------------------------------------------
# Multiplex secondary-profile scope (RAFT_PROFILE resolution)
# ---------------------------------------------------------------------------
#
# _spawn_bridge, _env_enablement, and register()'s platform_hint all
# previously read RAFT_PROFILE via raw os.environ.get unconditionally. Under
# a multiplexed secondary profile, os.environ holds the DEFAULT profile's
# YAML-to-env bridge output — a secondary profile with its own RAFT_PROFILE
# (set only in its own .env, resolved via the installed secret scope) would
# silently connect the bridge subprocess / CLI hint to the default profile's
# external Raft workspace/agent identity instead of its own. Mirrors the
# Buzz/SimpleX fix for #98738.

@pytest.fixture
def multiplex_scope():
    """Install multiplex + a secondary-profile secret scope; restore after."""
    tokens = []

    def install(scope=None):
        from agent.secret_scope import set_multiplex_active, set_secret_scope

        set_multiplex_active(True)
        tokens.append(set_secret_scope(scope or {}))
        return tokens[-1]

    yield install

    from agent.secret_scope import reset_secret_scope, set_multiplex_active

    for token in reversed(tokens):
        reset_secret_scope(token)
    set_multiplex_active(False)


@pytest.fixture
def default_profile_env(monkeypatch):
    """The default profile's YAML-to-env bridge output in os.environ."""
    monkeypatch.setenv("RAFT_PROFILE", "default-profile-slug")


class _FakeCtx:
    """Minimal ``ctx`` capturing ``register_platform``'s kwargs."""

    def __init__(self):
        self.platform_kwargs = None

    def register_platform(self, **kwargs):
        self.platform_kwargs = kwargs

    def register_hook(self, *args, **kwargs):
        pass


class TestMultiplexProfileScope:

    def test_secondary_profile_uses_its_own_slug_and_never_borrows_default(
        self, multiplex_scope, default_profile_env, monkeypatch
    ):
        """Bridge spawn, env-enablement and the register() hint all resolve
        the secondary profile's own RAFT_PROFILE; with none of its own the
        profile fails closed (bridge not spawned, not auto-enabled)."""
        import plugins.platforms.raft.adapter as raft_mod

        monkeypatch.setattr(raft_mod.shutil, "which", lambda name: "/usr/bin/raft")
        spawned = []
        monkeypatch.setattr(
            raft_mod, "spawn_owned",
            lambda cmd, **kwargs: spawned.append(cmd) or SimpleNamespace(pid=1),
        )

        multiplex_scope({"RAFT_PROFILE": "secondary-profile-slug"})
        _make_adapter()._spawn_bridge(9999)
        assert spawned[-1][:3] == ["/usr/bin/raft", "--profile", "secondary-profile-slug"]
        assert _env_enablement() == {"enabled": True}
        ctx = _FakeCtx()
        register(ctx)
        assert "--profile secondary-profile-slug" in ctx.platform_kwargs["platform_hint"]
        assert "default-profile-slug" not in ctx.platform_kwargs["platform_hint"]

        spawned.clear()
        multiplex_scope({})
        _make_adapter()._spawn_bridge(9999)
        assert spawned == []
        assert _env_enablement() is None

    def test_default_profile_unscoped_keeps_env_precedence(
        self, monkeypatch, default_profile_env
    ):
        """Multiplex ON but no scope (the DEFAULT profile constructs
        unscoped): env is its own bridge output and still wins."""
        import plugins.platforms.raft.adapter as raft_mod
        from agent.secret_scope import set_multiplex_active

        monkeypatch.setenv("RAFT_EXPECTED_AGENT_ID", "default-agent-id")
        monkeypatch.setenv("RAFT_HOME", "/tmp/default-raft-home")
        monkeypatch.setattr(raft_mod.shutil, "which", lambda name: "/usr/bin/raft")
        captured = []
        monkeypatch.setattr(
            raft_mod, "spawn_owned",
            lambda cmd, **kwargs: captured.append((cmd, kwargs["env"])) or SimpleNamespace(pid=1),
        )

        set_multiplex_active(True)
        try:
            assert _env_enablement() == {"enabled": True}
            ctx = _FakeCtx()
            register(ctx)
            assert "--profile default-profile-slug" in ctx.platform_kwargs["platform_hint"]
            _make_adapter()._spawn_bridge(9999)
            assert captured[-1][1]["RAFT_PROFILE"] == "default-profile-slug"
            assert captured[-1][1]["RAFT_EXPECTED_AGENT_ID"] == "default-agent-id"
            assert captured[-1][1]["RAFT_HOME"] == "/tmp/default-raft-home"
        finally:
            set_multiplex_active(False)

    def test_secondary_profile_bridge_env_isolates_expected_agent_id_and_raft_vars(
        self, multiplex_scope, default_profile_env, monkeypatch, caplog
    ):
        """Secondary multiplex profile gets its own RAFT_EXPECTED_AGENT_ID (and
        scoped Raft/Slock dirs), and never inherits the launch profile's values
        from os.environ (#161540)."""
        import logging
        import plugins.platforms.raft.adapter as raft_mod

        monkeypatch.setenv("RAFT_EXPECTED_AGENT_ID", "default-agent-id")
        monkeypatch.setenv("RAFT_HOME", "/tmp/default-raft-home")
        monkeypatch.setenv("RAFT_PROFILE_DIR", "/tmp/default-raft-profiles")
        monkeypatch.setenv("RAFT_AGENT_BRIDGE_STATE_DIR", "/tmp/default-raft-state")
        monkeypatch.setenv("SLOCK_PROFILE", "default-slock-profile")
        monkeypatch.setenv("SLOCK_HOME", "/tmp/default-slock-home")
        monkeypatch.setenv("SLOCK_PROFILE_DIR", "/tmp/default-slock-profiles")
        monkeypatch.setattr(raft_mod.shutil, "which", lambda name: "/usr/bin/raft")

        envs = []
        monkeypatch.setattr(
            raft_mod, "spawn_owned",
            lambda cmd, **kwargs: envs.append(kwargs["env"]) or SimpleNamespace(pid=1),
        )

        # Secondary declares its own RAFT_EXPECTED_AGENT_ID and state dir:
        # both arrive, and none of the launch profile's RAFT_*/SLOCK_* leak.
        multiplex_scope({
            "RAFT_PROFILE": "secondary-profile-slug",
            "RAFT_EXPECTED_AGENT_ID": "secondary-agent-id",
            "RAFT_AGENT_BRIDGE_STATE_DIR": "/tmp/secondary-raft-state",
        })
        with caplog.at_level(logging.WARNING, logger="plugins.platforms.raft.adapter"):
            _make_adapter()._spawn_bridge(9999)
        child_env = envs[-1]
        assert child_env["RAFT_PROFILE"] == "secondary-profile-slug"
        assert child_env["RAFT_EXPECTED_AGENT_ID"] == "secondary-agent-id"
        assert child_env["RAFT_AGENT_BRIDGE_STATE_DIR"] == "/tmp/secondary-raft-state"
        assert child_env["RAFT_CHANNEL_TOKEN"] == "bridge-secret"
        for leaked in ("RAFT_HOME", "RAFT_PROFILE_DIR", "SLOCK_PROFILE", "SLOCK_HOME", "SLOCK_PROFILE_DIR"):
            assert leaked not in child_env
        assert "RAFT_EXPECTED_AGENT_ID" not in caplog.text

        # Secondary omits RAFT_EXPECTED_AGENT_ID: launch profile's ID is stripped
        # (never inherited), bridge still spawns, and a clear warning is logged.
        caplog.clear()
        multiplex_scope({"RAFT_PROFILE": "secondary-profile-slug"})
        with caplog.at_level(logging.WARNING, logger="plugins.platforms.raft.adapter"):
            _make_adapter()._spawn_bridge(9999)
        child_env = envs[-1]
        assert child_env["RAFT_PROFILE"] == "secondary-profile-slug"
        assert "RAFT_EXPECTED_AGENT_ID" not in child_env
        assert "SLOCK_PROFILE" not in child_env
        assert "RAFT_EXPECTED_AGENT_ID" in caplog.text

    @pytest.mark.platforms("posix")
    def test_real_bridge_subprocess_sees_only_secondary_profile_env(
        self, tmp_path, monkeypatch
    ):
        """E2E with two real profile .env files, build_profile_secret_scope, and
        a real child executable spawned through spawn_owned (#161540)."""
        import shlex
        import sys
        import plugins.platforms.raft.adapter as raft_mod
        from agent.secret_scope import (
            build_profile_secret_scope,
            reset_secret_scope,
            set_multiplex_active,
            set_secret_scope,
        )

        default_home = tmp_path / "default"
        secondary_home = tmp_path / "profiles" / "code-review"
        default_home.mkdir(parents=True)
        secondary_home.mkdir(parents=True)
        (default_home / ".env").write_text(
            "RAFT_PROFILE=agent-a\nRAFT_EXPECTED_AGENT_ID=id-a\n", encoding="utf-8"
        )
        (secondary_home / ".env").write_text(
            "RAFT_PROFILE=agent-b\nRAFT_EXPECTED_AGENT_ID=id-b\n", encoding="utf-8"
        )

        monkeypatch.setenv("HERMES_HOME", str(default_home))
        monkeypatch.setenv("RAFT_PROFILE", "agent-a")
        monkeypatch.setenv("RAFT_EXPECTED_AGENT_ID", "id-a")
        monkeypatch.setenv("SLOCK_PROFILE", "agent-a")

        out = tmp_path / "seen.json"
        probe = tmp_path / "fake-raft"
        probe_body = (
            "import json, os; "
            "keys = ['RAFT_PROFILE', 'RAFT_EXPECTED_AGENT_ID', 'RAFT_CHANNEL_TOKEN', 'SLOCK_PROFILE']; "
            f"open({str(out)!r}, 'w', encoding='utf-8').write(json.dumps({{k: os.environ.get(k) for k in keys}}))"
        )
        probe.write_text(
            f"#!/bin/sh\nexec {shlex.quote(sys.executable)} -c {shlex.quote(probe_body)}\n",
            encoding="utf-8",
        )
        probe.chmod(0o755)
        monkeypatch.setattr(raft_mod.shutil, "which", lambda name: str(probe))

        scope = build_profile_secret_scope(secondary_home)
        set_multiplex_active(True)
        token = set_secret_scope(scope)
        adapter = _make_adapter()
        try:
            adapter._spawn_bridge(9999)
            assert adapter._bridge_process is not None
            adapter._bridge_process.wait(timeout=30)
        finally:
            adapter._stop_bridge()
            reset_secret_scope(token)
            set_multiplex_active(False)

        seen = json.loads(out.read_text(encoding="utf-8"))
        assert seen == {
            "RAFT_PROFILE": "agent-b",
            "RAFT_EXPECTED_AGENT_ID": "id-b",
            "RAFT_CHANNEL_TOKEN": "bridge-secret",
            "SLOCK_PROFILE": None,
        }

    def test_launch_profile_scoped_keeps_process_only_raft_and_slock_env(
        self, tmp_path, monkeypatch
    ):
        """Primary hot-reconcile runs inside launch_profile_scope_if_multiplexed(),
        where _profile_scoped() is True for the launch profile itself. Process-only
        Raft/Slock settings (like SLOCK_BRIDGE_WAKE_STREAM_IDLE_TIMEOUT_MS) must
        survive while the launch profile's own .env values still apply."""
        import plugins.platforms.raft.adapter as raft_mod
        from agent.secret_scope import set_multiplex_active
        from tui_gateway.launch_profile_policy import launch_profile_scope_if_multiplexed

        launch_home = tmp_path / "default"
        launch_home.mkdir()
        (launch_home / ".env").write_text(
            "RAFT_PROFILE=default-profile-slug\nRAFT_EXPECTED_AGENT_ID=default-agent-id\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("HERMES_HOME", str(launch_home))
        monkeypatch.setenv("RAFT_PROFILE", "default-profile-slug")
        monkeypatch.setenv("RAFT_EXPECTED_AGENT_ID", "old-own-id")
        monkeypatch.setenv("RAFT_PROFILE_DIR", "/tmp/raft-dir-with-space ")
        monkeypatch.setenv("SLOCK_BRIDGE_WAKE_STREAM_IDLE_TIMEOUT_MS", "45000")
        monkeypatch.setattr(raft_mod.shutil, "which", lambda name: "/usr/bin/raft")

        envs = []
        monkeypatch.setattr(
            raft_mod, "spawn_owned",
            lambda cmd, **kwargs: envs.append(kwargs["env"]) or SimpleNamespace(pid=1),
        )

        set_multiplex_active(True)
        try:
            with launch_profile_scope_if_multiplexed():
                _make_adapter()._spawn_bridge(9999)
            child_env = envs[-1]
            assert child_env["RAFT_PROFILE"] == "default-profile-slug"
            assert child_env["RAFT_EXPECTED_AGENT_ID"] == "default-agent-id"
            assert child_env["RAFT_PROFILE_DIR"] == "/tmp/raft-dir-with-space "
            assert child_env["SLOCK_BRIDGE_WAKE_STREAM_IDLE_TIMEOUT_MS"] == "45000"

            # An explicit empty value in the launch .env overrides the older process env value
            # and must clear the key rather than leaving the stale boot-time ID in child env.
            (launch_home / ".env").write_text(
                'RAFT_PROFILE=default-profile-slug\nRAFT_EXPECTED_AGENT_ID=""\n',
                encoding="utf-8",
            )
            with launch_profile_scope_if_multiplexed():
                _make_adapter()._spawn_bridge(9999)
            cleared_env = envs[-1]
            assert "RAFT_EXPECTED_AGENT_ID" not in cleared_env
            assert cleared_env["RAFT_PROFILE_DIR"] == "/tmp/raft-dir-with-space "
            assert cleared_env["SLOCK_BRIDGE_WAKE_STREAM_IDLE_TIMEOUT_MS"] == "45000"
        finally:
            set_multiplex_active(False)

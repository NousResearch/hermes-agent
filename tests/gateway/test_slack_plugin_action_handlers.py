"""Tests for plugin-registered Slack Block Kit action handlers.

Covers:
* ``PluginContext.register_slack_action_handler`` validation + queuing
* ``PluginManager.get_slack_action_handlers`` accessor
* ``SlackAdapter.connect`` wiring those handlers into the AsyncApp
* Defensive wrapping: a plugin handler that raises does NOT take down
  the gateway and Slack still gets an ack.
* Clicks from users outside the gateway's allowlist are acked but never
  reach the plugin callback (same gate as the built-in buttons).
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Ensure the repo root is importable when this test runs directly
# ---------------------------------------------------------------------------
_repo = str(Path(__file__).resolve().parents[2])
if _repo not in sys.path:
    sys.path.insert(0, _repo)


# ---------------------------------------------------------------------------
# Mock slack-bolt so SlackAdapter can be imported even without the package
# ---------------------------------------------------------------------------

def _ensure_slack_mock() -> None:
    if "slack_bolt" in sys.modules and hasattr(sys.modules["slack_bolt"], "__file__"):
        return
    slack_bolt = MagicMock()
    slack_bolt.async_app.AsyncApp = MagicMock
    slack_bolt.adapter.socket_mode.async_handler.AsyncSocketModeHandler = MagicMock

    slack_sdk = MagicMock()
    slack_sdk.web.async_client.AsyncWebClient = MagicMock

    for name, mod in [
        ("slack_bolt", slack_bolt),
        ("slack_bolt.async_app", slack_bolt.async_app),
        ("slack_bolt.adapter", slack_bolt.adapter),
        ("slack_bolt.adapter.socket_mode", slack_bolt.adapter.socket_mode),
        ("slack_bolt.adapter.socket_mode.async_handler",
         slack_bolt.adapter.socket_mode.async_handler),
        ("slack_sdk", slack_sdk),
        ("slack_sdk.web", slack_sdk.web),
        ("slack_sdk.web.async_client", slack_sdk.web.async_client),
    ]:
        sys.modules.setdefault(name, mod)


_ensure_slack_mock()

import plugins.platforms.slack.adapter as _slack_mod
_slack_mod.SLACK_AVAILABLE = True

from gateway.config import PlatformConfig
from plugins.platforms.slack.adapter import SlackAdapter

from hermes_cli.plugins import (
    PluginContext,
    PluginManager,
    PluginManifest,
)


# ---------------------------------------------------------------------------
# PluginContext.register_slack_action_handler — input validation + queuing
# ---------------------------------------------------------------------------

def _make_ctx(name: str = "test_plugin") -> tuple[PluginManager, PluginContext]:
    """Build a fresh PluginManager + PluginContext bound to it."""
    mgr = PluginManager()
    manifest = PluginManifest(
        name=name,
        version="0.1.0",
        description="test",
    )
    ctx = PluginContext(manifest=manifest, manager=mgr)
    return mgr, ctx


class TestRegisterSlackActionHandlerAPI:
    """Behaviour of ctx.register_slack_action_handler()."""

    def test_regex_action_id_is_accepted(self):
        """slack_bolt accepts re.Pattern matchers — so should the plugin API."""
        import re as _re
        mgr, ctx = _make_ctx()

        async def cb(ack, body, action):  # pragma: no cover
            await ack()

        pat = _re.compile(r"^inbox_sweep_.*$")
        ctx.register_slack_action_handler(pat, cb)
        handlers = mgr.get_slack_action_handlers()
        assert handlers[0][0] is pat

# ---------------------------------------------------------------------------
# SlackAdapter.connect wires plugin-registered handlers into AsyncApp
# ---------------------------------------------------------------------------


class TestSlackAdapterPluginActionWiring:
    """connect() must register plugin-supplied action handlers on AsyncApp."""


    def test_plugin_loader_failure_does_not_break_connect(self):
        """If get_plugin_manager() blows up, connect() must still succeed.

        Defensive belt-and-suspenders: the gateway should not refuse to
        start because the plugin layer is unhealthy.
        """
        config = PlatformConfig(enabled=True, token="xoxb-fake")
        adapter = SlackAdapter(config)

        registered_actions: list = []

        def mock_action(action_id):
            def decorator(fn):
                registered_actions.append((action_id, fn))
                return fn
            return decorator

        def _noop(_):
            def decorator(fn): return fn
            return decorator

        mock_app = MagicMock()
        mock_app.event = _noop
        mock_app.command = _noop
        mock_app.action = mock_action
        mock_app.client = AsyncMock()

        mock_web_client = AsyncMock()
        mock_web_client.auth_test = AsyncMock(return_value={
            "user_id": "U_BOT",
            "user": "testbot",
            "team_id": "T_FAKE",
            "team": "FakeTeam",
        })

        with patch.object(_slack_mod, "AsyncApp", return_value=mock_app), \
             patch.object(_slack_mod, "AsyncWebClient", return_value=mock_web_client), \
             patch.object(_slack_mod, "AsyncSocketModeHandler", return_value=MagicMock()), \
             patch.dict(os.environ, {"SLACK_APP_TOKEN": "xapp-fake"}), \
             patch("gateway.status.acquire_scoped_lock", return_value=(True, None)), \
             patch("gateway.status_scoped_locks.release_scoped_lock"), \
             patch("hermes_cli.plugins.get_plugin_manager",
                   side_effect=RuntimeError("plugins broken")), \
             patch("asyncio.create_task"):
            result = asyncio.run(adapter.connect())

        assert result is True
        # Built-ins still wired even when plugin loader failed.
        action_ids = [aid for aid, _cb in registered_actions]
        assert "hermes_approve_once" in action_ids


# ---------------------------------------------------------------------------
# The wrapper applies the same clicker allowlist as the built-in buttons
# ---------------------------------------------------------------------------


def _wired_plugin_wrapper(adapter: SlackAdapter, cb):
    """Wire ``cb`` through the adapter's real plugin-action path; return the Bolt listener."""
    adapter._app = MagicMock()
    mgr, ctx = _make_ctx("clicks_plugin")
    ctx.register_slack_action_handler("plugin_btn", cb)
    with patch("hermes_cli.plugins.get_plugin_manager", return_value=mgr):
        adapter._register_plugin_action_handlers()
    adapter._app.action.assert_called_once_with("plugin_btn")
    return adapter._app.action.return_value.call_args.args[0]


def _click(user_id: str) -> tuple[dict, dict]:
    body = {"user": {"id": user_id, "name": "clicker"}, "channel": {"id": "C_ROOM"},
            "team": {"id": "T_FAKE"}, "message": {"ts": "1.0"}}
    return body, {"action_id": "plugin_btn", "value": "v-1"}


class TestPluginActionClickerAuthorization:
    """A plugin callback runs only for clickers the gateway's allowlist admits."""

    @pytest.mark.parametrize("user_id", ["U_OUTSIDER", ""])
    def test_clicker_outside_allowlist_is_acked_but_never_reaches_plugin(self, user_id):
        adapter = SlackAdapter(PlatformConfig(enabled=True, token="xoxb-fake"))
        adapter.set_authorization_check(lambda uid, _chat_type, _chat_id: uid == "U_OK")
        calls: list = []

        async def cb(ack, body, action):
            calls.append((body, action))
            await ack()

        wrapped = _wired_plugin_wrapper(adapter, cb)
        ack = AsyncMock()
        asyncio.run(wrapped(ack, *_click(user_id)))
        assert calls == []
        ack.assert_awaited_once_with()

    def test_allowlisted_clicker_reaches_plugin_with_original_body_and_action(self):
        adapter = SlackAdapter(PlatformConfig(enabled=True, token="xoxb-fake"))
        seen: list = []
        adapter.set_authorization_check(
            lambda uid, chat_type, chat_id: seen.append((uid, chat_type, chat_id)) or uid == "U_OK")
        calls: list = []

        async def cb(ack, body, action):
            calls.append((body, action))
            await ack("from plugin")

        wrapped = _wired_plugin_wrapper(adapter, cb)
        ack = AsyncMock()
        body, action = _click("U_OK")
        asyncio.run(wrapped(ack, body, action))
        [(received_body, received_action)] = calls
        assert received_body is body
        assert received_action is action
        assert seen == [("U_OK", "group", "C_ROOM")]
        ack.assert_awaited_once_with("from plugin")

    def test_env_allowlist_gates_plugin_clicks_without_a_gateway(self, monkeypatch):
        monkeypatch.setenv("SLACK_ALLOWED_USERS", "U_OK")
        adapter = SlackAdapter(PlatformConfig(enabled=True, token="xoxb-fake"))
        calls: list = []

        async def cb(ack, body, action):
            calls.append(body["user"]["id"])

        wrapped = _wired_plugin_wrapper(adapter, cb)
        for uid in ("U_OUTSIDER", "U_OK"):
            asyncio.run(wrapped(AsyncMock(), *_click(uid)))
        assert calls == ["U_OK"]

    def test_null_body_fields_do_not_break_the_gate(self):
        """``user: null`` is refused and acked; ``message``/``channel: null`` still dispatch."""
        adapter = SlackAdapter(PlatformConfig(enabled=True, token="xoxb-fake"))
        adapter.set_authorization_check(lambda uid, _chat_type, _chat_id: uid == "U_OK")
        calls: list = []

        async def cb(ack, body, action):
            calls.append((body.get("user") or {}).get("id"))

        wrapped = _wired_plugin_wrapper(adapter, cb)
        refused_ack = AsyncMock()
        asyncio.run(wrapped(refused_ack, {"user": None}, {"action_id": "plugin_btn"}))
        assert calls == []
        refused_ack.assert_awaited_once_with()
        asyncio.run(wrapped(AsyncMock(), {"user": {"id": "U_OK"}, "message": None, "channel": None},
                            {"action_id": "plugin_btn"}))
        assert calls == ["U_OK"]

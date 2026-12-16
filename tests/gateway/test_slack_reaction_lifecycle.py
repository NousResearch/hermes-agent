"""Tests for configurable Slack lifecycle reaction emoji (ack/done/failed)."""

import importlib
import sys
from importlib.machinery import PathFinder
from types import ModuleType
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import PlatformConfig


def _load_installed_package(name):
    """Load a real installed package even if another test left a module mock."""
    if PathFinder.find_spec(name) is None:
        return None

    prefix = f"{name}."
    displaced = {
        module_name: sys.modules.pop(module_name)
        for module_name in tuple(sys.modules)
        if (module_name == name or module_name.startswith(prefix))
        and not isinstance(sys.modules[module_name], ModuleType)
    }
    try:
        return importlib.import_module(name)
    except ImportError:
        sys.modules.update(displaced)
        return None


def _ensure_slack_mock():
    """Install mocks only for Slack dependencies that are actually unavailable."""
    if _load_installed_package("slack_bolt") is None:
        slack_bolt = MagicMock()
        slack_bolt.async_app.AsyncApp = MagicMock
        slack_bolt.adapter.socket_mode.async_handler.AsyncSocketModeHandler = MagicMock
        for name, mod in [
            ("slack_bolt", slack_bolt),
            ("slack_bolt.async_app", slack_bolt.async_app),
            ("slack_bolt.adapter", slack_bolt.adapter),
            ("slack_bolt.adapter.socket_mode", slack_bolt.adapter.socket_mode),
            (
                "slack_bolt.adapter.socket_mode.async_handler",
                slack_bolt.adapter.socket_mode.async_handler,
            ),
        ]:
            sys.modules.setdefault(name, mod)

    if _load_installed_package("slack_sdk") is None:
        slack_sdk = MagicMock()
        slack_sdk.web.async_client.AsyncWebClient = MagicMock
        for name, mod in [
            ("slack_sdk", slack_sdk),
            ("slack_sdk.web", slack_sdk.web),
            ("slack_sdk.web.async_client", slack_sdk.web.async_client),
        ]:
            sys.modules.setdefault(name, mod)

    aiohttp_module = _load_installed_package("aiohttp") or MagicMock()
    sys.modules.setdefault("aiohttp", aiohttp_module)


_ensure_slack_mock()

import plugins.platforms.slack.adapter as _slack_mod

_slack_mod.SLACK_AVAILABLE = True

from plugins.platforms.slack.adapter import SlackAdapter


@pytest.fixture(autouse=True)
def _pin_legacy_assistant_threads_api():
    """Keep the SDK capability probe on the legacy assistant.threads API."""
    prev = _slack_mod._AGENT_SESSIONS_SUPPORTED
    _slack_mod._AGENT_SESSIONS_SUPPORTED = False
    yield
    _slack_mod._AGENT_SESSIONS_SUPPORTED = prev


@pytest.fixture()
def adapter():
    config = PlatformConfig(enabled=True, token="***")
    a = SlackAdapter(config)
    a._app = MagicMock()
    a._app.client = AsyncMock()
    a._app.client.users_info = AsyncMock(
        return_value={
            "user": {
                "is_bot": False,
                "profile": {"display_name": "Test User"},
                "real_name": "Test User",
            }
        }
    )
    a._bot_user_id = "U_BOT"
    a._running = True
    a.handle_message = AsyncMock()
    return a


@pytest.mark.asyncio
async def test_lifecycle_emoji_is_configurable(adapter):
    """extra.reaction_{ack,done,failed}_emoji overrides the defaults; "" drops a step."""
    adapter.config.extra = {
        "reaction_ack_emoji": ":hourglass_flowing_sand:",
        "reaction_done_emoji": "tada",
        "reaction_failed_emoji": "",
    }
    assert adapter._reaction_emoji("ack") == "hourglass_flowing_sand"
    assert adapter._reaction_emoji("done") == "tada"
    assert adapter._reaction_emoji("failed") == ""


@pytest.mark.asyncio
async def test_missing_reactions_write_scope_warns_once(adapter, caplog):
    """A rejected reaction (missing reactions:write) must surface once, not vanish in debug."""
    from gateway.platforms.event import MessageEvent, MessageType, ProcessingOutcome
    from gateway.platforms.base import SessionSource
    from gateway.config import Platform

    err = Exception(
        "The request to the Slack API failed. The server responded with: "
        "{'ok': False, 'error': 'missing_scope'}")
    adapter._app.client.reactions_add = AsyncMock(side_effect=err)
    source = SessionSource(
        platform=Platform.SLACK, chat_id="C123", chat_type="dm", user_id="U_USER")
    msg_event = MessageEvent(
        text="hello", message_type=MessageType.TEXT, source=source,
        message_id="1234567890.000001")
    adapter._track_reacting_message("", "1234567890.000001")

    with caplog.at_level("WARNING"):
        await adapter.on_processing_start(msg_event)
        adapter._track_reacting_message("", "1234567890.000001")
        await adapter.on_processing_start(msg_event)

    warnings = [r for r in caplog.records if "reactions:write" in r.getMessage()]
    assert len(warnings) == 1
    assert adapter._reaction_scope_warned is True

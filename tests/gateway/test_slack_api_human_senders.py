"""Tests for the Slack ``api_human_users`` allowlist.

A message posted through the Web API with a *user* token (``xoxp-``) is
authored by a real person, but it arrives with the posting ``app_id`` and no
``client_msg_id`` — the #35777 app/bot signature — so
``_event_declares_bot_sender`` drops it. ``platforms.slack.extra.api_human_users``
allowlists those *users* (never apps: an app's own ``xoxb`` bot posts carry
the same user+app_id shape).
"""

import sys
from unittest.mock import MagicMock

import pytest


# Mock slack-bolt / slack-sdk the same way test_slack_mention.py does.
def _ensure_slack_mock():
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
        (
            "slack_bolt.adapter.socket_mode.async_handler",
            slack_bolt.adapter.socket_mode.async_handler,
        ),
        ("slack_sdk", slack_sdk),
        ("slack_sdk.web", slack_sdk.web),
        ("slack_sdk.web.async_client", slack_sdk.web.async_client),
    ]:
        sys.modules.setdefault(name, mod)


_ensure_slack_mock()

import plugins.platforms.slack.adapter as _slack_mod

_slack_mod.SLACK_AVAILABLE = True

from plugins.platforms.slack.adapter import SlackAdapter

from gateway.config import Platform, PlatformConfig


HUMAN_ID = "U_human"


def _make_adapter(extra=None):
    adapter = object.__new__(SlackAdapter)
    adapter.platform = Platform.SLACK
    adapter.config = PlatformConfig(enabled=True, extra=dict(extra or {}))
    return adapter


def _api_post(**overrides):
    """A user-token chat.postMessage as delivered over Socket Mode:
    real ``user``, app_id stamp, no ``client_msg_id``."""
    event = {"type": "message", "user": HUMAN_ID, "app_id": "A_frontend", "text": "hi"}
    event.update(overrides)
    return event


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("SLACK_API_HUMAN_USERS", raising=False)


def test_api_post_is_bot_by_default():
    assert _make_adapter()._event_declares_bot_sender(_api_post()) is True


def test_allowlisted_user_api_post_is_human():
    adapter = _make_adapter({"api_human_users": ["U_other", HUMAN_ID]})
    assert adapter._event_declares_bot_sender(_api_post()) is False
    # Same predicate everywhere: no other user, and no user-less app post, rides it.
    assert adapter._event_declares_bot_sender(_api_post(user="U_stranger")) is True
    assert adapter._event_declares_bot_sender({"app_id": "A_frontend", "text": "hi"}) is True


def test_subtype_bot_message_wins_over_allowlist():
    """Classic ``bot_message`` posts stay bots even if their ``user`` is listed."""
    adapter = _make_adapter({"api_human_users": HUMAN_ID})
    assert adapter._event_declares_bot_sender(_api_post(subtype="bot_message")) is True
    assert adapter._event_declares_bot_sender(
        _api_post(user_profile={"is_bot": True})) is True


def _app_with_bot_user_post(**overrides):
    return _api_post(bot_id="B_app", bot_profile={"id": "B_app", "app_id": "A_frontend"}, **overrides)


def test_listed_user_token_post_from_app_with_bot_user_is_human():
    adapter = _make_adapter({"api_human_users": [HUMAN_ID]})
    assert adapter._event_declares_bot_sender(_app_with_bot_user_post()) is False


def test_own_bot_user_stays_bot_even_if_listed():
    """Copying the gateway's own bot user id into the list must not make it answer itself."""
    adapter = _make_adapter({"api_human_users": [HUMAN_ID, "U_BOT", "U_BOT_T2"]})
    adapter._bot_user_id = "U_BOT"
    adapter._team_bot_user_ids = {"T2": "U_BOT_T2"}
    for own in ("U_BOT", "U_BOT_T2"):
        assert adapter._event_declares_bot_sender(_app_with_bot_user_post(user=own)) is True
        assert adapter._event_declares_bot_sender(_api_post(user=own)) is True
    assert adapter._event_declares_bot_sender(_app_with_bot_user_post()) is False


def test_unlisted_user_post_from_app_with_bot_user_is_still_bot():
    adapter = _make_adapter({"api_human_users": [HUMAN_ID]})
    assert adapter._event_declares_bot_sender(_app_with_bot_user_post(user="U_stranger")) is True
    # Classic bot post (no ``user``) is unaffected by the list.
    assert adapter._event_declares_bot_sender(
        {"bot_id": "B_app", "app_id": "A_frontend", "text": "hi"}) is True

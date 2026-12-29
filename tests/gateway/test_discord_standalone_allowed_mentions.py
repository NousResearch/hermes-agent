"""The out-of-process Discord sender must carry the live client's ``allowed_mentions`` policy.

``_standalone_send`` (cron, ``hermes send`` / ``send_message``) POSTs to the REST API with no
``allowed_mentions`` key, and Discord then parses every mention in the body — so a message that
happens to contain ``@everyone`` pings the whole server even though the gateway path would have
blocked it via ``_build_allowed_mentions``. Driven through ``_standalone_send`` against the
Discord stand-in, which records the JSON body (and multipart ``payload_json``) of every POST.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from plugins.platforms.discord import adapter as discord_adapter
from tests.fakes.platforms.discord_standin import TOKEN, DiscordStandin

_SAFE_DEFAULT = {"parse": ["users"], "replied_user": True}

_ENV_VARS = (
    "DISCORD_ALLOW_MENTION_EVERYONE",
    "DISCORD_ALLOW_MENTION_ROLES",
    "DISCORD_ALLOW_MENTION_USERS",
    "DISCORD_ALLOW_MENTION_REPLIED_USER",
)


@pytest.fixture(autouse=True)
def _clean_mention_env(monkeypatch):
    # Env leakage from another test must never mask the default-policy assertion.
    for name in _ENV_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def standin(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    st = DiscordStandin().start()
    monkeypatch.setattr(discord_adapter, "_rest_url", lambda path: f"{st.api_base}/{path.lstrip('/')}")
    try:
        yield st
    finally:
        st.stop()


def _send(chat_id, message, media=(), *, caption=None, extra=None):
    pconfig = SimpleNamespace(token=TOKEN, extra=extra if extra is not None else {})
    return asyncio.run(discord_adapter._standalone_send(
        pconfig, chat_id, message, media_files=list(media), caption=caption))


def _params_of(standin, name):
    calls = [c for c in standin.calls_of(name) if not c.faulted]
    assert calls, f"no {name} POST reached the stand-in"
    return calls[0].params


def _image(tmp_path):
    path = tmp_path / "chart.png"
    path.write_bytes(b"\x89PNG chart bytes" * 8)
    return str(path), path.stat().st_size


def test_plain_rest_send_blocks_everyone_by_default(standin):
    channel = standin.add_text_channel("700000000000000101", "general")

    result = _send(channel["id"], "@everyone nightly report is up")

    assert result.get("success") is True, result
    assert _params_of(standin, "create_message")["allowed_mentions"] == _SAFE_DEFAULT


def test_forum_thread_starter_carries_the_policy(standin):
    forum = standin.add_text_channel("700000000000000102", "reports")
    forum["type"] = 15  # a forum post is a new thread whose starter is the message

    result = _send(forum["id"], "@everyone nightly report is up")

    assert result.get("success") is True, result
    starter = _params_of(standin, "start_thread")["message"]
    assert starter["allowed_mentions"] == _SAFE_DEFAULT


def test_media_caption_carries_the_policy(standin, tmp_path):
    channel = standin.add_text_channel("700000000000000103", "general")
    image, _size = _image(tmp_path)

    result = _send(channel["id"], "", [(image, False)], caption="@everyone chart")

    assert result.get("success") is True, result
    assert _params_of(standin, "create_message")["allowed_mentions"] == _SAFE_DEFAULT


def test_env_override_flows_to_the_rest_body(standin, monkeypatch):
    channel = standin.add_text_channel("700000000000000104", "general")
    monkeypatch.setenv("DISCORD_ALLOW_MENTION_EVERYONE", "true")

    result = _send(channel["id"], "@everyone opted in")

    assert result.get("success") is True, result
    assert _params_of(standin, "create_message")["allowed_mentions"] == {
        "parse": ["everyone", "users"], "replied_user": True}


def test_yaml_override_flows_to_the_rest_body(standin):
    channel = standin.add_text_channel("700000000000000105", "general")

    result = _send(channel["id"], "<@&42> on call", extra={"allow_mentions": {"roles": True, "users": False}})

    assert result.get("success") is True, result
    assert _params_of(standin, "create_message")["allowed_mentions"] == {"parse": ["roles"], "replied_user": True}


def test_caption_of_a_missing_file_carries_the_policy(standin, tmp_path):
    channel = standin.add_text_channel("700000000000000106", "general")

    result = _send(channel["id"], "", [(str(tmp_path / "gone.png"), False)], caption="@everyone chart")

    assert result.get("success") is True, result
    assert _params_of(standin, "create_message")["allowed_mentions"] == _SAFE_DEFAULT


def test_forum_starter_with_a_file_carries_the_policy(standin, tmp_path):
    forum = standin.add_text_channel("700000000000000107", "reports")
    forum["type"] = 15
    image, _size = _image(tmp_path)

    result = _send(forum["id"], "@everyone nightly report is up", [(image, False)])

    assert result.get("success") is True, result
    assert _params_of(standin, "start_thread")["message"]["allowed_mentions"] == _SAFE_DEFAULT

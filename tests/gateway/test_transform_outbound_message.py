"""``transform_outbound_message`` — display-only rewrite of a final reply (#156752).

``transform_llm_output`` runs *before* the assistant row is persisted, so anything it returns
becomes conversation and is replayed to the model on later turns. A presentation change (folding
detail behind a tap, a footer, de-emphasis) must not: this hook fires on the delivery path instead,
after persistence, and only the text handed to the platform adapter changes.

Pinned here: the wire text is the rewrite, the failure mode is fail-open, and the payload carries
the routing context a plugin needs to act per surface.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, EphemeralReply, SendResult
from gateway.platforms.base_delivery_ledger import transform_outbound_text
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionSource
from plugins.platforms.telegram.adapter import TelegramAdapter


def _make_adapter() -> TelegramAdapter:
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="t", extra={}))
    adapter._bot = AsyncMock()
    return adapter


def _event(platform="telegram", chat_type="dm"):
    return SimpleNamespace(source=SimpleNamespace(platform=platform, chat_type=chat_type, chat_id="42"))


def _hook(monkeypatch, fn):
    """Point the plugin dispatcher at *fn*, as a registered plugin would."""
    from hermes_cli import plugins

    calls: list[dict] = []

    def _invoke(name, **kwargs):
        calls.append({"name": name, **kwargs})
        return fn(**kwargs)

    monkeypatch.setattr(plugins, "invoke_hook", _invoke)
    return calls


def test_no_hook_leaves_the_reply_untouched(monkeypatch):
    calls = _hook(monkeypatch, lambda **kw: [])
    adapter = _make_adapter()

    assert transform_outbound_text(adapter, _event(), "sess", "ciao") == "ciao"
    assert calls[0]["name"] == "transform_outbound_message"


def test_rewrite_replaces_what_goes_out(monkeypatch):
    _hook(monkeypatch, lambda **kw: ["**> ripiegato||"])
    adapter = _make_adapter()

    assert transform_outbound_text(adapter, _event(), "sess", "testo originale") == "**> ripiegato||"


def test_first_non_empty_string_wins(monkeypatch):
    _hook(monkeypatch, lambda **kw: [None, "", 42, "primo", "secondo"])
    adapter = _make_adapter()

    assert transform_outbound_text(adapter, _event(), "sess", "x") == "primo"


def test_non_string_returns_are_ignored(monkeypatch):
    _hook(monkeypatch, lambda **kw: [None, {"handled": True}, 7])
    adapter = _make_adapter()

    assert transform_outbound_text(adapter, _event(), "sess", "x") == "x"


def test_raising_hook_is_fail_open(monkeypatch):
    def boom(**kw):
        raise RuntimeError("plugin esploso")

    _hook(monkeypatch, boom)
    adapter = _make_adapter()

    assert transform_outbound_text(adapter, _event(), "sess", "risposta") == "risposta"


def test_empty_reply_short_circuits_before_the_hook(monkeypatch):
    calls = _hook(monkeypatch, lambda **kw: ["non dovrebbe accadere"])
    adapter = _make_adapter()

    assert transform_outbound_text(adapter, _event(), "sess", "") == ""
    assert calls == []


def test_payload_carries_the_routing_context(monkeypatch):
    calls = _hook(monkeypatch, lambda **kw: [])
    adapter = _make_adapter()

    transform_outbound_text(adapter, _event(platform="telegram", chat_type="forum"), "sess-key", "ciao")

    payload = calls[0]
    assert payload["text"] == "ciao"
    assert payload["platform"] == "telegram"
    assert payload["chat_type"] == "forum"
    assert payload["session_id"] == "sess-key"


def test_missing_source_degrades_to_empty_context(monkeypatch):
    calls = _hook(monkeypatch, lambda **kw: [])
    adapter = _make_adapter()

    transform_outbound_text(adapter, SimpleNamespace(), "s", "ciao")

    assert calls[0]["platform"] == ""
    assert calls[0]["chat_type"] == ""


@pytest.mark.asyncio
async def test_send_final_text_delivers_the_rewrite(monkeypatch):
    _hook(monkeypatch, lambda **kw: ["**> ripiegato||"])
    adapter = _make_adapter()
    sent = {}

    async def _capture(event, session_key, text_content, metadata, **kwargs):
        sent["text"] = text_content
        return MagicMock(success=True, message_id="1"), adapter

    adapter.send_final_ledgered = _capture

    await adapter._send_final_text(_event(), "sess", "testo lungo originale", {},
                                   is_ephemeral_response=False, ephemeral_ttl=0,
                                   record_delivery=lambda *_: None)

    assert sent["text"] == "**> ripiegato||"


class _CaptureAdapter(BasePlatformAdapter):
    """Minimo indispensabile: send() cattura, delete_message esiste (TTL onorabile)."""

    async def connect(self, *, is_reconnect: bool = False):
        pass

    async def disconnect(self):
        pass

    async def send(self, chat_id, content="", **kwargs):
        return SendResult(success=True, message_id="m-1")

    async def get_chat_info(self, chat_id):
        return {}

    async def delete_message(self, chat_id, message_id):
        return True


@pytest.mark.asyncio
async def test_ephemeral_command_reply_is_rewritten_too(monkeypatch):
    """A slash-command handler returns ``EphemeralReply`` and still meets the hook.

    Answers the scope question on #158902: the ``/new`` / ``/reset`` notice from
    ``gateway/slash_commands_session.py`` is not a special delivery lane. The command
    handlers run inside the message handler, their return value is what
    ``_process_message_in_task`` unwraps, and the send goes through ``_send_final_text``
    like any final reply — so the hook already covers command replies as they are, with
    no extra payload field.
    """
    _hook(monkeypatch, lambda **kw: ["Nuova sessione · modello X"])
    adapter = _CaptureAdapter(PlatformConfig(enabled=True, token="t"), Platform.TELEGRAM)
    adapter._send_with_retry = AsyncMock(return_value=SendResult(success=True, message_id="sent-1"))

    async def _handler(evt):
        return EphemeralReply("Sessione resettata.", ttl_seconds=0)

    adapter.set_message_handler(_handler)
    event = MessageEvent(
        text="/new",
        message_id="msg-1",
        source=SessionSource(platform=Platform.TELEGRAM, chat_id="42", user_id="u-1"),
        message_type=MessageType.TEXT,
    )
    with patch.object(adapter, "_keep_typing", new=AsyncMock()):
        await adapter._process_message_background(event, "agent:main:telegram:private:42")
        for _ in range(10):
            await asyncio.sleep(0)

    adapter._send_with_retry.assert_called_once()
    assert adapter._send_with_retry.call_args.kwargs["content"] == "Nuova sessione · modello X"

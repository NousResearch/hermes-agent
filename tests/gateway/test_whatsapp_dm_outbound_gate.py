"""WhatsApp's outbound DM policy: no AI replies in personal chats.

Two halves of one gate:
  * the gateway refuses a personal chat BEFORE the delivery obligation is recorded, so a
    refused send leaves no ledger row for the redelivery sweep to act on;
  * the bridge's own refusal keeps its ``permanent`` marker across the adapter, so a
    refusal that reaches the bridge is settled instead of retried.

The policy is off by default: an unconfigured gateway sends exactly what it sent before.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import Platform
from gateway.dead_targets import refused_for_good
from gateway.platforms.base import SendResult
from gateway.platforms.base_delivery_ledger import ledger_bracket
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource
from tests.gateway.test_whatsapp_formatting import _AsyncCM, _make_adapter

_POLICY_ENV = (
    "WHATSAPP_DM_OUTBOUND_POLICY",
    "WHATSAPP_DM_OUTBOUND_EXCEPTIONS",
    "WHATSAPP_POLICY_FILE",
)

_DM_CHAT = "123456789@lid"
_OTHER_DM_CHAT = "999999999@lid"
_GROUP_CHAT = "120363000000000000@g.us"


@pytest.fixture(autouse=True)
def _no_policy(monkeypatch):
    """Every test states its own policy; none inherits one from the environment."""
    for name in _POLICY_ENV:
        monkeypatch.delenv(name, raising=False)


def _source(chat_id: str) -> SessionSource:
    return SessionSource(platform=Platform.WHATSAPP, chat_id=chat_id)


def _event(chat_id: str) -> MessageEvent:
    return MessageEvent(text="hello", message_id="msg-1", source=_source(chat_id))


# --- the policy itself ---------------------------------------------------------

@pytest.mark.asyncio
async def test_a_personal_chat_is_denied_when_the_policy_says_so(monkeypatch):
    monkeypatch.setenv("WHATSAPP_DM_OUTBOUND_POLICY", "deny")
    adapter = _make_adapter()

    assert await adapter.outbound_policy_refusal(_source(_DM_CHAT))
    assert await adapter.outbound_policy_refusal(_source("123456789@s.whatsapp.net"))
    # A bare number is the same personal chat, in the other identity namespace.
    assert await adapter.outbound_policy_refusal(_source("123456789"))


@pytest.mark.asyncio
async def test_a_group_chat_is_not_denied(monkeypatch):
    monkeypatch.setenv("WHATSAPP_DM_OUTBOUND_POLICY", "deny")
    adapter = _make_adapter()

    assert await adapter.outbound_policy_refusal(_source(_GROUP_CHAT)) is None


@pytest.mark.asyncio
async def test_an_excepted_dm_is_not_denied(monkeypatch):
    monkeypatch.setenv("WHATSAPP_DM_OUTBOUND_POLICY", "deny")
    monkeypatch.setenv("WHATSAPP_DM_OUTBOUND_EXCEPTIONS", "999999999")
    adapter = _make_adapter()

    assert await adapter.outbound_policy_refusal(_source(_OTHER_DM_CHAT)) is None
    # The bare id form of the same exception covers the other namespace too.
    assert await adapter.outbound_policy_refusal(_source("999999999@s.whatsapp.net")) is None
    # A chat that is not on the list stays denied.
    assert await adapter.outbound_policy_refusal(_source(_DM_CHAT))


@pytest.mark.asyncio
async def test_the_default_policy_is_not_denied(monkeypatch):
    """Unset means allow: upstream behaviour is unchanged."""
    adapter = _make_adapter()

    assert await adapter.outbound_policy_refusal(_source(_DM_CHAT)) is None


@pytest.mark.asyncio
async def test_an_explicit_allow_is_not_denied(monkeypatch):
    monkeypatch.setenv("WHATSAPP_DM_OUTBOUND_POLICY", "allow")
    adapter = _make_adapter()

    assert await adapter.outbound_policy_refusal(_source(_DM_CHAT)) is None


@pytest.mark.asyncio
async def test_the_policy_file_carries_the_mode_and_the_exceptions(monkeypatch, tmp_path):
    policy_file = tmp_path / "policy.txt"
    policy_file.write_text(
        "dm_outbound_policy=deny\ndm_outbound_exceptions=999999999\n", encoding="utf-8")
    monkeypatch.setenv("WHATSAPP_POLICY_FILE", str(policy_file))
    adapter = _make_adapter()

    assert await adapter.outbound_policy_refusal(_source(_DM_CHAT))
    assert await adapter.outbound_policy_refusal(_source(_OTHER_DM_CHAT)) is None


@pytest.mark.asyncio
async def test_a_missing_policy_file_denies_nothing(monkeypatch, tmp_path):
    monkeypatch.setenv("WHATSAPP_POLICY_FILE", str(tmp_path / "absent.txt"))
    adapter = _make_adapter()

    assert await adapter.outbound_policy_refusal(_source(_DM_CHAT)) is None


# --- the gate in the delivery bracket -------------------------------------------

@pytest.mark.asyncio
async def test_a_denied_dm_never_records_a_delivery_obligation(monkeypatch):
    monkeypatch.setenv("WHATSAPP_DM_OUTBOUND_POLICY", "deny")
    adapter = _make_adapter()
    recorded: list[str] = []
    sends: list[tuple] = []

    async def _record(event, session_key, text_content, delivery_adapter,
                      is_ephemeral_response, routing_metadata=None):
        recorded.append(text_content)
        return "obligation-1"

    async def _finalize(obligation_id, result, event, delivery_adapter):
        return None

    async def _send(delivery_adapter, obligation_id, metadata):
        sends.append((delivery_adapter, obligation_id))
        return SendResult(success=True)

    adapter._record_delivery_obligation = _record
    adapter._finalize_delivery_obligation = _finalize

    result, _ = await ledger_bracket(
        adapter, _event(_DM_CHAT), "session-1", "hello", _send)

    assert recorded == []
    assert sends == []
    assert result.success is False
    assert result.raw_response["permanent"] is True
    assert refused_for_good(result) is True


@pytest.mark.asyncio
async def test_an_allowed_group_reply_is_ledgered_and_sent(monkeypatch):
    monkeypatch.setenv("WHATSAPP_DM_OUTBOUND_POLICY", "deny")
    adapter = _make_adapter()
    recorded: list[str] = []
    sends: list[tuple] = []

    async def _record(event, session_key, text_content, delivery_adapter,
                      is_ephemeral_response, routing_metadata=None):
        recorded.append(text_content)
        return "obligation-1"

    async def _finalize(obligation_id, result, event, delivery_adapter):
        return None

    async def _send(delivery_adapter, obligation_id, metadata):
        sends.append((delivery_adapter, obligation_id))
        return SendResult(success=True)

    adapter._record_delivery_obligation = _record
    adapter._finalize_delivery_obligation = _finalize

    result, _ = await ledger_bracket(
        adapter, _event(_GROUP_CHAT), "session-1", "hello", _send)

    assert recorded == ["hello"]
    assert len(sends) == 1
    assert result.success is True


# --- the bridge's permanent refusal ----------------------------------------------

def _bridge_response(status: int, body: str):
    resp = MagicMock(status=status)
    resp.text = AsyncMock(return_value=body)
    resp.json = AsyncMock(side_effect=ValueError("not json"))
    return resp


@pytest.mark.asyncio
async def test_a_bridge_refusal_keeps_its_permanent_marker():
    adapter = _make_adapter()
    body = json.dumps({
        "error": "outbound WhatsApp messages to personal chats are denied by policy",
        "permanent": True,
    })
    adapter._http_session.post = MagicMock(return_value=_AsyncCM(_bridge_response(403, body)))

    result = await adapter._post_bridge_message(
        "send", {"chatId": _DM_CHAT, "message": "hello"}, timeout=5)

    assert result.success is False
    assert result.error == "outbound WhatsApp messages to personal chats are denied by policy"
    assert result.raw_response["permanent"] is True
    assert refused_for_good(result) is True


@pytest.mark.asyncio
async def test_a_plain_text_bridge_error_stays_a_transient_failure():
    adapter = _make_adapter()
    adapter._http_session.post = MagicMock(return_value=_AsyncCM(_bridge_response(500, "boom")))

    result = await adapter._post_bridge_message(
        "send", {"chatId": _DM_CHAT, "message": "hello"}, timeout=5)

    assert result.success is False
    assert result.error == "boom"
    assert refused_for_good(result) is False


@pytest.mark.asyncio
async def test_send_keeps_the_permanent_marker_of_a_refused_chunk():
    adapter = _make_adapter()
    body = json.dumps({"error": "denied by policy", "permanent": True})
    adapter._http_session.post = MagicMock(return_value=_AsyncCM(_bridge_response(403, body)))

    result = await adapter.send(_DM_CHAT, "hello")

    assert result.success is False
    assert result.error == "denied by policy"
    assert result.raw_response["permanent"] is True
    assert refused_for_good(result) is True


@pytest.mark.asyncio
async def test_a_permanent_refusal_is_not_retried_or_re_sent_as_plain_text():
    """The bridge already said the answer is final: one attempt, no plain-text fallback."""
    adapter = _make_adapter()
    body = json.dumps({"error": "denied by policy", "permanent": True})
    adapter._http_session.post = MagicMock(return_value=_AsyncCM(_bridge_response(403, body)))

    result = await adapter._send_with_retry(chat_id=_DM_CHAT, content="hello")

    assert result.success is False
    assert result.raw_response["permanent"] is True
    assert adapter._http_session.post.call_count == 1



# --- the bridge's own gate ------------------------------------------------------

def _bridge_source() -> str:
    bridge = Path(__file__).resolve().parents[2] / "scripts" / "whatsapp-bridge" / "bridge.js"
    return bridge.read_text(encoding="utf-8")


def _route_handler(source: str, route: str) -> str:
    """The body of one ``app.post('/route', ...)`` handler."""
    start = source.index(f"app.post('{route}'")
    rest = source[start:]
    end = rest.index("\napp.", 1)
    return rest[:end]


@pytest.mark.parametrize("route", ["/send", "/edit", "/send-media", "/send-poll", "/send-location"])
def test_the_bridge_refuses_a_personal_chat_before_it_sends(route):
    """Every route that puts a bubble in a chat asks the policy first, and answers with a
    refusal the gateway can recognise as permanent."""
    handler = _route_handler(_bridge_source(), route)

    assert "dmOutboundRefusal(" in handler
    assert "res.status(403).json({ error: dmRefusal, permanent: true })" in handler


def test_the_bridge_reads_the_same_policy_inputs_as_the_gateway():
    source = _bridge_source()

    assert "import { dmOutboundRefusal, readDmOutboundPolicy } from './dm_outbound_policy.js'" in source
    assert "const DM_OUTBOUND_POLICY = readDmOutboundPolicy(process.env)" in source


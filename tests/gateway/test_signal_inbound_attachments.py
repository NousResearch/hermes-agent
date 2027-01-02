"""Inbound Signal attachments are fetched only for senders the gateway authorizes.

Drives the real adapter with the real GatewayRunner authorization callback wired as startup wires it;
only signal-cli's getAttachment RPC is stubbed.
"""
import base64

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig

OWNER, STRANGER = "+15550000001", "+15550000002"


@pytest.fixture
def signal(tmp_path, monkeypatch):
    from gateway.pairing import PairingStore
    from gateway.run import GatewayRunner
    from plugins.platforms.signal.adapter import SignalAdapter

    for key in ("GATEWAY_ALLOWED_USERS", "GATEWAY_ALLOW_ALL_USERS", "SIGNAL_ALLOW_ALL_USERS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("SIGNAL_ALLOWED_USERS", OWNER)
    monkeypatch.setenv("SIGNAL_GROUP_ALLOWED_USERS", "")
    monkeypatch.setattr("gateway.pairing.PAIRING_DIR", tmp_path / "pairing")

    adapter = SignalAdapter(PlatformConfig(enabled=True, extra={"http_url": "http://127.0.0.1:1", "account": "+15559999999"}))
    rpc_calls = []

    async def rpc(method, params, rpc_id=None):
        rpc_calls.append(method)
        return {"data": base64.b64encode(b"%PDF-1.4 fake").decode()}

    adapter._rpc = rpc
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={Platform.SIGNAL: adapter.config})
    runner.adapters = {Platform.SIGNAL: adapter}
    runner.pairing_store = PairingStore()
    events = []

    async def capture(event):
        events.append(event)
    adapter.handle_message = capture

    async def dm(sender, text="see attached"):
        before = len(events)
        await adapter._handle_envelope({"envelope": {
            "sourceNumber": sender, "sourceName": "someone", "timestamp": 1700000000000,
            "dataMessage": {"timestamp": 1700000000000, "message": text, "attachments": [
                {"id": "att1.pdf", "contentType": "application/pdf", "size": 13}]}}})
        return events[before] if len(events) > before else None

    return adapter, runner, dm, rpc_calls


@pytest.mark.asyncio
async def test_attachments_are_fetched_only_for_authorized_senders(signal):
    adapter, runner, dm, rpc_calls = signal
    adapter.set_authorization_check(runner._make_adapter_auth_check(Platform.SIGNAL))

    denied = await dm(STRANGER)
    assert rpc_calls == []
    assert denied.media_urls == []
    assert denied.source.user_id == STRANGER  # still dispatched so the runner can deny/pair
    assert await dm(STRANGER, text="") is None  # attachment-only from a stranger is contentless
    assert rpc_calls == []

    allowed = await dm(OWNER)
    assert rpc_calls == ["getAttachment"]
    assert len(allowed.media_urls) == 1


@pytest.mark.asyncio
async def test_unwired_authorization_check_fetches_nothing(signal):
    _adapter, _runner, dm, rpc_calls = signal

    event = await dm(OWNER)

    assert rpc_calls == []
    assert event.media_urls == []


@pytest.mark.asyncio
async def test_bot_users_sender_in_loop_guard_cooldown_gets_no_attachment_fetch(signal):
    """An allowlisted ``bot_users`` sender is judged as a bot: while its chat cools down, nothing is fetched."""
    from gateway.bot_loop_guard import BotLoopGuard
    adapter, runner, dm, rpc_calls = signal
    adapter.config.extra["bot_users"] = [OWNER]
    runner._bot_loop_guard = guard = BotLoopGuard()
    guard.blocked = lambda conversation: True
    adapter.set_authorization_check(runner._make_adapter_auth_check(Platform.SIGNAL))

    event = await dm(OWNER)

    assert event.source.is_bot
    assert rpc_calls == []
    assert event.media_urls == []


@pytest.mark.asyncio
async def test_signal_long_text_overflow_replaces_truncated_body_without_bin_attachment(tmp_path, monkeypatch):
    """Signal's unnamed ``text/x-signal-plain`` overflow attachment replaces the truncated preview
    inline instead of being cached as an unreadable ``.bin`` document."""
    from gateway.platforms.event import MessageType
    from gateway.pairing import PairingStore
    from gateway.run import GatewayRunner
    from plugins.platforms.signal.adapter import SignalAdapter

    for key in ("GATEWAY_ALLOWED_USERS", "GATEWAY_ALLOW_ALL_USERS", "SIGNAL_ALLOW_ALL_USERS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("SIGNAL_ALLOWED_USERS", OWNER)
    monkeypatch.setenv("SIGNAL_GROUP_ALLOWED_USERS", "")
    monkeypatch.setattr("gateway.pairing.PAIRING_DIR", tmp_path / "pairing")

    full_body = "Opening line.\n\n" + ("Detailed paragraph content. " * 100) + "\n\nClosing line."
    truncated_preview = full_body[:2000]
    payloads = {
        "long-text-1": full_body.encode("utf-8"),
        "real-pdf-1": b"%PDF-1.4 real pdf",
    }

    adapter = SignalAdapter(PlatformConfig(enabled=True, extra={"http_url": "http://127.0.0.1:1", "account": "+15559999999"}))
    rpc_calls = []

    async def rpc(method, params, rpc_id=None):
        rpc_calls.append((method, params.get("id")))
        return {"data": base64.b64encode(payloads[params["id"]]).decode()}

    adapter._rpc = rpc
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={Platform.SIGNAL: adapter.config})
    runner.adapters = {Platform.SIGNAL: adapter}
    runner.pairing_store = PairingStore()
    adapter.set_authorization_check(runner._make_adapter_auth_check(Platform.SIGNAL))

    events = []

    async def capture(ev):
        events.append(ev)

    adapter.handle_message = capture

    # 1. Pure long-text message -> full body replaces truncated preview, no document attachment.
    await adapter._handle_envelope({"envelope": {
        "sourceNumber": OWNER, "sourceName": "Alice", "timestamp": 1700000001000,
        "dataMessage": {
            "timestamp": 1700000001000,
            "message": truncated_preview,
            "attachments": [{"id": "long-text-1", "contentType": "text/x-signal-plain", "size": len(full_body.encode("utf-8"))}],
        },
    }})
    ev1 = events[-1]
    assert ev1.text == full_body
    assert ev1.media_urls == []
    assert ev1.media_types == []
    assert ev1.message_type == MessageType.TEXT

    # 2. Long-text + real PDF -> full body inlined AND PDF preserved as DOCUMENT.
    await adapter._handle_envelope({"envelope": {
        "sourceNumber": OWNER, "sourceName": "Alice", "timestamp": 1700000002000,
        "dataMessage": {
            "timestamp": 1700000002000,
            "message": truncated_preview,
            "attachments": [
                {"id": "long-text-1", "contentType": "text/x-signal-plain; charset=utf-8", "size": len(full_body.encode("utf-8"))},
                {"id": "real-pdf-1", "contentType": "application/pdf", "filename": "study.pdf", "size": 17},
            ],
        },
    }})
    ev2 = events[-1]
    assert ev2.text == full_body
    assert len(ev2.media_urls) == 1
    assert ev2.media_types == ["application/pdf"]
    assert ev2.message_type == MessageType.DOCUMENT

    # 3. Unauthorized sender -> long-text attachment is NOT fetched.
    calls_before = len(rpc_calls)
    await adapter._handle_envelope({"envelope": {
        "sourceNumber": STRANGER, "sourceName": "Unknown", "timestamp": 1700000003000,
        "dataMessage": {
            "timestamp": 1700000003000,
            "message": truncated_preview,
            "attachments": [{"id": "long-text-1", "contentType": "text/x-signal-plain", "size": len(full_body.encode("utf-8"))}],
        },
    }})
    assert len(rpc_calls) == calls_before

    # 4. Oversized long-text (> inline cap) falls back to caching as .txt (not .bin).
    monkeypatch.setattr("plugins.platforms.signal.adapter.SIGNAL_MAX_INLINE_LONG_TEXT_BYTES", 64)
    await adapter._handle_envelope({"envelope": {
        "sourceNumber": OWNER, "sourceName": "Alice", "timestamp": 1700000004000,
        "dataMessage": {
            "timestamp": 1700000004000,
            "message": truncated_preview,
            "attachments": [{"id": "long-text-1", "contentType": "text/x-signal-plain", "size": len(full_body.encode("utf-8"))}],
        },
    }})
    ev4 = events[-1]
    assert ev4.text == truncated_preview
    assert len(ev4.media_urls) == 1
    assert ev4.media_urls[0].endswith(".txt")
    assert not ev4.media_urls[0].endswith(".bin")
    assert ev4.message_type == MessageType.DOCUMENT

"""Verify QQBot reply_to_message_id and user_id forwarding across helpers and final delivery."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult, _thread_metadata_for_event
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from gateway.turn_context import TurnContext


class _RedirectReceiver:
    _supports_active_turn_redirect = True

    def redirect(self, text: str) -> bool:
        return True

    def steer(self, text: str) -> bool:
        return True


class _RecordingAdapter(BasePlatformAdapter):
    """Fake transport capturing copies of every text, ledger, image, and document metadata dict."""

    def __init__(self, platform: Platform):
        super().__init__(PlatformConfig(enabled=True), platform)
        self.text_sends: list[dict] = []
        self.image_sends: list[dict] = []
        self.doc_sends: list[dict] = []
        self.ledger_metadata: list[dict | None] = []
        self._start_typing_refresh = lambda *a: None
        self._stop_typing_refresh = AsyncMock()
        self._run_processing_hook = AsyncMock()
        self._fire_post_delivery_callback = AsyncMock()
        self._flush_text_debounce_now = AsyncMock()
        self._finish_session_task = lambda *a: None

    async def connect(self, **kwargs):
        return True

    async def disconnect(self):
        pass

    async def get_chat_info(self, chat_id):
        return {"name": "fixture", "type": "group"}

    async def _record_delivery_obligation(
        self, event, session_key, text_content, delivery_adapter, is_ephemeral_response,
        routing_metadata=None,
    ):
        self.ledger_metadata.append(dict(routing_metadata) if routing_metadata is not None else None)

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        self.text_sends.append({
            "chat_id": chat_id,
            "content": content,
            "reply_to": reply_to,
            "metadata": dict(metadata) if metadata is not None else None,
        })
        return SendResult(success=True, message_id="out-text")

    async def send_multiple_images(self, chat_id, images, metadata=None, human_delay=0.0):
        self.image_sends.append({
            "chat_id": chat_id,
            "images": list(images),
            "metadata": dict(metadata) if metadata is not None else None,
        })
        return SendResult(success=True, message_id="out-images")

    async def send_document(self, chat_id, file_path, caption=None, file_name=None, reply_to=None, metadata=None):
        self.doc_sends.append({
            "chat_id": chat_id,
            "file_path": file_path,
            "reply_to": reply_to,
            "metadata": dict(metadata) if metadata is not None else None,
        })
        return SendResult(success=True, message_id="out-doc")


@pytest.fixture
def qqbot_platform():
    """Register dynamic external plugin platform ``qqbot`` cleanly for isolated CI runs."""
    from gateway.platform_registry import PlatformEntry, platform_registry

    was_registered = platform_registry.is_registered("qqbot")
    had_val = "qqbot" in Platform._value2member_map_
    had_mem = "QQBOT" in Platform._member_map_
    if not was_registered:
        platform_registry.register(PlatformEntry(
            name="qqbot", label="QQBot", adapter_factory=lambda config: None,
            check_fn=lambda: True, source="plugin",
        ))
    try:
        yield Platform("qqbot")
    finally:
        if not was_registered:
            platform_registry.unregister("qqbot")
        if not had_val:
            Platform._value2member_map_.pop("qqbot", None)
        if not had_mem:
            Platform._member_map_.pop("QQBOT", None)


def _write_sample_media(tmp_path):
    image = tmp_path / "preview.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n")
    doc = tmp_path / "report.pdf"
    doc.write_bytes(b"%PDF-1.4\n%%EOF\n")
    return image, doc


def test_base_thread_metadata_forwards_qqbot_reply_anchor_and_user():
    from gateway.platforms.base import _thread_metadata_for_source

    source = SimpleNamespace(platform="qqbot", thread_id=None, user_id="MEMBER_OPENID_1")
    meta = _thread_metadata_for_source(source, reply_to_message_id="MSG_PASSIVE_1")
    assert meta == {
        "reply_to_message_id": "MSG_PASSIVE_1",
        "user_id": "MEMBER_OPENID_1",
    }

    # Proactive sends (no reply anchor) and blank anchors must stay anchorless.
    assert _thread_metadata_for_source(source, reply_to_message_id=None) is None
    assert _thread_metadata_for_source(source, reply_to_message_id="   ") is None

    # Non-qqbot platforms remain unaffected.
    other = SimpleNamespace(platform="discord", thread_id=None, user_id="U1")
    assert _thread_metadata_for_source(other, reply_to_message_id="MSG_OTHER") is None


def test_runner_thread_metadata_forwards_qqbot_reply_anchor_and_user():
    runner = object.__new__(GatewayRunner)
    source = SimpleNamespace(
        platform="qqbot", chat_id="GROUP_1", thread_id=None,
        chat_type="group", user_id="MEMBER_OPENID_2", message_id="MSG_RAW",
    )
    meta = runner._thread_metadata_for_source(source, reply_to_message_id="MSG_PASSIVE_2")
    assert meta == {
        "reply_to_message_id": "MSG_PASSIVE_2",
        "user_id": "MEMBER_OPENID_2",
    }

    # Explicit None or blank reply_to_message_id must not fabricate reply_to_message_id from source.message_id.
    assert runner._thread_metadata_for_source(source, reply_to_message_id=None) is None
    assert runner._thread_metadata_for_source(source, reply_to_message_id="   ") is None

    # Non-qqbot platforms without threads remain unaffected.
    other = SimpleNamespace(
        platform="discord", chat_id="CHAN_1", thread_id=None,
        chat_type="group", user_id="U2", message_id="MSG_RAW",
    )
    assert runner._thread_metadata_for_source(other, reply_to_message_id="MSG_OTHER") is None


def test_event_thread_metadata_handles_observed_group_steer_and_redirect(qqbot_platform):
    runner = GatewayRunner(config=GatewayConfig())
    group_source = SessionSource(platform=qqbot_platform, chat_id="GROUP_1", user_id="U1", chat_type="group")

    normal = MessageEvent(text="hi", source=group_source, message_id="A", user_id="U1")
    assert _thread_metadata_for_event(normal) == {"reply_to_message_id": "A", "user_id": "U1"}
    assert runner._event_thread_metadata(normal, group_source) == {"reply_to_message_id": "A", "user_id": "U1"}

    # Observed group: source has no user_id, author rides on event.user_id.
    observed_src = SessionSource(platform=qqbot_platform, chat_id="GROUP_1", user_id=None, chat_type="group")
    observed = MessageEvent(text="hi", source=observed_src, message_id="A", user_id="U1")
    assert _thread_metadata_for_event(observed) == {"reply_to_message_id": "A", "user_id": "U1"}
    assert runner._event_thread_metadata(observed, observed_src) == {"reply_to_message_id": "A", "user_id": "U1"}

    # Cross-sender steer clears event.user_id to "": must not fall back to opening source.user_id.
    steered = MessageEvent(text="hi", source=group_source, message_id="A", user_id="U1")
    other_src = SessionSource(platform=qqbot_platform, chat_id="GROUP_1", user_id="U2", chat_type="group")
    steered.absorb_turn_input(MessageEvent(text="also", source=other_src, message_id="B", user_id="U2"))
    assert _thread_metadata_for_event(steered) == {"reply_to_message_id": "A"}
    assert runner._event_thread_metadata(steered, group_source) == {"reply_to_message_id": "A"}

    # Redirected anchor omits opening user_id even when reply_anchor_override is set directly.
    redirected = MessageEvent(text="hi", source=group_source, message_id="A", user_id="U1")
    redirected.reply_anchor_override = "B"
    assert _thread_metadata_for_event(redirected) == {"reply_to_message_id": "B"}
    assert runner._event_thread_metadata(redirected, group_source) == {"reply_to_message_id": "B"}

    # Blank override with thread_id preserves non-QQ thread routing without QQ keys.
    threaded_src = SessionSource(platform=qqbot_platform, chat_id="GROUP_1", thread_id="T1", user_id="U1", chat_type="group")
    blank_override = MessageEvent(text="hi", source=threaded_src, message_id="A", user_id="U1")
    blank_override.reply_anchor_override = ""
    assert _thread_metadata_for_event(blank_override) == {"thread_id": "T1"}

    # Internal / proactive sends stay unanchored.
    proactive = MessageEvent(text="wake", source=group_source, message_id="synthetic-1", internal=True)
    assert _thread_metadata_for_event(proactive) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["busy_interrupt", "priority"])
async def test_busy_redirect_refreshes_final_text_ledger_and_attachments(tmp_path, qqbot_platform, route):
    image, doc = _write_sample_media(tmp_path)
    runner = GatewayRunner(config=GatewayConfig())
    adapter = _RecordingAdapter(qqbot_platform)
    receiver = _RedirectReceiver()
    session_key = "qqbot:group:g1"

    source_a = SessionSource(platform=qqbot_platform, chat_id="g1", user_id="U1", chat_type="group")
    source_b = SessionSource(platform=qqbot_platform, chat_id="g1", user_id="U2", chat_type="group")
    opening = MessageEvent(text="question A", source=source_a, message_id="A", user_id="U1")
    redirecting = MessageEvent(text="question B", source=source_b, message_id="B", user_id="U2")
    ctx = TurnContext(session_key=session_key, source=source_a, event_message_id="A", inbound_message_id="A")
    turn = runner._session_state(session_key).turn
    turn.agent, turn.event, turn.ctx = receiver, opening, ctx

    async def _handler(event):
        assert event is opening
        if route == "priority":
            await runner._hm_busy_interrupt(redirecting, source_b, receiver, session_key)
        else:
            outcome = await runner._resolve_busy_steer_or_redirect(redirecting, session_key, "interrupt", receiver)
            assert outcome.redirected is True
        return f"Answer for B.\nMEDIA:{image}\nMEDIA:{doc}"

    adapter._message_handler = _handler
    await adapter._process_message_background(opening, session_key)

    assert opening.message_id == "A"
    assert opening.ledger_message_id == "B"

    assert len(adapter.text_sends) == 1
    assert adapter.text_sends[0]["reply_to"] == "B"
    assert adapter.text_sends[0]["metadata"]["reply_to_message_id"] == "B"
    assert "user_id" not in adapter.text_sends[0]["metadata"]

    assert len(adapter.ledger_metadata) == 1
    assert adapter.ledger_metadata[0]["reply_to_message_id"] == "B"
    assert "user_id" not in adapter.ledger_metadata[0]

    assert len(adapter.image_sends) == 1
    assert adapter.image_sends[0]["metadata"]["reply_to_message_id"] == "B"
    assert "user_id" not in adapter.image_sends[0]["metadata"]

    assert len(adapter.doc_sends) == 1
    assert adapter.doc_sends[0]["metadata"]["reply_to_message_id"] == "B"
    assert "user_id" not in adapter.doc_sends[0]["metadata"]


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["busy_interrupt", "priority"])
async def test_queued_first_response_follows_redirect_from_threadless_none_and_seeded_metadata(
    tmp_path, qqbot_platform, route,
):
    image, doc = _write_sample_media(tmp_path)
    runner = GatewayRunner(config=GatewayConfig())
    source_a = SessionSource(platform=qqbot_platform, chat_id="g1", user_id="U1", chat_type="group")
    source_b = SessionSource(platform=qqbot_platform, chat_id="g1", user_id="U2", chat_type="group")

    # Real threadless QQBot wiring yields _status_thread_metadata = None.
    _, _, initial_status_meta = runner._run_agent_progress_threading(source_a, "A", False)
    assert initial_status_meta is None

    # 1. Threadless None -> redirect -> real _deliver_queued_first_response must not fall back to U1.
    adapter = _RecordingAdapter(qqbot_platform)
    receiver = _RedirectReceiver()
    session_key = f"qqbot:queued:{route}:none"
    opening = MessageEvent(text="first", source=source_a, message_id="A", user_id="U1")
    redirecting = MessageEvent(text="second", source=source_b, message_id="B", user_id="U2")
    ctx = TurnContext(
        session_key=session_key, source=source_a, event_message_id="A", inbound_message_id="A",
        _status_thread_metadata=initial_status_meta,
    )
    turn = runner._session_state(session_key).turn
    turn.agent, turn.event, turn.ctx = receiver, opening, ctx

    if route == "priority":
        await runner._hm_busy_interrupt(redirecting, source_b, receiver, session_key)
    else:
        outcome = await runner._resolve_busy_steer_or_redirect(redirecting, session_key, "interrupt", receiver)
        assert outcome.redirected is True

    assert ctx.event_message_id == "B"
    assert ctx._status_thread_metadata == {"reply_to_message_id": "B"}

    delivered = await runner._deliver_queued_first_response(
        f"Queued answer for B.\nMEDIA:{image}\nMEDIA:{doc}",
        source=ctx.source, adapter=adapter, metadata=ctx._status_thread_metadata,
        event_message_id=ctx.event_message_id, session_key=session_key,
        inbound_message_id=ctx.inbound_message_id,
    )
    assert delivered is True
    assert len(adapter.text_sends) == 1
    assert adapter.text_sends[0]["reply_to"] == "B"
    assert adapter.text_sends[0]["metadata"]["reply_to_message_id"] == "B"
    assert "user_id" not in adapter.text_sends[0]["metadata"]
    assert adapter.ledger_metadata[0]["reply_to_message_id"] == "B"
    assert "user_id" not in adapter.ledger_metadata[0]
    assert len(adapter.image_sends) == 1
    assert adapter.image_sends[0]["metadata"]["reply_to_message_id"] == "B"
    assert "user_id" not in adapter.image_sends[0]["metadata"]
    assert len(adapter.doc_sends) == 1
    assert adapter.doc_sends[0]["metadata"]["reply_to_message_id"] == "B"
    assert "user_id" not in adapter.doc_sends[0]["metadata"]

    # 2. Pre-existing metadata retains unrelated routing fields while stripping stale A/U1.
    session_key2 = f"qqbot:queued:{route}:seeded"
    opening2 = MessageEvent(text="first", source=source_a, message_id="A", user_id="U1")
    ctx2 = TurnContext(
        session_key=session_key2, source=source_a, event_message_id="A", inbound_message_id="A",
        _status_thread_metadata={"thread_id": "t1", "hermes_profile": "p1", "reply_to_message_id": "A", "user_id": "U1"},
    )
    turn2 = runner._session_state(session_key2).turn
    turn2.agent, turn2.event, turn2.ctx = receiver, opening2, ctx2
    if route == "priority":
        await runner._hm_busy_interrupt(redirecting, source_b, receiver, session_key2)
    else:
        outcome2 = await runner._resolve_busy_steer_or_redirect(redirecting, session_key2, "interrupt", receiver)
        assert outcome2.redirected is True
    assert ctx2._status_thread_metadata == {
        "thread_id": "t1", "hermes_profile": "p1", "reply_to_message_id": "B",
    }


@pytest.mark.asyncio
async def test_queued_first_response_unredirected_and_cross_sender_steer(tmp_path, qqbot_platform):
    image, _ = _write_sample_media(tmp_path)
    runner = GatewayRunner(config=GatewayConfig())
    source_a = SessionSource(platform=qqbot_platform, chat_id="g1", user_id="U1", chat_type="group")
    source_b = SessionSource(platform=qqbot_platform, chat_id="g1", user_id="U2", chat_type="group")

    # Normal unredirected queued-first-response keeps A + U1 on media and reply_to=A on text.
    adapter_norm = _RecordingAdapter(qqbot_platform)
    ok = await runner._deliver_queued_first_response(
        f"Normal queued.\nMEDIA:{image}",
        source=source_a, adapter=adapter_norm, metadata=None,
        event_message_id="A", session_key="qqbot:queued:normal", inbound_message_id="A",
    )
    assert ok is True
    assert adapter_norm.text_sends[0]["reply_to"] == "A"
    assert adapter_norm.image_sends[0]["metadata"] == {"reply_to_message_id": "A", "user_id": "U1"}

    # Cross-sender steer keeps anchor A but drops opening user_id U1 on queued-first-response media.
    adapter_steer = _RecordingAdapter(qqbot_platform)
    receiver = _RedirectReceiver()
    session_key = "qqbot:queued:steer"
    opening = MessageEvent(text="first", source=source_a, message_id="A", user_id="U1")
    steering = MessageEvent(text="addendum", source=source_b, message_id="B", user_id="U2")
    ctx = TurnContext(
        session_key=session_key, source=source_a, event_message_id="A", inbound_message_id="A",
        _status_thread_metadata=None,
    )
    turn = runner._session_state(session_key).turn
    turn.agent, turn.event, turn.ctx = receiver, opening, ctx
    outcome = await runner._resolve_busy_steer_or_redirect(steering, session_key, "steer", receiver)
    assert outcome.steered is True
    assert ctx._status_thread_metadata == {"reply_to_message_id": "A"}

    ok2 = await runner._deliver_queued_first_response(
        f"Steered queued.\nMEDIA:{image}",
        source=ctx.source, adapter=adapter_steer, metadata=ctx._status_thread_metadata,
        event_message_id=ctx.event_message_id, session_key=session_key, inbound_message_id=ctx.inbound_message_id,
    )
    assert ok2 is True
    assert adapter_steer.text_sends[0]["reply_to"] == "A"
    assert adapter_steer.image_sends[0]["metadata"] == {"reply_to_message_id": "A"}


@pytest.mark.asyncio
async def test_qqbot_delivery_normal_proactive_and_non_qqbot_parity(tmp_path, qqbot_platform):
    image, _ = _write_sample_media(tmp_path)
    source_a = SessionSource(platform=qqbot_platform, chat_id="g1", user_id="U1", chat_type="group")

    # Normal unredirected QQBot turn carries A + U1 on text, ledger, and media.
    adapter = _RecordingAdapter(qqbot_platform)
    adapter._message_handler = AsyncMock(return_value=f"Normal answer.\nMEDIA:{image}")
    await adapter._process_message_background(
        MessageEvent(text="hi", source=source_a, message_id="A", user_id="U1"), "qqbot:normal",
    )
    assert adapter.text_sends[0]["reply_to"] == "A"
    assert adapter.text_sends[0]["metadata"]["reply_to_message_id"] == "A"
    assert adapter.text_sends[0]["metadata"]["user_id"] == "U1"
    assert adapter.image_sends[0]["metadata"]["reply_to_message_id"] == "A"
    assert adapter.image_sends[0]["metadata"]["user_id"] == "U1"

    # Proactive / internal and anchorless sends stay unanchored.
    for event in (
        MessageEvent(text="wake", source=source_a, message_id="synthetic-1", internal=True),
        MessageEvent(text="push", source=source_a, message_id=None),
    ):
        pro_adapter = _RecordingAdapter(qqbot_platform)
        pro_adapter._message_handler = AsyncMock(return_value=f"Proactive.\nMEDIA:{image}")
        await pro_adapter._process_message_background(event, "qqbot:proactive")
        assert pro_adapter.text_sends[0]["reply_to"] is None
        assert "reply_to_message_id" not in pro_adapter.text_sends[0]["metadata"]
        assert "user_id" not in pro_adapter.text_sends[0]["metadata"]
        assert "reply_to_message_id" not in pro_adapter.image_sends[0]["metadata"]
        assert "user_id" not in pro_adapter.image_sends[0]["metadata"]

    # Non-QQBot parity: Telegram DM topic updates telegram_reply_to_message_id on redirect; Slack stays untouched.
    tg_source = SessionSource(platform=Platform.TELEGRAM, chat_id="tg1", thread_id="42", chat_type="dm", user_id="U1")
    tg_event = MessageEvent(text="hi", source=tg_source, message_id="A", user_id="U1")
    tg_adapter = _RecordingAdapter(Platform.TELEGRAM)

    async def _tg_handler(ev):
        ev.reply_anchor_override = "B"
        return f"Telegram answer.\nMEDIA:{image}"

    tg_adapter._message_handler = _tg_handler
    await tg_adapter._process_message_background(tg_event, "tg:dm:42")
    assert tg_adapter.text_sends[0]["reply_to"] == "B"
    assert tg_adapter.image_sends[0]["metadata"]["telegram_reply_to_message_id"] == "B"
    assert "reply_to_message_id" not in tg_adapter.image_sends[0]["metadata"]

    slack_source = SessionSource(
        platform=Platform.SLACK, chat_id="C1", thread_id="1700.1", scope_id="T99", profile="work", user_id="U1",
    )
    slack_adapter = _RecordingAdapter(Platform.SLACK)
    slack_adapter._message_handler = AsyncMock(return_value=f"Slack answer.\nMEDIA:{image}")
    await slack_adapter._process_message_background(
        MessageEvent(text="hi", source=slack_source, message_id="1700.1", user_id="U1"), "slack:c1",
    )
    assert slack_adapter.image_sends[0]["metadata"]["slack_team_id"] == "T99"
    assert slack_adapter.image_sends[0]["metadata"]["hermes_profile"] == "work"
    assert "reply_to_message_id" not in slack_adapter.image_sends[0]["metadata"]
    assert "user_id" not in slack_adapter.image_sends[0]["metadata"]

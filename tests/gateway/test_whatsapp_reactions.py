"""Tests for WhatsApp processing lifecycle reactions."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import Platform, PlatformConfig, load_gateway_config
from gateway.platforms.base import MessageEvent, MessageType, ProcessingOutcome
from hermes_constants import get_hermes_home
from plugins.platforms.whatsapp.adapter import WhatsAppAdapter


class _AsyncCM:
    """Minimal async context manager returning a fixed value."""

    def __init__(self, value):
        self.value = value

    async def __aenter__(self):
        return self.value

    async def __aexit__(self, *exc):
        return False


def _make_adapter(*, reactions=True, authorized=None):
    """A connected adapter on a fake bridge session. ``authorized`` is the runner's authorization verdict, as a
    callable; without one there is no runner and ``_run_processing_hook`` lets every hook run."""
    adapter = WhatsAppAdapter(PlatformConfig(enabled=True, extra={"reactions": reactions}))
    adapter._running = True
    adapter._http_session = MagicMock()
    if authorized is not None:
        adapter.gateway_runner = SimpleNamespace(_is_user_authorized_for_source=authorized)
    return adapter


async def _drain(adapter):
    """Wait for the queued reaction sends (each waits for the one before it)."""
    if adapter._reaction_tail is not None:
        await asyncio.wait({adapter._reaction_tail})


def _event(*, chat_id="chat@s.whatsapp.net", message_id="msg-123", sender_id="sender@s.whatsapp.net", from_me=False,
           chat_type="dm"):
    from gateway.platforms.base import SessionSource

    source = SessionSource(
        platform=Platform.WHATSAPP,
        chat_id=chat_id,
        chat_name="Chat",
        chat_type=chat_type,
        user_id=sender_id,
        user_name="Sender",
    )
    return MessageEvent(
        text="hello",
        message_type=MessageType.TEXT,
        source=source,
        raw_message={"senderId": sender_id, "fromMe": from_me},
        message_id=message_id,
    )


class TestWhatsAppReactionConfig:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("config, reacts", [
        ("whatsapp: {}", False),
        ("whatsapp: {reactions: false}", False),
        ('whatsapp: {reactions: "off"}', False),
        ("whatsapp: {reactions: true}", True),
        ("platforms: {whatsapp: {extra: {reactions: true}}}", True),
    ])
    async def test_reactions_are_opt_in_through_config_yaml(self, config, reacts):
        home = get_hermes_home()
        home.mkdir(parents=True, exist_ok=True)
        (home / "config.yaml").write_text(config, encoding="utf-8")
        platform_config = load_gateway_config().platforms.get(Platform.WHATSAPP) or PlatformConfig()
        adapter = WhatsAppAdapter(platform_config)
        adapter._running, adapter._http_session = True, MagicMock()
        post = _recording_session(adapter)

        await _run_lifecycle(adapter)

        assert _sent_emojis(post) == (["👀", "✅"] if reacts else [])


class TestWhatsAppLifecycleReactions:
    @pytest.mark.asyncio
    async def test_processing_start_reacts_with_eyes(self):
        adapter = _make_adapter()
        resp = MagicMock(status=200)
        resp.json = AsyncMock(return_value={"success": True})
        adapter._http_session.post = MagicMock(return_value=_AsyncCM(resp))

        await adapter.on_processing_start(_event())
        await _drain(adapter)

        adapter._http_session.post.assert_called_once()
        url = adapter._http_session.post.call_args.args[0]
        payload = adapter._http_session.post.call_args.kwargs["json"]
        assert url == "http://127.0.0.1:3000/react"
        assert payload == {
            "chatId": "chat@s.whatsapp.net",
            "messageId": "msg-123",
            "emoji": "👀",
            "senderId": "sender@s.whatsapp.net",
            "fromMe": False,
        }

    @pytest.mark.asyncio
    async def test_processing_complete_reacts_with_success(self):
        adapter = _make_adapter()
        resp = MagicMock(status=200)
        resp.json = AsyncMock(return_value={"success": True})
        adapter._http_session.post = MagicMock(return_value=_AsyncCM(resp))

        await adapter.on_processing_complete(_event(), ProcessingOutcome.SUCCESS)
        await _drain(adapter)

        payload = adapter._http_session.post.call_args.kwargs["json"]
        assert payload["emoji"] == "✅"

    @pytest.mark.asyncio
    async def test_processing_complete_reacts_with_failure(self):
        adapter = _make_adapter()
        resp = MagicMock(status=200)
        resp.json = AsyncMock(return_value={"success": True})
        adapter._http_session.post = MagicMock(return_value=_AsyncCM(resp))

        await adapter.on_processing_complete(_event(), ProcessingOutcome.FAILURE)
        await _drain(adapter)

        payload = adapter._http_session.post.call_args.kwargs["json"]
        assert payload["emoji"] == "❌"

    @pytest.mark.asyncio
    async def test_cancelled_completion_clears_processing_reaction(self):
        adapter = _make_adapter()
        resp = MagicMock(status=200)
        resp.json = AsyncMock(return_value={"success": True})
        adapter._http_session.post = MagicMock(return_value=_AsyncCM(resp))

        await adapter.on_processing_complete(_event(), ProcessingOutcome.CANCELLED)
        await _drain(adapter)

        payload = adapter._http_session.post.call_args.kwargs["json"]
        assert payload["emoji"] == ""

    @pytest.mark.asyncio
    async def test_missing_message_id_is_noop(self):
        adapter = _make_adapter()
        adapter._http_session.post = MagicMock()

        await adapter.on_processing_start(_event(message_id=None))
        await _drain(adapter)

        adapter._http_session.post.assert_not_called()

    @pytest.mark.asyncio
    async def test_group_reaction_keys_on_the_original_lid_participant(self):
        # The bridge reports a LID group sender by its phone twin (senderId), but the message
        # is stored under the LID participant, so the reaction key must use that one.
        adapter = _make_adapter()
        resp = MagicMock(status=200)
        resp.json = AsyncMock(return_value={"success": True})
        adapter._http_session.post = MagicMock(return_value=_AsyncCM(resp))
        event = _event(chat_id="group@g.us", sender_id="4915550000@s.whatsapp.net", chat_type="group")
        event.raw_message["readReceiptKey"] = {
            "remoteJid": "group@g.us", "id": "msg-123", "participant": "1234@lid", "fromMe": False,
        }

        await adapter.on_processing_start(event)
        await adapter.on_processing_complete(event, ProcessingOutcome.SUCCESS)
        await _drain(adapter)

        sent = [call.kwargs["json"] for call in adapter._http_session.post.call_args_list]
        assert [(p["emoji"], p["senderId"]) for p in sent] == [("👀", "1234@lid"), ("✅", "1234@lid")]

    @pytest.mark.asyncio
    async def test_bare_phone_chat_id_is_normalized_for_bridge(self):
        adapter = _make_adapter()
        resp = MagicMock(status=200)
        adapter._http_session.post = MagicMock(return_value=_AsyncCM(resp))

        await adapter.on_processing_start(_event(chat_id="1234567890", sender_id="1234567890"))
        await _drain(adapter)

        payload = adapter._http_session.post.call_args.kwargs["json"]
        assert payload["chatId"] == "1234567890@s.whatsapp.net"
        assert payload["senderId"] == "1234567890@s.whatsapp.net"


def _recording_session(adapter):
    resp = MagicMock(status=200)
    resp.json = AsyncMock(return_value={"success": True})
    adapter._http_session.post = MagicMock(return_value=_AsyncCM(resp))
    return adapter._http_session.post


def _sent_emojis(post):
    return [call.kwargs["json"]["emoji"] for call in post.call_args_list]


async def _run_lifecycle(adapter, outcome=ProcessingOutcome.SUCCESS, event=None):
    """Both hooks as the gateway runs them: on one event, through the shared gate."""
    event = event or _event()
    await adapter._run_processing_hook("on_processing_start", event)
    await adapter._run_processing_hook("on_processing_complete", event, outcome)
    await _drain(adapter)


class TestWhatsAppReactionSenderGate:
    """The hooks run before the message is authorized, so the shared gate decides who sees a reaction."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("paired", [False, True])
    async def test_only_a_sender_the_runner_authorizes_sees_reactions(self, paired):
        """The runner's own check: an unpaired DM under the default ``dm_policy: pairing`` gets no 👀."""
        from gateway.run import GatewayRunner

        runner = object.__new__(GatewayRunner)
        runner.pairing_store = SimpleNamespace(is_approved=lambda *_a, **_k: paired)
        adapter = _make_adapter(authorized=runner._is_user_authorized_for_source)
        runner.adapters = {Platform.WHATSAPP: adapter}
        post = _recording_session(adapter)

        await _run_lifecycle(adapter)

        assert _sent_emojis(post) == (["👀", "✅"] if paired else [])

    @pytest.mark.asyncio
    async def test_permission_lost_during_the_turn_still_resolves_the_eyes(self):
        verdicts = iter([True, False])
        adapter = _make_adapter(authorized=lambda _source: next(verdicts))
        post = _recording_session(adapter)

        await _run_lifecycle(adapter, ProcessingOutcome.FAILURE)

        assert _sent_emojis(post) == ["👀", "❌"]


class _BlockedCM:
    """Async context manager whose entry waits until ``release`` is set (a stalled bridge request)."""

    def __init__(self, release, value):
        self.release = release
        self.value = value

    async def __aenter__(self):
        await self.release.wait()
        return self.value

    async def __aexit__(self, *exc):
        return False


class TestWhatsAppReactionsInBackground:
    """A slow or failing reaction send must not hold up the turn, and 👀 still lands before ✅/❌."""

    @pytest.mark.asyncio
    async def test_hooks_return_while_the_bridge_is_stalled_and_keep_order(self):
        adapter = _make_adapter()
        release = asyncio.Event()
        resp = MagicMock(status=200)
        adapter._http_session.post = MagicMock(
            side_effect=lambda *_a, **_k: _BlockedCM(release, resp) if not release.is_set() else _AsyncCM(resp))

        await asyncio.wait_for(adapter.on_processing_start(_event()), timeout=1)
        await asyncio.wait_for(adapter.on_processing_complete(_event(), ProcessingOutcome.SUCCESS), timeout=1)
        for _ in range(5):
            await asyncio.sleep(0)

        # 👀 is in flight and stalled; ✅ waits behind it instead of overtaking it.
        assert _sent_emojis(adapter._http_session.post) == ["👀"]
        release.set()
        await _drain(adapter)
        assert _sent_emojis(adapter._http_session.post) == ["👀", "✅"]

    @pytest.mark.asyncio
    async def test_failed_reaction_send_is_contained_and_the_next_one_still_goes(self):
        adapter = _make_adapter()
        resp = MagicMock(status=200)
        adapter._http_session.post = MagicMock(side_effect=[OSError("bridge down"), _AsyncCM(resp)])

        await _run_lifecycle(adapter, ProcessingOutcome.FAILURE)

        assert _sent_emojis(adapter._http_session.post) == ["👀", "❌"]
        assert adapter._background_tasks == set()


class TestWhatsAppEventsWithoutATarget:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("native_type, message_id", [
        ("reactionMessage", "reaction-msg-1"),
        ("pollUpdateMessage", "POLL:update:1700000000000"),  # enqueuePollUpdateEvent in bridge.js makes this id up
    ])
    async def test_inbound_reactions_and_poll_votes_get_no_reaction(self, native_type, message_id):
        adapter = _make_adapter()
        post = _recording_session(adapter)
        event = _event(message_id=message_id)
        event.raw_message["nativeType"] = native_type

        await _run_lifecycle(adapter, event=event)

        post.assert_not_called()

    @pytest.mark.asyncio
    async def test_an_event_hermes_starts_itself_leaves_the_old_message_alone(self):
        """A finished background process wakes the session with the id of the message that started it."""
        adapter = _make_adapter()
        post = _recording_session(adapter)
        event = _event()
        event.raw_message, event.internal = None, True

        await _run_lifecycle(adapter, event=event)

        post.assert_not_called()

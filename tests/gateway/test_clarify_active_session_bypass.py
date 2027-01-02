"""Regression tests for clarify replies while a gateway session is busy."""

import asyncio
import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import (
    BasePlatformAdapter,
    SendResult,
)
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionSource, build_session_key
from tests.waiting import async_wait_until


class _ClarifyBypassAdapter(BasePlatformAdapter):
    def __init__(self):
        super().__init__(PlatformConfig(enabled=True, token="test"), Platform.TELEGRAM)

    async def connect(self):
        return True

    async def disconnect(self):
        pass

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        return SendResult(success=True, message_id="text")

    async def get_chat_info(self, chat_id):
        return {"id": chat_id, "type": "private"}


def _event(text="custom answer"):
    return MessageEvent(
        text=text,
        message_type=MessageType.TEXT,
        source=SessionSource(
            platform=Platform.TELEGRAM,
            chat_id="12345",
            chat_type="private",
            user_id="user1",
        ),
        message_id="msg1",
    )


def _clear_clarify_state():
    from approval import clarify_gateway as cm

    with cm._lock:
        cm._entries.clear()
        cm._session_index.clear()


@pytest.mark.asyncio
async def test_active_session_routes_typed_choice_clarify_reply_to_runner_not_busy_queue():
    """Typed text must resolve a pending choice clarify even while the agent is busy.

    Telegram button clarifies keep the adapter session active while the agent
    thread blocks on ``wait_for_response``.  If the adapter only bypasses for
    entries already marked ``awaiting_text``, typed replies to the visible
    multi-choice prompt are handled as busy follow-ups and the clarify wait is
    never resolved.
    """
    _clear_clarify_state()
    from approval import clarify_gateway as cm

    adapter = _ClarifyBypassAdapter()
    adapter._message_handler = AsyncMock(return_value="")
    adapter._busy_session_handler = AsyncMock(return_value=True)
    event = _event("None of those are valid options")
    session_key = build_session_key(
        event.source,
        group_sessions_per_user=adapter.config.extra.get("group_sessions_per_user", True),
        thread_sessions_per_user=adapter.config.extra.get("thread_sessions_per_user", False),
    )
    adapter._active_sessions[session_key] = asyncio.Event()
    cm.register("clarify-1", session_key, "Pick one", ["A", "B"])

    await adapter.handle_message(event)

    adapter._message_handler.assert_awaited_once_with(event)
    adapter._busy_session_handler.assert_not_awaited()
    assert adapter._pending_messages == {}


@pytest.mark.asyncio
async def test_active_session_bypass_uses_profile_namespaced_key_under_multiplex():
    """Regression for issue #82975: under a named-profile multiplex, the
    adapter's clarify bypass lookup must use the SAME profile-namespaced
    session key that the runner registers pending clarifies under
    (SessionStore._generate_session_key() includes
    profile=self._resolve_profile_for_key(source)), not the legacy
    unnamespaced key. Otherwise the lookup misses, and a user's answer to
    a pending clarify is routed to the busy-session queue instead of
    resolving it -- the turn then hangs until the clarify's 3600s timeout."""
    _clear_clarify_state()
    from approval import clarify_gateway as cm

    adapter = _ClarifyBypassAdapter()
    adapter._message_handler = AsyncMock(return_value="")
    adapter._busy_session_handler = AsyncMock(return_value=True)
    event = _event("None of those are valid options")

    # A session_store configured for profile multiplexing, matching what
    # the runner's SessionStore._generate_session_key() actually produces.
    session_store = MagicMock()
    session_store._resolve_profile_for_key.return_value = "ops"
    adapter._session_store = session_store

    profile_namespaced_key = build_session_key(
        event.source,
        group_sessions_per_user=adapter.config.extra.get("group_sessions_per_user", True),
        thread_sessions_per_user=adapter.config.extra.get("thread_sessions_per_user", False),
        profile="ops",
    )
    # Sanity: the profile-namespaced key really is different from the
    # legacy unnamespaced one -- otherwise this test wouldn't distinguish
    # the fixed behavior from the bug.
    legacy_key = build_session_key(
        event.source,
        group_sessions_per_user=adapter.config.extra.get("group_sessions_per_user", True),
        thread_sessions_per_user=adapter.config.extra.get("thread_sessions_per_user", False),
    )
    assert profile_namespaced_key != legacy_key

    adapter._active_sessions[profile_namespaced_key] = asyncio.Event()
    # The runner registers the pending clarify under its own
    # profile-namespaced key, exactly as it would in a real multiplexed
    # deployment.
    cm.register("clarify-1", profile_namespaced_key, "Pick one", ["A", "B"])

    await adapter.handle_message(event)

    adapter._message_handler.assert_awaited_once_with(event)
    adapter._busy_session_handler.assert_not_awaited()
    assert adapter._pending_messages == {}


@pytest.mark.asyncio
async def test_gateway_clarify_document_reply_reaches_waiting_agent_with_file_context(
    tmp_path, monkeypatch
):
    """A PDF attached as an open-ended clarify answer must not collapse to its ID.

    Slack existing-file shares can carry a short ``F…`` text body plus a cached
    document path. The clarify intercept resolves the waiting tool directly and
    bypasses the normal inbound preprocessing path, so it must preserve the same
    document context note the agent would receive on an ordinary turn.
    """
    _clear_clarify_state()
    from gateway.run import GatewayRunner
    from approval import clarify_gateway as cm

    monkeypatch.setenv("TERMINAL_ENV", "local")
    pdf_path = tmp_path / "doc_abc_SIE_Regions_Offline_Reference.pdf"
    pdf_path.write_bytes(b"%PDF-1.7 fake")

    adapter = _ClarifyBypassAdapter()
    event = _event("F0BKY3BG6F4")
    event.message_type = MessageType.DOCUMENT
    event.media_urls = [str(pdf_path)]
    event.media_types = ["application/pdf"]

    runner = GatewayRunner.__new__(GatewayRunner)
    runner._startup_restore_in_progress = False
    runner._scale_to_zero_note_real_inbound = lambda: None
    runner._is_user_authorized = lambda source: True
    runner._session_key_for_source = lambda source: "clarify-document-session"
    runner._adapter_for_source = lambda source: adapter
    runner._update_prompt_pending = {}

    cm.register(
        "clarify-document",
        "clarify-document-session",
        "Please attach the PDF",
        None,
    )

    with patch("hermes_cli.plugins.invoke_hook", return_value=[]):
        result = await runner._handle_message(event)

    assert result == ""
    with cm._lock:
        entry = cm._entries.get("clarify-document")
    assert entry is not None
    assert entry.event.is_set()
    assert entry.response is not None
    assert "F0BKY3BG6F4" in entry.response
    assert "[The user sent a document:" in entry.response
    assert "SIE_Regions_Offline_Reference.pdf" in entry.response
    assert str(pdf_path) in entry.response


@pytest.mark.platforms("posix")
@pytest.mark.asyncio
async def test_failed_spool_unlink_leaves_clarify_answer_for_recovery(tmp_path, monkeypatch):
    from approval import clarify_gateway as cm
    from gateway import shutdown_flush
    from gateway.run import GatewayRunner

    spool = tmp_path / "pending_messages"
    spool.mkdir()
    monkeypatch.setattr(shutdown_flush, "_get_inbound_dir", lambda: spool)
    event = _event("2")
    session_key = build_session_key(event.source)
    assert shutdown_flush.record_durable_inbound_event(session_key, event)
    queued = shutdown_flush.recover_durable_inbound_events()[0]
    runner = GatewayRunner.__new__(GatewayRunner)
    runner._refused_clarify = lambda _event, _clarify_id: None
    runner._delivery_adapter_for = lambda _source: None

    spool.chmod(0o500)
    try:
        if os.access(spool, os.W_OK):
            pytest.skip("test requires directory permissions to prevent unlink")
        entry = cm.register("spooled-clarify", session_key, "Which one?", ["staging", "prod"])
        waiter = asyncio.create_task(asyncio.to_thread(cm.wait_for_response, entry.clarify_id, 10))
        try:
            await async_wait_until(lambda: entry.wait_window is not None, timeout=2)
            assert await runner._hm_clarify_reply(queued, queued.source, session_key) == ""
            recovered = shutdown_flush.recover_durable_inbound_events()
            assert [item.text for item in recovered] == ["2"]
            assert entry.response is None
            assert not entry.event.is_set()

            spool.chmod(0o700)
            answer = recovered[0]
            assert await runner._hm_clarify_reply(answer, answer.source, session_key) == ""
            assert await asyncio.wait_for(waiter, timeout=2) == "prod"
            assert shutdown_flush.recover_durable_inbound_events() == []
        finally:
            cm.resolve_gateway_clarify(entry.clarify_id, cm.CANCELLED)
            await waiter
    finally:
        spool.chmod(0o700)


DOC, IMG = ("cache/documents", "doc_abc_q3.csv", "text/csv"), ("cache/images", "img_abc_bug.png", "image/png")
VOICE = ("cache/audio", "audio_abc.ogg", "audio/ogg")
_NOTE_IMG, _NOTE_DOC = "[The user sent an image.", "[The user sent a text document: 'q3.csv'"


@pytest.mark.asyncio
@pytest.mark.parametrize("files, origin, text, typed, choices, mode, expect", [
    ([IMG], "", "", None, None, "", (_NOTE_IMG,)),  # open question, no caption
    ([IMG], "", "prod", None, "ab", "", "prod"),  # buttons, a pick
    ([IMG], "", "2", None, "ab", "numbered", "prod"),  # numbered list (no buttons), a pick
    ([IMG], "", "neither, this", None, "ab", "numbered", (_NOTE_IMG, "neither, this")),
    ([IMG], "", "", None, "ab", "", "released"),  # not a choice: a normal turn takes the file
    ([IMG], "", "skip", None, None, "", (_NOTE_IMG, "skip")),  # a word about the file
    ([IMG], "", "prod", None, "ab", "other", (_NOTE_IMG, "prod")),
    ([DOC], "", "[Content of q3.csv]:\na,b\n\n2", "2", "ab", "numbered", "prod"),  # the caption picks
    ([DOC], "", "[Content of q3.csv]:\na,b\n\nhere", "here", None, "", (_NOTE_DOC, "a,b", "here")),
    ([IMG], "quoted", "yes", None, None, "", "yes"),  # replying to a picture sends no picture
    ([IMG], "forwarded", "", None, None, "", ("[The user forwarded an image.",)),
    ([VOICE, DOC], "", "see both", None, None, "", (_NOTE_DOC, "see both", "could not be transcribed")),
    ([VOICE], "", "", None, None, "", "waiting"),
])
async def test_clarify_reply_with_a_file(tmp_path, monkeypatch, files, origin, text, typed, choices, mode, expect):
    """The waiting agent gets the files the person sent, from the asking profile's cache. Only what they
    typed is matched against the choices and shown on the answered card."""
    _clear_clarify_state()
    from contextlib import asynccontextmanager

    from approval import clarify_gateway as cm
    from gateway.run import GatewayRunner
    from gateway.run_inbound_media import audio_marker
    from hermes_constants import get_hermes_home, reset_hermes_home_override, set_hermes_home_override

    monkeypatch.setenv("TERMINAL_ENV", "local")
    cards, ops = [], tmp_path / "ops"

    class _CardAdapter(_ClarifyBypassAdapter):
        async def retire_clarify_card(self, clarify_id, notice):
            cards.append(notice)

    @asynccontextmanager
    async def ops_scope(_source):
        token = set_hermes_home_override(ops)
        try:
            yield
        finally:
            reset_hermes_home_override(token)

    async def unheard(user_text, paths, _memo=None):
        return "\n\n".join([audio_marker(None, path) for path in paths] + [user_text]), []

    adapter = _CardAdapter()
    runner = GatewayRunner.__new__(GatewayRunner)
    runner._delivery_adapter_for = lambda _source: adapter
    runner._async_profile_scope_for_source = ops_scope
    runner._enrich_message_with_transcription = unheard
    runner._refused_clarify = lambda _event, _clarify_id: None
    runner._current_session_run_generation = lambda _key: 1
    event = _event(text)
    event.message_type = MessageType.VOICE if files[0] is VOICE else MessageType.PHOTO
    event.typed_text = typed
    for folder, name, mime in files:
        path = get_hermes_home() / folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
        event.media_urls.append(str(path))
        event.media_types.append(mime)
        event.media_text_inlined.append(typed is not None)
        if origin:
            event.media_origin[str(path)] = origin
    entry = cm.register("c1", "s1", "Which one?", ["staging", "prod"] if choices else None)
    if mode:
        cm.mark_awaiting_text("c1", literal=mode == "other")

    result = await runner._hm_clarify_reply(event, event.source, "s1")

    if expect == "waiting":
        assert result == "" and not entry.event.is_set()
        return
    if expect == "released":
        assert result is None and entry.response == cm.CANCELLED
        return
    assert result == ""
    if isinstance(expect, str):
        assert entry.response == expect
    else:
        assert all(part in entry.response for part in expect)
        assert all(str(ops / folder / name) in entry.response for folder, name, _mime in files)
        assert (typed or text or "📎") in cards[0]
    assert "saved at" not in cards[0] and "[Content of" not in cards[0]


@pytest.mark.asyncio
async def test_adapters_say_whose_file_a_reply_carries(tmp_path, monkeypatch):
    """A quoted picture is not the sender's upload, and a small file's text is not what they typed."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from gateway.platforms.base import CachedMedia
    from plugins.platforms.discord.adapter_media import collect_media_by_origin
    from plugins.platforms.telegram.telegram_media_fetch import cache_replied_media
    from plugins.platforms.telegram.telegram_media_group import inline_item_text

    event = _event("yes")
    quoted = CachedMedia(path="/c/bot.png", media_type="image/png", kind="image", display_name="bot.png")
    adapter = SimpleNamespace(
        _download_observed_media=AsyncMock(return_value=("ok", quoted)),
        _attach_cached=lambda ev, cached, note, _log, retype: (
            ev.media_urls.append(cached.path), setattr(ev, "text", f"{ev.text}\n\n{note}")))
    await cache_replied_media(adapter, SimpleNamespace(reply_to_message=SimpleNamespace(voice=None)), event)
    assert (event.typed_text, event.media_origin) == ("yes", {"/c/bot.png": "quoted"})

    event = _event("2")
    inline_item_text(event, "[Content of q3.csv]:\na,b")
    assert event.typed_text == "2" and event.text.endswith("a,b\n\n2")

    async def collect(files, _others):
        return [f"/c/{f}" for f in files], ["image/png"] * len(files), [False] * len(files), None

    urls, *_rest, origins = await collect_media_by_origin(
        collect, SimpleNamespace(attachments=["mine"]), ["fwd"], ["bot"], [])
    assert urls == ["/c/mine", "/c/fwd", "/c/bot"] and origins == {"/c/fwd": "forwarded", "/c/bot": "quoted"}

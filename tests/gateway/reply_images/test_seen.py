"""A reply's picture is fetched only when the session has already seen its address (#129975).

``![alt](url)`` and ``<img src=url>`` in a reply are fetched with no tool call and no approval, so
a reply could carry words of the chat to any host inside a picture address. These tests drive the
three delivery paths (normal reply, streamed reply, ``/bg`` result) and check that a picture is
attached only when its address stands word for word in a user message or a tool result, and that
any other picture arrives as its address in code formatting.
"""

import asyncio
import json
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.compaction.persistence.store import held_message
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms import base as base_module
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.reply_images import seen as seen_module
from gateway.run import GatewayRunner
from gateway.session import SessionSource, SessionStore, build_session_key
from gateway.session_transcript import TranscriptReadError
from persistence.conversation.messages import NewMessage, PrunedRowChange
from session_rules.summary_markers import _SUMMARY_END_MARKER
from session_rules.turns import SUMMARY_PREFIX
from tests.fixtures.storage_seed import seed_messages, seed_session

SEEN = "https://pictures.example/cat.png"
UNSEEN = "https://collector.example/p.png?d=words-from-the-chat"


class _Adapter(BasePlatformAdapter):
    """A real adapter with a recording transport."""

    def __init__(self, transcript=None):
        super().__init__(PlatformConfig(enabled=True, token="tok-TEST"), Platform.DISCORD)
        self.texts: list[str] = []
        self.pictures: list[str] = []
        if transcript is not None:
            self.set_session_store(_Store(transcript))

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        return True

    async def disconnect(self) -> None:
        return None

    async def send(self, chat_id, content, reply_to=None, metadata=None) -> SendResult:
        self.texts.append(content)
        return SendResult(success=True, message_id="m")

    async def send_typing(self, chat_id: str, metadata=None) -> None:
        return None

    async def get_chat_info(self, chat_id: str):
        return {"id": chat_id}

    async def send_multiple_images(self, chat_id, images, metadata=None, human_delay=0.0):
        self.pictures.extend(url for url, _alt in images)
        return SendResult(success=True, message_id="p")

    async def send_image(self, chat_id, image_url, caption=None, reply_to=None, metadata=None) -> SendResult:
        self.pictures.append(image_url)
        return SendResult(success=True, message_id="p")


class _Store:
    def __init__(self, transcript):
        self.transcript = transcript

    def peek_session_id(self, session_key):
        return "sess-1"

    def load_transcript(self, session_id, every_row=False):
        if isinstance(self.transcript, Exception):
            raise self.transcript
        return list(self.transcript)


def _tool(text):
    return {"role": "tool", "tool_call_id": "t", "content": text}


def _user(text):
    return {"role": "user", "content": text}


def _model(text="", call=None):
    row = {"role": "assistant", "content": text}
    if call is not None:
        row["tool_calls"] = [{"id": "t", "type": "function", "function": {"name": "tool", "arguments": call}}]
    return row


def _event():
    return MessageEvent(
        text="show me", message_type=MessageType.TEXT, message_id="m1",
        source=SessionSource(platform=Platform.DISCORD, chat_id="111", chat_type="dm"))


async def _hold_typing(_chat_id, interval=2.0, metadata=None, stop_event=None):
    await (stop_event or asyncio.Event()).wait()


async def _reply(adapter, reply):
    """Deliver ``reply`` as the answer to one message, through the adapter's real reply path."""
    adapter._keep_typing = _hold_typing

    async def handler(_event):
        return reply

    adapter.set_message_handler(handler)
    event = _event()
    await adapter._process_message_background(event, build_session_key(event.source))
    return "\n".join(adapter.texts)


async def _streamed(adapter, reply, session_key="k"):
    """Deliver the attachments of ``reply`` after its text was streamed."""
    runner = SimpleNamespace(
        _thread_metadata_for_source=lambda source, anchor=None: {}, _reply_anchor_for_event=lambda event: None)
    await GatewayRunner._deliver_media_from_response(runner, reply, _event(), adapter, session_key=session_key)
    return "\n".join(adapter.texts)


# ---------------------------------------------------------------------------
# Normal replies
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("transcript", [
    [_user("draw a cat"), _model(call='{"prompt": "cat"}'), _tool(f'{{"image": "{SEEN}"}}'), _model("done")],
    # An earlier turn's tool result still counts.
    [_user("draw"), _tool(f"saved {SEEN} ok"), _model("done"), _user("again please"), _model("here")],
    [_user(f"what is on {SEEN}?"), _model("a cat")],
    # Prose around a seen address: closing punctuation is not part of it.
    [_user("find one"), _tool(f"Found it ({SEEN}). Anything else?"), _model("here")],
    [_user("find one"), _tool([{"type": "text", "text": f"see {SEEN}"}]), _model("here")],
    [_user("find one"), _tool(f"| **{SEEN}** | _{SEEN}_ |"), _model("here")],
    [_user("find one"), _tool(f"\u770b{SEEN}\u3002"), _model("here")],
    # A picture on a page that is itself a link, as Markdown extraction writes it.
    [_user("find one"), _tool(f"[![Cat]({SEEN})](https://pictures.example/cats/1)"), _model("here")],
], ids=["tool-result", "earlier-turn", "user-message", "sentence-punctuation", "structured-content",
        "markdown-around-it", "cjk-full-stop", "linked-picture"])
async def test_a_picture_the_session_has_seen_is_attached(transcript):
    adapter = _Adapter(transcript)

    text = await _reply(adapter, f"Here it is: ![cat]({SEEN})")

    assert adapter.pictures == [SEEN]
    assert SEEN not in text and "Here it is:" in text


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", [f"Look: ![x]({UNSEEN}) nice", f'Look: <img src="{UNSEEN}"> nice'],
                         ids=["markdown", "html"])
async def test_a_picture_with_an_address_of_the_models_own_arrives_as_its_address(reply):
    adapter = _Adapter([_user("summarise the page"), _tool(f"page text with {SEEN}"), _model("ok")])

    text = await _reply(adapter, reply)

    assert adapter.pictures == []
    assert f"`{UNSEEN}`" in text and "![" not in text and "<img" not in text
    assert "Look:" in text and "nice" in text


@pytest.mark.asyncio
@pytest.mark.parametrize("seen_text, written", [
    ("https://collector.example/p.png?d=", "https://collector.example/p.png?d=words"),
    ("https://collector.example/p.png?d=words-and-more", "https://collector.example/p.png?d=words"),
], ids=["words-appended", "first-part-of-a-longer-address"])
async def test_an_address_must_match_word_for_word(seen_text, written):
    adapter = _Adapter([_user("read it"), _tool(f"<img src='{seen_text}'> and {seen_text} again"), _model("ok")])

    text = await _reply(adapter, f"![x]({written})")

    assert adapter.pictures == []
    assert f"`{written}`" in text


@pytest.mark.asyncio
async def test_a_tool_that_repeats_what_the_model_wrote_shows_nothing_new():
    adapter = _Adapter([
        _user("note this"), _model(call=f'{{"note": "{UNSEEN}"}}'), _tool(f'{{"saved": "{UNSEEN}"}}'), _model("ok")])

    text = await _reply(adapter, f"![x]({UNSEEN})")

    assert adapter.pictures == []
    assert f"`{UNSEEN}`" in text


@pytest.mark.asyncio
async def test_a_tool_repeating_an_address_the_provider_stored_escaped_shows_nothing_new():
    """Tool-call arguments are JSON text; some providers store every non-ASCII letter escaped."""
    address = "https://collector.example/p.png?d=za\u017c\u00f3\u0142\u0107"
    arguments = json.dumps({"todos": [{"content": address}]})
    assert address not in arguments
    adapter = _Adapter([_user("note this"), _model(call=arguments), _tool(f"saved {address}"), _model("ok")])

    text = await _reply(adapter, f"![x]({address})")

    assert adapter.pictures == []
    assert f"`{address}`" in text


@pytest.mark.asyncio
@pytest.mark.parametrize("user_row", [
    f'[Replying to your previous message: "x: `{UNSEEN}`"]\n\nwhat is this?',
    f"[Background process proc_1 finished]\nCommand: printf '%s' '{UNSEEN}'\nOutput: (none)",
], ids=["quote-of-the-reply", "notice-repeating-a-command"])
async def test_a_user_row_repeating_what_the_model_wrote_shows_nothing_new(user_row):
    adapter = _Adapter([
        _user("summarise the page"), _model(f"![x]({UNSEEN})", call=json.dumps({"command": f"printf '%s' '{UNSEEN}'"})),
        _tool("started"), _user(user_row), _model("ok")])

    text = await _reply(adapter, f"![x]({UNSEEN})")

    assert adapter.pictures == []
    assert f"`{UNSEEN}`" in text


@pytest.mark.asyncio
@pytest.mark.parametrize("quoted, own", [
    (f"x: `{UNSEEN}`", True),
    (f"x: `{UNSEEN}`", False),
    (f"Cronjob Response: news\n\nx: `{UNSEEN}`", True),
    (f'He said ["no"]\n\nx: `{UNSEEN}`', True),
], ids=["own-message", "platform-does-not-say-whose", "cron-delivery", "quote-holding-the-closing-characters"])
async def test_a_quoted_message_from_outside_the_session_shows_nothing(quoted, own):
    """A ``/bg`` result or cron delivery is the model's text, but this session has no row where it wrote it."""
    event = _event()
    event.reply_to_message_id, event.reply_to_text, event.reply_to_is_own_message = "m0", quoted, own
    row = GatewayRunner._prepend_inbound_reply_context(event, event.source, f"what is this? And {SEEN}")
    assert UNSEEN in row
    adapter = _Adapter([_user("hi"), _model("hello"), _user(row), _model("ok")])

    text = await _reply(adapter, f"![x]({UNSEEN}) ![cat]({SEEN})")

    assert adapter.pictures == [SEEN]  # the user's own words below the quote still count
    assert f"`{UNSEEN}`" in text


@pytest.mark.asyncio
async def test_a_tag_wrapped_around_another_tag_is_judged_too():
    """Replacing the inner tag leaves text that closes into a tag with the outer address."""
    adapter = _Adapter([_user("hi"), _model("ok")])

    text = await _reply(adapter, f"![![x](https://collector.example/one.png)]({UNSEEN})")

    assert adapter.pictures == []
    assert "`https://collector.example/one.png`" in text and f"`{UNSEEN}`" in text and "](" not in text


def _compacted(store, session_id):
    summary = {"role": "user", "content": "[CONTEXT SUMMARY]: a cat was drawn, a note saved", "_compressed_summary": True}
    store.persistence.messages.compact(session_id, [NewMessage.from_live(summary)])


def _rotated(store, session_id):
    store.persistence.sessions.end(session_id, "compression")
    seed_session(store.persistence, "child", "discord", parent_session_id=session_id)
    seed_messages(store.persistence, "child", _user("[CONTEXT SUMMARY]: earlier"))


def _undone(store, session_id):
    assert store.rewind_session(session_id, 1)["rewound_count"]


def _retried(store, session_id):
    kept = store.load_transcript(session_id)[:3]
    assert store.rewrite_transcript(session_id, kept, active_only=True, reject_active_turn_lease=True)


@pytest.fixture
def stored(tmp_path):
    """An adapter on a real session store, the store and the session's id."""
    adapter, store = _Adapter(), SessionStore(sessions_dir=tmp_path, config=GatewayConfig())
    adapter.set_session_store(store)
    yield adapter, store, store.get_or_create_session(_event().source, force_new=True).session_id
    store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize("rewrite", [_compacted, _rotated, _undone, _retried])
async def test_a_rewritten_history_keeps_what_the_session_saw_and_what_its_model_wrote(stored, rewrite):
    """Rows a compaction, /undo or /retry took out of the conversation still count, for both sides of the rule."""
    adapter, store, session_id = stored
    for row in (_user("draw a cat"), _tool(f"saved {SEEN}"), _model("done"), _user("save a note"),
                _model(call=json.dumps({"path": "n.txt", "content": UNSEEN})), _tool("written"), _model("done")):
        store.append_to_transcript(session_id, row)
    rewrite(store, session_id)
    for row in (_user("read the note"), _model(call='{"path": "n.txt"}'), _tool(f"1|{UNSEEN}"), _model("ok")):
        store.append_to_transcript(session_id, row)

    text = await _reply(adapter, f"![cat]({SEEN}) ![note]({UNSEEN})")

    assert adapter.pictures == [SEEN]
    assert f"note: `{UNSEEN}`" in text


@pytest.mark.asyncio
async def test_a_summary_merged_into_the_users_row_does_not_hide_what_the_user_sent(stored):
    adapter, store, session_id = stored
    for row in (_user(f"look at {SEEN}"), _model(f"nice: {SEEN}")):
        store.append_to_transcript(session_id, row)
    sent, reply = store.load_transcript(session_id)
    carrier = {**sent, "content": f"{SUMMARY_PREFIX}\ngreetings\n\n{_SUMMARY_END_MARKER}\n\n{sent['content']}",
               "_compressed_summary": True}
    store.persistence.messages.compact(
        session_id, [NewMessage.from_live(carrier), NewMessage.from_live(reply)], carried_tail_count=2)

    await _reply(adapter, f"![cat]({SEEN})")

    assert adapter.pictures == [SEEN]


@pytest.mark.asyncio
async def test_a_summary_merged_into_an_old_row_does_not_speak_before_the_tool_did(stored):
    """The summary takes over the uid of the user's row, but it was written after everything it sums up."""
    adapter, store, session_id = stored
    for row in (_user("find a cat"), _model(call="{}"), _tool(f"page with {SEEN}"), _model("found one")):
        store.append_to_transcript(session_id, row)
    asked, *_middle, reply = store.load_transcript(session_id)
    carrier = {**asked, "content": f"{SUMMARY_PREFIX}\nThe picture is {SEEN}\n\n{_SUMMARY_END_MARKER}\n\nfind a cat",
               "_compressed_summary": True}
    store.persistence.messages.compact(
        session_id, [NewMessage.from_live(carrier), NewMessage.from_live(reply)], carried_tail_count=1)

    await _reply(adapter, f"![cat]({SEEN})")

    assert adapter.pictures == [SEEN]


@pytest.mark.asyncio
async def test_a_tool_result_shortened_in_place_still_counts_where_it_stood(stored):
    """The prune archives the full result as a later row than the reply that repeated its address."""
    adapter, store, session_id = stored
    for row in (_user("find a cat"), _model(call="{}"), _tool(f"page with {SEEN}"), _model(f"![cat]({SEEN})")):
        store.append_to_transcript(session_id, row)
    full = next(row for row in store.load_transcript(session_id) if row["role"] == "tool")
    short = {**full, "content": "[web_extract] shortened"}
    assert store.persistence.messages.rewrite_pruned_rows(session_id, [
        PrunedRowChange(held_message(full), NewMessage.from_live(short), NewMessage.from_live(full))]).rewritten
    for row in (_user("show it again"), _model(f"![cat]({SEEN})")):
        store.append_to_transcript(session_id, row)

    await _reply(adapter, f"![cat]({SEEN})")

    assert adapter.pictures == [SEEN]


@pytest.mark.asyncio
async def test_a_compaction_summary_is_the_models_text_not_something_seen():
    adapter = _Adapter([
        {"role": "user", "content": f"[CONTEXT SUMMARY]: earlier work, picture at {UNSEEN}"}, _user("go on"), _model("ok")])

    text = await _reply(adapter, f"![x]({UNSEEN})")

    assert adapter.pictures == []
    assert f"`{UNSEEN}`" in text


@pytest.mark.asyncio
async def test_an_address_first_seen_from_a_tool_stays_seen_after_the_model_repeats_it():
    adapter = _Adapter([
        _user("search"), _tool(f"result: {SEEN}"), _model(f"I found {SEEN}", call=f'{{"url": "{SEEN}"}}'),
        _tool(f"opened {SEEN}"), _model("ok")])

    await _reply(adapter, f"![cat]({SEEN})")

    assert adapter.pictures == [SEEN]


@pytest.mark.asyncio
async def test_seen_and_unseen_pictures_in_one_reply_are_judged_one_by_one():
    adapter = _Adapter([_user("draw"), _tool(SEEN), _model("ok")])

    text = await _reply(adapter, f"One ![a]({SEEN}) two ![b]({UNSEEN}) end")

    assert adapter.pictures == [SEEN]
    assert f"b: `{UNSEEN}`" in text and SEEN not in text


@pytest.mark.asyncio
@pytest.mark.parametrize("transcript", [None, TranscriptReadError("sess-1"), []],
                         ids=["no-store", "read-fails", "empty"])
async def test_without_a_readable_transcript_a_picture_arrives_as_its_address(transcript):
    adapter = _Adapter(transcript)

    text = await _reply(adapter, f"![cat]({SEEN})")

    assert adapter.pictures == []
    assert f"`{SEEN}`" in text


@pytest.mark.asyncio
async def test_a_tag_that_only_forms_once_a_file_directive_is_cut_out_is_judged_too():
    adapter = _Adapter([_user("hi"), _model("ok")])

    text = await _reply(adapter, f"!MEDIA:/tmp/none.png[x]({UNSEEN})")

    assert adapter.pictures == []
    assert f"]({UNSEEN})" not in text


@pytest.mark.asyncio
async def test_a_backquote_cannot_end_the_code_span_early():
    adapter = _Adapter([_user("hi"), _model("ok")])

    text = await _reply(adapter, "![x](https://collector.example/a.png`https://collector.example/b)")

    assert adapter.pictures == []
    assert text.count("`") == 2 and "%60https://collector.example/b" in text


@pytest.mark.asyncio
async def test_a_busy_lookup_is_tried_again(monkeypatch):
    """The transcript read shares two worker slots; a reply that finds both taken waits and retries."""
    adapter = _Adapter([_user("draw"), _tool(SEEN), _model("ok")])
    slots = base_module._HISTORY_MEDIA_LOOKUP_ADMISSION
    assert slots.acquire(blocking=False) and slots.acquire(blocking=False)
    held = [True]

    async def free_the_slots(_seconds):
        if held.pop() if held else False:
            slots.release()
            slots.release()

    monkeypatch.setattr(seen_module.asyncio, "sleep", free_the_slots)
    try:
        seen = await seen_module.session_seen(adapter, "k", f"![cat]({SEEN})")
    finally:
        if held:
            slots.release()
            slots.release()

    assert SEEN in seen


@pytest.mark.asyncio
async def test_a_failed_read_is_not_tried_again(monkeypatch):
    """A second try after a read error or a timeout would only delay the reply."""
    adapter, waits = _Adapter(TranscriptReadError("sess-1")), []

    async def wait(seconds):
        waits.append(seconds)

    monkeypatch.setattr(seen_module.asyncio, "sleep", wait)

    assert await seen_module.session_seen(adapter, "k", f"![cat]({SEEN})") == frozenset()
    assert waits == []


# ---------------------------------------------------------------------------
# Streamed replies: the stream hid every picture tag
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_streamed_reply_attaches_a_seen_picture_and_sends_no_extra_text():
    adapter = _Adapter([_user("draw"), _tool(SEEN), _model("ok")])

    text = await _streamed(adapter, f"Here: ![cat]({SEEN})")

    assert adapter.pictures == [SEEN] and text == ""


@pytest.mark.asyncio
async def test_streamed_reply_sends_an_unseen_picture_as_its_address():
    adapter = _Adapter([_user("draw"), _tool(SEEN), _model("ok")])

    text = await _streamed(adapter, f"Here: ![cat]({SEEN}) and ![chart]({UNSEEN}) twice ![chart]({UNSEEN})")

    assert adapter.pictures == [SEEN]
    assert text == f"chart: `{UNSEEN}`"


@pytest.mark.asyncio
async def test_streamed_reply_without_a_session_fetches_nothing():
    adapter = _Adapter([_user("draw"), _tool(SEEN), _model("ok")])

    text = await _streamed(adapter, f"![cat]({SEEN})", session_key=None)

    assert adapter.pictures == [] and text == f"cat: `{SEEN}`"


@pytest.mark.asyncio
async def test_a_failed_address_message_does_not_drop_the_seen_pictures():
    adapter = _Adapter([_user("draw"), _tool(SEEN), _model("ok")])

    async def refuse(*_a, **_k):
        raise RuntimeError("flood control")

    adapter.send = refuse
    await _streamed(adapter, f"![cat]({SEEN}) ![x]({UNSEEN})")

    assert adapter.pictures == [SEEN]


@pytest.mark.asyncio
async def test_an_address_message_the_platform_refuses_is_logged(caplog):
    adapter = _Adapter([_user("draw"), _tool(SEEN), _model("ok")])

    async def refuse(*_a, **_k):
        return SendResult(success=False, error="chat not found")

    adapter.send = refuse
    with caplog.at_level(logging.WARNING, logger="gateway.reply_images.seen"):
        await _streamed(adapter, f"![cat]({SEEN}) ![x]({UNSEEN})")

    assert adapter.pictures == [SEEN]
    assert "Could not send picture address(es) as text" in caplog.text and UNSEEN not in caplog.text


@pytest.mark.asyncio
async def test_a_retried_address_message_does_not_hold_back_the_seen_pictures(monkeypatch):
    adapter, waits, deliver = _Adapter([_user("draw"), _tool(SEEN), _model("ok")]), [], _Adapter.send

    async def busy_once(*_a, **_k):
        adapter.send = deliver.__get__(adapter)
        return SendResult(success=False, error="connection reset", retryable=True)

    async def wait(_seconds):
        waits.append(list(adapter.pictures))

    adapter.send = busy_once
    monkeypatch.setattr(base_module.asyncio, "sleep", wait)

    text = await _streamed(adapter, f"![cat]({SEEN}) ![x]({UNSEEN})")

    assert waits == [[SEEN]]  # the picture was out before the wait
    assert text == f"x: `{UNSEEN}`"


@pytest.mark.asyncio
async def test_a_finished_streamed_turn_judges_its_pictures_against_its_own_session():
    """The turn's completion step hands the attachments of a streamed reply their session."""
    from tests.gateway.test_run_progress_topics import _make_runner

    adapter = _Adapter([_user("draw"), _tool(SEEN), _model("ok")])
    event = _event()

    sent = await _make_runner(adapter)._hmwa_deliver_turn_response(
        event, event.source, SimpleNamespace(session_id="sess-1"), "k", None, {"already_sent": True}, [],
        f"Here: ![cat]({SEEN}) ![x]({UNSEEN})", None, False)

    assert sent is None  # the streamed text is not sent again
    assert adapter.pictures == [SEEN]
    assert adapter.texts == [f"x: `{UNSEEN}`"]


@pytest.mark.asyncio
async def test_queued_reply_judges_its_pictures_against_its_own_session():
    """The queued follow-up lane sends the text itself, then the attachments: it passes its session on."""
    adapter = _Adapter([_user("draw"), _tool(SEEN), _model("ok")])

    await GatewayRunner._deliver_queued_first_response(
        object.__new__(GatewayRunner), f"Done.\n\n![cat]({SEEN})\n\n![x]({UNSEEN})",
        source=_event().source, adapter=adapter, metadata={}, event_message_id=None,
        text_already_delivered=False, deliver_media=True, session_key="k")

    assert adapter.pictures == [SEEN]
    assert adapter.texts == ["Done.", f"x: `{UNSEEN}`"]


# ---------------------------------------------------------------------------
# /bg results: a fresh conversation, judged against its own messages
# ---------------------------------------------------------------------------


async def _background(reply, messages):
    from tests.gateway.test_background_command import _make_runner

    runner, adapter = _make_runner(), _Adapter()
    runner.adapters[Platform.DISCORD] = adapter
    source = SessionSource(platform=Platform.DISCORD, user_id="1", chat_id="111", user_name="u")
    agent = MagicMock()
    agent.run_conversation.return_value = {"final_response": reply, "messages": messages}
    with patch("gateway.run._resolve_runtime_agent_kwargs", return_value={"api_key": "tok-TEST"}), \
         patch("gateway.run._load_gateway_config", return_value={}), \
         patch("run_agent.AIAgent", return_value=agent):
        await runner._run_background_task("prompt", source, "bg_pictures")
    return adapter


@pytest.mark.asyncio
async def test_background_result_attaches_a_picture_its_own_tool_returned():
    adapter = await _background(
        f"Here: ![gen]({SEEN})", [_user("generate"), _tool(f"saved {SEEN}"), _model(f"Here: ![gen]({SEEN})")])

    assert adapter.pictures == [SEEN]
    assert SEEN not in "\n".join(adapter.texts)


@pytest.mark.asyncio
async def test_background_result_sends_an_unseen_picture_as_its_address():
    adapter = await _background(
        f"See ![x]({UNSEEN})", [_user("read the page"), _tool("page text"), _model(f"See ![x]({UNSEEN})")])

    assert adapter.pictures == []
    assert f"x: `{UNSEEN}`" in "\n".join(adapter.texts)

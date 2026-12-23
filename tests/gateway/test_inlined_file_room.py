"""Text files that adapters inline into a message must fit the room left in the context.

Each adapter inlines a text file of up to 100 KB, whatever the window and however full the chat, and an
album multiplies that. The shared inbound step keeps what fits and leaves the rest as a path note.
"""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent import context_default_record
from agent.model_metadata import estimate_tokens_rough
from agent.usage_anchor import capture_usage_anchor
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource

HISTORY = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
SOURCE = SessionSource(platform=Platform.TELEGRAM, chat_id="1", chat_type="dm", user_id="1", user_name="T")
KB_100 = 100 * 1024


def _runner(window=200_000, used=0, anchor=None):
    class Runner(GatewayRunner):
        persistence = SimpleNamespace(read_only=False, sessions=SimpleNamespace(get_model_config_value=lambda *_: anchor))

    runner = object.__new__(Runner)
    runner.config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="t")})
    runner.adapters = {}
    runner.session_store = SimpleNamespace(
        lookup_by_session_key=lambda _key: SimpleNamespace(session_id="s", last_prompt_tokens=used))
    runner._resolve_session_agent_runtime = lambda **_: ("room-test-model", {"base_url": ""})
    runner._inbound_model_context_length = AsyncMock(return_value=window)
    return runner


async def _prepare(runner, event, history=HISTORY):
    return await runner._prepare_inbound_message_text(event=event, source=SOURCE, history=history, session_key="k")


def _event(tmp_path, sizes, caption="compare these"):
    paths, blocks = [], []
    for n, size in enumerate(sizes):
        path = tmp_path / f"doc_{n:012d}_f{n}.txt"
        path.write_text(f"BODY{n} ".ljust(size, "x"))
        paths.append(str(path))
        blocks.append(f"[Content of f{n}.txt]:\n{path.read_text()}")
    return MessageEvent(text="\n\n".join([*blocks, caption]), message_type=MessageType.DOCUMENT, source=SOURCE,
                        media_urls=paths, media_types=["text/plain"] * len(paths), media_text_inlined=[True] * len(paths))


async def _telegram_album(tmp_path, monkeypatch, bodies, caption):
    from plugins.platforms.telegram.adapter import TelegramAdapter
    from tests.gateway.test_telegram_documents import _make_document, _make_file_obj, _make_message, _make_update
    from tests.waiting import async_wait_until

    monkeypatch.setattr("gateway.platforms.base.DOCUMENT_CACHE_DIR", tmp_path / "docs")
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="t", extra={"media_group_wait_seconds": 0.5}))
    adapter.handle_message = AsyncMock()
    adapter._is_callback_user_authorized = lambda user_id, **_kw: True
    for n, body in enumerate(bodies):
        doc = _make_document(file_name=f"f{n}.txt", mime_type="text/plain", file_size=len(body), file_obj=_make_file_obj(body))
        message = _make_message(document=doc, caption=None if n else caption, media_group_id="mg")
        await adapter._handle_media_message(_make_update(message), MagicMock())
    await async_wait_until(lambda: adapter.handle_message.await_count, timeout=5)
    return adapter.handle_message.await_args.args[0]


@pytest.mark.asyncio
async def test_telegram_album_of_ten_files_fits_the_room_left(tmp_path, monkeypatch):
    """Ten 40 KB files are 100K estimated tokens; a 200K chat at 100K has room for 70K at the 1.5x margin."""
    bodies = [f"BODY{n} ".encode().ljust(40_000, b"x") + b"\r\n" for n in range(10)]
    event = await _telegram_album(tmp_path, monkeypatch, bodies, "compare these")
    assert event.media_text_inlined == [True] * 10  # the adapter still inlines all ten

    text = await _prepare(_runner(used=100_000), event)

    kept = [n for n in range(10) if f"BODY{n} " in text]
    assert kept and [i for i, flag in enumerate(event.media_text_inlined) if flag] == kept
    assert 100_000 + estimate_tokens_rough(event.text) * 1.5 <= 170_000
    assert text.count("Its content is not inlined here") == 10 - len(kept)
    assert all(path in text for path in event.media_urls)
    assert text.count("compare these") == 1  # the caption sits beside the first file


@pytest.mark.asyncio
async def test_one_file_takes_at_most_a_tenth_of_the_window(tmp_path):
    """The big file goes to a path note; the small one beside it stays, even in an empty chat."""
    event = _event(tmp_path, [KB_100, 2_000])
    text = await _prepare(_runner(), event, history=[])
    assert event.media_text_inlined == [False, True]
    assert "BODY0" not in text and "BODY1" in text and event.media_urls[0] in text
    big_window = _event(tmp_path, [KB_100, 2_000])
    await _prepare(_runner(window=1_000_000), big_window, history=[])
    assert big_window.media_text_inlined == [True, True]


@pytest.mark.asyncio
async def test_typed_text_is_never_cut_and_counts_against_the_room(tmp_path):
    typed = "my own words " * 20_000  # 65K estimated tokens
    event = _event(tmp_path, [30_000], caption=typed)
    text = await _prepare(_runner(used=100_000), event)
    assert event.media_text_inlined == [False] and event.text == typed and typed in text
    short = _event(tmp_path, [30_000])
    await _prepare(_runner(used=100_000), short)
    assert short.media_text_inlined == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize("window, used, defaulted", [(200_000, 0, False), (200_000, -1, False), (200_000, 160_000, True), (0, 160_000, False)],
                         ids=["no-usage", "just-compacted", "guessed-window", "no-window"])
async def test_unknown_window_or_usage_changes_nothing(tmp_path, monkeypatch, window, used, defaulted):
    if defaulted:
        key = context_default_record._key("room-test-model", "")
        monkeypatch.setitem(context_default_record._RECORDS, key, window)
    event = _event(tmp_path, [KB_100] * 3)
    before = event.text
    text = await _prepare(_runner(window=window, used=used), event)
    assert event.text == before and before in text and event.media_text_inlined == [True] * 3


@pytest.mark.asyncio
async def test_queued_follow_up_reads_the_fresh_count_not_the_last_turns(tmp_path):
    """The session entry is written only after the whole chain of queued turns; the usage anchor is current."""
    anchor = json.loads(json.dumps(capture_usage_anchor(165_000, 1_000, HISTORY)))
    event = _event(tmp_path, [30_000])
    await _prepare(_runner(used=20_000, anchor=anchor), event)
    assert event.media_text_inlined == [False]


@pytest.mark.asyncio
async def test_prepared_voice_text_loses_the_same_file(tmp_path):
    event = _event(tmp_path, [KB_100])
    event._gateway_pending_stt_text = f'"spoken words"\n\n{event.text}'
    text = await _prepare(_runner(used=160_000), event)
    assert "BODY0" not in text and "spoken words" in text and "compare these" in text


@pytest.mark.asyncio
async def test_file_the_sandbox_cannot_open_stays_inlined(tmp_path, monkeypatch):
    monkeypatch.setattr("gateway.run_inbound_media.to_agent_visible_cache_path", lambda *_a, **_k: None)
    event = _event(tmp_path, [KB_100])
    await _prepare(_runner(used=160_000), event)
    assert event.media_text_inlined == [True] and "BODY0" in event.text


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", ["whatsapp", "whatsapp_cloud"])
async def test_whatsapp_text_reads_differently_from_the_bytes(tmp_path, platform):
    """WhatsApp drops a BOM and folds CRLF, so the inlined text is not the file's bytes."""
    path = tmp_path / "doc_000000000000_notes.txt"
    path.write_bytes(b"\xef\xbb\xbfBODY\r\n" + b"line\r\n" * 10_000)
    if platform == "whatsapp":
        from plugins.platforms.whatsapp.adapter import WhatsAppAdapter as Adapter
        body, flags = Adapter._inject_document_text(SimpleNamespace(name="whatsapp"), [str(path)], "look")
    else:
        from plugins.platforms.whatsapp_cloud.adapter import WhatsAppCloudAdapter as Adapter
        body, flags = Adapter._inject_document_text([str(path)], "look")
    assert flags == [True]
    event = MessageEvent(text=body, message_type=MessageType.DOCUMENT, source=SOURCE, media_urls=[str(path)],
                         media_types=["text/plain"], media_text_inlined=flags)
    await _prepare(_runner(used=160_000), event)
    assert event.text == "look" and event.media_text_inlined == [False]

"""Matrix photo-burst and text+photo batching tests.

Matrix clients such as Element X send each image in a multi-photo selection as a
separate ``m.image`` event (and any accompanying question as a separate ``m.text``
event). Driven through the real ``_on_room_message`` entry point so room gating,
media download, and batch flush run in production order.
"""

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import PlatformConfig
from gateway.platforms.event import MessageType
from plugins.platforms.matrix.adapter import MatrixAdapter
from tests.waiting import async_wait_until


def _make_adapter(*, delay: float = 0.08, dm: bool = True) -> MatrixAdapter:
    adapter = MatrixAdapter(PlatformConfig(
        enabled=True,
        token="syt_test_token",
        extra={
            "homeserver": "https://matrix.example.org",
            "user_id": "@hermes:example.org",
            "auto_thread": False,
        },
    ))
    adapter._startup_ts = time.time() - 10
    adapter._text_batch_delay_seconds = delay
    adapter._photo_batch_delay_seconds = delay
    adapter.handle_message = AsyncMock()
    adapter._client = None
    adapter._background_read_receipt = lambda *_a, **_kw: None
    adapter._is_dm_room = AsyncMock(return_value=dm)
    adapter._get_display_name = AsyncMock(side_effect=lambda _room, sender: sender.split(":")[0].lstrip("@"))
    adapter._resolve_room_identity = AsyncMock(return_value=SimpleNamespace(
        display_name="Money" if dm else "Group Room",
        room_topic=None,
        server_name="example.org",
        chat_type="dm" if dm else "group",
    ))
    return adapter


def _image_event(
    event_id: str,
    url: str,
    *,
    body: str = "screenshot.png",
    sender: str = "@alice:example.org",
    room_id: str = "!dm:example.org",
    reply_to: str | None = None,
):
    content = {
        "msgtype": "m.image",
        "body": body,
        "url": url,
        "info": {"mimetype": "image/png", "size": 1024},
    }
    if reply_to:
        content["m.relates_to"] = {"m.in_reply_to": {"event_id": reply_to}}
    return SimpleNamespace(
        sender=sender,
        event_id=event_id,
        room_id=room_id,
        timestamp=int(time.time() * 1000),
        content=content,
    )


def _text_event(
    event_id: str,
    body: str,
    *,
    sender: str = "@alice:example.org",
    room_id: str = "!dm:example.org",
    reply_to: str | None = None,
):
    content = {"msgtype": "m.text", "body": body}
    if reply_to:
        content["m.relates_to"] = {"m.in_reply_to": {"event_id": reply_to}}
    return SimpleNamespace(
        sender=sender,
        event_id=event_id,
        room_id=room_id,
        timestamp=int(time.time() * 1000),
        content=content,
    )


def _file_event(event_id: str, url: str, *, body: str = "report.pdf", sender: str = "@alice:example.org"):
    return SimpleNamespace(
        sender=sender,
        event_id=event_id,
        room_id="!dm:example.org",
        timestamp=int(time.time() * 1000),
        content={
            "msgtype": "m.file",
            "body": body,
            "url": url,
            "info": {"mimetype": "application/pdf", "size": 2048},
        },
    )


@pytest.mark.asyncio
async def test_three_images_in_burst_merge_into_one_turn():
    adapter = _make_adapter()
    paths = {
        "mxc://example.org/1": "/tmp/img1.png",
        "mxc://example.org/2": "/tmp/img2.png",
        "mxc://example.org/3": "/tmp/img3.png",
    }
    adapter._download_and_cache_media = AsyncMock(side_effect=lambda url, *_a: paths[url])

    await asyncio.gather(
        adapter._on_room_message(_image_event("$img1", "mxc://example.org/1", body="1.png")),
        adapter._on_room_message(_image_event("$img2", "mxc://example.org/2", body="2.png")),
        adapter._on_room_message(_image_event("$img3", "mxc://example.org/3", body="3.png")),
    )
    await async_wait_until(lambda: adapter.handle_message.await_count >= 1, timeout=3)

    assert adapter.handle_message.await_count == 1
    dispatched = adapter.handle_message.await_args_list[0].args[0]
    assert dispatched.message_type == MessageType.PHOTO
    assert dispatched.text == ""
    assert dispatched.media_urls == ["/tmp/img1.png", "/tmp/img2.png", "/tmp/img3.png"]
    assert dispatched.media_types == ["image/png", "image/png", "image/png"]


@pytest.mark.asyncio
@pytest.mark.parametrize("order", ["photos_then_text", "text_then_photos"])
async def test_images_and_text_in_either_order_merge_into_one_turn(order):
    adapter = _make_adapter()
    paths = {
        "mxc://example.org/1": "/tmp/img1.png",
        "mxc://example.org/2": "/tmp/img2.png",
    }
    adapter._download_and_cache_media = AsyncMock(side_effect=lambda url, *_a: paths[url])

    if order == "photos_then_text":
        await adapter._on_room_message(_image_event("$img1", "mxc://example.org/1", body="1.png"))
        await adapter._on_room_message(_image_event("$img2", "mxc://example.org/2", body="2.png"))
        await adapter._on_room_message(_text_event("$txt1", "Reconcile these screenshots"))
    else:
        await adapter._on_room_message(_text_event("$txt1", "Reconcile these screenshots"))
        await adapter._on_room_message(_image_event("$img1", "mxc://example.org/1", body="1.png"))
        await adapter._on_room_message(_image_event("$img2", "mxc://example.org/2", body="2.png"))

    await async_wait_until(lambda: adapter.handle_message.await_count >= 1, timeout=3)

    assert adapter.handle_message.await_count == 1
    dispatched = adapter.handle_message.await_args_list[0].args[0]
    assert dispatched.message_type == MessageType.PHOTO
    assert dispatched.text == "Reconcile these screenshots"
    assert dispatched.media_urls == ["/tmp/img1.png", "/tmp/img2.png"]


@pytest.mark.asyncio
async def test_slow_photo_download_holds_preceding_text_until_download_completes():
    adapter = _make_adapter(delay=0.05)
    download_started = asyncio.Event()
    release_download = asyncio.Event()

    async def slow_download(url, *_a):
        download_started.set()
        await release_download.wait()
        return "/tmp/slow.png"

    adapter._download_and_cache_media = AsyncMock(side_effect=slow_download)

    await adapter._on_room_message(_text_event("$txt1", "Check this bank screenshot"))
    photo_task = asyncio.create_task(
        adapter._on_room_message(_image_event("$img1", "mxc://example.org/slow", body="bank.png"))
    )
    await download_started.wait()
    # Let the text batch's quiet timer elapse while the encrypted download is still in flight.
    await asyncio.sleep(0.15)  # health: allow HX013 -- download outlasting the 0.05 s quiet delay IS the race
    assert adapter.handle_message.await_count == 0

    release_download.set()
    await photo_task
    await async_wait_until(lambda: adapter.handle_message.await_count >= 1, timeout=3)

    assert adapter.handle_message.await_count == 1
    dispatched = adapter.handle_message.await_args_list[0].args[0]
    assert dispatched.message_type == MessageType.PHOTO
    assert dispatched.text == "Check this bank screenshot"
    assert dispatched.media_urls == ["/tmp/slow.png"]


@pytest.mark.asyncio
async def test_different_senders_in_same_room_do_not_merge():
    adapter = _make_adapter(dm=False)
    adapter._require_mention = False
    paths = {
        "mxc://example.org/a": "/tmp/a.png",
        "mxc://example.org/b": "/tmp/b.png",
    }
    adapter._download_and_cache_media = AsyncMock(side_effect=lambda url, *_a: paths[url])

    await asyncio.gather(
        adapter._on_room_message(_image_event("$imgA", "mxc://example.org/a", sender="@alice:example.org", room_id="!grp:example.org")),
        adapter._on_room_message(_image_event("$imgB", "mxc://example.org/b", sender="@bob:example.org", room_id="!grp:example.org")),
    )
    await async_wait_until(lambda: adapter.handle_message.await_count >= 2, timeout=3)

    assert adapter.handle_message.await_count == 2
    by_sender = {c.args[0].user_id: c.args[0].media_urls for c in adapter.handle_message.await_args_list}
    assert by_sender == {
        "@alice:example.org": ["/tmp/a.png"],
        "@bob:example.org": ["/tmp/b.png"],
    }


@pytest.mark.asyncio
async def test_conflicting_reply_targets_flush_separately():
    adapter = _make_adapter()
    paths = {
        "mxc://example.org/1": "/tmp/r1.png",
        "mxc://example.org/2": "/tmp/r2.png",
    }
    adapter._download_and_cache_media = AsyncMock(side_effect=lambda url, *_a: paths[url])

    await adapter._on_room_message(_image_event(
        "$img1", "mxc://example.org/1", body="> <@hermes:example.org> First prompt\n\nr1.png", reply_to="$parentA"))
    await adapter._on_room_message(_image_event(
        "$img2", "mxc://example.org/2", body="> <@hermes:example.org> Second prompt\n\nr2.png", reply_to="$parentB"))
    await async_wait_until(lambda: adapter.handle_message.await_count >= 2, timeout=3)

    assert adapter.handle_message.await_count == 2
    events = [c.args[0] for c in adapter.handle_message.await_args_list]
    assert [(e.reply_to_message_id, e.reply_to_text, e.media_urls) for e in events] == [
        ("$parentA", "First prompt", ["/tmp/r1.png"]),
        ("$parentB", "Second prompt", ["/tmp/r2.png"]),
    ]


@pytest.mark.asyncio
async def test_non_photo_document_and_command_dispatch_immediately():
    adapter = _make_adapter(delay=5.0)
    adapter._download_and_cache_media = AsyncMock(return_value="/tmp/report.pdf")

    await adapter._on_room_message(_file_event("$doc1", "mxc://example.org/doc"))
    await adapter._on_room_message(_text_event("$cmd1", "/status"))

    assert adapter.handle_message.await_count == 2
    assert adapter.handle_message.await_args_list[0].args[0].message_type == MessageType.DOCUMENT
    assert adapter.handle_message.await_args_list[1].args[0].message_type == MessageType.COMMAND


@pytest.mark.asyncio
async def test_disconnect_cancels_pending_photo_batch_tasks():
    adapter = _make_adapter(delay=30.0)
    adapter._download_and_cache_media = AsyncMock(return_value="/tmp/img1.png")

    await adapter._on_room_message(_image_event("$img1", "mxc://example.org/1"))
    assert adapter._pending_text_batch_tasks

    await adapter.disconnect()

    assert not adapter._pending_text_batch_tasks
    assert not adapter._pending_text_batches
    assert adapter.handle_message.await_count == 0


@pytest.mark.asyncio
async def test_out_of_order_photo_downloads_preserve_arrival_order():
    adapter = _make_adapter(delay=0.05)
    first_started = asyncio.Event()
    release_first = asyncio.Event()

    async def download(url, *_a):
        if url.endswith("/1"):
            first_started.set()
            await release_first.wait()
            return "/tmp/1.png"
        return "/tmp/2.png"

    adapter._download_and_cache_media = AsyncMock(side_effect=download)

    t1 = asyncio.create_task(adapter._on_room_message(_image_event("$img1", "mxc://example.org/1", body="1.png")))
    await first_started.wait()
    await adapter._on_room_message(_image_event("$img2", "mxc://example.org/2", body="2.png"))
    release_first.set()
    await t1
    await async_wait_until(lambda: adapter.handle_message.await_count >= 1, timeout=3)

    assert adapter.handle_message.await_count == 1
    dispatched = adapter.handle_message.await_args_list[0].args[0]
    assert dispatched.media_urls == ["/tmp/1.png", "/tmp/2.png"]


@pytest.mark.asyncio
async def test_failed_encrypted_photo_download_does_not_break_next_photo_merge():
    adapter = _make_adapter(delay=0.05)

    async def download(url, *_a):
        if url.endswith("/bad"):
            raise RuntimeError("decrypt failed")
        return "/tmp/good.png"

    adapter._download_and_cache_media = AsyncMock(side_effect=download)
    bad_encrypted = SimpleNamespace(
        sender="@alice:example.org",
        event_id="$enc1",
        room_id="!dm:example.org",
        timestamp=int(time.time() * 1000),
        content={
            "msgtype": "m.image",
            "body": "broken.png",
            "file": {"url": "mxc://example.org/bad"},
            "info": {"mimetype": "image/png", "size": 1024},
        },
    )

    await adapter._on_room_message(bad_encrypted)
    await adapter._on_room_message(_image_event("$img2", "mxc://example.org/good", body="good.png"))
    await async_wait_until(lambda: adapter.handle_message.await_count >= 1, timeout=3)

    assert adapter.handle_message.await_count == 1
    dispatched = adapter.handle_message.await_args_list[0].args[0]
    assert dispatched.message_type == MessageType.PHOTO
    assert dispatched.media_urls == ["/tmp/good.png"]


@pytest.mark.asyncio
async def test_group_auto_thread_merges_top_level_burst_but_isolates_real_threads():
    adapter = _make_adapter(delay=0.06, dm=False)
    adapter._auto_thread = True
    adapter._require_mention = False
    paths = {
        "mxc://example.org/1": "/tmp/1.png",
        "mxc://example.org/2": "/tmp/2.png",
        "mxc://example.org/3": "/tmp/3.png",
    }
    adapter._download_and_cache_media = AsyncMock(side_effect=lambda url, *_a: paths[url])

    threaded_event = SimpleNamespace(
        sender="@alice:example.org",
        event_id="$img3",
        room_id="!grp:example.org",
        timestamp=int(time.time() * 1000),
        content={
            "msgtype": "m.image",
            "body": "3.png",
            "url": "mxc://example.org/3",
            "info": {"mimetype": "image/png", "size": 1024},
            "m.relates_to": {"rel_type": "m.thread", "event_id": "$realRoot"},
        },
    )

    await adapter._on_room_message(_image_event("$img1", "mxc://example.org/1", room_id="!grp:example.org"))
    await adapter._on_room_message(_image_event("$img2", "mxc://example.org/2", room_id="!grp:example.org"))
    await adapter._on_room_message(threaded_event)
    await async_wait_until(lambda: adapter.handle_message.await_count >= 2, timeout=3)

    assert adapter.handle_message.await_count == 2
    by_thread = {c.args[0].source.thread_id: c.args[0].media_urls for c in adapter.handle_message.await_args_list}
    assert by_thread == {
        "$img1": ["/tmp/1.png", "/tmp/2.png"],
        "$realRoot": ["/tmp/3.png"],
    }


@pytest.mark.asyncio
async def test_third_message_during_conflicting_reply_flush_is_not_overwritten():
    adapter = _make_adapter(delay=0.05)
    paths = {
        "mxc://example.org/1": "/tmp/1.png",
        "mxc://example.org/2": "/tmp/2.png",
        "mxc://example.org/3": "/tmp/3.png",
    }
    adapter._download_and_cache_media = AsyncMock(side_effect=lambda url, *_a: paths[url])
    first_dispatch_started = asyncio.Event()
    release_first_dispatch = asyncio.Event()
    dispatched: list = []

    async def slow_first_dispatch(ev):
        dispatched.append(ev)
        if len(dispatched) == 1:
            first_dispatch_started.set()
            await release_first_dispatch.wait()

    adapter.handle_message = AsyncMock(side_effect=slow_first_dispatch)

    await adapter._on_room_message(_image_event(
        "$img1", "mxc://example.org/1", body="> <@hermes:example.org> First\n\n1.png", reply_to="$p1"))
    await adapter._on_room_message(_image_event(
        "$img2", "mxc://example.org/2", body="> <@hermes:example.org> Second\n\n2.png", reply_to="$p2"))
    await first_dispatch_started.wait()
    # Third message arrives while the flush loop is awaiting the first dispatch, and its own
    # batch timer expires before the first dispatch finishes: order must still be 1, 2, 3.
    await adapter._on_room_message(_image_event(
        "$img3", "mxc://example.org/3", body="> <@hermes:example.org> Third\n\n3.png", reply_to="$p3"))
    await asyncio.sleep(0.12)  # health: allow HX013 -- third batch timer must expire while first dispatch is blocked
    assert [e.media_urls for e in dispatched] == [["/tmp/1.png"]]
    release_first_dispatch.set()
    await async_wait_until(lambda: len(dispatched) >= 3, timeout=3)

    assert len(dispatched) == 3
    assert [e.media_urls for e in dispatched] == [["/tmp/1.png"], ["/tmp/2.png"], ["/tmp/3.png"]]


@pytest.mark.asyncio
async def test_conflicting_reply_waits_for_earlier_in_flight_photo_and_keeps_it_with_first_question():
    adapter = _make_adapter(delay=0.05)
    download_started = asyncio.Event()
    release_download = asyncio.Event()

    async def slow_download(_url, *_a):
        download_started.set()
        await release_download.wait()
        return "/tmp/q1_photo.png"

    adapter._download_and_cache_media = AsyncMock(side_effect=slow_download)

    await adapter._on_room_message(_text_event(
        "$q1", "> <@hermes:example.org> First topic\n\nCheck this screenshot", reply_to="$topic1"))
    photo_task = asyncio.create_task(adapter._on_room_message(_image_event(
        "$img1", "mxc://example.org/1", body="1.png")))
    await download_started.wait()
    # A conflicting reply arrives while $q1's photo is still downloading.
    await adapter._on_room_message(_text_event(
        "$q2", "> <@hermes:example.org> Second topic\n\nUnrelated question", reply_to="$topic2"))
    await asyncio.sleep(0.12)  # health: allow HX013 -- verifying flush waits for the in-flight photo
    assert adapter.handle_message.await_count == 0

    release_download.set()
    await photo_task
    await async_wait_until(lambda: adapter.handle_message.await_count >= 2, timeout=3)

    assert adapter.handle_message.await_count == 2
    first, second = adapter.handle_message.await_args_list[0].args[0], adapter.handle_message.await_args_list[1].args[0]
    assert first.text == "Check this screenshot"
    assert first.media_urls == ["/tmp/q1_photo.png"]
    assert first.reply_to_message_id == "$topic1"
    assert second.text == "Unrelated question"
    assert second.media_urls == []
    assert second.reply_to_message_id == "$topic2"


@pytest.mark.asyncio
async def test_slow_room_check_on_first_photo_still_preserves_arrival_order():
    adapter = _make_adapter(delay=0.05)
    first_check_started = asyncio.Event()
    release_first_check = asyncio.Event()
    call_num = 0

    async def delayed_first_dm_check(_room_id):
        nonlocal call_num
        call_num += 1
        if call_num == 1:
            first_check_started.set()
            await release_first_check.wait()
        return True

    paths = {
        "mxc://example.org/1": "/tmp/1.png",
        "mxc://example.org/2": "/tmp/2.png",
    }
    adapter._is_dm_room = AsyncMock(side_effect=delayed_first_dm_check)
    adapter._download_and_cache_media = AsyncMock(side_effect=lambda url, *_a: paths[url])

    t1 = asyncio.create_task(adapter._on_room_message(_image_event("$img1", "mxc://example.org/1", body="1.png")))
    await first_check_started.wait()
    await adapter._on_room_message(_image_event("$img2", "mxc://example.org/2", body="2.png"))
    release_first_check.set()
    await t1
    await async_wait_until(lambda: adapter.handle_message.await_count >= 1, timeout=3)

    assert adapter.handle_message.await_count == 1
    assert adapter.handle_message.await_args_list[0].args[0].media_urls == ["/tmp/1.png", "/tmp/2.png"]


@pytest.mark.asyncio
async def test_slow_room_check_on_first_text_keeps_photo_attached_to_first_question():
    adapter = _make_adapter(delay=0.05)
    first_check_started = asyncio.Event()
    release_first_check = asyncio.Event()
    call_num = 0

    async def delayed_first_dm_check(_room_id):
        nonlocal call_num
        call_num += 1
        if call_num == 1:
            first_check_started.set()
            await release_first_check.wait()
        return True

    adapter._is_dm_room = AsyncMock(side_effect=delayed_first_dm_check)
    adapter._download_and_cache_media = AsyncMock(return_value="/tmp/q1.png")

    t1 = asyncio.create_task(adapter._on_room_message(_text_event(
        "$q1", "> <@hermes:example.org> First topic\n\nQuestion one", reply_to="$topic1")))
    await first_check_started.wait()
    await adapter._on_room_message(_image_event("$img1", "mxc://example.org/1", body="1.png"))
    await adapter._on_room_message(_text_event(
        "$q2", "> <@hermes:example.org> Second topic\n\nQuestion two", reply_to="$topic2"))
    await asyncio.sleep(0.12)  # health: allow HX013 -- batch timer must wait for Q1 room lookup
    assert adapter.handle_message.await_count == 0

    release_first_check.set()
    await t1
    await async_wait_until(lambda: adapter.handle_message.await_count >= 2, timeout=3)

    assert adapter.handle_message.await_count == 2
    first, second = adapter.handle_message.await_args_list[0].args[0], adapter.handle_message.await_args_list[1].args[0]
    assert first.text == "Question one"
    assert first.media_urls == ["/tmp/q1.png"]
    assert first.reply_to_message_id == "$topic1"
    assert second.text == "Question two"
    assert second.media_urls == []
    assert second.reply_to_message_id == "$topic2"


@pytest.mark.asyncio
async def test_group_auto_thread_text_only_messages_keep_separate_threads():
    adapter = _make_adapter(delay=0.05, dm=False)
    adapter._auto_thread = True
    adapter._require_mention = False

    await adapter._on_room_message(_text_event("$t1", "First message", room_id="!grp:example.org"))
    await adapter._on_room_message(_text_event("$t2", "Second message", room_id="!grp:example.org"))
    await async_wait_until(lambda: adapter.handle_message.await_count >= 2, timeout=3)

    assert adapter.handle_message.await_count == 2
    turns = [(c.args[0].source.thread_id, c.args[0].text) for c in adapter.handle_message.await_args_list]
    assert turns == [("$t1", "First message"), ("$t2", "Second message")]


@pytest.mark.asyncio
async def test_photo_preserves_longer_split_text_debounce_delay():
    adapter = _make_adapter(delay=0.05)
    adapter._text_batch_split_delay_seconds = 0.25
    adapter._download_and_cache_media = AsyncMock(return_value="/tmp/1.png")

    long_chunk = "x" * adapter._SPLIT_THRESHOLD
    await adapter._on_room_message(_text_event("$txt1", long_chunk))
    await adapter._on_room_message(_image_event("$img1", "mxc://example.org/1", body="1.png"))
    await asyncio.sleep(0.12)  # health: allow HX013 -- verifying split-text 0.25s delay outlasts 0.05s photo delay
    assert adapter.handle_message.await_count == 0

    await adapter._on_room_message(_text_event("$txt2", "tail chunk"))
    await async_wait_until(lambda: adapter.handle_message.await_count >= 1, timeout=3)

    assert adapter.handle_message.await_count == 1
    dispatched = adapter.handle_message.await_args_list[0].args[0]
    assert dispatched.text.endswith("tail chunk")
    assert dispatched.media_urls == ["/tmp/1.png"]


@pytest.mark.asyncio
async def test_three_sequential_batches_preserve_strict_fifo_dispatch_order():
    adapter = _make_adapter(delay=0.04)
    paths = {f"mxc://example.org/{i}": f"/tmp/{i}.png" for i in range(1, 6)}
    adapter._download_and_cache_media = AsyncMock(side_effect=lambda url, *_a: paths[url])
    gates = {1: asyncio.Event(), 3: asyncio.Event()}
    started = {1: asyncio.Event(), 3: asyncio.Event()}
    dispatched: list = []

    async def gated_dispatch(ev):
        dispatched.append(ev.media_urls[0])
        idx = int(ev.media_urls[0].split("/")[-1].split(".")[0])
        if idx in started:
            started[idx].set()
            await gates[idx].wait()

    adapter.handle_message = AsyncMock(side_effect=gated_dispatch)

    # Batch 1: 1, 2
    await adapter._on_room_message(_image_event(
        "$img1", "mxc://example.org/1", body="> <@hermes:example.org> 1\n\n1.png", reply_to="$p1"))
    await adapter._on_room_message(_image_event(
        "$img2", "mxc://example.org/2", body="> <@hermes:example.org> 2\n\n2.png", reply_to="$p2"))
    await started[1].wait()

    # Batch 2: 3, 4 (expires while 1 is blocked)
    await adapter._on_room_message(_image_event(
        "$img3", "mxc://example.org/3", body="> <@hermes:example.org> 3\n\n3.png", reply_to="$p3"))
    await adapter._on_room_message(_image_event(
        "$img4", "mxc://example.org/4", body="> <@hermes:example.org> 4\n\n4.png", reply_to="$p4"))
    await asyncio.sleep(0.08)  # health: allow HX013 -- Batch 2 must enter lock wait while Batch 1 holds lock

    gates[1].set()
    await started[3].wait()

    # Batch 3: 5 (arrives after Batch 1 released the lock and while 3 is still blocked)
    await adapter._on_room_message(_image_event(
        "$img5", "mxc://example.org/5", body="> <@hermes:example.org> 5\n\n5.png", reply_to="$p5"))
    await asyncio.sleep(0.08)  # health: allow HX013 -- Batch 3 must enter lock wait behind Batch 2 while 3 is blocked

    gates[3].set()
    await async_wait_until(lambda: len(dispatched) >= 5, timeout=3)

    assert dispatched == ["/tmp/1.png", "/tmp/2.png", "/tmp/3.png", "/tmp/4.png", "/tmp/5.png"]


@pytest.mark.asyncio
async def test_group_auto_thread_applies_text_only_split_per_reply_group():
    adapter = _make_adapter(delay=0.05, dm=False)
    adapter._auto_thread = True
    adapter._require_mention = False
    adapter._download_and_cache_media = AsyncMock(return_value="/tmp/a.png")

    await adapter._on_room_message(_image_event(
        "$imgA", "mxc://example.org/a", body="> <@hermes:example.org> Topic A\n\na.png",
        room_id="!grp:example.org", reply_to="$topicA"))
    await adapter._on_room_message(_text_event(
        "$txtB", "> <@hermes:example.org> Topic B\n\nReply to B", room_id="!grp:example.org", reply_to="$topicB"))
    await adapter._on_room_message(_text_event(
        "$txtC", "Standalone text", room_id="!grp:example.org"))
    await async_wait_until(lambda: adapter.handle_message.await_count >= 3, timeout=3)

    assert adapter.handle_message.await_count == 3
    turns = [(c.args[0].source.thread_id, c.args[0].text, c.args[0].media_urls) for c in adapter.handle_message.await_args_list]
    assert turns == [
        ("$imgA", "", ["/tmp/a.png"]),
        ("$txtB", "Reply to B", []),
        ("$txtC", "Standalone text", []),
    ]


@pytest.mark.asyncio
async def test_flush_text_batch_now_consumes_entire_batch_and_clears_stores():
    adapter = _make_adapter(delay=30.0)
    paths = {"mxc://example.org/1": "/tmp/1.png", "mxc://example.org/2": "/tmp/2.png"}
    adapter._download_and_cache_media = AsyncMock(side_effect=lambda url, *_a: paths[url])

    await adapter._on_room_message(_image_event("$img1", "mxc://example.org/1", body="1.png"))
    await adapter._on_room_message(_image_event("$img2", "mxc://example.org/2", body="2.png"))
    await adapter._on_room_message(_text_event("$txt1", "Mute flush text"))

    keys = list(adapter._pending_text_batches.keys())
    assert len(keys) == 1
    await adapter._flush_text_batch_now(keys[0])

    assert adapter.handle_message.await_count == 1
    dispatched = adapter.handle_message.await_args_list[0].args[0]
    assert dispatched.text == "Mute flush text"
    assert dispatched.media_urls == ["/tmp/1.png", "/tmp/2.png"]
    assert not adapter._pending_text_batches
    assert not adapter._matrix_batch_items


@pytest.mark.asyncio
async def test_disconnect_preserves_active_dispatch_and_skips_queued_events():
    adapter = _make_adapter(delay=0.04)
    paths = {f"mxc://example.org/{i}": f"/tmp/{i}.png" for i in range(1, 4)}
    adapter._download_and_cache_media = AsyncMock(side_effect=lambda url, *_a: paths[url])
    first_started = asyncio.Event()
    release_first = asyncio.Event()
    first_finished = asyncio.Event()
    started_media: list[list[str]] = []

    async def slow_first(ev):
        started_media.append(list(ev.media_urls))
        if len(started_media) == 1:
            first_started.set()
            await release_first.wait()
            first_finished.set()

    adapter.handle_message = AsyncMock(side_effect=slow_first)

    await adapter._on_room_message(_image_event(
        "$img1", "mxc://example.org/1", body="> <@hermes:example.org> 1\n\n1.png", reply_to="$p1"))
    await adapter._on_room_message(_image_event(
        "$img2", "mxc://example.org/2", body="> <@hermes:example.org> 2\n\n2.png", reply_to="$p2"))
    await adapter._on_room_message(_image_event(
        "$img3", "mxc://example.org/3", body="> <@hermes:example.org> 3\n\n3.png", reply_to="$p3"))
    await first_started.wait()

    await adapter.disconnect()
    release_first.set()
    await first_finished.wait()
    await asyncio.sleep(0.05)  # health: allow HX013 -- verifying queued events 2 and 3 never start after cancel

    assert started_media == [["/tmp/1.png"]]


@pytest.mark.asyncio
async def test_text_only_long_then_short_chunk_uses_normal_text_delay():
    adapter = _make_adapter(delay=0.05)
    adapter._text_batch_split_delay_seconds = 0.50

    await adapter._on_room_message(_text_event("$txt1", "x" * adapter._SPLIT_THRESHOLD))
    await adapter._on_room_message(_text_event("$txt2", "short final chunk"))
    await asyncio.sleep(0.18)  # health: allow HX013 -- must flush at 0.05s normal delay, well before 0.50s split delay

    assert adapter.handle_message.await_count == 1
    assert adapter.handle_message.await_args_list[0].args[0].text.endswith("short final chunk")


@pytest.mark.asyncio
async def test_disconnect_skips_queued_events_on_immediate_flush():
    adapter = _make_adapter(delay=30.0)
    paths = {"mxc://example.org/1": "/tmp/1.png", "mxc://example.org/2": "/tmp/2.png"}
    adapter._download_and_cache_media = AsyncMock(side_effect=lambda url, *_a: paths[url])
    first_started = asyncio.Event()
    release_first = asyncio.Event()
    first_finished = asyncio.Event()
    started_media: list[list[str]] = []

    async def slow_first(ev):
        started_media.append(list(ev.media_urls))
        if len(started_media) == 1:
            first_started.set()
            await release_first.wait()
            first_finished.set()

    adapter.handle_message = AsyncMock(side_effect=slow_first)

    await adapter._on_room_message(_image_event(
        "$img1", "mxc://example.org/1", body="> <@hermes:example.org> 1\n\n1.png", reply_to="$p1"))
    await adapter._on_room_message(_image_event(
        "$img2", "mxc://example.org/2", body="> <@hermes:example.org> 2\n\n2.png", reply_to="$p2"))

    key = next(iter(adapter._pending_text_batches))
    flush_task = asyncio.ensure_future(adapter._flush_text_batch_now(key))
    await first_started.wait()

    await adapter.disconnect()
    release_first.set()
    await first_finished.wait()
    await asyncio.gather(flush_task, return_exceptions=True)
    await asyncio.sleep(0.05)  # health: allow HX013 -- verifying queued event 2 never starts after disconnect

    assert started_media == [["/tmp/1.png"]]

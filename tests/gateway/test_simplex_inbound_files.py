"""Inbound SimpleX files: the daemon is told to /freceive only for senders the gateway authorizes.

Drives the real adapter with the real GatewayRunner authorization callback wired as startup wires it;
only the daemon WebSocket write is stubbed.
"""
import asyncio
import copy
import json
from unittest.mock import AsyncMock

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig

OWNER, STRANGER = 4, 9


def _chat_item(contact_id, *, file_id, file_name, msg_type="file", text="hi"):
    return {
        "chatInfo": {"type": "direct", "contact": {"contactId": contact_id, "localDisplayName": "someone"}},
        "chatItem": {
            "chatDir": {"type": "directRcv"},
            "meta": {"itemTs": "2026-01-01T00:00:00Z"},
            "content": {"type": "rcvMsgContent", "msgContent": {"type": msg_type, "text": text}},
            "file": {"fileId": file_id, "fileName": file_name},
        },
    }


@pytest.fixture
def simplex(tmp_path, monkeypatch):
    from gateway.pairing import PairingStore
    from gateway.run import GatewayRunner
    from plugins.platforms.simplex.adapter import SimplexAdapter

    for key in ("GATEWAY_ALLOWED_USERS", "GATEWAY_ALLOW_ALL_USERS", "SIMPLEX_ALLOW_ALL_USERS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("SIMPLEX_ALLOWED_USERS", str(OWNER))
    monkeypatch.setattr("gateway.pairing.PAIRING_DIR", tmp_path / "pairing")

    platform = Platform("simplex")
    adapter = SimplexAdapter(PlatformConfig(enabled=True, extra={"ws_url": "ws://127.0.0.1:1"}))
    sent, events = [], []

    async def send(command):
        sent.append(command)
        return True
    adapter._send_fire_and_forget = send

    async def capture(event):
        events.append(event)
    adapter.handle_message = capture
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={platform: adapter.config})
    runner.adapters = {platform: adapter}
    runner.pairing_store = PairingStore()
    adapter.set_authorization_check(runner._make_adapter_auth_check(platform))
    return adapter, sent, events


@pytest.mark.asyncio
async def test_xftp_file_is_received_only_for_authorized_senders(simplex):
    adapter, sent, _events = simplex

    for contact_id, file_id in ((STRANGER, 11), (OWNER, 12)):
        await adapter._handle_event({"resp": {
            "type": "rcvFileDescrReady", "rcvFileTransfer": {"fileId": file_id},
            "chatItem": _chat_item(contact_id, file_id=file_id, file_name="doc.pdf")}})

    assert sent == ["/freceive 12"]


@pytest.mark.asyncio
async def test_voice_note_is_received_only_for_authorized_senders(simplex):
    adapter, sent, events = simplex

    await adapter._handle_event({"resp": {"type": "newChatItems", "chatItems": [
        _chat_item(STRANGER, file_id=21, file_name="note.m4a", msg_type="voice", text="")]}})
    assert sent == []
    assert [e.source.user_id for e in events] == [str(STRANGER)]  # still dispatched so the runner can deny/pair
    assert events[0].media_urls == []

    await adapter._handle_event({"resp": {"type": "newChatItems", "chatItems": [
        _chat_item(OWNER, file_id=22, file_name="note.m4a", msg_type="voice", text="")]}})
    assert sent == ["/freceive 22"]
    assert f"direct:{OWNER}:22" in adapter._pending_file_transfers
    await adapter.disconnect()


def _group_item(group_id, member_id, *, file_id):
    item = _chat_item(0, file_id=file_id, file_name="doc.pdf")
    item["chatInfo"] = {"type": "group", "groupInfo": {"groupId": group_id}}
    item["chatItem"]["chatDir"] = {"type": "groupRcv", "groupMember": {"memberId": member_id}}
    return item


async def _descr_ready(adapter, chat_item, file_id):
    await adapter._handle_event({"resp": {
        "type": "rcvFileDescrReady", "rcvFileTransfer": {"fileId": file_id}, "chatItem": chat_item}})


@pytest.mark.asyncio
async def test_group_file_is_received_only_from_authorized_members_of_allowed_groups(simplex):
    adapter, sent, _events = simplex
    adapter.group_allow_from = {"7"}

    await _descr_ready(adapter, _group_item(7, str(STRANGER), file_id=31), 31)
    await _descr_ready(adapter, _group_item(8, str(OWNER), file_id=32), 32)  # group not allowed
    await _descr_ready(adapter, _group_item(7, str(OWNER), file_id=33), 33)

    assert sent == ["/freceive 33"]


@pytest.mark.asyncio
async def test_unknown_chat_or_unwired_check_receives_nothing(simplex):
    adapter, sent, _events = simplex
    unknown = _chat_item(OWNER, file_id=41, file_name="doc.pdf")
    unknown["chatInfo"]["type"] = "local"
    await _descr_ready(adapter, unknown, 41)

    adapter.set_authorization_check(None)
    await _descr_ready(adapter, _chat_item(OWNER, file_id=42, file_name="doc.pdf"), 42)

    assert sent == []


@pytest.mark.asyncio
async def test_rcv_invitation_with_populated_path_is_deferred_until_complete(simplex, tmp_path):
    """Daemons can populate fileSource.filePath during rcvInvitation while the file is missing
    or 0 bytes (#55180); it must wait for rcvFileComplete instead of failing admission."""
    adapter, sent, events = simplex
    target = tmp_path / "my_report_2026.pdf"
    target.write_bytes(b"")  # 0-byte placeholder while transfer is still rcvInvitation
    item = _chat_item(OWNER, file_id=57, file_name="my_report_2026.pdf", text="please review")
    item["chatItem"]["file"]["fileSource"] = {"filePath": str(target)}
    item["chatItem"]["file"]["fileStatus"] = {"type": "rcvInvitation"}

    await adapter._handle_event({"resp": {"type": "newChatItems", "chatItems": [item]}})
    assert sent == ["/freceive 57"]
    assert events == []
    assert f"direct:{OWNER}:57" in adapter._pending_file_transfers

    target.write_bytes(b"%PDF-1.4\nbody")
    done = copy.deepcopy(item)
    done["chatItem"]["file"]["fileStatus"] = {"type": "rcvComplete"}
    await adapter._handle_event({"resp": {
        "type": "rcvFileComplete", "rcvFileTransfer": {"fileId": 57}, "chatItem": done}})

    assert len(events) == 1
    assert events[0].media_urls == [str(target)]
    assert events[0].media_filenames == ["my_report_2026.pdf"]
    assert events[0].message_type.value == "document"
    assert events[0].text == "please review"
    assert adapter._pending_file_transfers == {}
    await adapter.disconnect()


@pytest.mark.asyncio
async def test_completion_path_read_from_rcv_file_transfer_without_chat_item(simplex, tmp_path):
    """Some daemon versions report filePath only on rcvFileTransfer and omit chatItem."""
    adapter, sent, events = simplex
    item = _chat_item(OWNER, file_id=71, file_name="x.png", msg_type="image", text="")
    await _descr_ready(adapter, item, 71)
    await adapter._handle_event({"resp": {"type": "newChatItems", "chatItems": [item]}})
    # rcvFileDescrReady + newChatItems must only send /freceive once.
    assert sent == ["/freceive 71"]

    png = tmp_path / "x.png"
    png.write_bytes(b"\x89PNG\r\n")
    await adapter._handle_event({"resp": {
        "type": "rcvFileComplete",
        "rcvFileTransfer": {"fileId": 71, "fileSource": {"filePath": str(png)}}}})

    assert [e.media_urls for e in events] == [[str(png)]]
    assert events[0].message_type.value == "photo"
    await adapter.disconnect()


@pytest.mark.asyncio
async def test_same_file_id_across_two_contacts_delivers_both(simplex, tmp_path, monkeypatch):
    """fileId uniqueness across conversations is undocumented; keys must be chat-scoped."""
    adapter, _sent, events = simplex
    other_owner = 5
    monkeypatch.setenv("SIMPLEX_ALLOWED_USERS", f"{OWNER},{other_owner}")

    first = tmp_path / "a.pdf"
    second = tmp_path / "b.pdf"
    first.write_bytes(b"%PDF-1")
    second.write_bytes(b"%PDF-2")

    item_a = _chat_item(OWNER, file_id=7, file_name="a.pdf", text="from A")
    item_b = _chat_item(other_owner, file_id=7, file_name="b.pdf", text="from B")
    await adapter._handle_event({"resp": {"type": "newChatItems", "chatItems": [item_a, item_b]}})
    assert len(adapter._pending_file_transfers) == 2

    done_a = copy.deepcopy(item_a)
    done_a["chatItem"]["file"]["fileSource"] = {"filePath": str(first)}
    done_b = copy.deepcopy(item_b)
    done_b["chatItem"]["file"]["fileSource"] = {"filePath": str(second)}
    await adapter._handle_event({"resp": {"type": "rcvFileComplete", "chatItem": done_a}})
    await adapter._handle_event({"resp": {"type": "rcvFileComplete", "chatItem": done_b}})

    assert [(e.source.chat_id, e.media_urls) for e in events] == [
        (str(OWNER), [str(first)]),
        (str(other_owner), [str(second)]),
    ]
    await adapter.disconnect()


@pytest.mark.asyncio
async def test_completion_naming_another_chat_does_not_take_parked_item(simplex, tmp_path, monkeypatch):
    """A completion that names a conversation must never claim another conversation's transfer."""
    adapter, _sent, events = simplex
    other_owner = 5
    monkeypatch.setenv("SIMPLEX_ALLOWED_USERS", f"{OWNER},{other_owner}")

    item_b = _chat_item(other_owner, file_id=7, file_name="b.pdf", text="from B")
    await adapter._handle_event({"resp": {"type": "newChatItems", "chatItems": [item_b]}})
    assert f"direct:{other_owner}:7" in adapter._pending_file_transfers

    a_path = tmp_path / "a.pdf"
    a_path.write_bytes(b"%PDF-A")
    done_a = _chat_item(OWNER, file_id=7, file_name="a.pdf", text="from A")
    done_a["chatItem"]["file"]["fileSource"] = {"filePath": str(a_path)}
    await adapter._handle_event({"resp": {"type": "rcvFileComplete", "chatItem": done_a}})

    assert [(e.source.chat_id, e.text, e.media_urls) for e in events] == [
        (str(OWNER), "from A", [str(a_path)])]
    assert f"direct:{other_owner}:7" in adapter._pending_file_transfers
    await adapter.disconnect()


@pytest.mark.asyncio
async def test_stalled_transfer_timeout_delivers_caption_and_disconnect_clears_state(simplex):
    adapter, _sent, events = simplex
    adapter._file_wait_seconds = 0.05
    delivered = asyncio.Event()

    def _capture_text(event):
        events.append(event)
        delivered.set()

    adapter._enqueue_text_event = _capture_text

    await adapter._handle_event({"resp": {"type": "newChatItems", "chatItems": [
        _chat_item(OWNER, file_id=81, file_name="stuck.pdf", text="still send text")]}})
    assert events == []
    await asyncio.wait_for(delivered.wait(), timeout=5.0)

    assert len(events) == 1
    assert events[0].text == "still send text"
    assert events[0].media_urls == []
    assert adapter._pending_file_transfers == {}

    # Pending transfer + timeout + requested state are cleared on disconnect.
    await adapter._handle_event({"resp": {"type": "newChatItems", "chatItems": [
        _chat_item(OWNER, file_id=82, file_name="stuck2.pdf", text="bye")]}})
    assert adapter._pending_file_transfers
    assert adapter._pending_file_timeouts
    await adapter.disconnect()
    assert adapter._pending_file_transfers == {}
    assert adapter._pending_file_timeouts == {}
    assert adapter._requested_files == {}


@pytest.mark.asyncio
async def test_unauthorized_non_audio_file_is_never_requested_or_parked(simplex, tmp_path):
    adapter, sent, events = simplex
    adapter._enqueue_text_event = events.append
    item = _chat_item(STRANGER, file_id=91, file_name="secret.pdf", text="check this")
    item["chatItem"]["file"]["fileStatus"] = {"type": "rcvInvitation"}
    item["chatItem"]["file"]["fileSource"] = {"filePath": str(tmp_path / "missing.pdf")}

    await adapter._handle_event({"resp": {"type": "newChatItems", "chatItems": [item]}})

    assert sent == []
    assert adapter._pending_file_transfers == {}
    # Still dispatched (text-only) so the runner's deny/pairing flow executes.
    assert [e.source.user_id for e in events] == [str(STRANGER)]
    assert events[0].media_urls == []


@pytest.mark.asyncio
async def test_failed_freceive_write_is_retried_and_successful_write_is_not(simplex):
    """A /freceive whose WebSocket write failed must not mark the transfer as requested."""
    from plugins.platforms.simplex.adapter import SimplexAdapter
    adapter, _sent, _events = simplex
    adapter._send_fire_and_forget = SimplexAdapter._send_fire_and_forget.__get__(adapter)
    item = _chat_item(OWNER, file_id=7, file_name="voice.m4a", msg_type="voice", text="")

    adapter._ws = AsyncMock()
    adapter._ws.send.side_effect = OSError("socket closed")
    await _descr_ready(adapter, copy.deepcopy(item), 7)

    adapter._ws = AsyncMock()  # replacement socket
    await adapter._handle_event({"resp": {"type": "newChatItems", "chatItems": [copy.deepcopy(item)]}})
    await adapter._handle_event({"resp": {"type": "newChatItems", "chatItems": [copy.deepcopy(item)]}})

    cmds = [json.loads(c.args[0])["cmd"] for c in adapter._ws.send.await_args_list]
    assert cmds == ["/freceive 7"]
    await adapter.disconnect()


@pytest.mark.asyncio
async def test_late_completion_after_timeout_delivers_file_without_repeating_caption(simplex, tmp_path):
    adapter, _sent, events = simplex
    adapter._file_wait_seconds = 0.02
    captions = []
    caption_delivered = asyncio.Event()

    def _capture_caption(event):
        captions.append(event)
        caption_delivered.set()

    adapter._enqueue_text_event = _capture_caption
    item = _chat_item(OWNER, file_id=61, file_name="snap.jpg", msg_type="image", text="here you go")

    await adapter._handle_event({"resp": {"type": "newChatItems", "chatItems": [copy.deepcopy(item)]}})
    await asyncio.wait_for(caption_delivered.wait(), timeout=5.0)
    assert [(e.text, e.media_urls) for e in captions] == [("here you go", [])]

    jpg = tmp_path / "snap.jpg"
    jpg.write_bytes(b"\xff\xd8\xff")
    done = copy.deepcopy(item)
    done["chatItem"]["file"]["fileSource"] = {"filePath": str(jpg)}
    for _ in range(2):
        await adapter._handle_event({"resp": {"type": "rcvFileComplete", "chatItem": copy.deepcopy(done)}})

    assert [(e.text, e.message_type.value, e.media_urls) for e in events] == [("", "photo", [str(jpg)])]
    assert len(captions) == 1
    await adapter.disconnect()
    assert adapter._timed_out_file_ids == {}


@pytest.mark.asyncio
async def test_late_captioned_video_completion_delivers_the_file(simplex, tmp_path):
    adapter, _sent, events = simplex
    adapter._file_wait_seconds = 0.02
    captions = []
    caption_delivered = asyncio.Event()

    def _capture_caption(event):
        captions.append(event)
        caption_delivered.set()

    adapter._enqueue_text_event = _capture_caption
    item = _chat_item(OWNER, file_id=62, file_name="clip.mp4", msg_type="video", text="watch this")

    await adapter._handle_event({"resp": {"type": "newChatItems", "chatItems": [copy.deepcopy(item)]}})
    await asyncio.wait_for(caption_delivered.wait(), timeout=5.0)
    assert [(e.text, e.media_urls) for e in captions] == [("watch this", [])]

    mp4 = tmp_path / "clip.mp4"
    mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    done = copy.deepcopy(item)
    done["chatItem"]["file"]["fileSource"] = {"filePath": str(mp4)}
    for _ in range(2):
        await adapter._handle_event({"resp": {"type": "rcvFileComplete", "chatItem": copy.deepcopy(done)}})

    assert [(e.text, e.media_urls) for e in events] == [("", [str(mp4)])]
    assert len(captions) == 1
    await adapter.disconnect()


@pytest.mark.asyncio
async def test_extensionless_local_path_falls_back_to_file_name_suffix(simplex, tmp_path):
    adapter, _sent, events = simplex
    stored = tmp_path / "download"
    stored.write_bytes(b"audio")
    item = _chat_item(OWNER, file_id=95, file_name="voice.m4a", msg_type="voice", text="")
    item["chatItem"]["file"]["fileSource"] = {"filePath": str(stored)}
    item["chatItem"]["file"]["fileStatus"] = {"type": "rcvComplete"}

    await adapter._handle_event({"resp": {"type": "newChatItems", "chatItems": [item]}})

    assert [(e.message_type.value, e.media_urls) for e in events] == [("voice", [str(stored)])]


@pytest.mark.asyncio
async def test_zero_byte_file_without_status_is_delivered_as_before(simplex, tmp_path):
    adapter, sent, events = simplex
    empty = tmp_path / "empty.txt"
    empty.write_bytes(b"")
    item = _chat_item(OWNER, file_id=96, file_name="empty.txt", text="")
    item["chatItem"]["file"]["fileSource"] = {"filePath": str(empty)}

    await adapter._handle_event({"resp": {"type": "newChatItems", "chatItems": [item]}})

    assert sent == []
    assert adapter._pending_file_transfers == {}
    assert [(e.message_type.value, e.media_urls) for e in events] == [("document", [str(empty)])]


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["rcvInvitation", "rcvAccepted", "rcvProgress"])
async def test_incomplete_status_is_deferred(simplex, tmp_path, status):
    adapter, sent, events = simplex
    target = tmp_path / "late.txt"
    target.write_bytes(b"")  # 0-byte placeholder, transfer still in flight
    item = _chat_item(OWNER, file_id=97, file_name="late.txt", text="")
    item["chatItem"]["file"]["fileSource"] = {"filePath": str(target)}
    item["chatItem"]["file"]["fileStatus"] = {"type": status}

    await adapter._handle_event({"resp": {"type": "newChatItems", "chatItems": [item]}})

    assert sent == ["/freceive 97"]
    assert events == []
    assert f"direct:{OWNER}:97" in adapter._pending_file_transfers
    await adapter.disconnect()


def _fstatus_stub(adapter, statuses, *, named=False):
    """Stub the daemon's /fstatus replies: ``statuses`` maps fileId -> (chat item, fileStatus type).
    The real daemon (v7.0.0.12) answers positionally: ``{"type", "data": [user, chat item]}``."""
    queried = []

    async def send_command(command, timeout=30.0):
        queried.append(command)
        file_id = int(command.split()[-1])
        if not command.startswith("/fstatus ") or file_id not in statuses:
            return None
        item, status = statuses[file_id]
        item = copy.deepcopy(item)
        item["chatItem"]["file"]["fileStatus"] = {"type": status}
        if named:
            return {"type": "fileTransferStatusXFTP", "chatItem": item}
        return {"type": "fileTransferStatusXFTP", "data": [{"userId": 1}, item]}
    adapter._send_command = send_command
    return queried


@pytest.mark.asyncio
async def test_ws_reconnect_re_requests_a_transfer_the_daemon_never_accepted(simplex, monkeypatch):
    adapter, sent, events = simplex
    item = _chat_item(OWNER, file_id=101, file_name="doc.pdf")
    await adapter._handle_event({"resp": {"type": "newChatItems", "chatItems": [copy.deepcopy(item)]}})
    assert sent == ["/freceive 101"]
    queried = _fstatus_stub(adapter, {101: (item, "rcvInvitation")})

    class _Socket:  # a reconnect whose stream ends at once; the listener then stops
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            adapter._running = False

        def __aiter__(self):
            return self

        async def __anext__(self):
            raise StopAsyncIteration
    monkeypatch.setattr("websockets.connect", lambda *a, **k: _Socket())
    adapter._running = True
    await adapter._ws_listener()
    await adapter._file_recovery_task

    assert queried == ["/fstatus 101"]
    assert sent == ["/freceive 101", "/freceive 101"]
    assert events == []
    assert f"direct:{OWNER}:101" in adapter._pending_file_transfers
    await adapter.disconnect()


@pytest.mark.asyncio
@pytest.mark.parametrize("named", [False, True], ids=["positional-data", "named-chatItem"])
async def test_transfer_completed_during_outage_is_delivered_exactly_once(simplex, tmp_path, named):
    adapter, _sent, events = simplex
    item = _chat_item(OWNER, file_id=102, file_name="doc.pdf", text="see attached")
    await adapter._handle_event({"resp": {"type": "newChatItems", "chatItems": [copy.deepcopy(item)]}})
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    done = copy.deepcopy(item)
    done["chatItem"]["file"]["fileSource"] = {"filePath": str(pdf)}
    _fstatus_stub(adapter, {102: (done, "rcvComplete")}, named=named)

    await adapter._recover_pending_files()
    await adapter._recover_pending_files()
    # The real completion event arriving late must not deliver it a second time.
    await adapter._handle_event({"resp": {"type": "rcvFileComplete", "chatItem": copy.deepcopy(done)}})

    assert [(e.text, e.media_urls) for e in events] == [("see attached", [str(pdf)])]
    assert adapter._pending_file_transfers == {}
    assert adapter._pending_file_timeouts == {}
    await adapter.disconnect()


@pytest.mark.asyncio
async def test_missed_completion_after_caption_timeout_is_recovered_on_reconnect(simplex, tmp_path):
    adapter, _sent, events = simplex
    adapter._file_wait_seconds = 0.02
    captions, caption_delivered = [], asyncio.Event()

    def _capture_caption(event):
        captions.append(event)
        caption_delivered.set()
    adapter._enqueue_text_event = _capture_caption
    item = _chat_item(OWNER, file_id=103, file_name="snap.jpg", msg_type="image", text="look")
    await adapter._handle_event({"resp": {"type": "newChatItems", "chatItems": [copy.deepcopy(item)]}})
    await asyncio.wait_for(caption_delivered.wait(), timeout=5.0)  # /fstatus unanswered: caption only

    jpg = tmp_path / "snap.jpg"
    jpg.write_bytes(b"\xff\xd8\xff")
    done = copy.deepcopy(item)
    done["chatItem"]["file"]["fileSource"] = {"filePath": str(jpg)}
    _fstatus_stub(adapter, {103: (done, "rcvComplete")})
    await adapter._recover_pending_files()
    await adapter._handle_event({"resp": {"type": "rcvFileComplete", "chatItem": copy.deepcopy(done)}})

    assert [(e.text, e.media_urls) for e in captions] == [("look", [])]
    assert [(e.text, e.media_urls) for e in events] == [("", [str(jpg)])]
    assert adapter._timed_out_file_ids == {}
    await adapter.disconnect()


@pytest.mark.asyncio
async def test_wait_timeout_delivers_a_finished_file_whose_completion_was_missed(simplex, tmp_path):
    adapter, _sent, events = simplex
    adapter._file_wait_seconds = 0.02
    delivered = asyncio.Event()

    async def _capture(event):
        events.append(event)
        delivered.set()
    adapter.handle_message = _capture
    item = _chat_item(OWNER, file_id=104, file_name="doc.pdf", text="report")
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    done = copy.deepcopy(item)
    done["chatItem"]["file"]["fileSource"] = {"filePath": str(pdf)}
    _fstatus_stub(adapter, {104: (done, "rcvComplete")})

    await adapter._handle_event({"resp": {"type": "newChatItems", "chatItems": [copy.deepcopy(item)]}})
    await asyncio.wait_for(delivered.wait(), timeout=5.0)
    await adapter._handle_event({"resp": {"type": "rcvFileComplete", "chatItem": copy.deepcopy(done)}})

    assert [(e.text, e.media_urls) for e in events] == [("report", [str(pdf)])]
    assert adapter._timed_out_file_ids == {}
    await adapter.disconnect()

"""Inbound dispatch + dedup tests for PhotonAdapter.

These exercise the sidecar-event stream and parsing without spawning the
Node sidecar or binding ports.
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType
from hermes_cli.config_backend import ConfigBackendUnavailable
from plugins.platforms.photon.adapter import PhotonAdapter
from tests.waiting import async_wait_until


def _gateway(verdict: bool) -> SimpleNamespace:
    """What the adapter asks of the runner before it saves a file: the verdict for the message's source,
    inside the scope the runner gives a standalone gateway's check. ``asked``: (source, in that scope)."""
    asked: list[tuple[Any, bool]] = []
    scoped: list[Any] = []

    @contextlib.asynccontextmanager
    async def scope(source: Any):
        scoped.append(source)
        try:
            yield
        finally:
            scoped.remove(source)

    async def authorize(source: Any, _check: Any = None) -> bool:
        asked.append((source, source in scoped))
        return verdict

    return SimpleNamespace(asked=asked, _authorize_source_prepared=authorize, _async_profile_scope_for_source=scope,
                           _profile_name_for_source=lambda *_args, **_kwargs: None)


def _make_adapter(monkeypatch: pytest.MonkeyPatch) -> PhotonAdapter:
    monkeypatch.setenv("PHOTON_PROJECT_ID", "test-project-id")
    monkeypatch.setenv("PHOTON_PROJECT_SECRET", "test-project-secret")
    cfg = PlatformConfig(enabled=True, token="", extra={})
    adapter = PhotonAdapter(cfg)
    adapter.gateway_runner = _gateway(True)
    return adapter


def _capture(adapter: PhotonAdapter, monkeypatch: pytest.MonkeyPatch) -> list[MessageEvent]:
    captured: list[MessageEvent] = []

    async def fake_handle(event: MessageEvent) -> None:
        captured.append(event)

    monkeypatch.setattr(adapter, "handle_message", fake_handle)
    return captured


def _dm_event(text: str, msg_id: str = "spc-msg-abc") -> dict[str, Any]:
    return {
        "messageId": msg_id,
        "platform": "iMessage",
        "space": {"id": "+15551234567", "type": "dm", "phone": "+15551234567"},
        "sender": {"id": "+15551234567"},
        "content": {"type": "text", "text": text},
        "timestamp": "2026-05-14T19:06:32.000Z",
    }


@pytest.mark.asyncio
async def test_dispatch_text_dm(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = _make_adapter(monkeypatch)
    captured = _capture(adapter, monkeypatch)

    await adapter._dispatch_inbound(_dm_event("hello world"))

    assert len(captured) == 1
    event = captured[0]
    assert event.text == "hello world"
    assert event.message_type == MessageType.TEXT
    assert event.message_id == "spc-msg-abc"
    src = event.source
    assert src is not None
    assert src.platform == Platform("photon")
    assert src.chat_id == "+15551234567"
    assert src.chat_type == "dm"
    assert src.user_id == "+15551234567"


@pytest.mark.asyncio
async def test_dispatch_read_receipt_does_not_wake_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _make_adapter(monkeypatch)
    captured = _capture(adapter, monkeypatch)
    receipt = _dm_event("", msg_id="spc-read-1")
    receipt["content"] = {
        "type": "read",
        "targetMessageId": "bot-msg-1",
        "targetDirection": "outbound",
    }

    await adapter._dispatch_inbound(receipt)

    assert captured == []


@pytest.mark.asyncio
async def test_dispatch_read_receipt_alias_does_not_wake_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Some spectrum-ts streams label receipts ``read_receipt`` — same drop."""
    adapter = _make_adapter(monkeypatch)
    captured = _capture(adapter, monkeypatch)
    receipt = _dm_event("", msg_id="spc-read-2")
    receipt["content"] = {
        "type": "read_receipt",
        "targetMessageId": "bot-msg-2",
        "targetDirection": "outbound",
    }

    await adapter._dispatch_inbound(receipt)

    assert captured == []


@pytest.mark.asyncio
async def test_on_inbound_line_dispatches_and_dedups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _make_adapter(monkeypatch)
    captured = _capture(adapter, monkeypatch)

    line = json.dumps(_dm_event("ping", msg_id="dup-1"))
    await adapter._on_inbound_line(line)
    await adapter._on_inbound_line(line)  # same messageId -> deduped

    assert len(captured) == 1
    assert captured[0].text == "ping"


@pytest.mark.asyncio
async def test_ndjson_stream_preserves_unicode_line_separators(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _make_adapter(monkeypatch)
    separated = "first\u2028second\u2029third\u0085fourth"
    payloads = [
        json.dumps(_dm_event(separated, msg_id="unicode-lines"), ensure_ascii=False),
        json.dumps(_dm_event("ordinary", msg_id="ordinary-line")),
    ]
    stream = payloads[0] + "\n\n" + payloads[1]
    received: list[str] = []

    class ChunkedResponse:
        status_code = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def aiter_text(self):
            for chunk in (stream[:17], stream[17:43], stream[43:]):
                yield chunk

        async def aiter_lines(self):
            for line in stream.splitlines():
                yield line

    class Client:
        def stream(self, *_args, **_kwargs):
            return ChunkedResponse()

    async def capture_line(line: str) -> None:
        received.append(line)
        if len(received) == 2:
            adapter._inbound_running = False

    adapter._http_client = Client()
    adapter._inbound_running = True
    monkeypatch.setattr(adapter, "_on_inbound_line", capture_line)

    await adapter._inbound_loop()

    assert received == payloads


def test_check_requirements_without_node(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    from plugins.platforms.photon import adapter as adapter_mod

    monkeypatch.setenv("PATH", "")
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(tmp_path / "missing-store"))
    assert adapter_mod.check_requirements() is False


# ---------------------------------------------------------------------------
# CAF attachment promotion + U+FFFC placeholder tests
# ---------------------------------------------------------------------------

_CAF_BYTES = b"caff" + b"\x00" * 60  # Minimal CAF header magic


def _caf_attachment_event(
    content: dict[str, Any], msg_id: str = "spc-msg-caf"
) -> dict[str, Any]:
    return {
        "messageId": msg_id,
        "space": {"id": "+155****4567", "type": "dm", "phone": "+155****4567"},
        "sender": {"id": "+155****4567"},
        "content": {"type": "attachment", **content},
        "timestamp": "2026-05-14T19:06:32.000Z",
    }


@pytest.mark.asyncio
async def test_caf_attachment_named_promoted_to_voice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A named .caf attachment is promoted to VOICE for STT routing."""
    adapter = _make_adapter(monkeypatch)
    captured = _capture(adapter, monkeypatch)

    raw = _CAF_BYTES
    event = _caf_attachment_event(
        {
            "name": "voice_note.caf",
            "mimeType": "audio/x-caf",
            "size": len(raw),
            "data": base64.b64encode(raw).decode("ascii"),
            "encoding": "base64",
        }
    )
    await adapter._dispatch_inbound(event)

    assert len(captured) == 1
    ev = captured[0]
    assert ev.message_type == MessageType.VOICE
    assert ev.media_types == ["audio/x-caf"]
    assert len(ev.media_urls) == 1
    cached = Path(ev.media_urls[0])
    try:
        assert cached.is_file()
        assert cached.read_bytes() == raw
        assert ev.text == "(voice)"
    finally:
        cached.unlink(missing_ok=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("verdict", [False, None])
@pytest.mark.parametrize("grouped", [False, True])
async def test_file_of_a_sender_who_is_not_admitted_is_not_cached(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture, verdict: bool | None,
    grouped: bool,
) -> None:
    """The message still dispatches (the runner answers it with a denial or a pairing code), but its
    file never reaches the media cache, and the log says so. ``None``: no runner to ask."""
    home = tmp_path / "hh"
    monkeypatch.setenv("HERMES_HOME", str(home))
    adapter = _make_adapter(monkeypatch)
    adapter.gateway_runner = gateway = None if verdict is None else _gateway(verdict)
    captured = _capture(adapter, monkeypatch)
    caplog.set_level(logging.DEBUG, logger="plugins.platforms.photon.adapter")
    data = base64.b64encode(b"stranger file").decode("ascii")
    attachment = {"type": "attachment", "name": "notes.pdf", "mimeType": "application/pdf", "data": data}
    event = _dm_event("", msg_id="spc-msg-stranger")
    event["content"] = {"type": "group", "items": [
        {"content": {"type": "text", "text": "hi there"}}, {"content": attachment}]} if grouped else attachment

    await adapter._dispatch_inbound(event)

    (ev,) = captured
    assert ev.media_urls == []
    assert "[Photon attachment received: notes.pdf (application/pdf)]" in ev.text
    assert ("hi there" in ev.text) is grouped
    assert [f for f in home.rglob("*") if f.is_file() and f.read_bytes() == b"stranger file"] == []
    assert "not saving the file of message spc-msg-stranger" in caplog.text
    assert ("Cannot check a sender's access" in caplog.text) is (gateway is None)  # a refusal is no failure
    if gateway is not None:  # asked about the message as the runner will see it
        assert [(s.user_id, s.chat_type, s.chat_id, scoped) for s, scoped in gateway.asked] == [
            (event["sender"]["id"], "dm", event["space"]["id"], True)]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [RuntimeError("store unreadable"), ConfigBackendUnavailable("down"), None])
@pytest.mark.parametrize("step", ["_authorize_source_prepared", "_async_profile_scope_for_source"])
async def test_file_is_not_cached_when_the_sender_cannot_be_checked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture, failure: BaseException | None,
    step: str,
) -> None:
    """A check that fails at either step (``None``: the policy could not be loaded) saves nothing and stops
    nothing: the message reaches the runner with its file named in text, and a warning tells this from a refusal."""
    home = tmp_path / "hh"
    monkeypatch.setenv("HERMES_HOME", str(home))
    adapter = _make_adapter(monkeypatch)

    async def authorize(_source: Any, _check: Any = None) -> None:
        if failure is not None and step == "_authorize_source_prepared":
            raise failure

    def scope(_source: Any) -> Any:
        if failure is not None and step == "_async_profile_scope_for_source":
            raise failure
        return contextlib.nullcontext()

    adapter.gateway_runner._authorize_source_prepared = authorize
    adapter.gateway_runner._async_profile_scope_for_source = scope
    captured = _capture(adapter, monkeypatch)
    event = _dm_event("", msg_id="spc-msg-unchecked")
    event["content"] = {"type": "attachment", "name": "notes.pdf", "mimeType": "application/pdf",
                        "data": base64.b64encode(b"unchecked file").decode("ascii")}

    await adapter._dispatch_inbound(event)

    (ev,) = captured
    assert ev.media_urls == [] and "notes.pdf" in ev.text
    assert [f for f in home.rglob("*") if f.is_file() and f.read_bytes() == b"unchecked file"] == []
    assert [r.levelname for r in caplog.records if "Cannot check a sender's access" in r.getMessage()] == ["WARNING"]


@pytest.mark.asyncio
@pytest.mark.parametrize("content", [
    {"type": "attachment", "name": "big.mov", "mimeType": "video/quicktime"},
    {"type": "group", "items": [{"content": {"type": "text", "text": "one"}}, {"content": {"type": "text", "text": "two"}}]},
], ids=["file-over-the-inline-cap", "text-only-group"])
async def test_a_message_that_brings_no_file_bytes_does_not_wait_for_the_runner(
    monkeypatch: pytest.MonkeyPatch, content: dict[str, Any],
) -> None:
    """Nothing to save, so nothing to ask: the message is dispatched as before."""
    adapter = _make_adapter(monkeypatch)
    captured = _capture(adapter, monkeypatch)
    event = _dm_event("", msg_id="spc-msg-no-bytes")
    event["content"] = content

    await adapter._dispatch_inbound(event)

    assert len(captured) == 1 and captured[0].media_urls == []
    assert adapter.gateway_runner.asked == []


def _line(msg_id: str, chat: str, *, text: str = "", file: bytes = b"") -> str:
    """One sidecar line: a direct message in *chat* that is *text*, or brings *file* inline."""
    event = _dm_event(text, msg_id=msg_id)
    event["space"], event["sender"] = {"id": chat, "type": "dm", "phone": chat}, {"id": chat}
    if file:
        event["content"] = {"type": "attachment", "name": "notes.pdf", "mimeType": "application/pdf",
                            "data": base64.b64encode(file).decode("ascii")}
    return json.dumps(event)


def _hold_sender_checks(adapter: PhotonAdapter) -> tuple[list[Any], asyncio.Event]:
    """Make the runner's answer wait, as while a profile's policy loads: (checks waiting, the release)."""
    waiting: list[Any] = []
    release = asyncio.Event()

    async def authorize(source: Any, _check: Any = None) -> bool:
        waiting.append(source)
        await release.wait()
        return True

    adapter.gateway_runner._authorize_source_prepared = authorize
    return waiting, release


async def _read(adapter: PhotonAdapter, *lines: str) -> None:
    """Feed *lines* as the inbound reader does, one after the other; a reader that is held up fails."""
    for line in lines:
        await asyncio.wait_for(adapter._on_inbound_line(line), 5)


@pytest.mark.asyncio
async def test_a_file_waiting_for_its_sender_check_holds_up_only_its_own_chat(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """The reader goes on while the check waits: another chat's message arrives meanwhile, a later
    message of the file's chat arrives after the file, and the file is saved once the sender is admitted."""
    home = tmp_path / "hh"
    monkeypatch.setenv("HERMES_HOME", str(home))
    adapter = _make_adapter(monkeypatch)
    captured = _capture(adapter, monkeypatch)
    waiting, release = _hold_sender_checks(adapter)

    await _read(adapter, _line("m-file", "+15550001111", file=b"held file"),
                _line("m-other", "+15550002222", text="hello"), _line("m-later", "+15550001111", text="and this"))
    await async_wait_until(lambda: waiting)
    assert [e.message_id for e in captured] == ["m-other"]
    assert [f for f in home.rglob("*") if f.is_file() and f.read_bytes() == b"held file"] == []

    release.set()
    await asyncio.gather(*adapter._background_tasks)
    assert [e.message_id for e in captured] == ["m-other", "m-file", "m-later"]
    assert [Path(u).read_bytes() for u in captured[1].media_urls] == [b"held file"]


@pytest.mark.asyncio
async def test_a_reconnect_during_the_sender_check_loses_no_message(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """``disconnect()`` (the gateway's reconnect) stops the reader. A file whose check is still waiting,
    and the /stop sent right after it, were already read: both still reach the gateway."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hh"))
    adapter = _make_adapter(monkeypatch)
    captured = _capture(adapter, monkeypatch)
    waiting, release = _hold_sender_checks(adapter)

    async def _noop_stop_sidecar() -> None:
        pass

    monkeypatch.setattr(adapter, "_stop_sidecar", _noop_stop_sidecar)
    adapter._inbound_task = asyncio.create_task(_read(
        adapter, _line("m-file", "+15550001111", file=b"held file"), _line("m-stop", "+15550001111", text="/stop")))
    await async_wait_until(lambda: waiting)
    await adapter.disconnect()
    release.set()
    await asyncio.gather(*adapter._background_tasks)

    assert [e.message_id for e in captured] == ["m-stop", "m-file"]
    assert [Path(u).read_bytes() for u in captured[1].media_urls] == [b"held file"]


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", ["events", "bytes"])
@pytest.mark.parametrize("chat, file", [("+15550002222", b"file two"), ("+15550001111", b"file two"), ("+15550001111", b"")],
                         ids=["file-other-chat", "file-same-chat", "text-same-chat"])
async def test_nothing_is_dropped_when_the_backlog_of_file_checks_is_full(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture, limit: str, chat: str, file: bytes,
) -> None:
    """With no room left the reader waits for room, so the backlog stays bounded (its limits plus the one
    message the reader has just queued) and the next file, or the next message of a waiting file's chat,
    is kept and arrives in order."""
    from plugins.platforms.photon import adapter as photon

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hh"))
    adapter = _make_adapter(monkeypatch)
    captured = _capture(adapter, monkeypatch)
    waiting, release = _hold_sender_checks(adapter)
    first, second = _line("m-one", "+15550001111", file=b"file one"), _line("m-two", chat, text="and this", file=file)
    if limit == "bytes":
        monkeypatch.setattr(photon, "_MAX_ORDERED_BYTES", len(first) + len(second) - 1)
    else:
        monkeypatch.setattr(photon, "_MAX_ORDERED_EVENTS", 1)

    await _read(adapter, first)
    await async_wait_until(lambda: waiting)
    reader = asyncio.create_task(adapter._on_inbound_line(second))
    for _ in range(5):
        await asyncio.sleep(0)
    assert not reader.done() and len(adapter._held_sizes) == 2

    release.set()
    await reader
    await asyncio.gather(*adapter._background_tasks)
    arrived = [e.message_id for e in captured]  # order is kept within a chat; two chats do not wait for each other
    assert arrived == ["m-one", "m-two"] if chat == "+15550001111" else sorted(arrived) == ["m-one", "m-two"]
    assert sorted(Path(u).read_bytes() for e in captured for u in e.media_urls) == [b"file one"] + [file] * bool(file)
    assert "backlog" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", ["events", "bytes"])
async def test_a_reconnect_while_the_backlog_of_file_checks_is_full_loses_no_message(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, limit: str,
) -> None:
    """The message the reader holds while it waits for room is already queued behind the others, so
    ``disconnect()`` (the gateway's reconnect), which stops the reader, does not lose it."""
    from plugins.platforms.photon import adapter as photon

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hh"))
    adapter = _make_adapter(monkeypatch)
    captured = _capture(adapter, monkeypatch)
    waiting, release = _hold_sender_checks(adapter)
    first, second = _line("m-one", "+155****1111", file=b"file one"), _line("m-two", "+155****2222", file=b"file two")
    if limit == "bytes":
        monkeypatch.setattr(photon, "_MAX_ORDERED_BYTES", len(first) + len(second) - 1)
    else:
        monkeypatch.setattr(photon, "_MAX_ORDERED_EVENTS", 1)

    async def _noop_stop_sidecar() -> None:
        pass

    monkeypatch.setattr(adapter, "_stop_sidecar", _noop_stop_sidecar)
    await _read(adapter, first)
    await async_wait_until(lambda: waiting)
    adapter._inbound_task = reader = asyncio.create_task(adapter._on_inbound_line(second))
    for _ in range(5):
        await asyncio.sleep(0)
    assert not reader.done()
    await adapter.disconnect()
    assert reader.cancelled()
    release.set()
    await asyncio.gather(*adapter._background_tasks)

    assert sorted(e.message_id for e in captured) == ["m-one", "m-two"]
    assert sorted(Path(u).read_bytes() for e in captured for u in e.media_urls) == [b"file one", b"file two"]


@pytest.mark.asyncio
async def test_a_file_larger_than_the_whole_backlog_does_not_hold_the_reader(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Alone in the backlog, a file over the byte limit is queued like any other: the reader has nothing
    to wait for, so the next chat's message is read while the file's check is still waiting."""
    from plugins.platforms.photon import adapter as photon

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hh"))
    monkeypatch.setattr(photon, "_MAX_ORDERED_BYTES", 1)
    adapter = _make_adapter(monkeypatch)
    captured = _capture(adapter, monkeypatch)
    waiting, release = _hold_sender_checks(adapter)

    reader = asyncio.create_task(_read(
        adapter, _line("m-file", "+155****1111", file=b"big file"), _line("m-other", "+155****2222", text="hello")))
    await async_wait_until(lambda: waiting)
    for _ in range(5):
        await asyncio.sleep(0)
    assert reader.done() and [e.message_id for e in captured] == ["m-other"]

    release.set()
    await asyncio.gather(reader, *adapter._background_tasks)
    assert [e.message_id for e in captured] == ["m-other", "m-file"]


def _voice_gated_adapter(monkeypatch: pytest.MonkeyPatch) -> tuple[PhotonAdapter, list[str], asyncio.Event]:
    """An adapter that transcribes group voice notes at the mention gate, with room for ONE queued event
    of each kind. Its dispatch waits for the release, except for ids that start with ``quick``."""
    from plugins.platforms.photon import adapter as photon

    monkeypatch.setenv("PHOTON_PROJECT_ID", "test-project-id")
    monkeypatch.setenv("PHOTON_PROJECT_SECRET", "test-project-secret")
    monkeypatch.setattr(photon, "_MAX_ORDERED_EVENTS", 1)
    adapter = PhotonAdapter(PlatformConfig(enabled=True, token="", extra={
        "require_mention": True, "mention_patterns": ["hermes"], "voice_mention_patterns": True}))
    seen: list[str] = []
    release = asyncio.Event()

    async def dispatch(event: dict[str, Any]) -> None:
        if not event["messageId"].startswith("quick"):
            await release.wait()
        seen.append(event["messageId"])

    monkeypatch.setattr(adapter, "_dispatch_inbound", dispatch)
    return adapter, seen, release


def _group_line(msg_id: str, room: str, content: dict[str, Any]) -> str:
    return json.dumps({"messageId": msg_id, "space": {"type": "group", "id": room}, "sender": {"id": "alice"},
                       "content": content})


_VOICE = {"type": "voice", "data": "YQ=="}


@pytest.mark.asyncio
@pytest.mark.parametrize("file_first", [True, False])
async def test_file_checks_and_voice_checks_do_not_use_up_each_others_room(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, file_first: bool,
) -> None:
    """A waiting file check costs a group voice note nothing, and a waiting voice check does not put a
    file back on the reader."""
    adapter, seen, release = _voice_gated_adapter(monkeypatch)
    lines = [_line("m-file", "+15550001111", file=b"a file"), _group_line("m-voice", "room", _VOICE)]

    await _read(adapter, *(lines if file_first else reversed(lines)))
    assert (len(adapter._held_sizes), len(adapter._ordered_sizes)) == (1, 1)

    release.set()
    await asyncio.gather(*adapter._background_tasks)
    assert sorted(seen) == ["m-file", "m-voice"]
    assert "backlog" not in caplog.text


@pytest.mark.asyncio
async def test_a_chat_follows_the_voice_check_rules_only_while_a_voice_check_is_queued_in_it(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """Once a room's voice note is through, a message right behind a file in that room is kept even
    when the voice-check backlog is full."""
    adapter, seen, release = _voice_gated_adapter(monkeypatch)

    await _read(adapter, _group_line("quick-voice", "room", _VOICE))
    await asyncio.gather(*adapter._background_tasks)
    await _read(adapter, _group_line("m-voice", "other-room", _VOICE),
                _group_line("quick-file", "room", {"type": "attachment", "name": "a.pdf", "data": "YQ=="}),
                _group_line("m-text", "room", {"type": "text", "text": "hermes, and this"}))
    release.set()
    await asyncio.gather(*adapter._background_tasks)

    assert [i for i in seen if i in ("quick-file", "m-text")] == ["quick-file", "m-text"]
    assert "backlog" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("sender, saved", [("+15550001111", True), ("+15550002222", False)])
async def test_standalone_gateway_saves_the_file_of_an_allowlisted_sender_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sender: str, saved: bool,
) -> None:
    """The real runner of a gateway without profile multiplexing decides, from the bot's allowlist."""
    from gateway.config import GatewayConfig
    from gateway.pairing import PairingStore
    from gateway.run import GatewayRunner

    home = tmp_path / "hh"
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("PHOTON_ALLOWED_USERS", "+15550001111")
    for key in ("PHOTON_ALLOW_ALL_USERS", "GATEWAY_ALLOW_ALL_USERS", "GATEWAY_ALLOWED_USERS"):
        monkeypatch.delenv(key, raising=False)
    adapter = _make_adapter(monkeypatch)
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(multiplex_profiles=False)
    runner.config.platforms = {Platform("photon"): adapter.config}
    runner.adapters, runner.pairing_store, runner.pairing_stores = {Platform("photon"): adapter}, PairingStore(), {}
    adapter.gateway_runner = runner
    captured = _capture(adapter, monkeypatch)
    event = _dm_event("", msg_id="spc-msg-standalone")
    event["space"], event["sender"] = {"id": sender, "type": "dm", "phone": sender}, {"id": sender}
    event["content"] = {"type": "attachment", "name": "notes.pdf", "mimeType": "application/pdf",
                        "data": base64.b64encode(b"standalone file").decode("ascii")}

    await adapter._dispatch_inbound(event)

    (ev,) = captured
    assert runner._is_user_authorized_for_source(ev.source) is saved
    assert bool(ev.media_urls) is saved
    assert bool([f for f in home.rglob("*") if f.is_file() and f.read_bytes() == b"standalone file"]) is saved


@pytest.mark.asyncio
async def test_fffc_placeholder_no_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A U+FFFC placeholder text does not trigger a message dispatch."""
    adapter = _make_adapter(monkeypatch)
    captured = _capture(adapter, monkeypatch)

    event = _dm_event("\ufffc", msg_id="spc-msg-fffc")
    chat_key = event["space"]["id"]
    await adapter._dispatch_inbound(event)

    assert len(captured) == 0
    assert chat_key in adapter._pending_fffc


@pytest.mark.asyncio
async def test_disconnect_cancels_pending_fffc_tasks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """disconnect() cancels any pending U+FFFC placeholder tasks."""
    adapter = _make_adapter(monkeypatch)
    _capture(adapter, monkeypatch)

    await adapter._dispatch_inbound(_dm_event("\ufffc", msg_id="spc-msg-fffc"))
    assert len(adapter._pending_fffc) == 1

    async def _noop_stop_sidecar():
        pass

    monkeypatch.setattr(adapter, "_stop_sidecar", _noop_stop_sidecar)
    monkeypatch.setattr(adapter, "_inbound_running", False)
    monkeypatch.setattr(adapter, "_inbound_task", None)
    monkeypatch.setattr(adapter, "_sidecar_health_task", None)
    monkeypatch.setattr(adapter, "_http_client", None)

    await adapter.disconnect()

    assert len(adapter._pending_fffc) == 0

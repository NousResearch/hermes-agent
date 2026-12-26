"""A client that drops anywhere in a turn ends with the same chat as one that never dropped.

The client side is the shared client's rule (``json-rpc-gateway.ts::dispatchIfNewer``): apply an event
only when its ``seq`` passes the session's cursor, append deltas. It knows nothing about joined or
paged windows beyond ``more``, so these tests also stand for an app that predates both.
"""

import asyncio
import json
from types import SimpleNamespace

import pytest

from gateway.session_events import SessionEvents
from tui_gateway import event_replay
from tui_gateway.stream_segments import TurnSegments, stamp_reply_frame

SID = "chat"


@pytest.fixture(autouse=True, params=[True, False], ids=["joined", "per-token"])
def _ring(request):
    event_replay.reset_replay_state()
    event_replay.configure(coalesce_deltas=request.param)
    yield
    event_replay.configure(coalesce_deltas=False)
    event_replay.reset_replay_state()


def _turn():
    """One turn: thinking, text with an emoji, a tool that waits for approval, more text, the end."""
    segments, frames = TurnSegments(), []

    def add(kind, payload):
        frames.append((kind, stamp_reply_frame(segments, kind, payload)))

    add("message.start", {})
    for piece in ("Let ", "me ", "see"):
        add("reasoning.delta", {"text": piece})
    for piece in ("Hi ", "\U0001f600", " the", "re. "):
        add("message.delta", {"text": piece})
    add("thinking.delta", {"text": "waiting"})
    add("tool.start", {"tool_id": "t1", "name": "terminal", "args": {"command": "ls"}})
    add("approval.request", {"request_id": "a1", "command": "ls"})
    add("tool.complete", {"tool_id": "t1", "name": "terminal", "result": "x" * 3000})
    add("message.interim", {"text": "Hi \U0001f600 there. "})
    for piece in ("All ", "done", "."):
        add("message.delta", {"text": piece})
    add("message.complete", {"text": "All done."})
    return frames


class Client:
    def __init__(self):
        self.seen, self.epoch, self.log = 0, None, []

    def apply(self, params):
        if params["seq"] <= self.seen:
            return
        self.seen, self.epoch = params["seq"], params["replay_epoch"]
        kind, payload = params["type"], params["payload"]
        last = self.log[-1] if self.log else None
        if kind in ("message.delta", "reasoning.delta") and last and last[0] == kind:
            last[1] += payload["text"]
        else:
            self.log.append([kind, payload["text"] if kind.endswith(".delta") else payload])

    def write(self, frame):
        self.apply(frame["params"])
        return True


def _publish(stream, frames):
    for kind, payload in frames:
        stream.publish(SID, payload, event_type=kind)


def _uninterrupted(frames):
    stream, client = SessionEvents(), Client()
    stream.observers.add(client.write)
    _publish(stream, frames)
    return client.log


@pytest.mark.parametrize("max_bytes", [None, 1, 700, 10_000_000])
def test_a_drop_after_any_frame_and_a_return_after_any_later_one_loses_and_repeats_nothing(max_bytes):
    frames = _turn()
    whole = _uninterrupted(frames)
    for dropped in range(1, len(frames) + 1):
        for back in range(dropped, len(frames) + 1):
            stream, client = SessionEvents(), Client()
            stream.observers.add(client.write)
            _publish(stream, frames[:dropped])
            stream.observers.clear()
            _publish(stream, frames[dropped:back])

            pages = 0
            while True:
                window = stream.since(client.epoch, client.seen, max_bytes=max_bytes)
                assert not window["snapshot_required"]
                before = client.seen
                for params in json.loads(json.dumps(window["events"])):
                    client.apply(params)
                pages += 1
                if not window.get("more"):
                    break
                assert client.seen > before, "a page must move the reader on"
            assert client.seen == window["latest_seq"]

            # ``session.resume`` joins the stream from the cursor; the rest of the turn is live.
            with stream.lock:
                stream.catch_up(client, client.epoch, client.seen)
            stream.observers.add(client.write)
            _publish(stream, frames[back:])
            assert client.log == whole, (dropped, back, pages)


def test_a_resume_that_overtakes_the_next_page_neither_loses_nor_repeats():
    frames = _turn()
    stream, client = SessionEvents(), Client()
    stream.observers.add(client.write)
    _publish(stream, frames[:2])
    stream.observers.clear()
    _publish(stream, frames[2:])
    first = stream.since(client.epoch, client.seen, max_bytes=1)
    assert first["more"]
    for params in first["events"]:
        client.apply(params)
    cursor = client.seen
    with stream.lock:
        stream.catch_up(client, client.epoch, cursor)  # the resume writes everything after the page
    for params in stream.since(client.epoch, cursor)["events"]:  # the page the client still asked for
        client.apply(params)
    assert client.log == _uninterrupted(frames)


def test_a_window_larger_than_the_transcript_reloads_only_for_paging_callers(monkeypatch):
    """24 file reads are over a megabyte; paging callers reload, while callers without max_bytes keep full replay."""
    stream = SessionEvents()
    for index in range(24):
        stream.publish(SID, {"tool_id": str(index), "result": "x" * 50_000}, event_type="tool.complete")
    epoch, latest = stream.watermark()
    assert len(stream.since(epoch, latest - 2, max_bytes=200_000)["events"]) == 2, "only what is unseen counts"
    assert len(stream.since(epoch, latest - 2)["events"]) == 2, "only what is unseen counts for non-paging"

    unpaged = stream.since(epoch, 0)
    assert not unpaged["snapshot_required"] and not unpaged["truncated"] and len(unpaged["events"]) == 24
    assert "more" not in unpaged

    _connection_unpaged, answer_unpaged = _hello(monkeypatch, {SID: stream}, watermarks={SID: 0}, session_epochs={SID: epoch})
    [window_unpaged] = answer_unpaged["per_session_replay"]
    assert not window_unpaged["snapshot_required"] and len(window_unpaged["events"]) == 24 and "more" not in window_unpaged
    assert [req["id"] for req in answer_unpaged["open_requests"]] == [f"ask-{SID}"]

    monkeypatch.setattr(event_replay, "read_since", lambda *_a: pytest.fail("decoded an oversized replay"))
    paged = stream.since(epoch, 0, max_bytes=64_000)
    assert paged["snapshot_required"] and paged["truncated"] and paged["events"] == [] and paged["more"] is False

    connection, answer = _hello(monkeypatch, {SID: stream}, watermarks={SID: 0}, session_epochs={SID: epoch},
                                replay_budget_bytes=64_000)
    [window] = answer["per_session_replay"]
    assert window["snapshot_required"] and window["events"] == [] and window["more"] is False
    assert SID not in connection.replay_cursors
    assert [req["id"] for req in answer["open_requests"]] == [f"ask-{SID}"]


def test_another_epoch_is_answered_without_reading_the_ring(monkeypatch):
    stream = SessionEvents()
    _publish(stream, _turn())
    monkeypatch.setattr(event_replay, "read_since", lambda *_a: pytest.fail("decoded a window nobody gets"))
    window = stream.since("a-gateway-that-restarted", 3, max_bytes=100)
    assert window["snapshot_required"] and window["events"] == [] and window["more"] is False


def _hello(monkeypatch, streams, **params):
    """``client.hello`` over the real ``events_since`` of a connection holding *streams*."""
    from gateway import session_hello, session_server_requests
    from gateway.session_controls import AuthorityConnection

    async def capabilities(_transport, _params):
        return {}

    monkeypatch.setattr(session_hello, "_apply_capabilities_async", capabilities)
    monkeypatch.setattr(session_server_requests, "open_requests",
                        lambda _stream, sid: [{"id": f"ask-{sid}", "method": "approval", "params": {}}])
    connection = object.__new__(AuthorityConnection)
    connection.actor = SimpleNamespace(profile_id="p")
    connection.transport = SimpleNamespace(skin_etag="")
    connection.subscriptions, connection.handed_back = {}, set()
    connection.reconnects, connection.replay_cursors = set(), {}
    connection.authority = SimpleNamespace(
        profile_id="p", authorize=lambda *_a: None,
        sessions={sid: SimpleNamespace(event_stream=stream) for sid, stream in streams.items()})
    return connection, asyncio.run(session_hello.hello(connection, None, params))


def test_the_budget_goes_to_the_first_chat_and_no_waiting_question_is_held_back(monkeypatch):
    streams = {sid: SessionEvents() for sid in ("on-screen", "second", "third")}
    for sid, stream in streams.items():
        for index in range(3):
            stream.publish(sid, {"tool_id": str(index), "result": "x" * 4000}, event_type="tool.complete")
    epochs = {sid: stream.watermark()[0] for sid, stream in streams.items()}
    marks = dict.fromkeys(streams, 0)

    connection, answer = _hello(monkeypatch, streams, watermarks=marks, session_epochs=epochs,
                                replay_budget_bytes=13_000)
    windows = {entry["session_id"]: entry for entry in answer["per_session_replay"]}
    assert [len(windows[sid]["events"]) for sid in streams] == [3, 1, 0]
    assert [windows[sid]["more"] for sid in streams] == [False, True, True]
    assert {request["id"] for request in answer["open_requests"]} == {f"ask-{sid}" for sid in streams}
    # The next resume continues behind what was really sent, not behind the head.
    assert [connection.replay_cursors[sid][1] for sid in streams] == [3, 1, 0]

    _connection, unlimited = _hello(monkeypatch, streams, watermarks=marks, session_epochs=epochs)
    assert [len(entry["events"]) for entry in unlimited["per_session_replay"]] == [3, 3, 3]
    assert all("more" not in entry for entry in unlimited["per_session_replay"])


def test_hello_budget_counts_compact_utf8_bytes_for_multibyte_text(monkeypatch):
    streams = {sid: SessionEvents() for sid in ("on-screen", "second", "third")}
    for sid, stream in streams.items():
        for index in range(3):
            # 1,333 CJK chars = 3,999 UTF-8 bytes (same wire cost as 3,999 ASCII bytes).
            stream.publish(sid, {"tool_id": str(index), "result": "\u6f22" * 1333}, event_type="tool.complete")
    epochs = {sid: stream.watermark()[0] for sid, stream in streams.items()}
    marks = dict.fromkeys(streams, 0)

    _conn, answer = _hello(monkeypatch, streams, watermarks=marks, session_epochs=epochs,
                           replay_budget_bytes=13_000)
    windows = {entry["session_id"]: entry for entry in answer["per_session_replay"]}
    assert [len(windows[sid]["events"]) for sid in streams] == [3, 1, 0]


@pytest.mark.parametrize("delta_type", ["message.delta", "reasoning.delta"])
def test_open_reply_or_reasoning_after_large_tools_is_not_dropped_by_reload_cap(delta_type):
    stream = SessionEvents()
    for index in range(5):
        stream.publish(SID, {"tool_id": str(index), "result": "x" * 55_000}, event_type="tool.complete")
    stream.publish(SID, {"text": "still streaming", "turn_id": "t1", "segment": 0, "offset": 0}, event_type=delta_type)
    epoch, _latest = stream.watermark()

    for max_bytes in (None, 1_000_000):
        window = stream.since(epoch, 0, max_bytes=max_bytes)
        assert not window["snapshot_required"] and not window["truncated"]
        assert window["events"][-1]["type"] == delta_type
        assert window["events"][-1]["payload"]["text"] == "still streaming"

    # Once message.complete closes the turn, paging callers reload at 256 KiB while non-paging callers get full replay.
    stream.publish(SID, {"text": "still streaming"}, event_type="message.complete")
    closed_paged = stream.since(epoch, 0, max_bytes=1_000_000)
    assert closed_paged["snapshot_required"] and closed_paged["events"] == [] and closed_paged["more"] is False
    closed_unpaged = stream.since(epoch, 0)
    assert not closed_unpaged["snapshot_required"] and len(closed_unpaged["events"]) == 7


def test_large_terminal_output_burst_replays_intact_past_reload_cap():
    stream = SessionEvents()
    expected = ""
    for index in range(64):
        chunk = f"{index:02d}:" + ("t" * 4090) + "\n"
        expected += chunk
        stream.publish(SID, {"process_id": "p1", "chunk": chunk}, event_type="agent.terminal.output")
    epoch, _latest = stream.watermark()

    window = stream.since(epoch, 0)
    assert not window["snapshot_required"] and not window["truncated"]
    assert "".join(ev["payload"]["chunk"] for ev in window["events"]) == expected


def test_short_unseen_suffix_of_large_run_and_escaped_closed_turn_reload_threshold():
    # A 100-byte unseen suffix after >300 KB already seen must not trigger a reload.
    stream = SessionEvents()
    offset = 0
    for _ in range(300):
        stream.publish(SID, {"text": "x" * 1024, "turn_id": "t1", "segment": 0, "offset": offset},
                       event_type="message.delta")
        offset += 1024
    epoch, seen = stream.watermark()
    stream.publish(SID, {"text": "tail", "turn_id": "t1", "segment": 0, "offset": offset},
                   event_type="message.delta")
    stream.publish(SID, {"text": "done"}, event_type="message.complete")
    tail_window = stream.since(epoch, seen)
    assert not tail_window["snapshot_required"] and not tail_window["truncated"]
    assert [ev["type"] for ev in tail_window["events"]] == ["message.delta", "message.complete"]

    # Escaped backslashes double in compact JSON, crossing 256 KiB once closed while plain 'x' stays under.
    esc, plain = SessionEvents(), SessionEvents()
    offset = 0
    for _ in range(160):
        esc.publish(SID, {"text": "\\" * 1024, "turn_id": "t1", "segment": 0, "offset": offset},
                    event_type="message.delta")
        plain.publish(SID, {"text": "x" * 1024, "turn_id": "t1", "segment": 0, "offset": offset},
                      event_type="message.delta")
        offset += 1024
    esc.publish(SID, {"text": "ok"}, event_type="message.complete")
    plain.publish(SID, {"text": "ok"}, event_type="message.complete")
    assert esc.since(esc.watermark()[0], 0, max_bytes=1_000_000)["snapshot_required"] is True
    assert plain.since(plain.watermark()[0], 0, max_bytes=1_000_000)["snapshot_required"] is False
    # Non-paging callers without max_bytes still get the full replay above 256 KiB.
    assert esc.since(esc.watermark()[0], 0)["snapshot_required"] is False


def test_non_paging_caller_matches_full_content_at_every_drop_point_above_256kib():
    # 30 × 12 KiB chunks (~360 KiB) mid-reply, plus a 26 × 10 KiB reply dropped at seq 25.
    segments, frames = TurnSegments(), []
    frames.append(("message.start", stamp_reply_frame(segments, "message.start", {})))
    for i in range(30):
        frames.append(("message.delta", stamp_reply_frame(segments, "message.delta", {"text": f"{i:02d}:" + "a" * 12_285})))
    whole = _uninterrupted(frames)
    for dropped in range(1, len(frames) + 1):
        stream, client = SessionEvents(), Client()
        stream.observers.add(client.write)
        _publish(stream, frames[:dropped])
        stream.observers.clear()
        _publish(stream, frames[dropped:])
        window = stream.since(client.epoch, client.seen)
        assert not window["snapshot_required"] and not window["truncated"] and "more" not in window
        for params in window["events"]:
            client.apply(params)
        assert client.log == whole, dropped

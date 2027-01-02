"""The gateway session authority's reconnect replay survives a long streamed reply.

``SessionEvents.since`` (``session.events.since`` on the canonical socket) and ``catch_up`` read the
same shared replay ring. A reply of more chunks than the ring holds used to answer
``snapshot_required``, so a reconnecting viewer dropped its live turn and re-snapshotted.
"""

from tui_gateway import event_replay


def test_a_reconnect_after_a_long_reply_replays_it_instead_of_requiring_a_snapshot():
    from gateway.session_events import SessionEvents

    event_replay.reset_replay_state()
    event_replay.configure(coalesce_deltas=True)  # dashboard.replay_coalesce_deltas: true
    stream = SessionEvents()
    stream.publish("chat", {"turn_id": "t"}, event_type="message.start")
    reply, offset = "", 0
    for index in range(1500):
        chunk = f"token{index} "
        stream.publish("chat", {"text": chunk, "turn_id": "t", "segment": 0, "offset": offset},
                       event_type="message.delta")
        offset += len(chunk)
        reply += chunk
    epoch, _sequence = stream.watermark()

    replay = stream.since(epoch, 0)
    assert not replay["snapshot_required"]
    assert [frame["type"] for frame in replay["events"]] == ["message.start", "message.delta"]
    delta = replay["events"][-1]
    assert delta["session_id"] == "chat" and delta["payload"]["text"] == reply and delta["payload"]["offset"] == 0

    class Sink:
        frames = []

        def write(self, frame):
            self.frames.append(frame)
            return True

    with stream.lock:
        stream.catch_up(Sink(), epoch, 0)
    assert [frame["params"]["type"] for frame in Sink.frames] == ["message.start", "message.delta"]
    event_replay.configure(coalesce_deltas=False)
    event_replay.reset_replay_state()


def test_a_resume_that_comes_late_still_gets_what_streamed_since_the_replay():
    """Between a reconnect's replay and its resume a busy gateway can stream more tokens than the ring
    has entries; ``catch_up`` then had nothing to send and the reply kept a silent hole."""
    from gateway.session_events import SessionEvents

    event_replay.reset_replay_state()
    event_replay.configure(coalesce_deltas=True)
    stream, received = SessionEvents(), []

    class Sink:
        def write(self, frame):
            received.append(frame["params"]["payload"]["text"])
            return True

    def tokens(start, stop):
        for index in range(start, stop):
            stream.publish("chat", {"text": "tok ", "turn_id": "t", "segment": 0, "offset": 4 * index},
                           event_type="message.delta")

    tokens(0, 10)
    epoch, answered = stream.watermark()
    tokens(10, 700)
    with stream.lock:
        stream.catch_up(Sink(), epoch, answered)
    assert "".join(received) == "tok " * 690
    event_replay.configure(coalesce_deltas=False)
    event_replay.reset_replay_state()


def test_a_long_coalesced_reply_counts_wire_bytes_not_per_chunk_overhead():
    """2,500 four-byte tokens are ~10 KB on the wire, not >320 KB (128 B/chunk ring accounting)."""
    from gateway.session_events import SessionEvents

    event_replay.reset_replay_state()
    event_replay.configure(coalesce_deltas=True)
    try:
        stream = SessionEvents()
        for index in range(2500):
            stream.publish("chat", {"text": "tok ", "turn_id": "t", "segment": 0, "offset": 4 * index},
                           event_type="message.delta")
        epoch, _latest = stream.watermark()
        replay = stream.since(epoch, 0)
        assert not replay["snapshot_required"]
        assert len(replay["events"]) == 1 and replay["events"][0]["payload"]["text"] == "tok " * 2500
    finally:
        event_replay.configure(coalesce_deltas=False)
        event_replay.reset_replay_state()


def test_catch_up_delivers_large_tool_burst_between_replay_and_resume():
    """The 256 KiB reload cap protects hello/events.since; catch_up must not silently drop a burst."""
    from gateway.session_events import SessionEvents

    event_replay.reset_replay_state()
    event_replay.configure(coalesce_deltas=True)
    try:
        stream, received = SessionEvents(), []

        class Sink:
            def write(self, frame):
                received.append(frame["params"]["payload"]["tool_id"])
                return True

        stream.publish("chat", {"turn_id": "t"}, event_type="message.start")
        epoch, answered = stream.watermark()
        for index in range(6):
            stream.publish("chat", {"tool_id": str(index), "result": "x" * 50_000}, event_type="tool.complete")
        with stream.lock:
            stream.catch_up(Sink(), epoch, answered)
        assert received == [str(index) for index in range(6)]
    finally:
        event_replay.configure(coalesce_deltas=False)
        event_replay.reset_replay_state()

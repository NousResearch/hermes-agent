"""A long streamed turn stays replayable: deltas fold into one catch-up per open block.

Every streamed chunk used to take its own replay-ring entry, so a 2,000-token reply pushed the turn's
``message.start`` (and every tool frame before it) out of the 512-entry window: a client reconnecting
mid-turn got ``truncated`` and had to refetch the transcript while the reply was still streaming.
"""

import pytest

from tui_gateway import event_replay


@pytest.fixture(autouse=True)
def _clean():
    event_replay.reset_replay_state()
    event_replay.configure(coalesce_deltas=True)  # dashboard.replay_coalesce_deltas: true
    yield
    event_replay.configure(coalesce_deltas=False)
    event_replay.reset_replay_state()


def _stamp(sid, etype, payload):
    frame = {"jsonrpc": "2.0", "method": "event", "params": {"type": etype, "session_id": sid, "payload": payload}}
    event_replay._stamp_event(frame)
    return frame["params"]["seq"]


def _stream_reply(sid, words, *, turn_id="turn-1", segment=0):
    offset, text = 0, ""
    for index in range(words):
        chunk = f"w{index} "
        _stamp(sid, "message.delta", {"text": chunk, "turn_id": turn_id, "segment": segment, "offset": offset})
        offset += len(chunk)
        text += chunk
    return text


def test_a_long_streamed_turn_replays_whole_with_one_catch_up_delta_per_block():
    _stamp("s", "message.start", {"turn_id": "turn-1"})
    _stamp("s", "tool.start", {"tool_id": "t1", "name": "terminal"})
    _stamp("s", "tool.complete", {"tool_id": "t1", "name": "terminal"})
    reply = _stream_reply("s", 2000)
    midway = event_replay.latest_seq("s") - 500

    # A reconnect from before the turn: nothing is truncated, and the reply arrives as ONE delta
    # carrying the block's whole text at offset 0 of its segment, stamped with its last chunk's seq.
    assert not event_replay.is_truncated("s", 0)
    replay = event_replay.events_since("s", 0)
    assert [event["type"] for event in replay] == ["message.start", "tool.start", "tool.complete", "message.delta"]
    catch_up = replay[-1]
    assert catch_up["payload"] == {"text": reply, "turn_id": "turn-1", "segment": 0, "offset": 0}
    assert catch_up["seq"] == event_replay.latest_seq("s")

    # A reconnect from mid-reply gets only the unseen tail, at the offset it starts from.
    tail = event_replay.events_since("s", midway)
    assert len(tail) == 1
    seen = sum(len(f"w{index} ") for index in range(midway - 3))
    assert tail[0]["payload"]["offset"] == seen and tail[0]["payload"]["text"] == reply[seen:]

    # The completed record closes the block: a later delta starts a new one, so order is kept.
    _stamp("s", "message.complete", {"text": reply})
    _stamp("s", "message.delta", {"text": "next", "turn_id": "turn-2", "segment": 0, "offset": 0})
    assert [event["type"] for event in event_replay.events_since("s", 0)][-2:] == ["message.complete", "message.delta"]
    assert event_replay.replay_stats()["events"] == 6


def test_an_agent_terminal_run_splits_without_dropping_or_repeating_output():
    expected = "".join(f"line {index:04d}\n" * 4 for index in range(400))
    for index in range(400):
        _stamp("s", "agent.terminal.output", {"process_id": "p1", "chunk": f"line {index:04d}\n" * 4})

    replayed = event_replay.events_since("s", 0)
    assert len(replayed) > 1
    assert all(ev["payload"]["process_id"] == "p1" for ev in replayed)
    assert all(len(ev["payload"]["chunk"].encode()) <= event_replay_tail_bytes() for ev in replayed)
    assert "".join(ev["payload"]["chunk"] for ev in replayed) == expected
    assert not event_replay.is_truncated("s", 0)


def test_the_legacy_default_keeps_one_replay_entry_per_chunk():
    event_replay.configure(coalesce_deltas=False)
    _stamp("s", "message.start", {"turn_id": "turn-1"})
    _stream_reply("s", 3)

    assert [event["payload"].get("text") for event in event_replay.events_since("s", 0)] == [None, "w0 ", "w1 ", "w2 "]


def event_replay_tail_bytes():
    from tui_gateway.event_replay_deltas import TOOL_TAIL_BYTES
    return TOOL_TAIL_BYTES


def test_a_flood_of_empty_chunks_is_held_to_the_ring_byte_cap(monkeypatch):
    # One run is one ring entry, so the 512-entry cap cannot bound it: each chunk's own retained
    # cost must count against the byte caps, or empty chunks would grow a run for free.
    monkeypatch.setattr(event_replay, "_REPLAY_BUFFER_BYTES_MAX", 64 * 1024)
    for _ in range(5000):
        _stamp("s", "message.delta", {"text": "", "turn_id": "turn-1", "segment": 0, "offset": 0})

    stats = event_replay.replay_stats()
    assert 0 < stats["bytes"] <= 64 * 1024
    assert event_replay.is_truncated("s", 0)


def test_a_segment_streamed_again_is_not_joined_to_its_first_copy():
    # Joined, the client's upsert by offset could not drop the copy. Offsets count UTF-16 units.
    for offset, text in ((0, "\U0001f600 "), (3, "two"), (0, "\U0001f600 "), (3, "two")):
        _stamp("s", "message.delta", {"text": text, "turn_id": "turn-1", "segment": 0, "offset": offset})

    replayed = [(event["payload"]["offset"], event["payload"]["text"]) for event in event_replay.events_since("s", 0)]
    assert replayed == [(0, "\U0001f600 two"), (0, "\U0001f600 two")]


def test_unseen_bytes_counts_only_unseen_suffix_and_json_escaping():
    from gateway.session_events import REPLAY_MAX_BYTES

    offset = 0
    for _ in range(160):
        chunk = "\\" * 1024
        last = _stamp("esc", "message.delta", {"text": chunk, "turn_id": "t1", "segment": 0, "offset": offset})
        offset += len(chunk)
    offset = 0
    for _ in range(160):
        chunk = "x" * 1024
        last_plain = _stamp("plain", "message.delta", {"text": chunk, "turn_id": "t1", "segment": 0, "offset": offset})
        offset += len(chunk)

    assert event_replay.unseen_bytes("esc", 0) > REPLAY_MAX_BYTES
    assert event_replay.unseen_bytes("plain", 0) < REPLAY_MAX_BYTES
    # Fully seen run costs zero bytes.
    assert event_replay.unseen_bytes("esc", last) == 0
    assert event_replay.unseen_bytes("plain", last_plain) == 0

    # Appending 100 unseen bytes onto a >300 KB already-seen run charges only the unseen suffix.
    offset = 0
    for _ in range(300):
        last_seen = _stamp("tail", "message.delta", {"text": "x" * 1024, "turn_id": "t1", "segment": 0, "offset": offset})
        offset += 1024
    _stamp("tail", "message.delta", {"text": "y" * 100, "turn_id": "t1", "segment": 0, "offset": offset})
    assert event_replay.unseen_bytes("tail", last_seen) < 1024


def test_rendered_is_joined_only_when_every_chunk_in_the_run_has_it():
    _stamp("mixed", "message.delta", {"text": "hello ", "rendered": "<b>hello </b>", "turn_id": "t1", "segment": 0, "offset": 0})
    _stamp("mixed", "message.delta", {"text": "world", "turn_id": "t1", "segment": 0, "offset": 6})
    [mixed] = event_replay.events_since("mixed", 0)
    assert mixed["payload"]["text"] == "hello world"
    assert "rendered" not in mixed["payload"]

    _stamp("full", "message.delta", {"text": "a", "rendered": "<i>a</i>", "turn_id": "t1", "segment": 0, "offset": 0})
    _stamp("full", "message.delta", {"text": "b", "rendered": "<i>b</i>", "turn_id": "t1", "segment": 0, "offset": 1})
    [full] = event_replay.events_since("full", 0)
    assert full["payload"]["text"] == "ab"
    assert full["payload"]["rendered"] == "<i>a</i><i>b</i>"

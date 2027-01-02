"""Adjacent reasoning.delta / message.delta frame coalescing in FanoutBatch and WSTransport.

Regression / performance coverage for azza10/hermes-agent#1 (NousResearch/hermes-agent#151097).
"""

from __future__ import annotations

import asyncio
import json

import pytest

from tests.waiting import async_wait_until
from tui_gateway import ws as ws_mod
from tui_gateway.transport import FanoutBatch, FanoutTransport, coalesce_delta_lines
from tui_gateway.ws import WSTransport


def _dumps(obj: object) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _delta_frame(
    etype: str,
    text: object,
    *,
    session_id: str = "s1",
    seq: int | None = None,
    extra_params: dict | None = None,
    extra_payload: dict | None = None,
) -> dict:
    payload: dict = {"text": text}
    if extra_payload:
        payload.update(extra_payload)
    params: dict = {"type": etype, "session_id": session_id, "payload": payload}
    if seq is not None:
        params["seq"] = seq
    if extra_params:
        params.update(extra_params)
    return {"jsonrpc": "2.0", "method": "event", "params": params}


def test_coalesces_adjacent_reasoning_and_message_deltas_with_matching_metadata():
    stamp = {"authority_epoch": 3, "execution_generation": 7, "admission_id": "adm-1", "replay_epoch": "ep-1"}
    lines = [
        _dumps(_delta_frame("reasoning.delta", "think ", seq=1, extra_params=stamp, extra_payload={"verbose": True})),
        _dumps(_delta_frame("reasoning.delta", "hard", seq=2, extra_params=stamp, extra_payload={"verbose": True})),
        _dumps(_delta_frame("reasoning.delta", "!", seq=3, extra_params=stamp, extra_payload={"verbose": True})),
        _dumps(_delta_frame(
            "message.delta", "👀 ", seq=4, extra_params=stamp,
            extra_payload={"turn_id": "t1", "segment": 0, "offset": 0, "rendered": "<b>👀 </b>"},
        )),
        _dumps(_delta_frame(
            "message.delta", "ok", seq=5, extra_params=stamp,
            extra_payload={"turn_id": "t1", "segment": 0, "offset": 3, "rendered": "<b>ok</b>"},
        )),
    ]

    coalesced = [json.loads(line) for line in coalesce_delta_lines(lines)]
    assert coalesced == [
        _delta_frame("reasoning.delta", "think hard!", seq=3, extra_params=stamp, extra_payload={"verbose": True}),
        _delta_frame(
            "message.delta", "👀 ok", seq=5, extra_params=stamp,
            extra_payload={"turn_id": "t1", "segment": 0, "offset": 0, "rendered": "<b>👀 </b><b>ok</b>"},
        ),
    ]


def test_does_not_coalesce_when_metadata_flags_stamps_offsets_or_seq_differ():
    cases = [
        # Different session_id
        [
            _dumps(_delta_frame("reasoning.delta", "a", session_id="s1")),
            _dumps(_delta_frame("reasoning.delta", "b", session_id="s2")),
        ],
        # Different event type
        [
            _dumps(_delta_frame("reasoning.delta", "a")),
            _dumps(_delta_frame("message.delta", "b")),
        ],
        # thinking.delta replaces a status line and must never be concatenated
        [
            _dumps(_delta_frame("thinking.delta", "working")),
            _dumps(_delta_frame("thinking.delta", "almost done")),
        ],
        # Different execution_generation / authority_epoch / replay_epoch
        [
            _dumps(_delta_frame("reasoning.delta", "a", extra_params={"execution_generation": 1})),
            _dumps(_delta_frame("reasoning.delta", "b", extra_params={"execution_generation": 2})),
        ],
        [
            _dumps(_delta_frame("reasoning.delta", "a", extra_params={"authority_epoch": 1})),
            _dumps(_delta_frame("reasoning.delta", "b", extra_params={"authority_epoch": 2})),
        ],
        [
            _dumps(_delta_frame("reasoning.delta", "a", extra_params={"replay_epoch": "e1"})),
            _dumps(_delta_frame("reasoning.delta", "b", extra_params={"replay_epoch": "e2"})),
        ],
        # Different boolean flags or bool vs int or missing flag
        [
            _dumps(_delta_frame("reasoning.delta", "a", extra_payload={"verbose": True})),
            _dumps(_delta_frame("reasoning.delta", "b", extra_payload={"verbose": False})),
        ],
        [
            _dumps(_delta_frame("reasoning.delta", "a", extra_payload={"verbose": True})),
            _dumps(_delta_frame("reasoning.delta", "b")),
        ],
        [
            _dumps(_delta_frame("reasoning.delta", "a", extra_payload={"verbose": True})),
            _dumps(_delta_frame("reasoning.delta", "b", extra_payload={"verbose": 1})),
        ],
        # Extra key on one frame (params or payload or top-level)
        [
            _dumps(_delta_frame("message.delta", "a")),
            _dumps(_delta_frame("message.delta", "b", extra_params={"extra": True})),
        ],
        [
            _dumps(_delta_frame("message.delta", "a")),
            _dumps(_delta_frame("message.delta", "b", extra_payload={"extra": True})),
        ],
        [
            _dumps({**_delta_frame("message.delta", "a"), "extra": 1}),
            _dumps({**_delta_frame("message.delta", "b"), "extra": 1}),
        ],
        # Different turn_id / segment or non-contiguous / one-sided offset
        [
            _dumps(_delta_frame("message.delta", "a", extra_payload={"turn_id": "t1", "segment": 0, "offset": 0})),
            _dumps(_delta_frame("message.delta", "b", extra_payload={"turn_id": "t2", "segment": 0, "offset": 1})),
        ],
        [
            _dumps(_delta_frame("message.delta", "a", extra_payload={"turn_id": "t1", "segment": 0, "offset": 0})),
            _dumps(_delta_frame("message.delta", "b", extra_payload={"turn_id": "t1", "segment": 1, "offset": 1})),
        ],
        [
            _dumps(_delta_frame("message.delta", "ab", extra_payload={"turn_id": "t1", "segment": 0, "offset": 0})),
            _dumps(_delta_frame("message.delta", "ab", extra_payload={"turn_id": "t1", "segment": 0, "offset": 0})),
        ],
        [
            _dumps(_delta_frame("message.delta", "a", extra_payload={"offset": 0})),
            _dumps(_delta_frame("message.delta", "b")),
        ],
        # Mixed rendered presence
        [
            _dumps(_delta_frame("message.delta", "a", extra_payload={"rendered": "<i>a</i>"})),
            _dumps(_delta_frame("message.delta", "b")),
        ],
        # Non-monotonic or one-sided seq
        [
            _dumps(_delta_frame("reasoning.delta", "a", seq=5)),
            _dumps(_delta_frame("reasoning.delta", "b", seq=5)),
        ],
        [
            _dumps(_delta_frame("reasoning.delta", "a", seq=5)),
            _dumps(_delta_frame("reasoning.delta", "b", seq=4)),
        ],
        [
            _dumps(_delta_frame("reasoning.delta", "a", seq=5)),
            _dumps(_delta_frame("reasoning.delta", "b")),
        ],
    ]

    for lines in cases:
        assert coalesce_delta_lines(lines) == lines


def test_preserves_order_around_non_delta_frames_and_segment_boundaries():
    start = _dumps({"jsonrpc": "2.0", "method": "event", "params": {"type": "message.start", "session_id": "s1", "seq": 1}})
    r1 = _dumps(_delta_frame("reasoning.delta", "step ", seq=2))
    r2 = _dumps(_delta_frame("reasoning.delta", "1", seq=3))
    tool = _dumps({"jsonrpc": "2.0", "method": "event", "params": {"type": "tool.start", "session_id": "s1", "seq": 4, "payload": {"tool_id": "t", "name": "bash"}}})
    m1 = _dumps(_delta_frame("message.delta", "hi ", seq=5))
    m2 = _dumps(_delta_frame("message.delta", "there", seq=6))
    boundary = _dumps(_delta_frame("message.delta", None, seq=7))
    m3 = _dumps(_delta_frame("message.delta", "next", seq=8))
    reply = _dumps({"jsonrpc": "2.0", "id": "interrupt-1", "result": {"ok": True}})
    done = _dumps({"jsonrpc": "2.0", "method": "event", "params": {"type": "message.complete", "session_id": "s1", "seq": 9, "payload": {"text": "done"}}})

    batch = FanoutBatch([start, r1, r2, tool, m1, m2, boundary, m3, reply, done])
    frames = list(batch)
    assert [f.get("id") or f["params"]["type"] for f in frames] == [
        "message.start",
        "reasoning.delta",
        "tool.start",
        "message.delta",
        "message.delta",
        "message.delta",
        "interrupt-1",
        "message.complete",
    ]
    assert frames[1]["params"]["payload"]["text"] == "step 1"
    assert frames[1]["params"]["seq"] == 3
    assert frames[3]["params"]["payload"]["text"] == "hi there"
    assert frames[3]["params"]["seq"] == 6
    assert frames[4]["params"]["payload"]["text"] is None
    assert frames[5]["params"]["payload"]["text"] == "next"
    # Single unmerged frames stay verbatim without re-serialization.
    assert batch.lines[0] is start
    assert batch.lines[2] is tool
    assert batch.lines[4] is boundary
    assert batch.lines[5] is m3
    assert batch.lines[6] is reply
    assert batch.lines[7] is done


def test_malformed_non_json_and_non_string_delta_frames_pass_through_untouched():
    lines = [
        "not-json-at-all",
        '{"jsonrpc":"2.0","method":"event","params":{"type":"reasoning.delta"',
        "null",
        '["reasoning.delta"]',
        _dumps({"jsonrpc": "2.0", "method": "event", "params": {"type": ["message.delta"], "session_id": "s1", "payload": {"text": "x"}}}),
        _dumps(_delta_frame("reasoning.delta", 123)),
        _dumps(_delta_frame("reasoning.delta", 456)),
        _dumps(_delta_frame("message.delta", True)),
        _dumps(_delta_frame("message.delta", {"nested": "x"})),
        _dumps(_delta_frame("reasoning.delta", "a", session_id="")),
        _dumps(_delta_frame("reasoning.delta", "b", session_id="")),
        _dumps(_delta_frame("reasoning.delta", "a", extra_params={"seq": True})),
        _dumps(_delta_frame("reasoning.delta", "b", extra_params={"seq": True})),
        _dumps(_delta_frame("message.delta", "a", extra_payload={"offset": False})),
        _dumps(_delta_frame("message.delta", "b", extra_payload={"offset": False})),
        _dumps(_delta_frame("message.delta", "a", extra_payload={"rendered": None})),
        _dumps(_delta_frame("message.delta", "b", extra_payload={"rendered": None})),
    ]

    assert coalesce_delta_lines(lines) == lines


def test_coalesced_frame_escapes_unicode_line_separators():
    lines = [
        _dumps(_delta_frame("reasoning.delta", "a\u2028")),
        _dumps(_delta_frame("reasoning.delta", "b\u2029")),
    ]
    [merged] = coalesce_delta_lines(lines)
    assert "\u2028" not in merged and "\u2029" not in merged
    assert json.loads(merged)["params"]["payload"]["text"] == "a\u2028b\u2029"


@pytest.mark.asyncio
async def test_ws_safe_send_many_coalesces_adjacent_deltas_and_preserves_order():
    sent: list[str] = []

    class FakeWS:
        async def send_text(self, line: str) -> None:
            sent.append(line)

    transport = WSTransport(FakeWS(), asyncio.get_running_loop(), peer="coalesce-safe-send")
    lines = [
        "raw-non-json",
        _dumps(_delta_frame("reasoning.delta", "foo ", seq=1)),
        _dumps(_delta_frame("reasoning.delta", "bar", seq=2)),
        _dumps({"jsonrpc": "2.0", "id": "r1", "result": {"ok": True}}),
        _dumps(_delta_frame("message.delta", "he", seq=3)),
        _dumps(_delta_frame("message.delta", "llo", seq=4)),
    ]
    await transport._safe_send_many(lines)

    assert sent[0] == "raw-non-json"
    parsed = [json.loads(line) for line in sent[1:]]
    assert parsed == [
        _delta_frame("reasoning.delta", "foo bar", seq=2),
        {"jsonrpc": "2.0", "id": "r1", "result": {"ok": True}},
        _delta_frame("message.delta", "hello", seq=4),
    ]


@pytest.mark.asyncio
async def test_ws_write_flush_window_coalesces_buffered_streaming_tokens(monkeypatch):
    monkeypatch.setattr(ws_mod, "_TOKEN_COALESCE_S", 30.0)
    sent: list[dict] = []

    class FakeWS:
        async def send_text(self, line: str) -> None:
            sent.append(json.loads(line))

    transport = WSTransport(FakeWS(), asyncio.get_running_loop(), peer="coalesce-flush-window")
    try:
        # First token flushes immediately on the leading edge.
        assert transport.write(_delta_frame("reasoning.delta", "first", seq=1))
        await async_wait_until(lambda: len(sent) == 1, what="leading-edge token sent")

        # Subsequent tokens sit in the coalesce window; a non-streaming frame flushes them ahead of itself.
        for seq, chunk in ((2, "a"), (3, "b"), (4, "c")):
            assert transport.write(_delta_frame("reasoning.delta", chunk, seq=seq))
        done = {"jsonrpc": "2.0", "method": "event", "params": {"type": "message.complete", "session_id": "s1", "seq": 5, "payload": {"text": "ok"}}}
        assert await transport.write_async(done)

        assert sent == [
            _delta_frame("reasoning.delta", "first", seq=1),
            _delta_frame("reasoning.delta", "abc", seq=4),
            done,
        ]
    finally:
        transport.close()


@pytest.mark.asyncio
async def test_ws_write_timer_flush_coalesces_buffered_streaming_tokens(monkeypatch):
    monkeypatch.setattr(ws_mod, "_TOKEN_COALESCE_S", 30.0)
    sent: list[dict] = []

    class FakeWS:
        async def send_text(self, line: str) -> None:
            sent.append(json.loads(line))

    transport = WSTransport(FakeWS(), asyncio.get_running_loop(), peer="coalesce-timer-flush")
    try:
        assert transport.write(_delta_frame("message.delta", "first", seq=1))
        await async_wait_until(lambda: len(sent) == 1, what="leading-edge token sent")

        for seq, chunk in ((2, "foo "), (3, "bar"), (4, "!")):
            assert transport.write(_delta_frame("message.delta", chunk, seq=seq))
        # Trigger the scheduled token flush deterministically without sleeping.
        transport._flush_tokens()
        await async_wait_until(lambda: len(sent) == 2, what="coalesced timer flush sent")

        assert sent == [
            _delta_frame("message.delta", "first", seq=1),
            _delta_frame("message.delta", "foo bar!", seq=4),
        ]
    finally:
        transport.close()


@pytest.mark.asyncio
async def test_fanout_drain_coalesces_backlogged_deltas_ahead_of_completion():
    sent: list[dict] = []
    first_entered = asyncio.Event()
    release_first = asyncio.Event()

    class FakeWS:
        async def send_text(self, line: str) -> None:
            frame = json.loads(line)
            if frame.get("params", {}).get("seq") == 1:
                first_entered.set()
                await release_first.wait()
            sent.append(frame)

    transport = WSTransport(FakeWS(), asyncio.get_running_loop(), peer="coalesce-fanout")
    fanout = FanoutTransport(transport)
    try:
        assert fanout.write(_delta_frame("reasoning.delta", "seed", seq=1))
        await asyncio.wait_for(first_entered.wait(), timeout=5)
        for seq, chunk in ((2, "x"), (3, "y"), (4, "z")):
            assert fanout.write(_delta_frame("reasoning.delta", chunk, seq=seq))
        done = {"jsonrpc": "2.0", "method": "event", "params": {"type": "message.complete", "session_id": "s1", "seq": 5, "payload": {"text": "done"}}}
        assert fanout.write(done)

        release_first.set()
        await async_wait_until(
            lambda: not any(peer.writing for peer in fanout._peers),
            what="fanout drained",
        )
        assert sent == [
            _delta_frame("reasoning.delta", "seed", seq=1),
            _delta_frame("reasoning.delta", "xyz", seq=4),
            done,
        ]
    finally:
        release_first.set()
        fanout.close()
        transport.close()

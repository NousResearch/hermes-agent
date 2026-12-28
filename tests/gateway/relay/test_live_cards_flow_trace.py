"""Local integration trace: REAL StreamConsumer + REAL RelayAdapter + stub
transport. Reproduces the multi-segment live-cards turn to reveal the exact
op sequence the connector sees (finding #4/#5 forensics — Alice canary).

Run: python -m pytest tests/gateway/relay/test_live_cards_flow_trace.py -q -s
"""
import asyncio


class TraceTransport:
    """Stub connector transport recording every outbound op."""

    def __init__(self, fail_ops=None):
        self.ops = []
        self.fail_ops = set(fail_ops or ())
        self._ts = 1000

    async def send_outbound(self, payload, platform=None):
        op = payload.get("op")
        self.ops.append(dict(payload))
        if op in self.fail_ops:
            return {"success": False, "error": f"stub-forced {op} failure"}
        self._ts += 1
        return {"success": True, "message_id": f"{self._ts}.000"}


def _mk_adapter(supported_ops=("send", "edit", "typing", "draft", "task_card", "task_card_stop")):
    # Reuse the live-cards test helper wiring (descriptor + config stubs).
    from tests.gateway.relay.test_relay_live_cards import _connected_adapter
    adapter, _ = _connected_adapter(supported_ops=supported_ops)
    t = TraceTransport()
    adapter._transport = t
    return adapter, t


def test_trace_parallel_turns_do_not_collide():
    """Finding #10 (live): three concurrent turns in ONE flat DM must keep
    fully independent stream + card identities. Per-chat keying merged
    turn B's card into turn A's and clobbered seal state (3x duplicates)."""
    adapter, t = _mk_adapter()
    loop = asyncio.new_event_loop()
    # Each turn's metadata carries its own thread anchor (inbound stamps
    # thread_ts = event.thread_ts or ts on every top-level message).
    md_a = {"thread_ts": "100.1"}
    md_b = {"thread_ts": "200.2"}

    async def interleaved():
        # A and B stream interleaved on the SAME chat with different anchors
        await adapter.send_draft("C1", 11, "A partial", metadata=md_a)
        await adapter.send_draft("C1", 12, "B partial", metadata=md_b)
        # A's card and B's card must be distinct card_ids
        await adapter.send_native_task_card_progress(
            "C1", [{"id": "t1", "title": "x", "status": "in_progress"}],
            reply_to=None, metadata=md_a)
        await adapter.send_native_task_card_progress(
            "C1", [{"id": "t2", "title": "y", "status": "in_progress"}],
            reply_to=None, metadata=md_b)
        # A seals; B keeps streaming — B's state must survive A's seal
        ra = await adapter.send("C1", "A final.", metadata=md_a)
        await adapter.send_draft("C1", 12, "B partial more", metadata=md_b)
        rb = await adapter.send("C1", "B final.", metadata=md_b)
        return ra, rb

    _ra, _rb = loop.run_until_complete(interleaved())
    drafts = [o for o in t.ops if o["op"] == "draft"]
    seals = [o for o in drafts if o.get("final")]
    cards = [o for o in t.ops if o["op"] == "task_card"]
    plain = [o for o in t.ops if o["op"] == "send"]
    # Distinct card identities per turn:
    assert len({c["card_id"] for c in cards}) == 2, cards
    # Each turn sealed its OWN stream (2 seals, matching draft_ids 11/12):
    assert sorted(s["draft_id"] for s in seals) == [11, 12], seals
    # No leaked plain send: both finals absorbed by their own seals:
    assert not plain, plain
    # B's post-A-seal frame was NOT dropped by A's tombstone:
    b_frames = [d for d in drafts if d["draft_id"] == 12 and not d.get("final")]
    assert len(b_frames) == 2, b_frames

"""A2A forwarded tasks: a resend stays a retry after the process-local id memory forgot it
(andrexibiza 5480715949 P2c)."""
from gateway.config import PlatformConfig
from plugins.platforms.a2a import protocol, sessions
from plugins.platforms.a2a.adapter import A2AAdapter


def _adapter():
    adapter = A2AAdapter(PlatformConfig(enabled=True, extra={"agents": {"dev": {"profile": "dev", "tenant": "dev"}}}))
    return adapter, adapter._agents["dev"]


def test_a_resend_evicted_from_the_process_memory_is_still_a_retry(monkeypatch):
    monkeypatch.setenv("A2A_MAX_PINGPONG_TURNS", "2")
    adapter, agent = _adapter()
    adapter._MAX_FORWARDED_INPUTS = 1
    seen = []

    def forward(agent_arg, peer, context_id, framed_text, *, input_id):
        seen.append(input_id)
        return "owner reply", protocol.STATE_COMPLETED

    adapter._forward_to_profile = forward  # type: ignore[method-assign]
    first = protocol.text_message(protocol.ROLE_USER, "first", context_id="ctx-evict")
    other = protocol.text_message(protocol.ROLE_USER, "other", context_id="ctx-elsewhere")
    adapter._prepare_task({"tenant": "dev", "message": dict(first)}, "peer-x", agent=agent)
    adapter._prepare_task({"tenant": "dev", "message": other}, "peer-x", agent=agent)  # evicts "first"
    for _ in range(3):
        task, _ = adapter._prepare_task({"tenant": "dev", "message": dict(first)}, "peer-x", agent=agent)
        assert task["status"]["state"] == protocol.STATE_COMPLETED
    assert len({seen[0], *seen[2:]}) == 1
    log = protocol.load_conversation("ctx-evict", limit=0, peer="peer-x", agent="dev")
    assert [entry["role"] for entry in log].count("user") == 1
    # The resends never spent the context's turn budget: the next distinct message is turn 2.
    # The counter is owner-scoped, so the probe uses the same key the adapter uses.
    assert adapter._turns.track(sessions.live_id("peer-x", "dev", "ctx-evict")) == 2


def test_a_full_background_pool_fails_the_task_with_a_clear_message(monkeypatch):
    """Bounded forwarding: when every worker + queued slot is taken, a non-blocking delegated task
    must FAIL with the capacity message — not be admitted onto a thread and not sit WORKING forever
    with nothing to record its outcome (the unbounded thread-per-task this replaces never refused)."""
    import threading

    from plugins.platforms.a2a import adapter as adapter_mod

    adapter, agent = _adapter()
    adapter._forward_workers, adapter._forward_capacity = 1, 1
    gate = threading.Event()
    dispatched = []

    def forward(agent_arg, peer, context_id, framed_text, *, input_id):
        dispatched.append(input_id)
        return "owner reply", protocol.STATE_COMPLETED

    adapter._forward_to_profile = forward  # type: ignore[method-assign]
    try:
        # Occupy the single admitted slot.
        assert adapter._submit_background(lambda: gate.wait(10), "a2a-forward") is True
        params = {"tenant": "dev", "configuration": {"blocking": False}, "message": protocol.text_message(
            protocol.ROLE_USER, "delegate this", context_id="ctx-busy")}
        task, pending = adapter._prepare_task(params, "peer-x", agent=agent)
        assert pending is None
        assert task["status"]["state"] == protocol.STATE_FAILED
        message = protocol.extract_text(task["status"]["message"])
        assert "A2A_FORWARD_WORKERS=1" in message and "capacity" in message
        assert dispatched == []  # nothing reached the destination profile
        assert adapter._forward_stats()["rejected"] >= 1
        assert adapter_mod.protocol.metrics.snapshot()["a2a_forwards_rejected"] >= 1
        # And the refused task left no pending reply behind (no orphan future to time out).
        assert "ctx-busy" not in adapter._pending_order
    finally:
        gate.set()
        import asyncio

        asyncio.run(adapter.disconnect())

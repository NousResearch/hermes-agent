"""Shared prepared-compaction helpers (``compression.prepare_ahead``, agent/compaction/modes/prepared.py).

The behaviour tests that lived here are now zero-mock Hypothesis properties in
tests/agent/compaction/test_compaction_r2_agent_properties/test_prepared_pass_properties.py. This module keeps
the helpers other suites import: a ``ContextCompressor`` whose summariser is stubbed at its model boundary
(``_compressor``), transcripts (``_messages``, ``_grow``), the turn-loop attributes ``maybe_prepare`` reads
(``_agent``) and the single summary row of a compacted list (``_summary_row``).

Two tests stay. One pins a message's identity across a store round trip for every kind of attached part. The
other credits only loopback sleep to a running pass's silent prefill (``CompressionClock`` shared with the
waiter): that needs a machine suspend between two monotonic readings inside ``_PendingPass``, which neither
configuration nor a loopback server can produce. Replacing ``share_with_waiter()`` with a plain lock in
``prepared.py`` is caught here and by no zero-mock suite.
"""
from __future__ import annotations

import copy
import threading
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.compaction.context_compressor import COMPRESSED_SUMMARY_METADATA_KEY, ContextCompressor
from agent.compaction.modes import prepared as pc
from agent.compaction.modes.prepared import PreparedCompaction
from session_rules.turns import durable_content
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle
from tests.waiting import wait_until


class _StubCompressor(ContextCompressor):
    """Records every summariser call; ``gate`` holds background passes only (shared with the worker copy)."""

    def _generate_summary(self, turns_to_summarize, focus_topic=None, memory_context="", bypass_cooldown=False):
        from hermes_constants import get_hermes_home

        worker = threading.current_thread().name == "compaction-prepare"
        if worker and self.read_seconds:
            from agent.local_prompt_progress import current_prompt_reading_hook

            pending = self.prepared_compaction._pending
            wait_until(lambda: pending.on_reading is not None, what="compaction waiting on the pass")
            current_prompt_reading_hook()(self.read_seconds)  # a local server reading the prompt
            self.after_read()
        if worker and self.gate is not None:
            from agent.auxiliary_client import AuxiliaryExplicitCancellation, _aux_interrupt_cancel_requested

            wait_until(lambda: self.gate.is_set() or _aux_interrupt_cancel_requested(), what="pass released or cancelled")
            if not self.gate.is_set():
                raise AuxiliaryExplicitCancellation()  # how the aux client ends a cancelled summary stream
        if worker and self.stream_progress:
            from agent.auxiliary_client import _aux_progress

            _aux_progress.hook()  # one streamed chunk
        self.calls.append({
            "worker": worker,
            "n_turns": len(turns_to_summarize),
            "first": turns_to_summarize[0].get("content", "")[:10],
            "previous": self._previous_summary,
            "focus": focus_topic,
            "home": str(get_hermes_home()),
        })
        body = f"Summary v{len(self.calls)} of {len(turns_to_summarize)} turns."
        self._previous_summary = body
        return self._with_summary_prefix(body)


def _compressor(*, enabled: bool = True, session_id: str = "S1") -> _StubCompressor:
    with patch("agent.compaction.context_compressor.get_model_context_length", return_value=40960):
        cc = _StubCompressor(model="test/model", protect_first_n=3, protect_last_n=5, quiet_mode=True)
        cc.context_length = 40960
    cc.threshold_tokens = 20000
    cc.tail_token_budget = 2500
    cc.calls, cc.gate, cc.stream_progress, cc.read_seconds, cc.after_read = [], None, False, 0.0, None
    cc._session_id = session_id
    if enabled:
        cc.prepared_compaction = PreparedCompaction()
    return cc


def _messages(n: int, size: int = 1200, tag: str = "m") -> list:
    msgs = [{"role": "system", "content": "sys"}]
    for i in range(n):
        msgs.append({"role": "user" if i % 2 == 0 else "assistant", "content": f"{tag}{i} " + "z" * size})
    return msgs


def _grow(msgs: list, n: int, size: int = 1200, tag: str = "new") -> list:
    return msgs + _messages(n, size=size, tag=tag)[1:]


def _agent(cc, tokens: int = 19500):
    cc.last_prompt_tokens = tokens
    # platform / _delegate_depth / _persist_disabled / _native_compaction_rejected: defaults the real AIAgent
    # always carries (init, or ``CompactionHostDefaults``).
    return SimpleNamespace(context_compressor=cc, compression_enabled=True, api_mode="chat_completions",
                           platform=None, _delegate_depth=0, _persist_disabled=False,
                           _native_compaction_rejected=False)


def _summary_row(compressed: list) -> dict:
    rows = [m for m in compressed if m.get(COMPRESSED_SUMMARY_METADATA_KEY)]
    assert len(rows) == 1
    return rows[0]


@pytest.mark.parametrize("part", [
    {"type": "image_url", "image_url": {"url": "https://example.org/a.png", "detail": "high"}},
    {"type": "input_image", "detail": "low"},
    {"type": "image"},
    {"type": "input_audio"},
    {"type": "audio"},
    {"type": "text", "text": "split \ud800 character"},
])
def test_identity_survives_a_session_db_round_trip_and_catches_a_rewind(tmp_path, part):
    msgs = _messages(20)
    before, after = {"type": "text", "text": "before"}, {"type": "text", "text": "after"}
    msgs[7]["content"] = [before, part, after]
    db = storage_handle(tmp_path)
    seed_session(db, "S1", "cli")
    for m in msgs[1:]:
        seed_messages(db, "S1", {"role": m["role"], "content": durable_content(m["content"])})
    replayed = [msgs[0]] + conversation(db, "S1")
    window = pc._Window("S1", 4, 15, pc.prefix_identities(replayed, 15))
    assert pc._mismatch(window, msgs, "S1", 4) is None, "the live dicts before their first persist"
    assert pc._mismatch(window, replayed, "S1", 4) is None
    changes = [
        [part, before, after],
        [before, after],
        [before, part, dict(after, text="edited")],
        [before, part, after, {"type": "input_text", "text": "one more instruction"}],
    ]
    if part["type"] == "image_url":
        changes.append([before, dict(part, image_url=dict(part["image_url"], detail="low")), after])
    for changed in changes:
        edited = list(replayed)
        edited[7] = dict(replayed[7], content=changed)
        miss = pc._mismatch(window, edited, "S1", 4)
        assert miss is not None and miss.code == "text_changed", changed
    rewound = copy.deepcopy(replayed)
    rewound[6]["message_uid"] = "a-new-row"
    assert "different message" in pc._mismatch(window, rewound, "S1", 4)


@pytest.mark.parametrize("host, idle", [("127.0.0.1", 10), ("192.168.1.2", 3610)])
def test_join_counts_only_loopback_sleep_during_silent_prefill(monkeypatch, host, idle):
    from agent import sleep_clock
    from agent.compaction import conversation_compression
    from agent.compaction.persistence import locks
    from agent.compaction.persistence.locks import CompressionCommitFence, compression_call_clock, compression_deadline_scope

    now, awake = 1000.0, 1000.0
    fake = SimpleNamespace(monotonic=lambda: now)
    monkeypatch.setattr(pc, "time", fake)
    monkeypatch.setattr(conversation_compression, "time", fake)
    monkeypatch.setattr(locks, "time", fake)
    monkeypatch.setattr(sleep_clock, "awake_seconds", lambda: awake)
    cc, msgs = _compressor(), _messages(30)
    cc.gate = threading.Event()
    started = threading.Event()
    generate = _StubCompressor._generate_summary

    def prefill(self, *args, **kwargs):
        with compression_call_clock(f"http://{host}:8080", "compression", fake.monotonic):
            started.set()
            return generate(self, *args, **kwargs)

    monkeypatch.setattr(_StubCompressor, "_generate_summary", prefill)
    running = pc.maybe_prepare(_agent(cc), msgs, origin="test")
    assert running is not None and started.wait(5)
    now += 1200  # Before the join, not the host's to reclaim.
    fence = CompressionCommitFence(total_ceiling_seconds=600)
    pending = cc.prepared_compaction._pending
    wait = pending.done.wait

    def suspend(timeout):
        nonlocal now, awake
        now += 3610
        awake += 10
        try:
            assert fence.seconds_since_progress() == pytest.approx(idle)
            assert fence.deadline_exceeded == (idle > 600)
        finally:
            cc.gate.set()
        return wait(5)

    monkeypatch.setattr(pending.done, "wait", suspend)
    with compression_deadline_scope(fence):
        cc.compress(msgs, current_tokens=cc.threshold_tokens + 1)
    running.join(5)
    assert [call["worker"] for call in cc.calls] == [True]
    assert fence.deadline_monotonic == pytest.approx(now + 600 - idle)

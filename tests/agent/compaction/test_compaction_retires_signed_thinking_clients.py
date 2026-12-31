"""Two live clients on one session share its retired and rejected thinking (#139791).

A compaction commits in place, so the session id never changes and a second live agent's cached fingerprint set
would never be refreshed: it replayed every retired signature, and the compacting agent's write-back could erase
rejections the other client had stored. Each agent now merges the session's stored set into its own before using or
writing it. Real agents on one per-example store; only the summary model call is replaced.
"""

from __future__ import annotations

from typing import Any

from hypothesis import given, strategies as st

from agent.anthropic_thinking_replay import drop_rejected_details, rejected_thinking_fingerprints
from tests.fixtures.signed_thinking import (
    SETTINGS, blocks, committed, compact, example, history, kept_opaques, real_agent, turns, wire_opaques)

OPENROUTER = "https://openrouter.ai/api/v1"


@SETTINGS
@given(data=st.data(), before=st.integers(8, 12), after=st.integers(0, 3))
def test_a_waiting_client_stops_replaying_what_another_client_retired(data: Any, before: int, after: int) -> None:
    """Client A has already built a request (its set is cached) when client B compacts the session; A's next
    request replays only the blocks produced after B's boundary."""
    old, new = data.draw(blocks("old", before)), data.draw(blocks("new", after))
    with example() as (b, store):
        a = real_agent(store, b.session_id)
        assert wire_opaques(a, history(old)) == [opaque for _, opaque in old]  # A's set is now cached
        compressed = compact(b, history(old))
        assert committed(b) and kept_opaques(compressed)

        assert wire_opaques(a, [*compressed, *turns(new, start=100)]) == [opaque for _, opaque in new]


@SETTINGS
@given(data=st.data(), before=st.integers(8, 12), refused=st.integers(1, 4))
def test_a_compaction_keeps_rejections_another_client_stored(data: Any, before: int, refused: int) -> None:
    """Client A caches its set, then client B (on a Chat Completions route) stores the sealed entries a provider
    refused, then A compacts: the stored set keeps B's entries next to A's retired ones."""
    old = data.draw(blocks("old", before))
    with example() as (a, store):
        assert wire_opaques(a, history(old)) == [opaque for _, opaque in old]  # A's set is now cached
        b = real_agent(store, a.session_id, base_url=OPENROUTER, api_mode="chat_completions", provider="openrouter")
        sealed = [{"role": "assistant", "content": f"r{i}", "reasoning_details": [
            {"type": "reasoning.encrypted", "data": f"sealed-{i}"}]} for i in range(refused)]
        assert drop_rejected_details(b, sealed) == refused
        stored_by_b = rejected_thinking_fingerprints(store, a.session_id, persistence=store)
        assert len(stored_by_b) == refused

        compressed = compact(a, history(old))
        assert committed(a) and kept_opaques(compressed)
        stored = rejected_thinking_fingerprints(store, a.session_id, persistence=store)
        assert stored_by_b <= stored and len(stored) == refused + len(kept_opaques(compressed))

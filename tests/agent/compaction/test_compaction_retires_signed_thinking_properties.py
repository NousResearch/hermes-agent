"""A committed compaction retires the signed thinking its kept rows carry, before the next request (#139791).

A signed thinking block is bound to the prefix it was produced under: the system prompt, the tools and every
earlier message. Compaction summarizes the head and rebuilds the system prompt, so each signed block in the rows
it keeps was signed against a prefix the API never sees again; on accounts under preserved-thinking enforcement
the first request after every compaction failed with ``Invalid signature in thinking block`` and only the
signature-recovery retry (a second full-prompt cache write) went through.

Every test drives a real ``AIAgent`` on a native route through its real ``_compress_context`` commit, then builds
the next request with production request assembly and the native converter. Only the summary model call is
replaced (the external LLM boundary); nothing is sent. The expected replay is derived from the generated
transcript: exactly the blocks produced after the boundary, in order. Every generated example runs in its own
temporary profile, store and agents, closed before the next draw (``tests/fixtures/signed_thinking.py``). The
boundary cases (plugin engines, ``/compress here N``, unsigned routes) live in
``test_compaction_retires_signed_thinking_boundaries.py``.
"""

from __future__ import annotations

from typing import Any

from hypothesis import given, strategies as st

from tests.fixtures.signed_thinking import (
    SETTINGS, blocks, committed, compact, example, history, kept_opaques, real_agent, turns, wire_opaques)


@SETTINGS
@given(data=st.data(), before=st.integers(8, 14), after=st.integers(0, 3))
def test_next_request_replays_only_blocks_produced_after_the_boundary(data: Any, before: int, after: int) -> None:
    """Whatever carrier holds them (ordered blocks, ``reasoning_details``, redacted), no block signed before a
    committed compaction reaches the next request; every block produced after it still replays, in order."""
    old, new = data.draw(blocks("old", before)), data.draw(blocks("new", after))
    with example() as (agent, _store):
        compressed = compact(agent, history(old))
        assert committed(agent)
        assert kept_opaques(compressed), "the kept rows must carry pre-boundary thinking for this to mean anything"

        assert wire_opaques(agent, [*compressed, *turns(new, start=100)]) == [opaque for _, opaque in new]


@SETTINGS
@given(data=st.data(), before=st.integers(8, 12), after=st.integers(1, 3))
def test_retirement_survives_a_restart_on_the_same_session(data: Any, before: int, after: int) -> None:
    """The retirement is durable session state: another agent opening the same session (``--resume``, a gateway
    rebuild, a backend restart) never held the in-memory set, and still does not replay the pre-boundary blocks."""
    old, new = data.draw(blocks("old", before)), data.draw(blocks("new", after))
    with example() as (agent, store):
        compressed = compact(agent, history(old))
        assert committed(agent) and kept_opaques(compressed)

        resumed = real_agent(store, agent.session_id)
        assert wire_opaques(resumed, [*compressed, *turns(new, start=100)]) == [opaque for _, opaque in new]


@SETTINGS
@given(data=st.data(), count=st.integers(1, 2))
def test_a_compaction_that_commits_nothing_retires_nothing(data: Any, count: int) -> None:
    """Too little history to compact: the transcript and its prefix stand, so every block keeps replaying."""
    old = data.draw(blocks("old", count))
    with example() as (agent, _store):
        returned = compact(agent, history(old))
        assert not committed(agent)

        assert wire_opaques(agent, returned) == [opaque for _, opaque in old]

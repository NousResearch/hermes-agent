"""#139791 boundaries: which compactions retire signed thinking and which routes store none.

See ``test_compaction_retires_signed_thinking_properties.py`` for the core property and its setup.
"""

from __future__ import annotations

from typing import Any

from hypothesis import example as hypothesis_example, given, strategies as st

from agent.anthropic_thinking_replay import rejected_thinking_fingerprints
from agent.compaction.modes.manual import CompressRequest, compress_now
from tests.fixtures.signed_thinking import (
    KIMI, SETTINGS, TailEngine, blocks, committed, compact, example, history, kept_opaques, turns, wire_opaques)


@SETTINGS
@given(data=st.data(), before=st.integers(6, 12), keep=st.integers(2, 6))
def test_a_plugin_engine_compaction_retires_the_rows_it_kept(data: Any, before: int, keep: int) -> None:
    """A plugin engine reports no built-in progress verdict, yet its rewrite replaces the prefix just the same."""
    old = data.draw(blocks("old", before))
    with example(engine=TailEngine(keep)) as (agent, _store):
        compressed = compact(agent, history(old))
        assert committed(agent) and kept_opaques(compressed)

        assert wire_opaques(agent, compressed) == []


@SETTINGS
@given(data=st.data(), head_turns=st.integers(12, 15), tail=st.integers(1, 3), persisted=st.booleans())
@hypothesis_example(data=None, head_turns=12, tail=2, persisted=False).via("persistence off: the caller rejoins the tail")
@hypothesis_example(data=None, head_turns=12, tail=2, persisted=True).via("stored: the commit returns head + tail")
def test_manual_compress_here_retires_its_verbatim_tail(data: Any, head_turns: int, tail: int, persisted: bool) -> None:
    """``/compress here N`` (``compress_now``) summarizes the head and keeps the last N exchanges verbatim after the
    summary; those exchanges were signed under the replaced prefix too. With a store the commit returns head + tail;
    with persistence off ``compress_now`` rejoins the tail itself. Either way none of it replays."""
    # The head must hold more than its protected first turns and token-budget tail, or nothing is removable.
    drawn = data.draw(blocks("old", head_turns + tail)) if data is not None else [
        ("details", f"old-{i}") for i in range(head_turns + tail)]
    rows = turns(drawn)
    with example(persisted=persisted) as (agent, _store):
        result = compress_now(agent, rows, CompressRequest(partial=True, keep_last=tail))
        assert result.committed and kept_opaques(rows[-2 * tail:])

        assert wire_opaques(agent, result.after_messages) == []


@SETTINGS
@given(data=st.data(), before=st.integers(8, 12))
def test_routes_without_signed_replay_store_nothing(data: Any, before: int) -> None:
    """A route whose upstream does not sign replayed thinking keeps its own replay contract: compaction stores no
    fingerprint for the session, so nothing is suppressed there or after a later switch to a signed route."""
    old = data.draw(blocks("old", before))
    with example(base_url=KIMI) as (agent, store):
        compressed = compact(agent, history(old))
        assert committed(agent) and kept_opaques(compressed)

        assert rejected_thinking_fingerprints(store, agent.session_id, persistence=store) == set()

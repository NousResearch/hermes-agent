"""#139791 boundaries: plugin engines, ``/compress here N``, and a compaction on a route that does not sign.

See ``test_compaction_retires_signed_thinking_properties.py`` for the core property and its setup.
"""

from __future__ import annotations

from typing import Any

from hypothesis import example as hypothesis_example, given, strategies as st

from agent.compaction.modes.manual import CompressRequest, compress_now
from tests.fixtures.signed_thinking import (
    ANTHROPIC, KIMI, MODEL, SETTINGS, TailEngine, blocks, committed, compact, example, history, kept_opaques, real_agent,
    turns, wire_opaques)
from tests.fixtures.storage_seed import seed_session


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
@given(data=st.data(), before=st.integers(8, 12), after=st.integers(0, 3))
def test_compacting_on_an_unsigned_route_still_retires_for_a_later_signed_route(data: Any, before: int, after: int) -> None:
    """Compacting while on a route that does not sign replayed thinking (Kimi) leaves that route's replay exactly as
    an agent that never compacted builds it; once the session continues on a signed route (a model switch, or a
    resume there), none of the kept blocks replay and every block produced after the boundary still does."""
    old, new = data.draw(blocks("old", before)), data.draw(blocks("new", after))
    with example(base_url=KIMI) as (agent, store):
        compressed = compact(agent, history(old))
        assert committed(agent) and kept_opaques(compressed)
        later = [*compressed, *turns(new, start=100)]

        seed_session(store, "never-compacted", "cli", model=MODEL)
        assert wire_opaques(agent, later) == wire_opaques(real_agent(store, "never-compacted", base_url=KIMI), later)
        signed = real_agent(store, agent.session_id, base_url=ANTHROPIC)
        assert wire_opaques(signed, later) == [opaque for _, opaque in new]

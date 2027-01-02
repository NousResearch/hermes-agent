"""A context engine's re-injected summary is a handoff, not user content.

The ``hermes-lcm``-family engines keep their own store and inject the condensed result as one synthetic
user-role row whose text starts with bracketed headers::

    [Recent Summary (d0, node 1492)]
    [Session Arc Summary (d1, node 1373)]
    [Durable Summary (d2, node 1410)]
    [Depth-3 Summary (d3, node 1464)]

joined by ``\\n\\n---\\n\\n``. The host cannot read that store, so the bracketed header is the whole contract.
Before this fix the compactor read the blob as ordinary user content, spent a summary call re-summarising a
summary, and committed a rewrite that reclaimed nothing (live: 33 messages / 104,071 tokens in, the same out,
four times in a row, each one re-arming the gate). Recognising the header folds the row into the handoff scan,
which drops it and compacts the real content behind it instead.

The tests are offline: no model call, no network.
"""

from unittest.mock import patch

# Imported at module scope: the compressor lazy-imports `agent.conversation_loop` the first time it sees a
# real user turn, and that import climbs into `pm.environments` and reads the native install manifest. Under
# the test harness's sandboxed HERMES_HOME the home-IO guard refuses that read, so pay the import at
# collection time (before any test runs) instead.
import agent.conversation_loop

from agent.compaction.context_compressor import ContextCompressor

ENGINE_HEADERS = [
    "[Recent Summary (d0, node 1492)]\nbody of the recent memory",
    "[Session Arc Summary (d1, node 1373)]\nbody of the arc",
    "[Durable Summary (d2, node 1410)]\nbody of the durable memory",
    "[Depth-3 Summary (d3, node 1464)]\nbody of the depth-3 memory",
]


def _engine_row(body: str = "condensed memory") -> dict:
    """One injected row carrying every depth label, the way the engine stacks them."""
    parts = [f"{header.splitlines()[0]}\n{body}" for header in ENGINE_HEADERS]
    return {"role": "user", "content": "\n\n---\n\n".join(parts)}


def _compressor(context_length: int = 64_000) -> ContextCompressor:
    with patch("agent.compaction.context_compressor.get_model_context_length", return_value=context_length):
        return ContextCompressor(
            model="test-model", quiet_mode=True, config_context_length=context_length,
            protect_first_n=0, protect_last_n=4, summary_target_ratio=0.20,
            threshold_percent=0.50, tail_mode="lean",
        )


def _turns(n: int, words: int = 330) -> list[dict]:
    rows = []
    for i in range(n):
        rows.append({"role": "user", "content": f"question {i} " + " ".join(["ask"] * 40)})
        rows.append({"role": "assistant", "content": f"answer {i} " + " ".join(["reply"] * words)})
    return rows


# --- the header contract -------------------------------------------------------------------------------


def test_every_engine_depth_label_is_a_context_summary():
    for header in ENGINE_HEADERS:
        assert ContextCompressor._is_context_summary_content(header), header


def test_stacked_engine_row_is_a_context_summary():
    row = _engine_row()
    assert ContextCompressor._is_context_summary_content(row["content"])


def test_engine_header_only_counts_at_the_start_of_the_row():
    """A prompt that quotes a header mid-sentence is still a prompt: the engine always leads with it."""
    quoted = "why does my transcript keep starting with [Recent Summary (d0, node 1492)]?"
    assert not ContextCompressor._is_context_summary_content(quoted)


def test_engine_summary_row_enters_the_handoff_scan():
    """The row is priced as a handoff, so the window keeps compacting the real content behind it."""
    cc = _compressor()
    messages = [_engine_row(), *_turns(6)]
    plan = [dict(m) for m in messages]
    scan = cc._scan_window_handoffs(plan, 0, len(plan), plan[0:])
    assert scan.tail_start >= 1, "engine row must be folded into the window, not left in the tail"
    assert all(
        not ContextCompressor._is_context_summary_content(str(m.get("content") or ""))
        for m in scan.turns_to_summarize
    ), "the summarizer window must not contain the engine's own summary"

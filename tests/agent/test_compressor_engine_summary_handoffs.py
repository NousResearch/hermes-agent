"""A context engine's re-injected summary is a handoff, and a rewrite that reclaims nothing is not progress.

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

Both tests are offline: no model call, no network.
"""

from unittest.mock import patch

# Imported at module scope: the compressor lazy-imports `agent.conversation_loop` the first time it sees a
# real user turn, and that import climbs into `pm.environments` and reads the native install manifest. Under
# the test harness's sandboxed HERMES_HOME the home-IO guard refuses that read, so pay the import at
# collection time (before any test runs) instead.
import agent.conversation_loop

from agent.context_compressor import (
    ContextCompressor,
    _estimate_msg_budget_tokens,
)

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
    with patch("agent.context_compressor.get_model_context_length", return_value=context_length):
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


# --- the no-gain guard ---------------------------------------------------------------------------------


def _straddling_fixture(cc: ContextCompressor) -> list[dict]:
    """Rows that exceed the trigger only once there is something to compact."""
    for n in range(20, 900):
        messages = _turns(n, words=1_400)
        if sum(map(_estimate_msg_budget_tokens, messages)) > cc.threshold_tokens:
            return messages
    raise AssertionError("fixture never crossed the trigger")


def test_summary_that_reclaims_nothing_is_refused():
    cc = _compressor()
    messages = _straddling_fixture(cc)
    oversized = "SUMMARY THAT REPLACES THE WINDOW WITH ITSELF\n" + ("x" * 800_000)
    with patch.object(cc, "_generate_summary", return_value=oversized):
        result = cc.compress([dict(m) for m in messages], current_tokens=60_000)

    assert result == messages, "a rewrite that reclaims nothing must not be committed"
    assert cc._last_compression_made_progress is False
    assert cc._last_compression_savings_pct == 0.0
    assert cc._last_compress_refused_would_grow is False


def test_pruning_commit_is_progress_even_when_the_summary_is_the_window():
    """A stubbed tool result is real reclamation, so a commit that carries pruning is not a no-gain rewrite."""
    cc = _compressor()
    messages = _straddling_fixture(cc)
    oversized = "SUMMARY THE SIZE OF THE WINDOW\n" + ("x" * 800_000)
    with patch.object(cc, "_generate_summary", return_value=oversized), \
            patch.object(cc, "_plan_compaction_window",
                         return_value=(list(messages), 1, 0, len(messages))):
        result = cc.compress([dict(m) for m in messages], current_tokens=60_000)

    assert len(result) < len(messages)
    assert cc._last_compression_made_progress is True


def test_summary_that_reclaims_tokens_is_committed():
    cc = _compressor()
    messages = _straddling_fixture(cc)
    with patch.object(cc, "_generate_summary", return_value="SHORT SUMMARY BODY"):
        result = cc.compress([dict(m) for m in messages], current_tokens=60_000)

    assert len(result) < len(messages)
    assert cc._last_compression_made_progress is True
    assert cc._last_compression_savings_pct > 0

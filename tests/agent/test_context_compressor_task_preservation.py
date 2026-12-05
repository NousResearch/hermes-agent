"""Task-defining summary survives the iterative fold and a restart resume.

A resumed generation builds its working context from the transcript's newest compaction handoff.
Grounding retargets the Historical Task Snapshot section to the newest compacted ask, which replaces
the section's earlier task-defining context on every later compaction: after a restart (fresh
compressor, in-memory chain gone) the chain keeps only the newest summary, so a long-running task
session wakes up amnesiac — the agent continues from the tail's framing because nothing left carries
the original task. The grounding call now carries the previous summary's task section forward into
the section it rewrites, so the task-defining context survives folds and resumes.
"""

from unittest.mock import patch

from agent.context_compressor import (
    HISTORICAL_TASK_HEADING,
    _HISTORICAL_TASK_SECTION_RE,
    ContextCompressor,
)

TASK_MARKER = "ORIGINAL-TASK-8842"
TAIL_MARKER = "VERIFICATION-LOG-7719"


def _compressor() -> ContextCompressor:
    return ContextCompressor(
        model="test/model",
        threshold_percent=0.85,
        protect_first_n=0,
        protect_last_n=1,
        quiet_mode=True,
        config_context_length=100_000,
        # Pinned: the lean appendix is not what these tests assert on.
        tail_mode="legacy",
    )


def _compress_with(compressor: ContextCompressor, messages, summary_body: str):
    with patch.object(
        ContextCompressor, "_call_summary_llm", lambda self, messages, t0: summary_body
    ):
        return compressor.compress(messages, force=True)


def _task_section(summary: str) -> str:
    match = _HISTORICAL_TASK_SECTION_RE.search(summary)
    assert match, f"no task section in summary: {summary[:200]!r}"
    return match.group(0)


def test_grounding_carries_previous_task_section_forward():
    """The previous summary's task section survives grounding when the newest ask differs."""
    compressor = _compressor()
    grounded = compressor._ground_historical_task_snapshot(
        f"{HISTORICAL_TASK_HEADING}\nUser asked: something newer\n\n## Goal\nCheck latency",
        [{"role": "user", "content": f"{TAIL_MARKER} check latency"}],
        previous_task_section=(
            f"User asked (deterministic, from compacted turns): 'Continue {TASK_MARKER}: order tiles'\n"
            f"Task context: {TASK_MARKER} kitchen renovation, A demolish done, B rewire pending."
        ),
    )
    assert f"{TASK_MARKER} kitchen renovation" in grounded
    assert f"{TAIL_MARKER} check latency" in grounded
    assert grounded.count(HISTORICAL_TASK_HEADING) == 1


def test_grounding_without_previous_section_is_unchanged():
    """First compaction (no iterative base): grounding behaves exactly as before."""
    compressor = _compressor()
    grounded = compressor._ground_historical_task_snapshot(
        f"{HISTORICAL_TASK_HEADING}\nUser asked: stale\n\n## Goal\ngo",
        [{"role": "user", "content": "fresh ask"}],
    )
    assert "fresh ask" in grounded
    assert "stale" not in grounded
    assert "carried from the previous summary" not in grounded


def test_grounding_skips_carrier_when_anchor_dups_the_line():
    """No duplicated anchor line when grounding re-runs on an already-carried section.

    A fold that grounds the same ask twice (idempotent re-grounding) must not stack a second
    copy of the identical snapshot line."""
    anchor = f"User asked (deterministic, from compacted turns): 'Continue {TASK_MARKER}: order tiles'"
    compressor = _compressor()
    grounded = compressor._ground_historical_task_snapshot(
        f"{HISTORICAL_TASK_HEADING}\nUser asked: newer\n\n## Goal\ngo",
        [{"role": "user", "content": f"Continue {TASK_MARKER}: order tiles"}],
        previous_task_section=anchor,
    )
    assert grounded.count(anchor) == 1
    assert "carried from the previous summary" not in grounded


def test_iterative_fold_keeps_task_through_restarted_tail_compaction():
    """End-to-end: compaction #1 defines the task; restart; compaction #2 summarizes an unrelated
    tail; the committed summary must still carry the task-defining context."""
    task_turns = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": (
            f"Please {TASK_MARKER}: plan the kitchen renovation, budget 40k, steps A demolish "
            "B rewire C tile. Keep reporting progress."
        )},
        {"role": "assistant", "content": f"{TASK_MARKER}: plan noted, A demolish done."},
        {"role": "user", "content": f"Continue {TASK_MARKER}: order tiles for step C"},
        {"role": "assistant", "content": f"{TASK_MARKER}: tiles ordered for C."},
        {"role": "user", "content": "bridge question"},
        {"role": "assistant", "content": "bridge answer"},
    ]
    first = _compressor()
    out1 = _compress_with(
        first, task_turns,
        f"{HISTORICAL_TASK_HEADING}\n"
        f"User asked (deterministic, from compacted turns): 'Continue {TASK_MARKER}: order tiles'\n"
        f"Task context: {TASK_MARKER} kitchen renovation 40k; A demolish done; B rewire pending.\n\n"
        "## Completed Actions\n1. A demolish\n2. tiles ordered\n\n## Active State\nB rewire pending",
    )
    assert TASK_MARKER in (first._previous_summary or "")

    # Restart: a fresh compressor rehydrates the handoff row, then folds the unrelated tail.
    tail = [{"role": "user" if i % 2 == 0 else "assistant",
             "content": f"{TAIL_MARKER} verification exchange {i}: latency and token counts."}
            for i in range(8)]
    second = _compressor()
    out2 = _compress_with(
        second, out1 + tail,
        f"{HISTORICAL_TASK_HEADING}\n"
        f"User asked (deterministic, from compacted turns): '{TAIL_MARKER} verification batch 7'\n\n"
        "## Completed Actions\n1. latency checked\n\n## Active State\nverification ongoing",
    )
    committed = second._previous_summary or ""
    assert TASK_MARKER in committed, (
        "the restart-tail fold dropped the task-defining context from the summary chain"
    )
    assert TAIL_MARKER in committed
    # The section stays single and parseable for the next fold.
    assert len(_HISTORICAL_TASK_SECTION_RE.findall(committed)) == 1
    # The handoff row the resumed generation reads keeps both.
    visible = "\n".join(str(m.get("content", "")) for m in out2 if isinstance(m, dict))
    assert TASK_MARKER in visible and TAIL_MARKER in visible
    # And the next fold carries it again (chain durability, not a one-off).
    more = [{"role": "user" if i % 2 == 0 else "assistant",
             "content": f"{TAIL_MARKER} more chatter {i}"} for i in range(8, 16)]
    third = _compressor()
    _compress_with(
        third, out2 + more,
        f"{HISTORICAL_TASK_HEADING}\n"
        f"User asked (deterministic, from compacted turns): '{TAIL_MARKER} more chatter 15'\n\n"
        "## Completed Actions\n1. folded\n\n## Active State\nongoing",
    )
    assert TASK_MARKER in (third._previous_summary or "")

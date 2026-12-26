"""Compaction mid-way through a machinery wake turn must restate THAT wake.

A kanban/background-process/delegation notification is delivered to the agent
as a user-role row typed ``display_kind="internal_notification"`` (or another
machinery kind). When the agent's work on that wake grows past the context
threshold, compaction re-appends "the active request" after the handoff
(#100818). ``_find_inflight_user_task`` skipped every ``display_kind`` row, so
it walked past the live wake and restated an OLDER user row instead -- an
earlier human ask, or a stale notification for a different, already-finished
task. The model then resumed the wrong task (often answering ``[SILENT]`` to a
stale "nothing to do" notification) and the work it was actually doing was
dropped.
"""

from typing import Any
from unittest.mock import MagicMock, patch

from agent.completion_notices.rendering import format_process_notification
from agent.context_compressor import _INFLIGHT_TASK_REPLAY_HEADER, _SUMMARY_END_MARKER, SUMMARY_PREFIX, ContextCompressor
from session_rules.turns import stamp_message_uid

HUMAN_ASK = "HUMAN_ASK_sentinel_please_study_all_lessons"
OLD_WAKE = "[kanban] Task t_old completed. OLD_WAKE_sentinel"
LIVE_WAKE = "[kanban] Task t_live completed. LIVE_WAKE_sentinel"
# Opens with "[IMPORTANT: Background process ", a prefix the compressor otherwise reads as scaffolding.
LIVE_PROCESS_WAKE = str(format_process_notification(
    {"type": "completion", "session_id": "proc_live", "command": "make", "exit_code": 0, "output": "LIVE_WAKE_sentinel"}))


def _tool_pairs(count: int, start: int = 0) -> list[dict[str, Any]]:
    turns: list[dict[str, Any]] = []
    for i in range(start, start + count):
        turns.append({"role": "assistant", "content": "",
                      "tool_calls": [{"id": f"c{i}", "function": {"name": "read_file", "arguments": "{}"}}]})
        turns.append({"role": "tool", "tool_call_id": f"c{i}", "content": ("file text " * 200) + f" {i}"})
    return turns


def _wake(text: str, kind: str = "internal_notification") -> dict[str, Any]:
    return {"role": "user", "content": text, "display_kind": kind}


def _transcript(live_kind: str = "internal_notification", live_text: str = LIVE_WAKE) -> list[dict[str, Any]]:
    """Human ask -> answered; stale wake -> [SILENT]; live wake -> still working (tool turns, no reply)."""
    return [
        {"role": "system", "content": "You are Hermes."},
        {"role": "user", "content": HUMAN_ASK},
        {"role": "assistant", "content": "On it, I'll report back."},
        _wake(OLD_WAKE),
        {"role": "assistant", "content": "[SILENT]"},
        _wake(live_text, live_kind),
        *_tool_pairs(40),
    ]


def _text(message: dict[str, Any]) -> str:
    content = message.get("content")
    return content if isinstance(content, str) else str(content)


def _compress(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    with patch("agent.context_compressor.get_model_context_length", return_value=100_000):
        compressor = ContextCompressor(model="test", quiet_mode=True, protect_first_n=2, protect_last_n=2)
    compressor.tail_token_budget = 500
    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message.content = "## Summary\nRead many files for the live task."
    with patch("agent.context_compressor.call_llm", return_value=response):
        return compressor.compress(messages, current_tokens=200_000, force=True)


def test_live_wake_is_the_inflight_task():
    picked = ContextCompressor._find_inflight_user_task(_transcript())
    assert picked is not None and LIVE_WAKE in _text(picked)


def test_every_machinery_kind_counts_as_the_live_task():
    for kind, text in (
        ("internal_notification", LIVE_WAKE), ("async_delegation_complete", LIVE_WAKE),
        ("internal_notification", LIVE_PROCESS_WAKE), ("process_complete", LIVE_PROCESS_WAKE),
    ):
        picked = ContextCompressor._find_inflight_user_task(_transcript(kind, text))
        assert picked is not None and _text(picked) == text, kind


def test_answered_wake_is_not_replayed():
    messages = [*_transcript(), {"role": "assistant", "content": "Done -- summary sent to the user."}]
    assert ContextCompressor._find_inflight_user_task(messages) is None


def test_stale_wake_never_beats_a_newer_human_ask():
    """Only the NEWEST user row may be a machinery wake; an older notification stays excluded."""
    messages = [
        {"role": "system", "content": "You are Hermes."},
        _wake(OLD_WAKE),
        {"role": "assistant", "content": "[SILENT]"},
        {"role": "user", "content": HUMAN_ASK},
        *_tool_pairs(5),
    ]
    picked = ContextCompressor._find_inflight_user_task(messages)
    assert picked is not None and HUMAN_ASK in _text(picked)


def test_compress_restates_the_live_wake_not_an_older_row():
    compressed = _compress(_transcript())

    idx = max(i for i, m in enumerate(compressed)
              if SUMMARY_PREFIX[:60] in _text(m) or _SUMMARY_END_MARKER in _text(m))
    restated = _text(compressed[idx]).split(_SUMMARY_END_MARKER)[-1] + "".join(
        _text(m) for m in compressed[idx + 1:] if m.get("role") == "user")
    assert LIVE_WAKE in restated
    assert OLD_WAKE not in restated and HUMAN_ASK not in restated

def test_live_wake_survives_later_synthetic_todo_snapshot():
    """A post-compaction TODO snapshot is not a newer real user task."""
    messages = _transcript()
    messages.append({
        "role": "user",
        "content": "[ACTIVE TODOS] Continue the wake task.",
        "_todo_snapshot_synthetic": True,
    })
    messages.extend(_tool_pairs(1, start=40))
    picked = ContextCompressor._find_inflight_user_task(messages)
    assert picked is not None and LIVE_WAKE in _text(picked)


def test_wake_kept_by_a_turn_start_compaction_stays_the_last_request():
    """The wake keeps its place and no older request is restated beside it."""
    messages = [
        *_transcript()[:3], *_tool_pairs(40), {"role": "assistant", "content": "All studied.", "finish_reason": "stop"},
        _wake(LIVE_PROCESS_WAKE),
    ]
    for row in messages:
        stamp_message_uid(row)
    compressed = _compress(messages)

    assert compressed[-1]["content"] == LIVE_PROCESS_WAKE
    assert not any(_INFLIGHT_TASK_REPLAY_HEADER in _text(m) for m in compressed)

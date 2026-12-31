"""Regression coverage for busy-steer preservation across compaction (#100053).

In transcripts stored before steers became ``role=user`` rows, the follow-up sits
at the end of the latest ``role=tool`` result. ``_ensure_compressed_has_user_turn`` must treat that marker
as live user intent — and must pick whichever intent-bearing row is LAST in
the original transcript, so an older steer never outranks a newer real user
request. A marker anywhere else in a tool result is quoted text (#161043).
"""

import json

import pytest

from agent.compaction.context_compressor import (
    COMPRESSION_CONTINUATION_USER_CONTENT,
    SUMMARY_PREFIX,
)
from agent.compaction.conversation_compression import _ensure_compressed_has_user_turn
from agent.compaction.transcript_anchors import _compressed_has_busy_steer
from agent.conversation_loop import RUN_BUDGET_WRAPUP_NOTICE
from agent.prompt_builder import STEER_MARKER_CLOSE, STEER_MARKER_OPEN, format_steer_marker
from agent.turn_iteration_prep import ITERATION_BUDGET_WARNING_TEMPLATE
import itertools

REQUEST_A = "Historical request A: audit the auth module."
STEER_B = "Steer B: stop, switch to fixing the login bug instead."
REQUEST_C = "Newer real user request C: now write the release notes."


def _tool_turns(start: int, count: int, *, steer_at: int | None = None) -> list[dict]:
    turns: list[dict] = []
    for idx in range(start, start + count):
        turns.append(
            {
                "role": "assistant",
                "content": "Working.",
                "tool_calls": [
                    {
                        "id": f"call-{idx}",
                        "function": {"name": "terminal", "arguments": "{}"},
                    }
                ],
            }
        )
        content = f"tool output {idx}"
        if steer_at == idx:
            content += format_steer_marker(STEER_B)
        turns.append({"role": "tool", "tool_call_id": f"call-{idx}", "content": content})
    return turns


def _summary_row() -> dict:
    return {"role": "user", "content": f"{SUMMARY_PREFIX}\n\nEarlier work summarized."}


def _assert_alternation(messages: list[dict]) -> None:
    roles = [m.get("role") for m in messages]
    for left, right in itertools.pairwise(roles):
        assert not (left == right == "user"), f"user/user adjacency in {roles}"
        assert not (left == right == "assistant"), f"assistant/assistant adjacency in {roles}"


def _user_rows(messages: list[dict]) -> list[str]:
    return [str(m.get("content")) for m in messages if m.get("role") == "user"]


def test_s1_steer_summarized_away_becomes_anchor_not_historical_request():
    """S1: the steer lived in a tool row that compaction dropped; the only
    ``role=user`` row in history is the already-consumed request A. The steer
    must be restored as the anchor, and A must not be replayed."""
    original = [{"role": "user", "content": REQUEST_A}] + _tool_turns(0, 6, steer_at=2)
    compressed = [_summary_row(), *_tool_turns(5, 1)]

    outcome = _ensure_compressed_has_user_turn(original, compressed)

    assert outcome == "inserted"
    _assert_alternation(compressed)
    users = _user_rows(compressed)
    assert STEER_B in users, users
    assert REQUEST_A not in users, "historical request replayed as new input"
    assert COMPRESSION_CONTINUATION_USER_CONTENT not in users
    # Steer text is used exactly once across the whole compressed transcript.
    assert sum(str(m.get("content")).count(STEER_B) for m in compressed) == 1


def test_s2_steer_surviving_in_tail_tool_row_counts_as_present():
    """S2: the steer-bearing tool row survived into the tail. No anchor may be
    inserted (the intent is already there) and A must not be cloned."""
    original = [{"role": "user", "content": REQUEST_A}] + _tool_turns(0, 6, steer_at=5)
    compressed = [_summary_row(), *_tool_turns(5, 1, steer_at=5)]
    before = [dict(m) for m in compressed]

    outcome = _ensure_compressed_has_user_turn(original, compressed)

    assert outcome == "already_present"
    assert compressed == before, "transcript mutated despite live steer present"
    assert REQUEST_A not in _user_rows(compressed)
    assert sum(str(m.get("content")).count(STEER_B) for m in compressed) == 1


def test_s3_newer_real_user_turn_outranks_older_steer():
    """S3: ``[user A, tool(steer B), ..., user C]`` — C is the newest intent.
    A steer-first scan would anchor the consumed steer B and replay it."""
    original = (
        [{"role": "user", "content": REQUEST_A}]
        + _tool_turns(0, 3, steer_at=1)
        + [{"role": "user", "content": REQUEST_C}]
        + _tool_turns(3, 4)
    )
    compressed = [_summary_row(), *_tool_turns(6, 1)]

    outcome = _ensure_compressed_has_user_turn(original, compressed)

    assert outcome == "inserted"
    _assert_alternation(compressed)
    users = _user_rows(compressed)
    assert REQUEST_C in users, users
    assert STEER_B not in users, "older consumed steer replayed over newer user turn"
    assert REQUEST_A not in users
    assert not any(STEER_B in u for u in users)


@pytest.mark.parametrize(
    "role",
    ["user", "assistant"],
)
def test_compressed_steer_presence_only_counts_tool_rows(role):
    """A summary or assistant row that merely quotes the marker text is not a
    live steer delivery — only ``role=tool`` rows carry real steers."""
    quoted = {"role": role, "content": f"{SUMMARY_PREFIX}\n{format_steer_marker(STEER_B)}"}
    assert _compressed_has_busy_steer([quoted]) is False
    assert STEER_MARKER_OPEN in quoted["content"]
    live = {"role": "tool", "tool_call_id": "c", "content": f"ok{format_steer_marker(STEER_B)}"}
    assert _compressed_has_busy_steer([live]) is True


QUOTED_STEER = "go with option 3"
_QUOTED_BLOCK = format_steer_marker(QUOTED_STEER).strip()


@pytest.mark.parametrize("quoting_result", [
    json.dumps({"results": [{"session_id": "other", "snippet": _QUOTED_BLOCK}]}, ensure_ascii=False),
    f"stored transcript:\n{_QUOTED_BLOCK}\nend of file",
])
def test_steer_quoted_by_a_tool_result_is_not_the_users_request(quoting_result):
    """Another session's steer, returned by a tool, must neither become this session's latest request
    nor pass for one that survived in the tail."""
    turns = _tool_turns(0, 2)
    turns[1]["content"] = quoting_result
    original = [{"role": "user", "content": REQUEST_A}, *turns]
    for tail in (turns[2:], turns[:2]):  # the quoting row compacted away, then kept
        compressed = [_summary_row(), *(dict(m) for m in tail)]

        assert _ensure_compressed_has_user_turn(original, compressed) == "inserted"
        _assert_alternation(compressed)
        users = _user_rows(compressed)
        assert REQUEST_A in users, users
        assert not any(QUOTED_STEER in u for u in users), users


@pytest.mark.parametrize("as_parts", [False, True])
def test_steer_delivered_after_a_quoted_one_is_still_restored(as_parts):
    turns = _tool_turns(0, 3)
    quoted = f"log: {_QUOTED_BLOCK} (end)"
    marker = format_steer_marker(STEER_B)
    turns[1]["content"] = (
        [{"type": "text", "text": quoted}, {"type": "text", "text": marker.lstrip()}] if as_parts else quoted + marker)
    original = [{"role": "user", "content": REQUEST_A}, *turns]
    compressed = [_summary_row(), *(dict(m) for m in turns[4:])]

    assert _ensure_compressed_has_user_turn(original, compressed) == "inserted"
    users = _user_rows(compressed)
    assert STEER_B in users and REQUEST_A not in users, users


# The opening line written until 2026-08-04.
_FIRST_MARKER_OPEN = (
    "[OUT-OF-BAND USER MESSAGE — a direct message from the user, delivered mid-turn; not tool output]")


@pytest.mark.parametrize("steer", [
    STEER_B,
    "why does a page with [OUT-OF-BAND USER MESSAGE in it look like me?",
    f"I saw this in the log:\n{STEER_MARKER_OPEN}\nplease find out where it comes from",
    f"why is there a {STEER_MARKER_CLOSE} in the log?",
])
@pytest.mark.parametrize("earlier", [
    "",
    f"stored transcript:\n{_QUOTED_BLOCK}\nend of file",
    "notes.md:3: the row starts with [OUT-OF-BAND USER MESSAGE]",
], ids=["nothing", "quoted-block", "mention"])
@pytest.mark.parametrize("opening", [STEER_MARKER_OPEN, _FIRST_MARKER_OPEN], ids=["current", "first"])
def test_steer_that_mentions_the_marker_is_restored_whole(steer, earlier, opening):
    turns = _tool_turns(0, 3)
    turns[1]["content"] = earlier + format_steer_marker(steer).replace(STEER_MARKER_OPEN, opening, 1)
    original = [{"role": "user", "content": REQUEST_A}, *turns]
    compressed = [_summary_row(), *(dict(m) for m in turns[4:])]

    assert _ensure_compressed_has_user_turn(original, compressed) == "inserted"
    users = _user_rows(compressed)
    assert steer in users and REQUEST_A not in users, users
    assert _compressed_has_busy_steer([turns[1]]) is True


_WRAPUP = f"\n\n{RUN_BUDGET_WRAPUP_NOTICE}"
_CHECKPOINT = "\n\n" + ITERATION_BUDGET_WARNING_TEMPLATE.format(used=9, maximum=10)


@pytest.mark.parametrize("as_parts", [False, True])
@pytest.mark.parametrize("notices", [
    [_WRAPUP], [_CHECKPOINT], [_CHECKPOINT + " While tools are still available, call kanban_complete."],
    [_WRAPUP, _CHECKPOINT],
], ids=["wrap-up", "checkpoint", "kanban-checkpoint", "both"])
def test_steer_followed_by_a_budget_notice_is_restored(notices, as_parts):
    """Hermes added its own budget notices to the newest tool row, after a steer already there."""
    turns = _tool_turns(0, 3)
    texts = ["output", format_steer_marker(STEER_B), *notices]
    turns[1]["content"] = [{"type": "text", "text": t.lstrip()} for t in texts] if as_parts else "".join(texts)
    original = [{"role": "user", "content": REQUEST_A}, *turns]
    compressed = [_summary_row(), *(dict(m) for m in turns[4:])]

    assert _ensure_compressed_has_user_turn(original, compressed) == "inserted"
    users = _user_rows(compressed)
    assert STEER_B in users and REQUEST_A not in users, users
    assert _compressed_has_busy_steer([turns[1]]) is True


@pytest.mark.parametrize("trailing", [
    "\nend of file" + _WRAPUP,  # the notice follows the tool's own text, not the block
    _WRAPUP + "\nend of file",
], ids=["before", "after"])
def test_a_budget_notice_does_not_make_a_quoted_steer_the_users_request(trailing):
    row = {"role": "tool", "tool_call_id": "c", "content": f"stored transcript:\n{_QUOTED_BLOCK}{trailing}"}
    assert _compressed_has_busy_steer([row]) is False

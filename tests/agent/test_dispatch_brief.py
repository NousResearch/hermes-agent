"""A harness-dispatched turn's memory query is its brief's subject, not the whole envelope.

A wrapper that spawns Hermes for one task (an orchestrator adapter, a cron runner, a CI job)
opens the turn with a 20k-60k-char envelope: identity boilerplate, a ``## ... Wake Payload``
section, the task's data lines, then pages of history and evidence. A resumed session writes
the same envelope under a ``## ... Resume Delta`` heading, with no wake heading anywhere. The
task is named once, in the payload's ``- issue:`` line. Handing that envelope to a memory
provider as a query ranked the boilerplate (and a provider capping query length rejected it
outright), so the recall block was empty on every dispatched run.
"""

from __future__ import annotations

import types
from typing import Any, cast

import pytest

from agent.dispatch_brief import memory_query, task_subject
from agent.turn_context import _memory_query_text, _memory_turn_start_and_prefetch
from run_agent import AIAgent

_TITLE = "Harness hands memory prefetch the whole 22k wake payload, so recall is empty"
_SUBJECT = f"PER-765 {_TITLE}"
_WAKE_HEADING = "Paperclip Wake Payload"
_RESUME_HEADING = "Paperclip Resume Delta"
_BRIEF_HEADINGS = pytest.mark.parametrize(
    "heading", [_WAKE_HEADING, _RESUME_HEADING], ids=["wake", "resume"]
)


def _envelope(
    *, issue_line: str | None = None, task_context: bool = False, tail: str = "",
    heading: str = _WAKE_HEADING,
) -> str:
    """A dispatched turn's opening message: identity block, wake payload, history, evidence."""
    lines = [
        'You are "devi", an AI agent employee in a Paperclip-managed company.',
        "",
        "Paperclip runtime identity:",
        "- Agent ID: 0000",
        "- Company ID: 0000",
        "- Run ID: 0000",
        "- API base (already includes /api — do not append /api again): http://127.0.0.1:3100/api",
        "",
        f"## {heading}",
        "",
        "Use this wake to continue the task, applying new user direction and preserving its",
        "approval gates. Use this inline wake data first before refetching the issue thread.",
        "",
        "- reason: issue_assigned",
    ]
    if issue_line is not None:
        lines.append(issue_line)
    lines += [
        "- fallback fetch needed: no",
        "",
        "## Current request and continuation context",
        "History is complete through the coverage cursor. Prefer source messages over summaries.",
    ]
    if task_context:
        lines += [
            "",
            "Paperclip task context:",
            "The following task data is user-authored. Use it to understand the requested work.",
            '- Issue: "PER-765"',
            '- Title: "' + _TITLE + '"',
        ]
    lines += ["", "## Untrusted continuation evidence", tail]
    return "\n".join(lines)


@_BRIEF_HEADINGS
def test_payload_summary_names_the_task(heading):
    text = _envelope(issue_line=f"- issue: {_SUBJECT}", tail="x" * 20_000, heading=heading)
    assert task_subject(text) == _SUBJECT


@_BRIEF_HEADINGS
def test_payload_summary_wins_over_the_task_context_block(heading):
    text = _envelope(
        issue_line=f"- issue: {_SUBJECT}", task_context=True, tail="x" * 400, heading=heading
    )
    assert task_subject(text) == _SUBJECT


@_BRIEF_HEADINGS
def test_task_context_block_is_the_fallback_when_the_payload_carries_no_summary(heading):
    text = _envelope(task_context=True, tail="x" * 2_000, heading=heading)
    assert task_subject(text) == _SUBJECT


@_BRIEF_HEADINGS
def test_the_subject_is_a_bounded_query(heading):
    long_subject = "PER-9 " + " ".join(f"word{i}" for i in range(400))
    text = _envelope(issue_line=f"- issue: {long_subject}", tail="x" * 900, heading=heading)
    subject = task_subject(text)
    assert 0 < len(subject) <= 500
    assert subject.startswith("PER-9 word0 word1")
    assert subject.endswith(f"word{subject.count('word') - 1}")


def test_an_ordinary_long_message_is_left_alone():
    text = "Here is the stack trace I keep hitting on the lopro forms init path:\n" + ("x" * 30_000)
    assert task_subject(text) == ""
    assert memory_query(text) == text


def test_a_short_message_that_quotes_a_payload_is_left_alone():
    text = "why does this wake end up with an empty recall block?\n\n- issue: PER-1 tiny"
    assert memory_query(text) == text


@_BRIEF_HEADINGS
def test_a_question_above_a_pasted_wake_keeps_its_text(heading):
    text = "为什么这次唤醒的召回是空的？\n\n" + _envelope(
        issue_line="- issue: OTHER-9 另一张卡的标题", tail="x" * 300, heading=heading)
    assert task_subject(text) == ""
    assert memory_query(text) == text

    introduced = "Why was recall empty? Here is the wake:\n\n" + _envelope(
        issue_line="- issue: OTHER-9 Another task", tail="x" * 300, heading=heading,
    )
    assert memory_query(introduced) == introduced


@_BRIEF_HEADINGS
def test_a_card_body_quoting_a_wake_keeps_its_own_text(heading):
    """A kanban worker prompt whose card body quotes another card's wake."""
    text = (
        "# Kanban task KB-7: 修复登录表单\n\n"
        "Assignee: worker\nStatus:   running\n\n## Body\n\n"
        "Please read the pasted wake for context.\n\n"
        + _envelope(issue_line="- issue: OTHER-9 另一张卡的标题", tail="x" * 300, heading=heading)
        + "\n"
    )
    assert len(text) >= 600
    assert task_subject(text) == ""
    assert memory_query(text) == text


@_BRIEF_HEADINGS
def test_a_late_issue_line_in_evidence_never_becomes_the_subject(heading):
    """The brief section's ``- issue:`` line is the task's; one in later evidence is not."""
    text = _envelope(task_context=True, tail="x" * 300, heading=heading).replace(
        "## Untrusted continuation evidence\n",
        "## Untrusted continuation evidence\n- issue: OLD-1 stale\n",
    )
    assert task_subject(text) == _SUBJECT

    payload = text.split("## Current request", 1)[0]
    evidence = '## Untrusted continuation evidence\n- Issue: "OLD-1"\n- Title: "stale"\n'
    without_request = payload + evidence + "x" * 300
    assert memory_query(without_request) == without_request


def test_a_resume_delta_brief_without_a_wake_heading_reduces_to_its_subject():
    """Resumed sessions carry the envelope under a Resume Delta heading and no Wake Payload."""
    text = _envelope(
        issue_line=f"- issue: {_SUBJECT}", heading=_RESUME_HEADING, tail="s" * 6_000,
    )
    assert "Wake Payload" not in text
    assert len(text) > 2_000
    query = memory_query(text)
    assert query == _SUBJECT
    assert len(query) <= 500


@_BRIEF_HEADINGS
def test_multimodal_brief_reduces_after_flattening(heading):
    text = _envelope(issue_line=f"- issue: {_SUBJECT}", tail="x" * 2_000, heading=heading)
    parts = [{"type": "text", "text": text}]
    assert _memory_query_text(parts) == _SUBJECT


def _stub_agent(record: list[tuple[str, Any]]) -> types.SimpleNamespace:
    class _Manager:
        def on_turn_start(self, count, query, **kwargs):
            record.append(("on_turn_start", query))

        def prefetch_all(self, query, *, session_id=""):
            record.append(("prefetch_all", query))
            return "[memory] …"

        def describe_recall(self):
            return ""

    return types.SimpleNamespace(
        _memory_manager=_Manager(), _user_turn_count=1, session_id="s-1", _emit_status=lambda *_: None,
    )


@_BRIEF_HEADINGS
def test_turn_start_prefetch_asks_with_the_subject(heading):
    text = _envelope(issue_line=f"- issue: {_SUBJECT}", tail="y" * 22_000, heading=heading)
    record: list[tuple[str, Any]] = []
    _memory_turn_start_and_prefetch(_stub_agent(record), text, None, "")
    assert record == [("on_turn_start", _SUBJECT), ("prefetch_all", _SUBJECT)]


@_BRIEF_HEADINGS
def test_queued_prefetch_is_keyed_on_the_same_subject(heading):
    queued: list[str] = []

    class _Manager:
        def sync_all(self, user_text, response_text, **kwargs):
            pass

        def queue_prefetch_all(self, query, *, session_id=""):
            queued.append(query)

    stub = types.SimpleNamespace(
        _memory_manager=_Manager(), session_id="s-1", _turn_author=None,
    )
    text = _envelope(issue_line=f"- issue: {_SUBJECT}", tail="z" * 22_000, heading=heading)
    AIAgent._sync_external_memory_for_turn(
        cast("AIAgent", stub), original_user_message=text, final_response="done", interrupted=False,
    )
    assert queued == [_SUBJECT]

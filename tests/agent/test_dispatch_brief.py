"""A harness-dispatched turn's memory query is its brief's subject, not the whole envelope.

A wrapper that spawns Hermes for one task (an orchestrator adapter, a cron runner, a CI job)
opens the turn with a 20k-60k-char envelope: identity boilerplate, a ``## ... Wake Payload``
section, the task's data lines, then pages of history and evidence. The task is named once,
in the payload's ``- issue:`` line. Handing that envelope to a memory provider as a query
ranked the boilerplate (and a provider capping query length rejected it outright), so the
recall block was empty on every dispatched run.
"""

from __future__ import annotations

import types
from typing import Any, cast

from agent.dispatch_brief import memory_query, task_subject
from agent.turn_context import _memory_query_text, _memory_turn_start_and_prefetch
from run_agent import AIAgent

_TITLE = "Harness hands memory prefetch the whole 22k wake payload, so recall is empty"
_SUBJECT = f"PER-765 {_TITLE}"


def _envelope(*, issue_line: str | None = None, task_context: bool = False, tail: str = "") -> str:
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
        "## Paperclip Wake Payload",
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


def test_payload_summary_names_the_task():
    text = _envelope(issue_line=f"- issue: {_SUBJECT}", tail="x" * 20_000)
    assert task_subject(text) == _SUBJECT


def test_payload_summary_wins_over_the_task_context_block():
    text = _envelope(issue_line=f"- issue: {_SUBJECT}", task_context=True, tail="x" * 400)
    assert task_subject(text) == _SUBJECT


def test_task_context_block_is_the_fallback_when_the_payload_carries_no_summary():
    text = _envelope(task_context=True, tail="x" * 2_000)
    assert task_subject(text) == _SUBJECT


def test_the_subject_is_a_bounded_query():
    long_subject = "PER-9 " + " ".join(f"word{i}" for i in range(400))
    text = _envelope(issue_line=f"- issue: {long_subject}", tail="x" * 900)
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


def test_a_question_above_a_pasted_wake_keeps_its_text():
    text = "为什么这次唤醒的召回是空的？\n\n" + _envelope(
        issue_line="- issue: OTHER-9 另一张卡的标题", tail="x" * 300)
    assert task_subject(text) == ""
    assert memory_query(text) == text


def test_a_card_body_quoting_a_wake_keeps_its_own_text():
    """A kanban worker prompt whose card body quotes another card's wake."""
    text = (
        "# Kanban task KB-7: 修复登录表单\n\n"
        "Assignee: worker\nStatus:   running\n\n## Body\n\n"
        "Please read the pasted wake for context.\n\n"
        + _envelope(issue_line="- issue: OTHER-9 另一张卡的标题", tail="x" * 300) + "\n"
    )
    assert len(text) >= 600
    assert task_subject(text) == ""
    assert memory_query(text) == text


def test_a_late_issue_line_in_evidence_never_becomes_the_subject():
    """The wake section's ``- issue:`` line is the task's; one in later evidence is not."""
    text = _envelope(task_context=True, tail="x" * 300).replace(
        "## Untrusted continuation evidence\n",
        "## Untrusted continuation evidence\n- issue: OLD-1 stale\n",
    )
    assert task_subject(text) == _SUBJECT


def test_multimodal_brief_reduces_after_flattening():
    text = _envelope(issue_line=f"- issue: {_SUBJECT}", tail="x" * 2_000)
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


def test_turn_start_prefetch_asks_with_the_subject():
    text = _envelope(issue_line=f"- issue: {_SUBJECT}", tail="y" * 22_000)
    record: list[tuple[str, Any]] = []
    _memory_turn_start_and_prefetch(_stub_agent(record), text, None, "")
    assert record == [("on_turn_start", _SUBJECT), ("prefetch_all", _SUBJECT)]


def test_queued_prefetch_is_keyed_on_the_same_subject():
    queued: list[str] = []

    class _Manager:
        def sync_all(self, user_text, response_text, **kwargs):
            pass

        def queue_prefetch_all(self, query, *, session_id=""):
            queued.append(query)

    stub = types.SimpleNamespace(
        _memory_manager=_Manager(), session_id="s-1", _turn_author=None,
    )
    text = _envelope(issue_line=f"- issue: {_SUBJECT}", tail="z" * 22_000)
    AIAgent._sync_external_memory_for_turn(
        cast("AIAgent", stub), original_user_message=text, final_response="done", interrupted=False,
    )
    assert queued == [_SUBJECT]

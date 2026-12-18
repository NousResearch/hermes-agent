"""``/refine`` reports what it covered and how it ended.

A user-requested review of one conversation must end with exactly one report that names its scope
(this chat, how many messages, no other chat) and says which of the four outcomes happened: saved
changes, changes waiting for approval, nothing worth saving, or a failure. The automatic post-turn
review keeps its quiet behaviour (a summary only when something was written).

The fork is stubbed at ``_run_review_fork``: it leaves on the shared state exactly the messages a
real review agent leaves, and the report is built from them by the real summarizer.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import agent.background_review as bg

_SNAPSHOT = [
    {"role": "user", "content": "deploy with the blue/green script"},
    {"role": "assistant", "content": "done"},
    {"role": "user", "content": "remember that"},
]


def _tool(call_id: str, name: str, payload: dict) -> list[dict]:
    return [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": call_id, "content": json.dumps(payload)},
    ]


_SAVED = _tool("c1", "memory", {"success": True, "target": "memory", "message": "Entry added."})
_STAGED = _tool("c2", "memory", {"success": True, "staged": True, "pending_id": "p1",
                                 "message": "Staged for approval."})


def _fork(review_messages=None, error=None, cancel=False, failed_run=None):
    def run(_agent, snapshot, _prompt, _cfg, review_run, st, *_a, **_k):
        if cancel:
            review_run.cancel_requested.set()
        if error is not None:
            raise error
        st.review_messages = list(snapshot) + list(review_messages or [])
        st.error = failed_run  # what the fork's run_conversation() reported as ``error``
    return run


def _run(monkeypatch, fork, *, explicit=True, notifications="on"):
    monkeypatch.setattr(bg, "_run_review_fork", fork)
    delivered: list[str] = []
    failures: list[str] = []
    agent = SimpleNamespace(
        provider="openai", model="gpt-test", session_id="s1", platform="cli",
        _safe_print=lambda *_a, **_k: None, background_review_callback=delivered.append,
        _emit_auxiliary_failure=lambda label, exc: failures.append(f"{label}: {exc}"),
        memory_notifications=notifications, _background_review_run=None,
    )
    run = bg._BackgroundReviewRun()
    bg._run_review_in_thread(agent, list(_SNAPSHOT), "review", review_run=run, explicit=explicit)
    return delivered, failures


@pytest.mark.parametrize(("fork", "notifications", "says", "never"), [
    (_fork([]), "on", "no changes", ("saved", "approval", "failed")),
    (_fork(_STAGED), "on", "1 change waiting for your approval", ("no changes", "failed")),
    (_fork(_SAVED + _STAGED), "on", "1 change waiting for your approval", ("no changes", "failed")),
    (_fork(_SAVED), "off", "memory updated", ("no changes", "approval", "failed")),
    (_fork(error=RuntimeError("provider down")), "on", "failed: provider down", ("no changes", "saved")),
    (_fork([], failed_run="HTTP 400: bad request"), "on", "failed: http 400", ("no changes", "saved")),
    (_fork([], cancel=True), "on", "stopped", ("no changes", "failed")),
])
def test_refine_ends_with_one_scoped_outcome_report(monkeypatch, fork, notifications, says, never):
    delivered, _failures = _run(monkeypatch, fork, notifications=notifications)
    assert len(delivered) == 1, delivered
    report = delivered[0].lower()
    assert "this chat only" in report and "3 messages" in report
    assert "other chats were not read" in report
    assert says in report
    for word in never:
        assert word not in report.replace(says, ""), (word, report)


@pytest.mark.parametrize(("fork", "outcome", "saved", "staged"), [
    (_fork([]), "unchanged", 0, 0),
    (_fork(_STAGED), "staged", 0, 1),
    (_fork(_SAVED + _STAGED), "staged", 1, 1),
    (_fork(_SAVED), "saved", 1, 0),
    (_fork(error=RuntimeError("provider down")), "failed", 0, 0),
    (_fork([], failed_run="HTTP 400: bad request"), "failed", 0, 0),
    (_fork([], cancel=True), "stopped", 0, 0),
])
def test_refine_report_carries_its_outcome_on_the_wire(monkeypatch, fork, outcome, saved, staged):
    """A client tells "no changes" from "failed" or "waiting for approval" by a field, not by prose."""
    delivered, _ = _run(monkeypatch, fork)
    payload = bg.review_summary_payload(delivered[0])
    assert payload["text"] == str(delivered[0])
    assert payload["refine"] == {**payload["refine"], "outcome": outcome, "messages": 3,
                                 "saved": saved, "staged": staged}
    assert bool(payload["refine"].get("error")) is (outcome == "failed")


def test_automatic_review_keeps_its_quiet_contract(monkeypatch):
    """No report for an automatic review that wrote nothing; its summary when it did."""
    assert _run(monkeypatch, _fork([]), explicit=False)[0] == []
    delivered, _ = _run(monkeypatch, _fork(_SAVED), explicit=False)
    assert len(delivered) == 1 and "this chat only" not in delivered[0].lower()

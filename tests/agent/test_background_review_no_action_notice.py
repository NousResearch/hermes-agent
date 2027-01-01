"""A background review that changes nothing must still announce its completion.

The action summary only fires when the fork wrote something, so a review that
decided "Nothing to save." ended in silence right after its started line —
indistinguishable from a review still running or killed off. The no-action
completion line rides the same ``background_review_callback`` rail as the
summary.

Like every other review line, it is gated by ``display.memory_notifications``
(``off`` suppresses all of them). A review preempted by a new live turn is NOT
a completion and stays silent.

The fork itself is stubbed at ``_run_review_fork``: these tests assert on the
announcement, not on a live fork, and keep the real ``run_agent`` module out of
the import path (its bootstrap reads the live Hermes home, which the test
home-IO guard refuses).
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import agent.background_review as bg


def _fake_parent(**over) -> SimpleNamespace:
    """The minimal parent-agent surface _run_review_in_thread touches."""
    base = dict(
        provider="openai",
        model="gpt-test",
        session_id="s1",
        platform="cli",
        _emit_auxiliary_failure=lambda *_a, **_k: None,
        _safe_print=lambda *_a, **_k: None,
        background_review_callback=None,
        memory_notifications="on",
    )
    base.update(over)
    return SimpleNamespace(**base)


@pytest.fixture()
def fork_stub(monkeypatch):
    """Neutralize the fork: the review runs empty and summarizes to nothing."""
    monkeypatch.setattr(bg, "_run_review_fork", lambda *a, **k: None)


def _run(agent, review_run=None):
    bg._run_review_in_thread(
        agent, [{"role": "user", "content": "hi"}], "review please", review_run=review_run)


def _is_no_action_line(text: str) -> bool:
    lowered = text.lower()
    return ("complete" in lowered or "completed" in lowered) and (
        "no actions" in lowered or "no changes" in lowered or "nothing" in lowered)


def test_no_action_completion_reaches_the_background_review_callback(fork_stub):
    """An empty completed review publishes on the same rail the summary uses."""
    delivered: list[str] = []
    agent = _fake_parent(background_review_callback=delivered.append)
    _run(agent)
    assert any(_is_no_action_line(text) for text in delivered), (
        "a review that changed nothing must announce its completion"
    )
    text = next(t for t in delivered if _is_no_action_line(t))
    # i18n key resolved, not the bare key — guards the bundled locale catalogs.
    assert text != "display.review.no_actions_callback"


def test_no_action_completion_reaches_cli_print_even_without_a_callback(fork_stub):
    printed: list[str] = []
    agent = _fake_parent(_safe_print=printed.append)
    _run(agent)
    assert any(_is_no_action_line(line) for line in printed), (
        "idle CLI sessions (no client callback) still get the completion line"
    )


def test_memory_notifications_off_suppresses_the_no_action_line(fork_stub):
    delivered: list[str] = []
    printed: list[str] = []
    agent = _fake_parent(
        background_review_callback=delivered.append,
        _safe_print=printed.append,
        memory_notifications="off",
    )
    _run(agent)
    assert delivered == []
    assert not any(_is_no_action_line(line) for line in printed), (
        "display.memory_notifications: off gates the completion line like the summary"
    )


def test_action_summary_is_not_double_announced(monkeypatch):
    """When the fork DID write something, only the action summary is published."""
    monkeypatch.setattr(bg, "_run_review_fork", lambda *a, **k: None)
    monkeypatch.setattr(
        bg, "summarize_background_review_actions", lambda *a, **k: ["Memory updated"])
    delivered: list[str] = []
    agent = _fake_parent(background_review_callback=delivered.append)
    _run(agent)
    completions = [t for t in delivered if _is_no_action_line(t)]
    assert not completions, "a real action summary already closes the review"
    assert any("memory updated" in t.lower() for t in delivered)


def test_cancelled_review_stays_silent(monkeypatch):
    """A review preempted by a live turn did not complete — no completion line."""
    def _fork(_agent, _snapshot, _prompt, _cfg, review_run, _st, *_a, **_k):
        assert review_run is not None
        review_run.cancel_requested.set()  # superseded mid-fork, as a live turn would do

    monkeypatch.setattr(bg, "_run_review_fork", _fork)
    delivered: list[str] = []
    printed: list[str] = []
    agent = _fake_parent(
        background_review_callback=delivered.append, _safe_print=printed.append)
    run = bg._BackgroundReviewRun()
    _run(agent, review_run=run)
    # The started line still fired (the review really began)...
    assert any("started" in line.lower() for line in printed)
    # ...but a preempted review is not a completion.
    assert not any(_is_no_action_line(t) for t in delivered)
    assert not any(_is_no_action_line(line) for line in printed)


def test_callback_raising_does_not_abort_the_completion(fork_stub):
    """A broken client callback must not take the announcement down with it."""
    def _boom(_message):
        raise RuntimeError("client callback is broken")

    printed: list[str] = []
    agent = _fake_parent(background_review_callback=_boom, _safe_print=printed.append)
    _run(agent)  # must not raise
    assert any(_is_no_action_line(line) for line in printed)

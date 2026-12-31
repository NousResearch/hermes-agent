"""Tests for CLI goal-continuation interrupt handling.

Covers:
- Ctrl+C during a /goal turn auto-pauses the goal (no more continuations).
- Empty/whitespace-only responses skip the judge (no phantom continuations).
- Clean response without interrupt still drives the judge + enqueues.

These tests exercise ``_maybe_continue_goal_after_turn`` directly on a
minimal ``HermesCLI`` stub (pattern used elsewhere in tests/cli).
"""

from __future__ import annotations

import queue
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# ──────────────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────────────

@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME so SessionDB.state_meta writes stay hermetic."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))

    # Bust the goal module's DB cache so it re-resolves HERMES_HOME each test.
    from hermes_cli.goals import manager as goals
    goals._DB_CACHE.clear()
    yield home
    goals._DB_CACHE.clear()

def _make_cli_with_goal(session_id: str, goal_text: str = "build a thing"):
    """Build a minimal HermesCLI stub with an active goal wired in."""
    from cli import HermesCLI
    from hermes_cli.goals import GoalManager

    cli = HermesCLI.__new__(HermesCLI)
    # State the hook + helpers touch directly.
    cli._pending_input = queue.Queue()
    cli._last_turn_interrupted = False
    cli.conversation_history = []
    # `_get_goal_manager()` reads `self.session_id` directly, not
    # `self.agent.session_id`. Match the production lookup.
    cli.session_id = session_id
    cli.agent = MagicMock()
    cli.agent.session_id = session_id

    mgr = GoalManager(session_id=session_id, default_max_turns=5)
    mgr.set(goal_text)
    cli._goal_manager = mgr
    return cli, mgr

# ──────────────────────────────────────────────────────────────────────
# Tests
# ──────────────────────────────────────────────────────────────────────

class TestInterruptAutoPause:

    def test_interrupted_turn_is_resumable(self, hermes_home):
        """After auto-pause from Ctrl+C, /goal resume puts it back to active."""
        sid = f"sid-resume-{uuid.uuid4().hex}"
        cli, mgr = _make_cli_with_goal(sid)
        cli._last_turn_interrupted = True
        cli.conversation_history = [
            {"role": "assistant", "content": "partial"},
        ]
        with patch("hermes_cli.goals.manager.judge_goal"):
            cli._maybe_continue_goal_after_turn()
        assert mgr.state.status == "paused"

        mgr.resume()
        assert mgr.state.status == "active"

class TestHealthyTurnStillRuns:
    def test_clean_response_enqueues_continuation_when_judge_says_continue(
        self, hermes_home,
    ):
        """Sanity check: the hook still works in the happy path."""
        sid = f"sid-healthy-{uuid.uuid4().hex}"
        cli, mgr = _make_cli_with_goal(sid)
        cli._last_turn_interrupted = False
        cli.conversation_history = [
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": "did some work, more to do"},
        ]

        # Force the judge to say "continue" without touching the network.
        with patch(
            "hermes_cli.goals.manager.judge_goal",
            return_value=("continue", "needs more steps", False, None, False),
        ):
            cli._maybe_continue_goal_after_turn()

        # Continuation prompt must be queued.
        assert not cli._pending_input.empty()
        queued = cli._pending_input.get_nowait()
        assert "Continuing toward your standing goal" in queued
        assert mgr.state.status == "active"

    def test_clean_response_marks_done_when_judge_says_done(self, hermes_home):
        sid = f"sid-done-{uuid.uuid4().hex}"
        cli, mgr = _make_cli_with_goal(sid)
        cli._last_turn_interrupted = False
        cli.conversation_history = [
            {"role": "assistant", "content": "all finished, here's the result"},
        ]

        with patch(
            "hermes_cli.goals.manager.judge_goal",
            return_value=("done", "goal satisfied", False, None, False),
        ):
            cli._maybe_continue_goal_after_turn()

        assert cli._pending_input.empty()
        assert mgr.state.status == "done"


def _settle(cli, result):
    """The real end-of-turn step: ``chat()`` reads the agent's result into the flags the hooks use."""
    from types import SimpleNamespace
    cli._chat_resolve_interrupt(SimpleNamespace(result=result), MagicMock(), None, "")


_CUT = {"completed": False, "partial": True}
_SUMMARY = {"completed": False, "partial": False, "failed": False, "interrupted": False,
            "final_response": "did 3 of 5", "turn_exit_reason": "max_iterations_reached(3/3)"}


class TestTurnResultDecidesWhatIsJudged:

    @pytest.mark.parametrize("result,judged", [
        ({**_CUT, "final_response": "half a sen", "error": "Response remained truncated"}, False),
        ({**_CUT, "final_response": "half a sen", "error": None, "interrupted": False}, False),
        ({"completed": False, "failed": True, "final_response": "refused", "error": "refused"}, False),
        ({"completed": True, "turn_exit_reason": "blocked_by_plugin_pre_llm_call", "final_response": "Quota exceeded"}, False),
        (None, False),
        (_SUMMARY, True),
        ({"completed": True, "failed": False, "final_response": "did some work"}, True),
    ], ids=["cut-off", "server-ended", "failed", "plugin-veto", "no-result", "iteration-summary", "reply"])
    def test_goal_and_loop_judge_only_a_real_reply(self, hermes_home, result, judged):
        """A cut-off turn (no ``failed`` key) was judged as an answer and queued another paid turn."""
        cli, mgr = _make_cli_with_goal(f"sid-outcome-{uuid.uuid4().hex}")
        cli.conversation_history = [{"role": "assistant", "content": "text on screen"}]
        _settle(cli, result)
        with patch("hermes_cli.goals.manager.judge_goal", return_value=("continue", "more", False, None, False)) as judge:
            cli._maybe_continue_goal_after_turn()
        assert judge.called is judged
        assert cli._pending_input.empty() is not judged
        assert mgr.state.status == "active" and mgr.state.turns_used == int(judged)

        loop = MagicMock()
        loop.complete_tick.return_value = {"status": "active", "message": "shown"}
        cli._get_loop_manager = lambda: loop
        cli._maybe_complete_loop_tick_after_turn()
        loop.complete_tick.assert_called_once_with("text on screen" if judged else "")

    def test_user_interrupt_still_pauses(self, hermes_home):
        cli, mgr = _make_cli_with_goal(f"sid-stop-{uuid.uuid4().hex}")
        cli.conversation_history = [{"role": "assistant", "content": "half"}]
        _settle(cli, {**_CUT, "interrupted": True, "final_response": "half"})
        with patch("hermes_cli.goals.manager.judge_goal") as judge:
            cli._maybe_continue_goal_after_turn()
        judge.assert_not_called()
        assert mgr.state.status == "paused" and cli._pending_input.empty()


class TestBlockerVerifyTurnEnds:

    @pytest.mark.parametrize("ending", ["interrupted", "failed", "empty"])
    def test_a_verify_turn_that_does_not_report_is_a_failed_check_and_rearms(self, hermes_home, ending):
        """The CLI skips judging an interrupted, failed or empty turn; for a queued blocker verify turn
        that must still settle the check (one failed check, next one scheduled), not leave it pending."""
        sid = f"sid-verify-{uuid.uuid4().hex}"
        cli, mgr = _make_cli_with_goal(sid)
        with patch("hermes_cli.goals.manager.judge_goal", return_value=("needs_external", "sign in", False, None, False)):
            mgr.evaluate_after_turn("Please sign in.")
        mgr.state.next_blocker_check_at = 1.0
        assert mgr.start_blocker_verify()["should_continue"] is True
        # A pending process exit is not the next human reply. It must not preempt this probe.
        from agent.completion_notices.rendering import ProcessNotificationBatch
        cli._pending_input.put(ProcessNotificationBatch((({"type": "completion"}, "finished"),)))
        cli._last_turn_interrupted = ending == "interrupted"
        cli._last_turn_failed = ending == "failed"
        cli.conversation_history = [{"role": "assistant", "content": "" if ending == "empty" else "partial"}]
        with patch("hermes_cli.goals.manager.judge_goal") as judge:
            cli._maybe_continue_goal_after_turn(verify_at=mgr.state.next_blocker_check_at)
        judge.assert_not_called()
        from hermes_cli.goals import GoalManager
        state = GoalManager(session_id=sid).state
        assert not state.blocker_verify_pending and state.blocker_checks == 1
        assert state.next_blocker_check_at > 0 and state.paused_reason.startswith("waiting on you: ")

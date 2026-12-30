"""HGA-24: a native ``/goal resume`` continuation must carry the round it was authorized for.

The automatic continuation path stamps ``_goal_round`` on the wake it enqueues
(``gateway/run_goals.py``), so the execution gate can reject it once the goal moved. The native
messaging producer did not: it built a plain ``MessageEvent`` with no ``_goal_round`` and no
``internal``, and ``_goal_continuation_is_current`` admits any event with no round that is not
internal — so a resume queued before a pause, clear or replacement still executed.

The producer must therefore stamp the round of the resume that authorized it, captured at the
commit, never the round that happens to be current when the event is built.

These tests drive the REAL producer (``_enqueue_goal_turn``) and the REAL execution gate
(``_goal_continuation_is_current``); the event is never hand-constructed.
"""
from __future__ import annotations

import pytest

from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionSource
from gateway.platforms.base import Platform
from gateway.run_goals import GatewayGoalsMixin
from gateway.slash_commands_goals import GatewayGoalCommandsMixin
from hermes_cli.goal_command import dispatch_goal_command
from hermes_cli.goals import manager as goals
from hermes_cli.goals.manager import GoalManager
from session_rules.automation import goal_round_key


def _gate():
    return lambda: None


@pytest.fixture()
def hermes_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    goals._DB_CACHE.clear()
    yield tmp_path
    goals._DB_CACHE.clear()


class _Runner(GatewayGoalsMixin, GatewayGoalCommandsMixin):
    """The two mixins that own the producer and the gate, with only I/O stubbed."""

    def __init__(self):
        self.queued: list[MessageEvent] = []

    def _adapter_and_key_for(self, event):
        return object(), "key"

    def _enqueue_fifo(self, quick_key, turn, adapter):
        self.queued.append(turn)

    async def _run_in_executor_with_context(self, fn):
        return fn()


class _SessionEntry:
    session_key = "key"
    session_id = "sess"


def _source() -> SessionSource:
    return SessionSource(platform=Platform.TELEGRAM, chat_id="c1", user_id="u1")


def _command_event(text: str = "/goal resume") -> MessageEvent:
    return MessageEvent(text=text, message_type=MessageType.TEXT, source=_source(), message_id="m1")


def _enqueue_resume(runner: _Runner, result) -> MessageEvent:
    """Drive the real producer exactly as the slash command does."""
    runner._enqueue_goal_turn(
        _command_event(), result.prompt, label="command enqueue", kickoff=result.kickoff,
        state=None, round_key=result.target_round,
    )
    assert runner.queued, "the producer enqueued nothing"
    return runner.queued[-1]


async def _admitted(runner: _Runner, event: MessageEvent) -> bool:
    return await GatewayGoalsMixin._goal_continuation_is_current(
        runner, event, _SessionEntry())


def _is_admitted(runner: _Runner, event: MessageEvent) -> bool:
    import asyncio
    return asyncio.run(_admitted(runner, event))


class TestResumeContinuationAuthority:
    def test_res_01_successful_resume_executes_when_goal_unchanged(self, hermes_home):
        mgr = GoalManager("sess")
        mgr.set("A")
        mgr.pause(reason="user-paused")
        result = dispatch_goal_command(mgr, "resume", authorize_gate=_gate())
        assert result.error is False
        assert result.prompt

        runner = _Runner()
        event = _enqueue_resume(runner, result)
        assert _is_admitted(runner, event) is True

    def test_res_02_resume_then_replaced_is_rejected(self, hermes_home):
        mgr = GoalManager("sess")
        mgr.set("A")
        mgr.pause(reason="user-paused")
        result = dispatch_goal_command(mgr, "resume", authorize_gate=_gate())

        runner = _Runner()
        event = _enqueue_resume(runner, result)
        GoalManager("sess").set("B")  # an independent writer replaces the goal

        assert _is_admitted(runner, event) is False

    def test_res_03_resume_then_cleared_is_rejected(self, hermes_home):
        mgr = GoalManager("sess")
        mgr.set("A")
        mgr.pause(reason="user-paused")
        result = dispatch_goal_command(mgr, "resume", authorize_gate=_gate())

        runner = _Runner()
        event = _enqueue_resume(runner, result)
        GoalManager("sess").clear()

        assert _is_admitted(runner, event) is False

    def test_res_04_resume_then_paused_is_rejected(self, hermes_home):
        mgr = GoalManager("sess")
        mgr.set("A")
        mgr.pause(reason="user-paused")
        result = dispatch_goal_command(mgr, "resume", authorize_gate=_gate())

        runner = _Runner()
        event = _enqueue_resume(runner, result)
        GoalManager("sess").pause(reason="user-paused")

        assert _is_admitted(runner, event) is False

    def test_res_05_race_cannot_give_the_old_prompt_new_authority(self, hermes_home):
        """The replacement lands between authorization and enqueue."""
        mgr = GoalManager("sess")
        mgr.set("A")
        mgr.pause(reason="user-paused")
        result = dispatch_goal_command(mgr, "resume", authorize_gate=_gate())
        authorized = result.target_round
        assert authorized

        # Independent writer replaces A with B before the producer runs.
        GoalManager("sess").set("B")
        replacement_key = goal_round_key(GoalManager("sess").state)

        runner = _Runner()
        event = _enqueue_resume(runner, result)

        assert event._goal_round == authorized, "the old prompt acquired the new round"
        assert event._goal_round != replacement_key
        assert _is_admitted(runner, event) is False

    def test_res_06_earlier_continuation_stays_invalid_after_pause_resume(self, hermes_home):
        mgr = GoalManager("sess")
        mgr.set("A")
        mgr.pause(reason="user-paused")
        first = dispatch_goal_command(mgr, "resume", authorize_gate=_gate())
        runner = _Runner()
        first_event = _enqueue_resume(runner, first)

        # A pause/resume cycle: the round contract invalidates the earlier continuation.
        GoalManager("sess").pause(reason="user-paused")
        GoalManager("sess").resume()

        assert _is_admitted(runner, first_event) is False

    def test_res_07_refused_resume_authorizes_no_continuation(self, hermes_home, monkeypatch):
        mgr = GoalManager("sess")
        mgr.set("A")
        mgr.pause(reason="user-paused")
        monkeypatch.setattr(goals, "_get_session_db", lambda: None)

        result = dispatch_goal_command(mgr, "resume", authorize_gate=_gate())
        assert result.error is True
        assert result.prompt is None
        assert result.target_round is None


class TestOrdinaryUserInputUntouched:
    """The gate must still admit genuine user messages: nothing is inferred from text."""

    def test_ordinary_user_message_is_still_admitted(self, hermes_home):
        mgr = GoalManager("sess")
        mgr.set("A")
        runner = _Runner()
        user = MessageEvent(
            text="please continue with the next step", message_type=MessageType.TEXT,
            source=_source(), message_id="m2")
        assert _is_admitted(runner, user) is True

    def test_untagged_goal_looking_text_is_still_admitted(self, hermes_home):
        """A user quoting the continuation wording must not be treated as a continuation."""
        mgr = GoalManager("sess")
        mgr.set("A")
        runner = _Runner()
        user = MessageEvent(
            text="[Continuing toward your standing goal]\nGoal: A\n\nnext step",
            message_type=MessageType.TEXT, source=_source(), message_id="m3")
        assert _is_admitted(runner, user) is True

    def test_generated_event_is_not_internal(self, hermes_home):
        """Resume turns keep authorization and the emergency stop, as the pin wiring expects."""
        mgr = GoalManager("sess")
        mgr.set("A")
        mgr.pause(reason="user-paused")
        result = dispatch_goal_command(mgr, "resume", authorize_gate=_gate())
        runner = _Runner()
        event = _enqueue_resume(runner, result)
        assert getattr(event, "internal", False) is False
        assert event.message_id is None

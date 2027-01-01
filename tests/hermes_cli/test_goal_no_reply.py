"""A goal turn the model ends with no reply pauses the goal at once: no judge call, no further paid turn."""
import asyncio
import queue
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from hermes_cli.goals import GoalManager, manager as goals

NOTICE = "\u26a0\ufe0f The model didn't produce a final reply, even after retries."


@pytest.fixture
def judge(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    goals._DB_CACHE.clear()
    judge = MagicMock(return_value=("continue", "more to do", False, None, False))
    monkeypatch.setattr(goals, "judge_goal", judge)
    yield judge
    goals._DB_CACHE.clear()


@pytest.mark.parametrize("surface", ["gateway", "cli", "tui"])
def test_a_blank_goal_turn_pauses_and_a_failed_or_quiet_one_does_not(judge, monkeypatch, surface):
    sid = "blank-" + surface
    GoalManager(sid).set("write the file")
    notices = []

    def finish(reason, text, wake=None, **flags):
        """End one turn on the surface; how many continuations it queued."""
        result = {"final_response": text, "completed": True, "turn_exit_reason": reason, **flags}
        if surface == "gateway":
            from gateway.config import Platform
            from gateway.run import GatewayRunner
            from gateway.session_results import execution_result
            runner = GatewayRunner.__new__(GatewayRunner)
            runner.config = {}
            entry = SimpleNamespace(session_id=sid, session_key="k")
            monkeypatch.setattr(GatewayRunner, "async_session_store",
                                SimpleNamespace(get_or_create_session=AsyncMock(return_value=entry)))
            runner._defer_goal_status_notice_after_delivery = AsyncMock(
                side_effect=lambda _source, text, **_: notices.append(text))
            runner._queue_goal_continuation = AsyncMock()
            runner._goal_judge_runtime = MagicMock()

            async def inline(fn, *args):
                return fn(*args)
            runner._run_in_executor_with_context = inline
            token = execution_result.set({"result": result})
            try:
                asyncio.run(runner._run_post_turn_hooks(
                    agent_result=text, source=SimpleNamespace(platform=Platform.TELEGRAM, chat_id="c"), is_internal=False,
                    event=SimpleNamespace(message_id=wake)))
            finally:
                execution_result.reset(token)
            return runner._queue_goal_continuation.await_count
        if surface == "cli":
            from cli import HermesCLI
            cli = HermesCLI.__new__(HermesCLI)
            cli._pending_input, cli.session_id, cli.agent = queue.Queue(), sid, None
            cli._goal_manager = GoalManager(sid)
            cli.conversation_history = [{"role": "assistant", "content": text or "an earlier reply"}]
            cli._chat_resolve_interrupt(SimpleNamespace(result=result), None, None, text)
            monkeypatch.setattr("cli._cprint", notices.append)
            cli._maybe_continue_goal_after_turn()
            return cli._pending_input.qsize()
        from tui_gateway import server
        monkeypatch.setattr(server, "_emit", lambda *a, **k: notices.append(str(a)))
        status = "error" if flags.get("failed") else "complete"
        return int(bool(server._goal_followup_after_turn("tab", {"session_key": sid}, result, status, text)))

    assert finish("empty_response_exhausted", NOTICE, failed=True) == 0
    finish("notification_no_reply", "")  # nothing to add to a background notice
    state = GoalManager(sid).state
    assert state.status == "active" and not any("without a reply" in n for n in notices)

    judge.reset_mock()
    GoalManager(sid).wait_for_seconds(600)  # a goal on hold stays on hold
    assert finish("empty_response_exhausted", NOTICE) == 0 and GoalManager(sid).state.status == "active"
    GoalManager(sid).stop_waiting()
    # On the gateway the goal's own wake ends quietly, with no notice text at all.
    blank = ("notification_no_reply", "", '["goal-continuation", "k", "round:1"]') if surface == "gateway" \
        else ("empty_response_exhausted", NOTICE)
    for turn in (blank, ("empty_response_exhausted", NOTICE)):
        notices.clear()
        assert finish(*turn) == 0
        assert GoalManager(sid).state.status == "paused" and any("without a reply" in n for n in notices)
        GoalManager(sid).resume()
    # A turn that failed after its own retries pauses too, naming the cause. One you stopped does not get that notice.
    notices.clear()
    assert finish("", NOTICE, failed=True, completed=False, failure_reason="session_busy") == 0
    assert GoalManager(sid).state.status == "active" and notices == []  # the turn never ran
    assert finish("", NOTICE, failed=True, completed=False, failure_reason="overloaded") == 0
    assert GoalManager(sid).state.status == "paused" and any("overloaded right now" in n for n in notices)
    assert "overloaded right now" in GoalManager(sid).status_line()
    GoalManager(sid).resume()
    judge.assert_not_called()
    assert finish("text_response", "wrote half of it") == 1  # a real reply is judged and continues

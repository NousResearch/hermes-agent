"""Tests for agent/side_question.py — the /btw context-aware side question engine."""

from unittest.mock import patch

from agent.side_question import (
    SIDE_QUESTION_TASK,
    answer_side_question,
    render_history_for_side_question,
    render_tail_for_side_question,
    split_snapshot_for_fork,
    trim_snapshot_for_fork,
)


class TestRenderHistory:

    def test_basic_roles(self):
        history = [
            {"role": "system", "content": "SYSTEM PROMPT — must not appear"},
            {"role": "user", "content": "fix the bug in foo.py"},
            {
                "role": "assistant",
                "content": "Looking now.",
                "tool_calls": [
                    {"function": {"name": "read_file"}},
                    {"function": {"name": "patch"}},
                ],
            },
            {"role": "tool", "content": "Traceback: ValueError in foo.py line 3"},
            {"role": "assistant", "content": "Fixed it."},
        ]
        out = render_history_for_side_question(history)
        assert "SYSTEM PROMPT" not in out
        assert "USER: fix the bug in foo.py" in out
        assert "ASSISTANT [called tools: read_file, patch]" in out
        assert "TOOL RESULT: Traceback: ValueError in foo.py line 3" in out
        assert "ASSISTANT: Fixed it." in out

    def test_structured_content_blocks(self):
        history = [
            {"role": "user", "content": [{"type": "text", "text": "hello there"}]},
        ]
        out = render_history_for_side_question(history)
        assert "USER: hello there" in out

    def test_newest_biased_truncation(self):
        history = [
            {"role": "user", "content": f"message number {i} " + "x" * 400}
            for i in range(200)
        ]
        out = render_history_for_side_question(history, char_budget=3000)
        # Newest messages survive; oldest are dropped with a marker.
        assert "message number 199" in out
        assert "message number 0 " not in out
        assert out.startswith("[...older conversation omitted...]")
        assert len(out) < 4000

    def test_non_dict_entries_ignored(self):
        out = render_history_for_side_question(["garbage", None, 42, {"role": "user", "content": "hi"}])
        assert "USER: hi" in out


class TestAnswerSideQuestion:
    def test_empty_question_raises(self):
        try:
            answer_side_question("   ", [])
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError for empty question")

    def test_calls_oneshot_with_snapshot_and_task(self):
        captured = {}

        def fake_run_oneshot(**kwargs):
            captured.update(kwargs)
            return "the error was in foo.py"

        history = [{"role": "user", "content": "run the tests"}]
        runtime = {"model": "m", "provider": "p", "base_url": "u", "api_key": "k", "api_mode": "chat_completions"}
        with patch("agent.oneshot.run_oneshot", side_effect=fake_run_oneshot):
            answer = answer_side_question(
                "which file had the error?", history, main_runtime=runtime
            )

        assert answer == "the error was in foo.py"
        assert captured["task"] == SIDE_QUESTION_TASK
        assert captured["main_runtime"] is runtime
        assert "USER: run the tests" in captured["user_input"]
        assert "Side question: which file had the error?" in captured["user_input"]
        # The instructions steer the model to answer only the side question.
        assert "side" in captured["instructions"].lower()


class TestTrimSnapshotForFork:
    def test_trims_unresolved_tool_loop_tail(self):
        history = [
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "done first task"},
            {"role": "user", "content": "u2 (in-flight)"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]},
            {"role": "tool", "content": "result"},
        ]
        trimmed = trim_snapshot_for_fork(history)
        assert trimmed[-1] == {"role": "assistant", "content": "done first task"}
        assert len(trimmed) == 2

    def test_keeps_completed_history(self):
        history = [
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
        ]
        assert trim_snapshot_for_fork(history) == history

    def test_empty_when_no_completed_assistant(self):
        history = [{"role": "user", "content": "first message, turn running"}]
        assert trim_snapshot_for_fork(history) == []

    def test_split_keeps_the_midturn_tail_as_text(self):
        history = [
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "done first task"},
            {"role": "user", "content": "u2 (in-flight)"},
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "terminal"}}]},
            {"role": "tool", "content": "printed token abc123"},
        ]
        prefix, tail = split_snapshot_for_fork(history)
        assert prefix == history[:2]
        assert tail == history[2:]
        text = render_tail_for_side_question(tail)
        assert "Mid-turn tail" in text
        assert "ASSISTANT [called tools: terminal]" in text
        assert "TOOL RESULT: printed token abc123" in text
        assert render_tail_for_side_question([]) == ""

    def test_tail_keeps_the_opening_request_under_a_long_tail(self):
        """The turn-opening user request is the oldest line of the tail; a long turn full of
        tool results (newest-biased budget) must not push it out."""
        tail = [{"role": "user", "content": "the opening request"}]
        for _ in range(40):
            tail.append({"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "terminal"}}]})
            tail.append({"role": "tool", "content": "x" * 6000})
        text = render_tail_for_side_question(tail)
        assert "the opening request" in text
        assert "TOOL RESULT:" in text


class TestForkPath:
    def test_prefers_fork_when_parent_agent_given(self):
        seen = {}

        def fake_fork(parent, question, history):
            seen["parent"] = parent
            seen["question"] = question
            return "fork answer"

        parent = object()
        with patch("agent.side_question._answer_via_fork", side_effect=fake_fork), \
             patch("agent.side_question._answer_via_oneshot") as oneshot:
            out = answer_side_question("q?", [], parent_agent=parent)
        assert out == "fork answer"
        assert seen["parent"] is parent
        oneshot.assert_not_called()

    def test_falls_back_to_oneshot_when_fork_fails(self):
        with patch(
            "agent.side_question._answer_via_fork",
            side_effect=RuntimeError("boom"),
        ), patch(
            "agent.side_question._answer_via_oneshot", return_value="digest answer"
        ) as oneshot:
            out = answer_side_question("q?", [], parent_agent=object())
        assert out == "digest answer"
        oneshot.assert_called_once()

    def test_fork_denies_tools_and_replays_snapshot(self):
        """_answer_via_fork wires the empty whitelist, replays the trimmed
        snapshot, runs the fork, attributes usage, and tears down."""
        from agent.side_question import _answer_via_fork

        calls = {}

        class FakeFork:
            def run_conversation(self, user_message, conversation_history):
                calls["user_message"] = user_message
                calls["history"] = conversation_history
                return {"final_response": "it was foo.py"}

            def shutdown_memory_provider(self):
                calls["shutdown"] = True

            def close(self):
                calls["closed"] = True

        def fake_build(parent, task_cfg, *, max_iterations, write_origin):
            calls["write_origin"] = write_origin
            return FakeFork(), {"model": "m"}, False

        whitelists = []

        history = [
            {"role": "user", "content": "fix foo.py"},
            {"role": "assistant", "content": "fixed"},
        ]
        with patch("agent.background_review.build_cache_parity_fork", fake_build), \
             patch("hermes_cli.plugins.set_thread_tool_whitelist",
                   side_effect=lambda allowed, **kw: whitelists.append(allowed)), \
             patch("hermes_cli.plugins.clear_thread_tool_whitelist"), \
             patch("agent.background_review._snapshot_review_usage", return_value={}), \
             patch("agent.background_review._record_review_usage_to_parent"):
            answer = _answer_via_fork(object(), "which file?", history)

        assert answer == "it was foo.py"
        assert whitelists == [set()]  # every tool denied at dispatch
        assert calls["history"] == history  # full snapshot replayed verbatim
        assert "which file?" in calls["user_message"]
        assert "Mid-turn tail" not in calls["user_message"]  # nothing dropped, no block
        assert calls["write_origin"] == "side_question"

    def test_fork_shows_the_midturn_tail_to_the_side_answer(self):
        """A /btw asked mid-turn: the dropped tail (last command + result) still reaches the
        side answer as text while the replayed history stays the legal completed prefix."""
        from agent.side_question import _answer_via_fork

        calls = {}

        class FakeFork:
            def run_conversation(self, user_message, conversation_history):
                calls["user_message"] = user_message
                calls["history"] = conversation_history
                return {"final_response": "it printed abc123"}

        def fake_build(parent, task_cfg, *, max_iterations, write_origin):
            return FakeFork(), {"model": "m"}, False

        history = [
            {"role": "user", "content": "run the command"},
            {"role": "assistant", "content": "done earlier"},
            {"role": "user", "content": "and then run the next command"},
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "terminal"}}]},
            {"role": "tool", "content": "printed token abc123"},
        ]
        with patch("agent.background_review.build_cache_parity_fork", fake_build), \
             patch("hermes_cli.plugins.set_thread_tool_whitelist"), \
             patch("hermes_cli.plugins.clear_thread_tool_whitelist"), \
             patch("agent.background_review._snapshot_review_usage", return_value={}), \
             patch("agent.background_review._record_review_usage_to_parent"):
            answer = _answer_via_fork(object(), "what did it print?", history)

        assert answer == "it printed abc123"
        assert calls["history"] == history[:2]  # legal completed prefix only
        assert "what did it print?" in calls["user_message"]
        assert "Mid-turn tail" in calls["user_message"]
        assert "ASSISTANT [called tools: terminal]" in calls["user_message"]
        assert "TOOL RESULT: printed token abc123" in calls["user_message"]
        # the tail sits before the question, like the one-shot transcript ("the conversation above")
        assert calls["user_message"].index("Mid-turn tail") < calls["user_message"].index("Side question: what did it print?")

    def test_fork_teardown_leaves_the_sessions_terminal_environment(self):
        """The /btw fork shares the live session's id, which keys its terminal sandbox: a real
        fork's teardown must release clients only, never ``close()`` the session's tool state."""
        from agent.side_question import _answer_via_fork
        from run_agent import AIAgent
        from tools import terminal_tool

        class _Env:
            cleaned = False

            def cleanup(self, **_kwargs):
                _Env.cleaned = True

        with patch("tools.schemas.get_tool_definitions", return_value=[]), \
             patch("tools.schemas.check_toolset_requirements", return_value={}), \
             patch("agent.model_metadata.fetch_model_metadata", return_value={}):
            parent = AIAgent(api_key="k", base_url="https://openrouter.ai/api/v1", model="test/model",
                             quiet_mode=True, skip_context_files=True, skip_memory=True, session_id="sess-btw")
            parent._cached_system_prompt = "You are helpful."
            env = _Env()
            terminal_tool._active_environments["sess-btw"] = env
            try:
                with patch.object(AIAgent, "run_conversation", return_value={"final_response": "foo.py"}):
                    assert _answer_via_fork(parent, "which file?", []) == "foo.py"
                assert terminal_tool._active_environments.get("sess-btw") is env
                assert not _Env.cleaned
            finally:
                terminal_tool._active_environments.pop("sess-btw", None)

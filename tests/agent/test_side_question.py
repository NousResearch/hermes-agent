"""Tests for agent/side_question.py — the /btw context-aware side question engine."""

import threading
from unittest.mock import patch

from agent.side_question import (
    _FORK_PROMPT,
    SIDE_QUESTION_TASK,
    answer_side_question,
    clear_side_exchanges,
    render_history_for_side_question,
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
        assert calls["write_origin"] == "side_question"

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


class TestSideConversationMemory:
    """A follow-up /btw sees the session's earlier side exchanges."""

    SNAPSHOT = [
        {"role": "user", "content": "fix foo.py"},
        {"role": "assistant", "content": "fixed"},
    ]

    def _ask(self, question, session_id, answer):
        """Ask through the real fork path; return the ``(user_message, history)`` the fork ran on."""
        sent = []

        class FakeFork:
            def run_conversation(self, user_message, conversation_history):
                sent.append((user_message, conversation_history))
                return {"final_response": answer}

        with patch("agent.background_review.build_cache_parity_fork", lambda *a, **kw: (FakeFork(), {}, False)), \
             patch("agent.background_review.release_cache_parity_fork"), \
             patch("agent.oneshot.run_oneshot", return_value="digest answer"):
            answer_side_question(question, self.SNAPSHOT, parent_agent=object(),
                                 main_runtime={"session_id": session_id})
        return sent[0]

    def test_every_follow_up_carries_the_rules_and_replays_what_was_asked_after_the_snapshot(self):
        # q1's fork answers nothing, so the one-shot fallback does; ten more outlast the count cap.
        questions = [f"q{n}?" for n in range(1, 12)]
        try:
            for n, question in enumerate(questions):
                message, replay = self._ask(question, "btw-mem", f"a{n + 1}" if n else "")
                assert message == f"{_FORK_PROMPT}\n\nSide question: {question}"
                assert replay[:2] == self.SNAPSHOT  # the cached prefix stays verbatim
                expected = [(f"q{i + 1}?", f"a{i + 1}" if i else "digest answer") for i in range(n)][-8:]
                assert replay[2:] == [turn for q, a in expected for turn in (
                    {"role": "user", "content": f"Side question: {q}"}, {"role": "assistant", "content": a})]
            assert self._ask("q?", "btw-mem-other", "a")[1] == self.SNAPSHOT
        finally:
            clear_side_exchanges("btw-mem")
            clear_side_exchanges("btw-mem-other")

    def test_oneshot_fallback_sees_earlier_exchanges_until_clear(self):
        sent = []

        def fake_run_oneshot(**kwargs):
            sent.append(kwargs["user_input"])
            return "line 3"

        runtime = {"session_id": "btw-mem-clear"}
        self._ask("which file?", "btw-mem-clear", "foo.py")
        with patch("agent.oneshot.run_oneshot", side_effect=fake_run_oneshot):
            answer_side_question("which line?", self.SNAPSHOT, main_runtime=runtime)
            answer_side_question("clear", self.SNAPSHOT, main_runtime=runtime)
            answer_side_question("why?", [], main_runtime={"session_id": "btw-mem-clear"})
        clear_side_exchanges("btw-mem-clear")
        assert len(sent) == 2  # clear asks no model
        assert "Q: which file?\nA: foo.py" in sent[0]
        assert "foo.py" not in sent[1] and "line 3" not in sent[1]

    def test_profiles_holding_the_same_session_id_keep_separate_memories(self, tmp_path):
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override

        def ask_in(profile, question):
            token = set_hermes_home_override(tmp_path / profile)
            try:
                if question != "clear":
                    return self._ask(question, "btw-shared", f"answer {profile}")[1][2:]
                clear_side_exchanges("btw-shared")
            finally:
                reset_hermes_home_override(token)

        try:
            ask_in("a", "in a?")
            assert ask_in("b", "in b?") == []
            ask_in("b", "clear")
            assert [m["content"] for m in ask_in("a", "again?")] == ["Side question: in a?", "answer a"]
        finally:
            ask_in("a", "clear")

    def test_a_question_still_running_at_clear_is_not_remembered(self):
        asked, release = threading.Event(), threading.Event()
        runtime = {"session_id": "btw-late"}

        def slow_run_oneshot(**_kwargs):
            asked.set()
            assert release.wait(30)
            return "late answer"

        with patch("agent.oneshot.run_oneshot", side_effect=slow_run_oneshot):
            late = threading.Thread(target=answer_side_question, args=("q1?", []), kwargs={"main_runtime": runtime})
            late.start()
            assert asked.wait(30)
            answer_side_question("clear", [], main_runtime=runtime)
            release.set()
            late.join(30)
        try:
            assert self._ask("q2?", "btw-late", "a2")[1] == self.SNAPSHOT
        finally:
            clear_side_exchanges("btw-late")

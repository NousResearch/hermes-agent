"""Post-tool placeholder guard (#42503).

Some models complete a tool call cleanly and then end the turn on ``finish_reason=stop``
with a short progress/status placeholder (``writing...``, ``working on it``, ``好的，我来处理``)
instead of returning the actual result.

The guard lives in ``agent.turn_final_response.finish_text_response`` alongside the stall and
degenerate-final guards:
- Scoped strictly to turns that actually received tool results AFTER the most recent user row
  via ``tool_results_this_turn(messages)`` (never triggers on chat-only turns or prior-turn tools).
- Bounded by the shared per-turn continuation counter AND closed by the nudge user row itself,
  so a persistent placeholder exits cleanly after one re-prompt instead of looping.
- Respects ``agent._stall_guards`` and registers its nudge in ``is_runtime_user_text``.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from agent.agent_runtime_helpers import is_post_tool_placeholder
from agent.conversation_loop import _POST_TOOL_PLACEHOLDER_NUDGE
from session_rules.turns import is_runtime_user_text


@pytest.fixture()
def loop_agent():
    """AIAgent with a mocked OpenAI client (mirrors test_degenerate_final_recovery)."""
    from run_agent import AIAgent

    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(
            api_key="test-key-1234567890",
            base_url="https://openrouter.ai/api/v1",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )
        agent.client = MagicMock()
        agent._cached_system_prompt = "You are helpful."
        agent._use_prompt_caching = False
        agent.tool_delay = 0
        agent.compression_enabled = False
        agent.save_trajectories = False
        return agent


def _run(agent, stages, prompt="update the config", conversation_history=None):
    agent.client.chat.completions.create.side_effect = stages
    with (
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
        patch("tools.calls.handle_function_call", return_value="ok"),
    ):
        return agent.run_conversation(prompt, conversation_history=conversation_history)


def _tool_round(call_id, name="web_search"):
    from tests.agent.test_run_agent import _mock_response, _mock_tool_call

    return _mock_response(
        content="",
        finish_reason="tool_calls",
        tool_calls=[_mock_tool_call(name=name, arguments="{}", call_id=call_id)],
    )


def _final(text):
    from tests.agent.test_run_agent import _mock_response

    return _mock_response(content=text, finish_reason="stop")


def _user_rows_sent(agent, call_index):
    kwargs = agent.client.chat.completions.create.call_args_list[call_index].kwargs
    return [m["content"] for m in kwargs["messages"] if m.get("role") == "user"]


class TestIsPostToolPlaceholder:
    @pytest.mark.parametrize(
        "text",
        [
            "writing...",
            "Writing",
            "processing...",
            "working on it",
            "Working on this...",
            "on it.",
            "just a moment...",
            "one sec",
            "ok",
            "OK.",
            "Okay!",
            "Sure.",
            "Got it!",
            "Understood.",
            "Alright.",
            "Noted.",
            "I'll handle this.",
            "Let me check that.",
            "I will update the config now.",
            "I'm working on the analysis.",
            "I'm going to fix that.",
            "I'm looking into it.",
            "好的",
            "好的。",
            "收到！",
            "好的，我来处理",
            "好的，让我先看看。",
            "好的，马上更新。",
            "好的，正在处理中...",
            "正在处理中...",
            "正在分析...",
            "继续处理...",
            "继续",
        ],
    )
    def test_matches_short_placeholders(self, text):
        assert is_post_tool_placeholder(text)

    @pytest.mark.parametrize(
        "text",
        [
            "",
            "   ",
            "Done.",
            "Completed.",
            "Fixed.",
            "Updated config.yaml with timeout=30.",
            "The tests pass (14 passed, 0 failed).",
            "I'll leave it as is.",
            "I'm going to leave it as is.",
            "I'll keep the default behavior unchanged.",
            "I'm done.",
            # Conditional promises or questions waiting on user confirmation.
            "I'll update it if you confirm.",
            "I'll fix that once you approve.",
            "I'll go ahead when you're ready.",
            "I'll handle it if you'd like.",
            "I will proceed as soon as you confirm.",
            "Let me know if you'd like me to change anything.",
            "I'll update config.yaml — should I proceed?",
            "好的，文件已更新。",
            "好的，已经完成了。",
            "好的，更新完成。",
            "好的，我处理完了。",
            "好的，检查通过。",
            "好的，确认后我来处理。",
            "好的，等你同意后我再修改。",
            "已完成。",
            # Exceeds length cap (120 chars) even when starting with a matching prefix.
            "I'll handle this right away and here is the full detailed summary of every change "
            "applied across all configuration files and verification outputs.",
        ],
    )
    def test_rejects_substantive_or_completed_replies(self, text):
        assert not is_post_tool_placeholder(text)

    def test_nudge_is_registered_as_runtime_user_text(self):
        assert is_runtime_user_text(_POST_TOOL_PLACEHOLDER_NUDGE)


class TestPostToolPlaceholderLoopGuard:
    def test_english_placeholder_after_tool_work_reprompts_and_recovers(self, loop_agent):
        result = _run(
            loop_agent,
            [
                _tool_round("call_1"),
                _final("writing..."),
                _final("Updated config.yaml with the new timeout."),
            ],
        )

        assert result["final_response"] == "Updated config.yaml with the new timeout."
        assert loop_agent.client.chat.completions.create.call_count == 3
        assert _user_rows_sent(loop_agent, 2)[-1] == _POST_TOOL_PLACEHOLDER_NUDGE
        contents = [m.get("content") for m in result["messages"]]
        assert contents.index("writing...") + 1 == contents.index(_POST_TOOL_PLACEHOLDER_NUDGE)

    def test_chinese_placeholder_after_tool_work_reprompts_and_recovers(self, loop_agent):
        result = _run(
            loop_agent,
            [
                _tool_round("call_1"),
                _final("好的，我来处理"),
                _final("配置已更新完毕。"),
            ],
            prompt="帮我更新一下配置",
        )

        assert result["final_response"] == "配置已更新完毕。"
        assert loop_agent.client.chat.completions.create.call_count == 3
        assert _user_rows_sent(loop_agent, 2)[-1] == _POST_TOOL_PLACEHOLDER_NUDGE

    def test_persistent_placeholder_is_bounded_and_exits_after_one_nudge(self, loop_agent):
        result = _run(
            loop_agent,
            [
                _tool_round("call_1"),
                _final("writing..."),
                _final("still working on it"),
            ],
        )

        assert loop_agent.client.chat.completions.create.call_count == 3
        assert result["final_response"] == "still working on it"

    def test_second_matching_placeholder_does_not_loop(self, loop_agent):
        """Even if the follow-up reply is ALSO a placeholder, the nudge user row closes the
        tool-results window so the turn ends cleanly without looping."""
        result = _run(
            loop_agent,
            [
                _tool_round("call_1"),
                _final("writing..."),
                _final("working on it"),
            ],
        )

        assert loop_agent.client.chat.completions.create.call_count == 3
        assert result["final_response"] == "working on it"

    def test_placeholder_followed_by_followup_tool_call_then_real_answer(self, loop_agent):
        result = _run(
            loop_agent,
            [
                _tool_round("call_1"),
                _final("working on it"),
                _tool_round("call_2"),
                _final("All changes applied and verified."),
            ],
        )

        assert result["final_response"] == "All changes applied and verified."
        assert loop_agent.client.chat.completions.create.call_count == 4

    def test_chat_only_turn_without_tool_work_is_not_nudged(self, loop_agent):
        result = _run(loop_agent, [_final("OK.")], prompt="got it?")

        assert loop_agent.client.chat.completions.create.call_count == 1
        assert result["final_response"] == "OK."

    def test_prior_turn_tool_results_do_not_trigger_guard_on_new_chat_turn(self, loop_agent):
        prior_history = [
            {"role": "user", "content": "run a search"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "old_call",
                        "type": "function",
                        "function": {"name": "web_search", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "old_call", "name": "web_search", "content": "ok"},
            {"role": "assistant", "content": "Search finished."},
        ]

        result = _run(
            loop_agent,
            [_final("Got it.")],
            prompt="thanks, please note that for later",
            conversation_history=prior_history,
        )

        assert loop_agent.client.chat.completions.create.call_count == 1
        assert result["final_response"] == "Got it."

    def test_multi_turn_agent_reuse_recovers_placeholder_in_each_turn(self, loop_agent):
        turn1 = _run(
            loop_agent,
            [_tool_round("call_1"), _final("writing..."), _final("Turn 1 complete.")],
            prompt="do task 1",
        )
        assert turn1["final_response"] == "Turn 1 complete."

        loop_agent.client.chat.completions.create.reset_mock()
        turn2 = _run(
            loop_agent,
            [_tool_round("call_2"), _final("processing..."), _final("Turn 2 complete.")],
            prompt="do task 2",
            conversation_history=turn1["messages"],
        )
        assert turn2["final_response"] == "Turn 2 complete."
        assert loop_agent.client.chat.completions.create.call_count == 3

    @pytest.mark.parametrize(
        "reply",
        [
            "Done.",
            "I'll leave it as is.",
            "好的，文件已更新。",
        ],
    )
    def test_concise_legitimate_answers_after_tool_work_are_not_nudged(self, loop_agent, reply):
        result = _run(loop_agent, [_tool_round("call_1"), _final(reply)])

        assert loop_agent.client.chat.completions.create.call_count == 2
        assert result["final_response"] == reply

    def test_respects_stall_guards_opt_out(self, loop_agent):
        loop_agent._stall_guards = False
        result = _run(loop_agent, [_tool_round("call_1"), _final("writing...")])

        assert loop_agent.client.chat.completions.create.call_count == 2
        assert result["final_response"] == "writing..."

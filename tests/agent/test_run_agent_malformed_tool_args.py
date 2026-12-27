"""run_conversation ends the turn when a model keeps sending non-object tool arguments (#125368).

Split out of ``tests/agent/test_run_agent.py`` (code-health size ratchet); shares its fixtures.
"""

import logging
from unittest.mock import patch

import pytest

from tests.agent import test_run_agent as _base
from tests.agent.test_run_agent import _mock_response, _mock_tool_call

# Reuse the facade's fixtures by name (an import would shadow-redefine ``agent`` — F811).
agent = _base.agent
_mock_plugin_discovery = _base._mock_plugin_discovery


class TestMalformedToolArguments:
    def _setup_agent(self, agent):
        agent._cached_system_prompt = "You are helpful."
        agent._use_prompt_caching = False
        agent.compression_enabled = False
        agent.save_trajectories = False

    def _run_with_responses(self, agent, responses):
        self._setup_agent(agent)
        agent.client.chat.completions.create.side_effect = responses
        with (
            patch("tools.calls.handle_function_call", return_value="search result") as dispatch,
            patch.object(agent, "_persist_session") as self.persist,
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            return agent.run_conversation("search something"), dispatch

    @staticmethod
    def _tool_response(arguments):
        return _mock_response(content="", finish_reason="tool_calls",
                              tool_calls=[_mock_tool_call(name="web_search", arguments=arguments)])

    @pytest.mark.parametrize("arguments", ["{'query': 'x'}", '{"query": "x",}', "[1, 2]", "42", '"just a string"'])
    def test_malformed_tool_arguments_end_the_turn_instead_of_looping(self, agent, arguments):
        """#125368: a model that never sends a JSON object gets two recovery rounds (9 responses),
        then a typed failure, instead of re-requesting until the iteration budget is gone."""
        result, dispatch = self._run_with_responses(agent, [self._tool_response(arguments)] * 50)
        assert result["api_calls"] == 9
        assert result["failure_reason"] == "malformed_tool_call"
        assert result["failure_retryable"] is False
        assert agent.model in result["final_response"] and "/model" in result["final_response"]
        dispatch.assert_not_called()

    def test_changing_malformed_arguments_share_one_budget(self, agent):
        shapes = ["{'query': 'x'}", "[1, 2]", '{"query": "x",}', "42", '"just a string"']
        responses = [self._tool_response(shapes[i % len(shapes)]) for i in range(50)]
        result, dispatch = self._run_with_responses(agent, responses)
        assert result["api_calls"] == 9
        assert result["failure_reason"] == "malformed_tool_call"
        dispatch.assert_not_called()

    def test_exhausted_turn_persists_the_failure_and_exits_nonzero(self, agent):
        from hermes_cli.turn_exit import turn_exit_code

        result, _ = self._run_with_responses(agent, [self._tool_response("[1]")] * 50)
        persisted = self.persist.call_args.args[0]
        assert [m["role"] for m in persisted].count("user") == 1
        assert persisted[-1]["role"] == "assistant"
        assert persisted[-1]["content"].strip() == result["final_response"].strip()
        assert turn_exit_code(result, kanban_worker=False) == 1
        assert turn_exit_code(result, kanban_worker=True) == 1

    def test_malformed_tool_arguments_recover_after_error_results(self, agent):
        bad, good = self._tool_response("[1]"), self._tool_response('{"query": "x"}')
        done = _mock_response(content="Done", finish_reason="stop")
        result, dispatch = self._run_with_responses(agent, [bad] * 4 + [good, done])
        assert result["final_response"] == "Done"
        assert result["completed"] is True
        dispatch.assert_called_once()

    def test_valid_tool_round_resets_the_malformed_argument_budget(self, agent):
        # Two recovery rounds, a valid call, then two more: 4 rounds in one turn, never 3 in a row.
        bad, good = self._tool_response("[1]"), self._tool_response('{"query": "x"}')
        done = _mock_response(content="Done", finish_reason="stop")
        result, dispatch = self._run_with_responses(agent, [bad] * 6 + [good] + [bad] * 6 + [good, done])
        assert result["final_response"] == "Done"
        assert dispatch.call_count == 2

    # -- Fix-1 acceptance (#125368 follow-up): informed re-ask + health-walk visibility ----

    def test_error_results_carry_the_tool_name_and_the_complaint(self, agent):
        """The retry message carries the checker's complaint next to the bad call: tool name
        AND what the checker disliked ("got list"), never a blind re-ask."""
        self._run_with_responses(agent, [self._tool_response("[1]")] * 50)
        persisted = self.persist.call_args.args[0]
        error_rows = [m for m in persisted if m.get("role") == "tool"]
        assert error_rows, "recovery rounds must append error results the model can read"
        for row in error_rows:
            assert "Invalid JSON arguments for 'web_search'" in row["content"]
            assert "arguments must be a JSON object, got list" in row["content"]

    def test_loud_failure_copy_is_turn_wide_not_tool_specific(self, agent):
        """Retry exhaustion ends the turn with a typed failure. The retry budget is turn-wide,
        so the copy describes the turn and never blames the last response's first malformed
        call's tool name as if only that tool's arguments were bad."""
        result, _ = self._run_with_responses(agent, [self._tool_response("[1]")] * 50)
        assert result["failure_reason"] == "malformed_tool_call"
        assert "this turn" in result["final_response"]
        assert "'web_search'" not in result["final_response"]
        assert agent.model in result["final_response"] and "/model" in result["final_response"]

    def test_health_walk_reads_gate_rejection_and_exhaustion_lines(self, agent, caplog):
        """Counters/log lines: gate rejections and retry exhaustion are WARNING log lines
        (logger ``agent.conversation_loop``), readable by the existing health walk."""
        with caplog.at_level(logging.WARNING, logger="agent.conversation_loop"):
            self._run_with_responses(agent, [self._tool_response("[1]")] * 50)
        lines = [record.getMessage() for record in caplog.records]
        assert any("Gate rejected tool-call arguments for 'web_search'" in line for line in lines)
        assert any("Retry budget exhausted this turn" in line
                   and "first malformed call of the last response: 'web_search'" in line
                   for line in lines)

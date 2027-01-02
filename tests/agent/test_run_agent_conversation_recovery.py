"""Conversation recovery, retry exhaustion, and credential refresh tests.

Split out of ``tests/agent/test_run_agent.py``; shares its fixtures.
"""

import json
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import run_agent
from agent.error_classifier import FailoverReason
from tests.agent import test_run_agent as _base
from tests.agent.test_run_agent import (
    _make_tool_defs,
    _mock_assistant_msg,
    _mock_response,
    _mock_tool_call,
)

agent = _base.agent
_mock_plugin_discovery = _base._mock_plugin_discovery


class TestRunConversationRecovery:
    """Second half of ``run_conversation`` loop tests (wire sanitization, recovery, hooks)."""

    def _setup_agent(self, agent):
        """Common setup for run_conversation tests."""
        agent._cached_system_prompt = "You are helpful."
        agent._use_prompt_caching = False
        agent.compression_enabled = False
        agent.save_trajectories = False

    def test_invalid_stored_tool_call_names_are_coerced_on_the_wire(self, agent):
        """A stored ``multi_tool_use.parallel`` / shell-command / empty function.name must reach the
        provider as ``^[A-Za-z0-9_-]{1,64}$`` on every request, and the persisted history must keep
        the original bytes (#51944)."""
        self._setup_agent(agent)
        long_name = 'gbrain query "x" 2>/dev/null | head -40; ' + "y" * 340
        history = [
            {"role": "user", "content": "do two things"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "multi_tool_use.parallel", "arguments": "{}"}},
                {"id": "c2", "type": "function", "function": {"name": long_name, "arguments": "{}"}},
                {"id": "c3", "type": "function", "function": {"name": "", "arguments": "{}"}},
            ]},
            {"role": "tool", "tool_call_id": "c1", "name": "multi_tool_use.parallel", "content": "r1"},
            {"role": "tool", "tool_call_id": "c2", "name": long_name, "content": "r2"},
            {"role": "tool", "tool_call_id": "c3", "name": "", "content": "r3"},
            {"role": "assistant", "content": "done"},
        ]
        requests = []

        def _fake_api_call(api_kwargs):
            requests.append(api_kwargs)
            return _mock_response(content="ok", finish_reason="stop")

        with (
            patch.object(agent, "_interruptible_api_call", side_effect=_fake_api_call),
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            agent.run_conversation("continue", conversation_history=history)

        wire_names = [
            tc["function"]["name"]
            for m in requests[0]["messages"] if m.get("role") == "assistant"
            for tc in (m.get("tool_calls") or [])
        ]
        assert len(wire_names) == 3
        assert all(len(n) <= 64 and n.replace("_", "").replace("-", "").isalnum() for n in wire_names)
        assert [tc["function"]["name"] for tc in history[1]["tool_calls"]] == ["multi_tool_use.parallel", long_name, ""]

    def test_nous_401_refreshes_after_remint_and_retries(self, agent):
        self._setup_agent(agent)
        agent.provider = "nous"
        agent.api_mode = "chat_completions"

        calls = {"api": 0, "refresh": 0}

        class _UnauthorizedError(RuntimeError):
            def __init__(self):
                super().__init__("Error code: 401 - unauthorized")
                self.status_code = 401

        def _fake_api_call(api_kwargs):
            calls["api"] += 1
            if calls["api"] == 1:
                raise _UnauthorizedError()
            return _mock_response(
                content="Recovered after remint", finish_reason="stop"
            )

        def _fake_refresh(*, force=True):
            calls["refresh"] += 1
            assert force is True
            return True

        with (
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
            patch.object(agent, "_interruptible_api_call", side_effect=_fake_api_call),
            patch.object(
                agent, "_try_refresh_nous_client_credentials", side_effect=_fake_refresh
            ),
        ):
            result = agent.run_conversation("hello")

        assert calls["api"] == 2
        assert calls["refresh"] == 1
        assert result["completed"] is True
        assert result["final_response"] == "Recovered after remint"

    def test_context_compression_triggered(self, agent):
        """When compressor says should_compress, compression runs."""
        self._setup_agent(agent)
        agent.compression_enabled = True

        tc = _mock_tool_call(name="web_search", arguments="{}", call_id="c1")
        resp1 = _mock_response(content="", finish_reason="tool_calls", tool_calls=[tc])
        resp2 = _mock_response(content="All done", finish_reason="stop")
        agent.client.chat.completions.create.side_effect = [resp1, resp2]

        with (
            patch("tools.calls.handle_function_call", return_value="result"),
            patch.object(
                agent.context_compressor, "should_compress", return_value=True
            ),
            patch.object(agent, "_compress_context") as mock_compress,
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            # _compress_context should return (messages, system_prompt)
            mock_compress.return_value = (
                [{"role": "user", "content": "search something"}],
                "compressed system prompt",
            )
            result = agent.run_conversation("search something")
        mock_compress.assert_called_once()
        assert result["final_response"] == "All done"
        assert result["completed"] is True

    def test_engine_preflight_fires_below_threshold(self, agent):
        """Sub-threshold ContextEngine.should_compress_preflight() routes to compress().

        Regression test for #20316: when running below the threshold_tokens
        cutoff, run_conversation must still consult the engine's
        should_compress_preflight() hook so engines like hermes-lcm can
        perform incremental maintenance (e.g. leaf-chunk compaction)
        without waiting for the 75% context fill threshold.
        """
        self._setup_agent(agent)
        agent.compression_enabled = True

        # Build a conversation history long enough to clear the
        # protect_first_n + protect_last_n + 1 guard so the preflight
        # block actually executes.
        protect_first = agent.context_compressor.protect_first_n
        protect_last = agent.context_compressor.protect_last_n
        prefill = []
        for _i in range(protect_first + protect_last + 4):
            prefill.append({"role": "user", "content": f"q{_i}"})
            prefill.append({"role": "assistant", "content": f"a{_i}"})

        # Force the preflight estimator far below the threshold so the
        # legacy ``>= threshold_tokens`` branch does NOT fire — only the
        # new engine-driven elif branch should be exercised.
        agent.context_compressor.threshold_tokens = 10**9

        ok_resp = _mock_response(content="Done", finish_reason="stop")
        agent.client.chat.completions.create.return_value = ok_resp

        # Engine-style hook: returns True so the elif branch should
        # invoke _compress_context once for sub-threshold maintenance.
        with (
            patch.object(
                agent.context_compressor,
                "should_compress_preflight",
                return_value=True,
                create=True,
            ) as mock_preflight,
            patch.object(agent, "_compress_context") as mock_compress,
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            mock_compress.return_value = (
                [{"role": "user", "content": "hello"}],
                "compressed system prompt",
            )
            result = agent.run_conversation("hello", conversation_history=prefill)

        mock_preflight.assert_called_once()
        mock_compress.assert_called_once()
        assert result["final_response"] == "Done"
        assert result["completed"] is True


    def test_glm_prompt_exceeds_max_length_triggers_compression(self, agent):
        """GLM/Z.AI uses 'Prompt exceeds max length' for context overflow."""
        self._setup_agent(agent)
        agent.compression_enabled = True  # this test verifies overflow→compression fires
        err_400 = Exception(
            "Error code: 400 - {'error': {'code': '1261', 'message': 'Prompt exceeds max length'}}"
        )
        err_400.status_code = 400
        ok_resp = _mock_response(content="Recovered after compression", finish_reason="stop")
        agent.client.chat.completions.create.side_effect = [err_400, ok_resp]
        prefill = [
            {"role": "user", "content": "previous question"},
            {"role": "assistant", "content": "previous answer"},
        ]

        with (
            patch.object(agent, "_compress_context") as mock_compress,
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            mock_compress.return_value = (
                [{"role": "user", "content": "hello"}],
                "compressed system prompt",
            )
            result = agent.run_conversation("hello", conversation_history=prefill)

        mock_compress.assert_called_once()
        assert result["final_response"] == "Recovered after compression"
        assert result["completed"] is True


    def test_length_finish_reason_requests_continuation(self, agent):
        """Normal truncation (partial real content) triggers continuation."""
        self._setup_agent(agent)
        first = _mock_response(content="Part 1 ", finish_reason="length")
        second = _mock_response(content="Part 2", finish_reason="stop")
        agent.client.chat.completions.create.side_effect = [first, second]

        with (
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("hello")

        assert result["completed"] is True
        assert result["api_calls"] == 2
        assert result["final_response"] == "Part 1 Part 2"

        second_call_messages = agent.client.chat.completions.create.call_args_list[1].kwargs["messages"]
        assert second_call_messages[-1]["role"] == "user"

    def test_length_continuation_preserves_large_provider_default_output_cap(self, agent):
        """Continuation retries must not shrink a higher provider default cap — and must
        raise it, since re-sending the same cap just truncates again (#72770)."""
        self._setup_agent(agent)
        agent.max_tokens = None
        requested_caps = []

        def _fake_build_api_kwargs(api_messages):
            ephemeral = getattr(agent, "_ephemeral_max_output_tokens", None)
            if ephemeral is not None:
                agent._ephemeral_max_output_tokens = None
            cap = ephemeral if ephemeral is not None else 65536
            requested_caps.append(cap)
            return {"model": agent.model, "messages": api_messages, "max_tokens": cap}

        first = _mock_response(content="Part 1 ", finish_reason="length")
        second = _mock_response(content="Part 2", finish_reason="stop")
        agent.client.chat.completions.create.side_effect = [first, second]

        with (
            patch.object(agent, "_build_api_kwargs", side_effect=_fake_build_api_kwargs),
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("hello")

        assert result["completed"] is True
        assert result["final_response"] == "Part 1 Part 2"
        assert requested_caps == [65536, 131072]

    def test_ollama_glm_stop_after_tools_without_terminal_boundary_requests_continuation(self, agent):
        """Local Ollama-hosted GLM (no :cloud suffix) misreports truncated output as stop."""
        self._setup_agent(agent)
        agent.base_url = "http://localhost:11434/v1"
        agent._base_url_lower = agent.base_url.lower()
        agent.model = "glm-4-9b"  # local GLM — no :cloud suffix

        tool_turn = _mock_response(
            content="",
            finish_reason="tool_calls",
            tool_calls=[_mock_tool_call(name="web_search", arguments="{}", call_id="c1")],
        )
        misreported_stop = _mock_response(
            content="Based on the search results, the best next",
            finish_reason="stop",
        )
        continued = _mock_response(
            content=" step is to update the config.",
            finish_reason="stop",
        )
        agent.client.chat.completions.create.side_effect = [
            tool_turn,
            misreported_stop,
            continued,
        ]

        with (
            patch("tools.calls.handle_function_call", return_value="search result"),
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("hello")

        assert result["completed"] is True
        assert result["api_calls"] == 3
        assert (
            result["final_response"]
            == "Based on the search results, the best next step is to update the config."
        )

        third_call_messages = agent.client.chat.completions.create.call_args_list[2].kwargs["messages"]
        assert third_call_messages[-1]["role"] == "user"

    def test_misreported_stop_seam_still_separates_glued_text(self, agent):
        """#78577 vs #169181: only exact output-limit cuts join verbatim; a misread stop is a loose seam."""
        self._setup_agent(agent)
        agent.base_url = "http://localhost:11434/v1"
        agent._base_url_lower = agent.base_url.lower()
        agent.model = "glm-4-9b"
        agent.client.chat.completions.create.side_effect = [
            _mock_response(content="", finish_reason="tool_calls",
                           tool_calls=[_mock_tool_call(name="web_search", arguments="{}", call_id="c1")]),
            _mock_response(content="Done, I edited index.html", finish_reason="stop"),
            _mock_response(content="Review the 5 changes.", finish_reason="stop"),
        ]
        with (
            patch("tools.calls.handle_function_call", return_value="search result"),
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("hello")

        assert result["final_response"] == "Done, I edited index.html\nReview the 5 changes."

    @pytest.mark.parametrize("ends_in_error", [False, True])
    def test_text_after_a_tool_call_does_not_resume_an_output_limit_cut(self, agent, ends_in_error):
        """A cut answered by a tool call: the later text starts anew, so it keeps its separator on
        both paths that join the reply (the closing answer, and the rows of a turn that fails)."""
        self._setup_agent(agent)
        rejected = Exception("HTTP 401: invalid api key")
        rejected.status_code = 401
        agent.client.chat.completions.create.side_effect = [
            _mock_response(content="First part of the rep", finish_reason="length"),
            _mock_response(content="ort", finish_reason="length"),
            _mock_response(content="", finish_reason="tool_calls",
                           tool_calls=[_mock_tool_call(name="web_search", arguments="{}", call_id="c1")]),
            _mock_response(content="Here are the results.", finish_reason="length" if ends_in_error else "stop"),
            *[rejected] * 5,
        ]
        with (
            patch("tools.calls.handle_function_call", return_value="search result"),
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("hello")

        assert "First part of the report\nHere are the results." in result["final_response"]

    def test_loose_seam_survives_a_continuation_that_ends_in_an_error(self, agent):
        """The failed turn rebuilds the delivered text from its rows: a loose seam keeps its separator there."""
        self._setup_agent(agent)
        agent.base_url = "http://localhost:11434/v1"
        agent._base_url_lower = agent.base_url.lower()
        agent.model = "glm-4-9b"
        rejected = Exception("HTTP 401: invalid api key")
        rejected.status_code = 401
        agent.client.chat.completions.create.side_effect = [
            _mock_response(content="", finish_reason="tool_calls",
                           tool_calls=[_mock_tool_call(name="web_search", arguments="{}", call_id="c1")]),
            _mock_response(content="Done, I edited index.html", finish_reason="stop"),
            _mock_response(content="Review the 5 changes in", finish_reason="stop"),
            *[rejected] * 5,
        ]
        with (
            patch("tools.calls.handle_function_call", return_value="search result"),
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("hello")

        assert result["failed"] is True
        assert "Done, I edited index.html\nReview the 5 changes in" in result["final_response"]

    @pytest.mark.parametrize("base_url, model", [
        ("https://ollama.com/v1", "glm-5.3-flash"),      # Ollama Cloud host (#72316)
        ("http://localhost:11434/v1", "glm-5.1:cloud"),  # :cloud via local proxy (#98406)
    ])
    def test_ollama_cloud_glm_stop_is_never_rewritten(self, agent, base_url, model):
        """Ollama Cloud reports finish_reason faithfully — an unpunctuated stop stays stop."""
        self._setup_agent(agent)
        agent.base_url = base_url
        agent._base_url_lower = base_url.lower()
        agent.model = model
        unpunctuated = SimpleNamespace(content="Based on the results the best next step is to update the config", tool_calls=None)
        assert agent._should_treat_stop_as_truncated("stop", unpunctuated, [{"role": "tool", "content": "r"}]) is False

    def test_length_thinking_exhausted_skips_continuation(self, agent):
        """When finish_reason='length' but content is only thinking, skip retries."""
        self._setup_agent(agent)
        resp = _mock_response(
            content="<think>internal reasoning</think>",
            finish_reason="length",
        )
        agent.client.chat.completions.create.return_value = resp

        with (
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("hello")

        # Should return immediately — no continuation, only 1 API call
        assert result["completed"] is False
        assert result["api_calls"] == 1
        # Should have a user-friendly response (not None)
        assert result["final_response"] is not None
        assert "/reasoning" in result["final_response"]


    def test_length_with_tool_calls_returns_partial_without_executing_tools(self, agent):
        self._setup_agent(agent)
        bad_tc = _mock_tool_call(
            name="write_file",
            arguments='{"path":"report.md","content":"partial',
            call_id="c1",
        )
        resp = _mock_response(content="", finish_reason="length", tool_calls=[bad_tc])
        agent.client.chat.completions.create.return_value = resp

        with (
            patch("tools.calls.handle_function_call") as mock_handle_function_call,
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("write the report")

        assert result["completed"] is False
        assert result["partial"] is True
        assert result["failure_reason"] == "truncated"
        mock_handle_function_call.assert_not_called()

    def test_clean_eof_stub_gets_distinct_truncation_message(self, agent):
        """#102766: a clean-EOF partial-stream stub (stream ended with no
        transport exception and no finish_reason) must not print the same
        'stream ended before completion' wording used for a genuine
        network drop — that wording sends the user chasing a network
        problem a stream_diag log with finish_reason_seen=False would
        already have ruled out."""
        from hermes_constants import PARTIAL_STREAM_STUB_ID

        self._setup_agent(agent)
        bad_tc = _mock_tool_call(
            name="write_file",
            arguments='{"path":"report.md","content":"partial',
            call_id="c1",
        )
        resp = _mock_response(content="", finish_reason="length", tool_calls=[bad_tc])
        resp.id = PARTIAL_STREAM_STUB_ID
        resp._clean_eof = True
        agent.client.chat.completions.create.return_value = resp

        printed = []
        agent._print_fn = lambda *a, **k: printed.append(" ".join(str(x) for x in a))

        with (
            patch("tools.calls.handle_function_call"),
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("write the report")

        text = " ".join(printed)
        assert "server ended the stream without ever sending finish_reason" in text
        assert "stream ended before completion" not in text
        # Retries exhausted: the final copy/reason must not blame the network either.
        assert "Check your network" not in result["final_response"]
        assert "kept closing the stream" in result["final_response"]
        assert result["failure_reason"] == "truncated"

    def test_transport_drop_stub_keeps_original_truncation_message(self, agent):
        """Companion to the clean-EOF test above: a stub NOT tagged
        _clean_eof (the shape built after a real transport exception) must
        keep printing the original 'stream ended before completion'
        wording — issue #102766 asks that this case's existing wording
        stay as-is, only the clean-EOF case gets new wording."""
        from hermes_constants import PARTIAL_STREAM_STUB_ID

        self._setup_agent(agent)
        bad_tc = _mock_tool_call(
            name="write_file",
            arguments='{"path":"report.md","content":"partial',
            call_id="c1",
        )
        resp = _mock_response(content="", finish_reason="length", tool_calls=[bad_tc])
        resp.id = PARTIAL_STREAM_STUB_ID
        agent.client.chat.completions.create.return_value = resp

        printed = []
        agent._print_fn = lambda *a, **k: printed.append(" ".join(str(x) for x in a))

        with (
            patch("tools.calls.handle_function_call"),
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            agent.run_conversation("write the report")

        text = " ".join(printed)
        assert "stream ended before completion" in text

    def test_truncated_tool_call_retries_once_before_refusing(self, agent):
        """When tool call args are truncated, the agent retries the API call
        (up to 3 times). If a retry succeeds (valid JSON args), tool execution
        proceeds."""
        self._setup_agent(agent)
        agent.valid_tool_names.add("write_file")
        bad_tc = _mock_tool_call(
            name="write_file",
            arguments='{"path":"report.md","content":"partial',
            call_id="c1",
        )
        truncated_resp = _mock_response(
            content="", finish_reason="length", tool_calls=[bad_tc],
        )
        good_tc = _mock_tool_call(
            name="write_file",
            arguments='{"path":"report.md","content":"full content"}',
            call_id="c2",
        )
        good_resp = _mock_response(
            content="", finish_reason="stop", tool_calls=[good_tc],
        )
        with (
            patch("tools.calls.handle_function_call", return_value='{"success":true}') as mock_hfc,
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            # First call: truncated → retry. Second: valid → execute tool.
            # Third: final text response.
            final_resp = _mock_response(content="Done!", finish_reason="stop")
            agent.client.chat.completions.create.side_effect = [
                truncated_resp, good_resp, final_resp,
            ]
            result = agent.run_conversation("write the report")

        # Tool was executed on the retry (good_resp)
        mock_hfc.assert_called_once()
        assert result["final_response"] == "Done!"

    def test_stub_stall_mid_tool_call_recovers_within_3_retries(self, agent):
        """A network stream stall mid tool-call (PARTIAL_STREAM_STUB_ID) must
        retry up to 3 times rather than hard-failing after one — and recover
        if a retry produces a complete tool call. Regression for the false
        'model hit max output tokens' on Opus when the stream simply dropped."""
        from hermes_constants import PARTIAL_STREAM_STUB_ID

        self._setup_agent(agent)
        agent.valid_tool_names.add("write_file")
        bad_tc = _mock_tool_call(
            name="write_file",
            arguments='{"path":"report.md","content":"partial',
            call_id="c1",
        )
        # Two consecutive stub-stall responses, then a clean tool call.
        stall1 = _mock_response(content="", finish_reason="length", tool_calls=[bad_tc])
        stall1.id = PARTIAL_STREAM_STUB_ID
        stall2 = _mock_response(content="", finish_reason="length", tool_calls=[bad_tc])
        stall2.id = PARTIAL_STREAM_STUB_ID
        good_tc = _mock_tool_call(
            name="write_file",
            arguments='{"path":"report.md","content":"full content"}',
            call_id="c2",
        )
        good_resp = _mock_response(content="", finish_reason="stop", tool_calls=[good_tc])
        final_resp = _mock_response(content="Done!", finish_reason="stop")

        with (
            patch("tools.calls.handle_function_call", return_value='{"success":true}') as mock_hfc,
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            agent.client.chat.completions.create.side_effect = [
                stall1, stall2, good_resp, final_resp,
            ]
            result = agent.run_conversation("write the report")

        # Recovered on the 3rd attempt instead of refusing after the 1st.
        mock_hfc.assert_called_once()
        assert result["final_response"] == "Done!"

    def test_zero_byte_tool_args_stub_recovers_within_retries(self, agent):
        """#80498: a stream that dies before a single argument byte arrives
        (name-only tool call) produces a stub with tool_calls=None and
        _dropped_tool_names set — the real shape _build_partial_stream_stub
        returns, distinct from the truncated-JSON stub above (which still
        carries a tool_calls list). Confirms the zero-byte trigger is wired
        end-to-end through the retry loop, not just detected at the
        chat_completion_helpers unit level."""
        from hermes_constants import PARTIAL_STREAM_STUB_ID

        self._setup_agent(agent)
        agent.valid_tool_names.add("write_file")

        stall = _mock_response(content="", finish_reason="length", tool_calls=None)
        stall.id = PARTIAL_STREAM_STUB_ID
        stall._dropped_tool_names = ["write_file"]

        good_tc = _mock_tool_call(
            name="write_file",
            arguments='{"path":"report.md","content":"full content"}',
            call_id="c2",
        )
        good_resp = _mock_response(content="", finish_reason="stop", tool_calls=[good_tc])
        final_resp = _mock_response(content="Done!", finish_reason="stop")

        with (
            patch("tools.calls.handle_function_call", return_value='{"success":true}') as mock_hfc,
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            agent.client.chat.completions.create.side_effect = [
                stall, good_resp, final_resp,
            ]
            result = agent.run_conversation("write the report")

        # The zero-byte stub must trigger a retry, not silently execute
        # write_file with coerced empty arguments (the #80498 regression).
        mock_hfc.assert_called_once()
        assert result["final_response"] == "Done!"


    def test_truncated_tool_json_after_tool_batch_closes_tool_tail(self, agent):
        """finish_reason=tool_calls + truncated args after a real tool must close tool→user."""
        self._setup_agent(agent)
        agent.valid_tool_names.add("write_file")
        good_tc = _mock_tool_call(
            name="write_file",
            arguments='{"path":"ok.md","content":"x"}',
            call_id="c_ok",
        )
        good_resp = _mock_response(
            content="", finish_reason="tool_calls", tool_calls=[good_tc],
        )
        bad_tc = _mock_tool_call(
            name="write_file",
            arguments='{"path":"report.md","content":"partial',
            call_id="c_bad",
        )
        bad_resp = _mock_response(
            content="", finish_reason="tool_calls", tool_calls=[bad_tc],
        )
        agent.client.chat.completions.create.side_effect = [good_resp, bad_resp]

        with (
            patch("tools.calls.handle_function_call", return_value='{"success":true}'),
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("write then truncate")

        assert result.get("partial") is True
        msgs = result.get("messages") or []
        assert msgs[-1].get("role") == "assistant"
        assert any(isinstance(m, dict) and m.get("role") == "tool" for m in msgs)


    def test_kanban_block_called_on_iteration_exhaustion(self, agent, monkeypatch):
        """Regression: kanban worker must signal the dispatcher when its
        iteration budget is exhausted, otherwise the task silently re-runs
        forever without ever tripping the failure_limit circuit breaker
        (issue #23216 / #29747 gap 2).

        As of #29747, the exhaustion path routes through
        ``kanban_db._record_task_failure(outcome="timed_out")`` so the
        ``consecutive_failures`` counter increments and the dispatcher's
        ``failure_limit`` breaker eventually trips. The legacy
        ``kanban_block`` call was replaced because blocked-outcome runs
        bypass the failure counter.
        """
        self._setup_agent(agent)
        agent.max_iterations = 2

        monkeypatch.setenv("HERMES_KANBAN_TASK", "t_test_task_123")

        # Return a tool call for every iteration to exhaust the budget.
        tc = _mock_tool_call(name="web_search", arguments="{}", call_id="c1")
        tool_resp = _mock_response(
            content="", finish_reason="tool_calls", tool_calls=[tc],
        )
        # Final summary response from _handle_max_iterations.
        summary_resp = _mock_response(
            content="Could not finish — budget exhausted.", finish_reason="stop",
        )
        agent.client.chat.completions.create.side_effect = [
            tool_resp, tool_resp, summary_resp,
        ]

        mock_record_failure = MagicMock(return_value=False)
        mock_connect = MagicMock(return_value=MagicMock())

        with (
            patch("tools.calls.handle_function_call", return_value="ok"),
            patch("hermes_cli.kanban_db_dispatch._record_task_failure",
                  mock_record_failure),
            patch("hermes_cli.kanban_db_connect.connect", mock_connect),
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("do the kanban work")

        # The agent should have reported the task as not completed.
        assert result["completed"] is False

        # _record_task_failure should have been called exactly once for
        # the exhaustion event, with outcome="timed_out".
        assert mock_record_failure.call_count == 1, (
            f"Expected exactly 1 _record_task_failure call, "
            f"got {mock_record_failure.call_count}. "
            f"Calls: {mock_record_failure.call_args_list}"
        )
        call = mock_record_failure.call_args_list[0]
        # Positional: (conn, task_id, ...)
        assert call.args[1] == "t_test_task_123"
        assert call.kwargs.get("outcome") == "timed_out"
        assert call.kwargs.get("release_claim") is True
        assert call.kwargs.get("end_run") is True

    def test_no_kanban_block_when_not_in_kanban_mode(self, agent, monkeypatch):
        """The exhaustion bridge must NOT fire when HERMES_KANBAN_TASK
        is unset (non-kanban runs are unaffected by #29747 gap 2)."""
        self._setup_agent(agent)
        agent.max_iterations = 2

        monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)

        tc = _mock_tool_call(name="web_search", arguments="{}", call_id="c1")
        tool_resp = _mock_response(
            content="", finish_reason="tool_calls", tool_calls=[tc],
        )
        summary_resp = _mock_response(
            content="Summary.", finish_reason="stop",
        )
        agent.client.chat.completions.create.side_effect = [
            tool_resp, tool_resp, summary_resp,
        ]

        mock_record_failure = MagicMock(return_value=False)

        with (
            patch("tools.calls.handle_function_call", return_value="ok"),
            patch("hermes_cli.kanban_db_dispatch._record_task_failure",
                  mock_record_failure),
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            agent.run_conversation("do stuff")

        assert mock_record_failure.call_count == 0, (
            "_record_task_failure should not be called outside kanban mode"
        )

    # ── Output-cap retry: safe_out uses provider available_out + request estimate ──

    def test_output_cap_retry_before_generic_retry_exhaustion(self, agent):
        """Provider max-output-cap 400s clamp via the output-cap handler, not
        the generic retry loop ("failed after 3 retries").
        """
        self._setup_agent(agent)
        agent.api_mode = "chat_completions"
        agent.provider = "deepseek"
        agent.base_url = "https://api.deepseek.com/v1"
        agent.model = "deepseek-v4-flash"
        agent.max_tokens = 98_304
        agent.compression_enabled = True
        agent.context_compressor.context_length = 200_000
        agent.context_compressor.should_compress = MagicMock(return_value=False)

        error_msg = (
            "[400]: max_tokens (98304) exceeds model's maximum output tokens "
            "(65536) for model deepseek-v4-flash "
            "(ref: 7735422e-9cb4-4075-a779-dfecb3204a0e)"
        )
        exc = Exception(error_msg)
        exc.status_code = 400
        exc.code = 400

        ok_resp = _mock_response(content="done", finish_reason="stop")
        agent.client.chat.completions.create.side_effect = [exc, ok_resp]

        mock_compress = MagicMock(return_value=(
            [{"role": "user", "content": "hello"}],
            "You are helpful.",
        ))
        with (
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
            patch.object(agent.context_compressor, "update_model"),
            patch.object(agent, "_compress_context", mock_compress),
        ):
            result = agent.run_conversation("hello")

        assert len(agent.client.chat.completions.create.call_args_list) == 2
        second_call = agent.client.chat.completions.create.call_args_list[1].kwargs
        assert result["completed"] is True
        assert second_call["max_tokens"] <= 65_472
        assert agent.context_compressor.context_length == 200_000


    def test_wrapped_output_cap_429_not_consumed_by_eager_fallback(self, agent):
        """With a NON-EMPTY fallback chain, the eager rate-limit fallback must
        NOT consume the wrapped output-cap 429 — the failure is a deterministic
        request-shape problem the clamp fixes in one retry; switching provider
        burns a fallback slot for nothing (#72281 ordering guard).
        """
        self._run_wrapped_429_output_cap(
            agent,
            fallback_chain=[{"provider": "openrouter", "model": "anthropic/claude-sonnet-4"}],
        )

    def _run_wrapped_429_output_cap(self, agent, *, fallback_chain):
        self._setup_agent(agent)
        agent.api_mode = "chat_completions"
        agent.provider = "custom"
        agent.base_url = "http://192.168.1.254:20128/v1"
        agent.model = "deepseekv4flash"
        agent.max_tokens = 98_304
        agent.compression_enabled = True
        agent._fallback_chain = fallback_chain
        agent._fallback_index = 0
        agent.context_compressor.context_length = 200_000
        agent.context_compressor.should_compress = MagicMock(return_value=False)

        error_msg = (
            "Error code: 429 - {'error': {'message': \"[400]: max_tokens "
            "(98304) exceeds model's maximum output tokens (65536) for model "
            "deepseek-v4-flash (ref: 37bde60f-44e7-44e2-b995-4af17fba6d6b)\", "
            "'type': 'rate_limit_error', 'code': 'rate_limit_exceeded'}}"
        )
        exc = Exception(error_msg)
        exc.status_code = 429
        exc.code = "rate_limit_exceeded"

        ok_resp = _mock_response(content="done", finish_reason="stop")
        agent.client.chat.completions.create.side_effect = [exc, ok_resp]

        mock_compress = MagicMock(return_value=(
            [{"role": "user", "content": "hello"}],
            "You are helpful.",
        ))
        with (
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
            patch.object(agent.context_compressor, "update_model"),
            patch.object(agent, "_compress_context", mock_compress),
        ):
            result = agent.run_conversation("hello")

        assert len(agent.client.chat.completions.create.call_args_list) == 2
        second_call = agent.client.chat.completions.create.call_args_list[1].kwargs
        assert result["completed"] is True
        assert second_call["max_tokens"] <= 65_472
        assert agent.context_compressor.context_length == 200_000
        # The clamp, not provider failover, must have recovered: no fallback
        # slot consumed and the model unchanged.
        assert agent._fallback_index == 0
        assert agent.model == "deepseekv4flash"

    def test_output_cap_retry_with_large_api_only_content(self, agent):
        """When a large system prompt makes api_messages huge while persisted
        messages stay tiny, the retry cap must still respect provider
        available_tokens — not blow up to the full context window.
        """
        self._setup_agent(agent)
        agent.api_mode = "chat_completions"
        agent.provider = "openrouter"
        agent.model = "some/model"
        agent.max_tokens = 65_536
        agent.compression_enabled = True
        agent.context_compressor.context_length = 200_000
        agent.context_compressor.should_compress = MagicMock(return_value=False)

        # Huge API-only system prompt; persisted messages are tiny.
        agent._cached_system_prompt = "S" * 796_000

        error_msg = (
            "max_tokens: 65536 > context_window: 200000 "
            "- input_tokens: 199000 = available_tokens: 1000"
        )
        exc = Exception(error_msg)
        exc.status_code = 400
        exc.code = 400

        ok_resp = _mock_response(content="done", finish_reason="stop")
        agent.client.chat.completions.create.side_effect = [exc, ok_resp]

        mock_compress = MagicMock(return_value=(
            [{"role": "user", "content": "hello"}],
            "You are helpful.",
        ))
        with (
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
            patch.object(agent.context_compressor, "update_model"),
            patch.object(agent, "_compress_context", mock_compress),
        ):
            result = agent.run_conversation("hello")

        second_call = agent.client.chat.completions.create.call_args_list[1].kwargs
        assert result["completed"] is True
        # The current branch (messages-only estimate) would send max_tokens
        # near 199927 — this test fails on it.
        assert second_call["max_tokens"] <= 936
        assert agent.context_compressor.context_length == 200_000
        mock_compress.assert_called_once()

    def test_output_cap_retry_triggers_compression_and_recovers(self, agent):
        """Regression for the output-cap death-loop (#55546 / #61761).

        When the provider reports an output-cap error on a near-full context
        window, the retry must NOT just shrink max_tokens by a tiny amount and
        spin forever. It must fire _compress_context() to actually free tokens
        so the session recovers instead of exhausting compression_attempts.

        This locks in the fix: previously the output-cap path set
        restart_with_compressed_messages without ever calling the compressor.
        """
        self._setup_agent(agent)
        agent.api_mode = "chat_completions"
        agent.provider = "openrouter"
        agent.model = "some/model"
        agent.max_tokens = 65_536
        agent.compression_enabled = True
        agent.context_compressor.context_length = 200_000
        # Context is essentially full -> compressor would want to run.
        agent.context_compressor.should_compress = MagicMock(return_value=True)

        error_msg = (
            "max_tokens: 65536 > context_window: 200000 "
            "- input_tokens: 199000 = available_tokens: 1000"
        )
        exc = Exception(error_msg)
        exc.status_code = 400
        exc.code = 400

        ok_resp = _mock_response(content="done", finish_reason="stop")
        agent.client.chat.completions.create.side_effect = [exc, ok_resp]

        # Compress drops the huge history (15 msgs -> 1), freeing tokens.
        mock_compress = MagicMock(return_value=(
            [{"role": "user", "content": "hello"}],
            "You are helpful.",
        ))
        with (
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
            patch.object(agent.context_compressor, "update_model"),
            patch.object(agent, "_compress_context", mock_compress),
        ):
            result = agent.run_conversation("hello")

        # Compression fired exactly once, on the output-cap retry.
        mock_compress.assert_called_once()
        # The compressed messages were re-sent and the call succeeded.
        assert result["completed"] is True
        assert result["final_response"] == "done"
        # The retry honored the reduced max_tokens (available_out - 64).
        second_call = agent.client.chat.completions.create.call_args_list[1].kwargs
        assert second_call["max_tokens"] <= 936
        # LOCK IN THE FIX: the retry must actually SEND the compressed history
        # (the 1-message payload from _compress_context + its new system
        # prompt), not the original multi-message window. Without this, the
        # output-cap retry would call the compressor but re-transmit the same
        # oversized request forever.
        second_messages = second_call.get("messages", [])
        assert second_messages[-1].get("content") == "hello"
        assert len(second_messages) == 2
        assert second_messages[0]["role"] == "system"
        # context_length was NOT mutated by an output-cap error.
        assert agent.context_compressor.context_length == 200_000

    def test_output_cap_retry_compression_no_progress_terminates_bounded(self, agent):
        """Regression: when the compressor cannot reduce the request (zero
        progress AND no images to strip), the output-cap retry must terminate
        via the max-attempts guard instead of spinning forever.

        The compressor is injected to return the input unchanged (same list
        object, no lock-defer — just zero progress), and the provider keeps
        rejecting, so the only correct outcome is a bounded failure that keeps
        the session (an output-cap error is not ``compression_exhausted``), not
        an unbounded loop.
        """
        self._setup_agent(agent)
        agent.api_mode = "chat_completions"
        agent.provider = "openrouter"
        agent.model = "some/model"
        agent.max_tokens = 65_536
        agent.compression_enabled = True
        agent.context_compressor.context_length = 200_000
        agent.context_compressor.should_compress = MagicMock(return_value=True)

        error_msg = (
            "max_tokens: 65536 > context_window: 200000 "
            "- input_tokens: 199000 = available_tokens: 1000"
        )

        def _rejecting(*args, **kwargs):
            exc = Exception(error_msg)
            exc.status_code = 400
            exc.code = 400
            raise exc

        # The provider never recovers (side effect raises on every call).
        agent.client.chat.completions.create.side_effect = _rejecting

        def _no_progress(messages, system_message, **kwargs):
            # Compressor runs but cannot shrink the request: no-op, same list.
            return messages, system_message

        with (
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
            patch.object(agent.context_compressor, "update_model"),
            patch.object(agent, "_compress_context", side_effect=_no_progress),
        ):
            result = agent.run_conversation("hello")

        assert result["completed"] is False
        assert result.get("failed") is True and not result.get("compression_exhausted")
        # Terminated in a bounded number of API calls (default max attempts=3
        # => ~4 create calls), NOT an unbounded retry loop.
        assert agent.client.chat.completions.create.call_count <= 6


class TestHookPayloadSanitizesSimpleNamespace:
    """Regression: ``_hook_jsonable`` referenced ``SimpleNamespace`` without
    importing it, so sanitizing any hook payload that contained one raised
    ``NameError: name 'SimpleNamespace' is not defined``.

    The non-OpenAI providers (Bedrock, Codex responses, the auxiliary client,
    and the chat-completion stream stub) build their response / message /
    tool_call objects as ``types.SimpleNamespace`` — see
    ``agent/bedrock_adapter.py``, ``agent/codex_responses_adapter.py``, and
    ``agent/auxiliary_client.py``. Those raw objects are handed straight to
    ``_api_response_payload_for_hook`` for the ``post_api_request`` hook, so the
    crash silently killed observability hooks for every one of those providers
    (the call sites swallow the exception with ``except Exception: pass``).
    """

    def test_api_response_payload_for_hook_normalizes_simplenamespace_tool_calls(self, agent):
        # Shape mirrors agent/bedrock_adapter.py::normalize_converse_response and
        # agent/codex_responses_adapter.py — raw SDK objects are SimpleNamespace.
        tool_call = SimpleNamespace(
            id="call_1",
            type="function",
            function=SimpleNamespace(name="web_search", arguments='{"q": "hi"}'),
        )
        assistant_message = SimpleNamespace(
            role="assistant",
            content="",
            tool_calls=[tool_call],
        )
        response = SimpleNamespace(model="anthropic.claude-3", usage=None)

        payload = agent._api_response_payload_for_hook(
            response, assistant_message, finish_reason="tool_calls"
        )

        assert payload["model"] == "anthropic.claude-3"
        assert payload["finish_reason"] == "tool_calls"
        normalized_call = payload["assistant_message"]["tool_calls"][0]
        assert normalized_call["id"] == "call_1"
        assert normalized_call["function"]["name"] == "web_search"


class TestRetryExhaustion:
    """Regression: retry_count > max_retries was dead code (off-by-one).

    When retries were exhausted the condition never triggered, causing
    the loop to exit and fall through to response.choices[0] on an
    invalid response, raising IndexError.
    """

    def _setup_agent(self, agent):
        agent._cached_system_prompt = "You are helpful."
        agent._use_prompt_caching = False
        agent.compression_enabled = False
        agent.save_trajectories = False

    @staticmethod
    def _make_fast_time_mock():
        """Return a mock time module where sleep loops exit instantly."""
        mock_time = MagicMock()
        _t = [1000.0]

        def _advancing_time():
            _t[0] += 500.0  # jump 500s per call so sleep_end is always in the past
            return _t[0]

        mock_time.time.side_effect = _advancing_time
        mock_time.sleep = MagicMock()  # no-op
        mock_time.monotonic.return_value = 12345.0
        return mock_time

    @pytest.mark.parametrize("metered", [False, True])
    def test_invalid_response_returns_error_not_crash(self, agent, metered):
        """Exhausted retries on invalid (empty choices) response must not IndexError."""
        self._setup_agent(agent)
        # Return response with empty choices every time
        bad_resp = SimpleNamespace(
            choices=[],
            model="test/model",
            usage=SimpleNamespace(prompt_tokens=41, completion_tokens=7, total_tokens=48) if metered else None,
        )
        agent.client.chat.completions.create.return_value = bad_resp
        # The conversation loop was extracted out of run_agent.py; the retry
        # paths import jittered_backoff lazily from agent.retry_utils — patch
        # all of them so the retry waits don't burn 18+ seconds of real wall-clock time here.
        from agent import conversation_loop as _conv_loop
        from agent import retry_utils as _retry_utils
        with (
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
            patch.object(_conv_loop, "time", self._make_fast_time_mock()),
            patch.object(_retry_utils, "jittered_backoff", lambda *a, **k: 0.0),
        ):
            result = agent.run_conversation("hello")
        assert result.get("completed") is False, (
            f"Expected completed=False, got: {result}"
        )
        assert result.get("failed") is True
        assert "error" in result
        assert result["failure_reason"] == "invalid_response"
        assert result["failure_retryable"] is True
        attempts = agent.client.chat.completions.create.call_count
        assert attempts > 0
        assert agent.session_api_calls == (attempts if metered else 0)
        assert agent.session_input_tokens == (41 * attempts if metered else 0)
        assert agent.session_output_tokens == (7 * attempts if metered else 0)
        assert agent._usage_anchor is None

    @pytest.mark.parametrize(
        "blank,extra",
        [
            ("", {}),
            (" \n\t ", {}),
            ("", {"reasoning_content": ""}),
            ("", {"reasoning": " \n"}),
            ("", {"extra_content": {}}),
        ],
    )
    def test_blank_stop_retry_is_billed_but_never_anchors(self, agent, blank, extra):
        """A blank ``stop`` (including empty provider metadata) goes to the empty-response retry:
        its usage is booked, but its prompt never becomes the context anchor the retry reads."""
        self._setup_agent(agent)
        blank_reply = _mock_response(
            content=blank,
            usage={"prompt_tokens": 9999, "completion_tokens": 3, "total_tokens": 10002},
        )
        if extra:
            blank_reply.choices[0].message.model_extra = dict(extra)
            for key, val in extra.items():
                setattr(blank_reply.choices[0].message, key, val)
        replies = iter([
            blank_reply,
            _mock_response(content="Done.", usage={"prompt_tokens": 120, "completion_tokens": 5, "total_tokens": 125}),
        ])
        anchors_at_request = []

        def create(**kwargs):
            anchors_at_request.append(getattr(agent, "_usage_anchor", None))
            return next(replies)

        agent.client.chat.completions.create.side_effect = create
        with (
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("hello")
        assert result["final_response"] == "Done."
        assert anchors_at_request == [None, None]
        assert agent.session_api_calls == 2
        assert agent.session_output_tokens == 8
        assert agent._usage_anchor is not None
        assert agent._usage_anchor["prompt_tokens"] == 120

    def test_invalid_response_retry_completes_one_logical_call(self, agent):
        self._setup_agent(agent)
        agent.client.chat.completions.create.side_effect = [
            SimpleNamespace(choices=[], model="test/model", usage=None),
            _mock_response(content="recovered"),
        ]
        relay_attempts = []
        logical_completions = []

        def execute(request, callback, **kwargs):
            relay_attempts.append(kwargs)
            return callback(request)

        from agent import conversation_loop as _conv_loop
        from agent import retry_utils as _retry_utils

        with (
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
            patch.object(_conv_loop, "time", self._make_fast_time_mock()),
            patch.object(_retry_utils, "jittered_backoff", lambda *a, **k: 0.0),
            patch("agent.relay_llm.execute", side_effect=execute),
            patch(
                "agent.relay_llm.complete_logical_call",
                side_effect=lambda request_id, *, outcome: logical_completions.append(
                    (request_id, outcome)
                ),
            ),
        ):
            result = agent.run_conversation("hello")

        assert result["completed"] is True
        assert len(relay_attempts) == 2
        assert all(
            attempt["defer_logical_completion"] is True
            for attempt in relay_attempts
        )
        request_ids = {
            attempt["metadata"]["api_request_id"] for attempt in relay_attempts
        }
        assert len(request_ids) == 1
        assert logical_completions == [(request_ids.pop(), "success")]

    @pytest.mark.parametrize("last_part", ["3. Researchers described", None], ids=["cut mid-text", "nothing more"])
    def test_refused_text_includes_the_parts_an_output_limit_split_off(self, agent, last_part):
        """A long answer cut by the output limit, then stopped by the filter, keeps its earlier part."""
        self._setup_agent(agent)
        agent.client.chat.completions.create.side_effect = [
            _mock_response(content="1. Vendor A. 2. Vendor B. ", finish_reason="length"),
            _mock_response(content=last_part, finish_reason="content_filter"),
        ]
        with (
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("write the digest")
        assert result["failure_reason"] == "content_policy_blocked"
        assert result["refused_text"] == f"1. Vendor A. 2. Vendor B. {last_part or ''}".strip()

    def test_content_filter_refusal_surfaced_not_retried(self, agent):
        """A model refusal must be surfaced immediately, NOT laundered into
        the empty-response retry loop and reported as "rate limited" / "no
        content after retries".

        Regression: running a Claude refusal through an OpenAI-compatible
        portal (Nous Portal fronting Anthropic) returns ``message.refusal``
        with empty content. The transport now promotes that to a
        ``content_filter`` finish reason and the loop surfaces it as a terminal
        ``content_policy_blocked`` result instead of retrying a deterministic
        refusal three times.
        """
        self._setup_agent(agent)
        refusal_resp = SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(
                    content=None, tool_calls=None, reasoning=None,
                    reasoning_content=None, refusal="I won't help with that.",
                ),
                finish_reason="stop",
            )],
            model="test/model",
            usage=None,
            id="resp_1",
        )
        agent.client.chat.completions.create.return_value = refusal_resp
        with (
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("please do something disallowed")
        assert result.get("completed") is False
        assert result.get("failed") is True
        assert "content_policy_blocked" in result.get("error", "")
        # The model's refusal text is surfaced to the user, not swallowed.
        assert "I won't help with that." in (result.get("final_response") or "")
        assert result["refused_text"] == ""  # an explanation, not an unfinished answer
        # Crucial regression guard: a deterministic refusal is NOT retried —
        # exactly one API call, no empty-response retry loop.
        assert agent.client.chat.completions.create.call_count == 1


    def test_build_api_kwargs_error_no_unbound_local(self, agent):
        """When _build_api_kwargs raises, except handler must not crash with UnboundLocalError.

        Regression: _dump_api_request_debug(api_kwargs, ...) in the except block
        referenced api_kwargs before it was assigned when _build_api_kwargs threw.
        """
        self._setup_agent(agent)
        with (
            patch.object(agent, "_build_api_kwargs", side_effect=ValueError("bad messages")),
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("hello")
        # Must surface the real error, not UnboundLocalError
        assert result.get("completed") is False
        assert result.get("failed") is True
        assert "error" in result
        assert "UnboundLocalError" not in result.get("error", "")
        assert "bad messages" in result["error"]


# ---------------------------------------------------------------------------
# Conversation history mutation
# ---------------------------------------------------------------------------


class TestConversationHistoryNotMutated:
    """run_conversation must not mutate the caller's conversation_history list."""

    def test_caller_list_unchanged_after_run(self, agent):
        """Passing conversation_history should not modify the original list."""
        history = [
            {"role": "user", "content": "previous question"},
            {"role": "assistant", "content": "previous answer"},
        ]
        original_len = len(history)

        resp = _mock_response(content="new answer", finish_reason="stop")
        agent.client.chat.completions.create.return_value = resp

        with (
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation(
                "new question", conversation_history=history
            )

        # Caller's list must be untouched
        assert len(history) == original_len, (
            f"conversation_history was mutated: expected {original_len} items, got {len(history)}"
        )
        # Result should have more messages than the original history
        assert len(result["messages"]) > original_len


# ---------------------------------------------------------------------------
# _max_tokens_param consistency
# ---------------------------------------------------------------------------


class TestNousCredentialRefresh:
    """Verify Nous credential refresh rebuilds the runtime client."""

    def test_try_refresh_nous_client_credentials_rebuilds_client(
        self, agent, monkeypatch
    ):
        agent.provider = "nous"
        agent.api_mode = "chat_completions"

        closed = {"value": False}
        retired = {"value": False}
        rebuilt = {"kwargs": None}
        captured = {}

        class _ExistingClient:
            def close(self):
                closed["value"] = True

        class _RebuiltClient:
            pass

        def _fake_resolve(**kwargs):
            captured.update(kwargs)
            return {
                "api_key": "new-nous-key",
                "base_url": "https://inference-api.nousresearch.com/v1",
            }

        def _fake_openai(**kwargs):
            rebuilt["kwargs"] = kwargs
            return _RebuiltClient()

        monkeypatch.setattr(
            "hermes_cli.auth.resolve_nous_runtime_credentials", _fake_resolve
        )

        existing = _ExistingClient()
        agent.client = existing

        _orig_retire = agent._retire_shared_openai_client

        def _spy_retire(client, *, reason):
            if client is existing:
                retired["value"] = True
            return _orig_retire(client, reason=reason)

        monkeypatch.setattr(agent, "_retire_shared_openai_client", _spy_retire)

        with patch("agent.process_bootstrap.OpenAI", side_effect=_fake_openai):
            ok = agent._try_refresh_nous_client_credentials(force=True)

        assert ok is True
        # #70773: the replaced shared client is RETIRED (sockets shutdown,
        # FD release deferred to GC), never hard-closed from the refreshing
        # thread — close() releasing pool FDs cross-thread was the
        # TLS-FD→SQLite corruption vector.
        assert retired["value"] is True
        assert closed["value"] is False
        assert captured["force_refresh"] is True
        assert rebuilt["kwargs"]["api_key"] == "new-nous-key"
        assert (
            rebuilt["kwargs"]["base_url"] == "https://inference-api.nousresearch.com/v1"
        )
        assert "default_headers" not in rebuilt["kwargs"]
        assert isinstance(agent.client, _RebuiltClient)

    def test_try_refresh_nous_client_credentials_rebuilds_anthropic_client(
        self, agent, monkeypatch
    ):
        """Portal anthropic/* sessions hold an Anthropic client, not OpenAI.

        A 401 on the Messages wire must refresh the invoke JWT into
        ``_anthropic_api_key`` / ``_anthropic_base_url`` and rebuild that
        client — swapping only ``agent.client`` would leave the turn stuck
        on the expired Bearer token.
        """
        agent.provider = "nous"
        agent.api_mode = "anthropic_messages"
        agent.model = "anthropic/claude-opus-4.8"
        agent.api_key = "stale-nous-key"
        agent.base_url = "https://inference-api.nousresearch.com/v1"
        agent._anthropic_api_key = "stale-nous-key"
        agent._anthropic_base_url = "https://inference-api.nousresearch.com/v1"
        agent._client_kwargs = {}
        agent.client = None

        captured = {}
        rebuild_calls = {"count": 0}

        class _RebuiltAnthropic:
            pass

        def _fake_resolve(**kwargs):
            captured.update(kwargs)
            return {
                "api_key": "fresh-portal-jwt",
                "base_url": "https://inference-api.nousresearch.com/v1",
            }

        def _fake_rebuild():
            rebuild_calls["count"] += 1
            agent._anthropic_client = _RebuiltAnthropic()

        monkeypatch.setattr(
            "hermes_cli.auth.resolve_nous_runtime_credentials", _fake_resolve
        )
        monkeypatch.setattr(agent, "_rebuild_anthropic_client", _fake_rebuild)
        monkeypatch.setattr(
            agent,
            "_replace_primary_openai_client",
            MagicMock(side_effect=AssertionError("OpenAI client must not be rebuilt")),
        )

        ok = agent._try_refresh_nous_client_credentials(force=True)

        assert ok is True
        assert captured["force_refresh"] is True
        assert agent.api_key == "fresh-portal-jwt"
        assert agent.base_url == "https://inference-api.nousresearch.com/v1"
        assert agent._anthropic_api_key == "fresh-portal-jwt"
        assert agent._anthropic_base_url == (
            "https://inference-api.nousresearch.com/v1"
        )
        assert rebuild_calls["count"] == 1
        assert isinstance(agent._anthropic_client, _RebuiltAnthropic)
        assert agent.client is None
        agent._replace_primary_openai_client.assert_not_called()


class TestCredentialPoolRecovery:
    def test_recover_with_pool_rotates_on_402(self, agent):
        current = SimpleNamespace(label="primary")
        next_entry = SimpleNamespace(label="secondary")

        class _Pool:
            def current(self):
                return current

            def mark_exhausted_and_rotate(
                self,
                *,
                status_code,
                error_context=None,
                api_key_hint=None,
                failure_reason=None,
            ):
                assert status_code == 402
                assert error_context is None
                assert api_key_hint == agent.api_key
                assert failure_reason == "billing"
                return next_entry

        agent._credential_pool = _Pool()
        agent._swap_credential = MagicMock()

        recovered, retry_same = agent._recover_with_credential_pool(
            status_code=402,
            has_retried_429=False,
        )

        assert recovered is True
        assert retry_same is False
        agent._swap_credential.assert_called_once_with(next_entry)


    def test_recover_with_pool_retries_first_429_then_rotates(self, agent):
        next_entry = SimpleNamespace(label="secondary")

        class _Pool:
            def current(self):
                return SimpleNamespace(label="primary")

            def entries(self):
                return []

            def mark_exhausted_and_rotate(
                self, *, status_code, error_context=None, api_key_hint=None,
                failure_reason=None,
            ):
                assert status_code == 429
                assert error_context is None
                assert api_key_hint == agent.api_key
                assert failure_reason == "rate_limit"
                return next_entry

        agent._credential_pool = _Pool()
        agent._swap_credential = MagicMock()

        recovered, retry_same = agent._recover_with_credential_pool(
            status_code=429,
            has_retried_429=False,
        )
        assert recovered is False
        assert retry_same is True
        agent._swap_credential.assert_not_called()

        recovered, retry_same = agent._recover_with_credential_pool(
            status_code=429,
            has_retried_429=True,
        )
        assert recovered is True
        assert retry_same is False
        agent._swap_credential.assert_called_once_with(next_entry)


    def test_extract_api_error_context_uses_reset_timestamp_and_reason(self, agent):
        response = SimpleNamespace(headers={})
        error = SimpleNamespace(
            body={
                "error": {
                    "code": "device_code_exhausted",
                    "message": "Weekly credits exhausted.",
                    "resets_at": "2026-04-12T10:30:00Z",
                }
            },
            response=response,
        )

        context = agent._extract_api_error_context(error)

        assert context["reason"] == "device_code_exhausted"
        assert context["message"] == "Weekly credits exhausted."
        assert context["reset_at"] == "2026-04-12T10:30:00Z"

    def test_extract_api_error_context_uses_type_as_reason(self, agent):
        error = SimpleNamespace(
            body={
                "error": {
                    "type": "usage_limit_reached",
                    "message": "The usage limit has been reached",
                }
            },
            response=SimpleNamespace(headers={}),
        )

        context = agent._extract_api_error_context(error)

        assert context["reason"] == "usage_limit_reached"
        assert context["message"] == "The usage limit has been reached"

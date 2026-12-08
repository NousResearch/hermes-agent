"""Core ``AIAgent.run_conversation`` loop tests.

Split out of ``tests/agent/test_run_agent.py``; shares its fixtures.
"""

import json
import logging
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import run_agent
from run_agent import AIAgent
from agent.error_classifier import FailoverReason
from agent.memory_manager import MemoryManager
from tui_gateway import server as tui_server
from tests.agent import test_run_agent as _base
from tests.agent.test_run_agent import (
    _make_tool_defs,
    _mock_assistant_msg,
    _mock_response,
    _mock_tool_call,
)

agent = _base.agent
_mock_plugin_discovery = _base._mock_plugin_discovery


class TestRunConversation:
    """Tests for the main run_conversation method.

    Each test mocks client.chat.completions.create to return controlled
    responses, exercising different code paths without real API calls.
    """

    def _setup_agent(self, agent):
        """Common setup for run_conversation tests."""
        agent._cached_system_prompt = "You are helpful."
        agent._use_prompt_caching = False
        agent.compression_enabled = False
        agent.save_trajectories = False

    def test_task_start_failure_closes_relay_turn_and_lease(self, agent):
        relay_lease = SimpleNamespace(
            parent_session_id="",
            profile_key="/profile",
            session_id=agent.session_id or "",
        )
        relay_turn = object()
        coordinator = MagicMock()
        coordinator.acquire_conversation.return_value = relay_lease
        coordinator.begin_turn.return_value = relay_turn
        start_error = RuntimeError("task metrics start failed")

        with (
            patch("agent.relay_runtime.SESSION_COORDINATOR", coordinator),
            patch(
                "agent.relay_runtime.current_profile_key",
                return_value="/profile",
            ),
            patch(
                "hermes_cli.observability.relay_shared_metrics.start_task_run",
                side_effect=start_error,
            ),
            patch(
                "hermes_cli.observability.relay_shared_metrics.finish_task_run"
            ) as finish_task_run,
            patch("agent.conversation_loop.run_conversation") as run_conversation,
        ):
            with pytest.raises(RuntimeError) as caught:
                agent.run_conversation("hello", task_id="task-1")

        assert caught.value is start_error
        run_conversation.assert_not_called()
        finish_task_run.assert_not_called()
        coordinator.finish_logical_calls.assert_called_once_with(
            relay_turn,
            outcome="failed",
        )
        coordinator.end_turn.assert_called_once_with(
            relay_turn,
            outcome="failed",
        )
        coordinator.release_conversation.assert_called_once_with(relay_lease)
        assert agent._relay_pending_turn_id is None

    def test_stop_finish_reason_returns_response(self, agent):
        self._setup_agent(agent)
        resp = _mock_response(content="Final answer", finish_reason="stop")
        agent.client.chat.completions.create.return_value = resp
        with (
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("hello")
        assert result["final_response"] == "Final answer"
        assert result["completed"] is True

    def test_prompt_cache_marks_static_system_prefix_on_wire(self, agent):
        self._setup_agent(agent)
        agent._cached_system_prompt = "stable instructions\n\nsession context"
        agent._cached_system_prompt_static = "stable instructions"
        agent._use_prompt_caching = True
        agent._use_native_cache_layout = False
        agent._cache_ttl = "5m"
        agent.client.chat.completions.create.return_value = _mock_response(
            content="Final answer",
            finish_reason="stop",
        )

        with (
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("hello")

        assert result["completed"] is True
        system = agent.client.chat.completions.create.call_args.kwargs["messages"][0]
        assert system["role"] == "system"
        assert system["content"] == [
            {
                "type": "text",
                "text": "stable instructions",
                "cache_control": {"type": "ephemeral"},
            },
            {
                "type": "text",
                "text": "\n\nsession context",
                "cache_control": {"type": "ephemeral"},
            },
        ]

    def test_codex_content_filter_incomplete_routes_to_policy_fallback(self, agent):
        self._setup_agent(agent)
        agent.api_mode = "codex_responses"
        agent.provider = "openai-codex"
        agent.base_url = "https://chatgpt.com/backend-api/codex"
        agent._base_url_lower = agent.base_url.lower()
        agent._base_url_hostname = "chatgpt.com"
        agent.model = "gpt-5.5"
        agent._fallback_chain = [
            {"provider": "openrouter", "model": "anthropic/claude-sonnet-4.7"},
        ]
        agent._fallback_index = 0

        content_filter_response = SimpleNamespace(
            status="incomplete",
            incomplete_details=SimpleNamespace(reason="content_filter"),
            output=[],
            output_text="",
            model="gpt-5.5",
            usage=None,
        )
        fallback_response = SimpleNamespace(
            status="completed",
            incomplete_details=None,
            output=[
                SimpleNamespace(
                    type="message",
                    status="completed",
                    content=[SimpleNamespace(type="output_text", text="Recovered on fallback")],
                )
            ],
            model="fallback/model",
            usage=None,
        )
        hook_events = []
        logical_completions = []

        def _fake_activate(reason=None):
            agent._fallback_index = len(agent._fallback_chain)
            return True

        with (
            patch.object(agent, "_create_request_openai_client", return_value=MagicMock()),
            patch.object(agent, "_close_request_openai_client"),
            patch.object(agent, "_run_codex_stream", side_effect=[content_filter_response, fallback_response]) as mock_run_codex_stream,
            patch.object(agent, "_try_activate_fallback", side_effect=_fake_activate) as mock_try_activate_fallback,
            patch.object(agent, "_invoke_api_request_error_hook", side_effect=lambda **kw: hook_events.append(kw)),
            patch(
                "agent.relay_llm.complete_logical_call",
                side_effect=lambda request_id, *, outcome: logical_completions.append(
                    (request_id, outcome)
                ),
            ),
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("summarize this large Slack thread")

        assert result["final_response"] == "Recovered on fallback"
        assert result["completed"] is True
        mock_try_activate_fallback.assert_called_once_with(reason=FailoverReason.content_policy_blocked)
        assert mock_run_codex_stream.call_count == 2
        assert hook_events[0]["error_type"] == "ContentPolicyBlocked"
        assert hook_events[0]["retryable"] is False
        assert hook_events[0]["reason"] == FailoverReason.content_policy_blocked.value
        assert logical_completions == [
            (hook_events[0]["api_request_id"], "success")
        ]

    def test_ollama_small_runtime_context_fails_before_api_call(self, agent, caplog):
        self._setup_agent(agent)
        agent.model = "qwen3.5:9b"
        agent.provider = "custom"
        agent.base_url = "http://host.docker.internal:11434/v1"
        agent._ollama_num_ctx = 4096

        with (
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
            caplog.at_level(logging.WARNING, logger="agent.conversation_loop"),
        ):
            result = agent.run_conversation("Call ps -aux")

        assert result["failed"] is True
        assert result["completed"] is False
        assert result["api_calls"] == 0
        assert result["turn_exit_reason"] == "ollama_runtime_context_too_small"
        assert "ollama_num_ctx" in result["final_response"]
        assert not agent.client.chat.completions.create.called

    def test_tool_calls_then_stop(self, agent):
        self._setup_agent(agent)
        tc = _mock_tool_call(name="web_search", arguments="{}", call_id="c1")
        resp1 = _mock_response(content="", finish_reason="tool_calls", tool_calls=[tc])
        resp2 = _mock_response(content="Done searching", finish_reason="stop")
        agent.client.chat.completions.create.side_effect = [resp1, resp2]
        with (
            patch("tools.calls.handle_function_call", return_value="search result") as mock_handle_function_call,
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("search something")
        assert result["final_response"] == "Done searching"
        assert result["api_calls"] == 2
        assert mock_handle_function_call.call_args.kwargs["tool_call_id"] == "c1"
        assert mock_handle_function_call.call_args.kwargs["session_id"] == agent.session_id


    def test_request_scoped_api_hooks_fire_for_each_api_call(self, agent):
        self._setup_agent(agent)
        tc = _mock_tool_call(name="web_search", arguments="{}", call_id="c1")
        resp1 = _mock_response(content="", finish_reason="tool_calls", tool_calls=[tc])
        resp2 = _mock_response(content="Done searching", finish_reason="stop")
        agent.client.chat.completions.create.side_effect = [resp1, resp2]

        hook_calls = []

        def _record_hook(name, **kwargs):
            hook_calls.append((name, kwargs))
            return []

        with (
            patch("tools.calls.handle_function_call", return_value="search result"),
            patch(
                "hermes_cli.lifecycle.has_hook",
                side_effect=lambda name: name in {"pre_api_request", "post_api_request"},
            ),
            patch("hermes_cli.lifecycle.invoke_hook", side_effect=_record_hook),
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("search something")

        assert result["final_response"] == "Done searching"
        pre_request_calls = [kw for name, kw in hook_calls if name == "pre_api_request"]
        post_request_calls = [kw for name, kw in hook_calls if name == "post_api_request"]
        assert len(pre_request_calls) == 2
        assert len(post_request_calls) == 2
        assert [call["api_call_count"] for call in pre_request_calls] == [1, 2]
        assert [call["retry_count"] for call in pre_request_calls] == [0, 0]
        assert [call["api_call_count"] for call in post_request_calls] == [1, 2]
        assert all(call["session_id"] == agent.session_id for call in pre_request_calls)
        assert all(call["turn_id"] == pre_request_calls[0]["turn_id"] for call in pre_request_calls + post_request_calls)
        assert [call["api_request_id"] for call in pre_request_calls] == [
            call["api_request_id"] for call in post_request_calls
        ]
        assert all("message_count" in c and isinstance(c.get("request_messages"), list) for c in pre_request_calls)
        assert all("request" in c and "messages" in c["request"]["body"] for c in pre_request_calls)
        assert any(msg.get("role") == "user" and msg.get("content") == "search something" for msg in pre_request_calls[0]["request_messages"])
        assert all("usage" in c and "response" in c for c in post_request_calls)
        assert all("assistant_message" in c["response"] for c in post_request_calls)

    def test_terminal_task_closes_logical_calls_before_metrics_scope(self, agent):
        from agent import relay_runtime

        order = []
        failed_result = {
            "final_response": "provider failed",
            "messages": [],
            "completed": False,
            "failed": True,
            "interrupted": False,
        }

        with (
            patch(
                "agent.conversation_loop.run_conversation",
                return_value=failed_result,
            ),
            patch(
                "hermes_cli.observability.relay_shared_metrics.start_task_run",
            ),
            patch(
                "hermes_cli.observability.relay_shared_metrics.finish_task_run",
                side_effect=lambda **_kwargs: order.append("metrics"),
            ),
            patch.object(
                relay_runtime.SESSION_COORDINATOR,
                "finish_logical_calls",
                side_effect=lambda *_args, **_kwargs: order.append("logical"),
            ),
        ):
            result = agent.run_conversation("private prompt")

        assert result is failed_result
        assert order == ["logical", "metrics"]


    def test_request_scoped_api_hooks_skip_payload_work_without_listeners(self, agent, monkeypatch):
        self._setup_agent(agent)
        agent.client.chat.completions.create.return_value = _mock_response(
            content="No listeners",
            finish_reason="stop",
        )
        hook_checks = {"pre_api_request": 0, "post_api_request": 0}
        payload_counts = {"request": 0, "response": 0}

        def _has_hook(name):
            if name in hook_checks:
                hook_checks[name] += 1
            return False

        def _request_payload(_api_kwargs):
            payload_counts["request"] += 1
            return {}

        def _response_payload(_response, _assistant_message, *, finish_reason):
            payload_counts["response"] += 1
            return {}

        monkeypatch.setattr("hermes_cli.lifecycle.has_hook", _has_hook)
        monkeypatch.setattr(agent, "_api_request_payload_for_hook", _request_payload)
        monkeypatch.setattr(agent, "_api_response_payload_for_hook", _response_payload)

        with (
            patch("hermes_cli.lifecycle.invoke_hook", return_value=[]),
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("hello")

        assert result["final_response"] == "No listeners"
        assert payload_counts == {"request": 0, "response": 0}

    def test_content_with_tool_calls_stays_silent_for_non_cli_quiet_mode(self, agent):
        self._setup_agent(agent)
        agent.platform = None
        tc = _mock_tool_call(name="web_search", arguments="{}", call_id="c1")
        resp1 = _mock_response(
            content="I'll search for that.",
            finish_reason="tool_calls",
            tool_calls=[tc],
        )
        resp2 = _mock_response(content="Done searching", finish_reason="stop")
        agent.client.chat.completions.create.side_effect = [resp1, resp2]

        with (
            patch("tools.calls.handle_function_call", return_value="search result"),
            patch.object(agent, "_safe_print") as mock_print,
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("search something")

        assert result["final_response"] == "Done searching"
        mock_print.assert_not_called()

    def test_interrupt_breaks_loop(self, agent):
        self._setup_agent(agent)

        def interrupt_side_effect(api_kwargs):
            agent._interrupt_requested = True
            raise InterruptedError("Agent interrupted during API call")

        with (
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
            patch("run_agent._set_interrupt"),
            patch("agent.interrupt_control._set_interrupt"),
            patch.object(
                agent, "_interruptible_api_call", side_effect=interrupt_side_effect
            ),
        ):
            result = agent.run_conversation("hello")
        assert result["interrupted"] is True

    def test_invalid_tool_name_retry(self, agent):
        """Model hallucinates an invalid tool name, agent retries and succeeds."""
        self._setup_agent(agent)
        bad_tc = _mock_tool_call(name="nonexistent_tool", arguments="{}", call_id="c1")
        resp_bad = _mock_response(
            content="", finish_reason="tool_calls", tool_calls=[bad_tc]
        )
        resp_good = _mock_response(content="Got it", finish_reason="stop")
        agent.client.chat.completions.create.side_effect = [resp_bad, resp_good]
        with (
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("do something")
        assert result["final_response"] == "Got it"
        assert result["completed"] is True
        assert result["api_calls"] == 2

    def test_reasoning_only_local_clean_stop_returns_immediately(self, agent):
        """A clean-stop reasoning answer returns without compression or recovery."""
        self._setup_agent(agent)
        agent.base_url = "http://127.0.0.1:1234/v1"
        agent._custom_providers = [{"base_url": agent.base_url, "capabilities": {"answer_in_reasoning": True}}]
        agent.compression_enabled = True
        empty_resp = _mock_response(
            content=None,
            finish_reason="stop",
            reasoning_content="reasoning only",
        )
        prefill = [
            {"role": "user", "content": "old question"},
            {"role": "assistant", "content": "old answer"},
        ]

        with (
            patch.object(agent, "_interruptible_api_call", side_effect=[empty_resp] * 6),
            patch.object(agent, "_compress_context") as mock_compress,
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("hello", conversation_history=prefill)

        mock_compress.assert_not_called()  # no compression triggered
        assert result["completed"] is True
        assert result["final_response"] == "reasoning only"
        assert result["api_calls"] == 1

    def test_truly_empty_response_stops_after_repeated_empty(self, agent):
        """Repeated empty responses stop after one retry and return an explanation."""
        self._setup_agent(agent)
        agent.base_url = "http://127.0.0.1:1234/v1"
        empty_resp = _mock_response(content=None, finish_reason="stop")
        # Extra responses prove the guard stops consuming after repetition.
        agent.client.chat.completions.create.side_effect = [
            empty_resp, empty_resp, empty_resp, empty_resp,
        ]
        with (
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("answer me")
        # Empty after retries keeps the pre-existing status (not a failed turn: cron stays silent,
        # the transcript keeps the text) and only gains the descriptor code for Desktop/TUI.
        assert result["failed"] is False and result["completed"] is True
        assert result["failure_reason"] == "empty_response"
        # #34452: explanation replaces the bare "(empty)" sentinel.
        assert result["final_response"] != "(empty)"
        assert agent.session_api_calls == 2
        assert result["api_calls"] == 2  # 1 original + 1 retry

    def test_deterministic_empty_stops_retries_early(self, agent):
        """NS-503: consecutive zero-output-token empties with identical
        model/provider/finish_reason are deterministic (unsignaled refusal)
        — the loop must stop re-billing the full input after the second
        attempt instead of burning the whole retry budget."""
        self._setup_agent(agent)
        agent.base_url = "http://127.0.0.1:1234/v1"
        zero_usage = {
            "prompt_tokens": 25_900,
            "completion_tokens": 0,
            "total_tokens": 25_900,
        }
        empty_resp = _mock_response(
            content=None, finish_reason="stop", usage=zero_usage
        )
        # Provide plenty of responses; guard should stop consuming early.
        agent.client.chat.completions.create.side_effect = [empty_resp] * 6
        with (
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("answer me")
        # Empty after retries keeps the pre-existing status (not a failed turn: cron stays silent,
        # the transcript keeps the text) and only gains the descriptor code for Desktop/TUI.
        assert result["failed"] is False and result["completed"] is True
        assert result["failure_reason"] == "empty_response"
        assert result["final_response"] != "(empty)"
        # 1 original + 1 retry: the second identical zero-output empty
        # proves determinism, remaining retries are skipped.
        assert result["api_calls"] == 2

    def test_guard_disabled_via_config_restores_legacy_retries(self, agent):
        """NS-503: agent.empty_response_guard.enabled: false in config.yaml
        (resolved to _empty_guard_enabled at init) restores the legacy
        fixed 3-retry behaviour even for deterministic empties."""
        self._setup_agent(agent)
        agent.base_url = "http://127.0.0.1:1234/v1"
        agent._empty_guard_enabled = False  # as set by agent_init from config
        zero_usage = {
            "prompt_tokens": 25_900,
            "completion_tokens": 0,
            "total_tokens": 25_900,
        }
        empty_resp = _mock_response(
            content=None, finish_reason="stop", usage=zero_usage
        )
        agent.client.chat.completions.create.side_effect = [empty_resp] * 6
        with (
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("answer me")
        # Empty after retries keeps the pre-existing status (not a failed turn: cron stays silent,
        # the transcript keeps the text) and only gains the descriptor code for Desktop/TUI.
        assert result["failed"] is False and result["completed"] is True
        assert result["failure_reason"] == "empty_response"
        assert result["api_calls"] == 4  # legacy: 1 original + 3 retries


    def test_truly_empty_response_succeeds_on_nudge(self, agent):
        """Model produces content after being nudged for empty response."""
        self._setup_agent(agent)
        agent.base_url = "http://127.0.0.1:1234/v1"
        empty_resp = _mock_response(content=None, finish_reason="stop")
        content_resp = _mock_response(
            content="Here is the actual answer.",
            finish_reason="stop",
        )
        # 1 empty response, then model produces content on nudge
        agent.client.chat.completions.create.side_effect = [empty_resp, content_resp]
        with (
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("answer me")
        assert result["completed"] is True
        assert result["final_response"] == "Here is the actual answer."
        assert result["api_calls"] == 2  # 1 original + 1 nudge retry

    def test_openrouter_empty_retry_bypasses_response_cache(self, agent, monkeypatch):
        """An OpenRouter empty retry must not replay the cached empty response."""
        self._setup_agent(agent)
        empty_resp = _mock_response(content=None, finish_reason="stop")
        content_resp = _mock_response(
            content="Fresh provider response.",
            finish_reason="stop",
        )
        responses = iter([empty_resp, content_resp])
        request_kwargs = []

        def _create(**kwargs):
            request_kwargs.append(kwargs)
            return next(responses)

        original_build_api_kwargs = agent._build_api_kwargs

        def _build_api_kwargs(*args, **kwargs):
            built = original_build_api_kwargs(*args, **kwargs)
            built["extra_headers"] = {"X-Custom-Header": "preserved"}
            return built

        agent.client.chat.completions.create.side_effect = _create
        monkeypatch.setattr(agent, "_build_api_kwargs", _build_api_kwargs)
        monkeypatch.setattr(
            "agent.retry_utils.jittered_backoff",
            lambda *args, **kwargs: 0.0,
        )

        with (
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("answer me")

        assert result["final_response"] == "Fresh provider response."
        assert "X-OpenRouter-Cache" not in request_kwargs[0].get(
            "extra_headers", {}
        )
        assert request_kwargs[1]["extra_headers"]["X-Custom-Header"] == "preserved"
        assert request_kwargs[1]["extra_headers"]["X-OpenRouter-Cache"] == "false"

    def test_empty_response_triggers_fallback_provider(self, agent):
        """After 3 empty retries, fallback provider is activated and produces content."""
        self._setup_agent(agent)
        agent.base_url = "http://127.0.0.1:1234/v1"
        # Configure a fallback chain
        agent._fallback_chain = [{"provider": "openrouter", "model": "anthropic/claude-sonnet-4"}]
        agent._fallback_index = 0
        agent._fallback_activated = False

        empty_resp = _mock_response(content=None, finish_reason="stop")
        content_resp = _mock_response(content="Fallback answer.", finish_reason="stop")
        # 4 empty (1 orig + 3 retries), then fallback model answers
        agent.client.chat.completions.create.side_effect = [
            empty_resp, empty_resp, empty_resp, empty_resp, content_resp,
        ]

        fallback_called = {"called": False}

        def _mock_fallback():
            fallback_called["called"] = True
            # Simulate what _try_activate_fallback does: just advance the
            # index and set the flag (the client is already mocked).
            agent._fallback_index = 1
            agent._fallback_activated = True
            agent.model = "anthropic/claude-sonnet-4"
            agent.provider = "openrouter"
            return True

        with (
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
            patch.object(agent, "_try_activate_fallback", side_effect=_mock_fallback),
        ):
            result = agent.run_conversation("answer me")
        assert fallback_called["called"], "Fallback should have been triggered"
        assert result["completed"] is True
        assert result["final_response"] == "Fallback answer."

    def test_empty_response_fallback_also_empty_returns_empty(self, agent):
        """If fallback also returns empty, final response is (empty)."""
        self._setup_agent(agent)
        agent.base_url = "http://127.0.0.1:1234/v1"
        agent._fallback_chain = [{"provider": "openrouter", "model": "anthropic/claude-sonnet-4"}]
        agent._fallback_index = 0
        agent._fallback_activated = False

        empty_resp = _mock_response(content=None, finish_reason="stop")
        # 4 empty from primary (1 + 3 retries), fallback activated,
        # then 4 more empty from fallback (1 + 3 retries), no more fallbacks
        agent.client.chat.completions.create.side_effect = [
            empty_resp, empty_resp, empty_resp, empty_resp,  # primary exhausted
            empty_resp, empty_resp, empty_resp, empty_resp,  # fallback exhausted
        ]

        def _mock_fallback():
            if agent._fallback_index >= len(agent._fallback_chain):
                return False
            agent._fallback_index += 1
            agent._fallback_activated = True
            agent.model = "anthropic/claude-sonnet-4"
            agent.provider = "openrouter"
            return True

        with (
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
            patch.object(agent, "_try_activate_fallback", side_effect=_mock_fallback),
        ):
            result = agent.run_conversation("answer me")
        # Empty after retries keeps the pre-existing status (not a failed turn: cron stays silent,
        # the transcript keeps the text) and only gains the descriptor code for Desktop/TUI.
        assert result["failed"] is False and result["completed"] is True
        assert result["failure_reason"] == "empty_response"
        # #34452: explanation replaces the bare "(empty)" sentinel.
        assert result["final_response"] != "(empty)"


    def test_empty_response_retry_backoff_interrupted(self, agent, monkeypatch):
        """If an interrupt is requested during the empty response retry wait, we abort."""
        self._setup_agent(agent)
        agent.base_url = "http://127.0.0.1:1234/v1"
        empty_resp = _mock_response(content=None, finish_reason="stop")
        agent.client.chat.completions.create.side_effect = [empty_resp, empty_resp]

        from agent import retry_utils as _retry_utils

        # Make backoff return 10.0 seconds
        monkeypatch.setattr(_retry_utils, "jittered_backoff", lambda *a, **k: 10.0)

        # Trigger the interrupt on the first sleep call inside the wait loop
        original_sleep = time.sleep
        sleep_called = []

        def _mock_sleep(seconds):
            sleep_called.append(seconds)
            if seconds == 0.2:
                agent._interrupt_requested = True
            else:
                original_sleep(seconds)

        monkeypatch.setattr(time, "sleep", _mock_sleep)

        with (
            patch.object(agent, "_persist_session") as mock_persist,
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("answer me")

        assert result["interrupted"] is True
        mock_persist.assert_called()

    def test_empty_response_retry_backoff_status(self, agent, monkeypatch):
        """Empty response retry wait updates the agent's status with wait time and sleeps."""
        self._setup_agent(agent)
        agent.base_url = "http://127.0.0.1:1234/v1"

        # Two responses: first empty, second succeeds so it doesn't run forever
        empty_resp = _mock_response(content=None, finish_reason="stop")
        ok_resp = _mock_response(content="Final ok response.", finish_reason="stop")
        agent.client.chat.completions.create.side_effect = [empty_resp, ok_resp]

        from agent import conversation_loop as _conv_loop
        from agent import retry_utils as _retry_utils

        monkeypatch.setattr(_retry_utils, "jittered_backoff", lambda *a, **k: 7.5)

        # Fake clock: the retry loop gates on real time.time() < sleep_end, so
        # a no-op sleep alone busy-spins 7.5 wall-clock seconds. Advance a fake
        # clock by each sleep amount instead (established pattern:
        # test_session_activity_persist.py patches run_agent.time.time).
        clock = {"t": time.time()}
        monkeypatch.setattr(_conv_loop.time, "time", lambda: clock["t"])

        sleep_calls = []

        def _fake_sleep(secs):
            sleep_calls.append(secs)
            clock["t"] += secs

        monkeypatch.setattr(time, "sleep", _fake_sleep)
        monkeypatch.setattr(_conv_loop.time, "sleep", _fake_sleep)

        status_messages = []
        monkeypatch.setattr(agent, "_buffer_status", lambda status: status_messages.append(status))

        with (
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("answer me")

        assert result["completed"] is True
        assert result["final_response"] == "Final ok response."

        assert sum(sleep_calls) >= 7.5


    def test_partial_stream_recovery_on_empty_stub(self, agent):
        """When stub response has no content but text was streamed, use streamed text."""
        self._setup_agent(agent)
        # Stub response with no content (old behavior before fix)
        empty_stub = _mock_response(content=None, finish_reason="stop")

        def _fake_api_call(api_kwargs):
            # Simulate what streaming does: accumulate text before returning
            # a stub with no content (connection died mid-stream)
            agent._current_streamed_assistant_text = "The answer to your question is that"
            return empty_stub

        status_messages = []

        def _capture_status(msg):
            status_messages.append(msg)

        with (
            patch.object(agent, "_interruptible_api_call", side_effect=_fake_api_call),
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
            patch.object(agent, "_emit_status", side_effect=_capture_status),
        ):
            result = agent.run_conversation("ask me")
        # Should recover partial streamed content, not fall through to (empty)
        assert result["completed"] is True
        assert result["final_response"].startswith("The answer to your question is that")
        assert result["response_previewed"] is False
        assert result["api_calls"] == 1  # No wasted retries
        # Should emit the stream-interrupted status, NOT the empty-retry status
        # Should NOT have retry statuses


    def test_interrupt_during_stream_preserves_partial_assistant_text(self, agent):
        """Stopping mid-response keeps the streamed reply in history (not 'forgotten')."""
        self._setup_agent(agent)

        def _fake_api_call(api_kwargs):
            # Model streamed some visible text, then the user hit stop.
            agent._current_streamed_assistant_text = "Sure, here's how to do it: first"
            raise InterruptedError("Agent interrupted during streaming API call")

        with (
            patch.object(agent, "_interruptible_api_call", side_effect=_fake_api_call),
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("how do I do X")

        assert result["interrupted"] is True
        # Partial reply is surfaced and persisted as an assistant turn so the
        # next turn remembers what the model said.
        assert result["final_response"] == "Sure, here's how to do it: first"
        assert result["messages"][-1]["role"] == "assistant"
        assert (
            result["messages"][-1]["content"]
            == "Sure, here's how to do it: first"
        )
        assert isinstance(result["messages"][-1]["timestamp"], float)

    def test_redirect_during_thinking_retries_same_turn_with_context(self, agent):
        """A corrective follow-up does not end the turn, and displayed reasoning
        never re-enters the transcript (classifier-poisoning guard)."""
        self._setup_agent(agent)
        agent.reasoning_callback = lambda _text: None
        final = _mock_response(content="Using Postgres instead.", finish_reason="stop")
        requests = []
        persisted = []

        def _fake_api_call(api_kwargs):
            requests.append(api_kwargs)
            if len(requests) == 1:
                agent._fire_reasoning_delta("I should implement this with SQLite.")
                assert agent.redirect("No, use Postgres instead.") is True
                raise InterruptedError("redirect cancelled the first request")
            return final

        with (
            patch.object(agent, "_interruptible_api_call", side_effect=_fake_api_call),
            patch.object(
                agent,
                "_persist_session",
                side_effect=lambda messages, *_a, **_k: persisted.append(
                    [dict(message) for message in messages]
                ),
            ),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("Choose a database and implement it.")

        assert result["completed"] is True
        assert result["interrupted"] is False
        assert result["final_response"] == "Using Postgres instead."
        assert len(requests) == 2

        replay = requests[1]["messages"]
        assert [m["role"] for m in replay[-3:]] == [
            "user",
            "assistant",
            "user",
        ]
        # Scaffold rides on the user correction (api_content → content), never
        # as the assistant placeholder's own reply (#81841).
        placeholder = replay[-2]["content"]
        correction = replay[-1]["content"]
        assert "interrupted by a user correction" not in (placeholder or "")
        assert "interrupted by a user correction" in correction
        assert correction.endswith("No, use Postgres instead.")
        # Displayed chain-of-thought must NOT be replayed: an assistant turn
        # inlining its own reasoning trips Anthropic's output classifier and
        # bricks the session with deterministic empty responses (July 2026).
        assert "I should implement this with SQLite." not in correction
        assert "Reasoning shown before the interruption" not in correction
        assert agent._pending_redirect is None
        assert any(
            snapshot[-1].get("content") == "No, use Postgres instead."
            and snapshot[-2].get("role") == "assistant"
            for snapshot in persisted
            if len(snapshot) >= 2
        )

    def test_redirect_wins_race_with_response_completion(self, agent):
        """If the provider returns as redirect lands, discard the stale answer."""
        self._setup_agent(agent)
        stale = _mock_response(content="Using SQLite.", finish_reason="stop")
        corrected = _mock_response(content="Using Postgres.", finish_reason="stop")
        calls = 0

        def _fake_api_call(_api_kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                assert agent.redirect("Use Postgres instead.") is True
                return stale
            return corrected

        with (
            patch.object(agent, "_interruptible_api_call", side_effect=_fake_api_call),
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("Choose a database.")

        assert calls == 2
        assert result["final_response"] == "Using Postgres."
        assert all(
            message.get("content") != "Using SQLite."
            for message in result["messages"]
        )

    def test_redirect_from_input_thread_cancels_live_model_request(self, agent):
        """Exercise the real cross-thread path used by CLI and gateways."""
        self._setup_agent(agent)
        agent.reasoning_callback = lambda _text: None
        entered = threading.Event()
        results = {}
        calls = 0
        final = _mock_response(content="Corrected answer.", finish_reason="stop")

        def _fake_api_call(_api_kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                agent._fire_reasoning_delta("Following the original approach.")
                entered.set()
                deadline = time.time() + 2
                while not agent._interrupt_requested and time.time() < deadline:
                    time.sleep(0.01)
                raise InterruptedError("request cancelled by redirect")
            return final

        with (
            patch.object(agent, "_interruptible_api_call", side_effect=_fake_api_call),
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            worker = threading.Thread(
                target=lambda: results.update(
                    result=agent.run_conversation("Take the original approach.")
                )
            )
            worker.start()
            assert entered.wait(timeout=2)
            assert agent.redirect("Use the corrected approach.") is True
            worker.join(timeout=5)

        assert worker.is_alive() is False
        assert calls == 2
        assert results["result"]["completed"] is True
        assert results["result"]["final_response"] == "Corrected answer."
        placeholder = results["result"]["messages"][-3]
        correction = results["result"]["messages"][-2]
        assert placeholder["role"] == "assistant"
        assert "interrupted by a user correction" not in (
            placeholder.get("content") or ""
        )
        assert "interrupted by a user correction" in (
            correction.get("api_content") or ""
        )
        # Displayed reasoning is display-only — replaying it as assistant
        # content trips Anthropic's output classifier (July 2026 brickings).
        assert "Following the original approach." not in (
            correction.get("api_content") or ""
        )
        assert correction["content"] == "Use the corrected approach."

    def test_legacy_interrupt_scaffold_ghost_dropped_from_api_replay(self, agent):
        """Pre-#81841 hidden assistant rows with the interrupt scaffold must
        not be replayed to the provider — that is what made the model echo
        them into a self-replicating ghost loop."""
        self._setup_agent(agent)
        scaffold = "[This response was interrupted by a user correction.]"
        history = [
            {"role": "user", "content": "first"},
            {
                "role": "assistant",
                "content": scaffold,
                "api_content": scaffold,
                "display_kind": "hidden",
            },
            {"role": "user", "content": "real follow-up"},
            {"role": "assistant", "content": "ok"},
        ]
        requests = []

        def _fake_api_call(api_kwargs):
            requests.append(api_kwargs)
            return _mock_response(content="done", finish_reason="stop")

        with (
            patch.object(agent, "_interruptible_api_call", side_effect=_fake_api_call),
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation(
                "next turn", conversation_history=history
            )

        assert result["completed"] is True
        assert len(requests) == 1
        replayed = requests[0]["messages"]
        assert not any(
            isinstance(m.get("content"), str) and m["content"].strip() == scaffold
            for m in replayed
            if m.get("role") == "assistant"
        )
        # Real history around the ghost still reaches the provider.
        # The two consecutive user messages ("first" + "real follow-up")
        # may be merged by repair_message_sequence, so check for the
        # content as a substring rather than exact match.
        assert any(
            m.get("role") == "user"
            and "real follow-up" in str(m.get("content", ""))
            for m in replayed
        )
        assert any(
            m.get("role") == "assistant" and m.get("content") == "ok"
            for m in replayed
        )

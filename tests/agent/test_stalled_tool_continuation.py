"""Regression tests for stalled mid-tool-call continuation stitching (#177235).

Covers:
1. ``_partial_stream_stub`` stamps ``_stalled_tool_warning`` and uses non-contradictory copy.
2. Stalled mid-tool-call stub -> auto-continuation -> valid ``tool_calls`` -> final reply
   does NOT stitch the stall warning or stale pre-tool preamble onto the completed reply,
   and unmarks ``_length_continuation_fragment`` / ``_length_continuation_nudge``.
3. Stalled mid-tool-call stub -> text-only continuation does NOT stitch the stall warning
   into the final answer (and skips empty fragments when only the warning was present).
4. Exhausting all 4 continuation attempts preserves partial text and the stall warning once
   on the ceiling-exit fallback.
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from agent.chat_completion_helpers import _build_partial_stream_stub
from tests.agent import test_run_agent as _base
from tests.agent.test_run_agent import _mock_response, _mock_tool_call

agent = _base.agent
_mock_plugin_discovery = _base._mock_plugin_discovery

_STALL_WARN = (
    "\n\n⚠ Stream stalled mid tool-call (write_file); the action was not executed. "
    "Retrying automatically (ask me to retry if it does not recover)."
)


def _setup_agent(ag):
    ag._cached_system_prompt = "You are helpful."
    ag._use_prompt_caching = False
    ag.compression_enabled = False
    ag.save_trajectories = False
    ag.valid_tool_names.add("write_file")


def _stalled_tool_stub(preamble: str = "Let me write the audit:", warn: str = _STALL_WARN):
    return _build_partial_stream_stub(
        "assistant",
        (preamble + warn) if preamble else warn,
        None,
        "test-model",
        None,
        dropped_tool_names=["write_file"],
        stalled_tool_warning=warn,
    )


def _make_stream_chunk(content=None, tool_calls=None, finish_reason=None):
    return SimpleNamespace(
        id="chatcmpl-stall-test",
        model="test-model",
        choices=[
            SimpleNamespace(
                index=0,
                delta=SimpleNamespace(
                    content=content,
                    reasoning_content=None,
                    tool_calls=tool_calls,
                    refusal=None,
                ),
                finish_reason=finish_reason,
            )
        ],
        usage=None,
    )


class TestStalledToolContinuationStitching:
    """End-to-end and unit regressions for #177235."""

    @patch("run_agent.AIAgent._replace_primary_openai_client")
    @patch("run_agent.AIAgent._create_request_openai_client")
    @patch("run_agent.AIAgent._close_request_openai_client")
    def test_partial_stream_stub_stamps_warning_and_non_contradictory_copy(
        self, mock_close, mock_create, mock_replace,
    ):
        from run_agent import AIAgent

        def _stalling_stream(*a, **kw):
            def _gen():
                yield _make_stream_chunk(content="Let me write the audit:")
                yield _make_stream_chunk(
                    tool_calls=[
                        SimpleNamespace(
                            index=0,
                            id="call_1",
                            function=SimpleNamespace(name="write_file", arguments='{"path": "a.md"'),
                        )
                    ]
                )
                raise httpx.RemoteProtocolError("peer closed connection mid tool-call")

            return _gen()

        mock_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=_stalling_stream))
        )
        mock_create.return_value = mock_client

        ag = AIAgent(
            api_key="test-key",
            base_url="https://openrouter.ai/api/v1",
            provider="openrouter",
            model="test-model",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )
        ag.client = mock_client
        ag.api_mode = "chat_completions"
        ag._interrupt_requested = False

        fired_deltas: list[str] = []
        orig_fire = ag._fire_stream_delta

        def _capture_delta(text):
            fired_deltas.append(text)
            orig_fire(text)

        ag._fire_stream_delta = _capture_delta

        prev = os.environ.get("HERMES_STREAM_RETRIES")
        os.environ["HERMES_STREAM_RETRIES"] = "0"
        try:
            stub = ag._interruptible_streaming_api_call({})
        finally:
            if prev is None:
                os.environ.pop("HERMES_STREAM_RETRIES", None)
            else:
                os.environ["HERMES_STREAM_RETRIES"] = prev

        content = stub.choices[0].message.content or ""
        warn = getattr(stub, "_stalled_tool_warning", None)
        assert isinstance(warn, str) and warn
        assert content.endswith(warn)
        assert "Stream stalled mid tool-call" in content
        assert "write_file" in content
        assert "Retrying automatically" in content
        assert "Ask me to retry if you want to continue." not in content
        assert any("Stream stalled mid tool-call" in d for d in fired_deltas)

    def test_stalled_tool_call_recovers_via_tool_calls_without_stitching_preamble_or_warning(
        self, agent,
    ):
        _setup_agent(agent)
        stall = _stalled_tool_stub(preamble="Let me write the audit:")
        good_tc = _mock_tool_call(
            name="write_file",
            arguments='{"path": "audit.md", "content": "ok"}',
            call_id="call_ok",
        )
        tool_resp = _mock_response(content="", finish_reason="tool_calls", tool_calls=[good_tc])
        final_resp = _mock_response(content="Audit saved to audit.md.", finish_reason="stop")

        with (
            patch("tools.calls.handle_function_call", return_value='{"success": true}') as mock_hfc,
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            agent.client.chat.completions.create.side_effect = [stall, tool_resp, final_resp]
            result = agent.run_conversation("write the audit")

        mock_hfc.assert_called_once()
        assert result["final_response"] == "Audit saved to audit.md."
        assert "Stream stalled mid tool-call" not in result["final_response"]
        assert "Let me write the audit:" not in result["final_response"]
        assert not any(
            isinstance(m, dict)
            and (m.get("_length_continuation_fragment") or m.get("_length_continuation_nudge"))
            for m in result["messages"]
        )

    def test_stalled_tool_call_text_only_continuation_strips_stall_warning(self, agent):
        _setup_agent(agent)
        stall = _stalled_tool_stub(preamble="Let me summarize the audit:")
        final_resp = _mock_response(content="Here is the completed summary.", finish_reason="stop")

        with (
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            agent.client.chat.completions.create.side_effect = [stall, final_resp]
            result = agent.run_conversation("summarize the audit")

        assert "Stream stalled mid tool-call" not in result["final_response"]
        assert "Let me summarize the audit:" in result["final_response"]
        assert "Here is the completed summary." in result["final_response"]

    def test_stalled_tool_call_warning_only_text_continuation_skips_empty_part(self, agent):
        _setup_agent(agent)
        stall = _stalled_tool_stub(preamble="")
        final_resp = _mock_response(content="Recovered cleanly.", finish_reason="stop")

        with (
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            agent.client.chat.completions.create.side_effect = [stall, final_resp]
            result = agent.run_conversation("write the audit")

        assert result["final_response"] == "Recovered cleanly."
        assert "Stream stalled mid tool-call" not in result["final_response"]
        for msg in result["messages"]:
            assert "_length_continuation_fragment" not in msg
            assert "_length_continuation_nudge" not in msg

    def test_stalled_tool_call_ceiling_exit_preserves_partial_text_and_warning(self, agent):
        _setup_agent(agent)
        stalls = [_stalled_tool_stub(preamble="Let me write the audit:") for _ in range(4)]

        with (
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            agent.client.chat.completions.create.side_effect = stalls
            result = agent.run_conversation("write the audit")

        assert result.get("partial") is True
        assert "Let me write the audit:" in result["final_response"]
        assert result["final_response"].count("Stream stalled mid tool-call") == 1

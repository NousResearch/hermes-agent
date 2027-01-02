"""Two non-property overflow guards plus agent helpers kept for importers outside this file.

The rest of this file is replaced by
``tests/agent/compaction/test_compaction_r1_agent_properties/test_overflow_413_and_timeouts_properties.py``.
The two tests left here each guard a branch no zero-mock harness reaches: the restored native checkpoint needs the
real Codex Responses route (the loopback fake serves chat completions only), and the assembled-request recheck after
a marginal compaction is masked in a real flow by the wait-for-real-usage rule. ``_make_413_error``,
``_mock_response`` and ``_new_test_agent`` stay because ``tests/agent/test_deferred_holder_lifetime.py`` and
``tests/agent/test_deferred_request_fit.py`` import them.
"""

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from persistence_assembly import open_persistence, profile_scope
from run_agent import AIAgent
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages, seed_session

# ---------------------------------------------------------------------------
# Fast backoff for compression retry tests
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _no_compression_sleep(monkeypatch):
    """Zero every sleep; tests assert behavior, not timing."""
    import time as _time
    monkeypatch.setattr(_time, "sleep", lambda *_a, **_k: None)
    from agent import retry_utils as _retry_utils
    monkeypatch.setattr(_retry_utils, "jittered_backoff", lambda *a, **k: 0.0)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_tool_defs(*names: str) -> list:
    return [
        {
            "type": "function",
            "function": {
                "name": n,
                "description": f"{n} tool",
                "parameters": {"type": "object", "properties": {}},
            },
        }
        for n in names
    ]


def _mock_response(content="Hello", finish_reason="stop", tool_calls=None, usage=None):
    msg = SimpleNamespace(
        content=content,
        tool_calls=tool_calls,
        reasoning_content=None,
        reasoning=None,
    )
    choice = SimpleNamespace(message=msg, finish_reason=finish_reason)
    resp = SimpleNamespace(choices=[choice], model="test/model")
    resp.usage = SimpleNamespace(**usage) if usage else None
    return resp


def _make_413_error(*, use_status_code=True, message="Request entity too large"):
    """Create an exception that mimics a 413 HTTP error."""
    err = Exception(message)
    if use_status_code:
        err.status_code = 413
    return err


def _new_test_agent():
    with (
        patch("tools.schemas.get_tool_definitions", return_value=_make_tool_defs("web_search")),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        a = AIAgent(
            api_key="test-key-1234567890",
            base_url="https://openrouter.ai/api/v1",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )
        a.client = MagicMock()
        a._cached_system_prompt = "You are helpful."
        a._use_prompt_caching = False
        # Default matches production (`compression.enabled` defaults to True).
        # Overflow-recovery tests below verify that 413 / context-overflow
        # errors DO trigger compression; the disabled-path behavior is
        # covered explicitly by TestOverflowWithCompactionDisabled.
        a.compression_enabled = True
        a.save_trajectories = False
        return a


@pytest.fixture()
def agent():
    return _new_test_agent()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestPreflightCompression:
    """Preflight compression should compress history before the first API call."""

    def test_restored_native_checkpoint_defers_first_local_compaction(self, tmp_path):
        """A checkpoint restored into a new agent instance must reach its issuer once.

        The in-memory native-checkpoint latch is lost when the process restarts. Rehydrate
        it in an agent constructed after the durable history is reopened, before either
        idle or threshold preflight can summarize the opaque checkpoint using its
        ciphertext-sized rough estimate.
        """
        session_id = "restored-native-checkpoint"
        checkpoint = {
            "type": "compaction",
            "encrypted_content": "opaque-checkpoint",
            "_issuer_kind": "codex_backend",
        }
        with open_persistence(profile_scope(home=tmp_path)) as store:
            seed_session(store, session_id, "test")
            seed_messages(
                store,
                session_id,
                {"role": "user", "content": "before restart"},
                {
                    "role": "assistant",
                    "content": "checkpoint captured",
                    "codex_reasoning_items": [checkpoint],
                },
            )

        with open_persistence(profile_scope(home=tmp_path)) as reopened:
            history = conversation(reopened, session_id)
        assert history[-1]["codex_reasoning_items"] == [checkpoint]

        agent: Any = _new_test_agent()
        assert agent.context_compressor.awaiting_real_usage_after_compression is False
        agent.api_mode = "codex_responses"
        agent.provider = "openai-codex"
        agent.model = "gpt-5.6-sol"
        agent.base_url = "https://chatgpt.com/backend-api/codex"
        agent._base_url_hostname = "chatgpt.com"
        agent._base_url_lower = agent.base_url
        agent.codex_responses_native_compaction = True
        agent.runtime_capabilities = {"native_compaction": True}
        agent.context_compressor.context_length = 200_000
        agent.context_compressor.threshold_tokens = 130_000
        # Exercise the idle pass too: it runs before threshold preflight and must honor
        # the same one-response checkpoint latch on a long-idle restored session.
        from agent.compaction.context_accounting import (
            capture_usage_anchor,
            set_usage_anchor,
        )

        set_usage_anchor(agent, capture_usage_anchor(180_000, 100, history[:1]))
        agent.compression_idle_compact_after_seconds = 1
        agent._last_activity_ts = 0
        response = SimpleNamespace(
            output=[
                SimpleNamespace(
                    type="message",
                    status="completed",
                    content=[SimpleNamespace(type="output_text", text="Resumed")],
                )
            ],
            usage=SimpleNamespace(
                input_tokens=65_000,
                output_tokens=100,
                total_tokens=65_100,
            ),
            status="completed",
            incomplete_details=None,
            model="gpt-5.6-sol",
        )

        with (
            patch(
                "agent.codex_responses_adapter.estimate_native_responses_preflight_tokens",
                return_value=1_300_000,
            ),
            patch.object(agent, "_run_codex_stream", return_value=response) as provider,
            patch.object(agent, "_compress_context") as local_compress,
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            resumed = agent.run_conversation(
                "after restart", conversation_history=history
            )

        assert resumed["completed"] is True
        assert resumed["final_response"] == "Resumed"
        local_compress.assert_not_called()
        provider.assert_called_once()
        assert agent.context_compressor.awaiting_real_usage_after_compression is False
        assert agent.context_compressor.last_prompt_tokens == 65_000


class TestToolResultPreflightCompression:
    """Compression should trigger when tool results push context past the threshold."""

    def test_mid_turn_retry_compares_fully_assembled_requests(self, agent):
        """API-only context must not make marginal compression look effective."""
        agent.compression_enabled = True
        agent.context_compressor.context_length = 200_000
        agent.context_compressor.threshold_tokens = 130_000

        tc = SimpleNamespace(
            id="tc1", type="function",
            function=SimpleNamespace(name="web_search", arguments='{"query":"test"}'),
        )
        tool_resp = _mock_response(
            content="",
            finish_reason="stop",
            tool_calls=[tc],
        )
        ok_resp = _mock_response(
            content="Done after one compression", finish_reason="stop"
        )
        agent.client.chat.completions.create.side_effect = [tool_resp, ok_resp]

        # First provider request is small. The post-tool check's raw-message
        # estimate (the inner call made by ``estimate_request_tokens_rough``)
        # stays well under threshold, but the tool result pushes the fully
        # assembled pre-API request over it; rebuilding after compression only
        # trims it from 150K to 148K. Raw-message estimation is much smaller,
        # which previously made the no-op pass look successful and allowed two
        # more immediate summaries.
        assembled_estimates = iter(
            [1_000, 25_000, 150_000, 148_000, 148_000, 148_000]
        )

        with (
            patch(
                "agent.model_metadata.estimate_messages_tokens_rough",
                side_effect=lambda *_a, **_k: next(assembled_estimates),
            ),
            patch("tools.calls.handle_function_call", return_value="x" * 100_000),
            patch.object(
                agent,
                "_compress_context",
                side_effect=lambda msgs, *_a, **_k: (
                    msgs,
                    agent._cached_system_prompt,
                ),
            ) as mock_compress,
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("hello")

        assert result["completed"] is True
        assert result["final_response"] == "Done after one compression"
        assert mock_compress.call_count == 1



class TestMeasuredShortTurn:
    """A short turn the provider already priced under the window must survive the rough count a pass leaves.

    Committing a pass drops the usage anchor, so the re-estimate falls back to a rough count that charges
    the system prompt and every tool schema at heuristic rates. On a schema-heavy short turn that figure
    can pass the model window while the priced request that just fit did not: failing closed there tells
    the user to start a new session for a request the provider would have accepted (#181570).
    """

    PRICED_FITS = 100_000  # provider's count for the last request; +8K reserve stays under 128K

    def _run_short_turn(self, priced_tokens: int) -> Any:
        from agent.compaction.context_accounting import capture_usage_anchor, set_usage_anchor
        from agent.compaction.turn import turn_start

        agent: Any = _new_test_agent()
        compressor = agent.context_compressor
        compressor.context_length = 128_000
        compressor.threshold_tokens = 12_000
        compressor.last_real_prompt_tokens = priced_tokens
        agent.max_tokens = 8_000
        # Roughly 50K tokens of system prompt and 120K of tool schema: over the window at heuristic rates,
        # while the provider priced the same request at `priced_tokens`.
        system_prompt = "s" * 200_000
        agent._cached_system_prompt = system_prompt
        agent.tools = [{
            "type": "function",
            "name": "big",
            "description": "d" * 480_000,
            "parameters": {"type": "object", "properties": {}},
        }]
        messages = [{"role": "user", "content": "hi"}] * 19
        set_usage_anchor(agent, capture_usage_anchor(priced_tokens, 0, messages))
        rebuilt = [messages[0], {"role": "assistant", "content": "summary"}, messages[-1]]

        def _commit(msgs, *_args, **_kwargs):
            # A committed pass: fresh rows, anchor dropped, the next response must re-price the request.
            set_usage_anchor(agent, None)
            compressor.last_prompt_tokens = -1
            compressor.awaiting_real_usage_after_compression = True
            return rebuilt, system_prompt

        with (
            patch.object(agent, "_compress_context", side_effect=_commit) as compress,
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            out = turn_start.run_turn_start_compaction(
                agent, messages=messages, system_message=system_prompt, active_system_prompt=system_prompt,
                conversation_history=None, current_turn_user_idx=len(messages) - 1,
                user_message=messages[-1], effective_task_id="task",
            )
        assert compress.call_count == 1
        return out

    def test_measured_short_turn_survives_rough_schema_overcount(self):
        out = self._run_short_turn(self.PRICED_FITS)

        assert out.compressed is True
        assert out.blocked is False

    def test_priced_request_over_the_window_still_fails_closed(self):
        """The guard is narrow: a request the provider already priced past the window keeps failing closed."""
        from agent.turn_context import PreflightCompressionTimedOut

        with pytest.raises(PreflightCompressionTimedOut):
            self._run_short_turn(129_000)  # past the 128K window, so no pass can vouch for it


class TestShortTurnFollowUps:
    """An undone turn or a follow-up that grew into the output reserve keeps the assembled pre-API pass.

    Both are shapes where the previous measured prompt is the only arm opening the turn-start gate and the
    request about to be sent is no longer the request that reading priced: turn start must not summarise,
    then judge the rebuild on a rough count, while the assembled pre-API pass can still price and send it.
    """

    WINDOW = 128_000
    THRESHOLD = 12_000

    def _seed(self, agent: Any, *, rewind: bool, reserve: int) -> list[dict]:
        from agent.compaction.context_accounting import capture_usage_anchor, set_usage_anchor

        compressor = agent.context_compressor
        compressor.context_length = self.WINDOW
        compressor.threshold_tokens = self.THRESHOLD
        compressor.last_real_prompt_tokens = 100_000 if rewind else 120_000
        agent.max_tokens = reserve
        # A schema this large is over the window at heuristic rates, so any pass that commits leaves a
        # rebuild no rough count can vouch for.
        agent._cached_system_prompt = "s" * 200_000
        agent.tools = [{
            "type": "function", "name": "big", "description": "d" * 480_000,
            "parameters": {"type": "object", "properties": {}},
        }]
        history = [{"role": "assistant" if i % 2 else "user", "content": "hi"} for i in range(18)]
        # Reserve growth: the anchor priced the turn so far and the new input adds ~6k tokens on top.
        input_text = "q" * 24_000
        messages = [*history, {"role": "user", "content": "go" if rewind else input_text}]
        if rewind:
            # Undo/rewrite: the anchor still exists but prices a transcript that no longer matches.
            set_usage_anchor(agent, capture_usage_anchor(100_000, 0, [{"role": "user", "content": f"undone {i}"} for i in range(19)]))
        else:
            set_usage_anchor(agent, capture_usage_anchor(120_000, 0, history))
        return messages

    @pytest.mark.parametrize("rewind, reserve", [(True, 200), (False, 3_200)])
    def test_short_turn_still_fits_after_compaction(self, agent, rewind, reserve):
        from agent.compaction.persistence.locks import request_fits_with_output_reserve

        messages = self._seed(agent, rewind=rewind, reserve=reserve)
        rebuilt = [messages[0], {"role": "assistant", "content": "summary"}, messages[-1]]
        triggers: list[str] = []

        def _commit(msgs, *_args, trigger=None, **_kwargs):
            triggers.append(trigger)
            agent.context_compressor.awaiting_real_usage_after_compression = True
            agent.context_compressor.last_prompt_tokens = -1
            return rebuilt, agent._cached_system_prompt

        agent.client.chat.completions.create.side_effect = [_mock_response("Answer", "stop")]
        with (
            patch.object(agent, "_compress_context", side_effect=_commit),
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("go", conversation_history=messages)

        assert result["completed"] is True
        assert result["final_response"] == "Answer"
        call, = agent.client.chat.completions.create.call_args_list
        assert triggers == ["pre_api"]  # the assembled pre-API pass owns this measurement
        assert any(m.get("content") == "summary" for m in call.kwargs["messages"])
        # What the provider priced still fits the window it accepts, output reserve included.
        assert request_fits_with_output_reserve(
            agent, agent.context_compressor.last_real_prompt_tokens
        ) is True


class TestOutputCapGrowth:
    """A follow-up under a bigger output cap must not be refused on the previous, smaller cap's reading.

    The provider priced the last request, not this turn's output cap: when the cap grows from 16K to 18K the
    previous prompt no longer "fits with the reserve" even though it sits inside the window. Turn start owns
    no decision there; the assembled pre-API pass compacts and sends a request that does fit.
    """

    WINDOW = 128_000
    THRESHOLD = 60_000

    def test_follow_up_with_a_larger_reserve_still_sends_and_fits(self, agent):
        import json

        from agent.compaction.context_accounting import capture_usage_anchor, set_usage_anchor

        compressor = agent.context_compressor
        compressor.context_length = self.WINDOW
        compressor.threshold_tokens = self.THRESHOLD
        agent.max_tokens = 16_000
        agent._cached_system_prompt = "s" * 320_000  # ~80K tokens
        agent.tools = [{
            "type": "function", "name": "big", "description": "d" * 60_000,
            "parameters": {"type": "object", "properties": {}},
        }]
        history = [{"role": "assistant" if i % 2 else "user", "content": "x" * 3_400} for i in range(18)]
        sizes: list[int] = []

        def _strict(**kwargs):
            body = len(json.dumps(kwargs, default=str)) // 4
            sizes.append(body)
            assert body + agent.max_tokens <= self.WINDOW, f"provider refused {body:,}+{agent.max_tokens:,}"
            return _mock_response("Answer", "stop", usage={
                "prompt_tokens": body, "completion_tokens": 5, "total_tokens": body + 5,
            })

        agent.client.chat.completions.create.side_effect = _strict
        rebuilt = [history[0], {"role": "assistant", "content": "summary"}, {"role": "user", "content": "go"}]
        triggers: list[str] = []

        def _commit(msgs, *_args, trigger=None, **_kwargs):
            triggers.append(trigger)
            set_usage_anchor(agent, None)
            compressor.last_prompt_tokens = -1
            compressor.awaiting_real_usage_after_compression = True
            return rebuilt, agent._cached_system_prompt

        with (
            patch.object(agent, "_compress_context", side_effect=_commit),
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            first = agent.run_conversation("open", conversation_history=history)
            priced = compressor.last_real_prompt_tokens
            # The provider priced the turn so far; the cap grows and the follow-up lands on top.
            set_usage_anchor(agent, capture_usage_anchor(priced, 0, history))
            agent.max_tokens = 18_000
            second = agent.run_conversation("f" * 2_000, conversation_history=history)

        assert first["completed"] is True
        assert second["completed"] is True
        assert second["final_response"] == "Answer"
        assert triggers == ["pre_api"]
        sent = agent.client.chat.completions.create.call_args.kwargs["messages"]
        assert any(m.get("content") == "summary" for m in sent)
        # The old cap-only fit test declined the guard here; the window test does not.
        assert priced + 18_000 > self.WINDOW > priced
        assert sizes[-1] + 18_000 <= self.WINDOW

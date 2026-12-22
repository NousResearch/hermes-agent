"""Provider routing, Anthropic/Codex fallbacks, and streaming API call tests.

Split out of ``tests/agent/test_run_agent.py``; shares its fixtures.
"""

import io
import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from agent.codex_responses_adapter import _normalize_codex_response

import run_agent
from run_agent import AIAgent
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


class TestMaxTokensParam:
    """Verify _max_tokens_param returns the correct key for each provider."""

    def test_returns_max_completion_tokens_for_direct_openai(self, agent):
        agent.base_url = "https://api.openai.com/v1"
        result = agent._max_tokens_param(4096)
        assert result == {"max_completion_tokens": 4096}


    # ── Model-name fallback for non-openai.com endpoints serving newer families ──


class TestGpt5ApiModeRouting:
    """Verify provider-specific GPT-5 API-mode routing."""


    def test_nous_gpt5_stays_on_chat_completions(self, agent):
        """Nous serves gpt-5.x on /chat/completions — must not upgrade to codex_responses."""
        agent.provider = "nous"
        agent.base_url = "https://inference-api.nousresearch.com/v1"
        agent.api_mode = "chat_completions"
        agent.model = "openai/gpt-5.5"
        assert not agent._is_direct_openai_url()
        assert not AIAgent._provider_model_requires_responses_api(agent.model, provider=agent.provider)

    def test_is_azure_openai_url_detection(self, agent):
        assert agent._is_azure_openai_url("https://foo.openai.azure.com/openai/v1") is True
        assert agent._is_azure_openai_url("https://api.openai.com/v1") is False
        assert agent._is_azure_openai_url("https://openrouter.ai/api/v1") is False
        # Path-embedded azure string should still detect — we're ~substring matching
        agent.base_url = "https://my-resource.openai.azure.com/openai/v1"
        assert agent._is_azure_openai_url() is True


# ---------------------------------------------------------------------------
# System prompt stability for prompt caching
# ---------------------------------------------------------------------------


class TestSafeWriter:
    """Verify _SafeWriter guards stdout against OSError (broken pipes)."""

    def test_write_delegates_normally(self):
        """When stdout is healthy, _SafeWriter is transparent."""
        from agent.process_bootstrap import _SafeWriter
        from io import StringIO
        inner = StringIO()
        writer = _SafeWriter(inner)
        writer.write("hello")
        assert inner.getvalue() == "hello"


    def test_installed_in_run_conversation(self, agent):
        """run_conversation installs _SafeWriter on stdio."""
        import sys
        from agent.process_bootstrap import _SafeWriter
        resp = _mock_response(content="Done", finish_reason="stop")
        agent.client.chat.completions.create.return_value = resp
        original_stdout = sys.stdout
        original_stderr = sys.stderr
        try:
            with (
                patch.object(agent, "_persist_session"),
                patch.object(agent, "_save_trajectory"),
                patch.object(agent, "_cleanup_task_resources"),
            ):
                agent.run_conversation("test")
            assert isinstance(sys.stdout, _SafeWriter)
            assert isinstance(sys.stderr, _SafeWriter)
        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr

    # test_installed_before_init_time_honcho_error_prints removed —
    # Honcho integration extracted to plugin (PR #4154).


# ===================================================================
# Anthropic adapter integration fixes
# ===================================================================


class TestBuildApiKwargsAnthropicMaxTokens:
    """Bug fix: max_tokens was always None for Anthropic mode, ignoring user config."""

    def test_max_tokens_passed_to_anthropic(self, agent):
        agent.api_mode = "anthropic_messages"
        agent.max_tokens = 4096
        agent.reasoning_config = None

        with patch("agent.anthropic_adapter.build_anthropic_kwargs") as mock_build:
            mock_build.return_value = {"model": "claude-sonnet-4-20250514", "messages": [], "max_tokens": 4096}
            agent._build_api_kwargs([{"role": "user", "content": "test"}])
            _, kwargs = mock_build.call_args
            if not kwargs:
                kwargs = dict(zip(
                    ["model", "messages", "tools", "max_tokens", "reasoning_config"],
                    mock_build.call_args[0],
                ))
            assert kwargs.get("max_tokens") == 4096 or mock_build.call_args[1].get("max_tokens") == 4096


class TestAnthropicImageFallback:
    def test_build_api_kwargs_converts_multimodal_user_image_to_text(self, agent):
        agent.api_mode = "anthropic_messages"
        agent.reasoning_config = None

        api_messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": "Can you see this now?"},
                {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}},
            ],
        }]

        with (
            patch("tools.vision_tools.vision_analyze_tool", new=AsyncMock(return_value=json.dumps({"success": True, "analysis": "A cat sitting on a chair."}))),
            patch("agent.anthropic_adapter.build_anthropic_kwargs") as mock_build,
        ):
            mock_build.return_value = {"model": "claude-sonnet-4-20250514", "messages": [], "max_tokens": 4096}
            agent._build_api_kwargs(api_messages)

        kwargs = mock_build.call_args.kwargs or dict(zip(
            ["model", "messages", "tools", "max_tokens", "reasoning_config"],
            mock_build.call_args.args,
        ))
        transformed = kwargs["messages"]
        assert isinstance(transformed[0]["content"], str)
        assert "A cat sitting on a chair." in transformed[0]["content"]
        assert "Can you see this now?" in transformed[0]["content"]
        assert "https://example.com/cat.png" in transformed[0]["content"]

    def test_build_api_kwargs_reuses_cached_image_analysis_for_duplicate_images(self, agent):
        agent.api_mode = "anthropic_messages"
        agent.reasoning_config = None
        data_url = "data:image/png;base64,QUFBQQ=="

        api_messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "first"},
                    {"type": "input_image", "image_url": data_url},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "second"},
                    {"type": "input_image", "image_url": data_url},
                ],
            },
        ]

        mock_vision = AsyncMock(return_value=json.dumps({"success": True, "analysis": "A small test image."}))
        with (
            patch("tools.vision_tools.vision_analyze_tool", new=mock_vision),
            patch("agent.anthropic_adapter.build_anthropic_kwargs") as mock_build,
        ):
            mock_build.return_value = {"model": "claude-sonnet-4-20250514", "messages": [], "max_tokens": 4096}
            agent._build_api_kwargs(api_messages)

        assert mock_vision.await_count == 1


class TestFallbackAnthropicProvider:
    """Bug fix: _try_activate_fallback had no case for anthropic provider."""

    def test_fallback_to_anthropic_sets_api_mode(self, agent):
        agent._fallback_activated = False
        agent._fallback_model = {"provider": "anthropic", "model": "claude-sonnet-4-20250514"}
        agent._fallback_chain = [agent._fallback_model]
        agent._fallback_index = 0

        mock_client = MagicMock()
        mock_client.base_url = "https://api.anthropic.com/v1"
        mock_client.api_key = "sk-ant-api03-test"

        with (
            patch("agent.auxiliary_client.resolve_provider_client", return_value=(mock_client, None)),
            patch("agent.anthropic_adapter.build_anthropic_client") as mock_build,
            patch("agent.anthropic_credentials.resolve_anthropic_token", return_value=None),
        ):
            mock_build.return_value = MagicMock()
            result = agent._try_activate_fallback()

        assert result is True
        assert agent.api_mode == "anthropic_messages"
        assert agent._anthropic_client is not None
        assert agent.client is None

    def test_fallback_to_anthropic_enables_prompt_caching(self, agent):
        agent._fallback_activated = False
        agent._fallback_model = {"provider": "anthropic", "model": "claude-sonnet-4-20250514"}
        agent._fallback_chain = [agent._fallback_model]
        agent._fallback_index = 0

        mock_client = MagicMock()
        mock_client.base_url = "https://api.anthropic.com/v1"
        mock_client.api_key = "sk-ant-api03-test"

        with (
            patch("agent.auxiliary_client.resolve_provider_client", return_value=(mock_client, None)),
            patch("agent.anthropic_adapter.build_anthropic_client", return_value=MagicMock()),
            patch("agent.anthropic_credentials.resolve_anthropic_token", return_value=None),
        ):
            agent._try_activate_fallback()

        assert agent._use_prompt_caching is True


def test_quiet_spinner_allowed_with_explicit_print_fn(agent):
    agent._print_fn = lambda *_a, **_kw: None
    with patch.object(run_agent.sys.stdout, "isatty", return_value=False):
        assert agent._should_start_quiet_spinner() is True


def test_is_openai_client_closed_honors_custom_client_flag():
    assert AIAgent._is_openai_client_closed(SimpleNamespace(is_closed=True)) is True
    assert AIAgent._is_openai_client_closed(SimpleNamespace(is_closed=False)) is False


def test_is_openai_client_closed_handles_method_form():
    """Fix for issue #4377: is_closed as method (openai SDK) vs property (httpx).

    The openai SDK's is_closed is a method, not a property. Prior to this fix,
    getattr(client, "is_closed", False) returned the bound method object, which
    is always truthy, causing the function to incorrectly report all clients as
    closed and triggering unnecessary client recreation on every API call.
    """

    class MethodFormClient:
        """Mimics openai.OpenAI where is_closed() is a method."""

        def __init__(self, closed: bool):
            self._closed = closed

        def is_closed(self) -> bool:
            return self._closed

    # Method returning False - client is open
    open_client = MethodFormClient(closed=False)
    assert AIAgent._is_openai_client_closed(open_client) is False

    # Method returning True - client is closed
    closed_client = MethodFormClient(closed=True)
    assert AIAgent._is_openai_client_closed(closed_client) is True


class TestAnthropicBaseUrlPassthrough:
    """Bug fix: base_url was filtered with 'anthropic in base_url', blocking proxies."""

    def test_custom_proxy_base_url_passed_through(self):
        with (
            patch("tools.schemas.get_tool_definitions", return_value=_make_tool_defs("web_search")),
            patch("tools.schemas.check_toolset_requirements", return_value={}),
            patch("agent.anthropic_adapter.build_anthropic_client") as mock_build,
        ):
            mock_build.return_value = MagicMock()
            AIAgent(
                api_key="sk-ant-api03-test1234567890",
                base_url="https://llm-proxy.company.com/v1",
                api_mode="anthropic_messages",
                quiet_mode=True,
                skip_context_files=True,
                skip_memory=True,
            )
            call_args = mock_build.call_args
            # base_url should be passed through, not filtered out
            assert call_args[0][1] == "https://llm-proxy.company.com/v1"


class TestAnthropicCredentialRefresh:
    def test_try_refresh_anthropic_client_credentials_rebuilds_client(self):
        with (
            patch("tools.schemas.get_tool_definitions", return_value=_make_tool_defs("web_search")),
            patch("tools.schemas.check_toolset_requirements", return_value={}),
            patch("agent.anthropic_adapter.build_anthropic_client") as mock_build,
        ):
            old_client = MagicMock()
            new_client = MagicMock()
            mock_build.side_effect = [old_client, new_client]
            agent = AIAgent(
                api_key="sk-ant-oat01-stale-token",
                base_url="https://openrouter.ai/api/v1",
                api_mode="anthropic_messages",
                quiet_mode=True,
                skip_context_files=True,
                skip_memory=True,
            )

        agent._anthropic_client = old_client
        agent._anthropic_api_key = "sk-ant-oat01-stale-token"
        agent._anthropic_base_url = "https://api.anthropic.com"
        agent.provider = "anthropic"

        with (
            patch("agent.anthropic_credentials.resolve_anthropic_token", return_value="sk-ant-oat01-fresh-token"),
            patch("agent.anthropic_adapter.build_anthropic_client", return_value=new_client) as rebuild,
        ):
            assert agent._try_refresh_anthropic_client_credentials() is True

        old_client.close.assert_called_once()
        rebuild.assert_called_once_with(
            "sk-ant-oat01-fresh-token", "https://api.anthropic.com", timeout=None, provider="anthropic",
        )
        assert agent._anthropic_client is new_client
        assert agent._anthropic_api_key == "sk-ant-oat01-fresh-token"


    def test_anthropic_messages_create_preflights_refresh(self):
        with (
            patch("tools.schemas.get_tool_definitions", return_value=_make_tool_defs("web_search")),
            patch("tools.schemas.check_toolset_requirements", return_value={}),
            patch("agent.anthropic_adapter.build_anthropic_client", return_value=MagicMock()),
        ):
            agent = AIAgent(
                api_key="sk-ant-oat01-current-token",
                base_url="https://openrouter.ai/api/v1",
                api_mode="anthropic_messages",
                quiet_mode=True,
                skip_context_files=True,
                skip_memory=True,
            )

        response = SimpleNamespace(content=[])
        agent._anthropic_client = MagicMock()
        stream_cm = MagicMock()
        stream_cm.__enter__.return_value.get_final_message.return_value = response
        stream_cm.__enter__.return_value.__iter__.return_value = iter([SimpleNamespace(type="message_stop")])
        agent._anthropic_client.messages.stream.return_value = stream_cm

        with patch.object(agent, "_try_refresh_anthropic_client_credentials", return_value=True) as refresh:
            result = agent._anthropic_messages_create({"model": "claude-sonnet-4-20250514"})

        refresh.assert_called_once_with()
        agent._anthropic_client.messages.stream.assert_called_once_with(model="claude-sonnet-4-20250514")
        agent._anthropic_client.messages.create.assert_not_called()
        assert result is response

    def test_anthropic_messages_create_falls_back_when_stream_unavailable(self):
        with (
            patch("tools.schemas.get_tool_definitions", return_value=_make_tool_defs("web_search")),
            patch("tools.schemas.check_toolset_requirements", return_value={}),
            patch("agent.anthropic_adapter.build_anthropic_client", return_value=MagicMock()),
        ):
            agent = AIAgent(
                api_key="sk-ant-oat01-current-token",
                base_url="https://openrouter.ai/api/v1",
                api_mode="anthropic_messages",
                quiet_mode=True,
                skip_context_files=True,
                skip_memory=True,
            )

        response = SimpleNamespace(content=[])
        agent._anthropic_client = MagicMock()
        agent._anthropic_client.messages.stream.side_effect = RuntimeError(
            "stream is not supported by this provider"
        )
        agent._anthropic_client.messages.create.return_value = response

        with patch.object(agent, "_try_refresh_anthropic_client_credentials", return_value=False):
            result = agent._anthropic_messages_create({"model": "claude-sonnet-4-20250514"})

        agent._anthropic_client.messages.stream.assert_called_once_with(model="claude-sonnet-4-20250514")
        agent._anthropic_client.messages.create.assert_called_once_with(model="claude-sonnet-4-20250514")
        assert result is response


# ===================================================================
# _streaming_api_call tests
# ===================================================================

def _make_chunk(content=None, tool_calls=None, finish_reason=None, model="test/model"):
    """Build a SimpleNamespace mimicking an OpenAI streaming chunk."""
    delta = SimpleNamespace(content=content, tool_calls=tool_calls)
    choice = SimpleNamespace(delta=delta, finish_reason=finish_reason)
    return SimpleNamespace(model=model, choices=[choice])


def _make_tc_delta(index=0, tc_id=None, name=None, arguments=None):
    """Build a SimpleNamespace mimicking a streaming tool_call delta."""
    func = SimpleNamespace(name=name, arguments=arguments)
    return SimpleNamespace(index=index, id=tc_id, function=func)


def _provider_sse_429_text(
    code="Throttling.AllocationQuota",
    message="Allocated quota exceeded.",
):
    return (
        "id:1\n"
        "event:error\n"
        ":HTTP_STATUS/429\n"
        f'data:{{"request_id":"req-123","code":"{code}","message":"{message}"}}'
    )


def _provider_sse_error_text(status=503, code="ServiceUnavailable", message="Busy"):
    return (
        "event: error\n"
        f'data:{{"status":{status},"request_id":"req-456","code":"{code}",'
        f'"message":"{message}"}}'
    )


def _provider_bare_sse_error_text(
    code="rate_limit_exceeded",
    message="Rate limit exceeded.",
):
    return f'data: {{"error":{{"code":"{code}","message":"{message}"}}}}\n'


class TestStreamingApiCall:
    """Tests for _streaming_api_call — voice TTS streaming pipeline."""

    def test_content_assembly(self, agent):
        chunks = [
            _make_chunk(content="Hel"),
            _make_chunk(content="lo "),
            _make_chunk(content="World"),
            _make_chunk(finish_reason="stop"),
        ]
        agent.client.chat.completions.create.return_value = iter(chunks)
        callback = MagicMock()
        agent.stream_delta_callback = callback

        resp = agent._interruptible_streaming_api_call({"messages": []})

        assert resp.choices[0].message.content == "Hello World"
        assert resp.choices[0].finish_reason == "stop"
        assert callback.call_count == 3
        callback.assert_any_call("Hel")
        callback.assert_any_call("lo ")
        callback.assert_any_call("World")

    def test_error_finish_http_status_429_stream_raises_rate_limit(self, agent):
        error_text = _provider_sse_429_text()
        chunks = [
            _make_chunk(content=error_text[:5]),
            _make_chunk(content=error_text[5:]),
            _make_chunk(finish_reason="error_finish"),
        ]
        agent.client.chat.completions.create.return_value = iter(chunks)
        agent.stream_delta_callback = MagicMock()

        with pytest.raises(Exception) as exc_info:
            agent._interruptible_streaming_api_call({"messages": []})

        exc = exc_info.value
        assert getattr(exc, "status_code", None) == 429
        assert "Throttling.AllocationQuota" in str(exc)
        assert getattr(exc, "body", {})["error"]["code"] == "Throttling.AllocationQuota"
        agent.stream_delta_callback.assert_not_called()

    def test_error_finish_sse_data_status_raises_provider_status(self, agent):
        chunks = [
            _make_chunk(content=_provider_sse_error_text()),
            _make_chunk(finish_reason="error_finish"),
        ]
        agent.client.chat.completions.create.return_value = iter(chunks)
        agent.stream_delta_callback = MagicMock()

        with pytest.raises(Exception) as exc_info:
            agent._interruptible_streaming_api_call({"messages": []})

        exc = exc_info.value
        assert getattr(exc, "status_code", None) == 503
        assert getattr(exc, "body", {})["error"]["code"] == "ServiceUnavailable"
        assert "Busy" in str(exc)
        agent.stream_delta_callback.assert_not_called()

    def test_error_finish_bare_sse_error_payload_raises_provider_error(self, agent):
        chunks = [
            _make_chunk(content=_provider_bare_sse_error_text()),
            _make_chunk(finish_reason="error_finish"),
        ]
        agent.client.chat.completions.create.return_value = iter(chunks)
        agent.stream_delta_callback = MagicMock()

        with pytest.raises(Exception) as exc_info:
            agent._interruptible_streaming_api_call({"messages": []})

        exc = exc_info.value
        assert getattr(exc, "status_code", None) is None
        assert getattr(exc, "body", {})["error"]["code"] == "rate_limit_exceeded"
        assert "Rate limit exceeded" in str(exc)
        agent.stream_delta_callback.assert_not_called()

    def test_choiceless_error_chunk_raises_provider_stream_error(self, agent):
        """DeepInfra-style in-stream error: choices=None + error_type/error_message.

        Regression for #65631: the choiceless-chunk skip silently dropped
        error-bearing chunks, the stream ended empty, and the caller got a
        misleading EmptyStreamError plus pointless retries of the same bad
        request. The chunk must instead surface as ProviderStreamError so
        the classifier sees the real provider error.
        """
        err_chunk = SimpleNamespace(
            model="test/model",
            choices=None,
            error_type="400 BadRequestError",
            error_message="context length exceeded",
        )
        agent.client.chat.completions.create.return_value = iter([err_chunk])
        agent.stream_delta_callback = MagicMock()

        with pytest.raises(Exception) as exc_info:
            agent._interruptible_streaming_api_call({"messages": []})

        exc = exc_info.value
        assert type(exc).__name__ == "ProviderStreamError"
        assert getattr(exc, "status_code", None) == 400
        assert "context length exceeded" in str(exc)
        agent.stream_delta_callback.assert_not_called()

    def test_empty_usage_receipt_booked_before_stream_reopen(self, agent, monkeypatch):
        monkeypatch.setenv("HERMES_STREAM_RETRIES", "1")
        trailer = SimpleNamespace(model="test/model", choices=[], usage=SimpleNamespace(
            prompt_tokens=11, completion_tokens=2, total_tokens=13))
        seen = []

        def create(**kwargs):
            seen.append(record.call_count)
            if len(seen) == 1:
                return iter([trailer])
            return iter([_make_chunk(content="Hi"), _make_chunk(finish_reason="stop")])

        agent.client.chat.completions.create.side_effect = create
        agent.stream_delta_callback = MagicMock()
        with patch("agent.turn_usage.record_response_usage") as record:
            response = agent._interruptible_streaming_api_call({"messages": []})
        assert response.choices[0].message.content == "Hi"
        assert seen == [0, 1]  # the reopen's POST already sees the first attempt's debit
        record.assert_called_once()
        assert record.call_args.args[1] is trailer
        assert record.call_args.kwargs["accepted"] is False
        assert record.call_args.kwargs["receipt_route"][0] == agent.model

    @pytest.mark.parametrize("tail,finish,expected", [
        pytest.param([101, {}], "stop", 101, id="trailer_then_empty"),
        pytest.param([0, {}], "stop", 0, id="zero_then_empty"),
        pytest.param([75, 101, 0], "stop", 0, id="explicit_zero_supersedes"),
        pytest.param([101, {}], None, 101, id="partial_then_empty"),
        pytest.param([{}, {"input_tokens": 11, "output_tokens": 2}], "stop", 11, id="empty_then_alias"),
        pytest.param([{}, {"prompt_tokens": 11}], "stop", 11, id="empty_then_single"),
        pytest.param([{"input_tokens": 11, "output_tokens": 2}, {}], "retry", 11, id="alias_then_empty_retry"),
        pytest.param([{}, {"prompt_tokens": 11}], "retry", 11, id="empty_then_single_retry"),
    ])
    def test_counts_less_usage_never_replaces_snapshot(self, agent, monkeypatch, tail, finish, expected):
        """A parsed ``"usage": {}`` never erases or blocks an explicit snapshot (alias, single counter, zero)."""
        from openai._models import construct_type
        from openai.types.chat.chat_completion_chunk import ChatCompletionChunk
        from agent.usage_pricing import normalize_usage
        monkeypatch.setenv("HERMES_STREAM_RETRIES", "1")
        answer = [_make_chunk(content="Hi"), _make_chunk(finish_reason="stop")]
        chunks = ([] if finish == "retry" else answer[:1] + [_make_chunk(finish_reason=finish)]) + [construct_type(
            type_=ChatCompletionChunk, value=dict(id="c", created=1, object="chat.completion.chunk", model="test/model",
            choices=[], usage=u if isinstance(u, dict) else dict(prompt_tokens=u, completion_tokens=2))) for u in tail]
        agent.client.chat.completions.create.side_effect = [iter(chunks), iter(answer)]
        with patch("agent.turn_usage.record_response_usage") as record:
            response = agent._interruptible_streaming_api_call({"messages": []})
        assert response.choices[0].message.content == "Hi"
        usage = record.call_args.args[1].usage if finish == "retry" else response.usage  # retry: booked receipt
        assert normalize_usage(usage).input_tokens == expected

    def test_late_receipt_after_request_close_is_dropped(self, agent):
        from agent.chat_completion_helpers import _StreamingCall
        call = _StreamingCall(agent, {"messages": []}, None)
        call._ledger_closed = True
        call._hold_receipt(2, SimpleNamespace(usage=SimpleNamespace(prompt_tokens=5, completion_tokens=1)))
        with patch("agent.turn_usage.record_response_usage") as record:
            call._book_owned_receipts()
        record.assert_not_called()

    @pytest.mark.parametrize("platform", ["cron", "cli"])  # inline and worker request paths
    @pytest.mark.parametrize("probe", ["ok", "probe_503", "stop_on_booking"])
    def test_trailer_before_stream_5xx_booked_before_unmask_probe(self, agent, monkeypatch, platform, probe):
        """A metered trailer before an in-stream 5xx is debited once, before the probe POST, never as the probe's."""
        from openai._models import construct_type
        from openai.types.chat.chat_completion_chunk import ChatCompletionChunk
        import agent.turn_usage as tu
        monkeypatch.setenv("HERMES_STREAM_RETRIES", "1")
        agent.platform, agent._stream_5xx_probe_ts, seen = platform, None, []
        usage = lambda p, c: dict(prompt_tokens=p, completion_tokens=c, total_tokens=p + c)
        trailer = construct_type(type_=ChatCompletionChunk, value=dict(id="c", created=1, object="chat.completion.chunk",
            model="test/model", choices=[], usage=usage(11, 2)))
        stats = lambda: [agent.session_prompt_tokens, agent.session_completion_tokens]

        def create(**kw):
            seen.append((bool(kw.get("stream")), stats()))
            if kw.get("stream"):
                return iter([trailer, SimpleNamespace(model="test/model", choices=[], error_type="503", error_message="busy")])
            if probe == "probe_503":
                raise type("ProbeErr", (Exception,), {"status_code": 503})("probe busy")
            reply = _mock_response(content="probe", finish_reason="stop")
            reply.usage = SimpleNamespace(**usage(17, 3))
            return reply

        agent.client.chat.completions.create.side_effect = create
        if probe == "stop_on_booking":
            monkeypatch.setattr(tu, "record_response_usage", lambda a, r, _orig=tu.record_response_usage, **kw: (
                _orig(a, r, **kw), setattr(a, "_interrupt_requested", True))[0])
        if probe == "ok":
            assert agent._interruptible_streaming_api_call({"messages": []}).choices[0].message.content == "probe"
        else:
            with pytest.raises(InterruptedError if probe == "stop_on_booking" else Exception, match="nterrupt|busy"):
                agent._interruptible_streaming_api_call({"messages": []})
        expected = [(True, [0, 0])] + ([] if probe == "stop_on_booking" else [(False, [11, 2])])
        assert seen == expected  # a stop during booking buys no probe; the probe POST already sees the debit
        assert stats() == [11, 2]  # booked exactly once, never claimed by (or lost to) the probe reply

    @pytest.mark.parametrize("platform", ["cron", "cli"])  # inline and worker request paths
    @pytest.mark.parametrize("fault", [TimeoutError, KeyboardInterrupt])
    def test_late_monitor_fault_keeps_completed_response(self, agent, platform, fault):
        """A watchdog dying after the answer completed must not trigger a resend; SIGINT still wins."""
        from agent.chat_completion_helpers import _StreamingCall
        agent.platform = platform
        agent.client.chat.completions.create.side_effect = lambda **kw: iter(
            [_make_chunk(content="Hi"), _make_chunk(finish_reason="stop")])

        def late_fault(self):
            self._call_done.wait(5)
            raise fault("monitor died late")

        with patch.object(_StreamingCall, "_poll_until_done", late_fault):
            if fault is KeyboardInterrupt:
                with pytest.raises(KeyboardInterrupt):
                    agent._interruptible_streaming_api_call({"messages": []})
            else:
                response = agent._interruptible_streaming_api_call({"messages": []})
                assert response.choices[0].message.content == "Hi"
        assert agent.client.chat.completions.create.call_count == 1

    def test_choiceless_usage_only_chunk_still_skipped(self, agent):
        """Usage-only final chunks (choices empty, no error fields) keep flowing."""
        usage = SimpleNamespace(prompt_tokens=1, completion_tokens=2, total_tokens=3)
        chunks = [
            _make_chunk(content="Hi"),
            _make_chunk(finish_reason="stop"),
            SimpleNamespace(model="test/model", choices=[], usage=usage),
        ]
        agent.client.chat.completions.create.return_value = iter(chunks)
        agent.stream_delta_callback = MagicMock()

        resp = agent._interruptible_streaming_api_call({"messages": []})

        assert resp.choices[0].message.content == "Hi"
        assert resp.choices[0].finish_reason == "stop"

    def test_named_non_json_sse_error_preserves_provider_message(self, agent):
        """SDK-level plain-text SSE errors retain their actionable message."""
        import httpx
        from openai import OpenAI, Stream
        from openai.types.chat import ChatCompletionChunk
        from agent.chat_completion_helpers import ProviderStreamError
        from agent.error_classifier import PROVIDER_STREAM_NON_JSON_ERROR_CODE

        provider_message = (
            "request validation failed: unsupported reasoning_effort"
        )
        request = httpx.Request(
            "POST",
            "https://provider.example/v1/chat/completions",
        )
        response = httpx.Response(
            200,
            request=request,
            headers={"x-request-id": "req-plain-text"},
            content=(
                f"event: error\ndata: {provider_message}\n\n"
            ).encode(),
        )
        agent.stream_delta_callback = MagicMock()

        with OpenAI(api_key="test-key", max_retries=0) as sdk_client:
            stream = Stream(
                cast_to=ChatCompletionChunk,
                response=response,
                client=sdk_client,
            )
            agent.client.chat.completions.create.return_value = stream

            with pytest.raises(ProviderStreamError) as exc_info:
                agent._interruptible_streaming_api_call({"messages": []})

        exc = exc_info.value
        assert exc.status_code is None
        assert exc.body["error"]["code"] == PROVIDER_STREAM_NON_JSON_ERROR_CODE
        assert exc.body["error"]["message"] == provider_message
        assert exc.raw_text == provider_message
        assert exc.response.headers["x-request-id"] == "req-plain-text"
        assert isinstance(exc.__cause__, json.JSONDecodeError)
        agent.stream_delta_callback.assert_not_called()

    def test_named_non_json_sse_error_force_redacts_secrets(self, agent):
        """SDK-level SSE errors cannot expose credentials in exceptions."""
        import httpx
        from openai import OpenAI, Stream
        from openai.types.chat import ChatCompletionChunk
        from agent.chat_completion_helpers import ProviderStreamError

        secret = "sk-" + ("a" * 48)
        request = httpx.Request(
            "POST",
            "https://provider.example/v1/chat/completions",
        )
        response = httpx.Response(
            200,
            request=request,
            content=(
                "event: error\n"
                f"data: request validation failed: token={secret}\n\n"
            ).encode(),
        )
        agent.stream_delta_callback = MagicMock()

        with patch("agent.redact._REDACT_ENABLED", False):
            with OpenAI(api_key="test-key", max_retries=0) as sdk_client:
                stream = Stream(
                    cast_to=ChatCompletionChunk,
                    response=response,
                    client=sdk_client,
                )
                agent.client.chat.completions.create.return_value = stream

                with pytest.raises(ProviderStreamError) as exc_info:
                    agent._interruptible_streaming_api_call({"messages": []})

        assert secret not in str(exc_info.value)
        assert secret not in exc_info.value.raw_text
        assert secret not in exc_info.value.body["error"]["message"]
        assert "sk-" in exc_info.value.body["error"]["message"]
        agent.stream_delta_callback.assert_not_called()

    def test_provider_error_prefix_like_normal_text_flushes_to_callback(self, agent):
        chunks = [
            _make_chunk(content="id: product-42\n"),
            _make_chunk(content="is ready"),
            _make_chunk(finish_reason="stop"),
        ]
        agent.client.chat.completions.create.return_value = iter(chunks)
        agent.stream_delta_callback = MagicMock()

        resp = agent._interruptible_streaming_api_call({"messages": []})

        assert resp.choices[0].message.content == "id: product-42\nis ready"
        assert [
            call.args[0] for call in agent.stream_delta_callback.call_args_list
        ] == ["id: product-42\n", "is ready"]

    def test_full_bailian_sse_error_example_with_stop_is_literal_text(self, agent):
        error_text = _provider_sse_429_text(message="Example error payload.")
        split_at = len(error_text) // 2
        chunks = [
            _make_chunk(content=error_text[:split_at]),
            _make_chunk(content=error_text[split_at:]),
            _make_chunk(finish_reason="stop"),
        ]
        agent.client.chat.completions.create.return_value = iter(chunks)
        agent.stream_delta_callback = MagicMock()

        resp = agent._interruptible_streaming_api_call({"messages": []})

        assert resp.choices[0].message.content == error_text
        assert [
            call.args[0] for call in agent.stream_delta_callback.call_args_list
        ] == [error_text[:split_at], error_text[split_at:]]

    def test_bare_sse_error_payload_with_stop_is_literal_text(self, agent):
        error_text = _provider_bare_sse_error_text(message="Example error payload.")
        chunks = [
            _make_chunk(content=error_text),
            _make_chunk(finish_reason="stop"),
        ]
        agent.client.chat.completions.create.return_value = iter(chunks)
        agent.stream_delta_callback = MagicMock()

        resp = agent._interruptible_streaming_api_call({"messages": []})

        assert resp.choices[0].message.content == error_text
        assert [
            call.args[0] for call in agent.stream_delta_callback.call_args_list
        ] == [error_text]

    def test_bare_sse_error_payload_without_finish_reason_is_literal_text(self, agent):
        error_text = _provider_bare_sse_error_text(message="Example error payload.")
        chunks = [_make_chunk(content=error_text)]
        agent.client.chat.completions.create.return_value = iter(chunks)
        agent.stream_delta_callback = MagicMock()

        resp = agent._interruptible_streaming_api_call({"messages": []})

        assert resp.choices[0].message.content == error_text
        # Current main treats every text-only stream without a terminal finish
        # signal as a partial response. The SSE-shaped text remains literal,
        # but is withheld from the callback so the retry path can own delivery.
        assert resp.choices[0].finish_reason == "length"
        agent.stream_delta_callback.assert_not_called()

    def test_run_conversation_retries_stream_error_finish_rate_limit(self, agent):
        first_attempt = iter([
            _make_chunk(content=_provider_sse_429_text()),
            _make_chunk(finish_reason="error_finish"),
        ])
        second_attempt = iter([
            _make_chunk(content="Recovered"),
            _make_chunk(finish_reason="stop"),
        ])
        agent.client.chat.completions.create.side_effect = [first_attempt, second_attempt]
        agent.stream_delta_callback = MagicMock()
        agent._persist_session = lambda *args, **kwargs: None
        agent._save_trajectory = lambda *args, **kwargs: None

        import agent.conversation_loop as _conversation_loop
        import agent.retry_utils as _retry_utils

        with (
            patch.object(_retry_utils, "jittered_backoff", return_value=0.0),
            patch.object(
                _retry_utils,
                "adaptive_rate_limit_backoff",
                return_value=(0.0, None),
            ),
            patch.object(_conversation_loop.time, "sleep", return_value=None),
        ):
            result = agent.run_conversation("hello")

        assert result["completed"] is True
        assert result["final_response"] == "Recovered"
        assert agent.client.chat.completions.create.call_count == 2
        assert not any(
            "HTTP_STATUS/429" in str(call.args[0])
            for call in agent.stream_delta_callback.call_args_list
        )

    def test_tool_call_accumulation(self, agent):
        # Per OpenAI streaming spec, function names are delivered atomically
        # in the first chunk; only `arguments` is fragmented across chunks.
        # The accumulator uses assignment for names (immune to MiniMax/NIM
        # resends of the full name) and `+=` for arguments.
        chunks = [
            _make_chunk(tool_calls=[_make_tc_delta(0, "call_1", "web_search", '{"q":')]),
            _make_chunk(tool_calls=[_make_tc_delta(0, None, None, '"test"}')]),
            _make_chunk(finish_reason="tool_calls"),
        ]
        agent.client.chat.completions.create.return_value = iter(chunks)

        resp = agent._interruptible_streaming_api_call({"messages": []})

        tc = resp.choices[0].message.tool_calls
        assert len(tc) == 1
        assert tc[0].function.name == "web_search"
        assert tc[0].function.arguments == '{"q":"test"}'
        assert tc[0].id == "call_1"

    def test_multiple_tool_calls(self, agent):
        chunks = [
            _make_chunk(tool_calls=[_make_tc_delta(0, "call_a", "search", '{}')]),
            _make_chunk(tool_calls=[_make_tc_delta(1, "call_b", "read", '{}')]),
            _make_chunk(finish_reason="tool_calls"),
        ]
        agent.client.chat.completions.create.return_value = iter(chunks)

        resp = agent._interruptible_streaming_api_call({"messages": []})

        tc = resp.choices[0].message.tool_calls
        assert len(tc) == 2
        assert tc[0].function.name == "search"
        assert tc[1].function.name == "read"

    def test_truncated_tool_call_args_no_finish_reason_routes_to_stub(self, agent):
        # Stream delivers a tool call with incomplete JSON args and then ENDS
        # with no finish_reason (the SSE just stops — no terminator, no
        # [DONE]).  This is an upstream mid-tool-call drop, NOT an output cap.
        # The builder must route it through the partial-stream-stub path
        # (id=PARTIAL_STREAM_STUB_ID, tool_calls=None so it can't execute,
        # finish_reason=length so the loop's continuation machinery fires with
        # chunking guidance) rather than stamping a normal 'length' truncation.
        from hermes_constants import PARTIAL_STREAM_STUB_ID
        chunks = [
            _make_chunk(tool_calls=[_make_tc_delta(0, "call_1", "write_file", '{"path":"x.txt","content":"hel')]),
        ]
        agent.client.chat.completions.create.return_value = iter(chunks)

        resp = agent._interruptible_streaming_api_call({"messages": []})

        assert resp.id == PARTIAL_STREAM_STUB_ID
        assert resp.choices[0].finish_reason == "length"
        assert resp.choices[0].message.tool_calls is None
        assert getattr(resp, "_dropped_tool_names", None) == ["write_file"]

    def test_truncated_tool_call_args_with_length_finish_reason_upgrades(self, agent):
        # Control: when the provider explicitly reports finish_reason='length'
        # alongside incomplete tool args, it IS a genuine output cap.  Keep the
        # existing behaviour — tool_calls preserved, finish_reason 'length' —
        # so the max_tokens-boost truncation retry path still applies.
        chunks = [
            _make_chunk(tool_calls=[_make_tc_delta(0, "call_1", "write_file", '{"path":"x.txt","content":"hel')]),
            _make_chunk(finish_reason="length"),
        ]
        agent.client.chat.completions.create.return_value = iter(chunks)

        resp = agent._interruptible_streaming_api_call({"messages": []})

        tc = resp.choices[0].message.tool_calls
        assert len(tc) == 1
        assert tc[0].function.name == "write_file"
        assert tc[0].function.arguments == '{"path":"x.txt","content":"hel'
        assert resp.choices[0].finish_reason == "length"

    @pytest.mark.parametrize("finish_reason", [None, "tool_calls"])
    def test_cut_tool_args_are_repaired_only_once_the_provider_finished(self, agent, finish_reason):
        # Cut after the first digit of "timeout": 600. Every string is closed, so the
        # prefix repairs to valid JSON that carries timeout=6. Without a finish_reason
        # nothing says the model was done: retry, never run what happened to arrive.
        from hermes_constants import PARTIAL_STREAM_STUB_ID
        raw = '{"command": "make deploy", "timeout": 6'
        chunks = [_make_chunk(tool_calls=[_make_tc_delta(0, "call_1", "terminal", raw)])]
        if finish_reason:
            chunks.append(_make_chunk(finish_reason=finish_reason))
        agent.client.chat.completions.create.return_value = iter(chunks)

        resp = agent._interruptible_streaming_api_call({"messages": []})

        if finish_reason is None:
            assert resp.id == PARTIAL_STREAM_STUB_ID
            assert resp.choices[0].message.tool_calls is None
            assert resp._dropped_tool_names == ["terminal"]
        else:
            args = resp.choices[0].message.tool_calls[0].function.arguments
            assert json.loads(args) == {"command": "make deploy", "timeout": 6}

    def test_ollama_reused_index_separate_tool_calls(self, agent):
        """Ollama sends every tool call at index 0 with different ids.

        Without the fix, names and arguments get concatenated into one slot.
        """
        chunks = [
            _make_chunk(tool_calls=[_make_tc_delta(0, "call_a", "search", '{"q":"hello"}')]),
            # Second tool call at the SAME index 0, but different id
            _make_chunk(tool_calls=[_make_tc_delta(0, "call_b", "read_file", '{"path":"x.py"}')]),
            _make_chunk(finish_reason="tool_calls"),
        ]
        agent.client.chat.completions.create.return_value = iter(chunks)

        resp = agent._interruptible_streaming_api_call({"messages": []})

        tc = resp.choices[0].message.tool_calls
        assert len(tc) == 2, f"Expected 2 tool calls, got {len(tc)}: {[t.function.name for t in tc]}"
        assert tc[0].function.name == "search"
        assert tc[0].function.arguments == '{"q":"hello"}'
        assert tc[0].id == "call_a"
        assert tc[1].function.name == "read_file"
        assert tc[1].function.arguments == '{"path":"x.py"}'
        assert tc[1].id == "call_b"

    def test_ollama_reused_index_streamed_args(self, agent):
        """Ollama with streamed arguments across multiple chunks at same index."""
        chunks = [
            _make_chunk(tool_calls=[_make_tc_delta(0, "call_a", "search", '{"q":')]),
            _make_chunk(tool_calls=[_make_tc_delta(0, None, None, '"hello"}')]),
            # New tool call, same index 0
            _make_chunk(tool_calls=[_make_tc_delta(0, "call_b", "read", '{}')]),
            _make_chunk(finish_reason="tool_calls"),
        ]
        agent.client.chat.completions.create.return_value = iter(chunks)

        resp = agent._interruptible_streaming_api_call({"messages": []})

        tc = resp.choices[0].message.tool_calls
        assert len(tc) == 2
        assert tc[0].function.name == "search"
        assert tc[0].function.arguments == '{"q":"hello"}'
        assert tc[1].function.name == "read"
        assert tc[1].function.arguments == '{}'

    def test_content_and_tool_calls_together(self, agent):
        chunks = [
            _make_chunk(content="I'll search"),
            _make_chunk(tool_calls=[_make_tc_delta(0, "call_1", "search", '{}')]),
            _make_chunk(finish_reason="tool_calls"),
        ]
        agent.client.chat.completions.create.return_value = iter(chunks)

        resp = agent._interruptible_streaming_api_call({"messages": []})

        assert resp.choices[0].message.content == "I'll search"
        assert len(resp.choices[0].message.tool_calls) == 1

    def test_empty_content_returns_none(self, agent):
        chunks = [_make_chunk(finish_reason="stop")]
        agent.client.chat.completions.create.return_value = iter(chunks)

        resp = agent._interruptible_streaming_api_call({"messages": []})

        assert resp.choices[0].message.content is None
        assert resp.choices[0].message.tool_calls is None

    @pytest.mark.parametrize("carrier", ["reasoning_content", "reasoning"])
    def test_reasoning_only_in_delta_model_extra_counts_as_stream_output(self, agent, carrier):
        """Reasoning that reaches the stream only via ``delta.model_extra`` is real output:
        the empty-stream guard must not fire and the text must survive (#56516)."""
        def _extra_delta(text):
            return SimpleNamespace(content=None, tool_calls=None, model_extra={carrier: text})

        chunks = [
            SimpleNamespace(model="m", choices=[SimpleNamespace(delta=_extra_delta("thinking "), finish_reason=None)]),
            SimpleNamespace(model="m", choices=[SimpleNamespace(delta=_extra_delta("only"), finish_reason="length")]),
        ]
        agent.client.chat.completions.create.return_value = iter(chunks)

        resp = agent._interruptible_streaming_api_call({"messages": []})

        assert resp.choices[0].message.content is None
        assert resp.choices[0].message.reasoning_content == "thinking only"
        assert resp.choices[0].finish_reason == "length"

    def test_final_response_object_replays_reasoning_from_model_extra(self, agent):
        """The 'completed response instead of an iterator' branch reads reasoning through the
        same ``model_extra`` fallback as the delta path, so it is still shown (#56516)."""
        message = SimpleNamespace(content="done", tool_calls=None, model_extra={"reasoning": "thought"})
        final = SimpleNamespace(model="m", choices=[SimpleNamespace(message=message, finish_reason="stop")])
        agent.client.chat.completions.create.return_value = final
        agent.reasoning_callback = MagicMock()

        resp = agent._interruptible_streaming_api_call({"messages": []})

        assert resp is final
        agent.reasoning_callback.assert_called_once_with("thought")

    def test_model_name_captured(self, agent):
        chunks = [
            _make_chunk(content="Hi", model="gpt-4o"),
            _make_chunk(finish_reason="stop", model="gpt-4o"),
        ]
        agent.client.chat.completions.create.return_value = iter(chunks)

        resp = agent._interruptible_streaming_api_call({"messages": []})

        assert resp.model == "gpt-4o"

    def test_stream_kwarg_injected(self, agent):
        chunks = [_make_chunk(content="x"), _make_chunk(finish_reason="stop")]
        agent.client.chat.completions.create.return_value = iter(chunks)

        agent._interruptible_streaming_api_call({"messages": [], "model": "test"})

        call_kwargs = agent.client.chat.completions.create.call_args
        assert call_kwargs[1].get("stream") is True or call_kwargs.kwargs.get("stream") is True

    def test_api_exception_propagates_no_non_streaming_fallback(self, agent):
        """When streaming fails before any deltas, error propagates to the main retry loop."""
        agent.client.chat.completions.create.side_effect = ConnectionError("fail")
        # Prevent stream retry logic from replacing the mock client
        with patch.object(agent, "_replace_primary_openai_client", return_value=False):
            # The fallback also uses the same client, so it'll fail too
            with pytest.raises(ConnectionError, match="fail"):
                agent._interruptible_streaming_api_call({"messages": []})


# ===================================================================
# Interrupt _vprint force=True verification
# ===================================================================


# ===================================================================
# Anthropic interrupt handler in _interruptible_api_call
# ===================================================================


class TestAnthropicInterruptHandler:
    """_interruptible_api_call must handle Anthropic mode when interrupted."""


    def test_interruptible_anthropic_interrupt_never_closes_shared_client(self, agent):
        """#67142: a non-streaming Anthropic interrupt must abort the
        request-local client from the poll thread, never close/rebuild the
        shared _anthropic_client (which raced a live SSL BIO and corrupted an
        unrelated SQLite DB via TLS-FD recycling).

        Replaces the former source-reading assertion (which asserted the old,
        now-removed rebuild-on-interrupt behavior) with a behavior test.
        """
        from agent.chat_completion_helpers import interruptible_api_call

        agent.api_mode = "anthropic_messages"
        agent._interrupt_requested = False
        agent._anthropic_client = MagicMock()
        agent._rebuild_anthropic_client = MagicMock()
        request_client = MagicMock()
        agent._create_request_anthropic_client = MagicMock(return_value=request_client)
        aborted = threading.Event()
        agent._abort_request_anthropic_client = MagicMock(
            side_effect=lambda *_a, **_k: aborted.set()
        )
        agent._close_request_anthropic_client = MagicMock()

        def _create(_api_kwargs, *, client):
            assert client is request_client
            agent._interrupt_requested = True
            aborted.wait(timeout=2.0)
            raise RuntimeError("forced close would have happened")

        agent._anthropic_messages_create = MagicMock(side_effect=_create)

        t0 = time.time()
        with pytest.raises(InterruptedError):
            interruptible_api_call(agent, {"model": "x", "messages": []})
        elapsed = time.time() - t0

        assert elapsed < 3.0, f"interrupt took {elapsed:.1f}s — should be near-instant"
        # The shared client is never closed/rebuilt from the poll thread.
        agent._anthropic_client.close.assert_not_called()
        agent._rebuild_anthropic_client.assert_not_called()
        # The poll (stranger) thread aborts the request-local client's socket.
        agent._abort_request_anthropic_client.assert_called_once_with(
            request_client, reason="interrupt_abort"
        )


# ---------------------------------------------------------------------------
# A contentless SSE keepalive frame must not kill the turn
# ---------------------------------------------------------------------------


class TestEmptySSEFrameTurnRecovery:
    """A degraded gateway answers every streaming request with a contentless ``data:``
    frame. The SDK turns that into ``JSONDecodeError(doc='')`` → ``Provider stream returned
    non-JSON SSE data`` and the turn died after 3 identical streaming retries. The turn must
    instead complete on the automatic non-streaming retry."""

    def test_turn_completes_on_the_non_streaming_retry(self, agent):
        import httpx
        from openai import OpenAI, Stream
        from openai.types.chat import ChatCompletionChunk

        request = httpx.Request("POST", "https://gw.example/v1/chat/completions")
        empty_frame = httpx.Response(
            200, request=request, headers={"x-request-id": "req-empty"}, content=b"data:\n\n"
        )
        # The real SDK decoder, so the test exercises the exact production rejection.
        agent.client.chat.completions.create.return_value = Stream(
            cast_to=ChatCompletionChunk,
            response=empty_frame,
            client=OpenAI(api_key="test-key", max_retries=0),
        )
        agent.stream_delta_callback = MagicMock()  # a consumer: the loop prefers streaming

        attempts = []

        def _non_streaming(api_kwargs):
            attempts.append("non_streaming")
            return _mock_response(content="Recovered")

        agent._interruptible_api_call = _non_streaming
        agent._persist_session = lambda *args, **kwargs: None
        agent._save_trajectory = lambda *args, **kwargs: None
        warnings = []
        agent.status_callback = lambda kind, message: warnings.append((kind, message))

        with patch("agent.retry_utils.jittered_backoff", return_value=0.0):
            result = agent.run_conversation("hello")

        assert result["completed"] is True
        assert result["final_response"] == "Recovered"
        assert agent._disable_streaming is True
        # Exactly one retry, and it went out on the non-streaming channel: the stream was
        # attempted once and never re-entered (the old behaviour retried it 3 times).
        assert attempts == ["non_streaming"]
        assert agent.client.chat.completions.create.call_count == 1
        assert any(kind == "warn" for kind, _msg in warnings)


# ---------------------------------------------------------------------------
# Bugfix: stream_callback forwarding for non-streaming providers
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Bugfix: API-only user message prefixes must not persist
# ---------------------------------------------------------------------------


class TestPersistUserMessageOverride:
    """Synthetic API-only user prefixes should never leak into transcripts."""

    def test_persist_session_rewrites_current_turn_user_message(self, agent):
        agent._session_db = MagicMock()
        agent.session_id = "session-123"
        agent._last_flushed_db_idx = 0
        agent._persist_user_message_idx = 0
        agent._persist_user_message_override = "Hello there"
        messages = [
            {
                "role": "user",
                "content": (
                    "[Voice input — respond concisely and conversationally, "
                    "2-3 sentences max. No code blocks or markdown.] Hello there"
                ),
            },
            {"role": "assistant", "content": "Hi!"},
        ]

        agent._persist_session(messages, [])

        # The original messages list must NOT be mutated — the persist
        # override is applied only to the DB row (resolved inside the flush
        # chokepoint), so the live list keeps the original content for the
        # API call (#48677).
        assert (
            messages[0]["content"]
            == "[Voice input — respond concisely and conversationally, "
            "2-3 sentences max. No code blocks or markdown.] Hello there"
        )
        # But the DB write must get the override.
        batch = agent._session_db.append_messages_batch.call_args_list[0].kwargs[
            "messages"
        ]
        assert batch[0]["content"] == "Hello there"


class TestReasoningReplayForStrictProviders:
    """Assistant replay must preserve provider-native reasoning fields."""

    def _setup_agent(self, agent):
        agent._cached_system_prompt = "You are helpful."
        agent._use_prompt_caching = False
        agent.compression_enabled = False
        agent.save_trajectories = False

    def test_kimi_tool_replay_includes_space_reasoning_content(self, agent):
        self._setup_agent(agent)
        agent.base_url = "https://api.kimi.com/coding/v1"
        agent._base_url_lower = agent.base_url.lower()
        agent.provider = "kimi-coding"

        prior_assistant = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "terminal", "arguments": "{\"command\":\"date\"}"},
                }
            ],
        }
        tool_result = {"role": "tool", "tool_call_id": "c1", "content": "Tue Apr 21"}
        final_resp = _mock_response(content="done", finish_reason="stop")
        agent.client.chat.completions.create.return_value = final_resp

        with (
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation(
                "next step",
                conversation_history=[prior_assistant, tool_result],
            )

        assert result["completed"] is True
        sent_messages = agent.client.chat.completions.create.call_args.kwargs["messages"]
        replayed_assistant = next(msg for msg in sent_messages if msg.get("role") == "assistant")
        assert replayed_assistant["role"] == "assistant"
        assert replayed_assistant["tool_calls"][0]["function"]["name"] == "terminal"
        assert "reasoning_content" in replayed_assistant
        assert replayed_assistant["reasoning_content"] == " "

    def test_explicit_reasoning_content_beats_normalized_reasoning_on_replay(self, agent):
        self._setup_agent(agent)
        # Precedence (explicit reasoning_content wins over the 'reasoning'
        # field) only matters on a provider that echoes reasoning_content
        # back — strict providers strip the field entirely. Pin a
        # reasoning provider so the precedence is observable.
        agent.base_url = "https://api.kimi.com/coding/v1"
        agent._base_url_lower = agent.base_url.lower()
        agent.provider = "kimi-coding"
        prior_assistant = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "web_search", "arguments": "{\"q\":\"test\"}"},
                }
            ],
            "reasoning": "summary reasoning",
            "reasoning_content": "provider-native scratchpad",
        }
        tool_result = {"role": "tool", "tool_call_id": "c1", "content": "ok"}
        final_resp = _mock_response(content="done", finish_reason="stop")
        agent.client.chat.completions.create.return_value = final_resp

        with (
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation(
                "next step",
                conversation_history=[prior_assistant, tool_result],
            )

        assert result["completed"] is True
        sent_messages = agent.client.chat.completions.create.call_args.kwargs["messages"]
        replayed_assistant = next(msg for msg in sent_messages if msg.get("role") == "assistant")
        assert replayed_assistant["reasoning_content"] == "provider-native scratchpad"


# ---------------------------------------------------------------------------
# Bugfix: _vprint force=True on error messages during TTS
# ---------------------------------------------------------------------------


class TestVprintForceOnErrors:
    """Error/warning messages must be visible during streaming TTS."""

    def test_forced_message_shown_during_tts(self, agent):
        agent._stream_callback = lambda x: None
        printed = []
        with patch("builtins.print", side_effect=lambda *a, **kw: printed.append(a)):
            agent._vprint("error msg", force=True)
        assert len(printed) == 1


class TestNormalizeCodexDictArguments:
    """_normalize_codex_response must produce valid JSON strings for tool
    call arguments, even when the Responses API returns them as dicts."""

    def _make_codex_response(self, item_type, arguments, item_status="completed"):
        """Build a minimal Responses API response with a single tool call."""
        item = SimpleNamespace(
            type=item_type,
            status=item_status,
        )
        if item_type == "function_call":
            item.name = "web_search"
            item.arguments = arguments
            item.call_id = "call_abc123"
            item.id = "fc_abc123"
        elif item_type == "custom_tool_call":
            item.name = "web_search"
            item.input = arguments
            item.call_id = "call_abc123"
            item.id = "fc_abc123"
        return SimpleNamespace(
            output=[item],
            status="completed",
        )

    def test_function_call_dict_arguments_produce_valid_json(self, agent):
        """dict arguments from function_call must be serialised with
        json.dumps, not str(), so downstream json.loads() succeeds."""
        args_dict = {"query": "weather in NYC", "units": "celsius"}
        response = self._make_codex_response("function_call", args_dict)
        msg, _ = _normalize_codex_response(response)
        tc = msg.tool_calls[0]
        parsed = json.loads(tc.function.arguments)
        assert parsed == args_dict


    def test_string_arguments_unchanged(self, agent):
        """String arguments must pass through without modification."""
        args_str = '{"query": "test"}'
        response = self._make_codex_response("function_call", args_str)
        msg, _ = _normalize_codex_response(response)
        tc = msg.tool_calls[0]
        assert tc.function.arguments == args_str


# ---------------------------------------------------------------------------
# OAuth flag and nudge counter fixes (salvaged from PR #1797)
# ---------------------------------------------------------------------------


class TestOAuthFlagAfterCredentialRefresh:
    """_is_anthropic_oauth must update when token type changes during refresh."""

    def test_oauth_flag_updates_api_key_to_oauth(self, agent):
        """Refreshing from API key to OAuth token must set flag to True."""
        agent.api_mode = "anthropic_messages"
        agent.provider = "anthropic"
        agent._anthropic_api_key = "sk-ant-api-old"
        agent._anthropic_client = MagicMock()
        agent._is_anthropic_oauth = False

        with (
            patch("agent.anthropic_credentials.resolve_anthropic_token",
                  return_value="sk-ant-setup-oauth-token"),
            patch("agent.anthropic_adapter.build_anthropic_client",
                  return_value=MagicMock()),
        ):
            result = agent._try_refresh_anthropic_client_credentials()

        assert result is True
        assert agent._is_anthropic_oauth is True

    def test_oauth_flag_updates_oauth_to_api_key(self, agent):
        """Refreshing from OAuth to API key must set flag to False."""
        agent.api_mode = "anthropic_messages"
        agent.provider = "anthropic"
        agent._anthropic_api_key = "sk-ant-setup-old"
        agent._anthropic_client = MagicMock()
        agent._is_anthropic_oauth = True

        with (
            patch("agent.anthropic_credentials.resolve_anthropic_token",
                  return_value="sk-ant-api03-new-key"),
            patch("agent.anthropic_adapter.build_anthropic_client",
                  return_value=MagicMock()),
        ):
            result = agent._try_refresh_anthropic_client_credentials()

        assert result is True
        assert agent._is_anthropic_oauth is False


class TestFallbackSetsOAuthFlag:
    """_try_activate_fallback must set _is_anthropic_oauth for Anthropic fallbacks."""

    def test_fallback_to_anthropic_oauth_sets_flag(self, agent):
        agent._fallback_activated = False
        agent._fallback_model = {"provider": "anthropic", "model": "claude-sonnet-4-6"}
        agent._fallback_chain = [agent._fallback_model]
        agent._fallback_index = 0

        mock_client = MagicMock()
        mock_client.base_url = "https://api.anthropic.com/v1"
        mock_client.api_key = "sk-ant-setup-oauth-token"

        with (
            patch("agent.auxiliary_client.resolve_provider_client",
                  return_value=(mock_client, None)),
            patch("agent.anthropic_adapter.build_anthropic_client",
                  return_value=MagicMock()),
            patch("agent.anthropic_credentials.resolve_anthropic_token",
                  return_value=None),
        ):
            result = agent._try_activate_fallback()

        assert result is True
        assert agent._is_anthropic_oauth is True

    def test_fallback_to_anthropic_api_key_clears_flag(self, agent):
        agent._fallback_activated = False
        agent._fallback_model = {"provider": "anthropic", "model": "claude-sonnet-4-6"}
        agent._fallback_chain = [agent._fallback_model]
        agent._fallback_index = 0

        mock_client = MagicMock()
        mock_client.base_url = "https://api.anthropic.com/v1"
        mock_client.api_key = "sk-ant-api03-regular-key"

        with (
            patch("agent.auxiliary_client.resolve_provider_client",
                  return_value=(mock_client, None)),
            patch("agent.anthropic_adapter.build_anthropic_client",
                  return_value=MagicMock()),
            patch("agent.anthropic_credentials.resolve_anthropic_token",
                  return_value=None),
        ):
            result = agent._try_activate_fallback()

        assert result is True
        assert agent._is_anthropic_oauth is False


class TestMemoryContextSanitization:
    """sanitize_context() helper correctness — used at provider boundaries."""


    def test_sanitize_context_strips_full_block(self):
        """Helper-level: a string with an embedded memory-context block is
        cleaned to just the surrounding text.  Used by build_memory_context_block
        (input-validation) and by plugins on their own backend boundary."""
        from session_rules.turns import sanitize_context
        user_text = "how is the honcho working"
        injected = (
            user_text + "\n\n"
            "<memory-context>\n"
            "[System note: The following is recalled memory context, "
            "NOT new user input. Treat as informational background data.]\n\n"
            "## User Representation\n"
            "[2026-01-13 02:13:00] stale observation about AstroMap\n"
            "</memory-context>"
        )
        result = sanitize_context(injected)
        assert "memory-context" not in result.lower()
        assert "stale observation" not in result
        assert "how is the honcho working" in result

"""Regression tests for the universal "unsupported temperature" retry in
``agent.auxiliary_client``.

Auxiliary callers (context compression, session search,
web extract summarisation, etc.) hardcode ``temperature=0.3`` for historical
reasons. Several provider/model combinations reject ``temperature`` with a
400:

  * OpenAI Responses (gpt-5/o-series reasoning models)
  * Copilot Responses (reasoning models)
  * OpenRouter reasoning models (gpt-5.5, some anthropic via OAI-compat)
  * Anthropic Opus 4.7+ via OpenAI-compat endpoints
  * Kimi/Moonshot (server-managed)

``_fixed_temperature_for_model`` catches Kimi up front, and
``build_chat_completion_kwargs`` drops temperature for Anthropic Opus 4.7+,
but the same backend can accept ``temperature`` for some models and reject
it for others (for example gpt-5.4 accepts but gpt-5.5 rejects on the same
endpoint). An allow/deny-list is not maintainable across providers.

The universal fix is reactive: when a call returns an
``Unsupported parameter: temperature`` 400, retry once without temperature.
These tests lock in that behaviour for both sync and async paths.
"""

from unittest.mock import patch, MagicMock, AsyncMock

import pytest

from agent.auxiliary_client import (
    OMIT_TEMPERATURE,
    _TEMPERATURE_REJECTED_ROUTES,
    _build_call_kwargs,
    _fixed_temperature_for_model,
    call_llm,
    async_call_llm,
    _is_unsupported_parameter_error,
)
from agent.error_classifier import FailoverReason, classify_api_error

_MISTRAL_TEMPERATURE_400 = (
    "Error code: 400 - {'object': 'error', 'message': 'temperature is controlled by reasoning_effort for "
    "this model; omit it or use 1.0.', 'type': 'invalid_request_invalid_args', 'param': None, 'code': '3051'}"
)


class _Bad400(Exception):
    status_code = 400


@pytest.fixture(autouse=True)
def _forget_rejected_routes():
    _TEMPERATURE_REJECTED_ROUTES.clear()
    yield
    _TEMPERATURE_REJECTED_ROUTES.clear()


@pytest.mark.parametrize("model", ["gpt-5.5", "openai/gpt-5.5-pro", "o3-mini", "o4-mini"])
def test_openai_default_only_families_omit_temperature_up_front(model):
    """#51083: OpenAI reasoning families 400 on temperature != 1, so the first request already omits
    it instead of paying a rejected round-trip; gpt-5-chat and gpt-4.1 still get the caller's value."""
    assert _fixed_temperature_for_model(model) is OMIT_TEMPERATURE
    kwargs = _build_call_kwargs("openai-api", model, [{"role": "user", "content": "hi"}], temperature=0.1)
    assert "temperature" not in kwargs
    for accepts in ("gpt-5-chat-latest", "gpt-4.1"):
        assert _build_call_kwargs("openai-api", accepts, [], temperature=0.1)["temperature"] == 0.1


@pytest.mark.parametrize("model", ["gemini-3.6-flash", "google/gemini-3.7-flash", "gemini-4-argon"])
def test_gemini_36_plus_omits_temperature_up_front(model):
    """Gemini 3.6+ deprecated the sampling controls (temperature/top_p/top_k); omit temperature up
    front instead of sending a dead (or, on some surfaces, rejected) parameter. Older Gemini
    families (2.x, 3.0-3.5) keep the caller's value."""
    assert _fixed_temperature_for_model(model) is OMIT_TEMPERATURE
    kwargs = _build_call_kwargs("gemini", model, [{"role": "user", "content": "hi"}], temperature=0.3)
    assert "temperature" not in kwargs
    for keeps in ("gemini-2.5-flash", "gemini-3.5-flash-lite", "gemini-3-pro", "gemini-3.1-pro"):
        assert _fixed_temperature_for_model(keeps) is None
        assert _build_call_kwargs("gemini", keeps, [], temperature=0.3)["temperature"] == 0.3


def test_route_that_rejected_temperature_omits_it_next_call():
    """#51083: after one ``unsupported_value`` on temperature the route+model is remembered and the
    next call sends a single request without it; a different model on the route is unaffected."""
    client = MagicMock()
    client.base_url = "https://relay.example/v1"
    client.chat.completions.create.side_effect = [
        RuntimeError("Error code: 400 - {'error': {'message': \"Unsupported value: 'temperature' does not support 0.1 with this model. Only the default (1) value is supported.\", 'param': 'temperature', 'code': 'unsupported_value'}}"),
        _dummy_response(), _dummy_response(), _dummy_response()]
    with (
        patch("agent.auxiliary_client._resolve_task_provider_model",
              return_value=("custom", "relay-model-x", None, None, None)),
        patch("agent.auxiliary_client._get_cached_client", return_value=(client, "relay-model-x")),
        patch("agent.auxiliary_client._validate_llm_response", side_effect=lambda resp, _task, **_kw: resp),
    ):
        call_llm(task="vision", messages=[{"role": "user", "content": "a"}], temperature=0.1)
        call_llm(task="vision", messages=[{"role": "user", "content": "b"}], temperature=0.1)
    calls = client.chat.completions.create.call_args_list
    assert [c.kwargs.get("temperature") for c in calls] == [0.1, None, None]
    assert _fixed_temperature_for_model("relay-model-y", "https://relay.example/v1", "custom") is None


def test_route_memory_keyed_on_effective_base_url_when_client_has_none():
    """The rejection is recorded under the same key the kwargs builder looks up: when the client
    exposes no ``base_url`` but the task resolved one, the resolved URL is the effective key, so the
    second call still omits temperature instead of paying the 400 again."""
    client = MagicMock()
    client.base_url = None
    client.chat.completions.create.side_effect = [
        RuntimeError("Error code: 400 - {'error': {'message': \"Unsupported value: 'temperature' does not support 0.1 with this model. Only the default (1) value is supported.\", 'param': 'temperature', 'code': 'unsupported_value'}}"),
        _dummy_response(), _dummy_response(), _dummy_response()]
    with (
        patch("agent.auxiliary_client._resolve_task_provider_model",
              return_value=("custom", "relay-model-x", "https://relay.example/v1", "k", None)),
        patch("agent.auxiliary_client._get_cached_client", return_value=(client, "relay-model-x")),
        patch("agent.auxiliary_client._validate_llm_response", side_effect=lambda resp, _task, **_kw: resp),
    ):
        call_llm(task="compression", messages=[{"role": "user", "content": "a"}], temperature=0.1)
        call_llm(task="compression", messages=[{"role": "user", "content": "b"}], temperature=0.1)
    calls = client.chat.completions.create.call_args_list
    assert [c.kwargs.get("temperature") for c in calls] == [0.1, None, None]


def test_mistral_reasoning_then_temperature_rejection_recovers():
    """#173225: the model refuses ``reasoning_effort: none``, then the hardcoded temperature on the
    retry; the third request carries neither and succeeds."""
    client = MagicMock(base_url="https://api.mistral.ai/v1")

    def create(**kwargs):
        if "reasoning_effort" in kwargs:
            raise _Bad400("Error code: 400 - reasoning_effort none is not supported for this model")
        if "temperature" in kwargs:
            raise _Bad400(_MISTRAL_TEMPERATURE_400)
        return _dummy_response()

    client.chat.completions.create.side_effect = create
    with (
        patch("agent.auxiliary_client._resolve_task_provider_model",
              return_value=("custom", "mistral-5-0-flash", "https://api.mistral.ai/v1", "k", None)),
        patch("agent.auxiliary_client._get_cached_client", return_value=(client, "mistral-5-0-flash")),
        patch("agent.auxiliary_client._validate_llm_response", side_effect=lambda resp, _task, **_kw: resp),
        patch("agent.auxiliary_client._try_payment_fallback", return_value=None),
    ):
        assert call_llm(task="approval", messages=[{"role": "user", "content": "a"}], temperature=0,
                        reasoning_config={"enabled": False}) == {"ok": True}
    sent = [c.kwargs for c in client.chat.completions.create.call_args_list]
    assert [(k.get("reasoning_effort"), k.get("temperature")) for k in sent] == [("none", 0), (None, 0), (None, None)]


def test_mistral_temperature_rejection_is_not_a_reasoning_rejection_in_the_main_loop():
    """The main loop answers a reasoning rejection by dropping the effort and keeping the temperature,
    which cannot fix this 400, so the wording stays out of the shared classifier markers."""
    result = classify_api_error(_Bad400(_MISTRAL_TEMPERATURE_400), provider="custom", model="mistral-5-0-flash")
    assert (result.reason, result.retryable, result.should_fallback) == (FailoverReason.format_error, False, True)


class TestIsUnsupportedTemperatureError:
    """The detector must match the phrasings providers actually return."""

    @pytest.mark.parametrize("message", [
        # OpenAI / Codex Responses
        "HTTP 400: Unsupported parameter: temperature",
        "Error code: 400 - {'error': {'message': \"Unsupported parameter: 'temperature'\"}}",
        # Copilot / OpenAI error-code form
        "Error code: 400 - {'error': {'code': 'unsupported_parameter', 'param': 'temperature'}}",
        # OpenRouter-style
        "Provider returned error: temperature is not supported for this model",
        "this model does not support temperature",
        # Anthropic-style via OAI-compat
        "temperature: unknown parameter",
        # Some gateways
        "unrecognized request argument supplied: temperature",
        # Mistral reasoning models (mistral-5-0-flash with reasoning_effort)
        _MISTRAL_TEMPERATURE_400,
    ])
    def test_matches_real_provider_messages(self, message):
        assert _is_unsupported_parameter_error(RuntimeError(message), "temperature") is True

    @pytest.mark.parametrize("message", [
        # Unrelated 400s must NOT trigger a silent-retry
        "HTTP 400: Invalid value: 'tool'. Supported values are: 'assistant'...",
        "max_tokens is too large for this model",
        "Rate limit exceeded",
        "Connection reset by peer",
        # Temperature value error is a different class of problem
        "temperature must be between 0 and 2",
    ])
    def test_does_not_match_unrelated_errors(self, message):
        assert _is_unsupported_parameter_error(RuntimeError(message), "temperature") is False


def _dummy_response():
    # The real code calls _validate_llm_response which inspects
    # response.choices[0].message.  The tests here patch that out, so
    # any sentinel object is fine.
    return {"ok": True}


class TestCallLlmUnsupportedTemperatureRetry:
    """``call_llm`` retries once without temperature and returns on success."""

    def _setup(self, first_exc):
        client = MagicMock()
        client.base_url = "https://api.openai.com/v1"
        client.chat.completions.create.side_effect = [first_exc, _dummy_response()]
        return client

    def test_retries_once_without_temperature(self):
        client = self._setup(RuntimeError("HTTP 400: Unsupported parameter: temperature"))

        with (
            patch("agent.auxiliary_client._resolve_task_provider_model",
                  return_value=("openai-codex", "relay-model-x", None, None, None)),
            patch("agent.auxiliary_client._get_cached_client",
                  return_value=(client, "relay-model-x")),
            patch("agent.auxiliary_client._validate_llm_response",
                  side_effect=lambda resp, _task, **_kw: resp),
        ):
            result = call_llm(
                task="compression",
                messages=[{"role": "user", "content": "remember this"}],
                temperature=0.3,
                max_tokens=500,
            )

        assert result == {"ok": True}
        assert client.chat.completions.create.call_count == 2
        first_kwargs = client.chat.completions.create.call_args_list[0].kwargs
        retry_kwargs = client.chat.completions.create.call_args_list[1].kwargs
        assert first_kwargs["temperature"] == 0.3
        assert "temperature" not in retry_kwargs
        # max_tokens is intentionally omitted on OpenAI-compatible endpoints
        # (#34530) — auxiliary calls let the model max out its own output — so
        # it must be absent in BOTH the first and retry kwargs. Use a kwarg that
        # actually survives (model) to prove the retry preserves the rest.
        assert "max_tokens" not in first_kwargs
        assert "max_tokens" not in retry_kwargs
        assert retry_kwargs["model"] == first_kwargs["model"]

    def test_non_temperature_400_does_not_retry_as_temperature(self):
        """Unrelated 400s (e.g. bad tool role) must not silently drop temp."""
        client = MagicMock()
        client.base_url = "https://api.openai.com/v1"
        non_temp_err = RuntimeError(
            "HTTP 400: Invalid value: 'tool'. Supported values are: 'assistant'..."
        )
        client.chat.completions.create.side_effect = non_temp_err

        with (
            patch("agent.auxiliary_client._resolve_task_provider_model",
                  return_value=("openai-codex", "relay-model-x", None, None, None)),
            patch("agent.auxiliary_client._get_cached_client",
                  return_value=(client, "relay-model-x")),
            patch("agent.auxiliary_client._validate_llm_response",
                  side_effect=lambda resp, _task, **_kw: resp),
            patch("agent.auxiliary_client._try_payment_fallback",
                  return_value=None),
        ):
            with pytest.raises(RuntimeError, match="Invalid value"):
                call_llm(
                    task="compression",
                    messages=[{"role": "user", "content": "x"}],
                    temperature=0.3,
                    max_tokens=500,
                )
        # Should NOT have retried (non-temperature 400 doesn't match)
        assert client.chat.completions.create.call_count == 1

    def test_no_retry_when_temperature_not_in_kwargs(self):
        """If caller didn't send temperature, don't invent a temperature-retry."""
        client = MagicMock()
        client.base_url = "https://api.openai.com/v1"
        # Provider complains about temperature even though we didn't send it.
        # (Pathological but possible with misleading error text.)  The guard
        # ``"temperature" in kwargs`` must prevent an unnecessary retry.
        err = RuntimeError("HTTP 400: Unsupported parameter: temperature")
        client.chat.completions.create.side_effect = err

        with (
            patch("agent.auxiliary_client._resolve_task_provider_model",
                  return_value=("openai-codex", "relay-model-x", None, None, None)),
            patch("agent.auxiliary_client._get_cached_client",
                  return_value=(client, "relay-model-x")),
            patch("agent.auxiliary_client._validate_llm_response",
                  side_effect=lambda resp, _task, **_kw: resp),
            patch("agent.auxiliary_client._try_payment_fallback",
                  return_value=None),
        ):
            with pytest.raises(RuntimeError):
                call_llm(
                    task="compression",
                    messages=[{"role": "user", "content": "x"}],
                    temperature=None,  # explicit: no temperature sent
                    max_tokens=500,
                )
        assert client.chat.completions.create.call_count == 1


class TestAsyncCallLlmUnsupportedTemperatureRetry:
    """``async_call_llm`` mirror of the sync retry semantics."""

    @pytest.mark.asyncio
    async def test_async_retries_once_without_temperature(self):
        client = MagicMock()
        client.base_url = "https://api.openai.com/v1"
        client.chat.completions.create = AsyncMock(side_effect=[
            RuntimeError("HTTP 400: Unsupported parameter: temperature"),
            _dummy_response(),
        ])

        with (
            patch("agent.auxiliary_client._resolve_task_provider_model",
                  return_value=("openai-codex", "relay-model-x", None, None, None)),
            patch("agent.auxiliary_client._get_cached_client",
                  return_value=(client, "relay-model-x")),
            patch("agent.auxiliary_client._validate_llm_response",
                  side_effect=lambda resp, _task, **_kw: resp),
        ):
            result = await async_call_llm(
                task="session_search",
                messages=[{"role": "user", "content": "query"}],
                temperature=0.3,
                max_tokens=500,
            )

        assert result == {"ok": True}
        assert client.chat.completions.create.await_count == 2
        first_kwargs = client.chat.completions.create.call_args_list[0].kwargs
        retry_kwargs = client.chat.completions.create.call_args_list[1].kwargs
        assert first_kwargs["temperature"] == 0.3
        assert "temperature" not in retry_kwargs
        # max_tokens is intentionally omitted on OpenAI-compatible endpoints
        # (#34530); assert it's absent and that model survives the retry.
        assert "max_tokens" not in first_kwargs
        assert "max_tokens" not in retry_kwargs
        assert retry_kwargs["model"] == first_kwargs["model"]

    @pytest.mark.asyncio
    async def test_async_non_temperature_400_does_not_retry(self):
        client = MagicMock()
        client.base_url = "https://api.openai.com/v1"
        client.chat.completions.create = AsyncMock(
            side_effect=RuntimeError("HTTP 400: Invalid value: 'tool'"),
        )

        with (
            patch("agent.auxiliary_client._resolve_task_provider_model",
                  return_value=("openai-codex", "relay-model-x", None, None, None)),
            patch("agent.auxiliary_client._get_cached_client",
                  return_value=(client, "relay-model-x")),
            patch("agent.auxiliary_client._validate_llm_response",
                  side_effect=lambda resp, _task, **_kw: resp),
            patch("agent.auxiliary_client._try_payment_fallback",
                  return_value=None),
        ):
            with pytest.raises(RuntimeError, match="Invalid value"):
                await async_call_llm(
                    task="session_search",
                    messages=[{"role": "user", "content": "x"}],
                    temperature=0.3,
                    max_tokens=500,
                )
        assert client.chat.completions.create.await_count == 1

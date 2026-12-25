"""The aux-summary fallback must actually reach the main model (#123362).

``_fallback_to_main_for_compression`` clears ``summary_model``, but an omitted route makes
``call_llm(task="compression")`` re-resolve ``auxiliary.compression`` from config — the model
that just failed — so the retry re-fails and later attempts abort without a second fallback.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.context_compressor import ContextCompressor, pin_summary_route


def _compressor():
    with patch("agent.context_compressor.get_model_context_length", return_value=100000):
        return ContextCompressor(
            model="main-model", provider="main-provider", quiet_mode=True,
            base_url="https://main.example/v1", api_key="sk-MAIN-SECRET",
            summary_model_override="quota-exhausted-aux",
        )


def _access_error():
    error = Exception("Error code: 403 - model is not available in the current token plan")
    error.status_code = 403
    return error


def test_access_failed_aux_falls_back_to_named_main_route():
    ok = MagicMock()
    ok.choices = [MagicMock()]
    ok.choices[0].message.content = "summary via main model"
    compressor = _compressor()

    with patch("agent.context_compressor.call_llm", side_effect=[_access_error(), ok]) as mock_call:
        summary = compressor._generate_summary([
            {"role": "user", "content": "do something"}, {"role": "assistant", "content": "ok"},
        ])

    assert summary is not None and "summary via main model" in summary
    first, second = mock_call.call_args_list
    assert first.kwargs.get("model") == "quota-exhausted-aux"
    assert (second.kwargs.get("model"), second.kwargs.get("provider")) == ("main-model", "main-provider")


def test_fallen_back_route_names_main_for_micro_and_never_rides_into_a_pin():
    compressor = _compressor()
    compressor._fallback_to_main_for_compression(_access_error(), "failed")
    captured = {}

    def _capture(**kwargs):
        captured.clear()
        captured.update(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content="merged " * 20), finish_reason="stop")])

    with patch("agent.auxiliary_client.call_llm", side_effect=_capture), patch.object(
        compressor, "_build_micro_summary_prompt", return_value=[{"role": "user", "content": "x"}]
    ):
        compressor._micro_summarize_one("an exchange")

    assert (captured.get("model"), captured.get("provider")) == ("main-model", "main-provider")

    # A KEYLESS stall-fallback pin (local server) replaces the whole route: the main key never rides along.
    pin = {"provider": "custom", "model": "llama3", "base_url": "http://other-host:8080/v1", "api_key": None}
    with patch("agent.context_compressor.call_llm", side_effect=_capture), pin_summary_route(pin):
        compressor._call_summary_llm([{"role": "user", "content": "prompt"}], 0.0)

    assert {k: captured.get(k) for k in ("provider", "model", "base_url", "api_key")} == {
        "provider": "custom", "model": "llama3", "base_url": "http://other-host:8080/v1", "api_key": None,
    }
    assert "sk-MAIN-SECRET" not in repr({k: v for k, v in captured.items() if k != "main_runtime"})


def _summary_error(compressor, route, message, finish_reason="stop"):
    def respond(*, route_info, **kwargs):
        route_info.update(route)
        return {"choices": [{"message": message, "finish_reason": finish_reason}]}

    with patch("agent.context_compressor.call_llm", respond), pytest.raises(RuntimeError) as exc:
        compressor._call_summary_llm([{"role": "user", "content": "prompt"}], 0.0)
    return str(exc.value)


@pytest.mark.parametrize(
    "message, finish_reason, reason",
    [
        ({"content": ""}, "stop", "empty content"),
        ({"content": "placeholder", "refusal": "declined"}, "stop", "refusal content"),
        ({"content": "partial"}, "length", "finish_reason=length"),
    ],
)
def test_invalid_summary_names_the_resolved_route(message, finish_reason, reason):
    compressor = ContextCompressor(model="gpt-5.6", provider="openai-codex", quiet_mode=True)
    route = {"provider": "deepseek", "model": "deepseek-chat"}
    error = _summary_error(compressor, route, message, finish_reason)

    assert reason in error
    assert "(provider=deepseek model=deepseek-chat)" in error
    assert "openai-codex" not in error
    assert "gpt-5.6" not in error


@pytest.mark.parametrize(
    "provider, summary_model, route, expected",
    [
        ("", "", {}, "provider=auto model=gpt-5.6"),
        ("main-provider", "aux-model", {}, "provider=main-provider model=aux-model"),
        ("main-provider", "aux-model", {"model": "resolved"}, "provider=main-provider model=resolved"),
        ("", "", {"provider": "  ", "model": "  "}, "provider=auto model=gpt-5.6"),
        ("", "aux-model", {"provider": "deepseek"}, "provider=deepseek model=aux-model"),
    ],
)
def test_summary_error_falls_back_per_missing_route_field(provider, summary_model, route, expected):
    compressor = ContextCompressor(
        model="gpt-5.6", provider=provider, summary_model_override=summary_model, quiet_mode=True,
    )

    assert f"empty content ({expected})" in _summary_error(compressor, route, {"content": ""})


def test_truncated_auto_summary_and_failed_main_retry_name_their_own_routes(caplog):
    compressor = ContextCompressor(
        model="gpt-5.6", provider="openai-codex", quiet_mode=True, config_context_length=100_000,
    )

    def respond(*, route_info, provider=None, model=None, **kwargs):
        if model is None:
            route_info.update(provider="deepseek", model="deepseek-chat")
            return {"choices": [{"message": {"content": "partial"}, "finish_reason": "length"}]}
        route_info.update(provider=provider, model=model)
        return {"choices": [{"message": {"content": ""}}]}

    with patch("agent.context_compressor.call_llm", side_effect=respond) as call:
        result = compressor._generate_summary([{"role": "user", "content": "prompt"}])

    assert result is None
    assert call.call_count == 2
    (fallback,) = (msg for msg in caplog.messages if "Falling back to main model" in msg)
    assert "Summary model 'deepseek-chat'" in fallback
    assert "finish_reason=length" in fallback
    assert "(provider=deepseek model=deepseek-chat)" in fallback
    assert "Falling back to main model 'gpt-5.6'" in fallback
    assert "empty content (provider=openai-codex model=gpt-5.6)" in (compressor._last_summary_error or "")

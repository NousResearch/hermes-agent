"""Regression tests for the reasoning-model stale-timeout floor (issue #52217).

Reasoning models (Nemotron 3 Ultra, OpenAI o1/o3, Anthropic Opus 4.x
thinking, DeepSeek R1, Qwen QwQ, xAI Grok reasoning) routinely exceed
the 180s / 90s chat-model stale-timeout defaults during their
thinking phase.  Hermes's default cloud-stream stale detector
(``HERMES_STREAM_STALE_TIMEOUT`` = 180s) and non-stream detector
(``HERMES_API_CALL_STALE_TIMEOUT`` = 90s) both fire before the
upstream proxy's idle timeout on a healthy reasoning stream.  Result:
the user sees ``API call failed after 3 retries: [Errno 32] Broken
pipe`` for every Nemotron 3 Ultra turn.

These tests pin the floor's behavior:

1. ``get_reasoning_stale_timeout_floor`` returns the right floor for
   every key in the allowlist, ``None`` for every negative case
   (gpt-4o, olmo-1, etc.), and longest-substring-first wins on
   shared prefixes (``o3-mini-`` > ``o3-``).
2. The non-stream resolver at
   ``run_agent.py:AIAgent._resolved_api_call_stale_timeout_base``
   consults the floor at priority 4 (after explicit user config,
   provider config, and env var; before the 90s default), and
   returns ``uses_implicit_default=False`` so the local-endpoint
   short-circuit in ``_compute_non_stream_stale_timeout`` does not
   disable stale detection for a reasoning model running on a local
   NIM endpoint.
3. The stream stale-timeout resolution (mirrored here as in
   ``test_stream_read_timeout_floor.py`` because the real builder
   lives inside a worker thread) consults the floor after the
   context-size scaling block, raising the timeout for reasoning
   models without lowering it for non-reasoning models.
"""

from __future__ import annotations

from pathlib import Path



# ── pure-function resolver ────────────────────────────────────────────────









def test_nemotron_super_reasoning_floor_matches_existing_super_family():
    from agent.reasoning_timeouts import get_reasoning_stale_timeout_floor as floor

    assert floor("nvidia/nemotron-3.5-super-vl-120b-a12b") == floor("nvidia/nemotron-3-super-120b-a12b") is not None


def test_floor_matching_is_vendor_prefix_and_variant_suffix_transparent():
    """A routed/vendor-prefixed or -variant/:sku slug resolves to its family's floor,
    while a look-alike community derivative does not match at all."""
    from agent.reasoning_timeouts import get_reasoning_stale_timeout_floor as floor

    assert floor("openai/o3-mini") == floor("o3-mini") is not None
    assert floor("gpt-5.6-sol-900k") == floor("gpt-5.6-sol") is not None
    assert floor("thinkingmachines/inkling:free") == floor("thinkingmachines/inkling") is not None
    assert floor("openai/gpt-4o") is None


def test_minimax_m2_reasoning_models_get_floor_but_non_reasoning_minimax_does_not():
    """MiniMax M2.x thinks >180s before first content (#62353); VL/chat variants don't."""
    from agent.reasoning_timeouts import get_reasoning_stale_timeout_floor as floor

    assert floor("minimax/minimax-m2.7") == floor("minimax-m2.5") == 300.0
    for slug in ("minimax/minimax-vl", "minimax-chat", "some-minimax-m2-fork"):
        assert floor(slug) is None, slug


def test_mythos_models_get_their_fable_twins_floor():
    """Mythos models have the same specs as their Fable twins, so they need the same floor."""
    from agent.reasoning_timeouts import get_reasoning_stale_timeout_floor as floor

    for mythos in ("claude-mythos-5-2", "anthropic/claude-mythos-5.2", "claude-mythos-5-1"):
        assert floor(mythos) == floor(mythos.replace("mythos", "fable")) is not None, mythos


# ── integration: _resolved_api_call_stale_timeout_base ─────────────────────


def _write_config(tmp_path: Path, body: str) -> None:
    (tmp_path / "config.yaml").write_text(body or "{}\n", encoding="utf-8")


def _make_agent(tmp_path: Path, **overrides):
    from run_agent import AIAgent
    kwargs = dict(
        model="gpt-5.5",
        provider="openai-codex",
        api_key="sk-dummy",
        base_url="https://chatgpt.com/backend-api/codex",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
        platform="cli",
    )
    kwargs.update(overrides)
    return AIAgent(**kwargs)










def test_non_reasoning_model_keeps_default(monkeypatch, tmp_path):
    """GPT-5 (non-reasoning) without env var / config -> 90s default, implicit."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / ".env").write_text("", encoding="utf-8")
    monkeypatch.delenv("HERMES_API_CALL_STALE_TIMEOUT", raising=False)
    _write_config(tmp_path, "")

    # No provider config, no env var, no floor match -> 90s implicit default.
    import run_agent
    monkeypatch.setattr(run_agent, "get_provider_stale_timeout", lambda *a, **k: None)

    agent = _make_agent(
        tmp_path,
        provider="openai",
        base_url="https://api.openai.com/v1",
        model="gpt-5.5",
    )
    base, implicit = agent._resolved_api_call_stale_timeout_base()
    assert base == 90.0
    assert implicit is True


def test_gpt_5_6_floor_reaches_non_stream_and_stream_resolvers(monkeypatch, tmp_path):
    """Small GPT-5.6 requests get the reasoning floor on both request paths."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_API_CALL_STALE_TIMEOUT", raising=False)
    _write_config(tmp_path, "")

    import run_agent
    from agent.chat_completion_helpers import _cloud_stale_timeout
    from agent.reasoning_timeouts import get_reasoning_stale_timeout_floor

    monkeypatch.setattr(run_agent, "get_provider_stale_timeout", lambda *a, **k: None)
    agent = _make_agent(tmp_path, model="gpt-5.6-sol")

    assert agent._resolved_api_call_stale_timeout_base() == (600.0, False)
    assert _cloud_stale_timeout(180.0, {"model": "gpt-5.6-sol", "input": "small"}) == 600.0
    assert get_reasoning_stale_timeout_floor("vendor/my-gpt-5.6-sol") is None
    assert get_reasoning_stale_timeout_floor("gpt-5.60-sol") is None
    # Non-reasoning OpenAI chat line stays on the defaults (#103802 control case).
    for chat_model in ("gpt-4.1", "gpt-4o", "gpt-5.1-chat-latest"):
        assert get_reasoning_stale_timeout_floor(chat_model) is None
        assert _cloud_stale_timeout(180.0, {"model": chat_model, "input": "small"}) == 180.0

    monkeypatch.setattr(run_agent, "get_provider_stale_timeout", lambda *a, **k: 900.0)
    assert agent._resolved_api_call_stale_timeout_base() == (900.0, False)
    assert _cloud_stale_timeout(900.0, {"model": "gpt-5.6-sol", "input": "small"}) == 900.0


def test_explicit_provider_stale_timeout_wins_over_context_tier_and_reasoning_floor(monkeypatch, tmp_path):
    """``providers.<id>.stale_timeout_seconds`` must be able to SHORTEN patience (#115024):
    a 60s explicit value on a >50k-token request for a reasoning model stays 60s, while the
    same request with no explicit value still gets the 240s tier / 600s floor (control)."""
    from types import SimpleNamespace

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_STREAM_STALE_TIMEOUT", raising=False)
    from agent.chat_completion_helpers import _derive_stream_stale_timeout

    api_kwargs = {"model": "gpt-5.6-sol", "messages": [{"role": "user", "content": "word " * 60_000}]}
    agent = SimpleNamespace(provider="custom", model="gpt-5.6-sol", base_url="https://api.example.invalid/v1")

    _write_config(tmp_path, "providers:\n  custom:\n    stale_timeout_seconds: 60\n")
    assert _derive_stream_stale_timeout(agent, api_kwargs) == 60.0

    _write_config(tmp_path, "")
    assert _derive_stream_stale_timeout(agent, api_kwargs) == 600.0


def test_gemini_reasoning_models_get_stale_floor_and_disconnect_timeout_classification(monkeypatch, tmp_path):
    """Gemini 2.5 Pro and Gemini 3/4 thinking models buffer tool-call JSON on streamGenerateContent,
    so they need reasoning stale-timeout floors on stream + non-stream paths and must classify
    mid-stream gateway disconnects on large sessions as transport timeouts rather than overflow."""
    import httpx
    import openai

    import run_agent
    from agent.chat_completion_helpers import _cloud_stale_timeout
    from agent.error_classifier import FailoverReason, classify_api_error
    from agent.reasoning_timeouts import get_reasoning_stale_timeout_floor as floor

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_API_CALL_STALE_TIMEOUT", raising=False)
    _write_config(tmp_path, "")
    monkeypatch.setattr(run_agent, "get_provider_stale_timeout", lambda *a, **k: None)

    for pro_slug in (
        "gemini-2.5-pro",
        "google/gemini-2.5-pro-preview-06-05",
        "google/gemini-3-pro-preview",
        "google/gemini-3.1-pro-preview",
        "gemini-3.1-pro:nitro",
        "google/gemini-4-carbon",
    ):
        assert floor(pro_slug) == 600.0, pro_slug
        assert _cloud_stale_timeout(180.0, {"model": pro_slug, "messages": []}) == 600.0, pro_slug

    for flash_3_slug in (
        "gemini-3-flash",
        "google/gemini-3-flash-preview",
        "google/gemini-3.8-flash",
        "google/gemini-3.1-flash-lite-preview",
    ):
        assert floor(flash_3_slug) == 300.0, flash_3_slug
        assert _cloud_stale_timeout(180.0, {"model": flash_3_slug, "messages": []}) == 300.0, flash_3_slug

    agent = _make_agent(tmp_path, provider="openrouter", base_url="https://openrouter.ai/api/v1", model="google/gemini-3.1-pro-preview")
    assert agent._resolved_api_call_stale_timeout_base() == (600.0, False)

    for non_reasoning in ("gemini-2.0-flash", "google/gemini-2.0-flash-001", "gemini-1.5-pro", "google/gemma-3-27b-it", "vendor/my-gemini-3-pro", "gemini-30-flash"):
        assert floor(non_reasoning) is None, non_reasoning

    disconnect = openai.APIError("Network connection lost.", request=httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions"), body=None)
    for thinking_model in ("google/gemini-2.5-pro", "google/gemini-3.1-pro-preview", "google/gemini-3-flash-preview"):
        verdict = classify_api_error(
            disconnect,
            provider="openrouter",
            model=thinking_model,
            approx_tokens=180_000,
            context_length=200_000,
            num_messages=250,
        )
        assert verdict.reason == FailoverReason.timeout, thinking_model
        assert verdict.should_compress is False, thinking_model

    control_verdict = classify_api_error(
        disconnect,
        provider="openrouter",
        model="google/gemini-2.0-flash-001",
        approx_tokens=180_000,
        context_length=200_000,
        num_messages=250,
    )
    assert control_verdict.reason == FailoverReason.context_overflow
    assert control_verdict.should_compress is True

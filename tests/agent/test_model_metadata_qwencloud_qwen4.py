"""QwenCloud (DashScope / Token Plan) serves qwen4-max and qwen3.8-flash with a 1M window.

Both answer on the Anthropic-compatible Token Plan endpoint (live-verified 2026-12-07) and the
model-studio docs list Context=1M for each (alibabacloud.com/help/en/model-studio/text-generation-model).
Without a catalog entry the picker falls to the 131,072 ``qwen`` catch-all, and pre-entry builds
persisted that value in the context cache — both must resolve 1M offline.
"""

from agent.model_metadata import DEFAULT_CONTEXT_LENGTHS, _longest_key_match, _stale_pre_catalog_cache_entry


def test_qwencloud_qwen4_and_flash_offline_windows_are_1m():
    for model in ("qwen4-max", "qwen4.0-max", "qwen3.8-flash", "qwen3.8-max"):
        hit = _longest_key_match(DEFAULT_CONTEXT_LENGTHS, model)
        assert hit is not None and hit[1] == 1_000_000, model


def test_qwen4_catch_all_value_persisted_before_the_fix_is_dropped():
    """A build that fell through to the 131,072 ``qwen`` catch-all must not pin it after the entry lands."""
    assert _stale_pre_catalog_cache_entry("qwen4-max", 131_072)
    assert _stale_pre_catalog_cache_entry("qwen4.0-max", 131_072)


def test_qwencloud_catalog_offers_the_two_models():
    from hermes_cli.models_catalog_static import _PROVIDER_MODELS

    for provider in ("alibaba", "alibaba-cn", "alibaba-token-plan", "alibaba-token-plan-cn"):
        models = _PROVIDER_MODELS[provider]
        assert "qwen4-max" in models, provider
        assert "qwen3.8-flash" in models, provider


def test_qwen4_gets_preserve_thinking_on_dashscope():
    """The API defaults preserve_thinking to true for qwen4-max and needs the full reasoning
    history replayed; Hermes must send the toggle like the 3.6-3.8 families."""
    from agent.reasoning_effort import dashscope_preserve_thinking_extras

    assert dashscope_preserve_thinking_extras("qwen4-max") == {"preserve_thinking": True}
    assert dashscope_preserve_thinking_extras("qwen3.8-flash") == {"preserve_thinking": True}

"""Bare ``custom`` + explicit base_url (the direct-alias rung) must keep ``model.api_mode``.

#180500: the rung hardcoded ``api_mode=None``, so ``_custom_runtime`` fell back to URL detection.
For a LAN/loopback gateway (``http://127.0.0.1:8080``) that is ``chat_completions`` even when the
block configured ``api_mode: anthropic_messages`` — the wrong wire protocol.

The mode belongs to the block's own endpoint and its configured model: the plain custom route's
own guard still applies (a stale ``codex_responses`` on a chat-only relay is dropped, a
host-mandated transport kept), and a ``model_aliases:`` entry at another URL or a different model
pointed at the same gateway must not inherit it.
"""

from types import SimpleNamespace

import pytest

from hermes_cli import runtime_provider as rp

LOOPBACK = "http://127.0.0.1:8080"
ANTHROPIC_HOST = "https://api.anthropic.com"
POOL_KEY = "pool-key-1234"

_key_paths = pytest.mark.parametrize("pooled", [False, True], ids=["explicit-key", "pooled-key"])


def _model_block(base_url=LOOPBACK, **overrides):
    block = {"provider": "custom", "default": "claude-sonnet-4", "base_url": base_url}
    block.update(overrides)
    return block


def _resolve(monkeypatch, *, model, base_url, target_model=None, pooled):
    """Resolve the direct-alias route with an explicit launch key, or with a pool owning the URL."""
    monkeypatch.setattr(rp, "resolve_provider", lambda *a, **k: "custom")
    monkeypatch.setattr(rp, "load_config", lambda: {"custom_providers": []})
    monkeypatch.setattr(rp, "_get_model_config", lambda: model)
    extra = {}
    if pooled:
        monkeypatch.setattr(rp, "custom_provider_pool_key_candidates",
                            lambda base_url, provider_name=None: ["custom:my-gateway"])

        class _Pool:
            def has_credentials(self):
                return True

            def select(self, **_kwargs):
                return SimpleNamespace(access_token=POOL_KEY)

        monkeypatch.setattr(rp, "load_pool", lambda pool_key: _Pool())
    else:
        extra["explicit_api_key"] = "test-key"
    return rp.resolve_runtime_provider(requested="custom", explicit_base_url=base_url,
                                       target_model=target_model, **extra)


@_key_paths
@pytest.mark.parametrize("api_mode", ["anthropic_messages", "chat_completions"])
def test_own_endpoint_uses_configured_api_mode(monkeypatch, api_mode, pooled):
    resolved = _resolve(monkeypatch, model=_model_block(api_mode=api_mode), base_url=LOOPBACK, pooled=pooled)

    assert (resolved["source"], resolved["api_mode"]) == ("direct-alias", api_mode)
    assert resolved["api_key"] == (POOL_KEY if pooled else "test-key")


@_key_paths
def test_direct_alias_keeps_plain_custom_relay_guard(monkeypatch, pooled):
    """A stale ``codex_responses`` persisted for a chat-only loopback relay must not reach the wire."""
    resolved = _resolve(monkeypatch, model=_model_block(api_mode="codex_responses"), base_url=LOOPBACK, pooled=pooled)

    assert resolved["api_mode"] == "chat_completions"


@_key_paths
@pytest.mark.parametrize("stale_mode", ["codex_responses", "chat_completions"])
def test_host_mandated_transport_wins_over_a_stale_mode_on_anthropic(monkeypatch, stale_mode, pooled):
    """api.anthropic.com speaks Messages only; neither stale mode may override it."""
    resolved = _resolve(monkeypatch, model=_model_block(base_url=ANTHROPIC_HOST, api_mode=stale_mode),
                        base_url=ANTHROPIC_HOST, pooled=pooled)

    assert resolved["api_mode"] == "anthropic_messages"


@_key_paths
@pytest.mark.parametrize("host", ["https://api.openai.com/v1", "https://api.x.ai/v1"])
@pytest.mark.parametrize("stale_mode", ["chat_completions", "anthropic_messages"])
def test_host_mandated_responses_wins_over_a_stale_mode(monkeypatch, host, stale_mode, pooled):
    """Official OpenAI/xAI hosts mandate Responses; a stale chat/Messages mode must not win."""
    resolved = _resolve(monkeypatch, model=_model_block(base_url=host, api_mode=stale_mode),
                        base_url=host, pooled=pooled)

    assert resolved["api_mode"] == "codex_responses"


@_key_paths
def test_secondary_model_on_the_same_endpoint_does_not_inherit_the_blocks_api_mode(monkeypatch, pooled):
    """``gpt-4o`` pointed at the gateway must keep URL detection, not claude-sonnet-4's Messages API."""
    resolved = _resolve(monkeypatch, model=_model_block(api_mode="anthropic_messages"), base_url=LOOPBACK,
                        target_model="gpt-4o", pooled=pooled)

    assert resolved["api_mode"] == "chat_completions"


@_key_paths
def test_the_blocks_own_model_keeps_its_configured_api_mode(monkeypatch, pooled):
    resolved = _resolve(monkeypatch, model=_model_block(api_mode="anthropic_messages"), base_url=LOOPBACK,
                        target_model="Claude-Sonnet-4", pooled=pooled)

    assert resolved["api_mode"] == "anthropic_messages"


@_key_paths
def test_direct_alias_to_another_endpoint_does_not_inherit_the_model_blocks_api_mode(monkeypatch, pooled):
    """The alias URL keeps its own transport (here URL detection: chat_completions)."""
    resolved = _resolve(monkeypatch, model=_model_block(api_mode="anthropic_messages"),
                        base_url="https://alias.example.test/v1", pooled=pooled)

    assert (resolved["base_url"], resolved["api_mode"]) == ("https://alias.example.test/v1", "chat_completions")

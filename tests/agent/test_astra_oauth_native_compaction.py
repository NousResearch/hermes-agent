"""Verified GPT-6 models are eligible only on official Codex OAuth (#103720).

Both the destination capability (``resolve_native_compaction_capabilities``) and the
per-request gate (``native_compaction_context_management``) must agree, and the request
gate must exclude relays even when a trusted proxy advertises native compaction.
"""

from types import SimpleNamespace

import pytest

from agent.native_compaction import (
    native_compaction_context_management,
    resolve_native_compaction_capabilities,
)

_CODEX = "https://chatgpt.com/backend-api/codex"


@pytest.mark.parametrize("model,provider,base_url,eligible", [
    ("gpt-6-astra", "openai-codex", _CODEX, True),
    ("gpt-6.2-astra", "openai-codex", _CODEX, True),
    ("gpt-6.2-astra", "openai", "https://api.openai.com/v1", False),
    ("gpt-6.2-astra", "openai-codex", "https://relay.example/v1", False),
    ("gpt-6.2-astra-900k", "openai-codex", _CODEX, True),
    ("gpt-6.2-sol", "openai-codex", _CODEX, True),
    ("gpt-6.2-sol", "openai", "https://api.openai.com/v1", False),
    ("gpt-6.2-sol", "openai-codex", "https://relay.example/v1", False),
    ("gpt-6.2-sol-900k", "openai-codex", _CODEX, True),
    ("gpt-6.3-astra", "openai-codex", _CODEX, True),
    ("gpt-6.3-astra", "openai", "https://api.openai.com/v1", False),
    ("gpt-6.3-astra", "openai-codex", "https://relay.example/v1", False),
    ("gpt-6.3-astra-900k", "openai-codex", _CODEX, True),
    ("gpt-6.3-astra-900k", "openai", "https://api.openai.com/v1", False),
    ("gpt-6.3-astra-900k", "openai-codex", "https://relay.example/v1", False),
    ("gpt-6.3-astra-900k", "openai", _CODEX, False),
    ("gpt-6.3-astra-900k-900k", "openai-codex", _CODEX, False),
    ("gpt-6.3-astra-pro-900k", "openai-codex", _CODEX, False),
    ("openai/gpt-6.3-astra", "openai-codex", _CODEX, False),
    ("openai/gpt-6.3-astra-900k", "openai-codex", _CODEX, False),
    ("GPT-6-ASTRA", "openai-codex", "https://chatgpt.com:443/backend-api/codex/", True),
    ("gpt-6-astra-900k", "openai-codex", _CODEX, True),
    ("gpt-6-astra-900k", "openai-codex", "https://relay.example/v1", False),
    ("gpt-6-astra-900k", "openai", "https://api.openai.com/v1", False),
    ("gpt-6-astra", "openai", "https://api.openai.com/v1", False),
    ("gpt-6-astra", "openai", _CODEX, False),
    ("gpt-6-astra", "openai-codex", "https://relay.example/v1", False),
    ("gpt-6-astra", "openai-codex", "https://chatgpt.com.example/backend-api/codex", False),
    ("gpt-6-astra", "openai-codex", "http://chatgpt.com/backend-api/codex", False),
    ("gpt-6-astra", "openai-codex", None, False),
    ("gpt-6-astra-mini", "openai-codex", _CODEX, False),
    ("gpt-6-other", "openai-codex", _CODEX, False),
    ("gpt-5.6", "openai", "https://api.openai.com/v1", True),
    ("gpt-5.6", "openai-codex", _CODEX, True),
])
def test_astra_capability_and_request_gate_agree(model, provider, base_url, eligible):
    is_codex = provider == "openai-codex"
    resolved = resolve_native_compaction_capabilities(
        model=model, provider=provider, base_url=base_url, is_codex_backend=is_codex,
    )
    assert resolved["native_compaction"] is eligible
    agent = SimpleNamespace(
        model=model, provider=provider, base_url=base_url,
        codex_responses_native_compaction=True, compression_enabled=True,
        capabilities={"openai_native_compaction": True},
    )
    for runtime in (None, resolved):
        agent.runtime_capabilities = runtime
        payload = native_compaction_context_management(agent, is_codex_backend=is_codex)
        assert (payload is not None) is eligible


@pytest.mark.parametrize("model", ["gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.3-astra"])
def test_large_context_picker_replays_checkpoint_only_with_native_compaction(model, tmp_path, monkeypatch):
    from run_agent import AIAgent

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        "compression:\n  codex_responses_native: true\n  codex_responses_compact_threshold: 2048\n",
        encoding="utf-8",
    )
    agent = AIAgent(
        model=f"{model}-900k", provider="openai-codex", api_mode="codex_responses",
        base_url=_CODEX, api_key="test-key", quiet_mode=True, skip_context_files=True,
        skip_memory=True, enabled_toolsets=[],
    )
    checkpoint = {"type": "compaction", "encrypted_content": "sealed"}
    history = [
        {"role": "user", "content": "start"},
        {"role": "assistant", "content": "old reply"},
        {"role": "user", "content": "continue"},
        {"role": "assistant", "content": "OK", "codex_reasoning_items": [
            {**checkpoint, "_issuer_kind": "codex_backend", "_issuer_model": model},
        ]},
        {"role": "user", "content": "next"},
    ]

    def request():
        kwargs = agent._build_api_kwargs(history, tools_for_api=[])
        return agent._get_transport().preflight_kwargs(kwargs, sanitize_harmony_tokens=True)

    wire = request()
    assert wire["model"] == model
    assert wire["context_management"] == [{"type": "compaction", "compact_threshold": 2048}]
    assert wire["input"][0] == checkpoint
    old_reply = [{"type": "output_text", "text": "old reply"}]
    assert not any(item.get("content") == old_reply for item in wire["input"])

    monkeypatch.setattr(agent, "codex_responses_native_compaction", False)
    local = request()
    assert "context_management" not in local
    assert not any(item.get("type") == "compaction" for item in local["input"])
    assert any(item.get("content") == old_reply for item in local["input"])

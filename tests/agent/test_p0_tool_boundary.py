"""P0 tool-boundary tests for direct plugin/tool calls.

The delegation guard covers delegate_task routes; plugin handlers such as
delegate_to_agy/delegate_to_codex bypass that path. These tests exercise the
tool_executor guard helper and the pure policy decision.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tools import p0_dispatch_guard
from agent import tool_executor


def _cfg() -> dict:
    return {
        "model": {"default": "upstage/solar-mini-4-5:free", "provider": "nous", "aliases": {}},
        "providers": {
            "aipass-web-bridge": {"base_url": "https://aipass.example/v1"},
            "gemini-web-bridge": {"base_url": "https://gemini.example/v1"},
            "openrouter": {"base_url": "https://openrouter.ai/api/v1"},
            "nous": {"base_url": "https://nous.example/v1"},
        },
        "delegation": {"backends": {"model_map": {"default": "agy1", "options": [
            {"name": "agy1-deep", "provider": "aipass-web-bridge", "model": "gpt-6.1-sol",
             "fallback_providers": []},
            {"name": "agy1", "provider": "gemini-web-bridge", "model": "gemini-3.8-flash",
             "fallback_providers": []},
            {"name": "lead_ba", "provider": "hybrid-proxy", "model": "gemini-3.5-flash-lite",
             "fallback_providers": []},
            {"name": "code_reviewer", "provider": "hybrid-proxy",
             "model": "vertex/gemini-3.1-pro", "fallback_providers": []},
            {"name": "fast", "provider": "openrouter", "model": "openrouter/free",
             "fallback_providers": []},
        ]}}},
        "p0_policy": {
            "allowed_lanes": ["agy1-deep", "agy4"],
            "forbidden_lanes": ["agy1", "lead_ba", "code_reviewer", "fast"],
            "forbidden_tools": ["delegate_to_agy", "delegate_to_codex"],
            "hitl": {"requires_owner": True, "escalation": "incidents",
                     "safe_state": "stop_and_escalate", "auto_resume_to_tier0": False},
            "tool_policy": {"mode": "forbidden_only"},
            "require_explicit_lane": True,
            "runtime_guardrail": "enforced_pre_dispatch",
            "full_invariant": True,
            "lane_header_policy": "header_plus_model_allowlist",
            "tool_boundary": "tool_executor",
            "moa_allowed_for_p0": False,
        },
    }


def _parent(lane: str, *, model: str, provider: str):
    return SimpleNamespace(_lane_id=lane, model=model, provider=provider)


def test_p0_tool_block_denies_plugin_tool(monkeypatch):
    monkeypatch.setattr(p0_dispatch_guard, "_load_live_config", lambda: _cfg())
    block = tool_executor._p0_tool_block(
        _parent("agy1-deep", model="gpt-6.1-sol", provider="aipass-web-bridge"),
        "delegate_to_agy",
    )
    assert block is not None
    assert "forbidden P0 tool" in block["reason"]


def test_p0_tool_block_allows_non_p0_parent(monkeypatch):
    monkeypatch.setattr(p0_dispatch_guard, "_load_live_config", lambda: _cfg())
    assert tool_executor._p0_tool_block(
        _parent("lead_ba", model="gemini-3.5-flash-lite", provider="hybrid-proxy"),
        "delegate_to_agy",
    ) is None


def test_p0_tool_block_uses_explicit_lane_for_shared_model(monkeypatch):
    monkeypatch.setattr(p0_dispatch_guard, "_load_live_config", lambda: _cfg())
    # Same model/provider as P0 agy4, but the parent lane is code_reviewer.
    assert tool_executor._p0_tool_block(
        _parent("code_reviewer", model="vertex/gemini-3.1-pro", provider="hybrid-proxy"),
        "delegate_to_agy",
    ) is None


def test_p0_tool_block_fails_closed_on_unreadable_config_for_plugin_only(monkeypatch):
    monkeypatch.setattr(p0_dispatch_guard, "_load_live_config", lambda: {})
    assert tool_executor._p0_tool_block(
        _parent("agy1-deep", model="gpt-6.1-sol", provider="aipass-web-bridge"),
        "delegate_to_agy",
    ) is not None
    assert tool_executor._p0_tool_block(
        _parent("agy1-deep", model="gpt-6.1-sol", provider="aipass-web-bridge"),
        "terminal",
    ) is None

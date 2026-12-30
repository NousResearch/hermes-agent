"""Regression tests for lazy consumers importing from stale cached modules.

The scheduled cron lane constructs a fresh agent inside a long-lived gateway.
These tests model the field failure directly: a foundational module remains in
``sys.modules`` but lacks a symbol added by newer consumer code on disk.
"""

from __future__ import annotations

import importlib
import sys
from types import SimpleNamespace

import session_rules.turns


def test_fresh_tool_executor_ignores_stale_turns(monkeypatch):
    # Model a CLI that cached session_rules.turns at prewarm, then loads the tool executor from the
    # updated files on its first tool call: the executor must not ask the stale module for new names.
    monkeypatch.delattr(session_rules.turns, "tool_call_name", raising=False)
    monkeypatch.delitem(sys.modules, "agent.tool_executor", raising=False)

    tool_executor = importlib.import_module("agent.tool_executor")

    assert tool_executor.tool_call_name({"function": {"name": "read_file"}}) == "read_file"


def test_primary_client_ignores_stale_auxiliary_router(monkeypatch):
    from agent import agent_runtime_helpers, auxiliary_client

    # Model a gateway that cached auxiliary_client before the Codex header
    # helper was added. The fresh runtime helper must use the leaf module rather
    # than asking this stale module object for the new export.
    monkeypatch.delattr(auxiliary_client, "_apply_required_codex_headers")

    captured: dict = {}

    def fake_openai(**kwargs):
        captured.update(kwargs)
        return object()

    from agent import process_bootstrap

    monkeypatch.setattr(process_bootstrap, "OpenAI", fake_openai)
    agent = SimpleNamespace(
        provider="openai-codex",
        _build_keepalive_http_client=lambda *_args, **_kwargs: None,
        _client_log_context=lambda: "test",
    )

    agent_runtime_helpers.create_openai_client(
        agent,
        {
            "api_key": "token",
            "base_url": "https://chatgpt.com/backend-api/codex",
        },
        reason="test",
        shared=False,
    )

    assert captured["default_headers"]["originator"] == "hermes-agent"

"""Tests for MoA slot_runtime api_mode propagation (issue #54379).

Verify that _slot_runtime passes the resolved api_mode through to call_llm,
so reference slots using providers that require a specific API surface
(e.g. Copilot GPT-5.x → codex_responses) get routed correctly.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

def _response(content="ok"):
    message = SimpleNamespace(content=content, tool_calls=[])
    choice = SimpleNamespace(message=message, finish_reason="stop")
    return SimpleNamespace(choices=[choice], usage=None, model="fake")

class TestSlotRuntimeApiMode:
    """_slot_runtime should include api_mode when resolve_runtime_provider returns it."""

    @patch("hermes_cli.runtime_provider.resolve_runtime_provider")
    def test_slot_runtime_includes_api_mode(self, mock_resolve):
        """api_mode from resolve_runtime_provider is forwarded in output dict."""
        mock_resolve.return_value = {
            "provider": "copilot",
            "model": "gpt-5.5",
            "base_url": "https://api.githubcopilot.com",
            "api_key": "test-key",
            "api_mode": "codex_responses",
        }
        from agent.moa_loop import _slot_runtime

        result = _slot_runtime({"provider": "copilot", "model": "gpt-5.5"})
        assert result["api_mode"] == "codex_responses"
        assert result["base_url"] == "https://api.githubcopilot.com"
        assert result["api_key"] == "test-key"

def test_run_reference_passes_slot_extra_body(monkeypatch):
    """Reference advisors should receive custom provider extra_body."""
    from agent import moa_loop

    captured = {}

    def fake_call_llm(**kwargs):
        captured.update(kwargs)
        return _response("advisor")

    monkeypatch.setattr(
        moa_loop,
        "_slot_runtime",
        lambda slot: {
            "provider": "custom",
            "model": "qwen3.7-max",
            "base_url": "https://dashscope.example/v1",
            "api_key": "test-key",
            "extra_body": {"enable_thinking": False},
        },
    )
    monkeypatch.setattr(moa_loop, "call_llm", fake_call_llm)
    monkeypatch.setattr(moa_loop, "_maybe_apply_moa_cache_control", lambda messages, runtime, **kwargs: messages)

    label, text, _usage = moa_loop._run_reference(
        {"provider": "dashscope", "model": "qwen3.7-max"},
        [{"role": "user", "content": "hello"}],
    )

    assert label == "dashscope:qwen3.7-max"
    assert text == "advisor"
    assert captured["extra_body"] == {"enable_thinking": False}

def test_moa_aggregator_merges_slot_extra_body_with_caller_override(tmp_path, monkeypatch):
    """Aggregator calls should merge slot defaults without duplicate kwargs."""
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text(
        """
moa:
  default_preset: closed
  presets:
    closed:
      enabled: true
      reference_models: []
      aggregator:
        provider: dashscope
        model: qwen3.7-max
""".strip(),
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(home))

    from agent import moa_loop

    captured = {}

    def fake_call_llm(**kwargs):
        captured.update(kwargs)
        return _response("acted")

    monkeypatch.setattr(
        moa_loop,
        "_slot_runtime",
        lambda slot: {
            "provider": "custom",
            "model": "qwen3.7-max",
            "base_url": "https://dashscope.example/v1",
            "api_key": "test-key",
            "extra_body": {
                "enable_thinking": False,
                "metadata": {"source": "slot"},
            },
        },
    )
    monkeypatch.setattr(moa_loop, "call_llm", fake_call_llm)

    facade = moa_loop.MoAChatCompletions("closed")
    facade.create(
        model="closed",
        messages=[{"role": "user", "content": "hello"}],
        extra_body={
            "metadata": {"source": "caller"},
            "reasoning": {"effort": "none"},
        },
    )

    assert captured["extra_body"] == {
        "enable_thinking": False,
        "metadata": {"source": "caller"},
        "reasoning": {"effort": "none"},
    }


def test_aggregator_keeps_slot_extra_body_on_a_cached_runtime(tmp_path, monkeypatch):
    """The resolved slot runtime is cached for a TTL. A call must not strip ``extra_body``
    from the cached copy, or every later call inside the TTL goes out without it."""
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text(
        """
moa:
  default_preset: closed
  presets:
    closed:
      enabled: true
      reference_models: []
      aggregator:
        provider: dashscope
        model: qwen3.7-max
""".strip(),
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(home))

    from agent import moa_loop

    captured = []
    monkeypatch.setattr(moa_loop, "_runtime_cache", {})
    monkeypatch.setattr(moa_loop, "call_llm", lambda **kwargs: captured.append(kwargs) or _response("acted"))
    monkeypatch.setattr(
        "hermes_cli.runtime_provider.resolve_runtime_provider",
        lambda **_kw: {
            "base_url": "https://dashscope.example/v1",
            "api_key": "test-key",
            "request_overrides": {"extra_body": {"enable_thinking": False}},
        },
    )

    facade = moa_loop.MoAChatCompletions("closed")
    for _ in range(2):
        facade.create(model="closed", messages=[{"role": "user", "content": "hello"}])

    # Reference and aggregator slots share the cache key (same provider/model), so every
    # call of both turns must carry the slot's extra_body.
    assert [c["task"] for c in captured].count("moa_aggregator") == 2
    assert all(c.get("extra_body") == {"enable_thinking": False} for c in captured), captured


def test_cached_runtime_shares_a_key_cmd_token_source(tmp_path, monkeypatch):
    """A provider with ``key_cmd`` resolves to a token source that holds a lock. Handing out a copy of
    the runtime must neither fail on it nor give each call its own source, which would mint again."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    from agent import moa_loop
    from agent.command_token_source import CommandTokenSource

    source = CommandTokenSource("print-token", "proxy")
    monkeypatch.setattr(moa_loop, "_runtime_cache", {})
    monkeypatch.setattr(
        "hermes_cli.runtime_provider.resolve_runtime_provider",
        lambda **_kw: {
            "base_url": "https://proxy.example/v1",
            "api_key": source,
            "request_overrides": {"extra_body": {"provider": {"order": ["a"]}}},
        },
    )

    slot = {"provider": "proxy", "model": "m"}
    first, second = moa_loop._slot_runtime(slot), moa_loop._slot_runtime(slot)
    first["extra_body"]["provider"]["order"].append("b")

    assert first["api_key"] is source
    assert second["api_key"] is source
    assert second["extra_body"] == {"provider": {"order": ["a"]}}

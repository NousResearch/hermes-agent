from __future__ import annotations

import textwrap



def _write_config(tmp_path, body: str) -> None:
    (tmp_path / "config.yaml").write_text(textwrap.dedent(body), encoding="utf-8")










def test_anthropic_adapter_honors_timeout_kwarg():
    """build_anthropic_client(timeout=X) overrides the default read timeout."""
    pytest = __import__("pytest")
    pytest.importorskip("anthropic")  # skip if optional SDK missing
    from agent.anthropic_adapter import build_anthropic_client

    c_default = build_anthropic_client("sk-ant-dummy", None)
    c_custom = build_anthropic_client("sk-ant-dummy", None, timeout=45.0)
    c_invalid = build_anthropic_client("sk-ant-dummy", None, timeout=-1)

    # Custom overrides the read timeout; invalid falls back to the default;
    # the connect timeout is unaffected by the override.
    assert c_custom.timeout.read == 45.0
    assert c_invalid.timeout.read == c_default.timeout.read != 45.0
    assert c_custom.timeout.connect == c_default.timeout.connect


def test_anthropic_adapter_honors_header_timeout_kwarg():
    """build_anthropic_client(header_timeout=X) caps the read timeout and keeps the overall timeout numeric."""
    pytest = __import__("pytest")
    pytest.importorskip("anthropic")  # skip if optional SDK missing
    from agent.anthropic_adapter import build_anthropic_client

    client = build_anthropic_client("sk-ant-dummy", None, timeout=45.0, header_timeout=5.0)

    assert client.timeout.read == 5.0
    assert client.timeout.write == 45.0
    assert client.timeout.connect == 10.0


def test_resolved_api_call_timeout_priority(monkeypatch, tmp_path):
    """AIAgent._resolved_api_call_timeout() honors config > env > default priority."""
    # Isolate HERMES_HOME
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / ".env").write_text("", encoding="utf-8")

    # Case A: config wins over env var
    _write_config(tmp_path, """\
        providers:
          openrouter:
            request_timeout_seconds: 77
            models:
              openai/gpt-4o-mini:
                timeout_seconds: 42
        """)
    monkeypatch.setenv("HERMES_API_TIMEOUT", "999")

    from run_agent import AIAgent
    agent = AIAgent(
        model="openai/gpt-4o-mini",
        provider="openrouter",
        api_key="sk-dummy",
        base_url="https://openrouter.ai/api/v1",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
        platform="cli",
    )
    # Per-model override wins
    assert agent._resolved_api_call_timeout() == 42.0

    # Provider-level (different model, no per-model override)
    agent.model = "some/other-model"
    assert agent._resolved_api_call_timeout() == 77.0

    # Case B: no config → env wins
    _write_config(tmp_path, "")
    # Clear the cached config load
    import importlib
    from hermes_cli import config as cfg_mod
    importlib.reload(cfg_mod)
    from hermes_cli import timeouts as to_mod
    importlib.reload(to_mod)
    import run_agent as ra_mod
    importlib.reload(ra_mod)

    agent2 = ra_mod.AIAgent(
        model="some/model",
        provider="openrouter",
        api_key="sk-dummy",
        base_url="https://openrouter.ai/api/v1",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
        platform="cli",
    )
    assert agent2._resolved_api_call_timeout() == 999.0


def test_provider_header_timeout(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _write_config(tmp_path, """\
        providers:
          ollama-local:
            header_timeout_seconds: 600
    """)
    from hermes_cli.timeouts import get_provider_header_timeout

    assert get_provider_header_timeout("ollama-local") == 600.0


def test_model_header_timeout_override_wins(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _write_config(tmp_path, """\
        providers:
          openrouter:
            header_timeout_seconds: 30
            models:
              openai/gpt-4o-mini:
                header_timeout_seconds: 10
    """)
    from hermes_cli.timeouts import get_provider_header_timeout

    assert get_provider_header_timeout("openrouter", "openai/gpt-4o-mini") == 10.0


def test_header_timeout_missing_returns_none(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _write_config(tmp_path, """\
        providers:
          openai:
            request_timeout_seconds: 300
    """)
    from hermes_cli.timeouts import get_provider_header_timeout

    assert get_provider_header_timeout("openai", "gpt-4o") is None
    assert get_provider_header_timeout("missing-provider") is None


def test_invalid_header_timeout_returns_none(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _write_config(tmp_path, """\
        providers:
          ollama:
            header_timeout_seconds: "slow"
    """)
    from hermes_cli.timeouts import get_provider_header_timeout

    assert get_provider_header_timeout("ollama") is None


def test_build_provider_timeout_with_header(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _write_config(tmp_path, """\
        providers:
          ollama:
            request_timeout_seconds: 1800
            header_timeout_seconds: 600
    """)
    import httpx
    from hermes_cli.timeouts import build_provider_timeout

    result = build_provider_timeout("ollama")
    assert isinstance(result, httpx.Timeout)
    assert result.write == 1800.0
    assert result.read == 600.0
    assert result.connect == 10.0


def test_build_provider_timeout_without_header(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _write_config(tmp_path, """\
        providers:
          openai:
            request_timeout_seconds: 300
    """)
    from hermes_cli.timeouts import build_provider_timeout

    assert build_provider_timeout("openai") == 300.0


def test_build_provider_timeout_returns_none_when_unset(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _write_config(tmp_path, """\
        providers:
          openai: {}
    """)
    from hermes_cli.timeouts import build_provider_timeout

    assert build_provider_timeout("openai") is None


def test_custom_provider_entry_accepts_header_timeout_seconds():
    from hermes_cli.config_providers import _normalize_custom_provider_entry

    entry = {"base_url": "http://127.0.0.1:11434/v1", "header_timeout_seconds": 60}
    assert _normalize_custom_provider_entry(entry, provider_key="local") is not None


def _make_agent(tmp_path, monkeypatch, config_body: str = "", **overrides):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / ".env").write_text("", encoding="utf-8")
    _write_config(tmp_path, config_body)
    from run_agent import AIAgent

    kwargs = dict(
        model="gpt-5.5", provider="openai", api_key="sk-dummy", base_url="https://api.openai.com/v1",
        quiet_mode=True, skip_context_files=True, skip_memory=True, platform="cli",
    )
    kwargs.update(overrides)
    return AIAgent(**kwargs)


def test_streaming_request_timeout_uses_header_timeout(monkeypatch, tmp_path):
    """The per-request streaming httpx.Timeout takes header_timeout_seconds as its read timeout."""
    from agent.chat_completion_helpers import _StreamingCall

    agent = _make_agent(tmp_path, monkeypatch, """\
        providers:
          openai:
            request_timeout_seconds: 1800
            header_timeout_seconds: 600
    """)
    call = _StreamingCall(agent, {"model": agent.model, "messages": []}, None)

    assert call._stream_timeouts() == (1800.0, 600.0, 60.0)


def test_streaming_request_timeout_uses_model_header_timeout_override(monkeypatch, tmp_path):
    from agent.chat_completion_helpers import _StreamingCall

    agent = _make_agent(tmp_path, monkeypatch, """\
        providers:
          openai:
            request_timeout_seconds: 1800
            header_timeout_seconds: 600
            models:
              gpt-5.5:
                header_timeout_seconds: 45
    """)
    call = _StreamingCall(agent, {"model": agent.model, "messages": []}, None)

    assert call._stream_timeouts() == (1800.0, 45.0, 60.0)


def test_streaming_request_timeout_without_header_keeps_request_timeout(monkeypatch, tmp_path):
    from agent.chat_completion_helpers import _StreamingCall

    agent = _make_agent(tmp_path, monkeypatch, """\
        providers:
          openai:
            request_timeout_seconds: 1800
    """)
    call = _StreamingCall(agent, {"model": agent.model, "messages": []}, None)

    assert call._stream_timeouts() == (1800.0, 1800.0, 60.0)


def test_anthropic_stream_timeout_kwargs_uses_header_timeout(monkeypatch, tmp_path):
    """A per-call Anthropic stream timeout keeps header_timeout_seconds as its read timeout."""
    from agent.anthropic_adapter import stream_timeout_kwargs

    agent = _make_agent(tmp_path, monkeypatch, """\
        providers:
          openai:
            request_timeout_seconds: 60
            header_timeout_seconds: 10
    """)
    timeout = stream_timeout_kwargs(agent, None)["timeout"]

    assert (timeout.write, timeout.read, timeout.connect) == (60.0, 10.0, 10.0)


def test_fallback_openai_rung_uses_header_timeout(monkeypatch, tmp_path):
    from unittest.mock import MagicMock
    from agent.client_lifecycle import _swap_fallback_clients

    agent = _make_agent(tmp_path, monkeypatch, """\
        providers:
          openai:
            request_timeout_seconds: 30
          ollama:
            request_timeout_seconds: 1800
            header_timeout_seconds: 600
    """)
    agent._replace_primary_openai_client = MagicMock()
    fb_client = MagicMock()
    fb_client.api_key = "sk-local"
    fb_client._custom_headers = None
    fb_client.default_headers = None

    _swap_fallback_clients(agent, fb_client, "ollama", "llama3", "http://127.0.0.1:11434/v1", "chat_completions")

    timeout = agent._client_kwargs["timeout"]
    assert (timeout.write, timeout.read, timeout.connect) == (1800.0, 600.0, 10.0)


def test_fallback_anthropic_rung_uses_header_timeout(monkeypatch, tmp_path):
    from unittest.mock import MagicMock, patch
    from agent import anthropic_adapter
    from agent.client_lifecycle import _swap_fallback_clients

    agent = _make_agent(tmp_path, monkeypatch, """\
        providers:
          openai:
            request_timeout_seconds: 30
          anthropic:
            request_timeout_seconds: 60
            header_timeout_seconds: 10
    """)
    fb_client = MagicMock()
    fb_client.api_key = "sk-ant-dummy"
    with patch.object(anthropic_adapter, "build_anthropic_client",
                      wraps=anthropic_adapter.build_anthropic_client) as build:
        _swap_fallback_clients(agent, fb_client, "anthropic", "claude-sonnet-4-5",
                                "https://api.anthropic.com", "anthropic_messages")

    assert build.call_args.kwargs["timeout"] == 60.0
    assert build.call_args.kwargs["header_timeout"] == 10.0


def test_init_fallback_openai_rung_uses_header_timeout(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from agent.agent_init import _init_fallback_client_kwargs

    agent = _make_agent(tmp_path, monkeypatch, """\
        providers:
          ollama:
            request_timeout_seconds: 1800
            header_timeout_seconds: 600
    """)
    agent.provider, agent.model = "ollama", "llama3"
    pick = SimpleNamespace(bound=False, client=SimpleNamespace(api_key="sk-local", base_url="http://127.0.0.1:11434/v1"))

    kwargs = _init_fallback_client_kwargs(agent, pick)

    timeout = kwargs["timeout"]
    assert (timeout.write, timeout.read, timeout.connect) == (1800.0, 600.0, 10.0)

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






def test_stream_connect_timeout_is_independent_of_request_timeout(monkeypatch, tmp_path):
    """connect_timeout_seconds caps the handshake only; read/write keep request_timeout_seconds."""
    from types import SimpleNamespace
    from agent.chat_completion_helpers import _StreamingCall

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    agent = SimpleNamespace(provider="lan", model="qwen", base_url="http://llama.lan/v1")
    call = SimpleNamespace(agent=agent, _stream_stale_timeout=None)

    def timeouts(body):
        _write_config(tmp_path, body)
        return _StreamingCall._stream_timeouts(call)

    assert timeouts("providers: {lan: {request_timeout_seconds: 600}}") == (600, 600, 60)
    assert timeouts("providers: {lan: {request_timeout_seconds: 600, connect_timeout_seconds: 3}}") == (600, 600, 3)
    assert timeouts("providers: {lan: {connect_timeout_seconds: 3}}")[2] == 3

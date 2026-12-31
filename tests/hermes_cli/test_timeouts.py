from __future__ import annotations

import json
import textwrap
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest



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
    """The stream keeps its body-read budget; header_timeout_seconds bounds only the response-head wait."""
    from agent.chat_completion_helpers import _StreamingCall

    agent = _make_agent(tmp_path, monkeypatch, """\
        providers:
          openai:
            request_timeout_seconds: 1800
            header_timeout_seconds: 600
    """)
    call = _StreamingCall(agent, {"model": agent.model, "messages": []}, None)

    assert call._stream_timeouts() == (1800.0, 1800.0, 60.0)
    assert call._stream_header_timeout() == 600.0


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

    assert call._stream_timeouts() == (1800.0, 1800.0, 60.0)
    assert call._stream_header_timeout() == 45.0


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


def test_header_timeout_resolves_a_named_custom_route(monkeypatch, tmp_path):
    """A named custom route runs as provider ``custom``; its entry is found through requested_provider."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _write_config(tmp_path, """\
        providers:
          ollama-local:
            base_url: http://127.0.0.1:11434/v1
            request_timeout_seconds: 1800
            header_timeout_seconds: 600
            models:
              llama3:
                header_timeout_seconds: 45
    """)
    from hermes_cli.timeouts import get_provider_header_timeout, get_provider_request_timeout

    assert get_provider_header_timeout("custom", "llama3", requested_provider="custom:ollama-local") == 45.0
    assert get_provider_header_timeout("custom", "other", requested_provider="custom:ollama-local") == 600.0
    assert get_provider_request_timeout("custom", "other", requested_provider="custom:ollama-local") == 1800.0
    assert get_provider_header_timeout("custom", "llama3") is None


def test_header_timeout_resolves_a_tuning_only_named_custom_route(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _write_config(tmp_path, """\
        providers:
          ollama-local:
            header_timeout_seconds: 600
    """)
    from hermes_cli.timeouts import get_provider_header_timeout

    assert get_provider_header_timeout("custom", "llama3", requested_provider="custom:ollama-local") == 600.0


def test_non_streaming_chat_request_uses_the_header_timeout(monkeypatch, tmp_path):
    """The non-streaming chat request carries the header-capped timeout to the transport."""
    from agent.chat_completion_helpers import _build_chat_completions_kwargs

    agent = _make_agent(tmp_path, monkeypatch, """\
        providers:
          openai:
            request_timeout_seconds: 1800
            header_timeout_seconds: 600
    """, api_mode="chat_completions")
    kwargs = _build_chat_completions_kwargs(
        agent, [{"role": "user", "content": "hi"}], [], None, None, None)

    timeout = kwargs["timeout"]
    assert (timeout.write, timeout.read, timeout.connect) == (1800.0, 600.0, 10.0)


def _sse_chunk(text: str) -> bytes:
    payload = {"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m",
               "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]}
    return f"data: {json.dumps(payload)}\n\n".encode()


class _SlowStreamHandler(BaseHTTPRequestHandler):
    """Sends SSE chunks; ``/slow-headers`` delays the response head, ``/slow-body`` delays the first chunk."""
    protocol_version = "HTTP/1.1"
    header_delay = 0.5
    body_delay = 0.5

    def log_message(self, *_args):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if "/slow-headers" in self.path:
            time.sleep(self.header_delay)  # health: allow HX013 -- the delayed response head is the behavior under test
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.flush()
        if "/slow-body" in self.path:
            time.sleep(self.body_delay)  # health: allow HX013 -- the delayed first chunk after headers is the behavior under test
        self.wfile.write(_sse_chunk("ok"))
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()
        self.close_connection = True


@pytest.fixture
def slow_stream_endpoint():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _SlowStreamHandler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _header_timeout_agent(monkeypatch, tmp_path, base_url: str):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("HERMES_STREAM_RETRIES", "0")
    (tmp_path / ".env").write_text("", encoding="utf-8")
    _write_config(tmp_path, """\
        providers:
          ollama-local:
            request_timeout_seconds: 5
            header_timeout_seconds: 0.2
    """)
    from run_agent import AIAgent

    return AIAgent(
        model="llama3", provider="custom", requested_provider="custom:ollama-local",
        api_key="sk-dummy", base_url=base_url, quiet_mode=True, skip_context_files=True,
        skip_memory=True, platform="cli",
    )


def test_loopback_stream_with_delayed_body_outlives_the_header_timeout(monkeypatch, tmp_path, slow_stream_endpoint):
    """Headers arrive at once, the first chunk after the header deadline: the body read budget applies."""
    agent = _header_timeout_agent(monkeypatch, tmp_path, slow_stream_endpoint.rstrip("/") + "/slow-body")
    request = {"model": "llama3", "messages": [{"role": "user", "content": "hi"}]}

    response = agent._interruptible_streaming_api_call(request)

    assert response.choices[0].message.content == "ok"


def test_loopback_stream_with_delayed_headers_fails_at_the_header_timeout(monkeypatch, tmp_path, slow_stream_endpoint):
    """A stalled response head ends at header_timeout_seconds, not at the 5s request timeout."""
    agent = _header_timeout_agent(monkeypatch, tmp_path, slow_stream_endpoint.rstrip("/") + "/slow-headers")
    request = {"model": "llama3", "messages": [{"role": "user", "content": "hi"}]}

    started = time.monotonic()
    with pytest.raises(Exception) as excinfo:
        agent._interruptible_streaming_api_call(request)
    elapsed = time.monotonic() - started

    assert "timeout" in str(excinfo.value).lower() or "timed out" in str(excinfo.value).lower()
    assert elapsed < 0.45


_ANTHROPIC_SSE = (
    b'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_1","type":"message",'
    b'"role":"assistant","model":"llama3","content":[],"stop_reason":null,"stop_sequence":null,'
    b'"usage":{"input_tokens":1,"output_tokens":1}}}\n\n'
    b'event: content_block_start\ndata: {"type":"content_block_start","index":0,'
    b'"content_block":{"type":"text","text":""}}\n\n'
    b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
    b'"delta":{"type":"text_delta","text":"ok"}}\n\n'
    b'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n'
    b'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn",'
    b'"stop_sequence":null},"usage":{"output_tokens":1}}\n\n'
    b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
)


class _SlowAnthropicHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    body_delay = 0.5

    def log_message(self, *_args):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.flush()
        time.sleep(self.body_delay)  # health: allow HX013 -- the delayed first chunk after headers is the behavior under test
        self.wfile.write(_ANTHROPIC_SSE)
        self.wfile.flush()
        self.close_connection = True


def test_loopback_anthropic_stream_with_delayed_body_outlives_the_header_timeout(monkeypatch, tmp_path):
    """The native Anthropic stream also restores its body-read budget after headers arrive."""
    pytest.importorskip("anthropic")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("HERMES_STREAM_RETRIES", "0")
    (tmp_path / ".env").write_text("", encoding="utf-8")
    _write_config(tmp_path, """\
        providers:
          ollama-local:
            request_timeout_seconds: 5
            header_timeout_seconds: 0.2
    """)
    server = ThreadingHTTPServer(("127.0.0.1", 0), _SlowAnthropicHandler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        from run_agent import AIAgent
        agent = AIAgent(
            model="llama3", provider="custom", requested_provider="custom:ollama-local",
            api_mode="anthropic_messages", api_key="sk-ant-dummy",
            base_url=f"http://127.0.0.1:{server.server_port}", quiet_mode=True,
            skip_context_files=True, skip_memory=True, platform="cli",
        )
        response = agent._interruptible_streaming_api_call(
            {"model": "llama3", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16})
        assert response.content[0].text == "ok"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

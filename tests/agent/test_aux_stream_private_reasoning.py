"""Regression: ``_relay_sync_stream`` must not forward the private ``_reasoning_config``
kwarg to raw OpenAI SDK clients on the MoA aggregator streaming path.

``_build_call_kwargs`` injects ``_reasoning_config`` for Anthropic-Messages endpoints so
wire facades (``AnthropicAuxiliaryClient`` et al.) can translate it into provider-native
thinking parameters. On the sync-stream relay (``call_llm(stream=True)`` — the MoA
aggregator path) the client handed to Relay can be a rebuilt raw SDK client (e.g. a
credential-ladder re-send), and forwarding the private kwarg to it raises
``TypeError: Completions.create() got an unexpected keyword argument '_reasoning_config'``
before any request leaves the process, failing the whole aggregator attempt.

Observed in production: MoA presets with an aggregator on the Kimi Coding Plan endpoint
(``api.kimi.com/coding``, Anthropic Messages wire) fail with exactly that error, while the
non-streaming path (reference fan-out) succeeds.
"""

from __future__ import annotations

from types import SimpleNamespace


class _FacadeCompletions:
    """A chat-shaped facade that is NOT the OpenAI SDK (module marker check must skip the strip)."""

    def create(self, **kwargs):
        return kwargs


def _raw_sdk_client():
    from openai import OpenAI

    return OpenAI(api_key="sk-test", base_url="https://example.invalid/v1")


def _stream_kwargs() -> dict:
    return {
        "model": "k3.2-flash",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": True,
        "_reasoning_config": {"effort": "low"},
    }


def test_sync_stream_strips_private_reasoning_for_raw_sdk(monkeypatch):
    """A raw SDK client must never receive ``_reasoning_config`` (it rejects the kwarg)."""
    from agent.auxiliary_client import _relay_sync_stream

    client = _raw_sdk_client()
    captured: dict = {}

    def fake_create(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(choices=[], model="k3.2-flash", usage=None)

    monkeypatch.setattr(client.chat.completions, "create", fake_create)

    _relay_sync_stream(client, dict(_stream_kwargs()), provider="kimi-coding", api_mode="anthropic_messages")
    assert "_reasoning_config" not in captured, (
        "the private per-slot reasoning kwarg leaked to a raw OpenAI SDK client"
    )


def test_sync_stream_keeps_private_reasoning_for_wire_facades():
    """Non-SDK facades (wire adapters) still receive ``_reasoning_config`` for translation."""
    from agent.auxiliary_client import _relay_sync_stream

    facade = SimpleNamespace(chat=SimpleNamespace(completions=_FacadeCompletions()))
    out = _relay_sync_stream(facade, dict(_stream_kwargs()), provider=None, api_mode=None)
    assert out.get("_reasoning_config") == {"effort": "low"}, (
        "wire facades rely on the private kwarg to translate reasoning effort"
    )

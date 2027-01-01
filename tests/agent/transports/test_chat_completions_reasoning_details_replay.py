"""``reasoning_details`` replay is route-scoped: OpenRouter-format gateways (OpenRouter, Kilo,
Vercel AI Gateway, Nous Portal) and vendors documenting it read it; strict schemas (Groq,
Mistral, Cerebras, Fireworks direct) 400/422 on the field and never receive it (#70233).
The Portal "replay budget" behind #118182 does not reproduce; it is back on the list."""

import copy

import pytest
from openai import OpenAI

from agent.auxiliary_wire import prepare_chat_messages
from agent.transports import get_transport

_HISTORY = [
    {"role": "user", "content": "hi"},
    {"role": "assistant", "content": "ok", "reasoning_details": [{"type": "reasoning.text", "text": "x", "signature": "E"}]},
    {"role": "user", "content": "again"},
]


def test_auxiliary_wire_drops_reasoning_details_only_for_non_replaying_routes():
    with OpenAI(api_key="k", base_url="https://api.groq.com/openai/v1") as client:
        kwargs = prepare_chat_messages(client, {"model": "qwen/qwen3.6-27b", "messages": _HISTORY})
    assert all("reasoning_details" not in m for m in kwargs["messages"])
    assert "reasoning_details" in _HISTORY[1]  # durable history is untouched
    with OpenAI(api_key="k", base_url="https://openrouter.ai/api/v1") as client:
        kwargs = prepare_chat_messages(client, {"model": "m", "messages": _HISTORY})
    assert any("reasoning_details" in m for m in kwargs["messages"])


@pytest.mark.parametrize("base_url, model, padded", [
    ("https://api.deepseek.com/v1", "deepseek-chat", True),
    ("https://api.moonshot.ai/v1", "kimi-k2", True),
    ("https://api.xiaomimimo.com/v1", "mimo-v2", True),
    ("https://openrouter.ai/api/v1", "deepseek/deepseek-chat", True),
    ("https://api.groq.com/openai/v1", "deepseek-r1", False),
    ("https://api.mistral.ai/v1", "mistral-large", False),
])
def test_auxiliary_wire_pads_must_echo_routes_without_touching_the_caller(base_url, model, padded):
    history = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "plain"},
        {"role": "assistant", "content": "thought", "reasoning": "why"},
        {"role": "assistant", "content": "own", "reasoning_content": "kept"},
    ]
    before = copy.deepcopy(history)
    with OpenAI(api_key="k", base_url=base_url) as client:
        wire = prepare_chat_messages(client, {"model": model, "messages": history})["messages"]
    assert [m.get("reasoning_content") for m in wire] == ([None, " ", "why", "kept"] if padded else [None] * 4)
    assert "reasoning" not in wire[3]  # a row that has the field gets no second carrier
    assert history == before


_GATEWAY, _FALLBACK, _NAMED = "https://gw.example/v1", "https://fb.example/v1", "https://named.example/v1"


@pytest.mark.parametrize("base_url, query, model, padded", [
    (_GATEWAY, None, "my-reasoner", True),
    (_GATEWAY + "/", None, "another-model", True),  # the main loop pads this endpoint after /model too
    (_GATEWAY, None, "plain", False),  # custom/plain on the wire: a fallback on this endpoint has its own value
    (_FALLBACK, {"tenant": "a"}, "fb-reasoner", True),  # the client keeps the URL's query apart
    (_FALLBACK, {"tenant": "b"}, "fb-reasoner", False),
    (_NAMED, None, "named-reasoner", True),  # the endpoint comes from the named entry
    ("https://aux.example/v1", None, "my-reasoner", False),  # another endpoint inherits nothing
    ("https://api.groq.com/openai/v1", None, "strict", False),  # a strict route never gets the field
])
def test_auxiliary_wire_honors_reasoning_echo_of_the_route(hermes_home, base_url, query, model, padded):
    hermes_home.write_config({
        "model": {"provider": "custom", "base_url": _GATEWAY, "default": "my-reasoner", "reasoning_echo": True},
        "fallback_providers": [
            {"provider": "broken", "model": "x"},
            {"provider": "custom", "base_url": _GATEWAY, "model": "custom/plain"},
            {"provider": "custom", "base_url": _FALLBACK + "?tenant=a", "model": "fb-reasoner", "reasoning_echo": True},
            {"provider": "my-gw", "model": "named-reasoner", "reasoning_echo": True},
            {"provider": "groq", "base_url": "https://api.groq.com/openai/v1", "model": "strict", "reasoning_echo": True},
        ],
        "providers": {"broken": {"base_url": 123}, "my-gw": {"base_url": _NAMED, "key_env": "MY_GW_KEY"}},
    }, merge=False)
    with OpenAI(api_key="k", base_url=base_url, default_query=query) as client:
        request = {"model": model, "messages": [{"role": "assistant", "content": "ok"}]}
        wire = prepare_chat_messages(client, request, provider="custom")["messages"]
    assert (wire[0].get("reasoning_content") == " ") is padded


def test_auxiliary_retry_uses_the_attempt_provider_for_both_signatures():
    from agent.auxiliary_client import _LadderStep, _PreparedAuxRequest, _ladder_step_call, _relay_sync_completion
    from agent.reasoning_carriers import CARRIER_TYPE

    signature = {"google": {"thought_signature": "SIG"}}
    record = {"type": CARRIER_TYPE, "extra_content": signature}
    call = {"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}, "extra_content": signature}
    row = {"role": "assistant", "content": "ok", "reasoning_details": [record], "tool_calls": [call]}
    request = {"model": "alias", "messages": [row]}
    with OpenAI(api_key="k", base_url="https://proxy.example/v1") as client:
        for provider, expected in (("custom", None), ("vertex", signature)):
            req = _PreparedAuxRequest(client, "alias", request, "auto", provider, "alias", None, None, None, 10, {}, "")
            _, args, route = _ladder_step_call(_LadderStep("call", (client, request)), req, {}, {})
            wire = _relay_sync_completion(*args, **route, create=lambda body: body)["messages"][0]
            assert wire.get("extra_content") == expected
            assert wire["tool_calls"][0].get("extra_content") == expected
            assert "reasoning_details" not in wire


@pytest.mark.parametrize("provider, block_type", [("vertex", "image_url"), ("minimax", "image")])
def test_auto_retry_replays_on_the_rebuilt_client_provider(monkeypatch, provider, block_type):
    from agent import auxiliary_client as aux

    signature = {"google": {"thought_signature": "SIG"}}
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,QQ=="}}
    history = [{"role": "assistant", "content": "ok", "extra_content": signature}, {"role": "user", "content": [image]}]
    with OpenAI(api_key="k", base_url="https://proxy.example/v1") as client:
        monkeypatch.setattr(client, "_hermes_aux_effective_provider", provider, raising=False)
        monkeypatch.setattr(aux, "_get_cached_client", lambda *a, **k: (client, "alias"))
        monkeypatch.setattr(aux, "_create_with_progress", lambda client, request, *a, **k: request)
        monkeypatch.setattr(aux, "_validate_llm_response", lambda response, task: response)
        wire = aux._retry_same_provider_sync(
            resolved_provider="auto", resolved_api_mode=None, task=None, resolved_model="alias",
            resolved_base_url=None, resolved_api_key=None, main_runtime=None, final_model="alias",
            messages=history, temperature=None, max_tokens=None, tools=None, effective_timeout=10,
            effective_extra_body={}, reasoning_config=None,
        )
    assert wire["messages"][0].get("extra_content") == (signature if provider == "vertex" else None)
    assert wire["messages"][1]["content"][0]["type"] == block_type


def test_openrouter_format_gateways_keep_and_strict_hosts_strip_reasoning_details():
    transport = get_transport("chat_completions")
    for url in ("https://openrouter.ai/api/v1", "https://inference-api.nousresearch.com/v1",
                "https://api.kilo.ai/api/gateway"):
        kwargs = transport.build_kwargs("m", _HISTORY, base_url=url)
        assert any("reasoning_details" in m for m in kwargs["messages"]), url
    for url in ("https://api.groq.com/openai/v1", "https://api.fireworks.ai/inference/v1",
                "https://api.mistral.ai/v1"):
        kwargs = transport.build_kwargs("m", _HISTORY, base_url=url)
        assert all("reasoning_details" not in m for m in kwargs["messages"]), url
    assert "reasoning_details" in _HISTORY[1]  # durable history is untouched

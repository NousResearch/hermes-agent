"""``provider: llamacpp`` reaches a key-protected local server end to end (#164751).

The bug the user actually hit was not in detection: ``call_llm`` for an auxiliary task bound to
``llamacpp`` gave up with "no local llama.cpp server is running" while a key-protected
llama-server was listening and answering. These drive the real auxiliary ladder — task config,
``bare_llamacpp_endpoint``, discovery, then the OpenAI request — against a stub server that
refuses the fingerprint until it is shown the key.

Two defects are pinned, because fixing only the first still leaves the call broken:

1. discovery reported the walled server as absent (``resolve_llamacpp_endpoint``);
2. the ladder threw away the caller's explicit ``api_key`` whenever the task config named a
   provider (``_resolve_task_provider_model`` returned the *config* key, which was empty).
"""

from __future__ import annotations

import pytest

from agent.auxiliary_client import call_llm, resolve_provider_client
from agent.auxiliary_unavailable import AuxiliaryClientUnavailable
from tests._fixtures.llama_stub import MODEL_ID

KEY = "stub-bound-key"
WRONG = "stub-wrong-key"
TASK = "kanban_decomposer"
MESSAGES = [{"role": "user", "content": "say hello"}]


def _configure(hermes_home, port: int, *, task_provider: bool = True) -> None:
    task_cfg: dict = {"model": MODEL_ID}
    if task_provider:
        task_cfg["provider"] = "llamacpp"
    hermes_home.write_config({
        "auxiliary": {TASK: task_cfg},
        "local_runtime": {"enabled": False, "detect_ports": [port]},
    })


def _call(**kwargs):
    return call_llm(task=TASK, messages=MESSAGES, timeout=30, **kwargs)


def test_a_bound_key_makes_a_protected_local_server_answer(hermes_home, llama_stub_factory):
    """The reporter's expectation: discovery with a valid key succeeds and the call goes through."""
    stub = llama_stub_factory(api_key=KEY)
    _configure(hermes_home, stub.port)

    response = _call(api_key=KEY)

    assert response.choices[0].message.content == "Paris"
    posts = stub.posts()
    assert [p["path"] for p in posts] == ["/v1/chat/completions"]
    assert posts[0]["auth"] == f"Bearer {KEY}"


def test_without_a_key_the_ladder_asks_for_one_instead_of_denying_the_server(
        hermes_home, llama_stub_factory):
    stub = llama_stub_factory(api_key=KEY)
    _configure(hermes_home, stub.port)

    with pytest.raises(AuxiliaryClientUnavailable) as raised:
        _call()

    message = str(raised.value)
    assert "requires an API key" in message
    assert stub.base_url in message, message
    assert "no local llama.cpp server is running" not in message
    assert stub.posts() == []       # nothing was attempted, so nothing could 401 opaquely


def test_a_rejected_key_says_the_key_was_rejected(hermes_home, llama_stub_factory):
    stub = llama_stub_factory(api_key=KEY)
    _configure(hermes_home, stub.port)

    with pytest.raises(AuxiliaryClientUnavailable) as raised:
        _call(api_key=WRONG)

    message = str(raised.value)
    assert "rejected the configured API key" in message
    assert "no local llama.cpp server is running" not in message
    assert stub.auth_headers().count(f"Bearer {WRONG}") >= 1
    assert not stub.saw_key(KEY)


def test_resolve_provider_client_returns_a_client_pointed_at_the_walled_endpoint(
        hermes_home, llama_stub_factory):
    """The pre-flight resolver the provider picker and diagnostics use."""
    stub = llama_stub_factory(api_key=KEY)
    _configure(hermes_home, stub.port, task_provider=False)

    client, model = resolve_provider_client("llamacpp", MODEL_ID, explicit_api_key=KEY)

    assert client is not None, "a protected server that accepts the bound key must resolve"
    assert str(client.base_url).rstrip("/") == stub.base_url
    assert model == MODEL_ID

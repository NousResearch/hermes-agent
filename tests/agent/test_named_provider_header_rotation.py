"""Named custom headers stay on their own credential and endpoint through rotation."""
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest
from openai import OpenAI

from run_agent import AIAgent

URL = "https://team.example.invalid/v1"
HEADERS = {"X-Account": "team-one-secret"}


def _entry(key, url=URL, provider="custom:team-one"):
    return SimpleNamespace(id=key, provider=provider, runtime_api_key=key,
                           runtime_base_url=url, access_token="", base_url=url)


@pytest.fixture(autouse=True)
def accounts(monkeypatch):
    monkeypatch.setattr("hermes_cli.config.load_config", lambda *a, **k: {"custom_providers": [
        {"name": "team-two", "base_url": URL, "extra_headers": {"X-Account": "other"}},
        {"name": "team-one", "base_url": URL, "extra_headers": HEADERS},
        {"name": "empty", "base_url": URL, "extra_headers": {}},
    ]})


def test_explicit_headerless_account():
    agent = AIAgent(api_key="other-account", base_url=URL, model="fixture", provider="custom",
                    requested_provider="custom:empty", quiet_mode=True, skip_context_files=True, skip_memory=True)
    assert "X-Account" not in agent._client_kwargs.get("default_headers", {})
    agent._apply_client_headers_for_base_url(URL, apply_user_headers=False)
    assert "X-Account" not in agent._client_kwargs.get("default_headers", {})


@pytest.mark.parametrize("stream", [False, True])
def test_named_openai_rotation_reaches_shared_and_request_wire(stream):
    with patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):
        agent = AIAgent(api_key="old", base_url=URL, model="fixture", provider="custom",
                        requested_provider="custom:team-one",
                        quiet_mode=True, skip_context_files=True, skip_memory=True)
    agent._credential_pool = SimpleNamespace(provider="custom:team-one")
    seen = []
    def respond(req):
        seen.append(req)
        if stream:
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  text='data: {"choices":[{"delta":{"content":"ok"},"index":0}]}\n\ndata: [DONE]\n\n')
        return httpx.Response(200, json={"id":"x", "object":"chat.completion", "created":1,
                                         "model":"fixture", "choices":[]})
    def build(kwargs, **_):
        return OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(respond)))
    with (patch.object(agent, "_create_openai_client", side_effect=build),
          patch.object(agent, "_retire_shared_openai_client")):
        assert agent._swap_credential(_entry("new"))
        assert agent._client_kwargs["default_headers"]["X-Account"] == HEADERS["X-Account"]
        request_client = agent._create_request_openai_client(reason="rotated-wire")
        for client in (agent.client, request_client):
            result = client.chat.completions.create(model="fixture", messages=[{"role":"user","content":"hi"}], stream=stream)
            if stream:
                list(result)
        agent._close_request_openai_client(request_client, reason="test_complete")
        agent.client.close()
    assert len(seen) == 2
    assert all(req.headers["x-account"] == HEADERS["X-Account"] and
               req.headers["authorization"] == "Bearer new" for req in seen)

"""Exercise the two ephemeral agent construction paths with real SDK clients."""
import json
from unittest.mock import patch

import httpx
import pytest
from openai import OpenAI

from hermes_constants import get_hermes_home
from run_agent import AIAgent
from tests.gateway import test_compression_exhaustion_reset_policy as pause

routed = pause.routed


@pytest.mark.asyncio
@pytest.mark.parametrize("detached", [False, True])
@pytest.mark.parametrize("headers", [None, {}, {"X-Account": "selected"}])
async def test_real_compaction_clients(routed, detached, headers, monkeypatch):
    monkeypatch.setattr("gateway.run._hermes_home", get_hermes_home())
    runner, source, entry = routed
    url = "https://shared.example.invalid/v1"
    route = dict(provider="custom", api_key="fixture", base_url=url, api_mode="chat_completions")
    if headers is not None:
        get_hermes_home().joinpath("config.yaml").write_text(json.dumps({
            "custom_providers": [dict(name="other", base_url=url, extra_headers={"X-Account": "wrong"}),
                                 dict(name="selected", base_url=url, extra_headers=headers,
                                      **({} if headers else {"api_key": "fixture"}))],
            "fallback_providers": [dict(provider="custom:selected", model="fixture")],
        }))
        entry.metadata["manual_fallback_index"] = 0
        model, route = runner._resolve_session_agent_runtime(source=source)
        assert model == "fixture" and route["fallback_model"] == []
        route["extra_headers"] = headers  # even an empty mapping is not a constructor kwarg
    seen = []

    def reply(request):
        seen.append(request)
        return httpx.Response(200, json={"id": "ok", "object": "chat.completion", "created": 1,
                                         "model": "fixture", "choices": []})

    def client(kwargs, **_):
        return OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(reply)))

    with patch.object(AIAgent, "_create_openai_client", side_effect=client):
        if detached:
            agent, db = await runner._hmwa_hygiene_build_agent("fixture", route, entry)
            assert db is runner.persistence
        else:
            agent = await runner._build_manual_compression_agent(entry.session_id, "fixture", route)
        assert isinstance(agent, AIAgent)
        request_client = agent._create_request_openai_client(reason="compression")
        try:
            request_client.chat.completions.create(model="fixture", messages=[{"role": "user", "content": "ok"}])
        finally:
            agent._close_request_openai_client(request_client, reason="done")
        assert seen[0].headers.get("x-account") == (headers or {}).get("X-Account")
        messages = [{"role": role, "content": "fixture " * 500} for _ in range(16)
                    for role in ("user", "assistant")]
        with patch.object(agent.context_compressor, "_generate_summary", return_value="prepared fixture summary"):
            reduced, _ = agent._compress_context(messages, "seed", force=True)
        assert len(reduced) < len(messages)
        assert any("prepared fixture summary" in str(m) for m in reduced)
        agent.close()

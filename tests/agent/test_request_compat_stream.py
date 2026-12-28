from unittest.mock import MagicMock, patch

import pytest

from tests.agent.transports import test_provider_wire_snapshot as base
from tests.agent.test_streaming import _make_stream_chunk

offline = base.offline
pytestmark = pytest.mark.usefixtures("offline")


@pytest.mark.parametrize("status", [400, 422])
def test_stream_usage_rejected_before_deltas_retries(monkeypatch, status):
    from openai import APIStatusError
    from run_agent import AIAgent

    monkeypatch.setenv("HERMES_STREAM_RETRIES", "0")
    body = {"detail": [{"type": "extra_forbidden", "loc": ["body", "stream_options"],
                        "msg": "Extra inputs are not permitted"}]}
    rejection = APIStatusError("rejected", response=MagicMock(status_code=status), body=body)
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        if "stream_options" in kwargs:
            raise rejection
        return iter([_make_stream_chunk(content="ok", finish_reason="stop", model="m")])

    client = MagicMock()
    client.chat.completions.create.side_effect = create
    with patch.object(AIAgent, "_create_request_openai_client", return_value=client), \
         patch.object(AIAgent, "_close_request_openai_client"):
        agent = AIAgent(api_key="k", base_url="https://llm.example.com/v1", model="my-model",
                        provider="custom", quiet_mode=True, skip_context_files=True, skip_memory=True)
        agent.api_mode = "chat_completions"
        agent._interrupt_requested = False
        response = agent._interruptible_streaming_api_call({})
    assert response.choices[0].message.content == "ok"
    assert [c.get("stream_options") for c in calls] == [{"include_usage": True}, None]
    assert agent._stream_options_unsupported is True

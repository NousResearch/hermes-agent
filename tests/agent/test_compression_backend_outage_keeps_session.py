"""A backend outage during turn-start compression says nothing about the session's size, so the turn must
not end ``compression_exhausted``: the gateway answers that flag by resetting the chat (#176344)."""

import json

import pytest

from tests.fakes.fake_llm_provider import Error, Hang, Text


@pytest.mark.parametrize("failure", [
    pytest.param(Hang(0), id="connection-lost"), pytest.param(Error(500, "Internal Server Error"), id="500"),
    pytest.param(Error(503, "Service Unavailable"), id="503"), pytest.param(Error(401, "invalid api key"), id="401"),
])
def test_failed_summary_keeps_the_session_and_only_a_real_no_op_exhausts_it(fake_llm, failure):
    from run_agent import AIAgent

    # Real usage must be on record: turn-start compression never acts on an unanchored estimate.
    fake_llm.reset(prompt_tokens_fn=lambda body: len(json.dumps(body["messages"])) // 4)
    agent = AIAgent(model="test-model", provider="custom", base_url=fake_llm.base_url, api_key="fake-key",
                    quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["memory"])
    chat = agent.run_conversation("start", conversation_history=[
        {"role": role, "content": "word " * 2000} for _ in range(10) for role in ("user", "assistant")])["messages"]

    fake_llm.set_aux_responder(lambda _req: failure)  # the paste takes the chat over the 128K window
    outage = agent.run_conversation("word " * 72_000, conversation_history=chat)
    assert fake_llm.aux_requests(), "turn-start compression did not run"
    assert not outage.get("compression_exhausted"), outage["final_response"]
    assert len(fake_llm.main_requests()) == 2  # the turn went on to the model

    # Backend back, and nothing in this chat can be compressed: that still exhausts, whatever failed before.
    fake_llm.set_aux_responder(lambda _req: Text("summary"))
    agent.context_compressor._clear_compression_failure_cooldown()
    small = agent.run_conversation("hi", conversation_history=[])["messages"]
    assert agent.run_conversation("word " * 120_000, conversation_history=small)["compression_exhausted"] is True

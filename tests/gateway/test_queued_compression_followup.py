"""A queued turn follows an older build's compression child through the gateway (#57895)."""

import pytest

from gateway.platforms.event import MessageEvent
from gateway.turn_context import TurnContext
from tests.agent.compaction.test_compaction_r3_gateway_properties.test_codex_and_failure_sync import (
    _rotate_like_an_older_build,
)
from tests.agent.compaction.test_gateway_compaction_controls_properties import (
    _env, _gateway, _model_config, _write_config,
)
from tests.fakes.fake_llm_provider import FakeLLMServer


@pytest.mark.asyncio
@pytest.mark.parametrize("adopt", [False, True])
@pytest.mark.parametrize("interrupted", [False, True])
async def test_queued_turn_follows_recovered_session(adopt, interrupted):
    with FakeLLMServer() as llm, _env(TELEGRAM_ALLOWED_USERS="7001", HERMES_TOOL_PROGRESS_MODE="off"):
        _write_config(**_model_config(llm.base_url, auxiliary={"title_generation": {"enabled": False}}))
        with _gateway() as gw:
            runner, store = gw.runner, gw.store.persistence
            parent = gw.entry.session_id
            current = f"{parent}-child" if adopt else parent
            if adopt:
                _rotate_like_an_older_build(store, parent, current)

            # Run a real agent against the loopback provider. Only recovery of a previously
            # published child changes the session ID. Current compactions keep it in place.
            ctx = TurnContext(
                source=gw.source, session_id=parent, session_key=gw.key,
                history=[], context_prompt="context", channel_prompt="queued pin",
            )
            runner._session_state(gw.key).conversation.ephemeral_pin = ("key", "context", False)
            response = await runner._run_agent(
                message="first", context_prompt=ctx.context_prompt, history=[], source=gw.source,
                session_id=parent, session_key=gw.key, channel_prompt=ctx.channel_prompt,
            )
            assert response["session_id"] == current
            assert gw.store.peek_session_id(gw.key) == current
            previous = runner._agent_cache[gw.key]
            assert previous[3] == parent
            before_followup = store.sessions.get(current).message_count
            runner._enqueue_fifo(gw.key, MessageEvent(
                text="queued", source=gw.source, message_id="next", channel_prompt=ctx.channel_prompt,
            ), gw.adapter)

            # The raw conversation result can omit the ID supplied by the finalized response.
            result = {"messages": response["messages"], "interrupted": interrupted}
            event, text = await runner._run_agent_drain_pending(result, gw.adapter, gw.source, gw.key)
            reply = await runner._run_agent_queued_followup(
                ctx, gw.adapter, text, event, response, result, None,
            )

            assert reply["queued_terminal_inbound_id"] == "next"
            assert reply["session_id"] == current
            assert reply["final_response"] == llm.default_text
            pin = gw.store.get_prompt_pin(gw.key, expected_session_id=current)
            assert pin and pin["channel_prompt"] == "queued pin"
            cached = runner._agent_cache[gw.key]
            assert cached[2:] == (before_followup, current)
            # A closed parent's snapshot must be replaced, while a live one is refreshed
            # before recursion so our own writes don't cause a needless agent rebuild.
            if adopt:
                assert cached[0] is not previous[0]
            else:
                assert cached[0] is previous[0]

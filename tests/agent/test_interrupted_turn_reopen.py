"""A stop before the first token and one mid-reply, from the model call through the stored transcript to the
next turn's request: a real ``AIAgent`` on a loopback model and a real session store reopened in between."""
import os
import threading
from itertools import pairwise
from pathlib import Path

import pytest

from agent.interrupt_compat import request_hard_interrupt
from agent.interrupt_control import partial_stop_notice, system_stop_notice
from agent.turn_failure_copy import FAILED_TURN_NOTICE
from persistence_assembly import open_persistence, profile_scope
from tests.fakes.fake_llm_provider import FakeLLMServer, Hang, StallMidStream, Text, write_hermes_home
from tests.fixtures.storage_read import conversation, transcript_rows
from tests.fixtures.storage_seed import seed_session
from tools.context import set_interrupt

SID = "stopped-turn"
SYSTEM_LINE = "Operation interrupted: system stop (gateway shutdown)."
REPLY = "The first half of the answer"


def _agent(srv, store):
    from run_agent import AIAgent

    return AIAgent(provider="custom", base_url=srv.base_url, api_key="sk-fake-e2e", model="fake-model",
                   quiet_mode=True, skip_context_files=True, skip_memory=True, persistence=store, session_id=SID,
                   enabled_toolsets=["todo"])


def _stopped_turn(srv, store, *, mid_stream, tool_reason):
    """Run one turn and stop it: once the streamed half has all been shown, or while the model has sent nothing."""
    agent = _agent(srv, store)
    shown = []

    def stop():
        request_hard_interrupt(agent, tool_reason=tool_reason)

    def on_text(delta):
        shown.append(delta or "")
        if "".join(shown) == REPLY:
            stop()

    stopper = threading.Thread(target=lambda: (srv.wait_for_requests(1), stop()))
    if not mid_stream:
        stopper.start()
    try:
        return agent.run_conversation("write it", stream_callback=on_text if mid_stream else None)
    finally:
        if not mid_stream:
            stopper.join(10)
        set_interrupt(False)


@pytest.fixture
def home():
    return Path(os.environ["HERMES_HOME"])


@pytest.mark.parametrize("tool_reason", ["gateway shutdown", None], ids=["system_stop", "user_stop"])
@pytest.mark.parametrize("mid_stream", [False, True], ids=["before_first_token", "mid_stream"])
def test_stopped_turn_survives_reopen_and_the_next_turn(home, mid_stream, tool_reason):
    stalled = StallMidStream(text=REPLY, after_chars=len(REPLY)) if mid_stream else Hang()
    with FakeLLMServer([stalled]) as srv:
        write_hermes_home(home, srv.base_url)
        with open_persistence(profile_scope(home=home)) as store:
            seed_session(store, SID, "cli", model="fake-model")
            result = _stopped_turn(srv, store, mid_stream=mid_stream, tool_reason=tool_reason)

        # Delivery: the partial is the reply, and only a system stop has something to say about it.
        spoken = REPLY if mid_stream else (SYSTEM_LINE if tool_reason else "")
        assert result["interrupted"] is True
        assert result["final_response"] == spoken
        assert system_stop_notice(result) == (SYSTEM_LINE if tool_reason else None)
        assert partial_stop_notice(result, spoken) == (SYSTEM_LINE if tool_reason and mid_stream else None)

        # Reopen: one closing row, with the cause beside its text.
        with open_persistence(profile_scope(home=home)) as store:
            rows = transcript_rows(store, SID)
            # A person's stop with nothing said closes on the neutral boundary every unanswered turn gets.
            assert [(r["role"], r["content"]) for r in rows] == [
                ("user", "write it"), ("assistant", spoken or FAILED_TURN_NOTICE)]
            if spoken:
                assert rows[-1]["finish_reason"] == "interrupted"
                assert rows[-1]["display_metadata"] == {
                    "interrupted": True, **({"stop_cause": "gateway_shutdown"} if tool_reason else {})}

            # Next turn: alternating roles, the partial as it was written, and no cause in the request.
            srv.push(Text("done"))
            history = conversation(store, SID)
            follow_up = _agent(srv, store).run_conversation("go on", conversation_history=history)
            assert follow_up["final_response"] == "done"
        sent = [m for m in srv.main_requests()[-1]["messages"] if m["role"] != "system"]
        roles = [m["role"] for m in sent]
        assert all(a != b for a, b in pairwise(roles)), roles
        assert roles[-1] == "user" and "go on" in str(sent[-1]["content"])
        if mid_stream:
            assert sent[1]["content"] == REPLY
            assert "gateway" not in str(sent) and "stop_cause" not in str(sent)

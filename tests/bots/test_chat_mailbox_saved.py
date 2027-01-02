"""A message leaves the mailbox exactly when the receiving chat's saved history contains it."""
import json
import sqlite3
import threading
import time
from http.server import ThreadingHTTPServer

import pytest

from bots import chat_mailbox as box, chat_send
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from persistence_assembly import open_persistence, profile_scope
from run_agent import AIAgent
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_session
from tests.gateway.test_session_chat_messages import Model

pytestmark = pytest.mark.platforms("linux")


@pytest.fixture
def chat(tmp_path, monkeypatch):
    """``open()`` is a new process for the same stored chat."""
    monkeypatch.setattr(box, "enabled", lambda: True)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Model)
    server.fail, server.gates = {}, {}
    threading.Thread(target=server.serve_forever, daemon=True).start()
    stores = []

    def open_agent():
        db = open_persistence(profile_scope(home=tmp_path))
        stores.append(db)
        if db.sessions.get("s1") is None:
            seed_session(db, "s1", "cli", model="m")
        return AIAgent(api_key="stub", base_url=f"http://127.0.0.1:{server.server_port}/v1", provider="custom", model="m",
                       quiet_mode=True, skip_context_files=True, skip_memory=True, platform="cli", persistence=db, session_id="s1")
    yield open_agent
    for db in stores:
        db.close()
    server.shutdown()
    server.server_close()


def _file(home, **over):
    record = {"id": "m1", "kind": "message", "from": "s2", "from_title": "Alpha", "to": "s1", "to_title": "Release",
              "body": "api is v2", "wake": False, "hops": 1, "sent_at": time.time(), "status": box.QUEUED, **over}
    with box.locked(home) as base:
        box.write(base, record)


def _given(agent):
    return sum("api is v2" in str(row["content"]) for row in conversation(agent.persistence, "s1"))


def _locked_saves(monkeypatch, agent, times):
    """The store refuses the next *times* transcript writes, as while another process holds the database."""
    messages, left = type(agent.persistence.messages), [times]
    real = messages.append_batch

    def append_batch(self, *args, **kwargs):
        if left[0] > 0:
            left[0] -= 1
            raise sqlite3.OperationalError("database is locked")
        return real(self, *args, **kwargs)
    monkeypatch.setattr(messages, "append_batch", append_batch)
    return left


def test_a_turn_that_never_saved_leaves_the_message_for_after_the_restart(chat, tmp_path, monkeypatch):
    agent = chat()
    _file(tmp_path)
    left = _locked_saves(monkeypatch, agent, 10_000)
    agent.run_conversation("anything new?")
    assert box.is_waiting(tmp_path, "s1", "m1") and _given(agent) == 0
    left[0] = 0
    agent = chat()
    agent.run_conversation("and now?", conversation_history=conversation(agent.persistence, "s1"))
    assert _given(agent) == 1 and not box.is_waiting(tmp_path, "s1", "m1")


def test_a_save_that_succeeds_later_in_the_turn_settles_it(chat, tmp_path, monkeypatch):
    agent = chat()
    agent.run_conversation("hello")
    _file(tmp_path)
    left = _locked_saves(monkeypatch, agent, 1)
    agent.run_conversation("anything new?", conversation_history=conversation(agent.persistence, "s1"))
    assert left == [0] and _given(agent) == 1 and not box.is_waiting(tmp_path, "s1", "m1")


@pytest.mark.parametrize("saved", [True, False])
def test_a_message_a_compaction_absorbed_is_read_once_that_is_saved(chat, tmp_path, monkeypatch, saved):
    from agent.compaction.turn import preflight_flow
    from agent.turn_context import save_input_before_compaction
    agent = chat()
    agent.run_conversation("hello")
    _file(tmp_path)

    def compact(agent, *, messages, active_system_prompt, conversation_history, current_turn_user_idx, **_kw):
        out = preflight_flow.CompactionOutcome(messages, active_system_prompt, conversation_history, current_turn_user_idx)
        if save_input_before_compaction(agent, messages, conversation_history):
            prompt = messages[current_turn_user_idx]
            agent.persistence.messages.compact("s1", [
                NewMessage.from_live({"role": "user", "content": "Summary of it all.", "_compressed_summary": True}),
                NewMessage.from_live(prompt)])
            out.messages = out.conversation_history = conversation(agent.persistence, "s1")
            out.current_turn_user_idx = 1
        return out
    monkeypatch.setattr(preflight_flow, "run_turn_start_compaction", compact)
    left = _locked_saves(monkeypatch, agent, 0 if saved else 10_000)
    agent.run_conversation("anything new?", conversation_history=conversation(agent.persistence, "s1"))
    assert box.is_waiting(tmp_path, "s1", "m1") is not saved
    monkeypatch.undo()
    monkeypatch.setattr(box, "enabled", lambda: True)
    left[0] = 0
    agent = chat()
    agent.run_conversation("and now?", conversation_history=conversation(agent.persistence, "s1"))
    assert _given(agent) == (0 if saved else 1)  # the summary has it, or this turn read it
    assert not box.is_waiting(tmp_path, "s1", "m1")


def test_an_answer_is_returned_and_kept_until_the_tool_result_is_saved(chat, tmp_path, monkeypatch):
    agent = chat()
    _file(tmp_path, id="q1-a", kind="answer", answers="q1", question="port?", wake=True)

    def no_space(*_args):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(box, "set_wait", no_space)
    answer = chat_send._wait(agent, tmp_path, "s1", "q1", 5)
    assert answer is not None and answer["body"] == "api is v2"
    assert box.is_waiting(tmp_path, "s1", "q1-a")
    from agent.peer_messages import render
    result = {"role": "tool", "name": "message_agent", "tool_name": "message_agent", "tool_call_id": "c1",
              "content": json.dumps({"status": "answer", "answer": render(box.peer_message(answer))})}
    messages = [{"role": "user", "content": "ask it"}, {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "message_agent", "arguments": "{}"}}]}, result]
    agent._execution_thread_id = threading.get_ident()
    box.receive(agent, messages)  # between steps: the turn has it already, and now it is saved
    assert len(messages) == 3 and not box.is_waiting(tmp_path, "s1", "q1-a") and _given(agent) == 1


def test_a_connection_lost_after_filing_is_not_reported_as_unsent_for_a_compressed_chat(chat, tmp_path, monkeypatch):
    """The gateway files under the newest segment of a chat it had not adopted yet; the sender looks there too."""
    sender = chat()
    store = sender.persistence
    seed_session(store, "old-root", "cli", model="m")
    store.lineage.publish_compression_child(
        "old-root", CompressionChild("old-tip", "cli", model="m"),
        [NewMessage.from_live({"role": "user", "content": "Summary.", "_compressed_summary": True})],
        require_compression_lease=False)
    store.sessions.set_title("old-tip", "Old plan")

    def filed_then_lost(_home, _method, params):
        _file(tmp_path, id=params["id"], to="old-tip")
        raise ConnectionError("connection lost")
    monkeypatch.setattr("bots.live_delivery._authority_rpc", filed_then_lost)
    monkeypatch.setattr(chat_send, "has_tool", lambda _agent: True)
    receipt = json.loads(chat_send.message_chat(sender, "Old plan", "api is v2", False, 0, False))
    assert receipt["status"] == "queued" and "Do not resend" in receipt["detail"]

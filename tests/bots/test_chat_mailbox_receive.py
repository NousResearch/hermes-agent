"""A message leaves the mailbox only when the receiving agent has it: a turn that cannot take it yet leaves it unread."""
import json
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from bots import chat_mailbox as box, chat_send
from persistence_assembly import open_persistence, profile_scope
from run_agent import AIAgent
from tests.fakes.providers.codex_app_server import FakeCodex
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_session

RECORD = {"id": "m1", "kind": "message", "from": "s2", "from_title": "Alpha", "to": "s1", "to_title": "Release",
          "body": "api is v2", "wake": False, "hops": 1, "sent_at": time.time(), "status": box.QUEUED}


@pytest.fixture
def codex_agent(tmp_path, monkeypatch):
    monkeypatch.setattr(box, "enabled", lambda: True)
    db = open_persistence(profile_scope(home=tmp_path))
    seed_session(db, "s1", "cli", model="codex")
    seed_session(db, "s2", "cli", model="codex")
    agent = AIAgent(api_key="stub", base_url="https://stub.invalid", provider="openai", api_mode="codex_app_server",
                    model="gpt-5.5", quiet_mode=True, skip_context_files=True, skip_memory=True, platform="cli",
                    persistence=db, session_id="s1")
    yield agent
    db.close()


def _file(tmp_path, record):
    with box.locked(tmp_path) as base:
        box.write(base, record)


def test_a_turn_that_cannot_take_the_message_yet_leaves_it_queued_and_the_receipt_says_so(codex_agent, tmp_path, monkeypatch):
    agent = codex_agent
    agent._execution_thread_id, agent._codex_session = threading.get_ident(), None
    messages = [{"role": "user", "content": "task"},
                {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "ok"}]

    def send(_home, _method, params):
        _file(tmp_path, {**RECORD, "id": params["id"]})
        box.receive(agent, messages)  # the running target looks, and its Codex turn is not ready
        return {"chat": "s1", "title": "Release", "state": "working", "woke": False}
    monkeypatch.setattr("bots.live_delivery._authority_rpc", send)
    monkeypatch.setattr(chat_send, "has_tool", lambda _agent: True)
    monkeypatch.setattr(chat_send, "_LANDING_SECONDS", 0.5)
    monkeypatch.setattr(chat_send, "find_chat", lambda *_a: (SimpleNamespace(session=SimpleNamespace(session_id="s1")), []))
    sender = SimpleNamespace(persistence=agent.persistence, session_id="s2")
    receipt = json.loads(chat_send.message_chat(sender, "Release", "api is v2", False, 0, False))

    assert receipt["status"] == "queued" and "has not read it yet" in receipt["detail"]
    assert len(messages) == 3 and box.is_waiting(tmp_path, "s1", receipt["id"])
    agent.api_mode = "chat_completions"  # a turn that can take it: same message, delivered once
    box.receive(agent, messages)
    assert "api is v2" in messages[-1]["content"] and not box.is_waiting(tmp_path, "s1", receipt["id"])


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX sh wrapper for the fake codex binary")
def test_a_codex_thread_is_sent_the_waiting_message_with_the_next_prompt(codex_agent, tmp_path):
    from agent.transports.codex_app_server_session import CodexAppServerSession
    agent = codex_agent
    fake = FakeCodex(tmp_path, [{"steps": [{"kind": "message", "text": "ok"}]}] * 3)
    agent._codex_session = CodexAppServerSession(codex_bin=str(fake.bin), cwd=str(tmp_path))
    try:
        history = agent.run_conversation("hello")["messages"]
        _file(tmp_path, RECORD)
        history = agent.run_conversation("anything new?", conversation_history=history)["messages"]
        agent.run_conversation("and now?", conversation_history=history)
    finally:
        agent._codex_session.close()
    sent = [json.dumps(r["msg"]["params"]["input"]) for r in fake.requests("turn/start")]
    assert ["api is v2" in text for text in sent] == [False, True, False]
    assert sent[1].index("[/AGENT MESSAGE]") < sent[1].index("anything new?")
    users = [row["content"] for row in conversation(agent.persistence, "s1") if row["role"] == "user"]
    assert [("api is v2" in text, text.endswith("anything new?")) for text in users] == [
        (False, False), (True, False), (False, True), (False, False)]

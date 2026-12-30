"""Turn-start compaction must not hold the only copy of the input it was started by.

The summary request can take minutes. The input's row used to be written after it, so a process that died
during the call lost what the user typed: neither the transcript nor the next turn's request had it.

Everything else this file used to pin is covered by the zero-mock properties in
``tests/agent/compaction/test_compaction_d6c_properties.py`` (group F). These two cases stay because a real
SQLite store cannot commit a write and then raise from it (every trigger aborts inside the same transaction),
so "the save committed but its acknowledgement was lost" needs a fault injected at the storage driver: making
``session_persistence`` ignore an unacknowledged row id is caught here and nowhere else.
"""

import sqlite3
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from persistence.conversation.messages import ConversationRequest
from tests.fixtures.storage_read import conversation, transcript_rows


def _reply(content, prompt_tokens=5_000):
    message = SimpleNamespace(content=content, tool_calls=None)
    usage = SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=100, total_tokens=prompt_tokens + 100)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="stop")], model="test/model", usage=usage)


@pytest.fixture
def chat(tmp_path, monkeypatch):
    """A chat whose last answer reported usage over the threshold, so its next turn compacts first."""
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr("agent.title_generator.call_llm", lambda **_kw: _reply("Title"))
    db = open_persistence(profile_scope(home=tmp_path))
    with patch("agent.process_bootstrap.OpenAI"):
        agent = AIAgent(api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1", model="test/model",
                        quiet_mode=True, persistence=db, session_id="sid", skip_context_files=True, skip_memory=True)
    agent.client, agent.tool_delay, agent.save_trajectories = MagicMock(), 0, False
    agent.context_compressor.prepared_compaction = None  # the summary is asked for at turn start, not ahead of it

    def turn(text, summary=None, tokens=5_000, **kwargs):
        history = [m for m in conversation(db, agent.session_id, ConversationRequest(repair_alternation=True))]
        agent.client.chat.completions.create.reset_mock()
        agent.client.chat.completions.create.side_effect = [_reply("answer " + "lorem ipsum " * 300, tokens)]
        with patch("agent.compaction.context_compressor.call_llm", summary or (lambda **_kw: _reply("## Goal\nSteps."))):
            return agent.run_conversation(text, conversation_history=history, task_id="sid", **kwargs)

    for n in range(14):
        turn(f"step {n}", tokens=200_000 if n == 13 else 5_000)
    yield SimpleNamespace(db=db, agent=agent, turn=turn, path=tmp_path / "state.db")
    db.close()


def _saved(chat, text):
    """Active rows holding ``text`` as an independent process sees them."""
    with sqlite3.connect(f"file:{chat.path}?mode=ro", uri=True) as conn:
        return [r[0] for r in conn.execute(
            "SELECT content FROM messages WHERE active = 1 AND role = 'user' AND content LIKE ?", (f"%{text}%",))]


@pytest.mark.parametrize("fault", ["ack_lost", "ack_lost_unreadable"])
def test_failed_first_save_is_never_summarized_unsaved_nor_written_twice(chat, fault):
    """A save that raised may have committed. The turn's context is injected afterwards, so a blind retry no
    longer matches the stored row: the outcome is read back first, and nothing is summarized until it is known."""
    messages = type(chat.db.messages)
    real_append, real_read = messages.append_batch, messages.read_transcript
    faults, unreadable, at_summary = [fault], [fault == "ack_lost_unreadable"], []

    def append(self, session_id, rows, **kw):
        if faults and any("LIVE ASK" in str(r.content) for r in rows):
            if faults.pop() != "rejected":
                real_append(self, session_id, rows, **kw)
            raise sqlite3.OperationalError("disk I/O error")
        return real_append(self, session_id, rows, **kw)

    def read(self, *a, **kw):
        if not faults and unreadable and unreadable.pop():
            raise sqlite3.OperationalError("disk I/O error")
        return real_read(self, *a, **kw)

    def summary(**_kw):
        at_summary.append(len(_saved(chat, "LIVE ASK")))
        return _reply("## Goal\nSteps.")

    with patch.object(messages, "append_batch", append), patch.object(messages, "read_transcript", read), \
            patch("hermes_cli.lifecycle.invoke_hook",
                  side_effect=lambda name, **_kw: [{"context": "PLUGIN"}] if name == "pre_llm_call" else []):
        chat.turn("LIVE ASK", summary)

    assert not faults
    assert at_summary == [1]  # unreadable: turn start skips, and the loop compacts once the row is known
    rows = [r for r in transcript_rows(chat.db, chat.agent.session_id) if r["content"] == "LIVE ASK"]
    assert len(rows) == 1 and "PLUGIN" in rows[0]["api_content"]

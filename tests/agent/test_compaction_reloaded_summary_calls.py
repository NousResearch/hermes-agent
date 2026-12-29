"""A tool batch kept right after a compaction summary survives the next compaction in a reopened chat.

The summary and the assistant row that issued the batch are adjacent assistant rows, so loading the chat joins
them into one. The next compaction must drop the old summary only: dropping the calls too orphans their results,
which then leave the chat without being summarized, kept or listed among the archived outputs.
"""

import json
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from agent.compaction.conversation_compression import compress_context
from persistence.conversation.messages import ConversationRequest
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session
from tools.results import pruned_archive_refs

SID = "20261224_000000_reload"


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    return tmp_path


def _round(*ids, chars=48_000, text=""):
    calls = [{"id": i, "type": "function", "function": {"name": "web_extract", "arguments": json.dumps({"urls": [i]})}}
             for i in ids]
    return [{"role": "assistant", "content": text, "tool_calls": calls},
            *({"role": "tool", "tool_call_id": i, "content": f"RESULT {i}\n" + "x " * (chars // 2)} for i in ids)]


def _active(home):
    """The stored chat as every surface loads it to continue it."""
    request = ConversationRequest(repair_alternation=True, include_row_ids=True)
    with open_persistence(profile_scope(home=Path(home))) as db:
        return [m.as_openai_message() for m in db.messages.read_conversation(SID, request)]


def _compact(home, new_rows):
    """One process: load the stored chat, add *new_rows*, compact in place, close."""
    from run_agent import AIAgent

    history = _active(home)
    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message.content = "## Goal\nRead the pages.\n## Progress\nSeveral read."
    with open_persistence(profile_scope(home=Path(home))) as db, \
            patch("agent.compaction.context_compressor.call_llm", return_value=response), \
            patch("agent.compaction.context_compressor.get_model_context_length", return_value=200_000):
        agent = AIAgent(api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model", quiet_mode=True,
                        persistence=db, session_id=SID, skip_context_files=True, skip_memory=True)
        messages = [*history, *new_rows]
        agent._persist_session(messages, conversation_history=history)
        compress_context(agent, messages, approx_tokens=agent.context_compressor.threshold_tokens + 1, system_message="sys")


@pytest.mark.parametrize("text", ["", "Reading three more."])
def test_a_batch_joined_to_the_summary_on_reload_survives_the_next_compaction(home, text):
    with open_persistence(profile_scope(home=Path(home))) as db:
        seed_session(db, SID, "cli", model="test/model")
    batch = ["call_k1", "call_k2", "call_k3"]
    _compact(home, [{"role": "user", "content": "read them"}, *_round("call_a", chars=2000),
                    *_round("call_b1", "call_b2", "call_b3"), {"role": "assistant", "content": "first pages read"},
                    {"role": "user", "content": "read the rest"}, *_round("call_b4"), *_round(*batch, text=text)])

    loaded = _active(home)
    joined = [m for m in loaded if [c["id"] for c in m.get("tool_calls") or ()] == batch]
    assert len(joined) == 1 and "## Goal" in joined[0]["content"], "setup: the summary and the batch did not join"

    _compact(home, [{"role": "assistant", "content": "part one done"}, {"role": "user", "content": "go on"},
                    *_round("call_c", chars=2000)])

    rows = _active(home)
    results = {m["tool_call_id"] for m in rows if m.get("role") == "tool"}
    calls = {c["id"] for m in rows for c in m.get("tool_calls") or ()}
    assert set(batch) <= results and calls == results, "the batch left the chat unsummarized"
    files = {f"cache/pruned/{name}" for name in os.listdir(home / "cache" / "pruned")}
    assert files - pruned_archive_refs(loaded) <= pruned_archive_refs(rows), "an archived output is named nowhere"
    assert json.dumps(rows).count("## Goal") == 1, "the old summary was kept beside the new one"
    if text:
        assert text in json.dumps(rows)

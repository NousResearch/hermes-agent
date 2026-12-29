"""A store replay must not rewrite separate durable rows on the next unseeded flush."""

import pytest

from gateway.mirror import mirror_to_session
from gateway.run import _build_gateway_agent_history
from persistence.conversation.messages import ConversationRequest
from persistence_assembly import open_persistence_reader
from tests.agent.test_tool_call_incremental_persistence import (
    _attach_real_session_db, _disable_background_titles, _make_agent,
)
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages
from tests.gateway.fixtures.storage_handles import close_storage_handles


def _name(key):
    return "read_file" if key == "c" else "terminal"


def _calls(*keys):
    return {"role": "assistant", "content": "", "finish_reason": "tool_calls", "tool_calls": [
        {"id": key, "type": "function", "function": {"name": _name(key), "arguments": "{}"}}
        for key in keys
    ]}


def _result(key):
    return {"role": "tool", "tool_call_id": key, "tool_name": _name(key), "content": f"result {key}"}


@pytest.mark.parametrize("next_batch", [False, True])
@pytest.mark.parametrize("interruptions", [("a",), ("b",), ("a", "b")])
def test_rejoined_results_survive_unseeded_flush(tmp_path, monkeypatch, next_batch, interruptions):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    path = tmp_path / "state.db"
    agent = _make_agent(tmp_path)
    store = _attach_real_session_db(agent, path, "split")
    seed_messages(store, "split", {"role": "user", "content": "check"}, _calls("a", "b", "c"))
    for key in "abc":
        seed_messages(store, "split", _result(key))
        if key in interruptions:
            assert mirror_to_session("telegram", "123", f"sent after {key}", session_id="split")
    if next_batch:
        seed_messages(store, "split", _calls("d"), _result("d"))
    seed_messages(store, "split", {"role": "assistant", "content": "done", "finish_reason": "stop"})

    def replay():
        with open_persistence_reader(path) as reader:
            raw = conversation(reader, "split")
            rows = conversation(reader, "split", ConversationRequest(repair_alternation=True))
        history, _ = _build_gateway_agent_history(rows)
        assert [m["content"] for m in history if m["role"] == "tool"] == [
            f"result {key}" for key in ("abcd" if next_batch else "abc")
        ]
        text = "\n".join(m["content"] for m in history if m["role"] == "assistant")
        for key in interruptions:
            assert text.count(f"sent after {key}") == 1
        return raw, history

    before, messages = replay()
    assert agent._persist_session(messages) is True
    after, _ = replay()
    assert after == before

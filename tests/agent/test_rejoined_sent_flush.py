"""A store-read fold of persisted rows rejoined behind a sent mirror must stay read-only across flush."""

import pytest

from gateway.mirror import mirror_to_session
from gateway.run import _build_gateway_agent_history
from persistence.conversation.messages import ConversationRequest
from persistence_assembly import open_persistence_reader
from session_rules.turns import repair_message_sequence
from tests.agent.test_tool_call_incremental_persistence import _attach_real_session_db, _make_agent
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages
from tests.gateway.fixtures.storage_handles import close_storage_handles


def _tool_name(index: int) -> str:
    return "read_file" if index == 2 else "terminal"


def _calls(*indices: int) -> dict:
    return {
        "role": "assistant",
        "content": "",
        "finish_reason": "tool_calls",
        "tool_calls": [
            {"id": f"call_{i}", "type": "function", "function": {"name": _tool_name(i), "arguments": "{}"}}
            for i in indices
        ],
    }


def _result(index: int) -> dict:
    return {"role": "tool", "tool_call_id": f"call_{index}", "tool_name": _tool_name(index), "content": f"RESULT {index}"}


@pytest.mark.parametrize("next_batch", [False, True])
@pytest.mark.parametrize("sent_at", [(0,), (1,), (2,), (0, 2)])
def test_rejoined_sent_rows_do_not_rewrite_store_on_unseeded_flush(tmp_path, monkeypatch, next_batch, sent_at):
    """Rejoining results across a mirrored assistant row can fold two persisted assistant rows for replay;
    an unseeded flush must not rewrite the earlier mirror row or duplicate the folded reply."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    path = tmp_path / "state.db"
    agent = _make_agent(tmp_path)
    store = _attach_real_session_db(agent, path, "split")
    seed_messages(store, "split", {"role": "user", "content": "check"}, _calls(0, 1, 2))
    for i in range(3):
        if i in sent_at:
            assert mirror_to_session("telegram", "123", f"sent {i}", session_id="split")
        seed_messages(store, "split", _result(i))
    if next_batch:
        seed_messages(store, "split", _calls(3), _result(3))
    seed_messages(store, "split", {"role": "assistant", "content": "all fine", "finish_reason": "stop"})

    expected_results = [f"RESULT {i}" for i in (range(4) if next_batch else range(3))]

    def replay():
        with open_persistence_reader(path) as reader:
            raw = conversation(reader, "split")
            rows = conversation(reader, "split", ConversationRequest(repair_alternation=True))
        history, _ = _build_gateway_agent_history(rows)
        assert [m["content"] for m in history if m["role"] == "tool"] == expected_results
        assistant_text = "\n".join(m["content"] for m in history if m["role"] == "assistant")
        for i in sent_at:
            assert assistant_text.count(f"sent {i}") == 1
        return raw, history

    before, messages = replay()
    assert agent._persist_session(messages) is True
    after, _ = replay()
    assert after == before


def test_store_read_fold_with_unsaved_assistant_row_still_clears_persist_marker():
    """Only folding two already-persisted rows stays read-only; folding an unsaved reply must still flush."""
    rows = [
        {"role": "assistant", "content": "sent", "_db_persisted": True},
        {"role": "assistant", "content": "live reply"},
    ]
    repair_message_sequence(None, rows, store_read=True)
    assert len(rows) == 1
    assert rows[0]["content"] == "sent\nlive reply"
    assert not rows[0].get("_db_persisted")

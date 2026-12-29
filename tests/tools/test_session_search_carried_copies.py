"""Copies that compaction leaves of one unchanged tool result are one session_search result, with the full text."""
import json
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.compaction.conversation_compression import finalize_context_engine_compression_notification
from agent.compaction.modes.manual import compress_now, parse_compress_args
from persistence import RowVisibility
from persistence.conversation.messages import ConversationRequest, TranscriptRead, TranscriptView
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages, seed_session
from tools.session_search_tool import session_search


def _aux_llm(**_kwargs):
    message = SimpleNamespace(content="## Goal\nCheck the deploys.", tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")], model="aux", usage=None)


def _turn(first, count, lines):
    """One user turn that reads *count* logs, one per tool round."""
    rows = [{"role": "user", "content": f"check deploys from {first}"}]
    for n in range(first, first + count):
        call = {"id": f"c{n}", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": f"{n}.log"})}}
        rows += [{"role": "assistant", "content": "", "tool_calls": [call]},
                 {"role": "tool", "tool_call_id": f"c{n}", "tool_name": "read_file",
                  "content": f"DEPLOYMARK log number{n}x\n" + "step ok\n" * lines}]
    return [*rows, {"role": "assistant", "content": f"checked from {first}"}]


@pytest.mark.parametrize("left_as, turns, lines", [
    (RowVisibility.REWOUND, (4, 2, 1, 6, 1), 2500),  # carried whole more than once, then demoted to a stub
    (RowVisibility.COMPACTION_ARCHIVED, (6, 4, 4, 4), 250),  # a protected head result, archived again with its copy
])
def test_repeated_whole_copies_are_one_result(tmp_path, monkeypatch, left_as, turns, lines):
    from gateway.run import _build_gateway_agent_history
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr("agent.compaction.context_compressor.call_llm", _aux_llm)
    db = open_persistence(profile_scope(home=tmp_path))
    try:
        with patch("agent.process_bootstrap.OpenAI"):
            agent = AIAgent(api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1", model="test/model",
                            quiet_mode=True, persistence=db, session_id="sid", skip_context_files=True, skip_memory=True)
        agent.client = MagicMock()
        seed_session(db, "sid", "cli")
        for i, count in enumerate(turns):  # the real compressor picks every boundary and every demotion
            seed_messages(db, "sid", *_turn(sum(turns[:i]), count, lines))
            history = _build_gateway_agent_history(conversation(db, "sid", ConversationRequest(repair_alternation=True)))[0]
            assert compress_now(agent, history, parse_compress_args(""), system_message="").committed
            finalize_context_engine_compression_notification(agent, committed=True)

        rows = {row.id: row for row in db.messages.read_transcript("sid", TranscriptRead(view=TranscriptView.ALL)) if row.role == "tool"}
        copies = defaultdict(list)
        for row in rows.values():
            copies[row.tool_call_id].append(row)
        whole = {cid: next(r.content for r in group if r.content.count("step ok") == lines) for cid, group in copies.items()}
        repeated = [cid for cid, group in copies.items() if sum(r.visibility is left_as and r.content == whole[cid] for r in group) > 1
                    and (left_as is RowVisibility.COMPACTION_ARCHIVED or any(
                        r.visibility is not RowVisibility.REWOUND and r.content != whole[cid] for r in group))]
        assert repeated, "the schedule no longer produces the repeated copies under test"

        def found(query, limit):
            hits = json.loads(session_search(query=query, session_id="sid", role_filter="tool", detail="full", limit=limit,
                                             current_session_id="sid", persistence=db))["results"]
            return [rows[h["match_message_id"]] for h in hits]

        for cid in repeated:
            assert [row.content == whole[cid] for row in found(whole[cid].split()[2], 10)] == [True], cid
        names = [row.tool_call_id for row in found("DEPLOYMARK", 10)]
        assert len(names) == 10 and len(set(names)) == 10, names
    finally:
        db.close()

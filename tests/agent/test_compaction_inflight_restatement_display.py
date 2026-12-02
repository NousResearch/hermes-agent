"""A request compaction re-states mid-turn shows once, as typed, on every transcript read (#131104).

When a compaction cuts the turn-opening request into the summary, the compressor re-states it after the
handoff under the ``[STILL IN PROGRESS — …]`` frame: as its own user row (same ``message_uid``) or after a
carrier's end marker (the carrier records the request's uid as absorbed). The archived original stays in
the display history, so every reader painted the request twice, the second copy inside the frame.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.context_compressor import _INFLIGHT_TASK_REPLAY_HEADER
from tests.agent.test_in_place_preflight_rewind import _aux_llm, _reply
from tests.agent.test_split_turn_compaction import _ACTIVE_REQUEST, _make_compressor, _oversized_active_turn


def _read_call(index, path, prompt_tokens):
    call = SimpleNamespace(id=f"call_{index}", type="function",
                           function=SimpleNamespace(name="read_file", arguments=json.dumps({"path": path})))
    response = SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content="", tool_calls=[call]), finish_reason="tool_calls")], model="test/model")
    response.usage = SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=50, total_tokens=prompt_tokens + 50)
    return response


@pytest.fixture
def db(tmp_path):
    from persistence_assembly import open_persistence, profile_scope

    store = open_persistence(profile_scope(home=tmp_path))
    yield store
    store.close()


def _surface_texts(db, sid):
    """Every user-visible transcript read of *sid*, as ``{surface: [text of each shown row]}``."""
    from tui_gateway import server
    from hermes_cli.cli_agent_setup_mixin import _collect_resume_entries
    from hermes_cli.web_routers.sessions import _project_for_display
    from persistence.conversation.messages import ConversationRequest, TranscriptRead, TranscriptView

    def page(view):
        rows = db.messages.read_transcript(sid, TranscriptRead(view=view, limit=500, latest=True, include_lineage=True))
        return _project_for_display([row.as_wire_row() for row in rows], inline_images=False)

    display = [m.as_openai_message() for m in db.messages.read_resume_conversations(sid).display]
    history = [m.as_openai_message() for m in db.messages.read_conversation(
        sid, ConversationRequest(include_lineage=True, include_row_ids=True))]
    reads = {
        "desktop /messages include_compacted": page(TranscriptView.DISPLAY),
        "desktop /messages active": page(TranscriptView.ACTIVE),
        "session.history": server._history_to_messages(history),
        "session.resume display": server._history_to_messages(display),
        "cli --resume recap": [{"content": text} for role, text in _collect_resume_entries(display, {}, str)[0]
                               if role == "user"],
        "timeline": [{"content": e.preview} for e in db.messages.read_session_timeline(sid, limit=500).entries],
    }
    def text(m):
        shown = m.get("display_content") if m.get("display_content") is not None else m.get("content", m.get("text"))
        return str(shown)

    return {name: [text(m) for m in rows if m.get("display_kind") != "hidden"] for name, rows in reads.items()}


def _assert_request_shown_once(db, sid, request):
    for surface, texts in _surface_texts(db, sid).items():
        shown = [text for text in texts if request[:40] in text]
        assert shown == [request], (surface, shown)
        assert not any(_INFLIGHT_TASK_REPLAY_HEADER[:18] in text for text in texts), surface


def test_real_turn_mid_turn_compaction_shows_the_request_once(db, tmp_path, monkeypatch):
    """Real AIAgent turn whose tool chain compacts mid-turn: the standalone re-statement row."""
    from run_agent import AIAgent

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr("agent.context_compressor.call_llm", _aux_llm)
    monkeypatch.setattr("agent.title_generator.call_llm", _aux_llm)
    with patch("agent.process_bootstrap.OpenAI"):
        agent = AIAgent(api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1", model="test/model",
                        quiet_mode=True, persistence=db, session_id="sid", skip_context_files=True, skip_memory=True,
                        enabled_toolsets=["file"])
    agent.client, agent.tool_delay, agent.save_trajectories = MagicMock(), 0, False
    # compression.tail_mode legacy with a tiny target_ratio: the turn's own tool chain outgrows the tail, so
    # the request falls into the summary and is re-stated after it.
    compressor = agent.context_compressor
    compressor.tail_mode, compressor.summary_target_ratio, compressor.protect_last_n = "legacy", 0.01, 3
    compressor.tail_token_budget = None
    history = []
    for n in range(1, 9):
        agent.client.chat.completions.create.side_effect = [_reply(f"A{n} " + "lorem ipsum " * 300, 5_000)]
        history = agent.run_conversation(user_message=f"U{n} older request", conversation_history=history,
                                         task_id="sid")["messages"]
    shards = tmp_path / "shards"
    shards.mkdir()
    for i in range(10):
        (shards / f"shard_{i}.txt").write_text("\n".join(f"shard {i} line {j} " + "data " * 12 for j in range(60)))
    over = agent.context_compressor.threshold_tokens + 5_000
    agent.client.chat.completions.create.side_effect = [
        *(_read_call(i, str(shards / f"shard_{i}.txt"), over if i == 6 else 5_000 + i * 1_000) for i in range(10)),
        _reply("DONE", 20_000)]

    result = agent.run_conversation(user_message=_ACTIVE_REQUEST, conversation_history=history, task_id="sid")

    assert result["final_response"] == "DONE"
    model = [m.as_openai_message() for m in db.messages.read_resume_conversations("sid").model]
    assert any(_INFLIGHT_TASK_REPLAY_HEADER in str(m.get("content")) for m in model)  # the model keeps it
    _assert_request_shown_once(db, "sid", _ACTIVE_REQUEST)


def test_carrier_restatement_shows_the_request_once(db, monkeypatch):
    """The merged layout: the request re-stated after the carrier's end marker, its uid absorbed."""
    from agent.conversation_compression import _ensure_compressed_has_user_turn
    from persistence.conversation.messages import NewMessage
    from tests.fixtures.storage_read import conversation
    from tests.fixtures.storage_seed import seed_messages, seed_session

    seed_session(db, "sid", "cli")
    seed_messages(db, "sid", *_oversized_active_turn())
    original = conversation(db, "sid")
    monkeypatch.setattr("agent.context_compressor.call_llm", _aux_llm)
    compressor = _make_compressor()
    compacted = compressor.compress(original, current_tokens=90_000, force=True)
    _ensure_compressed_has_user_turn(original, compacted)
    db.messages.compact("sid", [NewMessage.from_live(m) for m in compacted])

    assert compressor._has_merged_inflight_replay(next(m for m in compacted if m.get("_compressed_summary")))
    _assert_request_shown_once(db, "sid", _ACTIVE_REQUEST)


def test_restatement_written_before_the_flag_shows_once(db):
    """Most stored re-statements predate the display_metadata flag: the frame alone names them."""
    from persistence.conversation.messages import NewMessage
    from session_rules.turns import SUMMARY_PREFIX, _SUMMARY_END_MARKER
    from tests.fixtures.storage_read import conversation
    from tests.fixtures.storage_seed import seed_messages, seed_session

    seed_session(db, "sid", "cli")
    seed_messages(db, "sid", {"role": "user", "content": "older"}, {"role": "assistant", "content": "done"},
                  {"role": "user", "content": _ACTIVE_REQUEST})
    request = conversation(db, "sid")[-1]
    db.messages.compact("sid", [NewMessage.from_live(m) for m in (
        {"role": "assistant", "content": f"{SUMMARY_PREFIX}\n## Goal\nshards\n\n{_SUMMARY_END_MARKER}",
         "_compressed_summary": True},
        {"role": "user", "content": f"{_INFLIGHT_TASK_REPLAY_HEADER}\n{_ACTIVE_REQUEST}",
         "message_uid": request["message_uid"]},
    )])

    _assert_request_shown_once(db, "sid", _ACTIVE_REQUEST)

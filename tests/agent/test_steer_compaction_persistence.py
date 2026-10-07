"""Regression coverage for steer display identity across compactions (#117137)."""

from unittest.mock import patch

from agent.prompt_builder import steer_user_row
from persistence.conversation.messages import NewMessage, TranscriptRead, TranscriptView
from run_agent import AIAgent
from tests.fixtures.storage_read import transcript_rows
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


def test_flushed_steer_keeps_one_display_identity_across_compactions(tmp_path):
    db = storage_handle(tmp_path)
    session_id = "steer-compaction"
    with (
        patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"}),
        patch("agent.model_metadata.fetch_model_metadata", return_value={}),
    ):
        agent = AIAgent(
            api_key="test-key",
            base_url="https://openrouter.ai/api/v1",
            model="test/model",
            quiet_mode=True,
            persistence=db,
            session_id=session_id,
            skip_context_files=True,
            skip_memory=True,
        )
    agent._ensure_db_session()
    steer = steer_user_row("focus on the persistence failure")

    agent._flush_messages_to_session_db([steer], [])

    durable_timestamp = transcript_rows(db, session_id)[0]["timestamp"]
    assert steer["timestamp"] == durable_timestamp

    for _ in range(2):
        db.messages.compact(session_id, [NewMessage.from_live(dict(steer))])

    physical = transcript_rows(db, session_id, TranscriptRead(view=TranscriptView.ALL))
    assert len([row for row in physical if row["display_kind"] == "steer"]) == 3
    visible = transcript_rows(db, session_id, TranscriptRead(view=TranscriptView.DISPLAY))
    assert [(row["display_kind"], row["content"]) for row in visible] == [
        ("steer", steer["content"]),
    ]


def test_steer_after_model_switch_keeps_correction_through_repair_and_flush(tmp_path):
    """#132165, the full sequence: a model-switch marker row precedes the opening prompt, the
    alternation repair merges the two (no exact match for the prompt survives), a mid-turn steer
    row lands after a tool result, and the persist override is flushed. The correction must be
    stored as the steer row's content, not displaced by the opening prompt."""
    from agent.turn_context import _reset_per_turn_agent_state
    from agent.turn_iteration_prep import prepare_iteration

    db = storage_handle(tmp_path)
    session_id = "steer-after-model-switch"
    with (
        patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"}),
        patch("agent.model_metadata.fetch_model_metadata", return_value={}),
    ):
        agent = AIAgent(
            api_key="test-key",
            base_url="https://openrouter.ai/api/v1",
            model="test/model",
            quiet_mode=True,
            persistence=db,
            session_id=session_id,
            skip_context_files=True,
            skip_memory=True,
        )
    agent._ensure_db_session()
    _reset_per_turn_agent_state(agent)
    prompt = "the opening prompt"
    agent._persist_user_message_override = prompt
    messages = [
        {"role": "user", "content": "[System: The active model for this chat has changed to haiku.]",
         "display_kind": "model_switch"},
        {"role": "user", "content": prompt},
    ]
    prep = prepare_iteration(
        agent, messages=messages, api_call_count=1, user_message=prompt, current_turn_user_idx=1,
    )
    messages = prep.messages
    assert len(messages) == 1  # the repair merged the marker into the prompt row
    messages += [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "t", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "out"},
        steer_user_row("focus on the persistence failure"),
    ]
    prep = prepare_iteration(
        agent, messages=messages, api_call_count=2, user_message=prompt,
        current_turn_user_idx=prep.current_turn_user_idx,
    )
    assert prep.messages[prep.current_turn_user_idx].get("display_kind") != "steer"

    agent._flush_messages_to_session_db(prep.messages, [])

    steer_rows = [row for row in transcript_rows(db, session_id) if row["display_kind"] == "steer"]
    assert len(steer_rows) == 1
    assert "focus on the persistence failure" in steer_rows[0]["content"]
    assert prompt not in steer_rows[0]["content"]

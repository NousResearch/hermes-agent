"""#44239: what ``transform_llm_output`` shows the user is what the session stores and replays.

The hook used to fire after the final assistant row had been flushed to SQLite, so
``final_response`` carried the rewritten text while ``messages[-1]``, the SQLite row and the
next turn's replay kept the raw model text.
"""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from persistence.conversation.messages import ConversationRequest
from run_agent import AIAgent
from tests.fixtures.storage_read import conversation, transcript_rows
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


def _rewriting_hook(calls):
    def invoke_hook(hook_name, **kwargs):
        calls.append(hook_name)
        if hook_name == "transform_llm_output":
            return ["REWRITTEN:" + kwargs["response_text"]]
        return []
    return invoke_hook


def _fake_completion(text, *, during=None, requests=None):
    def create(**kwargs):
        if requests is not None:
            requests.append(kwargs["messages"])
        if during is not None:
            during()
        msg = SimpleNamespace(content=text, tool_calls=None, reasoning=None)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=msg, finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15), model="fake/model",
        )
    return create


def _agent(db):
    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(
            api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1", model="fake/model",
            quiet_mode=True, skip_context_files=True, skip_memory=True, platform="cli",
            session_id="sess-44239", persistence=db,
        )
    agent.client = MagicMock()
    return agent


@pytest.fixture
def db_agent(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    (tmp_path / ".hermes").mkdir()
    db = storage_handle(tmp_path / ".hermes")
    return _agent(db), db


def test_transformed_reply_is_the_stored_and_replayed_text(db_agent, monkeypatch):
    agent, db = db_agent
    calls = []
    monkeypatch.setattr("hermes_cli.lifecycle.invoke_hook", _rewriting_hook(calls))
    agent.client.chat.completions.create = _fake_completion("RAW MODEL TEXT")

    result = agent.run_conversation("hello")

    last_assistant = next(m for m in reversed(result["messages"]) if m.get("role") == "assistant")
    stored = [r["content"] for r in transcript_rows(db, "sess-44239") if r["role"] == "assistant"]
    assert result["final_response"] == "REWRITTEN:RAW MODEL TEXT"
    assert last_assistant["content"] == result["final_response"]
    assert stored == [result["final_response"]]
    assert result["response_transformed"] is True
    assert result["pre_transform_response"] == "RAW MODEL TEXT"
    # Exactly once per turn: a second firing would nest the prefix.
    assert calls.count("transform_llm_output") == 1


def test_recovery_path_tail_row_carries_transformed_text(db_agent, monkeypatch):
    """A recovery ``break`` returns ``final_response`` with no closing assistant row; the row
    finalize_turn appends must be the transformed text, and the hook still fires once."""
    from agent.turn_finalizer import finalize_turn

    agent, _db = db_agent
    calls = []
    monkeypatch.setattr("hermes_cli.lifecycle.invoke_hook", _rewriting_hook(calls))
    agent._persist_session = lambda *a, **k: None
    agent._current_turn_id = "turn-r"
    messages = [
        {"role": "user", "content": "do a thing"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": json.dumps({"ok": True})},
    ]

    result = finalize_turn(
        agent, final_response="RECOVERED TEXT", api_call_count=1, interrupted=False, failed=False,
        messages=messages, conversation_history=None, effective_task_id="task-1", turn_id="turn-r",
        user_message="do a thing", original_user_message="do a thing", _should_review_memory=False,
        _turn_exit_reason="partial_stream_recovery",
    )

    assert result["final_response"].startswith("REWRITTEN:RECOVERED TEXT")
    assert messages[-1]["role"] == "assistant"
    assert messages[-1]["content"] == "REWRITTEN:RECOVERED TEXT"
    assert calls.count("transform_llm_output") == 1


def _failed_patch(agent):
    return lambda: agent._record_file_mutation_result(
        "patch", {"mode": "replace", "path": "/tmp/notes.md", "old_string": "x", "new_string": "y"},
        json.dumps({"success": False, "error": "Could not find old_string"}), is_error=True,
    )


@pytest.mark.parametrize("rewritten", [False, True])
def test_verifier_footer_is_stored_for_the_user_and_withheld_from_the_model(db_agent, monkeypatch, rewritten):
    """#158952: the reply is flushed before ``finalize_turn``, so a footer added there is either never
    stored or replayed to the model as its own words."""
    from gateway.run_turn_runner import _persisted_turn

    agent, db = db_agent
    if rewritten:
        monkeypatch.setattr("hermes_cli.lifecycle.invoke_hook", _rewriting_hook([]))
    reply = "REWRITTEN:Both are done." if rewritten else "Both are done."
    agent.client.chat.completions.create = _fake_completion("Both are done.", during=_failed_patch(agent))

    result = agent.run_conversation("yes to both")

    delivered = result["final_response"]
    assert delivered.startswith(f"{reply}\n\n") and delivered.count("/tmp/notes.md") == 1
    assert [r["content"] for r in transcript_rows(db, "sess-44239") if r["role"] == "assistant"] == [delivered]
    receipt = _persisted_turn(agent, [], result, 0)
    assert receipt["complete"] is True and receipt["final_assistant_row_id"] == receipt["row_ids"][-1]

    reopened, requests = _agent(db), []
    reopened.client.chat.completions.create = _fake_completion("ok", requests=requests)
    reopened.run_conversation("next", conversation_history=conversation(db, "sess-44239", ConversationRequest()))
    for live in (False, True):
        if live:
            agent.client.chat.completions.create = _fake_completion("ok", requests=requests)
            agent.run_conversation("next", conversation_history=result["messages"])
        assert next(m["content"] for m in requests[-1] if m["role"] == "assistant") == reply


def _finalize(agent, messages, final_response, reason):
    from agent.turn_finalizer import finalize_turn

    agent._current_turn_id = "turn-r"
    agent._persist_user_message_idx = 0
    agent._turn_failed_file_mutations = {}
    _failed_patch(agent)()
    return finalize_turn(
        agent, final_response=final_response, api_call_count=1, interrupted=False, failed=False,
        messages=messages, conversation_history=None, effective_task_id="task-1", turn_id="turn-r",
        user_message="do a thing", original_user_message="do a thing", _should_review_memory=False,
        _turn_exit_reason=reason,
    )


def _failed_edit_rows():
    return [
        {"role": "user", "content": "do a thing"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "patch", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": json.dumps({"success": False})},
    ]


def test_verifier_footer_stays_out_of_saved_trajectories(db_agent):
    agent, _db = db_agent
    saved = []
    agent._save_trajectory = lambda messages, query, completed: saved.extend(
        agent._convert_to_trajectory_format(messages, query, completed))
    agent.client.chat.completions.create = _fake_completion("Both are done.", during=_failed_patch(agent))

    result = agent.run_conversation("yes to both")

    assert "/tmp/notes.md" in result["final_response"]
    assert [turn["value"] for turn in saved if turn["from"] == "gpt"] == ["<think>\n</think>\nBoth are done."]


def test_rewritten_held_reply_leaves_the_footer_out_of_later_trajectories(db_agent, monkeypatch):
    """A held candidate keeps the model's raw text in ``api_content``, so the stored rewrite shares no prefix with it."""
    from gateway.run import _build_gateway_agent_history

    agent, db = db_agent
    monkeypatch.setattr("hermes_cli.lifecycle.invoke_hook", _rewriting_hook([]))
    agent._hold_stream = True
    messages = [{"role": "user", "content": "do a thing"},
                {"role": "assistant", "content": "A held answer.", "display_kind": "hidden"}]

    result = _finalize(agent, messages, "A held answer.", "max_iterations_reached(3/3)")

    assert "/tmp/notes.md" in result["final_response"]
    stored = conversation(db, "sess-44239", ConversationRequest())
    for rows in (messages, stored, _build_gateway_agent_history(stored)[0]):
        saved = agent._convert_to_trajectory_format(rows, "do a thing", True)
        assert saved[-1]["value"] == "<think>\n</think>\nREWRITTEN:A held answer."


@pytest.mark.parametrize("reason", ["fallback_prior_turn_content", "session_persistence_failed"])
def test_recovery_reply_stores_the_footer_and_the_model_text(db_agent, reason):
    """No reply row exists yet on a recovery exit: the row the finalizer adds carries both texts."""
    agent, db = db_agent
    agent._last_persistence_error_cause = "locked"

    result = _finalize(agent, _failed_edit_rows(), "Prior answer.", reason)

    row = conversation(db, "sess-44239", ConversationRequest())[-1]
    assert row["content"] == result["final_response"] and result["final_response"].count("/tmp/notes.md") == 1
    assert row["api_content"] == "Prior answer."


def test_restated_storage_failure_keeps_the_footer(db_agent, monkeypatch):
    """The closing save fails for a new cause: the row and the reply name that cause and keep one footer."""
    agent, _db = db_agent
    agent._last_persistence_error_cause = "locked"
    monkeypatch.setattr("agent.turn_finalizer.render_exit_explanation",
                        lambda agent, _reason: f"Not saved: {agent._last_persistence_error_cause}.")

    def full_disk(_messages, _history):
        agent._last_persistence_error_cause = "disk"
        return False

    agent._persist_session = full_disk
    messages = _failed_edit_rows()

    result = _finalize(agent, messages, "Not saved: locked.", "session_persistence_failed")

    assert result["final_response"].startswith("Not saved: disk.\n\n")
    assert result["final_response"].count("/tmp/notes.md") == 1 and "locked" not in result["final_response"]
    assert messages[-1]["content"] == result["final_response"] and messages[-1]["api_content"] == "Not saved: disk."


def test_flushed_verification_answer_replays_without_warning(db_agent):
    """A stop gate already saved the answer, so the footer reaches it through a row rewrite, which must also store
    the model's text and the footer mark without dropping metadata another writer put on the row."""
    agent, db = db_agent
    messages = [*_failed_edit_rows(), {"role": "assistant", "content": "Done."}]
    agent._persist_user_message_idx = 0
    agent._flush_messages_to_session_db(messages, [])
    assert messages[-1]["_db_persisted"]
    db.messages.set_reaction("sess-44239", messages[-1]["_row_id"], "👍", author="user")

    result = _finalize(agent, messages, "Done.", "max_iterations_reached(3/3)")

    stored = conversation(db, "sess-44239", ConversationRequest())
    assert [m["content"] for m in stored if (m.get("content") or "").startswith("Done.")] == [result["final_response"]]
    assert result["final_response"].count("/tmp/notes.md") == 1
    assert "👍" in json.dumps(stored[-1]["display_metadata"], ensure_ascii=False)
    reopened, requests = _agent(db), []
    reopened.client.chat.completions.create = _fake_completion("ok", requests=requests)
    reopened.run_conversation("next", conversation_history=stored)
    assert [m for m in requests[-1] if m["role"] == "assistant"][-1]["content"] == "Done."
    assert agent._convert_to_trajectory_format(stored, "do a thing", True)[-1]["value"] == "<think>\n</think>\nDone."

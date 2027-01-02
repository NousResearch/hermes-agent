"""Repeat-read dedup across transcript rewrites that are not a compaction boundary.

skill_view and read_file answer a repeat of unchanged content with an "unchanged" stub that points at the
earlier result. A native Responses compaction checkpoint takes every earlier item off the wire. After it,
the result a stub would point at may be gone, so the next repeat must serve content again, as after compaction (#32106).
"""

from __future__ import annotations

import copy
import json
import os
import sqlite3
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.tool_guardrails import ToolCallGuardrailController
from agent.transports.codex_app_server_session import TurnResult
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle
from tools.builtin.files.tracking import _read_tracker, _read_tracker_lock, _task_data
from tools.skills_tool import _skill_view_with_bump
from tools.skills_tool_dedup import _skill_view_tracker, reset_skill_view_dedup

TASK = "rewrite-boundary-task"
FILE_KEY = ("/x/big.txt", 1, 2000)


@pytest.fixture
def served(tmp_path, monkeypatch):
    """One real skill served to TASK, and one file read already served in the current generation."""
    home = tmp_path / ".hermes"
    skill_dir = home / "skills" / "demo-skill"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: demo-skill\ndescription: Demo.\n---\n# demo-skill\n\nDo the demo steps.\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    reset_skill_view_dedup()
    call = {"id": "call_skill", "type": "function",
            "function": {"name": "skill_view", "arguments": json.dumps({"name": "demo-skill"})}}
    body = _skill_view_with_bump({"name": "demo-skill"}, task_id=TASK)
    with _read_tracker_lock:
        _read_tracker.pop(TASK, None)
        td = _task_data(TASK)
        td["dedup"][FILE_KEY] = 1.0
        td["dedup_generation_reads"].add(FILE_KEY)
    assert _dedup_state() == (True, True)
    yield [{"role": "user", "content": "load the skill"},
           {"role": "assistant", "content": "", "tool_calls": [call]},
           {"role": "tool", "tool_call_id": "call_skill", "content": body},
           {"role": "assistant", "content": "loaded"}]
    reset_skill_view_dedup()
    with _read_tracker_lock:
        _read_tracker.pop(TASK, None)


def _dedup_state():
    """(a skill_view repeat would get the stub, a read_file repeat would get the stub)."""
    with _read_tracker_lock:
        file_stubbed = FILE_KEY in _read_tracker.get(TASK, {}).get("dedup_generation_reads", ())
    return ("demo-skill", "") in _skill_view_tracker.get(TASK, {}), file_stubbed


def _run(agent, history, monkeypatch):
    tool_defs = [{"type": "function", "function": {"name": "skill_view", "description": "skill_view",
                                                   "parameters": {"type": "object", "properties": {}}}}]
    monkeypatch.setattr("tools.schemas.get_tool_definitions", lambda *a, **kw: tool_defs)
    monkeypatch.setattr("tools.schemas.check_toolset_requirements", lambda *a, **kw: {})
    agent.tool_delay = 0
    agent.save_trajectories = False
    with (
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
        # Repeated views earn a skill review: its thread outlives the test, waiting hours for a network it never gets.
        patch.object(agent, "_spawn_background_review"),
        patch("tools.calls.handle_function_call",
              lambda name, args, task_id=None, **_kw: _skill_view_with_bump(args, task_id=task_id)),
    ):
        result = agent.run_conversation("go on", conversation_history=history, task_id=TASK)
    assert result["completed"] is True
    return result


@pytest.mark.parametrize("repeats", [0, 6])
def test_native_checkpoint_rearms_read_dedup(served, monkeypatch, repeats):
    """The response carrying a server checkpoint re-views the skill: the next request starts at the
    checkpoint, so that re-view must deliver the body, not a stub for a result the wire dropped."""
    from run_agent import AIAgent
    monkeypatch.setattr("agent.model_metadata._fetch_codex_oauth_context_lengths_with_source", lambda _t, **_kw: ({}, False))
    agent = AIAgent(model="gpt-5.6", base_url="https://chatgpt.com/backend-api/codex", api_key="codex-token",
                    quiet_mode=True, skip_context_files=True, skip_memory=True, max_iterations=10)
    agent.codex_responses_native_compaction = True
    agent.runtime_capabilities = {"native_compaction": True}
    usage = SimpleNamespace(input_tokens=9, output_tokens=1, total_tokens=10)
    # Before the checkpoint the skill is still on the wire, so enough repeats of it are refused.
    responses = [SimpleNamespace(output=[
        SimpleNamespace(type="function_call", id=f"fc_{i}", call_id=f"call_{i}", name="skill_view",
                        arguments=json.dumps({"name": "demo-skill"}))],
        usage=usage, status="completed", model="gpt-5.6") for i in range(repeats)]
    responses += [
        SimpleNamespace(output=[
            SimpleNamespace(type="compaction", encrypted_content="opaque-checkpoint"),
            SimpleNamespace(type="function_call", id="fc_view", call_id="call_view", name="skill_view",
                            arguments=json.dumps({"name": "demo-skill"}))],
            usage=usage, status="completed", model="gpt-5.6"),
        SimpleNamespace(output=[SimpleNamespace(type="message", content=[SimpleNamespace(type="output_text", text="done")])],
                        usage=usage, status="completed", model="gpt-5.6"),
    ]
    monkeypatch.setattr(agent, "_interruptible_api_call", lambda api_kwargs: responses.pop(0))

    released = []  # the identical-result guard is told too, with no history to look in
    release = ToolCallGuardrailController.release_dropped_result
    monkeypatch.setattr(ToolCallGuardrailController, "release_dropped_result",
                        lambda self, messages=None: (released.append(messages), release(self, messages)))

    result = _run(agent, served, monkeypatch)

    assert released == [None]
    if repeats:
        refused = next(m for m in result["messages"] if m.get("tool_call_id") == "call_5")
        assert "idempotent_no_progress_steer" in refused["content"]
    re_view = [m for m in result["messages"] if m.get("role") == "tool" and m.get("tool_call_id") == "call_view"]
    assert re_view and "Do the demo steps." in re_view[-1]["content"]
    assert _dedup_state()[1] is False  # the file read served before the checkpoint is off the wire too


_READ = ("read_file", {"path": "notes/status.json"})
_SUMMARY = [{"role": "user", "content": "[CONTEXT COMPACTION] summary"}]


def _compress(agent, messages, rewrite=lambda current, **_kw: list(_SUMMARY)):
    agent.context_compressor.compress = rewrite
    return agent._compress_context(messages, "sys", approx_tokens=10_000, force=True, task_id=TASK)[0]


def _failed_commit(agent, messages, monkeypatch):
    def compact(*_a, **_kw):
        raise sqlite3.OperationalError("injected")

    monkeypatch.setattr(agent.persistence.messages, "compact", compact)
    before = copy.deepcopy(messages)
    assert _compress(agent, messages) is messages and messages == before


def _codex(agent, messages, result):
    agent.api_mode = "codex_app_server"
    agent._codex_session = SimpleNamespace(compact_thread=lambda: result, close=lambda: None)
    assert _compress(agent, messages) is messages


def _adopt_child(agent, messages):
    store = agent.persistence
    store.sessions.end(agent.session_id, "compression")
    seed_session(store, "child", "cli", parent_session_id=agent.session_id)
    seed_messages(store, "child", *_SUMMARY)
    assert _compress(agent, messages)[0]["content"] == _SUMMARY[0]["content"] and agent.session_id == "child"


def _prune(agent, messages, count):
    from agent.compaction.turn.preflight_flow import _proactive_tool_result_prune

    engine = SimpleNamespace(prune_tool_results_only=lambda rows, *, current_tokens: (rows[:-count or None], count))
    _proactive_tool_result_prune(agent, engine, messages, 100, effective_task_id=TASK)


@pytest.mark.parametrize("boundary, served_again", [
    pytest.param(lambda *_a: None, False, id="none"),
    pytest.param(lambda agent, msgs, _mp: _compress(agent, msgs), True, id="compaction"),
    pytest.param(lambda agent, msgs, _mp: _compress(agent, msgs, lambda current, **_kw: current), False, id="no_op_compaction"),
    pytest.param(_failed_commit, False, id="rolled_back_compaction"),
    pytest.param(lambda agent, msgs, _mp: _adopt_child(agent, msgs), True, id="adopted_child"),
    pytest.param(lambda agent, msgs, _mp: _codex(agent, msgs, TurnResult(thread_id="t", turn_id="c")), True, id="codex"),
    pytest.param(lambda agent, msgs, _mp: _codex(agent, msgs, TurnResult(error="failed")), False, id="failed_codex"),
    pytest.param(lambda agent, msgs, _mp: _prune(agent, msgs, 1), True, id="prune"),
    pytest.param(lambda agent, msgs, _mp: _prune(agent, msgs, 0), False, id="no_op_prune"),
])
def test_a_refused_read_runs_again_only_once_its_result_left_the_context(tmp_path, monkeypatch, boundary, served_again):
    """The refusal says the result is "already above", so the repeat count ends with the text it counted (#146217)
    and stands while that text is still there. Failure counts and per-turn caps are about calls: always kept."""
    from run_agent import AIAgent

    db = storage_handle(tmp_path)
    messages = [{"role": role, "content": f"{role} {i} " + "x" * 400} for i in range(4) for role in ("user", "assistant")]
    seed_session(db, "guard", "cli")
    seed_messages(db, "guard", *messages)
    for message in messages:
        message["_db_persisted"] = True
    agent = AIAgent(api_key="k", base_url="https://openrouter.ai/api/v1", quiet_mode=True, persistence=db,
                    session_id="guard", skip_context_files=True, skip_memory=True)
    guard = agent._tool_guardrails
    for _ in range(guard.config.no_progress_block_after):
        assert guard.before_call(*_READ).allows_execution
        guard.after_call(*_READ, '{"content": "1|ok"}', failed=False)
    assert guard.before_call(*_READ).code == "idempotent_no_progress_steer"
    failing = ("terminal", {"command": "false"})
    for _ in range(guard.config.exact_failure_block_after):
        guard.after_call(*failing, '{"exit_code": 1}', failed=True)
    guard._turn_web_search_count = guard._turn_subagent_count = 3

    boundary(agent, messages, monkeypatch)

    assert guard.before_call(*_READ).allows_execution is served_again
    assert guard.before_call(*failing).code == "repeated_exact_failure_steer"
    assert (guard._turn_web_search_count, guard._turn_subagent_count) == (3, 3)

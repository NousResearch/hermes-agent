"""Timestamp rendering must not discard the exact sent user-message prefix."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock
from datetime import datetime
from zoneinfo import ZoneInfo
import json

import pytest

from agent.message_timestamps import render_user_content_with_timestamp
from gateway.run import _build_gateway_agent_history, _select_cached_agent_history
from tests.fixtures.storage_read import conversation


STAMP = datetime(2026, 8, 20, 12, 0, tzinfo=ZoneInfo("UTC")).timestamp()
POLICY = "## Recall policy\nUse the retrieval tool when earlier details are needed."
NOTE = "[System note: Your previous turn was interrupted. Continue the old task.]"


def _render(text, timestamp=STAMP):
    from hermes_time import get_timezone

    return render_user_content_with_timestamp(text, timestamp, tz=get_timezone())



@pytest.mark.parametrize("timestamps", [False, True])
@pytest.mark.parametrize("embedded", [False, True])
@pytest.mark.parametrize("real_text", ["", "please check the result"])
def test_recovery_cleanup_never_restores_a_sidecar(timestamps, embedded, real_text):
    original = NOTE + (" " + real_text if real_text else "")
    if embedded:
        original = "[2026-08-20T12:00:00+00:00] " + original
    replay, _ = _build_gateway_agent_history(
        [{"role": "user", "content": original, "api_content": original + "\n\n" + POLICY, "timestamp": STAMP + 100}],
        inject_timestamps=timestamps,
    )
    if not real_text:
        assert replay == []
    else:
        assert "api_content" not in replay[0]
        assert "System note:" not in replay[0]["content"]
        expected_timestamp = STAMP if embedded else STAMP + 100
        assert replay[0]["content"] == real_text
        assert replay[0]["timestamp"] == expected_timestamp


@pytest.fixture
def responses_agent(tmp_path, monkeypatch):
    """Use the real agent/Responses converter; replace only the network call."""
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent

    captured = []
    responses = []
    sid = "sanitized-timestamp-replay"
    db = open_persistence(profile_scope(home=tmp_path))
    monkeypatch.setattr(
        "hermes_cli.plugins.invoke_hook",
        lambda hook, **kw: [{"context": POLICY}] if hook == "pre_llm_call" else [],
    )
    # Titling is not under test; its daemon thread would outlive the turn holding ``db`` and race
    # the close below (a cross-thread sqlite reopen at interpreter shutdown crashed CI: #113186).
    monkeypatch.setattr("agent.title_generator.maybe_auto_title", lambda *args, **kwargs: None)

    def respond(kwargs, **unused):
        captured.append(deepcopy(kwargs))
        output = responses.pop(0) if responses else [
            {"type": "message", "id": "msg_done", "role": "assistant", "status": "completed", "phase": "final_answer", "content": [{"type": "output_text", "text": "done", "annotations": []}]}
        ]
        from openai.types.responses import Response

        return Response.model_validate({
            "id": "resp_test", "object": "response", "created_at": STAMP,
            "model": "test-model", "status": "completed", "output": output,
            "usage": None, "error": None, "incomplete_details": None,
            "instructions": None, "metadata": {}, "parallel_tool_calls": True,
            "temperature": None, "tool_choice": "auto", "tools": [], "top_p": None,
        })

    def make_agent():
        agent = AIAgent(
            api_key="test-key", base_url="http://127.0.0.1:1/v1", provider="openai-compat",
            model="test-model", api_mode="codex_responses", max_iterations=4,
            enabled_toolsets=[], quiet_mode=True, skip_context_files=True,
            skip_memory=True, save_trajectories=False, session_db=db, persistence=db, session_id=sid,
        )
        agent._cached_system_prompt = "Stable synthetic system prompt."
        agent.valid_tool_names = {"read_file"}
        monkeypatch.setattr(agent, "_interruptible_streaming_api_call", respond)
        monkeypatch.setattr(agent, "_interruptible_api_call", respond)
        return agent

    yield make_agent, captured, responses, db, sid
    db.close()


@pytest.mark.parametrize("timestamps", [False, True])
@pytest.mark.parametrize("resume", ["cached", "db"])
def test_full_builder_to_responses_keeps_cross_turn_prefix(responses_agent, tmp_path, timestamps, resume, monkeypatch):
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: {"message_timestamps": timestamps})
    make_agent, captured, responses, db, sid = responses_agent
    agent = make_agent()
    tool_file = tmp_path / "sanitized-tool.txt"
    tool_file.write_text("fixture result", encoding="utf-8")
    responses.extend([
        [
            {"type": "reasoning", "id": "rs_test", "summary": [], "encrypted_content": "synthetic-reasoning"},
            {"type": "function_call", "id": "fc_test", "call_id": "call_test", "name": "read_file", "arguments": json.dumps({"path": str(tool_file)})},
        ],
        [{"type": "message", "id": "msg_done", "role": "assistant", "status": "completed", "phase": "final_answer", "content": [{"type": "output_text", "text": "done", "annotations": []}]}],
    ])
    current = "first question"
    result = agent.run_conversation(current, conversation_history=[], task_id="first", persist_user_message="first question", persist_user_timestamp=STAMP)
    assert result["completed"]
    assert len(captured) == 2
    first_input = captured[0]["input"]
    continuation = captured[1]["input"]
    assert continuation[:len(first_input)] == first_input
    assert any(item.get("call_id") == "call_test" and item.get("type") == "function_call_output" for item in continuation)

    history = conversation(db, sid)
    if resume == "db":
        from persistence_assembly import open_persistence, profile_scope

        with open_persistence(profile_scope(home=tmp_path)) as reopened:
            history = conversation(reopened, sid)
    replay, observed = _build_gateway_agent_history(history, inject_timestamps=timestamps)
    assert observed is None
    if resume == "cached":
        replay = _select_cached_agent_history(replay, agent._session_messages)
    else:
        agent = make_agent()
    next_user = "second question"
    result = agent.run_conversation(next_user, conversation_history=replay, task_id="second", persist_user_message="second question", persist_user_timestamp=STAMP + 30)
    assert result["completed"]
    assert len(captured) == 3
    next_input = captured[2]["input"]
    assert next_input[:len(continuation)] == continuation
    assert not any("api_content" in item or "timestamp" in item for item in next_input)
    assert any(item.get("encrypted_content") == "synthetic-reasoning" for item in next_input)
    assert any(item.get("phase") == "final_answer" for item in next_input)


@pytest.mark.parametrize("entry", ["core", "gateway_prepare", "gateway_replay"])
def test_global_timestamps_stay_on_wire_and_replay_from_clean_storage(responses_agent, monkeypatch, entry):
    make_agent, captured, _, db, sid = responses_agent
    config = ({"gateway": {"message_timestamps": {"enabled": True}}} if entry == "gateway_prepare" else
              {"message_timestamps": {"enabled": True}, "gateway": {"message_timestamps": {"enabled": False}}})
    monkeypatch.setattr(
        "hermes_cli.config.load_config_readonly",
        lambda: config,
    )
    monkeypatch.setattr("gateway.run._load_gateway_config", lambda: config)
    hooks = []

    def hook(name, **kwargs):
        if name == "pre_llm_call":
            hooks.append(deepcopy(kwargs))
            return [{"context": POLICY}]
        return []

    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", hook)
    agent = make_agent()
    memory = Mock()
    memory.prefetch_all.return_value = ""
    agent._memory_manager = memory
    message, clean, stamp = "first question", "first question", STAMP
    if entry == "gateway_prepare":
        from gateway.run_turn_prepare import GatewayTurnPrepareMixin

        message, clean, stamp = GatewayTurnPrepareMixin._hmwa_apply_message_timestamp(
            GatewayTurnPrepareMixin(), SimpleNamespace(timestamp=STAMP), message,
        )
    result = agent.run_conversation(message, persist_user_message=clean, persist_user_timestamp=stamp)
    assert result["completed"]
    rows = conversation(db, sid)
    user = next(row for row in rows if row["role"] == "user")
    assert user["content"] == "first question"
    assert user["timestamp"] == STAMP
    assert user["api_content"] == "first question\n\n" + POLICY
    assert result["messages"][0]["content"] == "first question"
    assert result["messages"][0]["api_content"] == user["api_content"]
    assert agent._session_messages[0]["api_content"] == user["api_content"]
    assert memory.on_turn_start.call_args.args[1] == "first question"
    assert memory.prefetch_all.call_args.args[0] == "first question"
    first_input = deepcopy(captured[0]["input"])
    assert any(_render("first question") in str(item) for item in first_input)
    if entry == "gateway_replay":
        rows, observed = _build_gateway_agent_history(rows, inject_timestamps=True)
        assert observed is None
    result = make_agent().run_conversation(
        "second question", conversation_history=rows, persist_user_timestamp=STAMP + 30,
    )
    assert result["completed"]
    assert captured[1]["input"][:len(first_input)] == first_input
    assert _render("second question", STAMP + 30) in str(captured[1]["input"])
    for kwargs in hooks:
        assert not kwargs["user_message"].startswith("[")
        for row in kwargs["conversation_history"]:
            if row["role"] == "user":
                assert not row["content"].startswith("[")
                assert not row.get("api_content", "").startswith("[")


def test_structured_event_uses_original_time_only_on_request(responses_agent, monkeypatch):
    from agent.turn_context import build_api_messages
    from gateway.run_turn_prepare import GatewayTurnPrepareMixin

    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: {"message_timestamps": True})
    parts = [{"type": "image_url", "image_url": {"url": "https://fixture.invalid/pic"}},
             {"type": "text", "text": "describe"}]
    original = deepcopy(parts)
    message, _, timestamp = GatewayTurnPrepareMixin()._hmwa_apply_message_timestamp(SimpleNamespace(timestamp=STAMP), parts)
    assert timestamp == STAMP
    row = {"role": "user", "content": message, "timestamp": timestamp}
    agent = responses_agent[0]()
    agent._current_turn_timestamp = STAMP + 90
    for _ in range(2):
        wire, _ = build_api_messages(agent, [row], current_turn_user_idx=0, ext_prefetch_cache=None,
                                     plugin_user_context=None, moa_config=None, active_system_prompt=None)
        assert wire[-1]["content"] == [original[0], {"type": "text", "text": _render("describe")}]
    assert row["content"] == original

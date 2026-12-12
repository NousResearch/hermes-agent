"""``prepare_iteration`` runs the alternation repair, which merges adjacent user rows in place
(after a compaction the role=user summary sits next to the protected first user message). The
index recorded at turn start then points past this turn's user row; hosts that settle the
transcript by that index (WebUI) write the current turn to the FRONT of the context. The
iteration prep must hand back a re-anchored index and mirror it into the persist override."""


def _agent(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from run_agent import AIAgent
    from persistence_assembly import open_persistence, profile_scope

    return AIAgent(persistence=open_persistence(profile_scope(home=tmp_path)),
                   model="test-model", provider="openai-compat", api_key="test",
                   base_url="http://127.0.0.1:1/v1", max_iterations=4,
                   quiet_mode=True, skip_context_files=True, skip_memory=True)


def test_prepare_iteration_reanchors_after_the_repair_merges_rows(tmp_path, monkeypatch):
    from agent.turn_context import _reset_per_turn_agent_state
    from agent.turn_iteration_prep import prepare_iteration

    agent = _agent(tmp_path, monkeypatch)
    try:
        _reset_per_turn_agent_state(agent)
        messages = [
            {"role": "assistant", "content": "**Context snapshot**"},
            {"role": "user", "content": "compaction summary written as a user row"},
            {"role": "user", "content": "first protected user message"},
            {"role": "assistant", "content": "ok",
             "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "t", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "out"},
            {"role": "user", "content": "NEW question"},
        ]
        recorded_idx = len(messages) - 1  # what run_conversation records at turn start
        prep = prepare_iteration(
            agent, messages=messages, api_call_count=1,
            user_message="NEW question", current_turn_user_idx=recorded_idx,
        )
        assert prep.action == "fallthrough"
        assert len(prep.messages) < len(messages) + 1 and recorded_idx >= len(prep.messages)
        assert prep.messages[prep.current_turn_user_idx]["content"] == "NEW question"
        assert agent._persist_user_message_idx == prep.current_turn_user_idx
    finally:
        agent._session_db.close()


def test_prepare_iteration_anchors_merged_synthetic_and_user_tail_not_older_human_row(tmp_path, monkeypatch):
    """When alternation repair merges this turn into a dangling synthetic user row
    (e.g. a background-process completion notice), re-anchoring must land on that merged
    tail row — never drift backward onto an earlier historical human message, which would
    let _apply_persist_user_message_override corrupt the pre-turn history prefix."""
    from agent.turn_context import _reset_per_turn_agent_state, export_current_turn_boundary
    from agent.turn_iteration_prep import prepare_iteration
    from session_rules.results import compact_result

    agent = _agent(tmp_path, monkeypatch)
    try:
        _reset_per_turn_agent_state(agent)
        agent._persist_user_message_override = "how do I connect?"
        agent._current_turn_id = "s:t:merged-tail"
        wrapped_user_message = "[Workspace::v1: /tmp] how do I connect?"
        bg_notice = "[IMPORTANT: Background process proc_abc completed (exit_code=0).\nCommand: echo ok]"
        messages = [
            {"role": "user", "content": "earlier task"},
            {"role": "assistant", "content": "earlier reply"},
            {"role": "user", "content": bg_notice},
            {"role": "user", "content": wrapped_user_message},
        ]
        recorded_idx = len(messages) - 1
        prep = prepare_iteration(
            agent,
            messages=messages,
            api_call_count=1,
            user_message=wrapped_user_message,
            current_turn_user_idx=recorded_idx,
        )
        assert prep.action == "fallthrough"
        assert prep.current_turn_user_idx == 2
        assert agent._persist_user_message_idx == 2

        # A subsequent iteration in the same turn must keep the anchor without drifting back.
        prep.messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": "c2", "type": "function", "function": {"name": "t", "arguments": "{}"}}
        ]})
        prep.messages.append({"role": "tool", "tool_call_id": "c2", "content": "ok"})
        prep2 = prepare_iteration(
            agent,
            messages=prep.messages,
            api_call_count=2,
            user_message=wrapped_user_message,
            current_turn_user_idx=prep.current_turn_user_idx,
        )
        assert prep2.current_turn_user_idx == 2
        assert agent._persist_user_message_idx == 2

        # compact_result falls back to session_rules.results.reanchor_current_turn_user_idx:
        # it must slice after index 2 (not index 0).
        prep2.messages.append({"role": "assistant", "content": "use ssh"})
        compacted = compact_result(
            {"result": {"messages": [dict(m) for m in prep2.messages]}},
            user_message=wrapped_user_message,
        )
        assert compacted["result"]["messages"][0]["role"] == "assistant"
        assert len(compacted["result"]["messages"]) == 3

        # export_current_turn_boundary keeps its verbatim-only contract (does not falsely
        # export index 0 even if index 0 had identical text).
        exported = export_current_turn_boundary(agent, {"messages": prep2.messages}, wrapped_user_message)
        assert "current_turn_user_idx" not in exported

        # Persist override rewrites ONLY the absorbed tail on row 2; historical row 0 is untouched.
        agent._apply_persist_user_message_override(prep2.messages)
        assert prep2.messages[0]["content"] == "earlier task"
        assert prep2.messages[2]["content"] == f"{bg_notice}\n\nhow do I connect?"
    finally:
        agent._session_db.close()

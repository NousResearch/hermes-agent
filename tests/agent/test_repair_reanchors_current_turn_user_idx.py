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


def _corpus_turn(rng, agent):
    """One generated turn: history, an unanswered tail, this turn's (wire, clean, kind) and what happens after."""
    from datetime import datetime

    from agent.completion_notices.rendering import format_process_notification
    from agent.conversation_compression_scaffolding import close_todo_snapshot
    from agent.prompt_builder import steer_user_row
    from gateway.run_inbound import GatewayInboundMixin, MessageEvent, Platform, SessionSource
    from gateway.run_turn_prepare import GatewayTurnPrepareMixin
    from tools.todo_tool import TODO_INJECTION_FOOTER, TODO_INJECTION_HEADER, TodoStore

    human = "please continue the deploy"
    notice = format_process_notification(dict(type="completion", session_id="proc_a", command="echo done",
                                              exit_code=0, output="done"))
    events = [notice, format_process_notification(dict(type="completion", session_id="proc_b", command="make",
                                                       exit_code=1, output="boom")),
              "[ASYNC DELEGATION COMPLETE — deleg_1]\nResult: background task finished.",
              "[Background process proc_1 heartbeat #2 — still running after 10m]",
              "[IMPORTANT: 2 background processes completed for this session.\n- proc_a: exit_code=0]"]
    pending = TodoStore()
    pending.write([{"id": "0", "content": "earlier step", "status": "pending"}])
    snapshot = close_todo_snapshot(pending.format_for_injection())
    lsp = ("[System note: the language server reported problems in files you edited this turn, after those tool "
           "results had returned. Fix them if they are real, then give your final answer.]\n\napp.py:1: error")
    user = lambda text, **kw: {"role": "user", "content": text, **kw}
    tails = [lambda: user(rng.choice(events), display_kind="internal_notification"),
             lambda: user("[System: The active model for this chat has changed to another model.]",
                          display_kind="model_switch"),
             lambda: user(snapshot, _todo_snapshot_synthetic=True), lambda: user(lsp),
             lambda: steer_user_row("use the staging cluster")]
    asks = [human, notice, f"{human}\n\n{TODO_INJECTION_HEADER}\nquoted old list\n{TODO_INJECTION_FOOTER}", "earlier ask"]
    history = []
    for n in range(rng.randrange(3)):
        history += [user(rng.choice(asks), platform_message_id=f"pid-{n}"), {"role": "assistant", "content": f"old {n}"}]
    tail = [rng.choice(tails)() for _ in range(rng.randrange(4))]
    kind = None
    if rng.random() < 0.4:
        wire = clean = rng.choice(events)
        kind = "internal_notification"
    else:
        source = SessionSource(platform=Platform.TELEGRAM, chat_id="42", user_id="11", chat_type="dm")
        event = MessageEvent(text=human, source=source, message_id="10", timestamp=datetime.now(),
                             **({"reply_to_message_id": "9", "reply_to_text": "make the change"} if rng.random() < 0.5 else {}))
        wire = GatewayInboundMixin._prepend_inbound_reply_context(event, source, event.text)
        wire, clean, _ = GatewayTurnPrepareMixin._hmwa_apply_message_timestamp(None, event, wire)
    return history, tail, wire, clean, kind, rng.random() < 0.5, rng.random() < 0.5, (rng.random() < 0.3 and lsp)


def test_generated_turns_select_the_current_row_by_identity_only(tmp_path, monkeypatch):
    """#140650 property: over generated turns (human or notice-opened, behind any unanswered notice / model-switch
    marker / todo snapshot / steer / LSP row, with identical or quoted historical text, a folded todo snapshot,
    in-turn notes), the anchor is the row holding this turn's uid (or -1), no historical row's text or platform id
    is rewritten, the turn's text is stored once, and the stored result is exactly the rows after the anchor."""
    import copy
    import random

    from agent.conversation_compression import _fold_todo_snapshot
    from agent.turn_context import (
        _bind_turn_identity, _reset_per_turn_agent_state, _stage_turn_user_message, export_current_turn_boundary,
    )
    from agent.turn_context_compaction import _reanchor
    from agent.turn_finalizer import _close_transcript_tail
    from agent.turn_iteration_prep import prepare_iteration
    from session_rules.results import compact_result
    from tools.todo_tool import TodoStore

    agent = _agent(tmp_path, monkeypatch)
    rng = random.Random(140650)
    try:
        for case in range(400):
            agent._todo_store = TodoStore()
            if rng.random() < 0.6:
                agent._todo_store.write([{"id": "1", "content": "step", "status": "pending"}])
            history, tail, wire, clean, kind, fold, gate, note = _corpus_turn(rng, agent)
            _reset_per_turn_agent_state(agent)
            agent._current_turn_id = f"turn-{case}"
            _bind_turn_identity(agent, None, None, clean, None, "pid-current")
            row, _ = _stage_turn_user_message(agent, wire, clean, None, "pid-current", kind, None)
            uid = row["message_uid"]
            messages = copy.deepcopy(history) + copy.deepcopy(tail) + [row]
            before = sum(str(m["content"]).count(clean) for m in messages[:-1])
            if fold:  # compaction's own todo refresh (it may strip a stale folded block): the baseline
                _fold_todo_snapshot(agent, messages)
            stripped = sum(str(m["content"]).count(clean) for m in history) - sum(
                str(m["content"]).count(clean) for m in messages[:len(history)])
            history = copy.deepcopy(messages[:len(history)])
            idx = _reanchor(agent, messages, wire)
            prep = prepare_iteration(agent, messages=messages, api_call_count=1, user_message=wire, current_turn_user_idx=idx)
            messages = prep.messages
            if gate:
                messages += [{"role": "assistant", "content": "draft"}, {"role": "user", "content": note or "nudge"}]
            prep = prepare_iteration(agent, messages=messages, api_call_count=2, user_message=wire,
                                     current_turn_user_idx=prep.current_turn_user_idx)
            messages = prep.messages
            _close_transcript_tail(agent, messages, "new reply", False, False)
            exported = export_current_turn_boundary(agent, {"messages": copy.deepcopy(messages)}, wire)
            stored = compact_result({"result": exported}, user_message=wire)["result"]["messages"]

            anchor = max(i for i, m in enumerate(messages)  # the row the repair kept this turn's uid on
                         if uid in (m.get("message_uid"), *(m.get("_absorbed_message_uids") or ())))
            label = f"case {case}: {[m.get('content', '')[:20] for m in messages]}"
            assert anchor >= 0 and prep.current_turn_user_idx == agent._persist_user_message_idx == anchor, label
            assert messages[:len(history)] == history, label  # history rows: text and platform ids untouched
            assert [i for i, m in enumerate(messages) if m.get("platform_message_id") == "pid-current"] == [anchor], label
            text = "\n".join(str(m["content"]) for m in messages)
            assert text.count(clean) == before - stripped + 1, label  # the event/ask is stored once, not twice
            assert stored == messages[anchor + 1:], label
            if gate and note:
                assert messages[-2]["content"] == note, label  # an in-turn note is never overwritten
    finally:
        agent._session_db.close()


def test_run_conversation_keeps_history_when_the_turn_merges_after_a_notice(tmp_path, monkeypatch):
    """Production entry: a turn admitted after an unanswered completion notice and a model-switch marker, with the
    same text asked earlier. The real loop merges the rows; the earlier ask and its platform id stay put, the
    turn's clean text is written once onto the merged row, and the stored result holds only this turn's reply."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch

    from session_rules.results import compact_result
    from tests.agent.test_run_agent import _mock_assistant_msg

    agent = _agent(tmp_path, monkeypatch)
    agent.client = MagicMock()
    agent.client.chat.completions.create.side_effect = [SimpleNamespace(
        id="c", model="m", usage=None,
        choices=[SimpleNamespace(index=0, message=_mock_assistant_msg(content="new answer"), finish_reason="stop")])]
    agent.compression_enabled = False
    ask, wire = "please continue the deploy", '[Replying to: "make the change"]\n\nplease continue the deploy'
    notice = "[IMPORTANT: Background process proc_a completed normally (exit code 0).]"
    history = [{"role": "user", "content": ask, "platform_message_id": "pid-old"},
               {"role": "assistant", "content": "old answer"},
               {"role": "user", "content": notice, "display_kind": "internal_notification"},
               {"role": "user", "content": "[System: The active model for this chat has changed.]",
                "display_kind": "model_switch"}]
    try:
        with patch.object(agent, "_save_trajectory"), patch.object(agent, "_cleanup_task_resources"):
            result = agent.run_conversation(wire, conversation_history=[dict(m) for m in history],
                                            persist_user_message=ask, persist_user_platform_id="pid-new")
        messages = result["messages"]
        assert (messages[0]["content"], messages[0]["platform_message_id"]) == (ask, "pid-old")
        idx = result["current_turn_user_idx"]
        assert messages[idx]["content"].startswith(notice) and messages[idx]["content"].endswith(ask)
        assert [m.get("platform_message_id") for m in messages] == ["pid-old", None, "pid-new", None]
        assert sum(str(m["content"]).count(ask) for m in messages) == 2  # the earlier ask + this turn, once
        rows = [row.as_wire_row() for row in agent._session_db.messages.read_transcript(agent.session_id)]
        assert [(r["content"], r.get("platform_message_id")) for r in rows if r["role"] == "user"] == [
            (ask, "pid-new")]  # state.db: this turn's clean text once, on its own id; history never re-written
        assert [m["content"] for m in compact_result({"result": result}, user_message=wire)["result"]["messages"]] == [
            "new answer"]
    finally:
        agent._session_db.close()

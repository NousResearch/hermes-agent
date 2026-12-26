"""``prepare_iteration`` runs the alternation repair, which merges adjacent user rows in place
(after a compaction the role=user summary sits next to the protected first user message). The
index recorded at turn start then points past this turn's user row; hosts that settle the
transcript by that index (WebUI) write the current turn to the FRONT of the context. The
iteration prep must hand back a re-anchored index and mirror it into the persist override."""


from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import given, settings, strategies as st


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


def test_refusal_after_merge_preserves_the_unanswered_user(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from agent.message_metadata import turn_token_scope
    from agent.turn_context import build_turn_context, history_before_current_turn
    from session_rules.turns import repair_message_sequence, turn_row_index

    agent = _agent(tmp_path, monkeypatch)
    try:
        history = [{"role": "user", "content": "unanswered", "message_uid": "prior"}]
        with turn_token_scope():
            ctx = build_turn_context(
                agent=agent, user_message="refused", system_message=None, conversation_history=history, task_id=None,
                stream_callback=None, persist_user_message=None, restore_or_build_system_prompt=lambda *a, **k: None,
                install_safe_stdio=lambda: None, sanitize_surrogates=lambda s: s,
                summarize_user_message_for_log=lambda _m: "ask", set_session_context=lambda _sid: None,
                set_current_write_origin=lambda _o: None, ra=lambda: SimpleNamespace(_set_interrupt=lambda *a, **k: None))
            repair_message_sequence(agent, ctx.messages)
            idx = turn_row_index(ctx.messages, agent._current_turn_message_uid)
            assert idx == 0 and "refused" in ctx.messages[idx]["content"]
            for rows, anchor in (([], -1), (ctx.messages, idx)):
                clean = history_before_current_turn(rows, anchor, agent=agent)
                assert [m["content"] for m in clean] == ["unanswered"]
    finally:
        agent._session_db.close()


def _corpus_turn(data: st.DataObject):
    """One generated turn: history, an unanswered tail, this turn's (wire, clean, kind) and what happens after."""
    from datetime import datetime

    from agent.completion_notices.rendering import format_process_notification
    from agent.compaction.conversation_compression_scaffolding import close_todo_snapshot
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
    def user(text, **kw):
        return {"role": "user", "content": text, **kw}

    tail_row = st.one_of(
        st.builds(user, st.sampled_from(events), display_kind=st.just("internal_notification")),
        st.builds(user, st.just("[System: The active model for this chat has changed to another model.]"),
                  display_kind=st.just("model_switch")),
        st.builds(user, st.just(snapshot), _todo_snapshot_synthetic=st.just(True)),
        st.builds(user, st.just(lsp)),
        st.builds(steer_user_row, st.just("use the staging cluster")),
    )
    asks = [human, notice, f"{human}\n\n{TODO_INJECTION_HEADER}\nquoted old list\n{TODO_INJECTION_FOOTER}", "earlier ask"]
    history = []
    for n, ask in enumerate(data.draw(st.lists(st.sampled_from(asks), max_size=2), label="history")):
        history += [user(ask, platform_message_id=f"pid-{n}"), {"role": "assistant", "content": f"old {n}"}]
    tail = data.draw(st.lists(tail_row, max_size=3), label="unanswered")
    kind = None
    opener = data.draw(st.sampled_from(["notice", "human", "steer text"]), label="opener")
    if opener == "steer text":  # the ask's text equals the /steer row a later step appends
        wire = clean = steer_user_row("use the staging cluster")["content"]
    elif opener == "notice":
        wire = clean = data.draw(st.sampled_from(events), label="notice")
        kind = "internal_notification"
    else:
        source = SessionSource(platform=Platform.TELEGRAM, chat_id="42", user_id="11", chat_type="dm")
        event = MessageEvent(text=human, source=source, message_id="10", timestamp=datetime(2026, 1, 1))
        if data.draw(st.booleans(), label="reply"):
            event.reply_to_message_id = "9"
            event.reply_to_text = "make the change"
        wire = GatewayInboundMixin._prepend_inbound_reply_context(event, source, event.text)
        wire, clean, _ = GatewayTurnPrepareMixin._hmwa_apply_message_timestamp(None, event, wire)
    note = data.draw(st.sampled_from([None, "nudge", lsp]), label="stop gate")
    return history, tail, wire, clean, kind, note


@settings(max_examples=30, derandomize=False)  # one real agent and store per example: bounded for the per-file budget
@given(data=st.data())
def test_generated_turns_select_the_current_row_by_identity_only(data: st.DataObject):
    """#140650: Only the current opening uid may receive the persist override. If compaction
    loses it, project this turn's surviving output without pulling in older messages."""
    import copy
    import json

    import hermes_logging
    from agent.conversation_compression import _fold_todo_snapshot
    from agent.message_metadata import append_message
    from agent.prompt_builder import steer_user_row
    from agent.session_persistence import _db_flush_row
    from agent.turn_context import (
        _bind_turn_identity, _reset_per_turn_agent_state, _stage_turn_user_message, export_current_turn_boundary,
    )
    from agent.compaction.turn_context_compaction import _reanchor
    from agent.turn_finalizer import _close_transcript_tail
    from agent.turn_identity_projection import compress_keeping_turn
    from agent.turn_iteration_prep import prepare_iteration
    from gateway.platforms.api_server_turn_boundary import response_turn_start_index
    from persistence_assembly import close_stores_under
    from session_rules.results import LIVE_TURN_KEYS, compact_result
    from session_rules.turns import mint_uid, repair_message_sequence
    from tools.todo_tool import TodoStore

    def holder(messages, uid):
        return max((i for i, m in enumerate(messages)
                    if uid in (m.get("message_uid"), *(m.get("_absorbed_message_uids") or ()))), default=-1)

    def plain(rows):
        return [{k: v for k, v in m.items() if k not in LIVE_TURN_KEYS} for m in rows]

    with TemporaryDirectory() as home, pytest.MonkeyPatch.context() as monkeypatch:
        agent = _agent(Path(home), monkeypatch)
        try:
            agent._todo_store = TodoStore()
            if data.draw(st.booleans(), label="pending todo"):
                agent._todo_store.write([{"id": "1", "content": "step", "status": "pending"}])
            history, tail, wire, clean, kind, note = _corpus_turn(data)
            fold = data.draw(st.booleans(), label="fold todo")
            mode = data.draw(st.sampled_from([None, "strip", "inplace", "samelist", "decline", "drop"]), label="compaction")
            steer = data.draw(st.booleans(), label="steer")
            compressed = data.draw(st.booleans(), label="compressed receipt")
            if tail and data.draw(st.booleans(), label="restored tail"):
                tail = [{**m, "message_uid": mint_uid()} for m in tail]
                repair_message_sequence(None, tail)
            _reset_per_turn_agent_state(agent)
            agent._current_turn_id = "turn-current"
            _bind_turn_identity(agent, None, None, clean, None, "pid-current")
            row, _ = _stage_turn_user_message(agent, wire, clean, None, "pid-current", kind, None)
            uid = row["message_uid"]
            messages = copy.deepcopy(history) + copy.deepcopy(tail) + [row]
            earlier = [m.get("content") for m in messages[:len(history)]]
            agent.session_id, agent._session_db_created = "corpus", False
            agent._persist_session(messages, messages[:-1])  # the turn-start flush: history stays as it was
            before = sum(str(m["content"]).count(clean) for m in messages[:-1])
            if fold:  # compaction's own todo refresh (it may strip a stale folded block): the baseline
                _fold_todo_snapshot(agent, messages)
            stripped = sum(str(m["content"]).count(clean) for m in history) - sum(
                str(m["content"]).count(clean) for m in messages[:len(history)])
            history = copy.deepcopy(messages[:len(history)])
            prep = prepare_iteration(agent, messages=messages, api_call_count=1, user_message=wire,
                                     current_turn_user_idx=_reanchor(agent, messages, wire))
            messages = prep.messages
            label = f"{mode}: {[m.get('content', '')[:20] for m in messages]}"
            anchor = holder(messages, uid)
            assert anchor >= 0 and prep.current_turn_user_idx == agent._persist_user_message_idx == anchor, label
            assert messages[:len(history)] == history, label  # history rows: text and platform ids untouched
            assert "\n".join(str(m["content"]) for m in messages).count(clean) == before - stripped + 1, label
            unsteered = "\n".join(str(m["content"]) for m in messages if m.get("display_kind") != "steer").count(clean)
            for produced in [{"role": "assistant", "content": "", "tool_calls": [  # rows the turn appends
                    {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
                    {"role": "tool", "tool_call_id": "c1", "content": "file body"},
                    *([steer_user_row("use the staging cluster")] if steer else [])]:
                append_message(messages, produced)
            agent._persist_session(messages, None)  # the incremental flush issues this turn's output uids
            def engine(rows, **_kw):
                if mode == "samelist":  # replaces the list it was handed with a summary pair and returns it
                    rows[:] = [{"role": "user", "content": "Summarize."}, {"role": "assistant", "content": "Recap."}]
                    return rows
                if mode == "inplace":  # strips uids by editing the rows it was handed
                    for m in rows:
                        m.pop("message_uid", None)
                    return rows
                if mode == "decline":  # a uid-less projection of the whole input, nothing for the history alone
                    return [{"role": m["role"], "content": m.get("content")} for m in rows] if rows[-1:] and rows[
                        -1].get("role") == "tool" else []
                if mode == "strip":  # a context engine rebuilding rows from role/content only
                    return [{k: m[k] for k in ("role", "content", "display_kind", "tool_calls", "tool_call_id") if k in m}
                            for m in rows]
                # the turn's row summarized away; protected head and the tool tail (their uids kept) survive
                head = rows[:2] if anchor >= 2 and rows[1]["role"] == "assistant" else []
                return head + [{"role": "user", "content": "[CONTEXT COMPACTION] summary"}] + rows[anchor + 1:]

            if mode:  # through the production wrapper: an engine that rebuilt every row is asked for the history alone
                pre_dispatch = copy.deepcopy(messages)
                candidate = compress_keeping_turn(agent, engine, messages, {}).candidate
                assert messages == pre_dispatch, label  # only the commit writes the caller's list
                # decline: an empty retry (or, with no history, the unchanged input) is a candidate compaction rejects
                assert mode != "decline" or not candidate or candidate == messages, label
                if mode == "decline":
                    mode = None  # compaction rejected it: the transcript stays as it was
                else:
                    messages = candidate
            for m in messages if mode else ():  # the compaction write: rows it inserts get uids the store mints
                m.setdefault("message_uid", mint_uid())
                m["_db_persisted"] = True
            idx = _reanchor(agent, messages, wire)
            anchor = holder(messages, uid)
            assert idx == anchor and (mode not in ("strip", "inplace", "samelist") or anchor >= 0), label
            for produced in [{"role": "assistant", "content": "checking after compaction", "tool_calls": [  # continues
                    {"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
                    {"role": "tool", "tool_call_id": "c2", "content": "filesize 243"}]:
                append_message(messages, produced)
            agent._persist_session(messages, None)
            pre = [m.get("content") for m in messages]
            if note:
                append_message(messages, {"role": "assistant", "content": "draft"})
                append_message(messages, {"role": "user", "content": note})
            prep = prepare_iteration(agent, messages=messages, api_call_count=2, user_message=wire, current_turn_user_idx=idx)
            messages = prep.messages
            _close_transcript_tail(agent, messages, "new reply", False, False)
            exported = export_current_turn_boundary(agent, {"messages": copy.deepcopy(messages)}, wire)
            stored = compact_result({"result": {**exported, "_compressed": compressed}}, user_message=wire)["result"]

            assert prep.current_turn_user_idx == agent._persist_user_message_idx == anchor, label
            assert all(messages[i].get("content") == pre[i] for i in range(len(pre)) if i != anchor), label
            assert [i for i, m in enumerate(messages) if m.get("platform_message_id") == "pid-current"] == (
                [anchor] if anchor >= 0 else []), label
            if mode is None:  # closed and overridden: still once (a /steer that repeats the text is its own row)
                assert "\n".join(str(m["content"]) for m in messages if m.get("display_kind") != "steer").count(
                    clean) == unsteered, label
            if anchor >= 0:  # the row the flush writes holds the turn's text as often as the live row
                assert _db_flush_row(agent, messages[anchor], True)["content"].count(clean) == str(
                    messages[anchor]["content"]).count(clean), label
            else:
                assert "current_turn_user_idx" not in exported, label
            assert "_merged_turn_spans" not in json.dumps(stored) and "_turn_token" not in json.dumps(stored), label
            assert stored["messages"] == plain(messages) if compressed else stored.get("_messages_are_turn_suffix"), label
            out = stored["messages"][response_turn_start_index(history, wire, stored):]  # what the API projects
            if anchor >= 0:
                assert out == plain(messages[anchor + 1:]), label
            else:  # the opening row is gone: this turn's output still is the projection, never an earlier row
                texts = [m.get("content") for m in out]
                assert texts[-1] == "new reply" and {"checking after compaction", "filesize 243"} <= set(texts), label
                assert mode != "drop" or "file body" in texts, label
                assert not set(filter(None, texts)) & set(filter(None, earlier)), label
            if note:
                assert messages[-2]["content"] == note, label  # an in-turn note is never overwritten
            # A flush of a list that is not this turn's transcript (a separate notice) issues no turn output uid.
            external = {"role": "user", "content": "[IMPORTANT: Background process proc_z completed.]"}
            agent._flush_messages_to_session_db([external])
            assert external.get("message_uid") and external["message_uid"] not in agent._current_turn_uids, label
        finally:
            agent.close()
            agent._session_db.close()
            close_stores_under(home)
            # The log writer thread would re-create ``logs`` while the home is being removed.
            hermes_logging._reset_queued_handlers()


def test_run_conversation_keeps_history_when_the_turn_merges_after_a_notice(tmp_path, monkeypatch):
    """Production entry: a session restored from state.db whose two unanswered model-switch markers the read repair
    folded into one composite, with a human ask earlier. A process completion opens the turn; turn-start compaction
    (no summary model) folds the pending todo list, and the real loop merges the event onto the composite. The
    earlier ask and its platform id stay put, the event is written once on its own id, and the compressed receipt
    settled into state.db holds the event once, no merge layout, and starts at this turn's reply. Then context
    engines at turn start (uid-keeping, uid-dropping, ending on an older identical ask) through a tool round, a
    worker-landed batch, a /steer and a refusal, and the request-only context of a turn no row proves."""
    import json
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch

    import contextvars
    import copy
    import functools
    import threading

    from agent.compaction.compression_facade import _CommitFenceRegistration, _run_under_progress_timeout
    from agent.conversation_compression import CompressionCommitFence, compress_context
    from concurrent.futures import ThreadPoolExecutor

    from agent.agent_runtime_helpers import apply_pending_steer_to_tool_results
    from agent.context_engine import ContextEngine
    from agent.message_metadata import append_message, current_turn_token
    from agent.tool_batch_publication import ConcurrentBatchLanding, _HeldSlot
    from agent.turn_context import (
        build_api_messages, build_turn_context, history_before_current_turn, refused_turn_boundary_row_id,
    )
    from gateway.platforms.api_server import APIServerAdapter
    from gateway.platforms.api_server_turn_boundary import response_turn_start_index
    from gateway.session_results import prepare_result
    from tests.agent.test_run_agent import _mock_assistant_msg
    from tests.fixtures.storage_seed import seed_messages, seed_session, settle_claim
    from tools.todo_tool import TodoStore

    agent = _agent(tmp_path, monkeypatch)
    agent.client = MagicMock()
    agent.client.chat.completions.create.side_effect = [SimpleNamespace(
        id="c", model="m", usage=None,
        choices=[SimpleNamespace(index=0, message=_mock_assistant_msg(content="new answer"), finish_reason="stop")])]
    agent._todo_store = TodoStore()
    agent._todo_store.write([{"id": "1", "content": "step", "status": "pending"}])
    agent.compression_enabled = agent.compression_in_place = True
    compressor = agent.context_compressor
    compressor.tail_token_budget, compressor.threshold_tokens = 4000, 8000
    compressor.should_defer_preflight_to_real_usage = lambda _tokens: False
    ask, notice = "please continue the deploy", "[IMPORTANT: Background process proc_a completed normally (exit code 0).]"
    marker = {"role": "user", "content": "[System: The active model for this chat has changed.]", "display_kind": "model_switch"}
    db, sid = agent._session_db, agent.session_id
    try:
        seed_session(db, sid, "telegram")
        seed_messages(db, sid, *[{"role": ("user", "assistant")[i % 2], "content": f"line {i} " * 700} for i in range(20)],
                      {"role": "user", "content": ask, "platform_message_id": "pid-old"},
                      {"role": "assistant", "content": "old answer"}, dict(marker))
        history = [m.as_openai_message() for m in db.messages.read_resume_conversations(sid).model]
        assert history[-1]["display_kind"] == "model_switch"  # restored, unanswered
        agent._session_db_created = True
        outer = current_turn_token()
        with patch.object(agent, "_save_trajectory"), patch.object(agent, "_cleanup_task_resources"):
            # The built-in compressor keeps the turn's uid: one call, never the uid-dropping retry.
            builtin_calls, real_compress = [], compressor.compress

            @functools.wraps(real_compress)
            def counted_compress(*args, **kwargs):
                builtin_calls.append(len(args[0]))
                return real_compress(*args, **kwargs)

            with patch.object(compressor, "compress", counted_compress):
                result = agent.run_conversation(notice, conversation_history=history, persist_user_platform_id="pid-new",
                                                persist_user_display_kind="internal_notification")
        assert len(builtin_calls) == 1, builtin_calls
        result, usage = APIServerAdapter._finish_turn_result(
            None, agent, result, sid, route=None, requested_runtime=None, route_source=None, confirmed_runtime_lock=False)
        messages = result["messages"]
        assert result.get("_compressed") and messages[result["current_turn_user_idx"]]["content"].count(notice) == 1
        assert sum(str(m["content"]).count(notice) for m in messages) == 1
        rows = [(r.get("platform_message_id"), r["content"]) for r in
                (row.as_wire_row() for row in db.messages.read_transcript(sid)) if r["role"] == "user"]
        assert ("pid-old", ask) in rows and sum(text.count(ask) for _, text in rows) == 1
        assert [(pid, text.count(notice)) for pid, text in rows if notice in text] == [("pid-new", 1)]
        outcome, prepared = prepare_result({"payload": {"text": notice}}, "new answer", "completed",
                                           {"result": result, "usage": usage})
        epoch = db.runtime.begin_epoch(instance_id=sid)
        db.admissions.admit(epoch=epoch, principal_id="t", session_id=sid, request_id="r", payload={"text": notice})
        claim = db.admissions.claim(epoch=epoch, session_id=sid)
        settle_claim(db, claim, outcome, prepared)
        saved = db.admissions.settled_result(admission_id=claim.admission_id).result["result"]
        assert "_merged_turn_spans" not in json.dumps(saved)
        assert sum(str(m.get("content")).count(notice) for m in saved["messages"]) == 1
        assert [m["content"] for m in saved["messages"][response_turn_start_index(history, notice, saved):]] == [
            "new answer"]

        assert current_turn_token() == outer != agent._current_turn_token  # the token is scoped to its turn

        # Context engines at turn start. A projection that keeps the staged uid binds by it. One that dropped the
        # staged row is asked again for the history alone and the agent's staged dict is kept, so every shape binds
        # by identity: pre_llm_call context is sent and stored on every iteration, a /steer and a refusal roll back
        # exactly this turn, and an older identical ask is never taken.
        class _Tail(ContextEngine):
            name, last_prompt_tokens, compression_count, threshold_tokens, context_length = "tail", 0, 0, 1, 200000
            protect_first_n = protect_last_n = 0
            _last_compress_aborted, _last_summary_error = False, None

            def __init__(self, shape):
                self.shape = shape

            def update_from_response(self, usage):
                pass

            def should_compress(self, prompt_tokens=None):
                return self.compression_count == 0

            def compress(self, messages, current_tokens=None, focus_topic=None, force=False):
                self.compression_count += 1
                if self.shape == "repeat":  # ends on the earlier identical ask, the staged row dropped
                    return [dict(m) for m in messages[2:7]]
                if self.shape in ("samelist", "freshlist"):  # a summary pair with an assistant recap of the last row
                    pair = [{"role": "user", "content": "Summarize the conversation so far."},
                            {"role": "assistant", "content": f"Recap {self.compression_count}: {messages[-1]['content']}"}]
                    if self.shape == "freshlist":
                        return pair
                    messages[:] = pair  # the same list it was handed
                    return messages
                if self.shape == "inplace":  # strips uids by editing its input rows, then returns them
                    for row in messages[-4:]:
                        row.pop("message_uid", None)
                    return messages[-4:]
                if self.shape == "decline":  # a uid-less tail for the whole input, nothing for the history alone
                    return [] if len(messages) <= 8 else [{k: m[k] for k in ("role", "content")} for m in messages[-8:]]
                if self.shape == "strip":
                    return [{k: m[k] for k in ("role", "content") if k in m} for m in messages[-4:]]
                return [dict(m) for m in messages[-4:]]

        call = {"role": "assistant", "content": "checking", "tool_calls": [
            {"id": c, "type": "function", "function": {"name": "read_file", "arguments": "{}"}} for c in ("a", "b")]}
        image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
        def engine_turn(n, shape, ask_now):
                agent.session_id = engine_sid = f"engine-{n}"
                seed_session(db, engine_sid, "cli")
                seed_messages(db, engine_sid, *[{"role": ("user", "assistant")[i % 2], "content": ask_now if i == 6 else str(i) * 200}
                                                for i in range(8)])
                restored = [m.as_openai_message() for m in db.messages.read_resume_conversations(engine_sid).model]
                agent.context_compressor, agent._last_flushed_db_idx = _Tail(shape), len(restored)
                agent._last_compaction_in_place = False  # run_conversation resets it at every turn start
                with patch("hermes_cli.plugins.invoke_hook", return_value=[{"context": "PLUGIN-CTX"}]):
                    ctx = build_turn_context(
                        agent=agent, user_message=ask_now, system_message=None, conversation_history=restored, task_id=None,
                        stream_callback=None, persist_user_message=None, restore_or_build_system_prompt=lambda *a, **k: None,
                        install_safe_stdio=lambda: None, sanitize_surrogates=lambda s: s,
                        summarize_user_message_for_log=lambda _m: "ask", set_session_context=lambda _sid: None,
                        set_current_write_origin=lambda _o: None,
                        ra=lambda: SimpleNamespace(_set_interrupt=lambda *a, **k: None))
                    msgs, idx = ctx.messages, ctx.current_turn_user_idx

                    def wire():
                        return build_api_messages(agent, msgs, current_turn_user_idx=idx, ext_prefetch_cache="",
                                                  plugin_user_context=ctx.plugin_user_context, active_system_prompt="SYSTEM")[0]

                    first = wire()
                    stored_rows = json.dumps([r.as_wire_row() for r in db.messages.read_transcript(engine_sid)])
                    # decline: the empty history-only retry is a rejected candidate, so nothing is compacted
                    assert agent._last_compaction_in_place is (len(msgs) < len(restored) + 1) is (shape != "decline"), shape
                    assert idx == len(msgs) - 1 and msgs[idx]["message_uid"] == agent._current_turn_message_uid, shape
                    assert agent._current_turn_message_uid == agent._current_turn_staged["message_uid"], shape  # immutable
                    assert "PLUGIN-CTX" in json.dumps(first[-1]["content"]) and "PLUGIN-CTX" in stored_rows, shape
                    assert restored[6]["message_uid"] not in agent._current_turn_uids, shape
                    # Only the selected candidate is committed: the discarded first recap (of the ask) never lands
                    # after the ask, in memory, in state.db or on the wire, which ends on the user's ask.
                    assert first[-1]["role"] == "user" and "Recap 1" not in json.dumps([msgs, first]) + stored_rows, shape
                    append_message(msgs, copy.deepcopy(call))
                    agent._flush_messages_to_session_db(msgs)
                    landing = ConcurrentBatchLanding(agent, msgs, "task", None, None)
                    landing.admitting = False
                    with ThreadPoolExecutor(max_workers=1) as pool:  # tool rows land from a worker; one is held, flushed ahead
                        for i in (1, 0):
                            tool_row = {"role": "tool", "name": "read_file", "tool_call_id": "ab"[i], "content": f"file contents {i}"}
                            pool.submit(landing._lander(i, _HeldSlot(None) if i else None), tool_row, "", "").result()
                    assert {m.get("message_uid") for m in msgs[idx + 1:]} <= agent._current_turn_uids, shape
                    second = wire()  # the next iteration still carries the turn's context, and the prefix is stable
                    assert second[:len(first)] == first and "PLUGIN-CTX" in json.dumps(second[len(first) - 1]["content"])
                    assert agent.steer("use staging")
                    apply_pending_steer_to_tool_results(agent, msgs, 2)
                    agent._persist_session(msgs, ctx.conversation_history)
                    clean = history_before_current_turn(msgs, idx, ctx.conversation_history, agent=agent)
                    boundary = refused_turn_boundary_row_id(msgs, idx, agent=agent)
                    assert db.messages.retain_refused_turn_for_display(engine_sid, notice="declined", boundary_row_id=boundary)
                    resumed = json.dumps([m.as_openai_message() for m in db.messages.read_resume_conversations(engine_sid).model])
                    if shape == "decline":  # every earlier row survives, none was summarized away
                        assert all(str(m["content"]) in resumed for m in restored if isinstance(m["content"], str)), shape
                    for kept in (json.dumps(clean), resumed):  # the refused ask, its tool output and the /steer are gone
                        assert kept.count(json.dumps(ask_now) if isinstance(ask_now, str) else "what is this") <= 1, shape  # row 6
                        assert "file contents" not in kept and "use staging" not in kept and "PLUGIN-CTX" not in kept, shape
                    # No row proves the turn (a projection without it): the context rides the same projected row, wire
                    # only, on every iteration until the projection is replaced; the row itself is never touched.
                    projected = [*({k: m[k] for k in ("role", "content")} for m in restored), {"role": "user", "content": "x"}]
                    untouched = copy.deepcopy(projected)
                    msgs, idx = projected, -1
                    assert "PLUGIN-CTX" in json.dumps(wire()[-1]["content"])
                    msgs = projected = projected + copy.deepcopy([call, *({"role": "tool", "tool_call_id": c, "content": "r"}
                                                                           for c in "ab")])
                    assert "PLUGIN-CTX" in json.dumps(wire()[-4]["content"]), shape  # the projected row, before the round
                    assert projected[:len(untouched)] == untouched, shape

        for n, (shape, ask_now) in enumerate((shape, ask_now) for shape in ("keep", "strip", "inplace", "samelist", "freshlist", "repeat", "decline") for ask_now in (
                "continue", [{"type": "text", "text": "what is this"}, image])):
            contextvars.copy_context().run(engine_turn, n, shape, ask_now)  # its own turn-token context

        # Each attempt carries its own selection. Through the real pool, a primary that times out and later
        # returns its input unchanged (a same-list no-op) overlaps the fallback that selected a fresh list. The
        # fallback's commit is what the caller gets, in memory and in state.db alike.
        primary_started, release_primary, primary_done = threading.Event(), threading.Event(), threading.Event()

        class _Late(ContextEngine):
            name, last_prompt_tokens, compression_count, threshold_tokens, context_length = "late", 0, 0, 100000, 200000
            protect_first_n = protect_last_n = 0
            _last_compress_aborted, _last_summary_error = False, None

            def update_from_response(self, usage):
                pass

            def should_compress(self, prompt_tokens=None):
                return True

            def compress(self, messages, current_tokens=None, focus_topic=None, force=False):
                self.compression_count += 1
                if self.compression_count == 1:  # the primary: stalls past the idle timeout, then a no-op
                    primary_started.set()
                    assert release_primary.wait(20)
                    return messages
                return messages[-3:]  # the fallback: a fresh list

        agent.session_id = race_sid = "race"
        seed_session(db, race_sid, "cli")
        seed_messages(db, race_sid, *[{"role": ("user", "assistant")[i % 2], "content": str(i) * 350} for i in range(9)])
        live = [m.as_openai_message() for m in db.messages.read_resume_conversations(race_sid).model]
        agent._last_flushed_db_idx, agent.context_compressor = len(live), _Late()
        agent.context_compressor._consecutive_timeout_failures = 1
        primary = CompressionCommitFence()
        real_begin_commit = CompressionCommitFence.begin_commit

        def fallback_commits_after_the_late_primary(fence, *args, **kwargs):
            if fence is not primary:  # the fallback reached its commit: let the stalled primary return first
                release_primary.set()
                assert primary_done.wait(10)
            return real_begin_commit(fence, *args, **kwargs)

        def attempt(fence, target_messages, same_turn_fallback_recovery):
            try:
                return compress_context(agent, target_messages, "sys", approx_tokens=10000, force=True,
                                        commit_fence=fence, bypass_cooldown=same_turn_fallback_recovery)
            finally:
                if not same_turn_fallback_recovery:
                    primary_done.set()

        with patch.object(CompressionCommitFence, "begin_commit", fallback_commits_after_the_late_primary):
            try:
                result_rows, _ = _run_under_progress_timeout(
                    agent, attempt, live, "sys", active_fence=primary, registration=_CommitFenceRegistration(primary),
                    fence_registration_lock=threading.RLock(), idle_timeout=1.0, total_ceiling=15, approx_tokens=10000)
            finally:
                release_primary.set()
                assert primary_done.wait(15)
        stored = db.messages.read_resume_conversations(race_sid).model
        assert agent.context_compressor.compression_count == 2 and result_rows is not live
        assert len(result_rows) == len(stored) == 3, (len(result_rows), len(stored))
    finally:
        agent._session_db.close()

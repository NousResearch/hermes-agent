"""A prepared pass survives its agent being replaced in the same chat (#179677).

The gateway replaces a cached agent whenever its configuration changes, a one-turn model ends or the cache needs
room. The chat goes on, with the same session, transcript and summary inputs. What the old agent prepared, a pass
that is still running included, is the new agent's: its first compaction waits for that pass instead of paying for
the same summary again.
"""
from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.compaction.context_compressor import COMPRESSED_SUMMARY_METADATA_KEY
from agent.compaction.modes import prepared as pc
from tests.agent.test_prepared_compaction import _grow, _messages
from tests.agent.test_prepared_compaction_would_grow import _agent
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle
from tests.gateway.test_agent_cache import _make_runner

SESSION = "S-REPLACED"


class _Summaries:
    """Counts summary calls by who made them; background ones finish when ``finish`` is set."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.finish = threading.Event()
        self.started = threading.Event()

    def bind(self, agent) -> None:
        cc = agent.context_compressor

        def summarise(turns, focus_topic=None, **_):
            from agent.auxiliary_client import AuxiliaryExplicitCancellation, _aux_interrupt_cancel_requested

            if threading.current_thread().name != "compaction-prepare":
                self.calls.append("inline")
                return cc._with_summary_prefix(f"INLINE summary of {len(turns)} turns.")
            self.calls.append("background")
            self.started.set()
            while not self.finish.wait(0.01):
                if _aux_interrupt_cancel_requested():  # how the aux client ends a cancelled summary stream
                    raise AuxiliaryExplicitCancellation()
            return cc._with_summary_prefix(f"PREPARED summary of {len(turns)} turns.")

        cc._generate_summary = summarise


def _start(tmp_path, summaries, *, compacted=False, configured_model=None, summary_model=None, failed_model=None):
    db = storage_handle(tmp_path)
    seed_session(db, SESSION, "test")
    first, msgs = _agent(db, SESSION), _messages(30)[1:]
    if configured_model:
        from hermes_cli.model_normalize import startup_model
        cc = first.context_compressor
        first.provider = cc.provider = "custom"
        first.model = cc.model = startup_model(cc.provider, cc.base_url, configured_model)
    if summary_model:
        first.context_compressor.summary_model = summary_model
    if compacted:
        first.context_compressor.compression_count = 1
        first.context_compressor._previous_summary = "earlier summary"
    summaries.bind(first)
    real_worker = pc._worker_copy

    def worker_copy(compressor):
        worker = real_worker(compressor)
        if failed_model:  # what the pass records when the main model has to write the summary
            worker._last_aux_model_failure_model, worker._last_aux_model_failure_error = failed_model, "404"
        return worker

    with patch.object(pc, "_worker_copy", worker_copy):
        thread = pc.maybe_prepare(first, msgs, origin="tool-batch")
    assert thread is not None and summaries.started.wait(5.0)
    return db, first, msgs, thread


def _compact(agent, msgs):
    compressed, _ = agent._compress_context(_grow(msgs, 6), "sys", approx_tokens=21_000, task_id=SESSION)
    rows = [m["content"] for m in compressed if m.get(COMPRESSED_SUMMARY_METADATA_KEY)]
    assert len(rows) == 1
    return rows[0]


@pytest.mark.parametrize("change", ["eviction", "model_not_free"])
def test_the_next_compaction_waits_for_the_pass_already_started(tmp_path, change):
    summaries = _Summaries()
    db, first, msgs, thread = _start(tmp_path, summaries)
    if change == "model_not_free":
        from agent.turn_recovery import _recover_welcome_tier
        refusal = {"reason": change, "alternates": ["free/model"]}
        assert _recover_welcome_tier(first, SimpleNamespace(error_context={"welcome_refusal": refusal}),
                                     SimpleNamespace(welcome_model_switch_attempted=False))
        second = first
    else:
        first.release_clients()  # the gateway evicts the cached agent; the chat goes on
        second = _agent(db, SESSION)
        summaries.bind(second)
    real_await = pc.PreparedCompaction._await

    def _await(self, pending):
        summaries.finish.set()  # the pass ends while the new agent's compaction waits for it
        return real_await(self, pending)

    with patch.object(pc.PreparedCompaction, "_await", _await):
        row = _compact(second, msgs)
    summaries.finish.set()
    thread.join(5.0)
    assert summaries.calls == ["background"] and "PREPARED summary" in row


@pytest.mark.parametrize("own_model", ["old/aux", "new/aux"])
def test_a_new_agent_keeps_its_own_summary_model_and_still_reports_a_broken_one(tmp_path, own_model):
    """The summary comes with what the user must hear (the configured summary model failed, the main model wrote
    this), not with the model setting of the agent that started it."""
    summaries = _Summaries()
    db, first, msgs, thread = _start(tmp_path, summaries, summary_model="old/aux", failed_model="broken/aux")
    first.release_clients()
    second = _agent(db, SESSION)
    second.context_compressor.summary_model = own_model
    warnings: list[str] = []
    second._emit_warning = warnings.append
    summaries.bind(second)
    real_await = pc.PreparedCompaction._await

    def _await(self, pending):
        summaries.finish.set()
        return real_await(self, pending)

    with patch.object(pc.PreparedCompaction, "_await", _await):
        row = _compact(second, msgs)
    summaries.finish.set()
    thread.join(5.0)
    assert summaries.calls == ["background"] and "PREPARED summary" in row
    assert second.context_compressor.summary_model == own_model
    assert ["broken/aux" in text for text in warnings] == [True]


def test_a_finished_summary_reaches_a_new_agent_that_compacts_before_the_old_one_is_released(tmp_path):
    """The gateway releases an evicted agent on a side thread while the next turn already runs."""
    summaries = _Summaries()
    summaries.finish.set()
    db, first, msgs, thread = _start(tmp_path, summaries)
    thread.join(5.0)
    runner = _make_runner()
    runner._agent_cache["chat"] = (first, "old")
    started, release, done = threading.Event(), threading.Event(), threading.Event()

    def delayed(agent):
        started.set()
        assert release.wait(10)
        agent.release_clients()
        done.set()

    runner._release_evicted_agent_soft = delayed
    runner._evict_cached_agent("chat")
    try:
        assert started.wait(5)
        second = _agent(db, SESSION)
        summaries.bind(second)
        row = _compact(second, msgs)
    finally:
        release.set()
    assert done.wait(5)
    assert summaries.calls == ["background"] and "PREPARED summary" in row
    assert db.sessions.get_model_config_value(SESSION, pc.SAVED_SUMMARY_KEY) is None


def _saved(db):
    return db.sessions.get_model_config_value(SESSION, pc.SAVED_SUMMARY_KEY)


def _restore(agent):
    cc = agent.context_compressor
    cc.prepared_compaction.restore(cc)
    return cc.prepared_compaction


@pytest.mark.parametrize("finished_first", [False, True])
def test_unclaimed_result_survives_an_earlier_empty_lookup_and_another_release(tmp_path, finished_first):
    summaries = _Summaries()
    db, first, msgs, thread = _start(tmp_path, summaries)
    second = _agent(db, SESSION)
    later = _agent(db, SESSION)
    assert _restore(later)._entry is None
    if finished_first:
        summaries.finish.set()
        thread.join(5)
    first.release_clients()
    second.release_clients()
    summaries.finish.set()
    thread.join(5)
    assert _saved(db)["session_id"] == SESSION
    # A server compaction on a different model can fail before it commits.
    assert _restore(later).take_checkpoint(msgs, SESSION, "another route") is None
    assert _saved(db)["session_id"] == SESSION
    summaries.bind(later)
    assert "PREPARED" in _compact(later, msgs)
    assert summaries.calls == ["background"] and _saved(db) is None


@pytest.mark.parametrize("action", ["restore", "reset", "shutdown", "closed", "rebound", "worker"])
def test_finish_writes_before_publication_and_rechecks_cancellation(tmp_path, action, monkeypatch):
    summaries = _Summaries()
    db, first, msgs, thread = _start(tmp_path, summaries)
    second = _agent(storage_handle(tmp_path), SESSION)
    cc = first.context_compressor
    token = cc.prepared_compaction._pending
    writing, finish_write = threading.Event(), threading.Event()
    real = type(cc)._durable_write

    def write(row, method, label, *args):
        if label == "prepared summary" and args[0][pc.SAVED_SUMMARY_KEY]:
            writing.set()
            assert finish_write.wait(10)
        return real(row, method, label, *args)

    monkeypatch.setattr(type(cc), "_durable_write", write)
    summaries.finish.set()
    try:
        assert writing.wait(5) and not token.done.is_set() and _saved(db) is None

        def rebind():
            cc._persistence = cc._session_db = storage_handle(tmp_path / "other")
            seed_session(cc._persistence, SESSION, "test")

        def retire():
            from agent.managed_worker import retire_agent

            # A managed store writes through session_db, without an in-process persistence handle.
            cc._persistence = None
            wait = token.done.wait
            monkeypatch.setattr(token.done, "wait", lambda timeout: finish_write.set() or wait(timeout))
            retire_agent(first)
            assert token.done.is_set()

        result = {
            "worker": retire,
            "reset": lambda: pc.forget_saved(db, SESSION),
            "shutdown": pc.shutdown_handoffs,
            "closed": db.close,
            "rebound": rebind,
            "restore": lambda: _restore(second).has_running_pass(),
        }[action]()
        if action in {"shutdown", "restore"}:
            assert result == 1
    finally:
        finish_write.set()
        thread.join(5)
    assert token.done.is_set() and not thread.is_alive()
    if action == "closed":
        assert _saved(second.context_compressor._persistence) is None
    elif action in {"restore", "rebound"}:
        assert _saved(db)
        if action == "rebound":
            assert _saved(cc._persistence) is None
        summaries.bind(second)
        assert "PREPARED" in _compact(second, msgs) and summaries.calls == ["background"]
    else:
        assert _saved(db) is None and _restore(second)._entry is None


@pytest.mark.parametrize("changed", ["model", "provider"])
@pytest.mark.parametrize("ready", [False, True])
def test_model_switch_leaves_a_stalled_auto_route(tmp_path, changed, ready):
    summaries = _Summaries()
    db, first, msgs, thread = _start(tmp_path, summaries)
    if ready:
        summaries.finish.set()
        thread.join(5)
    first.release_clients()
    second = _agent(db, SESSION)
    setattr(second, changed, "another")
    setattr(second.context_compressor, changed, "another")
    summaries.bind(second)
    try:
        pc.note_output_reserve(second, 1024)
        assert not pc.defer_for_running_prepared(second, msgs, 21_000)
        with patch.object(pc.PreparedCompaction, "_await", side_effect=AssertionError("joined old provider")):
            assert ("PREPARED" if ready else "INLINE") in _compact(second, msgs)
        thread.join(5)
        assert not thread.is_alive() and _saved(db) is None
    finally:
        summaries.finish.set()
        thread.join(5)


@pytest.mark.parametrize("route", [{"provider": "custom", "model": "own"}, {"base_url": "https://own.invalid/v1"}],
                         ids=["provider-model", "base_url"])
def test_three_replacements_share_one_pass_across_routes_and_handles(tmp_path, caplog, monkeypatch, route):
    from agent.auxiliary_task_config import session_auxiliary_scope

    events = []
    monkeypatch.setattr(pc, "_record", lambda event, **_: events.append(event))
    summaries = _Summaries()
    with session_auxiliary_scope({"compression": route}):
        db, first, msgs, thread = _start(tmp_path, summaries)
    first.release_clients()
    second = _agent(storage_handle(tmp_path), SESSION)
    second.model = second.context_compressor.model = "another/model"
    second.tools = []
    second._cached_system_prompt = "sys"
    pc.note_output_reserve(second, 1024)
    assert pc.defer_for_running_prepared(second, msgs, 21_000)
    assert pc.is_deferred_prepared_active(second)
    second.release_clients()
    third = _agent(db, SESSION)
    peek = third.context_compressor.prepared_compaction
    assert peek.matching_running_pass(msgs, SESSION, 3) is None and not peek.has_running_pass()
    assert _restore(third).matching_running_pass(msgs, SESSION, 3)
    third.release_clients()
    last = _agent(db, SESSION)
    last.model = last.context_compressor.model = "another/model"
    summaries.bind(last)
    assert pc.maybe_prepare(last, msgs, origin="tool-batch") is None
    summaries.finish.set()
    thread.join(5)
    assert "PREPARED" in _compact(last, msgs)
    assert summaries.calls == ["background"] and _saved(db) is None
    assert events.count("left") == events.count("taken_over") == 3
    assert caplog.text.count("prepared compaction: left session=") == 3
    assert caplog.text.count("prepared compaction: taken over session=") == 3


@pytest.mark.parametrize("change", ["edit", "rewind", "head"])
def test_changed_history_cancels_the_inherited_pass(tmp_path, change, caplog):
    summaries = _Summaries()
    db, first, msgs, thread = _start(tmp_path, summaries)
    first.release_clients()
    second = _agent(db, SESSION)
    summaries.bind(second)
    if change == "edit":
        msgs[5] = {**msgs[5], "content": "corrected"}
    elif change == "head":
        second.context_compressor.protect_first_n += 2
    else:
        assert _restore(second).matching_running_pass(msgs[:10], SESSION, 3) is None
        assert thread.is_alive()  # a peek cannot discard the pass
        pc.maybe_prepare(second, msgs[:3], origin="tool-batch")
        thread.join(5)
        assert not thread.is_alive() and "transcript shorter" in caplog.text
        return
    assert "INLINE" in _compact(second, msgs)
    thread.join(5)
    assert not thread.is_alive() and _saved(db) is None
    assert "running pass does not fit" in caplog.text


@pytest.mark.parametrize("boundary", ["new", "reset", "close", "take-close", "shutdown"])
def test_boundary_cancels_without_a_late_save(tmp_path, boundary):
    import asyncio
    from gateway.run import GatewayRunner
    from tests.gateway.test_shutdown_executor_quiesce import _FakeGateway

    summaries = _Summaries()
    db, first, _, thread = _start(tmp_path, summaries)
    if boundary == "close":
        first.close()
    else:
        first.release_clients()
        if boundary == "new":
            pc.forget_saved(db, SESSION)
        elif boundary == "reset":
            pc.forget_for_agent(_agent(db, SESSION))
        elif boundary == "take-close":
            second = _agent(db, SESSION)
            assert _restore(second).has_running_pass()
            second.close()
        else:
            events = []
            asyncio.run(GatewayRunner.stop(_FakeGateway(events)))
            assert "close:session_db" in events
    thread.join(5)
    assert not thread.is_alive() and _saved(db) is None


@pytest.mark.parametrize("action", ["new", "resumed_other", "branched"])
def test_cli_leaves_a_chat_after_retiring_its_agent(tmp_path, action):
    from hermes_cli.cli_agent_setup_mixin import _retire_agent
    from hermes_cli.cli_session_switch import _end_current_session
    from tests.hermes_cli.test_cli_new_session import _make_cli

    summaries = _Summaries()
    db, first, _, thread = _start(tmp_path, summaries)
    try:
        cli = _make_cli()
        cli.agent, cli.session_id = first, SESSION
        cli._session_db = SimpleNamespace(persistence=db, end_session=lambda *_: None)
        _retire_agent(cli)
        if action == "new":
            cli.new_session(silent=True)
        else:
            _end_current_session(cli, action)
        assert not _restore(_agent(db, SESSION)).has_running_pass()
    finally:
        summaries.finish.set()
        thread.join(5)
    assert _saved(db) is None


def test_profile_with_the_same_session_cannot_take_or_discard_the_pass(tmp_path):
    summaries = _Summaries()
    db, first, _, thread = _start(tmp_path, summaries)
    first.release_clients()
    other = storage_handle(tmp_path / "other")
    seed_session(other, SESSION, "test")
    foreign = _agent(other, SESSION)
    assert not _restore(foreign).has_running_pass()
    pc.forget_saved(other, SESSION)
    second = _agent(db, SESSION)
    assert _restore(second).has_running_pass()
    summaries.finish.set()
    thread.join(5)
    assert _saved(other) is None and _saved(db)


def test_fork_neither_takes_nor_leaves(tmp_path):
    summaries = _Summaries()
    db, first, _, thread = _start(tmp_path, summaries)
    first.release_clients()
    fork = _agent(db, SESSION)
    fork._persist_disabled = True
    assert not _restore(fork).has_running_pass()
    fork.release_clients()
    second = _agent(db, SESSION)
    assert _restore(second).has_running_pass()
    summaries.finish.set()
    thread.join(5)
    assert _saved(db)
    second._persist_disabled = True
    second.release_clients()
    later = _restore(_agent(db, SESSION))
    assert later._entry and not later.has_running_pass()


@pytest.mark.parametrize("reason", ["host_cancelled", "wait_timeout"])
def test_wait_ending_just_after_publication_keeps_finished_work(tmp_path, monkeypatch, reason):
    summaries = _Summaries()
    db, agent, msgs, thread = _start(tmp_path, summaries)
    state = agent.context_compressor.prepared_compaction

    def stop_after_publication(pending):
        summaries.finish.set()
        thread.join(5)
        assert pending.done.is_set() and _saved(db)
        return None, pc._Miss(reason, reason)

    events = []
    monkeypatch.setattr(pc, "_record", lambda event, **_: events.append(event))
    monkeypatch.setattr(state, "_await", stop_after_publication)
    assert state.take(msgs, SESSION, 3, eligible=True) is None
    assert state._entry and _saved(db)
    assert "PREPARED" in _compact(agent, msgs) and summaries.calls == ["background"]
    assert [event for event in events if event in {"used", "discarded"}] == ["used"]


def test_stop_while_the_replacement_waits_ends_the_original_stream(tmp_path):
    from agent.auxiliary_client import aux_interrupt_protection

    summaries = _Summaries()
    db, first, msgs, thread = _start(tmp_path, summaries)
    first.release_clients()
    second = _agent(db, SESSION)
    summaries.bind(second)
    stop = threading.Event()
    real = pc.PreparedCompaction._await

    def cancel(state, pending):
        stop.set()
        return real(state, pending)

    with patch.object(pc.PreparedCompaction, "_await", cancel), aux_interrupt_protection(cancel_event=stop):
        second.context_compressor.compress(msgs, current_tokens=21_000)
    thread.join(5)
    assert stop.is_set() and not thread.is_alive() and _saved(db) is None


@pytest.mark.parametrize("kind", ["hygiene", "manual", "authority", "resident"])
def test_detached_compaction_takes_the_running_pass(tmp_path, kind):
    from gateway.session_mutation_compress import _adopt_resident_prepared_summary
    from tests.gateway.test_hygiene_prepared_summary import _run_hygiene
    from tests.gateway.test_manual_compress_prepared_summary import _manual_compress

    summaries = _Summaries()
    configured = "custom/test/model" if kind == "resident" else None
    db, first, msgs, thread = _start(tmp_path, summaries, configured_model=configured)
    if not configured:
        first.release_clients()
    second = _agent(db, SESSION)
    summaries.bind(second)
    cc = second.context_compressor
    real = pc.PreparedCompaction._await
    with patch.object(pc.PreparedCompaction, "_await", lambda s, p: summaries.finish.set() or real(s, p)):
        if kind in {"authority", "resident"}:
            cc._persistence = cc._session_db = None
            if configured:
                cc.provider, cc.model = first.provider, configured
                assert cc.model != first.context_compressor.model
            _adopt_resident_prepared_summary(first if configured else None, cc, SESSION, db)
            rows = cc.compress(msgs, current_tokens=21_000, force=True)
        else:
            run = _run_hygiene if kind == "hygiene" else _manual_compress
            rows = run(None, cc, msgs)
    thread.join(5)
    assert any("PREPARED" in str(row.get("content")) for row in rows)
    # These helpers run compress() only, without the durable commit.
    assert summaries.calls == ["background"] and _saved(db)
    if kind in {"authority", "resident"}:
        from agent.compaction.conversation_compression import _notify_context_engine_compression_complete
        assert _notify_context_engine_compression_complete(second, new_session_id="child", old_session_id=SESSION)
        assert _saved(db) is None


@pytest.mark.parametrize("refusal", ["stop", "aborted", "unchanged", "empty", "superseded", "store", "growth"])
def test_failed_commit_retries_the_summary_unless_it_would_grow(tmp_path, refusal, monkeypatch, caplog):
    from agent.compaction import conversation_compression as flow
    from agent.compaction.persistence import store
    from agent.compaction.persistence.locks import CompressionCommitFence

    class Stop(CompressionCommitFence):
        def begin_commit(self, cancel_event=None):
            self.cancel_before_commit()
            return super().begin_commit(cancel_event)

    summaries = _Summaries()
    summaries.finish.set()
    db, agent, msgs, thread = _start(tmp_path, summaries, compacted=refusal == "growth")
    thread.join(5)
    cc, history = agent.context_compressor, _grow(msgs, 6)
    real = cc.compress
    ends = []
    monkeypatch.setattr(pc, "_record", lambda event, **kw: ends.append((event, kw.get("reason")))
                        if event in {"used", "discarded"} else None)
    head = cc.compression_count, cc._previous_summary, cc._summary_has_user_turn

    def reject(*args, **kwargs):
        rows = real(*args, **kwargs)
        assert any("PREPARED" in str(m["content"]) for m in rows)
        if refusal == "growth":
            return rows + [{"role": "user", "content": "added after splice " * 5000}]
        if refusal == "aborted":
            cc._last_compress_aborted = True
        return {"unchanged": history, "empty": []}.get(refusal, rows)

    with monkeypatch.context() as m:
        m.setattr(cc, "compress", reject)
        if refusal == "growth":
            m.setattr("agent.compaction.context_compressor.salvage_grown_transcript", lambda *a, **kw: None)
        if refusal == "superseded":
            m.setattr(flow, "_working_attempt_is_current", lambda *_: False)
        if refusal == "store":
            def fail(*args, **kwargs):
                raise RuntimeError("commit refused")
            m.setattr(store, "commit_compaction", fail)
        rows, _ = agent._compress_context(history, "sys", approx_tokens=21_000, task_id=SESSION,
                                          commit_fence=Stop() if refusal == "stop" else None)
    if refusal == "growth":
        assert rows == history and cc._last_compress_refused_would_grow
        assert _saved(db) is None and cc.prepared_compaction._entry is None
        assert (cc.compression_count, cc._previous_summary, cc._summary_has_user_turn) == head
        assert ends == [("discarded", "would_grow")]
        assert "INLINE" in _compact(agent, msgs) and summaries.calls == ["background", "inline"]
        return
    assert rows == history and _saved(db) and cc.prepared_compaction._entry
    assert caplog.text.count("retained after failed commit") == 1
    rows, _ = agent._compress_context(history, "sys", approx_tokens=21_000, task_id=SESSION, force=True)
    assert any("PREPARED" in str(m["content"]) for m in rows)
    assert summaries.calls == ["background"] and _saved(db) is None and cc.prepared_compaction._entry is None
    assert ends == [("used", None)]


def test_process_lost_before_and_after_commit(tmp_path):
    from tests.fixtures.storage_read import conversation

    summaries = _Summaries()
    summaries.finish.set()
    db, _, msgs, thread = _start(tmp_path, summaries)
    thread.join(5)
    second = _agent(db, SESSION)
    summaries.bind(second)
    saved = _saved(db)
    assert saved and _restore(second)._entry and _saved(db) == saved
    assert _restore(_agent(storage_handle(tmp_path), SESSION))._entry and _saved(db) == saved
    assert "PREPARED" in _compact(second, msgs) and summaries.calls == ["background"]
    assert _saved(db) is None
    # Crash window: the transcript committed but the old row survived.
    db.sessions.patch_model_config(SESSION, {pc.SAVED_SUMMARY_KEY: saved})
    third = _agent(db, SESSION)
    summaries.bind(third)
    assert "INLINE" in _compact(third, _grow(conversation(db, SESSION), 30))
    assert _saved(db) is None


@pytest.mark.parametrize("checkpoint", [False, True, "fallback"], ids=["summary", "checkpoint", "fallback"])
def test_release_during_http_stream(tmp_path, monkeypatch, checkpoint):
    import json
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from openai import OpenAI
    from run_agent import AIAgent
    from tests.agent import test_checkpoint_ahead as native

    started, resume, requests = threading.Event(), threading.Event(), []

    # Keep model discovery off the loopback server. Count every request, including retries.
    monkeypatch.setattr("agent.model_metadata._ollama_show", lambda *a, **kw: None)
    monkeypatch.setattr("agent.model_metadata._endpoint_blackholed", lambda *_: True)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append((self.path, None))
            self.send_error(404)

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["content-length"])))
            requests.append((self.path, request.get("stream")))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            def send(event):
                self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
                self.wfile.flush()

            def chunk(text, stop=None):
                return {"id": "test", "object": "chat.completion.chunk", "model": "test-model", "created": 0,
                        "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": stop}]}

            send({"type": "response.created", "response": {"id": "r", "output": []}} if checkpoint
                 else chunk("## Goal\nPREPARED over HTTP.\n"))
            started.set()
            assert resume.wait(15)
            if checkpoint:
                item = {"type": "compaction", "id": "cmp_1", "encrypted_content": "sealed"}
                send({"type": "response.output_item.done", "output_index": 0, "item": item})
                send({"type": "response.completed", "response": {"id": "r", "status": "completed", "output": [item]}})
            else:
                send(chunk("## Progress\n" + "kept the details " * 40, "stop"))
            self.wfile.write(b"data: [DONE]\n\n")

    db = storage_handle(tmp_path)
    seed_session(db, SESSION, "test")
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}/v1"

        def build():
            if checkpoint:
                client = OpenAI(base_url=url, api_key="test-key", max_retries=0)
                return native._agent(tmp_path, monkeypatch, client, persistence=db, session_id=SESSION)
            agent = AIAgent(model="test-model", provider="custom", base_url=url, api_key="test-key",
                            quiet_mode=True, skip_context_files=True, skip_memory=True, session_id=SESSION, persistence=db)
            agent._compression_feasibility_checked = True
            cc = agent.context_compressor
            cc.context_length, cc.threshold_tokens, cc.tail_token_budget = 40960, 20000, 2500
            cc.protect_first_n, cc.protect_last_n, cc.last_prompt_tokens = 3, 5, 19500
            return agent

        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            first = build()
            transports = []
            if checkpoint:
                from agent import process_bootstrap

                build_http = process_bootstrap.build_keepalive_http_client

                def transport(*args, **kwargs):
                    if checkpoint == "fallback":
                        return None
                    transports.append(build_http(*args, **kwargs))
                    return transports[-1]

                monkeypatch.setattr(process_bootstrap, "build_keepalive_http_client", transport)
            msgs = native._rows() if checkpoint else _messages(30)[1:]
            thread = native._near_trigger(first, msgs) if checkpoint else pc.maybe_prepare(first, msgs, origin="tool-batch")
            assert thread and started.wait(10)
            if checkpoint:
                monkeypatch.setattr(process_bootstrap, "build_keepalive_http_client", build_http)
            if checkpoint != "fallback":
                first.release_clients()
            second = build()
            second._cached_system_prompt = "You are Hermes."
            resume.set()
            thread.join(10)
            if checkpoint is True:
                assert transports and transports[0].is_closed
            assert not thread.is_alive() and _saved(db), requests
            if checkpoint:
                assert native._checkpoints(native._compact(second, msgs)) == {len(msgs) - 1: "sealed"}
            else:
                assert "PREPARED over HTTP" in _compact(second, msgs)
            assert requests == [("/v1/responses" if checkpoint else "/v1/chat/completions", True)]
            assert _saved(db) is None
        finally:
            resume.set()
            server.shutdown()


@pytest.mark.parametrize("reason", ["auto", "exhausted", "viewer", "viewer-new", "refused", "idle", "dead"])
@pytest.mark.parametrize("ready", [True, False])
@pytest.mark.asyncio
async def test_gateway_eviction_follows_the_chat(tmp_path, reason, ready, monkeypatch):
    from unittest.mock import AsyncMock

    from gateway.session_viewer_close import _run_close_lifecycle

    summaries = _Summaries()
    if ready:
        summaries.finish.set()
    db, agent, msgs, thread = _start(tmp_path, summaries)
    if ready:
        thread.join(5)
    runner = _make_runner()
    runner._agent_cache["chat"] = (agent, "old")
    runner._spawn_release_thread = lambda fn, args, *a, **kw: fn(*args)
    runner.session_store = SimpleNamespace(_persistence_for_key=lambda _: db)
    runner._clear_conversation_scope = lambda *_a, **_kw: None
    runner._take_steer_before_eviction = lambda *_: None
    entry = SimpleNamespace(session_id=SESSION, session_key="chat", was_auto_reset=True, prev_session_id=SESSION,
                            created_at=1, updated_at=1)
    if reason == "auto":
        entry.session_id = "fresh"
        runner.hooks = SimpleNamespace(emit=AsyncMock())
        await runner._hmwa_open_session(entry, "chat", SimpleNamespace(platform=None, user_id="test"))
    elif reason == "exhausted":
        monkeypatch.setattr("gateway.session_automation.reset_and_rehome_messages",
                            AsyncMock(return_value=(None, lambda: None)))
        monkeypatch.setattr("gateway.session_automation.move_route_wakes", AsyncMock())
        runner._overflow_queue = lambda *_: []
        await runner._hmwa_rotate_exhausted_session(entry, "chat", None)
    elif reason.startswith("viewer"):
        runner._run_release_in_profile_scope = runner._finalize_session_off_loop = None
        authority = SimpleNamespace(runner=runner, profile_id="default", persistence=db)
        await _run_close_lifecycle(authority, SimpleNamespace(route="chat"), SESSION, "cli",
                                   "new_session" if reason == "viewer-new" else "tui_shutdown")
    elif reason == "dead":
        from gateway.run_turn_runner import TurnRunner
        runner._agent_cache["chat"] = (agent, "old", None, SESSION)
        runner.session_store._is_session_ended_in_db = lambda *a, **kw: True
        ctx = SimpleNamespace(session_key="chat", session_id="replacement", source=None, user_config={},
                              enabled_toolsets=[], interim_assistant_messages_enabled=False)
        turn = TurnRunner(runner, ctx)
        runner._agent_config_signature = lambda *a, **kw: "old"
        runner._idle_compact_after_for_source = lambda *_: 0
        turn._build_fresh_agent = lambda *_: SimpleNamespace()
        _, reused = turn._resolve_turn_agent({"model": "test", "runtime": {}}, "desktop", "", 10, None, {})
        assert not reused
        runner._agent_cache.pop("chat")
    elif reason == "refused":
        runner._async_session_store = SimpleNamespace(_store=runner.session_store,
                                                      retain_refused_turn_for_display=AsyncMock(return_value=True))
        await runner._hmwa_retain_content_policy_refused_turn(SESSION, "chat")
    else:
        from unittest.mock import Mock
        agent._memory_manager = Mock()
        agent._last_activity_ts = 1
        runner._agent_cache_idle_ttl = lambda: 10
        runner._compact_then_release = lambda *_: False
        assert runner._sweep_idle_cached_agents() == 1
    assert "chat" not in runner._agent_cache
    if reason in {"idle", "refused"}:
        second = _agent(db, SESSION)
        summaries.bind(second)
        if not ready:
            assert _restore(second).has_running_pass()
        summaries.finish.set()
        thread.join(5)
        assert "PREPARED" in _compact(second, msgs) and summaries.calls == ["background"]
    else:
        thread.join(5)
        assert not thread.is_alive()
        assert bool(_saved(db)) == (reason in {"viewer", "dead", "auto", "exhausted"} and ready)


@pytest.mark.parametrize("mid_turn_end", [False, True])
def test_eviction_before_the_turn_starts_its_pass(tmp_path, mid_turn_end):
    db = storage_handle(tmp_path)
    seed_session(db, SESSION, "test")
    first, msgs, summaries = _agent(db, SESSION), _messages(30)[1:], _Summaries()
    runner = _make_runner()
    runner._agent_cache["chat"] = (first, "old")
    runner._running_agent_ids = lambda: {id(first)}
    runner._evict_cached_agent("chat", end_session=mid_turn_end)
    summaries.bind(first)
    thread = pc.maybe_prepare(first, msgs, origin="turn-end")
    if mid_turn_end:
        assert thread is None and not summaries.calls
        return
    second = _agent(db, SESSION)
    summaries.bind(second)
    assert _restore(second).has_running_pass()
    summaries.finish.set()
    thread.join(5)
    assert "PREPARED" in _compact(second, msgs) and summaries.calls == ["background"]


def test_the_calls_of_a_compressor_loaded_before_an_update_still_work(tmp_path):
    summaries = _Summaries()
    summaries.finish.set()
    db, first, _msgs, thread = _start(tmp_path, summaries)
    thread.join(5)
    state = first.context_compressor.prepared_compaction
    state.save(first.context_compressor, "chat closed", "chat_closed")
    assert _saved(db), "the session's next agent finds it"
    state.forget(first.context_compressor)
    assert not _saved(db), "/new deletes it"


@pytest.mark.asyncio
async def test_a_delete_finishes_in_a_gateway_that_outlived_an_update(tmp_path, monkeypatch):
    """The first message loads ``session_retirement``, the first delete ``session_mutations``: between
    ``hermes update`` and the restart they can come from different versions."""
    from gateway.session_mutations import retire_live_sessions
    from tests.gateway.test_local_closed_retirement import _create, _owner

    _, authority, db = await _owner(tmp_path, monkeypatch)
    try:
        ids = [_create(authority, request_id).session_id for request_id in ("a", "b")]
        evicted: list[str] = []
        monkeypatch.setattr(authority.runner, "_evict_cached_agent", evicted.append, raising=False)
        monkeypatch.delattr("gateway.session_retirement.evict_deleted_agent")
        retire_live_sessions(authority, ids)
        assert not set(ids) & set(authority.sessions) and len(evicted) == 2
    finally:
        db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("retired", [False, True])
async def test_deleted_chat_cancels_even_without_a_cached_agent(tmp_path, monkeypatch, retired):
    from gateway.session_mutations import retire_live_sessions
    from tests.gateway.test_local_closed_retirement import _close, _create, _owner
    from tests.waiting import async_wait_until

    _, authority, db = await _owner(tmp_path, monkeypatch)
    summaries = _Summaries()
    try:
        ref = _create(authority)
        if retired:
            await _close(authority, ref)
            await async_wait_until(lambda: ref.session_id not in authority.sessions, timeout=10, what="retirement")
        agent = _agent(db, ref.session_id)
        summaries.bind(agent)
        thread = pc.maybe_prepare(agent, _messages(30)[1:], origin="tool-batch")
        assert summaries.started.wait(5)
        agent.release_clients()
        retire_live_sessions(authority, [ref.session_id])
        thread.join(5)
        assert not thread.is_alive()
        assert db.sessions.get_model_config_value(ref.session_id, pc.SAVED_SUMMARY_KEY) is None
    finally:
        summaries.finish.set()
        db.close()

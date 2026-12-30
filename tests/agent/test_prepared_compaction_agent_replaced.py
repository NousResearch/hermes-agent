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


def _start(tmp_path, summaries, *, compacted=False):
    db = storage_handle(tmp_path)
    seed_session(db, SESSION, "test")
    first, msgs = _agent(db, SESSION), _messages(30)[1:]
    if compacted:
        first.context_compressor.compression_count = 1
        first.context_compressor._previous_summary = "earlier summary"
    summaries.bind(first)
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


def _saved(db):
    return db.sessions.get_model_config_value(SESSION, pc.SAVED_SUMMARY_KEY)


def _restore(agent):
    cc = agent.context_compressor
    cc.prepared_compaction.restore(cc)
    return cc.prepared_compaction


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

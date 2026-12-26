"""Rotating compression preserves foreign appends landing during publication without duplicating own flushes.

Regression for the post-admission handoff race: a turn admitted behind an attested in-place
holder A may still append rows after A releases and a rotating successor B begins publishing.
Because ``_publish_rotated_compaction`` excludes only its own flushed row IDs above the lease
watermark inside ``publish_compression_child``'s atomic transaction instead of capping the tail
clone with a pre-flush MAX(id) ceiling, foreign appends landing between summary completion and
atomic parent closure are cloned into the live child, while B's own flushed rows stay in the
parent without duplicating into the child.
"""

import asyncio
import copy
import os
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import agent.conversation_compression as cc
import gateway.run_compression_hold as hold_mod
from agent.context_compressor import _DB_PERSISTED_MARKER
from gateway.run_busy import GatewayBusySessionMixin
from persistence.conversation.messages import ConversationRequest, NewMessage, TranscriptView
from persistence.core.errors import CompressionClosed
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages, seed_session

SID = "rotating-parent"
KEY = "agent:main:telegram:dm:555"
BUDGET = 1.0


class _Clock:
    def __init__(self):
        self.now = 1000.0

    def monotonic(self):
        return self.now


class _SessionStore:
    _lock = threading.Lock()

    def __init__(self):
        self._entries = {KEY: SimpleNamespace(session_id=SID)}

    def _ensure_loaded(self):
        return None


def _runner(store):
    class Runner(GatewayBusySessionMixin):
        persistence = store
        session_store = _SessionStore()

        def _is_session_run_current(self, key, generation):
            return True

        def _hygiene_turn_hold_budget(self):
            return BUDGET

    return Runner()


def _agent(store):
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
        from run_agent import AIAgent

        return AIAgent(api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model",
                       quiet_mode=True, persistence=store, session_id=SID, skip_context_files=True,
                       skip_memory=True)


def test_post_admission_handoff_to_rotating_publish_preserves_all_foreign_appends_without_duplicating_own_flush(
    tmp_path, monkeypatch,
):
    store = open_persistence(profile_scope(home=tmp_path / "hh"))
    writer = open_persistence(profile_scope(home=tmp_path / "hh"))
    try:
        seed_session(store, SID, "telegram")
        seed_messages(store, SID, *[{"role": r, "content": f"h{i}"} for i, r in enumerate(["user", "assistant"] * 4)])
        summarizing, summarize, summarized = threading.Event(), threading.Event(), threading.Event()
        flush_done, publish = threading.Event(), threading.Event()

        def summary(messages, **_kw):
            summarizing.set()
            assert summarize.wait(30), "summarizer gate never opened"
            tail = [{k: v for k, v in copy.deepcopy(m).items() if k not in {_DB_PERSISTED_MARKER, "_row_id"}}
                    for m in messages[-2:]]
            summarized.set()
            return [{"role": "user", "content": "[CONTEXT COMPACTION] SUMMARY"}, *tail]

        agent = _agent(store)
        comp = MagicMock()
        comp.compress.side_effect = summary
        for name, value in dict(compression_count=1, last_prompt_tokens=0, last_completion_tokens=0,
                                _last_summary_error=None, _last_compress_aborted=False,
                                _last_aux_model_failure_model=None, _last_aux_model_failure_error=None).items():
            setattr(comp, name, value)
        agent.context_compressor = comp
        agent._compression_feasibility_checked = True
        agent.compression_in_place = False  # rotate

        # Include one unflushed own message so _publish_rotated_compaction's own pre-publish flush
        # actually writes a row > watermark to the parent — proving it is NOT duplicated in the child.
        loaded = [*conversation(store, SID), {"role": "user", "content": "own-unflushed-turn"}]
        agent._persist_user_message_idx = len(loaded) - 1

        real_flush = agent._flush_messages_to_session_db

        def flush(*args, **kwargs):
            result = real_flush(*args, **kwargs)
            if summarized.is_set():
                flush_done.set()
                assert publish.wait(30), "publication gate never opened"
            return result

        agent._flush_messages_to_session_db = flush

        outcome = {}

        def compress():
            try:
                agent._compress_context(loaded, "sys", approx_tokens=120_000)
            except BaseException as exc:
                outcome["error"] = exc

        worker = threading.Thread(target=compress, daemon=True)
        clock = _Clock()
        monkeypatch.setattr(hold_mod, "time", clock)

        def append(role, content):
            bound = store.lineage.tip(SID)
            try:
                writer.messages.append(bound, NewMessage.from_live({"role": role, "content": content}))
            except CompressionClosed:
                writer.messages.append(writer.lineage.tip(bound), NewMessage.from_live({"role": role, "content": content}))

        async def scenario():
            runner = _runner(store)
            # Holder A holds durable, watermarked in-place lease; full budget observed -> immediate admission.
            a = cc._CompressionLease(SimpleNamespace(), db=store, sid=SID, ttl=300, refresh_interval=None,
                                     commit_fence=None, lifecycle=MagicMock(), store=store)
            a.holder = cc._compression_lock_holder(object())
            claim, _ = cc._resolve_lock_api(store, store)
            assert cc._try_acquire_durable_lock(a, claim, None)
            a.attest_in_place_fenced()
            assert hold_mod.is_in_place_fenced(a.holder)
            hold_mod.note_turn_hold_observed(runner, KEY, a.holder, clock.now, clock.now + BUDGET)
            clock.now += BUDGET
            assert await hold_mod.hold_for_inflight_compression(runner, KEY, 1)
            # A releases after admission; rotating successor B claims and summarizes.
            a.release_holder_only()
            worker.start()
            assert await asyncio.to_thread(summarizing.wait, 30), outcome
            append("user", "foreign-before-flush")
            summarize.set()
            assert await asyncio.to_thread(flush_done.wait, 30), outcome
            # Foreign append lands AFTER B's pre-publish flush and BEFORE atomic publish closes parent.
            append("assistant", "foreign-after-flush")
            publish.set()
            await asyncio.to_thread(worker.join, 30)

        asyncio.run(scenario())

        assert not worker.is_alive() and "error" not in outcome, outcome
        child = store.lineage.tip(SID)
        assert child != SID, "compression did not rotate"
        live = [m.get("content") for m in conversation(store, child)]
        parent = [m.get("content") for m in conversation(store, SID, ConversationRequest(view=TranscriptView.ALL))]
        assert live.count("foreign-before-flush") == 1, live
        assert live.count("foreign-after-flush") == 1, f"post-flush foreign append stranded; live={live}, parent={parent}"
        assert live.count("own-unflushed-turn") == 1, f"own flushed row duplicated in child; live={live}"
        assert "own-unflushed-turn" in parent, parent
    finally:
        writer.close()
        store.close()


def test_unacknowledged_committed_flush_preserves_competing_appends_without_duplicating_own_row(tmp_path):
    """If the pre-publish flush commits own rows (verbatim, persist-override clean!=enriched, and
    summarized-away) then raises before stamping _row_id, competing foreign user+assistant appends
    still reach the child and no own row is duplicated or resurrected."""
    store = open_persistence(profile_scope(home=tmp_path / "hh"))
    writer = open_persistence(profile_scope(home=tmp_path / "hh"))
    try:
        seed_session(store, SID, "telegram")
        seed_messages(store, SID, *[{"role": r, "content": f"h{i}"} for i, r in enumerate(["user", "assistant"] * 4)])
        agent = _agent(store)
        comp = MagicMock()
        comp.compress.side_effect = lambda msgs, **_kw: [
            {"role": "user", "content": "[CONTEXT COMPACTION] SUMMARY"},
            # Carry only the last message (own-override-enriched); own-summarized-unflushed is summarized away.
            *[{k: v for k, v in copy.deepcopy(m).items() if k not in {_DB_PERSISTED_MARKER, "_row_id"}} for m in msgs[-1:]],
        ]
        for name, value in dict(compression_count=1, last_prompt_tokens=0, last_completion_tokens=0,
                                _last_summary_error=None, _last_compress_aborted=False,
                                _last_aux_model_failure_model=None, _last_aux_model_failure_error=None).items():
            setattr(comp, name, value)
        agent.context_compressor = comp
        agent._compression_feasibility_checked = True
        agent.compression_in_place = False
        loaded = [
            *conversation(store, SID),
            {"role": "user", "content": "own-summarized-unflushed"},
            {"role": "user", "content": "own-override-enriched"},
        ]
        agent._persist_user_message_idx = len(loaded) - 2

        def commit_then_raise(messages, conversation_history=None):
            # Commit summarized row verbatim + override row with clean DB content (different from enriched handoff),
            # carrying the pre-minted message_uids, without stamping _row_id; then competing user+assistant land.
            store.messages.append(SID, NewMessage.from_live(messages[-2]))
            clean_override = dict(messages[-1], content="own-override-clean")
            store.messages.append(SID, NewMessage.from_live(clean_override))
            writer.messages.append(SID, NewMessage.from_live({"role": "user", "content": "competing-new-user"}))
            writer.messages.append(SID, NewMessage.from_live({"role": "assistant", "content": "competing-new-answer"}))
            raise RuntimeError("lost acknowledgement after commit")

        agent._flush_messages_to_session_db = commit_then_raise
        agent._compress_context(loaded, "sys", approx_tokens=120_000)

        child = store.lineage.tip(SID)
        assert child != SID
        live = [m.get("content") for m in conversation(store, child)]
        assert live.count("own-override-enriched") == 1, f"handoff missing; live={live}"
        assert "own-override-clean" not in live, f"persist-override own row duplicated; live={live}"
        assert "own-summarized-unflushed" not in live, f"summarized own row resurrected; live={live}"
        assert live.count("competing-new-user") == 1, f"competing user stranded; live={live}"
        assert live.count("competing-new-answer") == 1, f"competing assistant stranded; live={live}"
    finally:
        writer.close()
        store.close()


def test_old_owner_without_capability_uses_legacy_ceiling_payload_and_refuses_downgraded_replay(tmp_path):
    """Mixed-version skew: a worker on an older owner omits excluded_tail_ids/uids and refuses replaying a
    journaled publication with exclusions after downgrade to an older owner."""
    import json
    import pytest
    from agent.compaction.conversation_compression_archive import rotation_tail_terms
    from agent.runtime_session_store import RuntimeSessionStore, WorkerPersistenceError

    terms = rotation_tail_terms(
        [{"role": "user", "_row_id": 12}], [],
        watermark=10, pre_flush_ceiling=11, supports_exclusions=False,
    )
    assert terms == {"watermark": 10, "watermark_ceiling": 11}
    assert "excluded_tail_ids" not in terms and "excluded_tail_uids" not in terms

    # Journal a pending compression.publish with excluded_tail_ids/uids, then reopen under an older owner.
    scope = {"epoch": 1, "execution_id": "exec-1", "generation": 1, "session_id": "s-1"}
    outbox_dir = tmp_path / "outbox"
    outbox_dir.mkdir()
    (outbox_dir / "pending.json").write_text(json.dumps({
        "scope": scope,
        "next_sequence": 2,
        "pending": [{
            "sequence": 1,
            "operation": "compression.publish",
            "payload": {"child_session_id": "s-2", "excluded_tail_ids": [], "excluded_tail_uids": ["u-1"]},
        }],
    }))
    rpc_calls = []

    def fake_rpc(method, params):
        rpc_calls.append((method, params))
        return {}

    with pytest.raises(WorkerPersistenceError, match="unsupported_producer"):
        RuntimeSessionStore(fake_rpc, scope, outbox_dir, adopted={"dispatch_receipts": True})
    assert rpc_calls == [], f"must not send unsupported payload to old owner: {rpc_calls}"


def test_managed_worker_publish_forwards_excluded_tail_ids_and_uids(tmp_path):
    """Managed-worker rotation on a capable owner forwards both excluded_tail_ids and excluded_tail_uids."""
    from agent.compaction.conversation_compression_archive import rotation_tail_terms
    from agent.runtime_session_store import RuntimeSessionStore

    scope = {"epoch": 1, "execution_id": "exec-2", "generation": 1, "session_id": "s-1"}
    outbox_dir = tmp_path / "worker-outbox"
    rpc_calls = []

    def fake_rpc(method, **params):
        rpc_calls.append((method, params))
        return {"value": None, "annotations": [{}], "worker_assignment": {"parent": "s-1", "session_id": "s-2"}}

    worker_store = RuntimeSessionStore(
        fake_rpc, scope, outbox_dir,
        adopted={"dispatch_receipts": True, "publish_excluded_tail_ids": True},
    )
    terms = rotation_tail_terms(
        [{"role": "user", "_row_id": 12}], [],
        watermark=10, pre_flush_ceiling=None, excluded_tail_uids=("uid-unflushed",),
        supports_exclusions=True,
    )
    worker_store.publish_compression_child(
        parent_session_id="s-1", child_session_id="s-2", source="telegram",
        messages=[{"role": "user", "content": "SUMMARY"}],
        compression_lock_holder="holder-1", **terms,
    )
    assert len(rpc_calls) == 1
    payload = rpc_calls[0][1]["payload"]
    assert payload["excluded_tail_ids"] == [12]
    assert payload["excluded_tail_uids"] == ["uid-unflushed"]


def test_rotation_tail_exclusions_parity_property():
    """Adversarial Hypothesis oracle: random interleavings of own carried/override/summarized rows
    (acknowledged, lost-ACK, or rolled back) and competing foreign rows produce identical child
    transcripts on SQLite and in-memory reference, preserving every foreign row with zero duplicates."""
    from hypothesis import given, settings, strategies as st
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.sessions import NewSession
    from tests.contracts.conftest import _BACKEND_FACTORIES as BACKEND_FACTORIES, _SCOPES as SCOPES

    event_st = st.sampled_from(["own_carried", "own_override", "own_summarized", "foreign_u", "foreign_a"])

    @settings(max_examples=30, deadline=None)
    @given(
        events=st.lists(event_st, min_size=1, max_size=7, unique=True),
        flush_mode=st.sampled_from(["acked", "lost_ack", "rollback"]),
    )
    def _check(events, flush_mode):
        outcomes = {}
        for name in sorted(BACKEND_FACTORIES):
            with BACKEND_FACTORIES[name]() as backend:
                store = backend.open(SCOPES[0])
                store.sessions.create(NewSession(session_id="p", source="cli"))
                store.messages.append("p", NewMessage(role="user", content="base"))
                wm = store.messages.active_watermark("p").last_active
                own_ids, own_uids, foreign_expected = [], [], []
                for idx, ev in enumerate(events):
                    uid = f"uid-{ev}-{idx}"
                    if ev.startswith("own_"):
                        own_uids.append(uid)
                        if flush_mode != "rollback":
                            stored_text = "clean-override" if ev == "own_override" else ev
                            rid = store.messages.append("p", NewMessage(role="user", content=stored_text, message_uid=uid))
                            if flush_mode == "acked":
                                own_ids.append(rid)
                    else:
                        role = "user" if ev == "foreign_u" else "assistant"
                        store.messages.append("p", NewMessage(role=role, content=ev, message_uid=uid))
                        foreign_expected.append(ev)
                handoff = [NewMessage(role="user", content="SUMMARY")]
                if "own_carried" in events:
                    handoff.append(NewMessage(role="user", content="own_carried"))
                if "own_override" in events:
                    handoff.append(NewMessage(role="user", content="enriched-override"))
                store.lineage.publish_compression_child(
                    "p", CompressionChild(session_id="c", source="cli"), handoff,
                    require_compression_lease=False, watermark=wm, watermark_ceiling=None,
                    excluded_tail_ids=tuple(own_ids), excluded_tail_uids=tuple(own_uids),
                )
                live = [m.content for m in store.messages.read_conversation("c")]
                outcomes[name] = live
                for f in foreign_expected:
                    assert live.count(f) == 1
                assert "clean-override" not in live
                assert "own_summarized" not in live
                if "own_carried" in events:
                    assert live.count("own_carried") == 1
        assert outcomes["sqlite"] == outcomes["in_memory"]

    _check()

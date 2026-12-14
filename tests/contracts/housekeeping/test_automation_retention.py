"""Content guards for automation retention, including the resumed-source regression (#110589)."""

from __future__ import annotations

import logging
import time

import pytest

from persistence import SessionId
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from session_retention import run_auto_prune_and_vacuum
from tests.contracts._scopes import MEDIA_ROOT

_DAY = 86400.0


class _Admin:
    """Minimal physical admin handle for VACUUM trigger checks."""

    def __init__(self, *, ratio: float = 0.5):
        self.ratio = ratio
        self.calls: list[str] = []

    def try_acquire_auto_maintenance_lock(self):
        self.calls.append("acquire")
        return "lock-1"

    def release_auto_maintenance_lock(self, _handle):
        self.calls.append("release")

    def freelist_ratio(self):
        self.calls.append("freelist_ratio")
        return self.ratio

    def vacuum_blockers(self):
        self.calls.append("vacuum_blockers")
        return ()

    def vacuum(self):
        self.calls.append("vacuum")
        return 0


def seed(store, sid, source="cron", *, days=60, users=(0,), ended=True, end_reason=None,
         parent=None, pinned=0, user_flags=None):
    start = float(int(time.time())) - days * _DAY
    flags = user_flags or {}
    messages = [
        {"role": "user", "content": "synthetic prompt", "timestamp": start + offset, **flags}
        for offset in users
    ]
    messages.append({"role": "assistant", "content": "synthetic result", "timestamp": start + 90})
    if ended and end_reason is None:
        end_reason = "cron_complete" if source == "cron" else "done"
    payload = {
        "id": sid, "source": source, "started_at": start,
        "ended_at": start + 100 if ended else None,
        "end_reason": end_reason if ended else None,
        "parent_session_id": parent, "pinned": pinned, "model": "model-a",
        "messages": messages,
    }
    assert store.maintenance.import_sessions([payload]).ok
    return start


def sweep(store, scope, raw=None, admin=None, **kwargs):
    return run_auto_prune_and_vacuum(
        store, admin, store_home=scope.profile_dir, media_root=MEDIA_ROOT,
        source_retention_days=raw if raw is not None else {"cron": 30, "subagent": 30},
        global_prune=False, min_interval_hours=0, vacuum=admin is not None, **kwargs,
    )


def test_source_only_retention_leaves_human_sources_and_recent_automation(backend, scope_a):
    store = backend.open(scope_a)
    for source in ("cron", "kanban", "subagent", "telegram", "cli", "desktop"):
        seed(store, source, source, days=200)
    seed(store, "recent", days=10)
    result = sweep(store, scope_a, {"cron": 30, "kanban": 30, "subagent": 30})
    assert result["pruned"] == 3
    assert all(store.sessions.get(SessionId(s)) is None for s in ("cron", "kanban", "subagent"))
    assert all(store.sessions.get(SessionId(s)) is not None for s in ("telegram", "cli", "desktop", "recent"))


def test_human_keys_warn_once_and_never_delete(backend, scope_a, caplog):
    store = backend.open(scope_a)
    sources = ("cli", "telegram", "api_server", "recovered")
    for source in sources:
        seed(store, source, source)
    with caplog.at_level(logging.WARNING, logger="hermes_state"):
        result = sweep(store, scope_a, dict.fromkeys(sources, 1))
    assert result["pruned"] == result["closed"] == 0
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == len(sources)
    for source in sources:
        assert store.sessions.get(SessionId(source)) is not None
        assert sum(repr(source) in line and "human history is never pruned" in line for line in warnings) == 1


@pytest.mark.parametrize("source", ["cron", "subagent"])
def test_real_resume_loader_preserves_human_continuation(backend, scope_a, source):
    """Resume via lineage target + upsert preserves source/started_at; late follow-up keeps the row."""
    store = backend.open(scope_a)
    start = seed(store, "continued", source, days=61)
    seed(store, "automation", source, days=61)
    resumed = store.lineage.resolve_resume_target(SessionId("continued"))
    assert resumed == SessionId("continued")
    assert store.messages.read_conversation(resumed)
    store.sessions.create(NewSession(resumed, "cli"))
    row = store.sessions.get(resumed)
    assert row.source == source
    assert row.started_at == pytest.approx(start)
    store.messages.append(resumed, NewMessage(role="user", content="synthetic human follow-up", timestamp=start + _DAY))
    store.sessions.end(resumed, "done")
    result = sweep(store, scope_a)
    assert result["pruned"] == 1
    assert store.sessions.get(SessionId("automation")) is None
    assert store.sessions.get(resumed) is not None
    assert store.messages.read_conversation(resumed)[-1].content == "synthetic human follow-up"


@pytest.mark.parametrize("offsets,keep", [((31,), True), ((0, 20), True), ((30,), False), ((), False)])
def test_counts_all_user_rows_and_keeps_late_first_input(backend, scope_a, offsets, keep):
    store = backend.open(scope_a)
    # Compaction/inactive markers must not hide user evidence from the guard.
    seed(store, "candidate", users=offsets, user_flags={"active": 0, "compacted": 1, "_compressed_summary": 1})
    result = sweep(store, scope_a)
    assert (store.sessions.get(SessionId("candidate")) is not None) is keep
    assert result["pruned"] == int(not keep)


@pytest.mark.parametrize("human_segment", ["root", "tip"])
def test_every_compression_segment_must_be_automation_only(backend, scope_a, human_segment):
    store = backend.open(scope_a)
    root_users = (0, _DAY) if human_segment == "root" else (0,)
    tip_users = (0, _DAY) if human_segment == "tip" else (0,)
    seed(store, "root", users=root_users, ended=True, end_reason="compression")
    seed(store, "tip", parent="root", users=tip_users)
    assert sweep(store, scope_a)["pruned"] == 0
    assert store.lineage.lineage(SessionId("root")) == (SessionId("root"), SessionId("tip"))


def test_pinned_lineage_and_live_turn_are_kept(backend, scope_a):
    store = backend.open(scope_a)
    seed(store, "pinned", ended=True, end_reason="compression", pinned=1)
    seed(store, "tip", parent="pinned")
    seed(store, "live", ended=False)
    assert store.coordination.try_acquire_turn_lease(
        session_id=SessionId("live"), holder="fixture-holder", ttl_seconds=300,
    )
    assert sweep(store, scope_a)["pruned"] == 0
    assert store.sessions.get(SessionId("pinned")) is not None
    assert store.sessions.get(SessionId("tip")) is not None
    assert store.sessions.get(SessionId("live")).ended_at is None


def test_source_sweep_closes_then_waits_a_full_window(backend, scope_a, monkeypatch):
    store = backend.open(scope_a)
    seed(store, "orphan", ended=False)
    seed(store, "cli-open", "cli", days=200, ended=False)
    first = sweep(store, scope_a)
    assert first["closed"] == 1 and first["pruned"] == 0
    assert store.sessions.get(SessionId("orphan")).end_reason == "startup_orphan_reap"
    assert store.sessions.get(SessionId("cli-open")).ended_at is None
    assert sweep(store, scope_a)["pruned"] == 0
    future = time.time() + 31 * _DAY
    monkeypatch.setattr(time, "time", lambda: future)
    assert sweep(store, scope_a)["pruned"] == 1
    assert store.sessions.get(SessionId("orphan")) is None
    assert store.sessions.get(SessionId("cli-open")).ended_at is None


def test_deleting_subagent_never_touches_human_parent(backend, scope_a):
    store = backend.open(scope_a)
    seed(store, "parent", "telegram", days=200, users=(0, 60))
    seed(store, "child", "subagent", parent="parent")
    before = (
        store.sessions.get(SessionId("parent")),
        store.messages.read_conversation(SessionId("parent")),
    )
    assert sweep(store, scope_a)["pruned"] == 1
    assert store.sessions.get(SessionId("child")) is None
    assert (
        store.sessions.get(SessionId("parent")),
        store.messages.read_conversation(SessionId("parent")),
    ) == before


def test_source_only_deletions_reach_vacuum_and_log(backend, scope_a, caplog):
    store = backend.open(scope_a)
    seed(store, "old")
    admin = _Admin(ratio=0.5)
    with caplog.at_level(logging.INFO, logger="hermes_state"):
        result = sweep(store, scope_a, {"cron": 30}, admin=admin)
    assert result["pruned"] == 1 and result["vacuumed"]
    assert "vacuum" in admin.calls
    assert "pruned 1 session(s)" in caplog.text and "cron" in caplog.text


@pytest.mark.parametrize("raw", [None, {}])
def test_empty_source_map_keeps_global_prune_and_sweep_behavior(backend, scope_a, raw):
    store = backend.open(scope_a)
    seed(store, "old", "telegram", days=200)
    seed(store, "young", "cron", days=60)
    seed(store, "orphan", "cli", days=200, ended=False)
    options = {} if raw is None else {"source_retention_days": raw}
    result = run_auto_prune_and_vacuum(
        store, None, store_home=scope_a.profile_dir, media_root=MEDIA_ROOT,
        retention_days=90, min_interval_hours=0, vacuum=False, **options,
    )
    assert result == {"skipped": False, "pruned": 1, "reaped_open_empty": 0, "closed": 1, "vacuumed": False}
    assert store.sessions.get(SessionId("old")) is None
    assert store.sessions.get(SessionId("young")) is not None
    assert store.sessions.get(SessionId("orphan")).end_reason == "startup_orphan_reap"


def test_default_manual_prune_is_unchanged(backend, scope_a):
    store = backend.open(scope_a)
    seed(store, "human-in-cron", users=(0, _DAY))
    assert store.maintenance.prune_sessions(older_than_days=30, source="cron", media_root=MEDIA_ROOT).count == 1


@pytest.mark.parametrize("reason", ["cli_close", "agent_close", None])
def test_cron_not_ended_by_scheduler_is_kept(backend, scope_a, reason):
    store = backend.open(scope_a)
    start = float(int(time.time())) - 60 * _DAY
    assert store.maintenance.import_sessions([{
        "id": "legacy", "source": "cron", "started_at": start, "ended_at": start + 100,
        "end_reason": reason, "model": "model-a",
        "messages": [
            {"role": "user", "content": "synthetic prompt", "timestamp": start},
            {"role": "assistant", "content": "synthetic result", "timestamp": start + 90},
        ],
    }]).ok
    assert sweep(store, scope_a)["pruned"] == 0


@pytest.mark.parametrize("source", ["cron", "subagent", "kanban"])
def test_first_user_after_thirty_seconds_is_kept(backend, scope_a, source):
    store = backend.open(scope_a)
    seed(store, "legacy", source, users=(31,))
    assert sweep(store, scope_a, {source: 30})["pruned"] == 0


def test_original_stop_condition_proof_is_kept(backend, scope_a):
    """Resume via real lineage target + upsert preserves late follow-up's relative timestamp."""
    store = backend.open(scope_a)
    old = float(int(time.time())) - 60 * _DAY
    for source in ("cron", "subagent"):
        assert store.maintenance.import_sessions([{
            "id": source, "source": source, "started_at": old, "ended_at": old + 10,
            "end_reason": "done", "model": "model-a",
            "messages": [{"role": "assistant", "content": "synthetic automation output", "timestamp": old + 5}],
        }]).ok
        resumed = store.lineage.resolve_resume_target(SessionId(source))
        store.sessions.create(NewSession(resumed, "cli"))
        store.messages.append(resumed, NewMessage(role="user", content="synthetic human follow-up", timestamp=old + _DAY))
        store.sessions.end(resumed, "done")
    assert sweep(store, scope_a)["pruned"] == 0
    for source in ("cron", "subagent"):
        assert store.messages.read_conversation(SessionId(source))[-1].content == "synthetic human follow-up"


@pytest.mark.parametrize("tip_reason,pruned", [("cron_complete", 2), ("cli_close", 0)])
def test_compressed_cron_lineage_depends_on_tip_end_reason(backend, scope_a, tip_reason, pruned):
    store = backend.open(scope_a)
    seed(store, "root", ended=True, end_reason="compression")
    seed(store, "tip", parent="root", ended=True, end_reason=tip_reason)
    assert sweep(store, scope_a, {"cron": 30})["pruned"] == pruned
    assert (store.sessions.get(SessionId("root")) is None) is bool(pruned)
    assert (store.sessions.get(SessionId("tip")) is None) is bool(pruned)


@pytest.mark.parametrize("source,reason", [
    ("subagent", "agent_close"), ("cron", "cli_close"),
    ("cron", "cron_complete"), ("cron", "cron_incomplete_no_output"),
    ("cron", "startup_orphan_reap"),
])
@pytest.mark.parametrize("offset", [20, 31])
def test_limit_single_early_message_into_empty_row_is_indistinguishable(backend, scope_a, monkeypatch, source, reason, offset):
    store = backend.open(scope_a)
    now = float(int(time.time()))
    start = now - 60 * _DAY
    assert store.maintenance.import_sessions([{
        "id": "empty", "source": source, "started_at": start, "ended_at": None,
        "end_reason": None, "model": "model-a", "messages": [],
    }]).ok
    resumed = store.lineage.resolve_resume_target(SessionId("empty"))
    assert resumed == SessionId("empty") and store.messages.read_conversation(resumed) == ()
    store.sessions.create(NewSession(resumed, "cli"))
    row = store.sessions.get(resumed)
    assert row.source == source
    assert row.started_at == pytest.approx(start)
    store.messages.append(resumed, NewMessage(role="user", content="synthetic human input", timestamp=start + offset))
    store.sessions.end(resumed, reason)
    # Advance the clock past one full retention window so ended_at stamped by end() also clears the orphan-reap cutoff.
    monkeypatch.setattr(time, "time", lambda: now + 31 * _DAY)
    deleted = offset <= 30 and reason != "cli_close"
    assert sweep(store, scope_a, {source: 30})["pruned"] == int(deleted)
    assert (store.sessions.get(resumed) is None) is deleted

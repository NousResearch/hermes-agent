"""``session_retention``: the work after a delete, prune or archive commits, and the automatic archive and prune passes, over the reference backend.

The cases pin the hook payload, the order hook, media collection, transcript-file removal, the result dicts and the warnings.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import pytest

import session_retention
from hermes_constants import get_hermes_home
from persistence import SessionId
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession, SessionLineageKind
from persistence.housekeeping.maintenance import PruneCriteria
from tests.contracts._scopes import MEDIA_ROOT

NOW = time.time()
DAY = 86400.0
SPILLOVER_PREFIX = "gateway.spillover.retired.v1."


def _payload(sid, started, ended=None, end_reason=None, parent=None, source="cli"):
    return {"id": sid, "source": source, "started_at": started, "ended_at": ended, "end_reason": end_reason, "model": "model-a",
            "parent_session_id": parent, "messages": [{"role": "user", "content": "hello", "timestamp": started},
                                                      {"role": "assistant", "content": "hi", "timestamp": started + 1}]}


def _seed(store, *payloads):
    assert store.maintenance.import_sessions(list(payloads)).ok


def _cron_open(sid, started):
    """An open (never-ended), empty cron row: the shape a dead fire's process leaves behind."""
    return {"id": sid, "source": "cron", "started_at": started, "ended_at": None, "end_reason": None,
            "model": "model-a", "messages": []}


def _transcript_files(sessions_dir: Path, sid: str) -> None:
    sessions_dir.mkdir(parents=True, exist_ok=True)
    for name in (f"{sid}.json", f"{sid}.jsonl", f"session_{sid}.json", f"request_dump_{sid}_1.json"):
        (sessions_dir / name).write_text("{}")


def _files(sessions_dir: Path) -> list[str]:
    return sorted(p.name for p in sessions_dir.iterdir()) if sessions_dir.is_dir() else []


@pytest.fixture
def sessions_dir(tmp_path):
    return tmp_path / "sessions"


@pytest.fixture
def events(monkeypatch, sessions_dir):
    """The hook dispatches and media collections in call order, each with the transcript files present at that moment."""
    seen: list = []

    def hook(name, **payload):
        seen.append(["hook", name, payload, str(get_hermes_home()), _files(sessions_dir)])

    monkeypatch.setattr("hermes_cli.lifecycle.invoke_hook", hook)
    monkeypatch.setattr(session_retention, "collect_retired_media", lambda store, home: seen.append(["collect", _files(sessions_dir)]))
    return seen


class _Admin:
    """A physical admin handle recording its calls; ``lock=None`` answers as a lock held elsewhere."""

    def __init__(self, *, ratio=0.0, blockers=(), lock="lock-1", vacuum_error=None):
        self.ratio, self.blockers, self.lock, self.vacuum_error = ratio, tuple(blockers), lock, vacuum_error
        self.calls: list = []

    def try_acquire_auto_maintenance_lock(self):
        self.calls.append("acquire")
        return self.lock

    def release_auto_maintenance_lock(self, handle):
        self.calls.append(("release", handle))

    def freelist_ratio(self):
        self.calls.append("freelist_ratio")
        return self.ratio

    def vacuum_blockers(self):
        self.calls.append("vacuum_blockers")
        return self.blockers

    def vacuum(self):
        self.calls.append("vacuum")
        if self.vacuum_error:
            raise self.vacuum_error
        return 0


def _messages(caplog, *, debug=False):
    return [(r.levelname, r.getMessage()) for r in caplog.records if r.name == "hermes_state" and (debug or r.levelname != "DEBUG")]


# ── after_sessions_removed and emit_session_deleted ─────────────────────────


def test_delete_runs_hook_then_media_collection_then_transcript_removal(backend, scope_a, sessions_dir, events):
    store = backend.open(scope_a)
    _seed(store, _payload("s-del", NOW), _payload("s-other", NOW))
    _transcript_files(sessions_dir, "s-del")
    _transcript_files(sessions_dir, "s-other")
    removed = store.sessions.delete(SessionId("s-del"), media_root=MEDIA_ROOT)
    session_retention.after_sessions_removed(store, scope_a.profile_dir, removed, reason="delete", primary="s-del", sessions_dir=sessions_dir)
    every_file = ["request_dump_s-del_1.json", "request_dump_s-other_1.json", "s-del.json", "s-del.jsonl", "s-other.json", "s-other.jsonl",
                  "session_s-del.json", "session_s-other.json"]
    # CONTRACT: the hook names the requested session, runs under the store's own profile home, and both it and the media collection see the transcript files still present.
    assert events == [
        ["hook", "on_session_delete", {"session_id": "s-del", "reason": "delete", "profile": "profile-a", "sessions_dir": str(sessions_dir)},
         str(scope_a.profile_dir), every_file],
        ["collect", every_file],
    ]
    # CONTRACT: every file of the removed session goes afterwards; other sessions' files stay.
    assert _files(sessions_dir) == ["request_dump_s-other_1.json", "s-other.json", "s-other.jsonl", "session_s-other.json"]


def test_nothing_removed_still_collects_media(backend, scope_a, sessions_dir, events):
    store = backend.open(scope_a)
    _transcript_files(sessions_dir, "nope")
    removed = store.sessions.delete(SessionId("nope"), media_root=MEDIA_ROOT)
    session_retention.after_sessions_removed(store, scope_a.profile_dir, removed, reason="delete", primary="nope", sessions_dir=sessions_dir)
    # CONTRACT: no hook without a removed id, the collection runs anyway, no file is touched.
    assert removed == ()
    assert events == [["collect", ["nope.json", "nope.jsonl", "request_dump_nope_1.json", "session_nope.json"]]]
    assert len(_files(sessions_dir)) == 4


def test_prune_payload_carries_every_removed_id(backend, scope_a, sessions_dir, events):
    store = backend.open(scope_a)
    _seed(store, _payload("s-p1", NOW - 100 * DAY, NOW - 100 * DAY, "done"), _payload("s-p2", NOW - 100 * DAY, NOW - 100 * DAY, "done"))
    _transcript_files(sessions_dir, "s-p1")
    outcome = store.maintenance.prune_sessions(older_than_days=30, media_root=MEDIA_ROOT)
    session_retention.after_sessions_removed(store, scope_a.profile_dir, outcome.deleted_ids, reason="prune", sessions_dir=sessions_dir)
    files = ["request_dump_s-p1_1.json", "s-p1.json", "s-p1.jsonl", "session_s-p1.json"]
    # CONTRACT: without a primary the first sorted id stands in, and ``deleted_ids`` lists them all.
    assert outcome.count == 2
    assert events == [
        ["hook", "on_session_delete", {"session_id": "s-p1", "reason": "prune", "profile": "profile-a", "deleted_ids": ["s-p1", "s-p2"],
                                       "sessions_dir": str(sessions_dir)}, str(scope_a.profile_dir), files],
        ["collect", files],
    ]
    assert _files(sessions_dir) == []


def test_a_failing_hook_never_breaks_the_delete(monkeypatch, caplog, scope_a):
    def boom(name, **payload):
        raise RuntimeError("hook boom")

    monkeypatch.setattr("hermes_cli.lifecycle.invoke_hook", boom)
    caplog.set_level(logging.DEBUG, logger="hermes_state")
    session_retention.emit_session_deleted(scope_a.profile_dir, ["s-j"], reason="delete", primary="s-j")
    # CONTRACT: the dispatch fails open with one warning.
    assert _messages(caplog) == [("WARNING", "on_session_delete dispatch failed")]


# ── archive_sessions ──────────────────────────────────────────────────────────


def test_archive_sessions_archives_matching_tips_and_notifies_each(backend, scope_a, events):
    store = backend.open(scope_a)
    _seed(store, _payload("s-e1", NOW - 10 * DAY, NOW - 10 * DAY, "done"), _payload("s-e2", NOW - 9 * DAY, NOW - 9 * DAY, "done"),
          _payload("s-e3", NOW, NOW, "done"), _payload("s-e4", NOW - 10 * DAY, NOW - 10 * DAY, "done", source="tui"))
    # CONTRACT: the count of matches; one archive notification per newly hidden lineage, primary the matched tip.
    assert session_retention.archive_sessions(store, scope_a.profile_dir, 5, "cli") == 2
    assert events == [
        ["hook", "on_session_delete", {"session_id": sid, "reason": "archive", "profile": "profile-a"}, str(scope_a.profile_dir), []]
        for sid in ("s-e1", "s-e2")
    ]
    events.clear()
    # CONTRACT: idempotent: archived rows no longer match, nothing is notified.
    assert session_retention.archive_sessions(store, scope_a.profile_dir, 5, "cli") == 0
    assert events == []
    assert {sid: store.maintenance.export_session(SessionId(sid)).session.archived for sid in ("s-e1", "s-e2", "s-e3", "s-e4")} == {
        "s-e1": 1, "s-e2": 1, "s-e3": 0, "s-e4": 0}
    # CONTRACT: an explicit archived filter is kept; archiving an archived row again notifies nobody.
    assert session_retention.archive_sessions(store, scope_a.profile_dir, 5, "cli", criteria=PruneCriteria(archived=True)) == 2
    assert events == []


# ── run_auto_archive ──────────────────────────────────────────────────────────


def test_run_auto_archive_gates_on_the_interval_and_never_raises(backend, scope_a, caplog, monkeypatch, events):
    store = backend.open(scope_a)
    _seed(store, _payload("s-idle", NOW - 10 * DAY, NOW - 10 * DAY, "done"), _payload("s-fresh", NOW))
    caplog.set_level(logging.DEBUG, logger="hermes_state")
    # CONTRACT: the result dicts: a run, a gated rerun, a rerun past a corrupt stamp.
    assert session_retention.run_auto_archive(store, idle_days=3) == {"skipped": False, "archived": 1}
    assert float(store.state_meta.get("last_auto_archive")) >= NOW
    assert session_retention.run_auto_archive(store, idle_days=3) == {"skipped": True, "archived": 0}
    store.state_meta.set("last_auto_archive", "garbage")
    assert session_retention.run_auto_archive(store, idle_days=3) == {"skipped": False, "archived": 0}
    rows = {sid: store.maintenance.export_session(SessionId(sid)).session for sid in ("s-idle", "s-fresh")}
    # CONTRACT: only the idle lineage is hidden, stamped as the sweep's.
    assert {sid: row.archived for sid, row in rows.items()} == {"s-idle": 1, "s-fresh": 0}
    assert rows["s-idle"].auto_archived == 1
    store.state_meta.set("last_auto_archive", "")

    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(store.maintenance, "list_idle_archive_candidates", boom)
    # CONTRACT: a failure is reported in the dict, never raised, and leaves the stamp alone.
    assert session_retention.run_auto_archive(store, idle_days=3) == {"skipped": False, "archived": 0, "error": "boom"}
    assert store.state_meta.get("last_auto_archive") == ""
    assert _messages(caplog, debug=True) == [("INFO", "state.db auto-archive: archived 1 session(s) idle >= 3 days"),
                                             ("WARNING", "state.db auto-archive failed: boom")]
    # CONTRACT: the idle sweep notifies no plugin.
    assert events == []


# ── run_suppressed_cron_reap ──────────────────────────────────────────────────


def test_run_suppressed_cron_reap_cleans_up_before_stamping_and_survives_stamp_failure(
    backend, scope_a, sessions_dir, monkeypatch, caplog,
):
    store = backend.open(scope_a)
    real_set = store.state_meta.set
    events: list = []
    fail_stamp = False

    def record_cleanup(_store, _home, removed_ids, *, reason, sessions_dir=None, **_kw):
        assert reason == "prune" and sessions_dir is not None
        events.append(("cleanup", tuple(removed_ids)))

    def record_set(key, value):
        events.append(("set", key))
        if fail_stamp and key == "last_suppressed_cron_reap":
            raise RuntimeError("stamp boom")
        return real_set(key, value)

    monkeypatch.setattr(session_retention, "after_sessions_removed", record_cleanup)
    monkeypatch.setattr(store.state_meta, "set", record_set)
    monkeypatch.setattr(store.maintenance, "prune_suppressed_cron_sessions", lambda **_kw: (SessionId("s-1"),))
    caplog.set_level(logging.WARNING, logger="hermes_state")

    assert session_retention.run_suppressed_cron_reap(
        store, store_home=scope_a.profile_dir, media_root=MEDIA_ROOT, sessions_dir=sessions_dir,
    ) == (SessionId("s-1"),)
    # CONTRACT: cleanup runs before the throttle stamp so a failed stamp cannot strand deleted rows' files.
    assert events == [("cleanup", (SessionId("s-1"),)), ("set", "last_suppressed_cron_reap")]

    real_set("last_suppressed_cron_reap", "")
    events.clear()
    fail_stamp = True
    monkeypatch.setattr(store.maintenance, "prune_suppressed_cron_sessions", lambda **_kw: (SessionId("s-2"),))

    # CONTRACT: a stamp write failure never raises, never skips cleanup, and still returns the reaped ids.
    assert session_retention.run_suppressed_cron_reap(
        store, store_home=scope_a.profile_dir, media_root=MEDIA_ROOT, sessions_dir=sessions_dir,
    ) == (SessionId("s-2"),)
    assert events == [("cleanup", (SessionId("s-2"),)), ("set", "last_suppressed_cron_reap")]
    assert any("stamp boom" in msg for level, msg in _messages(caplog) if level == "WARNING")


def test_run_suppressed_cron_reap_stamps_and_returns_ids_when_cleanup_fails(
    backend, scope_a, sessions_dir, monkeypatch, caplog,
):
    store = backend.open(scope_a)
    monkeypatch.setattr(store.maintenance, "prune_suppressed_cron_sessions", lambda **_kw: (SessionId("s-1"),))

    def boom(*_args, **_kwargs):
        raise RuntimeError("cleanup boom")

    monkeypatch.setattr(session_retention, "after_sessions_removed", boom)
    caplog.set_level(logging.WARNING, logger="hermes_state")

    # CONTRACT: cleanup error after a completed prune is isolated from the throttle stamp and return value.
    assert session_retention.run_suppressed_cron_reap(
        store, store_home=scope_a.profile_dir, media_root=MEDIA_ROOT, sessions_dir=sessions_dir,
    ) == (SessionId("s-1"),)
    assert store.state_meta.get("last_suppressed_cron_reap") is not None
    assert any("cleanup boom" in msg for level, msg in _messages(caplog) if level == "WARNING")


def test_run_suppressed_cron_reap_cleans_committed_ids_without_stamping_on_partial_failure(
    backend, scope_a, sessions_dir, monkeypatch, caplog,
):
    store = backend.open(scope_a)
    cleaned: list = []

    def fail_mid_batch(**_kw):
        exc = RuntimeError("disk full")
        exc.committed_ids = (SessionId("s-1"),)
        raise exc

    monkeypatch.setattr(store.maintenance, "prune_suppressed_cron_sessions", fail_mid_batch)
    monkeypatch.setattr(
        session_retention, "after_sessions_removed",
        lambda _store, _home, ids, **kw: cleaned.append((tuple(ids), kw["reason"], kw["sessions_dir"])),
    )
    caplog.set_level(logging.WARNING, logger="hermes_state")

    # CONTRACT: partial failure finishes cleanup for committed batches, returns them, and skips the throttle stamp.
    assert session_retention.run_suppressed_cron_reap(
        store, store_home=scope_a.profile_dir, media_root=MEDIA_ROOT, sessions_dir=sessions_dir,
    ) == (SessionId("s-1"),)
    assert cleaned == [((SessionId("s-1"),), "prune", sessions_dir)]
    assert store.state_meta.get("last_suppressed_cron_reap") is None
    assert any("disk full" in msg for level, msg in _messages(caplog) if level == "WARNING")

    # CONTRACT: a throttle-state read failure is also swallowed and returns ().
    def fail_get(_key):
        raise RuntimeError("meta down")

    monkeypatch.setattr(store.state_meta, "get", fail_get)
    assert session_retention.run_suppressed_cron_reap(
        store, store_home=scope_a.profile_dir, media_root=MEDIA_ROOT, sessions_dir=sessions_dir,
    ) == ()


def test_run_suppressed_cron_reap_cleans_committed_ids_on_interrupt_and_reraises(
    backend, scope_a, sessions_dir, monkeypatch,
):
    store = backend.open(scope_a)
    cleaned: list = []
    interrupt = KeyboardInterrupt()
    interrupt.committed_ids = (SessionId("s-1"),)

    def interrupted(**_kw):
        raise interrupt

    monkeypatch.setattr(store.maintenance, "prune_suppressed_cron_sessions", interrupted)
    monkeypatch.setattr(
        session_retention, "after_sessions_removed",
        lambda _store, _home, ids, **_kw: cleaned.append(tuple(ids)),
    )

    with pytest.raises(KeyboardInterrupt) as caught:
        session_retention.run_suppressed_cron_reap(
            store, store_home=scope_a.profile_dir, media_root=MEDIA_ROOT, sessions_dir=sessions_dir,
        )
    assert caught.value is interrupt
    assert cleaned == [(SessionId("s-1"),)]
    assert store.state_meta.get("last_suppressed_cron_reap") is None


# ── run_auto_prune_and_vacuum ─────────────────────────────────────────────────


def _prune(store, scope, admin, **kwargs):
    return session_retention.run_auto_prune_and_vacuum(store, admin, store_home=scope.profile_dir, media_root=MEDIA_ROOT, **kwargs)


def test_auto_prune_keeps_the_finished_subagents_of_a_chat_that_stays(backend, scope_a):
    store = backend.open(scope_a)
    old = NOW - 120 * DAY
    delegate = SessionLineageKind.DELEGATE

    def seed(chat, *, ended):
        store.sessions.create(NewSession(chat, "cli"))
        store.sessions.create(NewSession(f"{chat}-sub", "subagent", parent_session_id=chat, lineage_kind=delegate))
        store.sessions.create(NewSession(f"{chat}-nested", "subagent", parent_session_id=f"{chat}-sub", lineage_kind=delegate))
        for sid in (chat, f"{chat}-sub", f"{chat}-nested"):
            store.messages.append(sid, NewMessage(role="user", content="task", timestamp=old))
        store.sessions.end(f"{chat}-sub", "done")
        store.sessions.end(f"{chat}-nested", "done")
        if ended:
            store.sessions.end(chat, "done")
        else:
            store.messages.append(chat, NewMessage(role="user", content="back again", timestamp=NOW))

    seed("live", ended=False)
    seed("idle", ended=True)
    left = lambda: {sid for chat in ("live", "idle") for sid in (chat, f"{chat}-sub", f"{chat}-nested") if store.sessions.get(sid)}
    # CONTRACT: the automatic prune keeps every subagent of a chat that stays, at any depth; an expired chat goes with its own.
    assert store.maintenance.prune_reclaim_estimate(90, keep_linked_subagents=True).prunable == 3
    assert _prune(store, scope_a, _Admin(), retention_days=90)["pruned"] == 3
    assert left() == {"live", "live-sub", "live-nested"}
    # CONTRACT: an explicit prune takes exactly what its preview lists, subagents of a live chat included.
    listed = {row.session_id for row in store.maintenance.list_prune_candidates(None, "subagent", whole_lineages=True)}
    assert listed == {"live-sub", "live-nested"}
    assert set(store.maintenance.prune_sessions(None, "subagent", media_root=MEDIA_ROOT).deleted_ids) == listed


def test_run_auto_prune_refuses_a_negative_retention(backend, scope_a, caplog):
    admin = _Admin()
    caplog.set_level(logging.DEBUG, logger="hermes_state")
    assert _prune(backend.open(scope_a), scope_a, admin, retention_days=-1) == {"skipped": True, "pruned": 0, "reaped_open_empty": 0, "closed": 0, "vacuumed": False}
    assert _messages(caplog) == [("WARNING", "state.db auto-maintenance skipped: sessions.retention_days=-1 is outside the allowed range "
                                             "(a whole number of days >= 0); set sessions.auto_prune: false to disable pruning")]
    # CONTRACT: refused before the maintenance lock is touched.
    assert admin.calls == []


def test_run_auto_prune_prunes_closes_and_vacuums(backend, scope_a, sessions_dir, events):
    store = backend.open(scope_a)
    _seed(store, _payload("s-old1", NOW - 100 * DAY, NOW - 100 * DAY, "done"), _payload("s-old2", NOW - 100 * DAY, NOW - 100 * DAY, "done"),
          _payload("s-open-cli", NOW - 100 * DAY), _payload("s-open-tui", NOW - 100 * DAY, source="tui"), _payload("s-recent", NOW, NOW, "done"))
    _transcript_files(sessions_dir, "s-old1")
    admin = _Admin(ratio=0.0)
    result = _prune(store, scope_a, admin, retention_days=90, sessions_dir=sessions_dir, min_vacuum_freelist_ratio=-1.0)
    assert result == {"skipped": False, "pruned": 2, "reaped_open_empty": 0, "closed": 1, "vacuumed": True, "freelist_ratio": 0.0}
    files = ["request_dump_s-old1_1.json", "s-old1.json", "s-old1.jsonl", "session_s-old1.json"]
    # CONTRACT: the prune's post-commit work in order, the transcript files last.
    assert events == [
        ["hook", "on_session_delete", {"session_id": "s-old1", "reason": "prune", "profile": "profile-a", "deleted_ids": ["s-old1", "s-old2"],
                                       "sessions_dir": str(sessions_dir)}, str(scope_a.profile_dir), files],
        ["collect", files],
    ]
    assert _files(sessions_dir) == []
    rows = {sid: store.sessions.get(SessionId(sid)) for sid in ("s-old1", "s-old2", "s-open-cli", "s-open-tui", "s-recent")}
    # CONTRACT: the stale open CLI row is closed as an orphan; the UI row is left open; the recent row is untouched.
    assert {sid: (row.ended_at is not None, row.end_reason) if row else None for sid, row in rows.items()} == {
        "s-old1": None, "s-old2": None, "s-open-cli": (True, "startup_orphan_reap"), "s-open-tui": (False, None), "s-recent": (True, "done")}
    assert {key: store.state_meta.get(key) is not None for key in ("last_auto_prune", "last_vacuum")} == {"last_auto_prune": True, "last_vacuum": True}
    assert admin.calls == ["acquire", "freelist_ratio", "vacuum_blockers", "vacuum", ("release", "lock-1")]
    # CONTRACT: a second pass inside the interval is skipped, still under the lock.
    admin.calls.clear()
    assert _prune(store, scope_a, admin, retention_days=90, sessions_dir=sessions_dir) == {"skipped": True, "pruned": 0, "reaped_open_empty": 0, "closed": 0, "vacuumed": False}
    assert admin.calls == ["acquire", ("release", "lock-1")]


def test_run_auto_prune_without_pruned_rows_never_considers_vacuum(backend, scope_a, events):
    store = backend.open(scope_a)
    _seed(store, _payload("s-young", NOW, NOW, "done"))
    admin = _Admin()
    assert _prune(store, scope_a, admin, retention_days=90) == {"skipped": False, "pruned": 0, "reaped_open_empty": 0, "closed": 0, "vacuumed": False}
    assert events == [["collect", []]]
    assert admin.calls == ["acquire", ("release", "lock-1")]


@pytest.mark.parametrize(("admin", "expected"), [
    (_Admin(ratio=0.1), {"freelist_ratio": 0.1}),
    (_Admin(blockers=[(4242, "state.db-wal")]), {"freelist_ratio": 0.0, "vacuum_skipped_holders": 1}),
], ids=["sparse_freelist", "holder"])
def test_run_auto_prune_skips_vacuum(backend, scope_a, events, admin, expected):
    store = backend.open(scope_a)
    _seed(store, _payload("s-o", NOW - 100 * DAY, NOW - 100 * DAY, "done"))
    ratio = {"min_vacuum_freelist_ratio": -1.0} if admin.blockers else {}
    assert _prune(store, scope_a, admin, retention_days=90, **ratio) == {"skipped": False, "pruned": 1, "reaped_open_empty": 0, "closed": 0, "vacuumed": False, **expected}
    assert "vacuum" not in admin.calls
    assert store.state_meta.get("last_vacuum") is None


def test_run_auto_prune_skips_while_the_lock_is_held(backend, scope_a, events):
    store = backend.open(scope_a)
    _seed(store, _payload("s-o", NOW - 100 * DAY, NOW - 100 * DAY, "done"))
    admin = _Admin(lock=None)
    assert _prune(store, scope_a, admin, retention_days=90) == {"skipped": True, "pruned": 0, "reaped_open_empty": 0, "closed": 0, "vacuumed": False}
    # CONTRACT: nothing ran and nothing is released.
    assert admin.calls == ["acquire"]
    assert store.sessions.get(SessionId("s-o")) is not None
    assert events == []


def test_run_auto_prune_reports_a_failing_prune_and_releases_the_lock(backend, scope_a, caplog, monkeypatch):
    store = backend.open(scope_a)
    admin = _Admin()

    def boom(*args, **kwargs):
        raise RuntimeError("prune boom")

    monkeypatch.setattr(store.maintenance, "prune_sessions", boom)
    caplog.set_level(logging.DEBUG, logger="hermes_state")
    assert _prune(store, scope_a, admin, retention_days=90) == {"skipped": False, "pruned": 0, "reaped_open_empty": 0, "closed": 0, "vacuumed": False, "error": "prune boom"}
    assert _messages(caplog) == [("WARNING", "state.db auto-maintenance failed: prune boom")]
    assert store.state_meta.get("last_auto_prune") is None
    assert admin.calls == ["acquire", ("release", "lock-1")]


def test_run_auto_prune_survives_a_failing_vacuum(backend, scope_a, events, caplog):
    store = backend.open(scope_a)
    _seed(store, _payload("s-o", NOW - 100 * DAY, NOW - 100 * DAY, "done"))
    caplog.set_level(logging.DEBUG, logger="hermes_state")
    result = _prune(store, scope_a, _Admin(vacuum_error=RuntimeError("vac boom")), retention_days=90, min_vacuum_freelist_ratio=-1.0)
    assert result == {"skipped": False, "pruned": 1, "reaped_open_empty": 0, "closed": 0, "vacuumed": False, "freelist_ratio": 0.0}
    assert ("WARNING", "state.db VACUUM failed: vac boom") in _messages(caplog)
    assert {key: store.state_meta.get(key) is not None for key in ("last_auto_prune", "last_vacuum")} == {"last_auto_prune": True, "last_vacuum": False}


def test_run_auto_prune_without_a_physical_admin_skips_lock_and_vacuum(backend, scope_a, events):
    store = backend.open(scope_a)
    _seed(store, _payload("s-o", NOW - 100 * DAY, NOW - 100 * DAY, "done"))
    # A backend without a physical admin prunes and closes; the lock and VACUUM steps do not exist there.
    assert _prune(store, scope_a, None, retention_days=90, min_vacuum_freelist_ratio=-1.0) == {
        "skipped": False, "pruned": 1, "reaped_open_empty": 0, "closed": 0, "vacuumed": False}
    assert store.state_meta.get("last_vacuum") is None
    assert store.state_meta.get("last_auto_prune") is not None


def test_run_auto_prune_reaps_stale_open_empty_rows(backend, scope_a, sessions_dir, events):
    store = backend.open(scope_a)
    _seed(store, _cron_open("s-dead-cron", NOW - 3 * DAY), _payload("s-open-cli", NOW - 100 * DAY))
    admin = _Admin()
    result = _prune(store, scope_a, admin, retention_days=90)
    # CONTRACT: the empty open cron row is deleted outright (nothing to resume), while the open cli row WITH messages is only closed by the sweep, as before. A reap counts toward the VACUUM consideration like a prune does.
    assert result == {"skipped": False, "pruned": 0, "reaped_open_empty": 1, "closed": 1, "vacuumed": False, "freelist_ratio": 0.0}
    assert store.sessions.get(SessionId("s-dead-cron")) is None
    closed = store.sessions.get(SessionId("s-open-cli"))
    assert closed.ended_at is not None and closed.end_reason == "startup_orphan_reap"
    # CONTRACT: the reap notifies the plugin like any delete, before the sweep runs.
    assert [event[1] for event in events if event[0] == "hook"] == ["on_session_delete"]


def test_run_auto_prune_survives_a_failing_cleanup_after_the_reap(backend, scope_a, sessions_dir, events, monkeypatch):
    store = backend.open(scope_a)
    _seed(store, _cron_open("s-dead-cron", NOW - 3 * DAY), _payload("s-open-cli", NOW - 100 * DAY))

    def _boom(_sessions_dir, _session_id):
        raise OSError("transcript unlink boom")

    monkeypatch.setattr(session_retention, "remove_session_files", _boom)
    result = _prune(store, scope_a, _Admin(), retention_days=90)
    # CONTRACT: the reap's post-delete cleanup failing still counts the freed row, and the orphan sweep and throttle stamp after it run.
    assert result == {"skipped": False, "pruned": 0, "reaped_open_empty": 1, "closed": 1, "vacuumed": False, "freelist_ratio": 0.0}
    assert store.sessions.get(SessionId("s-open-cli")).end_reason == "startup_orphan_reap"
    assert store.state_meta.get("last_auto_prune") is not None


# ── collect_retired_media and collect_retired_spillover ──────────────────────


def test_collect_retired_media_releases_unheld_media_and_drops_collected_candidates(backend, scope_a, tmp_path):
    from gateway.session_ingress_media import native_inputs_root
    store = backend.open(scope_a)
    # CONTRACT: no candidate, nothing to do.
    session_retention.collect_retired_media(store, tmp_path)
    root = native_inputs_root()
    refs = {}
    for name, digest in (("unheld.png", "a" * 64), ("mentioned.png", "b" * 64)):
        path = root / digest / name
        path.parent.mkdir(parents=True)
        path.write_bytes(b"x")
        refs[name] = {"path": str(path), "sha256": digest, "size": 1}
    store.sessions.create(NewSession(session_id=SessionId("s-kept"), source="cli"))
    store.messages.append(SessionId("s-kept"), NewMessage(role="user", content=f"see {'b' * 64}/mentioned.png"))
    store.admissions.record_retired_media(list(refs.values()))
    session_retention.collect_retired_media(store, tmp_path)
    # CONTRACT: the candidate nothing holds goes with its digest folder and is dropped; the one a retained transcript row mentions stays, and so does its candidate.
    assert not Path(refs["unheld.png"]["path"]).parent.exists()
    assert Path(refs["mentioned.png"]["path"]).read_bytes() == b"x"
    assert [value["path"] for _key, value in store.admissions.retired_candidates("media")] == [refs["mentioned.png"]["path"]]


def test_collect_retired_spillover_unlinks_unreferenced_archives(backend, scope_a, tmp_path, monkeypatch):
    store = backend.open(scope_a)
    spill = tmp_path / "cache" / "spillover"
    spill.mkdir(parents=True)
    for name in ("gone.txt", "kept.txt"):
        (spill / name).write_text("x")
    # The deleted session points at both archives; a surviving sibling still points at one of them.
    for sid in ("s-spill", "s-sibling"):
        store.sessions.create(NewSession(session_id=SessionId(sid), source="cli"))
    store.messages.append(SessionId("s-spill"), NewMessage(role="tool", content="output in ~/.hermes/cache/spillover/gone.txt", tool_call_id="c1", tool_name="terminal"))
    store.messages.append(SessionId("s-spill"), NewMessage(role="assistant", content="short", api_content="see ~/.hermes/cache/spillover/kept.txt"))
    store.messages.append(SessionId("s-sibling"), NewMessage(role="user", content="~/.hermes/cache/spillover/kept.txt"))
    assert store.sessions.delete(SessionId("s-spill"), media_root=MEDIA_ROOT) == (SessionId("s-spill"),)
    scanned: list = []

    def state():
        return {"files": sorted(p.name for p in spill.iterdir()),
                "candidates": [key[len(SPILLOVER_PREFIX):] for key, _value in store.admissions.retired_candidates("spillover")]}

    # CONTRACT: the delete recorded both archives its rows named, the shared one included.
    assert state() == {"files": ["gone.txt", "kept.txt"], "candidates": ["gone.txt", "kept.txt"]}
    monkeypatch.setattr("tools.results.referenced_spillover_names", lambda d: scanned.append(d))
    session_retention.collect_retired_spillover(store, tmp_path)
    # CONTRACT: an unknown reference set keeps files and candidates.
    assert state() == {"files": ["gone.txt", "kept.txt"], "candidates": ["gone.txt", "kept.txt"]}
    monkeypatch.setattr("tools.results.referenced_spillover_names", lambda d: scanned.append(d) or {"kept.txt"})
    session_retention.collect_retired_spillover(store, tmp_path)
    # CONTRACT: the referenced archive stays on disk, the other goes, and both candidates are dropped.
    assert state() == {"files": ["kept.txt"], "candidates": []}
    assert scanned == [spill, spill]

"""A cron run that a person resumed is writable, not a crashed-run zombie (#131433).

The first reply to a resumed run reopens it — the reopen clears ``ended_at`` (#85303) — and from
then on the row reads ``not closed + not scheduler-owned``, which is exactly the state the #88443
write gate treats as a crashed run: one writable reply, then view-only forever. Two durable
``model_config`` markers record that a person, not the scheduler, drives the session now:
``cron_inbox_continued``, which ``gateway/session_inbox.py`` writes when a finished Inbox item is
continued, and ``_cron_user_reopened``, which the classic submit path (``tui_gateway``
``_reopen_if_finalized``) stamps on a user turn into a cron run. These tests drive the real
execution ledger, the run listing, the session detail and the real submit path in a temp
HERMES_HOME.
"""

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

import hermes_cli.web_routers.cron as _rt_cron
from tui_gateway import server

STAMP = "_cron_user_reopened"


@pytest.fixture()
def homes(tmp_path, monkeypatch):
    from hermes_cli import profiles

    default_home = tmp_path / ".hermes"
    profiles_root = default_home / "profiles"
    (default_home / "cron").mkdir(parents=True, exist_ok=True)
    (default_home / "config.yaml").write_text("model: test-model\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(default_home))
    monkeypatch.setattr(profiles, "_get_default_hermes_home", lambda: default_home)
    monkeypatch.setattr(profiles, "_get_profiles_root", lambda: profiles_root)
    return {"default": default_home}


def _claim(home: Path, job_id: str) -> dict:
    """Create + start a ledger attempt owned by THIS (live) process, inside ``home``."""
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from cron.executions import create_execution, mark_execution_running

    token = set_hermes_home_override(str(home))
    try:
        record = create_execution(job_id, source="test")
        return mark_execution_running(record["id"]) or record
    finally:
        reset_hermes_home_override(token)


def _claimed_epoch(execution: dict) -> float:
    epoch = _rt_cron._iso_to_epoch(execution["claimed_at"])
    assert epoch is not None
    return epoch


def _kill_owner(home: Path, execution_id: str) -> None:
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    conn = sqlite3.connect(home / "cron" / "executions.db")
    try:
        conn.execute("UPDATE executions SET pid=? WHERE id=?", (dead.pid, execution_id))
        conn.commit()
    finally:
        conn.close()


def _as_store(fake):
    """``fake``'s job-runs listing as a storage handle's ``sessions.list_cron_job_runs``."""
    from types import SimpleNamespace

    def runs(job_id, window):
        return [SimpleNamespace(as_cron_row=lambda row=row: dict(row))
                for row in fake.list_cron_job_runs(job_id, limit=window.limit, offset=window.offset)]

    return SimpleNamespace(sessions=SimpleNamespace(list_cron_job_runs=runs), close=fake.close)


def _runs(monkeypatch, job_id: str, rows: list, profile: str = "default") -> dict:
    class _FakeDB:
        def list_cron_job_runs(self, canonical, limit=20, offset=0):
            return [dict(r) for r in rows]

        def close(self):
            pass

    monkeypatch.setattr(_rt_cron, "_open_session_db_for_profile", lambda _p, *, read_only: _as_store(_FakeDB()))
    monkeypatch.setattr(_rt_cron, "_job_owner_profile", lambda _j, _p: profile)
    monkeypatch.setattr(
        _rt_cron, "_call_cron_for_profile",
        lambda _p, cmd, *_a, **_k: {"id": job_id} if cmd == "get_job" else None,
    )
    result = _rt_cron._list_cron_job_runs_sync(job_id, limit=10)
    return {run["id"]: run for run in result["runs"]}


def _open_row(job_id: str, suffix: str, started_at: float) -> dict:
    # last_active far in the past: the activity window alone would call it dead.
    return {
        "id": f"cron_{job_id}_{suffix}", "source": "cron", "started_at": started_at,
        "last_active": started_at, "ended_at": None, "archived": False,
    }


def _with_config(row: dict, **config) -> dict:
    return {**row, "model_config": json.dumps({"model": "test-model", **config})}


def _replied(row: dict) -> dict:
    """The row as the classic submit path leaves it after one user reply: open + stamped."""
    return _with_config(row, **{STAMP: row["started_at"] + 120})


def _continued(row: dict) -> dict:
    """The row as the Inbox leaves it after a finished item was continued: open + flagged."""
    return _with_config(row, cron_inbox={"job_id": "j"}, cron_inbox_continued=True)


@pytest.mark.parametrize("resumed", [_replied, _continued], ids=["classic-stamp", "inbox-continued"])
def test_resumed_run_is_writable_while_a_dead_run_stays_a_zombie(homes, monkeypatch, resumed):
    job_id = "resumed"
    execution = _claim(homes["default"], job_id)
    _kill_owner(homes["default"], execution["id"])
    claimed = _claimed_epoch(execution)
    kept = resumed(_open_row(job_id, "20261216_120000", claimed + 60))
    zombie = _open_row(job_id, "20261216_090000", claimed - 3600)  # never resumed: crashed run

    runs = _runs(monkeypatch, job_id, [kept, zombie])

    assert runs[kept["id"]]["scheduler_owned"] is True  # run list: a person resumed it
    assert runs[zombie["id"]]["scheduler_owned"] is False  # unchanged for every other row
    assert _rt_cron.cron_run_scheduler_owned(kept, None) is True  # session detail: same answer
    assert _rt_cron.cron_run_scheduler_owned(zombie, None) is False


@pytest.mark.parametrize("resumed", [_replied, _continued], ids=["classic-stamp", "inbox-continued"])
def test_closed_resumed_run_is_not_owned_in_list_or_detail(homes, monkeypatch, resumed):
    """Once the resumed run closes again, the list and the detail agree it is a closed run."""
    job_id = "closed-resumed"
    execution = _claim(homes["default"], job_id)
    _kill_owner(homes["default"], execution["id"])
    claimed = _claimed_epoch(execution)
    closed = {**resumed(_open_row(job_id, "20261216_120000", claimed + 60)), "ended_at": claimed + 600}

    assert _runs(monkeypatch, job_id, [closed])[closed["id"]]["scheduler_owned"] is False
    assert _rt_cron.cron_run_scheduler_owned(closed, None) is False


def test_non_cron_sessions_are_not_answered(homes):
    job_id = "detail"
    execution = _claim(homes["default"], job_id)
    claimed = _claimed_epoch(execution)
    kept = _continued(_open_row(job_id, "20261216_120000", claimed + 60))

    assert _rt_cron.cron_run_scheduler_owned({**kept, "source": "desktop"}, None) is None


def test_marker_reads_json_or_dict_and_ignores_damage():
    def has(model_config) -> bool:
        return _rt_cron._cron_run_user_reopened({"model_config": model_config})

    assert has(json.dumps({STAMP: 1.0})) is True
    assert has({STAMP: 1.0}) is True
    assert has(json.dumps({"cron_inbox": {"job_id": "j"}, "cron_inbox_continued": True})) is True
    assert has({"cron_inbox_continued": True}) is True
    assert has(json.dumps({"cron_inbox": {"job_id": "j"}})) is False
    assert has(json.dumps({"model": "test-model"})) is False
    assert has("not json") is False
    assert has(None) is False
    assert has(17) is False
    assert _rt_cron._cron_run_user_reopened({}) is False


def _model_config(home: Path, session_id: str):
    conn = sqlite3.connect(home / "state.db")
    try:
        return conn.execute("SELECT model_config FROM sessions WHERE id=?", (session_id,)).fetchone()[0]
    finally:
        conn.close()


def _new_session(session_id: str, source: str):
    from persistence.conversation.sessions import NewSession

    return NewSession(session_id=session_id, source=source)


def test_store_stamp_is_idempotent_and_never_touches_non_json(homes):
    from persistence_assembly import open_persistence, profile_scope

    home = homes["default"]
    with open_persistence(profile_scope(home=home)) as store:
        store.sessions.create(_new_session("cron-stamp-1", "cron"))
        store.sessions.mark_cron_run_user_reopened("cron-stamp-1")
        first = _model_config(home, "cron-stamp-1")
        assert json.loads(first)[STAMP] > 0

        store.sessions.mark_cron_run_user_reopened("cron-stamp-1")  # a later reply keeps the earliest stamp
        assert _model_config(home, "cron-stamp-1") == first

        store.sessions.mark_cron_run_user_reopened("")  # an empty id raises nothing
        store.sessions.mark_cron_run_user_reopened("no-such-session")  # an unknown id raises nothing

    conn = sqlite3.connect(home / "state.db")
    try:
        conn.execute("UPDATE sessions SET model_config='not json' WHERE id='cron-stamp-1'")
        conn.commit()
    finally:
        conn.close()
    with open_persistence(profile_scope(home=home)) as store:
        store.sessions.mark_cron_run_user_reopened("cron-stamp-1")
    assert _model_config(home, "cron-stamp-1") == "not json"


def test_classic_submit_stamps_a_user_turn_never_a_cron_fired_one(tmp_path, monkeypatch):
    """The classic submit path (``_reopen_if_finalized``) is the one place the stamp is written: on a
    user turn into a cron run, which it also reopens; never for the scheduler's own turn, and never for
    a session that is not a cron run."""
    from persistence_assembly import open_persistence, profile_scope

    home = tmp_path / "home"
    home.mkdir()
    with open_persistence(profile_scope(home=home)) as store:
        user = "cron_j_20261216_120000"
        fire = "cron_j_20261216_130000"
        chat = "chat"
        for sid, source in ((user, "cron"), (fire, "cron"), (chat, "desktop")):
            store.sessions.create(_new_session(sid, source))
            store.sessions.end(sid, "cron_complete" if source == "cron" else "agent_close")

        monkeypatch.setenv("HERMES_CRON_SESSION", "1")
        try:
            server._reopen_if_finalized(store, fire)  # the scheduler's own turn into its run
        finally:
            monkeypatch.delenv("HERMES_CRON_SESSION")
        server._reopen_if_finalized(store, user)  # a user's turn into a closed run
        server._reopen_if_finalized(store, chat)  # a user's turn into an ordinary chat

        def stamp(sid):
            return json.loads(store.sessions.get(sid).model_config_json or "{}").get(STAMP)

        assert stamp(user) is not None
        assert store.sessions.get(user).ended_at is None  # reopened by the reply, as before
        assert stamp(fire) is None  # cron-fired runtime: never stamped
        assert stamp(chat) is None  # not a cron run

"""The live-owner stale-claim sweep judges silence on the awake clock (#160680).

``progress_at``/``claimed_at`` are wall stamps: the wall clock keeps counting while the host
sleeps, so a healthy run whose owner froze with the machine overnight read as silent for the
whole sleep and was reclaimed (its fire claim yanked, the run aborted) within seconds of wake
— exactly the runs users schedule overnight. The stamper now also records ``awake_seconds()``
(system-wide, per-boot, stops during suspend) next to each wall stamp, and the bound is
judged on the awake delta; wall judgment remains only for rows written before the awake
columns existed. A reading that cannot be proven to belong to this boot (clock went
backwards) keeps the row: an unprovable reading must not rewrite state.
"""

from __future__ import annotations

import sqlite3
import time
import uuid
from datetime import timedelta

import pytest

import cron.executions as executions_mod
from cron.executions import (
    _hermes_now, _stale_age_seconds, _transaction, create_execution,
    recover_interrupted_executions, touch_execution_progress,
)


@pytest.fixture(autouse=True)
def _ledger(monkeypatch, tmp_path):
    monkeypatch.setattr(executions_mod, "EXECUTIONS_FILE", tmp_path / "cron" / "executions.db")
    # The owner is alive for every row in this module; the bound alone decides.
    monkeypatch.setattr(executions_mod, "_owner_is_live", lambda pid, started_at: True)


def _seed_running(
    job_id: str, *, age_seconds: float, pid: int = 99999,
    awake_age_seconds: float | None = None, progress_age_seconds: float | None = None,
    progress_awake_age_seconds: float | None = None,
) -> str:
    """Insert a running row with independent wall and awake stamps, mimicking a ledger written
    by a firer that slept for (age - awake_age) of its life."""
    claimed_at = (_hermes_now() - timedelta(seconds=age_seconds)).isoformat()
    with _transaction() as conn:
        eid = uuid.uuid4().hex
        conn.execute(
            """INSERT INTO executions
               (id, job_id, status, source, process_id, pid, process_started_at,
                claimed_at, claimed_awake_at, progress_at, progress_awake_at)
               VALUES (?, ?, 'running', 'cron', ?, ?, ?, ?, ?, ?, ?)""",
            (eid, job_id, "ext-proc", pid, int(time.time()), claimed_at,
             None if awake_age_seconds is None else executions_mod.awake_seconds() - awake_age_seconds,
             None if progress_age_seconds is None
             else (_hermes_now() - timedelta(seconds=progress_age_seconds)).isoformat(),
             None if progress_awake_age_seconds is None
             else executions_mod.awake_seconds() - progress_awake_age_seconds),
        )
    return eid


def _status(eid: str) -> str:
    with _transaction() as conn:
        return conn.execute("SELECT status FROM executions WHERE id=?", (eid,)).fetchone()["status"]


def _bound(monkeypatch) -> float:
    monkeypatch.setenv("HERMES_CRON_TIMEOUT", "600")
    bound = executions_mod._live_owner_stale_after_seconds()
    assert bound is not None
    return bound


def test_slept_run_with_recent_awake_stamp_is_not_reclaimed(monkeypatch):
    """The issue's exact scenario: the host slept most of the run. Wall silence (now -
    progress_at) spans the whole sleep and exceeds the bound; the awake silence is minutes.
    The run must survive the wake — the wall reclaim used to kill it ~100 s after resume."""
    _ = _bound(monkeypatch)
    sleep_hours = 8.4
    awake_silence = 120.0

    _eid = _seed_running(
        "job-slept", age_seconds=sleep_hours * 3600 + awake_silence,
        progress_age_seconds=awake_silence, progress_awake_age_seconds=awake_silence,
    )
    assert recover_interrupted_executions() == 0
    assert _status(_eid) == "running"


def test_truly_wedged_on_the_awake_clock_is_still_reclaimed(monkeypatch):
    """The sweep must keep its teeth: a live owner silent for the bound on the AWAKE clock
    (no sleep involved) is wedged and released, so the job can fire again."""
    bound = _bound(monkeypatch)
    eid = _seed_running(
        "job-wedged", age_seconds=bound + 60,
        progress_age_seconds=bound + 1, progress_awake_age_seconds=bound + 1,
    )
    assert recover_interrupted_executions() == 1
    assert _status(eid) == "unknown"


def test_legacy_wall_row_keeps_wall_judgment(monkeypatch):
    """Rows written before the awake columns existed (awake stamps NULL) fall back to the
    wall-clock reading, so old ledgers still reclaim a wedged live owner after the upgrade."""
    bound = _bound(monkeypatch)

    stale = _seed_running(
        "job-legacy-stale", age_seconds=bound + 3600,
        progress_age_seconds=bound + 1, progress_awake_age_seconds=None,
    )
    assert recover_interrupted_executions() == 1
    assert _status(stale) == "unknown"

    fresh = _seed_running(
        "job-legacy-fresh", age_seconds=bound + 3600,
        progress_age_seconds=120, progress_awake_age_seconds=None,
    )
    assert recover_interrupted_executions() == 0
    assert _status(fresh) == "running"


def test_unjudgeable_awake_reading_keeps_the_row(monkeypatch):
    """An awake stamp NEWER than this judge's own reading (clock went backwards — the reading
    cannot be proven to belong to this boot) is "cannot judge", not silence: the row is kept
    rather than rewritten from an unprovable reading."""
    bound = _bound(monkeypatch)
    eid = _seed_running(
        "job-future-stamp", age_seconds=bound + 60,
        progress_age_seconds=120,
        progress_awake_age_seconds=-3600.0,  # stamped 1 h "ahead" of this judge's clock
    )
    assert recover_interrupted_executions() == 0
    assert _status(eid) == "running"


def test_claim_fallback_is_judged_on_the_awake_clock(monkeypatch):
    """A claim that slept past the bound before its first progress stamp must not be reclaimed
    on the wall claim age either — the awake claim stamp excludes the sleep."""
    bound = _bound(monkeypatch)
    sleep_hours = 3.0

    slept = _seed_running(
        "job-claim-slept", age_seconds=sleep_hours * 3600 + 300,
        awake_age_seconds=300, progress_age_seconds=None, progress_awake_age_seconds=None,
    )
    assert recover_interrupted_executions() == 0
    assert _status(slept) == "running"

    # Without an awake claim stamp (legacy row, never stamped) the wall claim age decides.
    legacy = _seed_running(
        "job-claim-legacy", age_seconds=bound + 60,
        awake_age_seconds=None, progress_age_seconds=None, progress_awake_age_seconds=None,
    )
    assert recover_interrupted_executions() == 1
    assert _status(legacy) == "unknown"


def test_stamper_and_creator_write_the_awake_columns(monkeypatch):
    """``create_execution`` records the claim's awake clock and ``touch_execution_progress``
    records the progress stamp's awake twin next to the unchanged wall stamps."""
    row = create_execution("job-awake-writers", source="direct")
    eid = row["id"]
    with _transaction() as conn:
        rec = conn.execute(
            "SELECT claimed_at, claimed_awake_at, progress_at, progress_awake_at "
            "FROM executions WHERE id=?", (eid,)
        ).fetchone()
    assert rec["claimed_at"] is not None
    assert rec["claimed_awake_at"] is not None

    # A stamp from a past boot must not be judged as fresh silence on this boot.
    monkeypatch.setattr(executions_mod, "awake_seconds", lambda: rec["claimed_awake_at"] - 10.0)
    assert _stale_age_seconds(
        rec["claimed_at"], rec["progress_at"],
        rec["claimed_awake_at"], rec["progress_awake_at"],
    ) is None

    assert touch_execution_progress(eid) is True
    with _transaction() as conn:
        rec = conn.execute(
            "SELECT claimed_at, claimed_awake_at, progress_at, progress_awake_at "
            "FROM executions WHERE id=?", (eid,)
        ).fetchone()
    assert rec["progress_at"] is not None
    assert rec["progress_awake_at"] is not None

    # Progress fences off the claim: the awake judgment now measures since the stamp.
    stamp_awake = rec["progress_awake_at"]
    age = _stale_age_seconds(
        rec["progress_at"], rec["progress_at"], rec["claimed_awake_at"], stamp_awake,
    )
    assert age is not None and age < 60.0


def test_stale_age_seconds_decision_matrix():
    """Unit contract for the judgment: awake stamps win over wall stamps, wall remains for
    legacy rows, and the claim fallback applies only when there is no progress stamp."""
    now_wall = _hermes_now()
    now_awake = executions_mod.awake_seconds()

    wall_old = (now_wall - timedelta(seconds=10_000)).isoformat()
    wall_recent = (now_wall - timedelta(seconds=120)).isoformat()
    awake_old, awake_recent = now_awake - 10_000.0, now_awake - 120.0

    # Awake progress stamp decides, even against an ancient wall stamp.
    assert _stale_age_seconds(wall_old, wall_recent, awake_old, awake_recent) == pytest.approx(120.0, abs=5)
    # Unjudgeable awake reading -> None (caller keeps the row).
    assert _stale_age_seconds(wall_old, wall_recent, awake_old, now_awake + 60.0) is None
    # Legacy row: wall progress stamp decides.
    assert _stale_age_seconds(wall_old, wall_recent, None, None) == pytest.approx(120.0, abs=5)
    # No progress stamp: awake claim stamp decides.
    assert _stale_age_seconds(wall_old, None, awake_old, None) == pytest.approx(10_000.0, abs=5)
    # No progress stamp, legacy row: wall claim age.
    assert _stale_age_seconds(wall_old, None, None, None) == pytest.approx(10_000.0, abs=5)


def test_reclaim_snapshot_fence_covers_awake_columns(monkeypatch):
    """A worker that stamps progress after the sweep read its silent row is not reclaimed: the
    reclaim UPDATE is fenced on the full judged snapshot, awake columns included."""
    bound = _bound(monkeypatch)
    eid = _seed_running(
        "job-resumed", age_seconds=bound + 3600,
        progress_age_seconds=bound + 1, progress_awake_age_seconds=bound + 1,
    )

    def owner_resumes(pid, started_at):
        assert executions_mod.EXECUTIONS_FILE is not None
        worker = sqlite3.connect(executions_mod.EXECUTIONS_FILE)
        with worker:
            worker.execute(
                "UPDATE executions SET progress_at=?, progress_awake_at=? WHERE id=?",
                (_hermes_now().isoformat(), executions_mod.awake_seconds(), eid),
            )
        worker.close()

    monkeypatch.setattr(executions_mod, "_owner_is_live", owner_resumes)
    assert recover_interrupted_executions() == 0
    assert _status(eid) == "running"

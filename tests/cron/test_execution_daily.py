"""``execution_daily`` keeps >=90 days of run aggregates after raw pruning."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest


@pytest.fixture(autouse=True)
def _cst_clock(monkeypatch):
    """Pin the ledger clock to a non-UTC zone.

    ``day`` is the profile's local calendar day; pinning the clock keeps these
    assertions independent of the host/CI timezone (the runner sets TZ=UTC) and
    exercises the same +08:00 stamps production writes.
    """
    from cron import executions

    monkeypatch.setattr(
        executions, "_hermes_now", lambda: datetime.now(ZoneInfo("Asia/Shanghai"))
    )


def _point_ledger(monkeypatch, tmp_path):
    from cron import executions

    monkeypatch.setattr(executions, "EXECUTIONS_FILE", tmp_path / "cron" / "executions.db")
    return executions


def _daily(executions, sql, params=()):
    with executions._transaction() as conn:
        return [dict(row) for row in conn.execute(sql, params).fetchall()]


def _buckets(executions, job_id):
    """(raw, agg) per-bucket rows for one job; A6 requires them to be equal."""
    raw = _daily(
        executions,
        "SELECT count(*) AS runs, sum(status='completed') AS completed,"
        " sum(status='failed') AS failed, sum(status='unknown') AS unknown"
        " FROM executions WHERE job_id=?",
        (job_id,),
    )[0]
    agg = _daily(
        executions,
        "SELECT runs, completed, failed, unknown FROM execution_daily WHERE job_id=?",
        (job_id,),
    )
    return raw, (agg[0] if agg else None)


def test_finish_rolls_up_one_terminal_attempt(monkeypatch, tmp_path):
    executions = _point_ledger(monkeypatch, tmp_path)
    record = executions.create_execution("job-1", source="builtin")
    executions.mark_execution_running(record["id"])
    executions.finish_execution(record["id"], success=True)

    rows = _daily(executions, "SELECT * FROM execution_daily")
    assert len(rows) == 1
    row = rows[0]
    assert row["job_id"] == "job-1"
    assert row["runs"] == 1
    assert row["completed"] == 1
    assert row["failed"] == 0
    assert row["source"] == "ledger"
    assert row["day"] == record["claimed_at"][:10]
    assert row["duration_sum_ms"] == row["duration_max_ms"]
    assert row["duration_sum_ms"] >= 0
    assert row["first_started_at"] and row["last_finished_at"]


def test_replay_and_late_delivery_outcome_do_not_double_count(monkeypatch, tmp_path):
    executions = _point_ledger(monkeypatch, tmp_path)
    record = executions.create_execution("job-1", source="builtin")
    executions.mark_execution_running(record["id"])
    assert executions.finish_execution(
        record["id"], success=True, delivery_outcome="queued"
    ) is not None
    before = _daily(executions, "SELECT * FROM execution_daily")

    assert executions.finish_execution(record["id"], success=True) is None
    assert executions.settle_delivery_outcome(record["id"], "delivered") is True
    assert _daily(executions, "SELECT * FROM execution_daily") == before


def test_failed_and_missed_are_counted_separately(monkeypatch, tmp_path):
    executions = _point_ledger(monkeypatch, tmp_path)
    failed = executions.create_execution("job-1", source="builtin")
    executions.finish_execution(failed["id"], success=False, error="boom")
    executions.record_missed_occurrences(
        "job-1", count=3, first_instant=None, detail="scheduler slept"
    )

    [row] = _daily(executions, "SELECT * FROM execution_daily")
    assert (row["runs"], row["failed"], row["missed"], row["completed"]) == (2, 1, 1, 0)


def test_day_uses_local_calendar_not_utc_text(monkeypatch, tmp_path):
    executions = _point_ledger(monkeypatch, tmp_path)
    before_midnight = executions.create_execution(
        "job-1", source="builtin", scheduled_instant="2026-12-05T15:59:00+00:00"
    )
    executions.finish_execution(before_midnight["id"], success=True)
    after_midnight = executions.create_execution(
        "job-1", source="builtin", scheduled_instant="2026-12-05T16:00:00+00:00"
    )
    executions.finish_execution(after_midnight["id"], success=True)

    days = {
        row["day"]: row["runs"]
        for row in _daily(executions, "SELECT day, runs FROM execution_daily")
    }
    # 15:59Z = 23:59 CST on 12-05; 16:00Z = 00:00 CST on 12-06.
    assert days == {"2026-12-05": 1, "2026-12-06": 1}


def test_rollup_survives_raw_pruning(monkeypatch, tmp_path):
    executions = _point_ledger(monkeypatch, tmp_path)
    monkeypatch.setattr(executions, "MAX_TERMINAL_EXECUTIONS", 1, raising=False)
    for _ in range(3):
        record = executions.create_execution("job-1", source="builtin")
        executions.finish_execution(record["id"], success=True)

    raw = _daily(executions, "SELECT count(*) AS n FROM executions")
    assert raw[0]["n"] == 1, "the raw ledger is still bounded"
    [row] = _daily(executions, "SELECT * FROM execution_daily")
    assert row["runs"] == 3 and row["completed"] == 3


def test_daily_rows_older_than_90_days_are_pruned(monkeypatch, tmp_path):
    executions = _point_ledger(monkeypatch, tmp_path)
    record = executions.create_execution("job-1", source="builtin")
    executions.finish_execution(record["id"], success=True)
    with executions._transaction() as conn:
        conn.execute(
            "INSERT INTO execution_daily (day, job_id, runs, completed)"
            " VALUES ('2000-01-01', 'job-old', 5, 5)"
        )

    executions.finish_execution(
        executions.create_execution("job-2", source="builtin")["id"], success=True
    )
    days = [row["day"] for row in _daily(executions, "SELECT day FROM execution_daily")]
    assert "2000-01-01" not in days


def test_backfill_matches_raw_and_is_idempotent(monkeypatch, tmp_path):
    executions = _point_ledger(monkeypatch, tmp_path)
    path = tmp_path / "cron" / "executions.db"
    executions.create_execution("seed", source="builtin")  # creates the schema

    raw = sqlite3.connect(path)
    raw.row_factory = sqlite3.Row
    raw.execute("DELETE FROM execution_daily")
    raw.execute("DELETE FROM execution_daily_meta")
    rows = [
        ("a", "job-1", "completed", "2026-12-05T15:59:00+00:00",
         "2026-12-05T15:58:00+00:00", "2026-12-05T15:59:00+00:00"),
        ("b", "job-1", "failed", "2026-12-05T16:00:00+00:00",
         "2026-12-05T16:00:00+00:00", "2026-12-05T16:02:00+00:00"),
        ("c", "job-2", "missed", None,
         "2026-12-06T01:00:00+00:00", "2026-12-06T01:00:00+00:00"),
    ]
    for execution_id, job_id, status, instant, claimed, finished in rows:
        raw.execute(
            """INSERT INTO executions
                 (id, job_id, source, process_id, pid, status, claimed_at,
                  started_at, finished_at, scheduled_instant)
               VALUES (?, ?, 'scheduler', 'p', 1, ?, ?, ?, ?, ?)""",
            (
                execution_id, job_id, status, claimed,
                claimed if status != "missed" else None, finished, instant,
            ),
        )
    raw.commit()

    executions._initialize_schema(raw)
    first = [dict(row) for row in raw.execute(
        "SELECT day, job_id, runs, completed, failed, missed FROM execution_daily"
        " ORDER BY day, job_id")]
    assert first == [
        {"day": "2026-12-05", "job_id": "job-1", "runs": 1,
         "completed": 1, "failed": 0, "missed": 0},
        {"day": "2026-12-06", "job_id": "job-1", "runs": 1,
         "completed": 0, "failed": 1, "missed": 0},
        {"day": "2026-12-06", "job_id": "job-2", "runs": 1,
         "completed": 0, "failed": 0, "missed": 1},
    ]

    executions._initialize_schema(raw)
    assert [dict(row) for row in raw.execute(
        "SELECT day, job_id, runs, completed, failed, missed FROM execution_daily"
        " ORDER BY day, job_id")] == first
    meta = raw.execute(
        "SELECT value FROM execution_daily_meta WHERE key='execution_daily_backfill_v1'"
    ).fetchone()
    assert meta is not None
    raw.close()


def test_rollup_counts_equal_raw_counts_in_overlap(monkeypatch, tmp_path):
    executions = _point_ledger(monkeypatch, tmp_path)
    for index in range(4):
        record = executions.create_execution(f"job-{index % 2}", source="builtin")
        if index % 2:
            executions.finish_execution(record["id"], success=False, error="boom")
        else:
            executions.finish_execution(record["id"], success=True)

    zone = ZoneInfo("Asia/Shanghai")
    expected = {}
    for row in _daily(
        executions,
        "SELECT job_id, status, scheduled_instant, claimed_at FROM executions",
    ):
        day = datetime.fromisoformat(
            row["scheduled_instant"] or row["claimed_at"]
        ).astimezone(zone).date().isoformat()
        bucket = expected.setdefault(
            (day, row["job_id"]),
            {"day": day, "job_id": row["job_id"], "runs": 0, "completed": 0, "failed": 0},
        )
        bucket["runs"] += 1
        bucket["completed" if row["status"] == "completed" else "failed"] += 1
    agg = _daily(
        executions,
        "SELECT day, job_id, runs, completed, failed FROM execution_daily ORDER BY 1,2",
    )
    assert agg == [expected[key] for key in sorted(expected)]


@pytest.mark.parametrize("success", [True, False], ids=["completed", "failed"])
def test_give_up_then_receipt_recovery_counts_the_attempt_once(
    monkeypatch, tmp_path, success
):
    """The firer books ``unknown``; the receipt then settles that SAME attempt.

    One run, one settled bucket, no stale ``unknown`` left behind — the receipt
    must correct the earlier fold, not fold the attempt a second time (P1-1).
    """
    executions = _point_ledger(monkeypatch, tmp_path)
    record = executions.create_execution("job-recover", source="builtin")
    executions.mark_execution_running(record["id"])
    assert executions.give_up_execution(record["id"], reason="firer gave up")

    raw, agg = _buckets(executions, "job-recover")
    assert agg == raw == {"runs": 1, "completed": 0, "failed": 0, "unknown": 1}

    settled = executions.recover_receipted_execution(
        record["id"], "job-recover", success=success
    )
    verdict = "completed" if success else "failed"
    assert settled is not None and settled["status"] == verdict

    raw, agg = _buckets(executions, "job-recover")
    assert agg == raw, "execution_daily must equal raw per bucket after the settle"
    assert raw == {
        "runs": 1,
        "completed": int(success),
        "failed": int(not success),
        "unknown": 0,
    }
    # The correction carries the settled duration, not the give-up stamp's.
    [cell] = _daily(
        executions,
        "SELECT duration_sum_ms FROM execution_daily WHERE job_id=?",
        ("job-recover",),
    )
    assert cell["duration_sum_ms"] == executions._duration_ms(
        settled["started_at"], settled["finished_at"]
    )
    # A replayed receipt finds a terminal row and books nothing.
    assert executions.recover_receipted_execution(
        record["id"], "job-recover", success=success
    ) is None
    assert _buckets(executions, "job-recover") == (raw, agg)


def test_dead_owner_sweep_then_receipt_recovery_counts_the_attempt_once(
    monkeypatch, tmp_path
):
    """The sweep files the attempt ``unknown``; the receipt still settles it once."""
    executions = _point_ledger(monkeypatch, tmp_path)
    record = executions.create_execution("job-sweep", source="builtin")
    executions.mark_execution_running(record["id"])
    with executions._transaction() as conn:
        conn.execute(
            "UPDATE executions SET process_id='dead-owner', pid=999999 WHERE id=?",
            (record["id"],),
        )

    assert executions.recover_interrupted_executions() == 1
    raw, agg = _buckets(executions, "job-sweep")
    assert agg == raw == {"runs": 1, "completed": 0, "failed": 0, "unknown": 1}

    assert executions.recover_receipted_execution(
        record["id"], "job-sweep", success=True
    ) is not None
    raw, agg = _buckets(executions, "job-sweep")
    assert agg == raw == {"runs": 1, "completed": 1, "failed": 0, "unknown": 0}


def test_receipt_recovery_books_the_attempt_when_its_daily_cell_is_gone(
    monkeypatch, tmp_path
):
    """Without the old aggregate row (pruned), the settle books the run once."""
    executions = _point_ledger(monkeypatch, tmp_path)
    record = executions.create_execution("job-pruned", source="builtin")
    executions.mark_execution_running(record["id"])
    assert executions.give_up_execution(record["id"], reason="firer gave up")
    with executions._transaction() as conn:
        conn.execute("DELETE FROM execution_daily")

    assert executions.recover_receipted_execution(
        record["id"], "job-pruned", success=True
    ) is not None
    raw, agg = _buckets(executions, "job-pruned")
    assert agg == raw == {"runs": 1, "completed": 1, "failed": 0, "unknown": 0}


def test_upgrade_from_pre_missed_schema_gets_daily_table(monkeypatch, tmp_path):
    """An old ledger (no cancelled/missed) widens once and backfills into daily."""
    executions = _point_ledger(monkeypatch, tmp_path)
    path = tmp_path / "cron" / "executions.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = sqlite3.connect(path)
    raw.execute(
        """CREATE TABLE executions (
             id TEXT PRIMARY KEY,
             job_id TEXT NOT NULL,
             source TEXT NOT NULL,
             process_id TEXT NOT NULL,
             pid INTEGER NOT NULL,
             process_started_at INTEGER,
             status TEXT NOT NULL CHECK(status IN
               ('claimed','running','completed','failed','unknown')),
             handoff_pending INTEGER NOT NULL DEFAULT 0,
             handoff_started_at REAL,
             claimed_at TEXT NOT NULL,
             started_at TEXT,
             finished_at TEXT,
             error TEXT)"""
    )
    raw.execute(
        """INSERT INTO executions
             (id, job_id, source, process_id, pid, status, claimed_at,
              started_at, finished_at)
           VALUES ('old', 'job-old', 'scheduler', 'p', 1, 'completed',
                   '2026-12-05T10:00:00+00:00', '2026-12-05T10:00:00+00:00',
                   '2026-12-05T10:00:02+00:00')"""
    )
    raw.commit()

    executions._initialize_schema(raw)
    raw.row_factory = sqlite3.Row
    sql = raw.execute(
        "SELECT sql FROM sqlite_master WHERE name='executions'"
    ).fetchone()[0]
    assert "'missed'" in sql and "'cancelled'" in sql
    [row] = [dict(r) for r in raw.execute(
        "SELECT day, job_id, runs, completed, duration_sum_ms FROM execution_daily")]
    assert row == {"day": "2026-12-05", "job_id": "job-old", "runs": 1,
                   "completed": 1, "duration_sum_ms": 2000}
    raw.close()


def test_profile_zone_drives_the_day_not_a_hardcoded_zone(monkeypatch, tmp_path):
    """A New York profile's midnight owns the day: no +08:00 hardcode."""
    executions = _point_ledger(monkeypatch, tmp_path)
    monkeypatch.setattr(
        executions, "_hermes_now", lambda: datetime.now(ZoneInfo("America/New_York"))
    )
    record = executions.create_execution(
        "job-ny", source="builtin", scheduled_instant="2026-12-06T04:30:00+00:00"
    )
    executions.finish_execution(record["id"], success=True)

    [row] = _daily(
        executions, "SELECT day, runs FROM execution_daily WHERE job_id='job-ny'"
    )
    # 04:30Z is 23:30 on 12-05 in New York, but 12:30 on 12-06 in Shanghai.
    assert (row["day"], row["runs"]) == ("2026-12-05", 1)


def test_fallback_zone_keeps_dst_rules(monkeypatch, tmp_path):
    """No configured zone: the host's named zone keeps its DST history."""
    executions = _point_ledger(monkeypatch, tmp_path)
    monkeypatch.setenv("TZ", "America/New_York")
    # hermes_time returns a fixed offset when no zone is configured; winter is -05:00.
    monkeypatch.setattr(
        executions,
        "_hermes_now",
        lambda: datetime(2026, 12, 7, 12, 0, tzinfo=timezone(timedelta(hours=-5))),
    )
    # 00:30 on 11-01 was still EDT (-04:00); a fixed -05:00 zone would say 10-31.
    assert executions._local_day("2026-11-01T00:30:00-04:00") == "2026-11-01"


def test_zone_change_between_fold_and_settle_corrects_the_folded_cell(
    monkeypatch, tmp_path
):
    """The fold day is persisted, so a later zone change cannot double-count."""
    executions = _point_ledger(monkeypatch, tmp_path)
    record = executions.create_execution(
        "job-zone", source="builtin", scheduled_instant="2026-12-07T04:30:00+00:00"
    )
    executions.mark_execution_running(record["id"])
    assert executions.give_up_execution(record["id"], reason="firer gave up")
    # 04:30Z on 12-07 is 12:30 in Shanghai (the fold clock) and 23:30 on
    # 12-06 in New York (the settle clock below).
    [folded] = _daily(
        executions, "SELECT day FROM execution_daily WHERE job_id='job-zone'"
    )
    assert folded["day"] == "2026-12-07"

    monkeypatch.setattr(
        executions, "_hermes_now", lambda: datetime.now(ZoneInfo("America/New_York"))
    )
    assert executions.recover_receipted_execution(
        record["id"], "job-zone", success=True
    ) is not None

    raw, agg = _buckets(executions, "job-zone")
    assert agg == raw == {"runs": 1, "completed": 1, "failed": 0, "unknown": 0}
    [cell] = _daily(
        executions,
        "SELECT day, runs, completed, unknown FROM execution_daily"
        " WHERE job_id='job-zone'",
    )
    assert cell == {"day": "2026-12-07", "runs": 1, "completed": 1, "unknown": 0}


def test_ninety_day_boundary_keeps_the_oldest_retained_day(monkeypatch, tmp_path):
    """The cutoff is inclusive: the day exactly 90 days old survives."""
    executions = _point_ledger(monkeypatch, tmp_path)
    today = executions._hermes_now().date()
    keep = (today - timedelta(days=executions.EXECUTION_DAILY_RETENTION_DAYS)).isoformat()
    drop = (
        today - timedelta(days=executions.EXECUTION_DAILY_RETENTION_DAYS + 1)
    ).isoformat()
    with executions._transaction() as conn:
        conn.execute(
            "INSERT INTO execution_daily (day, job_id, runs, completed)"
            " VALUES (?, 'job-keep', 1, 1)",
            (keep,),
        )
        conn.execute(
            "INSERT INTO execution_daily (day, job_id, runs, completed)"
            " VALUES (?, 'job-drop', 1, 1)",
            (drop,),
        )

    executions.finish_execution(
        executions.create_execution("job-new", source="builtin")["id"], success=True
    )

    days = {row["day"] for row in _daily(executions, "SELECT day FROM execution_daily")}
    assert keep in days
    assert drop not in days


def test_backfill_retry_adds_unfolded_legacy_rows_to_an_existing_cell(
    monkeypatch, tmp_path
):
    """A cell already written after the upgrade still gets the legacy rows."""
    executions = _point_ledger(monkeypatch, tmp_path)
    path = tmp_path / "cron" / "executions.db"
    executions.create_execution("seed", source="builtin")  # schema + first backfill
    raw = sqlite3.connect(path)
    raw.row_factory = sqlite3.Row
    raw.execute("DELETE FROM execution_daily")
    raw.execute("DELETE FROM execution_daily_meta")
    day = "2026-12-05"
    # A post-upgrade fold already counted one attempt in this cell ...
    raw.execute(
        """INSERT INTO executions
             (id, job_id, source, process_id, pid, status, claimed_at,
              started_at, finished_at, scheduled_instant, rollup_day)
           VALUES ('folded', 'job-1', 'scheduler', 'p', 1, 'completed',
                   '2026-12-05T10:00:00+08:00', '2026-12-05T10:00:00+08:00',
                   '2026-12-05T10:00:02+08:00', '2026-12-05T02:00:00+00:00', ?)""",
        (day,),
    )
    raw.execute(
        """INSERT INTO execution_daily
             (day, job_id, runs, completed, duration_sum_ms, duration_max_ms,
              first_started_at, last_finished_at, source)
           VALUES (?, 'job-1', 1, 1, 2000, 2000,
                   '2026-12-05T10:00:00+08:00', '2026-12-05T10:00:02+08:00', 'ledger')""",
        (day,),
    )
    # ... and a legacy row was never folded.
    raw.execute(
        """INSERT INTO executions
             (id, job_id, source, process_id, pid, status, claimed_at,
              started_at, finished_at, scheduled_instant)
           VALUES ('legacy', 'job-1', 'scheduler', 'p', 1, 'failed',
                   '2026-12-05T11:00:00+08:00', '2026-12-05T11:00:00+08:00',
                   '2026-12-05T11:00:01+08:00', '2026-12-05T03:00:00+00:00')"""
    )
    raw.commit()

    executions._initialize_schema(raw)

    [cell] = [dict(r) for r in raw.execute(
        "SELECT runs, completed, failed, first_started_at FROM execution_daily"
        " WHERE day=? AND job_id='job-1'", (day,))]
    assert cell == {
        "runs": 2,
        "completed": 1,
        "failed": 1,
        "first_started_at": "2026-12-05T10:00:00+08:00",
    }
    legacy_day = raw.execute(
        "SELECT rollup_day FROM executions WHERE id='legacy'"
    ).fetchone()[0]
    assert legacy_day == day
    raw.close()

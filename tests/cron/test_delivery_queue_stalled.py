"""A pending delivery nobody ever claimed must be visible, not just green status."""

from datetime import timedelta


def test_stalled_pending_reports_only_old_unclaimed_rows(tmp_path, monkeypatch):
    from cron import delivery_queue as queue
    from hermes_time import now

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert queue.stalled_pending() == []  # no queue file yet, and none is created
    assert not queue.queue_path().exists()

    queue.enqueue("old", {"id": "job"}, "content")
    queue.enqueue("new", {"id": "job"}, "content")
    queue.enqueue("claimed", {"id": "job"}, "content")
    old = (now() - timedelta(hours=2)).isoformat()
    with queue._transaction() as conn:
        conn.execute("UPDATE deliveries SET created_at=? WHERE execution_id='old'", (old,))
        conn.execute(
            "UPDATE deliveries SET created_at=?, owner_pid=1, status='delivering' "
            "WHERE execution_id='claimed'", (old,))

    stalled = queue.stalled_pending()
    assert [row["execution_id"] for row in stalled] == ["old"]


def test_cron_doctor_flags_a_stalled_queue(tmp_path, monkeypatch, capsys):
    from cron import delivery_queue as queue
    from hermes_cli.cron import cron_doctor
    from hermes_time import now

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert cron_doctor() == 0
    queue.enqueue("old", {"id": "job"}, "content")
    with queue._transaction() as conn:
        conn.execute("UPDATE deliveries SET created_at=?", ((now() - timedelta(hours=2)).isoformat(),))
    assert cron_doctor() == 1
    assert "nothing is draining the queue" in capsys.readouterr().out


def test_stalled_pending_orders_age_by_instant_across_offsets(tmp_path, monkeypatch):
    """A row from the first pass of a DST fall-back is old by epoch even if its text sorts late."""
    from datetime import datetime, timezone
    from zoneinfo import ZoneInfo

    from cron import delivery_queue as queue

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    tz = ZoneInfo("America/Toronto")
    first = datetime(2026, 11, 1, 1, 10, tzinfo=tz, fold=0)   # 01:10 EDT
    now = datetime(2026, 11, 1, 1, 20, tzinfo=tz, fold=1)     # 01:20 EST, 4,200 s later
    monkeypatch.setattr(queue, "_hermes_now", lambda: now)
    queue.enqueue("fold", {"id": "job"}, "content")
    with queue._transaction() as conn:
        conn.execute("UPDATE deliveries SET created_at=?", (first.isoformat(),))
    assert [r["execution_id"] for r in queue.stalled_pending()] == ["fold"]
    assert now.astimezone(timezone.utc) > first.astimezone(timezone.utc)


def test_stalled_pending_finds_rows_under_a_home_with_query_characters(tmp_path, monkeypatch):
    from datetime import timedelta
    from cron import delivery_queue as queue
    from hermes_time import now

    home = tmp_path / "home-with-?-and-#-mark"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    queue.enqueue("old", {"id": "job"}, "content")
    with queue._transaction() as conn:
        conn.execute("UPDATE deliveries SET created_at=?", ((now() - timedelta(hours=2)).isoformat(),))
    assert [r["execution_id"] for r in queue.stalled_pending()] == ["old"]


def test_cron_doctor_warns_when_the_queue_cannot_be_read(tmp_path, monkeypatch, capsys):
    from cron import delivery_queue as queue
    from hermes_cli.cron import cron_doctor

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    queue.queue_path().parent.mkdir(parents=True, exist_ok=True)
    queue.queue_path().write_bytes(b"not a sqlite database" * 50)
    assert cron_doctor() == 1
    out = capsys.readouterr().out
    assert "could not be inspected" in out and "found no issues" not in out

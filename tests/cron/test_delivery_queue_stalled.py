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

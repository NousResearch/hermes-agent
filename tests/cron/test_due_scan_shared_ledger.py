"""The due scan reads executions.db over one connection, not one per enabled job (#133883), and a
lookup on that connection answers exactly what a fresh one would."""

import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta, UTC
from pathlib import Path

import pytest

from cron import executions, jobs, occurrences

_COMPLETE = """
import sys
from pathlib import Path
from cron import executions
executions.EXECUTIONS_FILE = Path(sys.argv[1])
row = executions.create_execution(sys.argv[2], source="builtin", scheduled_instant=sys.argv[3])
executions.finish_execution(row["id"], success=True)
"""


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    path = tmp_path / "cron" / "executions.db"
    monkeypatch.setattr(executions, "EXECUTIONS_FILE", path)
    with jobs.use_cron_store(path.parent):
        yield path


def test_due_scan_opens_the_ledger_once(ledger, monkeypatch):
    later = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
    jobs.save_jobs([
        {"id": f"job-{i}", "name": f"job-{i}", "prompt": "x", "enabled": True,
         "state": "scheduled", "schedule": {"kind": "interval", "minutes": 60},
         "next_run_at": later} for i in range(12)])
    opened, connect = [], executions._connect
    monkeypatch.setattr(executions, "_connect", lambda: opened.append(connect()) or opened[-1])

    assert jobs.get_due_jobs() == []

    assert len(opened) == 1
    with pytest.raises(sqlite3.ProgrammingError):
        opened[0].execute("SELECT 1")  # closed with the scan


def test_shared_lookup_answers_like_a_fresh_connection(ledger, caplog):
    slot = (datetime.now(UTC) - timedelta(minutes=1)).isoformat()
    job = {"id": "job"}
    with occurrences.shared_ledger_connection():
        assert not occurrences.completed_occurrence(job, slot)
        # Another process finishes the run between two jobs of the same scan.
        subprocess.run([sys.executable, "-c", _COMPLETE, str(ledger), "job", slot],
                       cwd=Path(__file__).resolve().parents[2], stdin=subprocess.DEVNULL, check=True)
        assert occurrences.completed_occurrence(job, slot)
        # The connection breaks mid-scan: the finished run must still count as finished.
        occurrences._scan_ledger.conn.close()
        assert occurrences.completed_occurrence(job, slot)
    assert "Cannot check completed occurrence" not in caplog.text

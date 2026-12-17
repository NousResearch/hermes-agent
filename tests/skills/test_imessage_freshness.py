"""Invariant: an iMessage read is labelled with its source and age, never as live."""
import json
import os
import runpy
import subprocess
import sys
import time
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "skills/apple/imessage/scripts/imsg_freshness.py"


def _run(stdin: str, *args: str) -> str:
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        input=stdin, capture_output=True, text=True, encoding="utf-8", timeout=30, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip()


def test_old_database_copy_is_labelled_not_refreshed_with_refresh_offer(tmp_path):
    db = tmp_path / "chat.db"
    db.write_bytes(b"")
    two_days_ago = time.time() - 2 * 86400
    os.utime(db, (two_days_ago, two_days_ago))
    history = "\n".join(json.dumps(m) for m in [
        {"id": 1, "text": "running late", "created_at": "2026-12-14T09:00:00Z"},
        {"id": 2, "text": "see you at 6", "created_at": "2026-12-15T08:30:00Z"},
    ])

    label = _run(history, "--db", str(db))

    assert label.startswith("Not refreshed since ")
    assert f"Messages database {db}" in label
    assert "newest message 2026-12-15 08:30 UTC" in label
    assert "Refresh:" in label
    assert "live" not in label.lower()


def test_unknown_timestamps_stay_unknown(tmp_path):
    label = _run('{"id": 3, "text": "no date here"}\n', "--db", str(tmp_path / "missing.db"))

    assert label.startswith("Age unknown")
    assert "newest message unknown" in label
    assert "database last written unknown" in label
    # A fresh copy reads "As of", never "live" or "current".
    db = tmp_path / "chat.db"
    db.write_bytes(b"")
    fresh = runpy.run_path(str(SCRIPT))["freshness_label"]([], db, stale_after_hours=24)
    assert fresh.startswith("As of ") and "live" not in fresh.lower()

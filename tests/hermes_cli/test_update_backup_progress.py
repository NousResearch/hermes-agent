"""``hermes update`` keeps reporting while a full backup runs.

Desktop calls a remote update failed after six minutes without new output (#137848).
"""

import re
import threading
import zipfile
from pathlib import Path

import pytest

from hermes_cli import backup, backup_staging, update_cmd_maint
from hermes_cli.sizefmt import format_bytes
from tests.waiting import wait_until

PROGRESS = "still backing up"


@pytest.fixture
def home(tmp_path, monkeypatch):
    root = tmp_path / ".hermes"
    root.mkdir()
    (root / "config.yaml").write_text("model: {}\n")
    (root / "big.bin").write_bytes(b"x" * 4096)
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setattr(update_cmd_maint, "_BACKUP_PROGRESS_SECONDS", 0.01)
    return root


def test_a_long_backup_reports_what_it_has_saved_before_it_finishes(home, monkeypatch, capsys):
    write_file, output = backup._write_zip_file, []

    def seen() -> str:
        output.append(capsys.readouterr().out)
        return "".join(output)

    def slow_write(zf, path, arcname):
        write_file(zf, path, arcname)
        if arcname == "big.bin":
            zf.fp.flush()
            wait_until(lambda: PROGRESS in seen(), what="a progress line while the backup runs")

    monkeypatch.setattr(backup, "_write_zip_file", slow_write)
    update_cmd_maint._run_full_backup()

    before_done, done, _ = seen().partition("Saved:")
    assert PROGRESS in before_done
    assert done
    [archive] = (home / "backups").glob("pre-update-*.zip")
    assert "big.bin" in zipfile.ZipFile(archive).namelist()


def test_only_growth_counts_as_progress(monkeypatch, capsys):
    archive, large_db, small_db = Path("a/archive.partial"), Path("b/snapshot.db"), Path("c/snapshot.db")
    samples = iter([
        {archive: 100},
        {archive: 100},
        {archive: 300},
        {archive: 300, large_db: 90},
        {archive: 300},  # its snapshot was removed
        {archive: 300, small_db: 10},
        {archive: 200},  # a member that failed was dropped
        {},  # published
    ])
    exhausted = threading.Event()

    def next_sizes():
        sizes = next(samples, None)
        if sizes is None:
            exhausted.set()
        return sizes or {}

    monkeypatch.setattr(update_cmd_maint, "_BACKUP_PROGRESS_SECONDS", 0.01)
    monkeypatch.setattr(backup_staging, "active_staging_sizes", next_sizes)
    with update_cmd_maint._backup_progress():
        assert exhausted.wait(10)

    shown = re.findall(r"\((.+) saved so far\)", capsys.readouterr().out)
    assert shown == [format_bytes(size) for size in (100, 300, 300, 300)]


def test_the_backup_still_runs_when_no_thread_can_start(home, monkeypatch, capsys):
    def no_threads(self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, "start", no_threads)
    update_cmd_maint._run_full_backup()

    assert "Saved:" in capsys.readouterr().out
    assert list((home / "backups").glob("pre-update-*.zip"))

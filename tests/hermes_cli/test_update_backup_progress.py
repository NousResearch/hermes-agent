"""``hermes update`` keeps reporting while a full backup runs.

Desktop calls a remote update failed after six minutes without new output (#137848).
"""

import zipfile

import pytest

from hermes_cli import backup, backup_staging, update_cmd_maint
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


def test_a_backup_that_stops_growing_goes_quiet(monkeypatch, capsys):
    polls = []

    def stuck():
        polls.append(None)
        return {"archive.partial": 1024}

    monkeypatch.setattr(update_cmd_maint, "_BACKUP_PROGRESS_SECONDS", 0.01)
    monkeypatch.setattr(backup_staging, "active_staging_sizes", stuck)
    with update_cmd_maint._backup_progress():
        wait_until(lambda: len(polls) >= 5, what="several checks of a stuck backup")

    assert capsys.readouterr().out.count(PROGRESS) == 1

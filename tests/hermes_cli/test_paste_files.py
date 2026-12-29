"""Collapsed-paste files are removed after seven days.

A large paste is saved to ``<home>/pastes/paste_<n>_<time>.txt`` and nothing ever deleted it: a pasted
log or key stayed on disk for good, also after its session was deleted. The files now go after seven
days: when the classic CLI starts, when the Ink TUI collapses the next paste, and in the gateway's
hourly sweep. Only regular ``paste_*.txt`` files in that folder are deleted, and no link is followed.
"""

import os
import time
from pathlib import Path
from types import SimpleNamespace

from hermes_cli.paste_files import remove_old_paste_files

EIGHT_DAYS, SIX_DAYS = 8 * 24 * 3600, 6 * 24 * 3600


def _aged(path: Path, age_seconds: int, text: str = "pasted") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    then = time.time() - age_seconds
    os.utime(path, (then, then))
    return path


def test_only_week_old_paste_files_are_removed(tmp_path):
    pastes = tmp_path / "pastes"
    old = _aged(pastes / "paste_1_101010.txt", EIGHT_DAYS)
    recent = _aged(pastes / "paste_2_111111.txt", SIX_DAYS)
    share_state = _aged(pastes / "pending.json", EIGHT_DAYS, "[]")
    other_names = [_aged(pastes / name, EIGHT_DAYS) for name in ("notes.txt", "paste_3_121212.md", "my_paste_4.txt")]
    folder = pastes / "paste_5_131313.txt"
    _aged(folder / "inner.txt", EIGHT_DAYS)
    os.utime(folder, (time.time() - EIGHT_DAYS,) * 2)

    assert remove_old_paste_files(tmp_path) == 1

    assert not old.exists()
    assert recent.read_text(encoding="utf-8") == "pasted"  # a message not sent yet still has its text
    assert share_state.exists() and all(path.exists() for path in other_names)
    assert (folder / "inner.txt").exists()


def test_a_home_without_a_paste_folder_gets_none(tmp_path):
    assert remove_old_paste_files(tmp_path) == 0
    assert not (tmp_path / "pastes").exists()


def test_a_linked_paste_file_is_skipped_and_its_target_kept(tmp_path):
    target = _aged(tmp_path / "elsewhere" / "paste_9_000000.txt", EIGHT_DAYS)
    link = tmp_path / "home" / "pastes" / "paste_1_101010.txt"
    link.parent.mkdir(parents=True)
    link.symlink_to(target)
    os.utime(link, (time.time() - EIGHT_DAYS,) * 2, follow_symlinks=False)

    assert remove_old_paste_files(tmp_path / "home") == 0
    assert link.is_symlink() and target.exists()


def test_a_linked_paste_folder_is_left_alone(tmp_path):
    target = _aged(tmp_path / "elsewhere" / "paste_1_101010.txt", EIGHT_DAYS)
    (tmp_path / "home").mkdir()
    (tmp_path / "home" / "pastes").symlink_to(target.parent, target_is_directory=True)

    assert remove_old_paste_files(tmp_path / "home") == 0
    assert target.exists()


def test_classic_cli_start_removes_week_old_paste_files(tmp_path, monkeypatch):
    import cli as cli_mod
    import hermes_cli.plugins_idle_tasks as idle_tasks

    old = _aged(tmp_path / "pastes" / "paste_1_101010.txt", EIGHT_DAYS)
    recent = _aged(tmp_path / "pastes" / "paste_2_111111.txt", SIX_DAYS)
    monkeypatch.setattr(cli_mod, "_hermes_home", tmp_path)
    monkeypatch.setattr(idle_tasks, "run_idle_jobs", lambda **_kw: None)

    cli_mod.HermesCLI._run_startup_maintenance(SimpleNamespace(_console_print=lambda _msg: None))

    assert not old.exists() and recent.exists()

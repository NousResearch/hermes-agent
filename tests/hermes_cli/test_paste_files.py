"""Collapsed-paste files are removed after seven days.

A large paste is saved to ``<home>/pastes/paste_<n>_<time>.txt`` and nothing ever deleted it: a pasted
log or key stayed on disk for good, also after its session was deleted. The files now go after seven
days: when the classic CLI starts, when the Ink TUI collapses the next paste, and in the gateway's
hourly sweep. Only regular ``paste_*.txt`` files in that folder are deleted, and no link is followed.
"""

import os
import queue
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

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


@pytest.fixture
def shell(tmp_path, monkeypatch):
    """A classic CLI over ``tmp_path`` with a real composer buffer, wired like the running app."""
    import cli as cli_mod
    import hermes_cli.plugins_idle_tasks as idle_tasks
    from hermes_cli.config_defaults import DEFAULT_CONFIG
    from hermes_cli.goals import GoalManager
    from hermes_cli.loops import LoopManager

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(cli_mod, "_hermes_home", tmp_path)
    monkeypatch.setattr(cli_mod, "_cprint", lambda *_a, **_kw: None)
    monkeypatch.setattr(idle_tasks, "run_idle_jobs", lambda **_kw: None)
    obj = object.__new__(cli_mod.HermesCLI)
    obj.config, obj.session_id, obj.conversation_history = DEFAULT_CONFIG, "s1", []
    obj._tui_paste_counter = obj._tui_prev_text_len = obj._tui_prev_newline_count = 0
    obj._tui_paste_just_collapsed = obj._skip_paste_collapse = obj._agent_running = False
    obj._attached_images, obj._pending_input = [], queue.Queue()
    obj._console_print = lambda *_a, **_kw: None
    loops, goals = LoopManager("s1"), GoalManager("s1")
    obj._get_loop_manager, obj._get_goal_manager = lambda: loops, lambda: goals
    obj._get_heartbeat_manager = lambda: None
    return obj


def _composer(shell, text):
    """The composer after pasting *text*, plus the paste's file, already eight days old."""
    from prompt_toolkit.buffer import Buffer

    buf = Buffer(on_text_changed=shell._tui_on_text_changed)
    app = SimpleNamespace(invalidate=lambda: None, current_buffer=buf)
    shell._tui_handle_paste(SimpleNamespace(data=text, current_buffer=buf, app=app))
    [path] = (Path(os.environ["HERMES_HOME"]) / "pastes").glob("paste_*.txt")
    os.utime(path, (time.time() - EIGHT_DAYS,) * 2)
    assert "[Pasted text #" in buf.text
    return buf, path, SimpleNamespace(app=app, current_buffer=buf)


PASTE = "\n".join(f"line {n}" for n in range(60))


@pytest.mark.parametrize("before, command, clear", [
    ((), "/loop 1d --later {}", "/loop stop"),
    ((), "/goal {}", "/goal clear"),
    (("/goal ship it",), "/goal add {}", "/goal clear"),
], ids=["loop", "goal", "criterion"])
def test_a_saved_loop_or_goal_keeps_its_paste_until_it_is_cleared(shell, before, command, clear):
    def run(text):
        (shell._handle_loop_command if text.startswith("/loop") else shell._handle_goal_command)(text)

    buf, path, _event = _composer(shell, PASTE)
    for text in (*before, command.format(buf.text)):
        run(text)

    shell._run_startup_maintenance()
    loop, goal = shell._get_loop_manager().state, shell._get_goal_manager().state
    saved = loop.prompt if loop else (goal.subgoals or [goal.goal])[-1]
    assert shell._expand_paste_references(saved) == PASTE  # every later run still sends the text

    run(clear)
    shell._run_startup_maintenance()
    assert not path.exists()


def test_a_heartbeat_saved_before_loop_replaced_it_keeps_its_paste(shell, tmp_path):
    from hermes_cli.heartbeat import HeartbeatManager

    buf, path, _event = _composer(shell, PASTE)
    HeartbeatManager("s1").set(buf.text, 3600)

    assert remove_old_paste_files(tmp_path) == 0
    assert path.exists()


def test_an_unreadable_session_store_keeps_every_old_paste(tmp_path):
    old = _aged(tmp_path / "pastes" / "paste_1_101010.txt", EIGHT_DAYS)
    (tmp_path / "state.db").write_bytes(b"not a database" * 400)

    assert remove_old_paste_files(tmp_path) == 0
    assert old.exists()


def test_a_store_linked_to_a_drive_that_is_away_keeps_every_old_paste(tmp_path):
    old = _aged(tmp_path / "pastes" / "paste_1_101010.txt", EIGHT_DAYS)
    (tmp_path / "state.db").symlink_to(tmp_path / "unmounted" / "state.db")

    assert remove_old_paste_files(tmp_path) == 0
    assert old.exists()


def test_a_locked_session_store_keeps_every_old_paste_without_a_wait(shell, tmp_path):
    import sqlite3
    from hermes_cli.goals.manager import _DB_CACHE, _release_session_db

    _buf, path, _event = _composer(shell, PASTE)
    shell._handle_goal_command("/goal ship it")
    _release_session_db(_DB_CACHE.pop(str(tmp_path)))
    holder = sqlite3.connect(tmp_path / "state.db", isolation_level=None)
    try:
        holder.execute("PRAGMA locking_mode=EXCLUSIVE")
        holder.execute("PRAGMA journal_mode=DELETE")
        holder.execute("BEGIN EXCLUSIVE")
        started = time.monotonic()
        assert remove_old_paste_files(tmp_path) == 0
        waited = time.monotonic() - started
    finally:
        holder.close()
    assert path.exists() and waited < 1.5
    assert remove_old_paste_files(tmp_path) == 1  # the next pass


def test_a_discarded_draft_is_recalled_in_full_after_its_paste_file_is_gone(shell):
    buf, path, event = _composer(shell, PASTE)
    shell._tui_handle_double_escape(event)
    shell._run_startup_maintenance()

    assert not path.exists() and buf.text == ""
    assert buf.history.get_strings() == [PASTE]


def test_a_command_run_beside_the_turn_is_recalled_in_full(shell, monkeypatch):
    buf, path, event = _composer(shell, PASTE)
    buf.text = f"/steer {buf.text}"
    shell._agent_running, seen = True, []
    monkeypatch.setattr(shell, "process_command", lambda text: seen.append(text) or True, raising=False)
    assert shell._tui_enter_inline_command(event, buf.text, False) is True
    shell._run_startup_maintenance()

    assert len(seen) == 1 and not path.exists()
    assert buf.history.get_strings() == [f"/steer {PASTE}"]

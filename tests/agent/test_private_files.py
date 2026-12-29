"""Files Hermes writes a conversation into are created owner-only, whatever the umask (#77472)."""

import os
import threading
import types
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pytest

from agent import private_files

pytestmark = pytest.mark.platforms("posix")


def _trajectory(home: Path) -> Path:
    from agent.trajectory import save_trajectory

    save_trajectory([{"from": "human", "value": "hi"}], "m", True)
    return Path("trajectory_samples.jsonl")


def _moa_trace(home: Path) -> Path:
    from agent.moa_trace import save_moa_turn

    with patch("hermes_cli.config.load_config", return_value={"moa": {"save_traces": True}}):
        save_moa_turn(
            session_id="s", preset_name="p", reference_outputs=[], aggregator_label="a", aggregator_model="m",
            aggregator_provider="p", aggregator_temperature=0, aggregator_output="yes", aggregator_streamed=False,
            aggregator_input_messages=[{"role": "user", "content": "hi"}],
        )
    return home / "moa-traces" / "s.jsonl"


def _cli_save(home: Path, command: str = "/save json") -> Path:
    import cli

    stub = types.SimpleNamespace(conversation_history=[{"role": "user", "content": "hi"}], model="m",
                                 session_id="s", session_start=datetime(2031, 1, 1))
    cli.HermesCLI.save_conversation(stub, command)
    return next((home / "sessions" / "saved").glob("*.json"), None) or Path("mine.json")


def _tui_save(home: Path) -> Path:
    from tui_gateway import server

    server._sessions["sid"] = {
        "agent": types.SimpleNamespace(model="m", session_id="s"), "session_key": "k", "created_at": 1.0,
        "history": [{"role": "user", "content": "hi"}], "history_lock": threading.Lock(),
    }
    try:
        return Path(server._methods["session.save"]("1", {"session_id": "sid"})["result"]["file"])
    finally:
        server._sessions.pop("sid", None)


WRITERS = [_trajectory, _moa_trace, _cli_save, _tui_save]


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_MANAGED", raising=False)
    monkeypatch.setattr(private_files, "_container_or_chmod_skipped", lambda: False)
    monkeypatch.chdir(tmp_path)
    before = os.umask(0o022)
    yield home
    os.umask(before)


def _mode(path: Path) -> int:
    return path.stat().st_mode & 0o777


@pytest.mark.parametrize("write", WRITERS)
def test_a_new_conversation_file_is_owner_only(home, write):
    assert _mode(write(home)) == 0o600


@pytest.mark.parametrize("shared", ["managed", "container"])
@pytest.mark.parametrize("write", WRITERS)
def test_installs_that_share_files_between_accounts_keep_the_umask(home, monkeypatch, write, shared):
    if shared == "managed":
        monkeypatch.setenv("HERMES_MANAGED", "nixos")
    else:
        monkeypatch.setattr(private_files, "_container_or_chmod_skipped", lambda: True)
    assert _mode(write(home)) == 0o644


def test_a_save_to_a_path_the_user_typed_keeps_the_umask(home):
    saved = _cli_save(home, "/save json mine.json")
    assert saved == Path("mine.json") and _mode(saved) == 0o644


def test_a_trajectory_file_the_user_opened_up_stays_so(home):
    path = _trajectory(home)
    path.chmod(0o640)
    _trajectory(home)
    assert _mode(path) == 0o640 and len(path.read_text(encoding="utf-8").splitlines()) == 2


def test_the_tui_launcher_tells_the_client_which_rule_applies(home, monkeypatch):
    """The TUI writes its ``/save`` file itself (``ui-tui/src/lib/sessionExport.ts``)."""
    from hermes_cli.main_tui_launch import _apply_tui_python_env

    env = {"HERMES_CWD": str(home)}
    _apply_tui_python_env(env)
    assert env["HERMES_TUI_OWNER_ONLY_FILES"] == "1"
    monkeypatch.setenv("HERMES_MANAGED", "nixos")
    _apply_tui_python_env(env)
    assert env["HERMES_TUI_OWNER_ONLY_FILES"] == "0"

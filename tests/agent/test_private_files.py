"""Files Hermes writes a conversation into are created owner-only, whatever the umask (#77472)."""

import os
import threading
import types
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pytest

from agent import private_files
from agent.runtime_scope import bind_state, scope_for_profile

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


def _tui_save(home: Path, **session) -> Path:
    from tui_gateway import server

    server._sessions["sid"] = {
        "agent": types.SimpleNamespace(model="m", session_id="s"), "session_key": "k", "created_at": 1.0,
        "history": [{"role": "user", "content": "hi"}], "history_lock": threading.Lock(), **session,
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
    for name in ("HERMES_MANAGED", "HERMES_CONTAINER", "HERMES_SKIP_CHMOD"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(private_files, "_detect_container", lambda: False)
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
        monkeypatch.setattr(private_files, "_detect_container", lambda: True)
    assert _mode(write(home)) == 0o644


def _other_tui_save(launch: Path, other: Path) -> Path:
    return _tui_save(launch, profile_home=str(other))


def _other_trajectory(launch: Path, other: Path) -> Path:
    with bind_state(scope_for_profile(other), hydrate_secrets=False):
        return _trajectory(other)


@pytest.mark.parametrize("write", [_other_tui_save, _other_trajectory])
@pytest.mark.parametrize("marked, managed_env, mode", [
    ("other", None, 0o644),      # the other profile's own marker
    ("launch", None, 0o600),     # the launch profile's marker says nothing about the other one
    ("other", "false", 0o644),   # nor does an opt-out of the launch process undo the other one's
    (None, "nixos", 0o644),      # a managed service covers every profile it serves
    (None, None, 0o600),
])
def test_a_file_of_another_profile_follows_that_profile(home, monkeypatch, write, marked, managed_env, mode):
    other = home / "profiles" / "other"
    other.mkdir(parents=True)
    if marked:
        ({"launch": home, "other": other}[marked] / ".managed").write_text("nixos", encoding="utf-8")
    if managed_env:
        monkeypatch.setenv("HERMES_MANAGED", managed_env)
    assert _mode(write(home, other)) == mode


def test_the_administrators_env_beats_the_env_of_the_other_profile(home, monkeypatch):
    other = home / "profiles" / "other"
    other.mkdir(parents=True)
    (other / ".env").write_text("HERMES_MANAGED=false\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED", "nixos")
    assert _mode(_other_tui_save(home, other)) == 0o600
    monkeypatch.setattr("hermes_cli.env_loader.managed_dotenv_keys", lambda: frozenset({"HERMES_MANAGED"}))
    (other / "sessions" / "saved").rename(other / "before")
    assert _mode(_other_tui_save(home, other)) == 0o644


@pytest.mark.parametrize("marked, mode", [(False, 0o600), (True, 0o644)])
def test_an_opt_out_does_not_undo_the_marker_of_the_home(home, monkeypatch, marked, mode):
    monkeypatch.setenv("HERMES_MANAGED", "false")
    if marked:
        (home / ".managed").touch()
    assert _mode(_trajectory(home)) == mode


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

"""Files Hermes writes a conversation into are created owner-only, whatever the umask (#77472)."""

import importlib.util
import os
import threading
import types
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pytest

from agent import private_files
from agent.runtime_scope import bind_state, scope_for_profile
from hermes_cli import env_loader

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


@pytest.mark.parametrize("administrator, mode", [
    ("", 0o600),
    ("HERMES_MANAGED=nixos\n", 0o644),
    ("HERMES_MANAGED=${CHECKOUT_MODE:-false}\n", 0o644),  # loaded after the checkout's .env, so it sees it
    ("HERMES_MANAGED=${OWN_MODE:-nixos}\n", 0o600),  # the profile's own .env is loaded before it, so it does not
])
def test_the_administrators_env_beats_the_env_of_the_other_profile(home, tmp_path, monkeypatch, administrator, mode):
    other = home / "profiles" / "other"
    other.mkdir(parents=True)
    (other / ".env").write_text("HERMES_MANAGED=false\nOWN_MODE=${CHECKOUT_MODE:-false}\n", encoding="utf-8")
    policy = tmp_path / "policy"
    policy.mkdir()
    (policy / ".env").write_text(administrator, encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(policy))
    (tmp_path / ".env").write_text("CHECKOUT_MODE=nixos\n", encoding="utf-8")
    monkeypatch.setattr(private_files, "project_root_str", lambda: str(tmp_path))
    assert _mode(_other_tui_save(home, other)) == mode


@pytest.mark.parametrize("line, mode", [
    ("HERMES_MANAGED=${SHARED_MODE:-false}", 0o600),
    ("HERMES_SKIP_CHMOD=${SHARED_MODE:-}", 0o600),
    ("SHARED_MODE=nixos\nHERMES_MANAGED=${SHARED_MODE:-false}", 0o644),
])
def test_a_reference_in_the_other_profiles_env_is_expanded(home, monkeypatch, line, mode):
    monkeypatch.delenv("SHARED_MODE", raising=False)
    other = home / "profiles" / "other"
    other.mkdir(parents=True)
    (other / ".env").write_text(line + "\n", encoding="utf-8")
    assert _mode(_other_tui_save(home, other)) == mode


def _load_into_this_process(monkeypatch, *files: Path) -> None:
    """As ``load_hermes_dotenv`` does at start, the first file with override and the next one filling gaps."""
    monkeypatch.setattr(env_loader, "_DOTENV_PUBLISHED", {})
    monkeypatch.setattr(env_loader, "_LOADED_DOTENV_KEYS", set())
    for number, file in enumerate(files):
        env_loader._load_dotenv_with_fallback(file, override=number == 0, load_pass=1)


@pytest.mark.parametrize("write", [_other_tui_save, _other_trajectory])
@pytest.mark.parametrize("name", ["HERMES_MANAGED", "HERMES_CONTAINER", "HERMES_SKIP_CHMOD"])
@pytest.mark.parametrize("service, launch, checkout, own, mode", [
    ("nixos", "nixos", None, None, 0o644),
    ("nixos", "false", None, None, 0o644),
    ("nixos", None, "nixos", "UNRELATED=1", 0o644),
    ("nixos", "nixos", "nixos", "{name}=", 0o600),    # the profile's own .env still decides over the service
    (None, "nixos", None, None, 0o600),               # the launch profile's .env alone says nothing about another one
])
def test_a_switch_of_the_service_counts_when_a_dotenv_names_it_too(
        home, tmp_path, monkeypatch, write, name, service, launch, checkout, own, mode):
    other = home / "profiles" / "other"
    other.mkdir(parents=True)
    monkeypatch.setenv(name, service or "")  # so that what the load below writes is undone
    if service is None:
        monkeypatch.delenv(name)
    (home / ".env").write_text(f"{name}={launch}\n" if launch else "", encoding="utf-8")
    (tmp_path / ".env").write_text(f"{name}={checkout}\n" if checkout else "", encoding="utf-8")
    if own:
        (other / ".env").write_text(own.format(name=name) + "\n", encoding="utf-8")
    monkeypatch.setattr(private_files, "project_root_str", lambda: str(tmp_path))
    _load_into_this_process(monkeypatch, home / ".env", tmp_path / ".env")
    assert _mode(write(home, other)) == mode


@pytest.mark.parametrize("name", ["SHARED_MODE", "TZ"])  # a routed child keeps TZ from the launch profile's .env
@pytest.mark.parametrize("service, launch, mode", [
    ("nixos", "false", 0o644),
    (None, "nixos", 0o600),  # only the launch profile's .env has it
])
def test_a_reference_to_a_variable_of_the_service_is_expanded_when_a_dotenv_names_it_too(
        home, monkeypatch, name, service, launch, mode):
    other = home / "profiles" / "other"
    other.mkdir(parents=True)
    monkeypatch.setenv(name, service or "")  # so that what the load below writes is undone
    if service is None:
        monkeypatch.delenv(name)
    (home / ".env").write_text(f"{name}={launch}\n", encoding="utf-8")
    (other / ".env").write_text(f"HERMES_MANAGED=${{{name}:-false}}\n", encoding="utf-8")
    _load_into_this_process(monkeypatch, home / ".env")
    assert _mode(_other_tui_save(home, other)) == mode


@pytest.mark.parametrize("own, mode", [(None, 0o644), ("HERMES_SKIP_CHMOD=\n", 0o600)])
def test_the_env_of_the_checkout_counts_for_every_profile(home, tmp_path, monkeypatch, own, mode):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / ".env").write_text("HERMES_SKIP_CHMOD=1\n", encoding="utf-8")
    monkeypatch.setattr(private_files, "project_root_str", lambda: str(checkout))
    other = home / "profiles" / "other"
    other.mkdir(parents=True)
    if own:
        (other / ".env").write_text(own, encoding="utf-8")
    assert _mode(_other_tui_save(home, other)) == mode


@pytest.mark.parametrize("root_mode, marker, mode", [
    (0o2770, "nixos", 0o660),
    (0o2770, None, 0o600),
    (0o2770, "false", 0o600),
    (0o700, "home-manager", 0o600),   # one user's managed home
    (0o770, "nixos", 0o600),
    (0o2750, "nixos", 0o600),
])
def test_a_named_profile_in_a_shell_follows_the_group_shared_root(home, monkeypatch, root_mode, marker, mode):
    """NixOS marks only the main home, and only the services get ``HERMES_MANAGED``."""
    other = home / "profiles" / "other"
    other.mkdir(parents=True)
    if marker:
        (home / ".managed").write_text(marker, encoding="utf-8")
    os.chown(home, -1, os.getgid())  # macOS drops setgid for a group the user is not in
    home.chmod(root_mode)
    monkeypatch.setenv("HERMES_HOME", str(other))
    os.umask(0o007)
    assert _mode(_trajectory(other)) == mode


@pytest.mark.parametrize("spelling", ["link to the profile", "profile folder is a link"])
@pytest.mark.parametrize("marker, mode", [("nixos", 0o660), (None, 0o600)])
def test_a_linked_profile_follows_the_group_shared_root(home, tmp_path, monkeypatch, spelling, marker, mode):
    profile, elsewhere = home / "profiles" / "other", tmp_path / "elsewhere"
    if spelling == "link to the profile":
        profile.mkdir(parents=True)
        elsewhere.symlink_to(profile)
        active = elsewhere
    else:
        elsewhere.mkdir()
        profile.parent.mkdir()
        profile.symlink_to(elsewhere)
        active = profile
    if marker:
        (home / ".managed").write_text(marker, encoding="utf-8")
    os.chown(home, -1, os.getgid())  # macOS drops setgid for a group the user is not in
    home.chmod(0o2770)
    monkeypatch.setenv("HERMES_HOME", str(active))
    os.umask(0o007)
    assert _mode(_trajectory(active)) == mode


def _loaded_after_an_update(monkeypatch):
    spec = importlib.util.spec_from_file_location("private_files_after_update", private_files.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "_detect_container", lambda: False)
    return module


@pytest.mark.parametrize("marked, mode", [(False, 0o600), (True, 0o644)])
@pytest.mark.parametrize("started_on", ["v1.0.5", "v1.0.0"])
def test_a_process_from_before_an_update_can_write_for_another_profile(home, monkeypatch, started_on, marked, mode):
    """It keeps the ``env_loader`` it started with: no ``source_fill`` up to v1.0.5, fewer functions in v1.0.0."""
    if started_on == "v1.0.5":
        now = env_loader.resolve_home_dotenv_layers
        monkeypatch.setattr(env_loader, "resolve_home_dotenv_layers",
                            lambda home, *, include_managed=True, lookup_env=None: now(
                                home, include_managed=include_managed, lookup_env=lookup_env))
    else:
        monkeypatch.delattr(env_loader, "resolve_home_dotenv_layers")
        monkeypatch.delattr("hermes_cli.profile_env.is_process_home")
        monkeypatch.delattr("hermes_constants.profile_layout_root")
    other = home / "profiles" / "other"
    other.mkdir(parents=True)
    if marked:
        (other / ".managed").touch()
    _loaded_after_an_update(monkeypatch).write_private_text(other / "a.json", "{}", other)
    assert _mode(other / "a.json") == mode


def test_a_process_from_before_an_update_can_load_the_writers(home, monkeypatch):
    """It keeps the ``hermes_constants`` it started with and imports this module only at its first write."""
    monkeypatch.setattr("hermes_constants.get_managed_system", lambda home=None: None)
    module = _loaded_after_an_update(monkeypatch)
    module.write_private_text(home / "a.json", "{}")
    assert _mode(home / "a.json") == 0o600
    (home / ".managed").touch()
    module.write_private_text(home / "b.json", "{}")
    assert _mode(home / "b.json") == 0o644


@pytest.mark.parametrize("marked, mode", [(False, 0o600), (True, 0o644)])
def test_an_opt_out_does_not_undo_the_marker_of_the_home(home, monkeypatch, marked, mode):
    monkeypatch.setenv("HERMES_MANAGED", "false")
    if marked:
        (home / ".managed").touch()
    assert _mode(_trajectory(home)) == mode


def test_a_marker_that_cannot_be_read_still_counts(home):
    (home / ".managed").mkdir()
    assert _mode(_trajectory(home)) == 0o644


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

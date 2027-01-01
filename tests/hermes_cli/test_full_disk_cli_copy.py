"""CLI failures on a full disk name the disk: not the model connection, not a traceback."""

import errno

import pytest

import storage_space
import storage_user_copy
from hermes_cli.cli_chat_error_copy import agent_init_failure_message
from hermes_cli.disk_full import survives_full_disk
from hermes_cli.gateway_client import DISCONNECTED, GatewayClientError, GatewayRPCError, GatewayUnavailableError


def test_a_session_the_gateway_could_not_store_for_lack_of_space_is_not_a_model_connection_failure():
    """The gateway answers ``storage_unavailable`` with ``cause: disk_full``; the panel said
    "couldn't start the model connection ... /model to pick a different provider"."""
    message = agent_init_failure_message(GatewayRPCError(
        "storage_unavailable", 5001, {"reason": "storage_unavailable", "cause": "disk_full"}))
    assert "is full" in message and "Free some disk space" in message and "Your message was not sent." in message
    assert "model connection" not in message and "/model" not in message


def test_a_gateway_that_could_not_start_on_a_full_disk_is_explained_by_the_disk(monkeypatch):
    """A cold start on a full disk reports only ``runtime_start_failed``: the home is what says why."""
    unavailable = GatewayUnavailableError("Gateway inaccessible: runtime_start_failed", "inaccessible",
                                          "runtime_start_failed")
    assert "runtime_start_failed" in agent_init_failure_message(unavailable)
    monkeypatch.setattr(storage_user_copy, "no_space_at", lambda _home: True)
    assert "is full" in agent_init_failure_message(unavailable)


def test_a_connection_lost_on_a_full_disk_is_not_reported_as_a_message_that_was_not_sent(monkeypatch):
    """The gateway may have accepted the turn; only its own storage refusal lets the full home explain it."""
    monkeypatch.setattr(storage_user_copy, "no_space_at", lambda _home: True)
    assert not storage_user_copy.says_disk_full(GatewayClientError(DISCONNECTED))
    assert storage_user_copy.says_disk_full(
        GatewayRPCError("storage_unavailable", 5001, {"reason": "storage_unavailable"}))


def _raising(error):
    @survives_full_disk
    def command():
        raise error
    return command


def test_a_command_that_hits_a_full_disk_ends_in_one_line_naming_the_folder(tmp_path):
    target = tmp_path / "config.yaml.tmp"
    with pytest.raises(SystemExit) as stopped:
        _raising(OSError(errno.ENOSPC, "No space left on device", str(target)))()
    message = str(stopped.value)  # what the interpreter prints to stderr before exiting 1
    assert "\n" not in message and f"{tmp_path} is full" in message
    assert "is full" in message and "Free some disk space" in message

    with pytest.raises(PermissionError):  # any other OS error is not swallowed
        _raising(PermissionError(errno.EACCES, "Permission denied"))()


def test_a_command_starting_on_a_full_disk_gives_back_the_reserve_and_says_so_once(tmp_path, monkeypatch, capsys):
    """The cold start: nothing can be written until the reserve is released, so every command releases
    it before doing anything else, then runs in the room it gave back."""
    root = tmp_path / "root"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    storage_space.ensure_reserve(1)
    monkeypatch.setattr(storage_space, "no_space_at", lambda _root: True)
    seen = []
    command = survives_full_disk(lambda: seen.append((root / ".disk_reserve").exists()))

    command()
    command()
    assert seen == [False, False]  # released before the command body ran
    err = capsys.readouterr().err
    assert err.count("emergency reserve") == 1 and "worktree prune --emergency" in err

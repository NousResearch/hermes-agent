"""The cwd-persistence hook reads only the terminal backend name (#41128).

It runs on every messaging turn, terminal or not, so a typo in an unrelated terminal setting
(a timeout, an SSH port) must not fail the turn; the terminal tool reports those itself.
"""
from datetime import datetime
import logging
from types import SimpleNamespace

import pytest

from gateway.session import SessionEntry
from gateway.session_terminal_cwd import _local_backend, restore_turn_cwd


def test_an_unrelated_terminal_typo_does_not_fail_the_check(monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_TIMEOUT", "not-a-number")
    monkeypatch.setenv("TERMINAL_SSH_PORT", "nope")
    assert _local_backend(None) is True


def test_a_remote_backend_is_not_local(monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "ssh")
    assert _local_backend(None) is False


@pytest.mark.parametrize(
    ("terminal_json", "expected"),
    [
        ('{"TERMINAL_ENV": "local"}', True),
        ('{"TERMINAL_ENV": " LOCAL "}', True),
        ("{}", True),
        ('{"TERMINAL_ENV": ""}', True),
        ('{"TERMINAL_ENV": "docker"}', False),
        ('{"TERMINAL_ENV": "ssh"}', False),
    ],
)
def test_frozen_policy_backend_detection(terminal_json, expected):
    assert _local_backend(SimpleNamespace(terminal_json=terminal_json)) is expected


@pytest.mark.parametrize("terminal_json", ["{bad", "", "[]", '"local"', "null", "42", None])
def test_corrupt_or_non_object_frozen_terminal_policy_returns_false(terminal_json, caplog):
    with caplog.at_level(logging.WARNING, logger="gateway.session_terminal_cwd"):
        assert _local_backend(SimpleNamespace(terminal_json=terminal_json)) is False
    assert caplog.records


@pytest.mark.parametrize("terminal_json", ["{bad", "[]", "null"])
def test_restore_turn_cwd_skips_corrupt_frozen_terminal_policy(tmp_path, monkeypatch, terminal_json):
    from tools import terminal_tool

    monkeypatch.setattr(terminal_tool, "_session_cwd", {})
    key = "agent:main:local:dm:corrupt-policy"
    created = datetime(2027, 1, 1)
    entry = SessionEntry(
        session_key=key,
        session_id="s-corrupt",
        created_at=created,
        updated_at=created,
        metadata={"terminal_cwd": str(tmp_path)},
    )
    runner = SimpleNamespace(session_store=SimpleNamespace(_entries={key: entry}))

    # Control: valid local policy restores the saved working directory.
    assert restore_turn_cwd(runner, key, SimpleNamespace(terminal_json='{"TERMINAL_ENV": "local"}')) == created
    assert terminal_tool.get_session_cwd(key) == str(tmp_path)

    # Corrupt / non-object frozen policy must skip restoration without raising.
    terminal_tool.clear_session_cwd(key)
    assert restore_turn_cwd(runner, key, SimpleNamespace(terminal_json=terminal_json)) is None
    assert terminal_tool.get_session_cwd(key) is None

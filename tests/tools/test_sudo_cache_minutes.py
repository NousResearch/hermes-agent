"""``terminal.sudo_cache_minutes``: a typed sudo password expires after that long without sudo.

Unset means no limit. A value that is not a number of minutes must not read as "no limit".
"""

import logging
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.delegation_context import delegated_child_context
from gateway.session_context import clear_session_vars, set_session_vars
from terminal_backends import sudo
from tools import terminal_tool

TYPED = "typed-sudo-TEST"
MINUTE = 60


@pytest.fixture
def session(monkeypatch):
    """``session.sudo()`` prepares one sudo command: ``"asked"``, ``"kept"`` or ``"no password"``.
    ``session.config(value)`` writes the setting; ``session.wait(seconds)`` moves both clocks."""
    monkeypatch.delenv("SUDO_PASSWORD", raising=False)
    monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)
    monkeypatch.setattr(sudo, "_sudo_password_cache", {})
    monkeypatch.setattr(sudo, "_sudo_password_last_used", {}, raising=False)
    clock = SimpleNamespace(monotonic=time.monotonic(), wall=time.time())
    monkeypatch.setattr(sudo, "time", SimpleNamespace(
        monotonic=lambda: clock.monotonic, time=lambda: clock.wall, sleep=time.sleep))
    asked = []
    terminal_tool.set_sudo_password_callback(lambda: asked.append(1) or TYPED)
    tokens = set_session_vars(session_key="sudo-cache-minutes")

    def config(value: str) -> None:
        home = Path(os.environ["HERMES_HOME"])
        home.mkdir(parents=True, exist_ok=True)
        (home / "config.yaml").write_text(f"terminal:\n  sudo_cache_minutes: {value}\n", encoding="utf-8")

    def wait(seconds: float, *, monotonic: bool = True, wall: bool = True) -> None:
        clock.monotonic += seconds if monotonic else 0
        clock.wall += seconds if wall else 0

    def run() -> str:
        asked.clear()
        _command, stdin = sudo._transform_sudo_command("sudo true")
        if stdin is None:
            return "no password"
        assert stdin == TYPED + "\n"
        return "asked" if asked else "kept"

    yield SimpleNamespace(config=config, wait=wait, sudo=run, clock=clock)
    clear_session_vars(tokens)
    terminal_tool.set_sudo_password_callback(None)


@pytest.mark.parametrize("value", [None, "", "''", "null", "0"])
def test_no_limit_unless_set(session, value):
    if value is not None:
        session.config(value)
    assert session.sudo() == "asked"
    session.wait(30 * 24 * 60 * MINUTE)
    assert session.sudo() == "kept"


@pytest.mark.parametrize("value", ["30", "'30'"])
def test_each_sudo_starts_the_time_again(session, value):
    session.config(value)
    assert session.sudo() == "asked"
    for _step in range(3):
        session.wait(29 * MINUTE)
        assert session.sudo() == "kept"
    session.wait(30 * MINUTE)
    assert [session.sudo(), session.sudo()] == ["asked", "kept"]


@pytest.mark.parametrize("moved", ["monotonic", "wall"])
def test_either_clock_ends_the_time(session, moved):
    """The monotonic clock stands still during sleep; the wall clock can be set back."""
    session.config("30")
    session.sudo()
    session.wait(31 * MINUTE, monotonic=moved == "monotonic", wall=moved == "wall")
    assert session.sudo() == "asked"


def test_a_subagent_cannot_use_an_expired_password(session):
    session.config("30")
    session.sudo()
    with delegated_child_context():
        assert session.sudo() == "kept"
        session.wait(31 * MINUTE)
        assert session.sudo() == "no password"


@pytest.mark.parametrize("value", ["soon", "-1", ".nan", ".inf", "true", "false", "[30]"])
def test_an_unusable_value_warns_and_applies_five_minutes(session, caplog, value):
    session.config(value)
    session.sudo()
    with caplog.at_level(logging.WARNING, logger="tools.terminal_tool"):
        session.wait(4 * MINUTE)
        assert session.sudo() == "kept"
    assert "terminal.sudo_cache_minutes" in caplog.text and "5 minutes" in caplog.text
    session.wait(6 * MINUTE)
    assert session.sudo() == "asked"


def test_configured_password_has_no_limit(session, monkeypatch):
    session.config("30")
    monkeypatch.setenv("SUDO_PASSWORD", TYPED)
    assert session.sudo() == "kept"
    session.wait(31 * MINUTE)
    assert session.sudo() == "kept"


@pytest.mark.parametrize("value, after_a_day", [("0", "kept"), ("30", "asked")])
def test_an_unreadable_config_keeps_the_limit_read_before(session, monkeypatch, caplog, value, after_a_day):
    session.config(value)
    session.sudo()

    def unreadable():
        raise PermissionError("config.yaml")

    monkeypatch.setattr(sudo, "load_user_config_effective", unreadable)
    with caplog.at_level(logging.WARNING, logger="tools.terminal_tool"):
        assert session.sudo() == "kept"
    assert "sudo_cache_minutes" in caplog.text
    session.wait(24 * 60 * MINUTE)
    assert session.sudo() == after_a_day

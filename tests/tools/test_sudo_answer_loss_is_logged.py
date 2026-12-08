"""An answer that never reaches sudo leaves a trace (#148460).

Each of these ends in ``sudo: a password is required``, the same text as when nobody was asked, so without a log
line a lost answer reads as a wrong password. The command still continues without one.
"""
from __future__ import annotations

import logging
from types import SimpleNamespace

from gateway.config import Platform
from gateway.session_sudo_prompt import sudo_prompt_scope
from terminal_backends import sudo as terminal_tool_sudo
from tools import terminal_tool


def _warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING and "sudo" in r.getMessage().lower()]


def test_a_failing_prompt_callback_is_logged_with_its_cause(monkeypatch, caplog):
    def broken_bridge():
        raise ConnectionError("session-scoped RPC rejected")

    monkeypatch.setattr(terminal_tool, "_get_sudo_password_callback", lambda: broken_bridge)

    assert terminal_tool_sudo._prompt_for_sudo_password(timeout_seconds=1) == ""

    assert _warnings(caplog)
    assert any(r.exc_info and r.exc_info[0] is ConnectionError for r in caplog.records)


def test_a_session_gone_from_memory_is_logged(caplog):
    previous = terminal_tool._get_sudo_password_callback()
    turn = SimpleNamespace(_approval_owner=(SimpleNamespace(sessions={}), "stale-id", 0),
                           _ctx=SimpleNamespace(source=SimpleNamespace(platform=Platform.LOCAL)))

    with sudo_prompt_scope(turn, SimpleNamespace()):
        callback = terminal_tool._get_sudo_password_callback()
        assert callback is not previous
        assert callback() == ""

    assert any("stale-id" in message for message in _warnings(caplog))

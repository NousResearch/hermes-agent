"""A sudo password typed in one conversation is forgotten when that conversation ends.

The prompt and the docs say the password is kept for the session. The cache lives in a process that
serves many sessions, so the entry has to go at the session boundary, not at process exit.
"""

import pytest

from approval.gate import clear_session
from gateway.session_context import clear_session_vars, set_session_vars
from terminal_backends import sudo
from tools import terminal_tool

TYPED = "typed-sudo-TEST"


@pytest.fixture
def run_sudo(monkeypatch):
    """``run_sudo(session_key)`` prepares one sudo command there; returns how often it asked."""
    monkeypatch.delenv("SUDO_PASSWORD", raising=False)
    monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)
    monkeypatch.setattr(sudo, "_sudo_password_cache", {})
    asked = []
    terminal_tool.set_sudo_password_callback(lambda: asked.append(1) or TYPED)

    def run(session_key: str) -> int:
        asked.clear()
        tokens = set_session_vars(session_key=session_key)
        try:
            _command, stdin = sudo._transform_sudo_command("sudo true")
        finally:
            clear_session_vars(tokens)
        assert stdin == TYPED + "\n"
        return len(asked)

    yield run
    terminal_tool.set_sudo_password_callback(None)


def test_session_end_forgets_only_that_sessions_password(run_sudo):
    assert [run_sudo("ended"), run_sudo("ended"), run_sudo("open")] == [1, 0, 1]
    clear_session("ended")
    assert run_sudo("open") == 0
    assert run_sudo("ended") == 1

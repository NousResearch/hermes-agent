"""The suite never runs the real ``security`` CLI, even outside a test's own fixture window.

Background threads that tests start (the ``hermes-account-usage-refresh`` thread, for one) resolve the
Claude Code login on their own schedule: after the starting test's function-scoped fixtures were torn
down, or before the next test's were set up. A per-test Keychain stub is not in place then, so on a
Mac the thread ran ``security find-generic-password -s "Claude Code-credentials" -w`` against the
developer's real login Keychain. A module-scoped fixture runs outside every function-scoped window,
so it stands in for that thread deterministically.
"""

from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.platforms("macos")


@pytest.fixture(scope="module")
def security_cli_calls_outside_test_window(tmp_path_factory):
    root = tmp_path_factory.mktemp("keychain-outside-test-window")
    calls = root / "security-calls"
    bin_dir = root / "bin"
    bin_dir.mkdir()
    fake_security = bin_dir / "security"
    # Exit 44 is errSecItemNotFound: the reader treats it as "no login" either way.
    fake_security.write_text(f'#!/bin/sh\necho "$*" >> "{calls}"\nexit 44\n', encoding="utf-8")
    fake_security.chmod(0o755)
    home = root / "home"
    home.mkdir()

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
        mp.setenv("HOME", str(home))
        mp.setenv("CLAUDE_CONFIG_DIR", str(home / ".claude"))
        mp.setenv("HERMES_HOME", str(root / "hermes"))
        from agent.anthropic_credentials import read_claude_code_credentials

        read_claude_code_credentials()
    return calls


def test_login_lookup_outside_a_test_never_runs_the_security_cli(security_cli_calls_outside_test_window):
    calls = security_cli_calls_outside_test_window
    ran = calls.read_text(encoding="utf-8").splitlines() if calls.exists() else []
    assert ran == [], f"the real macOS Keychain was queried outside a test's fixture window: {ran}"

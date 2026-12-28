"""KAN-490: Verify hermes_state_guard protects production state.db even when
HOME points to an isolated agy account sandbox (e.g. ~/.ai-accounts/agy/account1)."""

from __future__ import annotations

import pwd
import os
from pathlib import Path

import pytest

import hermes_state_guard as guard


def test_real_platform_state_roots_includes_passwd_home_under_agy_sandbox(monkeypatch: pytest.MonkeyPatch) -> None:
    pw_hermes = (Path(pwd.getpwuid(os.getuid()).pw_dir) / ".hermes").resolve()
    monkeypatch.setenv("HOME", "/Users/kimlenglim/.ai-accounts/agy/account1")
    monkeypatch.setenv("AGY_HOME", "/Users/kimlenglim/.ai-accounts/agy/account1")

    roots = guard._real_platform_state_roots()
    assert pw_hermes in roots

    from tests.conftest import _hermes_home_points_at_production
    assert _hermes_home_points_at_production(str(pw_hermes)) is True

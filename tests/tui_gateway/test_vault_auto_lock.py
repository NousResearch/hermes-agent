"""Browsing Settings must not extend a password manager’s idle timeout."""

from __future__ import annotations

import sys
import time

import pytest

import hermes_time
import tui_gateway.server as srv
from agent.vault_backends import unlock

_FAKE_BW = """#!{python}
import sys
if sys.argv[1] == "unlock":
    print("DUMMY-SESSION")
else:
    print("[]")
"""


@pytest.fixture
def unlocked_from_settings(tmp_path, monkeypatch):
    """Bitwarden unlocked through the Settings RPC, on a clock the test moves."""
    home = tmp_path / ".hermes"
    home.mkdir()
    bw = tmp_path / "bw"
    bw.write_text(_FAKE_BW.format(python=sys.executable), encoding="utf-8")
    bw.chmod(0o755)
    (home / "config.yaml").write_text(f"vault:\n  bitwarden:\n    binary_path: {bw}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    unlock.lock_all_profiles()
    now = [time.monotonic() + 5000]
    monkeypatch.setattr(hermes_time, "deadline_clock", lambda: now[0])
    answer = srv._methods["vault.unlock"](1, {"name": "bitwarden", "password": "dummy"})
    assert "error" not in answer, answer
    yield now
    unlock.lock_all_profiles()


def _shown_unlocked() -> bool:
    rows = srv._methods["vault.sources"](2, {})["result"]["sources"]
    return next(row["unlocked"] for row in rows if row["name"] == "bitwarden")


@pytest.mark.platforms("posix")  # the fake bw is a shebang script
def test_listing_saved_logins_does_not_postpone_the_idle_lock(unlocked_from_settings):
    for _ in range(2):
        unlocked_from_settings[0] += 20 * 60
        assert "error" not in srv._methods["vault.list"](3, {})
    assert not _shown_unlocked()


@pytest.mark.platforms("posix")
def test_using_a_login_still_postpones_the_idle_lock(unlocked_from_settings):
    for _ in range(2):
        unlocked_from_settings[0] += 20 * 60
        assert unlock.get_session_token("bitwarden")
    assert _shown_unlocked()

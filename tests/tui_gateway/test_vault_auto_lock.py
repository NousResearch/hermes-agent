"""Settings unlocks survive long gaps between scheduled jobs."""

from __future__ import annotations

import sys
import time

import pytest

import hermes_time
import tui_gateway.server as srv
from agent.vault_backends import unlock

_FAKE_BW = """#!{python}
import json, os, sys
if sys.argv[1] == "unlock":
    print("DUMMY-SESSION")
else:
    assert os.environ.get("BW_SESSION") == "DUMMY-SESSION"
    print(json.dumps([dict(type=1, id="example", name="Example",
                           login=dict(uris=[dict(uri="https://example.org")]))]))
"""


@pytest.fixture
def unlocked_from_settings(tmp_path, monkeypatch):
    """Bitwarden unlocked through the Settings RPC, on a clock the test moves."""
    home = tmp_path / ".hermes"
    home.mkdir()
    bw = tmp_path / "bw"
    bw.write_text(_FAKE_BW.format(python=sys.executable), encoding="utf-8")
    bw.chmod(0o755)
    op = tmp_path / "op"
    op.write_text(f"#!{sys.executable}\nimport sys\nsys.exit('session expired')\n", encoding="utf-8")
    op.chmod(0o755)
    (home / "config.yaml").write_text(
        f"vault:\n  bitwarden:\n    binary_path: {bw}\n  onepassword:\n    binary_path: {op}\n", encoding="utf-8"
    )
    monkeypatch.setenv("HERMES_HOME", str(home))
    unlock.lock_all_profiles()
    now = [time.monotonic() + 5000]
    monkeypatch.setattr(hermes_time, "deadline_clock", lambda: now[0])
    answer = srv._methods["vault.unlock"](1, {"name": "bitwarden", "password": "dummy"})
    assert "error" not in answer, answer
    yield now
    unlock.lock_all_profiles()


def _shown_unlocked(name="bitwarden") -> bool:
    rows = srv._methods["vault.sources"](2, {})["result"]["sources"]
    return next(row["unlocked"] for row in rows if row["name"] == name)


@pytest.mark.platforms("posix")  # the fake bw is a shebang script
def test_settings_unlock_survives_four_idle_hours_until_manual_lock(unlocked_from_settings):
    unlocked_from_settings[0] += 4 * 60 * 60
    assert _shown_unlocked()
    items = srv._methods["vault.list"](3, {})["result"]["items"]
    assert any(item["id"] == "bw:example" for item in items)
    assert srv._methods["vault.lock"](4, {"name": "bitwarden"})["result"]["locked"]
    assert not _shown_unlocked()
    assert not srv._methods["vault.list"](5, {})["result"]["items"]


@pytest.mark.platforms("posix")
def test_expired_onepassword_session_locks_only_that_source(unlocked_from_settings):
    assert unlock.store_session_token("onepassword", "dummy-expired")
    assert _shown_unlocked("onepassword")
    items = srv._methods["vault.list"](3, {})["result"]["items"]
    assert not _shown_unlocked("onepassword")
    assert any(item["id"] == "bw:example" for item in items)

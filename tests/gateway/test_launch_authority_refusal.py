"""A launch profile whose store refuses the owner takeover fails the boot with that refusal.

``initialize_session_authority`` begins the runtime epoch first, and the takeover refuses a store whose saved state
this build cannot read (``IncompatibleSavedState``). The launch slot is never removed, so the boot fails with that
refusal, not with the registry's ``RuntimeError('the launch session authority cannot be removed')``.
"""
import sqlite3
from types import SimpleNamespace

import pytest

from gateway import run_runtime
from gateway.session_authorities import SessionAuthorities
from session_rules.state_compat import FEATURE_MARKER_PREFIX, IncompatibleSavedState


@pytest.mark.asyncio
async def test_the_launch_boot_fails_with_the_saved_state_refusal_and_leaves_the_epoch_unset(tmp_path, monkeypatch):
    from persistence_assembly import open_persistence, profile_scope
    home = (tmp_path / "home").resolve()
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    persistence = open_persistence(profile_scope(home=home), eager=True)
    with sqlite3.connect(home / "state.db") as conn:  # a newer build's marker for a feature this build cannot read
        conn.execute("INSERT INTO state_meta(key, value) VALUES(?, '{}')", (FEATURE_MARKER_PREFIX + "pending_wait",))
    runner = SimpleNamespace(persistence=persistence, session_authorities=SessionAuthorities(home),
                             session_runtime_descriptor={"instance_id": "owner"})
    try:
        with pytest.raises(IncompatibleSavedState) as exc:
            await run_runtime._build_profile_authority(runner, "default", home, register=True)
    finally:
        persistence.close()
    assert exc.value.verdict.blocking_features == ("pending_wait",)
    with sqlite3.connect(f"file:{home / 'state.db'}?mode=ro", uri=True) as conn:
        assert conn.execute("SELECT COUNT(*) FROM runtime_epoch").fetchone()[0] == 0

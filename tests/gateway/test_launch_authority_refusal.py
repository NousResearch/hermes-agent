"""A launch profile whose store refuses the owner takeover fails the boot with that refusal.

``initialize_session_authority`` begins the runtime epoch first, and the takeover refuses a store whose saved state
this build cannot read (``IncompatibleSavedState``). The launch slot is never removed, so the boot fails with that
refusal, not with the registry's ``RuntimeError('the launch session authority cannot be removed')``.
"""
import logging
import sqlite3
import time
from types import SimpleNamespace

import pytest

from gateway import run_runtime
from gateway.session_authorities import SessionAuthorities
from hermes_cli.gateway_start_refusal import start_refusal_since
from hermes_cli.update_downgrade_guard import ROLLBACK_DOCS_URL
from session_rules.state_compat import FEATURE_MARKER_PREFIX, WRITER_KEY, IncompatibleSavedState

# A newer build's marker for a feature this build cannot read.
_UNKNOWN_MARKER = (FEATURE_MARKER_PREFIX + "pending_wait", "{}")


async def _refused_launch_build(tmp_path, monkeypatch, meta=_UNKNOWN_MARKER, *, launch=True):
    from persistence_assembly import open_persistence, profile_scope
    home = (tmp_path / "home").resolve()
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    persistence = open_persistence(profile_scope(home=home), eager=True)
    with sqlite3.connect(home / "state.db") as conn:
        conn.execute("INSERT OR REPLACE INTO state_meta(key, value) VALUES(?, ?)", meta)
    launch_home = home if launch else tmp_path / "launch"
    runner = SimpleNamespace(persistence=persistence, session_authorities=SessionAuthorities(launch_home),
                             session_runtime_descriptor={"instance_id": "owner"})
    try:
        with pytest.raises(IncompatibleSavedState) as exc:
            await run_runtime._build_profile_authority(runner, "default", home, register=launch)
    finally:
        persistence.close()
    return exc.value, home


def _warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.name == run_runtime.__name__ and r.levelno == logging.WARNING]


@pytest.mark.asyncio
async def test_the_launch_boot_fails_with_the_saved_state_refusal_and_leaves_the_epoch_unset(tmp_path, monkeypatch):
    refusal, home = await _refused_launch_build(tmp_path, monkeypatch)
    assert refusal.verdict.blocking_features == ("pending_wait",)
    with sqlite3.connect(f"file:{home / 'state.db'}?mode=ro", uri=True) as conn:
        assert conn.execute("SELECT COUNT(*) FROM runtime_epoch").fetchone()[0] == 0


@pytest.mark.asyncio
async def test_the_refused_launch_boot_warns_what_blocks_it_and_the_way_back(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.WARNING, logger=run_runtime.__name__)
    await _refused_launch_build(tmp_path, monkeypatch)
    warnings = _warnings(caplog)
    assert len(warnings) == 1
    assert "pending_wait" in warnings[0] and "rolling-back-to-an-older-release" in warnings[0]
    assert "release that wrote this saved state" in warnings[0]


@pytest.mark.asyncio
async def test_a_launch_boot_refused_over_an_unreadable_stamp_points_only_at_the_restore(tmp_path, monkeypatch, caplog):
    # Every build with the check refuses an unparsable stamp, so no release to go back to can clear it.
    caplog.set_level(logging.WARNING, logger=run_runtime.__name__)
    refusal, _home = await _refused_launch_build(tmp_path, monkeypatch, meta=(WRITER_KEY, "{torn"))
    assert refusal.verdict.blocking_features == ()
    warnings = _warnings(caplog)
    assert len(warnings) == 1
    assert WRITER_KEY in warnings[0] and "rolling-back-to-an-older-release" in warnings[0]
    assert "release that wrote" not in warnings[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("meta,named,release_helps", [(_UNKNOWN_MARKER, "pending_wait", True),
                                                      ((WRITER_KEY, "{torn"), WRITER_KEY, False)])
async def test_the_refused_launch_boot_leaves_its_reason_for_the_client_that_asked(
        tmp_path, monkeypatch, meta, named, release_helps):
    asked_at = time.time()
    _refusal, home = await _refused_launch_build(tmp_path, monkeypatch, meta=meta)
    left = start_refusal_since(home, asked_at)
    assert left.reason_code == "incompatible_saved_state"
    assert named in left.detail and ROLLBACK_DOCS_URL in left.detail and str(home / "state.db") in left.detail
    assert ("release that wrote" in left.detail) is release_helps
    assert "\n" not in left.detail  # Desktop shows the first line only
    assert start_refusal_since(home, time.time() + 1) is None  # a later start is not explained by it


@pytest.mark.asyncio
async def test_a_served_profile_that_is_refused_leaves_no_refused_start(tmp_path, monkeypatch):
    """Its host parks it and keeps starting: a client of that profile waits for the host's answer."""
    _refusal, home = await _refused_launch_build(tmp_path, monkeypatch, launch=False)
    assert start_refusal_since(home, 0.0) is None

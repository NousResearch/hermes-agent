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


async def _refused_launch_build(tmp_path, monkeypatch, meta=_UNKNOWN_MARKER):
    from persistence_assembly import open_persistence, profile_scope
    home = (tmp_path / "home").resolve()
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    persistence = open_persistence(profile_scope(home=home), eager=True)
    with sqlite3.connect(home / "state.db") as conn:
        conn.execute("INSERT OR REPLACE INTO state_meta(key, value) VALUES(?, ?)", meta)
    runner = SimpleNamespace(persistence=persistence, session_authorities=SessionAuthorities(home),
                             session_runtime_descriptor={"instance_id": "owner"})
    try:
        with pytest.raises(IncompatibleSavedState) as exc:
            await run_runtime._build_profile_authority(runner, "default", home, register=True)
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


async def _boot_with_refused(refused, tmp_path, monkeypatch, meta=_UNKNOWN_MARKER):
    """Boot a gateway holding its launch profile and ``work``; the store of the one at index *refused* is unreadable."""
    from gateway.runtime_ownership import process_ownership
    from persistence_assembly import close_stores_under, open_persistence, profile_scope
    from tests.gateway.test_session_authorities_multiplex import _reserve_homes, _runner
    root, named = _reserve_homes(tmp_path, monkeypatch, names=("work",))
    homes = [home for _name, home in named]
    open_persistence(profile_scope(home=homes[refused]), eager=True).close()
    with sqlite3.connect(homes[refused] / "state.db") as conn:
        conn.execute("INSERT OR REPLACE INTO state_meta(key, value) VALUES(?, ?)", meta)
    process_ownership.reserve(homes)
    try:
        runner = _runner(root, named)
        try:
            await run_runtime.initialize_gateway_runtime(runner)
        except IncompatibleSavedState:
            return runner, homes, True
        return runner, homes, False
    finally:
        for home in homes:
            close_stores_under(home / "state.db")
            process_ownership.release(home)


@pytest.mark.asyncio
@pytest.mark.parametrize("meta,named,release_helps", [(_UNKNOWN_MARKER, "pending_wait", True),
                                                      ((WRITER_KEY, "{torn"), WRITER_KEY, False)])
async def test_a_refused_boot_leaves_its_reason_in_every_home_it_held(tmp_path, monkeypatch, meta, named, release_helps):
    """A client of any of them saw that profile's gateway starting, and asks there."""
    asked_at = time.time()
    _runner, homes, boot_refused = await _boot_with_refused(0, tmp_path, monkeypatch, meta=meta)
    assert boot_refused
    left = start_refusal_since(homes[0], asked_at)
    assert left == start_refusal_since(homes[1], asked_at)
    assert left.reason_code == "incompatible_saved_state"
    assert named in left.detail and ROLLBACK_DOCS_URL in left.detail and str(homes[0] / "state.db") in left.detail
    assert ("release that wrote" in left.detail) is release_helps
    assert "\n" not in left.detail  # Desktop shows the first line only
    assert start_refusal_since(homes[0], time.time() + 1) is None  # a later start is not explained by it


@pytest.mark.asyncio
@pytest.mark.platforms("linux")
async def test_deleted_wal_secondary_is_parked_without_interrupting_healthy_profiles(
    tmp_path, monkeypatch
):
    """The real gateway constructor and authority bootstrap must keep unrelated stores usable."""
    from gateway.runtime_ownership import process_ownership
    from persistence_assembly import close_stores_under
    from tests.gateway.test_session_authorities_multiplex import _reserve_homes, _runner

    root, named = _reserve_homes(tmp_path, monkeypatch, names=("broken", "healthy"))
    homes = [home for _name, home in named]
    bad = homes[1]
    writer = sqlite3.connect(bad / "state.db")
    runner = None
    process_ownership.reserve(homes)
    try:
        assert writer.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("CREATE TABLE held(value TEXT)")
        writer.execute("INSERT INTO held VALUES ('preserve this generation')")
        writer.commit()
        wal = bad / "state.db-wal"
        assert wal.stat().st_size > 0
        wal.unlink()
        runner = _runner(root, named)
        await run_runtime.initialize_gateway_runtime(runner)
        assert run_runtime.profile_parked(runner, "broken")
        assert (
            "DeletedWalGeneration"
            in runner.session_runtime_descriptor["parked_profiles"]["broken"]
        )
        assert runner.session_authorities.for_home(bad) is None
        for home in (root, homes[2]):
            authority = runner.session_authorities.for_home(home)
            assert authority is not None
            assert authority.persistence.health.probe().status == "ok"
        assert not wal.exists()
        assert (
            writer.execute("SELECT value FROM held").fetchone()[0]
            == "preserve this generation"
        )
    finally:
        if runner is not None:
            runner.session_store.close_all_db_handles()
            runner.close_all_session_db_handles()
        for home in homes:
            close_stores_under(home)
            process_ownership.release(home)
        writer.close()



@pytest.mark.asyncio
async def test_a_served_profile_that_is_refused_is_parked_not_a_refused_start(tmp_path, monkeypatch):
    runner, homes, boot_refused = await _boot_with_refused(1, tmp_path, monkeypatch)
    assert not boot_refused and run_runtime.profile_parked(runner, "work")
    assert [start_refusal_since(home, 0.0) for home in homes] == [None, None]

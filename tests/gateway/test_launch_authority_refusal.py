"""A launch profile whose store refuses the owner takeover fails the boot with that refusal.

``initialize_session_authority`` begins the runtime epoch first, and the takeover refuses a store whose saved state
this build cannot read (``IncompatibleSavedState``). The launch slot is never removed, so the boot fails with that
refusal, not with the registry's ``RuntimeError('the launch session authority cannot be removed')``.
"""
import asyncio
import errno
import logging
import sqlite3
import time
from types import SimpleNamespace

import pytest

from gateway import run_runtime
from gateway.session_api_turn import recover_api_turns
from gateway.session_authorities import SessionAuthorities, all_authorities, contain_damage, holds_admission
from gateway.session_native_recovery_routes import verified_restored_relay_source
from hermes_cli.gateway_runtime import ensure_gateway_runtime
from hermes_cli.gateway_start_refusal import record_start_refusal, start_refusal_since
from hermes_cli.update_downgrade_guard import ROLLBACK_DOCS_URL
from persistence.core.errors import CorruptStoreError, PersistenceError, StoreContention
from session_rules.state_compat import FEATURE_MARKER_PREFIX, WRITER_KEY, IncompatibleSavedState
from storage_user_copy import STORAGE_RECOVERY_DOCS_URL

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


def _named_as_damaged(caplog):
    return {r.args[0] for r in caplog.records if str(r.msg).startswith("The chat database of %s is damaged, skipping")}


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


def _make_store(home, damaged=None):
    """*home*'s ``state.db``, with garbage over the first page of its *damaged* table: what a failing disk leaves."""
    from persistence_assembly import open_persistence, profile_scope
    store = open_persistence(profile_scope(home=home), eager=True)
    store.hosted_rooms.list_rooms(placement="profile")  # the first use creates the group chat tables
    store.close()
    if damaged is None:
        return
    with sqlite3.connect(home / "state.db") as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        page_size = conn.execute("PRAGMA page_size").fetchone()[0]
        page = conn.execute("SELECT rootpage FROM sqlite_master WHERE name = ?", (damaged,)).fetchone()[0]
    conn.close()
    with open(home / "state.db", "r+b") as store:
        store.seek(page_size * (page - 1))
        store.write(b"\xde\xad\xbe\xef" * (page_size // 4))


async def _boot_with_refused(refused, tmp_path, monkeypatch, meta=_UNKNOWN_MARKER, damaged=None, then=None, names=("work",)):
    """Boot a gateway holding its launch profile and *names*; the store of the one at index *refused* is unreadable:
    it holds *meta*, or its *damaged* table is garbage. *then* is the rest of the start. Returns what ended it, too."""
    from gateway.runtime_ownership import process_ownership
    from persistence_assembly import close_stores_under
    from tests.gateway.test_session_authorities_multiplex import _reserve_homes, _runner
    root, named = _reserve_homes(tmp_path, monkeypatch, names=names)
    homes = [home for _name, home in named]
    _make_store(homes[refused], damaged)
    if not damaged:
        with sqlite3.connect(homes[refused] / "state.db") as conn:
            conn.execute("INSERT OR REPLACE INTO state_meta(key, value) VALUES(?, ?)", meta)
    process_ownership.reserve(homes)
    try:
        runner = _runner(root, named)
        try:
            await run_runtime.initialize_gateway_runtime(runner)
            if then:
                await then(runner)
        except (PersistenceError, RuntimeError) as exc:
            return runner, homes, exc
        return runner, homes, None
    finally:
        for home in homes:
            close_stores_under(home / "state.db")
            process_ownership.release(home)


@pytest.mark.asyncio
@pytest.mark.parametrize("broken,code,named,release_helps", [
    ({"meta": _UNKNOWN_MARKER}, "incompatible_saved_state", ("pending_wait", ROLLBACK_DOCS_URL), True),
    ({"meta": (WRITER_KEY, "{torn")}, "incompatible_saved_state", (WRITER_KEY, ROLLBACK_DOCS_URL), False),
    ({"damaged": "sessions"}, "storage_corrupt", (STORAGE_RECOVERY_DOCS_URL,), False),  # read by the open
    ({"damaged": "runtime_epoch"}, "storage_corrupt", (STORAGE_RECOVERY_DOCS_URL,), False),  # by the takeover after it
])
async def test_a_refused_boot_leaves_its_reason_in_every_home_it_held(tmp_path, monkeypatch, broken, code, named, release_helps):
    """A client of any of them saw that profile's gateway starting, and asks there."""
    asked_at = time.time()
    _runner, homes, boot_refused = await _boot_with_refused(0, tmp_path, monkeypatch, **broken)
    assert boot_refused
    left = start_refusal_since(homes[0], asked_at)
    assert left == start_refusal_since(homes[1], asked_at)
    assert left and left.reason_code == code
    assert all(text in left.detail for text in (*named, str(homes[0] / "state.db")))
    assert ("release that wrote" in left.detail) is release_helps
    assert "\n" not in left.detail  # Desktop shows the first line only
    assert start_refusal_since(homes[0], time.time() + 1) is None  # a later start is not explained by it


@pytest.mark.asyncio
@pytest.mark.parametrize("broken,code", [
    ({}, "incompatible_saved_state"), ({"damaged": "sessions"}, "storage_corrupt"), ({"damaged": "runtime_epoch"}, "storage_corrupt")])
async def test_a_served_profile_that_is_refused_is_parked_not_a_refused_start(tmp_path, monkeypatch, broken, code):
    runner, homes, boot_refused = await _boot_with_refused(1, tmp_path, monkeypatch, **broken)
    assert not boot_refused
    # Its client gets only this text: Desktop reads the code in it.
    assert run_runtime.parked_profile_map(runner)["work"].startswith(f"session store unusable: {code} (")
    assert [start_refusal_since(home, 0.0) for home in homes] == [None, None]


async def _clear_markers_left_by_a_crash(runner):
    entry = SimpleNamespace(session_id="s1", session_key="k", active_turn_token="t")
    runner.session_store = SimpleNamespace(list_sessions=lambda: [entry])
    for authority in all_authorities(runner):  # the crash also cut a turn of each profile
        authority.persistence.admissions.pending_targets = lambda **_kw: frozenset({"s0"})
    run_runtime.release_unknown_turn_markers(runner)


async def _recover_queued_work(runner):
    runner.session_control_server = None  # no client connects
    runner.session_store.list_sessions = lambda: [SimpleNamespace(session_id="s1", origin="another app")]
    await run_runtime.recover_gateway_native_sessions(runner)
    assert all_authorities(runner)[2].hosted_room_service  # prepared, although the damaged one comes before it


async def _recover_api_turns(runner):
    recover_api_turns(SimpleNamespace(gateway_runner=runner))


async def _ask_who_owns_an_interrupted_chat(runner):
    owners = [holds_admission(authority, "s1") for authority in all_authorities(runner)]
    assert owners == [False, True, False]  # the one that cannot answer may own it: no auto-resume runs it twice


@pytest.mark.asyncio
@pytest.mark.parametrize("refused", [0, 1])
@pytest.mark.parametrize("damaged,step", [
    ("sqlite_autoindex_sessions_1", _clear_markers_left_by_a_crash),
    ("hosted_rooms", _recover_queued_work),  # its group chats
    ("idx_sessions_source_id", _recover_queued_work),
    ("sqlite_autoindex_sessions_1", _recover_queued_work),  # who owns a queued chat of another app
    ("sqlite_autoindex_session_admissions_2", _recover_api_turns),
    ("sqlite_autoindex_sessions_1", _ask_who_owns_an_interrupted_chat),
])
async def test_after_the_takeover_only_the_launch_profile_s_damage_ends_the_start(tmp_path, monkeypatch, caplog, refused, damaged, step):
    monkeypatch.setattr("gateway.session_hosted_transport.install_hosted_transport", lambda *_a, **_k: None)
    _runner, homes, ended = await _boot_with_refused(
        refused, tmp_path, monkeypatch, damaged=damaged, then=step, names=("work", "other"))
    if refused == 0:
        assert isinstance(ended, CorruptStoreError)
    else:  # only the log says who goes without the step
        assert ended is None and _named_as_damaged(caplog) == {str(homes[1].resolve())}


def test_a_served_profile_s_lock_still_ends_the_start():
    """It may clear, so the next start can do the step."""
    served = SimpleNamespace(runner=SimpleNamespace(session_authority=None), profile_id="work")
    with pytest.raises(StoreContention), contain_damage(served, "its queued work"):
        raise StoreContention("locked")


@pytest.mark.asyncio
@pytest.mark.parametrize("refused", [0, 1])
async def test_the_search_for_an_old_relay_chat_s_bot_goes_past_a_damaged_store(tmp_path, monkeypatch, caplog, refused):
    """It reads every profile's store for one chat, so what it meets there is no reason to end the start."""
    asked = []
    monkeypatch.setattr("gateway.session_native_recovery_routes._latest_native",
                        lambda authority, _owner: asked.append(authority.profile_id))

    async def search(runner):
        verified_restored_relay_source(runner, SimpleNamespace(session_id="s1", session_key="k"))
    _runner, homes, ended = await _boot_with_refused(
        refused, tmp_path, monkeypatch, damaged="sqlite_autoindex_sessions_1", then=search)
    assert ended is None
    assert _named_as_damaged(caplog) == {str(homes[refused].resolve())}
    assert asked == [str(homes[1 - refused].resolve())]  # the healthy one, also when it comes later


@pytest.mark.asyncio
@pytest.mark.parametrize("damaged,disk_full,code", [
    ("idx_sessions_source_id", False, "storage_corrupt"),
    ("idx_sessions_source_id", True, None),  # it can't leave its reason, and an earlier start's must not answer for it
    (None, False, None),
])
async def test_damage_that_only_a_later_step_reads_leaves_the_same_reason(tmp_path, monkeypatch, damaged, disk_full, code):
    """Clients reach the gateway by then: one that asks while it closes hears the reason, too. Undamaged, the group
    chats meet a lock instead. That may clear, so it leaves no reason."""
    from gateway.config import GatewayConfig
    from gateway.run_bootstrap import start_gateway
    from tests.gateway.test_session_authorities_multiplex import _reserve_homes

    async def locked(_runner, _authority):
        raise StoreContention("locked")

    def no_space(*_args):
        raise OSError(errno.ENOSPC, "No space left on device")

    drain, answers = run_runtime.drain_gateway_runtime, []

    async def drain_and_ask(runner):
        await drain(runner)
        answers.append(await asyncio.to_thread(ensure_gateway_runtime, home, timeout=20))

    monkeypatch.setattr(run_runtime, "drain_gateway_runtime", drain_and_ask)
    home, served = (home.resolve() for _name, home in _reserve_homes(tmp_path, monkeypatch, names=("work",))[1])
    _make_store(home, damaged)
    record_start_refusal(home, "incompatible_saved_state", "an earlier start's")
    if damaged is None:
        monkeypatch.setattr("gateway.session_hosted_service._ensure_hosted_service", locked)
    if disk_full:
        monkeypatch.setattr("hermes_cli.gateway_start_refusal.atomic_json_write", no_space)
    asked_at = time.time()
    with pytest.raises(CorruptStoreError if damaged else StoreContention):
        await asyncio.wait_for(start_gateway(GatewayConfig(multiplex_profiles=True)), 30)
    left = start_refusal_since(home, asked_at)
    assert left == start_refusal_since(served, asked_at)  # a client of any profile asks in its own home
    assert answers[0].reason_code == code
    if code is None:
        assert left is None
    else:
        assert left.reason_code == code and str(home / "state.db") in left.detail and answers[0].detail == left.detail

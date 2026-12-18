"""What the scale-to-zero durable-work probe answers for each state a profile's store can be in.

Pinned before the probe moved onto the storage interface and unchanged after, except where a profile that has a
state.db cannot be opened because of its config: an unknown persistence provider, or a config backend that cannot serve
the profile. The old probe read the file regardless and could go idle; the storage interface cannot open it, so the
gateway stays awake and warns once (a profile with no state.db still answers no work). The lease and delegation tables are checked independently, a missing table reads
as no work of that kind, and a store the probe cannot read keeps the gateway awake.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import time
from contextlib import closing

import pytest

from gateway.scale_to_zero import profile_has_durable_work
from gateway.status import get_process_start_time
from persistence import DelegationId, SessionId
from persistence.authority.coordination import OwnerStamp
from persistence_assembly import open_persistence, profile_scope
from tests.contracts.authority.test_coordination import dead_holder, dead_pid
from tests.gateway.test_scale_to_zero_external_work import _idle_runner, gateway_is_idle

LIVE_HOLDER = "unknown-holder"


@pytest.fixture
def home(tmp_path, monkeypatch):
    root = tmp_path / "install"
    root.mkdir()
    (root / "config.yaml").write_text("", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))
    return root


@pytest.fixture
def coordination(home):
    handle = open_persistence(profile_scope(home=home), eager=True)
    yield handle.coordination
    handle.close()


def _dispatch(coordination, delegation_id: str, owner: OwnerStamp) -> None:
    coordination.record_delegation_dispatch(
        delegation_id=DelegationId(delegation_id), origin_session="route", origin_ui_session_id="ui",
        parent_session_id=None, dispatched_at=time.time(), owner=owner, task={"goal": "inert"})


def _own_stamp() -> OwnerStamp:
    return OwnerStamp(pid=os.getpid(), started_at=get_process_start_time(os.getpid()))


def _drop_tables(home, *names: str) -> None:
    with closing(sqlite3.connect(home / "state.db")) as conn:
        for name in names:
            conn.execute(f"DROP TABLE {name}")
        conn.commit()


def test_missing_store_is_no_work_and_creates_nothing(home):
    assert profile_has_durable_work(home, now=time.time()) is False
    assert not (home / "state.db").exists()


def test_zero_byte_store_is_no_work(home):
    (home / "state.db").touch()
    assert profile_has_durable_work(home, now=time.time()) is False


def test_empty_ledgers_are_no_work(home, coordination):
    assert profile_has_durable_work(home, now=time.time()) is False


def test_unexpired_lease_with_a_live_or_unknown_holder_is_work(home, coordination):
    assert coordination.try_acquire_turn_lease(session_id=SessionId("conversation"), holder=LIVE_HOLDER)
    expires_at = coordination.turn_lease_expires_at(session_id=SessionId("conversation"), holder=LIVE_HOLDER)
    assert profile_has_durable_work(home, now=expires_at - 1) is True
    # A lease is live strictly before its expiry.
    assert profile_has_durable_work(home, now=expires_at) is False


def test_a_live_lease_answers_without_reading_the_delegations(home, coordination, monkeypatch):
    from persistence.sqlite.authority.coordination import SQLiteCoordinationRepository

    def unread(self):
        raise AssertionError("delegations read after a live lease already answered")

    assert coordination.try_acquire_turn_lease(session_id=SessionId("conversation"), holder=LIVE_HOLDER)
    monkeypatch.setattr(SQLiteCoordinationRepository, "list_active_delegation_owners", unread)
    assert profile_has_durable_work(home, now=time.time()) is True


def test_lease_held_by_a_dead_process_is_no_work(home, coordination):
    assert coordination.try_acquire_turn_lease(session_id=SessionId("conversation"), holder=dead_holder())
    assert profile_has_durable_work(home, now=time.time()) is False


def test_running_delegation_blocks_while_its_owner_may_be_live(home, coordination):
    _dispatch(coordination, "mine", _own_stamp())
    assert profile_has_durable_work(home, now=time.time()) is True


def test_delegation_without_an_owner_pid_is_work(home, coordination):
    _dispatch(coordination, "legacy", OwnerStamp(pid=0, started_at=None))
    assert profile_has_durable_work(home, now=time.time()) is True


def test_delegation_with_a_null_owner_is_work(home, coordination):
    # Rows written before owner stamps existed carry NULL; an unknown owner may still be working.
    _dispatch(coordination, "pre-stamp", _own_stamp())
    with closing(sqlite3.connect(home / "state.db")) as conn:
        conn.execute("UPDATE async_delegations SET owner_pid = NULL, owner_started_at = NULL")
        conn.commit()
    assert profile_has_durable_work(home, now=time.time()) is True


def test_delegation_of_a_dead_or_reused_owner_is_no_work(home, coordination):
    _dispatch(coordination, "dead", OwnerStamp(pid=dead_pid(), started_at=None))
    assert profile_has_durable_work(home, now=time.time()) is False
    started = get_process_start_time(os.getpid())
    if started is None:
        pytest.skip("process start time unreadable on this host")
    _dispatch(coordination, "reused", OwnerStamp(pid=os.getpid(), started_at=started + 10_000))
    assert profile_has_durable_work(home, now=time.time()) is False


@pytest.mark.parametrize("state, busy", [
    ("running", True), ("stalling", True), ("finalizing", True),
    ("completed", False), ("error", False), ("unknown", False),
])
def test_only_active_delegation_states_count(home, coordination, state, busy):
    _dispatch(coordination, "d", _own_stamp())
    with closing(sqlite3.connect(home / "state.db")) as conn:
        conn.execute("UPDATE async_delegations SET state = ?", (state,))
        conn.commit()
    assert profile_has_durable_work(home, now=time.time()) is busy


def test_live_lease_counts_when_the_delegation_table_is_absent(home, coordination):
    assert coordination.try_acquire_turn_lease(session_id=SessionId("conversation"), holder=LIVE_HOLDER)
    _drop_tables(home, "async_delegations")
    assert profile_has_durable_work(home, now=time.time()) is True


def test_live_delegation_counts_when_the_lease_table_is_absent(home, coordination):
    _dispatch(coordination, "mine", _own_stamp())
    _drop_tables(home, "session_turn_leases")
    assert profile_has_durable_work(home, now=time.time()) is True


def test_neither_table_is_no_work(home, coordination):
    _drop_tables(home, "session_turn_leases", "async_delegations")
    assert profile_has_durable_work(home, now=time.time()) is False


def test_profile_naming_an_unknown_store_provider_keeps_the_gateway_awake(home):
    # Its work cannot be read through a provider Hermes does not know, so it fails awake like any unreadable store.
    open_persistence(profile_scope(home=home), eager=True).close()
    (home / "config.yaml").write_text("persistence:\n  provider: nonexistent\n", encoding="utf-8")
    assert not gateway_is_idle(_idle_runner())


def test_unknown_store_provider_is_warned_once_per_profile(home, caplog):
    open_persistence(profile_scope(home=home), eager=True).close()
    (home / "config.yaml").write_text("persistence:\n  provider: nonexistent\n", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="gateway.scale_to_zero"):
        for _ in range(3):
            assert not gateway_is_idle(_idle_runner())
    warnings = [r.getMessage() for r in caplog.records if r.name == "gateway.scale_to_zero" and r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert str(home) in warnings[0] and "persistence.provider" in warnings[0] and "nonexistent" in warnings[0]


def test_the_provider_warning_comes_back_after_a_good_read(home, caplog):
    open_persistence(profile_scope(home=home), eager=True).close()
    config = home / "config.yaml"
    with caplog.at_level(logging.WARNING, logger="gateway.scale_to_zero"):
        for provider in ("nonexistent", "sqlite", "nonexistent-again"):
            config.write_text(f"persistence:\n  provider: {provider}\n", encoding="utf-8")
            os.utime(config, (time.time() + len(provider), time.time() + len(provider)))
            gateway_is_idle(_idle_runner())
    assert len([r for r in caplog.records if r.name == "gateway.scale_to_zero" and r.levelno == logging.WARNING]) == 2


def test_a_bad_row_after_the_store_opened_is_not_blamed_on_the_provider(home, coordination, caplog):
    _dispatch(coordination, "garbled", _own_stamp())
    with closing(sqlite3.connect(home / "state.db")) as conn:
        conn.execute("UPDATE async_delegations SET owner_pid = 'not-a-pid'")
        conn.commit()
    with caplog.at_level(logging.WARNING, logger="gateway.scale_to_zero"):
        assert not gateway_is_idle(_idle_runner())
    assert not [r for r in caplog.records if "persistence.provider" in r.getMessage()]


def test_store_probe_converts_config_backend_exit_and_warns_once(home, monkeypatch, caplog):
    # ConfigBackendUnavailable is a SystemExit; the store probe re-raises it as an ordinary error the idle check catches.
    from hermes_cli.config_backend import ConfigBackendUnavailable

    open_persistence(profile_scope(home=home), eager=True).close()
    monkeypatch.setenv("HERMES_CONFIG_BACKEND", "remote")
    monkeypatch.delenv("HERMES_CONFIG_INSTANCE_ID", raising=False)
    with caplog.at_level(logging.WARNING, logger="gateway.scale_to_zero"):
        with pytest.raises(RuntimeError) as error:
            profile_has_durable_work(home, now=time.time())
        assert isinstance(error.value.__cause__, ConfigBackendUnavailable)
        assert not gateway_is_idle(_idle_runner())
    warnings = [r.getMessage() for r in caplog.records if r.name == "gateway.scale_to_zero" and r.levelno == logging.WARNING]
    assert len(warnings) == 1 and str(home) in warnings[0] and "config" in warnings[0]


def test_locked_store_keeps_the_gateway_awake(home):
    open_persistence(profile_scope(home=home), eager=True).close()
    assert gateway_is_idle(_idle_runner())
    with closing(sqlite3.connect(home / "state.db", timeout=0)) as holder:
        holder.execute("PRAGMA locking_mode=EXCLUSIVE")
        holder.execute("BEGIN EXCLUSIVE")
        assert not gateway_is_idle(_idle_runner())
        holder.rollback()


def test_unreadable_store_keeps_the_gateway_awake(home):
    (home / "state.db").write_bytes(b"not a sqlite database" * 64)
    assert not gateway_is_idle(_idle_runner())

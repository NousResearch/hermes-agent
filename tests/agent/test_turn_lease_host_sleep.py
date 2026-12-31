"""Session turn lease across a host sleep (#144503).

Reproduces a macOS incident: the host slept 922 s mid-turn (pmset Sleep 03:42:31 -> DarkWake
03:57:53), and the first refresh tick after wake logged "stayed locked through its lifetime" and
hard-interrupted a turn whose lease row nobody had taken. Real store; the wall clock (row
expiry stamps, reclaim) jumps 922 s while the awake clock (``time.monotonic`` on macOS, which
stops during sleep) moves only 5 s.
"""
import time
from types import SimpleNamespace

import pytest

from agent import turn_facade_lease
from agent.turn_facade_lease import LEASE_TTL_SECONDS, DurableTurnLease
from persistence import StoreContention
from persistence.sqlite.authority import coordination as sqlite_coordination
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session

SLEEP_WALL_S = 922.0
SLEEP_AWAKE_S = 5.0


class _Clocks:
    def __init__(self):
        self.wall = 1000.0
        self.awake = time.monotonic()

    def sleep_host(self):
        self.wall += SLEEP_WALL_S
        self.awake += SLEEP_AWAKE_S


@pytest.fixture
def leased(tmp_path, monkeypatch):
    clocks = _Clocks()
    fake_time = SimpleNamespace(time=lambda: clocks.wall, monotonic=time.monotonic, sleep=time.sleep)
    monkeypatch.setattr(turn_facade_lease, "time", fake_time)
    monkeypatch.setattr(sqlite_coordination, "time", fake_time)
    # raising=False: the pre-fix module has no awake clock; it must then fail on behaviour.
    monkeypatch.setattr(turn_facade_lease, "awake_seconds", lambda: clocks.awake, raising=False)

    handle = open_persistence(profile_scope(home=tmp_path))
    seed_session(handle, "s1", "test")
    rows = handle.coordination
    assert rows.try_acquire_turn_lease(session_id="s1", holder="h", ttl_seconds=LEASE_TTL_SECONDS)
    interrupts = []
    agent = SimpleNamespace(session_id="s1", interrupt=lambda msg, **kw: interrupts.append(msg))
    lease = DurableTurnLease(agent, None, "s1", "h", persistence=handle,
                             expires_at=rows.turn_lease_expires_at(session_id="s1", holder="h"))
    lease.turn_active = True
    yield clocks, rows, lease, interrupts
    handle.close()


def test_first_tick_after_922s_sleep_renews_an_untaken_lease(leased):
    clocks, rows, lease, interrupts = leased
    clocks.sleep_host()
    assert rows.turn_lease_expires_at(session_id="s1", holder="h") < clocks.wall, "the row expired on the wall clock"

    assert lease.refresh_tick() is None
    assert interrupts == [] and lease.interrupt_message is None
    assert lease.stop.is_set() is False
    # The holder-fenced renewal landed: the row is ours again, a full TTL past the wake-up.
    assert rows.turn_lease_expires_at(session_id="s1", holder="h") >= clocks.wall + LEASE_TTL_SECONDS - 1.0


def test_first_tick_after_922s_sleep_still_stops_when_a_successor_took_the_row(leased):
    clocks, rows, lease, interrupts = leased
    clocks.sleep_host()
    # The row expired on the wall clock while the host slept; another turn reclaims it.
    assert rows.try_acquire_turn_lease(session_id="s1", holder="h2", ttl_seconds=LEASE_TTL_SECONDS)

    assert lease.refresh_tick() is False
    assert len(interrupts) == 1 and lease.interrupt_message == interrupts[0]
    assert rows.turn_lease_expires_at(session_id="s1", holder="h") is None
    assert rows.turn_lease_expires_at(session_id="s1", holder="h2") is not None


def test_a_store_still_locked_after_the_sleep_stops_the_turn(leased, monkeypatch):
    """The row is past its expiry, so whoever gets the write lock next can take it: the turn gets one
    renewal after the wake, not a whole awake TTL of retries."""
    clocks, rows, lease, interrupts = leased
    clocks.sleep_host()

    def locked(**kwargs):
        raise StoreContention("database is locked")

    monkeypatch.setattr(rows, "refresh_turn_lease", locked)
    assert lease.refresh_tick() is False
    assert len(interrupts) == 1

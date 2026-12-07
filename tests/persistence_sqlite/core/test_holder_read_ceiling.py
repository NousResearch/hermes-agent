"""The process-wide read-connection ceiling is set through ``persistence_assembly.set_read_connection_ceiling``."""

import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._state import readpool as readpool_module
from persistence.sqlite._state.readpool import _READ_POOL_MAX, _READ_POOL_PROCESS_MAX
from persistence.sqlite.conversation._store.sessions import create_session
from persistence_assembly import set_read_connection_ceiling


@pytest.fixture
def restore_ceiling():
    yield
    set_read_connection_ceiling(_READ_POOL_PROCESS_MAX)


def _open_holders(tmp_path, n_files):
    holders = []
    for i in range(n_files):
        d = StoreHolder(tmp_path / f"p{i}" / "state.db")
        create_session(d, "s1", "cli", model="m")
        holders.append(d)
    return holders


@pytest.mark.requires_wal
def test_raised_ceiling_lets_every_profile_fill_its_pool(tmp_path, restore_ceiling):
    """A multiplexer serving more profiles than the default fits keeps every pool full when raised."""
    n_files = _READ_POOL_PROCESS_MAX // _READ_POOL_MAX + 2
    set_read_connection_ceiling(n_files * _READ_POOL_MAX)
    holders = _open_holders(tmp_path, n_files)
    try:
        held = []
        for d in holders:
            for _ in range(_READ_POOL_MAX):
                conn = d._checkout_read_conn()
                if conn is None:
                    break
                held.append((d, conn))
        assert len(held) == n_files * _READ_POOL_MAX > _READ_POOL_PROCESS_MAX
        for d, conn in held:
            d._close_read_conn(conn)
    finally:
        for d in holders:
            d.close()


@pytest.mark.requires_wal
def test_lowered_ceiling_refuses_new_reads_without_closing_open_ones(tmp_path, restore_ceiling):
    """Lowering below what is held keeps open connections and refuses new ones until enough release."""
    first, second = holders = _open_holders(tmp_path, 2)
    try:
        held = [first._checkout_read_conn() for _ in range(3)]
        assert all(conn is not None for conn in held)
        set_read_connection_ceiling(2)

        assert second._checkout_read_conn() is None
        assert all(conn.execute("SELECT 1").fetchone()[0] == 1 for conn in held)

        for conn in held:
            first._close_read_conn(conn)
        conn = second._checkout_read_conn()
        assert conn is not None
        second._close_read_conn(conn)
    finally:
        for d in holders:
            d.close()
    assert readpool_module._process_read_permits.try_acquire(), "a process permit was stranded"
    readpool_module._process_read_permits.release()


def test_ceiling_below_one_is_rejected(restore_ceiling):
    with pytest.raises(ValueError):
        set_read_connection_ceiling(0)

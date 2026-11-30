"""A one-time data backfill that lost the write lock to a sibling process must not be lost for good.

``_run_data_migrations`` stamps ``schema_version`` at the end of the chain whether or not each
best-effort backfill ran, and schema init runs on a 1s-timeout connection. A sibling holding the
write lock at that instant made a backfill fail busy; the failure was swallowed and the version
still advanced, so the ``current_version < N`` gate never ran it again.
"""

import sqlite3

from persistence.sqlite import _schema
from persistence.sqlite._holder import StoreHolder


def _store_at_version(tmp_path, version):
    path = tmp_path / "state.db"
    holder = StoreHolder(db_path=path)
    holder._execute_write(lambda conn: conn.execute("UPDATE schema_version SET version = ?", (version,)))
    holder.close()
    return path


def test_a_contended_backfill_runs_again_on_the_next_open(tmp_path, monkeypatch):
    path = _store_at_version(tmp_path, 17)
    calls = []
    real_backfill = _schema._backfill_gateway_metadata_from_sessions_json

    def contended_once(holder, cursor):
        calls.append("v18")
        if len(calls) == 1:
            raise sqlite3.OperationalError("database is locked")
        return real_backfill(holder, cursor)

    monkeypatch.setattr(_schema, "_backfill_gateway_metadata_from_sessions_json", contended_once)

    StoreHolder(db_path=path).close()
    assert calls == ["v18"]
    StoreHolder(db_path=path).close()
    assert calls == ["v18", "v18"], "the next open never retried the contended backfill"
    StoreHolder(db_path=path).close()
    assert calls == ["v18", "v18"], "a completed backfill ran again"

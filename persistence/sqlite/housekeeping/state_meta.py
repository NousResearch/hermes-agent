"""``StateMetaRepository`` on SQLite: the ``state_meta`` key/value rows, read and written through the store holder's
own ``get_meta``, ``set_meta`` and ``list_meta_prefix``."""

from __future__ import annotations

from typing import Callable, Optional

from persistence.housekeeping.state_meta import StateMetaEntry, validate_replacement

from .._backend import SQLiteStore, register_repository, translated

__all__ = ["SQLiteStateMetaRepository"]


class _ExpectationFailed(Exception):
    """Leave the write callback by exception so even earlier changes roll back."""


class SQLiteStateMetaRepository:
    """Core-owned bookkeeping keys of the bound profile's ``state.db``."""

    def __init__(self, store: SQLiteStore) -> None:
        self._store = store

    def get(self, key: str) -> Optional[str]:
        if not key:
            raise ValueError("state_meta key must be non-empty")
        with translated():
            return self._store.holder().get_meta(key)

    def get_many(self, keys: tuple[str, ...]) -> tuple[Optional[str], ...]:
        if not keys:
            raise ValueError("state_meta get_many requires at least one key")
        if any(not key for key in keys):
            raise ValueError("state_meta key must be non-empty")
        with translated():
            return self._store.holder().get_meta_many(keys)

    def set(self, key: str, value: str, *, patience_s: Optional[float] = None) -> None:
        if not key:
            raise ValueError("state_meta key must be non-empty")
        with translated():
            self._store.holder().set_meta(key, value, patience_s=patience_s)

    def replace(self, key: str, expected: str, value: str) -> bool:
        if not key:
            raise ValueError("state_meta key must be non-empty")
        with translated():
            return self._store.holder().replace_meta(key, expected, value)

    def replace_many(self, expected_by_key: dict[str, str | None], value_by_key: dict[str, str]) -> bool:
        validate_replacement(expected_by_key, value_by_key)

        def replace_rows(conn):
            for key, expected in expected_by_key.items():
                value = value_by_key[key]
                if expected is None:
                    changed = conn.execute(
                        "INSERT INTO state_meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO NOTHING",
                        (key, value),
                    )
                else:
                    changed = conn.execute(
                        "UPDATE state_meta SET value = ? WHERE key = ? AND value = ?",
                        (value, key, expected),
                    )
                if changed.rowcount != 1:
                    raise _ExpectationFailed

        def write(conn):
            # The holder can join an outer write whose caller handles the failure
            # and commits. Undo this replacement before returning control to it.
            conn.execute("SAVEPOINT state_meta_replace_many")
            try:
                replace_rows(conn)
            except BaseException:
                # SQLite may already have rolled back the entire transaction.
                if conn.in_transaction:
                    conn.execute("ROLLBACK TO state_meta_replace_many")
                    conn.execute("RELEASE state_meta_replace_many")
                raise
            conn.execute("RELEASE state_meta_replace_many")

        with translated():
            try:
                self._store.holder()._execute_write(write)
            except _ExpectationFailed:
                return False
        return True

    def set_at_admission_boundary(self, key: str, encode: Callable[[int], str], *, expected: str | None = None) -> bool:
        if not key:
            raise ValueError("state_meta key must be non-empty")
        with translated():
            holder = self._store.holder()

            def write(conn):
                # BEGIN IMMEDIATE orders the marker and the pause together with every admit.
                seq = conn.execute("SELECT COALESCE(MAX(seq), 0) FROM session_admissions").fetchone()[0]
                if expected is None:
                    holder.set_meta(key, encode(seq), cursor=conn.cursor())
                    return True
                return conn.execute("UPDATE state_meta SET value = ? WHERE key = ? AND value = ?",
                                    (encode(seq), key, expected)).rowcount == 1

            return holder._execute_write(write)

    def list_prefix(self, prefix: str) -> tuple[StateMetaEntry, ...]:
        if not prefix:
            raise ValueError("state_meta prefix must be non-empty")
        with translated():
            rows = self._store.holder().list_meta_prefix(prefix)
        # The store's LIKE folds ASCII case and returns stored (rowid) order.
        return tuple(StateMetaEntry(key, value) for key, value in rows)


register_repository("state_meta", SQLiteStateMetaRepository)

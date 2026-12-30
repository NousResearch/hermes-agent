"""``StateMetaRepository`` on SQLite: the ``state_meta`` key/value rows, read and written through the store holder's
own ``get_meta``, ``set_meta`` and ``list_meta_prefix``."""

from __future__ import annotations

from typing import Callable, Optional

from persistence.housekeeping.state_meta import StateMetaEntry

from .._backend import SQLiteStore, register_repository, translated

__all__ = ["SQLiteStateMetaRepository"]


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

    def set(self, key: str, value: str, *, patience_s: Optional[float] = None,
            on_rolled_back: Optional[Callable[[], None]] = None,
            on_attempt_settled: Optional[Callable[[bool], None]] = None) -> None:
        if not key:
            raise ValueError("state_meta key must be non-empty")
        with translated():
            self._store.holder().set_meta(key, value, patience_s=patience_s,
                                          on_rolled_back=on_rolled_back,
                                          on_attempt_settled=on_attempt_settled)

    def replace(self, key: str, expected: str, value: str, *,
                on_rolled_back: Optional[Callable[[], None]] = None,
                on_attempt_settled: Optional[Callable[[bool], None]] = None) -> bool:
        if not key:
            raise ValueError("state_meta key must be non-empty")
        with translated():
            return self._store.holder().replace_meta(key, expected, value,
                                                     on_rolled_back=on_rolled_back,
                                                     on_attempt_settled=on_attempt_settled)

    def create_if_absent(self, key: str, value: str, *,
                         on_rolled_back: Callable[[], None] | None = None,
                         on_attempt_settled: Callable[[bool], None] | None = None) -> bool:
        if not key:
            raise ValueError("state_meta key must be non-empty")
        with translated():
            return self._store.holder().create_meta_if_absent(
                key, value, on_rolled_back=on_rolled_back,
                on_attempt_settled=on_attempt_settled)

    def set_at_admission_boundary(self, key: str, encode: Callable[[int], str], *, expected: str | None = None,
                                  on_rolled_back: Callable[[], None] | None = None,
                                  on_attempt_settled: Callable[[bool], None] | None = None) -> bool:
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

            return holder._execute_write(write, on_rolled_back=on_rolled_back,
                                         on_attempt_settled=on_attempt_settled)

    def list_prefix(self, prefix: str) -> tuple[StateMetaEntry, ...]:
        if not prefix:
            raise ValueError("state_meta prefix must be non-empty")
        with translated():
            rows = self._store.holder().list_meta_prefix(prefix)
        # The store's LIKE folds ASCII case and returns stored (rowid) order.
        return tuple(StateMetaEntry(key, value) for key, value in rows)


register_repository("state_meta", SQLiteStateMetaRepository)

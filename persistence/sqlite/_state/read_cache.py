"""Bounded cache for repeated session polls on a single SQLite store holder."""

from __future__ import annotations

import sqlite3
import threading
from collections import OrderedDict
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, TypeVar

from .common import stat_db_file_identity

if TYPE_CHECKING:
    from persistence.sqlite._holder import StoreHolder

T = TypeVar("T")
_Token = tuple[int, int, int, tuple[int, int]]


class ReadCache:
    _READ_CACHE_MAX = 64

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._write_epoch = 0
        self._external_epoch = 0
        self._conn_data_versions: dict[int, int] = {}
        self._entries: OrderedDict[tuple, tuple[_Token, Any]] = OrderedDict()

    def reader_closed(self, conn: sqlite3.Connection) -> None:
        with self._lock:
            self._conn_data_versions.pop(id(conn), None)

    def invalidate(self, *, closing: bool = False) -> None:
        # SQLite's data_version does not advance for a connection's own commits.
        with self._lock:
            self._write_epoch += 1
            self._entries.clear()
            if closing:
                self._conn_data_versions.clear()

    def _read_cache_token(self, holder: StoreHolder) -> _Token | None:
        identity = stat_db_file_identity(holder.db_path)
        if identity is None:
            return None

        def _probe(conn: sqlite3.Connection) -> _Token:
            dv = int(conn.execute("PRAGMA data_version").fetchone()[0])
            sv = int(conn.execute("PRAGMA main.schema_version").fetchone()[0])
            # Versions are comparable only on the same connection. Record the
            # observation before the pool can lend this reader again or close it.
            with self._lock:
                if self._conn_data_versions.get(id(conn)) != dv:
                    self._conn_data_versions[id(conn)] = dv
                    self._external_epoch += 1
                    self._entries.clear()
                return self._write_epoch, self._external_epoch, sv, identity

        return holder._read_retrying_ioerr(_probe)

    def read(
        self,
        holder: StoreHolder,
        cache_key: tuple,
        compute: Callable[[], T],
        *,
        copy_result: Callable[[T], T],
    ) -> T:
        token_before = self._read_cache_token(holder)
        if token_before is None:
            return compute()
        with self._lock:
            cached = self._entries.get(cache_key)
            if cached is not None and cached[0] == token_before:
                self._entries.move_to_end(cache_key)
                return copy_result(cached[1])
        result = compute()
        if self._read_cache_token(holder) == token_before:
            stored = copy_result(result)
            with self._lock:
                self._entries[cache_key] = (token_before, stored)
                self._entries.move_to_end(cache_key)
                while len(self._entries) > self._READ_CACHE_MAX:
                    self._entries.popitem(last=False)
        return result

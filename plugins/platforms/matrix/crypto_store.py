"""Open the mautrix crypto store for the selected E2EE backend, converting a libolm one first."""

from __future__ import annotations

import asyncio
import logging
import sqlite3
import threading
from pathlib import Path
from typing import Any, Awaitable, Callable, Sequence

from plugins.platforms.matrix import crypto_backend
from plugins.platforms.matrix.crypto_migration import (
    backup_if_libolm_store, holds_libolm_account, libolm_store_problem, migrate_store_to_vodozemac)

logger = logging.getLogger(__name__)


def _opened_path(url: str) -> Path:
    """The file mautrix opens for *url*. It decodes the path, so a home whose name holds ``%20``, ``#``
    or ``?`` has its store elsewhere, and reads a relative one from the root. Existing stores are
    there, so the backup must look there too."""
    from yarl import URL

    opened = Path(URL(url).path.lstrip("/"))
    return opened if opened.drive else Path("/", opened)  # a drive only on Windows


async def _back_up(db_path: Path, account_id: str, pickle_keys: Sequence[str]) -> Path | None:
    """The rollback copy, made off the event loop because a store can be large.

    Cancelling the connect does not stop the thread, and the loop may be gone when it finishes, so
    whichever of the two comes last removes the copy nobody will use.
    """
    guard = threading.Lock()
    abandoned = False
    made: Path | None = None

    def copy() -> Path | None:
        nonlocal made
        path = backup_if_libolm_store(db_path, account_id, pickle_keys)
        with guard:
            if path is not None and abandoned:
                path.unlink(missing_ok=True)
            made = path
        return path

    def abandon() -> None:
        nonlocal abandoned
        with guard:
            abandoned = True
            if made is not None:
                made.unlink(missing_ok=True)

    try:
        return await asyncio.to_thread(copy)
    except asyncio.CancelledError:
        abandon()
        raise


def _is_redundant(db_path: Path, account_id: str, pickle_keys: Sequence[str]) -> bool:
    """Is a rollback copy pointless because the store itself is still libolm?

    Read from the closed store, not inferred from the error: a cancelled conversion can still have
    committed, and then the copy is the only way back.
    """
    try:
        return holds_libolm_account(db_path, account_id, pickle_keys)
    except (ImportError, OSError, sqlite3.Error):
        return False


async def open_crypto_store(
        db_path: Path, account_id: str, device_id: str, pickle_device: str, *,
        reset_if_device_changed: Callable[[Any, str], Awaitable[bool]],
        repickle_legacy_account: Callable[[Any, Any, str, str], Awaitable[bool]]) -> tuple[Any, Any]:
    """The started database and its opened store.

    ``device_id`` is the token's real device ("" when unknown); ``pickle_device`` names it in the
    pickle key, or the account is stored under a key that can never be looked up. On any error the
    database is closed, and the rollback copy goes if the store was not converted: a retry would
    write another set of private keys.
    """
    from mautrix.crypto.store.asyncpg import PgCryptoStore
    from mautrix.util.async_db import Database

    url = f"sqlite:///{db_path}"
    stored_at = _opened_path(url)
    pickle_key = f"{account_id}:{pickle_device}"
    pickle_keys = tuple(dict.fromkeys((pickle_key, f"{account_id}:default", account_id)))
    backup = None
    if crypto_backend.selected_backend() == crypto_backend.VODOZEMAC:
        # Raises when a needed copy cannot be written: the store is then never opened, because the
        # first vodozemac save would make it unreadable to libolm.
        backup = await _back_up(stored_at, account_id, pickle_keys)
    db = None
    try:
        db = Database.create(url, upgrade_table=PgCryptoStore.upgrade_table)
        await db.start()
        store = PgCryptoStore(account_id=account_id, pickle_key=pickle_key, db=db)
        await store.open()
        was_reset = bool(device_id) and await reset_if_device_changed(store, device_id)
        if backup and not was_reset:  # before anything loads (and could save) the libolm account
            await migrate_store_to_vodozemac(db, account_id, pickle_keys)
        if device_id:  # after the conversion: a failed one leaves the store exactly as it was
            await store.put_device_id(device_id)
        if was_reset:  # a just-deleted store has no account to check
            return db, store
        if not await repickle_legacy_account(store, db, account_id, pickle_key):
            logger.warning("Matrix: crypto pickle migration failed — E2EE may not work correctly")
        if crypto_backend.selected_backend() == crypto_backend.LIBOLM:
            problem = await libolm_store_problem(db, account_id, pickle_key)
            if problem:  # fail closed with the remedy, before mautrix touches the store
                raise RuntimeError(problem)
        return db, store
    except BaseException:
        if db is not None:
            await db.stop()
        if backup and _is_redundant(stored_at, account_id, pickle_keys):
            backup.unlink(missing_ok=True)
        raise

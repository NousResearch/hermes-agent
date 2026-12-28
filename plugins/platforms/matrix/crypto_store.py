"""Open the mautrix crypto store for the selected E2EE backend, converting a libolm one first."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any, Awaitable, Callable

from plugins.platforms.matrix import crypto_backend
from plugins.platforms.matrix.crypto_migration import (
    backup_if_libolm_store, libolm_store_problem, migrate_store_to_vodozemac)

logger = logging.getLogger(__name__)


async def open_crypto_store(
        db_path: Path, account_id: str, device_id: str, pickle_device: str, *,
        reset_if_device_changed: Callable[[Any, str], Awaitable[bool]],
        repickle_legacy_account: Callable[[Any, Any, str, str], Awaitable[bool]]) -> tuple[Any, Any]:
    """The started database and its opened store.

    ``device_id`` is the token's real device ("" when unknown); ``pickle_device`` names it in the
    pickle key, or the account is stored under a key that can never be looked up. On any error the
    database is closed, and a rollback copy goes unless the store was converted: while it still is
    libolm the copy is redundant, and a retry would write another set of private keys.
    """
    from mautrix.crypto.store.asyncpg import PgCryptoStore
    from mautrix.util.async_db import Database

    pickle_key = f"{account_id}:{pickle_device}"
    pickle_keys = tuple(dict.fromkeys((pickle_key, f"{account_id}:default", account_id)))
    backup = None
    if crypto_backend.selected_backend() == crypto_backend.VODOZEMAC:
        # Raises when a needed copy cannot be written: the store is then never opened, because the
        # first vodozemac save would make it unreadable to libolm. Off the event loop: it can be large.
        backup = await asyncio.to_thread(backup_if_libolm_store, db_path, account_id, pickle_keys)
    db = None
    converted = False
    try:
        db = Database.create(f"sqlite:///{db_path}", upgrade_table=PgCryptoStore.upgrade_table)
        await db.start()
        store = PgCryptoStore(account_id=account_id, pickle_key=pickle_key, db=db)
        await store.open()
        was_reset = bool(device_id) and await reset_if_device_changed(store, device_id)
        if backup and not was_reset:  # before anything loads (and could save) the libolm account
            await migrate_store_to_vodozemac(db, account_id, pickle_keys)
        converted = True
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
        if backup and not converted:
            backup.unlink(missing_ok=True)
        if db is not None:
            await db.stop()
        raise

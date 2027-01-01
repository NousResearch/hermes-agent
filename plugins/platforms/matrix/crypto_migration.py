"""One-time migration of a mautrix crypto store from libolm pickles to vodozemac pickles.

Runs only when the vodozemac backend is active (``crypto_backend``), from
``MatrixAdapter._connect_setup_e2ee``:

1. :func:`backup_if_libolm_store` -- before the database is opened, copy ``crypto.db`` to
   ``crypto.db.libolm-backup-<UTC timestamp>`` (0600) if this bot's account in it is still a
   libolm pickle. The migration is one-way, so this copy is the last resort if it goes wrong.
2. :func:`migrate_store_to_vodozemac` -- in one transaction, re-pickle the Olm account, Olm
   sessions and inbound Megolm sessions in vodozemac format under the current pickle key, and
   delete libolm *outbound* Megolm sessions, which vodozemac cannot import. Deleting those loses
   nothing: recipients already hold the matching inbound keys, and mautrix creates and shares a
   fresh outbound session on the next encrypted send.

A store is therefore either all libolm or migrated, and the account's format says which. Identity
keys, device ID, cross-signing state, known devices and every inbound Megolm session (i.e.
readable history) are preserved.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import time
from contextlib import closing, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

logger = logging.getLogger(__name__)

_OLM_TABLE = "crypto_olm_session"
_INBOUND_TABLE = "crypto_megolm_inbound_session"
_OUTBOUND_TABLE = "crypto_megolm_outbound_session"


@dataclass
class MigrationReport:
    account: bool = False
    olm_sessions: int = 0
    inbound_group_sessions: int = 0
    outbound_group_sessions_dropped: int = 0
    unreadable: int = 0


def _load_libolm(vz_cls: Any, pickled: Any, pickle_keys: Iterable[str]) -> Any | None:
    """The vodozemac object in a libolm pickle readable under one of *pickle_keys*, else None."""
    for key in pickle_keys:
        try:
            return vz_cls.from_libolm_pickle(bytes(pickled).decode("utf-8"), key.encode("utf-8"))
        except ValueError:  # vodozemac's pickle exceptions and UnicodeDecodeError are ValueErrors
            continue
    return None


BACKUP_INFIX = ".libolm-backup-"


class CryptoStoreBackupError(RuntimeError):
    """A libolm store needs a rollback copy before vodozemac writes to it, and none was written."""


def _create_private_file(path: Path) -> Path:
    """Create *path* empty with mode 0600 (never pre-existing), so key material is never
    readable through the umask while it is being copied. Adds a counter on a name clash."""
    for attempt in range(100):
        candidate = path if attempt == 0 else path.with_name(f"{path.name}.{attempt}")
        try:
            os.close(os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
        except FileExistsError:
            continue
        return candidate
    raise FileExistsError(f"no free backup name next to {path}")


def holds_libolm_account(db_path: Path, account_id: str, pickle_keys: Iterable[str]) -> bool:
    """Is *account_id*'s Olm account in this store a libolm pickle, i.e. is it not converted yet?"""
    import vodozemac
    with closing(sqlite3.connect(f"{db_path.absolute().as_uri()}?mode=ro", uri=True)) as conn:
        has_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='crypto_account'").fetchone()
        row = conn.execute("SELECT account FROM crypto_account WHERE account_id=?",
                           (account_id,)).fetchone() if has_table else None
    return row is not None and row[0] is not None and _load_libolm(
        vodozemac.Account, row[0], pickle_keys) is not None


def backup_if_libolm_store(db_path: Path, account_id: str, pickle_keys: Iterable[str]) -> Path | None:
    """Copy *db_path* aside if *account_id*'s Olm account in it is a libolm pickle.

    Returns the backup, or None when there is nothing to migrate (no store or account, already
    vodozemac, or readable under none of *pickle_keys*). Raises :class:`CryptoStoreBackupError`
    when a backup is needed but could not be written: without it there is no way back to libolm,
    so the caller must not open the store.

    Restoring it under the same device is lossy: the homeserver keeps handing out one-time keys
    uploaded after the copy, which it does not hold. The documented way back is a new access token.

    The copy leaves out the Olm and outbound Megolm sessions. Both advance with every message, so
    a restored old copy would encrypt with keys the recipients already used and could not read.
    libolm opens fresh ones instead.
    """
    if not db_path.exists():
        return None
    backup: Path | None = None
    try:
        if not holds_libolm_account(db_path, account_id, pickle_keys):
            return None
        backup = _create_private_file(db_path.with_name(
            f"{db_path.name}{BACKUP_INFIX}{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"))
        with closing(sqlite3.connect(db_path)) as src, closing(sqlite3.connect(backup)) as dst:
            src.backup(dst)  # consistent copy, includes WAL contents; dst inherits 0600
            for table in (_OLM_TABLE, _OUTBOUND_TABLE):
                dst.execute(f"DELETE FROM {table}")
            dst.commit()
    except (ImportError, OSError, sqlite3.Error) as exc:
        if backup is not None:  # never leave a partial copy that looks like a rollback point
            with suppress(OSError):
                backup.unlink()
        raise CryptoStoreBackupError(
            f"could not back up the libolm crypto store before migrating it to vodozemac: {exc}") from exc
    logger.info("Matrix: backed up libolm crypto store to %s before migrating it to vodozemac", backup)
    return backup


async def libolm_store_problem(crypto_db: Any, account_id: str, pickle_key: str) -> str | None:
    """Why python-olm cannot open this store (it was migrated to vodozemac), or None if it can.

    Checked before mautrix loads the account, so a libolm fallback on a migrated store fails
    closed with a remedy instead of a bare unpickling error.
    """
    import olm  # the real python-olm: only called when crypto_backend selected libolm

    row = await crypto_db.fetchrow("SELECT account FROM crypto_account WHERE account_id=$1", account_id)
    if row is None or row["account"] is None:
        return None  # fresh store: libolm creates its own account
    try:
        olm.Account.from_pickle(bytes(row["account"]), pickle_key)
    except olm.OlmAccountError:
        return ("the crypto store cannot be read by python-olm/libolm (it was migrated to vodozemac, "
                "which is one-way). Set MATRIX_E2EE_BACKEND=vodozemac (or auto), or generate a new "
                "access token so the bot starts libolm as a new device")
    return None


async def migrate_store_to_vodozemac(crypto_db: Any, account_id: str, pickle_keys: Sequence[str]) -> MigrationReport:
    """Re-pickle *account_id*'s libolm rows as vodozemac pickles under ``pickle_keys[0]``.

    The other keys are ones an older install may have pickled with. All or nothing: any error
    rolls the whole store back to libolm and propagates. A session row no known key opens is not
    an error: libolm could not read it either, so it stays as it was and the rest migrates.
    """
    import vodozemac
    from plugins.platforms.matrix.olm_vodozemac import _pickle_key

    report = MigrationReport()
    new_key = _pickle_key(pickle_keys[0])
    async with crypto_db.acquire() as conn, conn.transaction():
        row = await conn.fetchrow("SELECT account FROM crypto_account WHERE account_id=$1", account_id)
        account = None if row is None or row["account"] is None else _load_libolm(
            vodozemac.Account, row["account"], pickle_keys)
        if account is None:
            return report  # nothing to migrate, already vodozemac, or unreadable (reported by the caller)
        for table, vz_cls in ((_OLM_TABLE, vodozemac.Session), (_INBOUND_TABLE, vodozemac.InboundGroupSession)):
            updates = []
            for item in await conn.fetch(f"SELECT session_id, session FROM {table} WHERE account_id=$1", account_id):
                if item["session"] is None:
                    continue
                session = _load_libolm(vz_cls, item["session"], pickle_keys)
                if session is None:
                    report.unreadable += 1
                    logger.warning("Matrix: %s row %s is not a libolm pickle under any known key; leaving "
                                   "it untouched", table, item["session_id"])
                    continue
                updates.append((session.pickle(new_key).encode("utf-8"), account_id, item["session_id"]))
            await conn.executemany(f"UPDATE {table} SET session=$1 WHERE account_id=$2 AND session_id=$3", updates)
            if table == _OLM_TABLE:
                report.olm_sessions = len(updates)
            else:
                report.inbound_group_sessions = len(updates)
        rows = await conn.fetch(f"SELECT room_id FROM {_OUTBOUND_TABLE} WHERE account_id=$1", account_id)
        report.outbound_group_sessions_dropped = len(rows)
        await conn.execute(f"DELETE FROM {_OUTBOUND_TABLE} WHERE account_id=$1", account_id)
        await conn.execute("UPDATE crypto_account SET account=$1 WHERE account_id=$2",
                           account.pickle(new_key).encode("utf-8"), account_id)
        report.account = True
    logger.info(
        "Matrix: migrated crypto store to vodozemac (olm sessions=%d, inbound megolm sessions=%d, "
        "libolm outbound megolm sessions rotated=%d, unreadable rows left=%d)",
        report.olm_sessions, report.inbound_group_sessions, report.outbound_group_sessions_dropped, report.unreadable)
    return report

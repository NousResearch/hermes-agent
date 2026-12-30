"""``HostedRoomAttachmentRepository`` on sqlite-v2: room attachment rows and their content-deduplicated blob files in
the hosted-room tables of either file.

Blob bytes are files under ``<dir of the file>/hosted-room-attachments/blobs/`` (``HostedFiles.attachment_root``). New
bytes are staged before the write transaction, which checks or rewrites the file, so a committed row names a verified
file; released blobs are unlinked after the commit, and the orphan sweep renames ``.tmp-`` staging files, ``.prune-``
quarantine files and unreferenced ``blob_*`` files inside its own write and unlinks them after it. The first attachment
verb on a file in a process first runs the reconciliation of commitments their durable events name, then the prune
with its sweep (the tables are part of the hosted-room layout, so nothing is created). ``put`` prunes again before it
stores, so an expired upload never holds quota. On a read-only handle the read verbs only read: a file without the
attachment tables holds no attachment, a missing blob reads as on a writable handle, and a commitment its durable event
names is never read as expired (the reconciliation's rule, applied on the read). The quotas are the
``session_rules.hosted_attachments`` constants.

:func:`copy_handoff_blobs` is the hand-off's step for attachments: the blob rows and files the copied rows name.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import secrets
import sqlite3
import stat
import threading
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Optional, TypeVar

from hermes_dir_acl import make_user_dir
from persistence import JsonValue
from persistence.gateway.hosted_rooms import (
    AttachmentConflictError, AttachmentData, AttachmentError, AttachmentIntegrityError, AttachmentNotFoundError,
    AttachmentQuotaError, HostedPlacement,
)
from session_rules.hosted_attachments import (
    DISBANDED_GRACE_SECONDS, MAX_ATTACHMENT_BYTES, MAX_GATEWAY_ATTACHMENT_COUNT, MAX_GATEWAY_BLOB_BYTES,
    MAX_ROOM_ATTACHMENT_BYTES, MAX_ROOM_ATTACHMENT_COUNT, MAX_ROOM_UNCOMMITTED_BYTES, MAX_ROOM_UNCOMMITTED_COUNT,
    UNCOMMITTED_TTL_SECONDS, _BLOB_ID_RE, fold_catalog_text,
)
from session_rules.hosted_rooms import clock

from .. import sql_registry
from .._backend import SQLiteV2Store, register_repository, translated
from ._hosted_common import _ATTACHMENT, MAINTENANCE_GAP_S
from ._hosted_schema import TABLE_COLUMNS, TABLE_PRESENT
from ._hosted_store import HostedConnection, HostedFiles, HostedRow

__all__ = ["SQLiteV2HostedRoomAttachmentRepository", "copy_handoff_blobs"]

_T = TypeVar("_T")

logger = logging.getLogger(__name__)

# (database file, blob root, device, inode) of every file whose reconciliation and prune already ran in this process.
_STARTED: set[tuple[str, str, int, int]] = set()
_STARTED_LOCK = threading.Lock()

#: The orphan sweep leaves a staging file or an unreferenced blob this young alone: it may be an upload written ahead
#: of the transaction that records it.
_ORPHAN_GRACE_S = 10 * 60


def _q(name: str, cls: str, sql: str, **bound: str) -> str:
    return sql_registry.declare(f"hosted.attachments.{name}", cls, sql, **bound)


_GATEWAY_ATTACHMENTS = f"every attachment of the file: at most MAX_GATEWAY_ATTACHMENT_COUNT ({MAX_GATEWAY_ATTACHMENT_COUNT})"
_GATEWAY_BLOBS = "every blob of the file: at most one per attachment, MAX_GATEWAY_BLOB_BYTES in total"
_IDS = "SELECT value FROM json_each(?)"

_BY_UPLOAD = _q("by_upload", "hot read", "SELECT * FROM hosted_room_attachments WHERE room_id=? AND upload_id=?")
_ROOM_TOTALS = _q("room_totals", "hot read", """SELECT COALESCE(SUM(size), 0) AS bytes, COUNT(*) AS count
    FROM hosted_room_attachments WHERE room_id=? AND state!='disbanded'""")
_ROOM_UNCOMMITTED = _q("room_uncommitted", "hot read", """SELECT COALESCE(SUM(size), 0) AS bytes, COUNT(*) AS count
    FROM hosted_room_attachments WHERE room_id=? AND state='uploaded'""")
_COUNT_ALL = _q("count", "hot read", "SELECT COUNT(*) FROM hosted_room_attachments",
                reason=_GATEWAY_ATTACHMENTS, expect="SCAN hosted_room_attachments")
_BLOB_BY_SHA = _q("blob.by_sha", "hot read", "SELECT * FROM hosted_room_attachment_blobs WHERE sha256=?")
_BLOB_BYTES = _q("blob.bytes", "hot read", "SELECT COALESCE(SUM(size), 0) FROM hosted_room_attachment_blobs",
                 reason=_GATEWAY_BLOBS, expect="SCAN hosted_room_attachment_blobs")
_INSERT_BLOB = _q("blob.insert", "hot write", """INSERT INTO hosted_room_attachment_blobs
    (blob_id, sha256, size, ref_count, created_at) VALUES (?, ?, ?, ?, ?)""")
_ADD_BLOB_REFS = _q("blob.add_refs", "hot write",
                    "UPDATE hosted_room_attachment_blobs SET ref_count=ref_count+? WHERE blob_id=?")
_INSERT = _q("insert", "hot write", """INSERT INTO hosted_room_attachments
    (attachment_id, upload_id, room_id, event_id, kind, name, catalog_name, size, mime, sha256, blob_id,
     recipient_member_ids_json, state, created_at, updated_at, expires_at)
    VALUES (?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, '[]', 'uploaded', ?, ?, ?)""")
_COMMIT = _q("commit", "hot write", """UPDATE hosted_room_attachments
    SET event_id=?, recipient_member_ids_json=?, viewer_access=?, state='committed', updated_at=?, expires_at=?
    WHERE attachment_id=? AND state='uploaded'""")
_ABORT = _q("abort", "hot write", f"""UPDATE hosted_room_attachments
    SET event_id=NULL, recipient_member_ids_json='[]', viewer_access=0, state='uploaded', updated_at=?, expires_at=?
    WHERE room_id=? AND event_id=? AND state='committed' AND attachment_id IN ({_IDS})""",
                reason="the caller's attachment ids of one message, one json_each row each", expect="SCAN json_each")
_OWNER_EVENT = _q("owner_event", "hot read",
                  "SELECT payload_json FROM hosted_room_events WHERE room_id=? AND event_id=?")
_PUBLISHED_EVENT = _q("published_event", "hot read", """SELECT payload_json FROM hosted_room_events
    WHERE room_id=? AND event_id=? AND kind IN ('message.user', 'message.member')""")
_COMMITTED_ROW = _q("row", "user read", "SELECT * FROM hosted_room_attachments WHERE attachment_id=? AND room_id=?")
_VIEWER_ROOM = _q("viewer_room", "user read",
                  "SELECT authority_gateway_id, authority_epoch, disbanded_at FROM hosted_rooms WHERE room_id=?")

# Startup: the commitments a durable event names lose their expiry.
_RECONCILE_CANDIDATES = _q("reconcile.candidates", "maintenance", """SELECT attachment.attachment_id,
    event.payload_json FROM hosted_room_attachments AS attachment
    JOIN hosted_room_events AS event ON event.room_id=attachment.room_id AND event.event_id=attachment.event_id
    WHERE attachment.state='committed' AND attachment.expires_at IS NOT NULL""",
                            reason=f"{_GATEWAY_ATTACHMENTS}; read once per file per process, before its first verb",
                            expect="SCAN attachment")
_RETAIN = _q("reconcile.retain", "maintenance", """UPDATE hosted_room_attachments SET expires_at=NULL, updated_at=?
    WHERE attachment_id=? AND state='committed'""")
# The prune, one room per transaction: a disbanded room's committed rows take its grace period, then its expired rows
# go (at most _PRUNE_BATCH per transaction) with the blob references they held.
_PRUNE_BATCH = 500
_EXPIRED_ROOMS = _q("prune.expired_rooms", "maintenance", """SELECT DISTINCT room_id FROM hosted_room_attachments
    WHERE expires_at IS NOT NULL AND expires_at <= ?""",
                    reason="the expired rows only, read through the expiry index; the sort keeps their distinct rooms",
                    expect="idx_hosted_room_attachments_expiry")
_DISBANDED_ROOMS = _q("prune.disbanded_rooms", "maintenance", """SELECT room_id FROM hosted_rooms AS room
    WHERE disbanded_at IS NOT NULL AND EXISTS (SELECT 1 FROM hosted_room_attachments AS attachment
        WHERE attachment.room_id=room.room_id AND attachment.state='committed')""",
                      reason="the file's rooms: MAX_ACTIVE_ROOMS live plus the tombstones retention keeps",
                      expect="SCAN room")
_MARK_DISBANDED = _q("prune.mark_disbanded", "maintenance", """UPDATE hosted_room_attachments
    SET state='disbanded', expires_at=(SELECT disbanded_at + ? FROM hosted_rooms WHERE room_id=?), updated_at=?
    WHERE room_id=? AND state='committed'
    AND EXISTS (SELECT 1 FROM hosted_rooms WHERE room_id=? AND disbanded_at IS NOT NULL)""")
_EXPIRED = _q("prune.expired", "maintenance", """SELECT attachment_id, blob_id FROM hosted_room_attachments
    WHERE room_id=? AND expires_at IS NOT NULL AND expires_at <= ? LIMIT ? + 0""")
_DELETE = _q("prune.delete", "maintenance", "DELETE FROM hosted_room_attachments WHERE attachment_id=?")
_BLOB_REFS = _q("prune.blob_refs", "maintenance",
                f"SELECT blob_id, ref_count FROM hosted_room_attachment_blobs WHERE blob_id IN ({_IDS})",
                reason="the blob ids of this prune's expired rows, one json_each row each",
                expect="SCAN json_each")
_DROP_BLOB_REFS = _q("prune.drop_blob_refs", "maintenance",
                     "UPDATE hosted_room_attachment_blobs SET ref_count=ref_count-? WHERE blob_id=?")
_DELETE_BLOB = _q("prune.delete_blob", "maintenance", "DELETE FROM hosted_room_attachment_blobs WHERE blob_id=?")
_LIVE_BLOBS = _q("sweep.live", "maintenance", "SELECT blob_id FROM hosted_room_attachment_blobs",
                 reason=_GATEWAY_BLOBS, expect="SCAN hosted_room_attachment_blobs")

# The hand-off: blob rows of the shared file the copied rows name, and their deduplication into state.db.
_HANDOFF_BLOBS = _q("handoff.blobs", "admin", f"""SELECT blob_id, sha256, size, created_at
    FROM hosted_room_attachment_blobs WHERE blob_id IN ({_IDS})""",
                    reason="the blob ids the handed rooms' attachments name, one json_each row each",
                    expect="SCAN json_each")
_HANDOFF_EXISTING = _q("handoff.existing", "admin", f"""SELECT blob_id, sha256 FROM hosted_room_attachment_blobs
    WHERE sha256 IN ({_IDS}) OR blob_id IN ({_IDS})""",
                       reason="the handed blobs' digests and ids, one json_each row each",
                       expect="SCAN json_each")


# ------------------------------------------------------------------ blob files

def _blob_path(blob_root: Path, blob_id: str) -> Path:
    if _BLOB_ID_RE.fullmatch(blob_id) is None:
        raise AttachmentIntegrityError("stored blob id is invalid")
    return blob_root / blob_id


def _write_blob(target: Path, data: bytes) -> None:
    from utils import atomic_write_bytes
    # ``.tmp-`` staging names are what the orphan sweep reclaims after a crash.
    atomic_write_bytes(target, data, tmp_prefix=".tmp-", mode=0o600, fsync_dir=True)


def _open_blob(blob_root: Path, *, blob_id: str, size: int) -> int:
    """Open the regular blob file and fence its size against the durable row."""
    path = _blob_path(blob_root, blob_id)
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as exc:
        raise AttachmentIntegrityError("canonical attachment blob is unavailable") from exc
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_size != size:
            raise AttachmentIntegrityError("canonical attachment blob size changed")
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor


def _read_blob(blob_root: Path, *, blob_id: str, size: int, sha256: str) -> bytes:
    descriptor = _open_blob(blob_root, blob_id=blob_id, size=size)
    try:
        with os.fdopen(descriptor, "rb", closefd=False) as handle:
            data = handle.read(MAX_ATTACHMENT_BYTES + 1)
    finally:
        os.close(descriptor)
    if len(data) != size or hashlib.sha256(data).hexdigest() != sha256:
        raise AttachmentIntegrityError("canonical attachment blob failed SHA-256 validation")
    return data


def _read_blob_range(blob_root: Path, *, blob_id: str, size: int, offset: int, length: int) -> bytes:
    """One slice of the blob; the row's SHA-256 is the caller's whole-file digest and the receiver verifies the
    reassembled bytes against it, so no slice is hashed here."""
    descriptor = _open_blob(blob_root, blob_id=blob_id, size=size)
    try:
        with os.fdopen(descriptor, "rb", closefd=False) as handle:
            handle.seek(offset)
            data = handle.read(length)
    finally:
        os.close(descriptor)
    if len(data) != min(length, size - offset):
        raise AttachmentIntegrityError("canonical attachment blob size changed")
    return data


def _is_private_dir(path: Path) -> bool:
    """Whether ``path`` is a directory ``_private_dir`` already prepared: one stat."""
    try:
        info = path.stat()
    except OSError:
        return False
    return stat.S_ISDIR(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o700


def _private_dir(path: Path) -> None:
    make_user_dir(path, parents=True, exist_ok=True, mode=0o700)
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass


# ------------------------------------------------------------------ the hand-off's blobs

_ATTACHMENT_BLOB = TABLE_COLUMNS["hosted_room_attachments"].index("blob_id")


def _copy_blob(source_root: Path, source_id: str, target_root: Path, target_id: str, *, size: int,
               sha256: str) -> None:
    """Write the verified source blob as ``target_id`` under ``target_root``; a missing or damaged source is left as it
    is, so rows naming the target read as unavailable, as they did in the source."""
    try:
        data = _read_blob(source_root, blob_id=source_id, size=size, sha256=sha256)
    except AttachmentIntegrityError:
        logger.warning("hosted rooms: hand-off blob %s is unavailable in the shared file", source_id)
        return
    if not target_root.is_dir():
        _private_dir(target_root.parent)
        _private_dir(target_root)
    _write_blob(_blob_path(target_root, target_id), data)


def _blob_intact(blob_root: Path, blob_id: str, *, size: int, sha256: str) -> bool:
    try:
        _read_blob(blob_root, blob_id=blob_id, size=size, sha256=sha256)
    except AttachmentIntegrityError:
        return False
    return True


def copy_handoff_blobs(conn: HostedConnection, shared: sqlite3.Connection, rows: Sequence[tuple[Any, ...]], *,
                       source_root: Path, target_root: Path) -> list[tuple[Any, ...]]:
    """Inside the hand-off's ``state.db`` write: give the attachment ``rows`` copied from the shared file (column order
    of ``TABLE_COLUMNS``) the blobs they name, and return them naming those blobs.

    A blob whose SHA-256 ``state.db`` already holds is shared, its reference count raised by the rows naming it; when
    that blob's own file is gone or damaged, the verified source bytes are written back to it. Otherwise its row is
    inserted with one reference per row and its file copied from ``source_root`` to ``target_root`` under its id, or a
    fresh one when ``state.db`` uses that id or both files keep their blobs in one directory (each file's prune then
    unlinks only its own blobs). A missing or damaged source file is not copied (``_copy_blob``). A file written for a
    write that rolls back is an orphan the sweep reclaims."""
    if not rows:
        return []
    same_root = source_root.resolve() == target_root.resolve()
    refs = Counter(str(row[_ATTACHMENT_BLOB]) for row in rows)
    ids = json.dumps(sorted(refs))
    blobs = {str(row[0]): row for row in shared.execute(_HANDOFF_BLOBS, (ids,))}
    digests = json.dumps(sorted({str(blob[1]) for blob in blobs.values()}))
    by_sha: dict[str, str] = {}
    taken: set[str] = set()
    for blob_id, sha256 in conn.execute(_HANDOFF_EXISTING, (digests, ids)):
        by_sha[str(sha256)] = str(blob_id)
        taken.add(str(blob_id))
    renamed: dict[str, str] = {}
    added: list[tuple[int, str]] = []
    inserted: list[tuple[Any, ...]] = []
    for source_id, count in sorted(refs.items()):
        blob = blobs.get(source_id)
        if blob is None:
            continue                                # the row's own foreign key refuses it, as in the source
        _, sha256, size, created_at = blob
        facts = {"size": int(size), "sha256": str(sha256)}
        if (existing := by_sha.get(sha256)) is not None:
            renamed[source_id] = existing
            added.append((count, existing))
            if not _blob_intact(target_root, existing, **facts):
                _copy_blob(source_root, source_id, target_root, existing, **facts)
            continue
        target_id = (source_id if source_id not in taken and not same_root
                     else f"blob_{secrets.token_hex(16)}")
        renamed[source_id] = by_sha[sha256] = target_id
        taken.add(target_id)
        inserted.append((target_id, sha256, int(size), count, float(created_at)))
        _copy_blob(source_root, source_id, target_root, target_id, **facts)
    if inserted:
        conn.executemany(_INSERT_BLOB, inserted)
    if added:
        conn.executemany(_ADD_BLOB_REFS, added)
    return [(*row[:_ATTACHMENT_BLOB], renamed.get(str(row[_ATTACHMENT_BLOB]), row[_ATTACHMENT_BLOB]),
             *row[_ATTACHMENT_BLOB + 1:]) for row in rows]


# ------------------------------------------------------------------ row steps

def _metadata(row: HostedRow, *, idempotent: bool = False) -> dict[str, Any]:
    """The metadata of an attachment row: its identity, content facts and state, ``event_id`` once one is bound."""
    result: dict[str, Any] = {
        "attachment_id": str(row["attachment_id"]), "kind": str(row["kind"]), "name": str(row["name"]),
        "size": int(row["size"]), "mime": str(row["mime"]), "sha256": str(row["sha256"]), "state": str(row["state"]),
        "created_at": float(row["created_at"]), "idempotent": idempotent}
    if row["event_id"] is not None:
        result["event_id"] = str(row["event_id"])
    return result


def _event_attachment_ids(payload_json: Any) -> Optional[set[str]]:
    """The attachment ids an event payload names; None for a malformed payload (skipped by the reconciliation)."""
    try:
        payload = json.loads(str(payload_json))
        return {str(item.get("attachment_id") or "") for item in payload.get("attachments", [])
                if isinstance(item, Mapping)}
    except (ValueError, TypeError, AttributeError, RecursionError):
        return None


def _named_by_owner_event(conn: HostedConnection, row: HostedRow) -> bool:
    """The reconciliation's rule for one row: its durable event payload names it, so the commitment is retained."""
    owner = conn.execute(_OWNER_EVENT, (str(row["room_id"]), str(row["event_id"] or ""))).fetchone()
    ids = _event_attachment_ids(owner["payload_json"]) if owner is not None else None
    return ids is not None and str(row["attachment_id"]) in ids


def _require_viewer_room(conn: HostedConnection, *, room_id: str, authority_gateway_id: str,
                         authority_epoch: int) -> None:
    """Refuse a viewer read unless the room is live under the caller's authority."""
    room = conn.execute(_VIEWER_ROOM, (room_id,)).fetchone()
    if (room is None or room["disbanded_at"] is not None or room["authority_gateway_id"] != authority_gateway_id
            or room["authority_epoch"] != authority_epoch):
        raise AttachmentNotFoundError("Group Chat viewer authority changed")


def _read_committed_row(conn: HostedConnection, *, room_id: str, attachment_id: str, recipient_member_id: str,
                        normalized_event: Optional[str], viewer: bool, now: float,
                        reconciled: bool = True) -> HostedRow:
    """The committed, unexpired row this recipient or viewer may read; a room-visible file must be published in its
    event."""
    row = conn.execute(_COMMITTED_ROW, (attachment_id, room_id)).fetchone()
    if row is None or str(row["state"]) != "committed":
        raise AttachmentNotFoundError("attachment is not committed for this room")
    # A read-only handle never reconciles, so it applies the reconciliation's rule here.
    if (row["expires_at"] is not None and float(row["expires_at"]) <= now
            and (reconciled or not _named_by_owner_event(conn, row))):
        raise AttachmentNotFoundError("attachment has expired")
    if normalized_event is not None and str(row["event_id"] or "") != normalized_event:
        raise AttachmentNotFoundError("attachment is not owned by this room event")
    if int(row["viewer_access"] or 0):
        # Room-visible files need a published owner even for member reads: a pre-event commitment is staging.
        owner = conn.execute(_PUBLISHED_EVENT, (room_id, str(row["event_id"] or ""))).fetchone()
        payload = json.loads(owner["payload_json"]) if owner is not None else None
        published = payload.get("attachments") if isinstance(payload, Mapping) else None
        manifest = {key: row[key] for key in ("attachment_id", "kind", "name", "size", "mime")}
        if not isinstance(published, list) or manifest not in published:
            raise AttachmentNotFoundError("attachment is not published in this room")
    if viewer:
        if int(row["viewer_access"] or 0) != 1:
            raise AttachmentNotFoundError("attachment is unavailable to Group Chat viewers")
    elif recipient_member_id not in json.loads(str(row["recipient_member_ids_json"])):
        raise AttachmentNotFoundError("attachment is unavailable to this recipient")
    return row


# ------------------------------------------------------------------ the repository

class SQLiteV2HostedRoomAttachmentRepository:
    """Attachment rows and blob files on either hosted-room file."""

    def __init__(self, store: SQLiteV2Store) -> None:
        self._store = store
        self._files = HostedFiles(store)

    def _blob_root(self, placement: HostedPlacement) -> Path:
        return self._files.attachment_root(placement) / "blobs"

    def _read_root(self, placement: HostedPlacement, now: float) -> Path:
        """The blob directory for a read verb: a writable handle runs ``_open`` first; a read-only handle only reads,
        so it creates, chmods and prunes nothing."""
        return self._blob_root(placement) if self._store.read_only else self._open(placement, now)

    def _read_rows(self, placement: HostedPlacement, fn: Callable[[HostedConnection], _T]) -> _T:
        """``fn`` on one read snapshot of the placement's file; on a read-only handle a file without the attachment
        tables holds no attachment."""
        def read(conn: HostedConnection) -> _T:
            if self._store.read_only and conn.execute(TABLE_PRESENT, ("hosted_room_attachments",)).fetchone() is None:
                raise AttachmentNotFoundError("attachment is not committed for this room")
            return fn(conn)
        return self._files.read(placement, read)

    def _startup_key(self, placement: HostedPlacement, root: Path) -> Optional[tuple[str, str, int, int]]:
        """Identity of the database file (device and inode), so a recreated file is set up again; None while it does
        not exist. The paths are kept as spelled: another spelling of the same file only repeats the idempotent
        setup once."""
        db_path = self._files.path(placement)
        try:
            info = db_path.stat()
        except OSError:
            return None
        return str(db_path), str(root), info.st_dev, info.st_ino

    def _open(self, placement: HostedPlacement, now: float) -> Path:
        """Prepare the private root, run the reconciliation and prune of this file once per process, and return the
        blob directory. A file already set up in this process costs one stat of the file and one of each private
        directory; the directory work runs behind the ``_STARTED`` guard, and again only when a private directory
        went missing or lost its ``0700`` mode."""
        self._files.refuse_read_only()
        root = self._files.attachment_root(placement)
        blob_root = root / "blobs"
        with _STARTED_LOCK:
            key = self._startup_key(placement, root)
            if key is not None and key in _STARTED and _is_private_dir(root) and _is_private_dir(blob_root):
                return blob_root
            _private_dir(root)
            _private_dir(blob_root)
            if key is not None and key in _STARTED:
                return blob_root
            self._reconcile_room_events(placement, now)
            self._prune(placement, now)
            key = self._startup_key(placement, root)
            if key is not None:
                _STARTED.add(key)
        return blob_root

    def _reconcile_room_events(self, placement: HostedPlacement, now: float) -> int:
        """Recover only the attachment commitments their durable event payload names."""
        def txn(conn: HostedConnection) -> int:
            retained = [str(row["attachment_id"]) for row in conn.execute(_RECONCILE_CANDIDATES)
                        if str(row["attachment_id"]) in (_event_attachment_ids(row["payload_json"]) or ())]
            if not retained:
                return 0
            return int(conn.executemany(_RETAIN, ((now, attachment_id) for attachment_id in retained)).rowcount)
        return self._files.write(placement, txn)

    def _prune(self, placement: HostedPlacement, now: float) -> int:
        """Mark disbanded rooms' rows and delete expired rows with their last blob references: one room and at most
        ``_PRUNE_BATCH`` rows per transaction, with a gap between transactions; each transaction's released blobs are
        unlinked after its commit. Then sweep orphans."""
        def candidates(conn: HostedConnection) -> list[str]:
            rooms = {str(row[0]) for row in conn.execute(_EXPIRED_ROOMS, (now,))}
            return sorted(rooms | {str(row[0]) for row in conn.execute(_DISBANDED_ROOMS)})

        def txn(conn: HostedConnection, room_id: str) -> tuple[int, list[str], bool]:
            conn.execute(_MARK_DISBANDED, (DISBANDED_GRACE_SECONDS, room_id, now, room_id, room_id))
            rows = conn.execute(_EXPIRED, (room_id, now, _PRUNE_BATCH + 1)).fetchall()
            more, rows = len(rows) > _PRUNE_BATCH, rows[:_PRUNE_BATCH]
            if not rows:
                return 0, [], False
            released = Counter(str(row["blob_id"]) for row in rows)
            conn.executemany(_DELETE, ((str(row["attachment_id"]),) for row in rows))
            refs = {str(blob_id): int(ref_count) for blob_id, ref_count in conn.execute(
                _BLOB_REFS, (json.dumps(sorted(released)),))}
            removed = sorted(blob_id for blob_id, ref_count in refs.items() if ref_count <= released[blob_id])
            kept = [(released[blob_id], blob_id) for blob_id in sorted(refs) if blob_id not in removed]
            if kept:
                conn.executemany(_DROP_BLOB_REFS, kept)
            if removed:
                conn.executemany(_DELETE_BLOB, ((blob_id,) for blob_id in removed))
            return len(rows), removed, more

        blob_root = self._blob_root(placement)
        pruned, first = 0, True
        for room_id in self._files.read(placement, candidates):
            more = True
            while more:
                if not first:
                    time.sleep(MAINTENANCE_GAP_S)
                first = False
                count, removed_blob_ids, more = self._files.write(placement, lambda conn: txn(conn, room_id))
                for blob_id in removed_blob_ids:
                    _blob_path(blob_root, blob_id).unlink(missing_ok=True)
                pruned += count
        self._sweep_orphans(placement)
        return pruned

    def _shares_blob_root(self) -> bool:
        """Whether the profile and the shared file keep their blobs in one directory (the install's root profile)."""
        return self._blob_root("profile").resolve() == self._blob_root("shared").resolve()

    def _sweep_orphans(self, placement: HostedPlacement) -> None:
        """Move stray staging, quarantine and unreferenced blob files aside inside a write, then unlink them. When both
        files keep their blobs in one directory, the sweep holds both writers (``state.db`` first) and keeps every blob
        either names."""
        blob_root = self._blob_root(placement)

        def live(conn: HostedConnection) -> set[str]:
            return {str(row[0]) for row in conn.execute(_LIVE_BLOBS)}

        # The listing runs inside the write transaction, so a concurrent put's row lands wholly before or wholly after
        # it, and a put's blob written ahead of its transaction is younger than the grace; renaming there is the
        # reference fence, and the slow unlink waits for the commit.
        def sweep(referenced: set[str]) -> list[Path]:
            try:
                candidates = tuple(blob_root.iterdir())
            except OSError:
                return []
            cutoff = time.time() - _ORPHAN_GRACE_S
            quarantined: list[Path] = []
            for index, path in enumerate(candidates):
                orphan = path.name.startswith(".tmp-") or (
                    _BLOB_ID_RE.fullmatch(path.name) is not None and path.name not in referenced)
                if not (path.name.startswith(".prune-") or orphan):
                    continue
                try:
                    if orphan and path.lstat().st_mtime > cutoff:
                        continue
                    quarantine = blob_root / f".prune-{os.getpid()}-{threading.get_ident()}-{time.time_ns()}-{index}"
                    os.replace(path, quarantine)
                except OSError:
                    continue
                quarantined.append(quarantine)
            return quarantined

        # A shared file that does not exist names no blob, and opening it for a write would import this profile's rooms.
        if self._shares_blob_root() and self._files.path("shared").is_file():
            quarantined = self._files.write("profile", lambda profile: self._files.write(
                "shared", lambda shared: sweep(live(profile) | live(shared))))
        else:
            quarantined = self._files.write(placement, lambda conn: sweep(live(conn)))
        for path in quarantined:
            path.unlink(missing_ok=True)

    def prepare(self, *, placement: HostedPlacement, now: Optional[float] = None) -> None:
        """The file's first-touch setup on its own, for a caller that runs it before any other verb."""
        with translated():
            self._open(placement, clock(now))

    # ── writes ──────────────────────────────────────────────────────────────

    def put(self, *, placement: HostedPlacement, room_id: str, upload_id: str, kind: str, name: str, mime: str,
            data: bytes, now: Optional[float] = None) -> Mapping[str, JsonValue]:
        """Store an upload under the room and gateway quotas, sharing a blob with the same SHA-256; a repeated
        ``upload_id`` with the same content returns the stored row."""
        digest = hashlib.sha256(data).hexdigest()
        now = clock(now)
        with translated():
            blob_root = self._open(placement, now)
            # A long-lived gateway keeps one store handle: reclaim abandoned uploads before the quotas, so an expired
            # failed send never exhausts the room until a restart.
            self._prune(placement, now)
            # New bytes are written before the transaction (it only records them), unless the file already knows them.
            known = self._files.read(placement, lambda conn: conn.execute(_BLOB_BY_SHA, (digest,)).fetchone() is not None
                                     or conn.execute(_BY_UPLOAD, (room_id, upload_id)).fetchone() is not None)
            staged = None if known else _blob_path(blob_root, f"blob_{secrets.token_hex(16)}")
            if staged is not None:
                _write_blob(staged, data)
            recorded: list[str] = []

            def txn(conn: HostedConnection) -> dict[str, Any]:
                existing = conn.execute(_BY_UPLOAD, (room_id, upload_id)).fetchone()
                if existing is not None:
                    if (str(existing["kind"]), str(existing["name"]), str(existing["mime"]), int(existing["size"]),
                            str(existing["sha256"])) != (kind, name, mime, len(data), digest):
                        raise AttachmentConflictError("upload_id was already used for different attachment content")
                    _read_blob(blob_root, blob_id=str(existing["blob_id"]), size=int(existing["size"]),
                               sha256=str(existing["sha256"]))
                    return _metadata(existing, idempotent=True)
                room_totals = conn.execute(_ROOM_TOTALS, (room_id,)).fetchone()
                uncommitted = conn.execute(_ROOM_UNCOMMITTED, (room_id,)).fetchone()
                if int(room_totals["bytes"]) + len(data) > MAX_ROOM_ATTACHMENT_BYTES:
                    raise AttachmentQuotaError("room attachment quota exceeded")
                if int(room_totals["count"]) >= MAX_ROOM_ATTACHMENT_COUNT:
                    raise AttachmentQuotaError("room attachment count quota exceeded")
                if int(conn.execute(_COUNT_ALL).fetchone()[0]) >= MAX_GATEWAY_ATTACHMENT_COUNT:
                    raise AttachmentQuotaError("gateway attachment count quota exceeded")
                if (int(uncommitted["bytes"]) + len(data) > MAX_ROOM_UNCOMMITTED_BYTES
                        or int(uncommitted["count"]) + 1 > MAX_ROOM_UNCOMMITTED_COUNT):
                    raise AttachmentQuotaError("room uncommitted upload quota exceeded")
                blob = conn.execute(_BLOB_BY_SHA, (digest,)).fetchone()
                if blob is None:
                    if int(conn.execute(_BLOB_BYTES).fetchone()[0]) + len(data) > MAX_GATEWAY_BLOB_BYTES:
                        raise AttachmentQuotaError("gateway attachment quota exceeded")
                    target = staged or _blob_path(blob_root, f"blob_{secrets.token_hex(16)}")
                    if not target.is_file():                # known before the transaction, released since
                        _write_blob(target, data)
                    blob_id = target.name
                    conn.execute(_INSERT_BLOB, (blob_id, digest, len(data), 1, now))
                    recorded.append(blob_id)
                else:
                    blob_id = str(blob["blob_id"])
                    _read_blob(blob_root, blob_id=blob_id, size=int(blob["size"]), sha256=digest)
                    conn.execute(_ADD_BLOB_REFS, (1, blob_id))
                attachment_id = f"att_{secrets.token_hex(16)}"
                conn.execute(_INSERT, (attachment_id, upload_id, room_id, kind, name, fold_catalog_text(name),
                                       len(data), mime, digest, blob_id, now, now, now + UNCOMMITTED_TTL_SECONDS))
                row = conn.execute(_ATTACHMENT, (attachment_id,)).fetchone()
                if row is None:  # pragma: no cover - guarded by the insert
                    raise RuntimeError("stored attachment could not be reloaded")
                return _metadata(row)
            try:
                result = self._files.write(placement, txn)
            except BaseException:
                if staged is not None:
                    staged.unlink(missing_ok=True)          # its row, if any, rolled back
                raise
            if staged is not None and staged.name not in recorded:
                staged.unlink(missing_ok=True)              # the file already held these bytes
            return result

    def commit_message_with_receipt(
        self, *, placement: HostedPlacement, room_id: str, event_id: str, manifest: Sequence[Mapping[str, JsonValue]],
        recipient_member_ids: Sequence[str], viewer_access: bool = False, retention_seconds: Optional[float] = None,
        hold_until_event: bool = False, now: Optional[float] = None,
    ) -> tuple[list[Mapping[str, JsonValue]], tuple[str, ...]]:
        """Commit a manifest and report only the rows this call moved from ``uploaded``."""
        normalized: list[Mapping[str, JsonValue]] = [dict(entry) for entry in manifest]
        recipients_json = json.dumps(sorted(recipient_member_ids), separators=(",", ":"))
        now = clock(now)
        expires_at = (now + UNCOMMITTED_TTL_SECONDS if hold_until_event
                      else None if retention_seconds is None else now + float(retention_seconds))

        def txn(conn: HostedConnection) -> tuple[str, ...]:
            transitioned: list[str] = []
            for entry in normalized:
                row = conn.execute(_ATTACHMENT, (entry["attachment_id"],)).fetchone()
                if row is None or str(row["room_id"]) != room_id:
                    raise AttachmentNotFoundError("attachment is not uploaded for this room")
                durable = {"attachment_id": str(row["attachment_id"]), "kind": str(row["kind"]),
                           "name": str(row["name"]), "size": int(row["size"]), "mime": str(row["mime"])}
                if durable != entry:
                    raise AttachmentConflictError("attachment manifest metadata does not match the uploaded bytes")
                if row["expires_at"] is not None and float(row["expires_at"]) <= now:
                    raise AttachmentNotFoundError("attachment has expired")
                state = str(row["state"])
                if state == "disbanded":
                    raise AttachmentNotFoundError("attachment belongs to a disbanded room")
                if state == "committed" and (
                        str(row["event_id"] or "") != event_id
                        or str(row["recipient_member_ids_json"]) != recipients_json
                        or bool(row["viewer_access"]) != bool(viewer_access)):
                    raise AttachmentConflictError("attachment is already owned by a different room event")
                if state == "uploaded":
                    transitioned.append(str(entry["attachment_id"]))
                _read_blob(blob_root, blob_id=str(row["blob_id"]), size=int(row["size"]), sha256=str(row["sha256"]))
            for attachment_id in transitioned:
                if conn.execute(_COMMIT, (event_id, recipients_json, 1 if viewer_access else 0, now, expires_at,
                                          attachment_id)).rowcount != 1:
                    raise AttachmentConflictError("attachment changed during message commitment")
            return tuple(transitioned)
        with translated():
            blob_root = self._open(placement, now)
            return normalized, self._files.write(placement, txn)

    def abort_message_commit(self, *, placement: HostedPlacement, room_id: str, event_id: str,
                             attachment_ids: Sequence[str], now: Optional[float] = None) -> int:
        """Return a failed pre-event commitment to its bounded upload state; ids its published event names stay."""
        attachment_ids = list(attachment_ids)
        if not attachment_ids:
            return 0
        now = clock(now)

        def txn(conn: HostedConnection) -> int:
            ids = attachment_ids
            owner = conn.execute(_OWNER_EVENT, (room_id, event_id)).fetchone()
            if owner is not None:
                published = {item.get("attachment_id") for item in json.loads(owner["payload_json"]).get(
                    "attachments", []) if isinstance(item, Mapping)}
                ids = [value for value in ids if value not in published]
            if not ids:
                return 0
            return int(conn.execute(_ABORT, (now, now + UNCOMMITTED_TTL_SECONDS, room_id, event_id,
                                             json.dumps(ids))).rowcount)
        with translated():
            self._open(placement, now)
            return self._files.write(placement, txn)

    # ── reads ───────────────────────────────────────────────────────────────

    def read(self, *, placement: HostedPlacement, room_id: str, attachment_id: str,
             recipient_member_id: Optional[str], event_id: Optional[str] = None, viewer: bool = False,
             now: Optional[float] = None) -> AttachmentData:
        """A committed attachment's metadata and verified bytes, for one recipient or for a viewer."""
        now = clock(now)
        with translated():
            blob_root = self._read_root(placement, now)
            row = self._read_rows(placement, lambda conn: _read_committed_row(
                conn, room_id=room_id, attachment_id=attachment_id, recipient_member_id=recipient_member_id or "",
                normalized_event=event_id, viewer=viewer, now=now, reconciled=not self._store.read_only))
            data = _read_blob(blob_root, blob_id=str(row["blob_id"]), size=int(row["size"]),
                              sha256=str(row["sha256"]))
            return AttachmentData(_metadata(row), data)

    def describe(self, *, placement: HostedPlacement, room_id: str, attachment_id: str, recipient_member_id: str,
                 event_id: str, now: Optional[float] = None) -> Mapping[str, JsonValue]:
        """``read`` without bytes: the metadata (including the upload-verified SHA-256) of a committed attachment
        this recipient may read for this event."""
        now = clock(now)
        with translated():
            self._read_root(placement, now)
            return self._read_rows(placement, lambda conn: _metadata(_read_committed_row(
                conn, room_id=room_id, attachment_id=attachment_id, recipient_member_id=recipient_member_id,
                normalized_event=event_id, viewer=False, now=now, reconciled=not self._store.read_only)))

    def read_range(self, *, placement: HostedPlacement, room_id: str, attachment_id: str, recipient_member_id: str,
                   event_id: str, offset: int, length: int, now: Optional[float] = None) -> AttachmentData:
        """``read`` for one slice: same authorization; the metadata carries the stored whole-file SHA-256 and the
        receiver verifies the reassembled bytes against it."""
        now = clock(now)

        def read(conn: HostedConnection) -> HostedRow:
            row = _read_committed_row(
                conn, room_id=room_id, attachment_id=attachment_id, recipient_member_id=recipient_member_id,
                normalized_event=event_id, viewer=False, now=now, reconciled=not self._store.read_only)
            if offset >= int(row["size"]):
                raise AttachmentError("attachment range starts past the end")
            return row
        with translated():
            blob_root = self._read_root(placement, now)
            row = self._read_rows(placement, read)
            data = _read_blob_range(blob_root, blob_id=str(row["blob_id"]), size=int(row["size"]), offset=offset,
                                    length=length)
            return AttachmentData(_metadata(row), data)

    def read_viewer(self, *, placement: HostedPlacement, room_id: str, attachment_id: str,
                    event_id: Optional[str] = None, recipient_member_id: Optional[str] = None,
                    authority_gateway_id: str, authority_epoch: int, now: Optional[float] = None) -> AttachmentData:
        """Read for a live hosted viewer, fencing revocation across the byte I/O: the room check and the row read
        share one snapshot before the bytes are read, and again after; a row that changed in between refuses."""
        reconciled = not self._store.read_only

        def check(conn: HostedConnection) -> HostedRow:
            _require_viewer_room(conn, room_id=room_id, authority_gateway_id=authority_gateway_id,
                                 authority_epoch=authority_epoch)
            return _read_committed_row(
                conn, room_id=room_id, attachment_id=attachment_id, recipient_member_id=recipient_member_id or "",
                normalized_event=event_id, viewer=True, reconciled=reconciled, now=clock(now))
        with translated():
            blob_root = self._read_root(placement, clock(now))
            row = self._read_rows(placement, check)
            # No SQLite snapshot spans the filesystem and hash work.
            data = _read_blob(blob_root, blob_id=str(row["blob_id"]), size=int(row["size"]),
                              sha256=str(row["sha256"]))
            current = self._read_rows(placement, check)
            if current["blob_id"] != row["blob_id"] or _metadata(current) != _metadata(row):
                raise AttachmentNotFoundError("attachment changed during viewer read")
            return AttachmentData(_metadata(current), data)


register_repository("hosted_room_attachments", SQLiteV2HostedRoomAttachmentRepository)

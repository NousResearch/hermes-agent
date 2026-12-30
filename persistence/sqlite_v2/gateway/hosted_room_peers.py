"""``HostedRoomPeerRepository`` on sqlite-v2: peer room links, grant revocations, peer reservations and remote-run
receipts in the file ``placement`` names, each write one transaction and each read of two statements one read snapshot
of it; a one-statement read of ``state.db`` takes none."""

from __future__ import annotations

import contextlib
import json
import os
from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict
from typing import Any, Callable, Optional

from persistence.core.identity import JsonValue
from persistence.gateway import hosted_rooms as _bounds  # the owed-revoke bounds live on the contract module
from persistence.gateway.hosted_rooms import (
    AuthorityConflictError, HostedPlacement, HostedRoomError, OwedRevokesFullError, RemoteRunIdentity,
    RemoteRunReceipt, RoomGrantClaims, RoomLinkRecord, RoomNotFoundError, grant_digest, room_grant_hard_expiry,
)
from session_rules.hosted_rooms import (
    _claim_values, _validate_members, clock as _now, repin_peer_member, room_grant_scope_key,
)

from .. import sql_registry
from .._backend import SQLiteV2Store, register_repository, translated
from ._hosted_common import ROOM_DELETE
from ._hosted_store import HostedConnection, HostedFiles, HostedRow, probe
from ._hosted_work import capture_transition_locked
from .hosted_rooms import _DROP_EXPIRED_HELD, _SET_MEMBERS, _room_row

__all__ = ["SQLiteV2HostedRoomPeerRepository"]


def _q(name: str, cls: str, sql: str, **bound: str) -> str:
    return sql_registry.declare(f"hosted.peers.{name}", cls, sql, **bound)


_OWED_BOUND = "the owed-revoke rows of the file: at most MAX_OWED_REVOKES, which every insert enforces"

# The remote-run receipt key and the room-link columns in table order.
_REMOTE_RUN_IDENTITY_COLUMNS = (
    "room_id", "home_install_id", "authority_gateway_id", "authority_epoch", "member_id", "target_install_id",
    "target_profile", "task_id", "execution_generation")
_LINK_COLUMNS = (
    "room_id", "member_id", "target_url", "target_profile", "grant", "catalog_json", "cancellation_scope_id",
    "trace_id", "transport_security", "status", "updated_at", "connection_id")
_REMOTE_RUN_WHERE = " AND ".join(f"{column}=?" for column in _REMOTE_RUN_IDENTITY_COLUMNS)
_LIVE_RESERVATION_WHERE = "WHERE room_id=? AND target_profile=? AND expires_at>? AND revoked_at IS NULL"

_SELECT_REMOTE_RUN = _q("remote_run", "hot read", f"SELECT * FROM hosted_room_remote_runs WHERE {_REMOTE_RUN_WHERE}")
_TOUCH_REMOTE_RUN = _q("remote_run.touch", "hot write",
                       f"UPDATE hosted_room_remote_runs SET updated_at=? WHERE {_REMOTE_RUN_WHERE}")
_INSERT_REMOTE_RUN = _q("remote_run.insert", "hot write", f"""INSERT INTO hosted_room_remote_runs(
    {', '.join(_REMOTE_RUN_IDENTITY_COLUMNS)}, run_id, session_id, created_at, updated_at)
    VALUES ({', '.join('?' * (len(_REMOTE_RUN_IDENTITY_COLUMNS) + 4))})""")
_DROP_REMOTE_RUN = _q("remote_run.drop", "hot write",
                      f"DELETE FROM hosted_room_remote_runs WHERE {_REMOTE_RUN_WHERE} AND run_id=?")
_SELECT_LIVE_RESERVATION = _q("reservation.live", "hot read",
                              f"SELECT 1 FROM hosted_room_peer_reservations {_LIVE_RESERVATION_WHERE} LIMIT 1")
_LIVE_RESERVATION_AUTHORITIES = _q("reservation.live_authorities", "hot read", f"""SELECT authority_gateway_id,
    authority_epoch FROM hosted_room_peer_reservations {_LIVE_RESERVATION_WHERE}""")
_DROP_EXPIRED_RESERVATIONS = _q("reservation.drop_expired", "hot write",
                                "DELETE FROM hosted_room_peer_reservations WHERE expires_at<=?",
                                reason="every reservation of the file: one per room member peer, expired ones dropped "
                                       "by each reservation", expect="SCAN hosted_room_peer_reservations")
_REVOKE_OLDER_RESERVATIONS = _q("reservation.revoke_older", "hot write", """UPDATE hosted_room_peer_reservations
    SET revoked_at=?, updated_at=? WHERE room_id=? AND target_profile=? AND authority_epoch<? AND revoked_at IS NULL""")
_RESERVATION = _q("reservation", "hot read", """SELECT authority_gateway_id, authority_epoch
    FROM hosted_room_peer_reservations WHERE room_id=? AND member_id=? AND target_profile=?""")
_UPSERT_RESERVATION = _q("reservation.upsert", "hot write", """INSERT INTO hosted_room_peer_reservations(
    room_id, member_id, target_profile, authority_gateway_id, authority_epoch, expires_at, revoked_at, created_at,
    updated_at) VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?)
    ON CONFLICT(room_id, member_id, target_profile) DO UPDATE SET
        authority_gateway_id=excluded.authority_gateway_id, authority_epoch=excluded.authority_epoch,
        expires_at=MAX(hosted_room_peer_reservations.expires_at, excluded.expires_at), revoked_at=NULL,
        updated_at=excluded.updated_at""")
_REVOKE_RESERVATION = _q("reservation.revoke", "hot write", """UPDATE hosted_room_peer_reservations
    SET revoked_at=?, updated_at=? WHERE room_id=? AND member_id=? AND target_profile=? AND authority_gateway_id=?
    AND authority_epoch=?""")
_RESERVATION_CURRENT = _q("reservation.current", "hot read", """SELECT 1 FROM hosted_room_peer_reservations
    WHERE room_id=? AND member_id=? AND target_profile=? AND authority_gateway_id=? AND authority_epoch=?
    AND expires_at>? AND revoked_at IS NULL LIMIT 1""")
_DROP_EXPIRED_REVOCATIONS = _q("revocation.drop_expired", "hot write",
                               "DELETE FROM hosted_room_revoked_grants WHERE expires_at<=?",
                               reason="every revoked grant scope of the file, expired ones dropped by each revocation",
                               expect="SCAN hosted_room_revoked_grants")
_REVOKE_SCOPE = _q("revocation.upsert", "hot write", """INSERT INTO hosted_room_revoked_grants(
    scope_key, expires_at, revoked_before) VALUES (?, ?, ?)
    ON CONFLICT(scope_key) DO UPDATE SET
        expires_at=MAX(hosted_room_revoked_grants.expires_at, excluded.expires_at),
        revoked_before=MAX(hosted_room_revoked_grants.revoked_before, excluded.revoked_before)""")
_REVOKED_BEFORE = _q("revocation.get", "hot read",
                     "SELECT revoked_before FROM hosted_room_revoked_grants WHERE scope_key=? AND expires_at>?")

_LINK = _q("link", "hot read", "SELECT target_url, grant FROM hosted_room_links WHERE room_id=? AND member_id=?")
_COUNT_LINKS = _q("link.count", "hot read", "SELECT COUNT(*) FROM hosted_room_links",
                  reason="every stored link of the file: at most the caller's max_links", expect="SCAN hosted_room_links")
_UPSERT_LINK = _q("link.upsert", "hot write", f"""INSERT INTO hosted_room_links({', '.join(_LINK_COLUMNS)})
    VALUES ({', '.join('?' * len(_LINK_COLUMNS))})
    ON CONFLICT(room_id, member_id) DO UPDATE SET
    {', '.join(f'{column}=excluded.{column}' for column in _LINK_COLUMNS[2:])}""")
_LINK_STATUS = _q("link.status", "hot write",
                  "UPDATE hosted_room_links SET status=?, updated_at=? WHERE room_id=? AND member_id=?")
_ROOM_MEMBERS = _q("room.members", "hot read",
                   "SELECT members_json, disbanded_at FROM hosted_rooms WHERE room_id=?")
_DELETE_LINKS = ROOM_DELETE["hosted_room_links"]
_ROOM_LINKS = _q("link.room", "hot read",
                 "SELECT member_id, target_url, grant FROM hosted_room_links WHERE room_id=?")
_ALL_LINKS = _q("link.all", "user read", f"SELECT {', '.join(_LINK_COLUMNS)} FROM hosted_room_links "
                "ORDER BY room_id, member_id",
                reason="every stored link of the file, bounded by max_links, in key order",
                expect="SCAN hosted_room_links")
_HAS_OBLIGATIONS = _q("obligations", "hot read", """SELECT 1 FROM hosted_room_links WHERE room_id=?
    UNION ALL SELECT 1 FROM hosted_room_owed_revokes WHERE room_id=? AND expires_at>? LIMIT 1""")

_OWED = _q("owed", "hot read",
           "SELECT 1 FROM hosted_room_owed_revokes WHERE room_id=? AND member_id=? AND grant_digest=?")
_OWED_FOR_MEMBER = _q("owed.member_count", "hot read",
                      "SELECT COUNT(*) FROM hosted_room_owed_revokes WHERE room_id=? AND member_id=?")
_OWED_TOTAL = _q("owed.count", "hot read", "SELECT COUNT(*) FROM hosted_room_owed_revokes",
                 reason=_OWED_BOUND, expect="SCAN hosted_room_owed_revokes")
_DROP_EXPIRED_OWED = _q("owed.drop_expired", "hot write", "DELETE FROM hosted_room_owed_revokes WHERE expires_at<=?",
                        reason=_OWED_BOUND, expect="SCAN hosted_room_owed_revokes")
_OWE_REVOKE = _q("owed.insert", "hot write", """INSERT INTO hosted_room_owed_revokes(
    room_id, member_id, grant_digest, target_url, grant, expires_at, next_attempt_at, created_at, held)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(room_id, member_id, grant_digest) DO NOTHING""")
_FORGET_HELD_GRANT = _q("owed.forget_held_grant", "hot write", """DELETE FROM hosted_room_owed_revokes
    WHERE room_id=? AND member_id=? AND grant_digest=? AND held=1""")
_FORGET_HELD_DIGEST = _q("owed.forget_held_digest", "hot write",
                         "DELETE FROM hosted_room_owed_revokes WHERE room_id=? AND held=1 AND grant_digest=?")
_FORGET_HELD = _q("owed.forget_held", "hot write", "DELETE FROM hosted_room_owed_revokes WHERE room_id=? AND held=1")
_RELEASE_HELD = _q("owed.release_held", "hot write",
                   "UPDATE hosted_room_owed_revokes SET held=0, next_attempt_at=? WHERE room_id=? AND held=1")
_SETTLE_OWED = _q("owed.settle", "hot write",
                  "DELETE FROM hosted_room_owed_revokes WHERE room_id=? AND member_id=? AND grant_digest=?")
_RETRY_OWED = _q("owed.retry", "hot write", """UPDATE hosted_room_owed_revokes SET attempts=attempts+1,
    next_attempt_at=? WHERE room_id=? AND member_id=? AND grant_digest=?""")
_ANY_OWED = _q("owed.any", "hot read", "SELECT 1 FROM hosted_room_owed_revokes LIMIT 1",
               reason="the first row of the table, whichever", expect="SCAN hosted_room_owed_revokes")
_DUE_OWED = _q("owed.due", "maintenance", """SELECT room_id, member_id, grant_digest, target_url, grant, attempts
    FROM hosted_room_owed_revokes WHERE held=0 AND next_attempt_at<=? AND expires_at>?
    ORDER BY next_attempt_at, created_at LIMIT ? + 0""", reason=_OWED_BOUND, expect="SCAN hosted_room_owed_revokes")
_ANY_EXPIRED_OWED = _q("owed.any_expired", "maintenance",
                       "SELECT 1 FROM hosted_room_owed_revokes WHERE expires_at<=? LIMIT 1",
                       reason=_OWED_BOUND, expect="SCAN hosted_room_owed_revokes")
_HELD = _q("owed.held", "hot read", """SELECT target_url, grant FROM hosted_room_owed_revokes
    WHERE room_id=? AND held=1 AND expires_at>?""")
_ROOM_DISBANDED_AT = _q("room.disbanded_at", "hot read", "SELECT disbanded_at FROM hosted_rooms WHERE room_id=?")


def _owe_revoke_locked(conn: HostedConnection, *, room_id: str, member_id: str, target_url: str, grant: str,
                       expires_at: float, now: float, held: bool = False) -> None:
    """Record one owed revoke inside the caller's write: an existing key stays, then the member bound, then the table
    ceiling, where expired rows make room first. A held row past the member bound refuses as a held-grant refusal."""
    expires_at = min(float(expires_at), now + _bounds.MAX_OWED_REVOKE_SECONDS)
    digest = grant_digest(grant)
    member = (room_id, member_id)
    if conn.execute(_OWED, (*member, digest)).fetchone() is not None:
        return
    if int(conn.execute(_OWED_FOR_MEMBER, member).fetchone()[0]) >= _bounds.MAX_OWED_REVOKES_PER_MEMBER:
        if held:
            raise HostedRoomError("too many held group chat grant revokes")
        raise OwedRevokesFullError("too many owed revokes for this group chat member")
    if int(conn.execute(_OWED_TOTAL).fetchone()[0]) >= _bounds.MAX_OWED_REVOKES:
        # A grant past its expiry passes nowhere: its row is the one to give up.
        conn.execute(_DROP_EXPIRED_OWED, (now,))
        if int(conn.execute(_OWED_TOTAL).fetchone()[0]) >= _bounds.MAX_OWED_REVOKES:
            raise OwedRevokesFullError("too many owed room grant revokes")
    conn.execute(_OWE_REVOKE, (room_id, member_id, digest, target_url, grant, expires_at, now, now, int(held)))


def _reservation_superseded(row: HostedRow, gateway_id: str, epoch: int) -> bool:
    """A newer epoch, or the same epoch under another gateway, outranks this claim."""
    row_epoch = int(row["authority_epoch"])
    return row_epoch > epoch or (row_epoch == epoch and str(row["authority_gateway_id"]) != gateway_id)


def _reservation_values(claims: RoomGrantClaims) -> tuple[str, str, str, str, int]:
    """(room_id, member_id, target_profile, authority_gateway_id, authority_epoch) of claims the caller validated."""
    return (claims.room_id, claims.member_id, claims.target_profile, claims.authority_gateway_id,
            int(claims.authority_epoch or 0))


def _remote_run_identity(record: RemoteRunIdentity | RemoteRunReceipt | HostedRow) -> tuple[Any, ...]:
    """The receipt key of a typed record or a stored row."""
    if isinstance(record, HostedRow):
        return tuple(record[column] for column in _REMOTE_RUN_IDENTITY_COLUMNS)
    return tuple(getattr(record, column) for column in _REMOTE_RUN_IDENTITY_COLUMNS)


class SQLiteV2HostedRoomPeerRepository:
    """Peer room links, grant revocations, peer reservations and remote-run receipts."""

    def __init__(self, store: SQLiteV2Store) -> None:
        self._store = store
        self._files = HostedFiles(store)

    def _write(self, placement: HostedPlacement, fn: Callable[[HostedConnection], Any]) -> Any:
        with translated():
            return self._files.write(placement, fn)

    def _read(self, placement: HostedPlacement, fn: Callable[[HostedConnection], Any], *, snapshot: bool = True) -> Any:
        with translated():
            return self._files.read(placement, fn, snapshot=snapshot)

    # ── writes ──────────────────────────────────────────────────────────────

    def upsert_room_link_record(self, *, placement: HostedPlacement, record: RoomLinkRecord, max_links: int,
                                hold_replaced: bool = False, repin_member: bool = False) -> None:
        """Insert or replace the member's link, refusing a new link once ``max_links`` are stored; with
        ``hold_replaced`` a replaced grant that outlives the new one is held as an owed revoke. The new grant's held
        row goes, and the file holding the grant is then owner-only."""
        def write(conn: HostedConnection) -> None:
            existing = conn.execute(_LINK, (record.room_id, record.member_id)).fetchone()
            if existing is None and int(conn.execute(_COUNT_LINKS).fetchone()[0]) >= max_links:
                raise HostedRoomError("too many stored room links")
            if (existing is not None and hold_replaced and existing["grant"] != record.grant
                    and room_grant_hard_expiry(str(existing["grant"])) > room_grant_hard_expiry(record.grant)):
                _owe_revoke_locked(
                    conn, room_id=record.room_id, member_id=record.member_id, target_url=str(existing["target_url"]),
                    grant=str(existing["grant"]), expires_at=room_grant_hard_expiry(str(existing["grant"])),
                    now=_now(None), held=True)
            conn.execute(_UPSERT_LINK, tuple(getattr(record, column) for column in _LINK_COLUMNS))
            conn.execute(_FORGET_HELD_GRANT, (record.room_id, record.member_id, grant_digest(record.grant)))
            if repin_member:
                room = conn.execute(_ROOM_MEMBERS, (record.room_id,)).fetchone()
                if room is None or room["disbanded_at"] is not None:
                    raise RoomNotFoundError("hosted room not found")
                members = repin_peer_member(json.loads(room["members_json"]), record)
                if members is not None:
                    conn.execute(_SET_MEMBERS, (_validate_members(members)[1], record.room_id))
        self._write(placement, write)
        if os.name == "posix":
            with contextlib.suppress(OSError):
                self._files.path(placement).chmod(0o600)

    def update_room_link_status(self, *, placement: HostedPlacement, room_id: str, member_id: str, status: str,
                                now: Optional[float] = None) -> bool:
        """True when the link existed and took the new status."""
        return self._write(placement, lambda conn: conn.execute(
            _LINK_STATUS, (status, _now(now), room_id, member_id)).rowcount == 1)

    def delete_room_link_records(self, *, placement: HostedPlacement, room_id: str) -> int:
        """Delete the room's links; returns how many."""
        return self._write(placement, lambda conn: conn.execute(_DELETE_LINKS, (room_id,)).rowcount)

    def revoke_room_grant_scope(self, *, placement: HostedPlacement, claims: RoomGrantClaims, expires_at: float,
                                now: Optional[float] = None) -> None:
        """Revoke the scope's grants issued until now and the matching reservation; expired revocations go first."""
        fields = asdict(claims)
        scope_key = room_grant_scope_key(fields)
        timestamp = _now(now)
        expiry = float(expires_at)
        if expiry <= timestamp:
            return
        reservation = (*_claim_values(fields, ("room_id", "member_id", "target_profile", "authority_gateway_id"))
                       .values(), int(fields.get("authority_epoch") or 0))

        def write(conn: HostedConnection) -> None:
            conn.execute(_DROP_EXPIRED_REVOCATIONS, (timestamp,))
            conn.execute(_REVOKE_SCOPE, (scope_key, expiry, timestamp))
            conn.execute(_REVOKE_RESERVATION, (timestamp, timestamp, *reservation))
        self._write(placement, write)

    def reserve_peer_room(self, *, placement: HostedPlacement, claims: RoomGrantClaims, expires_at: float,
                          now: Optional[float] = None) -> None:
        """The caller validates the claims first. Refuse a reservation a live one outranks, revoke older epochs,
        upsert."""
        timestamp = _now(now)
        expiry = float(expires_at)
        if expiry <= timestamp:
            raise HostedRoomError("peer room reservation must expire in the future")
        values = _reservation_values(claims)
        room_id, _, target_profile, gateway_id, epoch = values

        def write(conn: HostedConnection) -> None:
            conn.execute(_DROP_EXPIRED_RESERVATIONS, (timestamp,))
            live = conn.execute(_LIVE_RESERVATION_AUTHORITIES, (room_id, target_profile, timestamp)).fetchall()
            if any(_reservation_superseded(row, gateway_id, epoch) for row in live):
                raise AuthorityConflictError("peer room reservation authority changed")
            conn.execute(_REVOKE_OLDER_RESERVATIONS, (timestamp, timestamp, room_id, target_profile, epoch))
            existing = conn.execute(_RESERVATION, values[:3]).fetchone()
            if existing is not None and _reservation_superseded(existing, gateway_id, epoch):
                raise AuthorityConflictError("peer room reservation authority changed")
            conn.execute(_UPSERT_RESERVATION, (*values, expiry, timestamp, timestamp))
        self._write(placement, write)

    def upsert_remote_run_receipt(self, *, placement: HostedPlacement, receipt: RemoteRunReceipt,
                                  now: Optional[float] = None) -> None:
        """Record a remote run once per receipt key; a repeat with the same run and session only moves
        ``updated_at``. A new receipt runs the work-record capture."""
        timestamp = _now(now)
        identity = _remote_run_identity(receipt)
        immutable = (*identity, receipt.run_id, receipt.session_id)

        def write(conn: HostedConnection) -> None:
            existing = conn.execute(_SELECT_REMOTE_RUN, identity).fetchone()
            if existing is not None:
                if (*_remote_run_identity(existing), existing["run_id"], existing["session_id"]) != immutable:
                    raise HostedRoomError("remote run receipt conflicts with its logical task")
                conn.execute(_TOUCH_REMOTE_RUN, (timestamp, *identity))
                return
            conn.execute(_INSERT_REMOTE_RUN, (*immutable, timestamp, timestamp))
            capture_transition_locked(conn, receipt.room_id)
        self._write(placement, write)

    def retire_room_link_records(self, *, placement: HostedPlacement, room_id: str, owe_routes: bool = False,
                                 revoked_digests: Optional[Collection[str]] = None, now: Optional[float] = None) -> int:
        """Drop the room's links; with ``owe_routes`` each link's grant is owed and the held rows become due, else
        the held rows (those named in ``revoked_digests`` when given) are forgotten."""
        timestamp = _now(now)

        def write(conn: HostedConnection) -> int:
            rows = conn.execute(_ROOM_LINKS, (room_id,)).fetchall()
            for row in rows if owe_routes else ():
                grant = str(row["grant"])
                _owe_revoke_locked(conn, room_id=room_id, member_id=str(row["member_id"]),
                                   target_url=str(row["target_url"]), grant=grant,
                                   expires_at=room_grant_hard_expiry(grant), now=timestamp)
            conn.execute(_DELETE_LINKS, (room_id,))
            if owe_routes:
                conn.execute(_RELEASE_HELD, (timestamp, room_id))
            elif revoked_digests is not None:
                conn.executemany(_FORGET_HELD_DIGEST, ((room_id, digest) for digest in revoked_digests))
            else:
                conn.execute(_FORGET_HELD, (room_id,))
            return len(rows)
        return self._write(placement, write)

    def owe_room_grant_revoke(self, *, placement: HostedPlacement, room_id: str, member_id: str, target_url: str,
                              grant: str, expires_at: float, now: Optional[float] = None) -> None:
        """Owe one revoke, within the member and table bounds."""
        timestamp = _now(now)
        self._write(placement, lambda conn: _owe_revoke_locked(
            conn, room_id=room_id, member_id=member_id, target_url=target_url, grant=grant, expires_at=expires_at,
            now=timestamp))

    def hold_room_grant_revoke(self, *, placement: HostedPlacement, room_id: str, member_id: str, target_url: str,
                               grant: str, expires_at: float, now: Optional[float] = None) -> None:
        """Hold a grant while the room is live; on a tombstoned room it is owed at once."""
        timestamp = _now(now)

        def write(conn: HostedConnection) -> None:
            room = _room_row(conn, _ROOM_DISBANDED_AT, (room_id,), room_id)
            live = room["disbanded_at"] is None
            try:
                _owe_revoke_locked(conn, room_id=room_id, member_id=member_id, target_url=target_url, grant=grant,
                                   expires_at=expires_at, now=timestamp, held=live)
            except OwedRevokesFullError as exc:
                if live:
                    raise HostedRoomError("too many held group chat grant revokes") from exc
                raise
        self._write(placement, write)

    def settle_room_grant_revoke(self, *, placement: HostedPlacement, room_id: str, member_id: str, grant_digest: str,
                                 retry_at: Optional[float] = None) -> None:
        """Forget a settled revoke, or count the attempt and schedule the next."""
        key = (room_id, member_id, grant_digest)
        if retry_at is None:
            self._write(placement, lambda conn: conn.execute(_SETTLE_OWED, key))
        else:
            self._write(placement, lambda conn: conn.execute(_RETRY_OWED, (float(retry_at), *key)))

    def drop_remote_run_receipt(self, *, placement: HostedPlacement, identity: RemoteRunIdentity, run_id: str) -> bool:
        """Delete the attempt's receipt only while it names ``run_id``; a dropped row runs the work-record capture."""
        def write(conn: HostedConnection) -> bool:
            dropped = conn.execute(_DROP_REMOTE_RUN, (*_remote_run_identity(identity), run_id)).rowcount
            if dropped:
                capture_transition_locked(conn, identity.room_id)
            return bool(dropped)
        return self._write(placement, write)

    # ── reads ───────────────────────────────────────────────────────────────

    def room_has_peer_obligations(self, *, placement: HostedPlacement, room_id: str,
                                  now: Optional[float] = None) -> bool:
        """True while the room has a link or an unexpired owed revoke."""
        timestamp = _now(now)
        return self._read(placement, lambda conn: conn.execute(
            _HAS_OBLIGATIONS, (room_id, room_id, timestamp)).fetchone(), snapshot=False) is not None

    def owes_room_grant_revokes(self, *, placement: HostedPlacement) -> bool:
        """True while any owed revoke is recorded."""
        return self._read(placement, lambda conn: conn.execute(_ANY_OWED).fetchone(), snapshot=False) is not None

    def due_room_grant_revokes(self, *, placement: HostedPlacement, limit: int,
                               now: Optional[float] = None) -> Sequence[Mapping[str, JsonValue]]:
        """The due unheld revokes, oldest first; expired rows are deleted in a write only when one exists."""
        timestamp = _now(now)

        def read(conn: HostedConnection) -> tuple[list[dict[str, Any]], bool]:
            rows = conn.execute(_DUE_OWED, (timestamp, timestamp, int(limit))).mappings()
            return rows, conn.execute(_ANY_EXPIRED_OWED, (timestamp,)).fetchone() is not None
        rows, expired = self._read(placement, read)
        if expired:
            self._write(placement, lambda conn: conn.execute(_DROP_EXPIRED_OWED, (timestamp,)))
        return rows

    def held_room_grant_revokes(self, *, placement: HostedPlacement, room_id: str,
                                now: Optional[float] = None) -> Sequence[Mapping[str, JsonValue]]:
        """Delete the room's expired held rows, then return the unexpired ones."""
        timestamp = _now(now)

        def write(conn: HostedConnection) -> list[HostedRow]:
            conn.execute(_DROP_EXPIRED_HELD, (room_id, timestamp))
            return conn.execute(_HELD, (room_id, timestamp)).fetchall()
        return [dict(row) for row in self._write(placement, write)]

    def list_room_link_records(self, *, placement: HostedPlacement) -> Sequence[Mapping[str, JsonValue]]:
        """Every stored link, by room and member."""
        return self._read(placement, lambda conn: conn.execute(_ALL_LINKS).mappings(), snapshot=False)

    def room_grant_is_revoked(self, *, placement: HostedPlacement, claims: RoomGrantClaims,
                              now: Optional[float] = None) -> bool:
        """True when an unexpired revocation of the claims' scope covers their issue time."""
        timestamp = _now(now)
        scope_key = room_grant_scope_key(asdict(claims))
        issued_at = float(claims.issued_at or 0)
        row = self._read(placement, lambda conn: conn.execute(_REVOKED_BEFORE, (scope_key, timestamp)).fetchone(),
                         snapshot=False)
        return row is not None and issued_at <= float(row["revoked_before"])

    def peer_room_grant_is_current(self, *, placement: HostedPlacement, claims: RoomGrantClaims,
                                   now: Optional[float] = None) -> bool:
        """The caller validates the claims first; true when their reservation is live and unrevoked."""
        timestamp = _now(now)
        values = _reservation_values(claims)
        return self._read(placement, lambda conn: conn.execute(
            _RESERVATION_CURRENT, (*values, timestamp)).fetchone(), snapshot=False) is not None

    def probe_peer_room_reservation(self, *, placement: HostedPlacement, room_id: str, target_profile: str,
                                    now: Optional[float] = None) -> bool:
        """The caller validates the arguments first; probe for a live reservation with a short lock wait and no
        schema step."""
        return probe(self._files.path(placement), "hosted_room_peer_reservations", _SELECT_LIVE_RESERVATION,
                     (room_id, target_profile, _now(now)), "peer room ownership is temporarily unavailable")

    def remote_run_receipt(self, *, placement: HostedPlacement,
                           identity: RemoteRunIdentity) -> Optional[Mapping[str, JsonValue]]:
        """The stored receipt for this key, or None."""
        row = self._read(placement, lambda conn: conn.execute(
            _SELECT_REMOTE_RUN, _remote_run_identity(identity)).fetchone(), snapshot=False)
        return dict(row) if row is not None else None


register_repository("hosted_room_peers", SQLiteV2HostedRoomPeerRepository)

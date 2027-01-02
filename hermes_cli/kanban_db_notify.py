"""Notification subscriptions consumed by the gateway kanban-notifier: per-(task, platform, chat, thread) rows with delivery metadata, unseen-event cursors and purge of stale done-task subs.

Split out of ``hermes_cli.kanban_db``; origin-resident helpers are reached
late-bound via ``_kb`` (import-cycle breaking) so monkeypatching
``kanban_db.<name>`` keeps working.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any
from typing import Iterable
from typing import Mapping
from typing import Optional
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from hermes_cli.kanban_db import Event


from hermes_cli.config_backend import ConfigBackendUnavailable
from hermes_cli.kanban_constants import NOTIFY_DELIVERY_MODES as _NOTIFY_DELIVERY_MODES

_SCALAR_TYPES = (str, int, float, bool)

# Subscription primary key predicate; every per-row statement below binds
# ``(task_id, platform, chat_id, thread_id or "")`` against it.
_SUB_KEY_WHERE = "WHERE task_id = ? AND platform = ? AND chat_id = ? AND thread_id = ?"


def _sub_key(task_id: str, platform: str, chat_id: str, thread_id: Optional[str]) -> tuple:
    return (task_id, platform, chat_id, thread_id or "")


def _encode_notify_delivery_metadata(metadata: Optional[Mapping[str, Any]]) -> Optional[str]:
    """Serialize platform send metadata stored on notification subscriptions."""
    if not isinstance(metadata, Mapping):
        return None
    clean = {
        str(key): value
        for key, value in metadata.items()
        if value is not None and isinstance(value, _SCALAR_TYPES)
    }
    if not clean:
        return None
    return json.dumps(clean, sort_keys=True, separators=(",", ":"))


def _decode_notify_delivery_metadata(raw: Any) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        return dict(raw)
    if not raw:
        return {}
    try:
        data = json.loads(str(raw))
    except Exception:
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(key): value for key, value in data.items() if isinstance(value, _SCALAR_TYPES)}


def add_notify_sub(
    conn: sqlite3.Connection,
    *,
    task_id: str,
    platform: str,
    chat_id: str,
    thread_id: Optional[str] = None,
    user_id: Optional[str] = None,
    user_id_alt: Optional[str] = None,
    chat_type: Optional[str] = None,
    notifier_profile: Optional[str] = None,
    delivery_mode: Optional[str] = None,
    delivery_metadata: Optional[Mapping[str, Any]] = None,
) -> None:
    """Register a gateway source wanting terminal-state notifications for
    ``task_id``; idempotent on (task, platform, chat, thread).

    ``user_id_alt`` (Signal UUID, Feishu union_id, ...) and ``chat_type`` are
    replayed on active wake: ``build_session_key`` prefers the alt id, so
    omitting it would key the wake into a different session. ``None`` keeps an
    existing row's value. ``delivery_mode``: ``None`` leaves an existing row
    untouched, an explicit valid value is last-write-wins, unknown falls back
    to ``"notify"``. ``delivery_metadata`` merges supplied routing anchors
    into an existing row so re-subscribing never discards them. New subs start
    caught up (``last_event_id`` =
    ``MAX(task_events.id)``) so the notifier never replays history at boot.
    """
    valid_mode = delivery_mode if delivery_mode in _NOTIFY_DELIVERY_MODES else None
    # api_server is stateless: the adapter has no send(), the wake self-post IS
    # the delivery. A plain 'notify' default would leave those subs with no
    # delivery mechanism at all. Explicit modes still win.
    insert_mode = valid_mode or ("notify+wake" if platform == "api_server" else "notify")
    key = _sub_key(task_id, platform, chat_id, thread_id)
    with _kb.write_txn(conn):
        existing = conn.execute(
            "SELECT delivery_metadata FROM kanban_notify_subs " + _SUB_KEY_WHERE,
            key,
        ).fetchone()
        existing_metadata = _decode_notify_delivery_metadata(existing["delivery_metadata"]) if existing else {}
        merged_metadata = dict(existing_metadata)
        if delivery_metadata:
            merged_metadata.update(delivery_metadata)
        if chat_type:
            # The column defaults to 'dm' when no type is given; the metadata copy records that a
            # caller really supplied one, which the notifier's route gate takes as evidence.
            merged_metadata["chat_type"] = chat_type
        metadata_json = _encode_notify_delivery_metadata(merged_metadata) if merged_metadata else None
        conn.execute(
            """
            INSERT OR IGNORE INTO kanban_notify_subs
                (task_id, platform, chat_id, thread_id, user_id, user_id_alt,
                 chat_type, notifier_profile, delivery_mode, delivery_metadata,
                 created_at, last_event_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    COALESCE((SELECT MAX(id) FROM task_events WHERE task_id = ?), 0))
            """,
            (
                *key, user_id, user_id_alt, chat_type or "dm", notifier_profile,
                insert_mode, metadata_json, int(time.time()), task_id,
            ),
        )
        # chat_type / delivery_mode are last-write-wins; delivery metadata
        # preserves existing routing fields while supplied fields overwrite them.
        # user_id, user_id_alt and notifier_profile only self-heal legacy rows lacking one.
        for column, value, fill_only in (
            ("chat_type", chat_type, False),
            ("user_id", user_id, True),
            ("user_id_alt", user_id_alt, True),
            ("notifier_profile", notifier_profile, True),
            ("delivery_mode", valid_mode, False),
            ("delivery_metadata", metadata_json, False),
        ):
            if not value:
                continue
            guard = f" AND ({column} IS NULL OR {column} = '')" if fill_only else ""
            conn.execute(
                f"UPDATE kanban_notify_subs SET {column} = ? " + _SUB_KEY_WHERE + guard,
                (value, *key),
            )


def _notify_profile_filter(
    notifier_profiles: Optional[Iterable[str]],
    *,
    include_unowned: bool,
) -> tuple[str, list[str]]:
    """Build an optional SQL predicate for notification profile ownership."""
    if notifier_profiles is None:
        return "", []

    profiles = sorted({str(p).strip() for p in notifier_profiles if str(p).strip()})
    clauses: list[str] = []
    params: list[str] = []
    if profiles:
        clauses.append("notifier_profile IN (" + ",".join("?" for _ in profiles) + ")")
        params.extend(profiles)
    if include_unowned:
        clauses.append("notifier_profile IS NULL OR notifier_profile = ''")
    if not clauses:
        return "0", []
    return "(" + ") OR (".join(clauses) + ")", params


def list_notify_subs(
    conn: sqlite3.Connection,
    task_id: Optional[str] = None,
    *,
    notifier_profiles: Optional[Iterable[str]] = None,
    include_unowned: bool = False,
) -> list[dict]:
    """List subscriptions, optionally restricted to notifier profile owners.

    No ``notifier_profiles`` -> all subscriptions. Gateway notifiers pass the
    profiles they own so they cannot claim another gateway's events;
    ``include_unowned`` (dispatch owner) covers legacy rows without a stamp.
    """
    owner_where, owner_params = _notify_profile_filter(
        notifier_profiles, include_unowned=include_unowned,
    )
    where: list[str] = []
    params: list[Any] = []
    if task_id is not None:
        where.append("task_id = ?")
        params.append(task_id)
    if owner_where:
        where.append(owner_where)
        params.extend(owner_params)
    sql = "SELECT * FROM kanban_notify_subs"
    if where:
        sql += " WHERE " + " AND ".join(f"({clause})" for clause in where)
    out: list[dict] = []
    for row in conn.execute(sql, params).fetchall():
        item = dict(row)
        if "delivery_metadata" in item:
            item["delivery_metadata"] = _decode_notify_delivery_metadata(item.get("delivery_metadata"))
        out.append(item)
    return out


#: Metadata keys native writers/readers actually record on a subscription
#: (thread anchors, platform scope/ownership stamps, chat-type evidence).
#: Anything else on a legacy row is reported as a bounded count, never as an
#: arbitrary key on the wire.
KNOWN_NOTIFY_METADATA_KEYS = frozenset({
    "chat_type", "thread_id", "parent_chat_id", "guild_id", "slack_team_id",
    "team_id", "scope_id", "hermes_profile", "direct_messages_topic_id",
    "telegram_dm_topic_reply_fallback", "telegram_reply_to_message_id",
})

#: Chat-type categories the native writers and adapters actually record: the
#: CLI ``--chat-type`` choices (``hermes_cli.kanban_parser``), the notifier's
#: thread-family vocabulary (``kanban_watchers_notifier._THREAD_CHAT_TYPES``),
#: DM aliases (``gateway.session_display``) and the webhook lane. Any other
#: nonblank value on a row is an unverified category: reported as ``null`` +
#: ``partial``, never echoed as evidence.
KNOWN_NOTIFY_CHAT_TYPES = frozenset({
    "dm", "group", "channel", "thread", "webhook",
    "direct", "private",
    "forum", "forum_post", "forum-post", "topic",
})


def _safe_sub_epoch(value: Any) -> int:
    """Sort-safe epoch for a subscription row: a malformed legacy ``created_at``
    sorts as 0, never raises."""
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return 0


def redacted_notify_sub(sub: dict, home_keys: set, homes_ok: bool) -> dict:
    """One ``kanban_notify_subs`` row reduced to dashboard verification metadata:
    no chat/thread/user ids or metadata VALUES cross the wire (allowlisted keys
    plus a bounded count of the rest). ``chat_type`` reports the caller-supplied
    type the writer mirrors into ``delivery_metadata`` — the same evidence the
    notifier's route gate reads — but only for a recognized category
    (``KNOWN_NOTIFY_CHAT_TYPES``, normalized): an unsupported nonblank value is
    unverified and reports ``null`` + ``partial`` rather than echoing itself.
    The stored column alone is NOT evidence (it defaults to ``"dm"`` when no
    type was given), so a row without that metadata copy reports ``null`` +
    ``partial`` likewise. Missing ownership reports ``partial`` likewise;
    ``matches_home`` is unknown (``None``) when the gateway config was
    unreadable (``homes_ok`` False) rather than a fabricated not-home."""
    profile = sub.get("notifier_profile") or None
    metadata = sub.get("delivery_metadata") or {}
    evidenced = metadata.get("chat_type")
    normalized = evidenced.strip().lower() if isinstance(evidenced, str) else ""
    chat_type = normalized if normalized in KNOWN_NOTIFY_CHAT_TYPES else None
    return {
        "platform": str(sub.get("platform") or ""),
        "delivery_mode": sub.get("delivery_mode") or None,
        "chat_type": chat_type,
        "notifier_profile": profile,
        "matches_home": ((str(sub.get("platform") or ""), str(sub.get("chat_id") or ""),
                          str(sub.get("thread_id") or "")) in home_keys) if homes_ok else None,
        "has_thread": bool(sub.get("thread_id")),
        "has_user_id": bool(sub.get("user_id") or sub.get("user_id_alt")),
        "metadata_keys": sorted(str(k) for k in metadata if str(k) in KNOWN_NOTIFY_METADATA_KEYS),
        "metadata_other_count": sum(1 for k in metadata if str(k) not in KNOWN_NOTIFY_METADATA_KEYS),
        "created_at": sub.get("created_at"),
        "partial": not (profile and chat_type),
    }


#: Rows a redacted subscription report returns before it marks ``truncated``:
#: deterministic order, bounded payload, never a silent drop.
NOTIFY_SUB_REPORT_CAP = 50


def _gateway_home_rows() -> tuple[list[dict], bool]:
    """``(platform, chat_id, thread_id, name)`` per configured home channel, sorted
    by platform, plus whether the gateway config was readable at all."""
    try:
        from gateway.config import load_gateway_config
        gw_cfg = load_gateway_config()
    except Exception:  # health: allow BLE001 -- degradation boundary: an unreadable gateway config yields no home rows and marks ``matches_home`` unknown, never 500 the caller
        return [], False
    rows = [
        {"platform": platform.value, "chat_id": pcfg.home_channel.chat_id,
         "thread_id": pcfg.home_channel.thread_id or "", "name": pcfg.home_channel.name or "Home"}
        for platform, pcfg in gw_cfg.platforms.items() if pcfg and pcfg.home_channel]
    rows.sort(key=lambda r: r["platform"])
    return rows, True


def configured_home_channels() -> list[dict]:
    """Every platform with a home_channel, from the live GatewayConfig (so env overlays
    like ``TELEGRAM_HOME_CHANNEL`` are honored), sorted by platform."""
    return _gateway_home_rows()[0]


def _home_channel_keys() -> tuple[set[tuple[str, str, str]], bool]:
    """Configured-home keys ``(platform, chat_id, thread_id)`` for ``matches_home``
    comparisons, plus whether the gateway config was readable at all — ``False``
    marks every ``matches_home`` unknown (``None``) and the report ``info_partial``
    instead of silently reporting every sub as not-home.

    A backend this build cannot serve raises ``ConfigBackendUnavailable`` (a
    ``SystemExit``, so ``_gateway_home_rows``'s ``except Exception`` misses it and
    it would escape the caller). This report boundary is the one degradation
    point: the fail-closed config policy and the home-subscribe routes keep
    propagating it, no default destination is ever loaded, and ordinary
    ``SystemExit``/``KeyboardInterrupt`` still propagate."""
    try:
        rows, ok = _gateway_home_rows()
    except ConfigBackendUnavailable:
        return set(), False
    return {(str(r["platform"]), str(r["chat_id"]), str(r["thread_id"])) for r in rows}, ok


def notify_sub_report(conn: sqlite3.Connection, task_id: str, board: Optional[str]) -> dict:
    """Every notification subscription for *task_id* as one bounded dashboard
    payload: each row reduced by :func:`redacted_notify_sub` (destination ids and
    metadata VALUES withheld), in deterministic order.

    ``count`` is the rows returned and ``truncated`` marks overflow; ``info_partial``
    covers the RETURNED rows — an unreadable gateway config marks every
    ``matches_home`` unknown rather than a fabricated not-home. A malformed legacy
    ``created_at`` passes through as stored text and sorts first.
    """
    subs = list_notify_subs(conn, task_id)
    home_keys, homes_ok = _home_channel_keys()
    subs.sort(key=lambda s: (str(s.get("platform") or ""), _safe_sub_epoch(s.get("created_at")),
                             str(s.get("chat_id") or ""), str(s.get("thread_id") or "")))
    rows = [redacted_notify_sub(s, home_keys, homes_ok) for s in subs[:NOTIFY_SUB_REPORT_CAP]]
    return {
        "task_id": task_id, "board": board, "count": len(rows),
        "truncated": len(subs) > NOTIFY_SUB_REPORT_CAP,
        "info_partial": not homes_ok or any(r["partial"] for r in rows),
        "subscriptions": rows,
    }


def count_notify_subs(
    db_path: Optional[Path] = None,
    *,
    board: Optional[str] = None,
    notifier_profiles: Optional[Iterable[str]] = None,
    include_unowned: bool = False,
    platform: Optional[str] = None,
    chat_id: Optional[str] = None,
    thread_id: Optional[str] = None,
) -> int:
    """Count ``kanban_notify_subs`` rows via a read-only connection — the
    notifier's cheap zero-subscription early exit. Unlike :func:`connect` it
    never creates the file, runs init/migration or opens writable; WAL rows are
    still visible so a fresh sub is never missed. Missing DB / missing table
    counts as zero; platform matches case-insensitively (as notifier routing),
    chat/thread exactly. Raises :class:`sqlite3.Error` if the DB exists but is
    unreadable — callers pick their own fallback.
    """
    path = db_path if db_path is not None else _kb.kanban_db_path(board=board)
    if not path.exists():
        return 0
    owner_where, owner_params = _notify_profile_filter(
        notifier_profiles, include_unowned=include_unowned,
    )
    clauses: list[str] = []
    params: list[Any] = []
    if owner_where:
        clauses.append(f"({owner_where})")
        params.extend(owner_params)
    for clause, value in (
        ("LOWER(platform) = LOWER(?)", platform),
        ("chat_id = ?", chat_id),
        ("thread_id = ?", thread_id),
    ):
        if value is not None:
            clauses.append(clause)
            params.append(value)
    query = "SELECT COUNT(*) FROM kanban_notify_subs"
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        try:
            row = conn.execute(query, params).fetchone()
        except sqlite3.OperationalError as exc:
            if "no such table" in str(exc).lower():
                return 0
            raise
        return int(row[0]) if row else 0
    finally:
        conn.close()


def remove_notify_sub(
    conn: sqlite3.Connection,
    *,
    task_id: str,
    platform: str,
    chat_id: str,
    thread_id: Optional[str] = None,
) -> bool:
    with _kb.write_txn(conn):
        cur = conn.execute(
            "DELETE FROM kanban_notify_subs " + _SUB_KEY_WHERE,
            _sub_key(task_id, platform, chat_id, thread_id),
        )
    return cur.rowcount > 0


def retarget_notify_subs(
    conn: sqlite3.Connection, *, platform: str, from_chat_ids: Iterable[str], to_chat_id: str,
    preserve_unseen: bool = False,
) -> int:
    """Re-key subscriptions bound to any of ``from_chat_ids`` onto ``to_chat_id`` (cursor kept), returning
    how many moved. When ``preserve_unseen`` is True (session key rotation), a colliding destination row keeps
    the earliest ``last_event_id`` and latest ``last_ping_event_id`` so unseen events are not lost; otherwise
    the destination row wins."""
    ids = sorted({c for c in from_chat_ids if c and c != to_chat_id})
    if not ids:
        return 0
    moved = 0
    with _kb.write_txn(conn):
        for start in range(0, len(ids), 500):
            chunk = ids[start:start + 500]
            placeholders = ",".join("?" * len(chunk))
            where = f"LOWER(platform) = LOWER(?) AND chat_id IN ({placeholders})"
            moved += conn.execute(
                f"UPDATE OR IGNORE kanban_notify_subs SET chat_id = ? WHERE {where}", (to_chat_id, platform, *chunk),
            ).rowcount
            if preserve_unseen:
                match = (
                    "src.task_id = kanban_notify_subs.task_id"
                    " AND LOWER(src.platform) = LOWER(kanban_notify_subs.platform)"
                    " AND src.thread_id = kanban_notify_subs.thread_id"
                    f" AND src.chat_id IN ({placeholders})"
                )
                moved += conn.execute(
                    f"UPDATE kanban_notify_subs SET"
                    f" last_event_id = MIN(last_event_id, (SELECT MIN(src.last_event_id) FROM kanban_notify_subs src WHERE {match})),"
                    f" last_ping_event_id = MAX(last_ping_event_id, (SELECT MAX(src.last_ping_event_id) FROM kanban_notify_subs src WHERE {match}))"
                    f" WHERE LOWER(platform) = LOWER(?) AND chat_id = ?"
                    f" AND EXISTS (SELECT 1 FROM kanban_notify_subs src WHERE {match})",
                    (*chunk, *chunk, platform, to_chat_id, *chunk),
                ).rowcount
            conn.execute(f"DELETE FROM kanban_notify_subs WHERE {where}", (platform, *chunk))
    return moved


def purge_stale_done_notify_subs(conn: sqlite3.Connection, *, max_age_days: int = 30) -> int:
    """Delete notify subs whose task sat in ``done``/``blocked`` untouched for
    longer than ``max_age_days`` (``<= 0`` disables); returns rows deleted.

    Subs survive ``done`` because a reopened task must still notify its origin,
    which accumulates forever on never-archiving boards. ``blocked`` is
    abandoned (unlike ``backlog``/``ready``) so it reaps on the same clock. Age
    = latest event, else ``completed_at``, else ``created_at`` — any activity,
    including a reopen, exempts the sub.

    The notifier keeps subscriptions alive through ``done`` because a completed task can be reopened (review
    corrections, continuation) and the reopened cycle must still notify its origin session. On boards that
    never archive, that retention would otherwise accumulate subscription rows forever — each one scanned
    every notifier tick. This GC bounds that: a task that has been ``done`` with no new events for the
    retention window is treated as settled and its subscriptions are purged. ``blocked`` tasks
    (circuit-breaker trips, dead workers) are reaped on the same clock — they are abandoned, not idle,
    unlike a ``backlog``/``ready`` card that is merely waiting for pickup (#100955).
    """
    try:
        days = int(max_age_days)
    except (TypeError, ValueError):
        days = 30
    if days <= 0:
        return 0
    cutoff = int(time.time()) - days * 86400
    with _kb.write_txn(conn):
        cur = conn.execute(
            "DELETE FROM kanban_notify_subs WHERE task_id IN ("
            " SELECT t.id FROM tasks t"
            " WHERE t.status IN ('done', 'blocked')"
            " AND COALESCE("
            "  (SELECT MAX(e.created_at) FROM task_events e"
            "   WHERE e.task_id = t.id),"
            "  t.completed_at, t.created_at, 0"
            " ) < ?)",
            (cutoff,),
        )
    return int(cur.rowcount or 0)


def _notify_cursor(
    conn: sqlite3.Connection, task_id: str, platform: str, chat_id: str, thread_id: Optional[str],
) -> Optional[int]:
    """``last_event_id`` of one subscription row, or ``None`` when unsubscribed."""
    row = conn.execute(
        "SELECT last_event_id FROM kanban_notify_subs " + _SUB_KEY_WHERE,
        _sub_key(task_id, platform, chat_id, thread_id),
    ).fetchone()
    return None if row is None else int(row["last_event_id"])


def unseen_events_for_sub(
    conn: sqlite3.Connection,
    *,
    task_id: str,
    platform: str,
    chat_id: str,
    thread_id: Optional[str] = None,
    kinds: Optional[Iterable[str]] = None,
) -> tuple[int, list[Event]]:
    """Return ``(new_cursor, events)`` with ``id > last_event_id``. The cursor
    is NOT advanced here; call :func:`advance_notify_cursor` after delivery.
    """
    cursor = _notify_cursor(conn, task_id, platform, chat_id, thread_id)
    if cursor is None:
        return 0, []
    kind_list = list(kinds) if kinds else None
    q = (
        "SELECT * FROM task_events WHERE task_id = ? AND id > ? "
        + ("AND kind IN (" + ",".join("?" * len(kind_list)) + ") " if kind_list else "")
        + "ORDER BY id ASC"
    )
    params: list[Any] = [task_id, cursor]
    if kind_list:
        params.extend(kind_list)
    rows = conn.execute(q, params).fetchall()
    out = [_kb.Event.from_row(r) for r in rows]
    max_id = max([cursor, *(int(r["id"]) for r in rows)])
    return max_id, out


def claim_unseen_events_for_sub(
    conn: sqlite3.Connection,
    *,
    task_id: str,
    platform: str,
    chat_id: str,
    thread_id: Optional[str] = None,
    kinds: Optional[Iterable[str]] = None,
) -> tuple[int, int, list[Event]]:
    """Atomically claim unseen events for one subscription.

    Returns ``(old_cursor, new_cursor, events)``; when events are returned the
    row's ``last_event_id`` has already been advanced inside ``BEGIN IMMEDIATE``,
    so concurrent gateway watchers on the same board DB serialize on SQLite's
    writer lock and only the first claims a given event range. Callers send the
    events, then leave the cursor or call :func:`rewind_notify_cursor` on
    delivery failure.
    """
    with _kb.write_txn(conn):
        old_cursor = _notify_cursor(conn, task_id, platform, chat_id, thread_id)
        if old_cursor is None:
            return 0, 0, []
        new_cursor, events = unseen_events_for_sub(
            conn, task_id=task_id, platform=platform, chat_id=chat_id,
            thread_id=thread_id, kinds=kinds,
        )
        if not events:
            return old_cursor, old_cursor, []
        _cas_cursor(conn, _sub_key(task_id, platform, chat_id, thread_id), new_cursor, old_cursor)
        return old_cursor, new_cursor, events


def result_names_deliverables(conn: sqlite3.Connection, task_id: str) -> bool:
    """False when the card's current ``result`` was written with ``deliver_files=False``: the notifier
    reads the result when it sends a notice, whoever wrote it last. False too when no event says who did."""
    for row in conn.execute(
        "SELECT kind, payload FROM task_events WHERE task_id = ? AND kind IN ('completed', 'edited') "
        "ORDER BY id DESC", (task_id,),
    ):
        payload = _kb._json_dict(row["payload"])
        if row["kind"] == "completed" or "result_len" in payload:  # a title edit leaves the result alone
            return payload.get("deliver_files") is not False
    return False


def task_and_result_files(conn: sqlite3.Connection, task_id: str) -> tuple[Any, bool]:
    """The card, and whether files its result names may be sent (:func:`result_names_deliverables`), read
    from one snapshot: a result written in between would vouch for the text read before it."""
    conn.execute("BEGIN")
    try:
        task = _kb.get_task(conn, task_id)
        return task, bool(task and task.result) and result_names_deliverables(conn, task_id)
    finally:
        if conn.in_transaction:
            conn.execute("ROLLBACK")


def _cas_cursor(conn: sqlite3.Connection, key: tuple, new_cursor: int, expected: int) -> sqlite3.Cursor:
    """Move ``last_event_id`` only if it still equals ``expected``."""
    return conn.execute(
        "UPDATE kanban_notify_subs SET last_event_id = ? " + _SUB_KEY_WHERE + " AND last_event_id = ?",
        (int(new_cursor), *key, int(expected)),
    )


def advance_notify_cursor(
    conn: sqlite3.Connection,
    *,
    task_id: str,
    platform: str,
    chat_id: str,
    thread_id: Optional[str] = None,
    new_cursor: int,
) -> None:
    with _kb.write_txn(conn):
        conn.execute(
            "UPDATE kanban_notify_subs SET last_event_id = ? " + _SUB_KEY_WHERE,
            (int(new_cursor), *_sub_key(task_id, platform, chat_id, thread_id)),
        )


def record_notify_ping(
    conn: sqlite3.Connection, *, task_id: str, platform: str, chat_id: str,
    thread_id: Optional[str] = None, event_id: int,
) -> None:
    """Checkpoint a sent ping independently of the retryable wake cursor."""
    with _kb.write_txn(conn):
        conn.execute(
            "UPDATE kanban_notify_subs SET last_ping_event_id = MAX(last_ping_event_id, ?) "
            + _SUB_KEY_WHERE,
            (int(event_id), *_sub_key(task_id, platform, chat_id, thread_id)),
        )


def rewind_notify_cursor(
    conn: sqlite3.Connection,
    *,
    task_id: str,
    platform: str,
    chat_id: str,
    thread_id: Optional[str] = None,
    claimed_cursor: int,
    old_cursor: int,
) -> bool:
    """Undo a claim when delivery fails. The CAS guard only rewinds if no later
    notifier advanced the row, so retries never clobber newer progress.
    """
    with _kb.write_txn(conn):
        cur = _cas_cursor(conn, _sub_key(task_id, platform, chat_id, thread_id), old_cursor, claimed_cursor)
    return cur.rowcount > 0


# Late-bound origin namespace (see module docstring); imported LAST so this
# module is fully populated before ``kanban_db`` imports from it.
from hermes_cli import kanban_db as _kb

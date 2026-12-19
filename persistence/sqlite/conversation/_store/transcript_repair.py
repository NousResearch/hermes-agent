"""Transcript batch repair and inserted-row snapshots, run inside the transcript write transactions."""


from __future__ import annotations
import hashlib
import sqlite3
from typing import Any, Callable, Mapping
from session_rules.turns import (
    ABSORBED_MESSAGE_UIDS, MESSAGE_UID, TOOL_CALL_UIDS, TYPED_ASK, _DB_PERSISTED_MARKER, message_uid_or_none, is_content_blank,
)
from persistence.sqlite.conversation._store.sql_common import _id_chunks, _placeholders
from persistence.sqlite.conversation._store.identity import _fill_missing_tool_call_uids, _restore_row_identity
from persistence.sqlite.conversation._store.messages import _loaded_view_content, _reasoning_json_text
from persistence.sqlite.conversation._store.messages_sql import _MESSAGE_WRITE_COLUMNS
from persistence.sqlite.conversation._store.rules import (
    CANONICAL_ROW, DB_ROW_SNAPSHOT, RESTORED_FROM_STORE, TOOL_WRITE_RETRY,
)
from session_rules.checkpoints import has_compaction_checkpoint, without_checkpoints


_NON_PAYLOAD_COLUMNS = frozenset(
    {"session_id", "role", "timestamp", "active", "display_identity", MESSAGE_UID, "tool_call_uid"})


_REPAIR_COLUMNS = tuple(c for c in _MESSAGE_WRITE_COLUMNS if c not in _NON_PAYLOAD_COLUMNS)


_METADATA_COLUMNS = frozenset(
    {"display_kind", "display_metadata", "api_content", "codex_reasoning_items", "platform_message_id"}
)


_OWNED_COLUMNS = tuple(c for c in _REPAIR_COLUMNS if c not in _METADATA_COLUMNS)


_REPLAY_COLUMNS = _OWNED_COLUMNS + ("api_content", "codex_reasoning_items")


REPLAY_SIDECARS = ("reasoning", "reasoning_content", "reasoning_details", "codex_reasoning_items", "codex_message_items")


_LIVE_MISSING_METADATA = ("display_kind", "display_metadata")


_METADATA_ONLY = "_metadata_only"


_CONTENT_ONLY = "_content_only"


def transcript_row_snapshot(row: Mapping[str, Any]) -> str:
    """Fixed-size digest of the owned (non-metadata) columns (the CAS version) of a ``SELECT *`` messages row.

    Callers pass rows read back from SQLite, never Python bind values: column affinity rewrites values on
    storage (int ``platform_message_id`` -> TEXT, float ``token_count`` -> INTEGER), so hashing bind values
    would never match the stored version. A digest rather than a row copy: the value rides on live message
    dicts, so a full copy would double transcript memory and anything that prices dict bytes.
    """
    digest = hashlib.blake2b(digest_size=16)
    for column in _OWNED_COLUMNS:
        value = row[column]
        if value is None:
            digest.update(b"N")
            continue
        if isinstance(value, (bytes, bytearray, memoryview)):
            tag, data = b"B", bytes(value)
        elif isinstance(value, str):
            tag, data = b"S", value.encode("utf-8", "surrogatepass")
        else:
            tag, data = (b"F" if isinstance(value, float) else b"I"), repr(value).encode("ascii")
        digest.update(tag + len(data).to_bytes(8, "big") + data)
    return digest.hexdigest()


def stamp_inserted_row_snapshots(conn: sqlite3.Connection, session_id: str, messages: list[dict[str, Any]]) -> None:
    """Stamp the stored-row digest on freshly inserted dicts (every ``_insert_message_rows`` caller; one SELECT
    per batch)."""
    by_id = {msg["_row_id"]: msg for msg in messages if isinstance(msg.get("_row_id"), int)}
    for chunk in _id_chunks(by_id):
        for row in conn.execute(
            f"SELECT * FROM messages WHERE session_id = ? AND id IN ({_placeholders(chunk)})", (session_id, *chunk)
        ).fetchall():
            by_id[int(row["id"])][DB_ROW_SNAPSHOT] = transcript_row_snapshot(row)


def _active_logical_message_row(
    conn: sqlite3.Connection, session_id: str, role: str, message_uid: str | None,
) -> Mapping[str, Any] | None:
    """Newest active physical row for one durable logical message.

    A ``message_uid`` names a logical message, not a physical row: compaction/copy paths deliberately
    keep it while re-issuing row ids. The later active row is the current version. Callers use this only
    when the live dict also carries a stored-row snapshot, so a fresh message that merely resembles an
    older one can never be adopted here.
    """
    if message_uid is None:
        return None
    return conn.execute(
        "SELECT * FROM messages WHERE session_id = ? AND active = 1 AND role = ? AND message_uid = ? "
        "ORDER BY id DESC LIMIT 1",
        (session_id, role, message_uid),
    ).fetchone()


def _restored_candidate_uids(messages: list[dict[str, Any]]) -> set[str]:
    """Uids of *messages*' restored, no-snapshot, no-``_row_id`` rows — the re-insert guard's candidates
    (see the ``_active_uid_dedupe`` docstring for the full trust argument)."""
    return {
        uid
        for msg in messages
        if isinstance(msg, dict)
        and msg.get(RESTORED_FROM_STORE) is True
        and not isinstance(msg.get("_row_id"), int)
        and not isinstance(msg.get(DB_ROW_SNAPSHOT), str)
        and (uid := message_uid_or_none(msg))
    }


def _uid_rows(
    conn: sqlite3.Connection, session_id: str, candidate_uids: set[str], *, active: bool
) -> dict[str, list[sqlite3.Row]]:
    """Durable rows by uid for the candidates, filtered to one activeness side. Runs INSIDE the
    caller's write transaction; a probe error fails the write like any other statement in it."""
    rows: dict[str, list[sqlite3.Row]] = {}
    clause = "active = 1" if active else "active = 0"
    for chunk in _id_chunks(sorted(candidate_uids)):
        for row in conn.execute(
            f"SELECT * FROM messages WHERE session_id = ? AND {clause} AND message_uid IN ({_placeholders(chunk)})",
            (session_id, *chunk),
        ).fetchall():
            rows.setdefault(row["message_uid"], []).append(row)
    return rows


def _active_uid_dedupe(
    conn: sqlite3.Connection, session_id: str, messages: list[dict[str, Any]]
) -> dict[str, list[sqlite3.Row]]:
    """ACTIVE durable rows by uid among *messages*' restored, no-snapshot, no-``_row_id`` rows — the re-insert guard.

    The flush marks ``RESTORED_FROM_STORE`` for known durable uids and retries of tool or input rows
    it reserved in this session. A copied uid alone is never proof, so a fresh identical message
    always inserts. A dict rebuilt
    from durable rows (crash/failed-turn history restore, session resume, a repaired sequence, any
    wire-crossing handoff) carries its durable ``message_uid`` — identity is restored on
    EVERY projection — but neither the persistence marker (underscore-prefixed, stripped before the
    wire) nor ``_row_id``/``DB_ROW_SNAPSHOT`` (same strip). Dicts that still carry a snapshot are
    excluded: the CAS path below owns them — it rewrites the active row in place, so their live edits
    must reach the row, never be skipped here. Runs INSIDE the caller's write transaction (the same
    guarantee the repair path relies on: the active set cannot change between this read and the
    INSERT). A probe error fails the write like any other statement in it.
    """
    return _uid_rows(conn, session_id, _restored_candidate_uids(messages), active=True)


def _inactive_uid_rows(
    conn: sqlite3.Connection, session_id: str, messages: list[dict[str, Any]]
) -> dict[str, list[sqlite3.Row]]:
    """INACTIVE durable rows by uid among the same restored candidates — the adopt-or-archive arm of the
    re-insert guard. A dict can outlive its row's deactivation (a rewind or compaction while the agent
    still holds it); a replaying flush must adopt the row that matches it, never fork a second active
    copy sharing one ``message_uid``."""
    return _uid_rows(conn, session_id, _restored_candidate_uids(messages), active=False)


_RESTORE_MAY_OMIT = (
    ("token_count", "token_count"), ("_compressed_summary", "_compressed_summary"),
    ("tool_call_uids", TOOL_CALL_UIDS), ("absorbed_message_uids", ABSORBED_MESSAGE_UIDS))


def _retry_checkpoint_limits(
    messages: list[dict[str, Any]], durable: dict[str, list[sqlite3.Row]],
) -> dict[int, int]:
    """Per unacknowledged tool-write retry (by ``id()``), the newest stored row id whose checkpoint a LATER retry
    in *messages* still carries unchanged: proof that the lost commit pruned older checkpoints. Ordinary restores
    get no entry, so a checkpoint edit or two checkpoints kept by separate appends are compared exactly."""
    limits: dict[int, int] = {}
    newest = 0
    for msg in reversed(messages):
        if not (isinstance(msg, dict) and msg.get(TOOL_WRITE_RETRY) is True and msg.get("role") == "assistant"):
            continue
        items = msg.get("codex_reasoning_items")
        if newest:
            limits[id(msg)] = newest
        if not has_compaction_checkpoint(items):
            continue
        raw = _reasoning_json_text(items)
        for row in durable.get(message_uid_or_none(msg) or "", ()):
            if row["role"] == "assistant" and row["codex_reasoning_items"] == raw:
                newest = max(newest, row["id"])
    return limits


def _same_as_stored(
    msg: dict[str, Any], rows: list[sqlite3.Row],
    serialize_message_fn: Callable[[dict[str, Any], float], Mapping[str, Any]],
    encode_content_fn: Callable[[Any], Any], decode_content_fn: Callable[[Any], Any],
    checkpoint_row_id: int,
) -> bool:
    """*msg* serializes to the replayed columns of one of the given durable *rows*: the re-handed copy, not an edit.

    The row is seen through the restore lens (``_loaded_view_content``: user/assistant text sanitized and
    stripped on load), because that is what the dict was rebuilt from; the dict's own content is never
    normalized, so text that differs after the lens is an edit and inserts. A retry of a lost-acknowledgement
    tool write may carry a checkpoint its commit pruned from a row older than *checkpoint_row_id* (see
    ``_retry_checkpoint_limits``); only then, and only when the exact sidecar does not already match, is that
    checkpoint ignored.
    """
    for row in rows:
        serialized = dict(serialize_message_fn(msg, float(row["timestamp"])))
        items = msg.get("codex_reasoning_items")
        if (row["id"] < checkpoint_row_id and row["role"] == "assistant" and isinstance(items, list)
                and serialized["codex_reasoning_items"] != row["codex_reasoning_items"]):
            kept = without_checkpoints(items)
            if kept is not None:
                serialized["codex_reasoning_items"] = _reasoning_json_text(kept)
        for column, key in _RESTORE_MAY_OMIT:
            if not msg.get(key):
                serialized[column] = row[column]
        if serialized["content"] == encode_content_fn(
            _loaded_view_content(row["role"], decode_content_fn(row["content"]))
        ):
            serialized["content"] = row["content"]
        if all(row[column] == serialized[column] for column in _REPLAY_COLUMNS):
            return True
    return False


def resolve_and_repair_transcript_batch(
    conn: sqlite3.Connection,
    session_id: str,
    messages: list[dict[str, Any]],
    encode_content_fn: Callable[[Any], Any],
    decode_content_fn: Callable[[Any], Any],
    serialize_message_fn: Callable[[dict[str, Any], float], Mapping[str, Any]],
    decode_row_fn: Callable[[Mapping[str, Any]], dict[str, Any]],
) -> list[dict[str, Any]]:
    """Resolve row-addressed rewrites without appending duplicates or replacing concurrent winners.

    A durable row snapshot is a compare-and-swap version for sanitizer rewrites. When a live replay loses
    its physical ``_row_id``, the pair (logical ``message_uid``, stored-row snapshot) recovers the newest
    active generation without matching mutable payload. Watermark-compaction clones are matched by their
    copied payload identity, not timestamp alone. Legacy blank assistant rows retain the narrow interrupted-
    stream content repair. A snapshot-less restored dict whose uid is already an ACTIVE durable row with the
    same payload is that message re-handed to the flush — stamped durable and skipped, never re-INSERTed. When
    its uid has no active row but an INACTIVE row matches its payload, the matching non-compacted row is
    reactivated in place; a matching compacted archive stays archived, stamped durable without revival. If
    the uid already has an active row, the inactive rows are left alone and the dict inserts as before.
    Returns only rows that need fresh inserts.
    """
    # Late import: agent.session_persistence imports this module at load time.
    from persistence.sqlite.conversation._store.rules import _PERSIST_AFTER_ADMISSION_INTERRUPT

    inserted_rows: list[dict[str, Any]] = []
    durable_uids = _active_uid_dedupe(conn, session_id, messages)
    stale_uids = _inactive_uid_rows(conn, session_id, messages)
    checkpoint_limits = _retry_checkpoint_limits(messages, durable_uids)
    for msg in messages:
        existing_row_id = msg.get("_row_id") if isinstance(msg, dict) else None
        role = msg.get("role", "unknown") if isinstance(msg, dict) else "unknown"
        expected = msg.get(DB_ROW_SNAPSHOT) if isinstance(msg, dict) else None
        target_row = None
        if isinstance(existing_row_id, int):
            target_row = _active_message_row(conn, session_id, existing_row_id, role)
        elif isinstance(expected, str):
            # Logical identity + the CAS version prove this dict came from durable replay. A new message
            # has neither proof, even when role/content/timestamp happen to equal an older message exactly.
            target_row = _active_logical_message_row(conn, session_id, role, message_uid_or_none(msg))
        if target_row is None:
            if (
                isinstance(msg, dict)
                and (stored := durable_uids.get(message_uid_or_none(msg) or ""))
                and not msg.get(_PERSIST_AFTER_ADMISSION_INTERRUPT)
                and _same_as_stored(
                    msg, stored, serialize_message_fn, encode_content_fn, decode_content_fn,
                    checkpoint_limits.get(id(msg), 0))
            ):
                # Restored logical message, no row address and no CAS version (the wire strip removes
                # every underscore-prefixed field): its uid already names an ACTIVE durable row holding
                # the same payload, so this is the re-insert defect, not a new message. Stamp durable; a
                # restored dict edited since (other content) inserts as before, and the row-addressed
                # repair above keeps snapshot-carrying rewrites live.
                msg[_DB_PERSISTED_MARKER] = True
                continue
            if (
                isinstance(msg, dict)
                and (uid := message_uid_or_none(msg) or "") not in durable_uids
                and (stale := stale_uids.get(uid))
                and not msg.get(_PERSIST_AFTER_ADMISSION_INTERRUPT)
            ):
                # Same message, INACTIVE durable row: the dict outlived its row's deactivation
                # (active = 0) while the agent still held it, and the replaying flush re-sends it.
                # Adopt only a row that matches *this* payload, never a uid sibling: the newest
                # matching non-compacted row returns to the live set in its original position. A
                # compacted archive that matches stays archived — the summary has replaced it — so
                # it is only stamped durable, never revived and never duplicated. If the uid already
                # has an active row (durable_uids), leave inactive rows alone and insert as before.
                checkpoint_row_id = checkpoint_limits.get(id(msg), 0)
                matched = [
                    row for row in stale
                    if _same_as_stored(
                        msg, [row], serialize_message_fn, encode_content_fn, decode_content_fn,
                        checkpoint_row_id)
                ]
                if matched:
                    rewound = [row for row in matched if not row["compacted"]]
                    target = max(rewound or matched, key=lambda row: int(row["id"]))
                    if rewound:
                        conn.execute(
                            "UPDATE messages SET active = 1 WHERE id = ? AND session_id = ? AND active = 0",
                            (int(target["id"]), session_id))
                    msg["_row_id"] = int(target["id"])
                    msg[_DB_PERSISTED_MARKER] = True
                    continue
            inserted_rows.append(msg)
            continue

        target_id = int(target_row["id"])
        msg["_row_id"] = target_id
        _fill_missing_tool_call_uids(target_row, msg)  # a dict that lost its uids must not rewrite them away
        canonical = None
        adopt = wrote = hand_back = False
        if isinstance(expected, str):
            # The digest covers only the columns we own, so it answers "is the row still what we last
            # committed?". Match: the live dict is the source of truth (the DB holds its lossy durable
            # projection, multimodal parts -> text, which must never flow back): write the live owned values
            # and leave same-process metadata writes (reactions, backfills) alone. The caller holds BEGIN
            # IMMEDIATE, so the row cannot change between compare and UPDATE. Mismatch: another writer changed
            # the payload after our flush; adopt its durable version.
            adopt = transcript_row_snapshot(target_row) != expected
            if not adopt:
                serialized = serialize_message_fn(msg, float(target_row["timestamp"]))
                if serialized["token_count"] is None:
                    # Replays never decode token_count (the agent flush row sets it to None): None means
                    # "unknown", not NULL.
                    serialized = {**serialized, "token_count": target_row["token_count"]}
                if any(target_row[column] != serialized[column] for column in _OWNED_COLUMNS):
                    _rewrite_row(conn, session_id, target_row, serialized)
                    wrote = True
                hand_back = True
        elif role == "assistant" and is_content_blank(decode_content_fn(target_row["content"])):
            # Legacy dict (no digest) over a blank assistant row: the interrupted-stream repair. Fill the row
            # from live content with a content-only CAS and never adopt the blank row onto the live dict.
            wrote = conn.execute(
                "UPDATE messages SET content = ? WHERE id = ? AND session_id = ? AND content IS ?",
                (encode_content_fn(msg.get("content")), target_id, session_id, target_row["content"]),
            ).rowcount > 0
        else:
            # Legacy dict (no digest: a row-addressed resume, a clone, or a repair_alternation=False
            # projection) over a non-blank assistant row: another writer already filled it. Adopt its content
            # only, never the whole row: the live tool_calls / reasoning* / codex_* fields may be sanitizer-fixed
            # while the durable JSON still holds the raw escaped surrogate, and live-only fields must survive.
            if role == "assistant":
                canonical = {"content": decode_content_fn(target_row["content"]), _CONTENT_ONLY: True}

        final_row = conn.execute(
            "SELECT * FROM messages WHERE id = ? AND session_id = ?", (target_id, session_id)
        ).fetchone() if wrote else target_row
        if hand_back:  # metadata as written: the rewrite may have removed a stamp the content outlived
            missing = {c: final_row[c] for c in _LIVE_MISSING_METADATA if msg.get(c) is None}
            if any(value is not None for value in missing.values()):
                decoded = decode_row_fn(final_row)
                canonical = {c: decoded[c] for c in missing if c in decoded}
                canonical[_METADATA_ONLY] = True
        msg["timestamp"] = final_row["timestamp"]
        # A row-addressed rewrite keeps the row's identity: the stored uid wins over whatever the live dict
        # carried (a restored dict without one, or a dict stamped before a rolled-back insert).
        _restore_row_identity(final_row, msg)
        msg[DB_ROW_SNAPSHOT] = transcript_row_snapshot(final_row)
        if adopt:
            canonical = decode_row_fn(final_row)
        if canonical:
            msg[CANONICAL_ROW] = canonical
        else:
            msg.pop(CANONICAL_ROW, None)
    return inserted_rows


def _rewrite_row(
    conn: sqlite3.Connection,
    session_id: str,
    target_row: Mapping[str, Any],
    serialized: Mapping[str, Any],
) -> None:
    """Rewrite one durable payload whose digest matched the live dict's last committed version."""
    old_identity = target_row["display_identity"]
    old_peer_ids = [
        int(row["id"])
        for row in conn.execute(
            "SELECT id FROM messages WHERE session_id = ? AND id != ? "
            "AND (active = 1 OR compacted = 1) AND display_identity IS ?",
            (session_id, target_row["id"], old_identity),
        ).fetchall()
    ] if old_identity is not None else []

    # Owned columns only: same-process metadata writes (a reaction, a backfill) stay as committed. One exception:
    # the typed-ask stamp names the content it was taken from, so new content whose live dict no longer carries it
    # (a fold dropped it) removes it, or a reload would read the old ask for the merged row.
    assignments = ", ".join(f"{column} = ?" for column in _OWNED_COLUMNS)
    ask = f"'$.{TYPED_ASK}'"
    stamp_outlived_content = (f"json_valid(display_metadata) AND json_extract(display_metadata, {ask}) IS NOT NULL "
                              f"AND content IS NOT ? AND json_extract(COALESCE(?, '{{}}'), {ask}) IS NULL")
    conn.execute(
        f"UPDATE messages SET {assignments}, display_metadata = CASE WHEN {stamp_outlived_content} "
        f"THEN json_remove(display_metadata, {ask}) ELSE display_metadata END WHERE id = ? AND session_id = ?",
        [*(serialized[column] for column in _OWNED_COLUMNS), serialized["content"], serialized["display_metadata"],
         int(target_row["id"]), session_id],
    )
    from .reply_delivery import repair_reply_hold
    repair_reply_hold(conn, session_id, target_row, serialized)
    _restore_display_index(conn, session_id, target_row, serialized, old_identity, old_peer_ids)


def _restore_display_index(
    conn: sqlite3.Connection,
    session_id: str,
    target_row: Mapping[str, Any],
    serialized: Mapping[str, Any],
    old_identity: Any,
    old_peer_ids: list[int],
) -> None:
    """Restore display identities/orders invalidated by the payload-update trigger."""
    if old_peer_ids:
        placeholders = _placeholders(old_peer_ids)
        old_order = min(old_peer_ids)
        conn.execute(
            f"UPDATE messages SET display_identity = ?, display_order = ? "
            f"WHERE session_id = ? AND id IN ({placeholders})",
            (old_identity, old_order, session_id, *old_peer_ids),
        )

    target_id = int(target_row["id"])
    new_identity = serialized["display_identity"]
    visible = bool(target_row["active"] or target_row["compacted"])
    if not visible:
        conn.execute(
            "UPDATE messages SET display_identity = ?, display_order = ? WHERE id = ? AND session_id = ?",
            (new_identity, target_id, target_id, session_id),
        )
        return

    peers = conn.execute(
        "SELECT id, display_order FROM messages WHERE session_id = ? AND id != ? "
        "AND (active = 1 OR compacted = 1) AND display_identity IS ?",
        (session_id, target_id, new_identity),
    ).fetchall()
    new_order = min(
        [target_id]
        + [int(peer["display_order"] if peer["display_order"] is not None else peer["id"]) for peer in peers]
    )
    conn.execute(
        "UPDATE messages SET display_identity = ?, display_order = ? WHERE id = ? AND session_id = ?",
        (new_identity, new_order, target_id, session_id),
    )
    if peers:
        conn.executemany(
            "UPDATE messages SET display_order = ? WHERE id = ? AND session_id = ?",
            [(new_order, int(peer["id"]), session_id) for peer in peers],
        )


def _active_message_row(conn: sqlite3.Connection, session_id: str, row_id: int, role: str):
    """The same-role active clone for ``row_id``, or the addressed inactive row when no clone exists."""
    row = conn.execute(
        "SELECT * FROM messages WHERE id = ? AND session_id = ?", (row_id, session_id)
    ).fetchone()
    if row is None or row["role"] != role:
        return None
    if int(row["active"] or 0) == 1:
        return row
    # Watermark compaction copies the complete durable row payload and display identity byte-for-byte.
    # Timestamp alone is not an identity: externally supplied event timestamps may collide across unrelated
    # messages. Legacy rows without an indexed identity cannot be resolved safely, so retain the addressed row.
    if row["display_identity"] is None:
        return row
    payload_predicates = " AND ".join(f"{column} IS ?" for column in _REPAIR_COLUMNS)
    clones = conn.execute(
        "SELECT * FROM messages WHERE session_id = ? AND active = 1 AND role = ? "
        "AND display_identity IS ? AND timestamp IS ? AND id != ? AND "
        f"{payload_predicates} ORDER BY id DESC LIMIT 2",
        (
            session_id,
            role,
            row["display_identity"],
            row["timestamp"],
            row["id"],
            *(row[column] for column in _REPAIR_COLUMNS),
        ),
    ).fetchall()
    return clones[0] if len(clones) == 1 else row

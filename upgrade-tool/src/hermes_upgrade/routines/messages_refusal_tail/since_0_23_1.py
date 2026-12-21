"""One-shot refusal repair. Discovery is a hint; prove the tail again under the write lock."""

import json
from sqlite3 import Connection, Row

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.state_open_memory import State, clear, has_meta, meta, put
from hermes_upgrade.routines.fts_reconcile_search_schema.ddl import marker

from .markers import INTERNAL, MERGED, PREFIXES, SUMMARIES

ROUTINE = "messages-refusal-tail"
SINCE = "0.23.1"
# Copied from hermes-agent v0.23.1 agent/turn_failure_copy.py:85-91; changes: notice only.
NOTICE = "This message was refused by the model's safety filter — try a different query."
# Copied from hermes-agent v0.23.1 hermes_state_legacy_refusal.py:49-58; changes: derive keys.
DONE = "legacy_refusal_repair"
CURSOR = DONE + "_session_cursor"
SCANNED = DONE + "_scanned"
QUEUE = DONE + "_pending"
CODE = "content_policy_blocked"

# Copied from hermes-agent v0.23.1 hermes_state_common.py:176-184; changes: fold parent tests.
# Copied from hermes-agent v0.23.1 hermes_state_common.py:219-252; changes: inline s alias.
CHAT = f"""(s.parent_session_id IS NULL OR {marker("s.model_config", "_branched_from")} IS NOT NULL
 OR {marker("s.model_config", "_reset_from")} IS NOT NULL
 OR EXISTS (SELECT 1 FROM sessions p WHERE p.id=s.parent_session_id AND (
 p.end_reason='compression' OR (p.end_reason='branched' AND s.started_at>=p.ended_at)
 OR (p.end_reason IN ('session_reset','session_switch','idle','daily','suspended','resume_pending_expired')
 AND s.session_key!='' AND s.session_key=p.session_key))))"""
# Copied from hermes-agent v0.23.1 hermes_state_legacy_refusal.py:103-109 and
# hermes_state_common.py:228-236; changes: inline the marker predicates.
PARENT = """SELECT p.id FROM sessions c JOIN sessions p ON p.id=c.parent_session_id
 WHERE c.id=? AND p.end_reason='compression' AND coalesce(c.source,'')!='tool'""" + "".join(
    f" AND coalesce({marker('c.model_config', k)},'')!=p.id"
    for k in ("_branched_from", "_delegate_from", "_reset_from")
)
# Copied from hermes-agent v0.23.1 hermes_state_legacy_refusal.py:53-76; changes: inline
# source list, limit and equivalent chat condition; NULL boundary metadata is skipped.
DISCOVER = f"""SELECT s.id,(SELECT CASE WHEN m.display_kind='failed_turn' THEN m.display_metadata END
 FROM messages m INDEXED BY idx_messages_session_id
 WHERE m.session_id=s.id AND m.active=1 AND m.role='assistant'
 AND (m.display_kind='failed_turn' OR
      (coalesce(m.display_kind,'')='' AND coalesce(m.tool_calls,'') IN ('','[]')))
 ORDER BY m.id DESC LIMIT 1) FROM sessions s
 WHERE s.id>? AND s.source NOT IN ('subagent','cron','batch','kanban','curator','tool')
 AND {marker("s.model_config", "_delegate_from")} IS NULL AND {CHAT} ORDER BY s.id LIMIT 250"""


# Original: a completed discovery with only S01-blocked candidates has no offline work.
def pending(db: Connection, state: State) -> bool:
    if not (
        has_meta(db)
        and meta(db, DONE) is None
        and sqlitex.table_exists(db, "messages")
        and sqlitex.table_exists(db, "sessions")
    ):
        return False
    if meta(db, SCANNED) is None:
        return True
    try:
        queue = _queue(db)
    except ValueError:
        return True  # Let run report the malformed persisted queue.
    workers = state.extra.uncertain_workers
    return not queue or workers is None or not set(queue).issubset(workers())


# Original: reject malformed pending work without replacing the stored checkpoint.
def _queue(db: Connection) -> list[str]:
    queue = json.loads(meta(db, QUEUE) or "[]")
    if not isinstance(queue, list) or not all(isinstance(s, str) for s in queue):
        raise ValueError("bad pending list")
    return queue


# Original: local adapter for staged state-open work.
def _json(raw: object, default: object = None) -> object:
    if not isinstance(raw, str):
        return raw
    try:
        return json.loads(raw)
    except ValueError:
        return default


# Copied from hermes-agent v0.23.1 hermes_state_messages.py:191-205; changes: no warnings.
def _metadata(raw: object) -> dict:
    decoded = _json(_json(raw))
    return decoded if isinstance(decoded, dict) else {}


# Copied from hermes-agent v0.23.1 hermes_state_legacy_refusal.py:92-102; changes: use SQLite rows.
def _refused(row: Row) -> bool:
    surface = _metadata(row["display_metadata"]).get("error_surface")
    return (
        row["role"] == "assistant"
        and row["display_kind"] == "failed_turn"
        and isinstance(surface, dict)
        and surface.get("code") == CODE
    )


# Copied from hermes-agent v0.23.1 hermes_state_legacy_refusal.py:92-102; changes: use SQLite rows.
def _answer(row: Row) -> bool:
    return row["role"] == "assistant" and not row["display_kind"] and row["tool_calls"] in (None, "", "[]")


# Copied from hermes-agent v0.23.1 hermes_state_legacy_refusal.py:112-136; changes: combine queries.
def _compacted(db: Connection, sid: str) -> bool:
    seen = set()
    while sid and sid not in seen:
        rows = db.execute(
            "SELECT role,display_kind,display_metadata FROM messages WHERE session_id=? "
            "AND display_kind='failed_turn' AND (? OR active=0)",
            (sid, bool(seen)),
        )
        if any(map(_refused, rows)):
            return True
        seen.add(sid)
        parent = db.execute(PARENT, (sid,)).fetchone()
        if not parent:
            break
        sid = parent[0]
    return False


# Copied from hermes-agent v0.23.1 agent/context_compressor.py:4280-4313; changes: part only.
def _blank(part: object) -> bool:
    if isinstance(part, str):
        return not part.strip()
    return (
        isinstance(part, dict)
        and part.get("type") in ("text", "input_text")
        and isinstance(part.get("text"), str)
        and not part["text"].strip()
    )


# Copied from hermes-agent v0.23.1 hermes_state_messages.py:164-170; changes: inline JSON prefix.
# Copied from hermes-agent v0.23.1 agent/context_compressor.py:4206-4219; changes: boolean summary.
# Copied from hermes-agent v0.23.1 agent/context_compressor.py:4235-4257; changes: markers only.
# Copied from hermes-agent v0.23.1 agent/context_compressor.py:1351-1365; changes: inline checks.
# Copied from hermes-agent v0.23.1 agent/context_compressor.py:4274-4313,4590-4598,5572-5577,
# 5619-5670; changes: collapse non-summary projection to a boolean classification.
# Copied from hermes-agent v0.23.1 agent/prompt_builder.py:583-583; changes: inline steer kind.
def _head(row: Row) -> bool | None:
    """None vetoes the entire repair; False hides just the synthetic head."""
    if row["role"] != "user" or row["_compressed_summary"]:
        return None
    content = row["content"]
    if isinstance(content, str) and content.startswith("\x00json:"):
        content = _json(content[6:], content)
    if isinstance(content, list):
        parts = (p.get("text") if isinstance(p, dict) else p for p in content)
        text = "\n".join(p for p in parts if isinstance(p, str) and p)
        blank = all(map(_blank, content))
    else:
        text = str(content) if content is not None else ""
        blank = content is None or _blank(content)
    if text.split(MERGED, 1)[-1].lstrip().startswith(SUMMARIES):
        return None
    return (
        not blank
        and row["display_kind"] in ("", None, "steer")
        and text.strip() not in INTERNAL
        and not text.strip().startswith(PREFIXES)
    )


# Copied from hermes-agent v0.23.1 hermes_state_legacy_refusal.py:139-178; changes: return rows.
def _tail(rows: list[Row]) -> list[tuple[bool, list[Row]]]:
    last = max(
        (i for i, r in enumerate(rows) if r["display_kind"] == "failed_turn" or _answer(r)), default=-1
    )
    if last < 0 or not _refused(rows[last]):
        return []
    start = 1 + max((i for i, r in enumerate(rows[:last]) if _answer(r)), default=-1)
    if not start and any(r["role"] == "tool" for r in rows[:last]):
        return []
    turns = []
    for i in range(start, last + 1):
        if rows[i]["display_kind"] != "failed_turn":
            continue
        if _refused(rows[i]):
            shown = _head(rows[start])
            if shown is None:
                return []
            turns.append((shown, rows[start : i + 1]))
        elif turns:
            return []
        start = i + 1
    return turns


# Copied from hermes-agent v0.23.1 hermes_state_messages.py:93-110; changes: fixed scalar=1.
def _calls(raw: object) -> int:
    parsed = _json(raw)
    return len(parsed) if isinstance(parsed, list) else int(bool(parsed))


# Copied from hermes-agent v0.23.1 hermes_state_compression.py:685-709 and
# hermes_state_messages.py:1909-1928; changes: Row access, include_reset always true.
# Copied from hermes-agent v0.23.1 hermes_state_compression.py:685-709; changes: inline fork guard.
def _lease_key(db: Connection, sid: str) -> str:
    if not sid:
        return sid
    sql = "SELECT id,parent_session_id,source,model_config,end_reason FROM sessions WHERE id=?"
    current = db.execute(sql, (sid,)).fetchone()
    seen = {sid}
    while current:
        parent_id = current["parent_session_id"]
        if not parent_id or parent_id in seen or current["source"] == "tool":
            break
        cfg = _json(current["model_config"])
        if isinstance(cfg, dict) and any(
            cfg.get(key) == parent_id for key in ("_branched_from", "_delegate_from", "_reset_from")
        ):
            break
        parent = db.execute(sql, (parent_id,)).fetchone()
        if parent is None or parent["end_reason"] != "compression":
            break
        seen.add(parent_id)
        current = parent
    return str(current["id"] or sid) if current else sid


# Copied from hermes-agent v0.23.1 hermes_state_messages.py:56-57,118-121,239-269 and
# hermes_state_common.py:355-360; changes: stopped holders always stale; no renewal or live contention.
# Copied from hermes-agent v0.23.1 hermes_state_messages.py:239-269; changes: staged adaptation (see above).
def _reclaim_guards(db: Connection, sid: str) -> None:
    lock = db.execute("SELECT holder FROM compression_locks WHERE session_id=?", (sid,)).fetchone()
    if lock is not None:
        db.execute("DELETE FROM compression_locks WHERE session_id=? AND holder=?", (sid, lock[0]))
    key = _lease_key(db, sid)
    lease = db.execute("SELECT holder FROM session_turn_leases WHERE conversation_id=?", (key,)).fetchone()
    if lease is not None:
        db.execute("DELETE FROM session_turn_leases WHERE conversation_id=? AND holder=?", (key, lease[0]))
    # The release rechecks the compression boundary after guard deletion.
    ended = db.execute("SELECT ended_at,end_reason FROM sessions WHERE id=?", (sid,)).fetchone()
    if ended is not None and ended[0] is not None and ended[1] == "compression":
        raise ValueError("session closed by compression during guard reclamation")


# Copied from hermes-agent v0.23.1 hermes_state_legacy_refusal.py:181-216 and
# hermes_state_messages.py:173-205,1830-1834; changes: stopped-holder guard, prevalidate integer
# IDs and verify deactivation via RETURNING; inline metadata codec and counters.
# Copied from hermes-agent v0.23.1 hermes_state_legacy_refusal.py:181-216; changes: staged guard.
def _repair(db: Connection, sid: str) -> None:
    session = db.execute("SELECT end_reason FROM sessions WHERE id=?", (sid,)).fetchone()
    if not session or session[0] == "compression" or _compacted(db, sid):
        return
    rows = db.execute(
        "SELECT id,role,content,tool_calls,display_kind,display_metadata,_compressed_summary "
        "FROM messages WHERE session_id=? AND active=1 AND role NOT IN ('session_meta','system') "
        "ORDER BY id",
        (sid,),
    ).fetchall()
    turns = _tail(rows)
    if not turns:
        return
    _reclaim_guards(db, sid)
    for shown, turn in turns:
        ids = [int(r["id"]) for r in turn]
        if any(str(i) != str(r["id"]) for i, r in zip(ids, turn, strict=True)):
            raise ValueError("noncanonical message id")
        marks = ",".join("?" for _ in ids)
        updated = db.execute(
            f"UPDATE messages SET active=0 WHERE id IN ({marks}) RETURNING id", ids
        ).fetchall()
        if len(set(ids)) != len(ids) or sorted(int(r[0]) for r in updated) != sorted(ids):
            raise ValueError("ambiguous message id")
        if shown:
            head = db.execute("SELECT display_metadata FROM messages WHERE id=?", (ids[0],)).fetchone()
            data = _metadata(head[0])
            data["content_refused"] = {"notice": NOTICE}
            db.execute(
                "UPDATE messages SET compacted=1,display_kind='content_refused',"
                "display_metadata=? WHERE id=?",
                (json.dumps(data), ids[0]),
            )
    active = db.execute("SELECT tool_calls FROM messages WHERE session_id=? AND active=1", (sid,)).fetchall()
    db.execute(
        "UPDATE sessions SET message_count=?,tool_call_count=?,rewind_count=coalesce(rewind_count,0)+1 "
        "WHERE id=?",
        (len(active), sum(_calls(r[0]) for r in active), sid),
    )


# Copied from hermes-agent v0.23.1 hermes_state_legacy_refusal.py:252-299; changes: drain per page; S01.
def _drain(db: Connection, state: State) -> None:
    queue = _queue(db)
    workers = state.extra.uncertain_workers
    blocked = set(workers()) if workers else set()
    cursor = meta(db, CURSOR) or ""
    complete = meta(db, SCANNED) is not None
    scanned = 0
    total = state.weight
    while True:
        if not complete:
            page = db.execute(DISCOVER, (cursor,)).fetchall()
            queue.extend(sid for sid, boundary in page if boundary and CODE in boundary)
            scanned += len(page)
            if total:
                state.progress(min(scanned, total), total)
            complete = len(page) < 250
            if page:
                if page[-1][0] <= cursor:
                    raise ValueError("stalled refusal cursor")
                cursor = page[-1][0]
        kept = []
        for sid in dict.fromkeys(queue):
            if sid in blocked:
                kept.append(sid)
                continue
            with sqlitex.savepoint(db):
                _repair(db, sid)
        with sqlitex.savepoint(db):
            if complete and not kept:
                put(db, DONE, "1")
                clear(db, CURSOR, SCANNED, QUEUE)
                return
            put(db, CURSOR, cursor)
            if complete:
                put(db, SCANNED, "1")
            put(db, QUEUE, json.dumps(kept))
        if complete:
            return
        queue = kept


# Copied from hermes-agent v0.23.1 hermes_state_legacy_refusal.py:304-311; changes: scoped damage report.
def run(db: Connection, state: State) -> None:
    if not pending(db, state):
        return
    old = db.row_factory
    db.row_factory = Row
    try:
        _drain(db, state)
    except Exception as error:
        state.hold(
            "S09", f"Legacy refusal scan incomplete: invalid queue or message ({type(error).__name__})."
        )
    finally:
        db.row_factory = old

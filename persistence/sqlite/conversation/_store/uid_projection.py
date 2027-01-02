"""One message per ``message_uid``: the display projection every transcript read shares (#155151).

A message's identity is its ``message_uid`` within a session. In-place compaction re-inserts the carried tail
under the same uid; writers that predate the identity carry stored those copies with a fresh timestamp and their
own display slot. Content is never used to match copies. The projection, per session:

- each uid is shown ONCE, in the slot of its earliest display-visible occurrence, with the earliest timestamp
  among its occurrences;
- the row shown (its content and the actionable row id) is the live row when there is one, else the earliest
  archived row (after applying the established tool-result display policy);
- a uid with MORE THAN ONE live row shows every live row: that is a writer bug and stays visible;
- rows without a uid are never folded, and sessions are never folded together (a compression child against its
  parent is lineage policy).

Summary carriers, re-stated in-flight requests and model-only rows keep their own rules: they are not occurrences
here. :func:`uid_admit_sql` (which rows take a slot) and :func:`resolve_uid_rows` (which row and timestamp a slot
shows) are the SQL reads' half; :class:`UidGroups` is the in-memory half; both are built on :func:`choose`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional

from session_rules.turns import INFLIGHT_TASK_RESTATEMENT, MODEL_ONLY_DISPLAY_METADATA_KEY, _INFLIGHT_TASK_REPLAY_HEADER
from persistence.sqlite._state.packed_rows import fetch_rows
from persistence.sqlite._schema_ddl import _sql_json_extract
from persistence.sqlite.conversation._store.compaction_display import legacy_copy_filter, not_a_later_copy_sql

from persistence.sqlite.conversation._store.uid_rows import UID_INDEX, uid_source

# The re-statement frame's ASCII lead (a JSON-encoded parts list stores its em dash as ``\u2014``).
_FRAME_LEAD = _INFLIGHT_TASK_REPLAY_HEADER.split(" \u2014", 1)[0]
_FRAME_SCAN = len(_INFLIGHT_TASK_REPLAY_HEADER) + 200


@dataclass
class Group:
    """Every display-visible occurrence of one uid in one session."""

    first_id: int
    min_ts: Any = None
    live_ids: set[int] = field(default_factory=set)
    count: int = 0

    def add(self, row_id: int, ts: Any, active: bool) -> None:
        self.count += 1
        self.first_id = min(self.first_id, row_id)
        if ts is not None and (self.min_ts is None or ts < self.min_ts):
            self.min_ts = ts
        if active:
            self.live_ids.add(row_id)


def choose(group: Group, row_id: int) -> tuple[bool, Optional[int]]:
    """The rule, for occurrence *row_id* of *group*: ``(takes a slot, id of the row the slot shows)``."""
    if len(group.live_ids) > 1:
        return row_id in group.live_ids, row_id
    if row_id != group.first_id:
        return False, None
    shown = next(iter(group.live_ids), group.first_id)
    return True, shown


def _is_model_only(metadata: Any) -> bool:
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except ValueError:
            return False
    return isinstance(metadata, dict) and bool(metadata.get(MODEL_ONLY_DISPLAY_METADATA_KEY))


def is_occurrence(row: Any, *, has_compacted: Optional[bool] = None, has_uid: Optional[bool] = None) -> bool:
    """Whether *row* is a display-visible occurrence of its uid (the Python twin of :func:`_occurrence_sql`).

    *has_compacted*/*has_uid* state whether every row of a bulk read carries those columns, so a caller over
    many rows checks them once instead of per row; None checks the row itself."""
    if has_compacted is None or has_uid is None:
        keys = row.keys()
        if has_compacted is None:
            has_compacted = "compacted" in keys
        if has_uid is None:
            has_uid = "message_uid" in keys
    if not (row["active"] or (has_compacted and row["compacted"])):
        return False  # a removed row (rewound, or replaced) is no occurrence: read without its body
    uid = row["message_uid"] if has_uid else None
    if not uid or row["_compressed_summary"]:
        return False
    metadata, content = row["display_metadata"], row["content"]
    if isinstance(metadata, str):
        # A stored JSON string holding the key's text is the only way it can decode to that key.
        if INFLIGHT_TASK_RESTATEMENT in metadata or (
                MODEL_ONLY_DISPLAY_METADATA_KEY in metadata and _is_model_only(metadata)):
            return False
    elif isinstance(metadata, dict) and metadata.get(MODEL_ONLY_DISPLAY_METADATA_KEY):
        return False
    return not (isinstance(content, str) and _FRAME_LEAD in content[:_FRAME_SCAN])


class UidGroups:
    """The in-memory projection over display-set *rows* (any lineage, grouped per session)."""

    def __init__(self, rows: Iterable[Any], skip: Iterable[int] = ()) -> None:
        skipped = set(skip)
        self.groups: dict[tuple[Any, str], Group] = {}
        self.by_id: dict[int, Any] = {}
        self.slots: dict[tuple[Any, ...], Group] = {}
        self.occurrences: set[int] = set()
        self.shared_timestamps: set[Any] = set()
        self._has_sid = False
        self._has_display_order = False
        rows_list = rows if isinstance(rows, list) else list(rows)
        if rows_list:
            first_keys = set(rows_list[0].keys())
            has_compacted = "compacted" in first_keys
            has_uid = "message_uid" in first_keys
            has_sid = self._has_sid = "session_id" in first_keys
            self._has_display_order = "display_order" in first_keys
            ts_first_sid: dict[Any, Any] = {}
            shared_ts = self.shared_timestamps
            occ_add = self.occurrences.add
            groups = self.groups
            for row in rows_list:
                rid = row["id"]
                if rid in skipped or not is_occurrence(row, has_compacted=has_compacted, has_uid=has_uid):
                    continue
                occ_add(rid)
                sid = row["session_id"] if has_sid else None
                key = (sid, row["message_uid"])
                group = groups.get(key)
                ts = row["timestamp"]
                if group is None:
                    group = groups[key] = Group(first_id=rid)
                group.add(rid, ts, bool(row["active"]))
                if has_sid:
                    prev_sid = ts_first_sid.get(ts)
                    if prev_sid is None:
                        ts_first_sid[ts] = sid
                    elif prev_sid != sid:
                        shared_ts.add(ts)
        self.lineage = len({sid for sid, _uid in self.groups}) > 1
        self.legacy_slots: dict[int, int] = {}
        self.handoffs: dict[tuple[Any, ...], list[tuple[Any, ...]]] = {}
        self.consumed: dict[tuple[Any, ...], int] = {}

    def handoff(self, row, slot, identity):
        """A rotation can replay a prior segment's tail. Consume each such slot only
        once per segment; equal occurrences within a segment never alias each other."""
        sid = row["session_id"]
        slots = self.handoffs.setdefault(identity, [])
        index = self.consumed.get((sid, identity), 0)
        self.consumed[sid, identity] = index + 1
        if index == len(slots):
            slots.append(slot)
        return slots[index]

    @staticmethod
    def key(row: Any) -> tuple[Any, str]:
        return (row["session_id"] if "session_id" in row.keys() else None), row["message_uid"]

    def slot(self, row: Any, members: Optional[dict]) -> Optional[tuple[Any, ...]]:
        """None skips an extra occurrence. An empty tuple delegates to the lineage/carrier fold."""
        # A verified legacy copy is a display link even before UID backfill.
        if not row["active"] and self._has_display_order and (row["display_order"] or 0) > row["id"]:
            self.legacy_slots.setdefault(row["display_order"], row["id"])
            return None
        uid = row["message_uid"]
        if not uid:
            return ("row", row["id"])
        if row["id"] not in self.occurrences:
            return ()
        gk = (row["session_id"] if self._has_sid else None, uid)
        group = self.groups[gk]
        if group.count == 1:
            return ("uid", *gk)
        key = ("uid", *gk)
        self.by_id[row["id"]] = row
        takes, _shown = choose(group, row["id"])
        if not takes:
            if members is not None:
                members.setdefault(key, []).append(row["id"])
            return None
        if len(group.live_ids) > 1:
            return ("uid-live", row["id"])
        self.slots[key] = group
        return key

    def shown(self, key: tuple[Any, ...], current: Any) -> Any:
        """A summary carrier can own an archived slot. Otherwise use the chosen occurrence."""
        group = self.slots.get(key)
        if group is None:
            return current
        _takes, shown_id = choose(group, group.first_id)
        row = self.by_id.get(shown_id, current) if group.live_ids or not current["active"] else current
        return with_timestamp(row, group.min_ts)


def with_timestamp(row: Any, ts: Any) -> Any:
    if ts is None or row["timestamp"] == ts:
        return row
    shown = dict(row)
    shown["timestamp"] = ts
    return shown


# --- SQL ---------------------------------------------------------------------------------------------------------

def _occurrence_sql(alias: str) -> str:
    """SQL twin of :func:`is_occurrence` for *alias*."""
    return (f"{alias}.message_uid IS NOT NULL AND {alias}.message_uid != '' AND {alias}._compressed_summary = 0 "
            f"AND ({alias}.active = 1 OR {alias}.compacted = 1) "
            f"AND COALESCE({_sql_json_extract(alias + '.display_metadata', '$.' + MODEL_ONLY_DISPLAY_METADATA_KEY)}, 0) = 0 "
            f"AND instr(COALESCE({alias}.display_metadata, ''), '{INFLIGHT_TASK_RESTATEMENT}') = 0 "
            f"AND (typeof({alias}.content) != 'text' OR instr(substr({alias}.content, 1, {_FRAME_SCAN}), "
            f"'{_FRAME_LEAD}') = 0)")


UID_INDEX_SQL = f"CREATE INDEX IF NOT EXISTS {UID_INDEX} ON messages(session_id, message_uid) WHERE message_uid IS NOT NULL"


def create_uid_index_if_empty(cursor) -> bool:
    """A fresh schema needs no backfill. Never index existing history during launch. True on a fresh schema."""
    if cursor.execute("SELECT 1 FROM messages LIMIT 1").fetchone() is not None:
        return False
    cursor.execute(UID_INDEX_SQL)
    return True


def slot_sql(alias: str) -> str:
    """Old triggers sometimes borrowed an unrelated uid's slot. Recover the row's own
    position without mutating a read-only DB. Explicit summary/steer carriers keep their slots.
    The first occurrence is selected by uid_admit_sql before paging, not by payload hash.
    """
    # A forward link is written only after verifying an exact legacy replay.
    # Its entire group paints at the first archive's id, regardless of UID backfill.
    first = (f"SELECT MIN(link.id) FROM messages link INDEXED BY idx_messages_display_page "
             f"WHERE link.session_id = {alias}.session_id AND link.display_order = {alias}.display_order "
             "AND (link.active = 1 OR link.compacted = 1) AND link.active = 0 AND link.id < link.display_order")
    return (f"CASE WHEN {alias}.display_order >= {alias}.id THEN COALESCE(({first}), {alias}.id) "
            f"WHEN {alias}.display_order IS NULL OR COALESCE({alias}.message_uid, '') = '' THEN {alias}.id "
            f"WHEN NOT EXISTS (SELECT 1 FROM messages owner WHERE owner.id = {alias}.display_order "
            f"AND owner.session_id = {alias}.session_id AND (owner.active = 1 OR owner.compacted = 1)) THEN {alias}.id "
            f"WHEN {alias}.message_uid IS NOT NULL "
            f"AND {alias}._compressed_summary = 0 AND {alias}.display_kind IS NOT 'steer' "
            f"AND EXISTS (SELECT 1 FROM messages anchor WHERE anchor.id = {alias}.display_order "
            f"AND anchor.session_id = {alias}.session_id AND anchor.message_uid IS NOT NULL "
            f"AND (anchor.message_uid != {alias}.message_uid OR {alias}.active)) "
            f"AND {_occurrence_sql(alias)} THEN {alias}.id ELSE {alias}.display_order END")


def _absorbed_uids_sql(alias: str) -> str:
    """Join term and condition: one row per uid (``named.value``) the merged *alias* row absorbed. A damaged
    list names nothing, as :func:`identity._uid_list` reads it."""
    column = f"{alias}.absorbed_message_uids"
    uids = f"CASE WHEN json_valid({column}) THEN CASE json_type({column}) WHEN 'array' THEN {column} END END"
    return f"json_each({uids}) AS named WHERE {column} IS NOT NULL AND named.type = 'text' AND named.value != ''"


def _not_taken_back_sql(conn, alias: str, *, sid: str, by_uid: Optional[str]) -> str:
    """Hide the archived copies of a message whose newest copy a rewind or ``/retry`` removed: the paged twin
    of ``_dedupe_display_generations(drop_removed=True)``, by ``message_uid`` only. A row stands for its own uid
    and for each uid it absorbed (an older read-only schema has no such column), so removing a merged row takes
    back its parts too, and a later visible row naming the uid keeps the message.

    The taken-back uids are ONE set per statement, read once from the session's inactive rows, never a scan per
    archived row. With a uid lookup (*by_uid*, a :func:`uid_source`) only a uid that has an archived copy counts,
    so the visible rows that may still name one are read only past the first such removal, and not at all without one."""
    merges = conn.execute("SELECT 1 FROM pragma_table_info('messages') WHERE name = 'absorbed_message_uids'").fetchone()
    names = "SELECT r.message_uid AS uid, r.id AS id FROM removed AS r WHERE r.message_uid != ''"
    standing = (f"SELECT v.message_uid FROM gone {'CROSS JOIN ' + by_uid.format('v') if by_uid else 'JOIN messages AS v'} "
                f"WHERE v.session_id = {sid} AND v.message_uid IS NOT NULL AND v.message_uid = gone.uid AND (v.active = 1 OR v.compacted = 1) "
                "AND v.id > gone.last")
    if merges is not None:
        names += f" UNION ALL SELECT named.value, r.id FROM removed AS r JOIN {_absorbed_uids_sql('r')}"
        standing += (f" UNION ALL SELECT held.uid FROM (SELECT named.value AS uid, MAX(v.id) AS last FROM messages AS v "
                     f"JOIN {_absorbed_uids_sql('v')} AND v.session_id = {sid} AND v.id > (SELECT MIN(last) FROM gone) "
                     "AND (v.active = 1 OR v.compacted = 1) GROUP BY named.value) AS held "
                     "JOIN gone ON gone.uid = held.uid WHERE held.last > gone.last")
    archived = "" if not by_uid else (
        f" WHERE EXISTS (SELECT 1 FROM {by_uid.format('a')} WHERE a.session_id = {sid} AND a.message_uid IS NOT NULL "
        "AND a.message_uid = named.uid AND a.active = 0 AND a.compacted = 1)")
    return (f" AND NOT ({alias}.active = 0 AND COALESCE({alias}.message_uid, '') != '' AND {alias}.message_uid IN ("
            f"WITH removed AS MATERIALIZED (SELECT id, message_uid{', absorbed_message_uids' if merges is not None else ''} "
            f"FROM messages WHERE session_id = {sid} AND active = 0 AND compacted = 0), "
            f"gone AS MATERIALIZED (SELECT named.uid, MAX(named.id) AS last FROM ({names}) AS named{archived} GROUP BY named.uid) "
            f"SELECT uid FROM gone WHERE uid NOT IN ({standing})))")


def uid_admit_sql(conn, alias: str, *, sid: str = "?1", users_only: bool = False, indexed: bool = True) -> str:
    """Filter keeping the *alias* rows that take a display slot under :func:`choose`, less a message the user
    took back (:func:`_not_taken_back_sql`).

    With a :func:`uid_source` each check is an indexed lookup of the row's own uid, so a page costs
    what its rows cost. Without it (an old database opened read-only, or before the history walk is done) a
    correlated lookup would scan the session per row; the bound session parameter *sid* selects one grouped pass over the
    session, computed once per statement."""
    def eligible(name):
        return _occurrence_sql(name) + not_a_later_copy_sql(name, users_only=users_only, indexed=indexed)

    by_uid = uid_source(conn)
    kept = _not_taken_back_sql(conn, alias, sid=sid, by_uid=by_uid)
    if by_uid:
        same = (f"f.session_id = {alias}.session_id AND f.message_uid IS NOT NULL "
                f"AND f.message_uid = {alias}.message_uid AND {eligible('f')}")
        lives = f"(SELECT COUNT(*) FROM {by_uid.format('f')} WHERE {same} AND f.active = 1)"
        first = f"(SELECT MIN(f.id) FROM {by_uid.format('f')} WHERE {same})"
        return (f" AND (NOT ({_occurrence_sql(alias)}) OR CASE WHEN {lives} > 1 THEN {alias}.active = 1 "
                f"ELSE {alias}.id = {first} END){kept}")
    grouped = (f"SELECT f.id FROM messages AS f JOIN (SELECT g.message_uid AS uid, MIN(g.id) AS first, "
               f"SUM(g.active) AS lives FROM messages AS g WHERE g.session_id = {sid} AND {eligible('g')} "
               f"GROUP BY g.message_uid) AS grp ON f.message_uid = grp.uid "
               f"WHERE f.session_id = {sid} AND {_occurrence_sql('f')} "
               f"AND ((grp.lives > 1 AND f.active = 1) OR (grp.lives <= 1 AND f.id = grp.first))")
    return f" AND (NOT ({_occurrence_sql(alias)}) OR {alias}.id IN ({grouped})){kept}"


def search_timestamp_sql(conn) -> tuple[str, str]:
    """Projected timestamp and optional join, evaluated before sorting and LIMIT.

    With a uid lookup only visit the hit's siblings. On an older store materialize
    one aggregate per session/UID rather than re-scanning history for each hit.
    """
    by_uid = None if conn is None else uid_source(conn)
    if by_uid:
        stamp = (f"(SELECT CASE WHEN SUM(f.active) <= 1 THEN MIN(f.timestamp) END FROM {by_uid.format('f')} "
                 "WHERE f.session_id = m.session_id AND f.message_uid = m.message_uid "
                 f"AND {_occurrence_sql('f')}{not_a_later_copy_sql('f')})")
        join = ""
    else:
        stamp = "clocks.earliest"
        join = (" LEFT JOIN (SELECT f.session_id, f.message_uid, MIN(f.timestamp) AS earliest FROM messages f "
                f"WHERE {_occurrence_sql('f')}{not_a_later_copy_sql('f')} "
                "GROUP BY f.session_id, f.message_uid HAVING SUM(f.active) <= 1) clocks "
                "ON clocks.session_id = m.session_id AND clocks.message_uid = m.message_uid")
    return f"CASE WHEN {_occurrence_sql('m')} THEN COALESCE({stamp}, m.timestamp) ELSE m.timestamp END", join


# Compaction can leave several unchanged copies of one message outside the live context: hidden originals, archived
# copies or both. An archive-scoped search keeps one, the earliest archived copy or else the earliest hidden one.
# If m is searchable, so is the copy that beats it: an archived copy always is, and hidden copies with equal content
# share the rewritten copy that made m searchable.
# Takes a :func:`uid_source`; ``+active`` keeps the planner on it: the (session, active) index would rescan the session
# for every match.
_ONE_LEFT_COPY_SQL = (
    "NOT EXISTS (SELECT 1 FROM {} WHERE kept.session_id = m.session_id AND kept.message_uid = m.message_uid "
    "AND m.message_uid <> '' AND kept.id <> m.id AND (kept.id < m.id OR m.compacted = 0) "
    "AND +kept.active = 0 AND (kept.compacted > m.compacted OR (kept.compacted = m.compacted AND kept.id < m.id)) "
    "AND kept.content IS m.content AND kept.tool_calls IS m.tool_calls AND kept.tool_name IS m.tool_name "
    "AND COALESCE(kept.display_kind, '') <> 'hidden')")


def search_representative_sql(conn, *, left_live: bool = False) -> str:
    """Apply the display choice *before* matching words. In particular, when an edit
    was archived again, only its first archived version is still on the page. Without
    a uid lookup a single grouped pass replaces a correlated scan per matching row.
    ``left_live``: the choice for an archive-scoped search. Without a lookup it keeps every copy.
    """
    by_uid = None if conn is None else uid_source(conn)
    if left_live:
        return _ONE_LEFT_COPY_SQL.format(by_uid.format("kept")) if by_uid else "1"
    if by_uid:
        first = (f"m.id = (SELECT MIN(f.id) FROM {by_uid.format('f')} WHERE f.session_id = m.session_id "
                 f"AND f.message_uid = m.message_uid AND {_occurrence_sql('f')}{not_a_later_copy_sql('f')})")
    else:
        first = (f"m.id IN (SELECT MIN(f.id) FROM messages f WHERE {_occurrence_sql('f')}{not_a_later_copy_sql('f')} "
                 "GROUP BY f.session_id, f.message_uid)")
    live = ("SELECT 1 FROM messages f WHERE f.session_id = m.session_id AND f.message_uid = m.message_uid "
            f"AND f.active = 1 AND {_occurrence_sql('f')}{not_a_later_copy_sql('f')}")
    return (f"COALESCE({_sql_json_extract('m.display_metadata', '$.' + MODEL_ONLY_DISPLAY_METADATA_KEY)}, 0) = 0 AND "
            f"(m.active = 1 OR COALESCE(m.display_order, m.id) <= m.id) AND "
            f"(m.active = 1 OR NOT ({_occurrence_sql('m')}) OR ({first} AND NOT EXISTS ({live})))"
            f"{not_a_later_copy_sql('m')}")


def shown_id_sql(id_expr: str, *, users_only: bool = False, indexed: bool = True) -> str:
    """SQL expression: the id of the row the slot of row *id_expr* shows under :func:`choose` (its uid's one live
    row, unless the uid has no or several live rows). Only live rows are
    looked up, through ``idx_messages_session_uid``, so it stays bounded with or without the newer index."""
    live = ("FROM messages AS f WHERE f.session_id = c.session_id AND f.message_uid = c.message_uid "
            f"AND f.active = 1 AND {_occurrence_sql('f')}{not_a_later_copy_sql('f', users_only=users_only, indexed=indexed)}")
    return (f"COALESCE((SELECT CASE WHEN (SELECT COUNT(*) {live}) = 1 THEN (SELECT f.id {live}) END "
            f"FROM messages AS c WHERE c.id = {id_expr} AND {_occurrence_sql('c')}), {id_expr})")


def _groups_of(conn, session_id: str, uids: list[str], *, indexed: bool = True,
               users_only: bool = False) -> dict[str, Group]:
    """Each uid's occurrences in *session_id*: one grouped read (indexed, else one pass over the session)."""
    if not uids:
        return {}
    groups: dict[str, Group] = {}
    source = (uid_source(conn) or "messages AS {0}").format("f")
    for uid, row_id, ts, active in fetch_rows(
            conn, f"SELECT f.message_uid, f.id, f.timestamp, f.active FROM {source} "
            f"WHERE f.session_id = ? AND f.message_uid IN (SELECT value FROM json_each(?)) "
            f"AND {_occurrence_sql('f')}{not_a_later_copy_sql('f', indexed=indexed, users_only=users_only)}", (session_id, json.dumps(uids))):
        if uid not in groups:
            groups[uid] = Group(first_id=row_id)
        groups[uid].add(row_id, ts, bool(active))
    return groups


def active_ids_in_display_order(conn, session_id: str) -> list[int]:
    """Place live copies at their first visible occurrence without materializing the archived transcript."""
    rows = conn.execute(
        f"SELECT id, message_uid, {slot_sql('messages')} FROM messages WHERE session_id = ? AND active = 1",
        (session_id,)).fetchall()
    groups = _groups_of(conn, session_id, [uid for _, uid, _ in rows if uid])
    positions = {}
    for row_id, uid, slot in rows:
        group = groups.get(uid)
        positions[row_id] = group.first_id if group and group.live_ids == {row_id} else slot
    return sorted(positions, key=lambda row_id: (positions[row_id], row_id))


def with_earliest_timestamps(conn, session_id: str, rows: list[Any], *, users_only: bool = False) -> list[Any]:
    """*rows* (rows a slot shows, by ``id``) at their uid's earliest timestamp; several live rows keep theirs."""
    groups = _groups_of(conn, session_id, [row["message_uid"] for row in rows if is_occurrence(row)], users_only=users_only)
    out = []
    for row in rows:
        group = groups.get(row["message_uid"]) if is_occurrence(row) else None
        out.append(with_timestamp(row, group.min_ts) if group is not None and len(group.live_ids) <= 1 else row)
    return out


def resolve_uid_rows(conn, session_id: str, rows: list[Any], refetch: Callable[[list[int]], dict[int, Any]],
                     *, indexed: bool = True) -> list[Any]:
    """*rows* (slot rows a SQL read admitted with :func:`uid_admit_sql`) as :func:`choose` shows them: each
    slot's row swapped for its uid's live row, at the uid's earliest timestamp. *refetch* reads rows by id in
    the caller's column shape. One grouped read over the page's uids."""
    uids = sorted({row["message_uid"] for row in rows if is_occurrence(row)})
    if not uids:
        return rows
    groups = _groups_of(conn, session_id, uids, indexed=indexed)
    picks = {}
    for row in rows:
        group = groups.get(row["message_uid"]) if is_occurrence(row) else None
        if group is not None:
            picks[row["id"]] = (group, choose(group, row["id"])[1] or row["id"])
    by_id = {row["id"]: row for row in rows}
    by_id.update(refetch(sorted({shown for _g, shown in picks.values()} - by_id.keys())))
    out = []
    for row in rows:
        if row["id"] not in picks:
            out.append(row)
            continue
        group, shown = picks[row["id"]]
        target = by_id.get(shown, row)
        if target is not row and "display_order" in row.keys():
            target = dict(target, display_order=row["display_order"])
        out.append(with_timestamp(target, group.min_ts) if len(group.live_ids) <= 1 else target)
    return out


def recall_visible_sql(conn, sid: str = "?1") -> str:
    """The rows recall may show (alias ``m``): live ones, and those whose message's newest stored copy is not undone.
    That keeps originals compaction retired, and hides every copy of an undone message, archived ones included.

    Without a uid lookup the per-row check would rescan the session, so the undone uids of session *sid* are read
    once per statement. A store older than message uids only has the row flags."""
    if not legacy_copy_filter(conn):
        return "(m.active = 1 OR m.compacted = 1)"
    if by_uid := uid_source(conn):
        kept = (f"(SELECT copy.active = 1 OR copy.compacted = 1 FROM {by_uid.format('copy')} WHERE copy.session_id = m.session_id "
                "AND copy.message_uid IS NOT NULL AND copy.message_uid = m.message_uid ORDER BY copy.id DESC LIMIT 1)")
    else:
        kept = (f"m.message_uid NOT IN (SELECT message_uid FROM messages WHERE session_id = {sid} AND message_uid != '' GROUP BY message_uid "
                "HAVING MAX(id) = MAX(CASE WHEN active = 0 AND compacted = 0 THEN id END))")
    return f"(m.active = 1 OR CASE WHEN COALESCE(m.message_uid, '') = '' THEN m.compacted = 1 ELSE {kept} END)"

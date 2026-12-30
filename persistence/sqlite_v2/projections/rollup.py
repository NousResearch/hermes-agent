"""The current-state rollup of projections.db: one session's exact totals, list previews, the fold and reconciliation.

Totals (DESIGN.md section 4): ``read_session_totals`` reads the session's ``session_rollup`` row and the tails of
its log and usage ledger past the row's own ``(head_seq, usage_through)`` watermarks in one statement (``p3.totals``).
With no retracting entry in the log tail and no ``absolute`` usage entry in the usage tail that statement is the answer
(``p3.fast``). A log tail holding a cover (``compaction``, ``prune``, ``rewind``) or an edit that rewrites or recounts
parts (``prune_rewrite``, ``recount``) corrects the counts by the smaller of two walks over uncovered seq ranges
(``p3.retract``): the live walk counts every uncovered range afresh, the delta walk subtracts the newly covered part of
the row's region and adds the uncovered tail (a rewriting edit in the tail takes the live walk). A missing row walks the
whole session, and an ``absolute`` usage entry in the tail sums the session's usage ledger afresh. Nothing here is
maintained on the turn path; callers drain the holder's usage buffer before reading totals.

The counts are those of the ledgers: ``message_count`` is the ``message``/``observation``/``compaction`` entries no later
compaction, prune or rewind covers; ``tool_call_count`` the ``tool_call`` parts of those entries, read from an entry's
latest ``prune_rewrite`` edit when one replaced its parts. Usage: the latest ``absolute`` entry is the baseline, plus
every ``call`` entry after it (``aux`` and ``route`` entries never count); the billing fields are the latest call's,
and each cost label the latest call's that carried one. A cost stays None until a counted entry carried one (the row
stores 0 for both, so a folded 0 asks the ledger which it was).

Previews: the first shown user entry's first text part, cut to :data:`PREVIEW_CHARS` characters. The row keeps the seq of that
entry (``first_user_seq``) and a preview is read through it, so a redacted body is never served from the rollup.

The fold (``fold_now``, the job runner's, DESIGN.md section 1.8) reads one state.db snapshot, visits the sessions the
ledger deltas, activity stamps and new sessions since the last fold name, and writes each one's row at that snapshot's
watermarks to projections.db in transactions of at most :data:`FOLD_CHUNK` rows; the last one moves ``rollup_state``.
Each upsert moves a row forward only (``head_seq`` and ``usage_through`` never go back), and only for a session state.db
still holds with its log intact: the deleted-session guard reads state.db inside the projections.db write transaction,
which serializes with the delete path's post-commit purge, so a concurrent delete or transcript clear is never
resurrected. ``rollup_state``'s default-filter count and totals are those the session and usage repositories compute for
their default filters, as of the fold. Reconciliation (``reconcile_now``) recomputes every session in chunked snapshots,
counts the rows whose rollup plus tail disagreed (drift), rewrites every row and drops rows of sessions state.db no
longer holds.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Any, Iterable, Optional, Sequence

from session_rules.turns import _INFLIGHT_TASK_REPLAY_HEADER

from .. import sql_registry
from ..conversation._parts import DISPLAY_KIND_SLOT

__all__ = [
    "FOLD_CHUNK", "PREVIEW_CHARS", "RECONCILE_CHUNK", "SessionTotals", "fold_now", "read_batch_previews",
    "read_cache_tokens", "read_session_counts", "read_session_totals", "reconcile_now", "tail_entries",
]

logger = logging.getLogger("hermes_state")

# A request a compaction re-states opens with the replay frame the preview drops: read past it (main 8b0870f13a5).
PREVIEW_CHARS = 200 + len(_INFLIGHT_TASK_REPLAY_HEADER)
FOLD_CHUNK = 500
RECONCILE_CHUNK = 200

_MSG = "('message','observation','compaction')"
_COVERS = "('compaction','prune','rewind')"
_REWRITES = "('prune_rewrite','recount')"
_COVER_KINDS = frozenset({"compaction", "prune", "rewind"})
_REWRITE_OPS = frozenset({"prune_rewrite", "recount"})


@dataclass(frozen=True, slots=True)
class SessionTotals:
    """One session's exact counts and usage totals."""

    message_count: int = 0
    tool_call_count: int = 0
    api_call_count: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0
    estimated_cost_usd: Optional[float] = None
    actual_cost_usd: Optional[float] = None
    model: Optional[str] = None
    billing_provider: Optional[str] = None
    billing_base_url: Optional[str] = None
    billing_mode: Optional[str] = None
    cost_status: Optional[str] = None
    cost_source: Optional[str] = None
    pricing_version: Optional[str] = None


_SUMS = ("api_calls", "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens", "reasoning_tokens")
_CACHE_SUMS = ("cache_read_tokens", "cache_write_tokens")
_COSTS = ("estimated_cost_usd", "actual_cost_usd")
_LABELS = ("cost_status", "cost_source", "pricing_version")
_BILLING = ("model", "billing_provider", "billing_base_url", "billing_mode")

_ACCOUNTED = ("(x.input_tokens != 0 OR x.output_tokens != 0 OR x.cache_read_tokens != 0 OR x.cache_write_tokens != 0 "
              "OR x.reasoning_tokens != 0 OR x.api_calls != 0 "
              "OR COALESCE(x.estimated_cost_usd, 0.0) != 0.0 OR COALESCE(x.actual_cost_usd, 0.0) != 0.0)")

# ------------------------------------------------------------------ p3.totals: the row and both tails, one statement


def _carried(column: str) -> str:
    """Whether a counted entry up to the row's usage watermark established ``column``: evaluated only when the folded
    sum is 0 and the tail carried none (the row cannot tell a zero sum from no cost at all). Legacy initializes
    ``estimated_cost_usd`` to 0.0 on any counted entry; ``actual_cost_usd`` stays NULL until a counted entry carries
    one."""
    if column == "estimated_cost_usd":
        return f"""CASE WHEN r.session_id IS NULL OR u.{column} IS NOT NULL OR r.{column} != 0 THEN NULL ELSE EXISTS (
        SELECT 1 FROM usage e INDEXED BY usage_session
        WHERE e.session_id = ?1 AND e.id <= r.usage_through AND e.entry IN ('call','absolute')) END"""
    return f"""CASE WHEN r.session_id IS NULL OR u.{column} IS NOT NULL OR r.{column} != 0 THEN NULL ELSE EXISTS (
        SELECT 1 FROM usage e INDEXED BY usage_session
        WHERE e.session_id = ?1 AND e.id <= r.usage_through AND e.entry IN ('call','absolute')
          AND CASE WHEN e.{column} IS NULL THEN 0 ELSE e.id >= COALESCE(
              (SELECT MAX(b.id) FROM usage b INDEXED BY usage_session
               WHERE b.session_id = ?1 AND b.entry = 'absolute' AND b.id <= r.usage_through),
              0) END) END"""


def _route_col(column: str) -> str:
    """The session's sticky billing route column: the winning ``route`` or first-accounted-route entry ``w``, else the
    earliest accounted ``call``/``absolute`` entry at or after ``w`` that carried ``column``."""
    return f"""COALESCE(w.{column}, (SELECT x.{column} FROM usage x INDEXED BY usage_session
        WHERE x.session_id = ?1 AND x.id >= COALESCE(w.id, 0) AND x.entry IN ('call', 'absolute')
          AND {_ACCOUNTED} AND x.{column} IS NOT NULL ORDER BY x.id ASC LIMIT 1))"""


#: The winning route-setting usage entry: the newest ``route`` entry or first-accounted main-loop route (while prior
#: ``api_calls`` are still 0 and either model or provider differs from the existing session prefix + prior route).
_ROUTE_WINNER = f"""(SELECT x.id FROM usage x INDEXED BY usage_session
        WHERE x.session_id = ?1 AND (
            x.entry = 'route'
            OR (x.entry IN ('call', 'absolute') AND x.task = '' AND {_ACCOUNTED}
                AND x.model IS NOT NULL AND x.model != ''
                AND x.billing_provider IS NOT NULL AND x.billing_provider != ''
                AND NOT EXISTS (SELECT 1 FROM usage p INDEXED BY usage_session
                    WHERE p.session_id = ?1 AND p.id < x.id AND p.entry IN ('call', 'absolute') AND p.api_calls != 0)
                AND NOT (
                    COALESCE((SELECT r0.billing_provider FROM usage r0 INDEXED BY usage_session
                        WHERE r0.session_id = ?1 AND r0.id < x.id AND r0.entry = 'route'
                        ORDER BY r0.id DESC LIMIT 1), '') = x.billing_provider
                    AND COALESCE((SELECT p0.model FROM messages m0 INDEXED BY messages_edits
                        CROSS JOIN prefixes p0 ON p0.sha256 = m0.prefix_sha256
                        WHERE m0.session_id = ?1 AND m0.kind != 'message' AND m0.kind = 'prefix'
                        ORDER BY m0.seq DESC LIMIT 1), '') = x.model)))
        ORDER BY x.id DESC LIMIT 1)"""


#: The columns of ``p3.totals`` by name, in order; the fold's forms append :data:`_FOLD_COLUMNS`.
_TOTALS_COLUMNS: tuple[tuple[str, str], ...] = (
    ("present", "r.session_id IS NOT NULL"),
    ("head_seq", "r.head_seq"),
    ("usage_through", "r.usage_through"),
    ("live_count", "r.live_count"),
    ("tool_call_count", "r.tool_call_count"),
    *((f"r_{c}", f"r.{c}") for c in (*_SUMS, *_COSTS, *_LABELS)),
    ("t_count", "t.n"),
    ("t_calls", "t.calls"),
    ("t_last_at", "t.at"),
    ("t_head", "t.hs"),
    ("t_retract", "t.rt"),
    ("t_rewinds", "t.rw"),
    ("t_entries", "t.every"),
    *((f"u_{c}", f"u.{c}") for c in (*_SUMS, *_COSTS)),
    ("u_absolute", "u.ab"),
    *((f"u_{c}", f"""(SELECT x.{c} FROM usage x INDEXED BY usage_session WHERE x.session_id = ?1
        AND x.id > COALESCE(r.usage_through, 0) AND x.entry IN ('call','absolute') AND x.{c} IS NOT NULL
        ORDER BY x.id DESC LIMIT 1)""") for c in _LABELS),
    ("model", "l.model"),
    ("billing_provider", _route_col("billing_provider")),
    ("billing_base_url", _route_col("billing_base_url")),
    ("billing_mode", _route_col("billing_mode")),
    ("estimated_carried", _carried("estimated_cost_usd")),
    ("actual_carried", _carried("actual_cost_usd")),
)

_FOLD_COLUMNS: tuple[tuple[str, str], ...] = (
    ("created_at", "s.created_at"),
    ("activity_at", "rn.activity_at"),
    ("r_entry_count", "r.entry_count"),
    ("r_first_user_seq", "r.first_user_seq"),
    ("r_last_msg_at", "r.last_msg_at"),
    ("r_last_activity_at", "r.last_activity_at"),
    ("anchor", """(SELECT a.id FROM messages a WHERE a.session_id = ?1 AND a.kind != 'prefix'
        ORDER BY a.seq DESC LIMIT 1)"""),
)

#: The columns a record's counts read (``p3.counts``): the rollup row's counts and the log tail past its head.
_COUNT_COLUMNS: tuple[tuple[str, str], ...] = tuple(
    (name, expr) for name, expr in _TOTALS_COLUMNS
    if name in ("present", "head_seq", "live_count", "tool_call_count", "t_count", "t_calls", "t_head", "t_retract"))
#: The columns the prompt-cache clock's token test reads (``p3.cache_tokens``): the two cache sums of the rollup row
#: and of the usage tail past its watermark.
_CACHE_COLUMNS: tuple[tuple[str, str], ...] = tuple(
    (name, expr) for name, expr in _TOTALS_COLUMNS
    if name in ("present", "usage_through", "u_absolute", "r_cache_read_tokens", "r_cache_write_tokens",
                "u_cache_read_tokens", "u_cache_write_tokens"))


def _totals_sql(*, fold: bool, fresh: bool = False, part: str = "totals") -> str:
    """The totals statement; ``fold`` adds the fold's columns, ``fresh`` reads as if the session had no rollup row
    (the reconciliation's full recompute); ``part`` ``counts`` reads the counts alone (the rollup row and the log
    tail), ``cache`` the cache-token sums alone (the rollup row and the usage tail)."""
    columns = {"totals": _TOTALS_COLUMNS, "counts": _COUNT_COLUMNS, "cache": _CACHE_COLUMNS}[part]
    columns += _FOLD_COLUMNS if fold else ()
    head, through = ("0", "0") if fresh else (
        "(SELECT COALESCE(MAX(h.head_seq), 0) FROM pj.session_rollup h WHERE h.session_id = ?1)",
        "(SELECT COALESCE(MAX(h.usage_through), 0) FROM pj.session_rollup h WHERE h.session_id = ?1)")
    joins = """
    LEFT JOIN sessions s ON s.id = ?1
    LEFT JOIN session_runtime rn ON rn.session_id = ?1""" if fold else ""
    log_tail = f"""
    CROSS JOIN (
        SELECT COUNT(*) FILTER (WHERE m.kind IN {_MSG}) AS n,
               COALESCE(SUM(CASE WHEN m.kind IN {_MSG} THEN (
                   SELECT COUNT(*) FROM parts p WHERE p.message_id = m.id AND p.kind = 'tool_call') END), 0) AS calls,
               MAX(m.created_at) FILTER (WHERE m.kind IN {_MSG}) AS at,
               MAX(m.seq) AS hs,
               COUNT(*) FILTER (WHERE m.kind IN {_COVERS} OR m.edit_op IN {_REWRITES}) AS rt,
               COUNT(*) FILTER (WHERE m.kind = 'rewind') AS rw,
               COUNT(*) AS every
        FROM messages m WHERE m.session_id = ?1 AND m.seq > {head}) t""" if part in ("totals", "counts") else ""
    sums = _CACHE_SUMS if part == "cache" else _SUMS
    costs = "" if part == "cache" else """
               SUM(COALESCE(estimated_cost_usd, 0.0)) FILTER (WHERE entry = 'call') AS estimated_cost_usd,
               SUM(actual_cost_usd) FILTER (WHERE entry = 'call') AS actual_cost_usd,"""
    usage_tail = f"""
    CROSS JOIN (
        SELECT {', '.join(f"COALESCE(SUM({c}) FILTER (WHERE entry = 'call'), 0) AS {c}" for c in sums)},{costs}
               COUNT(*) FILTER (WHERE entry = 'absolute') AS ab
        FROM usage WHERE session_id = ?1 AND id > {through}) u""" if part in ("totals", "cache") else ""
    walks = f"""
    LEFT JOIN usage l ON l.id = (SELECT y.id FROM usage y INDEXED BY usage_session
                                 WHERE y.session_id = ?1 AND y.entry IN ('call','absolute') ORDER BY y.id DESC LIMIT 1)
    LEFT JOIN usage w ON w.id = {_ROUTE_WINNER}""" if part == "totals" else ""
    return f"""SELECT {', '.join(expr for _, expr in columns)}
    FROM (SELECT ?1 AS sid) q
    LEFT JOIN pj.session_rollup r ON r.session_id = q.sid{' AND 0' if fresh else ''}{log_tail}{usage_tail}{walks}
    {joins}"""


_TAIL_REASON = ("one session: its rollup row by primary key, the one-row aggregates of its log past the row's head_seq "
                "(autoindex range) and of its usage past the row's usage_through (usage_session range), and backward "
                "walks of its usage that stop at the first match")
_TAIL_EXPECT = "sqlite_autoindex_messages_1 (session_id=? AND seq>?)"
_TOTALS = sql_registry.declare("p3.totals", "user read", _totals_sql(fold=False), reason=_TAIL_REASON,
                               expect=_TAIL_EXPECT)
_COUNTS = sql_registry.declare(
    "p3.counts", "user read", _totals_sql(fold=False, part="counts"),
    reason="one session: its rollup row by primary key and the one-row aggregate of its log past the row's head_seq "
           "(autoindex range)",
    expect=_TAIL_EXPECT)
_CACHE_TOKENS = sql_registry.declare(
    "p3.cache_tokens", "hot read", _totals_sql(fold=False, part="cache"),
    reason="one session: its rollup row by primary key and the one-row aggregate of its usage past the row's "
           "usage_through (usage_session range)",
    expect="usage_session (session_id=?")
_FOLD_REASON = _TAIL_REASON + "; the session and its runtime row by primary key"
_FOLD_ROW = sql_registry.declare("rollup.fold.row", "maintenance", _totals_sql(fold=True), reason=_FOLD_REASON,
                                 expect=_TAIL_EXPECT)
_FRESH_ROW = sql_registry.declare(
    "rollup.reconcile.row", "maintenance", _totals_sql(fold=True, fresh=True),
    reason=_FOLD_REASON.replace("past the row's head_seq", "from its start").replace(
        "past the row's usage_through", "from its start"),
    expect="sqlite_autoindex_messages_1 (session_id=?",
)

# ------------------------------------------------------------------ p3.retract and the full recompute: the walks

_EDITS = sql_registry.declare(
    "p3.retract.edits", "user read",
    f"""SELECT seq, kind, from_seq, to_seq, edit_op FROM messages INDEXED BY messages_edits_seq
    WHERE session_id = ?1 AND kind != 'message' AND (kind IN {_COVERS} OR edit_op IN {_REWRITES})""",
)



def _entry_calls(sid: str) -> str:
    """The tool calls of message entry ``m`` of session ``sid``: its latest rewriting edit's when one replaced its
    parts, else its own."""
    return f"""(SELECT COUNT(*) FROM parts p WHERE p.kind = 'tool_call' AND p.message_id = COALESCE(
                   (SELECT e.id FROM messages e INDEXED BY messages_edit_target
                    WHERE e.session_id = {sid} AND e.kind = 'edit' AND e.to_seq = m.seq
                      AND (e.edit_op = 'prune_rewrite'
                           OR (e.edit_op IN ('content', 'api_content') AND EXISTS (
                               SELECT 1 FROM messages rc INDEXED BY messages_edits_seq
                               WHERE rc.session_id = {sid} AND rc.kind != 'message' AND rc.kind = 'edit'
                                 AND rc.edit_op = 'recount' AND rc.seq > e.seq)))
                    ORDER BY e.seq DESC LIMIT 1),
                   m.id))"""


def _count_fact(column: str, value: str) -> str:
    """A count of :func:`read_session_counts` as a correlated expression over ``s`` (a ``sessions`` row): the rollup
    row's ``column`` when the log holds nothing past the row, else ``value`` over the session's live entries."""
    return f"""COALESCE(
        (SELECT r.{column} FROM pj.session_rollup r WHERE r.session_id = s.id AND NOT EXISTS (
            SELECT 1 FROM messages t WHERE t.session_id = s.id AND t.seq > r.head_seq)),
        (SELECT {value} FROM messages m WHERE m.session_id = s.id AND m.kind IN {_MSG} AND NOT EXISTS (
            SELECT 1 FROM messages c INDEXED BY messages_edits_seq
            WHERE c.session_id = s.id AND c.kind != 'message' AND c.kind IN {_COVERS}
              AND c.seq > m.seq AND m.seq BETWEEN c.from_seq AND c.to_seq)))"""


LIVE_COUNT_FACT = _count_fact("live_count", "COUNT(*)")
CALL_COUNT_FACT = _count_fact("tool_call_count", f"COALESCE(SUM({_entry_calls('s.id')}), 0)")

#: ?2 is a JSON array of ``[channel, lo, hi, sign]``: channel 0 counts live entries and their tool calls, channel 1
#: entries only; each range adds (sign 1) or subtracts (sign -1) the message entries of seqs lo..hi.
_WALK = sql_registry.declare(
    "p3.walk", "user read",
    f"""SELECT json_extract(w.value, '$[0]'), SUM(json_extract(w.value, '$[3]')),
           SUM(CASE WHEN json_extract(w.value, '$[0]') = 0 THEN json_extract(w.value, '$[3]') * {_entry_calls('?1')} ELSE 0 END)
    FROM json_each(?2) w
    CROSS JOIN messages m ON m.session_id = ?1
        AND m.seq BETWEEN json_extract(w.value, '$[1]') AND json_extract(w.value, '$[2]')
    WHERE m.kind IN {_MSG}
    GROUP BY json_extract(w.value, '$[0]')""",
    reason="the given seq ranges of one session (a short JSON array of merged intervals), each its (session_id, seq) "
           "autoindex range, each entry's latest prune_rewrite edit by messages_edit_target; the GROUP BY sorts the "
           "two channels",
    expect="sqlite_autoindex_messages_1 (session_id=? AND seq>? AND seq<?)",
)

#: The session's usage rows a full sum counts: its latest ``absolute`` entry (the baseline) and every ``call`` entry
#: after it, read as one ascending id range from the baseline (the session's whole ledger when it has none), so the sums
#: add the rows in id order.
_BASELINE = """(SELECT MAX(id) FROM usage INDEXED BY usage_session WHERE session_id = ?1 AND entry = 'absolute')"""
_COUNTED = f"""u.session_id = ?1 AND u.id >= COALESCE({_BASELINE}, 0) AND (u.entry = 'call' OR u.id = {_BASELINE})"""

_USAGE_FULL = sql_registry.declare(
    "p3.usage.full", "user read",
    f"""SELECT {', '.join(f"COALESCE(SUM(u.{c}), 0)" for c in _SUMS)},
           SUM(COALESCE(u.estimated_cost_usd, 0.0)), SUM(u.actual_cost_usd),
           {', '.join(f'''(SELECT x.{c} FROM usage x INDEXED BY usage_session WHERE x.session_id = ?1
               AND x.entry IN ('call','absolute') AND x.{c} IS NOT NULL ORDER BY x.id DESC LIMIT 1)''' for c in _LABELS)}
    FROM usage u INDEXED BY usage_session
    WHERE {_COUNTED}""",
    reason="one session's usage rows by usage_session, from its baseline in id order; the baseline is that session's "
           "latest absolute entry by usage_session; each cost label walks that session's rows backward to its first "
           "carrier",
    expect="usage_session (session_id=?)",
)

_CACHE_FULL = sql_registry.declare(
    "p3.cache_tokens.full", "hot read",
    f"""SELECT COALESCE(SUM(u.cache_read_tokens), 0) + COALESCE(SUM(u.cache_write_tokens), 0)
    FROM usage u INDEXED BY usage_session
    WHERE {_COUNTED}""",
    reason="one session's usage rows by usage_session (as p3.usage.full, the two cache sums alone), from its baseline "
           "in id order",
    expect="usage_session (session_id=?)",
)

# ------------------------------------------------------------------ previews

#: Message ``m`` is shown to the user: a hidden one (an onboarding prompt) is written for the model only.
PREVIEW_SHOWN = f"""NOT EXISTS (SELECT 1 FROM parts h WHERE h.message_id = m.id AND h.ordinal = {DISPLAY_KIND_SLOT}
                           AND h.body = 'hidden')"""
#: The entry whose parts a preview reads for the message ``m``: its newest ``content`` edit, which rewrote what the
#: user's message says, else the message itself (main fe933998a32: a listing previews the edited prompt).
PREVIEW_SOURCE = """COALESCE((SELECT e.id FROM messages e INDEXED BY messages_edit_target
                  WHERE e.session_id = m.session_id AND e.to_seq = m.seq AND e.kind = 'edit' AND e.edit_op = 'content'
                  ORDER BY e.seq DESC LIMIT 1), m.id)"""
_PREVIEW_AT = f"""(SELECT substr(p.body, 1, {PREVIEW_CHARS}) FROM messages m
         CROSS JOIN parts p ON p.message_id = {PREVIEW_SOURCE}
         WHERE m.session_id = j.value AND m.seq = r.first_user_seq AND p.kind = 'text' ORDER BY p.ordinal LIMIT 1)"""
_PREVIEW_FIND = f"""(SELECT substr(p.body, 1, {PREVIEW_CHARS}) FROM messages m
         CROSS JOIN parts p ON p.message_id = {PREVIEW_SOURCE}
         WHERE m.session_id = j.value AND m.seq > COALESCE(r.head_seq, 0) AND m.kind = 'message' AND m.role = 'user'
           AND p.kind = 'text' AND {PREVIEW_SHOWN} ORDER BY m.seq, p.ordinal LIMIT 1)"""
_PREVIEWS = sql_registry.declare(
    "rollup.previews", "user read",
    f"""SELECT j.value, CASE WHEN r.first_user_seq IS NOT NULL THEN {_PREVIEW_AT} ELSE {_PREVIEW_FIND} END
    FROM json_each(?1) j LEFT JOIN pj.session_rollup r ON r.session_id = j.value""",
    reason="one row per requested id from the JSON array: its rollup row by primary key, then the entry its row names "
           "by the (session_id, seq) autoindex, or a walk from the row's head (the start without a row) that stops at "
           "the first user text",
    expect="SCAN j",
)
_FIRST_USER = sql_registry.declare(
    "rollup.fold.first_user", "maintenance",
    f"""SELECT m.seq FROM messages m CROSS JOIN parts p ON p.message_id = m.id
    WHERE m.session_id = ?1 AND m.seq > ?2 AND m.kind = 'message' AND m.role = 'user' AND p.kind = 'text'
      AND {PREVIEW_SHOWN}
    ORDER BY m.seq, p.ordinal LIMIT 1""",
)

# ------------------------------------------------------------------ the fold's reads and writes

_FOLD_STATE = sql_registry.declare(
    "rollup.fold.state", "maintenance",
    """SELECT g.msg_through, g.usage_through, g.runtime_through, g.folded_at,
           (SELECT COALESCE(MAX(id), 0) FROM messages), (SELECT COALESCE(MAX(id), 0) FROM usage),
           (SELECT MAX(activity_at) FROM session_runtime INDEXED BY session_runtime_activity WHERE activity_at IS NOT NULL)
    FROM pj.rollup_state g WHERE g.singleton = 1""",
)
_FOLD_TOUCHED = sql_registry.declare(
    "rollup.fold.touched", "maintenance",
    """SELECT session_id FROM messages NOT INDEXED WHERE id > ?1 AND id <= ?2
    UNION SELECT session_id FROM usage NOT INDEXED WHERE id > ?3 AND id <= ?4
    UNION SELECT session_id FROM session_runtime INDEXED BY session_runtime_activity WHERE activity_at > ?5
    UNION SELECT id FROM sessions INDEXED BY sessions_created WHERE created_at > ?6""",
    reason="the visit set since the last fold: the ledger deltas by rowid range (bounded by one cadence of writes, or "
           "the tail bound that triggers a fold), the newer stamps and sessions by their indexes; the UNION's temp "
           "B-tree dedupes the session ids of that delta only",
    expect="USING INTEGER PRIMARY KEY (rowid>? AND rowid<?)",
)
_SESSION_IDS = sql_registry.declare(
    "rollup.reconcile.sessions", "maintenance",
    "SELECT id FROM sessions",
    reason="reconciliation recomputes every session (every 6 h, off-path): one pass over the session ids",
    expect="SCAN sessions",
)
_ORPHANS = sql_registry.declare(
    "rollup.reconcile.orphans", "maintenance",
    "SELECT r.session_id FROM pj.session_rollup r WHERE NOT EXISTS (SELECT 1 FROM sessions s WHERE s.id = r.session_id)",
    reason="reconciliation only: one pass over the narrow rollup with a primary-key probe each",
    expect="SCAN r",
)
#: The deleted-session guard: of the ``[session_id, anchor_id]`` pairs ?1, the sessions state.db still holds with the
#: anchor entry (the newest non-prefix entry the fold read, by its never-reused id) in place; a delete or a transcript
#: clear drops them.
_GUARD = sql_registry.declare(
    "rollup.fold.guard", "maintenance",
    """SELECT json_extract(j.value, '$[0]') FROM json_each(?1) j
    WHERE EXISTS (SELECT 1 FROM sessions s WHERE s.id = json_extract(j.value, '$[0]'))
      AND (json_extract(j.value, '$[1]') IS NULL
           OR EXISTS (SELECT 1 FROM messages m WHERE m.id = json_extract(j.value, '$[1]')
                                                 AND m.session_id = json_extract(j.value, '$[0]')))""",
    reason="one row per folded session of a chunk (the JSON array, at most FOLD_CHUNK): its session and anchor entry "
           "by primary key",
    expect="SCAN j",
)

_ROW_COLUMNS = (
    "session_id", "head_seq", "usage_through", "live_count", "tool_call_count", "first_user_seq", "last_msg_at",
    "last_activity_at", *_SUMS, *_COSTS, *_LABELS, "entry_count",
)


def _upsert_sql(*, forward_only: bool) -> str:
    updates = ", ".join(
        f"{c} = max(session_rollup.{c}, excluded.{c})" if c == "last_activity_at" and forward_only
        else f"{c} = excluded.{c}" for c in _ROW_COLUMNS[1:])
    guard = ("\n    WHERE excluded.head_seq >= session_rollup.head_seq "
             "AND excluded.usage_through >= session_rollup.usage_through") if forward_only else ""
    return (f"INSERT INTO session_rollup({', '.join(_ROW_COLUMNS)}) VALUES ({', '.join(':' + c for c in _ROW_COLUMNS)})"
            f"\n    ON CONFLICT(session_id) DO UPDATE SET {updates}{guard}")


_UPSERT = sql_registry.declare("rollup.fold.upsert", "maintenance", _upsert_sql(forward_only=True))
_REWRITE = sql_registry.declare("rollup.reconcile.upsert", "maintenance", _upsert_sql(forward_only=False))
_DROP = sql_registry.declare(
    "rollup.reconcile.drop", "maintenance",
    "DELETE FROM session_rollup WHERE session_id IN (SELECT value FROM json_each(?1))",
    reason="the orphan rows found by the reconciliation (a JSON array), each by primary key",
    expect="SCAN json_each",
)
_CURSOR = sql_registry.declare(
    "rollup.fold.cursor", "maintenance",
    """UPDATE rollup_state SET msg_through = max(msg_through, :msg), usage_through = max(usage_through, :usage),
        runtime_through = max(runtime_through, :runtime),
        session_count = CASE WHEN :at >= folded_at THEN :count ELSE session_count END,
        total_tokens = CASE WHEN :at >= folded_at THEN :tokens ELSE total_tokens END,
        total_cost_usd = CASE WHEN :at >= folded_at THEN :cost ELSE total_cost_usd END,
        folded_at = max(folded_at, :at)
    WHERE singleton = 1""",
)
_RECONCILED = sql_registry.declare(
    "rollup.reconcile.state", "maintenance",
    "UPDATE rollup_state SET full_at = max(full_at, :at), drift_rows = :drift WHERE singleton = 1",
)
_TAIL = sql_registry.declare(
    "rollup.tail", "maintenance",
    """SELECT (SELECT COALESCE(MAX(id), 0) FROM messages), g.msg_through, g.folded_at, g.full_at
    FROM pj.rollup_state g WHERE g.singleton = 1""",
)

# ------------------------------------------------------------------ interval algebra (sorted, disjoint, inclusive)


def _merge(intervals: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for lo, hi in sorted(intervals):
        if out and lo <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return [(lo, hi) for lo, hi in out]


def _subtract(a: Sequence[tuple[int, int]], b: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    out = []
    for lo, hi in a:
        cur = lo
        for x, y in b:
            if y < cur or x > hi:
                continue
            if x > cur:
                out.append((cur, x - 1))
            cur = max(cur, y + 1)
            if cur > hi:
                break
        if cur <= hi:
            out.append((cur, hi))
    return out


def _intersect(a: Sequence[tuple[int, int]], b: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    out, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if lo <= hi:
            out.append((lo, hi))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def _uncovered(covers: Sequence[tuple[int, int]], top: int) -> list[tuple[int, int]]:
    return _subtract([(1, top)], covers) if top >= 1 else []


def _size(intervals: Sequence[tuple[int, int]]) -> int:
    return sum(hi - lo + 1 for lo, hi in intervals)


# ------------------------------------------------------------------ totals


def _named(values: Sequence[Any], *, fold: bool) -> dict[str, Any]:
    return dict(zip((name for name, _ in _TOTALS_COLUMNS + (_FOLD_COLUMNS if fold else ())), values))


def _walk(conn: Any, session_id: str, ranges: Sequence[tuple[int, int, int, int]]) -> dict[int, tuple[int, int]]:
    """``{channel: (entries, tool calls)}`` over ``ranges`` of ``(channel, lo, hi, sign)``, in one statement."""
    if not ranges:
        return {}
    found = conn.execute(_WALK, (session_id, json.dumps([list(r) for r in ranges]))).fetchall()
    return {int(ch): (int(n or 0), int(calls or 0)) for ch, n, calls in found}


def _counts(conn: Any, session_id: str, row: dict[str, Any]) -> tuple[int, int]:
    """``(live entries, their tool calls)`` of the session as of the snapshot ``row`` was read in."""
    present, tail = bool(row["present"]), int(row["t_count"] or 0)
    head = int(row["head_seq"]) if present else 0
    top = int(row["t_head"] or head)
    if present and not row["t_retract"]:
        return int(row["live_count"]) + tail, int(row["tool_call_count"]) + int(row["t_calls"] or 0)
    edits = conn.execute(_EDITS, (session_id,)).fetchall() if top else []
    covers = _merge((lo, hi) for _, kind, lo, hi, _ in edits if kind in _COVER_KINDS)
    live_ranges = _uncovered(covers, top)
    ranges = [(0, lo, hi, 1) for lo, hi in live_ranges]
    base = (0, 0)
    if present:
        old = _merge((lo, hi) for seq, kind, lo, hi, _ in edits if kind in _COVER_KINDS and seq <= head)
        rewritten = any(op in _REWRITE_OPS and seq > head for seq, _, _, _, op in edits)
        gone = _intersect(covers, _subtract([(1, head)], old)) if head >= 1 else []
        new = _subtract([(head + 1, top)], covers) if top > head else []
        if not rewritten and _size(gone) + _size(new) < _size(live_ranges):
            base = (int(row["live_count"]), int(row["tool_call_count"]))
            ranges = [(0, lo, hi, -1) for lo, hi in gone] + [(0, lo, hi, 1) for lo, hi in new]
    live, calls = _walk(conn, session_id, ranges).get(0, (0, 0))
    return base[0] + live, base[1] + calls


def _cost(folded: Any, tail: Any, carried: Any) -> Optional[float]:
    if tail is not None or float(folded or 0.0) != 0.0:
        return float(folded or 0.0) + float(tail or 0.0)
    return 0.0 if carried else None


def _usage(conn: Any, session_id: str, row: dict[str, Any]) -> dict[str, Any]:
    """The usage totals: the row plus an additive tail, or the session's ledger afresh (no row, or an ``absolute``
    entry in the tail)."""
    out = {c: row[c] for c in _BILLING}
    if row["present"] and not row["u_absolute"]:
        out.update({c: int(row[f"r_{c}"]) + int(row[f"u_{c}"]) for c in _SUMS})
        out["estimated_cost_usd"] = _cost(row["r_estimated_cost_usd"], row["u_estimated_cost_usd"],
                                          row["estimated_carried"])
        out["actual_cost_usd"] = _cost(row["r_actual_cost_usd"], row["u_actual_cost_usd"], row["actual_carried"])
        out.update({c: row[f"u_{c}"] if row[f"u_{c}"] is not None else row[f"r_{c}"] for c in _LABELS})
        return out
    full = conn.execute(_USAGE_FULL, (session_id,)).fetchone()
    out.update({c: int(v) for c, v in zip(_SUMS, full)})
    out.update(zip(_COSTS, full[len(_SUMS):len(_SUMS) + 2]))
    out.update(zip(_LABELS, full[len(_SUMS) + 2:]))
    return out


def _session_totals(conn: Any, session_id: str, row: dict[str, Any]) -> SessionTotals:
    live, calls = _counts(conn, session_id, row)
    usage = _usage(conn, session_id, row)
    return SessionTotals(
        message_count=live, tool_call_count=calls, api_call_count=usage["api_calls"],
        **{c: usage[c] for c in (*_SUMS[1:], *_COSTS, *_BILLING, *_LABELS)})


def read_session_totals(read_conn: Any, session_id: str) -> SessionTotals:
    """``session_id``'s exact totals on ``read_conn`` (a read connection; run it in one snapshot for agreeing reads):
    one statement on the fast path."""
    row = _named(read_conn.execute(_TOTALS, (session_id,)).fetchone(), fold=False)
    return _session_totals(read_conn, session_id, row)


_COUNT_NAMES = tuple(name for name, _ in _COUNT_COLUMNS)
_CACHE_NAMES = tuple(name for name, _ in _CACHE_COLUMNS)


def read_session_counts(read_conn: Any, session_id: str) -> tuple[int, int]:
    """``session_id``'s ``(message_count, tool_call_count)`` as :func:`read_session_totals` counts them, without its
    usage: one statement (``p3.counts``) when the log tail past the rollup row retracts nothing, else the walks of
    ``p3.retract`` (run it in one snapshot for agreeing reads)."""
    row = dict(zip(_COUNT_NAMES, read_conn.execute(_COUNTS, (session_id,)).fetchone()))
    return _counts(read_conn, session_id, row)


def read_cache_tokens(read_conn: Any, session_id: str) -> int:
    """``cache_read_tokens + cache_write_tokens`` of ``session_id``'s totals (as :func:`read_session_totals` sums them)
    without its counts, billing route or labels: the rollup row plus the usage tail (``p3.cache_tokens``), or, with no
    row or an ``absolute`` entry in the tail, the session's ledger afresh (run it in one snapshot)."""
    row = dict(zip(_CACHE_NAMES, read_conn.execute(_CACHE_TOKENS, (session_id,)).fetchone()))
    if row["present"] and not row["u_absolute"]:
        return sum(int(row[f"r_{c}"]) + int(row[f"u_{c}"]) for c in ("cache_read_tokens", "cache_write_tokens"))
    return int(read_conn.execute(_CACHE_FULL, (session_id,)).fetchone()[0])


def read_batch_previews(read_conn: Any, session_ids: Iterable[str]) -> dict[str, Optional[str]]:
    """The preview of each of ``session_ids`` (None for a session without a user text) in one statement."""
    ids = list(dict.fromkeys(session_ids))
    if not ids:
        return {}
    return {sid: preview for sid, preview in read_conn.execute(_PREVIEWS, (json.dumps(ids),)).fetchall()}


# ------------------------------------------------------------------ the fold and the reconciliation


def _fold_row(conn: Any, session_id: str, usage_top: int, *, fresh: bool = False) -> Optional[dict[str, Any]]:
    """The rollup row of ``session_id`` as of ``conn``'s snapshot (``usage_top``: its newest usage id), with the guard's
    anchor under ``"anchor"`` (and, recomputed ``fresh`` from the ledgers alone, its entry count under
    ``"entries"``); None for a session the snapshot does not hold."""
    row = _named(conn.execute(_FRESH_ROW if fresh else _FOLD_ROW, (session_id,)).fetchone(), fold=True)
    if row["created_at"] is None:
        return None
    present = bool(row["present"])
    live, calls = _counts(conn, session_id, row)
    usage = _usage(conn, session_id, row)
    head = int(row["head_seq"]) if present else 0
    first = row["r_first_user_seq"] if present else None
    if first is None:
        found = conn.execute(_FIRST_USER, (session_id, head)).fetchone()
        if found is not None:
            (first,) = found
    stamps = [v for v in (row["r_last_msg_at"], row["t_last_at"]) if v is not None]
    last_msg = max(stamps) if stamps else None
    activity = max(v for v in (row["r_last_activity_at"], last_msg, row["activity_at"], row["created_at"])
                   if v is not None)
    return {
        "session_id": session_id, "head_seq": int(row["t_head"] or head),
        "usage_through": max(int(row["usage_through"] or 0), int(usage_top)),
        "live_count": live, "tool_call_count": calls, "first_user_seq": first,
        "last_msg_at": last_msg, "last_activity_at": float(activity),
        **{c: usage[c] for c in _SUMS}, **{c: float(usage[c] or 0.0) for c in _COSTS},
        **{c: usage[c] for c in _LABELS},
        "entry_count": int(row["r_entry_count"] or 0) + int(row["t_count"] or 0), "anchor": row["anchor"],
        "entries": int(row["t_entries"] or 0) if not present else None,
    }


#: The default filter's session count as the session repository's ``count_sessions`` admits nodes (every session,
#: children included, none archived: its owner's view row carries no archive flag), counting the nodes started by
#: ``:at``; the narrow rows and indexes alone, no node projection.
_DEFAULT_COUNT = sql_registry.declare(
    "rollup.fold.default_count", "maintenance",
    """SELECT (SELECT COUNT(*) FROM sessions s INDEXED BY sessions_created WHERE s.created_at <= :at
               AND NOT EXISTS (SELECT 1 FROM session_views v WHERE v.session_id = s.id
                               AND v.principal_id = s.owner_principal_id AND v.archived IS NOT NULL))""",
    reason="the default filter's count of every session started by the fold's time (O(sessions) narrow rows: the "
           "sessions_created range, a primary-key probe of the owner's view row each), the fold's stated pass; no "
           "node projection and no message log",
    expect="sessions_created (created_at<?)",
)


def _default_filter_facts(conn: Any, at: float) -> tuple[int, int, float]:
    """``(session_count, total_tokens, total_cost_usd)`` of the default filters as the session and usage repositories
    define them (the count by the nodes ``count_sessions`` admits with the default query; the totals by the usage
    repository's own statement, so a folded value equals what it computes live), counting only the sessions created
    by ``at`` (the repositories add the ones created after it)."""
    from ..conversation import usage

    (count,) = conn.execute(_DEFAULT_COUNT, {"at": float(at)}).fetchone()
    tokens, cost = conn.execute(usage._TOTALS, {"archived": 0, "floor": 1}).fetchone()
    return int(count or 0), int(tokens or 0), float(cost or 0.0)


def _write_rows(holder: Any, rows: Sequence[dict[str, Any]], statement: str, *, chunk: int,
                last: Optional[Any] = None) -> int:
    """Upsert ``rows`` in projections.db transactions of at most ``chunk`` rows, each behind the deleted-session guard;
    ``last(conn)`` runs in the final transaction. Returns how many rows the guard let through."""
    written = 0
    parts = [rows[i:i + chunk] for i in range(0, len(rows), chunk)] or [[]]
    for index, part in enumerate(parts):
        def write(conn: Any, part: Sequence[dict[str, Any]] = part, final: bool = index == len(parts) - 1) -> int:
            alive: set[str] = set()
            if part:
                with holder.read() as rd:
                    pairs = json.dumps([[r["session_id"], r["anchor"]] for r in part])
                    alive = {sid for (sid,) in rd.execute(_GUARD, (pairs,)).fetchall()}
                kept = [{c: r[c] for c in _ROW_COLUMNS} for r in part if r["session_id"] in alive]
                if kept:
                    conn.executemany(statement, kept)
            if final and last is not None:
                last(conn)
            return len(alive)
        written += holder.write(write, file="projections")
    return written


def fold_now(holder: Any) -> int:
    """Fold the ledgers into ``session_rollup`` up to one state.db snapshot and move ``rollup_state`` (DESIGN.md
    section 1.8). Safe beside a concurrent fold or delete; returns how many rows it wrote."""
    at = time.time()
    rows: list[dict[str, Any]] = []
    with holder.read(snapshot=True) as conn:
        msg_from, usage_from, runtime_from, folded_at, msg_top, usage_top, stamp_top = conn.execute(
            _FOLD_STATE).fetchone()
        touched = sorted(sid for (sid,) in conn.execute(
            _FOLD_TOUCHED, (msg_from, msg_top, usage_from, usage_top, runtime_from, folded_at)).fetchall())
        for sid in touched:
            row = _fold_row(conn, sid, usage_top)
            if row is not None:
                rows.append(row)
        count, tokens, cost = _default_filter_facts(conn, at)
    cursor = {"msg": msg_top, "usage": usage_top, "runtime": max(float(runtime_from), float(stamp_top or 0.0)),
              "at": at, "count": count, "tokens": tokens, "cost": cost}
    return _write_rows(holder, rows, _UPSERT, chunk=FOLD_CHUNK, last=lambda conn: conn.execute(_CURSOR, cursor))


_ROW = sql_registry.declare(
    "rollup.reconcile.stored", "maintenance",
    f"SELECT {', '.join(_ROW_COLUMNS)} FROM pj.session_rollup WHERE session_id = ?1",
)
#: The columns reconciliation compares: everything the fold derives from the ledgers (the recency key is rewritten,
#: not compared: a newer stamp moves it legitimately).
_COMPARED = tuple(c for c in _ROW_COLUMNS if c not in ("session_id", "last_activity_at", "usage_through"))


def _drifted(conn: Any, session_id: str, fresh: dict[str, Any]) -> list[str]:
    """The columns where ``session_id``'s stored row plus its tail (as a fold of the same snapshot would leave it)
    disagree with ``fresh``, its recompute from the ledgers; empty without a stored row."""
    stored = conn.execute(_ROW, (session_id,)).fetchone()
    if stored is None:
        return []
    folded = _fold_row(conn, session_id, fresh["usage_through"])
    assert folded is not None                            # ``fresh`` was folded from the same snapshot
    out = []
    for c in _COMPARED:
        a, b = folded[c], fresh[c]
        same = (round(float(a), 9) == round(float(b), 9)) if c in _COSTS else a == b
        if not same:
            out.append(c)
    return out


def reconcile_now(holder: Any, *, chunk: int = RECONCILE_CHUNK, keep: Optional[Any] = None) -> dict[str, int]:
    """Recompute every session's row from the ledgers (each chunk of ``chunk`` sessions in its own snapshot), log and
    count the rows whose rollup plus tail disagreed with the recompute (naming the columns) and the sessions whose seqs
    are not dense, rewrite every row and drop the rows of sessions state.db no longer holds. ``keep()`` is asked before
    each chunk; False stops the pass (the job lease was lost). Returns ``{sessions, drift, gaps, orphans}``."""
    at = time.time()
    with holder.read() as conn:
        sessions = [sid for (sid,) in conn.execute(_SESSION_IDS).fetchall()]
    drift = gaps = 0
    for i in range(0, len(sessions), max(1, chunk)):
        if keep is not None and not keep():
            return {"sessions": i, "drift": drift, "gaps": gaps, "orphans": 0}
        rows = []
        with holder.read(snapshot=True) as conn:
            usage_top = conn.execute(_FOLD_STATE).fetchone()[5]
            for sid in sessions[i:i + chunk]:
                row = _fold_row(conn, sid, usage_top, fresh=True)
                if row is None:
                    continue
                if row["entries"] != row["head_seq"]:
                    gaps += 1
                    logger.warning("sqlite-v2 session %s holds %d entries over seqs 1..%d", sid, row["entries"],
                                   row["head_seq"])
                columns = _drifted(conn, sid, row)
                if columns:
                    drift += 1
                    logger.warning("sqlite-v2 rollup drift corrected for session %s: %s", sid, ", ".join(columns))
                rows.append(row)
        _write_rows(holder, rows, _REWRITE, chunk=len(rows) or 1)
    with holder.read() as conn:
        orphans = [sid for (sid,) in conn.execute(_ORPHANS).fetchall()]

    def finish(conn: Any) -> None:
        if orphans:
            with holder.read() as rd:            # inside the projections transaction: a session gone stays gone
                alive = {sid for (sid,) in rd.execute(_GUARD, (json.dumps([[sid, None] for sid in orphans]),))}
            gone = [sid for sid in orphans if sid not in alive]
            if gone:
                conn.execute(_DROP, (json.dumps(gone),))
        conn.execute(_RECONCILED, {"at": at, "drift": drift})
    holder.write(finish, file="projections")
    return {"sessions": len(sessions), "drift": drift, "gaps": gaps, "orphans": len(orphans)}


def tail_entries(holder: Any) -> tuple[int, float, float]:
    """``(entries past the fold watermark, folded_at, full_at)``: the job runner's fold and reconciliation triggers."""
    with holder.read() as conn:
        top, through, folded_at, full_at = conn.execute(_TAIL).fetchone()
    return max(0, int(top) - int(through or 0)), float(folded_at or 0.0), float(full_at or 0.0)

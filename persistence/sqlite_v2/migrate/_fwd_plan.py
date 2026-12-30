"""Forward steps that plan in set SQL over ``work.db``: one sqlite-v2 session per legacy session with its link kind,
the session rows and their satellites, the prefix per session and the entry plan that reproduces each legacy row's
flags.

Work tables (``w.``):

- ``seg``: one row per legacy session id. ``sess`` is the sqlite-v2 ``sessions.id`` it lands in (its own id: nothing
  is folded, so ``ord`` is 0 and ``tip`` 1), ``parent_seg`` the legacy parent, ``edge`` 1 when the parent link is a
  legacy compression edge, ``link_kind`` the kind of its link to the parent and ``prefix_sha`` its prefix.
- ``mrow``: one row per carried legacy message: segment, session, class (A, C, R, X), summary and observed flags, the
  row number inside its segment.
- ``run``: maximal runs inside a segment: ``R`` runs of R rows (``rewind`` 1 for the last ``rewind_count`` of them),
  ``N`` runs of non-A rows holding a C row (``summary_old`` the summary row right after it, else a prune closes it).
- ``ent``: one row per sqlite-v2 ``messages`` entry; ``ent_id`` is the entry's ``messages.id``, ``old_id`` the legacy
  row of a row entry, ``src`` the legacy row whose cells it carries.
- ``calls``: ``(sess, call_id, seq)`` of every tool call part, for a tool result's ``call_seq``.

The legacy lineage predicates are ported from ``persistence/sqlite/_schema_ddl.py`` and
``conversation/_store/compression.py`` (``_CHAIN_STEP_SQL``) with every table qualified ``old.``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from persistence.core.canonical import canonical_json

from ..conversation._session_writes import FACETS, LOCAL_PRINCIPAL, PREFIX_COLUMNS, prefix_cells
from ._runner import Ctx

__all__ = ["DISPLAY_CELLS", "FORK_AFTER", "call_id_sql", "split_id_sql", "step_plan", "step_prefixes",
           "step_segments", "step_sessions", "title_source_sql"]

#: The branch marker naming the child's last copied message id (legacy ``messages.id``, sqlite-v2 ``messages.id``).
FORK_AFTER = "_fork_after_row_id"
_WS = "' ' || char(9) || char(10) || char(11) || char(12) || char(13)"

# ``persistence/sqlite/_schema_ddl.py`` ``_RESET_END_REASONS``.
_RESET_REASONS = "'session_reset', 'session_switch', 'idle', 'daily', 'suspended', 'resume_pending_expired'"
_HANDOFF_STATES = "'pending', 'running', 'completed', 'failed'"


def _jx(expr: str, path: str) -> str:
    """The legacy non-throwing JSON marker lookup (``_sql_json_extract``)."""
    return f"json_extract(CASE WHEN json_valid({expr}) THEN {expr} ELSE json_object() END, '{path}')"


def _legacy_reset(a: str) -> str:
    return (f"EXISTS (SELECT 1 FROM old.sessions p WHERE p.id = {a}.parent_session_id AND p.end_reason IN"
            f" ({_RESET_REASONS}) AND {a}.session_key IS NOT NULL AND {a}.session_key != ''"
            f" AND {a}.session_key = p.session_key)")


def _reset_child(a: str) -> str:
    return f"({_jx(a + '.model_config', '$._reset_from')} IS NOT NULL OR {_legacy_reset(a)})"


def _branch_child(a: str) -> str:
    return (f"({_jx(a + '.model_config', '$._branched_from')} IS NOT NULL OR EXISTS (SELECT 1 FROM old.sessions p"
            f" WHERE p.id = {a}.parent_session_id AND p.end_reason = 'branched' AND {a}.started_at >= p.ended_at))")


def _chain_child(a: str) -> str:
    """A compression chain step's child predicate, its parent having ended ``'compression'``."""
    return (f"{_jx(a + '.model_config', '$._branched_from')} IS NULL"
            f" AND {_jx(a + '.model_config', '$._delegate_from')} IS NULL"
            f" AND NOT {_reset_child(a)} AND COALESCE({a}.source, '') != 'tool'")


def _origin_text(a: str) -> str:
    return f"(CASE WHEN json_valid({a}.origin_json) THEN {a}.origin_json END)"


def title_source_sql(expr: str) -> str:
    """A legacy title source as the base stores it: ``'llm'`` is ``'auto'``; anything outside the vocabulary NULL."""
    return f"(CASE WHEN {expr} = 'llm' THEN 'auto' WHEN {expr} IN ('user', 'auto', 'derived') THEN {expr} END)"


_SEG_DDL = """
CREATE TABLE IF NOT EXISTS w.seg(seg_id TEXT PRIMARY KEY, sess TEXT, ord INTEGER, parent_seg TEXT, started_at REAL,
  edge INTEGER NOT NULL DEFAULT 0, tip INTEGER NOT NULL DEFAULT 0, link_kind TEXT, prefix_sha TEXT);
CREATE INDEX IF NOT EXISTS w.seg_parent ON seg(parent_seg);
CREATE INDEX IF NOT EXISTS w.seg_sess ON seg(sess, ord);
"""


def _script(ctx: Ctx, ddl: str) -> None:
    """Run DDL statements inside the step's transaction (``executescript`` would commit it)."""
    for statement in ddl.split(";"):
        if statement.strip():
            ctx.conn.execute(statement)


def step_segments(ctx: Ctx) -> dict[str, int]:
    """One ``w.seg`` row per legacy session, each its own sqlite-v2 session (nothing is folded: a compression
    continuation stays a session linked ``continuation`` to its parent, the shape the provider's own compression
    publishes), and the link kind of every child."""
    c = ctx.conn
    _script(ctx, _SEG_DDL)
    c.execute("DELETE FROM w.seg")
    c.execute("INSERT INTO w.seg(seg_id, parent_seg, started_at) SELECT id, parent_session_id, started_at"
              " FROM old.sessions ORDER BY id")
    c.execute(f"""UPDATE w.seg SET edge = 1 WHERE seg_id IN (SELECT k.id FROM old.sessions k
                  JOIN old.sessions p ON p.id = k.parent_session_id WHERE p.end_reason = 'compression'
                  AND {_chain_child('k')})""")
    c.execute("UPDATE w.seg SET sess = seg_id, ord = 0, tip = 1")
    p = "k.parent_session_id"
    # A marker naming the parent decides first. A compression copied its chat's config to the next session, so a marker
    # naming another session under a compressed parent is inherited, and the link is a continuation.
    c.execute(f"""UPDATE w.seg SET link_kind = (SELECT CASE
                    WHEN {_jx('k.model_config', '$._delegate_from')} = {p} THEN 'delegation'
                    WHEN {_jx('k.model_config', '$._branched_from')} = {p} THEN 'branch'
                    WHEN {_jx('k.model_config', '$._reset_from')} = {p} THEN 'reset'
                    WHEN (SELECT end_reason FROM old.sessions WHERE id = {p}) = 'compression' THEN 'continuation'
                    WHEN {_jx('k.model_config', '$._delegate_from')} IS NOT NULL THEN 'delegation'
                    WHEN {_branch_child('k')} THEN 'branch'
                    WHEN {_reset_child('k')} THEN 'reset'
                    ELSE 'continuation' END FROM old.sessions k WHERE k.id = seg.seg_id)
                  WHERE parent_seg IS NOT NULL""")
    kinds = dict(c.execute("SELECT link_kind, COUNT(*) FROM w.seg WHERE link_kind IS NOT NULL GROUP BY link_kind"))
    counts = {
        "sessions": ctx.one("SELECT COUNT(*) FROM w.seg"),
        "compression_edges": ctx.one("SELECT COUNT(*) FROM w.seg WHERE edge = 1"),
        **{f"links_{kind}": kinds.get(kind, 0) for kind in ("branch", "delegation", "reset", "continuation")},
    }
    for name, n in counts.items():
        ctx.count(name, n)
    return counts


def step_sessions(ctx: Ctx) -> dict[str, int]:
    """Sessions, origins, links, views, handoffs and runtime per segment."""
    c = ctx.conn
    c.execute("INSERT OR IGNORE INTO main.principals (id, kind, created_at) VALUES (?, 'system', ?)",
              (LOCAL_PRINCIPAL, ctx.now))
    c.execute(f"""INSERT INTO main.sessions (id, owner_principal_id, created_via, created_at, ended_at, end_reason,
                    title, title_source)
                  SELECT r.id, ?, r.source, r.started_at, t.ended_at, t.end_reason, r.title,
                         {title_source_sql('r.title_source')}
                  FROM w.seg g JOIN old.sessions r ON r.id = g.seg_id
                  JOIN w.seg gt ON gt.sess = g.sess AND gt.tip = 1 JOIN old.sessions t ON t.id = gt.seg_id
                  WHERE g.ord = 0 ORDER BY r.id""", (LOCAL_PRINCIPAL,))
    c.execute(f"""INSERT INTO main.session_origins (session_id, source, created_source, session_key, user_id, chat_id,
                    chat_type, thread_id, display_name, transport_profile, profile_name, origin_text, updated_at)
                  SELECT r.id, r.source, r.created_source, r.session_key, r.user_id, r.chat_id, r.chat_type,
                         r.thread_id, r.display_name, r.transport_profile, r.profile_name, {_origin_text('r')},
                         COALESCE(r.last_activity_at, r.started_at)
                  FROM w.seg g JOIN old.sessions r ON r.id = g.seg_id WHERE g.ord = 0 ORDER BY r.id""")
    c.execute("""INSERT INTO main.links (session_id, kind, from_session_id, created_at)
                 SELECT g.seg_id, g.link_kind, p.sess, g.started_at
                 FROM w.seg g LEFT JOIN w.seg p ON p.seg_id = g.parent_seg
                 WHERE g.ord = 0 AND g.parent_seg IS NOT NULL ORDER BY g.seg_id""")
    c.execute("""INSERT INTO main.session_views (principal_id, session_id, pinned, archived, hidden, last_read_at,
                   project_id, updated_at)
                 SELECT ?, g.sess, CASE WHEN t.pinned THEN 1 ELSE 0 END,
                        CASE WHEN t.auto_archived THEN 'auto' WHEN t.archived THEN 'user' END,
                        CASE WHEN t.hidden THEN 1 ELSE 0 END, t.last_read_at, t.project_id,
                        COALESCE(t.last_activity_at, t.started_at)
                 FROM w.seg g JOIN old.sessions t ON t.id = g.seg_id
                 WHERE g.tip = 1 AND (t.pinned OR t.archived OR t.auto_archived OR t.hidden OR t.last_read_at IS NOT NULL
                                      OR t.project_id IS NOT NULL)
                 ORDER BY g.sess""", (LOCAL_PRINCIPAL,))
    c.execute(f"""INSERT INTO main.handoffs (session_id, state, platform, error, requested_at, updated_at)
                  SELECT g.sess, t.handoff_state, t.handoff_platform, substr(t.handoff_error, 1, 500),
                         COALESCE(t.last_activity_at, t.started_at), COALESCE(t.last_activity_at, t.started_at)
                  FROM w.seg g JOIN old.sessions t ON t.id = g.seg_id
                  WHERE t.handoff_state IN ({_HANDOFF_STATES}) AND g.ord = (SELECT MAX(g2.ord) FROM w.seg g2
                    JOIN old.sessions t2 ON t2.id = g2.seg_id WHERE g2.sess = g.sess AND t2.handoff_state IS NOT NULL)
                  ORDER BY g.sess""")
    # A store whose gateway has not reconciled optional columns lacks them (legacy ``READER_OPTIONAL_COLUMNS``).
    old_cols = {r[1] for r in c.execute("PRAGMA old.table_info(sessions)")}
    clock = "s.turn_started_at" if "turn_started_at" in old_cols else "NULL"
    comp_count = "COALESCE(s.compression_count, 0)" if "compression_count" in old_cols else "0"
    c.execute(f"""INSERT INTO main.session_runtime (session_id, activity_at, activity_description, activity_provenance,
                   turn_started_at, compaction_cooldown_until, compaction_error, compaction_fallback_streak,
                   compaction_ineffective_count, compaction_overload_streak, compaction_count,
                   compaction_recovery_deadline, prompt_cache_clock_json, updated_at)
                 SELECT s.id, s.last_activity_at, s.last_activity_description, s.last_activity_provenance, {clock},
                        s.compression_failure_cooldown_until, s.compression_failure_error,
                        COALESCE(s.compression_fallback_streak, 0), COALESCE(s.compression_ineffective_count, 0),
                        COALESCE(s.compression_overload_streak, 0), {comp_count}, s.compression_recovery_deadline,
                        s.prompt_cache_clock, COALESCE(s.last_activity_at, s.started_at)
                 FROM w.seg g JOIN old.sessions s ON s.id = g.seg_id
                 WHERE s.last_activity_at IS NOT NULL OR s.last_activity_description IS NOT NULL
                   OR s.last_activity_provenance IS NOT NULL OR {clock} IS NOT NULL
                   OR s.compression_failure_cooldown_until IS NOT NULL
                   OR s.compression_failure_error IS NOT NULL OR COALESCE(s.compression_fallback_streak, 0) != 0
                   OR COALESCE(s.compression_ineffective_count, 0) != 0 OR COALESCE(s.compression_overload_streak, 0) != 0
                   OR {comp_count} != 0
                   OR s.compression_recovery_deadline IS NOT NULL OR s.prompt_cache_clock IS NOT NULL
                 ORDER BY s.id""")
    counts = {
        "sessions_written": ctx.one("SELECT COUNT(*) FROM main.sessions"),
        "links": ctx.one("SELECT COUNT(*) FROM main.links"),
        "links_parent_gone": ctx.one("SELECT COUNT(*) FROM main.links WHERE from_session_id IS NULL"),
        "origin_json_invalid": ctx.one("SELECT COUNT(*) FROM old.sessions WHERE origin_json IS NOT NULL"
                                       " AND NOT json_valid(origin_json)"),
        "title_source_unmapped": ctx.one("SELECT COUNT(*) FROM old.sessions WHERE title_source IS NOT NULL"
                                         " AND title_source NOT IN ('llm', 'user', 'auto', 'derived')"),
        "views": ctx.one("SELECT COUNT(*) FROM main.session_views"),
        "handoffs": ctx.one("SELECT COUNT(*) FROM main.handoffs"),
        "handoff_state_unmapped": ctx.one(f"SELECT COUNT(*) FROM old.sessions WHERE handoff_state IS NOT NULL"
                                          f" AND handoff_state NOT IN ({_HANDOFF_STATES})"),
        "handoff_error_truncated": ctx.one("SELECT COUNT(*) FROM old.sessions WHERE length(handoff_error) > 500"),
        "session_runtime": ctx.one("SELECT COUNT(*) FROM main.session_runtime"),
    }
    for name, n in counts.items():
        ctx.count(name, n)
    return counts


def _remapped_config(ctx: Ctx, sess: str, text: Any) -> Any:
    """``text`` with an integer ``_fork_after_row_id`` (a legacy ``messages.id`` of the branch's copied rows) moved to
    the migrated entry id of the session's last row at or before it (0 when none); any other config verbatim."""
    config = json.loads(text)
    fork = config.get(FORK_AFTER) if isinstance(config, dict) else None
    if not isinstance(fork, int) or isinstance(fork, bool):
        return text
    config[FORK_AFTER] = int(ctx.one("SELECT COALESCE(MAX(ent_id), 0) FROM w.ent WHERE sess = ? AND old_id <= ?",
                                     (sess, fork)))
    return json.dumps(config)


def _facets(ctx: Ctx, row: Any) -> dict[str, Any]:
    return {
        "system_prompt": row["system_prompt"],
        "tools_json": row["tools"] if row["tools_valid"] else None,
        "model": row["model"],
        "model_config_json": _remapped_config(ctx, row["sess"], row["model_config"]) if row["config_valid"] else None,
        "cwd": row["cwd"],
        "git_repo_root": row["git_repo_root"],
        "git_branch": row["git_branch"],
    }


def step_prefixes(ctx: Ctx) -> dict[str, int]:
    """One content-addressed prefix per segment by the provider's rule (sha256 of the canonical JSON of ``FACETS``);
    NULL facets stay NULL, lineage markers stay in the config and a branch's fork marker is moved to the migrated
    message ids (``_remapped_config``). Each distinct prompt and tools text is stored once in its body table by the
    sha256 of the text, before the prefix row naming it (an unset text has no body). Runs after ``plan``, which
    numbers the entries."""
    c = ctx.conn
    rows = c.execute("""
        SELECT g.seg_id, g.sess, s.started_at, COALESCE(sp.prompt, s.system_prompt) AS system_prompt,
               COALESCE(tp.prompt, s.tool_names) AS tools, json_valid(COALESCE(tp.prompt, s.tool_names)) AS tools_valid,
               s.model, s.model_config, json_valid(s.model_config) AS config_valid, s.cwd, s.git_repo_root, s.git_branch
        FROM w.seg g JOIN old.sessions s ON s.id = g.seg_id
        LEFT JOIN old.system_prompts sp ON sp.hash = s.system_prompt_hash
        LEFT JOIN old.system_prompts tp ON tp.hash = s.tool_names
        ORDER BY g.sess, g.ord""").fetchall()
    tools_invalid = config_invalid = remapped = 0
    for row in rows:
        values = _facets(ctx, row)
        tools_invalid += row["tools"] is not None and not row["tools_valid"]
        config_invalid += row["model_config"] is not None and not row["config_valid"]
        remapped += values["model_config_json"] is not None and values["model_config_json"] != row["model_config"]
        sha = hashlib.sha256(canonical_json(values).encode("utf-8", "surrogatepass")).hexdigest()
        cells = prefix_cells(values)
        if values["system_prompt"] is not None:
            c.execute("INSERT OR IGNORE INTO main.prefix_prompts (sha256, system_prompt) VALUES (?, ?)",
                      (cells[0], values["system_prompt"]))
        if values["tools_json"] is not None:
            c.execute("INSERT OR IGNORE INTO main.prefix_tools (sha256, tools_json) VALUES (?, ?)",
                      (cells[1], values["tools_json"]))
        c.execute(f"INSERT OR IGNORE INTO main.prefixes (sha256, {', '.join(PREFIX_COLUMNS)}, created_at)"
                  f" VALUES (?, {', '.join('?' * len(PREFIX_COLUMNS))}, ?)", (sha, *cells, row["started_at"]))
        c.execute("UPDATE w.seg SET prefix_sha = ? WHERE seg_id = ?", (sha, row["seg_id"]))
    counts = {"prefixes": ctx.one("SELECT COUNT(*) FROM main.prefixes"),
              "prefix_prompts": ctx.one("SELECT COUNT(*) FROM main.prefix_prompts"),
              "prefix_tools": ctx.one("SELECT COUNT(*) FROM main.prefix_tools"), "tools_json_invalid": tools_invalid,
              "model_config_invalid": config_invalid, "fork_markers_remapped": remapped}
    for name, n in counts.items():
        ctx.count(name, n)
    return counts


_PLAN_DDL = """
CREATE TABLE IF NOT EXISTS w.mrow(old_id INTEGER PRIMARY KEY, seg TEXT NOT NULL, sess TEXT NOT NULL,
  segord INTEGER NOT NULL, cls TEXT NOT NULL, summary INTEGER NOT NULL, observed INTEGER NOT NULL, ts REAL,
  rn INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS w.mrow_seg_rn ON mrow(seg, rn);
CREATE TABLE IF NOT EXISTS w.run(seg TEXT NOT NULL, kind TEXT NOT NULL, a_old INTEGER, b_old INTEGER, a_rn INTEGER,
  b_rn INTEGER, ts REAL, rewind INTEGER NOT NULL DEFAULT 0, summary_old INTEGER);
CREATE TABLE IF NOT EXISTS w.ent0(sess TEXT, segord INTEGER, k1 INTEGER, k2 INTEGER, kind TEXT, old_id INTEGER,
  seg TEXT, edit_op TEXT, a_old INTEGER, b_old INTEGER, created_at REAL, src INTEGER);
CREATE TABLE IF NOT EXISTS w.ent(ent_id INTEGER PRIMARY KEY, sess TEXT NOT NULL, seq INTEGER NOT NULL,
  kind TEXT NOT NULL, old_id INTEGER, seg TEXT, edit_op TEXT, from_seq INTEGER, to_seq INTEGER, created_at REAL,
  a_old INTEGER, b_old INTEGER, src INTEGER, hide_display INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS w.calls(sess TEXT NOT NULL, call_id TEXT NOT NULL, seq INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS w.twin(old_id INTEGER PRIMARY KEY, owner INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS w.carry(orig INTEGER PRIMARY KEY, copy INTEGER NOT NULL);
"""

# A legacy in-place prune (``prune_rewrite.py``) rewrote a live row under its own id and inserted an archived twin
# of its pre-prune self with a later id, sharing the row's display slot and uid. A twin is an archived row whose slot
# is held by an earlier visible row (the owner, slot = its own id) of the same uid, time and role and another stored
# identity: the row it was pruned from.
_TWINS_SQL = """
INSERT INTO w.twin(old_id, owner)
SELECT t.id, o.id FROM old.messages t JOIN w.seg g ON g.seg_id = t.session_id
JOIN old.messages o ON o.id = t.display_order AND o.display_order = o.id
WHERE t.active = 0 AND t.compacted = 1 AND o.id < t.id AND o.session_id = t.session_id
  AND (o.active = 1 OR o.compacted = 1) AND t.message_uid IS NOT NULL AND o.message_uid = t.message_uid
  AND o.timestamp IS t.timestamp AND o.role = t.role AND o.display_identity IS NOT t.display_identity
ORDER BY t.id
"""


_CLASS_SQL = ("CASE WHEN m.active = 1 AND m.compacted = 0 THEN 'A' WHEN m.active = 0 AND m.compacted = 1 THEN 'C'"
              " WHEN m.active = 0 AND m.compacted = 0 THEN 'R' ELSE 'X' END")


def _runs(ctx: Ctx) -> None:
    c = ctx.conn
    c.execute("""INSERT INTO w.run(seg, kind, a_old, b_old, a_rn, b_rn, ts)
                 SELECT seg, 'R', MIN(old_id), MAX(old_id), MIN(rn), MAX(rn), MAX(ts) FROM (SELECT seg, old_id, rn, ts,
                   rn - ROW_NUMBER() OVER (PARTITION BY seg ORDER BY rn) grp FROM w.mrow WHERE cls = 'R')
                 GROUP BY seg, grp ORDER BY seg, MIN(rn)""")
    c.execute("""UPDATE w.run SET rewind = 1 WHERE rowid IN (SELECT x.rid FROM (SELECT rowid rid, seg,
                   ROW_NUMBER() OVER (PARTITION BY seg ORDER BY b_rn DESC) k FROM w.run WHERE kind = 'R') x
                 JOIN old.sessions s ON s.id = x.seg WHERE x.k <= COALESCE(s.rewind_count, 0))""")
    c.execute("""INSERT INTO w.run(seg, kind, a_old, b_old, a_rn, b_rn, ts)
                 SELECT seg, 'N', MIN(old_id), MAX(old_id), MIN(rn), MAX(rn), MAX(ts) FROM (SELECT seg, old_id, rn, ts,
                   cls, rn - ROW_NUMBER() OVER (PARTITION BY seg ORDER BY rn) grp FROM w.mrow WHERE cls != 'A')
                 GROUP BY seg, grp HAVING SUM(cls = 'C') > 0 ORDER BY seg, MIN(rn)""")
    c.execute("""UPDATE w.run SET summary_old = (SELECT r.old_id FROM w.mrow r WHERE r.seg = run.seg
                   AND r.rn = run.b_rn + 1 AND r.summary = 1) WHERE kind = 'N'""")


def _entries(ctx: Ctx) -> None:
    c = ctx.conn
    # A row a prune rewrote holds its first pre-prune version (its earliest twin's cells); each twin's place carries a
    # prune_rewrite edit holding the version after it (the next twin's cells, the row's own for the last).
    c.execute("""INSERT INTO w.ent0(sess, segord, k1, k2, kind, old_id, seg, a_old, b_old, created_at, src)
                 SELECT r.sess, r.segord, r.old_id, 0, CASE WHEN u.summary_old IS NOT NULL THEN 'compaction'
                          WHEN r.observed THEN 'observation' ELSE 'message' END, r.old_id, r.seg, u.a_old, u.b_old, r.ts,
                        COALESCE((SELECT MIN(t.old_id) FROM w.twin t WHERE t.owner = r.old_id), r.old_id)
                 FROM w.mrow r LEFT JOIN w.run u ON u.kind = 'N' AND u.summary_old = r.old_id""")
    c.execute("""INSERT INTO w.ent0(sess, segord, k1, k2, kind, seg, edit_op, a_old, b_old, created_at, src)
                 SELECT r.sess, r.segord, t.old_id, 0, 'edit', r.seg, 'prune_rewrite', t.owner, t.owner, r.ts,
                        COALESCE((SELECT MIN(n.old_id) FROM w.twin n WHERE n.owner = t.owner AND n.old_id > t.old_id),
                                 t.owner)
                 FROM w.twin t JOIN w.mrow r ON r.old_id = t.owner""")
    c.execute("""INSERT INTO w.ent0(sess, segord, k1, k2, kind, seg, edit_op, a_old, b_old, created_at)
                 SELECT r.sess, r.segord, r.old_id, 1, 'edit', r.seg, 'deactivate', r.old_id, r.old_id, r.ts
                 FROM w.mrow r WHERE r.cls = 'X' OR (r.cls = 'R' AND NOT EXISTS (SELECT 1 FROM w.run u
                   WHERE u.kind = 'R' AND u.rewind = 1 AND u.seg = r.seg AND r.rn BETWEEN u.a_rn AND u.b_rn))""")
    for kind, k2, where in (("rewind", 2, "u.kind = 'R' AND u.rewind = 1"),
                            ("prune", 3, "u.kind = 'N' AND u.summary_old IS NULL")):
        c.execute(f"""INSERT INTO w.ent0(sess, segord, k1, k2, kind, seg, a_old, b_old, created_at)
                      SELECT g.sess, g.ord, u.b_old, {k2}, '{kind}', u.seg, u.a_old, u.b_old, u.ts
                      FROM w.run u JOIN w.seg g ON g.seg_id = u.seg WHERE {where}""")
    c.execute("""INSERT INTO w.ent0(sess, segord, k1, k2, kind, seg, created_at)
                 SELECT g.sess, g.ord, COALESCE((SELECT MIN(r.old_id) FROM w.mrow r WHERE r.seg = g.seg_id), 0), -1,
                        'prefix', g.seg_id, g.started_at FROM w.seg g""")
    c.execute("""INSERT INTO w.ent(ent_id, sess, seq, kind, old_id, seg, edit_op, a_old, b_old, created_at, src)
                 SELECT ROW_NUMBER() OVER (ORDER BY sess, segord, k1, k2), sess,
                        ROW_NUMBER() OVER (PARTITION BY sess ORDER BY segord, k1, k2),
                        kind, old_id, seg, edit_op, a_old, b_old, created_at, src FROM w.ent0""")
    c.execute("DELETE FROM w.ent0")
    c.execute("CREATE UNIQUE INDEX IF NOT EXISTS w.ent_old ON ent(old_id) WHERE old_id IS NOT NULL")
    c.execute("CREATE INDEX IF NOT EXISTS w.ent_sess_seq ON ent(sess, seq)")
    c.execute("""UPDATE w.ent SET from_seq = (SELECT e.seq FROM w.ent e WHERE e.old_id = ent.a_old),
                   to_seq = CASE WHEN kind = 'compaction' THEN seq - 1
                                 ELSE (SELECT e.seq FROM w.ent e WHERE e.old_id = ent.b_old) END
                 WHERE a_old IS NOT NULL""")


def split_id_sql(expr: str) -> str:
    """A tool call id's pairing key (``split("|", 1)[0].strip()``)."""
    return (f"trim(CASE WHEN instr({expr}, '|') > 0 THEN substr({expr}, 1, instr({expr}, '|') - 1) ELSE {expr} END,"
            f" {_WS})")


def call_id_sql(value: str) -> str:
    """``coalesce_tool_call_id`` of the JSON object ``value`` (a ``json_each`` value): the first non-blank of
    ``call_id`` and ``id``, cut at a bridge id's ``|``; NULL when neither is a non-blank string."""
    ids = [f"(CASE WHEN json_type({value}, '$.{key}') = 'text' THEN trim(json_extract({value}, '$.{key}'), {_WS}) END)"
           for key in ("call_id", "id")]
    picked = f"(CASE WHEN {ids[0]} <> '' THEN {ids[0]} WHEN {ids[1]} <> '' THEN {ids[1]} END)"
    return f"COALESCE(NULLIF({split_id_sql(picked)}, ''), {picked})"


def _calls(ctx: Ctx) -> int:
    """The tool calls every entry carries, by the provider's pairing key (``w.calls``), in one statement."""
    c = ctx.conn
    c.execute(f"""INSERT INTO w.calls(sess, call_id, seq)
                  SELECT e.sess, {call_id_sql('j.value')}, e.seq
                  FROM w.ent e JOIN old.messages m ON m.id = e.src, json_each(m.tool_calls) j
                  WHERE (e.old_id IS NOT NULL OR e.edit_op = 'prune_rewrite') AND json_valid(m.tool_calls)
                    AND json_type(m.tool_calls) = 'array' AND j.type = 'object'
                    AND {call_id_sql('j.value')} IS NOT NULL""")
    c.execute("CREATE INDEX IF NOT EXISTS w.calls_sess ON calls(sess, call_id, seq)")
    return ctx.one("SELECT COUNT(*) FROM w.calls")


#: The stored cells a display shows: two rows equal in all of them display the same message.
DISPLAY_CELLS = ("role", "content", "tool_calls", "tool_name", "display_kind", "display_metadata")
# The slot columns, and the rest of main's display dedupe key (``_display_dedupe_key``).
_DISPLAY_COLS = ("id", "display_order", "active", "timestamp", "tool_call_id", "api_content", "message_uid", "compacted",
                 "_compressed_summary")


_Slots = list[tuple[int, list[int]]]


def _legacy_display_slots(src: Any, sid: str) -> tuple[_Slots, dict[int, tuple]]:
    """Legacy's display read of one session as ``(shown row id, its slot's rows)`` in display order, by main's own
    rule on ``src`` (a connection on the legacy file): an indexed session groups its live and compaction-archived rows
    by the slot main's read projects from the stored ``display_order`` (``uid_projection.slot_sql``) and shows each
    slot's row ``_display_rows_from_conn`` picks; an unindexed one (a
    shown row with no ``display_order`` or ``display_identity``, which the read-only provider never backfills) groups
    them by recomputed identity, the live copy, else the newest, shown at its first row's place
    (``legacy_display_page_with_cursor``), an admitted occurrence shown as its uid's live row (``resolve_uid_rows``). A
    slot's rows are its live or archived rows in id order. Also returns every such row's ``DISPLAY_CELLS`` by id."""
    from persistence.sqlite.conversation._store.messages import (
        _display_dedupe_key, _display_identity, _display_rows_from_conn, _is_model_only_row)
    from persistence.sqlite.conversation._store.messages_sql import _DISPLAY_INDEX_MISSING_SQL
    from persistence.sqlite.conversation._store.uid_projection import choose, slot_sql

    rows = src.execute(f"SELECT {', '.join(dict.fromkeys(_DISPLAY_COLS + DISPLAY_CELLS))},"
                       f" {slot_sql('messages')} AS display_slot FROM messages"
                       " WHERE session_id = ? AND (active = 1 OR compacted = 1) ORDER BY id", (sid,)).fetchall()
    cells = {int(row["id"]): tuple(row[k] for k in DISPLAY_CELLS) for row in rows}
    groups: dict[Any, list[int]] = {}
    if src.execute(_DISPLAY_INDEX_MISSING_SQL, (sid,)).fetchone() is None:
        for row in rows:
            groups.setdefault(row["display_slot"], []).append(int(row["id"]))
        return [(int(r["id"]), groups[r["display_order"]]) for r in _display_rows_from_conn(src, sid)], cells
    from persistence.sqlite.conversation._store import legacy_display as main_display

    # Main's unindexed rule (``legacy_display_page_with_cursor``): later copies and unadmitted uids are not shown, and
    # an occurrence or a row with no uid is its own slot (main a22511c4b61, 4ff2f59bca6).
    copies = main_display.legacy_copy_filter(src)
    shown_as: dict[int, int] = {}
    if copies:
        copies += main_display.uid_admit_sql(src, "messages", indexed=False)
        kept = {int(r[0]) for r in src.execute(f"SELECT id FROM messages NOT INDEXED WHERE session_id = ?"
                                               f" AND (active = 1 OR compacted = 1){copies}", (sid,))}
        rows = [row for row in rows if int(row["id"]) in kept]
        # The page shows an admitted occurrence as its uid's one live row (``resolve_uid_rows``, main c428737fbc8).
        uids = uid_groups(src, sid, rows, indexed=False)
        shown_as = {int(row["id"]): choose(group, int(row["id"]))[1] or int(row["id"]) for row in rows
                    if (group := uids.get(row["message_uid"])) is not None and main_display.is_occurrence(row)}
    best: dict[bytes, tuple[int, int]] = {}
    for row in rows:
        if _is_model_only_row(None, row):  # ty: ignore[invalid-argument-type]  # holder unread
            continue
        identity = _display_identity(("slot", row["id"]) if copies and (
            not row["message_uid"] or main_display.is_occurrence(row))
            else _display_dedupe_key(None, row))  # ty: ignore[invalid-argument-type]  # holder unread
        groups.setdefault(identity, []).append(int(row["id"]))
        best[identity] = max(best.get(identity, (-1, -1)), (int(row["active"]), int(row["id"])))
    return [(shown_as.get(best[identity][1], best[identity][1]), ids) for identity, ids in groups.items()], cells


def uid_groups(src: Any, sid: str, rows: Any, *, indexed: bool) -> dict[str, Any]:
    """Main's uid projection groups (``uid_projection._groups_of``: each uid's display occurrences, first id, live
    ids, earliest time) of the uids ``rows`` hold as occurrences, read off the legacy file ``src``."""
    from persistence.sqlite.conversation._store.uid_projection import _groups_of, is_occurrence

    uids = sorted({row["message_uid"] for row in rows if is_occurrence(row)})
    return _groups_of(src, sid, uids, indexed=indexed)


def _shown_rows(slots: _Slots, cells: dict[int, tuple], twins: dict[int, int], shown_ok: set[int]) -> list[int]:
    """The rows sqlite-v2 shows for legacy's display ``slots`` (in legacy order): each slot's message as the earliest
    row of the slot holding the shown row's ``DISPLAY_CELLS`` (a copy the newest-wins pick passed over keeps the
    slot's place); a prune twin as the row it was pruned from (``twins``: the archived pre-prune body is no row on
    sqlite-v2). A row outside ``shown_ok`` (an ambiguous ``(1, 1)`` row, read as rewound) shows nothing."""
    out = []
    for shown, ids in slots:
        shown = twins.get(shown, shown)
        if shown not in shown_ok:
            continue
        same = [i for i in ids if i in shown_ok and i not in twins and cells.get(i) == cells.get(shown)]
        out.append(min(same, default=shown))
    return out


#: The legacy columns ``carried_copy`` reads.
CARRY_COLS = ("id", "message_uid", "timestamp", "active", "compacted", "_compressed_summary", "role")


def carried_copy(owner: Any, row: Any) -> bool:
    """Whether legacy row ``row`` (a mapping of ``CARRY_COLS``) is a live copy legacy's indexed display read shows in
    the slot of ``owner``, a compaction-archived earlier occurrence of its uid: main's uid projection shows a uid with
    one live row once, as that row, in its first occurrence's slot, at the earliest time (``uid_projection.choose``,
    ``with_timestamp``; main c428737fbc8, 98451e19046), whatever slot the copy's ``display_order`` names (main's
    ``slot_sql``, 89fb4849ebd, sends a live copy back to its own since ab5ae6d899c). sqlite-v2 writes such a pair as
    its own compaction does: the owner shown in its slot, a ``display`` edit over it carrying the live-carry marker and
    the copy's cells, the copy hidden. A summary row (a compaction entry on sqlite-v2) is never one, nor a pair whose
    role differs (an entry's column, which no edit carries)."""
    if owner is None or row is None:
        return False
    return (bool(owner["message_uid"]) and owner["message_uid"] == row["message_uid"] and owner["id"] < row["id"]
            and (owner["active"], owner["compacted"], row["active"], row["compacted"]) == (0, 1, 1, 0)
            and not owner["_compressed_summary"] and not row["_compressed_summary"] and owner["role"] == row["role"])


def carry_owner(group: Any, raw: Any, shown: int, ids: list[int]) -> Any:
    """The owner of the carried pair legacy's display shows in a slot whose rows are ``ids``, as the live row
    ``shown`` of a uid whose projection group (``uid_groups``) is ``group``, else None: the uid has that one live row,
    the slot is its first occurrence's (an earlier copy linked into it is hidden with it) and that occurrence is a
    ``carried_copy``'s owner. Main shows that live row there whatever its identity and other cells (c428737fbc8,
    89fb4849ebd, ab5ae6d899c), so every such pair is carried and the ``display`` edit carries the copy's own cells
    (``_fwd_entries._carry_parts``; 036 N2 ruling 2026-12-23, which withdrew the 2026-12-18 narrowing). ``raw`` maps a
    legacy row id to its row (every column)."""
    if group is None or group.live_ids != {shown} or group.first_id not in ids or group.first_id == shown:
        return None
    owner, row = raw.get(group.first_id), raw.get(shown)
    if owner is None or row is None or not carried_copy(owner, row):
        return None
    return group.first_id


def _carries(src: Any, sid: str, slots: _Slots, rows: set[int],
             twins: dict[int, int]) -> list[tuple[int, int, list[int]]]:
    """``(owner, copy, slot rows)`` of each slot whose shown row is carried into it (``carry_owner``), both carried
    rows and neither a prune twin."""
    from persistence.sqlite.conversation._store.messages_sql import _DISPLAY_INDEX_MISSING_SQL

    indexed = src.execute(_DISPLAY_INDEX_MISSING_SQL, (sid,)).fetchone() is None
    raw = {int(r["id"]): r for r in src.execute(
        "SELECT * FROM messages WHERE session_id = ? AND (active = 1 OR compacted = 1)", (sid,))}
    groups = uid_groups(src, sid, raw.values(), indexed=indexed)
    out = []
    for shown, ids in slots:
        row = raw.get(shown)
        owner = carry_owner(groups.get(row["message_uid"]) if row is not None else None, raw, shown, ids)
        if owner is None or shown in twins or owner in twins or not {shown, owner} <= rows:
            continue
        out.append((owner, shown, ids))
    return out


def _kept(row_id: int, uid: Any, summary: Any, classes: dict[int, str], cells: dict[int, tuple]) -> bool:
    """Whether main's ``slot_sql`` keeps legacy row ``row_id`` in a slot of its own uid its ``display_order`` names: an
    archived row (class ``C``), or a row that is no occurrence of its uid (``uid_projection.is_occurrence``: an
    in-flight restatement, a model-only row; main 89fb4849ebd)."""
    from persistence.sqlite.conversation._store.uid_projection import is_occurrence

    if classes.get(row_id) == "C":
        return True
    c = cells.get(row_id)
    return c is not None and not is_occurrence({
        "active": 1, "compacted": 0, "message_uid": uid, "_compressed_summary": summary,
        "content": c[DISPLAY_CELLS.index("content")], "display_metadata": c[DISPLAY_CELLS.index("display_metadata")]})


def _placed(slots: _Slots, uids: dict[int, tuple[Any, Any, Any]], rows: set[int], twins: dict[int, int],
            done: set[int], cells: dict[int, tuple]) -> list[tuple[int, int, list[int]]]:
    """``(first row, shown row, slot rows)`` of each slot legacy paints at its first row's place with a summary carrier
    or a row of another uid (``uids``: id to ``(uid, summary flag)``): a summary carrier back-slotted into a row's slot (``slot_sql`` keeps a carrier's slot, main
    89fb4849ebd; the newest live row wins it, ``display_copy_order_sql``, 00016e89fa0), a replay a forward link joins
    to an archived row of equal cells (the group paints at its first archived link, 89fb4849ebd), and an archived row
    linked into the slot of a summary carrier of its own uid (a carrier carried again as a plain row: ``slot_sql`` keeps
    an archived occurrence in a slot of its uid, and a carrier is no occurrence, so the row is its uid's first), and a
    row of the first row's own uid linked into its slot, archived or no occurrence, where the row ``_shown_rows`` would
    show (the slot's earliest row holding the shown row's display cells, ``cells``) is not the first row (a later
    compaction's in-flight restatement linked into the first's: ``slot_sql`` keeps an archived row or a row that is no
    occurrence in a slot of its uid, 89fb4849ebd; the newest row wins, 00016e89fa0). sqlite-v2
    moves no entry, so the first row is shown with a ``display`` edit carrying the shown row's cells and uid, the shown
    row hidden, as a carried pair's owner is (036 port-n3, port-n4, port-loop). Slots ``done`` (carried pairs) and prune
    twins are left. ``uids`` maps a row id to ``(uid, summary flag, kept flag)``, the last whether ``slot_sql`` keeps the
    row in a slot of its uid it links to (archived, or no occurrence)."""
    out = []
    for shown, ids in slots:
        place = min(ids)
        if place in done or shown == place or shown in twins or place in twins or not {shown, place} <= rows:
            continue
        same_uid = uids[shown][0] == uids[place][0] and not uids[shown][1] and not uids[place][1]
        if same_uid and (not uids[shown][2] or min(
                (i for i in ids if i in rows and i not in twins and cells.get(i) == cells.get(shown)), default=shown) == place):
            continue
        out.append((place, shown, ids))
    return out


_CARRY_EDITS = """
INSERT INTO w.ent(ent_id, sess, seq, kind, seg, edit_op, a_old, b_old, from_seq, to_seq, created_at, src)
SELECT ?1 + ROW_NUMBER() OVER (ORDER BY o.sess, o.seq), o.sess,
       x.mx + ROW_NUMBER() OVER (PARTITION BY o.sess ORDER BY o.seq), 'edit', o.seg, 'display', o.old_id, o.old_id,
       o.seq, o.seq, s.created_at, s.old_id
FROM w.carry k JOIN w.ent o ON o.old_id = k.orig JOIN w.ent s ON s.old_id = k.copy
JOIN (SELECT sess, MAX(seq) AS mx FROM w.ent GROUP BY sess) x ON x.sess = o.sess
ORDER BY o.sess, o.seq"""


def _carry_edits(ctx: Ctx) -> int:
    """One ``display`` edit entry over each carried pair's owner (``w.carry``), appended after every other entry: the
    newest seq of its session and an id past every other entry's, so no other entry's seq or id moves. Its parts
    (``_fwd_entries``) are the live-carry marker naming the copy's entry and the copy's display cells that differ."""
    c = ctx.conn
    if not ctx.one("SELECT COUNT(*) FROM w.carry"):
        return 0
    c.execute(_CARRY_EDITS, (int(ctx.one("SELECT MAX(ent_id) FROM w.ent")),))
    return int(ctx.one("SELECT COUNT(*) FROM w.carry"))


def _source(ctx: Ctx) -> Any:
    """A read-only connection on the legacy file attached as ``old``."""
    import sqlite3

    path = next(row[2] for row in ctx.conn.execute("PRAGMA database_list") if row[1] == "old")
    conn = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro&immutable=1", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _mark_display_hidden(ctx: Ctx) -> tuple[int, int]:
    """``hide_display = 1`` in ``w.ent`` on every live or archived row of a session that legacy's display read does not
    show (``_shown_rows`` over ``_legacy_display_slots``), so ``_fwd_entries`` stamps ``audience = 'model'`` on its
    content part and a sqlite-v2 DISPLAY read stays one bounded SQL query showing legacy's display set. Only a session
    with a compaction-archived row, a model-only row, an unindexed row or a row outside its own slot can hide one. A
    slot whose shown row is a ``carried_copy`` shows its owner instead and hides the rest, the pair named in
    ``w.carry`` for its ``display`` edit (``_carry_edits``). Returns ``(rows hidden, pairs carried)``."""
    from contextlib import closing

    from session_rules.turns import MODEL_ONLY_DISPLAY_METADATA_KEY

    c = ctx.conn
    candidates = [r[0] for r in c.execute(
        """SELECT DISTINCT g.seg_id FROM w.seg g JOIN old.messages m ON m.session_id = g.seg_id
           WHERE (m.active = 1 OR m.compacted = 1) AND (m.compacted = 1 OR m.display_order IS NULL
             OR m.display_identity IS NULL OR m.display_order != m.id
             OR (m.display_metadata IS NOT NULL AND instr(m.display_metadata, ?) > 0))
           ORDER BY g.seg_id""", (MODEL_ONLY_DISPLAY_METADATA_KEY,))]
    hidden: list[tuple[int]] = []
    carried: list[tuple[int, int]] = []
    with closing(_source(ctx)) as src:
        for seg in candidates:
            slots, cells = _legacy_display_slots(src, seg)
            classes = dict(c.execute("SELECT old_id, cls FROM w.mrow WHERE seg = ? AND cls IN ('A', 'C')", (seg,)))
            rows = set(classes)
            twins = dict(c.execute("SELECT t.old_id, t.owner FROM w.twin t JOIN w.mrow r ON r.old_id = t.owner"
                                   " WHERE r.seg = ?", (seg,)))
            show = set(_shown_rows(slots, cells, twins, rows))
            pairs = _carries(src, seg, slots, rows, twins)
            uids = {int(r[0]): (r[1], r[2], _kept(int(r[0]), r[1], r[2], classes, cells)) for r in src.execute(
                "SELECT id, message_uid, _compressed_summary FROM messages WHERE session_id = ?", (seg,))}
            for owner, copy, ids in pairs + _placed(slots, uids, rows, twins, {owner for owner, _c, _i in pairs}, cells):
                show.difference_update((*ids, copy))
                show.add(owner)
                carried.append((owner, copy))
            hidden += [(old_id,) for old_id in sorted(rows) if old_id not in show]
    if hidden:
        c.executemany("UPDATE w.ent SET hide_display = 1 WHERE old_id = ?", hidden)
    if carried:
        c.executemany("INSERT INTO w.carry(orig, copy) VALUES (?, ?)", carried)
    return len(hidden), len(carried)


def step_plan(ctx: Ctx) -> dict[str, int]:
    """Row classes from the legacy flag pair, the covers and edits that reproduce them, every entry's
    seq (gapless from 1 per session) and ``messages.id``, and the tool call side table."""
    c = ctx.conn
    _script(ctx, _PLAN_DDL)
    for table in ("mrow", "run", "ent0", "ent", "calls", "twin", "carry"):
        c.execute(f"DELETE FROM w.{table}")
    c.execute(_TWINS_SQL)
    c.execute(f"""INSERT INTO w.mrow(old_id, seg, sess, segord, cls, summary, observed, ts, rn)
                  SELECT m.id, m.session_id, g.sess, g.ord, {_CLASS_SQL},
                         CASE WHEN m._compressed_summary THEN 1 ELSE 0 END, CASE WHEN m.observed THEN 1 ELSE 0 END,
                         m.timestamp, ROW_NUMBER() OVER (PARTITION BY m.session_id ORDER BY m.id)
                  FROM old.messages m JOIN w.seg g ON g.seg_id = m.session_id
                  WHERE m.id NOT IN (SELECT old_id FROM w.twin)""")
    _runs(ctx)
    _entries(ctx)
    display_hidden, display_carried = _mark_display_hidden(ctx)
    _carry_edits(ctx)
    classes = dict(c.execute("SELECT cls, COUNT(*) FROM w.mrow GROUP BY cls").fetchall())
    kinds = dict(c.execute("SELECT kind, COUNT(*) FROM w.ent GROUP BY kind").fetchall())
    counts = {f"rows_class_{k}": classes.get(k, 0) for k in "ACRX"}
    counts["display_hidden"] = display_hidden
    if display_carried:
        counts["display_carried"] = display_carried
    counts.update({f"entries_{k}": kinds.get(k, 0) for k in ("message", "observation", "compaction", "prefix",
                                                             "edit", "rewind", "prune")})
    counts["prune_twins"] = ctx.one("SELECT COUNT(*) FROM w.twin")
    counts["orphan_message_rows"] = (ctx.one("SELECT COUNT(*) FROM old.messages") - ctx.one("SELECT COUNT(*) FROM w.mrow")
                                     - counts["prune_twins"])
    counts["rewind_count_shortfall"] = ctx.one(
        """SELECT COALESCE(SUM(MAX(COALESCE(s.rewind_count, 0) - (SELECT COUNT(*) FROM w.run u WHERE u.kind = 'R'
             AND u.seg = g.seg_id), 0)), 0) FROM w.seg g JOIN old.sessions s ON s.id = g.seg_id""")
    counts["unknown_roles_mapped_to_system"] = ctx.one(
        "SELECT COUNT(*) FROM w.mrow r JOIN old.messages m ON m.id = r.old_id"
        " WHERE m.role NOT IN ('system', 'user', 'assistant', 'tool')")
    counts["tool_calls"] = _calls(ctx)
    for name, n in counts.items():
        ctx.count(name, n)
    return counts

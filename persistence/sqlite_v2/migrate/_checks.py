"""The post-migration checks (phase P6) and their reverse variant.

``run_checks(backup, staged)`` compares the legacy backup with the staged sqlite-v2 files; ``run_reverse_checks(v2_dir,
legacy)`` compares a sqlite-v2 store with the legacy file a reverse migration wrote from it. Both are read-only and
independent of the migrator's ``work.db``: each side is what its own provider presents through its repositories (the
contract), plus plain SQL over the files for set facts. Four checks share a helper with the migration, so they cannot
find a mistake in it: M6 (``_reverse.attribution``), M7 (``_fwd_plan.DISPLAY_CELLS``), M15 (``_ledgers``) and M16
(``_fwd_rows``). On a store of more than ``_TRANSCRIPT_SAMPLE`` sessions M4, M7, M9 and M1's counts per session read the
sessions ``_sample`` picks; M10 searches sampled words on every store. Every check returns pass, counts and up to five
examples; a check that raises fails with the error as its example. The checks hold one session's rows at a time.

Named differences (fields a migration recomputes, never compared): the row id and session id of a stored row (its
place: a folded segment's rows live in their session), the session counters the provider derives (N7
``message_count``/``tool_call_count``, N8 ``rewind_count``), N5 ``git_metadata_generation``, N6 ``transcript_revision``,
the runtime revision and generation, the prompt pin's content hash and the config text (the fork marker names migrated
ids). An ambiguous legacy flag pair ``(1, 1)`` (an X row) reads as rewound on sqlite-v2 (N11).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from contextlib import ExitStack, closing
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional

from persistence.conversation.search import FTS_TOOL_CONTENT_PREFIX_CHARS

from .. import _ddl
from ..ddl.state import (
    RECEIPT_PATHS, RECEIPT_TYPED, TURN_PATHS, TURN_TYPED, duplicated_member, receipt_typed_text, turn_typed,
)
from ..admin import _integrity
from ..authority._subagents import OWED_IN_RECORD, record_columns
from . import _ledgers as lg
from ._check_sides import Api, LegacySide, V2Side, connect_ro, with_seen
from ._reverse import ATTRIBUTION_COLUMNS, attribution

__all__ = ["CHECK_NAMES", "run_checks", "run_reverse_checks"]

Result = tuple[bool, dict[str, Any], list[Any]]
CHECK_NAMES = ("C0", "M1", "M4", "M6", "M7", "M8", "M9", "M10", "M11", "M12", "M13", "M14", "M15", "M16")
_EXAMPLES = 5
_SEARCH_WORDS = 20
_SEARCH_LIMIT = 10_000
# M10 probes words of legacy's first prune twins before its sample, until one compared word hits a twin (C7's
# documents); a store holding twins fails M10 when none does.
_TWIN_PROBES = 20
_TRANSCRIPT_SAMPLE = 200
# A large store's transcript sample: seeded sessions, plus compacted and rewound ones (``_sample``).
_SAMPLE_RANDOM = 400
_SAMPLE_COMPACTED = 150
_SAMPLE_REWOUND = 30
# Every legacy session holding a uid on more than one live or archived row: the pairs main's uid projection folds
# (``uid_projection.choose``, main c428737fbc8), where both directions' display placement is decided (port-rev).
_DUP_UID = ("SELECT DISTINCT session_id FROM (SELECT session_id FROM messages WHERE message_uid IS NOT NULL"
            " AND message_uid != '' AND (active = 1 OR compacted = 1) GROUP BY session_id, message_uid"
            " HAVING COUNT(*) > 1)")
_WORD = re.compile(r"[A-Za-z]{5,}")
# A word-index token (letters and digits; ``_`` and everything else separate) and the tokens M10 probes a twin with.
_TOKEN = re.compile(r"[^\W_]+")
_PROBE_WORD = re.compile(r"[a-z]{5,}")
# Wire-row keys that are a row's place, not its cells; the flag pair is M9's.
_ROW_PLACE = frozenset({"id", "session_id", "active", "compacted", "display_identity", "display_order"})
_USAGE_FIELDS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens", "reasoning_tokens",
                 "api_call_count", "billing_provider", "billing_base_url", "billing_mode", "cost_status",
                 "cost_source", "pricing_version")
_COST_FIELDS = ("estimated_cost_usd", "actual_cost_usd")
_SESSION_NAMED = frozenset({"message_count", "tool_call_count", "rewind_count", "git_metadata_generation",
                            "transcript_revision", "runtime_revision", "runtime_generation", "system_prompt_hash",
                            "model_config", "expiry_finalized"})
# Legacy keys whose fact lives in a typed home (M15, M11, the store row, session_runtime) or is dropped by rule.
_TYPED_KEYS = frozenset({"store_instance_id", "store_created_at_utc", "db_file_generation", "prompt_refresh.epoch",
                         "message_uid_backfill_id", "legacy_refusal_repair_session_cursor",
                         "legacy_refusal_repair_scanned", "legacy_refusal_repair_pending"})
_TYPED_PREFIXES = ("prompt_refresh.epoch:", "gateway.viewer_close.v1:", "fts_", *lg.CARRIED_PREFIXES,
                   *lg.KEPT_RECEIPTS, lg.API_DECLARED_PREFIX)
# Keys a fresh legacy store writes itself: a store made on sqlite-v2 has none of them to give back.
_SEEDED_KEYS = frozenset({"message_uid_backfill", "legacy_refusal_repair", "sessions_list_revision"})


class _Sides:
    def __init__(self, legacy: Path, v2_dir: Path, stack: ExitStack) -> None:
        self.legacy = LegacySide(legacy)
        self.v2 = V2Side(v2_dir)
        self.api = Api(self.legacy.state_db, self.v2.state_db, stack)


def _result(name: str, fn: Callable[[], Result]) -> dict[str, Any]:
    try:
        ok, counts, examples = fn()
    except Exception as exc:  # health: allow BLE001 -- a check that cannot run fails, with the error as its example
        return {"name": name, "pass": False, "counts": {}, "examples": [f"{type(exc).__name__}: {exc}"], "error": True}
    return {"name": name, "pass": bool(ok), "counts": counts, "examples": list(examples)[:_EXAMPLES]}


def _unset(key: str, old: Any, new: Any) -> bool:
    """Named difference: a cell a release before March 2026 (or an import) left NULL beside token counts reads back as
    its empty value; the model is the name main's own usage upkeep gave the row."""
    return old is None and new == {"estimated_cost_usd": 0.0, "billing_provider": "", "billing_base_url": "",
                                   "billing_mode": "", "model": "unknown"}.get(key, old)


def _close(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is b
    return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-6)


# ---- C0: the files ----


def c0_v2(backup: Path, staged: Path) -> Result:
    """The backup still hashes to its manifest (over 128 MiB only its size is compared; the hash and the one quick_check
    were taken with it); per staged file the stamp of ``_ddl.STAMPS``, WAL, and the declared schema whole; on state.db,
    every prefix's prompt and tools body held."""
    faults: list[str] = []
    manifest = Path(backup).parent / "MANIFEST.json"
    if manifest.exists():
        meta = json.loads(manifest.read_text(encoding="utf-8"))
        if not Path(backup).exists() or Path(backup).stat().st_size != meta.get("size"):
            faults.append("backup:size")
        elif Path(backup).stat().st_size <= 128 * 1024 * 1024:
            from ._ledger import sha256_file

            if meta.get("sha256") != sha256_file(backup):
                faults.append("backup:sha256")
    for name in _ddl.FILES:
        path = Path(staged) / name
        if not path.exists():
            faults.append(f"{name}:missing")
            continue
        with closing(connect_ro(path)) as conn:
            stamp = _ddl.STAMPS[name]
            got = (conn.execute("PRAGMA application_id").fetchone()[0], conn.execute("PRAGMA user_version").fetchone()[0])
            if got != (stamp.application_id, stamp.user_version):
                faults.append(f"{name}:stamp:{got}")
            if conn.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
                faults.append(f"{name}:journal_mode")
            if (drift := _ddl.schema_drift(conn, name)) is not None:
                faults.append(f"{name}:schema:{drift}")
            elif name == "state.db":
                faults += _prefix_bodies(conn)
    return not faults, {"faults": len(faults)}, faults


def _prefix_bodies(conn: Any) -> list[str]:
    """A fault per body table naming how many prefixes name a body hash it does not hold (an unset text names none)."""
    faults = []
    for table, cell in (("prefix_prompts", "system_prompt_sha256"), ("prefix_tools", "tools_sha256")):
        missing = conn.execute(f"SELECT COUNT(*) FROM prefixes x WHERE x.{cell} IS NOT NULL "
                               f"AND NOT EXISTS (SELECT 1 FROM {table} b WHERE b.sha256 = x.{cell})").fetchone()[0]
        if missing:
            faults.append(f"state.db:{table}:missing:{missing}")
    return faults


def c0_legacy(legacy: Path) -> Result:
    """The legacy file: quick_check, foreign_key_check empty, the schema version this Hermes writes, and a journal mode
    main's open leaves a store in (rollback journal where it avoids WAL)."""
    from persistence.sqlite._schema_ddl import SCHEMA_VERSION

    faults: list[str] = []
    with closing(connect_ro(legacy)) as conn:
        quick = _integrity.check(conn)
        if quick != ["ok"]:
            faults.append(f"quick_check:{quick[0]}")
        bad = conn.execute("PRAGMA foreign_key_check").fetchmany(_EXAMPLES)
        faults += [f"foreign_key:{tuple(r)}" for r in bad]
        version = conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0]
        if version != SCHEMA_VERSION:
            faults.append(f"schema_version:{version}")
        if conn.execute("PRAGMA journal_mode").fetchone()[0] not in ("wal", "delete"):
            faults.append("journal_mode")
    return not faults, {"faults": len(faults)}, faults


# ---- the per-session walk: M1, M4, M6, M8, M9, M13 ----


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=repr, ensure_ascii=False)


def _cells(row: Any, announced: Any = frozenset()) -> str:
    wire = row.as_wire_row()
    if "display_metadata" in wire:
        wire["display_metadata"] = with_seen(wire["display_metadata"], int(row.id), announced)
    return _canonical({k: v for k, v in wire.items() if k not in _ROW_PLACE})


def _flags(row: Any) -> tuple[Any, Any]:
    wire = row.as_wire_row()
    return wire.get("active"), wire.get("compacted")


def _read(api: Any, sid: str, view: Any) -> list[Any]:
    from persistence import SessionId
    from persistence.conversation.messages import TranscriptRead

    return list(api.messages.read_transcript(SessionId(sid), TranscriptRead(view=view)))


def _segments_read(s: _Sides, segments: list[str], view: Any) -> list[Any]:
    """A sqlite-v2 session's legacy rows: its segments' (one legacy session each) in chain order."""
    return [row for seg in segments if seg in s.legacy.session_set for row in _read(s.api.legacy, seg, view)]


class _Walk:
    """Every sqlite-v2 session's rows against its legacy segments' rows, then every legacy session id's row, read
    through both providers one session at a time."""

    def __init__(self, s: _Sides) -> None:
        self.bad: dict[str, list[str]] = {name: [] for name in ("M1", "M4", "M6", "M8", "M9", "M13")}
        self.rows = [0, 0]
        self.sampled_sessions = 0
        # N11: a legacy X row (stored flags (1, 1)) reads as rewound on sqlite-v2.
        self.x_uids = {r[0] for r in s.legacy.table("SELECT message_uid FROM messages WHERE active = 1 AND compacted = 1")}

    def transcripts(self, s: _Sides, session_id: str, segments: list[str]) -> None:
        from persistence.conversation.messages import TranscriptView

        self.sampled_sessions += 1

        old = _segments_read(s, segments, TranscriptView.ALL)
        new = _read(s.api.v2, session_id, TranscriptView.ALL)
        self.rows[0] += len(old)
        self.rows[1] += len(new)
        if len(old) != len(new):
            self.bad["M1"].append(f"{session_id}:rows:{len(old)}!={len(new)}")
        announced = s.v2.announced(session_id)
        for a, b in zip(old, new):
            if _cells(a) != _cells(b, announced):
                self.bad["M4"].append(f"{session_id}:{a.message_uid}")
            fa, fb = _flags(a), _flags(b)
            if fa != fb and not (a.message_uid in self.x_uids and fb == (0, 0)):
                self.bad["M9"].append(f"{session_id}:{a.message_uid}:{fa}!={fb}")

    def session_row(self, s: _Sides, sid: str) -> None:
        from persistence import SessionId

        old, new = s.api.legacy.sessions.get(SessionId(sid)), s.api.v2.sessions.get(SessionId(sid))
        if old is None or new is None:
            self.bad["M8"].append(f"{sid}:missing:{old is None}/{new is None}")
            return
        for key in _USAGE_FIELDS:
            if getattr(old, key) != getattr(new, key) and not _unset(key, getattr(old, key), getattr(new, key)):
                self.bad["M6"].append(f"{sid}:{key}")
        for key in _COST_FIELDS:
            if not _close(getattr(old, key), getattr(new, key)) and not _unset(key, getattr(old, key), getattr(new, key)):
                self.bad["M6"].append(f"{sid}:{key}")
        for key in ("parent_session_id", "lineage_kind", "end_reason", "started_at", "ended_at"):
            if getattr(old, key) != getattr(new, key):
                self.bad["M8"].append(f"{sid}:{key}")
        if old.end_reason == "compression" or new.end_reason == "compression":
            if s.api.legacy.lineage.tip(SessionId(sid)) != s.api.v2.lineage.tip(SessionId(sid)):
                self.bad["M8"].append(f"{sid}:tip")
        a, b = old.as_session_row(), new.as_session_row()
        for key in sorted(set(a) | set(b)):
            if key not in _SESSION_NAMED and a.get(key) != b.get(key) and not _unset(key, a.get(key), b.get(key)):
                self.bad["M13"].append(f"{sid}:{key}")

    def results(self, s: _Sides) -> dict[str, Callable[[], Result]]:
        n = len(s.legacy.session_ids)

        def m1() -> Result:
            bad = list(self.bad["M1"])
            v2_segments = sum(len(segments) for _sid, segments in s.v2.segment_ids())
            if v2_segments != n:
                bad.append(f"segments:{n}!={v2_segments}")
            for legacy, v2, sql in _FAMILY_COUNTS:
                if s.legacy.has_table(legacy) and s.v2.has_table(v2):
                    a, b = s.legacy.table(f'SELECT COUNT(*) FROM "{legacy}"')[0][0], s.v2.table(sql)[0][0]
                    if a != b:
                        bad.append(f"{legacy}:{a}!={b}")
            if s.legacy.has_table("session_model_usage"):
                a = s.legacy.table(
                    "SELECT COUNT(*) FROM session_model_usage WHERE session_id IN (SELECT id FROM sessions)"
                )[0][0]
                b = len(attribution(s.v2))
                if a != b:
                    bad.append(f"session_model_usage:{a}!={b}")
            return not bad, {"sessions": n, "rows": self.rows}, bad

        def plain(name: str) -> Callable[[], Result]:
            counts = {"sessions": n, "mismatched": len(self.bad[name])}
            if name in ("M4", "M9"):
                counts["sampled"] = self.sampled_sessions
            return lambda: (not self.bad[name], counts, self.bad[name])

        return {"M1": m1, **{name: plain(name) for name in ("M4", "M6", "M8", "M9", "M13")}}


# legacy table -> (sqlite-v2 table, how sqlite-v2 counts it); a pair absent on either side is skipped.
_FAMILY_COUNTS = (
    ("gateway_routing", "routes", "SELECT COUNT(*) FROM routes"),
    ("session_admissions", "turns", "SELECT COUNT(*) FROM turns"),
    ("conversation_generations", "peer_boundaries",
     "SELECT COUNT(*) FROM (SELECT 1 FROM peer_boundaries GROUP BY source, session_key)"),
    ("async_delegations", "delegations", "SELECT COUNT(*) FROM delegations"),
)


def _walk(s: _Sides) -> dict[str, Callable[[], Result]]:
    walk = _Walk(s)
    error: list[BaseException] = []
    try:
        all_sessions = s.v2.segment_ids()
        if len(all_sessions) <= _TRANSCRIPT_SAMPLE:
            for session_id, segments in all_sessions:
                walk.transcripts(s, session_id, segments)
        else:
            # Large stores: verify exact total message count across all sessions in SQL, and run full cell-by-cell
            # provider transcript checks (M4 + M9) on the stratified sample to keep P6 well inside the migration budget.
            old_total = int(s.legacy.table(
                "SELECT COUNT(*) FROM messages WHERE session_id IN (SELECT id FROM sessions)"
            )[0][0])
            new_total = int(s.v2.table(
                "SELECT COUNT(*) FROM messages WHERE kind IN ('message', 'observation', 'compaction') "
                "OR (kind = 'edit' AND edit_op = 'prune_rewrite')"
            )[0][0])
            walk.rows = [old_total, new_total]
            if old_total != new_total:
                walk.bad["M1"].append(f"total_rows:{old_total}!={new_total}")
            for session_id, segments in _sample(s):
                walk.transcripts(s, session_id, segments)
            walk.rows = [old_total, new_total]
        for sid in s.legacy.session_ids:
            walk.session_row(s, sid)
    except Exception as exc:  # health: allow BLE001 -- the walk's checks fail together, with the error as example
        error.append(exc)
    if error:
        def failed() -> Result:
            raise error[0]
        return {name: failed for name in ("M1", "M4", "M6", "M8", "M9", "M13")}
    return walk.results(s)


# ---- M6 attribution, M7 transcripts, M10 search, M11 retired, M12 listing ----


def m6_attribution(s: _Sides) -> Result:
    """``session_model_usage`` row for row against the ``call`` and ``aux`` usage entries summed by its key
    (``first_seen`` and ``last_seen`` aside)."""
    compared = ATTRIBUTION_COLUMNS[:-2]
    old = sorted(tuple(r) for r in s.legacy.table(
        f"SELECT {', '.join(compared)} FROM session_model_usage WHERE session_id IN (SELECT id FROM sessions)"))
    new = sorted(row[:len(compared)] for row in attribution(s.v2))
    bad = [repr(row[:6]) for row in sorted(set(old) ^ set(new), key=repr)]
    return not bad, {"attribution": [len(old), len(new)]}, bad


def _sample(s: _Sides) -> list[tuple[str, list[str]]]:
    """Every session of a small store; on a large one the folded ones, every one holding a uid on more than one row
    (``_DUP_UID``), a bounded set of rewound and of compacted ones (the display list's hard cases) and a seeded
    sample."""
    sessions = s.v2.segment_ids()
    if len(sessions) <= _TRANSCRIPT_SAMPLE:
        return sessions
    rewound = {r[0] for r in s.legacy.table("SELECT DISTINCT session_id FROM messages WHERE (active = 0 AND"
                                            " compacted = 0) OR (active = 1 AND compacted = 1) LIMIT ? + 0",
                                            (_SAMPLE_REWOUND,))}
    compacted = [r[0] for r in s.legacy.table("SELECT DISTINCT session_id FROM messages WHERE compacted = 1"
                                              " ORDER BY session_id")]
    marked = rewound | {r[0] for r in s.legacy.table(_DUP_UID)} | set(
        random.Random(0).sample(compacted, min(_SAMPLE_COMPACTED, len(compacted))))
    picked = set(random.Random(0).sample(range(len(sessions)), min(_SAMPLE_RANDOM, len(sessions))))
    return [item for i, item in enumerate(sessions) if i in picked or len(item[1]) > 1 or marked & set(item[1])]


def _keys(rows: list[Any], skip: set[Any]) -> list[tuple]:
    return [(r.message_uid, hashlib.sha256(_canonical(r.content).encode("utf-8")).hexdigest())
            for r in rows if r.message_uid not in skip]


def _resolved_display(s: _Sides, sid: str, shown: list[Any], counts: dict[str, int]) -> list[tuple]:
    """The legacy display list ``shown`` of one legacy session as sqlite-v2 is to show it, by ``(message_uid,
    sha256(content))``, in legacy's own order: every row as itself, but for N18. A row a legacy in-place prune rewrote
    keeps an archived twin of its pre-prune self with a later id in its slot, so once both are archived legacy shows the
    twin's pre-prune body; sqlite-v2 shows the row's own current cells (the twin is an ALL-only row there), at the same
    place. A twin shown is expected as the row it was pruned from (the earliest row of its slot holding that row's
    ``DISPLAY_CELLS``), counted. Nothing is reordered: sqlite-v2 shows every carried pair, a slot main paints with
    another row and a uid's live row where main does (``_fwd_plan``; 036 port-n3, port-n4), so an order that differs is
    a mismatch. A slot is the one main's read projects from the stored ``display_order`` (``uid_projection.slot_sql``),
    or on a session with an unindexed row the recomputed display identity.

    Every input is legacy's own (its provider's display and ALL reads, its stored columns); the migrator's tables are
    never read."""
    from persistence.conversation.messages import TranscriptView
    from persistence.sqlite.conversation._store.messages import _display_dedupe_key, _display_identity
    from persistence.sqlite.conversation._store.messages_sql import _DISPLAY_INDEX_MISSING_SQL
    from persistence.sqlite.conversation._store.uid_projection import slot_sql

    from ._fwd_plan import DISPLAY_CELLS

    raw = {int(r["id"]): r for r in s.legacy.table(
        f"SELECT *, {slot_sql('messages')} AS display_slot FROM messages WHERE session_id = ?"
        " AND (active = 1 OR compacted = 1) ORDER BY id", (sid,))}

    def pruned_from(row: Any) -> Optional[Any]:
        """The row ``row`` is the prune twin of (an earlier live or archived row holding the slot, same uid, time and
        role, another stored identity), else None."""
        o = raw.get(row["display_order"]) if row["display_order"] is not None else None
        if (o is None or o["display_order"] != o["id"] or row["active"] != 0 or row["compacted"] != 1
                or o["id"] >= row["id"]
                or row["message_uid"] is None or o["message_uid"] != row["message_uid"]
                or o["timestamp"] != row["timestamp"] or o["role"] != row["role"]
                or o["display_identity"] == row["display_identity"]):
            return None
        return o

    twins = {i: o for i, row in raw.items() if (o := pruned_from(row)) is not None}
    if not any(int(r.id) in twins for r in shown):
        return _keys(shown, set())
    by_id = {int(r.id): r for r in _read(s.api.legacy, sid, TranscriptView.ALL)}
    indexed = not s.legacy.table(_DISPLAY_INDEX_MISSING_SQL, (sid,))

    from persistence.sqlite.conversation._store import legacy_display as main_display

    with s.legacy.conn() as conn:
        occurrences = not indexed and bool(main_display.legacy_copy_filter(conn))

    def slot(row: Any) -> Any:
        if indexed:
            return row["display_slot"]
        if occurrences and (not row["message_uid"] or main_display.is_occurrence(row)):
            return _display_identity(("slot", row["id"]))
        return _display_identity(_display_dedupe_key(None, row))  # ty: ignore[invalid-argument-type]  # holder unread

    groups: dict[Any, list[int]] = {}
    for i, row in raw.items():
        groups.setdefault(slot(row), []).append(i)
    out = []
    for r in shown:
        base = twins.get(int(r.id))
        if base is None:
            out.append(_keys([r], set())[0])
            continue
        counts["N18"] += 1
        cells = tuple(base[k] for k in DISPLAY_CELLS)
        same = [i for i in groups[slot(raw[int(r.id)])] if i not in twins and not (raw[i]["active"] and raw[i]["compacted"])
                and tuple(raw[i][k] for k in DISPLAY_CELLS) == cells]
        place = min(same, default=int(base["id"]))
        out.append(_keys([by_id.get(place, by_id.get(int(base["id"]), r))], set())[0])
    return out


def m7_transcripts(s: _Sides) -> Result:
    """Per sampled sqlite-v2 session, the model list (``ACTIVE``) and the display list (``DISPLAY``) by
    ``(message_uid, sha256(content))`` in order, equal to its legacy segments' lists in chain order; an X row's uid
    is left out of both (N11), and a display list that differs passes when it equals the legacy display list resolved
    by N18 (``_resolved_display``; counted where it resolves a row)."""
    from persistence.conversation.messages import TranscriptView

    skip = {r[0] for r in s.legacy.table("SELECT message_uid FROM messages WHERE active = 1 AND compacted = 1")}
    bad, sample, counts = [], _sample(s), {"N18": 0}
    for session_id, segments in sample:
        for view in (TranscriptView.ACTIVE, TranscriptView.DISPLAY):
            v2_rows = _read(s.api.v2, session_id, view)
            leg_rows = _segments_read(s, segments, view)
            if _keys(leg_rows, skip) == _keys(v2_rows, skip):
                continue
            if view is TranscriptView.DISPLAY:
                resolved = [key for seg in segments if seg in s.legacy.session_set for key in _resolved_display(
                    s, seg, [r for r in _read(s.api.legacy, seg, view) if r.message_uid not in skip], counts)]
                if resolved == _keys(v2_rows, skip):
                    continue
            bad.append(f"{session_id}:{view.value}")
    return not bad, {"sampled": len(sample), "mismatched": len(bad), "x_rows_excluded": len(skip), **counts}, bad


def _words(s: _Sides) -> list[str]:
    rows = s.legacy.table("SELECT content FROM messages WHERE role IN ('user', 'assistant') AND content IS NOT NULL"
                          " AND substr(CAST(content AS BLOB), 1, 1) != x'00' ORDER BY id LIMIT 5000")
    step = max(1, len(rows) // 400)
    seen: dict[str, None] = {}
    for (text,) in rows[::step]:
        for word in _WORD.findall(str(text))[:3]:
            seen.setdefault(word.lower(), None)
    words = list(seen)
    random.Random(0).shuffle(words)
    return words


# Legacy's prune twins, as the migration selects them (``_fwd_plan._TWINS_SQL``): an archived row whose slot is held
# by an earlier visible row of the same uid, time and role and another stored identity, the row it was pruned from.
_LEGACY_TWINS = """SELECT t.content, o.content FROM messages t
JOIN messages o ON o.id = t.display_order AND o.display_order = o.id
WHERE t.active = 0 AND t.compacted = 1 AND o.id < t.id AND o.session_id = t.session_id
  AND (o.active = 1 OR o.compacted = 1) AND t.message_uid IS NOT NULL AND o.message_uid = t.message_uid
  AND o.timestamp IS t.timestamp AND o.role = t.role AND o.display_identity IS NOT t.display_identity
  AND t.session_id IN (SELECT id FROM sessions)
  AND t.content IS NOT NULL AND substr(CAST(t.content AS BLOB), 1, 1) != x'00'
ORDER BY t.id LIMIT ?"""


def _tokens(text: str) -> list[str]:
    """``text``'s word-index tokens, lowercased: runs of letters and digits, as both sides' ``unicode61`` indexes
    split them."""
    return [t.lower() for t in _TOKEN.findall(text)]


def _twin_words(s: _Sides) -> list[str]:
    """One word per legacy prune twin, the first ``_TWIN_PROBES`` twins by id: the longest whole token of five or more
    ASCII letters in the twin's indexed head (the text before its first NUL, cut to ``FTS_TOOL_CONTENT_PREFIX_CHARS``,
    as both sides index a tool row) that the row it was pruned from does not hold, so the twin is what the word hits.
    Empty when the store holds no twin."""
    out: dict[str, None] = {}
    for twin, owner in s.legacy.table(_LEGACY_TWINS, (_TWIN_PROBES,)):
        held = set(_tokens(str(owner or "")))
        head = str(twin).split("\x00", 1)[0][:FTS_TOOL_CONTENT_PREFIX_CHARS]
        own = sorted((t for t in dict.fromkeys(_tokens(head))
                      if _PROBE_WORD.fullmatch(t) and t not in held and t not in out), key=len, reverse=True)
        if own:
            out[own[0]] = None
    return list(out)


def _uids(side: Any, column: str, ids: Iterable[Any]) -> dict[int, Any]:
    wanted = sorted({int(i) for i in ids if i is not None})
    out: dict[int, Any] = {}
    for start in range(0, len(wanted), 500):
        chunk = wanted[start:start + 500]
        for row in side.table(f"SELECT id, {column} FROM messages WHERE id IN ({','.join('?' * len(chunk))})", chunk):
            out[int(row[0])] = row[1]
    return out


def _v2_uids(s: _Sides, ids: Iterable[Any]) -> tuple[dict[int, Any], set[int]]:
    """sqlite-v2 hit ids -> the legacy uid each stands for, and the ids that are twin documents. A twin document's
    id is its ``prune_rewrite`` edit's (C7), which carries no uid; it stands for the entry the edit rewrote (its
    ``(session_id, to_seq)``), whose uid the migration's twin selection makes the legacy twin's. Any other hit is its
    own entry's uid."""
    wanted = sorted({int(i) for i in ids if i is not None})
    out: dict[int, Any] = {}
    twins: set[int] = set()
    for start in range(0, len(wanted), 500):
        chunk = wanted[start:start + 500]
        for row in s.v2.table(
                "SELECT m.id, CASE WHEN m.kind = 'edit' AND m.edit_op = 'prune_rewrite' THEN t.legacy_uid"
                " ELSE m.legacy_uid END, m.kind = 'edit' AND m.edit_op = 'prune_rewrite' FROM messages m"
                " LEFT JOIN messages t ON m.kind = 'edit' AND m.edit_op = 'prune_rewrite'"
                " AND t.session_id = m.session_id AND t.seq = m.to_seq AND t.kind IN ('message', 'observation',"
                f" 'compaction') WHERE m.id IN ({','.join('?' * len(chunk))})", tuple(chunk)):
            out[int(row[0])] = row[1]
            if row[2]:
                twins.add(int(row[0]))
    return out, twins


def _tool_rows(s: _Sides, uids: Iterable[Any]) -> set[Any]:
    """The uids among ``uids`` of legacy tool rows or rows carrying tool calls (indexed by prefix or call text)."""
    found: set[Any] = set()
    wanted = [u for u in uids if u is not None]
    for start in range(0, len(wanted), 500):
        chunk = wanted[start:start + 500]
        found |= {r[0] for r in s.legacy.table(
            f"SELECT message_uid FROM messages WHERE message_uid IN ({','.join('?' * len(chunk))})"
            " AND (role = 'tool' OR tool_calls IS NOT NULL)", tuple(chunk))}
    return found


def _unfed(s: _Sides, uids: Iterable[Any]) -> set[Any]:
    """The uids among ``uids`` whose sqlite-v2 row lies past the search feeder's cursor (``search()`` never feeds; the
    feeder job indexes new entries behind the writes)."""
    cursor = s.v2.table("SELECT indexed_through_msg FROM search_state WHERE singleton = 1", file="projections.db")
    through = int(cursor[0][0]) if cursor else 0
    wanted = [u for u in uids if u is not None]
    found: set[Any] = set()
    for start in range(0, len(wanted), 500):
        chunk = wanted[start:start + 500]
        found |= {r[0] for r in s.v2.table(
            f"SELECT legacy_uid FROM messages WHERE legacy_uid IN ({','.join('?' * len(chunk))}) AND id > ?",
            (*chunk, through))}
    return found


def m10_search(s: _Sides) -> Result:
    """Seeded words of legacy content searched on both sides (inactive rows included), the hit sets compared by
    ``message_uid``. A sqlite-v2 hit legacy lacks fails; a legacy-only hit passes when it is a tool row or a row with
    tool calls (sqlite-v2 indexes a tool result's first 8,192 characters and call text by its own rule) or a row past
    the feeder's cursor, counted. A word with ``_SEARCH_LIMIT`` hits on either side is skipped (a capped page is a
    ranking, not the hit set).

    A twin hit (C7: a pre-prune original's document under its ``prune_rewrite`` edit's id) stands for the entry the
    edit rewrote, whose uid is the legacy twin's (``_v2_uids``); no hit is exempt, so a twin legacy lacks still fails.
    Before the ``_SEARCH_WORDS`` sample, words of legacy's own twins (``_twin_words``) are compared one at a time until
    one hits a twin: a store holding twins fails when none does, so the twin path cannot go unchecked."""
    bad, compared, capped, explained, twin_words, twin_hits = [], 0, 0, 0, 0, 0
    done: set[str] = set()

    def compare(word: str) -> Optional[bool]:
        """Compare one word; None when capped, else whether a sqlite-v2 hit was a twin."""
        nonlocal capped, explained
        old = s.api.legacy.search.search_messages(word, include_inactive=True, limit=_SEARCH_LIMIT)
        new = s.api.v2.search.search_messages(word, include_inactive=True, limit=_SEARCH_LIMIT)
        if len(old) >= _SEARCH_LIMIT or len(new) >= _SEARCH_LIMIT:
            capped += 1
            return None
        done.add(word)
        a = set(_uids(s.legacy, "message_uid", (h.message_id for h in old)).values())
        uids, twins = _v2_uids(s, (h.message_id for h in new))
        b = set(uids.values())
        legacy_only = a - b
        tools = _tool_rows(s, legacy_only) | _unfed(s, legacy_only)
        explained += len(tools)
        if (legacy_only - tools) or (b - a):
            bad.append(f"{word}:{len(legacy_only - tools)}/{len(b - a)}")
        return bool(twins)

    probes = _twin_words(s)
    for word in probes:
        hit = compare(word)
        twin_words += hit is not None
        if hit:
            twin_hits += 1
            break
    if probes and not twin_hits:
        bad.append(f"twins:{len(probes)} probed, {twin_words} compared, none hit a twin")
    for word in _words(s):
        if compared == _SEARCH_WORDS:
            break
        if word in done:
            continue
        hit = compare(word)
        if hit is not None:
            compared += 1
            twin_hits += hit
    return not bad, {"words": compared, "unexplained": len(bad), "index_rule": explained, "capped": capped,
                     "twin_words": twin_words, "twin_hits": twin_hits}, bad


def m11_retired(s: _Sides) -> Result:
    """Every ``gateway.retired_session.v1.<id>`` key of the legacy file has a ``retired_session`` receipt (and the
    other way round), none is alive as a session, and the provider's create guard refuses each id."""
    from ..conversation._session_writes import is_retired

    prefix = lg.RETIRED_PREFIX
    old = {r[0][len(prefix):] for r in s.legacy.table("SELECT key FROM state_meta WHERE key LIKE ?", (prefix + "%",))}
    new = {r[0][len(lg.RETIRED_KEY):] for r in s.v2.table("SELECT key FROM receipts WHERE kind = 'retired_session'")}
    alive = {r[0] for r in s.v2.table("SELECT id FROM sessions")}
    with s.v2.conn() as conn:
        unguarded = sorted(sid for sid in old if not is_retired(conn, sid))
    bad = [f"missing:{x}" for x in sorted(old - new)] + [f"extra:{x}" for x in sorted(new - old)]
    bad += [f"alive:{x}" for x in sorted(old & alive)] + [f"unguarded:{x}" for x in unguarded]
    return not bad, {"legacy": len(old), "receipts": len(new)}, bad


def _scaffold_excerpt(s: _Sides, sid: str, old: str, new: str) -> bool:
    """N17: the legacy preview is its SQL excerpt of a long scaffolded first turn (head and tail around
    ``SKILL_EXCERPT_JOINT``) shaped, the sqlite-v2 preview the full turn shaped, and the two differ only so."""
    from persistence.sqlite._state.common import _shape_preview
    from persistence.sqlite.conversation._store.sql_common import _PREVIEW_ELIGIBLE_SQL, _PREVIEW_RAW_SELECT
    from session_rules.turns import SKILL_EXCERPT_JOINT

    rows = s.legacy.table(
        f"SELECT {_PREVIEW_RAW_SELECT} AS raw, m.content FROM messages m WHERE m.session_id = ? AND m.role = 'user'"
        f" AND m.content IS NOT NULL AND {_PREVIEW_ELIGIBLE_SQL} ORDER BY m.timestamp, m.id LIMIT 1", (sid,))
    if not rows:
        return False
    raw, full = rows[0]
    return SKILL_EXCERPT_JOINT in raw and old == _shape_preview(raw) and new == _shape_preview(full)


def _groups(entries: list[Any]) -> list[tuple[Any, list[tuple[str, str]]]]:
    """A listing as runs of entries with an equal order key (``last_active``, start), each run's ``(id, preview)``."""
    out: list[tuple[Any, list[tuple[str, str]]]] = []
    for e in entries:
        key = (e.last_active, e.session.started_at)
        if not out or out[-1][0] != key:
            out.append((key, []))
        out[-1][1].append((str(e.session.session_id), e.preview))
    return out


def m12_listing(s: _Sides) -> Result:
    """``list_sessions`` first 50 on both sides: the same order keys, each run of equal keys holding the same ids with
    the same previews (the providers break a tie in their own order; a run the window cuts is compared by its size), a
    long scaffolded first turn's preview by its rule (N17, counted)."""
    from persistence.conversation.sessions import SessionQuery, SessionWindow

    lists = [_groups(list(api.sessions.list_sessions(SessionQuery(), SessionWindow(limit=50))))
             for api in (s.api.legacy, s.api.v2)]
    bad, n17 = [], 0
    if [key for key, _run in lists[0]] != [key for key, _run in lists[1]]:
        bad.append("order")
    for i, ((_key, old), (_same, new)) in enumerate(zip(*lists)):
        if i == len(lists[0]) - 1:
            if len(old) != len(new):
                bad.append(f"last_run:{len(old)}!={len(new)}")
            continue
        previews = dict(new)
        for sid, preview in old:
            if sid not in previews:
                bad.append(f"{i}:{sid}:missing")
            elif previews[sid] != preview:
                if _scaffold_excerpt(s, sid, preview, previews[sid]):
                    n17 += 1
                else:
                    bad.append(f"{i}:{sid}:{preview!r}!={previews[sid]!r}")
        if len(old) != len(new):
            bad.append(f"{i}:run:{len(old)}!={len(new)}")
    return not bad, {"runs": [len(lists[0]), len(lists[1])], "N17": n17}, bad


# ---- M14 state_meta, M15 ledgers ----


def _typed(key: str) -> bool:
    return key in _TYPED_KEYS or key.startswith(_TYPED_PREFIXES)


def m14_state_meta(s: _Sides) -> Result:
    """Every legacy ``state_meta`` key outside the typed families reads back through the sqlite-v2 door with its
    value; and the door holds no key legacy lacks but the migration's own marker store."""
    bad, verbatim = [], 0
    door = s.api.v2.state_meta
    keys = set()
    for key, value in s.legacy.table("SELECT key, value FROM state_meta ORDER BY rowid"):
        keys.add(key)
        if _typed(key) or value is None:
            continue
        verbatim += 1
        held = door.get(key)
        if held != value and not (held is None and key in _SEEDED_KEYS):
            bad.append(f"value:{key}")
    for (key,) in s.v2.table("SELECT key FROM state_meta"):
        if key not in keys:
            bad.append(f"extra:{key}")
    return not bad, {"verbatim": verbatim, "mismatched": len(bad)}, bad


def _v2_meta(s: _Sides, key: str) -> Optional[str]:
    rows = s.v2.table("SELECT value FROM state_meta WHERE key = ?", (key,))
    return rows[0][0] if rows else None


def _payload(s: _Sides, sha: str) -> Optional[str]:
    rows = s.v2.table("SELECT data FROM payloads WHERE sha256 = ?", (sha,), file="payloads.db")
    return bytes(rows[0][0]).decode("utf-8", "surrogatepass") if rows else None


def _typed_finding(where: str, body: Optional[str], paths: tuple, cells: tuple, fill: Callable[[str], tuple]) -> list:
    """M15's finding for one body the typed columns are filled from: none when it holds no typed member twice and the
    cells are its decode; a body that does not decode is a finding, never an absent body."""
    if body is not None and duplicated_member(body, paths) is not None:
        return [f"{where}:duplicated_member"]
    try:
        expected = (None,) * len(cells) if body is None else fill(body)
    except (ValueError, RecursionError):
        return [f"{where}:undecodable"]
    return [] if cells == expected else [f"{where}:typed_columns"]


def _mark_findings(s: _Sides) -> list[str]:
    """A turn's ``transcript_mark`` is carried when legacy holds one, and a turn still in flight has above it exactly
    as many rows of its session as legacy has above its mark."""
    if "transcript_mark" not in {r[1] for r in s.legacy.table("PRAGMA table_info(session_admissions)")}:
        return [f"turn:{r[0]}:transcript_mark" for r in s.v2.table(
            "SELECT id FROM turns WHERE transcript_mark IS NOT NULL")]
    old = {r[0]: r for r in s.legacy.table(
        "SELECT admission_id, target_session_id, transcript_mark, status FROM session_admissions")}
    bad = []
    for turn, session, mark in s.v2.table("SELECT id, session_id, transcript_mark FROM turns"):
        a = old.get(turn)
        if a is None or (a[2] is None) != (mark is None):
            bad.append(f"turn:{turn}:transcript_mark")
        elif mark is not None and a[3] in ("started", "unknown"):
            above = s.v2.table("SELECT COUNT(*) FROM messages WHERE session_id = ? AND id > ? AND role IS NOT NULL",
                               (session, mark))[0][0]
            legacy_above = s.legacy.table("SELECT COUNT(*) FROM messages WHERE session_id = ? AND id > ?",
                                          (a[1], a[2]))[0][0]
            if above != legacy_above:
                bad.append(f"turn:{turn}:transcript_mark_boundary")
    return bad


def _started_findings(s: _Sides) -> list[str]:
    """A turn's ``started_at`` is the claim start legacy stored, none where legacy has no such column."""
    legacy = {}
    if "started_at" in {r[1] for r in s.legacy.table("PRAGMA table_info(session_admissions)")}:
        legacy = {r[0]: r[1] for r in s.legacy.table("SELECT admission_id, started_at FROM session_admissions")}
    return [f"turn:{turn}:started_at" for turn, started in s.v2.table("SELECT id, started_at FROM turns")
            if legacy.get(turn) != started]


def m15_ledgers(s: _Sides) -> Result:
    """The authority ledgers: each live admission as its turn (columns, the session of its target segment, its result
    inline or by sha); each typed tombstone as its receipt (columns, the legacy value kept, its result); each implied
    identity, mutation and creation receipt in its typed home, any other value of those families verbatim; each
    delegation by 12 of its 20 columns (not its owner, its delivery claim and time, or its origin session ids)."""
    bad: list[str] = []
    counts = {"turns": 0, "tombstones": 0, "receipts": 0, "delegations": 0}
    meta = {r[0]: r[1] for r in s.legacy.table("SELECT key, value FROM state_meta WHERE key LIKE 'gateway.%'")}
    if s.legacy.has_table("session_admissions"):
        cols = "principal_id, request_id, intent, status, outcome, payload_json, payload_digest, owner_epoch, generation"
        new = {r["id"]: r for r in s.v2.table(f"SELECT id, session_id, ordinal, result_text, result_sha256, {cols}"
                                              f" FROM turns")}
        orders: dict[str, tuple[list[str], list[str]]] = {}
        for a in s.legacy.table(f"SELECT admission_id, target_session_id, seq, {cols} FROM session_admissions"
                                f" ORDER BY seq"):
            counts["turns"] += 1
            b = new.get(a["admission_id"])
            if b is None:
                bad.append(f"turn:{a['admission_id']}:missing")
                continue
            if any(a[c] != b[c] for c in cols.split(", ")) \
                    or a["target_session_id"] != b["session_id"]:
                bad.append(f"turn:{a['admission_id']}:columns")
            orders.setdefault(b["session_id"], ([], []))[0].append(a["admission_id"])
            result = meta.get(lg.RESULT_PREFIX + a["admission_id"])
            stored = b["result_text"] if b["result_sha256"] is None else _payload(s, b["result_sha256"])
            if result is not None and lg.decoded(result) is not None and stored != result:
                bad.append(f"turn:{a['admission_id']}:result")
        # Each session's admissions in the same order (legacy seq is store-wide, sqlite-v2's ordinal per session).
        for b in sorted(new.values(), key=lambda r: (r["session_id"], r["ordinal"])):
            orders.setdefault(b["session_id"], ([], []))[1].append(b["id"])
        bad += [f"turn_order:{sid}" for sid, (old, ordered) in sorted(orders.items()) if old != ordered]
        bad += _mark_findings(s)
        bad += _started_findings(s)
        # The store-wide admission high-water is the same on both sides, whichever is the target.
        high = s.v2.table("SELECT admission_seq FROM store WHERE singleton = 1")[0][0]
        legacy_high = s.legacy.table(
            "SELECT MAX(COALESCE((SELECT MAX(seq) FROM session_admissions), 0), COALESCE((SELECT seq FROM"
            " sqlite_sequence WHERE name = 'session_admissions'), 0))")[0][0]
        if high != legacy_high:
            bad.append(f"admission_seq:{high}:{legacy_high}")
    receipts = {r["key"]: r for r in s.v2.table("SELECT * FROM receipts")}
    # No body a typed column is filled from holds a member on its path twice (guide R5 b); the columns are its decode.
    for r in receipts.values():
        bad += _typed_finding(f"receipt:{r['key']}", r["result_json"], RECEIPT_PATHS,
                              tuple(r[c] for c in RECEIPT_TYPED), receipt_typed_text)
    for t in s.v2.table(f"SELECT id, payload_json, {', '.join(TURN_TYPED)} FROM turns"):
        bad += _typed_finding(f"turn:{t['id']}", t["payload_json"], TURN_PATHS, tuple(t[c] for c in TURN_TYPED),
                              lambda text: turn_typed(json.loads(text)))
    for key, value in meta.items():
        typed = None
        if key.startswith(lg.ADMISSION_PREFIX) and (row := lg.tombstone(value)) is not None:
            counts["tombstones"] += 1
            r = receipts.get(lg.TOMBSTONE_KEY + row["admission_id"])
            record: Any = lg.decoded(r["result_json"]) if r is not None else None
            typed = r is not None and dict(lg.legacy_entries([r])).get(key) == value and (
                r["principal_id"], r["session_id"], r["request_id"]) == (
                row["principal_id"], row["target_session_id"], row["request_id"])
            result = meta.get(lg.RESULT_PREFIX + row["admission_id"])
            if typed and result is not None and lg.decoded(result) is not None:
                stored = record.get("result_text") if record.get("result_sha256") is None \
                    else _payload(s, record["result_sha256"])
                typed = stored == result
        elif key.startswith(lg.MUTATION_PREFIX) and lg.mutation_receipt(value) is not None:
            r = receipts.get(key)
            typed = r is not None and r["kind"] == "mutation" and lg.mutation_value(r["digest"], r["result_json"]) == value
        elif key.startswith(lg.LOCAL_POLICY_PREFIX) and lg.local_receipt(value) is not None:
            r = receipts.get(lg.CREATE_KEY + key[len(lg.LOCAL_POLICY_PREFIX):])
            typed = r is not None and r["kind"] == "create" and r["result_json"] == value
        elif key.startswith(lg.IDENTITY_PREFIX):
            implied = any(lg.identity_entry(row) == (key, value) for k, v in meta.items()
                          if k.startswith(lg.ADMISSION_PREFIX) and (row := lg.tombstone(v)) is not None)
            typed = implied or _v2_meta(s, key) == value
        elif key.startswith((lg.ADMISSION_PREFIX, lg.MUTATION_PREFIX, lg.LOCAL_POLICY_PREFIX)):
            typed = _v2_meta(s, key) == value
        if typed is None:
            continue
        counts["receipts"] += 1
        if not typed:
            bad.append(f"ledger:{key}")
    # The families kept value for value: the same keys and values on both sides.
    kept = {kind for _receipt, kind in lg.KEPT_RECEIPTS.values()} | {"declared_key"}
    held = dict(lg.legacy_entries([r for r in receipts.values() if r["kind"] in kept]))
    old = {k: v for k, v in meta.items() if k.startswith((*lg.KEPT_RECEIPTS, lg.API_DECLARED_PREFIX)) and v is not None}
    counts["receipts"] += len(old)
    bad += [f"ledger:{key}" for key in sorted(set(held) | set(old)) if held.get(key) != old.get(key)]
    if s.legacy.has_table("async_delegations"):
        old = sorted(tuple(r) for r in s.legacy.table(
            "SELECT delegation_id, parent_session_id, origin_session, state, delivery_state, delivery_attempts,"
            " task_json, event_json, result_json, dispatched_at, completed_at, updated_at FROM async_delegations"))
        new = sorted(tuple(r) for r in s.v2.table(
            "SELECT id, parent_session_id, origin_route, state, delivery_state, delivery_attempts, task_text,"
            " event_text, result_text, dispatched_at, completed_at, updated_at FROM delegations"))
        counts["delegations"] = len(old)
        bad += [f"delegation:{row[0]}" for row in sorted(set(old) ^ set(new), key=repr)]
    return not bad, counts, bad


# ---- M16 row families ----


def _rows_of(side: Any, sql: str, file: str = "state.db") -> Iterator[tuple]:
    """``sql``'s rows over one side, one at a time."""
    with side.conn(file) as conn:
        for row in conn.execute(sql):
            yield tuple(row)


def _legacy_rows(s: _Sides, table: str, sql: str, optional: Optional[dict[str, str]] = None) -> Iterator[tuple]:
    """``sql`` over a legacy table (``{name}`` placeholders filled with each optional column, or its default when the
    table predates it); none when the table is absent."""
    if not s.legacy.has_table(table):
        return iter(())
    have = {r[1] for r in s.legacy.table(f'PRAGMA table_info("{table}")')}
    return _rows_of(s.legacy, sql.format(**{col: col if col in have else default
                                             for col, default in (optional or {}).items()}))


def _by_uid(side: Any, uid_column: str) -> Callable[[list[int]], dict[int, Any]]:
    """Message ids -> their message uid on ``side`` (legacy ``message_uid``, sqlite-v2 ``legacy_uid``)."""
    def lookup(ids: list[int]) -> dict[int, Any]:
        out: dict[int, Any] = {}
        for start in range(0, len(ids), 500):
            chunk = ids[start:start + 500]
            out.update((int(r[0]), r[1]) for r in side.table(
                f"SELECT id, {uid_column} FROM messages WHERE id IN ({', '.join('?' * len(chunk))})", tuple(chunk)))
        return out
    return lookup


def _result_key(text: Optional[str], lookup: Callable[[list[int]], dict[int, Any]]) -> Any:
    """A receipt result as compared: the message ids it names replaced by their uids (each side numbers its own
    rows), then canonical JSON; a result that is no JSON as stored."""
    from ._fwd_rows import remapped_result

    if text is None:
        return None
    try:
        return _canonical(json.loads(remapped_result(text, lookup)))
    except ValueError:
        return text


class _DuplicateKey(ValueError):
    pass


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise _DuplicateKey(key)
        out[key] = value
    return out


def _subagent_columns(s: _Sides) -> list[str]:
    """Every sqlite-v2 ``subagents`` row's ``owed`` and ``unit_id`` against its record: ``owed`` equals SQL's reading of
    the record (``OWED_IN_RECORD``) and the provider's fill from the decoded record; ``unit_id`` equals
    ``json_extract`` of ``$.unit_id`` (value and type, compared in SQL) and the fill. A record with a key twice at any
    depth is refused outright: its path reading takes the first, its decode the last, and neither is guessed at. Each
    row is judged on its own: a value that cannot be decoded or bound names its row and the next row is still read."""
    bad: list[str] = []
    again = " in the source store and run migrate-store again"
    with s.v2.conn() as conn, s.v2.conn() as probe:  # the probe evaluates each row's fill beside the open read
        conn.text_factory = lambda data: data.decode("utf-8", "surrogateescape")
        for sid, owed, unit, owed_in_record, unit_as_read, text in conn.execute(
                f"SELECT id, owed, unit_id, COALESCE({OWED_IN_RECORD}, 0),"
                " unit_id IS json_extract(record_text, '$.unit_id')"
                " AND typeof(unit_id) = typeof(json_extract(record_text, '$.unit_id')), record_text FROM subagents"):
            try:
                promised, unsettled, unit_fill = record_columns(json.loads(text, object_pairs_hook=_unique_keys),
                                                                strict=False)
                owed_fill = probe.execute("SELECT COALESCE(?1 AND ?2, 0)", (promised, unsettled)).fetchone()[0]
            except _DuplicateKey as exc:
                bad.append(f"subagents:duplicate_key:{sid}: its record holds the key {exc.args[0]!r} twice; keep one{again}")
                continue
            except (ValueError, UnicodeError, RecursionError):
                bad.append(f"subagents:undecodable:{sid}: its record does not decode to values SQLite can hold;"
                           f" correct it{again}")
                continue
            if not (unit_as_read and (type(unit), unit) == (type(unit_fill), unit_fill)
                    and owed == owed_in_record == owed_fill):
                bad.append(f"subagents:columns:{sid}: owed or unit_id differs from its record (a unit_id that is not a"
                           f" string, null, boolean or 64-bit integer has no column value); correct the record{again}")
    return bad


def m16_families(s: _Sides) -> Result:
    """The row families carried column for column, as sets: subagents, worker executions and their receipts (a
    spilled result read back; the message ids a result names compared by the uid of the row each side names),
    delivery obligations (legacy ``attempting`` is ``sending``), Telegram topic modes and bindings (a pre-profile row
    under ``'default'``; a legacy binding whose session is gone is the one row main's own upgrade leaves behind, so it
    is not expected). A row on one side only fails, a dropped unrepresentable one too. Rows stream and are held as
    digests, so a long receipt history is never in memory whole."""
    from ._fwd_rows import OBLIGATION_STATE

    old_uid, new_uid = _by_uid(s.legacy, "message_uid"), _by_uid(s.v2, "legacy_uid")

    def legacy_receipts() -> Iterator[tuple]:
        for run_id, sequence, digest, text in _legacy_rows(
                s, "worker_receipts", "SELECT execution_id, sequence, payload_digest, result_json FROM worker_receipts"):
            yield run_id, sequence, digest, _result_key(text, old_uid)

    def v2_receipts() -> Iterator[tuple]:
        for run_id, sequence, digest, text, sha in _rows_of(
                s.v2, "SELECT run_id, sequence, payload_digest, result_text, result_sha256 FROM run_receipts"):
            yield run_id, sequence, digest, _result_key(text if sha is None else _payload(s, sha), new_uid)

    states = " ".join(f"WHEN '{old}' THEN '{new}'" for old, new in OBLIGATION_STATE.items())
    pairs: dict[str, tuple[Iterable[tuple], Iterable[tuple]]] = {
        "subagents": (
            _legacy_rows(s, "resumable_subagents", "SELECT subagent_id, state, pinned, stop_cause, owner_pid,"
                         " owner_started_at, record_json, created_at, updated_at, expires_at FROM resumable_subagents"),
            _rows_of(s.v2, "SELECT id, state, pinned, stop_cause, owner_pid, owner_started_at, record_text, created_at,"
                     " updated_at, expires_at FROM subagents")),
        "runs": (
            _legacy_rows(s, "worker_executions", "SELECT execution_id, session_id, kind, owner_epoch, generation,"
                         " status, adoption_digest, last_sequence FROM worker_executions"),
            _rows_of(s.v2, "SELECT id, session_id, kind, owner_epoch, generation, status, adoption_digest,"
                     " last_sequence FROM runs")),
        "run_receipts": (legacy_receipts(), v2_receipts()),
        "obligations": (
            _legacy_rows(s, "delivery_obligations", "SELECT obligation_id, session_key, platform, chat_id, thread_id,"
                         f" content, CASE state {states} ELSE state END, attempts, created_at, updated_at, owner_pid,"
                         " owner_started_at, last_error, {adapter_profile}, {routing_metadata} FROM delivery_obligations",
                         {"adapter_profile": "NULL", "routing_metadata": "NULL"}),
            _rows_of(s.v2, "SELECT id, session_key, platform, chat_id, thread_id, content, state, attempts, created_at,"
                     " updated_at, owner_pid, owner_started_at, last_error, adapter_profile, routing_metadata"
                     " FROM deliveries WHERE platform IS NOT NULL")),
        # Each attempt on the same occurrence of its request: the session, the uid (a carried row keeps its legacy
        # uid in ``legacy_uid``) and the row's rank among the session's rows of that uid.
        "tool_attempts": (
            _legacy_rows(s, "tool_attempts", "SELECT m.session_id || ':' || m.message_uid || ':' || (SELECT COUNT(*)"
                         " FROM messages p WHERE p.session_id = m.session_id AND p.message_uid = m.message_uid"
                         " AND p.id <= m.id) || ':' || t.call_uid || ':' || t.attempt_uid"
                         " FROM tool_attempts t JOIN messages m ON m.id = t.request_row"),
            _rows_of(s.v2, "SELECT e.session_id || ':' || e.legacy_uid || ':' || (SELECT COUNT(*) FROM messages p"
                     " WHERE p.session_id = e.session_id AND p.legacy_uid = e.legacy_uid AND p.role IS NOT NULL"
                     " AND p.seq <= e.seq) || ':' || t.call_uid || ':' || t.attempt_uid"
                     " FROM tool_attempts t JOIN messages e ON e.id = t.message_id")),
        "topic_modes": (
            _legacy_rows(s, "telegram_dm_topic_mode", "SELECT {profile_name}, CAST(chat_id AS TEXT),"
                         " CAST(user_id AS TEXT), enabled, {has_topics_enabled}, {allows_users_to_create_topics},"
                         " {capability_checked_at}, CAST({intro_message_id} AS TEXT),"
                         " CAST({pinned_message_id} AS TEXT), activated_at, updated_at FROM telegram_dm_topic_mode",
                         {"profile_name": "'default'", "has_topics_enabled": "NULL",
                          "allows_users_to_create_topics": "NULL", "capability_checked_at": "NULL",
                          "intro_message_id": "NULL", "pinned_message_id": "NULL"}),
            _rows_of(s.v2, "SELECT profile_name, chat_id, user_id, enabled, has_topics_enabled,"
                     " allows_users_to_create_topics, capability_checked_at, intro_message_id, pinned_message_id,"
                     " activated_at, updated_at FROM topic_modes")),
        "topic_bindings": (
            _legacy_rows(s, "telegram_dm_topic_bindings", "SELECT {profile_name}, CAST(chat_id AS TEXT),"
                         " CAST(thread_id AS TEXT), CAST(user_id AS TEXT), session_key, session_id, {managed_mode},"
                         " linked_at, updated_at FROM telegram_dm_topic_bindings"
                         " WHERE session_id IN (SELECT id FROM sessions)",
                         {"profile_name": "'default'", "managed_mode": "'auto'"}),
            _rows_of(s.v2, "SELECT profile_name, chat_id, thread_id, user_id, session_key, session_id, managed_mode,"
                     " linked_at, updated_at FROM topic_bindings")),
    }

    def digests(rows: Iterable[tuple]) -> dict[str, Any]:
        return {hashlib.sha256(_canonical(list(row)).encode("utf-8", "surrogatepass")).hexdigest(): row[0]
                for row in rows}

    bad: list[str] = _subagent_columns(s)
    counts: dict[str, Any] = {}
    for name, (old_rows, new_rows) in pairs.items():
        old, new = digests(old_rows), digests(new_rows)
        counts[name] = [len(old), len(new)]
        bad += [f"{name}:legacy_only:{old[d]}" for d in sorted(old.keys() - new.keys(), key=lambda d: repr(old[d]))]
        bad += [f"{name}:v2_only:{new[d]}" for d in sorted(new.keys() - old.keys(), key=lambda d: repr(new[d]))]
    return not bad, counts, bad


# ---- runs ----


def _m_checks(s: _Sides) -> list[dict[str, Any]]:
    walked = _walk(s)
    return [
        _result("M1", walked["M1"]),
        _result("M4", walked["M4"]),
        _result("M6", lambda: _and(walked["M6"](), m6_attribution(s))),
        _result("M7", lambda: m7_transcripts(s)),
        _result("M8", walked["M8"]),
        _result("M9", walked["M9"]),
        _result("M10", lambda: m10_search(s)),
        _result("M11", lambda: m11_retired(s)),
        _result("M12", lambda: m12_listing(s)),
        _result("M13", walked["M13"]),
        _result("M14", lambda: m14_state_meta(s)),
        _result("M15", lambda: m15_ledgers(s)),
        _result("M16", lambda: m16_families(s)),
    ]


def _and(a: Result, b: Result) -> Result:
    return a[0] and b[0], {**a[1], **b[1]}, [*a[2], *b[2]]


def _report(checks: list[dict[str, Any]]) -> dict[str, Any]:
    return {"all_pass": all(check["pass"] for check in checks), "checks": checks}


def run_checks(backup: Path, staged: Path, *, legacy: Optional[Path] = None, scratch: Optional[Path] = None
               ) -> dict[str, Any]:
    """P6: the staged sqlite-v2 files in ``staged`` against the legacy store they were migrated from, ``legacy`` (the
    backup itself unless the migration read its normalised copy); C0 verifies ``backup``. ``scratch`` is accepted for
    the engine's call and unused (the checks hold one session at a time)."""
    del scratch
    with ExitStack() as stack:
        sides = _Sides(Path(legacy or backup), Path(staged), stack)
        return _report([_result("C0", lambda: c0_v2(Path(backup), Path(staged))), *_m_checks(sides)])


def run_reverse_checks(v2_dir: Path, legacy: Path, *, scratch: Optional[Path] = None) -> dict[str, Any]:
    """The R-checks: the sqlite-v2 files in ``v2_dir`` as the source, the reverse-built legacy file ``legacy`` as
    target."""
    del scratch
    with ExitStack() as stack:
        sides = _Sides(Path(legacy), Path(v2_dir), stack)
        return _report([_result("C0", lambda: c0_legacy(Path(legacy))), *_m_checks(sides)])

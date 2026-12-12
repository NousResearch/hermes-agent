# house: t_6e91f690 — owner-fault crash-loop recognition; route incidents to ops, auto-release on clear
"""The kanban healer: self-heal cards that the crash breaker parked (card t_4765f873).

Evan's directive (2026-12-01): "I can't have agents crying to me because a
card is blocked on crashes. Kanban must be more self-healing." The dispatcher's
failure breaker parks a card in ``blocked`` after repeated worker crashes and
nothing ever unblocks it — until now. Plain code, no AI model anywhere.

Every dispatcher tick, :func:`heal_board` sorts each ``blocked`` card into one
of four groups:

1. **Deliberate** — no error recorded, or an explicit ``blocked`` event newer
   than any crash park (``kanban_block``, including a crash victim the worker
   then classified ``needs_input``/``dependency``). Never touched; a
   ``heal_deliberate`` log line is emitted for the future daily digest.
2. **Crash** — the newest block-relevant event is a breaker park
   (``gave_up``). Retry on an exponential ladder (defaults: 3, 9, 27 minutes;
   ``kanban.healer.*`` config), then give up: a ``heal_failed`` ERROR line, a
   plain-English comment, and the card stays blocked for a human. The ladder
   is STRICTLY bounded (Evan: "3 retries ... then failure"): each rung's
   delay starts at the moment the card is (re-)parked — never at the previous
   retry, so a long worker run cannot "eat" a pause — and no rung count ever
   resets on elapsed time alone. A ladder only restarts on evidence, not on
   the clock: an ``unblocked`` event newer than the healer's watermark (a
   human/agent release — review-round-2 ruling), or a run that ENDED HEALTHY
   (``task_runs.outcome`` in completed/blocked/review_requested/
   changes_requested/scheduled) since the healer's last action. A changed
   error fingerprint is NOT evidence of health (review-round-3 ruling: the
   crash census shows 68 of 78 multi-park cards drift their message between
   parks, so alternating crash text must not re-arm rung 1) — the fingerprint
   is kept only for grouping and logging. A crash loop whose every run ends
   in a crash — however slow, whatever its messages — therefore always
   exhausts the ladder and fails.
3. **Shared failure** — ``kanban.healer.shared_failure_threshold`` or more
   blocked cards share one error fingerprint (the dispatcher's own
   :func:`hermes_cli.kanban_db_dispatch._error_fingerprint`), counted only
   among cards whose newest park evidence (crash event, spawn refusal,
   block, or run end) falls inside
   ``kanban.healer.shared_failure_window_hours`` (default 24): an old park
   is evidence of an OLD fault, and a first sweep over ancient parks must
   never mint a live incident (t_d63d98a8, after the 16-member false
   incident of t_3def6189). Instead of
   retrying each card, the healer opens ONE problem card in the eight-field
   incident format, pauses the crash-parked members, and releases them
   together when that card is done. Deliberately-blocked members are listed on
   the incident for blast-radius but only a human releases them. A RELEASED
   fingerprint re-arms only on fresh crash evidence: an infra-failure run
   (``spawn_failed`` etc.) carrying that fingerprint whose ``ended_at`` is
   newer than the group's ``released_at``, on a still-blocked card. Stale
   pre-release stamps never re-arm — deliberate blocks keep
   ``last_failure_error`` for the card's whole life, so without the gate the
   same closed incident re-opens every couple of ticks forever (live defect
   t_e6c1ade0: a 35-second host burst re-fired its incident 4 days later).
4. **Out of budget** — ``Iteration budget exhausted``: no retry can help a
   card too big for one run. Comment once, route it back to its creator to
   split. Never retried.
5. **Owner fault** (card t_6e91f690) — the assignee PROFILE cannot serve
   workers: it is parked (``gateway.parked``) or the fleet is drained by a
   live ``hermes update`` pause, and the worker died ``Kanban owner silent
   …: Gateway starting/draining``. The text only counts with LIVE evidence
   on disk (hermes_cli.kanban_owner_fault — same prose-poison doctrine as
   the quota guards), and then no ladder rung is burned: no retry can
   succeed against a profile that will not be served. Shared-failure
   incidents for this family are assigned to ``ops`` (never to a profile
   the incident names — the Dec 5 incidents were auto-assigned to the
   parked profile itself), and auto-release closes them once the cause
   clears: member profiles unserved no more, no recurrence of the family
   within ``owner_recovery_window_seconds``, with a ``heal_release
   … cause=`` line and no human step.

Hard invariants:

* A quota/auth/rate-limit wall is never retried (``_RESPAWN_BLOCKER_RE`` plus
  the rate-limit wording stay off-limits — same doctrine as the dispatcher).
  On dead-worker crash text a wall is recognised ONLY in the diagnostic
  wrapper (death clause + spliced owner note); the quoted worker tail is
  evidence for grouping and humans, never a diagnosis — quoted card prose
  else fakes a wall forever (live defect t_fe07a02e: t_69607cbc's own
  status sentence "warning still rate-limited at 300 s" refused its crash
  ladder 38/38 passes).
* A card whose parent is archived is never released (Evan's rule: it strands
  the child). Logged as ``heal_archived_parent`` and left alone; the WARNING
  fires once per state and unchanged repeats log at DEBUG (t_4e83d94a).
* Retry state lives in the board database (``healer_task_state`` /
  ``healer_groups``), never in memory: a gateway restart loses nothing.
* ``dry_run=True`` writes NOTHING and changes no status; it only reports.

Log lines are machine-parseable by design, one fixed format per event:
``heal_retry board=<b> task=<id> attempt=<n> delay_s=<s> fingerprint=<fp>``
plus ``heal_failed``, ``heal_group``, ``heal_group_rearm_refused``,
``heal_release``, ``heal_deliberate``,
``heal_quota``, ``heal_budget``, ``heal_archived_parent`` on logger
``hermes.kanban.healer``. ``heal_archived_parent`` WARNINGs fire once per
(board, task, action) state — the state cannot self-heal, so unchanged
repeats are noise, not news, and log at DEBUG (t_4e83d94a: 885 identical
WARNINGs a day per stuck card ate the log shipper's budget).
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

from hermes_cli import kanban_db as _kb
from hermes_cli import kanban_owner_fault as _ofault
from hermes_cli.kanban_worker_error import split_worker_error

logger = logging.getLogger("hermes.kanban.healer")

#: Author on every comment the healer writes, so idempotency checks and humans
#: can tell healer prose from agent prose.
HEALER_AUTHOR = "hermes-kanban-healer"

#: Worker ran out of steps — splitting is the only fix, never a retry.
_BUDGET_MARKER = "iteration budget exhausted"

#: Quota/auth wording the healer must never retry, mirroring the dispatcher's
#: own ``_RESPAWN_BLOCKER_RE`` doctrine (a quota wall clears with time, not
#: with more worker spawns — the dispatcher's rate-limit cooldown owns it).
#: Matched ONLY against the diagnostic region (``_quota_diagnosis``): these
#: phrases in the worker's quoted tail are prose about other things, never
#: a booking (t_fe07a02e).
_QUOTA_MARKERS = (
    "rate-limited",
    "quota wall",
    "payment required",
    "insufficient credits",
    "credit balance",
    "usage limit reached",
    "try again in",
    "reset in",
)

_LADDER_PHASES = ("waiting", "exhausted")


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HealerConfig:
    """``kanban.healer.*``. Evan's 2026-12-01 numbers: 3 retries, scaling
    factor 3 (3m, 9m, 27m); change the config, not the code."""

    enabled: bool = True
    max_retries: int = 3
    base_delay_seconds: float = 180.0
    delay_factor: float = 3.0
    shared_failure_threshold: int = 3
    # Only crash parks fresher than this count toward the shared-failure
    # threshold (t_d63d98a8: the first live sweep minted one 16-member
    # incident from parks spanning 4 prior days — none a live fault).
    shared_failure_window_hours: float = 24.0
    # Owner faults (parked/drained): after the evidence clears, the healer
    # waits this long with no recurrence of the family before it closes the
    # incident and releases the members. Default 300s = one full doomed
    # worker attach budget (the silent-owner wait is ~184-375s on live
    # boards): release earlier and the in-flight workers that were spawned
    # before the un-park re-park the members seconds later (self-correcting
    # via the re-arm gate, but noisy).
    owner_recovery_window_seconds: float = 300.0

    def ladder_delays(self) -> list[float]:
        """Backoff delays in seconds: 180, 540, 1620 at the defaults."""
        return [
            self.base_delay_seconds * (self.delay_factor ** k)
            for k in range(max(0, int(self.max_retries)))
        ]


def healer_config() -> HealerConfig:
    """Read ``kanban.healer`` from the user config, falling back to defaults.
    Late-bound and fully guarded: healer settings must never break dispatch."""
    try:
        from hermes_cli.config import load_config_readonly
        raw = (load_config_readonly() or {}).get("kanban", {}).get("healer", {})
    except Exception:  # health: allow BLE001 -- config read is a dispatch-safety boundary; any failure means defaults
        return HealerConfig()
    if not isinstance(raw, dict):
        return HealerConfig()
    base = HealerConfig()

    def _num(key: str, cast):
        try:
            if key in raw and raw[key] is not None:
                return cast(raw[key])
        except (TypeError, ValueError):
            pass
        return cast(getattr(base, key))

    return HealerConfig(
        enabled=bool(raw.get("enabled", base.enabled)),
        max_retries=max(0, _num("max_retries", int)),
        base_delay_seconds=max(1.0, _num("base_delay_seconds", float)),
        delay_factor=max(1.0, _num("delay_factor", float)),
        shared_failure_threshold=max(2, _num("shared_failure_threshold", int)),
        shared_failure_window_hours=max(
            0.0, _num("shared_failure_window_hours", float)),
        owner_recovery_window_seconds=max(
            0.0, _num("owner_recovery_window_seconds", float)),
    )


# ---------------------------------------------------------------------------
# Durable state
# ---------------------------------------------------------------------------

#: The healer's own schema (CI fix round, strategy item 5): kanban_db.py is
#: at its FILE_LINES ratchet, so these tables moved out of its SCHEMA_SQL
#: into this module with the schema documentation that belongs to the healer.
#: ``ensure_healer_schema`` is the ONLY creator, called at board init
#: (kanban_db_connect); ``heal_board`` never creates, it only repairs a
#: legacy state table missing the watermark column (real passes; DDL is a
#: write, so dry runs touch nothing).
_HEALER_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS healer_task_state (
        task_id        TEXT PRIMARY KEY,
        -- Durable per-card retry ladder; one row per card the healer ever
        -- engaged. phase: waiting | exhausted | failed | paused | budget
        -- (module docstring); attempts: rungs fired; delay_s: the delay of
        -- the armed/last-fired rung; next_retry_at: when the armed rung
        -- fires (NULL = awaiting the next park to anchor from);
        -- last_action_at: last ladder action — healthy-run evidence is
        -- measured from here; last_event_id: the healer's watermark into
        -- task_events. An ``unblocked`` event ABOVE it is a human/agent
        -- release that resets the ladder (review-round-2 ruling); one at or
        -- below it was healer-made.
        fingerprint    TEXT NOT NULL,
        phase          TEXT NOT NULL,
        attempts       INTEGER NOT NULL DEFAULT 0,
        delay_s        REAL NOT NULL DEFAULT 0,
        next_retry_at  REAL,
        last_action_at REAL NOT NULL,
        updated_at     REAL NOT NULL,
        last_event_id  INTEGER
    )""",
    """
    -- One row per shared-failure incident: fingerprint -> the single
    -- problem card that pauses its members. released_at NULL means open:
    -- members join the incident instead of climbing the per-card ladder.
    -- members is the JSON roster (every member id, blast radius included).
    -- owner_cause records what the OPENING pass could PROVE (t_6e91f690):
    -- a cause name means an evidence-gated owner fault (the incident routes
    -- to ops and may auto-release); 'none' means the opening pass verified
    -- this is NOT an owner fault, so auto-release must never touch it;
    -- NULL only ever sits on rows written before the column existed, which
    -- keep the legacy fingerprint-text fallback.
    CREATE TABLE IF NOT EXISTS healer_groups (
        fingerprint     TEXT PRIMARY KEY,
        board           TEXT,
        problem_task_id TEXT NOT NULL,
        opened_at       REAL NOT NULL,
        released_at     REAL,
        members         TEXT NOT NULL,
        owner_cause     TEXT
    )""",
)


def ensure_healer_schema(conn: sqlite3.Connection) -> None:
    """Create the healer tables (``_HEALER_SCHEMA``) if absent and repair a
    pre-watermark state table. Sole creator; called ONLY by board init
    (``kanban_db_connect._init_if_needed``) — the same timing the approved
    head had when kanban_db.py's SCHEMA_SQL made them. Idempotent; DDL only,
    never a row."""
    with _kb.write_txn(conn):
        # One statement per execute: sqlite3.executescript() commits the open
        # write_txn transaction implicitly, which makes write_txn's COMMIT fail.
        for ddl in _HEALER_SCHEMA:
            conn.execute(ddl)
        _repair_legacy_state_table_locked(conn)


def _repair_legacy_state_table_locked(conn: sqlite3.Connection) -> None:
    # Upgrade path for boards where a pre-release probe already created
    # the table without the watermark column (only empty tables exist in the
    # fleet today): ALTER TABLE ADD COLUMN is cheap and guarded by PRAGMA —
    # and if the table itself is absent (PRAGMA returns nothing) this repairs
    # nothing: repair NEVER creates. The healer never deletes its own
    # task-state rows for a terminal-phase card, so NULL only ever sits on
    # rows written before the watermark existed; such a row treats ANY
    # unblocked event as a human reset, which is exactly what the heal_failed
    # comment promises the reader.
    cols = {r[1] for r in conn.execute(
        "PRAGMA table_info(healer_task_state)")}
    if cols and "last_event_id" not in cols:
        conn.execute("ALTER TABLE healer_task_state"
                     " ADD COLUMN last_event_id INTEGER")
    # Same guarded upgrade for the owner-fault column (t_6e91f690): existing
    # fleet boards carry open incident rows the opening pass never labelled;
    # those get NULL and keep the legacy text-fallback semantics.
    gcols = {r[1] for r in conn.execute(
        "PRAGMA table_info(healer_groups)")}
    if gcols and "owner_cause" not in gcols:
        conn.execute("ALTER TABLE healer_groups ADD COLUMN owner_cause TEXT")


def _repair_legacy_state_table(conn: sqlite3.Connection) -> None:
    """Top of every REAL heal pass: heal a degraded ``healer_task_state``
    that exists but predates the watermark column (the reviewed legacy-board
    test pins exactly this). Never creates anything — table creation is
    board-init's (principal-engineer amendment, 2026-12-02)."""
    with _kb.write_txn(conn):
        _repair_legacy_state_table_locked(conn)


def _read_optional(
    conn: sqlite3.Connection, sql: str, params: tuple = ()
) -> list:
    """Rows from a healer table that a dry run may legitimately not have
    created yet (DDL is a write). Any other OperationalError re-raises."""
    try:
        return conn.execute(sql, params).fetchall()
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc):
            return []
        raise


def _get_state(conn: sqlite3.Connection, task_id: str) -> Optional[dict]:
    rows = _read_optional(
        conn, "SELECT * FROM healer_task_state WHERE task_id = ?", (task_id,)
    )
    return dict(rows[0]) if rows else None


def _upsert_state(
    conn: sqlite3.Connection, task_id: str, *, fingerprint: str, phase: str,
    attempts: int, delay_s: float, next_retry_at: Optional[float],
    last_action_at: float, now: float,
) -> None:
    with _kb.write_txn(conn):
        conn.execute(
            "INSERT INTO healer_task_state (task_id, fingerprint, phase, attempts,"
            " delay_s, next_retry_at, last_action_at, updated_at, last_event_id)"
            " VALUES (?,?,?,?,?,?,?,?,?)"
            " ON CONFLICT(task_id) DO UPDATE SET fingerprint=excluded.fingerprint,"
            " phase=excluded.phase, attempts=excluded.attempts,"
            " delay_s=excluded.delay_s, next_retry_at=excluded.next_retry_at,"
            " last_action_at=excluded.last_action_at, updated_at=excluded.updated_at,"
            " last_event_id=excluded.last_event_id",
            (task_id, fingerprint, phase, attempts, delay_s, next_retry_at,
             last_action_at, now, _event_watermark(conn, task_id)),
        )


def _delete_state(conn: sqlite3.Connection, task_id: str) -> None:
    with _kb.write_txn(conn):
        conn.execute("DELETE FROM healer_task_state WHERE task_id = ?", (task_id,))


def _event_watermark(conn: sqlite3.Connection, task_id: str) -> int:
    """Position in this task's event stream (id is AUTOINCREMENT, so newer
    actions always have a strictly larger id; ``created_at`` only has seconds
    resolution and cannot separate same-second actions)."""
    row = conn.execute(
        "SELECT COALESCE(MAX(id), 0) FROM task_events WHERE task_id = ?",
        (task_id,),
    ).fetchone()
    return int(row[0])


def _human_unblocked_since(
    conn: sqlite3.Connection, task_id: str, state: dict
) -> bool:
    """True when someone OTHER than the healer unblocked *task_id* after the
    healer's last recorded action.

    The event payload carries no actor (``unblock_task`` writes a bare
    ``unblocked`` event), so the discriminator is position, not authorship:
    the healer stamps its own event-stream watermark on every state write,
    AFTER its own ``unblock_task`` call has appended its event. Every
    ``unblocked`` the healer itself causes — ladder rungs, group release — is
    therefore at or below the watermark, and a newer one can only be a
    human/agent reset, in ANY phase. (A NULL watermark on a pre-upgrade row
    counts any such event, matching the heal_failed comment's promise that "a
    human unblock resets the ladder"; the one benign false-positive is a
    half-failed group release, which resets a ladder the next pass re-derives
    anyway.)
    """
    row = conn.execute(
        "SELECT 1 FROM task_events WHERE task_id = ? AND kind = 'unblocked'"
        " AND id > ? LIMIT 1",
        (task_id, int(state.get("last_event_id") or 0)),
    ).fetchone()
    return row is not None


# ---------------------------------------------------------------------------
# Classification (pure reads — shared by the live pass and the dry-run CLI)
# ---------------------------------------------------------------------------

def _latest_block_event_kind(conn: sqlite3.Connection, task_id: str) -> Optional[str]:
    """Kind of the newest block-relevant event: ``blocked`` (an agent or
    operator spoke on purpose), ``gave_up`` (the failure breaker parked it),
    ``unblocked``, or None (legacy board with no events)."""
    row = conn.execute(
        "SELECT kind FROM task_events WHERE task_id = ?"
        " AND kind IN ('blocked', 'unblocked', 'gave_up')"
        " ORDER BY id DESC LIMIT 1",
        (task_id,),
    ).fetchone()
    return row["kind"] if row is not None else None


def _has_archived_parent(conn: sqlite3.Connection, task_id: str) -> bool:
    """Evan's rule: a card whose parent is archived must never be released —
    it would strand. Parent links are rows in ``task_links``, not a column."""
    row = conn.execute(
        "SELECT 1 FROM task_links l JOIN tasks p ON p.id = l.parent_id"
        " WHERE l.child_id = ? AND p.status = 'archived' LIMIT 1",
        (task_id,),
    ).fetchone()
    return row is not None


def _error_fingerprint(error_text: str) -> str:
    """Dispatcher's own fingerprinter (same normalisation the systemic-error
    alert uses), imported late to keep the module import graph acyclic."""
    from hermes_cli import kanban_db_dispatch as _kbd
    return _kbd._error_fingerprint(error_text)


#: Run outcomes that prove the card's pipeline worked: the run ENDED and the
#: ending was not a crash/timeout/reclaim (whitelist, so a future failure
#: outcome can never sneak in as "health"). This is review-round-2 doctrine:
#: a ladder may reset only on a run that ended healthy, never on elapsed
#: time — the dispatcher's own vocabulary, ``task_runs.outcome``.
_HEALTHY_RUN_OUTCOMES = (
    "completed", "blocked", "review_requested", "changes_requested",
    "scheduled",
)


def _healthy_run_since(
    conn: sqlite3.Connection, task_id: str, since_ts: float
) -> bool:
    """True when a run of *task_id* ENDED HEALTHY after *since_ts* (the
    healer's last ladder action). ``ended_at IS NULL`` = still running:
    proves nothing."""
    row = conn.execute(
        "SELECT 1 FROM task_runs WHERE task_id = ? AND ended_at IS NOT NULL"
        f" AND ended_at > ? AND outcome IN ({','.join('?' * len(_HEALTHY_RUN_OUTCOMES))})"
        " LIMIT 1",
        (task_id, since_ts, *_HEALTHY_RUN_OUTCOMES),
    ).fetchone()
    return row is not None


def _latest_park_event(
    conn: sqlite3.Connection, task_id: str
) -> Optional[tuple]:
    """``(id, created_at)`` of the newest ``gave_up`` event, or None."""
    row = conn.execute(
        "SELECT id, created_at FROM task_events WHERE task_id = ?"
        " AND kind = 'gave_up' ORDER BY id DESC LIMIT 1",
        (task_id,),
    ).fetchone()
    return (int(row["id"]), float(row["created_at"])) if row else None


def _park_anchor(park_ts: Optional[float], now: float) -> float:
    """Timestamp a rung's delay starts from: the crash park itself.

    Review round-2 defect Q3: the pause runs from the moment the card was
    (re-)parked, NEVER from when the previous retry fired — the worker run
    between a fire and the re-park is not "waiting already earned"; it
    usually ended in the very crash that re-parked the card. Arming a rung
    from the fire instant let a slow loop re-fire 30 s after the re-park.

    ``park_ts`` is the park event's wall-clock stamp. In production it is
    always ``<= now`` (both are the host wall clock and the healer ticks
    right after the park), so the stamp is used directly. It is trusted
    only in that case: on a board whose ``now`` is NOT the wall clock (a
    test harness with an injected clock, where event rows carry real
    wall-clock seconds and so appear "in the future"), the stamp is
    meaningless against ``now`` and the sighting instant is used instead —
    the earliest time that park is knowable at. The fallback is never the
    fire/last-action time, which would re-create Q3.
    """
    if park_ts is not None and park_ts <= now:
        return park_ts
    return now


def _respawn_blocker_match(error_text: str) -> bool:
    from hermes_cli import kanban_db_dispatch as _kbd
    # A compiled regex .search on a string cannot raise; the only real
    # failure mode is a non-string value on a legacy row, so coerce the
    # input and drop the guard (CI fix round, strategy item 2).
    return _kbd._RESPAWN_BLOCKER_RE.search((error_text or "")[:500]) is not None


def _quota_diagnosis(error_text: str) -> str:
    """The ONLY region the quota/auth guards may read (t_fe07a02e).

    A dead-worker stitch has two authors: US (the death clause and the
    spliced owner note — the diagnosis of how the run was booked) and the
    WORKER (the quoted last output — its own prose: status sentences,
    quoted card bodies, test copy). Any guard token can appear in the
    worker's words as a quotation about something else — "warning still
    rate-limited at 300 s" described CODE, not a wall, and refused
    t_69607cbc's crash ladder on every pass. So on crash grammar the
    guards match the wrapper only; text that does not match the crash
    grammar is entirely our own diagnostic (rate-limit stamps, host
    faults) and stays whole. The length cap rides the returned region,
    so both guard tests see the same bounded window.
    """
    wrapper, _tail = split_worker_error(error_text)
    return (wrapper or error_text or "")[:500]


def classify_blocked(conn: sqlite3.Connection, task: dict) -> tuple[str, Optional[str], Optional[str]]:
    """Sort one ``blocked`` row into (group, fingerprint, latest_event_kind).

    ``group`` is one of ``archived_parent | deliberate | quota | budget |
    crash | owner_fault``. Order matters: Evan's archived-parent rule is
    checked FIRST, and
    an explicit ``blocked`` event newer than any breaker park makes the card
    deliberate even when a crash error is still stamped on it (the measured
    85-card pattern: breaker parks, the worker classifies ``needs_input``).
    """
    error = (task.get("last_failure_error") or "").strip()
    latest = _latest_block_event_kind(conn, task["id"])
    if _has_archived_parent(conn, task["id"]):
        return "archived_parent", None, latest
    if not error:
        return "deliberate", None, latest
    lowered = error.lower()
    if _BUDGET_MARKER in lowered:
        return "budget", _error_fingerprint(error), latest
    # The budget marker above stays a WHOLE-TEXT test on purpose: its
    # canonical producer (the delegation tooling's exit line) lives in the
    # worker's own words. The quota guards below read the diagnostic
    # region only — a worker quotation has never booked a quota wall
    # (t_fe07a02e; the dispatcher books walls structurally, by exit code).
    diagnosis = _quota_diagnosis(error)
    if (any(m in diagnosis.lower() for m in _QUOTA_MARKERS)
            or _respawn_blocker_match(diagnosis)):
        return "quota", _error_fingerprint(error), latest
    if latest == "gave_up":
        # Owner fault (t_6e91f690): the fingerprint only counts when the
        # cause is LIVE on disk right now — the phrase legitimately appears
        # in quoted worker tails as prose about other things (t_69607cbc
        # doctrine), and evidence probes fail open to a plain crash.
        cause = _ofault.owner_fault_cause(error)
        if (cause is not None
                and _ofault.owner_blocked_evidence(cause, task.get("assignee"))):
            return "owner_fault", _error_fingerprint(error), latest
        return "crash", _error_fingerprint(error), latest
    # Explicit 'blocked' (agent spoke after any crash) or a legacy row with no
    # events: the healer cannot tell intent from accident — never touch it.
    return "deliberate", _error_fingerprint(error), latest


# ---------------------------------------------------------------------------
# Heal pass
# ---------------------------------------------------------------------------

@dataclass
class HealResult:
    """Per-tick outcome. Every entry is a plain dict of the fields the log
    line carries, so tests and the CLI assert on data, not prose."""

    deliberate: list[dict] = field(default_factory=list)
    retried: list[dict] = field(default_factory=list)
    scheduled: list[dict] = field(default_factory=list)
    failed: list[dict] = field(default_factory=list)
    groups_opened: list[dict] = field(default_factory=list)
    groups_released: list[dict] = field(default_factory=list)
    #: Released fingerprints that met the cluster threshold again on STALE
    #: (pre-release) evidence and were refused a re-open. Nothing was
    #: engaged — deliberately absent from ``touched``/``report_ids``; this
    #: is the "why did no new incident appear" signal for logs and the CLI.
    groups_rearm_refused: list[dict] = field(default_factory=list)
    budget_routed: list[dict] = field(default_factory=list)
    quota: list[dict] = field(default_factory=list)
    archived_parent: list[dict] = field(default_factory=list)
    #: Owner-fault cards held out of the ladder (parked/drained profile);
    #: they change no card row, only the healer's own state (t_6e91f690).
    owner_hold: list[dict] = field(default_factory=list)
    dry_run: bool = False

    @property
    def touched(self) -> list[str]:
        """Task ids whose rows this tick actually changed (dry-run: always
        empty — nothing is changed)."""
        if self.dry_run:
            return []
        ids = [r["task_id"] for r in self.retried]
        ids += [r["task_id"] for r in self.failed]
        ids += [r["task_id"] for r in self.budget_routed]
        for rel in self.groups_released:
            ids += list(rel["members"])
        return sorted(set(ids))

    def report_ids(self) -> list[str]:
        """Everything the pass engaged with — what ``DispatchResult.healed``
        publishes, including dry-run intent."""
        ids = [r["task_id"] for r in self.retried]
        ids += [r["task_id"] for r in self.scheduled]
        ids += [r["task_id"] for r in self.failed]
        ids += [r["task_id"] for r in self.budget_routed]
        ids += [r["task_id"] for r in self.quota]
        ids += [r["task_id"] for r in self.archived_parent]
        ids += [r["task_id"] for r in self.owner_hold]
        for grp in self.groups_opened + self.groups_released:
            ids += list(grp["members"])
        return sorted(set(ids))


_BLOCKED_SCAN_SQL = (
    "SELECT id, title, body, assignee, created_by, status,"
    " consecutive_failures, last_failure_error"
    " FROM tasks WHERE status = 'blocked' ORDER BY id"
)

_BUDGET_COMMENT = (
    "The kanban healer (the plain-code watchdog on the dispatcher's tick that "
    "retries cards workers crashed on) will not retry this card: the worker ran "
    "out of its per-run step budget ('Iteration budget exhausted'), and no "
    "retry fixes a card too big for one run. Reassigning this card to its "
    "creator so it can be split into smaller cards — the kanban board is the "
    "fleet's task queue and a card that outgrows one worker run blocks a lane "
    "for nobody's benefit."
)

_FAILED_COMMENT = (
    "The kanban healer gave up on this card after {attempts} crash-retries "
    "(backoff ladder {ladder}): the worker kept crashing with the same error, "
    "and its last error is stamped on this card (`last_failure_error`, plus "
    "the `gave_up` events above). The kanban board is the fleet's task queue; "
    "this card stays blocked so no more workers burn time on it. A human "
    "should read the error, fix the environment or reshape the card, then "
    "unblock it — a human unblock resets the healer's retry ladder."
)


def _iso(ts: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(ts))


def _problem_card_body(board: Optional[str], fingerprint: str, members: list[dict],
                       sample_error: str, opened_at: float, threshold: int,
                       window_hours: float, fault: Optional[str] = None) -> str:
    """One incident card in the eight-field ``incident-report`` format, with
    the plain-English rule honoured (every named thing gets a what/why)."""
    listing = "\n".join(
        f"- `{m['task_id']}` — {m['title']}"
        f"{' (crash-parked; auto-releases when this card is done)' if m['crash_eligible'] else ' (deliberately blocked; a human still releases it)'}"
        for m in members
    )
    board_name = board or "the default board"
    routing = ""
    if fault is not None:
        routing = f"""
**Routing**: this incident is the owner-fault family (`{fault}` — the
assignee profiles cannot serve workers right now). It is assigned to
`ops` (the fleet operations profile) on purpose: an incident card must
never be assigned to a profile the incident itself names, and when the
cause clears the healer closes this card and releases the members on its
own — no one needs to work it, only to know it happened.
"""
    return f"""## Incident: shared kanban failure on board `{board_name}`

**Problem**: {len(members)} kanban cards are blocked at once with the same
error fingerprint (`{fingerprint}`). The kanban board is the fleet's task
queue; the dispatcher hands cards to worker agents and parks a card in
`blocked` when its worker keeps crashing. Many unrelated cards failing the
same way is one shared cause — a host, gateway, or model-access fault — not
{len(members)} separate card problems.

**Source**: unknown until investigated. The healer (the plain-code watchdog
on the dispatcher tick) detected the cluster; the raw error is quoted below.

> {sample_error}

**Impact felt at**: all {len(members)} cards below are stalled; their agents
cannot work, and the healer pauses its retry ladder for them while this card
is open.

**Measurable impact**: {len(members)} blocked cards sharing fingerprint
`{fingerprint}` — each one crash-parked within the last {window_hours:g}h
(healer threshold: {threshold} cards inside that window).

**Hosts/services**: the Hermes gateway kanban dispatcher
(`hermes_cli/kanban_db_dispatch.py` — the code that hands cards to workers and
counts their crashes) on whatever host runs board `{board_name}`.

**Time of event**: healer first saw the cluster at {_iso(opened_at)}.
{routing}

**Blast radius**: every card below, plus any new card crashing with this
fingerprint until this card is closed.

**Evidence** (member cards, in this board's database):

{listing}

Closing this card (done) releases the crash-parked members together;
deliberately blocked members need their own human unblock either way.

deliverable: none
"""


def _open_problem_card(
    conn: sqlite3.Connection, *, board: Optional[str], fingerprint: str,
    members: list[dict], sample_error: str, opened_at: float, threshold: int,
    window_hours: float, fault: Optional[str] = None,
) -> str:
    # Owner faults route to `ops` explicitly (t_6e91f690): an UNASSIGNED
    # incident gets the board's `kanban.default_assignee` on the next
    # dispatch tick — that is how all four Dec 5 incidents landed on the
    # parked profile they were about.
    return _kb.create_task(
        conn,
        title=f"Healer incident: shared kanban failure on board {board or 'default'} — {fingerprint[:60]}",
        body=_problem_card_body(board, fingerprint, members, sample_error, opened_at, threshold, window_hours, fault=fault),
        assignee=_ofault.OWNER_FAULT_ROUTE if fault is not None else None,
        created_by=HEALER_AUTHOR,
    )


def _release_member(conn: sqlite3.Connection, task_id: str) -> bool:
    """Unblock one crash-parked member back to its source phase."""
    return _kb.unblock_task(conn, task_id)


# ---------------------------------------------------------------------------
# Repeat-suppression for heal_archived_parent (t_4e83d94a)
# ---------------------------------------------------------------------------

class _WarnOnceGate:
    """Log-only memory of which ``(board, task, action)`` states have already
    been announced at WARNING. It lives in process memory on purpose: the
    healer's real state machine (``healer_task_state``) must not learn
    logging concerns, and a gateway restart re-announcing each stuck card
    once is acceptable news. The defect this exists for (t_4e83d94a): a card
    blocked on an archived parent cannot self-heal (Evan's rule), so every
    dispatcher tick (~98 s) re-observed the identical unchanged state and
    logged it as WARNING — 885 lines per card per day, ~55,000 a day fleet-
    wide, exhausting the log shipper's daily budget and queueing real errors
    behind noise.

    A *pass* is one :func:`heal_board` call. Keys observed during the pass
    are collected; when the pass ends, any key the same board observed on the
    PREVIOUS pass but not this one is forgotten — that state just changed
    (parent unarchived, card released, action differs) — so its next
    appearance is news again and warns. No lock: the dispatcher heals one
    board per tick under its single-writer lock; a mid-pass exception leaves
    a stale collect bucket that the next ``begin_pass`` overwrites, and one
    extra full pass evicts it. Self-healing, log-only.
    """

    def __init__(self) -> None:
        self._warned: set[tuple[str, str, str]] = set()
        self._seen_by_board: dict[str, set[tuple[str, str, str]]] = {}
        self._collect: dict[str, set[tuple[str, str, str]]] = {}

    def begin_pass(self, board: str) -> None:
        self._collect[board] = set()

    def end_pass(self, board: str) -> None:
        active = self._collect.pop(board, set())
        for gone in self._seen_by_board.get(board, set()) - active:
            self._warned.discard(gone)
        self._seen_by_board[board] = active

    def should_announce(self, key: tuple[str, str, str]) -> bool:
        self._collect.setdefault(key[0], set()).add(key)
        if key in self._warned:
            return False
        self._warned.add(key)
        return True

    def reset(self) -> None:
        """Forget everything. Test hook: a module-level gate outlives one
        pytest test and would otherwise leak warnings across tests."""
        self._warned.clear()
        self._seen_by_board.clear()
        self._collect.clear()


#: The only gated line today. Both heal_archived_parent sites (the
#: archived_parent handler and the group-release sweep) go through it, so
#: one (board, task, action) state yields exactly one WARNING per change.
_ARCHIVED_PARENT_GATE = _WarnOnceGate()


def _log_archived_parent(board: Optional[str], task_id: str,
                         action: str = "left_blocked") -> None:
    """WARNING once per unchanged (board, task, action); DEBUG on repeats.

    The parseable prefix ``heal_archived_parent board=… task=… action=…``
    is unchanged; suppressed repeats carry a trailing ``repeat=suppressed``
    so DEBUG-level triage can still count them."""
    key = (board or "default", task_id, action)
    if _ARCHIVED_PARENT_GATE.should_announce(key):
        logger.warning("heal_archived_parent board=%s task=%s action=%s", *key)
    else:
        logger.debug("heal_archived_parent board=%s task=%s action=%s"
                     " repeat=suppressed", *key)


def heal_board(
    conn: sqlite3.Connection,
    *,
    board: Optional[str] = None,
    now: Optional[float] = None,
    config: Optional[HealerConfig] = None,
    dry_run: bool = False,
) -> HealResult:
    """One healer pass over this board's blocked cards. Called at the end of
    every dispatcher tick (single-writer lock already held) and by
    ``hermes kanban heal``. ``now`` is injectable for tests; ``dry_run``
    reports intent and writes nothing.

    Orchestrator only (CI fix round, principal-engineer strategy item 1):
    phase 1 classifies/clusters/opens groups, phase 2 hands each card to its
    group handler, phase 3 releases closed groups. Behaviour is the approved
    ``e1ae98d81c`` behaviour, line for line — the unmodified healer tests are
    the proof."""
    cfg = config or healer_config()
    result = HealResult(dry_run=bool(dry_run))
    # Healer tables are CREATED at board init (kanban_db_connect calls
    # ensure_healer_schema; kanban_db.py's SCHEMA_SQL no longer owns them —
    # FILE_LINES ratchet; principal-engineer amendment keeps the approved
    # head's create-at-connect timing). A real pass only repairs a legacy
    # table that lost the watermark column; a dry run writes nothing at all
    # (DDL is a write — the reviewed legacy-board test pins that).
    if not dry_run:
        _repair_legacy_state_table(conn)
    if not cfg.enabled:
        return result
    now = time.time() if now is None else float(now)
    if not dry_run:
        # Housekeeping (review round 1): a card that reached a terminal state
        # can never be healed again, but its ladder row used to linger
        # forever — e.g. a card whose retry succeeded and later completed.
        # Drop those rows so healer_task_state stays bounded without ever
        # touching a live ladder (waiting/exhausted rows sit on blocked or
        # running cards, never on done/archived ones).
        with _kb.write_txn(conn):
            conn.execute(
                "DELETE FROM healer_task_state WHERE task_id IN"
                " (SELECT id FROM tasks WHERE status IN ('done', 'archived'))"
            )

    rows = [dict(r) for r in conn.execute(_BLOCKED_SCAN_SQL)]
    delays = cfg.ladder_delays()
    # Repeat-suppression pass boundary (t_4e83d94a): everything the healers
    # announce on THIS pass is collected so end_pass can forget keys whose
    # state just changed. Placed after the enabled/legacy guards so a
    # disabled healer (which observes nothing) never reconciles the gate.
    board_key = board or "default"
    _ARCHIVED_PARENT_GATE.begin_pass(board_key)
    # -- phase 1: classify, cluster, and open shared-failure groups ----------
    # Groups open BEFORE the per-card pass, so a card whose fingerprint just
    # joined a cluster is claimed by the group on the same tick instead of
    # first being handed a per-card ladder it will never climb.
    classified, held = _classify_and_open_groups(
        conn, rows, cfg, now, dry_run, result, board=board)
    # -- phase 2: per-card pass ----------------------------------------------
    for tid, (task, group, fp, latest, state) in classified.items():
        _heal_one(conn, task=task, group=group, fp=fp, latest=latest,
                  state=state, cfg=cfg, delays=delays, now=now,
                  dry_run=dry_run, result=result, board=board, held=held)
    # -- shared-failure groups: release -------------------------------------
    _release_groups(conn, board=board, now=now, dry_run=dry_run, result=result)
    # -- owner-fault incidents: evidence-driven auto-release (t_6e91f690) ---
    _auto_release_owner_faults(conn, board=board, cfg=cfg, now=now,
                               dry_run=dry_run, result=result)
    _ARCHIVED_PARENT_GATE.end_pass(board_key)
    return result


def run_healer_pass(
    conn: sqlite3.Connection,
    *,
    board: Optional[str] = None,
    dry_run: bool = False,
    result: Any,
) -> None:
    """The dispatcher tick's entire healer surface (CI fix round, strategy
    item 4): run one :func:`heal_board` pass and publish the engaged ids on
    ``result.healed`` (a ``DispatchResult``; typed ``Any`` to keep the
    import graph acyclic). The guard lives HERE, with the healer, so the
    tick's call site is an import plus one call and cannot lose the
    safety net by moving."""
    try:
        heal = heal_board(conn, board=board, dry_run=dry_run)
        result.healed = heal.report_ids()
    except Exception:  # health: allow BLE001 -- tick isolation: a healer failure is logged with traceback and must never take the dispatch tick down
        _kb._log.exception("kanban healer pass failed; tick continues")


#: Event kinds that book a park moment. A breaker trip writes
#: ``gave_up``, the crash reaper writes ``crashed``, and a spawn-refusal
#: park (host burst, t_c09f1c38's shape) books ``spawn_failed`` +
#: ``blocked`` and NEVER a crash event — round-2 review proved anchoring
#: on crash kinds alone made every spawn-failure park look eternally
#: fresh (6 four-day-old systemd-scope parks counted toward a new
#: incident). Parks older than the event stream leave only run ends.
_PARK_EVENT_KINDS = ("crashed", "gave_up", "spawn_failed", "blocked")


def _latest_park_ts(conn: sqlite3.Connection, task_id: str) -> Optional[float]:
    """Timestamp of the card's newest park evidence, or ``None`` when the
    card has no timestamped park evidence at all (the benefit-of-the-doubt
    case — review round-2 finding 2).

    Anchors on every stamp a park actually leaves: park-kind events
    (:data:`_PARK_EVENT_KINDS`) and, for parks older than the event
    stream, the newest closed run's ``ended_at``. The max, not the first
    hit: a re-block after an old crash is newer evidence of why the card
    sits blocked.
    """
    placeholders = ",".join("?" * len(_PARK_EVENT_KINDS))
    marks: list[float] = []
    row = conn.execute(
        f"SELECT MAX(created_at) AS ts FROM task_events WHERE task_id = ?"
        f" AND kind IN ({placeholders})",
        (task_id, *_PARK_EVENT_KINDS),
    ).fetchone()
    if row and row["ts"] is not None:
        marks.append(float(row["ts"]))
    row = conn.execute(
        "SELECT MAX(ended_at) AS ts FROM task_runs"
        " WHERE task_id = ? AND ended_at IS NOT NULL",
        (task_id,),
    ).fetchone()
    if row and row["ts"] is not None:
        marks.append(float(row["ts"]))
    return max(marks) if marks else None


def _crash_park_is_recent(parked_at: Optional[float], now: float, window_s: float) -> bool:
    """Age gate for shared-failure counting (t_d63d98a8). A park with no
    timestamped evidence at all, or stamped ahead of ``now``, gets the
    benefit of the doubt — the same trust rule as ``_park_anchor``: an
    untrustworthy clock is never evidence of age. A park genuinely older
    than the window is evidence of an OLD fault and must not help mint a
    new incident."""
    if parked_at is None or parked_at > now:
        return True
    return (now - parked_at) <= window_s


def _legacy_fingerprint(error_text: str) -> str:
    """The fingerprint rule from BEFORE t_d63d98a8, frozen verbatim (main @
    3de70b1ac7, ``kanban_db_dispatch._error_fingerprint``).

    This is not dead code awaiting cleanup: every ``healer_groups`` row
    written before the fingerprint change is keyed by THIS rule, and the
    deploy-transition guard in ``_classify_and_open_groups`` must be able to
    read those rows through it. Do not "fix" it to match the new
    fingerprint — that defeats the only reason it exists."""
    fp = re.sub(r"\bpid \d+\b", "pid N", error_text[:80])
    fp = re.sub(r"\b\d{10,}\b", "<TS>", fp)
    return fp.lower().strip()


def _member_error_carries_key(error_text: str, group_fingerprint: str) -> bool:
    """Does *error_text* fingerprint to *group_fingerprint* under EITHER
    era of the fingerprint rule?

    Deploy transition (review round-4, PR #95): every deployed
    ``healer_groups`` row carries the LEGACY key (the frozen first-80 rule
    above); rows minted after the deploy carry the new key. A comparison
    that knows only the current rule releases ZERO wrapped members from a
    legacy-key group when the incident card completes — yet the pass stamps
    ``released_at`` anyway, stranding the members blocked forever (live
    census: 2 open legacy-key wrapped groups, 7 releasable members).
    Accept either era at the release gate.
    """
    return (_error_fingerprint(error_text) == group_fingerprint
            or _legacy_fingerprint(error_text) == group_fingerprint)


#: Run outcomes that book a genuine infra/crash failure and therefore count
#: as crash evidence for RE-ARMING a released group (card t_e6c1ade0): the
#: host refused the spawn (systemd-scope burst), the worker died (host fault
#: / OOM), a restart wave lost the worker (reclaim), the runtime cap killed
#: it, or the breaker tripped on the spawn path (the trip closes the run as
#: ``gave_up`` carrying the crash text). ``rate_limited`` is excluded by the
#: quota doctrine — it requeues without counting a failure and the healer
#: never drives quota. ``completed``/``blocked``/review outcomes are healthy
#: or deliberate transitions, not crash evidence.
_REARM_EVIDENCE_OUTCOMES = (
    "spawn_failed", "crashed", "reclaimed", "timed_out", "gave_up",
)

#: Closed runs walked per candidate card. Re-arm wants the newest sighting,
#: not a history audit; no board keeps thousands of post-release crash runs
#: on one blocked card, and the bound keeps the gate tick-cheap.
_REARM_RUN_SCAN_LIMIT = 20


def _fresh_rearm_evidence(
    conn: sqlite3.Connection, fingerprint: str, released_at: float,
    blocked_task_ids: list[str],
) -> Optional[str]:
    """Task id of a blocked card whose crash run re-fired AFTER the release.

    The re-arm gate for released fingerprints (card t_e6c1ade0). The stamps
    that re-formed the cluster may all predate the release — deliberate
    blocks keep ``last_failure_error`` for the card's whole life — so
    without this the healer re-opened the same dead incident forever (live:
    t_c09f1c38 re-fired 4 days after a 35-second burst, every ~2 ticks from
    then on). Evidence must be NEW: a run with an infra/crash outcome
    (:data:`_REARM_EVIDENCE_OUTCOMES`) whose error re-fingerprints to
    *fingerprint* and whose ``ended_at`` is newer than *released_at*. The
    run's own error text is the evidence, NOT the card's current stamp —
    stamps drift across parks (review-round-3 ruling) and a drifted fresh
    crash is still fresh. Returns the sighting task id, or None (stale only).
    """
    placeholders = ",".join("?" * len(_REARM_EVIDENCE_OUTCOMES))
    for tid in blocked_task_ids:
        for row in conn.execute(
            "SELECT outcome, error FROM task_runs"
            " WHERE task_id = ? AND ended_at IS NOT NULL AND ended_at > ?"
            f" AND outcome IN ({placeholders})"
            " ORDER BY id DESC LIMIT ?",
            (tid, released_at, *_REARM_EVIDENCE_OUTCOMES,
             _REARM_RUN_SCAN_LIMIT),
        ).fetchall():
            if _error_fingerprint(row["error"] or "") == fingerprint:
                return tid
    return None


def _classify_and_open_groups(
    conn: sqlite3.Connection,
    rows: list[dict],
    cfg: HealerConfig,
    now: float,
    dry_run: bool,
    result: HealResult,
    *,
    board: Optional[str] = None,
) -> tuple[dict, dict]:
    """Phase 1. Returns ``(classified, held)``: per-card
    ``(task, group, fingerprint, latest_event_kind, state)`` keyed by id, and
    every fingerprint held open by a group (pre-existing plus newly opened).
    """
    open_groups = {
        g["fingerprint"]: dict(g)
        for g in _read_optional(
            conn, "SELECT * FROM healer_groups WHERE released_at IS NULL"
        )
    }
    classified: dict[str, tuple[dict, str, Optional[str], Optional[str], Optional[dict]]] = {}
    cluster: dict[str, list[dict]] = {}
    for task in rows:
        tid = task["id"]
        group, fp, latest = classify_blocked(conn, task)
        state = _get_state(conn, tid)
        # An unblock from OUTSIDE the healer resets its ladder in every phase
        # — failed/budget (the card's promise: "a human unblock resets the
        # retry ladder") and waiting/exhausted alike. The predicate is
        # event-stream position, not the latest event kind: the classic
        # sequence is unblock -> worker re-claims -> crash-park again, so by
        # the time the healer looks the latest event is already ``gave_up``
        # and a kind-based check misses the reset entirely. It is safe in the
        # ladder phases because the healer stamps its watermark AFTER its own
        # ``unblock_task`` calls, so healer-caused releases sit at or below
        # the watermark and a newer ``unblocked`` is necessarily someone
        # else's deliberate release. (Review-round-2 ruling: resets are
        # evidence-driven — a release event or a healthy run — never a clock.)
        if state is not None and _human_unblocked_since(conn, tid, state):
            if not dry_run:
                _delete_state(conn, tid)
            state = None
        classified[tid] = (task, group, fp, latest, state)
        # Blast radius counts EVERY blocked card whose error carries a
        # fingerprint (quota walls and budget cards excepted — the cooldown
        # machinery owns the first, the second is a per-card condition):
        # the measured systemd-scope population was 8 cards that agents had
        # typed ``needs_input`` after the host refused to spawn. Clustering
        # on crash-classified cards alone would never have seen them.
        # ``crash_eligible`` marks the ones the healer may actually drive
        # (pause / per-card ladder); the rest are blast radius only.
        if fp and group not in ("quota", "budget"):
            cluster.setdefault(fp, []).append({
                "task_id": tid, "title": task.get("title") or tid,
                # The classifier's verdict for THIS card this pass — the
                # incident-label gate below reads it so an incident is only
                # branded an owner fault when at least one member carries
                # the live-evidence verdict, not merely the phrase.
                "group": group,
                # owner_fault members are crash-eligible: the shared group
                # (and its auto-release) owns them, so the per-card hold
                # must not strand them outside the release roster.
                "crash_eligible": group in ("crash", "owner_fault"),
                "parked_at": _latest_park_ts(conn, tid),
                "error_text": task.get("last_failure_error") or "",
            })

    held: dict[str, dict] = dict(open_groups)
    window_s = cfg.shared_failure_window_hours * 3600.0
    # Released groups (card t_e6c1ade0): a human already closed the incident
    # this fingerprint opened. Re-clustering the same blocked cards proves
    # nothing — deliberate blocks keep their ``last_failure_error`` stamp
    # forever, so without a freshness gate every later pass re-opened an
    # identical incident on dead pre-release evidence, forever. Preload like
    # ``open_groups``; per-fingerprint evidence runs only when a released
    # fingerprint re-meets the threshold.
    released_at = {
        str(g["fingerprint"]): float(g["released_at"])
        for g in _read_optional(
            conn, "SELECT fingerprint, released_at FROM healer_groups"
                  " WHERE released_at IS NOT NULL"
        )
    }
    blocked_ids = [t["id"] for t in rows]
    for fp, members in cluster.items():
        # Recency gate (t_d63d98a8): only parks inside the window count and
        # join the roster. The first live sweep minted one 16-member
        # incident from parks spanning 4 prior days (t_3def6189) — age is
        # the tell that a cluster is history, not a live shared fault.
        members = [m for m in members
                   if _crash_park_is_recent(m["parked_at"], now, window_s)]
        if len(members) < cfg.shared_failure_threshold:
            continue
        # Deploy transition (review round-2, finding 3): every deployed
        # healer_groups row is keyed by the pre-change first-80 fingerprint,
        # so a new-key cluster is blind to it. Read the cluster through that
        # LEGACY key too: an incident still OPEN under the old key already
        # owns these cards (a second problem card would be a duplicate), and
        # one RELEASED under the old key keeps #93's fresh-evidence gate. A
        # key change must never duplicate an incident a human is dealing
        # with — nor resurrect one a human already dealt with.
        legacy_fps = {_legacy_fingerprint(m["error_text"]) for m in members}
        if fp in held or legacy_fps & held.keys():
            continue
        rel = [released_at[x]
               for x in ({fp} | legacy_fps) & released_at.keys()]
        rel_at = max(rel) if rel else None
        if rel_at is not None and _fresh_rearm_evidence(
            conn, fp, rel_at, blocked_ids,
        ) is None:
            result.groups_rearm_refused.append({
                "fingerprint": fp,
                "members": sorted(m["task_id"] for m in members),
                "released_at": rel_at,
            })
            logger.info(
                "heal_group_rearm_refused board=%s fingerprint=%s"
                " released_at=%.0f members=%d",
                board or "default", fp, rel_at, len(members))
            continue
        sample = ""
        for m in members:
            row = conn.execute(
                "SELECT last_failure_error FROM tasks WHERE id = ?", (m["task_id"],)
            ).fetchone()
            if row is not None and row["last_failure_error"]:
                sample = row["last_failure_error"]
                break
        # Incident-label gate (t_6e91f690, t_69607cbc doctrine): a
        # fingerprint that merely QUOTES the family phrase (dead workers
        # quoting another card's death) must not brand a crash cluster as
        # an owner fault. Only a member the classifier itself held as
        # owner_fault this pass — phrase + LIVE evidence — names the
        # cause. Text alone never routes, and text alone never makes an
        # incident auto-releasable: the stored verdict is what the
        # auto-release pass reads, because by release time the evidence
        # is gone by definition and cannot be re-proven.
        fault = None
        for m in members:
            if m["group"] == "owner_fault":
                fault = _ofault.owner_fault_cause(m["error_text"])
                break
        if not dry_run:
            problem_id = _open_problem_card(
                conn, board=board, fingerprint=fp, members=members,
                sample_error=sample, opened_at=now, threshold=cfg.shared_failure_threshold,
                window_hours=cfg.shared_failure_window_hours, fault=fault,
            )
            conn.execute(
                "INSERT INTO healer_groups (fingerprint, board, problem_task_id,"
                " opened_at, members, owner_cause) VALUES (?,?,?,?,?,?)"
                " ON CONFLICT(fingerprint) DO UPDATE SET board=excluded.board,"
                " problem_task_id=excluded.problem_task_id, opened_at=excluded.opened_at,"
                " members=excluded.members, owner_cause=excluded.owner_cause,"
                " released_at=NULL",
                (fp, board, problem_id, now,
                 json.dumps([m["task_id"] for m in members]),
                 # 'none' is an explicit VERDICT, not an absence: it tells
                 # the auto-release pass "checked, not an owner fault".
                 # NULL is reserved for rows predating the column.
                 fault if fault is not None else "none"),
            )
        else:
            problem_id = None
        held[fp] = {"fingerprint": fp, "problem_task_id": problem_id}
        result.groups_opened.append({"fingerprint": fp, "problem_task_id": problem_id,
                                     "members": [m["task_id"] for m in members]})
        logger.error("heal_group board=%s fingerprint=%s members=%d problem_task=%s",
                     board or "default", fp, len(members), problem_id)
    return classified, held


def _heal_one(
    conn: sqlite3.Connection,
    *,
    task: dict,
    group: str,
    fp: Optional[str],
    latest: Optional[str],
    state: Optional[dict],
    cfg: HealerConfig,
    delays: list[float],
    now: float,
    dry_run: bool,
    result: HealResult,
    board: Optional[str],
    held: dict,
) -> None:
    """Phase 2: hand one classified card to its group's handler, dispatched
    from ``_GROUP_HANDLERS`` (a dict, not an if-ladder — CI fix round).

    ``latest`` (newest block-event kind) rides along so handlers and future
    log lines can see the classification evidence; ``classify_blocked``
    already folded its decision into ``group``."""
    handler = _GROUP_HANDLERS.get(group)
    if handler is None:  # classify_blocked only returns known groups
        return
    handler(conn, board=board, task=task, tid=task["id"], fp=fp, state=state,
            cfg=cfg, delays=delays, now=now, dry_run=dry_run, result=result,
            held=held)


# -- phase 2: one small handler per group ------------------------------------
# Every handler takes the uniform ``_heal_one`` keyword set and consumes what
# it needs (``**_ignored`` swallows the rest); a group the healer must not
# touch is a two-line handler, not a branch someone must not delete later.

def _on_archived_parent(_conn: sqlite3.Connection, **kw: Any) -> None:
    result, board, tid = kw["result"], kw["board"], kw["tid"]
    result.archived_parent.append({"task_id": tid})
    _log_archived_parent(board, tid)


def _on_deliberate(_conn: sqlite3.Connection, **kw: Any) -> None:
    result, board, tid = kw["result"], kw["board"], kw["tid"]
    result.deliberate.append({"task_id": tid})
    logger.info("heal_deliberate board=%s task=%s action=untouched",
                board or "default", tid)


def _on_quota(_conn: sqlite3.Connection, **kw: Any) -> None:
    result, board, tid, fp = kw["result"], kw["board"], kw["tid"], kw["fp"]
    result.quota.append({"task_id": tid})
    logger.info("heal_quota board=%s task=%s action=left_blocked_fingerprint=%s",
                board or "default", tid, fp)


def _on_budget(conn: sqlite3.Connection, **kw: Any) -> None:
    task, state, now = kw["task"], kw["state"], kw["now"]
    result, board, tid, fp = kw["result"], kw["board"], kw["tid"], kw["fp"]
    dry_run = kw["dry_run"]
    if state is not None and state["phase"] == "budget":
        return  # already routed once; the comment never repeats
    if not dry_run:
        _kb.add_comment(conn, tid, HEALER_AUTHOR, _BUDGET_COMMENT)
        creator = task.get("created_by")
        if creator and creator != task.get("assignee"):
            _kb.assign_task(conn, tid, creator)
        _upsert_state(conn, tid, fingerprint=fp or "", phase="budget",
                      attempts=0, delay_s=0.0, next_retry_at=None,
                      last_action_at=now, now=now)
    result.budget_routed.append({"task_id": tid, "creator": task.get("created_by")})
    logger.warning("heal_budget board=%s task=%s action=routed_to=%s",
                   board or "default", tid, task.get("created_by") or "creator_unknown")


def _on_crash(conn: sqlite3.Connection, **kw: Any) -> None:
    state, cfg, now = kw["state"], kw["cfg"], kw["now"]
    dry_run = kw["dry_run"]
    fp, held = kw["fp"], kw["held"]
    board, tid, delays = kw["board"], kw["tid"], kw["delays"]
    result = kw["result"]
    # Shared failure owns this card while its incident is open: no
    # per-card ladder. Two ways to be owned: the card's CURRENT error
    # matches an open group, or the healer already PAUSED it under a
    # group that is still open even though its crash text has since
    # drifted (review-round-3: a member whose message changes mid-
    # incident must not escape onto a fresh per-card ladder — it waits
    # for the incident, and the release path's fingerprint guard holds
    # it back from a wrong-cause release). Deliberate members were
    # classified out by classify_blocked and never get here.
    group_fp = fp if fp in held else None
    if (group_fp is None and state is not None
            and state["phase"] == "paused"
            and (state["fingerprint"] or "") in held):
        group_fp = state["fingerprint"] or ""
        logger.info(
            "heal_group board=%s task=%s action=member_held_fingerprint_drift"
            " group_fingerprint=%s current_fingerprint=%s",
            board or "default", tid, group_fp, fp)
    if group_fp is not None:
        if state is None or state["phase"] != "paused":
            if not dry_run:
                _upsert_state(conn, tid, fingerprint=group_fp, phase="paused",
                              attempts=0, delay_s=0.0, next_retry_at=None,
                              last_action_at=now, now=now)
        return
    if state is not None and state["phase"] == "failed":
        return  # terminal until a human unblocks (handled above)
    if state is None or state["phase"] not in _LADDER_PHASES:
        _start_ladder(conn, board=board, tid=tid, fp=fp, cfg=cfg,
                      delays=delays, now=now, dry_run=dry_run, result=result)
    elif state["phase"] == "exhausted":
        _resolve_exhausted(conn, board=board, tid=tid, fp=fp, state=state,
                           cfg=cfg, delays=delays, now=now, dry_run=dry_run,
                           result=result)
    else:
        # phase == 'waiting'
        _advance_waiting(conn, board=board, tid=tid, fp=fp, state=state,
                         cfg=cfg, delays=delays, now=now, dry_run=dry_run,
                         result=result)


def _on_owner_fault(conn: sqlite3.Connection, **kw: Any) -> None:
    """Owner fault (t_6e91f690): the assignee's profile cannot serve
    workers right now, so NO ladder rung may be burned — every retry dies
    the same ~300s silent-owner death. The card is held (phase
    ``owner_hold``, no ``next_retry_at``) or paused into its open shared
    group like any crash member; both are released by the evidence-driven
    passes: the marker disappearing re-classifies the card as a plain
    crash (``_on_crash`` starts a fresh ladder), and the auto-release pass
    frees group members when the incident's cause clears."""
    board, tid, fp, state = kw["board"], kw["tid"], kw["fp"], kw["state"]
    now, dry_run, result, held = kw["now"], kw["dry_run"], kw["result"], kw["held"]
    result.owner_hold.append({"task_id": tid})
    cause = _ofault.owner_fault_cause((kw["task"] or {}).get("last_failure_error") or "")
    group_fp = fp if fp in held else None
    if group_fp is not None:
        if state is None or state["phase"] != "paused":
            if not dry_run:
                _upsert_state(conn, tid, fingerprint=group_fp, phase="paused",
                              attempts=0, delay_s=0.0, next_retry_at=None,
                              last_action_at=now, now=now)
        return
    if state is not None and state["phase"] in ("failed", "owner_hold"):
        return  # terminal until a human unblocks, or already announced
    if not dry_run:
        _upsert_state(conn, tid, fingerprint=fp or "", phase="owner_hold",
                      attempts=0, delay_s=0.0, next_retry_at=None,
                      last_action_at=now, now=now)
    logger.info("heal_owner_hold board=%s task=%s cause=%s action=ladder_not_started",
                board or "default", tid, cause or "unknown")


def _start_ladder(
    conn: sqlite3.Connection, *, board: Optional[str], tid: str,
    fp: Optional[str], cfg: HealerConfig, delays: list[float], now: float,
    dry_run: bool, result: HealResult,
) -> None:
    """First sighting of this card, or a state that never rode a
    ladder (e.g. a group member released/dropped after its incident
    closed): start at rung 1 spacing, timed from the park event itself. A
    CHANGED fingerprint is deliberately NOT a trigger here — review-round-3
    ruling: alternating crash messages are still crash loops (68/78 live
    multi-park cards drift their message between parks), so only the
    evidence checks in the phase functions below (external unblock, healthy
    run) may restart a ladder. The stored fingerprint still tracks the
    newest error, purely for grouping and logging."""
    delay = delays[0] if delays else cfg.base_delay_seconds
    park = _latest_park_event(conn, tid)
    anchor = _park_anchor(park[1] if park else None, now)
    if not dry_run:
        _upsert_state(conn, tid, fingerprint=fp or "", phase="waiting",
                      attempts=0, delay_s=delay, next_retry_at=anchor + delay,
                      last_action_at=now, now=now)
    result.scheduled.append({"task_id": tid, "delay_s": delay, "fingerprint": fp})


def _resolve_exhausted(
    conn: sqlite3.Connection, *, board: Optional[str], tid: str,
    fp: Optional[str], state: dict, cfg: HealerConfig, delays: list[float],
    now: float, dry_run: bool, result: HealResult,
) -> None:
    """The last allowed retry already fired and the card crashed
    again. It stays failed UNLESS there is EVIDENCE the failure mode
    changed: a run that ENDED HEALTHY since the last ladder action.
    Elapsed time alone is never evidence — review-round-2 ruling: the
    clock-based gap reset let a 45-minute crash loop fire 31 retries
    without ever failing. (A human/agent unblock resets the ladder in
    phase 1, in every phase.)"""
    attempts = int(state["attempts"])
    last = float(state["last_action_at"] or now)
    if _healthy_run_since(conn, tid, last):
        delay = delays[0] if delays else cfg.base_delay_seconds
        park = _latest_park_event(conn, tid)
        anchor = _park_anchor(park[1] if park else None, now)
        if not dry_run:
            _upsert_state(conn, tid, fingerprint=fp or "", phase="waiting",
                          attempts=0, delay_s=delay, next_retry_at=anchor + delay,
                          last_action_at=now, now=now)
        result.scheduled.append({"task_id": tid, "delay_s": delay,
                                 "fingerprint": fp})
        return
    if not dry_run:
        _upsert_state(conn, tid, fingerprint=fp or "", phase="failed",
                      attempts=attempts, delay_s=float(state["delay_s"]),
                      next_retry_at=None, last_action_at=now, now=now)
        _kb.add_comment(conn, tid, HEALER_AUTHOR, _FAILED_COMMENT.format(
            attempts=attempts,
            ladder=", ".join(f"{int(d // 60)}m" for d in delays) or "disabled",
        ))
        _kb._append_event(conn, tid, "heal_failed", {
            "attempts": attempts, "fingerprint": fp, "board": board,
        })
    result.failed.append({"task_id": tid, "attempts": attempts, "fingerprint": fp})
    logger.error("heal_failed board=%s task=%s attempts=%d fingerprint=%s",
                 board or "default", tid, attempts, fp)


def _advance_waiting(
    conn: sqlite3.Connection, *, board: Optional[str], tid: str,
    fp: Optional[str], state: dict, cfg: HealerConfig, delays: list[float],
    now: float, dry_run: bool, result: HealResult,
) -> None:
    """One tick of a card whose ladder is armed (phase ``waiting``)."""
    from hermes_cli import kanban_db_dispatch as _kbd  # late: cycle + load

    attempts = int(state["attempts"])
    delay = float(state["delay_s"]
                  if state["delay_s"] is not None
                  else (delays[0] if delays else cfg.base_delay_seconds))
    # Mid-ladder recovery: a run that ENDED HEALTHY since the last ladder
    # action (the card went through review, was blocked on purpose, or ran
    # to completion between rungs) makes this park a new incident —
    # restart at rung-1 spacing. Evidence, never elapsed time.
    if attempts > 0 and _healthy_run_since(
            conn, tid, float(state["last_action_at"] or now)):
        attempts, delay = 0, (delays[0] if delays else cfg.base_delay_seconds)
    # A rung's delay runs from the moment the card was (re-)parked, NOT
    # from when the previous retry fired. The fire path leaves
    # next_retry_at NULL — "waiting for the next park" — so a park event
    # newer than the healer's watermark is the only clock that matters:
    # anchor to it. Without this, a worker running longer than the next
    # rung's delay got retried 30 s after the re-park instead of after
    # the full delay (review round 2: gaps of 180 s then 30 s, not 180 s
    # then 540 s).
    next_retry_at = (
        None if state["next_retry_at"] is None
        else float(state["next_retry_at"])
    )
    park = _latest_park_event(conn, tid)
    if park is not None and park[0] > int(state["last_event_id"] or 0):
        next_retry_at = _park_anchor(park[1], now) + delay
        if dry_run:
            result.scheduled.append({"task_id": tid, "delay_s": delay,
                                     "fingerprint": fp})
        else:
            _upsert_state(conn, tid, fingerprint=fp or "", phase="waiting",
                          attempts=attempts, delay_s=delay,
                          next_retry_at=next_retry_at, last_action_at=now, now=now)
    if next_retry_at is None or now < next_retry_at:
        return  # not due yet (or still awaiting the park to anchor on)
    # Respect the dispatcher's own cooldowns: unblocking into an active
    # rate-limit, infrastructure, or attach-failure cooldown churns the board
    # without any spawn happening. Wait for the next tick once the wall clears.
    # The attach backoff matters most here: the healer is the component that
    # keeps releasing a crash-parked card whose owner cannot attach, and each
    # release into the window burns a ladder rung on a spawn that never starts
    # (t_3ed53b2b; same lesson t_17563342 learned for the rate-limit wall).
    guard = _kbd.check_respawn_guard(conn, tid, lane="ready", now=now)
    if guard in ("rate_limit_cooldown", "infrastructure_cooldown", "attach_backoff"):
        result.quota.append({"task_id": tid})
        logger.info("heal_quota board=%s task=%s action=deferred_guard=%s",
                    board or "default", tid, guard)
        return
    if attempts >= cfg.max_retries or not delays:
        # Can't normally happen (fires exhaust at the last rung) but stay
        # bounded: a miscounted ladder must never retry forever.
        _fail_bounded(conn, board=board, tid=tid, fp=fp, attempts=attempts,
                      delay=delay, now=now, dry_run=dry_run, result=result)
        return
    new_attempts = attempts + 1
    if not dry_run:
        _release_member(conn, tid)  # its unblocked event lands pre-watermark
        if new_attempts >= cfg.max_retries:
            _upsert_state(conn, tid, fingerprint=fp or "", phase="exhausted",
                          attempts=new_attempts, delay_s=delay,
                          next_retry_at=None, last_action_at=now, now=now)
        else:
            # Arm the next rung by its DELAY LENGTH only; its start time
            # waits for the next park event (anchor logic above). A
            # precomputed timestamp here would measure the backoff from
            # the retry instead of from the re-park.
            next_delay = delays[new_attempts] if new_attempts < len(delays) else delays[-1]
            _upsert_state(conn, tid, fingerprint=fp or "", phase="waiting",
                          attempts=new_attempts, delay_s=next_delay,
                          next_retry_at=None, last_action_at=now, now=now)
    result.retried.append({"task_id": tid, "attempt": new_attempts,
                           "delay_s": delay, "fingerprint": fp})
    logger.warning("heal_retry board=%s task=%s attempt=%d delay_s=%s fingerprint=%s",
                   board or "default", tid, new_attempts,
                   f"{delay:g}", fp)


def _fail_bounded(
    conn: sqlite3.Connection, *, board: Optional[str], tid: str,
    fp: Optional[str], attempts: int, delay: float, now: float,
    dry_run: bool, result: HealResult,
) -> None:
    """Terminal transition for a miscounted ladder: bounded, always."""
    if not dry_run:
        _upsert_state(conn, tid, fingerprint=fp or "", phase="failed",
                      attempts=attempts, delay_s=delay,
                      next_retry_at=None, last_action_at=now, now=now)
    result.failed.append({"task_id": tid, "attempts": attempts, "fingerprint": fp})
    logger.error("heal_failed board=%s task=%s attempts=%d fingerprint=%s",
                 board or "default", tid, attempts, fp)


_GROUP_HANDLERS = {
    "archived_parent": _on_archived_parent,
    "deliberate": _on_deliberate,
    "quota": _on_quota,
    "budget": _on_budget,
    "crash": _on_crash,
    "owner_fault": _on_owner_fault,
}


def _release_group(
    conn: sqlite3.Connection, grp: dict, board: Optional[str], now: float,
    dry_run: bool, result: HealResult, *, cause: Optional[str] = None,
) -> None:
    """Release one group's crash-eligible members and stamp ``released_at``.
    Shared by the human-closed path (``cause=None``) and the owner-fault
    auto-release (``cause=<family>`` — the release line then names it).

    Roster-driven, crash-eligibility-gated: completing the problem card
    is the human judgement that the shared cause is fixed (or the healer's
    own cleared-evidence verdict), so every member the group CLAIMED with
    crash evidence releases together. Members an agent re-blocked
    deliberately (latest block event ``blocked``, e.g. typed
    ``needs_input`` after the host refused) are blast radius only — the
    card's own rule says deliberate blocks are never touched, and their
    incident-card listing tells the human to unblock them once the cause
    is fixed. Guards: still blocked, no archived parent (Evan's rule beats
    the release), deliberate block spared, and still carrying the group's
    fingerprint — a card that has since crashed with a different error has
    its own story now and belongs to the per-card ladder.
    """
    released: list[str] = []
    not_released: list[str] = []
    for mid in json.loads(grp["members"] or "[]"):
        mrow = conn.execute(
            "SELECT status, last_failure_error FROM tasks WHERE id = ?",
            (mid,),
        ).fetchone()
        if mrow is None or mrow["status"] != "blocked":
            continue  # human already moved it
        if _has_archived_parent(conn, mid):
            not_released.append(mid)
            _log_archived_parent(board, mid)
            continue
        # Deliberate-block guard (re-check at RELEASE time, not merely at
        # open time: an agent may have re-typed the card while the incident
        # was open). Only breaker parks (``gave_up``) release; an explicit
        # ``blocked`` event or a legacy board without events stays for its
        # own human unblock.
        if _latest_block_event_kind(conn, mid) != "gave_up":
            not_released.append(mid)
            logger.info("heal_deliberate board=%s task=%s action=group_release_skipped",
                        board or "default", mid)
            continue
        # Either-era key match (review round-4): the group's stored
        # fingerprint is the LEGACY rule on every pre-deploy row and the
        # new rule on every post-deploy row; a member still carrying
        # either era's key for this group releases.
        if not mrow["last_failure_error"] or not _member_error_carries_key(
            mrow["last_failure_error"], grp["fingerprint"]
        ):
            not_released.append(mid)
            continue
        if not dry_run:
            _release_member(conn, mid)
            _delete_state(conn, mid)
        released.append(mid)
    if not dry_run:
        with _kb.write_txn(conn):
            conn.execute(
                "UPDATE healer_groups SET released_at = ? WHERE fingerprint = ?",
                (now, grp["fingerprint"]),
            )
    result.groups_released.append({"fingerprint": grp["fingerprint"],
                                   "members": sorted(released),
                                   "held": sorted(not_released),
                                   "problem_task_id": grp["problem_task_id"]})
    suffix = ""
    if cause is not None:
        suffix = f" cause={cause} auto=1"
    logger.info(
        "heal_release board=%s fingerprint=%s problem_task=%s members=%s"
        + suffix,
        board or "default", grp["fingerprint"], grp["problem_task_id"],
        ",".join(sorted(released)) or "none")


def _fault_recurrence(
    conn: sqlite3.Connection, cause: str, cutoff: float, member_ids: list[str],
) -> Optional[str]:
    """Task id of a member whose runs re-fired the *cause* family after the
    cutoff — auto-release evidence that the fault is NOT over yet.

    Stricter in time than :func:`_fresh_rearm_evidence` (which asks "is
    there NEW crash evidence to justify re-opening?"); this asks "has the
    family stayed quiet since the cause cleared?" and matches the whole
    family, not one exact key: parks drift their silent-owner seconds
    between deaths (300s/301s/184s on the live Dec 5 cluster), and one
    drifted stamp inside the window is a recurrence.
    """
    placeholders = ",".join("?" * len(_REARM_EVIDENCE_OUTCOMES))
    for tid in member_ids:
        for row in conn.execute(
            "SELECT error FROM task_runs"
            " WHERE task_id = ? AND ended_at IS NOT NULL AND ended_at > ?"
            f" AND outcome IN ({placeholders})"
            " ORDER BY id DESC LIMIT ?",
            (tid, cutoff, *_REARM_EVIDENCE_OUTCOMES, _REARM_RUN_SCAN_LIMIT),
        ).fetchall():
            if _ofault.owner_fault_cause(row["error"] or "") == cause:
                return tid
    return None


_AUTO_RELEASE_COMMENT = (
    "Auto-released by the kanban healer (card t_6e91f690): the shared "
    "cause `{cause}` ({cause_expl}) has cleared — every member assignee "
    "profile is served again (no `gateway.parked` marker, no runtime "
    "`parked_profiles` entry, no live update-"
    "pause record) and the fingerprint has not recurred for "
    "{window:g}s. This card is closed and the crash-parked members were "
    "released on the same pass; no human action is needed. The "
    "`heal_release ... cause={cause} auto=1` line on logger "
    "`hermes.kanban.healer` is the audit trail."
)

_CAUSE_EXPL = {
    _ofault.CAUSE_PARKED: "assignee profile parked off the gateway",
    _ofault.CAUSE_UPDATE_PAUSED: "hermes update-pause drain of the gateway",
}


def _auto_release_owner_faults(
    conn: sqlite3.Connection, *, board: Optional[str], cfg: HealerConfig,
    now: float, dry_run: bool, result: HealResult,
) -> None:
    """Phase 3b (t_6e91f690): an OPEN owner-fault incident whose cause has
    verifiably cleared closes itself and releases its members — no human
    watch-step. The Dec 5/6 live shape: the parked marker was gone by
    ~03:08Z and the paused members sat blocked for hours because only a
    human completing the incident card could free them.

    Conditions, all required, in the cheap order: the OPENING pass proved
    an owner-fault cause from live evidence and stored it in
    ``owner_cause`` (a stored ``'none'`` means "checked, not an owner
    fault" — quoting prose in the fingerprint never makes an incident
    auto-releasable; NULL predates the column and keeps the legacy
    member-stamp fallback); the incident card is not owned by a live
    responder (only ready/blocked are auto-completable — a claimed card is
    someone's work in progress); NO member profile is parked and NO fleet
    pause is live; and no member run inside
    ``owner_recovery_window_seconds`` re-fired the family. The window is
    why release is never the same tick as the last death: the parks that
    OPENED the incident are themselves recurrence evidence.
    """
    for grp in _read_optional(
        conn, "SELECT * FROM healer_groups WHERE released_at IS NULL"
    ):
        grp = dict(grp)
        member_ids = json.loads(grp["members"] or "[]")
        stored = grp.get("owner_cause")
        if stored == "none":
            # Opening-pass verdict: this cluster carries the family phrase
            # only as quoted prose. Auto-release must never close it —
            # the wrong-cause release this file refuses everywhere.
            continue
        cause = stored
        if cause is None:
            # Legacy deploy-transition rows were opened before the column
            # existed, so no opening verdict was recorded. A member stamp
            # may still name the family — but only a stamp that BELONGS to
            # this group (fingerprints to its key under either era) may
            # vouch for the cause. A drifted member quoting owner-silence
            # prose in an unrelated cluster must not convert that cluster
            # into an auto-release candidate
            # (test_group_member_fingerprint_drift_stays_paused doctrine:
            # wrong-cause releases are worse than no release).
            for mid in member_ids:
                row = conn.execute(
                    "SELECT last_failure_error FROM tasks WHERE id = ?", (mid,),
                ).fetchone()
                stamp = (row["last_failure_error"] or "") if row is not None else ""
                stamp_cause = _ofault.owner_fault_cause(stamp)
                if (stamp_cause is not None
                        and _member_error_carries_key(stamp, grp["fingerprint"])):
                    cause = stamp_cause
                    break
        if cause is None:
            continue
        problem = _kb.get_task(conn, grp["problem_task_id"])
        if problem is None or problem.status in ("done", "archived"):
            continue  # the phase-3 pass owns a closed incident
        if problem.status not in ("ready", "blocked"):
            continue  # a responder claimed it; their judgement outranks ours
        assignees = [
            r["assignee"] for r in conn.execute(
                f"SELECT assignee FROM tasks WHERE id IN"
                f" ({','.join('?' * len(member_ids))})", tuple(member_ids),
            )
        ] if member_ids else []
        if _ofault.fault_still_holding(assignees) is not None:
            continue
        if _fault_recurrence(conn, cause,
                             now - cfg.owner_recovery_window_seconds,
                             member_ids) is not None:
            continue
        logger.info(
            "heal_owner_cleared board=%s fingerprint=%s problem_task=%s"
            " cause=%s action=auto_releasing",
            board or "default", grp["fingerprint"], grp["problem_task_id"], cause)
        if not dry_run:
            _kb.add_comment(
                conn, grp["problem_task_id"], HEALER_AUTHOR,
                _AUTO_RELEASE_COMMENT.format(
                    cause=cause,
                    cause_expl=_CAUSE_EXPL.get(cause, cause),
                    window=cfg.owner_recovery_window_seconds))
            closed = _kb.complete_task(
                conn, grp["problem_task_id"],
                summary=(f"auto-released by the kanban healer: owner fault "
                         f"`{cause}` cleared, no recurrence for "
                         f"{cfg.owner_recovery_window_seconds:g}s. Members "
                         f"released on the same pass. deliverable: none"),
                force=True,
            )
            if not closed:
                logger.warning(
                    "heal_owner_cleared board=%s problem_task=%s action="
                    "complete_refused", board or "default", grp["problem_task_id"])
                continue
        _release_group(conn, grp, board, now, dry_run, result, cause=cause)


def _release_groups(
    conn: sqlite3.Connection, *, board: Optional[str], now: float,
    dry_run: bool, result: HealResult,
) -> None:
    """Phase 3: closed incident cards release the members they claimed."""
    for grp in _read_optional(
        conn, "SELECT * FROM healer_groups WHERE released_at IS NULL"
    ):
        grp = dict(grp)
        problem = _kb.get_task(conn, grp["problem_task_id"])
        if problem is None or problem.status not in ("done", "archived"):
            continue
        _release_group(conn, grp, board, now, dry_run, result)


__all__ = [
    "HEALER_AUTHOR",
    "HealResult",
    "HealerConfig",
    "classify_blocked",
    "ensure_healer_schema",
    "heal_board",
    "healer_config",
    "run_healer_pass",
]

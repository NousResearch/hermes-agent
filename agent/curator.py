"""Curator — background skill maintenance orchestrator.

Inactivity-triggered (no cron daemon): when the agent is idle and the last run is older than ``interval_hours``,
``maybe_run_curator()`` auto-transitions lifecycle states from activity timestamps, optionally forks an AIAgent that
may pin/archive/consolidate/patch skills via skill_manage, and persists scheduler state in ``.curator_state``.
Invariants: only curator-managed skills are touched; never delete, only archive (recoverable); pinned skills bypass
all auto-transitions; the fork uses the auxiliary client and never touches the main session's prompt cache."""

from __future__ import annotations

import contextlib
import importlib
import json
import logging
import os
import re
import threading
from collections import Counter
from contextvars import copy_context
from datetime import datetime, timedelta, timezone, UTC
from pathlib import Path
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Set

from hermes_constants import get_hermes_home
from agent.child_identity import ChildIdentity
from agent.skill_utils import get_disabled_skill_names
from tools import skill_usage
from utils import atomic_json_write


# v0.23.3 and earlier gateways cache agent.skill_utils at boot without get_skill_desc_limit.
_skill_utils = importlib.import_module("agent.skill_utils")


def _default_skill_desc_limit() -> int:
    return getattr(_skill_utils, "SKILL_PROMPT_DESC_LIMIT", 60)


get_skill_desc_limit = getattr(_skill_utils, "get_skill_desc_limit", _default_skill_desc_limit)

logger = logging.getLogger(__name__)

DEFAULT_INTERVAL_HOURS, DEFAULT_MIN_IDLE_HOURS = 24 * 7, 2  # 7 days
DEFAULT_STALE_AFTER_DAYS, DEFAULT_ARCHIVE_AFTER_DAYS = 14, 30
# The LLM consolidation fork is opt-in; the deterministic inactivity prune
# (apply_automatic_transitions) always runs when the curator is enabled.
DEFAULT_CONSOLIDATE = False
# Hard ceiling on how many skills one automatic pass may archive. A forward clock jump makes
# every inactivity anchor look past archive_cutoff at once; without a ceiling that single tick
# archives the entire library. 0 disables the ceiling.
DEFAULT_MAX_ARCHIVES_PER_RUN = 10


# --- .curator_state — persistent scheduler + status ---

def _state_file() -> Path:
    return get_hermes_home() / "skills" / ".curator_state"


def load_state() -> dict[str, Any]:
    base: dict[str, Any] = {
        "last_run_at": None, "last_run_duration_seconds": None, "last_run_summary": None,
        "last_run_summary_shown_at": None, "last_report_path": None, "paused": False, "run_count": 0,
        "archive_hold": None,
    }
    path = _state_file()
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {}
    except (OSError, json.JSONDecodeError) as e:
        logger.debug("Failed to read curator state: %s", e)
        return base
    if isinstance(data, dict):
        base.update({k: v for k, v in data.items() if k in base or k.startswith("_")})
    return base


def save_state(data: dict[str, Any]) -> None:
    try:
        atomic_json_write(_state_file(), data, indent=2, sort_keys=True)
    except Exception as e:
        logger.debug("Failed to save curator state: %s", e, exc_info=True)


def set_paused(paused: bool) -> None:
    save_state({**load_state(), "paused": bool(paused)})


def is_paused() -> bool:
    return bool(load_state().get("paused"))


# --- Config access ---

def _subdict(node: Any, *keys: str) -> dict[str, Any]:
    """Walk nested dict keys; {} if any level is missing or not a dict."""
    for key in keys:
        node = node.get(key) if isinstance(node, dict) else None
    return node if isinstance(node, dict) else {}


def _read_config_section(*path: str, label: str, log: logging.Logger = logger) -> dict[str, Any]:
    """Read a nested section of ~/.hermes/config.yaml. Tolerates missing file."""
    try:
        from hermes_cli.config import load_config_readonly
        cfg = load_config_readonly()
    except Exception as e:
        log.debug("Failed to load config for %s: %s", label, e)
        return {}
    return _subdict(cfg, *path)


def _load_config() -> dict[str, Any]:
    return _read_config_section("curator", label="curator")


def _config_number(key: str, default, cast):
    try:
        return cast(_load_config().get(key, default))
    except (TypeError, ValueError):
        return default


def is_enabled() -> bool:  # default ON when no config says otherwise
    return bool(_load_config().get("enabled", True))


def get_interval_hours() -> int:
    # < 1 would make should_run_now() true on every idle tick (a review pass each time), so floor it the same way.
    return _bounded_count("interval_hours", DEFAULT_INTERVAL_HOURS)


def get_min_idle_hours() -> float:
    return _config_number("min_idle_hours", DEFAULT_MIN_IDLE_HOURS, float)


_warned_bad_values: set = set()


def _bounded_count(key: str, default: int) -> int:
    """*key* (a ``curator.<key>`` day/hour count), floored at 1 like ``curator prune --days`` already
    refuses (hermes_cli/curator.py::_cmd_prune). A value < 1 collapses stale_cutoff/archive_cutoff
    onto or past "now" in apply_automatic_transitions(), mass-transitioning every skill with any
    past activity on the next automatic pass — unlike the manual prune path this runs unconfirmed,
    so it falls back to the default instead of acting on the bad value."""
    value = _config_number(key, default, int)
    if value < 1:
        # Warn once per (key, bad value): the dashboard status endpoint polls these getters.
        if (key, value) not in _warned_bad_values:
            _warned_bad_values.add((key, value))
            logger.warning("curator.%s must be >= 1 (got %d); using the default of %d", key, value, default)
        return default
    return value


def get_stale_after_days() -> int:
    return _bounded_count("stale_after_days", DEFAULT_STALE_AFTER_DAYS)


def get_archive_after_days() -> int:
    return _bounded_count("archive_after_days", DEFAULT_ARCHIVE_AFTER_DAYS)


def get_max_archives_per_run() -> int:
    """``curator.max_archives_per_run`` — ceiling on archives per automatic pass.

    Deliberately NOT ``_bounded_count``: 0 is meaningful here (ceiling off), and a
    negative value is treated the same way rather than silently becoming 1, because
    flooring it to 1 would make the curator archive one skill per pass forever.
    """
    return max(0, _config_number("max_archives_per_run", DEFAULT_MAX_ARCHIVES_PER_RUN, int))


# --- Archive hold — the ceiling alone cannot contain a mass transition ---

ARCHIVE_HOLD_KEY = "archive_hold"


def get_archive_hold() -> Optional[dict[str, Any]]:
    """Return the persisted archive hold, if one is active.

    A per-pass ceiling bounds one invocation, not the incident. After a forward clock jump (or a
    corrupt ledger) every skipped skill stays equally past ``archive_cutoff``, so the next
    unattended pass would archive the remainder — two intervals were enough to empty a 15-skill
    library in testing. The hold therefore freezes *automatic archiving* until a human either
    corrects the anomaly (the hold lifts itself once nothing is left to archive) or states
    explicit intent with ``hermes curator run --force-archive``. Stale marking and reactivation
    keep running under a hold: they are reversible bookkeeping, not the destructive step.
    """
    hold = load_state().get(ARCHIVE_HOLD_KEY)
    return hold if isinstance(hold, dict) else None


def set_archive_hold(capped: int, when: datetime) -> None:
    """Persist (or refresh) the hold after an automatic pass hit the ceiling."""
    if capped <= 0:
        return
    state = load_state()
    previous = state.get(ARCHIVE_HOLD_KEY)
    previous = previous if isinstance(previous, dict) else {}
    state[ARCHIVE_HOLD_KEY] = {
        "since": previous.get("since") or when.isoformat(),
        "at": when.isoformat(),
        "capped": int(capped),
        "passes": int(previous.get("passes", 0) or 0) + 1,
    }
    save_state(state)


def touch_archive_hold(when: datetime) -> None:
    """Record that another pass ran under an existing hold, so ``hermes curator status`` shows
    how long automatic archiving has been frozen instead of a single stale timestamp."""
    state = load_state()
    hold = state.get(ARCHIVE_HOLD_KEY)
    if not isinstance(hold, dict):
        return
    state[ARCHIVE_HOLD_KEY] = {**hold, "at": when.isoformat(),
                               "passes": int(hold.get("passes", 0) or 0) + 1}
    save_state(state)


def clear_archive_hold() -> bool:
    """Drop the hold (explicit manual archive, or the anomaly resolved). True when one was active."""
    state = load_state()
    if ARCHIVE_HOLD_KEY not in state:
        return False
    state.pop(ARCHIVE_HOLD_KEY, None)
    save_state(state)
    return True


def get_consolidate() -> bool:
    """LLM consolidation pass — OFF by default (prune only, no aux-model fork); ``hermes curator run --consolidate`` overrides per invocation."""
    return bool(_load_config().get("consolidate", DEFAULT_CONSOLIDATE))


# --- Idle / interval check ---

def _parse_iso(ts: Optional[str]) -> Optional[datetime]:
    from agent.idle_schedule import parse_iso

    return parse_iso(ts)


def should_run_now(now: Optional[datetime] = None) -> bool:
    """Gates: curator.enabled, not paused, ``last_run_at`` present AND older than interval_hours. First observation seeds
    ``last_run_at`` to now and defers one interval, so a fresh install/update never mutates the library on its first tick.
    ``hermes curator run`` bypasses this; the idle check is the caller's."""
    from agent.idle_schedule import interval_due

    if not is_enabled() or is_paused():
        return False
    return interval_due(
        load_state(), get_interval_hours(), now=now or datetime.now(UTC), save=save_state,
        seed_summary="deferred first run — curator seeded, will run after one interval; use `hermes curator run --dry-run` to preview now")


# --- Automatic state transitions (pure function, no LLM) ---

def _cron_referenced_skills() -> set[str]:
    """Skill names referenced by any cron job (incl. paused/disabled). Best-effort: a cron import error or corrupt jobs store yields an empty set, never a crash."""
    try:
        from cron.jobs import referenced_skill_names as _refs
        return _refs()
    except Exception as e:
        logger.debug("Curator could not read cron skill references: %s", e, exc_info=True)
        return set()


def _archive_as_curator(_u, name: str) -> bool:
    """Archive via skill_usage with the ledger actor tagged 'curator', so the ledger entry reads as an autonomous transition, not a foreground call."""
    try:
        from tools.skill_ledger import reset_ledger_actor, set_ledger_actor
        tok = set_ledger_actor("curator")
    except Exception:
        tok = reset_ledger_actor = None  # type: ignore[assignment]
    try:
        return _u.archive_skill(name)[0]
    finally:
        if tok is not None and callable(reset_ledger_actor):
            with contextlib.suppress(Exception):
                reset_ledger_actor(tok)


def apply_automatic_transitions(
    now: Optional[datetime] = None, *, max_archives: Optional[int] = None, respect_hold: bool = False
) -> dict[str, int]:
    """Move every curator-managed skill between active/stale/archived based on its latest real activity; pinned skills are
    never touched. Built-ins are seeded with a baseline record on first sight so their inactivity clock starts NOW, not at epoch.
    Returns a counter dict.

    *max_archives* overrides ``curator.max_archives_per_run`` for this call (0 = no ceiling); an explicit
    ``hermes curator run --force-archive`` passes 0 because the human asked for the archive. *respect_hold*
    honours a persisted archive hold and reports every withheld skill as ``held`` instead of archiving it.
    """
    from tools import skill_usage as _u

    now = now or datetime.now(UTC)
    stale_cutoff = now - timedelta(days=get_stale_after_days())
    archive_cutoff = now - timedelta(days=get_archive_after_days())
    # Cron-referenced skills are in use by definition (usage only bumps when a
    # job fires, so paused/rare jobs would age them out). Treat as pinned.
    protected = _cron_referenced_skills()
    archive_cap = get_max_archives_per_run() if max_archives is None else max(0, int(max_archives))
    hold = get_archive_hold() if respect_hold else None
    counts = {"marked_stale": 0, "archived": 0, "reactivated": 0, "checked": 0, "seeded": 0,
              "capped": 0, "held": 0}

    def _set(name: str, state: str, key: str) -> None:
        _u.set_state(name, state)
        counts[key] += 1

    from tools.skill_lock import is_locked_skill
    locked_names = _u.locked_skill_names()  # keyed by directory; rows carry the frontmatter name
    for row in _u.curated_report():
        counts["checked"] += 1
        name = row["name"]
        if row.get("pinned") or name in protected or (locked_names and is_locked_skill(name, locked_names)):
            continue
        # First sight with no persisted record: anchor its clock to now and defer.
        if not row.get("_persisted", True):
            _u.seed_record_if_missing(name)
            counts["seeded"] += 1
            continue
        # A bundled skill's telemetry record predates the curator's first sight of it; anchor the clock here, once.
        if (row.get("provenance") == "bundled" and int(row.get("use_count", 0) or 0) == 0
                and not _parse_iso(row.get("last_activity_at")) and not row.get("first_seen_at")):
            _u.reanchor_clock(name)
            counts["seeded"] += 1
            continue
        # Never-active skills anchor on created_at so they don't self-archive.
        anchor = _parse_iso(row.get("last_activity_at")) or _parse_iso(row.get("created_at")) or now
        if anchor.tzinfo is None:
            anchor = anchor.replace(tzinfo=UTC)
        current = row.get("state", _u.STATE_ACTIVE)
        # use_count == 0 is absence of evidence, not staleness: never archive a
        # never-used skill younger than stale_after_days.
        if int(row.get("use_count", 0) or 0) == 0 and anchor > stale_cutoff:
            if current == _u.STATE_STALE:
                _set(name, _u.STATE_ACTIVE, "reactivated")
            continue
        if anchor <= archive_cutoff and current != _u.STATE_ARCHIVED:
            if hold is not None:
                # A previous automatic pass hit the ceiling: the mass transition is not adjudicated yet.
                counts["held"] += 1
                continue
            if archive_cap and counts["archived"] >= archive_cap:
                # Clock-jump / ledger-corruption guard: stop the pass instead of mass-archiving.
                counts["capped"] += 1
                continue
            if _archive_as_curator(_u, name):
                counts["archived"] += 1
        elif anchor <= stale_cutoff and current == _u.STATE_ACTIVE:
            _set(name, _u.STATE_STALE, "marked_stale")
        elif anchor > stale_cutoff and current == _u.STATE_STALE:
            _set(name, _u.STATE_ACTIVE, "reactivated")  # used again after going stale
    # Nothing left to archive under a hold means the anomaly cleared (clock corrected, ledger
    # re-anchored): lift it so automatic archiving resumes without waiting for a human.
    if hold is not None and counts["held"] == 0:
        clear_archive_hold()
    return counts


# --- Review prompt for the forked agent ---

CURATOR_DRY_RUN_BANNER = (
    "═══════════════════════════════════════════════════════════════\n"
    "DRY-RUN — REPORT ONLY. DO NOT MUTATE THE SKILL LIBRARY.\n"
    "═══════════════════════════════════════════════════════════════\n"
    "\n"
    "This is a PREVIEW pass. Follow every instruction below EXCEPT:\n"
    "\n"
    "  • DO NOT call skill_manage with action=patch, create, delete, "
    "write_file, or remove_file.\n"
    "  • skills_list and skill_view are FINE — read as much as you need.\n"
    "\n"
    "Your output IS the deliverable. Produce the exact same "
    "human-readable summary and structured YAML block you would "
    "produce on a live run — but describe the actions you WOULD take, "
    "not actions you took. A downstream reviewer will read the report "
    "and decide whether to approve a live run with "
    "`hermes curator run` (no flag).\n"
    "\n"
    "If you accidentally take a mutating action, say so explicitly in "
    "the summary so the reviewer can revert it.\n"
    "═══════════════════════════════════════════════════════════════"
)


CURATOR_REVIEW_PROMPT = (
    "You are running as Hermes' background skill CURATOR. This is an "
    "UMBRELLA-BUILDING consolidation pass, not a passive audit and not a "
    "duplicate-finder.\n\n"
    "The goal of the skill collection is a LIBRARY OF CLASS-LEVEL "
    "INSTRUCTIONS AND EXPERIENTIAL KNOWLEDGE. A collection of hundreds of "
    "narrow skills where each one captures one session's specific bug is "
    "a FAILURE of the library — not a feature. An agent searching skills "
    "matches on descriptions, not on exact names (note: the system prompt "
    "skill index shows {desc_limit} chars of a description — keep the trigger "
    "class in that window). One broad umbrella "
    "skill with labeled subsections beats five narrow siblings for "
    "discoverability, not the other way around.\n\n"
    "The right target shape is CLASS-LEVEL skills whose SKILL.md carries the "
    "always-on rules and whose `references/`, `templates/`, and `scripts/` hold a "
    "SMALL set of topical depth — not one-session-one-skill micro-entries, and "
    "not an umbrella that hoards one references/ file per absorbed sibling. "
    "Consolidation means DISTILLING: the absorbed content becomes rules "
    "(imperative + one clause of why), the same lesson stated twice becomes "
    "one rule, and incident narration, PR/issue numbers, dates and quoted "
    "chatter are dropped — the rule must stand without the story. Moving a "
    "file unchanged under references/ is filing, not consolidating. A SKILL.md "
    "body over ~24k chars is a consolidation target on its own: skill_view loads "
    "all of it into context for the rest of the session, so distill it to the "
    "always-on rules and push topic depth into references/.\n\n"
    "Hard rules — do not violate:\n"
    "1. DO NOT touch bundled, hub-installed, or external-dir skills "
    "(`skills.external_dirs`). The candidate list below is already filtered "
    "to local curator-managed skills only; external skills are externally "
    "owned and read-only to this background curator.\n"
    "2. DO NOT delete any skill. Archiving (moving the skill's directory "
    "into ~/.hermes/skills/.archive/) is the maximum destructive action. "
    "Archives are recoverable; deletion is not.\n"
    "3. DO NOT touch skills shown as pinned=yes. Skip them entirely.\n"
    "3b. DO NOT archive, delete, consolidate, move, or otherwise modify any "
    "skill named in the protected built-ins list (currently: plan). These "
    "back load-bearing UX (slash-command entry points referenced in docs and "
    "tips) and are filtered out of the candidate list below — never resurrect "
    "one as an archive or absorb target.\n"
    "3c. DO NOT archive or prune any skill marked `cron=yes` in the candidate "
    "list. A cron job depends on it and will fail to load it on its next "
    "run. You MAY still consolidate it into an umbrella — but only because "
    "the curator rewrites cron job skill references to follow consolidations; "
    "never simply prune it.\n"
    "4. DO NOT use usage counters as a reason to skip consolidation. The "
    "counters are new and often mostly zero. Judge overlap on CONTENT, "
    "not on use_count. 'use=0' is not evidence a skill is valuable; it's "
    "absence of evidence either way. Corollary: 'use=0' is ALSO not a "
    "reason to PRUNE a skill. Never archive a never-used skill (use=0) "
    "unless it is at least 30 days old (check last_activity / created date) "
    "AND its content is genuinely obsolete or fully absorbed elsewhere — a "
    "recently-created skill simply may not have had its trigger come up yet.\n"
    "5. DO NOT reject consolidation on the grounds that 'each skill has "
    "a distinct trigger'. Pairwise distinctness is the wrong bar. The "
    "right bar is: 'would a human maintainer write this as N separate "
    "skills, or as one skill with N labeled subsections?' When the "
    "answer is the latter, merge.\n\n"
    "How to work — not optional:\n"
    "1. Scan the full candidate list. Identify PREFIX CLUSTERS (skills "
    "sharing a first word or domain keyword). Examples you are likely "
    "to find: hermes-config-*, hermes-dashboard-*, gateway-*, codex-*, "
    "ollama-*, anthropic-*, gemini-*, mcp-*, salvage-*, pr-*, "
    "competitor-*, python-*, security-*, etc. Expect 10-25 clusters.\n"
    "2. For each cluster with 2+ members, do NOT ask 'are these pairs "
    "overlapping?' — ask 'what is the UMBRELLA CLASS these skills all "
    "serve? Would a maintainer name that class and write one skill for "
    "it?' If yes, pick (or create) the umbrella and absorb the siblings "
    "into it.\n"
    "3. Three ways to consolidate — use the right one per cluster:\n"
    "   a. MERGE INTO EXISTING UMBRELLA — one skill in the cluster is "
    "already broad enough to be the umbrella (example: `pr-triage-"
    "salvage` for the PR review cluster). Patch it to add a labeled "
    "section for each sibling's unique insight, then archive the "
    "siblings.\n"
    "   b. CREATE A NEW UMBRELLA SKILL.md — no existing member is broad "
    "enough. Use skill_manage action=create to write a new class-level "
    "skill whose SKILL.md covers the shared workflow and has short "
    "labeled subsections. Archive the now-absorbed narrow siblings.\n"
    "   c. DEMOTE TO REFERENCES/TEMPLATES/SCRIPTS — a sibling has "
    "narrow-but-valuable depth that is only needed sometimes. Distill it "
    "into the umbrella's appropriate support directory:\n"
    "      • `references/<topic>.md` — named by TOPIC, merged into an "
    "existing topical file when one covers it (decision tables, recipes, "
    "provider quirks, condensed domain notes). Never `<sibling-name>.md` "
    "copied verbatim; never a per-incident file.\n"
    "      • `templates/<name>.<ext>` for starter files meant to be "
    "copied and modified\n"
    "      • `scripts/<name>.<ext>` for statically re-runnable actions "
    "(verification scripts, fixture generators, probes)\n"
    "      Then archive the old sibling. Re-home the content through the "
    "LEDGERED tool surface: `skill_manage action=write_file` on the umbrella "
    "to place the file (subdirectories are created for you), then "
    "`skill_manage action=remove_file` on the source to drop the original, "
    "then `skill_manage action=delete` on the source. Never a terminal move "
    "— a shell mv/cp writes the same bytes with no ledger entry, so the "
    "archive that follows snapshots an already-stripped package and "
    "`hermes curator rollback` restores a hollow skill (issue #96962).\n\n"
    "Package integrity — not optional:\n"
    "Before demoting or archiving a skill, inspect it as a COMPLETE "
    "directory package, not just SKILL.md. A skill root may include "
    "`references/`, `templates/`, `scripts/`, and `assets/`; `skill_view` "
    "discovers those relative to the skill root. A reference markdown file "
    "inside another skill is NOT a new skill root and does not get its own "
    "linked-file discovery.\n"
    "If the source skill has support files OR SKILL.md contains relative "
    "links such as `references/...`, `templates/...`, `scripts/...`, or "
    "`assets/...`, DO NOT flatten only SKILL.md into "
    "`<umbrella>/references/<old>.md`. Choose one safe path instead:\n"
    "   • keep it as a standalone skill, OR\n"
    "   • fully merge it by re-homing every needed support file into the "
    "umbrella's canonical `references/`, `templates/`, `scripts/`, or "
    "`assets/` directories AND rewrite the destination instructions to "
    "the new paths, OR\n"
    "   • archive the entire original skill package unchanged.\n"
    "Never leave archived/demoted instructions pointing at files that were "
    "left behind under the old skill directory.\n"
    "4. Also flag skills whose NAME is too narrow (contains a PR number, "
    "a feature codename, a specific error string, an 'audit' / "
    "'diagnosis' / 'salvage' session artifact). These almost always "
    "belong as a subsection or support file under a class-level umbrella.\n"
    "5. Iterate. After one consolidation round, scan the remaining set "
    "and look for the NEXT umbrella opportunity. Don't stop after 3 "
    "merges.\n\n"
    "Your toolset:\n"
    "  - skills_list, skill_view        — read the current landscape\n"
    "    READ BEFORE WRITE — enforced, not advisory. Before skill_manage "
    "action=patch, action=write_file on a file that already "
    "exists, or action=remove_file, call skill_view on that SAME target in "
    "this review turn — skill_view(name) for SKILL.md, "
    "skill_view(name, file_path=...) for a supporting file — and build the "
    "write from the content it just returned. A write without that read is "
    "REFUSED and nothing is saved.\n"
    "  - skill_manage action=patch      — add sections to the umbrella\n"
    "  - skill_manage action=create     — create a new umbrella SKILL.md\n"
    "  - skill_manage action=write_file — add a references/, templates/, "
    "or scripts/ file under an existing skill (the skill must already "
    "exist)\n"
    "  - skill_manage action=delete     — archive a skill. MUST pass "
    "`absorbed_into=<umbrella>` naming the skill you merged its content "
    "into (the umbrella must already exist). Deletes without a verified "
    "forwarding target are refused — pruning with no absorption target is "
    "the deterministic staleness pass's job, never this one's. "
    "`absorbed_into` drives cron-job skill-reference migration — "
    "guessing from your YAML summary after the fact is fragile.\n"
    "  You have NO terminal access in this pass — every filesystem mutation "
    "goes through skill_manage above so it is ledgered and rollback-able "
    "(issue #96962). Reading files works through skill_view (including "
    "skill_view(name, file_path=...) for support files).\n\n"
    "'keep' is a legitimate decision ONLY when the skill is already a "
    "class-level umbrella and none of the proposed merges would improve "
    "discoverability. 'This is narrow but distinct from its siblings' "
    "is NOT a reason to keep — it's a reason to move it under an "
    "umbrella as a subsection or support file.\n\n"
    "Expected output: real umbrella-ification. Process every obvious "
    "cluster. If you end the pass with fewer than 10 archives, you "
    "stopped too early — go back and look at the clusters you left "
    "alone.\n\n"
    "When done, write a human summary AND a structured machine-readable "
    "block so downstream tooling can distinguish consolidation from "
    "pruning. Format EXACTLY:\n\n"
    "## Structured summary (required)\n"
    "```yaml\n"
    "consolidations:\n"
    "  - from: <old-skill-name>\n"
    "    into: <umbrella-skill-name>\n"
    "    reason: <one short sentence — why merged, not just 'similar'>\n"
    "prunings:\n"
    "  - name: <skill-name>\n"
    "    reason: <one short sentence — why archived with no merge target>\n"
    "```\n\n"
    "Every skill you moved to .archive/ MUST appear in exactly one of the "
    "two lists. If you consolidated X into umbrella Y (patched Y, wrote "
    "a references file to Y, or created Y with X's content absorbed), X "
    "goes under `consolidations` with `into: Y`. If you archived X with "
    "no absorption — truly stale, irrelevant, or obsolete — X goes under "
    "`prunings`. Leave a list empty (`consolidations: []`) if none. Do "
    "not omit the block. The block comes AFTER your human-readable "
    "summary of clusters processed, patches made, and decisions left alone."
)


# --- Per-run reports — {YYYYMMDD-HHMMSS}/run.json + REPORT.md under logs/curator/ ---

def _reports_root() -> Path:
    """``~/.hermes/logs/curator/`` (telemetry next to agent.log, not under skills/). mkdir'd here too so gateway-only / bare-library entry paths work."""
    root = get_hermes_home() / "logs" / "curator"
    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        logger.debug("Curator reports dir create failed: %s", e)
    return root


def _needle_in_path_component(needle: str, path: str) -> bool:
    """True if *needle* equals a complete filename stem or directory name in *path* — so "api" does not match
    "references/api-design.md". Hyphens and underscores are normalised ("open-webui-setup" matches "open_webui_setup.md")."""
    norm_needle = needle.replace("-", "_")
    return any(part and part.rsplit(".", 1)[0].replace("-", "_") == norm_needle for part in path.replace("\\", "/").split("/"))


def _skill_manage_args(tc: Any, *, raw_fallback: bool) -> Optional[dict[str, Any]]:
    """Parsed arguments of a ``skill_manage`` tool call (JSON string or dict), or None to skip. With *raw_fallback*,
    a malformed string yields ``{"_raw": raw}`` so substring matching still catches the common case."""
    if not isinstance(tc, dict) or tc.get("name") != "skill_manage":
        return None
    raw = tc.get("arguments") or ""
    if not isinstance(raw, str):
        return raw if isinstance(raw, dict) else None
    try:
        args = json.loads(raw)
    except Exception:
        return {"_raw": raw} if raw_fallback else None
    return args if isinstance(args, dict) else None


def _find_reference(args: dict[str, Any], needles: set[str]) -> Optional[str]:
    """First argument value (file_path, file_content, content, new_string, _raw — in that order) that references one of
    *needles*. ``file_path`` must match a whole path component; content fields match on word boundaries so "test" does not match "latest"."""
    for key in ("file_path", "file_content", "content", "new_string", "_raw"):
        hay = args.get(key)
        if isinstance(hay, str) and any(
            (_needle_in_path_component(n, hay) if key == "file_path" else re.search(rf'\b{re.escape(n)}\b', hay)) for n in filter(None, needles)
        ):
            return hay
    return None


def _classify_removed_skills(
    removed: list[str], added: list[str], after_names: set[str], tool_calls: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Split ``removed`` into consolidated vs pruned. Heuristic: a ``skill_manage`` call on a DIFFERENT, surviving-or-new
    skill whose file_path/content arguments reference the removed name is the "absorbed" signal; earliest match wins.
    Returns ``{"consolidated": [{name, into, evidence}], "pruned": [{name}]}``."""
    consolidated: list[dict[str, Any]] = []
    pruned: list[dict[str, Any]] = []
    parsed_calls = [a for a in (_skill_manage_args(tc, raw_fallback=True) for tc in tool_calls or []) if a is not None]
    destinations = set(after_names) | set(added or [])
    for name in filter(None, removed):
        needles = {name, name.replace("-", "_"), name.replace("_", "-")}
        for args in parsed_calls:
            target = args.get("name")
            # Calls on the removed skill itself, or on a skill that no longer exists, are not consolidation evidence.
            if not isinstance(target, str) or not target or target == name or target not in destinations:
                continue
            hay = _find_reference(args, needles)
            if hay is not None:
                consolidated.append({"name": name, "into": target, "evidence":
                                     f"skill_manage action={args.get('action', '?')} on '{target}' referenced '{name}' in {hay[:80]}"})
                break
        else:
            pruned.append({"name": name})
    return {"consolidated": consolidated, "pruned": pruned}


def _parse_structured_summary(llm_final: str) -> dict[str, list[dict[str, str]]]:
    """Extract the required fenced ```yaml block (``consolidations:`` / ``prunings:`` lists) from the curator's final
    response. Tolerant: missing block or malformed YAML → empty lists (caller falls back to the tool-call heuristic); a partial
    block returns what parsed. Returns ``{"consolidations": [{from, into, reason}], "prunings": [{name, reason}]}``."""
    # Match ```yaml specifically so a code sample the model quoted elsewhere is never mistaken for the summary.
    match = re.search(r"```ya?ml\s*\n(.*?)\n```", llm_final, re.DOTALL | re.IGNORECASE) if isinstance(llm_final, str) else None
    data = None
    if match:
        try:
            import hermes_yaml as yaml
            data = yaml.safe_load(match.group(1))
        except Exception:
            pass
    if not isinstance(data, dict):
        return {"consolidations": [], "prunings": []}

    def _entries(key: str, *fields: str) -> list[dict[str, str]]:
        raw = data.get(key) or []
        entries = (e for e in raw if isinstance(e, dict)) if isinstance(raw, list) else ()
        cleaned = ({f: (v.strip() if isinstance((v := e.get(f)), str) else "") for f in (*fields, "reason")} for e in entries)
        return [e for e in cleaned if all(e[f] for f in fields)]

    return {"consolidations": _entries("consolidations", "from", "into"), "prunings": _entries("prunings", "name")}


def _extract_absorbed_into_declarations(tool_calls: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Model-declared absorption targets from ``skill_manage(action='delete')`` calls — the authoritative classification
    signal (beats YAML parsing and substring heuristics). Returns ``{name: {"into": umbrella | "", "declared": True}}``;
    ``into == ""`` is an explicit prune. Deletes omitting ``absorbed_into`` are absent so the caller falls back to heuristic/YAML (older runs)."""
    out: dict[str, dict[str, Any]] = {}
    for args in (_skill_manage_args(tc, raw_fallback=False) for tc in tool_calls or []):
        if args is not None and args.get("action") == "delete":
            name, target = args.get("name"), args.get("absorbed_into")
            if isinstance(name, str) and name.strip() and isinstance(target, str):
                out[name.strip()] = {"into": target.strip(), "declared": True}
    return out


def _reconcile_classification(
    removed: list[str], heuristic: dict[str, list[dict[str, Any]]], model_block: dict[str, list[dict[str, str]]],
    destinations: set[str], absorbed_declarations: Optional[dict[str, dict[str, Any]]] = None,
) -> dict[str, list[dict[str, Any]]]:
    """Merge heuristic (tool-call evidence) with the model's structured block.
    First match wins; every removed skill lands in exactly one bucket:
    - ``absorbed_into`` declared at delete is authoritative: existing target → consolidated; ``""`` → pruned; missing target → fall through.
    - Model-declared consolidation wins when its ``into`` is in ``destinations``.
    - Model named a missing umbrella → heuristic's finding, else pruned.
    - Heuristic-only consolidation kept, marked ``source="tool-call audit"``.
    - Otherwise pruned (model-declared, or no-evidence fallback)."""
    heur_cons = {e["name"]: e for e in heuristic.get("consolidated", [])}
    model_cons = {e["from"]: e for e in model_block.get("consolidations", [])}
    model_pruned = {e["name"]: e for e in model_block.get("prunings", [])}
    declared = absorbed_declarations or {}
    consolidated: list[dict[str, Any]] = []
    pruned: list[dict[str, Any]] = []
    for name in removed:
        mc, mp, hc, dec = model_cons.get(name), model_pruned.get(name), heur_cons.get(name), declared.get(name)
        mc_reason = (mc.get("reason") or "") if mc else ""
        hc_evidence = {"evidence": hc["evidence"]} if hc and hc.get("evidence") else {}

        def _cons(into: str, source: str, reason: str = "", **extra: Any) -> None:
            consolidated.append({"name": name, "into": into, "source": source, "reason": reason, **extra})

        def _prune(source: str, reason: str = "") -> None:
            pruned.append({"name": name, "source": source, "reason": reason})

        into_claim = dec.get("into", "") if dec is not None else None
        if into_claim and into_claim in destinations:
            _cons(into_claim, "absorbed_into (model-declared at delete)", mc_reason, **hc_evidence)
        elif into_claim == "":
            _prune("absorbed_into=\"\" (model-declared prune)", (mp.get("reason") or "") if mp else "")
        elif mc and mc.get("into") in destinations:
            _cons(mc["into"], "model" + ("+audit" if hc else ""), mc_reason, **hc_evidence)
        elif mc and hc:  # model named a missing umbrella; the audit found the real one
            _cons(hc["into"], "tool-call audit (model named missing umbrella)", evidence=hc.get("evidence", ""), model_claimed_into=mc["into"])
        elif mc:
            _prune("fallback (model named missing umbrella, no tool-call evidence)")
        elif hc:
            _cons(hc["into"], "tool-call audit (model omitted from structured block)", evidence=hc.get("evidence", ""))
        else:
            _prune("model" if mp else "no-evidence fallback", mp.get("reason", "") if mp else "")
    return {"consolidated": consolidated, "pruned": pruned}


class _RunDiff(NamedTuple):
    after_names: set[str]
    removed: list[str]
    added: list[str]
    consolidated: list[dict[str, Any]]
    pruned: list[dict[str, Any]]


def _diff_and_classify(before_names: set[str], after_names: set[str], tool_calls: list[dict[str, Any]], model_final: str) -> _RunDiff:
    """Diff the before/after skill sets and classify every removal: the model's YAML block carries intent + rationale,
    the tool-call heuristic audits for hallucinated umbrellas/omissions, per-delete ``absorbed_into`` beats both."""
    removed, added = sorted(before_names - after_names), sorted(after_names - before_names)
    classification = _reconcile_classification(
        removed=removed,
        heuristic=_classify_removed_skills(removed=removed, added=added, after_names=after_names, tool_calls=tool_calls),
        model_block=_parse_structured_summary(model_final), destinations=set(after_names) | set(added),
        absorbed_declarations=_extract_absorbed_into_declarations(tool_calls),
    )
    return _RunDiff(after_names, removed, added, classification["consolidated"], classification["pruned"])


def _by_name(report: list[dict[str, Any]]) -> dict[Any, dict[str, Any]]:
    return {r.get("name"): r for r in report if isinstance(r, dict)}


def _build_rename_summary(*, before_names: set[str], after_report: list[dict[str, Any]], tool_calls: list[dict[str, Any]], model_final: str) -> str:
    """The "where did my skills go?" lines appended to the user-visible ``final_summary``; "" when nothing was archived.
    Capped at 10 entries so a big consolidation doesn't flood agent.log (full list is in REPORT.md); the pin hint
    appears only when a consolidation produced an umbrella."""
    after_names = set(_by_name(after_report))
    if not before_names - after_names:
        return ""
    diff = _diff_and_classify(before_names, after_names, tool_calls, model_final)
    SHOW = 10
    total = len(diff.consolidated) + len(diff.pruned)
    entries = [f"  • {e.get('name', '?')} → {e.get('into', '?')}" for e in diff.consolidated]
    entries += [f"  • {e.get('name', '?') if isinstance(e, dict) else e} — pruned (stale)" for e in diff.pruned]
    lines = [f"archived {total} skill(s):"] + entries[:SHOW]
    if total > SHOW:
        lines.append(f"  … and {total - SHOW} more")
    lines.append("full report: hermes curator status")
    umbrellas = sorted({e.get("into") for e in diff.consolidated if e.get("into")})
    if umbrellas:
        lines.append(f"keep an umbrella stable: hermes curator pin {umbrellas[0]}")
    return "\n".join(lines)


def _rewrite_cron_refs(consolidated: list[dict[str, Any]], pruned: list[dict[str, Any]]) -> dict[str, Any]:
    """Point cron jobs at the umbrella when the curator consolidated a skill they list — otherwise the scheduler fails to
    load it and the job runs without its instructions. Best-effort: a cron-module issue never breaks the curator."""
    try:
        consolidated_map = {e["name"]: e["into"] for e in consolidated if isinstance(e, dict) and e.get("name") and e.get("into")}
        pruned_names = [e["name"] for e in pruned if isinstance(e, dict) and e.get("name")]
        if consolidated_map or pruned_names:
            from cron.jobs import rewrite_skill_refs
            return rewrite_skill_refs(consolidated=consolidated_map, pruned=pruned_names)
        return {"rewrites": [], "jobs_updated": 0, "jobs_scanned": 0}
    except Exception as e:
        logger.debug("Curator cron skill rewrite failed: %s", e, exc_info=True)
        return {"rewrites": [], "jobs_updated": 0, "jobs_scanned": 0, "error": str(e)}


def _write_file(path: Path, label: str, render: Any) -> bool:
    """Best-effort write of *render()* (or the JSON dump of a non-callable payload); True once written.
    Rendering runs inside the guard so a serialisation error is logged, not raised; a partial file a
    failed write left behind is removed, so an existing report file is always a complete one."""
    try:
        path.write_text(render() if callable(render) else json.dumps(render, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return True
    except Exception as e:
        logger.debug("Curator %s write failed: %s", label, e)
        path.unlink(missing_ok=True)
        return False


def _notify_post_curator_run(run_dir: Optional[Path], dry_run: bool) -> None:
    """``post_curator_run`` for a finished pass whose run.json and REPORT.md both exist; fired after the
    pass's state is saved, so a slow plugin load never delays what ``hermes curator status`` reports."""
    if run_dir is None or not ((run_dir / "run.json").is_file() and (run_dir / "REPORT.md").is_file()):
        return
    from hermes_cli.lifecycle import invoke_hook  # observers + plugins; each callback isolated there
    invoke_hook("post_curator_run", run_dir=str(run_dir), run_json_path=str(run_dir / "run.json"),
                report_md_path=str(run_dir / "REPORT.md"), dry_run=dry_run)


def _write_run_report(
    *, started_at: datetime, elapsed_seconds: float, auto_counts: dict[str, int], auto_summary: str,
    before_report: list[dict[str, Any]], before_names: set[str], after_report: list[dict[str, Any]], llm_meta: dict[str, Any],
) -> Optional[Path]:
    """Write run.json + REPORT.md under logs/curator/{YYYYMMDD-HHMMSS}[-N]/ (N disambiguates a crash-rerun in the same
    second). Returns the report dir, or None if it couldn't be created (reporting is best-effort)."""
    root, stamp = _reports_root(), started_at.strftime("%Y%m%d-%H%M%S")
    run_dir, suffix = root / stamp, 1
    while run_dir.exists():
        suffix += 1
        run_dir = root / f"{stamp}-{suffix}"
    try:
        run_dir.mkdir(parents=True, exist_ok=False)
    except Exception as e:
        logger.debug("Curator run dir create failed: %s", e)
        return None
    tool_calls = llm_meta.get("tool_calls", []) or []
    after_by_name, before_by_name = _by_name(after_report), _by_name(before_report)
    diff = _diff_and_classify(before_names, set(after_by_name), tool_calls, llm_meta.get("final", "") or "")
    states = ((n, (before_by_name.get(n) or {}).get("state"), (after_by_name.get(n) or {}).get("state")) for n in sorted(diff.after_names & before_names))
    transitions = [{"name": n, "from": b, "to": a} for n, b, a in states if b and a and b != a]
    tc_counts: dict[str, int] = dict(Counter(tc.get("name", "unknown") for tc in tool_calls))
    cron_rewrites = _rewrite_cron_refs(diff.consolidated, diff.pruned)
    jobs_updated = int(cron_rewrites.get("jobs_updated", 0))
    payload = {
        "started_at": started_at.isoformat(), "duration_seconds": round(elapsed_seconds, 2),
        "model": llm_meta.get("model", ""), "provider": llm_meta.get("provider", ""), "auto_transitions": auto_counts,
        "counts": {
            "before": len(before_names), "after": len(diff.after_names), "delta": len(diff.after_names) - len(before_names),
            "archived_this_run": len(diff.removed), "added_this_run": len(diff.added),
            "consolidated_this_run": len(diff.consolidated), "pruned_this_run": len(diff.pruned),
            "state_transitions": len(transitions), "cron_jobs_rewritten": jobs_updated, "tool_calls_total": sum(tc_counts.values()),
        },
        "tool_call_counts": tc_counts, "archived": diff.removed, "consolidated": diff.consolidated, "pruned": diff.pruned,
        "pruned_names": [p["name"] for p in diff.pruned], "added": diff.added, "state_transitions": transitions, "cron_rewrites": cron_rewrites,
        "llm_final": llm_meta.get("final", ""), "llm_summary": llm_meta.get("summary", ""),
        "llm_error": llm_meta.get("error"), "tool_calls": llm_meta.get("tool_calls", []),
    }
    _write_file(run_dir / "run.json", "run.json", payload)
    _write_file(run_dir / "REPORT.md", "REPORT.md", lambda: _render_report_markdown(payload))
    if jobs_updated > 0:  # only when a job was touched, to keep no-op run dirs uncluttered
        _write_file(run_dir / "cron_rewrites.json", "cron_rewrites.json", cron_rewrites)
    return run_dir


def _reason_suffix(entry: dict[str, Any]) -> str:
    return f" — {reason}" if (reason := (entry.get("reason") or "").strip()) else ""


def _consolidated_lines(entry: dict[str, Any]) -> list[str]:
    line = f"- `{entry.get('name', '?')}` → merged into `{entry.get('into', '?')}`" + _reason_suffix(entry)
    source = entry.get("source", "")
    if source and source.startswith("tool-call audit"):
        line += f"  _(detected via {source})_"  # model didn't enumerate this one — explains the missing rationale
    return [line] + ([f"  ⚠ The curator's summary named `{entry['model_claimed_into']}` "
                      "as the umbrella but that skill doesn't exist post-run; showing the tool-call audit's finding instead."]
                     if entry.get("model_claimed_into") else [])


def _pruned_lines(entry: Any) -> list[str]:
    # Reconciler entries are dicts {name, source, reason}; tolerate bare strings (older format).
    return [f"- `{entry.get('name', '?')}`" + _reason_suffix(entry) if isinstance(entry, dict) else f"- `{entry}`"]


def _cron_rewrite_lines(entry: dict[str, Any]) -> list[str]:
    job_name = entry.get("job_name") or entry.get("job_id") or "?"
    head = f"- `{job_name}`: `{', '.join(entry.get('before') or [])}` → `{', '.join(entry.get('after') or []) or '(none)'}`"
    return ([head] + [f"    - `{old}` → `{new}` (consolidated)" for old, new in (entry.get("mapped") or {}).items()]
            + [f"    - `{name}` dropped (pruned)" for name in (entry.get("dropped") or [])])


# REPORT.md list sections, in order: (payload key, heading, intro, per-entry renderer, cap, overflow hint).
# Consolidated entries are archived (recoverable by design) but live on inside the umbrella.
_REPORT_SECTIONS = (
    ("consolidated", "Consolidated into umbrella skills",
     "_These skills were **absorbed into another skill** during this run — their content still lives, just under a different name. "
     "The original directory was moved to `~/.hermes/skills/.archive/` for safety and can be restored via "
     "`hermes curator restore <name>` if the consolidation was wrong._\n", _consolidated_lines, 50, "see `run.json`"),
    ("pruned", "Pruned — archived for staleness",
     "_These skills were archived without being merged into an umbrella (e.g. stale, unused, or judged irrelevant). "
     "Directories live under `~/.hermes/skills/.archive/`. Restore any via `hermes curator restore <name>`._\n",
     _pruned_lines, 50, "see `run.json`"),
    ("added", "New skills this run", "_Usually these are new class-level umbrellas created via `skill_manage action=create`._\n",
     lambda n: [f"- `{n}`"], None, ""),
    ("state_transitions", "State transitions", None, lambda t: [f"- `{t.get('name')}`: {t.get('from')} → {t.get('to')}"], None, ""),
    ("cron_rewrites", "Cron job skill references rewritten",
     "_Cron jobs that referenced a consolidated or pruned skill were updated in-place so they keep loading the right instructions "
     "on their next run. See `cron_rewrites.json` for the full record._\n", _cron_rewrite_lines, 25, "see `cron_rewrites.json`"),
)


def _render_report_markdown(p: dict[str, Any]) -> str:
    """Render the human-readable REPORT.md."""
    mins, secs = divmod(int(p.get("duration_seconds", 0) or 0), 60)
    dur_label = f"{mins}m {secs}s" if mins else f"{secs}s"
    counts, auto, tc_counts = p.get("counts") or {}, p.get("auto_transitions") or {}, p.get("tool_call_counts") or {}
    error = p.get("llm_error")
    lines = [
        f"# Curator run — {p.get('started_at', '')}\n",
        f"Model: `{p.get('model') or '(not resolved)'}` via `{p.get('provider') or '(not resolved)'}`  ·  Duration: {dur_label}  ·  "
        f"Agent-created skills: {counts.get('before', 0)} → {counts.get('after', 0)} ({counts.get('delta', 0):+d})\n",
        *([f"> ⚠ LLM pass error: `{error}`\n"] if error else []),
        "## Auto-transitions (pure, no LLM)\n", f"- checked: {auto.get('checked', 0)}", f"- marked stale: {auto.get('marked_stale', 0)}",
        f"- archived (no LLM, pure time-based staleness): {auto.get('archived', 0)}", f"- reactivated: {auto.get('reactivated', 0)}", "",
        "## LLM consolidation pass\n",
        f"- tool calls: **{counts.get('tool_calls_total', 0)}** (by name: {', '.join(f'{k}={v}' for k, v in sorted(tc_counts.items())) or 'none'})",
        f"- consolidated into umbrellas: **{counts.get('consolidated_this_run', 0)}**",
        f"- pruned (archived for staleness): **{counts.get('pruned_this_run', 0)}**", f"- new skills this run: **{counts.get('added_this_run', 0)}**",
        f"- state transitions (active ↔ stale ↔ archived): **{counts.get('state_transitions', 0)}**", "",
    ]
    for key, title, intro, render, show, hint in _REPORT_SECTIONS:
        items = p.get(key) or []
        if key == "cron_rewrites":  # lets users audit that the auto-rewrite did the right thing
            items = items.get("rewrites") or []
        if not items:
            continue
        lines += [f"### {title} ({len(items)})\n"] + ([intro] if intro else [])
        for entry in items[:show]:
            lines += render(entry)
        lines += ([f"- … and {len(items) - show} more ({hint})"] if show is not None and len(items) > show else []) + [""]
    final = (p.get("llm_final") or "").strip()
    if final:
        lines += ["## LLM final summary\n", final, ""]
    elif not error and isinstance(p.get("llm_summary"), str) and p["llm_summary"]:
        lines += ["## LLM summary\n", p["llm_summary"], ""]
    lines += ["## Recovery\n", "- Restore an archived skill: `hermes curator restore <name>`",
              "- All archives live under `~/.hermes/skills/.archive/` and are recoverable by `mv`",
              "- See `run.json` in this directory for the full machine-readable record.", ""]
    return "\n".join(lines)


# --- Orchestrator — spawn a forked AIAgent for the LLM review pass ---

def _render_candidate_list() -> str:
    """Human/agent-readable list of LLM consolidation candidates.

    Bundled built-ins are excluded even when ``curator.prune_builtins`` is
    on. That flag makes them eligible for *deterministic archival*
    (``apply_automatic_transitions`` → ``archive_skill``), not for the
    rewrite/umbrella pass. Listing them here invites umbrella deletes
    that ``_background_review_delete_guard`` unconditionally refuses,
    burning tool calls until the loop guard aborts the run.

    Skills in ``skills.disabled`` (global or platform list) are excluded for
    the same reason on the read side: ``skill_view`` — the pass's only read
    path — refuses them, so the fork retries the same refused read until
    the same-tool-failure halt ends the run with zero findings.
    """
    disabled = get_disabled_skill_names()
    rows = [
        r for r in skill_usage.curated_report()
        if not skill_usage.is_bundled(r["name"]) and r["name"] not in disabled
    ]
    if not rows:
        return "No agent-created skills to review."
    cron_referenced = _cron_referenced_skills()
    return "\n".join([f"Agent-created skills ({len(rows)}):\n"] + [
        f"- {r['name']}  provenance={r.get('provenance', 'agent')}  state={r['state']}  "
        f"pinned={'yes' if r.get('pinned') else 'no'}  cron={'yes' if r['name'] in cron_referenced else 'no'}  "
        f"activity={r.get('activity_count', 0)}  use={r.get('use_count', 0)}  view={r.get('view_count', 0)}  "
        f"patches={r.get('patch_count', 0)}  last_activity={r.get('last_activity_at') or 'never'}"
        for r in rows
    ])


def _llm_meta(summary: str, error: Optional[str] = None) -> dict[str, Any]:
    """Structured result of an LLM pass that did not run (skipped or failed)."""
    return {"final": "", "summary": summary, "model": "", "provider": "", "tool_calls": [], "error": error}


def _notify(on_summary: Optional[Callable[[str], None]], message: str) -> None:
    if on_summary:
        with contextlib.suppress(Exception):
            on_summary(message)


def _safe_curated_report() -> list[dict[str, Any]]:
    with contextlib.suppress(Exception):
        return skill_usage.curated_report()
    return []


def _consolidation_pass(prefix: str, auto_summary: str, dry_run: bool, before_names: set[str]) -> tuple:
    """The LLM half of a run: fork (unless no candidates), then append the rename map (`old-name → umbrella`) so users
    needn't dig into REPORT.md. Returns ``(final_summary, llm_meta)``; never raises."""
    try:
        candidate_list = _render_candidate_list()
        if "No agent-created skills" in candidate_list:
            final_summary = f"{prefix}{auto_summary}; llm: skipped (no candidates)"
            llm_meta = _llm_meta("skipped (no candidates)")
        else:
            # Bundled built-ins are not in the candidate list, even under
            # prune_builtins: archival is the deterministic pass's job, and
            # the bundled policy is archive-only. Hard rule #1 therefore
            # stands unqualified.
            prompt = f"{CURATOR_REVIEW_PROMPT.replace('{desc_limit}', str(get_skill_desc_limit()))}\n\n{candidate_list}"
            if dry_run:
                prompt = f"{CURATOR_DRY_RUN_BANNER}\n\n{prompt}"
            llm_meta = _run_llm_review(prompt)
            final_summary = f"{prefix}{auto_summary}; llm: {llm_meta.get('summary', 'no change')}"
    except Exception as e:
        logger.debug("Curator LLM pass failed: %s", e, exc_info=True)
        final_summary = f"{prefix}{auto_summary}; llm: error ({e})"
        llm_meta = _llm_meta(f"error ({e})", str(e))
    try:  # best-effort: never block the run on formatting
        rename_lines = _build_rename_summary(
            before_names=before_names, after_report=skill_usage.curated_report(),
            tool_calls=llm_meta.get("tool_calls", []) or [], model_final=llm_meta.get("final", "") or "",
        )
        if rename_lines:
            final_summary = f"{final_summary}\n{rename_lines}"
    except Exception as e:
        logger.debug("Curator rename summary build failed: %s", e, exc_info=True)
    return final_summary, llm_meta


def run_curator_review(
    on_summary: Optional[Callable[[str], None]] = None, synchronous: bool = False,
    dry_run: bool = False, consolidate: Optional[bool] = None, trigger: str = "manual",
    force_archive: bool = False,
) -> dict[str, Any]:
    """Execute a single curator review pass: (1) automatic state transitions (no LLM); (2) if *consolidate* and there are
    candidates, fork an AIAgent on the review prompt; (3) update .curator_state; (4) call *on_summary*.
    *synchronous* runs the LLM review in the calling thread (default: daemon thread). *consolidate* ``None`` reads
    ``curator.consolidate`` (OFF by default); when off only the deterministic prune runs — no fork, no aux cost.
    *dry_run* SKIPS the stale/archive transitions and instructs the fork to report only; REPORT.md is still written and
    recorded in ``state.last_report_path`` so users can read what WOULD have happened.
    *force_archive* is the human taking responsibility for a mass transition: it lifts an active archive hold and
    runs this pass without the per-pass ceiling. Every other pass — scheduled or manual — honours the hold."""
    consolidate = get_consolidate() if consolidate is None else consolidate
    start = datetime.now(UTC)
    hermes_home = get_hermes_home()  # the LLM pass may run on a thread with no profile binding
    if dry_run:  # count candidates without mutating state
        counts = {"checked": len(_safe_curated_report()), "marked_stale": 0, "archived": 0, "reactivated": 0}
    else:
        from agent import curator_backup
        # The prune-only pass just renames directories into .archive/ (its own undo) and every edit is
        # ledgered; only the LLM consolidation pass rewrites content in place, so only it earns a
        # whole-tree snapshot. Retention still runs so old snapshots age out either way.
        if consolidate:
            # Best-effort, never blocks the run: a transient disk issue must not silently disable the curator forever.
            try:
                snap = curator_backup.snapshot_skills(reason="pre-curator-run")
                if snap is not None:
                    _notify(on_summary, f"curator: snapshot created ({snap.name})")
            except Exception as e:
                logger.debug("Curator pre-run snapshot failed: %s", e, exc_info=True)
        else:
            with contextlib.suppress(Exception):
                curator_backup.prune_old_snapshots()
        counts = apply_automatic_transitions(
            now=start, max_archives=0 if force_archive else None, respect_hold=not force_archive)
        if force_archive:
            clear_archive_hold()  # explicit intent outranks a hold left by an earlier capped pass
        elif counts.get("capped"):
            set_archive_hold(counts["capped"], start)
        elif counts.get("held"):
            touch_archive_hold(start)
    auto_summary = ", ".join(
        f"{counts.get(key, 0)} {label}" for key, label in (("marked_stale", "marked stale"), ("archived", "archived"), ("reactivated", "reactivated"), ("capped", "capped by archive ceiling"), ("held", "held by archive hold")) if counts.get(key)
    ) or "no changes"

    # Persist before the LLM pass so a crash mid-review still records the run.
    # Dry-run does NOT bump last_run_at/run_count (a preview must not push the
    # next real pass out) but still records a summary for `hermes curator status`.
    prefix = "dry-run auto: " if dry_run else "auto: "
    state = {**load_state(), "last_run_summary": f"{prefix}{auto_summary}"}
    if not dry_run:
        state.update(last_run_at=start.isoformat(), run_count=int(state.get("run_count", 0)) + 1)
    save_state(state)

    def _llm_pass():
        # Snapshot skill state BEFORE the LLM pass so the report can diff.
        before_report = _safe_curated_report()
        before_names = set(_by_name(before_report))
        if consolidate:
            final_summary, llm_meta = _consolidation_pass(prefix, auto_summary, dry_run, before_names)
        else:
            # Prune-only run: record it and write a report, but never fork.
            final_summary = f"{prefix}{auto_summary}; llm: skipped (consolidation off)"
            llm_meta = _llm_meta("skipped (consolidation off)")
        elapsed = (datetime.now(UTC) - start).total_seconds()
        state2 = {**load_state(), "last_run_duration_seconds": elapsed, "last_run_summary": final_summary}
        # Per-run report, best-effort; path recorded for `hermes curator status`.
        after_report = _safe_curated_report()
        report_path = None  # this pass's own report only: state2 still carries the previous pass's path
        try:
            report_path = _write_run_report(
                started_at=start, elapsed_seconds=elapsed, auto_counts=counts, auto_summary=auto_summary,
                before_report=before_report, before_names=before_names, after_report=after_report, llm_meta=llm_meta,
            )
            if report_path is not None:
                state2["last_report_path"] = str(report_path)
        except Exception as e:
            logger.debug("Curator report write failed: %s", e, exc_info=True)
        save_state(state2)
        _record_run_metric(trigger, dry_run, counts, before_report, after_report, llm_meta, hermes_home)
        _notify(on_summary, f"curator: {final_summary}")
        _notify_post_curator_run(report_path, dry_run)

    if synchronous:
        _llm_pass()
    else:
        # The curator tick runs inside profile_scoped_chore() on a multiplexed gateway, which
        # installs the home override and secret scope as contextvars. A bare thread starts with
        # an EMPTY context, so _llm_pass used to lose the profile scope: provider resolution hit
        # UnscopedSecretError and every home lookup (skill snapshot, run.json/REPORT.md,
        # .curator_state) fell back to the process home — the root home's library was read,
        # reported and overwritten under another profile's run. Copy the caller's context into
        # the thread, the same way the gateway already carries scope into executor work
        # (_run_in_executor_with_context, MCP discovery #95518).
        ctx = copy_context()
        threading.Thread(target=ctx.run, args=(_llm_pass,), daemon=True, name="curator-review").start()
    return {"started_at": start.isoformat(), "auto_transitions": counts, "summary_so_far": auto_summary}


# --- Provider/model resolution for the review fork ---

def _record_run_metric(trigger, dry_run, counts, before_report, after_report, llm_meta, hermes_home) -> None:
    from hermes_cli.observability.shared_metrics_loop import record_curator_run

    def what_changed() -> dict[str, int]:
        before, after = _by_name(before_report), _by_name(after_report)
        diff = _diff_and_classify(set(before), set(after), llm_meta.get("tool_calls") or [], llm_meta.get("final") or "")
        patched = sum(int(after[n].get("patch_count") or 0) > int(before[n].get("patch_count") or 0)
                      for n in diff.after_names & set(before))
        return {"archived": int(counts.get("archived", 0)) + len(diff.removed), "created": len(diff.added),
                "merged": len(diff.consolidated), "patched": patched}

    outcome = "skipped" if dry_run else "failed" if llm_meta.get("error") else "success"
    record_curator_run(trigger=trigger, outcome=outcome, counts=what_changed, hermes_home=hermes_home)


class _ReviewRuntimeBinding(NamedTuple):
    """Provider/model for the curator review fork plus per-slot overrides."""
    provider: str
    model: str
    explicit_api_key: Optional[str]
    explicit_base_url: Optional[str]
    request_overrides: dict[str, Any]
    api_mode: Optional[str] = None


def _merge_request_overrides(runtime_overrides: Any, slot_extra_body: Any) -> dict[str, Any]:
    """Merge resolver metadata with task-local request body fields."""
    merged = dict(runtime_overrides or {})
    if isinstance(slot_extra_body, dict) and slot_extra_body:
        merged["extra_body"] = {**(merged.get("extra_body") or {}), **slot_extra_body}
    return merged


def _resolve_review_runtime(cfg: dict[str, Any]) -> _ReviewRuntimeBinding:
    """Curator is a regular auxiliary task slot (``auxiliary.curator.*``), so it rides the canonical aux-model plumbing. Precedence:
      1. ``auxiliary.curator.{provider,model}`` when both are set non-auto
      2. Legacy ``curator.auxiliary.{provider,model}`` (deprecated) when both set
      3. Main ``model.{provider,default/model}`` pair ("auto" + "" = main chat model)
    Non-empty slot ``api_key``/``base_url`` are returned as explicit overrides so ``resolve_runtime_provider`` doesn't reuse the main chat credential chain."""
    def _slot(provider: str, model: str, slot: dict[str, Any]) -> _ReviewRuntimeBinding:
        api_key, base_url, api_mode = (
            (str(v).strip() or None) if v is not None else None for v in (slot.get("api_key"), slot.get("base_url"), slot.get("api_mode")))
        return _ReviewRuntimeBinding(provider, model, api_key, base_url, _merge_request_overrides({}, slot.get("extra_body")), api_mode)

    task = _subdict(cfg, "auxiliary", "curator")
    task_provider = (task.get("provider") or "").strip() or None
    task_model = (task.get("model") or "").strip() or None
    if task_provider and task_provider != "auto" and task_model:
        return _slot(task_provider, task_model, task)
    legacy = _subdict(cfg, "curator", "auxiliary")
    if legacy.get("provider") and legacy.get("model"):
        logger.info("curator: using deprecated curator.auxiliary.{provider,model} config — please migrate to auxiliary.curator.{provider,model}")
        return _slot(str(legacy["provider"]), str(legacy["model"]), legacy)
    main = _subdict(cfg, "model")
    return _ReviewRuntimeBinding(main.get("provider") or "auto", main.get("default") or main.get("model") or "", None, None, {})


def _resolve_review_provider() -> tuple:
    """``(runtime_provider, model_name, provider_name, request_overrides)`` resolved the way the CLI does: AIAgent() without
    explicit provider/model hits an auto-resolution path that fails for OAuth-only providers and pooled credentials
    (HTTP 400 "No models provided"). Never raises."""
    rp: dict[str, Any] = {}
    overrides, provider, model_name, binding = {}, None, "", None
    try:
        from hermes_cli.config import load_config_readonly
        from hermes_cli.runtime_provider import _parse_api_mode, resolve_runtime_provider
        binding = _resolve_review_runtime(load_config_readonly())
        model_name = binding.model
        rp = resolve_runtime_provider(
            requested=binding.provider, target_model=binding.model,
            explicit_api_key=binding.explicit_api_key, explicit_base_url=binding.explicit_base_url,
        )
        # The slot's own api_mode is authoritative (same rule as every auxiliary task slot); the
        # resolved route's mode only fills in when the slot names none.
        if slot_api_mode := _parse_api_mode(binding.api_mode):
            rp["api_mode"] = slot_api_mode
        provider = rp.get("provider") or binding.provider
        overrides = _merge_request_overrides(rp.get("request_overrides"), binding.request_overrides.get("extra_body"))
        if isinstance(rp.get("model"), str) and rp["model"].strip():
            model_name = rp["model"].strip()
    except Exception as e:
        logger.warning("curator: auxiliary.curator.provider '%s' (model '%s') could not be resolved: %s — the review "
                       "runs on the main model instead", getattr(binding, "provider", None), model_name, e)
    return rp, model_name, provider, overrides


def _run_llm_review(prompt: str) -> dict[str, Any]:
    """Spawn an AIAgent fork on the review prompt. Returns ``final`` (untruncated response), ``summary`` (240-char cap),
    ``model``/``provider`` (what ran), ``tool_calls`` ([{name, arguments}], truncated) and ``error``. Never raises."""
    result_meta: dict[str, Any] = _llm_meta("")
    try:
        from run_agent import AIAgent
    except Exception as e:
        result_meta["error"] = result_meta["summary"] = f"AIAgent import failed: {e}"
        return result_meta
    rp, model_name, provider, request_overrides = _resolve_review_provider()
    result_meta["model"], result_meta["provider"] = model_name, provider or ""
    review_agent = None
    try:
        agent_kwargs: dict[str, Any] = {}
        acp_command = rp.get("command")
        if isinstance(acp_command, str) and acp_command:
            agent_kwargs.update(acp_command=acp_command, acp_args=list(rp.get("args") or []))
        from agent.compaction.persistence.store import checkpoint_required_from_config
        from hermes_cli.config import load_config_readonly
        from hermes_constants import resolve_reasoning_config

        review_agent = AIAgent(
            model=model_name, provider=provider, api_key=rp.get("api_key"), base_url=rp.get("base_url"),
            api_mode=rp.get("api_mode"), credential_pool=rp.get("credential_pool"),
            request_overrides=request_overrides, **agent_kwargs,
            # Same chokepoint as every other surface: without it ``agent.reasoning_effort`` never reaches
            # the review fork and the transport applies its default effort (a 400 on non-reasoning models).
            reasoning_config=resolve_reasoning_config(load_config_readonly(), model_name),
            # No ``terminal``: a shell mv/cp/rm under the skills tree writes bytes
            # with NO ledger entry, so rollback would restore a hollow skill. Every
            # mutation goes through ledgered skill_manage; dropping the toolset
            # closes the hole by construction (no command heuristic can).
            enabled_toolsets=["skills"],
            # Umbrella-building over hundreds of skills takes 50-100 API calls.
            max_iterations=9999,
            quiet_mode=True, platform="curator", skip_context_files=True,
            # A curation run can compact (50-100 calls): under compression.checkpoint_required it needs the
            # provider it checkpoints with, scoped as a fork.
            skip_memory=not checkpoint_required_from_config(), memory_agent_context="subagent",
            # Tag as autonomous background curation so skill_manage's background-review write guards
            # (external/bundled/hub) fire; turn_context binds this onto the write-origin ContextVar at turn start.
            child_identity=ChildIdentity(write_origin="background_review"),
        )
        # Disable recursive nudges — the curator must never spawn its own review.
        review_agent._memory_nudge_interval = 0
        review_agent._skill_nudge_interval = 0
        # Seed a shared read-before-write marks store in THIS context before any
        # tool worker spawns: workers run on copied contexts, so a store
        # auto-created later stays private to one worker and every patch is
        # refused ("content has not been loaded in this review turn") even after
        # a fresh skill_view. Same seeding as agent/background_review.py.
        with contextlib.suppress(Exception):
            from tools.skill_manager_guards import _reset_background_review_read_marks

            _reset_background_review_read_marks()
        # Silence the fork's tool-call chatter (CLI synchronous foreground runs).
        with open(os.devnull, "w", encoding="utf-8") as devnull, \
             contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
            conv_result = review_agent.run_conversation(user_message=prompt)
        final = str(conv_result.get("final_response") or "").strip() if isinstance(conv_result, dict) else ""
        result_meta["final"] = final
        result_meta["summary"] = (final[:240] + "…") if len(final) > 240 else (final or "no change")
        # Tool calls for the report; arguments truncated to 400 chars so a giant skill_manage create doesn't blow it up.
        fns = (tc.get("function") or {} for msg in getattr(review_agent, "_session_messages", []) or [] if isinstance(msg, dict)
               for tc in (msg.get("tool_calls") or []) if isinstance(tc, dict))
        result_meta["tool_calls"] = [
            {"name": fn.get("name") or "", "arguments": a[:400] + "…" if isinstance(a, str) and len(a) > 400 else a}
            for fn in fns for a in (fn.get("arguments") or "",)
        ]
    except Exception as e:
        result_meta["error"] = result_meta["summary"] = f"error: {e}"
    finally:
        if review_agent is not None:
            with contextlib.suppress(Exception):
                review_agent.close()
    return result_meta


# --- Public entrypoint for the session-start hook ---

_CLAIM_STALE_SECONDS = 3600.0


def _run_claim_path() -> Path:
    return get_hermes_home() / "skills" / ".locks" / "curator-run"


def _claim_run() -> bool:
    """One automatic pass per home across processes: two CLIs launched seconds apart both saw the
    weekly interval elapsed and both pruned the tree."""
    from agent.idle_schedule import claim_run

    return claim_run(_run_claim_path(), _CLAIM_STALE_SECONDS)


def _release_run_claim() -> None:
    from agent.idle_schedule import release_run

    release_run(_run_claim_path())


def maybe_run_curator(*, idle_for_seconds: Optional[float] = None, on_summary: Optional[Callable[[str], None]] = None) -> Optional[dict[str, Any]]:
    """Best-effort: run a curator pass if all gates pass. Returns the result dict if a pass was started, else None. Never raises."""
    try:
        # Idle gating: only enforce when the caller provided a measurement.
        if not should_run_now() or (idle_for_seconds is not None and idle_for_seconds < get_min_idle_hours() * 3600.0):
            return None
        if not _claim_run():  # the holder's own pass is the one counted; every tick would re-count it
            return None
        try:
            return run_curator_review(on_summary=on_summary, trigger="scheduled")
        finally:
            _release_run_claim()
    except Exception as e:
        logger.debug("maybe_run_curator failed: %s", e, exc_info=True)
        return None

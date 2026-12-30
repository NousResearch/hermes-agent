"""Owner-run back-fill tool for mission-spawned session rows (C20 / H3).

DRY-RUN by default: prints the plan and writes nothing. With --apply it writes derived
titles on NULL/empty-title rows only (``set_auto_title(..., source=TitleSource.DERIVED)``;
a user/llm title is never overwritten). With --archive-completed it archives the rows of
missions whose verdict is GOAL_MET or BLOCKED via the real archive lifecycle API
(``set_archived`` — soft hide, transcripts intact, restorable). Idempotent: a second
--apply / --archive-completed run reports zero changes.

Derivation (the C18 census/attribution logic):
- mission slug from the row's cwd (the ``YYYY-MM-DD_HHMM_<slug>`` dir pattern) matched
  against the mission dirs under --missions-root (default ~/plans);
- role from the store's profile name + the row's source (executor / evaluator / subagent);
- label per the title-prefix convention ``mission <slug> — <role>``; subagent labels are
  brief-derived only where reconstructible (first user message of the child transcript);
- ordinal-honest: directive numbers and executor cycles are NOT stored, so labels carry
  no ordinals; rows not attributable to any mission dir are REPORTED, never guessed.

Verdict source for the sweep: ``run/state.json`` key ``verdict`` when present, else the
last ``verdict | <WORD>`` line of ``run/supervisor.log``. Running / ESCALATE / PAUSE
missions archive nothing.

The owner runs this against the live stores; the mission builds and tests it on scratch
stores only.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

MISSION_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{4}_(?P<slug>[A-Za-z0-9][A-Za-z0-9._-]*)$")
VERDICT_LINE_RE = re.compile(r"verdict \| ([A-Z_]+)")
DONE_VERDICTS = frozenset({"GOAL_MET", "BLOCKED"})
TITLE_PREFIX = "mission "


@dataclass
class MissionInfo:
    slug: str
    path: Path
    verdict: Optional[str]


@dataclass
class PlanRow:
    store: str
    profile: str
    session_id: str
    source: str
    title: Optional[str]
    cwd: Optional[str]
    slug: Optional[str]
    role: Optional[str]
    label: Optional[str]
    action: str          # title | skip-titled | report-unattributed | skip-role
    reason: str = ""
    archived: bool = False
    verdict: Optional[str] = None


def slug_from_cwd(cwd: Optional[str]) -> Optional[str]:
    """The mission slug from a path part named ``YYYY-MM-DD_HHMM_<slug>``, or None."""
    if not cwd:
        return None
    try:
        parts = Path(str(cwd)).parts
    except Exception:
        return None
    for part in parts:
        m = MISSION_DIR_RE.match(part)
        if m:
            return m.group("slug")
    return None


def read_verdict(mission_dir: Path) -> Optional[str]:
    """The mission's verdict: state.json ``verdict`` key, else the last supervisor.log verdict line."""
    state = mission_dir / "run" / "state.json"
    if state.is_file():
        try:
            data = json.loads(state.read_text(encoding="utf-8-sig"))
            if isinstance(data, dict) and isinstance(data.get("verdict"), str) and data["verdict"].strip():
                return data["verdict"].strip().upper()
        except Exception:
            pass
    log = mission_dir / "run" / "supervisor.log"
    if log.is_file():
        try:
            lines = log.read_text(encoding="utf-8-sig", errors="replace").splitlines()
        except Exception:
            return None
        for line in reversed(lines):
            m = VERDICT_LINE_RE.search(line)
            if m:
                return m.group(1).upper()
    return None


def discover_missions(missions_root: Path) -> dict[str, MissionInfo]:
    """All mission dirs under the root (both ``<root>/YYYY-MM-DD_HHMM_slug`` and the monthly layout)."""
    found: dict[str, MissionInfo] = {}
    if not missions_root.is_dir():
        return found
    candidates = list(missions_root.iterdir())
    for child in list(candidates):
        if child.is_dir() and child.name[:4].isdigit() and len(child.name) == 7 and child.name[4] == "-":
            try:
                candidates.extend(p for p in child.iterdir() if p.is_dir())
            except Exception:
                continue
    for path in candidates:
        if not path.is_dir():
            continue
        m = MISSION_DIR_RE.match(path.name)
        if not m:
            continue
        slug = m.group("slug")
        found[slug] = MissionInfo(slug=slug, path=path, verdict=read_verdict(path))
    return found


def profile_from_store(store_path: Path) -> str:
    """The profile name a store belongs to: the parent dir name under ``profiles/``, else ``default``."""
    parts = store_path.resolve().parts
    if "profiles" in parts:
        i = parts.index("profiles")
        if i + 1 < len(parts) - 1:
            return parts[i + 1]
    return "default"


def role_for(profile: str, source: str) -> Optional[str]:
    """executor / evaluator / subagent from the profile + the row's source, else None."""
    src = (source or "").lower()
    if src == "subagent":
        return "subagent"
    name = (profile or "").lower()
    if "evaluator" in name:
        return "evaluator"
    if "executor" in name:
        return "executor"
    return None


def first_user_message_text(persistence: Any, session_id: str) -> Optional[str]:
    """The first non-empty user message text of a session (read-only), or None."""
    try:
        for message in persistence.messages.read_conversation(session_id):
            row = message.as_openai_message() if hasattr(message, "as_openai_message") else message
            if not isinstance(row, dict) or row.get("role") != "user":
                continue
            content = row.get("content")
            if isinstance(content, list):
                content = " ".join(
                    str(part.get("text") or "") for part in content if isinstance(part, dict)
                )
            if isinstance(content, str) and content.strip():
                return content
    except Exception:
        return None
    return None


def brief_first_line(text: Optional[str]) -> str:
    if not isinstance(text, str):
        return ""
    for raw in text.splitlines():
        cleaned = " ".join(raw.split())
        if cleaned:
            return cleaned
    return ""


def derive_label(slug: str, role: str, brief_line: str = "", max_length: int = 100) -> str:
    """The derived title: ``mission <slug> — <role>`` (subagent: brief first line when known)."""
    if role == "subagent" and brief_line:
        text = f"{TITLE_PREFIX}{slug} — {brief_line}"
    else:
        text = f"{TITLE_PREFIX}{slug} — {role}"
    return text if len(text) <= max_length else text[:max_length].rstrip()


def open_store(store_path: Path):
    from persistence_assembly import open_persistence, profile_scope

    return open_persistence(profile_scope(home=store_path.parent), eager=True)


def plan_store(store_path: Path, missions: dict[str, MissionInfo], *, persistence: Any = None) -> tuple[list[PlanRow], Any]:
    """Build the plan for one store (read-only). Returns (rows, persistence_handle)."""
    from persistence.conversation.sessions import SessionQuery, SessionWindow

    handle = persistence if persistence is not None else open_store(store_path)
    profile = profile_from_store(store_path)
    rows: list[PlanRow] = []
    try:
        entries = handle.sessions.list_sessions(
            SessionQuery(include_subagents=True, include_children=True, include_archived=True, include_hidden=True),
            SessionWindow(limit=None),
            include_preview=False,
        )
    except Exception as exc:  # per-target error: log and continue
        rows.append(PlanRow(store=str(store_path), profile=profile, session_id="", source="", title=None,
                            cwd=None, slug=None, role=None, label=None, action="error",
                            reason=f"{type(exc).__name__}: {exc}"))
        return rows, handle
    for entry in entries:
        record = entry.session
        sid = str(record.session_id)
        source = str(getattr(record, "source", "") or "")
        title = getattr(record, "title", None)
        cwd = getattr(record, "cwd", None)
        archived = bool(getattr(record, "archived", False))
        slug = slug_from_cwd(cwd)
        info = missions.get(slug) if slug else None
        if isinstance(title, str) and title.strip():
            rows.append(PlanRow(store=str(store_path), profile=profile, session_id=sid, source=source,
                                title=title, cwd=cwd, slug=slug, role=None, label=None,
                                action="skip-titled", archived=archived,
                                verdict=info.verdict if info else None))
            continue
        if info is None:
            rows.append(PlanRow(store=str(store_path), profile=profile, session_id=sid, source=source,
                                title=title, cwd=cwd, slug=slug, role=None, label=None,
                                action="report-unattributed", reason="no mission dir for this row's cwd",
                                archived=archived))
            continue
        role = role_for(profile, source)
        if role is None:
            rows.append(PlanRow(store=str(store_path), profile=profile, session_id=sid, source=source,
                                title=title, cwd=cwd, slug=slug, role=None, label=None,
                                action="skip-role", reason="role not attributable from profile/source",
                                archived=archived, verdict=info.verdict))
            continue
        brief = ""
        if role == "subagent":
            brief = brief_first_line(first_user_message_text(handle, sid))
        label = derive_label(slug, role, brief)
        rows.append(PlanRow(store=str(store_path), profile=profile, session_id=sid, source=source,
                            title=title, cwd=cwd, slug=slug, role=role, label=label, action="title",
                            archived=archived, verdict=info.verdict))
    return rows, handle


def apply_titles(rows: Iterable[PlanRow], handle: Any) -> list[tuple[str, str, bool]]:
    """Write the derived titles (set_auto_title, DERIVED). Returns [(sid, label, applied)]."""
    from persistence.conversation.sessions import TitleSource

    done: list[tuple[str, str, bool]] = []
    for row in rows:
        if row.action != "title" or not row.label:
            continue
        try:
            ok = handle.sessions.set_auto_title(row.session_id, row.label, source=TitleSource.DERIVED)
        except Exception as exc:
            done.append((row.session_id, row.label, False))
            row.reason = f"{type(exc).__name__}: {exc}"
            continue
        done.append((row.session_id, row.label, bool(ok)))
    return done


def sweep_archived(rows: Iterable[PlanRow], handle: Any) -> list[tuple[str, str, bool]]:
    """Archive the rows of completed missions (verdict GOAL_MET/BLOCKED). Returns [(sid, verdict, changed)]."""
    done: list[tuple[str, str, bool]] = []
    for row in rows:
        if not row.slug or (row.verdict or "").upper() not in DONE_VERDICTS:
            continue
        if row.archived:
            continue
        try:
            change = handle.sessions.set_archived(row.session_id, True)
            changed = bool(getattr(change, "changed", change))
        except Exception as exc:
            row.reason = f"{type(exc).__name__}: {exc}"
            changed = False
        done.append((row.session_id, str(row.verdict), changed))
    return done


def _store_targets(args) -> list[Path]:
    targets: list[Path] = [Path(p) for p in (args.store or [])]
    if args.all:
        home = Path.home() / ".hermes"
        root = home / "state.db"
        if root.is_file():
            targets.append(root)
        profs = home / "profiles"
        if profs.is_dir():
            targets.extend(sorted(profs.glob("*/state.db")))
    return targets


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="hermes-mission-backfill",
                                     description="Back-fill mission session titles and archive completed missions (dry-run by default).")
    parser.add_argument("--store", action="append", default=[], help="state.db path (repeatable)")
    parser.add_argument("--all", action="store_true", help="scan ~/.hermes and ~/.hermes/profiles/*/state.db")
    parser.add_argument("--missions-root", default=str(Path.home() / "plans"), help="missions root (default ~/plans)")
    parser.add_argument("--apply", action="store_true", help="write the derived titles (default: dry-run, writes nothing)")
    parser.add_argument("--archive-completed", action="store_true", help="archive rows of missions whose verdict is GOAL_MET or BLOCKED")
    args = parser.parse_args(argv)

    missions = discover_missions(Path(args.missions_root).expanduser())
    print(f"missions discovered: {len(missions)} (root {args.missions_root})")
    targets = _store_targets(args)
    if not targets:
        print("no stores: pass --store <state.db> or --all", file=sys.stderr)
        return 2
    rc = 0
    for store in targets:
        if not store.is_file():
            print(f"STORE {store}: missing — skipped", file=sys.stderr)
            rc = 0
            continue
        try:
            rows, handle = plan_store(store, missions)
        except Exception as exc:
            print(f"STORE {store}: error {type(exc).__name__}: {exc} — skipped", file=sys.stderr)
            continue
        counts: dict[str, int] = {}
        for row in rows:
            counts[row.action] = counts.get(row.action, 0) + 1
            if row.action == "title":
                print(f"  TITLE  {row.session_id} [{row.profile}/{row.source}] -> {row.label!r}")
            elif row.action == "report-unattributed":
                print(f"  REPORT {row.session_id} [{row.profile}/{row.source}] unattributed (cwd={row.cwd!r})")
            elif row.action == "skip-role":
                print(f"  SKIP   {row.session_id} [{row.profile}/{row.source}] role unknown ({row.reason})")
            elif row.action == "error":
                print(f"  ERROR  {row.reason}", file=sys.stderr)
        print(f"STORE {store} profile={profile_from_store(store)} counts={counts} mode={'APPLY' if args.apply else 'DRY-RUN'}")
        if args.apply:
            done = apply_titles(rows, handle)
            applied = sum(1 for _s, _l, ok in done if ok)
            print(f"  APPLIED titles={applied} of {len(done)} candidates")
        if args.archive_completed:
            swept = sweep_archived(rows, handle)
            changed = sum(1 for _s, _v, c in swept if c)
            print(f"  ARCHIVED changed={changed} of {len(swept)} completed-mission rows")
        try:
            handle.close()
        except Exception:
            pass
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

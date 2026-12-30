"""``/mission`` — the chat entry point for persistent missions (PM mode).

Three forms::

    /mission <goal text>      bootstrap a mission from a goal and start its supervisor
    /mission status [<id>]    list missions, or show one mission's status
    /mission sleep [<id>]     set SLEEP on one mission (the supervisor exits at the cycle boundary)

The logic lives here; every surface delegates to :func:`run_slash` (the
``hermes_cli.kanban.run_slash`` precedent): the CLI handler
(``_handle_mission_command`` in ``hermes_cli/cli_commands_mixin.py``) and the
shared gateway executor (``hermes_cli.slash_exec.EXECUTORS["mission"]``).

Bootstrap mirrors ``hermes mission init`` + ``hermes mission start``: the
mission directory comes from :meth:`MissionStore.init`, goal.md is written
with the real goal text (never the init placeholders, so ``goal_is_unfilled``
is False), INBOX.md is seeded with the standing rules, the evaluator profile
tunable is wired, and the supervisor spine is started (``systemd`` default,
``mission.default_spine`` config override, daemon/tmux fallback).

Configuration keys read from ``config.yaml`` under ``mission:``:

* ``standing_rules`` — list of strings seeded into INBOX.md
* ``evaluator_profile`` — evaluator profile tunable (default ``mission-evaluator``)
* ``default_spine`` — ``systemd`` (default) | ``daemon`` | ``tmux``
* ``desktop_base_url`` — base URL for the status link (default: relative route)
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

from hermes_cli.mission import spines
from hermes_cli.mission.store import MissionStore, default_plans_root

USAGE = (
    "usage: /mission <goal text>        start a persistent mission from a goal (20..2000 chars)\n"
    "       /mission status [<id|path>] list missions, or show one mission's status\n"
    "       /mission sleep [<id|path>]  set SLEEP — the supervisor exits at the cycle boundary"
)

DEFAULT_STANDING_RULES: tuple[str, ...] = (
    "Work without asking for confirmation; escalate only where the charter requires it.",
    "One work item per cycle; end the cycle at a clean work boundary.",
    "Verify before claiming: evidence, not claims.",
    "Append-only history: never rewrite prior status, log, or directive entries.",
)

MIN_GOAL_CHARS = 20
MAX_GOAL_CHARS = 2000
MAX_SLUG_CHARS = 48
SPINE_FALLBACK_ORDER = ("daemon", "tmux")


class MissionCommandError(ValueError):
    """A user-facing refusal (bad goal text, ambiguous id, no spine, ...)."""


# --- config helpers -----------------------------------------------------------
def _mission_config() -> dict:
    try:
        from hermes_cli.config import load_config

        cfg = load_config()
    except Exception:  # health: allow BLE001 -- config loading is best-effort: a broken config must never block /mission; defaults apply
        return {}
    section = cfg.get("mission") if isinstance(cfg, dict) else None
    return section if isinstance(section, dict) else {}


def _standing_rules() -> list[str]:
    rules = _mission_config().get("standing_rules")
    if isinstance(rules, list):
        cleaned = [r.strip() for r in rules if isinstance(r, str) and r.strip()]
        if cleaned:
            return cleaned
    return list(DEFAULT_STANDING_RULES)


def _evaluator_profile() -> str:
    value = _mission_config().get("evaluator_profile")
    if isinstance(value, str) and value.strip():
        return value.strip()
    return "mission-evaluator"


def _default_spine() -> str:
    value = _mission_config().get("default_spine")
    if isinstance(value, str) and value.strip().lower() in ("systemd", "daemon", "tmux"):
        return value.strip().lower()
    return "systemd"


def _desktop_base() -> str:
    value = _mission_config().get("desktop_base_url")
    return value.strip().rstrip("/") if isinstance(value, str) else ""


def _active_profile() -> str:
    name = None
    try:
        from hermes_cli.profiles import get_active_profile_name

        name = get_active_profile_name()
    except Exception:  # health: allow BLE001 -- profile resolution is best-effort: any failure falls back to the env/default below
        name = None
    if name:
        return str(name)
    import os

    return os.environ.get("HERMES_PROFILE", "default")


# --- text helpers ---------------------------------------------------------------
def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    if len(slug) > MAX_SLUG_CHARS:
        slug = slug[:MAX_SLUG_CHARS].rstrip("-")
    return slug or "mission"


def _title_from(text: str) -> str:
    return " ".join(text.split())[:80].strip() or "mission"


def status_url(store: MissionStore) -> str:
    """The mission's status link: the desktop Missions page selection route."""
    base = _desktop_base()
    return f"{base}/missions?mission={store.root.name}"


def _goal_markdown(title: str, goal_text: str) -> str:
    return (
        f"# Goal: {title}\n\n"
        "## Goal\n"
        f"{goal_text.strip()}\n\n"
        "## Constraints\n"
        "- Work without asking for confirmation; a separate evaluator reviews every cycle.\n"
        "- Append-only history: never rewrite prior status, log, or directive entries.\n"
        "- Never modify goal.md; propose changes in the status entry.\n\n"
        "## Resource constraints\n"
        "- Follow the standing resource rules recorded in this mission's INBOX.md.\n\n"
        "## Acceptance criteria\n"
        "- The evaluator derives objective, checkable criteria from the goal text at\n"
        "  directive 0000 and records them in plan.md.\n\n"
        "## Done means\n"
        "- Every acceptance criterion in plan.md passes and the evaluator issues GOAL_MET.\n"
    )


def _seed_inbox(store: MissionStore, rules: list[str]) -> None:
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    header = "# INBOX (human -> mission; executor acknowledges every entry)\n"
    body = store.inbox.read_text(encoding="utf-8-sig") if store.inbox.exists() else header
    body = body.rstrip("\n") + "\n"
    lines = [f"- [{stamp}] human: {rule}" for rule in rules]
    store.inbox.write_text(body + "\n".join(lines) + "\n", encoding="utf-8")


# --- mission lookup ---------------------------------------------------------------
def _missions(root: Path) -> list[MissionStore]:
    """Every mission directory under ``root/YYYY-MM/`` (sorted, goal.md required)."""
    found: list[MissionStore] = []
    if not root.is_dir():
        return found
    for month_dir in sorted(p for p in root.iterdir() if p.is_dir() and p.name[:2].isdigit()):
        for mission_dir in sorted(month_dir.iterdir()):
            if mission_dir.is_dir() and (mission_dir / "goal.md").exists():
                found.append(MissionStore(mission_dir))
    return found


def _resolve_mission(ident: str, root: Path) -> MissionStore:
    ident = ident.strip()
    candidate = Path(ident).expanduser()
    if candidate.is_dir() and (candidate / "goal.md").exists():
        return MissionStore(candidate.resolve())
    missions = _missions(root)
    exact = [m for m in missions if m.root.name == ident or str(m.root) == ident]
    if len(exact) == 1:
        return exact[0]
    matches = [m for m in missions if ident in m.root.name]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        listing = "\n".join(f"  {m.root.name}" for m in matches)
        raise MissionCommandError(f"mission id {ident!r} is ambiguous — candidates:\n{listing}")
    raise MissionCommandError(
        f"no mission matches {ident!r} under {root} — see `/mission status` for the list"
    )


def _status_text(store: MissionStore) -> str:
    from hermes_cli.subcommands.mission import _spine_liveness

    state = store.load_state()
    record = spines.spine_record(store)
    spine = record.get("spine") if record else state.get("spine") or "none"
    liveness = _spine_liveness(store)
    flags = [f for f in ("SLEEP", "PAUSE") if store.has_flag(f)]
    lines = [
        f"mission:  {store.root}",
        f"status:   {status_url(store)}",
        f"spine:    {spine} ({liveness})",
        f"cycle:    {state['cycle']}  session: {state.get('executor_session')}",
        f"verdict:  last directive {state.get('last_directive')}",
        f"flags:    {', '.join(flags) if flags else 'none'}",
    ]
    if store.has_flag("PAUSE") and (store.run / "ESCALATION.md").exists():
        lines.append(
            f"ESCALATION waiting — read {store.run / 'ESCALATION.md'}, answer in INBOX.md"
        )
    log = store.run / "supervisor.log"
    if log.exists():
        recent = log.read_text(encoding="utf-8-sig").strip().splitlines()
        if recent:
            lines.append("recent:")
            lines.extend(f"  {line}" for line in recent[-3:])
    return "\n".join(lines)


def _list_text(root: Path) -> str:
    missions = _missions(root)
    if not missions:
        return f"no missions under {root} — start one with `/mission <goal text>`"
    lines = []
    for store in missions:
        state = store.load_state()
        flags = "".join(
            [
                "S" if store.has_flag("SLEEP") else "-",
                "P" if store.has_flag("PAUSE") else "-",
            ]
        )
        lines.append(f"{flags}  cycle {state['cycle']:<4} {store.root.name}  {store.root}")
    return "\n".join(lines)


# --- spine start ---------------------------------------------------------------
def _start_spine(store: MissionStore, spine: str, extra: list[str]) -> str:
    """Start the requested spine, falling back daemon -> tmux; refuse when none works."""
    order = [spine] + [s for s in SPINE_FALLBACK_ORDER if s != spine]
    errors: list[str] = []
    for candidate in order:
        try:
            if candidate == "systemd":
                unit = spines.start_systemd(store, extra)
                return f"{unit} (systemd, active, enabled at boot)"
            if candidate == "daemon":
                pid = spines.start_daemon(store, extra)
                return f"daemon pid {pid} (detached)"
            name = spines.start_tmux(store, extra)
            return f"tmux session {name} (attach: tmux attach -t {name})"
        except Exception as exc:  # health: allow BLE001 -- try the next spine; every failure is reported at the end
            errors.append(f"{candidate}: {exc}")
    raise MissionCommandError(
        "could not start any supervisor spine — " + "; ".join(errors)
    )


# --- forms -----------------------------------------------------------------------
def bootstrap(goal_text: str, *, profile: str | None = None, root: Path | None = None) -> str:
    text = goal_text.strip()
    if not text:
        raise MissionCommandError(USAGE)
    if len(text) < MIN_GOAL_CHARS:
        raise MissionCommandError(
            f"goal text is too short ({len(text)} chars; minimum {MIN_GOAL_CHARS}) — "
            "describe what the mission should achieve"
        )
    if len(text) > MAX_GOAL_CHARS:
        raise MissionCommandError(
            f"goal text is too long ({len(text)} chars; maximum {MAX_GOAL_CHARS})"
        )
    title = _title_from(text)
    slug = _slugify(title)
    store = MissionStore.init(slug, title, root=root)
    store.goal.write_text(_goal_markdown(title, text), encoding="utf-8")
    _seed_inbox(store, _standing_rules())
    store.set_tunables({"evaluator_profile": _evaluator_profile()})
    spine = _default_spine()
    store.set_session_config({"profile": profile or _active_profile(), "spine": spine})
    store.clear_flag("SLEEP")
    supervisor = _start_spine(store, spine, [])
    return "\n".join(
        [
            f"mission: {store.root}",
            f"status: {status_url(store)}",
            f"supervisor: {supervisor}",
            f"watch: tail -f {store.run / 'supervisor.log'}",
        ]
    )


def status(ident: str = "", *, root: Path | None = None) -> str:
    plans_root = root or default_plans_root()
    if not ident.strip():
        return _list_text(plans_root)
    return _status_text(_resolve_mission(ident, plans_root))


def sleep(ident: str = "", *, root: Path | None = None) -> str:
    from hermes_cli.subcommands.mission import _spine_liveness

    plans_root = root or default_plans_root()
    if ident.strip():
        store = _resolve_mission(ident, plans_root)
    else:
        live = [m for m in _missions(plans_root) if _spine_liveness(m) == "running"]
        if len(live) == 1:
            store = live[0]
        elif not live:
            raise MissionCommandError(
                f"no live mission under {plans_root} — pass an id: `/mission sleep <id>`"
            )
        else:
            listing = "\n".join(f"  {m.root.name}" for m in live)
            raise MissionCommandError(
                f"several live missions — pass an id: `/mission sleep <id>`:\n{listing}"
            )
    store.set_flag("SLEEP")
    return (
        "sleep flag set — the current cycle drains, then the supervisor exits: "
        f"{store.run / 'SLEEP'}"
    )


def run_slash(rest: str, *, profile: str | None = None, root: Path | None = None) -> str:
    """Dispatch ``/mission <rest>``; every surface calls this one function."""
    text = (rest or "").strip()
    if not text:
        return USAGE
    head, _, tail = text.partition(" ")
    verb = head.lower()
    if verb == "status":
        return status(tail, root=root)
    if verb == "sleep":
        return sleep(tail, root=root)
    return bootstrap(text, profile=profile, root=root)

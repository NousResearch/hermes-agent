"""Programmatic reviewer fan-out (kanban card t_1f2a243c).

When a card enters the review lane and the fan-out is enabled, the dispatcher
starts FOUR reviewer runs at the same time — Correctness, Test, Architect A,
Architect B — with no AI model deciding to start them. An instruction to fan
out can be skipped silently by a model, so the launch is code (Evan's ruling,
2026-12-01). Roles, profile names, skills and prompt files come from YAML
(``docs/reviewer-roles.yaml`` or the live ``kanban.reviewer_roles`` config),
never from Python and never inlined.

The sibling module :mod:`hermes_cli.review_auditor` (plain code, no model)
watches these launches, retries dead seats at 3/9/27 minutes, and gates the
decider run on four counted reports. This module owns the LAUNCH side:

- one fixed-format line per event, written to a per-board log the auditor
  parses with regular expressions — never free-form crash text:
  ``review_launch`` (shape owned by :mod:`hermes_cli.review_launch_log`),
  ``review_exit``, ``review_retry`` (WARNING), ``review_failed`` (ERROR);
- a concurrency cap of ``max_concurrent_reviews`` reviews in flight
  (2 by default → at most 8 seat processes, so half of gozer's 16 Flashnext
  slots stay free for workers);
- the review limit is SEPARATE from the ready-lane spawn budget: fan-out
  launches never consume it, and the ready lane never consumes the fan-out
  cap. Neither lane can starve the other.

Ships dark: ``kanban.review_fanout.enabled`` defaults to False (Evan,
2026-12-05: "I don't want to turn it on until the skills are in place.").
Turning it on in production is card t_49e9364f.
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional

from hermes_cli._startup_fast import project_root_str
from hermes_cli.review_launch_log import (
    LAUNCH_LINE_RE,
    format_launch_line,
    parse_launch_line,
    prompt_version_ref,
)

logger = logging.getLogger(__name__)

__all__ = [
    "FANOUT_LOG_NAME",
    "NON_SEAT_ROLES",
    "FanoutRound",
    "active_review_count",
    "append_fanout_line",
    "build_seat_argv",
    "build_seat_env",
    "compose_seat_prompt",
    "consider_review_row",
    "fanout_config",
    "fanout_enabled",
    "fanout_log_path",
    "kill_pid",
    "launch_review",
    "launch_seat",
    "load_roles",
    "no_go_tail",
    "parse_fanout_log",
    "pid_alive",
    "relaunch_seat",
    "reviewer_seats",
]

# Rows in the mapping that are not reviewer seats: the decider integrates the
# four reports (never a seat itself), the deployer runs after a go verdict.
# PM seats are deliberately absent from the mapping file entirely, so the
# fan-out can never launch one (guard documented in tests/skills/).
NON_SEAT_ROLES = frozenset({"decider", "deployer"})

FANOUT_LOG_NAME = "review_fanout.log"

DEFAULTS: dict[str, Any] = {
    # Ships dark (t_1f2a243c); enabling is card t_49e9364f.
    "enabled": False,
    "roles_file": "docs/reviewer-roles.yaml",
    # 2 reviews x 4 seats = 8 Flashnext requests; gozer serves 16 slots.
    "max_concurrent_reviews": 2,
    # A seat still running this long is killed (exit code -9) and retried.
    "seat_timeout_seconds": 3600,
    # Evan: "3 retries with a scaling factor of 3 so 3 minutes, 9, 27".
    "retry_attempts": 3,
    "retry_base_delay_seconds": 180,
    "retry_factor": 3,
    # Evan/Levi: build/review loop capped at 3 failed rounds, then escalate.
    "max_no_go_rounds": 3,
}

# Live seat handles by (task_id, role, attempt). The auditor polls these to
# observe exits; a process restart loses them and the auditor falls back to
# pid liveness (documented in review_auditor).
_live_procs: dict[tuple[str, str, int], subprocess.Popen] = {}


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def _kanban_cfg() -> dict:
    try:
        from hermes_cli.config import load_config
        cfg = load_config() or {}
        kanban = cfg.get("kanban")
        return kanban if isinstance(kanban, dict) else {}
    except Exception:  # health: allow BLE001 -- config unreadable must fall back to built-in defaults (dark)
        return {}


def fanout_config(kanban_cfg: Optional[dict] = None) -> dict:
    """Merge ``kanban.review_fanout`` over the built-in defaults."""
    src = _kanban_cfg() if kanban_cfg is None else kanban_cfg
    raw = src.get("review_fanout")
    merged = dict(DEFAULTS)
    if isinstance(raw, dict):
        merged.update(raw)
    return merged


def fanout_enabled(kanban_cfg: Optional[dict] = None) -> bool:
    return bool(fanout_config(kanban_cfg).get("enabled"))


def load_roles(kanban_cfg: Optional[dict] = None) -> dict[str, dict]:
    """Load the role mapping: live config ``kanban.reviewer_roles`` wins, else
    the git-managed ``roles_file``. Raises ``ValueError`` on a malformed row.

    Schema v2 (docs/reviewer-roles.yaml): every row has ``profile`` and
    ``prompt_file``; seat rows also carry ``skills``. No row may inline a
    ``prompt:`` key — prompts are git-managed files only.
    """
    src = _kanban_cfg() if kanban_cfg is None else kanban_cfg
    live = src.get("reviewer_roles")
    if isinstance(live, dict) and live:
        roles = live
    else:
        cfg = fanout_config(src)
        path = Path(project_root_str()) / str(cfg["roles_file"])
        # The repo ships no PyYAML (pyproject pins ruamel; hermes_yaml is the
        # safe loader wrapper). Use the shared lazy loader like agent_plugins.
        from agent.skill_utils import yaml_load
        doc = yaml_load(path.read_text(encoding="utf-8-sig")) or {}
        roles = doc.get("roles")
    if not isinstance(roles, dict) or not roles:
        raise ValueError("reviewer role mapping is missing or empty")
    out: dict[str, dict] = {}
    for name, row in roles.items():
        if not isinstance(name, str) or not isinstance(row, dict):
            raise ValueError(f"role row {name!r} is not a mapping")
        if "prompt" in row:
            raise ValueError(
                f"role {name!r} inlines a prompt; schema v2 requires prompt_file"
            )
        profile = row.get("profile")
        prompt_file = row.get("prompt_file")
        if not isinstance(profile, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", profile):
            raise ValueError(f"role {name!r} has an invalid profile name: {profile!r}")
        if not isinstance(prompt_file, str) or not prompt_file.strip():
            raise ValueError(f"role {name!r} has no prompt_file")
        skills = row.get("skills") or []
        if not isinstance(skills, list) or any(not isinstance(s, str) for s in skills):
            raise ValueError(f"role {name!r} has a malformed skills list")
        out[name] = {"profile": profile, "skills": list(skills), "prompt_file": prompt_file}
    return out


def reviewer_seats(roles: dict[str, dict]) -> list[tuple[str, dict]]:
    """Seat rows in mapping order; decider/deployer excluded (they are not
    review seats), anything else in the file is launched as a seat."""
    return [(name, row) for name, row in roles.items() if name not in NON_SEAT_ROLES]


# ---------------------------------------------------------------------------
# Fan-out log (the auditor's only regex surface)
# ---------------------------------------------------------------------------

def fanout_log_path(board: Optional[str] = None) -> Path:
    from hermes_cli import kanban_db as kb
    return kb.board_dir(board) / FANOUT_LOG_NAME


_EXIT_LINE_RE = re.compile(
    r"^review_exit task=(?P<task>\S+) role=(?P<role>\S+) attempt=(?P<attempt>\d+) "
    r"pid=(?P<pid>-?\d+) code=(?P<code>-?\d+) ts=(?P<ts>\d+)$"
)
_RETRY_LINE_RE = re.compile(
    r"^review_retry task=(?P<task>\S+) role=(?P<role>\S+) attempt=(?P<attempt>\d+) "
    r"delay_s=(?P<delay_s>\d+) reason=(?P<reason>crash|format|missing) ts=(?P<ts>\d+)$"
)
_FAILED_LINE_RE = re.compile(
    r"^review_failed task=(?P<task>\S+) role=(?P<role>\S+) attempts=(?P<attempts>\d+) "
    r"last_reason=(?P<last_reason>\S+) ts=(?P<ts>\d+)$"
)
_VERDICT_LINE_RE = re.compile(
    r"^review_verdict task=(?P<task>\S+) decision=(?P<decision>go|no-go) ts=(?P<ts>\d+)$"
)
_BLOCKED_LINE_RE = re.compile(
    r"^review_blocked task=(?P<task>\S+) no_go_rounds=(?P<no_go_rounds>\d+) ts=(?P<ts>\d+)$"
)


@dataclass
class FanoutRound:
    """One review round of one card: the launches between two terminal lines.

    A card re-entering review (after a no-go sends it back to the builder)
    starts a NEW round; the previous rounds stay in the log as history and
    feed the no-go round counter.
    """

    task_id: str
    round_start_ts: int = 0  # terminal ts that preceded this round's first launch
    # (role, attempt) -> {"pid", "profile", "prompt", "sha"}
    launches: dict[tuple[str, int], dict] = field(default_factory=dict)
    # (role, attempt) -> {"code", "pid", "ts"}
    exits: dict[tuple[str, int], dict] = field(default_factory=dict)
    # (role, attempt) -> {"delay_s", "reason", "ts"}
    retries: dict[tuple[str, int], dict] = field(default_factory=dict)
    # role -> {"attempts", "last_reason", "ts"}
    failures: dict[str, dict] = field(default_factory=dict)
    # (role, attempt) -> ts when the relaunch becomes due
    relaunch_due: dict[tuple[str, int], int] = field(default_factory=dict)
    verdict: Optional[dict] = None   # {"decision", "ts"}
    blocked: Optional[dict] = None   # {"no_go_rounds", "ts"}

    @property
    def terminal(self) -> bool:
        return self.verdict is not None or bool(self.failures) or self.blocked is not None

    def latest_attempt(self, role: str) -> int:
        return max((a for (r, a) in self.launches if r == role), default=0)


def parse_fanout_log(
    board: Optional[str] = None, *, path: Optional[Path] = None
) -> dict[str, list[FanoutRound]]:
    """Parse the per-board log into per-card ROUND lists (chronological).

    A launch line that follows a terminal line opens a new round, so comment
    attribution windows (``round_start_ts``) and the no-go round count never
    cross a terminal boundary.
    """
    log_path = path if path is not None else fanout_log_path(board)
    rounds: dict[str, list[FanoutRound]] = {}
    if not log_path.exists():
        return rounds

    def current(task: str) -> FanoutRound:
        hist = rounds.setdefault(task, [])
        if not hist or hist[-1].terminal:
            hist.append(FanoutRound(task))
        return hist[-1]

    last_terminal_ts: dict[str, int] = {}
    with open(log_path, "r", encoding="utf-8-sig") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            launch = parse_launch_line(line)
            if launch is not None:
                rnd = current(launch["task"])
                rnd.round_start_ts = last_terminal_ts.get(launch["task"], 0)
                rnd.launches[(launch["role"], int(launch["attempt"]))] = {
                    "pid": int(launch["pid"]), "profile": launch["profile"],
                    "prompt": launch["prompt"], "sha": launch["sha"],
                    "ts": int(launch["ts"]),
                }
                continue
            m = _EXIT_LINE_RE.match(line)
            if m:
                current(m["task"]).exits[(m["role"], int(m["attempt"]))] = {
                    "code": int(m["code"]), "pid": int(m["pid"]), "ts": int(m["ts"]),
                }
                continue
            m = _RETRY_LINE_RE.match(line)
            if m:
                rnd = current(m["task"])
                attempt = int(m["attempt"])
                rnd.retries[(m["role"], attempt)] = {
                    "delay_s": int(m["delay_s"]), "reason": m["reason"], "ts": int(m["ts"]),
                }
                rnd.relaunch_due[(m["role"], attempt)] = int(m["ts"]) + int(m["delay_s"])
                continue
            m = _FAILED_LINE_RE.match(line)
            if m:
                rnd = current(m["task"])
                rnd.failures[m["role"]] = {
                    "attempts": int(m["attempts"]), "last_reason": m["last_reason"],
                    "ts": int(m["ts"]),
                }
                last_terminal_ts[m["task"]] = int(m["ts"])
                continue
            m = _VERDICT_LINE_RE.match(line)
            if m:
                rnd = current(m["task"])
                rnd.verdict = {"decision": m["decision"], "ts": int(m["ts"])}
                last_terminal_ts[m["task"]] = int(m["ts"])
                continue
            m = _BLOCKED_LINE_RE.match(line)
            if m:
                rnd = current(m["task"])
                rnd.blocked = {"no_go_rounds": int(m["no_go_rounds"]), "ts": int(m["ts"])}
                last_terminal_ts[m["task"]] = int(m["ts"])
                continue
            # Unknown line: ignore (forward-compatible).
    return rounds


def active_round(history: list[FanoutRound]) -> Optional[FanoutRound]:
    """The in-flight round of a card, if any (the last round, unterminal)."""
    if history and not history[-1].terminal:
        return history[-1]
    return None


def active_review_count(rounds: dict[str, list[FanoutRound]]) -> int:
    """Reviews holding a slot: cards whose latest round is in flight."""
    return sum(1 for hist in rounds.values() if active_round(hist) is not None)


def no_go_tail(rounds: list[FanoutRound]) -> int:
    """Consecutive no-go verdict rounds at the tail (go or a block resets)."""
    tail = 0
    for rnd in rounds:
        if rnd.blocked is not None:
            tail = 0
        elif rnd.verdict is not None:
            tail = tail + 1 if rnd.verdict["decision"] == "no-go" else 0
    return tail


def append_fanout_line(board: Optional[str], line: str, *, level: int = logging.INFO) -> None:
    """Write one fixed-format line to the fan-out log AND the logger.

    The log file is the auditor's regex surface; the logger is the human/Loki
    surface. They always carry the same lines.
    """
    log_path = fanout_log_path(board)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")
    logger.log(level, line)


# ---------------------------------------------------------------------------
# Launching
# ---------------------------------------------------------------------------

_PROMPT_DIR_NAME = "review_prompts"
_SEAT_LOG_DIR_NAME = "review_logs"

_TRAILER = """
---
Fan-out launcher trailer (mechanical text, not prompt content).

Card: {task_id} (board: {board}). Code workspace: {workspace}.
Your profile is `{profile}`; sign your comment with `[{profile}]`.

Post EXACTLY ONE comment for this review, using the kanban_comment tool if it
is mounted, else the shell:

    hermes kanban comment {task_id} "<the full comment body>"

The comment author is recorded automatically from your profile; never pass
--author. Before posting, write the body to a file and prove it validates:

    python -m hermes_cli.review_format_check --author {profile} --body-file <file>

Post ONLY if that exits 0. A missing or malformed comment counts as a dead
review and your seat is relaunched.

Hard rules: read-only review (never modify the checkout); never run any other
kanban command (no claim/complete/block/request-review/request-changes/
reassign) — the fan-out launcher and the review auditor move card state.
""".strip()


def compose_seat_prompt(
    *, role: str, profile: str, prompt_relpath: str, task_id: str,
    board: Optional[str], workspace: str, attempt: int,
) -> Path:
    """Read the fixed prompt file, slot-fill ``{task_id}``, append the
    mechanical trailer, write the composed file. No model involvement: the
    only generation is a literal string substitution plus a constant footer.
    """
    repo = Path(project_root_str())
    template = (repo / prompt_relpath).read_text(encoding="utf-8-sig")
    body = template.replace("{task_id}", task_id)
    trailer = _TRAILER.format(
        task_id=task_id, profile=profile,
        board=board or "(default)", workspace=workspace or "(unavailable)",
    )
    from hermes_cli import kanban_db as kb
    out_dir = kb.board_dir(board) / _PROMPT_DIR_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{task_id}-{role}-a{attempt}.md"
    out.write_text(body.rstrip() + "\n\n" + trailer + "\n", encoding="utf-8")
    return out


def build_seat_argv(*, profile: str, skills: list[str], prompt_path: Path) -> list[str]:
    """A headless one-shot run of the seat profile on the composed prompt."""
    argv = [sys.executable, "-m", "hermes_cli.main", "-p", profile, "chat",
            "--cli", "--oneshot", "--query-file", str(prompt_path)]
    for skill in skills:
        argv += ["-s", skill]
    return argv


def build_seat_env(
    *, profile: str, task_id: str, board: Optional[str], workspace: str,
) -> dict[str, str]:
    """Seat environment, mirroring the dispatcher's worker-spawn recipe:
    profile-scoped config, secret scrub for routed homes, board pins so the
    seat can never see another board, TERMINAL_CWD pinned to the workspace."""
    from hermes_cli.profiles import normalize_profile_name, resolve_profile_env
    from agent.secret_scope import is_multiplex_active
    from tools.environments.local import _is_routed_home, build_subprocess_env
    from hermes_cli import kanban_db as kb

    profile_arg = normalize_profile_name(profile)
    try:
        profile_home = resolve_profile_env(profile_arg)
    except FileNotFoundError:
        profile_home = None
    routed = bool(profile_home) and _is_routed_home(profile_home)
    from hermes_cli.kanban_db_dispatch import _worker_profile_scope
    with (_worker_profile_scope(profile_home) if profile_home
          else contextlib.nullcontext()):
        env = build_subprocess_env(
            scrub_secrets=is_multiplex_active() or routed,
            inherit_profile_home=True,
        )
    from gateway.session_context import _VAR_MAP
    for key in _VAR_MAP:
        env.pop(key, None)
    if profile_home:
        env["HERMES_HOME"] = profile_home
    env["HERMES_KANBAN_TASK"] = task_id
    # Seats create their session through session.create (chat --cli --oneshot),
    # whose strict create validation admits only SURFACES labels; "kanban" is a
    # gateway-minted stored label there and killed every seat with invalid_params
    # (t_58084f5a). A seat IS a finite one-shot run: label it "oneshot".
    env["HERMES_SESSION_SOURCE"] = "oneshot"
    if workspace and os.path.isabs(workspace) and os.path.isdir(workspace):
        env["TERMINAL_CWD"] = workspace
    env["HERMES_KANBAN_DB"] = str(kb.kanban_db_path(board=board))
    env["HERMES_KANBAN_WORKSPACES_ROOT"] = str(kb.workspaces_root(board=board))
    env["HERMES_KANBAN_BOARD"] = kb._normalize_board_slug(board) or kb.get_current_board()
    # kanban CLI's comment author defaults to this, exactly like the mount's
    # kanban_comment tool: author == signed tag, enforced by the auditor.
    env["HERMES_PROFILE"] = profile_arg
    from agent.delegation_context import DELEGATED_CHILD_ENV_MARKER
    env.pop(DELEGATED_CHILD_ENV_MARKER, None)
    env.pop("HERMES_TUI", None)
    from cron.scheduler_worker_env import pin_hermes_tree_on_pythonpath
    env = pin_hermes_tree_on_pythonpath(env, Path(project_root_str()))
    from tools.process_registry import systemd_user_bus_env
    env = systemd_user_bus_env(env)
    return env


def _restart_safe_seat_argv(task_id: str, role: str, attempt: int, argv: list[str]) -> list[str]:
    """Seats must outlive a gateway restart (a restart mid-review must not
    burn a retry): same restart-safe scope as kanban workers."""
    from tools.process_registry import restart_safe_gateway_child_argv
    return restart_safe_gateway_child_argv(
        argv,
        unit_suffix=f"review-{task_id}-{role}-a{attempt}",
        require_restart_safe_scope=True,
        outlives_parent=True,
    ).argv


def launch_seat(
    *, task_id: str, role: str, seat: dict, board: Optional[str],
    workspace: str, attempt: int,
) -> dict:
    """Launch one seat and log its ``review_launch`` line.

    Returns the launch record (``pid``/``profile``/``prompt``/``sha``/``ts``)
    so in-tick callers — the auditor's retry path (t_1f2a243c MF4) — can
    register it without a log re-read. Raises on any failure BEFORE the launch
    line is written — an unlogged launch never happened, and an untraceable
    prompt version (``LookupError``) hard-stops the launch per
    :mod:`hermes_cli.review_launch_log`.
    """
    profile = seat["profile"]
    prompt_relpath = seat["prompt_file"]
    sha = prompt_version_ref(project_root_str(), prompt_relpath)
    prompt_path = compose_seat_prompt(
        role=role, profile=profile, prompt_relpath=prompt_relpath,
        task_id=task_id, board=board, workspace=workspace, attempt=attempt,
    )
    argv = build_seat_argv(profile=profile, skills=seat["skills"], prompt_path=prompt_path)
    env = build_seat_env(profile=profile, task_id=task_id, board=board, workspace=workspace)
    argv = _restart_safe_seat_argv(task_id, role, attempt, argv)
    from hermes_cli import kanban_db as kb
    log_dir = kb.board_dir(board) / _SEAT_LOG_DIR_NAME
    log_dir.mkdir(parents=True, exist_ok=True)
    seat_log = open(log_dir / f"{task_id}-{role}-a{attempt}.log", "ab")
    try:
        proc = subprocess.Popen(
            argv,
            cwd=workspace if workspace and os.path.isdir(workspace) else None,
            stdin=subprocess.DEVNULL,
            stdout=seat_log,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,  # detached-spawn: ok — restart-safe review seat, must survive the dispatcher
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
    except (OSError, ValueError):
        seat_log.close()
        raise
    # Intentionally NOT closing seat_log: the child keeps the inherited fd.
    _live_procs[(task_id, role, attempt)] = proc
    ts = int(time.time())
    append_fanout_line(board, format_launch_line(
        task=task_id, role=role, profile=profile, attempt=attempt,
        pid=proc.pid, prompt_relpath=prompt_relpath, prompt_sha=sha, ts=ts,
    ))
    return {"pid": proc.pid, "profile": profile, "prompt": prompt_relpath,
            "sha": sha, "ts": ts}


def launch_review(
    conn, row, board: Optional[str], *, cfg: Optional[dict] = None,
) -> int:
    """Launch all reviewer seats for one review-lane card.

    All-or-nothing: if any seat fails to start, already-started seats are
    killed, their launch lines are rolled back, and NOTHING is logged — the
    auditor never sees a half-started round and the next tick retries whole.
    """
    cfg = fanout_config() if cfg is None else cfg
    roles = load_roles()
    seats = reviewer_seats(roles)
    if not seats:
        raise ValueError("role mapping contains no reviewer seats")
    task_id = row["id"]
    workspace = (row["workspace_path"] or "") if "workspace_path" in row.keys() else ""
    launched: list[dict] = []
    for role, seat in seats:
        try:
            launched.append(launch_seat(
                task_id=task_id, role=role, seat=seat, board=board,
                workspace=workspace, attempt=1,
            ))
        except BaseException:
            for entry in launched:
                with contextlib.suppress(Exception):
                    kill_pid(entry["pid"])
            for key in [k for k in _live_procs if k[0] == task_id]:
                _live_procs.pop(key, None)
            _rollback_launches(board, task_id, len(launched))
            raise
    logger.info("review fan-out launched task=%s seats=%d", task_id, len(launched))
    return len(launched)


def _rollback_launches(board: Optional[str], task_id: str, count: int) -> None:
    """Drop the last ``count`` launch lines for this task.

    Only ever called immediately after our own launches within the same tick
    (append-only log, no interleaved writes), so erasing the task's trailing
    launch lines is exact. The rewrite is atomic (tmp + ``os.replace``): this
    runs from a BaseException handler, and a half-finished ``open("w")`` there
    would destroy the auditor's durable strike/backoff state while already
    unwinding (t_1f2a243c review round 1).
    """
    log_path = fanout_log_path(board)
    if not log_path.exists():
        return
    with open(log_path, "r", encoding="utf-8-sig") as fh:
        lines = fh.readlines()
    kept: list[str] = []
    removed = 0
    for line in reversed(lines):
        parsed = parse_launch_line(line)
        if parsed is not None and parsed["task"] == task_id and removed < count:
            removed += 1
            continue
        kept.append(line)
    tmp = log_path.with_name(log_path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.writelines(reversed(kept))
    os.replace(tmp, log_path)  # atomic rename: readers never see a partial log


def relaunch_seat(
    *, task_id: str, role: str, seat: dict, board: Optional[str],
    workspace: str, attempt: int,
) -> dict:
    """Relaunch one seat (auditor's retry path) or the decider (verdict gate)."""
    return launch_seat(
        task_id=task_id, role=role, seat=seat, board=board,
        workspace=workspace, attempt=attempt,
    )


# ---------------------------------------------------------------------------
# Review-lane entry point (called from dispatch_once)
# ---------------------------------------------------------------------------

def consider_review_row(
    conn, row, board: Optional[str], *, cfg: Optional[dict] = None,
    rounds: Optional[dict[str, list[FanoutRound]]] = None,
    dry_run: bool = False,
) -> bool:
    """One review-lane card, one tick: launch the fan-out when eligible.

    Eligible = no round in flight for this card AND fewer than
    ``max_concurrent_reviews`` reviews hold a slot. This path never consumes
    the ready-lane spawn budget (separate caps by construction). A card that
    previously ESCALATED (its last round ended review_blocked) is not
    re-launched automatically: the operator unblocks it, and the board then
    reopens a fresh round. Returns True when seats were launched (or, under
    ``dry_run``, when they WOULD be — the legacy ``--dry-run`` contract:
    report intent, start no process; t_1f2a243c MF3).
    """
    cfg = fanout_config() if cfg is None else cfg
    if not cfg.get("enabled"):
        return False  # defence in depth: the dispatcher gates too, never launch dark
    if rounds is None:
        rounds = parse_fanout_log(board)
    task_id = row["id"]
    hist = rounds.get(task_id) or []
    if active_round(hist) is not None:
        return False  # in flight: the auditor drives it forward, not us
    if hist and hist[-1].blocked is not None:
        # Escalated card that re-entered review without an operator unblock:
        # hold it, do not burn the round budget again silently.
        logger.warning(
            "review fan-out holding escalated card task=%s (last round blocked "
            "after %s no-go rounds; an operator unblock reopens a fresh round)",
            task_id, hist[-1].blocked["no_go_rounds"],
        )
        return False
    if active_review_count(rounds) >= int(cfg["max_concurrent_reviews"]):
        logger.info(
            "review fan-out queued task=%s (max_concurrent_reviews=%s in flight)",
            task_id, cfg["max_concurrent_reviews"],
        )
        return False
    if dry_run:  # t_1f2a243c MF3: --dry-run must not spawn reviewer processes
        logger.info("review fan-out dry-run: would launch task=%s (no processes started)", task_id)
        return True
    try:
        launch_review(conn, row, board, cfg=cfg)
        return True
    except Exception as exc:  # health: allow BLE001 -- fail-soft by contract: a launch failure must not take the dispatcher tick down
        # Infrastructure failure (prompt untraceable, scope unavailable,
        # spawn error): the card stays in review untouched and the next tick
        # retries. This is never charged to the card's failure budget.
        logger.error("review fan-out launch failed task=%s: %s", task_id, exc)
        return False


def pid_alive(pid: int) -> bool:
    if os.name == "nt":
        # os.kill(pid, 0) is not a no-op on Windows (sends CTRL_C_EVENT,
        # bpo-14484); ask psutil instead, lazily like the rest of hermes_cli.
        import psutil
        return bool(psutil.pid_exists(pid))
    try:
        os.kill(pid, 0)  # windows-footgun: ok -- POSIX-only branch (nt returns via psutil above)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def kill_pid(pid: int) -> None:
    """Best-effort SIGKILL of a seat process (auditor's timeout path)."""
    # SIGKILL has no Windows spelling; SIGTERM is the closest there.
    sig = getattr(signal, "SIGKILL", None) or signal.SIGTERM
    try:
        os.kill(pid, sig)
    except (ProcessLookupError, PermissionError):
        pass

"""Project preparation tasks: ``hooks.project_setup`` entries for explicit setup and opted-in new worktrees.

A task is a user-configured command (never one read from the repository) that prepares a checkout
for work: install dependencies, generate files, seed a database. Tasks never run inside an agent turn
and never make a model call; the setup command selects them by phase and project identity, runs
them once in order, and reports a machine-readable status. A task runs only while its consent is
current: the ``(project_setup, command)`` allowlist entry exists AND the script's content hash
matches the one recorded at approval, so an edited script asks again. One failure stops the run and
the result is never ``ready``.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

from agent import shell_hooks
from agent.session_worktrees import _git_dir, git_toplevel

EVENT = "project_setup"
DEFAULT_PHASE = "init"
DEFAULT_TIMEOUT_SECONDS = 300
MAX_TIMEOUT_SECONDS = 3600


@dataclass(frozen=True)
class SetupTask:
    command: str
    phase: str = DEFAULT_PHASE
    project: Optional[str] = None  # resolved project root this task is bound to; None = any project
    timeout: int = DEFAULT_TIMEOUT_SECONDS

    def as_spec(self) -> shell_hooks.ShellHookSpec:
        return shell_hooks.ShellHookSpec(event=EVENT, command=self.command, timeout=self.timeout)


def _resolve_dir(path: str) -> str:
    return str(Path(os.path.expanduser(path)).resolve())


def project_root(path: str) -> str:
    """The project identity: the checkout (main or linked worktree) containing ``path``, else the
    directory itself."""
    start = _resolve_dir(path)
    return git_toplevel(start) or start


def _clamped_timeout(raw: Any) -> int:
    try:
        timeout = int(raw if raw is not None else DEFAULT_TIMEOUT_SECONDS)
    except (TypeError, ValueError):
        shell_hooks.logger.warning("hooks.project_setup timeout %r is not an int; using %ds", raw, DEFAULT_TIMEOUT_SECONDS)
        return DEFAULT_TIMEOUT_SECONDS
    return min(max(timeout, 1), MAX_TIMEOUT_SECONDS)


def _parse_entry(index: int, raw: Any) -> Optional[SetupTask]:
    command = raw.get("command") if isinstance(raw, dict) else None
    if not isinstance(command, str) or not command.strip():
        shell_hooks.logger.warning("hooks.project_setup[%d] needs a non-empty 'command'; skipped", index)
        return None
    phase = raw.get("phase") or DEFAULT_PHASE
    project = raw.get("project")
    if "project" in raw and (not isinstance(project, str) or not project.strip()):
        shell_hooks.logger.warning("hooks.project_setup[%d] needs a valid project path; skipped", index)
        return None
    return SetupTask(command=command.strip(), phase=str(phase).strip(),
                     project=_resolve_dir(project) if isinstance(project, str) and project.strip() else None,
                     timeout=_clamped_timeout(raw.get("timeout")))


def configured_tasks(cfg: Optional[dict[str, Any]]) -> list[SetupTask]:
    """Every well-formed ``hooks.project_setup`` entry of the user's config, in config order."""
    from utils import env_var_enabled
    if env_var_enabled("HERMES_SAFE_MODE"):
        return []
    hooks_cfg = cfg.get("hooks") if isinstance(cfg, dict) else None
    entries = hooks_cfg.get(EVENT) if isinstance(hooks_cfg, dict) else None
    if not isinstance(entries, list):
        return []
    return [task for i, raw in enumerate(entries) if (task := _parse_entry(i, raw)) is not None]


def _registered_common_dir(checkout: Path) -> Path:
    git_dir = _git_dir(str(checkout)).resolve()
    if (checkout / ".git").is_dir():
        return git_dir
    common = (git_dir / (git_dir / "commondir").read_text(encoding="utf-8-sig").strip()).resolve()
    back = Path((git_dir / "gitdir").read_text(encoding="utf-8-sig").strip())
    if git_dir.parent != common / "worktrees" or (git_dir / back).resolve() != checkout / ".git":
        raise ValueError("unregistered worktree")
    return common


def registered_lane_root(lane: str, repo_root: str | None = None) -> str:
    """``lane`` itself (resolved) when it is an existing, registered linked worktree; else ``ValueError``.

    Never walks up to a parent checkout, so a deleted lane or a subdirectory is refused rather than
    resolved to the repository. Registration means the lane's ``.git`` file points at
    ``<common>/worktrees/<id>`` whose ``gitdir`` backlink names this exact checkout, so a copied
    ``.git`` pointer is refused too. With ``repo_root``, that checkout must share the lane's common
    git dir."""
    target = Path(_resolve_dir(lane))
    if not (target / ".git").is_file():
        raise ValueError(f"not an existing linked worktree: {target}")
    try:
        common = _registered_common_dir(target)
        same_repo = repo_root is None or _registered_common_dir(Path(_resolve_dir(repo_root))) == common
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"not a registered worktree: {target} ({exc})") from exc
    if not same_repo:
        raise ValueError(f"{target} is not a worktree of {repo_root}")
    return str(target)


def select_tasks(tasks: list[SetupTask], *, phase: str, root: str) -> list[SetupTask]:
    roots = {None, root}
    lane = Path(_resolve_dir(root))
    # A retry from a linked checkout must select the same repo-bound tasks as creation, which binds
    # a lane at <checkout>/.worktrees/<name> to <checkout>; only a registered lane of it inherits them.
    if phase == LANE_PHASE and lane.parent.name == ".worktrees":
        repo = str(lane.parent.parent)
        try:
            registered_lane_root(root, repo)
            roots.add(repo)
        except ValueError:
            pass  # Never inherit repo-scoped setup from a copied pointer or unreadable metadata.
    return [t for t in tasks if t.phase == phase and t.project in roots]


def consent_state(task: SetupTask, *, root: Optional[str] = None) -> str:
    """Report approval, missing consent, script drift or an unverifiable script operand."""
    if not shell_hooks.script_identity_verifiable(task.command, cwd=root):
        return "unverifiable"
    entry = shell_hooks.allowlist_entry_for(EVENT, task.command)
    if not entry:
        return "needs_consent"
    return "approved" if entry.get("script_sha256_at_approval") == shell_hooks.script_sha256(task.command, cwd=root) else "changed"


def renew_consent(task: SetupTask, *, root: str, accept: bool, interactive: bool) -> bool:
    """Ask (TTY) or apply an explicit opt-in for one task; records the current script hash."""
    if not (accept or interactive):
        return False
    return shell_hooks._prompt_and_record(EVENT, task.command, accept_hooks=accept, cwd=root)


def run_task(task: SetupTask, *, root: str, phase: str) -> dict[str, Any]:
    """Run one task in ``root`` with the shell-hook wire payload; returns a status row."""
    payload = shell_hooks._payload_fields({"phase": phase, "project_root": root})
    payload["cwd"] = root
    stdin_json = json.dumps({"hook_event_name": EVENT, **payload}, ensure_ascii=False, default=str)
    r = shell_hooks._spawn(task.as_spec(), stdin_json, cwd=root)
    if r["error"]:
        status = "error"
    elif r["timed_out"]:
        status = "timed_out"
    else:
        status = "ok" if r["returncode"] == 0 else "failed"
    return {"command": task.command, "status": status, "returncode": r["returncode"],
            "elapsed_seconds": r["elapsed_seconds"], "timeout": task.timeout, "error": r["error"],
            "stdout": r["stdout"][-2000:], "stderr": r["stderr"][-2000:]}


def run_setup(tasks: list[SetupTask], *, root: str, phase: str, accept: bool, interactive: bool) -> dict[str, Any]:
    """Run the selected tasks in order; stop at the first that is not consented or does not succeed.

    ``status`` is ``ready`` only when every selected task ran and exited 0; ``no_tasks`` when none
    were selected; otherwise ``needs_consent`` or ``failed``. Tasks after the stop are ``skipped``.
    """
    rows: list[dict[str, Any]] = []
    overall = "ready" if tasks else "no_tasks"
    for task in tasks:
        if overall != "ready":
            rows.append({"command": task.command, "status": "skipped"})
            continue
        consent = consent_state(task, root=root)
        if consent == "unverifiable":
            rows.append({"command": task.command, "status": "error",
                         "error": "cannot verify setup script; check the interpreter arguments and file in this checkout"})
            overall = "failed"
            continue
        if consent != "approved" and not renew_consent(task, root=root, accept=accept, interactive=interactive):
            rows.append({"command": task.command, "status": consent})
            overall = "needs_consent"
            continue
        try:
            row = run_task(task, root=root, phase=phase)
        except KeyboardInterrupt:
            if phase != LANE_PHASE:
                raise
            rows.append({"command": task.command, "status": "cancelled"})
            overall = "cancelled"
            continue
        rows.append(row)
        if row["status"] != "ok":
            overall = "failed"
    return {"status": overall, "phase": phase, "project_root": root, "tasks": rows}


LANE_PHASE = "worktree"


def _lane_log(report: dict[str, Any]) -> None:
    """Append the lane's setup outcome (exit codes only, no output) to ``logs/lane_setup.jsonl``."""
    from datetime import UTC, datetime
    from hermes_constants import get_hermes_home
    row = {"at": datetime.now(UTC).isoformat(timespec="seconds"), "lane": report["project_root"],
           "status": report["status"],
           "tasks": [{k: t.get(k) for k in ("command", "status", "returncode")} for t in report["tasks"]]}
    try:
        path = get_hermes_home() / "logs" / "lane_setup.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    except OSError:
        shell_hooks.logger.debug("lane setup log write failed", exc_info=True)


def lane_tasks(cfg: Optional[dict[str, Any]], *, lane: str, repo_root: str) -> list[SetupTask]:
    """The user's ``phase: worktree`` tasks that apply to this lane (unbound, or bound to it or its repo)."""
    lane_root, repo = _resolve_dir(lane), _resolve_dir(repo_root)
    return [t for t in configured_tasks(cfg) if t.phase == LANE_PHASE and t.project in (None, lane_root, repo)]


def lane_plan_id(tasks: list[SetupTask], repo_root: str) -> str:
    """Bind the ordered task selection, including duplicates, to this profile and checkout.

    The new lane does not exist at preview time. Recompute with its actual bindings before
    running anything. Script consent is independently checked at execution, not granted here.
    """
    from hermes_constants import get_hermes_home
    identity = [str(get_hermes_home().resolve()), _resolve_dir(repo_root), [asdict(t) for t in tasks]]
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def bootstrap_lane(cfg: Optional[dict[str, Any]], *, lane: str, repo_root: str) -> Optional[dict[str, Any]]:
    """Run the user's ``phase: worktree`` setup tasks in a freshly created lane; None when none apply.

    Opt-in: only tasks the user declared in config (unbound, or bound to this repository or lane)
    run, and only while their recorded consent is current. Never prompts (lane creation may run
    off the main thread), so an unapproved or edited script is reported, not run. A failure,
    a missing consent or Ctrl+C leaves the lane in place and the report not ``ready``.
    """
    lane_root = _resolve_dir(lane)
    tasks = lane_tasks(cfg, lane=lane, repo_root=repo_root)
    return run_lane_tasks(cfg, tasks, lane_root)


def run_lane_tasks(cfg: Optional[dict[str, Any]], tasks: list[SetupTask], lane_root: str) -> Optional[dict[str, Any]]:
    """Execute exactly the selected tasks without reading the configuration or selecting again."""
    if not tasks:
        return None
    accept = shell_hooks._resolve_effective_accept(cfg or {}, False)
    report = run_setup(tasks, root=lane_root, phase=LANE_PHASE, accept=accept, interactive=False)
    _lane_log(report)
    return report


def plan(tasks: list[SetupTask], *, root: str, phase: str) -> dict[str, Any]:
    """What ``run_setup`` would do, without running or approving anything."""
    rows = [{"command": t.command, "consent": consent_state(t, root=root), "timeout": t.timeout,
             "project": t.project} for t in tasks]
    return {"status": "plan", "phase": phase, "project_root": root, "tasks": rows}

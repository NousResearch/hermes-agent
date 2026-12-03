"""After ``hermes update``: move this home's old ``hermes dashboard`` / ``hermes serve`` backend to the
gateway by itself when the move's own plan is clean, else print why not.

Reached only from :func:`hermes_cli.update_backend_notice.print_old_backend_notice`, after the update saw an
old backend and the notice found one for this home (so an update without one runs nothing new). Older
releases' update tails import that function from the NEW tree after the checkout moves, so the first update to
this code already moves the backend.

The decision is the engine's: this module runs the updated tree's own ``hermes gateway migrate --backends
--apply --dry-run --json`` (the plan, with every refusal the apply path adds) as a child, and applies only a
plan with no blocker and nothing in ``unsupported``, through ``--apply --yes --expect TOKEN`` (the engine plans
again under its run lock and refuses if the backend changed). It never passes ``--force-interrupt``: a running
chat turn, or activity that cannot be read, leaves the backend where it is. Which hosts move automatically is
the plan's call (manual steps are ``unsupported``), never special-cased here. A child process also keeps the
updater's interpreter, which may hold modules from before the checkout moved, out of the migration.

It does not retry on its own after an earlier move of this home was rolled back, failed, or undone with
``--restore``, and ``gateway.auto_old_backend_migration: false`` on the default profile opts out. Every failure is
reported and swallowed: a committed update never fails here.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

#: ``gateway.<key>`` on the default profile: false keeps ``hermes update`` from moving a backend by itself.
OPT_OUT_KEY = "auto_old_backend_migration"
_DRY_RUN_ARGS = ("gateway", "migrate", "--backends", "--apply", "--dry-run", "--json")
_APPLY_ARGS = ("gateway", "migrate", "--backends", "--apply", "--yes")
#: The dry run only reads (ps, systemctl show, one HTTP status probe of the old backend).
DRY_RUN_TIMEOUT_SECONDS = 120.0
#: The engine's own waits are bounded (verify 300 s, hand-off 240 s, rollback 60 s). Past this the run is
#: left alone, never killed: a migration stopped half-way is exactly what its manifest guards against.
APPLY_WAIT_SECONDS = 900.0
#: Follow-ups that mean the update did not finish on the new code (``update_receipt.TAIL_FOLLOWUPS`` plus the
#: fleet restart), for callers from older releases that pass no ``update_complete``.
_UNFINISHED_FOLLOWUPS = frozenset({"dependencies", "launchers", "build", "maintenance", "profile_sync",
                                   "config_migration", "completion", "gateway_restart"})
_EARLIER = {
    "rolled_back": "an earlier move of this profile failed and was rolled back",
    "failed": "an earlier move of this profile failed and its rollback did not finish",
    "restored": "this profile was moved back to the old backend with --restore",
}


def _hermes(home: Path) -> str:
    from hermes_cli.gateway_migrate_backends_plan import hermes_command
    return hermes_command(str(home), powershell=os.name == "nt")


def apply_command(home: Path) -> str:
    return f"{_hermes(home)} gateway migrate --backends --apply"


def status_command(home: Path) -> str:
    return f"{_hermes(home)} gateway migrate --backends --status"


def opted_out(default_home: Path) -> bool:
    """``gateway.auto_old_backend_migration: false`` in the DEFAULT profile's effective config (the managed overlay
    wins, a YAML string ``"false"`` is false). Absent or unreadable as a bool: not opted out."""
    from hermes_cli.config import load_config_readonly
    from hermes_cli.gateway_migrate import _home_env
    with _home_env(default_home):
        section = load_config_readonly().get("gateway")
    value = section.get(OPT_OUT_KEY, True) if isinstance(section, dict) else True
    if isinstance(value, str):
        return value.strip().lower() in {"false", "0", "no", "off"}
    return value is False or value == 0


def earlier_record(home: Path) -> Optional[tuple[str, str]]:
    """``(reason, command)`` when this home's migration record rules out a move by ``hermes update``, else None.
    The engine's own states: ``running`` (in progress or interrupted), ``done``, ``rolled_back``, ``failed``,
    ``restored``; a record that cannot be read may be a run stopped half-way."""
    from hermes_cli.backend_migration_marker import MANIFEST_NAME
    path = Path(home) / MANIFEST_NAME
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        return f"its migration record {path} cannot be read", status_command(home)
    state = data.get("state") if isinstance(data, dict) else None
    if state in _EARLIER:
        return f"{_EARLIER[state]}, so `hermes update` does not try again by itself", apply_command(home)
    if state == "running":
        return "a backend migration of this profile is running or was interrupted", status_command(home)
    if state == "done":
        return ("this profile was already moved once and an old backend serves it again",
                status_command(home))
    return f"its migration record {path} has an unrecognized state", status_command(home)


def update_finished(restart, update_complete: Optional[bool]) -> bool:
    """Is the fleet healthy on the new code? ``update_complete`` from this release's tail; for an older
    release's tail (None), no owed restart and no unfinished follow-up on this update's receipt."""
    if getattr(restart, "incomplete", True):
        return False
    if update_complete is not None:
        return bool(update_complete)
    from hermes_cli.update_receipt import read_latest_receipt
    receipt = read_latest_receipt() or {}
    followups = receipt.get("followups") or []
    return not any(isinstance(f, dict) and f.get("step") in _UNFINISHED_FOLLOWUPS for f in followups)


def _command(home: Path, args) -> list[str]:
    from hermes_cli._launchers import runtime_command
    from hermes_cli.config import get_project_root
    return runtime_command(get_project_root(), list(args), home=home)


def _child_env(home: Path) -> dict:
    env = dict(os.environ)
    env["HERMES_HOME"] = str(home)
    return env


def _parse(stdout: str) -> Optional[dict]:
    """The dry run's JSON object (anything the CLI printed before it is skipped)."""
    text = stdout.strip()
    for start in [0] + [i + 1 for i, ch in enumerate(text) if ch == "\n"]:
        if text[start:start + 1] == "{":
            try:
                data = json.loads(text[start:])
            except ValueError:
                continue
            return data if isinstance(data, dict) else None
    return None


def dry_run(home: Path) -> tuple[Optional[dict], str]:
    """The engine's plan as JSON, or ``(None, why)``."""
    try:
        res = subprocess.run(_command(home, _DRY_RUN_ARGS), stdin=subprocess.DEVNULL, capture_output=True,
                             text=True, encoding="utf-8", errors="replace", timeout=DRY_RUN_TIMEOUT_SECONDS,
                             env=_child_env(home), check=False)
    except subprocess.TimeoutExpired:
        return None, f"the dry run did not finish within {int(DRY_RUN_TIMEOUT_SECONDS)} s"
    except OSError as exc:
        return None, f"the dry run could not start ({exc})"
    data = _parse(res.stdout)
    if data is None:
        return None, f"the dry run printed no plan (exit {res.returncode})"
    return data, ""


def plan_refusal(data: dict, home: Path) -> Optional[tuple[str, Optional[str]]]:
    """``(reason, command or None)`` when the dry run's plan may not be applied automatically, else None.
    ``("", None)`` means there is nothing to move."""
    if data.get("already_migrated") or data.get("unfinished_run") or data.get("error"):
        message = data.get("message") or data.get("error") or "the migration refused"
        return f"{message.rstrip('.')}", status_command(home)
    plan = data.get("plan")
    if not isinstance(plan, dict):
        return "the dry run printed no plan", None
    if plan.get("nothing_to_do"):
        return "", None
    if plan.get("blockers"):
        blockers = [str(b) for b in plan["blockers"]]
        more = f" (and {len(blockers) - 1} more; the dry run lists them)" if len(blockers) > 1 else ""
        return f"{blockers[0].rstrip('.')}{more}", apply_command(home)
    if plan.get("unsupported"):
        why = " ".join(str(u.get("instructions") or "") for u in plan["unsupported"] if isinstance(u, dict)).strip()
        return ("this backend is moved by hand, not by `hermes update`" + (f": {why.rstrip('.')}" if why else "")
                + ". The dry run named above lists the steps"), None
    if not data.get("expect_token") or not plan.get("steps"):
        return "the plan names no backend to move", None
    return None


def _apply(home: Path, token: str) -> Optional[int]:
    """Run the move with its output on this terminal; its exit code, or None when still running at the deadline."""
    proc = subprocess.Popen([*_command(home, _APPLY_ARGS), "--expect", token], stdin=subprocess.DEVNULL,
                            env=_child_env(home))
    try:
        return proc.wait(timeout=APPLY_WAIT_SECONDS)
    except subprocess.TimeoutExpired:
        return None


_APPLY_OUTCOME = {
    4: "Not moved: the move failed and was rolled back, so the old backend serves its address again. "
       "`hermes update` does not try again by itself; the lines above say why.",
    5: "Not moved: the move failed and its rollback did not finish. Do the steps above.",
    3: "Not moved: the migration refused when it checked again; nothing changed.",
    8: "Not moved: the old backend changed while the update checked it; nothing changed.",
}


def _not_moved(notice: str, reason: str, command: Optional[str]) -> None:
    print(f"\n{notice}")
    if reason:
        print(f"  Not moved automatically: {reason}.")
    if command:
        print(f"  To move it yourself: {command}")


def move_or_explain(home: Path, notice: str, restart, *, update_complete: Optional[bool]) -> None:
    """Move the old backend of *home* when the update finished and nothing rules the move out; otherwise print
    *notice* (the update's old-backend paragraph) with why it was not moved."""
    from hermes_constants import get_default_hermes_root
    if restart is None:  # not an update's tail: the notice alone, as before
        print(f"\n{notice}")
        return
    if not update_finished(restart, update_complete):
        return _not_moved(notice, "the update did not finish on the new code (see the follow-ups above); the "
                                  "next `hermes update` tries again", apply_command(home))
    if opted_out(get_default_hermes_root()):
        return _not_moved(notice, f"gateway.{OPT_OUT_KEY} is false on the default profile", apply_command(home))
    if (earlier := earlier_record(home)) is not None:
        return _not_moved(notice, *earlier)
    data, why = dry_run(home)
    if data is None:
        return _not_moved(notice, why, None)
    if (refusal := plan_refusal(data, home)) is not None:
        if refusal[0] == "":
            print(f"\n{notice}")
            return None
        return _not_moved(notice, *refusal)
    old = (data.get("plan") or {}).get("old_address") or "its address"
    print(f"\n→ Moving the old backend on {old} to the gateway (set gateway.{OPT_OUT_KEY}: false on the default "
          f"profile to keep `hermes update` from doing this)...")
    code = _apply(home, str(data["expect_token"]))
    if code == 0:
        return None
    if code is None:
        print(f"  ⚠ The move is still running after {int(APPLY_WAIT_SECONDS)} s; it was left to finish. "
              f"Check it with: {status_command(home)}")
        return None
    print(f"  {_APPLY_OUTCOME.get(code, f'Not moved: the migration exited {code}.')} Status: {status_command(home)}")
    return None

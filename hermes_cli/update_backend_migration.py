"""After ``hermes update``: move an old ``hermes dashboard`` / ``hermes serve`` backend to the gateway by itself
when the move's own plan is clean, else print why not.

Reached only from :func:`hermes_cli.update_backend_notice.print_old_backend_notice`, after the update saw an
old backend (so an update without one runs nothing new), and after the tail's multiplex fold
(``gateway_migrate.maybe_auto_migrate_after_update``), so each plan is built against the gateways the fold
left. An update finishes in a fresh interpreter started from the NEW tree (``update_completion.run_completion``
in every release since v0.22.0), so the first update to this code already runs this step.

The decision is the engine's: this module runs the updated tree's own ``hermes gateway migrate --backends
--apply --dry-run --json`` (the plan, with every refusal the apply path adds) as a child for each profile whose
backend the update saw, and moves only a plan with no blocker and nothing in ``unsupported``, through ``--apply
--yes --detach --expect TOKEN``: the engine plans again under its run lock (and refuses if the backend changed)
in a background run of its own, outside the updater's process group and service unit, so whoever started the
update (a terminal, Desktop's updater, the gateway's ``/update``, the dashboard's button) can stop waiting
without stopping it. It never passes ``--force-interrupt``: a running chat turn, or activity that cannot be
read, leaves the backend where it is. Which hosts move automatically is the plan's call (manual steps are
``unsupported``), never special-cased here.

The whole step has one wall-clock budget (:data:`BUDGET_SECONDS`). Past it the move, if started, keeps running
in the background and is reported as such; nothing is killed. Each profile's outcome is written to
``logs/backend-migration-update.json`` in its home. A move that did not happen because time ran out is tried
again by the next update that reaches this step (one that ends earlier, such as a same-code update whose
restart is skipped, does not, so each such line names the command); one that was rolled back, failed, or
undone with ``--restore`` is not (the engine's ``backend_migration.json`` remembers those). ``gateway.auto_old_backend_migration: false`` on the default
profile opts out — replacing an already-installed ``serve``/``dashboard`` background service during
``hermes update`` is a 1-for-1 service swap governed by ``gateway.auto_old_backend_migration``, not by
fresh-install ``gateway.service_install_choice: decline`` (which governs first-time service installation in
``gateway_setup_service``). An agent Hermes Cloud runs (``hosting.hosted_by_nous_cloud``) is never touched: its
Portal uses the dashboard. Every failure is reported and swallowed: a committed update never fails here.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import time
from pathlib import Path
from time import time as _wall_time
from typing import Optional

logger = logging.getLogger(__name__)

#: ``gateway.<key>`` on the default profile: false keeps ``hermes update`` from moving a backend by itself.
OPT_OUT_KEY = "auto_old_backend_migration"
#: Wall-clock budget for the whole step, all profiles together. Callers that wait on ``hermes update`` with no
#: person at a terminal: the gateway's ``/update`` watcher gives the whole update 1800 s; Desktop's updater
#: scripts, the bootstrap installer and the dashboard's Update button wait with no limit while a person watches
#: a progress view. The engine's own waits (verify 300 s, hand-off 240 s, rollback 60 s) can be longer: a move
#: still running at the budget keeps running in the background and is reported as such.
BUDGET_SECONDS = 360.0
_DRY_RUN_TIMEOUT_SECONDS = 120.0
_START_TIMEOUT_SECONDS = 90.0  # the detached start waits up to 60 s for the run lock's acknowledgement
_STATUS_TIMEOUT_SECONDS = 30.0
_POLL_SECONDS = 3.0
# The update's own cleanup restarts a backend it stopped just before this step, and that backend needs some
# seconds to answer again: its dry run then names only the health check. Wait this long for it.
_STARTING_WAIT_SECONDS = 90.0
_STARTING_BLOCKER = "does not return a usable GET /api/health response"
# The engine's status for a run whose process is gone (``status_payload_from``): the state stays ``running``.
_INTERRUPTED = "interrupted: the next run rolls it back"
RECORD_NAME = "backend-migration-update.json"
_DRY_RUN_ARGS = ("gateway", "migrate", "--backends", "--apply", "--dry-run", "--json")
_APPLY_ARGS = ("gateway", "migrate", "--backends", "--apply", "--yes", "--detach", "--json")
_STATUS_ARGS = ("gateway", "migrate", "--backends", "--status", "--json")
_EARLIER = {
    "rolled_back": "an earlier move of this profile failed and was rolled back",
    "failed": "an earlier move of this profile failed and its rollback did not finish",
    "restored": "this profile was moved back to the old backend with --restore",
}


class Budget:
    def __init__(self, seconds: float):
        self.deadline = time.monotonic() + seconds

    def left(self) -> float:
        return max(0.0, self.deadline - time.monotonic())


def _hermes(home: Path) -> str:
    from hermes_cli.gateway_migrate_backends_plan import hermes_command
    return hermes_command(str(home), powershell=os.name == "nt")


def apply_command(home: Path) -> str:
    return f"{_hermes(home)} gateway migrate --backends --apply"


def status_command(home: Path) -> str:
    return f"{_hermes(home)} gateway migrate --backends --status"


def opted_out(default_home: Path) -> bool:
    """``gateway.auto_old_backend_migration: false`` in the DEFAULT profile's effective config (the managed
    overlay wins, a YAML string ``"false"`` is false). Absent or not a false value: not opted out.

    Fresh-install ``gateway.service_install_choice: decline`` is intentionally ignored here: migrating an
    already-installed ``serve``/``dashboard`` background service during ``hermes update`` is a 1-for-1 service
    swap governed by ``gateway.auto_old_backend_migration``, not a fresh login-service install."""
    from hermes_cli.config import load_config_readonly
    from hermes_cli.gateway_migrate import _home_env
    with _home_env(default_home):
        section = load_config_readonly().get("gateway")
    # Deliberately read only OPT_OUT_KEY (not gateway.service_install_choice).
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
        return "this profile was already moved once and an old backend serves it again", status_command(home)
    return f"its migration record {path} has an unrecognized state", status_command(home)


def update_finished(restart, update_complete: Optional[bool]) -> bool:
    """Move only after an update that finished with no follow-up, read from the update's own receipt (finalized
    before this step on every path). A missing or unreadable receipt, a run that is not a success, an incomplete
    restart, a ``False`` completion: not finished."""
    if update_complete is False:
        return False
    from hermes_cli.update_receipt import read_latest_receipt
    receipt = read_latest_receipt()
    if not isinstance(receipt, dict) or receipt.get("outcome") != "success":
        return False
    return not receipt.get("followups") and not getattr(restart, "incomplete", True)


def _target(home: Path) -> tuple[str, tuple[str, ...]]:
    """``(HERMES_HOME, profile args)`` that make a child act on *home* and nothing else, the way the plan's
    printed steps do (``gateway_migrate_backends_plan.hermes_command``): a profile is named with ``-p NAME``
    under its own root, since ``HERMES_HOME`` set to the root alone follows a sticky ``hermes profile use``
    choice; a home that is no profile is pinned by ``HERMES_HOME`` alone."""
    from hermes_cli.gateway_migrate_backends_plan import _profile_root
    from hermes_constants import profile_name_for_home
    name = profile_name_for_home(str(home))
    root = _profile_root(str(home), name) if name else None
    if not name or root is None:
        return str(home), ()
    return str(root), ("-p", name)


def _command(home: Path, args) -> list[str]:
    from hermes_cli._launchers import runtime_command
    from hermes_cli.config import get_project_root
    root, profile = _target(home)
    args = list(args)
    if args[:1] in (["-p"], ["--profile"]):  # the caller named the profile already
        profile = ()
    return runtime_command(get_project_root(), [*profile, *args], home=root)


def _child_env(home: Path) -> dict:
    from terminal_backends.local import strip_launch_profile_env
    env = dict(os.environ)  # health: allow PS-P05 -- `hermes -p` loads the target's .env; another profile's is stripped
    strip_launch_profile_env(env, home)  # this process loaded its own profile's .env: no-op when home is that profile
    env["HERMES_HOME"] = _target(home)[0]
    return env


def _parse(stdout: str) -> Optional[dict]:
    """The child's JSON object (anything the CLI printed before it is skipped)."""
    text = stdout.strip()
    for start in [0] + [i + 1 for i, ch in enumerate(text) if ch == "\n"]:
        if text[start:start + 1] == "{":
            try:
                data = json.loads(text[start:])
            except ValueError:
                continue
            return data if isinstance(data, dict) else None
    return None


def _run_json(home: Path, args, timeout: float, what: str) -> tuple[Optional[dict], str]:
    if timeout <= 0:
        return None, f"the update's time for this step ran out before {what}"
    try:
        res = subprocess.run(_command(home, args), stdin=subprocess.DEVNULL, capture_output=True,
                             text=True, encoding="utf-8", errors="replace",
                             timeout=timeout, env=_child_env(home), check=False)
    except subprocess.TimeoutExpired:
        return None, f"{what} did not finish within {int(timeout)} s"
    except OSError as exc:
        return None, f"{what} could not start ({exc})"
    data = _parse(res.stdout)
    return (data, "") if data is not None else (None, f"{what} printed no result (exit {res.returncode})")


def dry_run(home: Path, timeout: float = _DRY_RUN_TIMEOUT_SECONDS) -> tuple[Optional[dict], str]:
    """The engine's plan as JSON, or ``(None, why)``."""
    return _run_json(home, _DRY_RUN_ARGS, timeout, "the dry run")


def _still_starting(data: Optional[dict]) -> bool:
    """The plan's only blockers say the old backend does not answer its health check yet."""
    blockers = [str(b) for b in ((data or {}).get("plan") or {}).get("blockers") or []]
    return bool(blockers) and all(_STARTING_BLOCKER in b for b in blockers)


def launch_link_only(plan: dict) -> bool:
    """Would the moved address open only through ``hermes webapp``? The engine's own test, on the plan's target."""
    from types import SimpleNamespace

    from hermes_cli.gateway_migrate_backends_browser import launch_link_only as engine_test
    from hermes_cli.gateway_migrate_backends_plan import parse_address
    if plan.get("keep_webapp_address"):
        return False
    target = parse_address(str(plan.get("new_address") or ""))
    if target is None:
        return False
    return engine_test(SimpleNamespace(new_host=target[0], public_url=plan.get("public_url")))


def _location_only(blocker: str) -> bool:
    """A refusal about where the command runs (inside the old backend's or the gateway's unit), which the
    background run (``--detach``) is not subject to: the engine's text names ``--detach`` as the way out."""
    return "--detach" in blocker


def plan_refusal(data: dict, home: Path) -> Optional[tuple[str, Optional[str]]]:
    """``(reason, command or None)`` when the dry run's plan may not be moved automatically, else None.
    ``("", None)`` means there is nothing to move."""
    if data.get("already_migrated") or data.get("unfinished_run") or data.get("error"):
        message = data.get("message") or data.get("error") or "the migration refused"
        return f"{message.rstrip('.')}", status_command(home)
    plan = data.get("plan")
    if not isinstance(plan, dict):
        return "the dry run printed no plan", None
    if plan.get("nothing_to_do"):
        return "", None
    blockers = [str(b) for b in plan.get("blockers") or [] if not _location_only(str(b))]
    if blockers:
        more = f" (and {len(blockers) - 1} more; the dry run lists them)" if len(blockers) > 1 else ""
        return f"{blockers[0].rstrip('.')}{more}", apply_command(home)
    if plan.get("unsupported"):
        why = " ".join(str(u.get("instructions") or "") for u in plan["unsupported"] if isinstance(u, dict)).strip()
        return ("this backend is moved by hand, not by `hermes update`" + (f": {why.rstrip('.')}" if why else "")
                + f". The steps: {_hermes(home)} gateway migrate --backends --apply --dry-run"), None
    if not data.get("expect_token") or not plan.get("old_backend"):
        return "the plan names no backend to move", None
    return None


def write_record(home: Path, outcome: str, reason: str = "") -> None:
    """``logs/backend-migration-update.json``: what the last update did about this home's old backend. For people
    and support; nothing decides on it (``deferred`` is tried again, the engine's manifest remembers the rest)."""
    from utils import atomic_json_write
    logs = Path(home) / "logs"
    try:
        logs.mkdir(parents=True, exist_ok=True)
        atomic_json_write(logs / RECORD_NAME, {"outcome": outcome, "reason": reason, "at": time.time()})
    except Exception:  # health: allow BLE001 -- a record that cannot be written never fails the update
        logger.debug("Could not write %s", logs / RECORD_NAME, exc_info=True)


def _start(home: Path, token: str, budget: Budget) -> tuple[Optional[dict], str]:
    return _run_json(home, (*_APPLY_ARGS, "--expect", token), min(_START_TIMEOUT_SECONDS, budget.left()),
                     "starting the move")


def _now() -> float:
    """Wall clock, the one the engine stamps a run's ``started_at`` with (``host.now()``)."""
    return _wall_time()


def _follow(home: Path, budget: Budget, since: Optional[float] = None) -> Optional[dict]:
    """``--status --json`` until the run finished (any state but ``running``) or the budget ran out; the last
    payload read, or None when none could be read.

    Only a result that started at or after *since* (when this update started the move) is this run's: an older
    one, such as the refusal an earlier detached attempt left, which the status reports until the new run
    writes its manifest, counts as no result yet."""
    last = None
    while True:
        data, _why = _run_json(home, _STATUS_ARGS, min(_STATUS_TIMEOUT_SECONDS, budget.left()), "the status")
        if data is not None and since is not None and _started_at(data) < since:
            data = {"state": "none"}  # an earlier run's result: this one has not reported yet
        last = data or last
        if data is not None and (data.get("state") not in ("running", "none") or _interrupted(data)):
            return data
        if budget.left() <= _POLL_SECONDS:
            return last
        time.sleep(_POLL_SECONDS)


def _interrupted(status: Optional[dict]) -> bool:
    """The run's process is gone with the move half done: nothing more will happen by itself."""
    return (status is not None and status.get("state") == "running"
            and _INTERRUPTED in str(status.get("message") or ""))


def _started_at(status: dict) -> float:
    try:
        return float(status.get("started_at") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _not_moved(home: Path, notice: str, reason: str, command: Optional[str], outcome: str = "not_moved") -> None:
    print(f"\n{notice}")
    if reason:
        print(f"  Not moved automatically: {reason}.")
    if command:
        print(f"  To move it yourself: {command}")
    write_record(home, outcome, reason)


#: ``_run_json`` reasons that prove no child ran (so nothing was started); any other failure of the start call
#: (it timed out, it printed no result) may have handed off to the background run before it ended.
_NOT_STARTED = ("the update's time for this step ran out before", "starting the move could not start")


def _unknown(home: Path, why: str) -> None:
    """The start or its status did not confirm an outcome: the background run may be moving the backend. Say so,
    point to ``--status``, and leave it alone; the engine's manifest settles what the next update does."""
    print(f"  ? The move's outcome is not known yet ({why}); it may still be running in the background. "
          f"Check it with: {status_command(home)}")
    write_record(home, "unknown", why)


def _moved(home: Path, status: dict, link_only: bool) -> None:
    old = status.get("old_address") or "its address"
    new = status.get("new_address") or old
    where = f"{old} now serves" if new == old else f"{new} serves"
    print(f"  ✓ Moved: {where} the Webapp from the gateway; the old backend is stopped and disabled.")
    if link_only:
        print(f"    Open it with `{_hermes(home)} webapp` (a one-use link); the Web Dashboard's pages are not served.")
    else:
        print("    Each browser signs in again (new cookies); the Web Dashboard's pages are not served there.")
    print(f"    Undo with: {_hermes(home)} gateway migrate --backends --restore")
    write_record(home, "moved", f"{old} -> gateway")


def move_one(home: Path, notice: str, budget: Budget, *, notice_if_nothing: bool = True,
             confirmed: bool = True) -> None:
    """Plan, and when nothing rules it out move, the old backend of *home*; print what happened. Not
    *confirmed* (the update could not tell that the backend it met runs in this home): plan, never move."""
    if (earlier := earlier_record(home)) is not None:
        return _not_moved(home, notice, *earlier)
    data, why = dry_run(home, min(_DRY_RUN_TIMEOUT_SECONDS, budget.left()))
    # Wall clock, dry runs included; and only while the budget still leaves room for a dry run and the move.
    starting_until = time.monotonic() + _STARTING_WAIT_SECONDS
    while (_still_starting(data) and time.monotonic() < starting_until
           and budget.left() > _DRY_RUN_TIMEOUT_SECONDS):
        time.sleep(_POLL_SECONDS)
        data, why = dry_run(home, min(_DRY_RUN_TIMEOUT_SECONDS, budget.left()))
    if data is None:
        return _not_moved(home, notice, why, apply_command(home), "deferred")
    if (refusal := plan_refusal(data, home)) is not None:
        if refusal[0] == "":  # the plan finds nothing to move here now
            if notice_if_nothing:
                print(f"\n{notice}")
            return None
        return _not_moved(home, notice, *refusal)
    if not confirmed:
        return _not_moved(home, notice, "the update could not confirm that the backend it met runs in this profile",
                          apply_command(home))
    plan = data.get("plan") or {}
    link_only = launch_link_only(plan)  # read before anything changes
    print(f"\n{notice}")
    print(f"→ Moving it to the gateway now (gateway.{OPT_OUT_KEY}: false on the default profile keeps "
          f"`hermes update` from doing this)...")
    since = _now()
    started, why = _start(home, str(data["expect_token"]), budget)
    if started is None and not why.startswith(_NOT_STARTED):
        return _unknown(home, why)  # the start may have handed off to its background run before it was cut
    if started is None or not started.get("detached"):
        reason = str((started or {}).get("message") or why or "the move did not start").rstrip(".")
        print(f"  Not moved: {reason}. Nothing changed. To move it yourself: {apply_command(home)}")
        return write_record(home, "deferred", reason)
    status = _follow(home, budget, since)
    state = (status or {}).get("state")
    if status is not None and state == "done":
        return _moved(home, status, link_only)
    if status is not None and _interrupted(status):
        print(f"  ⚠ The background move stopped before it finished (at step {status.get('step') or 'unknown'}; log: "
              f"{started.get('log')}). Running this rolls it back: {apply_command(home)}")
        return write_record(home, "interrupted", str(status.get("message") or ""))
    if state == "running":
        print(f"  … The move is still running in the background (log: {started.get('log')}); the update stopped "
              f"waiting. Check it with: {status_command(home)}")
        return write_record(home, "running", "still running when the update's time for this step ran out")
    if status is None or (state not in ("rolled_back", "failed") and not status.get("refused")):
        return _unknown(home, "its status did not say how the move ended" if status is not None
                        else "its status could not be read")
    message = str(status.get("message") or "").rstrip(".")
    if status.get("refused"):
        print(f"  Not moved: {message}. To move it yourself: {apply_command(home)}")
        return write_record(home, "not_moved", message)
    if state == "rolled_back":
        print(f"  Not moved: the move failed and was rolled back, so the old backend serves "
              f"{plan.get('old_address') or 'its address'} again ({message}). `hermes update` does not try again "
              f"by itself.")
        return write_record(home, "rolled_back", message)
    print(f"  ⚠ The move failed and its rollback did not finish ({message}). Do the steps that "
          f"{status_command(home)} lists.")
    return write_record(home, "failed", message)


def move_or_explain(home: Path, notice: Optional[str], restart, *, update_complete: Optional[bool],
                    siblings: tuple = (), budget: Optional[Budget] = None, unconfirmed: tuple = (),
                    own_confirmed: bool = True) -> None:
    """The update's old-backend step for this profile (*home*; *notice* is its old-backend paragraph, or None
    when none was found) and for the other profiles whose backends the update saw (``(name, home)`` pairs).
    *unconfirmed* profiles (a met backend only labeled with them) are planned after a finished update and
    named when their home has an old backend, never moved; the same for this profile when not *own_confirmed*
    (no backend the update met is known to run in *home*)."""
    from hermes_cli.hosting import hosted_by_nous_cloud
    from hermes_constants import get_default_hermes_root
    if hosted_by_nous_cloud():
        return  # the Cloud Portal uses this agent's dashboard: no plan, no child, no record, no line
    budget = budget or Budget(BUDGET_SECONDS)
    targets = ([(home, notice, True)] if notice else []) + [
        (sib_home, f"Found an old Hermes backend of profile {name} (seen by this update).", False)
        for name, sib_home in siblings]
    if not targets and not unconfirmed:
        return
    if restart is None:  # not an update's tail: the notice alone, as before
        for _home, text, _own in targets:
            print(f"\n{text}")
        return
    if not update_finished(restart, update_complete):
        for target, text, _own in targets:
            _not_moved(target, text, "the update did not finish on the new code (see the follow-ups above)",
                       apply_command(target), "deferred")
        return
    if opted_out(get_default_hermes_root()):
        for target, text, _own in targets:
            _not_moved(target, text, f"gateway.{OPT_OUT_KEY} is false on the default profile", apply_command(target))
        return
    targets = [(*target, own_confirmed or not target[2]) for target in targets] + [
        (sib_home, f"Found an old Hermes backend of profile {name} (seen by this update).", False, False)
        for name, sib_home in unconfirmed]
    for target, text, own, confirmed in targets:
        try:
            move_one(target, text, budget, notice_if_nothing=own, confirmed=confirmed)
        except Exception as exc:  # health: allow BLE001 -- one profile's failure never hides another's outcome
            logger.warning("Old backend move for %s failed: %s", target, exc, exc_info=True)
            _not_moved(target, text, str(exc) or type(exc).__name__, apply_command(target), "deferred")

"""After ``hermes update``: move an old ``hermes dashboard`` / ``hermes serve`` backend to the gateway by itself
when the move's own plan is clean, else print why not.

Reached only from :func:`hermes_cli.update_backend_notice.print_old_backend_notice`, after the update saw an
old backend (so an update without one runs nothing new), and after the tail's multiplex fold
(``gateway_migrate.maybe_auto_migrate_after_update``), so each plan is built against the gateways the fold
left. Older releases' update tails import that function from the NEW tree after the checkout moves, so the
first update to this code already moves the backend.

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
again by the next update; one that was rolled back, failed, or undone with ``--restore`` is not (the engine's
``backend_migration.json`` remembers those). ``gateway.auto_old_backend_migration: false`` on the default
profile opts out. Every failure is reported and swallowed: a committed update never fails here.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import time
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

#: ``gateway.<key>`` on the default profile: false keeps ``hermes update`` from moving a backend by itself.
OPT_OUT_KEY = "auto_old_backend_migration"
#: Mark's decision, kept here as one value: does ``hermes update`` move a backend whose address, once the gateway
#: serves it, opens only through ``hermes webapp``'s one-use link (a loopback bind with no sign-in, e.g. a
#: default ``hermes dashboard`` on 127.0.0.1)? A bookmark of that address stops opening the Webapp and a client
#: that read the old page's token is locked out, which the opt-in flow says before the user confirms and an
#: automatic move cannot. False: such a backend is left running, with the notice, the reason and the command.
MOVE_LAUNCH_LINK_ONLY = False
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
    overlay wins, a YAML string ``"false"`` is false). Absent or not a false value: not opted out."""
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
        return "this profile was already moved once and an old backend serves it again", status_command(home)
    return f"its migration record {path} has an unrecognized state", status_command(home)


def dashboard_only_false_alarm(plan, restart) -> bool:
    """The fleet check's "no rows even though gateway runtimes were expected" on a host where nothing but a
    serve/dashboard unit ran: ``_fleet_probe_expected_runtimes`` counts every restarted service, the old backend's
    unit too, but only gateways publish rows, so such an update always ends incomplete. True only when the restart
    phase touched nothing but serve/dashboard units and nothing else says a gateway existed or was left owed."""
    from hermes_cli.update_cmd_fleet import _is_serve_or_dashboard_unit
    if plan is None or any(getattr(r, "kind", None) == "gateway" for r in getattr(plan, "runtimes", None) or ()):
        return False
    services = [str(u).rsplit("/", 1)[-1].removesuffix(".service") for u in getattr(restart, "restarted_services", ())]
    if not services or not all(_is_serve_or_dashboard_unit(f"{name}.service") for name in services):
        return False
    pre, killed = restart.fleet_probe_signals()
    return (pre is not None and not pre and not killed
            and not any(getattr(restart, name, None) for name in (
                "failed_or_stale_units", "stopped_unmapped_pids", "unrestarted_units", "left_running_units")))


#: Found on test guests (Linux; Windows by another worker): with a second profile and no explicit
#: ``gateway.multiplex_profiles: true`` in the default profile's config.yaml, the gateway the move starts writes
#: that key on its first start (``gateway_multiplex_mode.persist_resolved_default``). The move's record then no
#: longer matches config.yaml, so ``--restore`` refuses and a rollback cannot put the file back as it was.
#: Until the engine accounts for that write, ``hermes update`` does not move such a home by itself.
MULTIPLEX_WRITE_REASON = (
    "this home has more than one profile and its config.yaml does not yet say gateway.multiplex_profiles: true; the "
    "gateway's first start writes it, after which `--restore` refuses and a rollback cannot put config.yaml back. "
    "`hermes update` leaves such a home for you to move")


def _named_profiles(root: Path) -> bool:
    try:
        return any(p.is_dir() for p in (Path(root) / "profiles").iterdir())
    except OSError:
        return False


def gateway_start_rewrites_config(home: Path) -> bool:
    """Would the gateway the move starts write ``gateway.multiplex_profiles: true`` into this home's config.yaml?
    Only for the default (root) home with a named profile beside it whose file does not already say true (the
    file, not an environment override: ``persist_resolved_default`` reads and writes the file)."""
    from hermes_cli.dashboard_procs import _normalized_home_for_compare
    from hermes_constants import get_default_hermes_root
    root = get_default_hermes_root()
    if _normalized_home_for_compare(str(home)) != _normalized_home_for_compare(str(root)) or not _named_profiles(root):
        return False
    try:
        from hermes_cli.config import read_user_config_raw
        cfg = read_user_config_raw(Path(root) / "config.yaml") or {}
    except Exception:  # health: allow BLE001 -- unreadable: not proven safe
        return True
    section = cfg.get("gateway") if isinstance(cfg.get("gateway"), dict) else {}
    in_file = cfg.get("multiplex_profiles", section.get("multiplex_profiles"))
    return in_file is not True


def _false_alarm_reason() -> str:
    """The ``gateway_restart`` follow-up text the fleet check records for its dashboard-only false alarm:
    ``_owed_restart_reason`` with a gateway owed and nothing else (no stopped PID, unit or serve process)."""
    from hermes_cli.update_cmd_fleet_verify import _GATEWAY_OWED_REASON, _GATEWAY_RECOVERY
    return _GATEWAY_OWED_REASON + _GATEWAY_RECOVERY


def update_finished(restart, update_complete: Optional[bool], plan=None) -> bool:
    """One rule, for this release's tail and an older one's alike: move only after an update that finished with
    no follow-up, or whose only follow-up is the fleet check's dashboard-only false alarm, recognized by its
    shape (:func:`dashboard_only_false_alarm`) AND its exact reason text. Read from the update's own receipt
    (finalized before this step on every path), so an older tail's two-argument call is judged the same way.
    A missing or unreadable receipt, a run that is not a success, a ``False`` completion: not finished. The
    next update tries again."""
    if update_complete is False:
        return False
    from hermes_cli.update_receipt import read_latest_receipt
    receipt = read_latest_receipt()
    if not isinstance(receipt, dict) or receipt.get("outcome") != "success":
        return False
    followups = receipt.get("followups") or []
    incomplete = bool(getattr(restart, "incomplete", True))
    if not followups:
        return not incomplete
    if not incomplete or len(followups) != 1 or not isinstance(followups[0], dict):
        return False
    only = followups[0]
    if only.get("step") != "gateway_restart" or only.get("reason") != _false_alarm_reason():
        return False
    try:
        return dashboard_only_false_alarm(plan, restart)
    except Exception:  # health: allow BLE001 -- an older release's restart record may lack a field: not proven
        logger.debug("Dashboard-only fleet check not judged", exc_info=True)
        return False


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
    env = dict(os.environ)  # health: allow PS-P05 -- the engine runs for this same home, as `hermes -p` would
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
        res = subprocess.run(_command(home, args), stdin=subprocess.DEVNULL, capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=timeout, env=_child_env(home), check=False)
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
    if launch_link_only(plan) and not MOVE_LAUNCH_LINK_ONLY:
        return (f"{plan.get('old_address') or 'its address'} asks for no sign-in, so after a move it would open "
                f"only through `{_hermes(home)} webapp` (a one-use link): bookmarks of it and clients that use its "
                f"page token would stop working. `hermes update` leaves such a backend for you to move"),\
            apply_command(home)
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


def _follow(home: Path, budget: Budget) -> Optional[dict]:
    """``--status --json`` until the run finished (any state but ``running``) or the budget ran out; the last
    payload read, or None when none could be read."""
    last = None
    while True:
        data, _why = _run_json(home, _STATUS_ARGS, min(_STATUS_TIMEOUT_SECONDS, budget.left()), "the status")
        last = data or last
        if data is not None and data.get("state") not in ("running", "none"):
            return data
        if budget.left() <= _POLL_SECONDS:
            return last
        time.sleep(_POLL_SECONDS)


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


def move_one(home: Path, notice: str, budget: Budget, *, notice_if_nothing: bool = True) -> None:
    """Plan, and when nothing rules it out move, the old backend of *home*; print what happened."""
    if (earlier := earlier_record(home)) is not None:
        return _not_moved(home, notice, *earlier)
    if gateway_start_rewrites_config(home):
        return _not_moved(home, notice, MULTIPLEX_WRITE_REASON, apply_command(home))
    data, why = dry_run(home, min(_DRY_RUN_TIMEOUT_SECONDS, budget.left()))
    # Wall clock, dry runs included; and only while the budget still leaves room for a dry run and the move.
    starting_until = time.monotonic() + _STARTING_WAIT_SECONDS
    while (_still_starting(data) and time.monotonic() < starting_until
           and budget.left() > _DRY_RUN_TIMEOUT_SECONDS):
        time.sleep(_POLL_SECONDS)
        data, why = dry_run(home, min(_DRY_RUN_TIMEOUT_SECONDS, budget.left()))
    if data is None:
        return _not_moved(home, notice, f"{why}; the next `hermes update` tries again", None, "deferred")
    if (refusal := plan_refusal(data, home)) is not None:
        if refusal[0] == "":  # the plan finds nothing to move here now
            if notice_if_nothing:
                print(f"\n{notice}")
            return None
        return _not_moved(home, notice, *refusal)
    plan = data.get("plan") or {}
    print(f"\n{notice}")
    print(f"→ Moving it to the gateway now (gateway.{OPT_OUT_KEY}: false on the default profile keeps "
          f"`hermes update` from doing this)...")
    started, why = _start(home, str(data["expect_token"]), budget)
    if started is None and not why.startswith(_NOT_STARTED):
        return _unknown(home, why)  # the start may have handed off to its background run before it was cut
    if started is None or not started.get("detached"):
        reason = str((started or {}).get("message") or why or "the move did not start").rstrip(".")
        print(f"  Not moved: {reason}. Nothing changed; the next `hermes update` tries again.")
        return write_record(home, "deferred", reason)
    status = _follow(home, budget)
    state = (status or {}).get("state")
    if status is not None and state == "done":
        return _moved(home, status, launch_link_only(plan))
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
                    siblings: tuple = (), budget: Optional[Budget] = None, plan=None) -> None:
    """The update's old-backend step for this profile (*home*; *notice* is its old-backend paragraph, or None
    when none was found) and for the other profiles whose backends the update saw (``(name, home)`` pairs)."""
    from hermes_constants import get_default_hermes_root
    budget = budget or Budget(BUDGET_SECONDS)
    targets = ([(home, notice, True)] if notice else []) + [
        (sib_home, f"Found an old Hermes backend of profile {name} (seen by this update).", False)
        for name, sib_home in siblings]
    if not targets:
        return
    if restart is None:  # not an update's tail: the notice alone, as before
        for _home, text, _own in targets:
            print(f"\n{text}")
        return
    if not update_finished(restart, update_complete, plan):
        for target, text, _own in targets:
            _not_moved(target, text, "the update did not finish on the new code (see the follow-ups above); the "
                                     "next `hermes update` tries again", apply_command(target), "deferred")
        return
    if opted_out(get_default_hermes_root()):
        for target, text, _own in targets:
            _not_moved(target, text, f"gateway.{OPT_OUT_KEY} is false on the default profile", apply_command(target))
        return
    for target, text, own in targets:
        try:
            move_one(target, text, budget, notice_if_nothing=own)
        except Exception as exc:  # health: allow BLE001 -- one profile's failure never hides another's outcome
            logger.warning("Old backend move for %s failed: %s", target, exc, exc_info=True)
            _not_moved(target, text, f"{exc or type(exc).__name__}; the next `hermes update` tries again", None,
                       "deferred")

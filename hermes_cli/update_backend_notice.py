"""The paragraph ``hermes update`` prints when this home still runs an old ``hermes dashboard`` /
``hermes serve`` backend beside (or instead of) the gateway.

Only an update whose own pre-update inventory (or restart phase) already saw such a backend, other than
a sibling profile's, looks further, so an update with none starts no process and prints exactly what it
printed before. The detection is then the report ``hermes gateway migrate --backends`` prints (``gateway_migrate_backends``):
it only reads (``ps``, ``/proc``, ``systemctl show``), never applies, stops, restarts or prompts. A failed
detection is logged, never raised: the update's outcome does not depend on it.
"""

from __future__ import annotations

import logging
import os
import shlex
from pathlib import Path

logger = logging.getLogger(__name__)

#: After the profile-qualified ``hermes`` (``hermes -p NAME``), the way the migration prints its own steps.
PLAN_ARGS = "gateway migrate --backends --apply --dry-run"
#: Backends Hermes Desktop owns are its own business, never offered for migration.
_DESKTOP_OWNED = frozenset({"desktop-ssh", "desktop-local"})
#: Overall wall-clock budget for waiting on the post-update old-backend scan; on timeout the notice is skipped.
_SCAN_TIMEOUT_SECONDS = 5.0


def _serves_this_home(item, home: Path, host) -> bool:
    if not item.running and item.unit and item.scope and item.supervisor in ("systemd", "nix-systemd"):
        # A system unit must also name this home in its own `Environment=`: naming another home's backend is
        # worse than missing one (the planner refuses an `env` launcher that may set the home).
        if item.scope != "user" and not item.this_home:
            return False
        from hermes_cli.gateway_migrate_backends_plan import _for_this_home
        try:
            return _for_this_home(item, host)
        except Exception:  # one unit that cannot be read must not hide another backend's notice
            logger.debug("Old backend notice: ownership of %s could not be read", item.unit, exc_info=True)
            return False
    if item.this_home is not None:
        return bool(item.this_home)
    # A user unit that is not running and names no HERMES_HOME would run this user's own default home; a
    # system unit's user is not known here.
    if item.running or item.scope != "user":
        return False
    from hermes_cli.dashboard_procs import _normalized_home_for_compare
    from hermes_constants import _get_platform_default_hermes_home
    return (_normalized_home_for_compare(str(home))
            == _normalized_home_for_compare(str(_get_platform_default_hermes_home())))


def backends_serving_home(items, home: Path) -> list:
    """The *items* (``collect_backends``) that are an old backend of *home*: none Desktop owns, no stopped
    unit a migration retired, and each judged by :func:`_serves_this_home` (a stopped systemd unit by the
    environment systemd would give it). Only reads."""
    from hermes_cli.backend_migration_marker import backend_retired_by_migration
    from hermes_cli.gateway_migrate_backends_host import SystemHost
    host = SystemHost(home)
    # A unit a migration stopped but could not make `disabled` (a `static` one) is not a backend left over.
    retired = backend_retired_by_migration(home)
    return [item for item in items
            if item.supervisor not in _DESKTOP_OWNED and (item.running or not retired)
            and _serves_this_home(item, home, host)]


def _describe(item) -> str:
    from hermes_cli.main_dashboard import _parse_dashboard_runtime
    runtime = _parse_dashboard_runtime(shlex.join(item.argv)) if item.argv else None
    command = f"hermes {runtime[0]}" if runtime else "hermes dashboard / hermes serve"
    where = []
    if item.unit:
        where.append(f"{item.supervisor} {item.scope + ' ' if item.scope else ''}unit {item.unit}")
    else:
        where.append({"manual": "started by hand", "detached": "running detached"}.get(item.supervisor, item.supervisor))
    where.append(f"PID {item.pid}" if item.pid else "installed, not running")
    if runtime:
        where.append(f"port {runtime[2]}")
    return f"`{command}` ({', '.join(where)})"


def plan_command(home: Path) -> str:
    """The dry-run command for *home*, typed the way the migration prints its steps (``hermes_command``:
    ``hermes -p NAME``, with the root pinned when it is not the standard one; PowerShell on Windows)."""
    from hermes_cli.gateway_migrate_backends_plan import hermes_command
    return f"{hermes_command(str(home), powershell=os.name == 'nt')} {PLAN_ARGS}"


def _chats_relayed_to_gateway(home: Path) -> bool:
    """Does a backend of *home* pass its chats to the gateway? Answered by the relay's own switch
    (``sessions_mode``, ``dashboard.sessions``) over *home*'s config, so an unset value is the relay's
    default. Only reads: ``load_config`` prepares the home and keeps a backup, so the file goes through
    the loader that adds the same layers without either. A config that cannot be read cleanly (unreadable,
    unparseable, a root that is not a mapping, no config backend) keeps the wording for a backend that
    runs its own chats. Never raises."""
    from hermes_cli.config_backend import ConfigBackendUnavailable
    from hermes_cli.config_effective import load_user_config_effective
    from hermes_cli.web_server_session_relay import GATEWAY, sessions_mode
    try:
        config = load_user_config_effective(Path(home) / "config.yaml", fail_closed=True, backup=False)
        return sessions_mode(lambda: config) == GATEWAY
    except (Exception, ConfigBackendUnavailable):  # health: allow BLE001 -- the notice must never stop an update
        logger.debug("Old backend notice: dashboard.sessions of %s could not be read", home, exc_info=True)
        return False


def old_backend_notice(home: Path | None = None) -> str | None:
    """The paragraph, or None when no old backend serves *home* (the active home by default) or a plugin
    runs its profile elsewhere."""
    from hermes_cli.gateway_migrate_backends import collect_backends
    from hermes_cli.profiles_run_elsewhere import run_elsewhere_for_home
    from hermes_constants import get_hermes_home
    home = Path(home) if home is not None else get_hermes_home()
    if run_elsewhere_for_home(home) is not None:
        return None  # a plugin runs this profile elsewhere: a backend of its home is not one to move
    found = backends_serving_home(collect_backends(), home)
    if not found:
        return None
    what = "; ".join(_describe(item) for item in found)
    noun = "an old Hermes backend" if len(found) == 1 else f"{len(found)} old Hermes backends"
    if _chats_relayed_to_gateway(home):
        chats = ("Chats from phones and browsers connected to it already run in the gateway: this old backend "
                 "only passes them through, so moving it mainly changes which address serves what.")
    else:
        chats = ("Phones and browsers connected to it use a second copy "
                 "of Hermes that runs its own chats, apart from the gateway.")
    return (f"Found {noun} for this profile: {what}. {chats} Moving it to the gateway makes its "
            "address serve the Webapp (the browser version of Hermes Desktop); the Web Dashboard's pages are "
            "not served at that address. The dry run lists what changes. To see what moving it to the gateway "
            f"would do (this changes nothing): {plan_command(home)}")


def _sibling_profiles(plan) -> frozenset[str]:
    """The profiles the update's inventory names that are not this one (empty when this home is not a
    plain profile, so nothing is ruled out on a guess)."""
    from hermes_cli.profiles import get_active_profile_name
    mine = get_active_profile_name()
    if mine == "custom":
        return frozenset()
    return frozenset(str(name) for name in getattr(plan, "profiles", None) or ()) - {mine}


def _serve_runtimes_and_units(plan, restart) -> tuple[list, list[str]]:
    """The serve/dashboard runtimes no Desktop owns in the update's inventory, and the serve/dashboard unit
    names its restart phase touched."""
    from hermes_cli.update_cmd_fleet import _is_serve_or_dashboard_unit
    from hermes_cli.update_inventory import _SERVE_KINDS, CLIENT_OWNED_SERVE_SUPERVISORS
    runtimes = [runtime for runtime in getattr(plan, "runtimes", None) or ()
                if runtime.kind in _SERVE_KINDS and runtime.supervisor not in CLIENT_OWNED_SERVE_SUPERVISORS]
    # A scope-qualified name (``user/hermes-dashboard``) is the same unit.
    units = [name for name in (str(unit).rsplit("/", 1)[-1].removesuffix(".service") for unit in (
        *getattr(restart, "restarted_services", ()), *getattr(restart, "failed_or_stale_units", ())))
        if _is_serve_or_dashboard_unit(f"{name}.service")]
    return runtimes, units


def _runtime_homes(runtimes) -> list[str | None]:
    """The home (``hermes_home_key``) each met serve/dashboard runtime really runs in, from the spawn ledger's
    live rows. Never the runtime's ``profile``, which is the ``--open-profile`` label: ``hermes -p work
    dashboard`` routes to the machine dashboard in the default home and labels it ``work``.

    A row is the met backend itself when kind, PID and creation time all match (a reused PID is another
    process). Otherwise the update may have restarted it: its successor is the ONE other live row of the same
    kind on the same bind address and port (two profiles' dashboards can share a port number on different
    addresses). No such row, or more than one: None, the home is not known and nothing is guessed."""
    from hermes_cli.process_identity import ledger_entries
    rows = [row for row in ledger_entries() if row.get("hermes_home")]
    details = [getattr(runtime, "detail", None) or {} for runtime in runtimes]
    same = [next((row for row in rows if row.get("purpose") == runtime.kind and row.get("pid") == runtime.pid
                  and row.get("create_time") == detail.get("create_time")), None)
            for runtime, detail in zip(runtimes, details)]
    taken = {id(row) for row in same if row is not None}
    homes: list[str | None] = []
    for runtime, detail, row in zip(runtimes, details, same):
        if row is None and detail.get("port") is not None:
            successors = [r for r in rows if id(r) not in taken and r.get("purpose") == runtime.kind
                          and r.get("port") == detail["port"]
                          and str(r.get("host") or "") == str(detail.get("host") or "")]
            row = successors[0] if len(successors) == 1 else None
        homes.append(str(row["hermes_home"]) if row else None)
    return homes


def _met_profiles(plan, restart) -> tuple[bool, tuple[str, ...], tuple[str, ...], bool]:
    """``(this profile, other profiles, unconfirmed other profiles, this profile confirmed)`` whose
    serve/dashboard backend this update met: a unit by its name, a runtime by the home it runs in
    (:func:`_runtime_homes`). A runtime whose home is not known is judged by its label, as before the ledger
    was read: this profile's unless the label names another, and then that other profile's as *unconfirmed*.
    A label names no home (another profile's isolated dashboard carries this profile's), so a profile met
    only that way, this one included, is looked at and named, never moved: a move is carried out only in a
    home the update met a backend in. This profile is *confirmed* by a unit of its own or a runtime in its
    home."""
    from hermes_cli.update_inventory import _serve_unit_matches_profile
    runtimes, units = _serve_runtimes_and_units(plan, restart)
    if not runtimes and not units:  # the common update: nothing else is resolved
        return False, (), (), False
    siblings = _sibling_profiles(plan)
    own = confirmed = any(not any(_serve_unit_matches_profile(name, unit) for name in siblings) for unit in units)
    names = {name for name in siblings for unit in units if _serve_unit_matches_profile(name, unit)}
    labeled: set[str] = set()
    if runtimes:
        from hermes_cli.profiles import get_profile_dir
        from hermes_constants import get_hermes_home, hermes_home_key
        mine, sibling_homes = hermes_home_key(get_hermes_home()), {}
        for name in siblings:
            try:
                sibling_homes[hermes_home_key(get_profile_dir(name))] = name
            except Exception:  # health: allow BLE001 -- a profile that cannot be resolved is not guessed at
                logger.debug("Old backend of profile %s: home not resolved", name, exc_info=True)
        for runtime, home in zip(runtimes, _runtime_homes(runtimes)):
            if home is None and runtime.profile in siblings:
                labeled.add(runtime.profile)
            elif home is None or home == mine:
                own, confirmed = True, confirmed or home == mine
            elif home in sibling_homes:
                names.add(sibling_homes[home])
    return own, tuple(sorted(names)), tuple(sorted(labeled - names)), confirmed


def update_saw_old_backend(plan, restart) -> bool:
    """Did this update already meet a serve/dashboard backend no Desktop owns that runs in this profile's
    home, or whose home is not known and whose label does not name another profile? Reads what the update
    collected (its pre-update plan and its restart bookkeeping) and, for a runtime, the spawn ledger; never
    starts a process or opens a connection. It opens the read-only detection; whether a backend found there
    may be moved is :func:`update_confirmed_old_backend`."""
    return _met_profiles(plan, restart)[0]


def update_confirmed_old_backend(plan, restart) -> bool:
    """Did this update meet a backend that is known to run in this profile's home (its own unit, or a runtime
    the spawn ledger places there)? Only then may the update move this home's old backend by itself."""
    return _met_profiles(plan, restart)[3]


def _profile_homes(names) -> tuple[tuple[str, Path], ...]:
    from hermes_cli.profiles import get_profile_dir
    found = []
    for name in names:
        try:
            home = Path(get_profile_dir(name))
        except Exception:  # health: allow BLE001 -- a profile that cannot be resolved is not guessed at
            logger.debug("Old backend of profile %s: home not resolved", name, exc_info=True)
            continue
        if home.is_dir():
            found.append((name, home))
    return tuple(found)


def sibling_profiles_with_old_backend(plan, restart) -> tuple[tuple[str, Path], ...]:
    """``(profile, home)`` for each OTHER profile whose serve/dashboard backend this update met, from the same
    evidence as :func:`update_saw_old_backend` (empty when none, so the common update resolves nothing more)."""
    names = _met_profiles(plan, restart)[1]
    return _profile_homes(names) if names else ()


def _run_with_deadline(fn, timeout: float):
    """Run *fn* on a daemon thread and return its result, or None on timeout or error."""
    from agent.memory_provider import spawn_context_thread
    from hermes_cli.update_cmd_common import _best_effort
    box: list = []

    def _target() -> None:
        with _best_effort("Old backend notice after update failed: %s"):
            box.append(fn())

    worker = spawn_context_thread(_target, name="update-old-backend-notice", daemon=True)
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        logger.debug("Old backend notice after update timed out after %.1fs", timeout)
        return None
    return box[0] if box else None


def print_old_backend_notice(plan, restart, *, timeout: float = _SCAN_TIMEOUT_SECONDS,
                             update_complete: bool | None = None) -> None:
    """After an update that saw an old backend (``plan`` is the update's pre-update inventory, ``restart`` its
    restart outcome), move it to the gateway when nothing rules that out, else print :func:`old_backend_notice`
    and why it was not moved (``update_backend_migration``); the same for each other profile whose backend the
    update met. Runs after the tail's multiplex fold, so every plan sees the gateways the fold left. The tail
    of an update that is still owed a follow-up calls it with no ``update_complete``. On an agent Hermes Cloud
    runs it does nothing at all. Never raises."""
    from hermes_cli.hosting import hosted_by_nous_cloud
    from hermes_cli.update_cmd_common import _best_effort
    if hosted_by_nous_cloud():
        return  # the Cloud Portal uses this agent's dashboard: nothing is looked for, moved or said
    with _best_effort("Old backend notice after update failed: %s"):  # never fails a committed update
        notice = _run_with_deadline(old_backend_notice, timeout) if update_saw_old_backend(plan, restart) else None
        siblings = sibling_profiles_with_old_backend(plan, restart) if restart is not None else ()
        # A backend whose home the ledger does not show, labeled with another profile: looked at, never moved.
        labeled = _met_profiles(plan, restart)[2] if restart is not None else ()
        unconfirmed = _profile_homes(labeled) if labeled else ()
        if not notice and not siblings and not unconfirmed:
            return
        # A backend whose home the ledger does not show may be another profile's: this home's is not moved.
        own_confirmed = update_confirmed_old_backend(plan, restart)
        from hermes_constants import get_hermes_home
        try:
            from hermes_cli.update_backend_migration import move_or_explain
            move_or_explain(get_hermes_home(), notice, restart, update_complete=update_complete, siblings=siblings,
                            unconfirmed=unconfirmed, own_confirmed=own_confirmed)
        except (Exception, SystemExit) as exc:  # health: allow BLE001 -- a committed update never fails here
            logger.warning("Old backend move after update failed: %s", exc, exc_info=True)
            if notice:
                print(f"\n{notice}\n  Not moved automatically: {exc or type(exc).__name__}.")

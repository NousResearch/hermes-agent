"""Pre-swap gateway pause for ``hermes update`` on Linux and macOS.

Windows pauses its gateways before the fetch (``update_cmd_windows``) because they lock venv
files. On POSIX nothing is locked, but a gateway that keeps running while git rewrites the tree
loads new-tree modules into an old process on its next lazy import. So every gateway running
from this install is stopped at the commit point, immediately before the first checkout move
(``update_cmd_commit.arm_commit_point``), and the same set is restarted once the dependencies
are prepared and the launch files rewritten, before the product builds
(``source_build.build_update_products``'s ``after_dependencies``).

The set rides the Windows pause contract: one token in ``update_pause_record`` (identity = pid
+ start time; supervisor unit, or argv + home for bare processes), written before the first stop,
resumed by ``_resume_windows_gateways_after_update`` (which dispatches here on
``platform == "posix"``), adopted by the next ``hermes update`` and resumed by the next launch
when this process dies.

* every gateway is drained first: the control socket's ``pause-for-update`` runs the same
  ``request_restart`` drain as the post-update restart's SIGUSR1 (refuse new turns, let the
  in-flight ones finish within ``agent.restart_after_turn_timeout``, then exit), waited for within
  that restart's budget. The request is recorded before it is sent, and carries no planned-stop
  marker (the gateway's marker watcher would take the immediate stop path instead).
* systemd ``hermes-gateway*`` units and launchd ``ai.hermes.gateway*`` jobs are then stopped and
  later started through their supervisor, so it cannot respawn them on old code mid-update; one
  that does not take the drain gets its supervisor's stop at once. One still doing live work when
  the wait runs out is never stopped: it keeps its pending restart and the update runs unpaused.
* bare ``gateway run`` processes that do not answer get marker + SIGTERM, and are replayed from
  their recorded argv + home. An isolated listener's owner is the exception to both fallbacks:
  an ambiguous pause or unfinished work refuses the checkout move, not the live turn.
* the updater never kills itself: a unit whose cgroup holds this process (``/update`` from
  chat: the update runs in the gateway unit's cgroup, which ``systemctl stop`` kills) is
  stopped only after this process moved into a transient scope of its own. A launchd job
  whose coalition holds it, or any gateway whose stop would take the updater down, is left
  running for the post-commit restart.
* nor does it wait for its own chat: draining the gateway that runs the turn which launched this
  update would wait for that turn, while the turn waits for the update. That gateway is left running
  too; the post-commit restart has it restart once all its work, that turn included, is done.
"""

from __future__ import annotations

import copy
import os
import signal
import subprocess
import sys
import time
from contextlib import suppress
from contextvars import ContextVar
from pathlib import Path

from agent.deadline import poll_until

_DISCOVERED: ContextVar[list[dict] | None] = ContextVar("_pause_discovered", default=None)
_UNPAUSABLE_ISOLATED: ContextVar[list[dict] | None] = ContextVar("_pause_unpausable_isolated", default=None)

#: This run's token: armed in ``_cmd_update_impl``, filled at the commit point. Same dict object
#: the completion request carries, so the paused set reaches the completion child.
_RUN: dict | None = None
#: Runtimes the early resume already restarted on the new code: the late fleet restart in the
#: same completion process must not restart them a second time.
_RESTARTED: dict = {"units": set(), "labels": set(), "pids": set()}
#: The replay environment of each paused bare gateway's home, built at the commit point: built after
#: the move, it would import the new tree's modules into this process.
_REPLAY_ENVS: dict[str, dict] = {}
#: Gateways the pause left running with their restart pending (live work past the wait), pid ->
#: native start time: the fleet restart does not wait on them a second time. The token carries the
#: same pairs (``left_pending``) to the completion process, which restores them (``adopt_left_pending``).
_LEFT_PENDING: dict[int, int] = {}
#: Isolated Webapp owners kept running across a compatible swap (or left running after a blocked switch).
#: Unlike ``_RESTARTED``, the gateway process itself still needs a full runtime restart when idle.
_KEPT_LIVE_ISOLATED: dict = {"units": set(), "unit_pids": {}, "labels": set(), "pids": {}, "profiles": {}}

_STOP_TIMEOUT_S = 120.0
_READY_TIMEOUT_S = 30.0


class PauseRefused(RuntimeError):
    """The pause could not be completed; everything it stopped was started again."""


class StopUnsettled(PauseRefused):
    """A ``--force`` stop is still running (a supervisor's stop job, a gateway that outlived
    SIGKILL): nothing may be started behind it, so the update stops before the checkout moves."""


class UpdateCancelled(PauseRefused):
    """Dashboard requested cancel before the commit point; caller rolls back paused gateways and aborts."""


class OwnerStillLive(PauseRefused):
    """The checkout is still the running owner's import path. Do not write or replay over it."""


def _empty_token() -> dict:
    return {"platform": "posix", "resume_needed": False, "profiles": {}, "unmapped_pids": [],
            "unmapped": [], "posix_units": []}


def arm_pause(*, no_gateway_restart: bool, force: bool = False) -> dict | None:
    """Arm this run's pause (no stop yet) and adopt any set a killed update left paused.

    ``None`` on Windows (its own pause) and with ``--no-gateway-restart`` (the user manages
    gateways, nothing is stopped). An adopted orphan set is recorded under this process now, so
    even an update that never moves the checkout restarts it at exit."""
    global _RUN
    _REPLAY_ENVS.clear()
    _LEFT_PENDING.clear()
    for bucket in _KEPT_LIVE_ISOLATED.values():
        bucket.clear()
    if sys.platform == "win32" or no_gateway_restart:
        return None
    from hermes_cli import update_pause_record as pause_record
    token = _empty_token()
    try:
        adopted, claims = pause_record.adopt_orphans()
        if adopted is not None:
            token = pause_record.record_pause({**token, "resume_needed": True}, adopted, claims)
            token["platform"] = "posix"
    except Exception as exc:  # health: allow BLE001 -- an unreadable record must not block the update; recovery retries it
        print(f"  ⚠ Could not adopt gateways an earlier update paused: {exc}")
    if force:
        token["force"] = True  # ``hermes update --force``: stop at once, no drain (update_cmd_force_stop)
    _RUN = token
    return token


def gateways_paused() -> bool:
    """True while this run holds gateways stopped (no gateway can answer a chat prompt)."""
    return bool(_RUN and _RUN.get("posix_stopped") and _RUN.get("resume_needed"))


# --------------------------------------------------------------------------- discovery

def _unit_cgroup(scope_cmd: list, unit: str) -> str | None:
    from hermes_cli.update_cmd_fleet import _systemctl
    with suppress(OSError, subprocess.TimeoutExpired):
        result = _systemctl(scope_cmd + ["show", unit, "--property=ControlGroup", "--value"], timeout=10)
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    return None


def _pid_cgroup(pid: int | str = "self") -> str | None:
    """The systemd cgroup path of *pid*: the unified (v2) line, else the v1 ``name=systemd``
    hierarchy, which systemd names units in identically. ``None``: not Linux or unreadable, which
    callers must treat as unknown, never as outside a unit."""
    with suppress(OSError):
        lines = Path(f"/proc/{pid}/cgroup").read_text(encoding="utf-8").splitlines()
        unified = next((line[3:].strip() for line in lines if line.startswith("0::")), "")
        legacy = next((line.split(":", 2)[2].strip() for line in lines if ":name=systemd:" in line), "")
        return unified or legacy or None
    return None


def _inside(cgroup: str | None, unit_cgroup: str | None) -> bool:
    if not cgroup or not unit_cgroup:
        return False
    return cgroup == unit_cgroup or cgroup.startswith(unit_cgroup.rstrip("/") + "/")


def _note_discovered(entry: dict) -> dict:
    if (seen := _DISCOVERED.get()) is not None:
        seen.append(entry)
    return entry


def _discover_systemd() -> list[dict]:
    """Active ``hermes-gateway*`` units of this install, one per live MainPID."""
    from hermes_cli.gateway import _ensure_user_systemd_env, supports_systemd_services
    from hermes_cli.update_cmd_fleet import (
        _for_each_systemd_gateway_unit, _systemd_gateway_unit_listings, _systemd_unit_owned_home,
        _unit_main_pid,
    )
    if not supports_systemd_services():
        return []
    with suppress(Exception):
        _ensure_user_systemd_env()
    units: list[dict] = []
    seen_pids: set[int] = set()
    for scope, scope_cmd, listing in _systemd_gateway_unit_listings():
        names: list[str] = []
        _for_each_systemd_gateway_unit(listing.stdout, process_unit=names.append,
                                       on_unit_timeout=lambda name, exc: None)
        for name in names:
            if not name.startswith("hermes-gateway"):
                continue  # serve/dashboard units are not gateways: the post-commit restart owns them
            pid = _unit_main_pid(scope_cmd, name)
            if pid <= 0 or pid in seen_pids or (unit_home := _systemd_unit_owned_home(scope_cmd, name)) is None:
                continue
            seen_pids.add(pid)  # a legacy per-profile unit sharing the multiplexer's PID is one process
            units.append(_note_discovered({
                "kind": "systemd", "scope": scope, "unit": name, "pid": pid,
                "cgroup": _unit_cgroup(scope_cmd, name), "home": _home_of(pid) or unit_home,
            }))
    return units


def _discover_launchd() -> list[dict]:
    """Loaded ``ai.hermes.gateway*`` jobs of this install with a live process (macOS)."""
    if sys.platform != "darwin":
        return []
    from hermes_cli.gateway import (
        _locate_launchd_gateway_service, get_launchd_plist_path, launchd_gateway_labels_for_install,
        legacy_launchd_labels_for_install,
    )
    from hermes_cli.update_fleet_scope import launchd_label_skip_notice
    derived = launchd_gateway_labels_for_install()
    jobs = []
    for label in derived + legacy_launchd_labels_for_install(exclude=set(derived)):
        if launchd_label_skip_notice(label) is not None:
            continue
        domain, pid = _locate_launchd_gateway_service(label)
        if domain is None or not pid or pid <= 0:
            continue
        plist = get_launchd_plist_path().with_name(f"{label}.plist")
        jobs.append(_note_discovered({
            "kind": "launchd", "label": label, "domain": domain, "plist": str(plist), "pid": int(pid),
            "home": _home_of(int(pid)),
        }))
    return jobs


def _home_of(pid: int) -> str | None:
    """The Hermes home *pid* serves from launch identity or birth-verified witnesses, never sticky profile."""
    from gateway.status import _GATEWAY_KIND, _pid_from_record, _read_pid_record, _same_hermes_home, get_process_start_time
    from gateway.webapp_listener import has_isolated_owner_marker
    from hermes_cli.dashboard_procs import _hermes_home_for_pid
    from hermes_cli.update_fleet_scope import _ledger_gateway_home, update_scope_homes

    with suppress(Exception):
        if home := _hermes_home_for_pid(pid, require_launch_identity=True):
            return str(home)
    if home := _ledger_gateway_home(pid):
        return str(home)
    ct = get_process_start_time(pid)
    if ct is None:
        return None
    for scoped in sorted(update_scope_homes(), key=str):
        with suppress(Exception):
            record = _read_pid_record(scoped / "gateway.pid") or {}
            recorded_home = record.get("hermes_home")
            if (record.get("kind") == _GATEWAY_KIND and _pid_from_record(record) == pid
                    and record.get("start_time") == ct
                    and isinstance(recorded_home, str) and _same_hermes_home(recorded_home, scoped)):
                return str(scoped)
        if has_isolated_owner_marker(scoped, pid):
            return str(scoped)
    return None


def _supervisor_markers(pid: int) -> str | None:
    """Why *pid* answers to a supervisor other than a hermes unit/job (it would respawn it on old
    code), or ``None``."""
    from hermes_cli.gateway import _capture_gateway_argv
    if "--external-supervisor" in (_capture_gateway_argv(pid) or []):
        return "--external-supervisor"
    try:
        import psutil  # type: ignore
        env = psutil.Process(pid).environ()
    except Exception:  # health: allow BLE001 -- unreadable environment: no marker proven
        return None
    if env.get("HERMES_S6_SUPERVISED_CHILD"):
        return "s6"
    if unit := _respawning_service(pid):
        return f"systemd unit {unit}"
    # launchd names terminal apps' shells application.<bundle id>; those are not KeepAlive jobs.
    xpc = env.get("XPC_SERVICE_NAME", "0")
    if xpc not in ("", "0") and not xpc.startswith("application."):
        return f"launchd job {xpc}"
    return None


def _respawning_service(pid: int) -> str | None:
    """The systemd service that would respawn *pid* when it exits, or ``None``.

    systemd restarts a unit only when its main process exits, so the gateway must BE the
    MainPID or its direct child (a non-exec wrapper that exits with it). The inherited
    INVOCATION_ID is no evidence: a terminal tab's shell carries one (its .scope is never
    respawned), and so does anything deep under a CI runner's service."""
    from hermes_cli.update_cmd_fleet import _systemctl, _unit_main_pid
    cgroup = _pid_cgroup(pid) or ""
    leaf = cgroup.rsplit("/", 1)[-1]
    if not leaf.endswith(".service"):
        return None
    scope_cmd = ["systemctl", "--user"] if "/user@" in cgroup else ["systemctl"]
    with suppress(OSError, subprocess.SubprocessError):
        main = _unit_main_pid(scope_cmd, leaf)
        if main > 0 and main in (pid, _ppid(pid)):
            restart = _systemctl(scope_cmd + ["show", leaf, "--property=Restart", "--value"], timeout=10)
            return leaf if (restart.stdout or "").strip() not in ("", "no") else None
    return None


def _discover_bare(service_pids: set[int]) -> tuple[list[dict], list[str]]:
    """``(bare gateways, notices)``: this install's ``gateway run`` processes outside any unit."""
    from gateway.status import get_process_start_time
    from hermes_cli.gateway import _capture_gateway_argv, _get_service_pids, find_gateway_pids
    from hermes_cli.update_cmd_fleet import _scoped_manual_gateway_pids
    known_services = {int(pid) for pid in service_pids}
    all_services = {int(pid) for pid in _get_service_pids(all_profiles=True)}
    exclude = known_services | all_services
    bare, notices = [], []
    if extra := sorted(all_services - known_services):
        for pid in _scoped_manual_gateway_pids(extra, quiet=True):
            if home := _home_of(int(pid)):
                bare.append(_note_discovered({"pid": int(pid), "home": str(home), "unpausable": True}))
    pids = _scoped_manual_gateway_pids(find_gateway_pids(exclude_pids=exclude, all_profiles=True))
    for pid in pids:
        pid = int(pid)
        marker = _supervisor_markers(pid)
        argv, home = _capture_gateway_argv(pid), _home_of(pid)
        if marker or not argv or not home:
            why = f"supervised by {marker}" if marker else "its command line could not be read" if not argv \
                else "its Hermes home could not be proved"
            notices.append(f"  ↷ gateway PID {pid} keeps running until after the update ({why})")
            if home:
                bare.append(_note_discovered({"pid": pid, "home": str(home), "unpausable": True}))
            continue
        bare.append(_note_discovered(
            {"pid": pid, "argv": list(argv), "home": str(home), "ct": get_process_start_time(pid)}
        ))
    return bare, notices


# --------------------------------------------------------------------------- self-preservation

def _ppid(pid: int) -> int:
    with suppress(OSError, ValueError, IndexError):
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        return int(stat.rsplit(")", 1)[1].split()[1])
    return 0


def _escape_cgroup(unit: dict) -> bool:
    """Move this process (and its ancestors in the same unit, e.g. ``/update``'s bash wrapper)
    into a transient scope so stopping *unit* cannot kill it. True only when proven out: a
    membership that cannot be read (either side) keeps the unit running, since its stop would take
    this update down with it."""
    own, unit_cgroup = _pid_cgroup(), unit.get("cgroup")
    if own is None or not unit_cgroup:
        return False
    if not _inside(own, unit_cgroup):
        return True
    from gateway.status import looks_like_gateway_command_line
    pids, pid = [], os.getpid()
    while pid > 1 and pid != unit["pid"] and _inside(_pid_cgroup(pid), unit["cgroup"]):
        with suppress(OSError):
            cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
            if pid != os.getpid() and looks_like_gateway_command_line(cmdline):
                break
        pids.append(pid)
        pid = _ppid(pid)
    bus = "--user" if unit["scope"] == "user" else "--system"
    cmd = ["busctl", bus, "call", "org.freedesktop.systemd1", "/org/freedesktop/systemd1",
           "org.freedesktop.systemd1.Manager", "StartTransientUnit", "ssa(sv)a(sa(sv))",
           f"hermes-update-{os.getpid()}.scope", "fail", "2", "PIDs", "au", str(len(pids)), *map(str, pids),
           "Description", "s", f"hermes update (outside {unit['unit']} while it is paused)", "0"]
    with suppress(OSError, subprocess.SubprocessError):
        subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                   stdin=subprocess.DEVNULL, timeout=15, check=False)

    def _moved_out() -> bool:
        return (now := _pid_cgroup()) is not None and not _inside(now, unit_cgroup)

    return poll_until(_moved_out, 5.0, 0.1)


def _left_running(units: list[dict], jobs: list[dict]) -> tuple[list[dict], list[dict], list[str]]:
    """Drop the runtimes whose stop would kill this updater; name each one."""
    from hermes_cli.gateway import _is_pid_ancestor_of_current_process
    keep_units, keep_jobs, notices = [], [], []
    for unit in units:
        if _manage_cmd(unit["scope"]) is None:
            notices.append(f"  ↷ {unit['unit']} keeps running until after the update (stopping a system "
                           "unit needs root or passwordless sudo)")
        elif _escape_cgroup(unit):
            keep_units.append(unit)
        else:
            notices.append(f"  ↷ {unit['unit']} keeps running until after the update (this update could "
                           "not prove it runs outside that unit's cgroup)")
    for job in jobs:
        if (_is_pid_ancestor_of_current_process(job["pid"])
                or os.environ.get("XPC_SERVICE_NAME") == job["label"]):
            notices.append(f"  ↷ {job['label']} keeps running until after the update (this update runs "
                           "inside its launchd job)")
        else:
            keep_jobs.append(job)
    return keep_units, keep_jobs, notices


# --------------------------------------------------------------------------- stop / start

def _manage_cmd(scope: str) -> list | None:
    from hermes_cli.update_cmd_fleet import _needs_sudo, _sudo_noninteractive_ok
    cmd = ["systemctl", "--user"] if scope == "user" else ["systemctl"]
    cmd = cmd + ["--no-ask-password"]
    if scope == "system" and _needs_sudo(scope):
        sudo = ["sudo", "-n", *cmd]
        return sudo if _sudo_noninteractive_ok(cmd + ["show", "-p", "Id", "hermes-gateway"]) else None
    return cmd


def _scope_cmd(unit: dict) -> list:
    return ["systemctl", "--user"] if unit["scope"] == "user" else ["systemctl"]


def _stop_unit(unit: dict) -> None:
    """Stop *unit* through systemd. A stop job systemd is still running holds the pause unless
    the gateway is provably still up: its job outlives our client timeout (a cgroup child that
    ignores SIGTERM keeps it in ``deactivating`` for up to twice TimeoutStopSec), it keeps the
    supervisor from respawning the gateway, and a rollback ``start`` would only queue behind it
    and boot the gateway seconds before the checkout moves."""
    from hermes_cli.update_cmd_fleet import _unit_main_pid
    from hermes_cli.update_cmd_fleet_unit_budget import UNIT_JOB_STILL_RUNNING, run_unit_job
    cmd = _manage_cmd(unit["scope"])
    if cmd is None:
        raise PauseRefused(f"no privilege to stop system unit {unit['unit']}")
    result = run_unit_job(cmd, _scope_cmd(unit), "stop", unit["unit"], timeout=_STOP_TIMEOUT_S)
    if result.returncode == UNIT_JOB_STILL_RUNNING and not _alive(unit["pid"], unit.get("ct")) \
            and _unit_main_pid(_scope_cmd(unit), unit["unit"]) <= 0:
        return
    if result.returncode != 0:
        raise PauseRefused(f"systemctl stop {unit['unit']} failed: {(result.stderr or '').strip()}")


def unit_stop_pending(unit: dict) -> bool:
    """A systemd unit whose stop has not settled (``deactivating``, or a job still queued): a start
    now would queue behind it. Unreadable counts as pending; a launchd job is never held here."""
    from hermes_cli.update_cmd_fleet_unit_budget import _settled, unit_job_state
    return unit.get("kind") == "systemd" and not _settled(unit_job_state(_scope_cmd(unit), unit["unit"]))


def _start_unit(unit: dict) -> int:
    """Start *unit* through systemd; the new MainPID (raises when it does not come up). The unit
    gets the definition repair the restart it replaces ran first (``_restart_one_systemd_gateway_unit``)."""
    from hermes_cli.update_cmd_fleet import (
        _repair_unit_without_fatal_exit_park, _systemctl, _unit_main_pid, _wait_for_service_active,
    )
    from hermes_cli.update_cmd_fleet_unit_budget import run_unit_job
    cmd = _manage_cmd(unit["scope"])
    if cmd is None:
        raise RuntimeError(f"no privilege to start system unit {unit['unit']}")
    _repair_unit_without_fatal_exit_park(unit["unit"], unit["scope"])
    _systemctl(cmd + ["reset-failed", unit["unit"]], timeout=10)
    scope_cmd = _scope_cmd(unit)
    result = run_unit_job(cmd, scope_cmd, "start", unit["unit"], timeout=_STOP_TIMEOUT_S)
    if result.returncode != 0 or not _wait_for_service_active(scope_cmd, unit["unit"], timeout=15.0):
        raise RuntimeError(f"{unit['unit']} did not start: {(result.stderr or '').strip() or 'not active'}")
    return _unit_main_pid(scope_cmd, unit["unit"])


def _stop_job(job: dict, *, drained: bool = False) -> None:
    """Boot *job* out of launchd. *drained*: its gateway already exited through the drain; the
    bootout only keeps KeepAlive from serving the update."""
    from hermes_cli.gateway import _locate_launchd_gateway_service
    from hermes_cli.update_cmd_windows import _write_update_planned_stop_marker
    if not drained and job.get("home"):
        _write_update_planned_stop_marker(Path(job["home"]), job["pid"])
    result = subprocess.run(["launchctl", "bootout", f"{job['domain']}/{job['label']}"],
                            capture_output=True, text=True, encoding="utf-8", errors="replace",
                   stdin=subprocess.DEVNULL, timeout=90, check=False)
    _wait_gone([job["pid"]], 30.0)
    # KeepAlive may have respawned the drained gateway already: the job, not the old PID, decides.
    if result.returncode != 0 and (_locate_launchd_gateway_service(job["label"])[1] or 0) > 0:
        raise PauseRefused(f"launchctl bootout {job['label']} failed: {(result.stderr or '').strip()}")


def _start_job(job: dict) -> None:
    """Load and start *job*. The invoking profile's plist is regenerated first, as the restart it
    replaces does (``launchd_restart``); that refresh also loads it."""
    from hermes_cli.gateway import (
        _launchctl_bootstrap, _wait_for_launchd_service_pid, get_launchd_label, refresh_launchd_plist_if_needed,
    )
    if not (job["label"] == get_launchd_label() and refresh_launchd_plist_if_needed()):
        _launchctl_bootstrap(job["domain"], job["plist"], job["label"])
    subprocess.run(["launchctl", "kickstart", f"{job['domain']}/{job['label']}"],
                   capture_output=True, text=True, encoding="utf-8", errors="replace",
                   stdin=subprocess.DEVNULL, timeout=30, check=False)
    if not _wait_for_launchd_service_pid(job["label"], old_pid=job["pid"], timeout=15.0, domain=job["domain"]):
        raise RuntimeError(f"{job['label']} did not come back under launchd")


def _alive(pid: int, ct) -> bool:
    from gateway.status import _pid_exists, get_process_start_time
    try:
        if not _pid_exists(int(pid)):
            return False
    except Exception:  # health: allow BLE001 -- unknown liveness counts as alive (never relaunch a twin)
        return True
    return ct is None or get_process_start_time(int(pid)) in (None, ct)


def _wait_gone(pids, timeout: float, born: dict | None = None) -> set[int]:
    deadline = time.monotonic() + timeout
    live = set(pids)
    while live and time.monotonic() < deadline:
        live = {pid for pid in live if _alive(pid, (born or {}).get(pid))}
        if live:
            time.sleep(0.2)
    return live


def _isolated_owner(entry: dict) -> bool:
    """Use the running mode even after a config edit, and the recorded/configured mode while starting or offline."""
    from gateway.control_socket import identify_gateway
    from gateway.webapp_listener import has_isolated_owner_marker, webapp_settings
    from hermes_cli.config_backend import config_exists

    if not entry.get("home"):
        return False
    home = Path(entry["home"])
    pid = entry["pid"]
    identity = identify_gateway(home) or {}
    if identity.get("pid") == pid and "listener_pid" in identity:
        return True
    if has_isolated_owner_marker(home, pid):
        return True
    if identity.get("pid") == pid and identity.get("state") != "starting" and (
        identity.get("state") != "draining" or identity.get("api_origin")
    ):
        return False
    # Avoid initializing a legacy home (including a read-only one) to discover an absent opt-in.
    return config_exists(home / "config.yaml") and webapp_settings(home).isolate_listener


def _ask_to_drain(entry: dict) -> bool:
    """Ask the gateway over its control socket to finish its in-flight turns and exit; True on its
    ACK. That is the ``request_restart`` drain the post-update restart uses (SIGUSR1); SIGTERM,
    ``systemctl stop`` and ``launchctl bootout`` enter ``stop()`` at once and cut a turn off. No
    planned-stop marker on this path: the gateway's marker watcher takes that same immediate
    signal-stop path, and could fire before the request lands. The caller records the request
    (``mark_stop_sent``) BEFORE sending it, so a request that reaches the gateway after this update
    died still leaves the evidence that keeps the drained gateway's restart debt."""
    from gateway.control_socket import pause_gateway_for_update
    if not entry.get("home"):
        return False
    try:
        ack = pause_gateway_for_update(Path(entry["home"]))
    except Exception:  # health: allow BLE001 -- no answer is the pre-verb gateway: the fallback stop handles it
        return False
    if not isinstance(ack, dict) or (entry.get("_isolated_owner") and ack.get("pid") != entry["pid"]):
        return False
    if ack.get("pausing"):
        # An adopted pre-existing `/restart` belongs to that restart, not this update's controls.
        adopted = bool(ack.get("adopted_existing"))
        entry["_pause_owned"] = not adopted
        entry["_pause_adopted"] = adopted
        return True
    if ack.get("already_stopping"):
        entry["_pause_owned"] = False
        entry["_pause_adopted"] = False
        return True
    return False


def _stop_at_once(entry: dict) -> None:
    """The stop for a gateway that did not take the drain: its supervisor's, else marker + SIGTERM."""
    from hermes_cli.update_cmd_windows import _write_update_planned_stop_marker
    if entry.get("kind") == "systemd":
        _stop_unit(entry)
    elif entry.get("kind") == "launchd":
        _stop_job(entry)
    else:
        _write_update_planned_stop_marker(Path(entry["home"]), entry["pid"])
        with suppress(ProcessLookupError, PermissionError):
            os.kill(entry["pid"], signal.SIGTERM)


def _drain_budget() -> float:
    """The post-update restart's wait for a drained gateway (after-turn wait + stop drain + headroom)."""
    from hermes_cli.update_cmd_fleet import _gateway_drain_budget
    return _gateway_drain_budget()


def _cancel_waiting_gateways(
    token: dict,
    waiting: list[dict],
    owned_pauses: set[int],
    adopted_restarts: set[int],
    pre_stopping: set[str],
) -> None:
    """Cancel owned pauses / restore adopted restarts while keeping rollback debt for tearing-down peers."""
    from gateway.control_socket import cancel_gateway_update_pause

    still_waiting_pids = {str(e["pid"]) for e in waiting}
    drop_from_token: set[str] = {pid for pid in pre_stopping if pid in still_waiting_pids}
    for entry in waiting:
        pid = entry["pid"]
        home = entry.get("home")
        if pid in adopted_restarts:
            ack = None
            if home:
                with suppress(Exception):
                    ack = cancel_gateway_update_pause(Path(home), timeout=2.0)
            if isinstance(ack, dict) and ack.get("plan_restored") is True and _alive(pid, entry.get("ct")):
                drop_from_token.add(str(pid))
            continue
        if pid not in owned_pauses:
            continue
        ack = None
        if home:
            with suppress(Exception):
                ack = cancel_gateway_update_pause(Path(home), timeout=2.0)
        if isinstance(ack, dict) and ack.get("cancelled") is True and _alive(pid, entry.get("ct")):
            drop_from_token.add(str(pid))
    if drop_from_token:
        _drop_attempt_entries(token, [e for e in waiting if str(e["pid"]) in drop_from_token], owned_pauses)


def _stop_gateways(token: dict, entries: list[dict]) -> None:
    """Drain every gateway (bare ones SIGTERMed when they do not answer), then wait for all of them
    within one drain budget. A supervised gateway that exited through the drain is stopped through
    its supervisor at once: its exit 75 asks for a restart, which systemd honours after
    ``RestartSec=5`` and launchd immediately, still on the old tree. Past the budget a survivor still
    doing live work is left running with its restart pending (``_leave_running``) and the pause rolls
    back: the budget bounds this wait, never the gateway's work."""
    from hermes_cli import update_pause_record as pause_record
    from hermes_cli.update_cmd_drain_report import drain_progress_reporter
    if token.get("force"):
        from hermes_cli.update_cmd_force_stop import force_stop_gateways
        return force_stop_gateways(token, entries)
    budget, waiting, drained = _drain_budget(), [], set()
    owned_pauses, adopted_restarts, pre_stopping = set(), set(), set()
    for index, entry in enumerate(entries):
        pause_record.mark_stop_sent(token, entry["pid"])  # before the request: see _ask_to_drain
        if _ask_to_drain(entry):
            waiting.append(entry)
            drained.add(entry["pid"])
            # Distinguish gateways whose pause THIS update owns from adopted `/restart` waits
            # and gateways that were already stopping.
            if entry.get("_pause_owned", True):
                owned_pauses.add(entry["pid"])
            elif entry.get("_pause_adopted"):
                adopted_restarts.add(entry["pid"])
            else:
                pre_stopping.add(str(entry["pid"]))
        elif entry.get("_isolated_owner"):
            # Lost reply is not proof of a legacy gateway. Leave its recorded request owed;
            # neither a signal nor a replay beside a possibly live owner is safe.
            _drop_attempt_entries(token, entries[index + 1:])
            _cancel_waiting_gateways(token, waiting, owned_pauses, adopted_restarts, pre_stopping)
            raise OwnerStillLive(f"No confirmed pause from {_names([entry])}")
        else:
            _stop_at_once(entry)
            if not entry.get("kind"):
                waiting.append(entry)  # a SIGTERMed bare gateway is waited for like a drained one
    if not waiting:
        return
    from hermes_cli.update_cancel_gate import is_cancel_requested, record_pause_targets
    record_pause_targets(
        [
            {"home": str(e["home"]), "pid": int(e["pid"])}
            for e in waiting
            if e["pid"] in owned_pauses and e.get("home") and e.get("pid") is not None
        ],
    )
    print(f"  ⏳ Waiting up to {budget:.0f}s for in-flight turns on {_names(waiting)} to finish before the update...")
    ticks = [drain_progress_reporter(Path(e["home"]) if e.get("home") else None, budget_s=budget) for e in waiting]
    deadline = time.monotonic() + budget
    pause_record.mark_waiting(token, [e for e in waiting if e["pid"] in drained], deadline)
    try:
        while waiting and time.monotonic() < deadline:
            if is_cancel_requested():
                _cancel_waiting_gateways(token, waiting, owned_pauses, adopted_restarts, pre_stopping)
                raise UpdateCancelled("Update cancelled before modifying files")
            for entry in [e for e in waiting if not _alive(e["pid"], e.get("ct"))]:
                waiting.remove(entry)
                _disarm(entry)
            for tick in ticks if waiting else ():
                tick()
            time.sleep(0.2)
    finally:
        pause_record.mark_waiting(token, [], 0)  # before a rollback restarts siblings or files move
    killed = [e for e in waiting if e["pid"] not in drained]  # SIGTERMed (no drain verb): already stopping
    for entry in killed:
        with suppress(ProcessLookupError, PermissionError):
            os.kill(entry["pid"], getattr(signal, "SIGKILL", signal.SIGTERM))
    if left := _wait_gone([e["pid"] for e in killed], 10.0, {e["pid"]: e.get("ct") for e in killed}):
        raise PauseRefused("gateway PID(s) " + ", ".join(map(str, sorted(left))) + " did not stop")
    if live := [e for e in waiting if e["pid"] in drained]:
        if any(e.get("_isolated_owner") for e in live):
            _cancel_waiting_gateways(token, live, owned_pauses, adopted_restarts, pre_stopping)
            raise OwnerStillLive(f"{_names(live)} still running after {budget:.0f}s")
        _leave_running(token, live)
        raise PauseRefused(f"{_names(live)} still running live work past the {budget:.0f}s wait")


def _leave_running(token: dict, entries: list[dict]) -> None:
    """The wait ran out on gateways still doing live work. Nothing stops them: each holds the restart
    the drain asked for and takes it at its first idle moment, and its supervisor relaunches it on the
    new tree (a live process is not live work only when its loop is provably wedged: that one gets the
    bounded escalation). They leave the token, so the rollback neither restarts nor replays a second
    copy beside them; the pause then rolls back and the update continues unpaused."""
    from hermes_cli.gateway import GATEWAY_LOOP_WEDGED, _escalate_wedged_gateway, probe_gateway_loop_liveness
    from hermes_cli.update_cmd_drain_report import report_restart_left_pending
    for entry in entries:
        home = Path(entry["home"]) if entry.get("home") else None
        if probe_gateway_loop_liveness(entry["pid"], home=home) == GATEWAY_LOOP_WEDGED:
            print(f"  ⚠ {_names([entry])}: event loop is unresponsive — forcing a bounded stop")
            _escalate_wedged_gateway(entry["pid"])
            continue  # stopped: the rollback restarts it like any other paused entry
        report_restart_left_pending(_names([entry]), home, supervised=bool(entry.get("kind")))
        if entry.get("ct") is not None:
            _LEFT_PENDING[int(entry["pid"])] = entry["ct"]
            token["left_pending"] = [[pid, ct] for pid, ct in _LEFT_PENDING.items()]
        _drop_attempt_entries(token, [entry])


def _disarm(entry: dict) -> None:
    """A drained gateway exited: keep its supervisor from bringing it back during the update."""
    if entry.get("kind") == "systemd":
        _stop_unit(entry)
    elif entry.get("kind") == "launchd":
        _stop_job(entry, drained=True)


def _names(entries: list[dict]) -> str:
    return ", ".join(e.get("unit") or e.get("label") or f"gateway PID {e['pid']}" for e in entries)


def _gateway_on_home(home: str, exclude_pid: int, exclude_ct=None) -> tuple[str, int | None]:
    """Classify the verified gateway serving *home* relative to ``(exclude_pid, exclude_ct)``:
    ``("absent", None)``, ``("adopt", pid)``, ``("same", pid)``, or ``("unknown", pid)``.

    Uses the canonical identity reader (PID file + runtime lock, then the runtime status record),
    never a process scan: a replayed ``gateway run`` matches the process matcher for the moment
    before it finds the home already served and exits."""
    from gateway.status import get_process_start_time, live_gateway_pid_for_home
    try:
        pid = live_gateway_pid_for_home(Path(home))
    except Exception:  # health: allow BLE001 -- unreadable identity files: nothing proven to adopt
        return "absent", None
    if not pid:
        return "absent", None
    pid_i = int(pid)
    if pid_i != exclude_pid:
        return "adopt", pid_i
    if exclude_ct is None:
        return "unknown", pid_i
    actual = get_process_start_time(pid_i)
    if actual is None:
        return "unknown", pid_i
    return ("same" if actual == exclude_ct else "adopt"), pid_i


def _replay_env(home: str) -> dict:
    """The environment a replayed gateway starts with, as the restart watcher it replaces chose it
    (``_spawn_gateway_restart_watcher``): a named profile's gateway, replayed by an update launched
    under that same profile, inherits the launcher's environment (an exported bot token may be its
    only credential). The multiplexing root, and any home other than the launcher's, get that home's
    own secrets and none of the launcher's (``served_profile_child_env``)."""
    if (prepared := _REPLAY_ENVS.get(home)) is not None:
        return dict(prepared)
    from hermes_constants import get_default_hermes_root, get_routing_process_hermes_home
    from terminal_backends.local import build_subprocess_env, gateway_child_env
    target = Path(home).resolve()
    if target != get_default_hermes_root().resolve() and target == get_routing_process_hermes_home().resolve():
        return build_subprocess_env(scrub_secrets=False, inherit_profile_home=False, extra={"HERMES_HOME": home})
    return gateway_child_env(home)


def _bare_replay_env(home: str) -> dict:
    """The replayed gateway's env: no supervisor marker of the updater's (an ``/update`` sent to a
    launchd/systemd gateway carries them), or the replay believes the service launched it and skips
    the supervised-gateway guard (#73480). Its profile pin rides on."""
    from hermes_cli.gateway_runtime_start import strip_supervisor_markers
    env = strip_supervisor_markers(_replay_env(home))
    for leaked in ("HERMES_UPDATE_PAUSED", "_HERMES_GATEWAY"):
        env.pop(leaked, None)
    return env


def _relaunch_bare(entry: dict) -> int:
    """Replay a bare gateway from its recorded argv under its recorded home; the new PID once it
    is serving. A gateway already serving that home (an earlier attempt's) is adopted instead."""
    old_pid, old_ct = int(entry["pid"]), entry.get("ct")
    status, existing = _gateway_on_home(entry["home"], old_pid, old_ct)
    if status == "adopt" and existing is not None:
        return existing
    if status != "absent" and entry.get("_isolated_owner"):
        raise OwnerStillLive(f"Gateway PID {existing} still serves {entry['home']} without proving a new incarnation")
    logs = Path(entry["home"]) / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = _bare_replay_env(entry["home"])
    with open(logs / "gateway-update-resume.log", "ab") as log:
        proc = subprocess.Popen(list(entry["argv"]), env=env, stdin=subprocess.DEVNULL, stdout=log,
                                # detached-spawn: ok — resumes the paused gateway after an update; it must outlive the updater
                                stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
    deadline = time.monotonic() + _READY_TIMEOUT_S
    while time.monotonic() < deadline:
        poll_status, pid = _gateway_on_home(entry["home"], old_pid, old_ct)
        if poll_status == "adopt" and pid is not None:
            return pid  # the replay, or a gateway someone started meanwhile (the replay then exits 0)
        if proc.poll() is not None:
            raise RuntimeError(f"replayed gateway for {entry['home']} exited {proc.returncode} "
                               f"(see {logs / 'gateway-update-resume.log'})")
        time.sleep(0.5)
    raise RuntimeError(f"replayed gateway for {entry['home']} did not come up within {int(_READY_TIMEOUT_S)}s")


def _describe(token: dict) -> str:
    names = [u.get("unit") or u.get("label") for u in token.get("posix_units") or []]
    names += [f"gateway PID {u['pid']}" for u in token.get("unmapped") or [] if u.get("argv")]
    return ", ".join(names)


# --------------------------------------------------------------------------- the commit point

def pause_at_commit_point(*, listener_only: bool = False) -> str | None:
    """Stop this install's gateways before the first checkout move; once per run.

    For legacy gateways the pause is protection, not a gate. When it cannot complete
    (discovery or the durable record fails, a stop fails), the gateways run through the swap and
    the post-commit restart refreshes them, which is how POSIX updated before the pause existed.
    A cancellation, unsettled force stop or still-live isolated owner refuses the move. This
    refusal is sticky for the run and reaches the caller before git writes a file."""
    token = _RUN
    if token is None:
        return None
    if "posix_pause_verdict" not in token:
        token["posix_pause_verdict"] = _pause(token, listener_only=True) if listener_only else _pause(token)
    for entry in token.get("unmapped") or []:
        if entry.get("argv") and entry["home"] not in _REPLAY_ENVS:
            try:
                _REPLAY_ENVS[entry["home"]] = _replay_env(entry["home"])
            except Exception as exc:  # health: allow BLE001 -- the replay builds it again when it runs
                print(f"  ⚠ Could not prepare the restart environment for {entry['home']}: {exc}")
    return token["posix_pause_verdict"]


def _drop_attempt_entries(token: dict, entries: list[dict], owned: set[int] | None = None) -> None:
    """Drop this attempt's entries without erasing an earlier update's pending isolated restart."""
    current = {id(e) for e in entries}
    dropped = {str(e["pid"]) for e in entries if e.get("pid") is not None}
    owned_pids = {str(p) for p in owned or ()}
    owned_cts = {str(e["pid"]): e.get("ct") for e in entries if e.get("pid") is not None and str(e["pid"]) in owned_pids}

    def keep(u: dict) -> bool:
        pid_s = str(u.get("pid"))
        if pid_s not in dropped:
            return True
        same_owned = pid_s in owned_cts and u.get("ct") is not None and u.get("ct") == owned_cts[pid_s]
        return bool(u.get("_isolated_owner") and id(u) not in current and not same_owned)

    for key in ("posix_units", "unmapped"):
        token[key] = [u for u in token.get(key) or [] if keep(u)]
    token["unmapped_pids"] = [u["pid"] for u in token["unmapped"] if u.get("pid") is not None]


def _restore_dropped_identities(token: dict, prior: dict, attempt: list[dict]) -> None:
    """Restore an earlier incarnation's canonical birth stamp when this attempt's replacement was dropped."""
    identities = token.get("identities")
    if not isinstance(identities, dict):
        return
    remaining = [*(token.get("posix_units") or []), *(token.get("unmapped") or [])]
    attempt_ids = {id(e) for e in attempt}
    active_pids = {str(u["pid"]) for u in remaining if id(u) in attempt_ids and u.get("pid") is not None}
    kept_pids = {str(u["pid"]) for u in remaining if u.get("pid") is not None}
    for pid_s in {str(e["pid"]) for e in attempt if e.get("pid") is not None}:
        if pid_s in kept_pids and pid_s not in active_pids:
            if pid_s in prior:
                identities[pid_s] = prior[pid_s]
            else:
                identities.pop(pid_s, None)


def rollback_cancelled_pause(token: dict | None = None) -> None:
    """Resume gateways whose stop could not be cancelled (once exited) and sync/discharge pause debt."""
    from hermes_cli import update_pause_record as pause_record
    active = token if token is not None else _RUN
    if active is None:
        return
    active.pop("swap_committed", None)
    kept_iso = list(active.pop("kept_isolated_owners", None) or [])
    if kept_iso:
        _report_unswitched_isolated_listeners(
            active, kept_iso, reason="update was cancelled before committing a new checkout",
        )
    if not active.get("posix_stopped"):
        if not active.get("posix_units") and not active.get("unmapped"):
            active["resume_needed"] = False
        return
    remaining = [*(active.get("posix_units") or []), *(active.get("unmapped") or [])]
    live = [e for e in remaining if e.get("pid") is not None and _alive(e["pid"], e.get("ct"))]
    still_stopping: set[str] = set()
    if live:
        # Gateways still in token were NOT verified-cancelled (teardown was already underway):
        # wait briefly for them to finish exiting so we resume them cleanly without double-spawning.
        still_stopping = {
            str(pid)
            for pid in _wait_gone(
                [int(e["pid"]) for e in live],
                15.0,
                {int(e["pid"]): e.get("ct") for e in live},
            )
        }
    if still_stopping:
        # Resume any already-exited entries right away, but merge any sibling that failed to
        # restart back together with still-tearing-down entries before syncing durable debt.
        exited_subset = {
            **active,
            "posix_units": [u for u in active.get("posix_units") or [] if str(u.get("pid")) not in still_stopping],
            "unmapped": [u for u in active.get("unmapped") or [] if str(u.get("pid")) not in still_stopping],
        }
        failed_units: list[dict] = []
        failed_unmapped: list[dict] = []
        if exited_subset["posix_units"] or exited_subset["unmapped"]:
            try:
                resume_paused_set(exited_subset)
            except Exception as exc:  # health: allow BLE001 -- preserve failed-to-resume siblings in durable debt
                print(f"  ⚠ Could not restart every exited gateway after cancel ({exc}); keeping in recovery debt")
                failed_units = list(exited_subset.get("posix_units") or [])
                failed_unmapped = list(exited_subset.get("unmapped") or [])
            if exited_subset.get("resume_deferred"):
                failed_units = list(exited_subset.get("posix_units") or [])
                failed_unmapped = list(exited_subset.get("unmapped") or [])
        still_units = [u for u in active.get("posix_units") or [] if str(u.get("pid")) in still_stopping]
        still_unmapped = [u for u in active.get("unmapped") or [] if str(u.get("pid")) in still_stopping]
        active["posix_units"] = still_units + failed_units
        active["unmapped"] = still_unmapped + failed_unmapped
        active["unmapped_pids"] = [u["pid"] for u in active["unmapped"] if u.get("pid") is not None]
        pause_record.sync(active)
        return
    if active.get("posix_units") or active.get("unmapped"):
        try:
            resume_paused_set(active)
        except Exception as exc:  # health: allow BLE001 -- keep durable debt so recovery retries
            print(f"  ⚠ Could not restart every gateway after cancel ({exc}); next launch will recover them")
            pause_record.sync(active)
            return
        if active.get("resume_deferred"):
            pause_record.sync(active)
            return
    for restarted in _RESTARTED.values():
        restarted.clear()
    active["resume_needed"] = False
    active["posix_stopped"] = False
    with suppress(Exception):
        pause_record.discharge(active)


def _has_isolated(entries: list[dict]) -> bool:
    for entry in entries:
        if entry.get("_isolated_owner"):
            return True
        if entry.get("pid"):
            with suppress(Exception):
                if _isolated_owner(entry):
                    return True
    return False


def _split_live_isolated(token: dict, *, mutate: bool = True) -> dict[str, list[dict]]:
    """Use ``pause_record.split_draining`` to hold live isolated owners out of exit replay."""
    from hermes_cli import update_pause_record as pause_record

    units = token.get("posix_units") or []
    unmapped = token.get("unmapped") or []
    iso_units = [u for u in units if u.get("_isolated_owner")]
    iso_unmapped = [u for u in unmapped if u.get("_isolated_owner")]
    if not iso_units and not iso_unmapped:
        return {"posix_units": [], "unmapped": []}
    draining = pause_record.split_draining({**token, "posix_units": list(iso_units), "unmapped": list(iso_unmapped)})
    held_units, held_unmapped = draining["posix_units"], draining["unmapped"]
    if mutate and (held_units or held_unmapped):
        held_ids = {id(u) for u in held_units} | {id(u) for u in held_unmapped}
        token["posix_units"] = [u for u in units if id(u) not in held_ids]
        token["unmapped"] = [u for u in unmapped if id(u) not in held_ids]
        token["unmapped_pids"] = [e["pid"] for e in token["unmapped"] if e.get("pid") is not None]
    return {"posix_units": held_units, "unmapped": held_unmapped}


def _mark_isolated_targets(services: list[dict], manual: list[dict], target_pids: set[int]) -> None:
    unpausable = _UNPAUSABLE_ISOLATED.get()
    for entry in services + manual:
        if _isolated_owner(entry):
            entry["_isolated_owner"] = True
            if entry["pid"] not in target_pids:
                if unpausable is not None:
                    unpausable.append(entry)
                    continue
                raise OwnerStillLive(f"Cannot safely pause gateway PID {entry['pid']}. Stop it when idle and retry.")


def _runs_launching_turn(pid: int) -> bool:
    """Gateway *pid* runs the turn that launched this update. ``/update`` and the dashboard spawn the
    updater under a gateway too, but no turn waits on those: that gateway is paused."""
    from agent.turn_lineage import launched_by_hermes_turn
    from hermes_cli.gateway import _is_pid_ancestor_of_current_process
    return launched_by_hermes_turn() and _is_pid_ancestor_of_current_process(pid)


def _pause_targets(force: bool) -> tuple[list[dict], list[dict], list[str]]:
    """An unpausable owner still imports this checkout. Never quietly exclude it from the guard."""
    discovered: list[dict] = []
    scope_token = _DISCOVERED.set(discovered)
    try:
        units = _discover_systemd()
        discovered.extend(units)
        jobs = _discover_launchd()
        discovered.extend(jobs)
        services = units + jobs
        units, jobs, notices = _left_running(units, jobs)
        manual, more = _discover_bare({e["pid"] for e in services})
        discovered.extend(manual)
        if not force and (own := [u for u in units if _runs_launching_turn(u["pid"])]):  # force waits for nothing
            units = [u for u in units if u not in own]
            notices.append(f"  ↷ {_names(own)} keeps running until after the update (one of its chats "
                           "started this update); it restarts once its running work is done")
        supervised = units + jobs
        bare = [e for e in manual if not e.get("unpausable")]
        if not force:
            _mark_isolated_targets(services, manual, {e["pid"] for e in supervised + bare})
        return supervised, bare, notices + more
    except OwnerStillLive:
        raise
    except Exception as exc:  # health: allow BLE001 -- preserve known isolated owners across partial discovery failure
        if not force and _has_isolated(discovered):
            raise OwnerStillLive(
                f"Discovery failed after finding an isolated gateway ({exc}). Stop it when idle and retry."
            ) from exc
        raise
    finally:
        _DISCOVERED.reset(scope_token)


def stoppable_gateway_pids() -> set[int]:
    """Gateways ``--force`` can stop (:func:`_pause_targets`'s rule), asked without moving or stopping anything.
    One another supervisor runs, or a system unit without the privilege, finishes its work instead."""
    from hermes_cli.dashboard_procs import _process_ancestors
    units, jobs = _discover_systemd(), _discover_launchd()
    manual, _notices = _discover_bare({entry["pid"] for entry in units + jobs})
    services = {entry["pid"] for entry in [*(u for u in units if _manage_cmd(u["scope"]) is not None), *jobs]}
    # A service can run its gateway under a wrapper (the macOS job does): stopping it stops both.
    return services | {entry["pid"] for entry in manual
                       if not entry.get("unpausable") or not services.isdisjoint(_process_ancestors(entry["pid"]))}


def _rollback_guarded_pause(token: dict) -> None:
    from hermes_cli import update_pause_record as pause_record
    try:
        rollback_cancelled_pause(token)
    finally:
        if token.get("resume_needed"):
            # Keep live isolated owners owed for durable recovery instead of exit replay.
            token["resume_needed"] = False
            token["resume_deferred"] = "gateway pause not confirmed"
            pause_record.sync(token)


def _adopted_live_isolated(token: dict) -> list[dict]:
    if token.get("force"):
        return []
    draining = _split_live_isolated(token, mutate=False)
    return [*draining["posix_units"], *draining["unmapped"]]


def _reconcile_adopted_isolated(token: dict, adopted_live: list[dict], candidates: list[dict]) -> list[dict]:
    if not adopted_live:
        return []
    from hermes_cli import update_pause_record as pause_record

    identities = token.get("identities") or {}
    adopted_cts = {e["pid"]: identities.get(str(e["pid"])) for e in adopted_live}
    matched: set[int] = set()
    for entry in candidates:
        pid = entry["pid"]
        expected = adopted_cts.get(pid)
        if expected and pause_record.identity(pid)["ct"] == expected:
            entry["_isolated_owner"] = True
            matched.add(pid)
    return [e for e in adopted_live if e["pid"] not in matched]


def _discover_pause_targets(token: dict) -> tuple[list[dict], list[dict], list[str], list[dict], str | None]:
    adopted_live = _adopted_live_isolated(token)
    try:
        supervised, bare, notices = _pause_targets(bool(token.get("force")))
    except OwnerStillLive as exc:
        return [], [], [], adopted_live, f"Checkout unchanged: {exc}"
    except Exception as exc:  # health: allow BLE001 -- a discovery that cannot finish stops nothing unless isolated
        if adopted_live:
            return [], [], [], adopted_live, (
                f"Checkout unchanged: discovery failed ({exc}) while {_names(adopted_live)} is still running. "
                "Retry once idle.")
        print(f"  ⚠ Could not list the running gateways ({exc}); they keep running and are restarted after the update")
        return [], [], [], adopted_live, None
    if missing := _reconcile_adopted_isolated(token, adopted_live, supervised + bare):
        return [], [], notices, adopted_live, (
            f"Checkout unchanged: {_names(missing)} is still running from an earlier pause. Retry once idle.")
    return supervised, bare, notices, adopted_live, None


def _rollback_pause(token: dict, *, guarded: bool) -> None:
    if guarded:
        _rollback_guarded_pause(token)
    else:
        rollback_cancelled_pause(token)


def _append_unadopted(existing: list[dict], candidates: list[dict], adopted_ids: set[int]) -> list[dict]:
    seen = {str(u.get("pid")) for u in existing if id(u) in adopted_ids}
    return [*existing, *(e for e in candidates if str(e["pid"]) not in seen)]


def _token_root(token: dict) -> Path:
    if raw := token.get("target_root"):
        return Path(raw)
    from hermes_cli import update_pause_record as pause_record
    return pause_record.install_root()


def _snapshot_pre_update_runtime(token: dict, root: Path | None = None) -> None:
    if not isinstance(token, dict) or token.get("pre_update_runtime") is not None:
        return
    with suppress(Exception):
        from hermes_cli.update_listener_switch import capture_runtime_fingerprint
        token["pre_update_runtime"] = capture_runtime_fingerprint(root if root is not None else _token_root(token))


def _report_unreadable_birth_refusal(token: dict, bad_entry: dict, isolated: list[dict]) -> str:
    pid = bad_entry["pid"]
    _report_unswitched_isolated_listeners(
        token, [bad_entry], reason="cannot verify gateway birth identity; update left checkout unchanged",
    )
    others = [other for other in isolated if other is not bad_entry]
    if others:
        _report_unswitched_isolated_listeners(
            token, others,
            reason=f"update left checkout unchanged because gateway PID {pid} birth identity could not be verified",
        )
    return f"Checkout unchanged: Cannot verify gateway PID {pid} birth identity. Stop it when idle and retry."


def _defer_listener_only_isolated(
    token: dict, supervised: list[dict], bare: list[dict], unpausable: list[dict],
) -> tuple[list[dict], list[dict], str | None]:
    isolated = [e for e in [*supervised, *bare] if e.get("_isolated_owner")] + list(unpausable)
    if not isolated:
        return supervised, bare, None
    root = _token_root(token)
    pre_runtime = token.get("pre_update_runtime")
    if pre_runtime is None:
        with suppress(Exception):
            from hermes_cli.update_listener_switch import capture_runtime_fingerprint
            pre_runtime = capture_runtime_fingerprint(root)
    from gateway.status import get_process_start_time
    from hermes_cli.update_listener_switch import probe_listener_owner_eligible

    kept: list[dict] = []
    for entry in isolated:
        ct = get_process_start_time(entry["pid"])
        if ct is None:
            return [], [], _report_unreadable_birth_refusal(token, entry, isolated)
        candidate = {**entry, "ct": ct}
        if pre_runtime is not None:
            owner, block = probe_listener_owner_eligible(
                candidate, root=root, pre_runtime=pre_runtime, check_accept_on_disk=False, check_state_compat=False,
            )
            if block is None and owner is not None:
                candidate["_listener_instance_id"] = owner.get("instance_id")
                candidate["_listener_pid"] = owner.get("listener_pid")
            elif block is not None:  # may be eligible after the move (still starting): the pin must exist then
                candidate["_listener_pid"] = block.old_listener_pid
        kept.append(candidate)
    if not kept:
        return supervised, bare, None
    if pre_runtime is not None:
        token.setdefault("pre_update_runtime", pre_runtime)
    kept_ids = {e["pid"] for e in kept}
    token["kept_isolated_owners"] = kept
    token["resume_needed"] = True
    print(f"  ↻ Keeping live isolated Webapp gateway(s) running for compatible listener-only update: {_names(kept)}")
    return (
        [e for e in supervised if e["pid"] not in kept_ids],
        [e for e in bare if e["pid"] not in kept_ids],
        None,
    )


def _discover_for_pause(
    token: dict, *, listener_only: bool,
) -> tuple[list[dict], list[dict], list[str], list[dict], str | None]:
    allow_unpausable = listener_only and not token.get("force") and not _adopted_live_isolated(token)
    unpausable: list[dict] = []
    scope_token = _UNPAUSABLE_ISOLATED.set(unpausable) if allow_unpausable else None
    try:
        supervised, bare, notices, adopted_live, refusal = _discover_pause_targets(token)
    finally:
        if scope_token is not None:
            _UNPAUSABLE_ISOLATED.reset(scope_token)
    if refusal is not None or not allow_unpausable:
        return supervised, bare, notices, adopted_live, refusal
    supervised, bare, defer_refusal = _defer_listener_only_isolated(token, supervised, bare, unpausable)
    return supervised, bare, notices, adopted_live, defer_refusal


def _recover_failed_stop(token: dict, exc: Exception, *, guarded: bool) -> str | None:
    from hermes_cli import update_pause_record as pause_record
    if guarded:
        _rollback_guarded_pause(token)
        return f"Checkout unchanged: {exc}. Retry the update once all gateways are idle."
    print(f"  ⚠ Could not pause every gateway ({exc}); restarting them, the update continues without the pause")
    kept_iso = token.pop("kept_isolated_owners", None)
    try:
        resume_paused_set(token)
    except Exception as again:  # health: allow BLE001 -- still owed: completion restarts them after the deps
        print(f"  ⚠ {again}; they restart once the dependencies are synced")
    finally:
        if kept_iso is not None:
            token["kept_isolated_owners"] = kept_iso
    for restarted in _RESTARTED.values():
        restarted.clear()  # back on the OLD code: the post-commit fleet restart must refresh them
    pause_record.sync(token)
    if token.get("kept_isolated_owners"):
        token["resume_needed"] = True
    return None


def _pause(token: dict, *, listener_only: bool = False) -> str | None:
    from hermes_cli import update_pause_record as pause_record
    from hermes_cli.update_cancel_gate import is_cancel_requested
    if is_cancel_requested():
        print("  ✕ Update cancelled before modifying files.")
        return "Update cancelled before modifying files"
    # An adopted set an earlier ``--force`` left mid-stop: its unit reads MainPID 0, so discovery
    # skips it, and the swap plus the resume would start it behind that unfinished stop job.
    if held := [u for u in token.get("posix_units") or [] if u.get("stop_unsettled") and unit_stop_pending(u)]:
        return _abort_unsettled(token, f"{_names(held)} is still stopping from an earlier `hermes update --force`")
    supervised, bare, notices, adopted_live, refusal = _discover_for_pause(token, listener_only=listener_only)
    if refusal is not None:
        return refusal
    for line in notices:
        print(line)
    if not supervised and not bare:
        if token.get("kept_isolated_owners"):
            token["resume_needed"] = True
        return None
    from gateway.status import get_process_start_time
    from hermes_cli.update_cmd_windows import _planned_stop_marker_path
    before = copy.deepcopy(token)  # what this attempt may add; a failed record puts it back
    attempt = supervised + bare
    guarded = any(entry.get("_isolated_owner") for entry in [*attempt, *adopted_live])
    if guarded or token.get("kept_isolated_owners"):
        _snapshot_pre_update_runtime(token)
    for entry in attempt:
        entry["ct"] = get_process_start_time(entry["pid"])  # native birth stamp: what _alive compares
    adopted_ids = {id(e) for e in adopted_live}
    token["posix_units"] = _append_unadopted(token.get("posix_units") or [], supervised, adopted_ids)
    token["unmapped"] = _append_unadopted(token.get("unmapped") or [], bare, adopted_ids)
    token["unmapped_pids"] = [u["pid"] for u in token["unmapped"] if u.get("pid") is not None]
    # Recovery judges liveness by the canonical identity (``ct:<unix seconds>``), never the native stamp.
    prior_identities = dict(before.get("identities") or {})
    token["identities"] = {**prior_identities,
                           **{str(e["pid"]): pause_record.identity(e["pid"])["ct"] for e in attempt}}
    token["resume_needed"] = True
    try:
        pause_record.record_pause(token, None, [])
        pause_record.mark_stop_requested(
            token, [e["pid"] for e in supervised + bare],
            markers={e["pid"]: _planned_stop_marker_path(Path(e["home"])) for e in supervised + bare if e.get("home")})
    except Exception as exc:  # health: allow BLE001 -- no durable record, no stop
        # Nothing was stopped: this attempt's id must not arm the checkout's tree gate, whose
        # required record write would then refuse the update. An adopted obligation stays as it was.
        if token.get("pause_id") != before.get("pause_id"):
            with suppress(Exception):
                pause_record.discharge(token)
        token.clear()
        token.update(before)
        if guarded:
            return "Could not record the isolated gateway pause; retry before changing the checkout"
        print(f"  ⚠ Could not record the gateways to pause ({exc}); they keep running and are restarted after the update")
        return None
    # From here a refusal or a crash leaves the set owed: the command's own exit resume (registered
    # in ``_cmd_update_impl`` for this token), else the next launch's recovery, restarts it.
    token["posix_stopped"] = True
    try:
        try:
            _stop_gateways(token, attempt)
        finally:
            _restore_dropped_identities(token, prior_identities, attempt)
    except StopUnsettled as exc:
        return _abort_unsettled(token, str(exc))
    except UpdateCancelled as exc:
        print("  ✕ Update cancelled before modifying files.")
        _rollback_pause(token, guarded=guarded)
        return str(exc)
    except Exception as exc:  # health: allow BLE001 -- preserve the live owner or roll back the legacy pause
        return _recover_failed_stop(token, exc, guarded=guarded)
    except BaseException:
        if guarded:
            _rollback_guarded_pause(token)
        raise
    pause_record.sync(token)
    print(f"  ⏸ Paused for the update: {_describe(token)} (restarted after the dependency step)")
    return None


def _abort_unsettled(token: dict, why: str) -> str:
    """The commit point's refusal for a ``--force`` stop still in flight. A rollback start would
    queue behind that stop (or race the gateway still exiting) and the swap would follow, so neither
    runs: this process restarts nothing; the durable record stays owed for the next launch's
    recovery, which holds an entry until its process has exited and its unit's stop has settled."""
    from hermes_cli import update_pause_record as pause_record
    token["resume_needed"] = False  # no exit resume in this process (it would start behind the stop)
    for unit in token.get("posix_units") or []:
        if unit.get("kind") == "systemd":
            unit["stop_unsettled"] = True  # durable: recovery and the next update hold it while it stops
    token["resume_deferred"] = why  # ``sync`` keeps the record owed for the next launch
    pause_record.sync(token)
    return (f"--force could not finish stopping the gateways: {why}. The update stopped before "
            "changing the checkout; the stopped gateways restart at the next `hermes` command once "
            "their stop has completed, then run `hermes update --force` again")


# --------------------------------------------------------------------------- resume

def _restore_live_isolated(token: dict, draining: dict[str, list[dict]]) -> None:
    if not draining["posix_units"] and not draining["unmapped"]:
        return
    from hermes_cli import update_pause_record as pause_record

    token["posix_units"] = [*(token.get("posix_units") or []), *draining["posix_units"]]
    token["unmapped"] = [*(token.get("unmapped") or []), *draining["unmapped"]]
    token["unmapped_pids"] = [e["pid"] for e in token["unmapped"] if e.get("pid") is not None]
    token["resume_needed"] = False
    token["resume_deferred"] = "gateway pause not confirmed"
    token["resume_deferred_keys"] = sorted(pause_record._relaunch_keys(draining))


def _entry_profile_label(entry: dict) -> str | None:
    if isinstance(entry.get("profile"), str) and entry["profile"].strip():
        return entry["profile"].strip()
    if home := entry.get("home"):
        with suppress(Exception):
            from gateway.status import _profile_label_for_home
            return _profile_label_for_home(home) or None
    return None


def _record_kept_live_isolated(token: dict, entry: dict) -> None:
    stored = token.setdefault(
        "kept_live_isolated", {"units": [], "unit_pids": [], "labels": [], "pids": [], "profiles": []},
    )
    stored.setdefault("unit_pids", [])
    stored.setdefault("profiles", [])
    pid, ct = entry.get("pid"), entry.get("ct")
    if pid is not None and ct is None:
        from gateway.status import get_process_start_time
        ct = get_process_start_time(int(pid))
    if pid is not None and ct is not None:
        pair = [int(pid), ct]
        _KEPT_LIVE_ISOLATED["pids"][int(pid)] = ct
        if pair not in stored["pids"]:
            stored["pids"].append(pair)
    if entry.get("kind") == "systemd" and entry.get("scope") and entry.get("unit"):
        key = f"{entry['scope']}/{entry['unit']}"
        _KEPT_LIVE_ISOLATED["units"].add(key)
        if key not in stored["units"]:
            stored["units"].append(key)
        if pid is not None and ct is not None:
            _KEPT_LIVE_ISOLATED["unit_pids"][key] = (int(pid), ct)
            triple = [key, int(pid), ct]
            if triple not in stored["unit_pids"]:
                stored["unit_pids"].append(triple)
    elif entry.get("kind") == "launchd" and entry.get("label"):
        _KEPT_LIVE_ISOLATED["labels"].add(entry["label"])
        if entry["label"] not in stored["labels"]:
            stored["labels"].append(entry["label"])
    if (profile := _entry_profile_label(entry)) and pid is not None and ct is not None:
        _KEPT_LIVE_ISOLATED["profiles"][profile] = (int(pid), ct)
        triple = [profile, int(pid), ct]
        if triple not in stored["profiles"]:
            stored["profiles"].append(triple)


def _report_unswitched_isolated_listeners(token: dict, entries: list[dict], *, reason: str) -> None:
    if not entries:
        return
    from hermes_cli.update_listener_switch import format_listener_switch_status, make_deferred_listener_result
    stream = sys.stderr if token.get("recovery") else sys.stdout
    seen: set[tuple] = set()
    results = token.setdefault("listener_switch_results", [])
    for entry in entries:
        pid = entry.get("pid")
        key = (pid, entry.get("home"))
        if key in seen:
            continue
        seen.add(key)
        if pid is not None and not _alive(int(pid), entry.get("ct")):
            continue
        result = make_deferred_listener_result(entry, reason=reason)
        print(format_listener_switch_status(result), file=stream)
        results.append(result.to_dict())


def _handle_post_swap_isolated_listeners(token: dict, entries: list[dict]) -> None:
    token.pop("swap_committed", None)
    if not entries:
        return
    from hermes_cli.update_listener_switch import format_listener_switch_status, switch_isolated_listener_after_update
    root = _token_root(token)
    pre_runtime = token.get("pre_update_runtime")
    seen: set[tuple] = set()
    results = token.setdefault("listener_switch_results", [])
    for entry in entries:
        pid = entry.get("pid")
        key = (pid, entry.get("home"))
        if key in seen:
            continue
        seen.add(key)
        if pid is not None and not _alive(int(pid), entry.get("ct")):
            continue
        _record_kept_live_isolated(token, entry)
        result = switch_isolated_listener_after_update(entry, root=root, pre_runtime=pre_runtime)
        print(format_listener_switch_status(result))
        results.append(result.to_dict())
        if result.status == "replaced":
            entry["_listener_pid"] = result.new_listener_pid
            entry["_listener_switched"] = True


def _finish_isolated_listeners(token: dict, draining: dict[str, list[dict]]) -> None:
    if token.get("swap_committed") is True and not token.get("recovery"):
        kept_isolated = list(token.pop("kept_isolated_owners", None) or [])
        _handle_post_swap_isolated_listeners(
            token, [*draining["posix_units"], *draining["unmapped"], *kept_isolated],
        )
        return
    pending_iso = [*draining["posix_units"], *draining["unmapped"], *(token.get("kept_isolated_owners") or [])]
    if pending_iso:
        why = ("startup recovery does not perform automatic listener switching"
               if token.get("recovery") else "update did not commit a new checkout")
        _report_unswitched_isolated_listeners(token, pending_iso, reason=why)


def resume_paused_set(token: dict) -> None:
    """Start every paused runtime again; each leaves *token* only on its own verified start."""
    token.pop("resume_deferred", None)
    token.pop("resume_deferred_keys", None)
    token.pop("listener_switch_results", None)
    draining = _split_live_isolated(token)
    failures: list[str] = []
    restarted: list[str] = []
    kept_units = []
    try:
        for entry in token.get("posix_units") or []:
            try:
                if entry.get("kind") == "launchd":
                    _start_job(entry)
                    _RESTARTED["labels"].add(entry["label"])
                    name = entry["label"]
                else:
                    _RESTARTED["pids"].add(_start_unit(entry))
                    _RESTARTED["units"].add(f"{entry['scope']}/{entry['unit']}")
                    name = entry["unit"]
                restarted.append(name)
                token.setdefault("restarted_services", []).append(name)
            except Exception as exc:  # health: allow BLE001 -- one failed unit never keeps the others stopped
                failures.append(str(exc))
                kept_units.append(entry)
        token["posix_units"] = kept_units
        kept_bare = []
        for entry in token.get("unmapped") or []:
            if not entry.get("argv"):
                continue
            try:
                new_pid = _relaunch_bare(entry)
                _RESTARTED["pids"].add(new_pid)
                restarted.append(f"gateway PID {entry['pid']} → {new_pid}")
            except OwnerStillLive:
                draining["unmapped"].append(entry)
            except Exception as exc:  # health: allow BLE001 -- one failed replay never keeps the others stopped
                failures.append(str(exc))
                kept_bare.append(entry)
        token["unmapped"] = kept_bare
        token["unmapped_pids"] = [e["pid"] for e in kept_bare]
        token["profiles"] = {}
        if restarted:
            print(f"  ▶ Restarted paused gateway(s): {', '.join(restarted)}")
        _finish_isolated_listeners(token, draining)
        if failures:
            raise RuntimeError("Could not restart every paused gateway: " + "; ".join(failures))
        token["resume_needed"] = False
        if not draining["posix_units"] and not draining["unmapped"]:
            token["posix_stopped"] = False
    finally:
        _restore_live_isolated(token, draining)


def left_pending() -> dict[int, int]:
    """Gateways this run's pause left running with their restart pending: pid -> start time."""
    return _LEFT_PENDING


def is_left_pending(pid: int) -> bool:
    """*pid* is the very process the pause left running (same start time), not a recycled PID."""
    from gateway.status import get_process_start_time
    born = _LEFT_PENDING.get(pid)
    return born is not None and get_process_start_time(pid) == born


def adopt_left_pending(token: dict | None) -> None:
    """Restore the pause's left-pending gateways in the completion process (a fresh interpreter),
    so its fleet restart does not wait on the same busy gateway a second time. A pair whose process
    is gone or whose PID now belongs to another process (start time differs) is dropped."""
    from gateway.status import get_process_start_time
    for pid, ct in (token or {}).get("left_pending") or []:
        if ct is not None and get_process_start_time(int(pid)) == ct:
            _LEFT_PENDING[int(pid)] = ct


def kept_live_isolated() -> dict:
    """Isolated Webapp owners intentionally kept live after a swap (still need a runtime restart when idle)."""
    return _KEPT_LIVE_ISOLATED


def is_isolated_kept_live(pid: int) -> bool:
    """*pid* is an isolated Webapp owner kept live during this update, not confirmed exited or recycled."""
    born = _KEPT_LIVE_ISOLATED["pids"].get(pid)
    return born is not None and _alive(pid, born)


def kept_live_isolated_units() -> set[str]:
    """Scoped systemd unit keys kept live, filtered to live incarnations when a PID/start-time is pinned."""
    unit_pids = _KEPT_LIVE_ISOLATED["unit_pids"]
    return {u for u in _KEPT_LIVE_ISOLATED["units"] if u not in unit_pids or is_isolated_kept_live(unit_pids[u][0])}


def kept_live_isolated_profiles() -> set[str]:
    """Profile labels of kept-live isolated owners still matching their recorded PID/start-time."""
    return {p for p, (pid, _ct) in _KEPT_LIVE_ISOLATED["profiles"].items() if is_isolated_kept_live(pid)}


def unit_kept_live_isolated(key: str, main_pid_fn) -> bool:
    """True when *key* or the unit's live ``MainPID`` matches an identity-confirmed kept-live owner."""
    if key in kept_live_isolated_units():
        return True
    if not _KEPT_LIVE_ISOLATED["pids"]:
        return False
    main_pid = main_pid_fn()
    return main_pid > 0 and is_isolated_kept_live(main_pid)


def kept_live_isolated_abort_skips(plan, planned_profiles: set[str], service_matches_profile) -> tuple[set[str], set[str], bool]:
    """Return ``(profiles, units, has_live)`` for kept-live isolated owners excluded from abort recovery."""
    kept_profiles = kept_live_isolated_profiles()
    kept_units = kept_live_isolated_units()
    for runtime in getattr(plan, "runtimes", ()) or ():
        if getattr(runtime, "kind", None) != "gateway":
            continue
        pid = getattr(runtime, "pid", None)
        profile = getattr(runtime, "profile", None)
        if type(pid) is int and is_isolated_kept_live(pid) and isinstance(profile, str) and profile:
            kept_profiles.add(profile)
    for profile in planned_profiles:
        if any(service_matches_profile(profile, unit.split("/", 1)[-1]) for unit in kept_units):
            kept_profiles.add(profile)
    has_live = bool(kept_profiles or kept_units or any(is_isolated_kept_live(pid) for pid in _KEPT_LIVE_ISOLATED["pids"]))
    return kept_profiles, kept_units, has_live


def _adopt_saved_kept_live(saved: dict) -> None:
    for pid, ct in saved.get("pids") or ():
        if ct is not None and _alive(int(pid), ct):
            _KEPT_LIVE_ISOLATED["pids"][int(pid)] = ct
    pinned_units: set[str] = set()
    for key, pid, ct in saved.get("unit_pids") or ():
        key_s = str(key)
        pinned_units.add(key_s)
        if ct is not None and _alive(int(pid), ct):
            _KEPT_LIVE_ISOLATED["units"].add(key_s)
            _KEPT_LIVE_ISOLATED["unit_pids"][key_s] = (int(pid), ct)
            _KEPT_LIVE_ISOLATED["pids"][int(pid)] = ct
    _KEPT_LIVE_ISOLATED["units"].update(str(u) for u in saved.get("units") or () if str(u) not in pinned_units)
    _KEPT_LIVE_ISOLATED["labels"].update(str(lbl) for lbl in saved.get("labels") or ())
    for profile, pid, ct in saved.get("profiles") or ():
        if ct is not None and _alive(int(pid), ct):
            _KEPT_LIVE_ISOLATED["profiles"][str(profile)] = (int(pid), ct)
            _KEPT_LIVE_ISOLATED["pids"][int(pid)] = ct


def adopt_kept_live_isolated(token: dict | None) -> None:
    """Restore kept-live isolated owners in the completion child so fleet restart never kills them."""
    if not isinstance(token, dict):
        return
    saved = token.get("kept_live_isolated")
    if isinstance(saved, dict):
        _adopt_saved_kept_live(saved)
    for entry in token.get("kept_isolated_owners") or ():
        if isinstance(entry, dict):
            pid, ct = entry.get("pid"), entry.get("ct")
            if pid is not None and ct is not None and _alive(int(pid), ct):
                _record_kept_live_isolated(token, entry)


def already_restarted() -> dict:
    """What the early resume restarted on the new code in this process (for the fleet restart)."""
    return _RESTARTED

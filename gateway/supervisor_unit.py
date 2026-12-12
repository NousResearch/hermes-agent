"""The systemd service unit this gateway is the main process of.

Nothing in a Hermes home names the unit that runs its gateway unless Hermes installed that unit
itself under its conventional name. A client that finds no live gateway then starts an unmanaged
one, which takes the host lock while a differently named unit is between runs and keeps the
supervised gateway out (exit 75) until the unmanaged one idles out. The cgroup path plus a
``MainPID`` proof names the unit from inside the process, and ``gateway_state.json`` carries it
so clients wait for that unit instead of starting a rival.
"""

import logging
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Iterator, NamedTuple, Optional

logger = logging.getLogger(__name__)

# Bounds a hung manager, so the lookup thread always ends.
_PROBE_TIMEOUT_S = 5.0
_SYSTEMCTL_ERRORS = (OSError, subprocess.TimeoutExpired)


class ServiceUnit(NamedTuple):
    """``unit`` is a ``.service`` name; ``scope`` is ``user`` / ``system``, or None when the cgroup
    path does not say."""

    unit: str
    scope: Optional[str]


class ServiceUnitLookup(NamedTuple):
    """``unit`` once a service's live ``MainPID`` is proved to be the process. ``outside`` when the
    process provably is no service's main process. Neither when that could not be asked."""

    unit: Optional[ServiceUnit]
    outside: bool


def _cgroup_file(pid: int) -> Path:
    return Path(f"/proc/{pid}/cgroup")


def _run_systemctl(argv: list[str]) -> Optional[subprocess.CompletedProcess]:
    """One captured ``systemctl`` invocation; None when the binary is missing, slow, or fails to run."""
    try:
        return subprocess.run(
            argv, capture_output=True, text=True, encoding="utf-8", errors="replace",
            stdin=subprocess.DEVNULL, timeout=_PROBE_TIMEOUT_S, check=False)
    except _SYSTEMCTL_ERRORS:
        return None


def unified_cgroup_paths(pid: int) -> Iterator[str]:
    """Cgroup-v2 (``0::<path>``) paths of *pid*; nothing when there is no such file (every host
    without a unified cgroup hierarchy) or it is unreadable."""
    try:
        text = _cgroup_file(pid).read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return
    for line in text.splitlines():
        _, separator, path = line.strip().partition("::")
        if separator and path:
            yield path


def scope_of_cgroup_path(cgroup_path: str) -> Optional[str]:
    """``user`` / ``system`` from a cgroup path (``/user.slice/`` vs ``/system.slice/``), else None."""
    if "/system.slice/" in cgroup_path:
        return "system"
    if "/user.slice/" in cgroup_path:
        return "user"
    return None


def _managers_of(scope: Optional[str]) -> tuple[tuple[str, ...], ...]:
    """``systemctl`` arguments of every manager that may own a unit seen from *scope*. An unknown
    scope asks both, user first: a user unit must never be looked up through the system manager
    and mistaken for another unit of the same name."""
    return {"user": (("--user",),), "system": ((),)}.get(scope or "", (("--user",), ()))


def _main_pid(unit: str, manager: tuple[str, ...]) -> Optional[int]:
    """``MainPID`` of *unit* as *manager* reports it (read-only ``systemctl show``); None when the
    manager did not answer."""
    result = _run_systemctl(["systemctl", *manager, "show", unit, "--property=MainPID", "--value"])
    value = (result.stdout or "").strip() if result is not None and result.returncode == 0 else ""
    return int(value) if value.isdecimal() else None


def lookup_owning_service_unit(pid: int) -> ServiceUnitLookup:
    """Which systemd service *pid* is the main process of.

    A ``.service`` cgroup alone only says where the process was started: a gateway started by hand
    from a shell that itself runs under a unit (``cron.service``, tmux, an IDE service, the
    gateway's own terminal tool) sits in that unit's cgroup without being owned by it. So the unit
    is named only where its manager reports the process as its ``MainPID``, and the process is
    outside every unit when it sits in no ``.service`` cgroup or every manager concerned reports
    another one. A host without a unified cgroup hierarchy, or a manager that does not answer,
    proves neither.
    """
    paths = list(unified_cgroup_paths(pid))
    services = [(path.rsplit("/", 1)[-1], scope_of_cgroup_path(path))
                for path in paths if path.endswith(".service")]
    if not services:
        return ServiceUnitLookup(None, bool(paths))
    outside = True
    for unit, scope in services:
        answers = []
        for manager in _managers_of(scope):
            answer = _main_pid(unit, manager)
            if answer == pid:
                return ServiceUnitLookup(ServiceUnit(unit, scope), False)
            answers.append(answer)
        outside = outside and None not in answers
    return ServiceUnitLookup(None, outside)


SUPERVISOR_KEYS = ("supervisor", "supervisor_unit", "supervisor_scope")
# What THIS gateway states about its launch, once it owns this home's PID file; None until then.
_supervisor_fields: Optional[dict[str, Any]] = None
# Whether the lookup of a systemd gateway's unit is over: it named the unit, or proved that no
# service has this gateway as its main process.
_supervisor_lookup_ended = False
# The lookup naming a systemd gateway's unit, and when the last one started.
_supervisor_probe: Optional[threading.Thread] = None
_supervisor_probed_at = float("-inf")
_SUPERVISOR_REPROBE_S = 60.0


def own_supervisor_fields() -> dict[str, Any]:
    """``supervisor`` (and under systemd ``supervisor_unit`` / ``supervisor_scope``) of THIS gateway.

    A home served by a unit Hermes did not name (a NixOS module, a hand-written service) has no
    other record of which unit brings its gateway back: between two of that unit's runs a client
    finds no live gateway, starts an unmanaged one, and that one holds the host lock until it idles
    out while the unit restarts into exit 75. Only the gateway that owns this home's PID file
    answers: CLI callers and worker children write this file too, each from the launch context of
    its own unit (a dispatch timer is the ``MainPID`` of a oneshot service). A miss is not cached,
    since a booting gateway claims the PID file after its first status write. Under systemd nothing
    is stated until the lookup is over: until the unit is proved, the unit the gateway before
    recorded stands. A launch context that does not read states nothing and is read again.
    """
    global _supervisor_fields
    if _supervisor_fields is None:
        try:
            if os.environ.get("_HERMES_GATEWAY") != "1":
                return {}
            from gateway.status import get_running_pid

            if get_running_pid(cleanup_stale=False) != os.getpid():
                return {}
            from gateway.control_socket import _detect_supervisor

            _supervisor_fields = {"supervisor": _detect_supervisor()}
        except Exception:
            logger.debug("launch context of this gateway did not read", exc_info=True)
            return {}
    if _supervisor_fields["supervisor"] == "systemd" and not _supervisor_lookup_ended:
        _probe_supervisor_unit()
        return {}
    return _supervisor_fields


def _probe_supervisor_unit() -> None:
    """Name this gateway's unit from a thread: the service manager is asked wherever status is
    written from, the event loop included. A lookup that could not answer is repeated, at most once
    a minute: a slow manager must not leave the home without its unit for the rest of this run."""
    global _supervisor_probe, _supervisor_probed_at
    if _supervisor_probe is not None and _supervisor_probe.is_alive():
        return
    now = time.monotonic()
    if now - _supervisor_probed_at < _SUPERVISOR_REPROBE_S:
        return
    _supervisor_probed_at = now
    from agent.memory_provider import spawn_context_thread

    def probe() -> None:
        global _supervisor_fields, _supervisor_lookup_ended
        lookup = lookup_owning_service_unit(os.getpid())
        if lookup.unit is not None:
            _supervisor_fields = {"supervisor": "systemd", "supervisor_unit": lookup.unit.unit,
                                  "supervisor_scope": lookup.unit.scope}
        _supervisor_lookup_ended = lookup.unit is not None or lookup.outside

    _supervisor_probe = spawn_context_thread(probe, name="hermes-supervisor-unit")
    _supervisor_probe.start()


def recorded_supervisor_fields(record: Optional[dict[str, Any]]) -> dict[str, Any]:
    """The supervisor keys *record* carries as strings: they tell a client which unit brings the
    gateway back, so a fresh record keeps them until the next gateway states its own."""
    if not isinstance(record, dict):
        return {}
    return {key: record[key] for key in SUPERVISOR_KEYS if isinstance(record.get(key), str)}


def initial_runtime_status_state(path: Path, load_existing: bool) -> dict[str, Any]:
    """The snapshot ``gateway.status`` starts from at ``path``: the file's record when it is loaded,
    else a fresh record. The rest of the snapshot starts over; the supervisor of the home does not."""
    from gateway.status import _build_runtime_status_record, _read_json_file

    record = _read_json_file(path)
    if load_existing and record:
        return record
    return {**recorded_supervisor_fields(record), **_build_runtime_status_record()}


def with_own_supervisor(payload: dict[str, Any]) -> dict[str, Any]:
    """``payload`` with what this gateway states about its launch in place of the recorded keys,
    whole: updates are laid over the file, so a unit left from a systemd run must not outlive a
    switch to a gateway no unit brings back. ``payload`` as given until this gateway states any."""
    fields = own_supervisor_fields()
    if fields:
        payload.update(dict.fromkeys(SUPERVISOR_KEYS))
        payload.update(fields)
    return payload

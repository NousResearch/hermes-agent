"""Who owns the gateway role on THIS host, and which profiles does that one process serve?

Multiplex-only (Teknium ruling): exactly ONE ``hermes gateway run`` per host, multiplexing every
profile. Every reporting surface (doctor, ``cron status``, ``claw``, the dashboard liveness ladder)
used to ask a per-PROFILE question instead — "does *my* profile own a gateway process?" — and a
profile that is SERVED by the host gateway answered "no". That produced three user-visible lies:
"not running", "Per-profile gateways: 0/3 up", and a silently skipped destructive-action warning.

:func:`host_gateway_topology` answers the real question once, from
:mod:`gateway.host_rendezvous` (the authoritative host record the winning process publishes),
falling back to the default home's recorded ``served_profiles`` for a gateway that predates the
record. ``default`` is just another served profile here, never a special owner.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


def _normalized(name: Optional[str]) -> str:
    if not name:
        return ""
    # Late import: ``hermes_cli.profiles`` imports gateway modules back.
    from hermes_cli.profiles import normalize_profile_name

    return normalize_profile_name(name)


@dataclass(frozen=True)
class HostGatewayTopology:
    """The single gateway process on this host plus the profile roster it multiplexes.

    ``source`` names the rung that answered (``host_record`` / ``served_record``) — for logs and
    tests only; never branch product behaviour on it.
    """

    pid: int
    profiles: tuple[str, ...]
    source: str
    #: Home the process was launched from (its ``gateway_state.json`` lives there); None when the
    #: rung cannot tell, which readers resolve to the default root.
    home: Optional[Path] = None

    def serves(self, profile_name: Optional[str]) -> bool:
        """True when this host process ticks/serves ``profile_name`` (``default`` included)."""
        wanted = _normalized(profile_name)
        return bool(wanted) and wanted in {_normalized(p) for p in self.profiles}

    def describe(self) -> str:
        """``the host gateway (PID 42) serving profiles default, coder`` — one shared phrasing so
        doctor, cron status and the state.db holder lines cannot drift apart."""
        roster = ", ".join(self.profiles) if self.profiles else "an unknown profile set"
        return f"the host gateway (PID {self.pid}) serving profiles {roster}"


def _from_host_record() -> Optional[HostGatewayTopology]:
    from gateway import host_rendezvous as hr

    record = hr.read_record(hr.ROLE_GATEWAY)  # already drops stale/PID-reused records
    if record is None or not record.pid:
        return None
    # A record whose (pid, createTime) cannot be POSITIVELY matched is a candidate, never an owner
    # (``host_rendezvous`` contract): reporting an unprovable record as the live host gateway would
    # turn a leftover record into a permanent "running" lie on every surface. A record with no
    # recorded createTime is exactly that — ``_same_incarnation`` treats ``None`` as "matches", so
    # liveness_is_proven() would bless ANY process that happens to hold the recorded PID today.
    if record.create_time is None or not hr.record_names_live_owner(record):
        return None
    from gateway.host_attach import launched_by_other_tenant, record_home
    from hermes_constants import get_hermes_home

    # Another tenant root's gateway is a name collision, not this tenant's host process (#121352).
    if launched_by_other_tenant(record.home, get_hermes_home()):
        return None
    return HostGatewayTopology(pid=int(record.pid), profiles=tuple(record.profiles), source="host_record",
                               home=record_home(record))


def _from_served_record() -> Optional[HostGatewayTopology]:
    """A gateway started before the host record existed still publishes ``served_profiles`` into
    the default home's ``gateway_state.json``; that plus a proven-live PID is the same fact."""
    from hermes_cli.gateway_multiplex_served import live_default_gateway_pid, recorded_served_profiles

    pid = live_default_gateway_pid()
    if pid is None:
        return None
    served = recorded_served_profiles() or []
    roster = ["default"] + [str(p) for p in served if _normalized(p) != "default"]
    return HostGatewayTopology(pid=int(pid), profiles=tuple(roster), source="served_record")


_TOPOLOGY_CACHE_TTL_S = 1.0
_topology_cache_lock = threading.Lock()
_topology_cache: Optional[tuple[float, tuple, Optional[HostGatewayTopology]]] = None


def invalidate_host_topology_cache() -> None:
    """Forget the memoized topology (called on host record writes and tests)."""
    global _topology_cache
    with _topology_cache_lock:
        _topology_cache = None


def _file_sig(path: Path) -> Optional[tuple[int, int, int]]:
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size, st.st_ino)


def _topology_cache_key() -> Optional[tuple]:
    from gateway import host_rendezvous as hr
    from hermes_cli import gateway_multiplex_served as gms
    from hermes_constants import get_default_hermes_root, get_hermes_home

    if (
        _from_host_record is not _DEFAULT_FROM_HOST_RECORD
        or _from_served_record is not _DEFAULT_FROM_SERVED_RECORD
        or hr.read_record is not _DEFAULT_READ_RECORD
        or hr.record_names_live_owner is not _DEFAULT_RECORD_NAMES_LIVE_OWNER
        or gms.live_default_gateway_pid is not _DEFAULT_LIVE_DEFAULT_GATEWAY_PID
        or gms.recorded_served_profiles is not _DEFAULT_RECORDED_SERVED_PROFILES
    ):
        return None
    home = get_hermes_home()
    default_root = get_default_hermes_root()
    record_path = hr.record_path(hr.ROLE_GATEWAY) if hasattr(hr, "record_path") else None
    return (
        str(home),
        str(default_root),
        _file_sig(record_path) if record_path is not None else None,
        _file_sig(default_root / "gateway.pid"),
        _file_sig(default_root / "gateway_state.json"),
    )


def host_gateway_topology() -> Optional[HostGatewayTopology]:
    """The one live host gateway and its served profiles, or None when no gateway owns the role."""
    global _topology_cache
    key = None
    try:
        key = _topology_cache_key()
    except (OSError, RuntimeError, ValueError, TypeError):
        key = None
    if key is not None:
        now = time.monotonic()
        with _topology_cache_lock:
            cached = _topology_cache
            if cached is not None and cached[1] == key and (now - cached[0]) < _TOPOLOGY_CACHE_TTL_S:
                return cached[2]
    result: Optional[HostGatewayTopology] = None
    for rung in (_from_host_record, _from_served_record):
        topology = rung()
        if topology is not None:
            result = topology
            break
    if key is not None:
        with _topology_cache_lock:
            _topology_cache = (time.monotonic(), key, result)
    return result


_DEFAULT_FROM_HOST_RECORD = _from_host_record
_DEFAULT_FROM_SERVED_RECORD = _from_served_record
try:
    from gateway import host_rendezvous as _hr_init
    from hermes_cli import gateway_multiplex_served as _gms_init
    _DEFAULT_READ_RECORD = _hr_init.read_record
    _DEFAULT_RECORD_NAMES_LIVE_OWNER = _hr_init.record_names_live_owner
    _DEFAULT_LIVE_DEFAULT_GATEWAY_PID = _gms_init.live_default_gateway_pid
    _DEFAULT_RECORDED_SERVED_PROFILES = _gms_init.recorded_served_profiles
except (ImportError, AttributeError):  # pragma: no cover
    _DEFAULT_READ_RECORD = None
    _DEFAULT_RECORD_NAMES_LIVE_OWNER = None
    _DEFAULT_LIVE_DEFAULT_GATEWAY_PID = None
    _DEFAULT_RECORDED_SERVED_PROFILES = None


def host_gateway_serving(profile_name: Optional[str] = None) -> Optional[HostGatewayTopology]:
    """The host gateway when it serves ``profile_name`` (default: the active profile), else None."""
    topology = host_gateway_topology()
    if topology is None:
        return None
    if profile_name is None:
        from hermes_cli.profiles import get_active_profile_name

        profile_name = get_active_profile_name()
    return topology if topology.serves(profile_name) else None

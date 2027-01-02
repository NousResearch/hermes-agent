"""Validated, credential-free gateway endpoint discovery for local clients."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import ipaddress
import math
import os
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Literal
from urllib.parse import urlsplit

from hermes_cli.gateway_lock_repair import decided, holding, lock_decision
from hermes_cli.gateway_runtime_presocket import presocket_owner, unload_login_job

if TYPE_CHECKING:
    from gateway.runtime_contract import RuntimeState

# Total startup deadline a client waits for a cold daemon. A cold boot imports the whole
# runtime, seeds the skill library and warms the turn machinery: ~10-20 s on a loaded
# 32-core CI runner with dozens of sibling boots, where 30 s tipped every attaching client
# of a parallel e2e shard into `starting: deadline`. A minute is still a verdict, not a hang.
DEFAULT_ENSURE_TIMEOUT = 60.0


@dataclass(frozen=True)
class GatewayEndpoint:
    profile_id: str
    instance_id: str
    authority_epoch: int
    runtime_protocol: int
    api_origin: str
    supervisor: Literal["none", "systemd", "launchd", "windows", "external"]
    capabilities: frozenset[str]
    # Home whose control socket answers for this endpoint: the profile's own home, or the
    # default multiplexer's root when the profile is served by it.
    control_home: str | None = None
    # Commit the owner BOOTED from (its ``identify`` ``code_sha``); None when it cannot name one.
    # A gateway that outlived ``hermes update`` keeps serving old code, so an attaching client
    # compares this with its own checkout and restarts the owner instead of re-attaching it.
    code_sha: str | None = None
    # The owner was started with ``gateway run --sessions-only`` (the dashboard relay's on-demand
    # gateway): no messaging platforms, no cron ticker. A caller that wants the full gateway replaces it.
    sessions_only: bool = False


@dataclass(frozen=True)
class GatewayDiscovery:
    state: RuntimeState
    endpoint: GatewayEndpoint | None = None
    reason_code: str | None = None
    # Human-readable cause behind a bounded ``reason_code`` when the owner published one (the
    # multiplexer's park reason), or the redacted output tail of a start this call made that died
    # (``runtime_exited``), or why that gateway refused to start, in its own words
    # (``incompatible_saved_state``), or the unsafe local control node a discovery refused (path, owner uid or
    # mode, and the fix); never raw peer data.
    detail: str | None = None
    # The endpoint a gateway that is still logging in to its chat platforms offers local clients. Only
    # ``ensure_gateway_runtime(early=True)`` hands it out, as ``starting``/``early_attach`` with ``endpoint`` set.
    early: GatewayEndpoint | None = None


def endpoint_payload(endpoint: GatewayEndpoint) -> dict:
    """*endpoint* as a JSON-ready dict (capabilities sorted). ``sessions_only`` appears only when true,
    so the shape every existing reader and contract vector knows is unchanged for a full gateway."""
    payload = {**asdict(endpoint), "capabilities": sorted(endpoint.capabilities)}
    if not endpoint.sessions_only:
        del payload["sessions_only"]
    return payload


EARLY_ATTACH = "early_attach"


def attachable(result: GatewayDiscovery) -> bool:
    """Whether a client may attach to this discovery/ensure verdict.

    ``ready`` owners, plus a restart's after-turn wait (``draining``/``restart_wait``): that owner
    still owns its turns and must stay reachable to answer a parked approval/clarify (#139041).
    Shared by every client bootstrap (``connect_gateway`` and ``gateway_runtime_attach.attach_gateway``)."""
    if result.endpoint is None:
        return False
    from gateway.drain_control import RESTART_WAIT_REASON
    return result.state == "ready" or (result.state, result.reason_code) in {
        ("draining", RESTART_WAIT_REASON), ("starting", EARLY_ATTACH)}


def _early_offer(observed: GatewayDiscovery, early: bool) -> GatewayDiscovery:
    """*observed*, or for an *early* caller the attachable verdict of a full gateway of this very Hermes
    that is still logging in to its chat platforms."""
    from hermes_cli.version_info import code_sha
    offer = observed.early
    if not early or offer is None or offer.sessions_only or offer.code_sha != code_sha():
        return observed
    return GatewayDiscovery("starting", offer, reason_code=EARLY_ATTACH)


def _canonical_home(home: str | Path) -> str:
    return os.path.normcase(str(Path(home).expanduser().resolve()))


def gateway_profile_home(home: str | Path) -> Path:
    """The profile home whose gateway serves *home*: the home itself, or for a private overlay home
    (a task dir mirroring a profile through symlinks, its ``gateway.lock`` among them) the profile its
    lock names. A client compares the owner's ``profile_id`` with this, never the overlay path.
    Not normcased: ``profile_id`` keeps the owner's own spelling (Windows)."""
    with lock_decision(home) as repair:
        return _overlay_owner_home(Path(home).expanduser().resolve(), repair=repair)


class OverlayOutsideScope(Exception):
    """An overlay lock names an owner home outside the caller's ``within`` scope."""


def _overlay_owner_home(home: Path, *, repair: bool | None = None,
                        within: Callable[[Path], bool] | None = None) -> Path:
    """Return the owner named by a private overlay's gateway lock, if it has one.

    With *within*, an owner home that fails it raises :class:`OverlayOutsideScope` before that
    home or its lock is inspected or tightened (``resolve-profile`` stays inside its own root).
    *repair*: the request's ``lock_decision``, applied to the target lock as given; a caller that
    passes none (the previous release's ``control_resolve``) gets the held decision or the one for
    *home*, taken before the link is followed (``gateway_lock_repair.decided``)."""
    if os.name == "nt":
        return home
    from hermes_cli.gateway_runtime_discovery import DiscoveryError, _private_node
    repair = decided(home, repair)
    lock = home / "gateway.lock"
    try:
        # An overlay home intentionally shares only the owner's lock.  Do not turn an arbitrary
        # link into a profile alias: both homes and the target lock must meet ordinary discovery's
        # private-control checks.
        _private_node(home, kind="directory", home=True)
        target = lock.resolve(strict=True)
        if not lock.is_symlink() or target.name != "gateway.lock":
            return home
        if within is not None and not within(target.parent):
            raise OverlayOutsideScope(str(target.parent))
        _private_node(target.parent, kind="directory", home=True)
        _checked_lock(target, repair)
    except (FileNotFoundError, OSError, DiscoveryError):
        return home
    return target.parent


def _checked_lock(lock: Path, repair: bool) -> None:
    """Validate *lock* as discovery does, narrowing an upgraded same-owner lock only with *repair*.
    Without it only ``_private_node`` runs, which never writes, so a gateway still holding the previous
    release's discovery module (whose ``_private_lock`` always narrows) does not write either. Calls
    use the previous release's signatures."""
    from hermes_cli.gateway_runtime_discovery import _private_lock, _private_node
    if not repair:
        _private_node(lock, kind="file")
        return
    with holding(True):
        _private_lock(lock)


def _owner_state(home: Path, repair: bool) -> Literal["starting", "absent", "inaccessible"]:
    """``missing_owner_state`` under *repair*. Without it the lock is checked first, read-only: one
    that is not private reads ``inaccessible`` before any discovery module (the previous release's
    always narrows) touches it."""
    from hermes_cli.gateway_runtime_discovery import DiscoveryError, _private_node, missing_owner_state
    if not repair and os.name != "nt":
        try:
            _private_node(home / "gateway.lock", kind="file")
        except FileNotFoundError:
            return "absent"
        except (OSError, DiscoveryError):
            return "inaccessible"
    with holding(repair):
        return missing_owner_state(home)


def _endpoint(payload: dict, home: Path, control_home: Path | None = None) -> GatewayDiscovery:
    if type(payload.get("runtime_protocol")) is not int or payload["runtime_protocol"] != 1:
        return GatewayDiscovery("incompatible", reason_code="runtime_protocol")
    profiles = payload.get("served_profiles")
    if not isinstance(profiles, list):
        return GatewayDiscovery("inaccessible", reason_code="profile_mismatch")
    # Canonicalize BOTH sides: on Windows normcase lower-cases the served spelling, so a
    # caller's mixed-case Path (WorkerRPC) never matched and every worker saw owner_unavailable.
    wanted = _canonical_home(home)
    matches = [p for p in profiles if isinstance(p, dict)
               and isinstance(p.get("home"), str) and _canonical_home(p["home"]) == wanted]
    if len(matches) != 1 or not isinstance(matches[0].get("profile_id"), str) or not matches[0]["profile_id"]:
        return GatewayDiscovery("inaccessible", reason_code="profile_mismatch")
    state = payload.get("state")
    # A graceful restart's after-turn wait still owns its in-flight turns (#139041): it stays
    # ``draining`` (exit 6, never a fresh-start target) but carries its endpoint, so an interactive
    # client can attach to answer a turn parked on approval/clarify. New input queues for the next owner.
    from gateway.drain_control import RESTART_WAIT_REASON
    restart_wait = state == "draining" and payload.get("drain_reason") == RESTART_WAIT_REASON
    if state in {"starting", "draining", "conflict"} and not restart_wait:
        # An auto-started gateway ending through its idle exit names that, so its clients wait
        # for it to go and start a fresh one instead of reporting a refusal.
        idle = state == "draining" and payload.get("drain_reason") == "idle_exit"
        early = None
        if state == "starting" and payload.get(EARLY_ATTACH):
            early = _endpoint({**payload, "state": "ready", "capabilities": payload[EARLY_ATTACH]}, home, control_home).endpoint
        return GatewayDiscovery(state, reason_code="idle_exit" if idle else None, early=early)
    if state != "ready" and not restart_wait:
        return GatewayDiscovery("inaccessible", reason_code="invalid_runtime_state")
    capabilities = payload.get("capabilities")
    if (not isinstance(capabilities, list) or not all(isinstance(c, str) for c in capabilities)
            or "session-authority-v1" not in capabilities):
        return GatewayDiscovery("incompatible", reason_code="session_authority_unavailable")
    epoch, instance = payload.get("authority_epoch"), payload.get("instance_id")
    if type(epoch) is not int or epoch <= 0 or not isinstance(instance, str) or not instance:
        return GatewayDiscovery("inaccessible", reason_code="invalid_runtime_identity")
    origin = payload.get("api_origin")
    if not isinstance(origin, str):
        return GatewayDiscovery("inaccessible", reason_code="invalid_api_origin")
    try:
        parsed = urlsplit(origin)
        if (parsed.scheme not in {"http", "https"} or not parsed.hostname
                or parsed.username is not None or parsed.password is not None
                or parsed.path or parsed.query or parsed.fragment or not parsed.port
                or not ipaddress.ip_address(parsed.hostname).is_loopback):
            return GatewayDiscovery("inaccessible", reason_code="invalid_api_origin")
    except ValueError:
        return GatewayDiscovery("inaccessible", reason_code="invalid_api_origin")
    supervisor = payload.get("supervisor")
    if supervisor not in {"none", "systemd", "launchd", "windows", "external"}:
        return GatewayDiscovery("inaccessible", reason_code="invalid_supervisor")
    return GatewayDiscovery("draining" if restart_wait else "ready", GatewayEndpoint(
        profile_id=matches[0]["profile_id"], instance_id=instance,
        authority_epoch=epoch, runtime_protocol=1, api_origin=origin,
        supervisor=supervisor, capabilities=frozenset(capabilities),
        control_home=str(control_home) if control_home is not None else None,
        code_sha=code_sha if isinstance(code_sha := payload.get("code_sha"), str) and code_sha else None,
        sessions_only=payload.get("sessions_only") is True,
    ), reason_code=RESTART_WAIT_REASON if restart_wait else None)


def control_home_for(home: Path, endpoint: GatewayEndpoint | None) -> Path:
    """Home whose control socket mints tickets for *endpoint* (the multiplexer's for a served profile)."""
    if endpoint is not None and endpoint.control_home:
        return Path(endpoint.control_home)
    return home


def _starting_multiplexer_root(home: Path, *, repair: bool | None = None) -> Path | None:
    """The root whose reservation is pending AND whose boot policy would serve *home*, else None.
    A ``gateway.standalone: true`` secondary is never served by it, so a reserved (or ready) root
    must not make its client wait out the deadline instead of starting the profile's own owner.
    One uncached config parse plus a lock probe: call it once per ensure iteration."""
    from hermes_cli.gateway_runtime_multiplex import implied_host_root
    repair = decided(home, repair)  # for the home asked about, not the root
    root = implied_host_root(home)
    return root if root is not None and _owner_state(root, repair) == "starting" else None


def _standalone_multiplexer_reason(root: Path) -> str | None:
    """A live host's reason for not serving its named profiles, if it published one.

    A held root lock ordinarily means that a named profile should wait for its
    multiplexer.  A host which published a guard refusal is different: it is a
    standalone gateway and can never add the named profile during that boot. Read
    with the same liveness rules as ``hermes gateway status``'s standalone box.
    """
    from hermes_cli.gateway_multiplex_mode import recorded_standalone_reason
    reason = recorded_standalone_reason(root / "gateway_state.json")
    return reason[:500] if reason else None


def _awaited_root_refusal(home: Path, reserved: Path | None, waiting) -> str | None:
    """The live standalone refusal of a multiplexer root *home* is joining (``reserved``) or already
    awaits (in ``waiting``), else None. *home*'s own pending start is never a root."""
    roots = dict.fromkeys(root for root in (reserved, *waiting) if root is not None and root != home)
    return next(filter(None, map(_standalone_multiplexer_reason, roots)), None)


def _parked_by_multiplexer(payload: dict, home: Path) -> GatewayDiscovery | None:
    """A secondary the multiplexer could not serve (unusable store, home owned elsewhere) is
    published under ``parked_profiles`` (name -> reason). That is a terminal verdict for its
    clients: waiting for a ``served_profiles`` entry that will never appear is the wrong answer."""
    parked = payload.get("parked_profiles")
    if not isinstance(parked, dict):
        return None
    from hermes_cli.profiles import normalize_profile_name
    name = normalize_profile_name(home.name)
    reason = next((r for n, r in parked.items() if normalize_profile_name(str(n)) == name), None)
    if reason is None:
        return None
    return GatewayDiscovery("inaccessible", reason_code="profile_parked", detail=str(reason)[:500] or None)


def _refused_owner_verdict(exc: PermissionError) -> GatewayDiscovery | None:
    """The named refusal when the client proved the boundary from the control pipe, else None."""
    from gateway.runtime_bootstrap_windows import RefusedOwner
    if isinstance(exc, RefusedOwner):
        return GatewayDiscovery("inaccessible", reason_code=exc.reason_code, detail=str(exc))
    return None


def _served_by_multiplexer(home: Path, *, timeout: float) -> GatewayDiscovery | None:
    """A served secondary has no socket of its own: the default multiplexer's control socket
    answers for it, and its ``identify`` lists the home under ``served_profiles``. Only the
    multiplexer's live descriptor proves service; a held ``gateway.lock`` alone does not."""
    from hermes_cli.gateway_runtime_discovery import DiscoveryError, query_identify
    from hermes_cli.gateway_runtime_multiplex import multiplexer_root_for
    root = multiplexer_root_for(home)
    if root is None:
        return None
    try:
        payload = query_identify(root, timeout=timeout)
    except PermissionError as exc:
        # The multiplexer's pipe proved the boundary: name it for the secondary too (#140706), unless
        # the boot policy never serves this home (a standalone secondary starts its own gateway). Any
        # other refusal is "not served" before a config is read, as on POSIX, where none is proven.
        named = _refused_owner_verdict(exc)
        if named is None:
            return None
        from hermes_cli.gateway_multiplex_mode import host_serves_named_profile
        if host_serves_named_profile(root, home) is False:
            return None
        return named
    except (FileNotFoundError, ConnectionRefusedError):
        # No socket: a multiplexer that is down or still booting, or one too old to have a socket.
        from hermes_cli.gateway_runtime_multiplex import implied_host_root
        if presocket_owner(root) is None or implied_host_root(home) is None:
            return None
        return GatewayDiscovery("incompatible", reason_code="runtime_protocol")
    except (TimeoutError, DiscoveryError, OSError, ValueError, TypeError):
        return None
    result = _endpoint(payload, home, control_home=root)
    if result.state == "inaccessible" and result.reason_code == "profile_mismatch":
        return _parked_by_multiplexer(payload, home)  # else: the multiplexer does not serve this profile
    return result


_NATIVE_WINDOWS = os.name == "nt"


def _owner_pid(home: Path) -> int | None:
    """The PID a refusal may name: one of *home*'s gateway records whose process is provably that
    gateway, else None (the caller keeps the generic ``authorization``).

    Proof is the shared identity chain: alive, its recorded start time known and equal to the live
    one (a recycled PID differs), its recorded home not another profile's, and its live command line
    (or, when that is unreadable across the elevation boundary, its record) a gateway's. A stale
    ``gateway.pid`` falls through to ``gateway.lock`` instead of masking it."""
    from gateway.status import (
        _get_process_start_time,
        _live_pid_from_record,
        _read_json_file,
        _record_matches_live_gateway_pid,
        recorded_gateway_home_conflicts,
    )
    for name in ("gateway.pid", "gateway.lock"):
        record = _read_json_file(home / name, bare_pid_ok=True)
        pid = _live_pid_from_record(record)
        if pid is None or pid == os.getpid():
            continue
        recorded = record.get("start_time")
        if recorded is None or recorded != _get_process_start_time(pid):
            continue  # unverifiable or recycled: never name it
        if recorded_gateway_home_conflicts(record, expected_home=home):
            continue
        if not _record_matches_live_gateway_pid(record, pid):
            continue
        return pid
    return None


def _refused(home: Path, *, windows: bool = _NATIVE_WINDOWS) -> GatewayDiscovery:
    """The owner's control channel refused this same-user client. On Windows (*windows*, the host
    fact) name the boundary (an elevated owner, or one in another logon session) with its remedy
    instead of the generic ``authorization`` that reads as a credential failure (#139845, #140252)."""
    if windows and (pid := _owner_pid(home)) is not None:
        from gateway.runtime_bootstrap_windows import probe_refused_owner
        try:
            named = probe_refused_owner(pid)
        except OSError:
            named = None
        if named is not None:
            return GatewayDiscovery("inaccessible", reason_code=named[0], detail=named[1])
    return GatewayDiscovery("inaccessible", reason_code="authorization")


def _missing_owner_verdict(home: Path, *, repair: bool | None = None) -> GatewayDiscovery:
    """Discovery's verdict when no control socket answers for *home*: its lock state, plus the
    repair for a lock another user left behind. A lock held by a gateway too old to have a socket is
    ``incompatible``, not a start to wait for. The control socket's ``resolve-profile`` verb
    answers an unserved secondary with this same verdict."""
    state = _owner_state(home, decided(home, repair))
    if state == "starting" and presocket_owner(home) is not None:
        return GatewayDiscovery("incompatible", reason_code="runtime_protocol")
    if state == "inaccessible" and os.name != "nt":
        from gateway.runtime_ownership import unreadable_lock_recovery
        if detail := unreadable_lock_recovery(home / "gateway.lock"):
            return GatewayDiscovery(state, reason_code="foreign_stale_lock", detail=detail)
    return GatewayDiscovery(state)


def discover_gateway_endpoint(profile_home: str | Path, *, timeout: float = 2.0) -> GatewayDiscovery:
    """``_discover_gateway_endpoint`` under the request's ``lock_decision`` for *profile_home*."""
    with lock_decision(profile_home) as repair:
        return _discover_gateway_endpoint(profile_home, timeout=timeout, repair=repair)


def _discover_gateway_endpoint(profile_home: str | Path, *, timeout: float, repair: bool) -> GatewayDiscovery:
    """Read live control identity, preserving uncertainty instead of spawning.

    A named profile served by the default multiplexer resolves to the multiplexer's endpoint
    with ``profile_id`` = the profile's own home, so clients attach to it with that identity.
    """
    from hermes_cli.gateway_runtime_discovery import DiscoveryError, query_identify

    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")
    home = _overlay_owner_home(Path(_canonical_home(profile_home)), repair=repair)
    try:
        return _endpoint(query_identify(home, timeout=timeout), home)
    except (FileNotFoundError, ConnectionRefusedError):
        served = _served_by_multiplexer(home, timeout=timeout)
        if served is not None:
            return served
        return _missing_owner_verdict(home, repair=repair)
    except TimeoutError:
        return GatewayDiscovery("inaccessible", reason_code="control_timeout")
    except DiscoveryError as exc:
        # The code stays bounded; the detail names the local node, its owner or mode, and the fix.
        return GatewayDiscovery("inaccessible", reason_code=exc.reason, detail=exc.bounded_detail(500))
    except PermissionError as exc:
        named = _refused_owner_verdict(exc)  # the client proved the boundary from the control pipe (#140706)
        return named if named is not None else _refused(home)
    except (OSError, ValueError, TypeError):
        # Raw peer data, paths and URLs may contain secrets; report bounded codes.
        return GatewayDiscovery("inaccessible", reason_code="invalid_control_peer")


def _update_fenced(homes) -> bool:
    """True while an update owns the install, judged the way main's launchers and the Desktop
    judge ``.hermes-update-in-progress``: a live (or still being written) marker, or a dead or
    malformed one while the checkout lock is held (a killed update's tree still runs). A dead
    marker over a free lock is a killed update: it never blocks a launch.

    Read-only: a client never clears the updater's fence; the launch-time reclaim
    (``update_lock.read_live_update``) and the next update remove a dead marker. A marker that
    exists but cannot be read is unjudgeable and fences.
    """
    import time
    from hermes_cli import update_lock

    for fence_home in homes:
        path = fence_home / update_lock.MARKER_NAME
        try:
            raw = path.read_bytes()
            if not raw:
                # An exclusive first publish in flight (contract A3), not yet a dead claim.
                if time.time() - path.stat().st_mtime < update_lock.EMPTY_MARKER_GRACE_SECONDS:
                    return True
        except FileNotFoundError:
            continue
        except OSError:
            return True
        if update_lock.judge_marker(raw)[0] in {"live", "ours"} or update_lock.checkout_lock_held():
            return True
    return False


def _fenced_verdict(home: Path, timeout: float, *, elsewhere: bool) -> GatewayDiscovery:
    """What ensure answers while an update owns the install: the owner the update is waiting for,
    which still runs its turns and may hold one parked on approval/clarify (#139041), else
    ``update_paused``. That owner is in a restart wait whether it says so (``draining``) or keeps
    serving as ``ready`` until it is idle, which only the update's pause record tells apart from an
    owner running while files move (#159338). Discovery only: nothing is started or replaced.
    *elsewhere*: a plugin runs the profile elsewhere, so a local owner is never handed out."""
    if elsewhere:
        return GatewayDiscovery("draining", reason_code="update_paused")
    observed = discover_gateway_endpoint(home, timeout=timeout)
    if observed.state == "draining" and attachable(observed):
        return observed
    if observed.state == "ready" and observed.endpoint is not None:
        from gateway.drain_control import RESTART_WAIT_REASON
        from hermes_cli.update_pause_record import waiting_for_gateway
        if waiting_for_gateway(control_home_for(home, observed.endpoint)):
            return GatewayDiscovery("draining", observed.endpoint, reason_code=RESTART_WAIT_REASON)
    return GatewayDiscovery("draining", reason_code="update_paused")


_REPLACE_FAILED_DETAIL = "an older Hermes gateway still owns this profile after a stop; run: hermes gateway stop"
# ``draining`` reasons after which the owner is going away by itself: its own idle exit, or the
# older-Hermes owner this call just stopped. Ensure waits it out and starts the current owner.
_RETIRING = frozenset({"idle_exit", "replaced"})


def run_elsewhere_verdict(home: str | Path) -> GatewayDiscovery | None:
    """``inaccessible``/``profile_runs_elsewhere`` when a plugin runs the profile at *home* elsewhere."""
    from hermes_cli.profiles_run_elsewhere import run_elsewhere_for_home
    if (elsewhere := run_elsewhere_for_home(home)) is None:
        return None
    return GatewayDiscovery("inaccessible", reason_code="profile_runs_elsewhere", detail=elsewhere.message()[:500])


def _observe_replacing_stale(home: Path, deadline: float, replaced: set[Path] | None) -> GatewayDiscovery:
    """Discovery, except that a gateway an older Hermes left on this home is stopped once (like
    ``hermes gateway stop``) and reported as retiring; a refusal keeps ``incompatible`` + its remedy.
    A profile a plugin runs elsewhere is refused before discovery, so ``ensure`` neither starts it
    nor attaches to a host gateway that has not dropped it yet."""
    from hermes_cli.gateway_runtime_service import remaining
    if (refused := run_elsewhere_verdict(home)) is not None:
        return refused
    observed = discover_gateway_endpoint(home, timeout=remaining(deadline))
    if replaced is None or observed.state != "incompatible" or observed.reason_code != "runtime_protocol":
        return observed
    if home in replaced:
        return GatewayDiscovery("incompatible", reason_code="runtime_protocol", detail=_REPLACE_FAILED_DETAIL)
    from hermes_cli import gateway_runtime_replace as replace
    replaced.add(home)
    refusal = replace.replace_incompatible_owner(home, deadline=deadline)
    if refusal is not None:
        return GatewayDiscovery("incompatible", reason_code="runtime_protocol",
                                detail=replace.REFUSAL_DETAIL.get(refusal, _REPLACE_FAILED_DETAIL))
    return GatewayDiscovery("draining", reason_code="replaced")


def _upgrade_sessions_only(home: Path, observed: GatewayDiscovery, deadline: float,
                           replaced: set[Path] | None, *, full: bool) -> GatewayDiscovery:
    """A full-gateway caller found a ready ``--sessions-only`` owner (the dashboard relay's on-demand
    gateway): end it once, through the same planned stop the older-owner replace uses, and report it as
    retiring so ensure starts the full gateway (the installed service, or an unmanaged one). Any other
    owner, a second look at a home already replaced, or a refused stop returns *observed* (attach to it).
    Only for a *full* caller; any other caller attaches to every owner unchanged. A sessions-only owner
    with live work (a turn, a manual Run now, a delegation) or one that cannot say is never stopped: the
    caller attaches to it, and a later full start replaces it once idle."""
    endpoint = observed.endpoint
    if not full or replaced is None or home in replaced:
        return observed
    if observed.state != "ready" or endpoint is None or not endpoint.sessions_only:
        return observed
    if _owner_has_live_work(control_home_for(home, endpoint)):
        return observed
    from hermes_cli import gateway_runtime_replace as replace
    replaced.add(home)
    if replace.replace_incompatible_owner(home, deadline=deadline) is not None:
        return observed
    return GatewayDiscovery("draining", reason_code="replaced")


def _upgrade_older_package(home: Path, observed: GatewayDiscovery, deadline: float,
                           replaced: set[Path] | None, *, full: bool,
                           windows: bool = _NATIVE_WINDOWS) -> GatewayDiscovery:
    """A full-gateway caller on a packaged Windows install found a ready owner running from an
    older version of the same MSIX package family: stop it once when idle (via the planned stop)
    so ensure starts a gateway from the active package instead of attaching to an orphaned one.
    A busy owner, a newer package, another family/install, or a refused stop stays attached."""
    endpoint = observed.endpoint
    if not windows or not full or replaced is None or home in replaced:
        return observed
    if observed.state != "ready" or endpoint is None:
        return observed
    from hermes_cli import gateway_runtime_replace as replace
    control = control_home_for(home, endpoint)
    if not replace.owner_runs_older_package(control, deadline=deadline):
        return observed
    if _owner_has_live_work(control):
        return observed
    replaced.add(home)
    if replace.replace_incompatible_owner(home, deadline=deadline) is not None:
        return observed
    return GatewayDiscovery("draining", reason_code="replaced")


def _owner_has_live_work(control_home: Path) -> bool:
    """The ``active-work`` answer the lifecycle stop guard refuses on: live units, or no answer (unknown)."""
    from hermes_cli.gateway_lifecycle_guards import live_work
    work = live_work(control_home)
    return work is None or bool(work.get("active_agents") or work.get("active_work"))


def _spawn_mode(sessions_only: bool) -> dict:
    """``spawn_unmanaged_gateway``'s mode keywords; none for a full or plain idle-exit start."""
    return {"sessions_only": True} if sessions_only else {}


def ready_owner(profile_home: str | Path, *, timeout: float) -> GatewayDiscovery | None:
    """What a full-gateway ``ensure`` returns on its first look at a ready owner, else None: anything it
    would wait for, start, replace or refuse is ``ensure``'s own. Loads no service or start machinery."""
    from hermes_constants import get_default_hermes_root, get_process_hermes_home
    with lock_decision(profile_home) as repair:
        home = _overlay_owner_home(Path(_canonical_home(profile_home)), repair=repair)
        if _update_fenced({home, get_process_hermes_home(), get_default_hermes_root()}):
            return None
        if run_elsewhere_verdict(profile_home) is not None or run_elsewhere_verdict(home) is not None:
            return None
        observed = discover_gateway_endpoint(home, timeout=timeout)
    endpoint = observed.endpoint
    return observed if observed.state == "ready" and endpoint is not None and not endpoint.sessions_only else None


def _recorded_refusal(waiting: dict[Path, float]) -> GatewayDiscovery | None:
    """The refusal recorded in a home whose start this call awaits (home -> since when), else None. The refusing
    gateway writes it to every home it held; nothing else knows: the store does not, the same failure may have
    another cause and another build may read what this one cannot."""
    from hermes_cli.gateway_start_refusal import start_refusal_since
    for home, since in waiting.items():
        if refusal := start_refusal_since(home, since):
            return GatewayDiscovery("inaccessible", reason_code=refusal.reason_code, detail=refusal.detail)
    return None


def _failed_start(waiting: dict[Path, float], child, status: int | None, child_home: Path,
                  child_offset: int) -> GatewayDiscovery | None:
    """The verdict on a start that left no owner, else None to keep waiting. A recorded refusal is final even when
    a service manager starts it again. Otherwise only the exit *status* of the one start this call spawned is: it
    never launches a second one, and that start's own (redacted) output is the answer the user needs."""
    if refused := _recorded_refusal(waiting):
        return refused
    if status is None:
        return None
    from hermes_cli.gateway_runtime_start import startup_failure_report
    return GatewayDiscovery("inaccessible", reason_code="runtime_exited",
                            detail=startup_failure_report(child_home, child_offset, status, child.pid))


def _awaited_since(service, asked_at: float) -> float:
    """Since when a refusal explains the start this call is about to make: from now, or from the call's own
    beginning for a *service* already running, whose start was under way and is the one awaited."""
    import time
    return asked_at if service is not None and service.running else time.time()


def ensure_gateway_runtime(profile_home: str | Path, *, timeout: float | None = None,
                           idle_exit: bool = False, sessions_only: bool = False,
                           replace_existing: bool = True, early: bool = False) -> GatewayDiscovery:
    """``_ensure_gateway_runtime`` under the request's ``lock_decision`` for *profile_home*: the
    discoveries it runs for the resolved owner home reuse that decision. Update rollback sets
    ``replace_existing=False``: it may restore an absent gateway, never stop a new owner. ``early`` (Desktop,
    CLI, TUI): also answer with a gateway of this very Hermes whose chat platforms are still logging in."""
    with lock_decision(profile_home) as repair:
        return _ensure_gateway_runtime(profile_home, timeout=timeout, idle_exit=idle_exit,
                                       sessions_only=sessions_only, repair=repair, replace_existing=replace_existing,
                                       early=early)


def _ensure_gateway_runtime(profile_home: str | Path, *, timeout: float | None, idle_exit: bool,
                            sessions_only: bool, repair: bool, replace_existing: bool,
                            early: bool) -> GatewayDiscovery:
    """Ensure once; pending remains pending at deadline.

    ``timeout`` None: :data:`DEFAULT_ENSURE_TIMEOUT`, extended while the pending start's owner keeps
    burning CPU (a starved host), never past ``gateway_runtime_progress.MAX_ADAPTIVE_TIMEOUT``. An
    explicit ``timeout`` is a hard deadline (``hermes_cli.gateway_runtime_progress``).

    Never installs anything. The one owner it replaces is a gateway an older Hermes left running on
    this install's own home (``incompatible``/``runtime_protocol``, the upgrade case): it is stopped
    the way ``hermes gateway stop`` stops it, once, and the current one started like any absent
    owner, as a full gateway like the one it replaces. One that is working, another install's or a newer
    Hermes's gateway stays refused, with the reason in ``detail`` (``hermes_cli.gateway_runtime_replace``).
    A profile a plugin runs elsewhere is never started or attached to
    (``inaccessible``/``profile_runs_elsewhere``, the profile and plugin in ``detail``).

    A successful service command or Popen is not session readiness. After an
    owner/start request is observed this invocation never launches another.
    ``idle_exit``: an unmanaged daemon this call starts ends itself once idle (client entrypoints:
    chat, TUI, cron/kanban/ACP clients). A gateway that is ending that way reports ``draining``
    (``idle_exit``); this call waits for it to go and starts the replacement transparently.
    ``sessions_only`` (with ``idle_exit``): a daemon this call starts runs no messaging platform and no
    cron ticker (the dashboard's session relay). Any running owner is attached to unchanged, except
    that a full-gateway caller (``idle_exit`` and ``sessions_only`` both False: Desktop, ``hermes webapp``)
    replaces a ready sessions-only owner once, then starts the full gateway like an absent one.
    """
    import time
    from hermes_cli.gateway_runtime_service import (
        RuntimeStartError, discover_existing_gateway_service, remaining,
        start_existing_gateway_service,
    )
    from hermes_constants import get_default_hermes_root, get_process_hermes_home

    from hermes_cli.gateway_launchd_runtime import GatewayJob
    from hermes_cli.gateway_runtime_progress import StartRunway
    runway = StartRunway(timeout, DEFAULT_ENSURE_TIMEOUT)
    deadline = runway.deadline
    home = _overlay_owner_home(Path(_canonical_home(profile_home)), repair=repair)
    requested = False
    child = None
    child_home, child_offset = home, 0
    asked_at = time.time()
    # The homes whose pending start this call awaits (their owners are sampled), and since when a refusal
    # recorded there explains it.
    waiting: dict[Path, float] = {}
    # A gateway ending through its own idle exit is not a refusal: wait for it to go (its lock is
    # still held for a moment after its control socket closes, which reads as "starting"), then
    # start the replacement this call owes the client.
    retiring = False
    replaced: set[Path] | None = set() if replace_existing else None
    delay = 0.025
    try:
        while True:
            # The install-root marker also covers profiles.
            if _update_fenced({home, get_process_hermes_home(), get_default_hermes_root()}):
                elsewhere = run_elsewhere_verdict(profile_home) or run_elsewhere_verdict(home)
                return _fenced_verdict(home, remaining(deadline), elsewhere=elsewhere is not None)
            # Sampled before every probe, for the starts this call awaits (``waiting``: one it saw
            # pending, joined or started, multiplexer root included), so a probe that spent its whole
            # budget on a starved owner is still followed by a progress verdict. An owner never seen
            # starting (a wedged READY gateway, which may spin forever) is never sampled: its control
            # timeout is a deadline, as before. A progressing owner moves this loop's deadline, and a
            # macOS launchd job's, whose poll() would otherwise stop reporting an exit at the old one.
            deadline = runway.extend(tuple(waiting), child)
            if isinstance(child, GatewayJob):
                child.extend_deadline(deadline)
            # Poll BEFORE discovering: an exit observed first, then "absent", cannot be a child that
            # published its owner a moment later. A winning racer shows up as starting/ready instead.
            status = child.poll() if child is not None else None
            # The home as given too: resolving a link can lead out of the root, past its marker.
            observed = run_elsewhere_verdict(profile_home) or _observe_replacing_stale(home, deadline, replaced)
            observed = _upgrade_sessions_only(home, observed, deadline, replaced, full=not (idle_exit or sessions_only))
            observed = _upgrade_older_package(home, observed, deadline, replaced, full=not (idle_exit or sessions_only))
            if observed.reason_code == "control_timeout":
                continue  # the probe used its whole budget; the next one raises unless extended
            if observed.state == "draining" and observed.reason_code in _RETIRING:
                # An older gateway ran everything: its bots and cron must not end with it.
                sessions_only &= observed.reason_code != "replaced"
                retiring, requested, child = True, False, None
                waiting.clear()
                time.sleep(min(0.1, remaining(deadline)))
                continue
            observed = _early_offer(observed, early)
            if observed.endpoint is not None or observed.state not in {"absent", "starting"}:
                from hermes_cli.gateway_runtime_service import refresh_ready_owner_launcher
                refresh_ready_owner_launcher(home, observed)
                return observed
            if observed.state == "absent" and (failed := _failed_start(waiting, child, status, child_home, child_offset)):
                return failed
            if observed.state == "starting" and not retiring:
                requested = True
                waiting.setdefault(home, asked_at)
            if observed.state == "absent":
                retiring = False
            reserved = _starting_multiplexer_root(home, repair=repair) if observed.state == "absent" and not requested else None
            # Every pass, not only before joining: a root reserves before it publishes a standalone
            # refusal, and its CPU (now sampled) must not stretch a doomed wait.
            if reason := _awaited_root_refusal(home, reserved, waiting):
                return GatewayDiscovery("inaccessible", reason_code="profile_parked", detail=reason)
            # A default multiplexer that is still starting will serve this named profile; never
            # spawn a competing per-profile daemon while its reservation is pending.
            if reserved is not None:
                requested = True
                waiting[reserved] = asked_at
            if observed.state == "absent" and not requested:
                # A named profile the default multiplexer serves has no daemon of its own: start
                # (or await) the MULTIPLEXER. A per-profile spawn here would become a second owner
                # that blocks the multiplexer's next all-or-nothing reserve.
                from hermes_cli.gateway_runtime_multiplex import implied_host_root, multiplexer_serves_home
                target = multiplexer_serves_home(home) or home
                service = discover_existing_gateway_service(target, deadline=deadline)
                if service is None and target == home and (host := implied_host_root(home)) is not None:
                    # Main's guard refuses a named profile a gateway of its own unless it is standalone
                    # or already installed; with no multiplexer evidence yet, the host is still its owner.
                    target = host
                    service = discover_existing_gateway_service(target, deadline=deadline)
                # Runtime locks settle races remaining after this second probe.
                observed = discover_gateway_endpoint(home, timeout=remaining(deadline))
                if observed.state != "absent":
                    waiting.update(dict.fromkeys([home] if observed.state == "starting" else [], asked_at))
                    continue
                # Before the start: a service manager may block on it until it fails.
                asked_at = _awaited_since(service, asked_at)
                waiting = {target: asked_at}  # a start seen earlier is gone, and is not this one
                if service is not None:
                    start_existing_gateway_service(service, deadline=deadline)
                else:
                    from hermes_cli.gateway_runtime_start import spawn_unmanaged_gateway, stdio_log_size
                    unload_login_job(target, deadline=deadline)
                    child_home, child_offset = target, stdio_log_size(target)
                    child = spawn_unmanaged_gateway(target, deadline=deadline, idle_exit=idle_exit,
                                                    **_spawn_mode(sessions_only))
                requested = True
            # Never raises: an exhausted budget gets one more sample (top of loop) before its verdict.
            time.sleep(min(delay, max(0.0, deadline - time.monotonic())))
            # Capped low: each probe is a lock-file read or one local identify, and READY is noticed
            # within ~50 ms instead of up to 250 ms later on every cold start.
            delay = min(delay * 1.5, 0.05)
    except TimeoutError:
        return _recorded_refusal(waiting) or GatewayDiscovery("starting", reason_code="deadline")
    except RuntimeStartError as exc:
        return _recorded_refusal(waiting) or GatewayDiscovery(
            exc.state, reason_code=exc.reason, detail=exc.detail)
    except PermissionError:
        return _refused(home)
    except OSError:
        return GatewayDiscovery("inaccessible", reason_code="runtime_start_failed")

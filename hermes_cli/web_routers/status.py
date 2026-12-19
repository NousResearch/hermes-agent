"""Status dashboard routes: health, /api/status, system stats, curator, learning graph,
portal and diagnostics actions.

Extracted from ``hermes_cli.web_server``; app state and helpers are late-bound through
:mod:`hermes_cli.web_deps` (cycle-safe, monkeypatch-friendly).
"""

import concurrent.futures
import hashlib
import importlib
import json
import logging
import re
import asyncio
import os
import sys
import threading
import time
from fastapi import APIRouter, HTTPException, Request, Response
from hermes_cli.web_deps import LateState, late
from hermes_cli.web_server_gateway import _display_system_platform
from starlette.concurrency import run_in_threadpool
from gateway.status import (
    derive_gateway_busy, derive_gateway_drainable, normalize_updated_at, parse_active_agents,
    profile_platforms_from_multiplexer, resolve_gateway_liveness,
    retained_gateway_state,
    runtime_status_heartbeat_age_s, runtime_status_is_stale)
from gateway.status_served import local_liveness_pid
from hermes_cli import __release_date__
from hermes_cli.browser_connect import real_profile_blocker
from hermes_cli.config import get_config_path, get_env_path, is_managed
from hermes_cli.config_backend import supports_file_tooling
from hermes_cli.isolated_scope import isolated_launch_profile, scope_to_launch_profile
from hermes_cli.version_info import get_version_info
from hermes_constants import get_process_hermes_home, profile_name_for_home
from hermes_cli.web_models import UNSETTABLE_CONFIG_BLOCKS, CuratorPause, LearningNodeRef, LearningNodeEdit, DebugShareRequest
from hermes_cli.web_routers._common import config_scoped_to_thread, destructive_profile, scoped_to_thread
from hermes_cli.web_routers.status_public import redact_status_for_unverified
from pathlib import Path
from typing import Any, Dict, Optional

_log = logging.getLogger("hermes_cli.web_server")
router = APIRouter()
# Mounted separately by web_server so /api/logs keeps its original route-table position.
logs_router = APIRouter()

# Late-bound so a test's monkeypatch on the owning module wins at call time.
_collect_profile_gateway_topology_cached = late("_collect_profile_gateway_topology_cached", "hermes_cli.web_server_gateway")
_config_profile_scope = late("_config_profile_scope", "hermes_cli.web_server_profiles")
_dashboard_local_update_managed_externally = late("_dashboard_local_update_managed_externally", "hermes_cli.web_server_files")
_default_hermes_root_is_opt_data = late("_default_hermes_root_is_opt_data", "hermes_cli.web_server_files")
_load_configured_gateway_platforms = late("_load_configured_gateway_platforms", "hermes_cli.web_server_gateway")
_probe_gateway_health = late("_probe_gateway_health", "hermes_cli.web_server_gateway")
_require_token = late("_require_token")
_resolve_profile_dir = late("_resolve_profile_dir", "hermes_cli.web_server_profiles")
_resolve_restart_drain_timeout = late("_resolve_restart_drain_timeout", "hermes_cli.web_server_lifecycle")
_spawn_hermes_action = late("_spawn_hermes_action", "hermes_cli.web_server_gateway")
_ssh_runtime_intact = late("_ssh_runtime_intact")
app = LateState("app")  # the FastAPI instance (app.state.*)
check_config_version = late("check_config_version", "hermes_cli.config")
get_hermes_home = late("get_hermes_home", "hermes_cli.config")
_profile_cli_args = late("_profile_cli_args", "hermes_cli.web_server_profiles")
get_install_id = late("get_install_id")
get_running_pid_cached = late("get_running_pid_cached", "gateway.status")
get_runtime_status_running_pid = late("get_runtime_status_running_pid", "gateway.status")
served_profile_runtime = late("served_profile_runtime", "gateway.status_served")
load_config = late("load_config", "hermes_cli.config")
read_runtime_status = late("read_runtime_status", "gateway.status")
_open_session_db_for_profile = late("_open_session_db_for_profile", "hermes_cli.web_server_sessions")
_session_db_path_for_profile = late("_session_db_path_for_profile", "hermes_cli.web_server_sessions")


_STATUS_ACTIVE_SESSIONS_TIMEOUT = 0.75
# The count is a "sessions active in the last 5 min" garnish: a few seconds stale is invisible, while
# recounting per poll rebuilds the local lineage index each time on a fresh read-only handle (#155093).
_STATUS_ACTIVE_SESSIONS_TTL = 10.0
_status_count_flights: dict[Path, threading.Lock] = {}  # one count in flight per state.db
_status_counts: dict[Path, tuple[float, int]] = {}  # state.db path -> (monotonic time counted, count)
_GATEWAY_HEALTH_ROUTE_TIMEOUT = 1.0
_HEALTHY_PLATFORM_STATES = {"connected", "running", "ok"}


def _safe_call(mod, fn_name: str, default):
    try:
        fn = getattr(mod, fn_name, None)
        return fn() if callable(fn) else default
    except Exception:
        return default


def _fresh_count(db_path: Path) -> int | None:
    cached = _status_counts.get(db_path)
    if cached is not None and time.monotonic() - cached[0] < _STATUS_ACTIVE_SESSIONS_TTL:
        return cached[1]
    return None


def _count_status_active_sessions() -> int:
    """Best-effort status garnish. Opens read-only (via the shared stale-schema heal) so
    /api/status never routinely writes to state.db while another Hermes process uses it."""
    from persistence.conversation.sessions import SessionQuery, SessionWindow

    # The heal helper bootstraps a missing store; this garnish must not — on a fresh install
    # /api/status polls would otherwise create state.db before the user's first session.
    db_path = _session_db_path_for_profile(None)
    if not db_path.exists():
        return 0
    fresh = _fresh_count(db_path)
    if fresh is not None:
        return fresh
    # wait_for() in _status_active_sessions cancels the await, never this worker thread: without the
    # flight lock every poll behind a slow count starts another full count beside it (#160281).
    flight = _status_count_flights.setdefault(db_path, threading.Lock())
    if not flight.acquire(blocking=False):
        stale = _status_counts.get(db_path)
        return stale[1] if stale is not None else 0
    try:
        # A count may have finished between the read above and taking the lock.
        fresh = _fresh_count(db_path)
        if fresh is not None:
            return fresh
        store = _open_session_db_for_profile(None, read_only=True)
        try:
            sessions = store.sessions.list_sessions(SessionQuery(), SessionWindow(limit=50), compact_rows=True)
        finally:
            store.close()
        now = time.time()
        count = sum(1 for s in sessions if s.session.ended_at is None and (now - s.last_active) < 300)
        _status_counts[db_path] = (time.monotonic(), count)
        return count
    finally:
        flight.release()


async def _status_active_sessions() -> int:
    try:
        return await asyncio.wait_for(
            run_in_threadpool(_count_status_active_sessions),
            timeout=_STATUS_ACTIVE_SESSIONS_TIMEOUT)
    except TimeoutError:
        _log.debug("/api/status active session count exceeded %.2fs; returning 0",
                   _STATUS_ACTIVE_SESSIONS_TIMEOUT)
    except Exception as exc:
        _log.debug("/api/status active session count unavailable: %s", exc)
    return 0


@router.get("/api/ssh/ownership")
async def get_ssh_ownership(request: Request):
    from hermes_cli.web_server import _SSH_OWNER_NONCE
    _require_token(request)
    if not _SSH_OWNER_NONCE:
        raise HTTPException(status_code=404, detail="SSH ownership is not active")
    return {"ok": True, "sshOwnerNonce": _SSH_OWNER_NONCE, "protocolVersion": 1,
            "runtimeIntact": _ssh_runtime_intact()}


@router.get("/api/health")
async def get_health():
    """Lightweight process liveness for desktop/backend readiness probes.

    ``commit`` is the code this process BOOTED from (``get_version_info`` is cached at
    ``web_server`` import): Desktop refuses to attach to a backend whose commit differs from
    its checkout, so a serve that outlived ``hermes update`` is never re-adopted.
    """
    info = get_version_info()
    return {"ok": True, "version": info.base_version, "displayVersion": info.display_version,
            "commit": info.commit,
            "auth_required": bool(getattr(app.state, "auth_required", False))}


@router.get("/api/host/identity")
async def get_host_identity(request: Request):
    """Prove to an attaching `hermes serve`/`dashboard` WHO owns this port.

    The host rendezvous record names a (pid, port) owner, but a record cannot say whether that
    owner still holds the port: a graceful-shutdown window or an unrelated listener that
    inherited the port both look identical on disk. The attaching side dials this endpoint with
    the owner's 0600 token and attaches only when pid+role match. ``servesSpa`` is false for
    headless ``serve``, so a `hermes dashboard` user is never routed to a backend with no UI.
    """
    _require_token(request)
    # ``role`` is the host ROLE this process published (gateway/host_rendezvous.ROLE_SERVE, or
    # ROLE_DESKTOP_SERVE for a Desktop-owned child), not the launch mode: `hermes serve` and
    # `hermes dashboard` are one host role that differ in SPA.
    return {"ok": True, "protocolVersion": 1, "pid": os.getpid(),
            "role": getattr(app.state, "host_role", None) or "serve",
            "servesSpa": bool(getattr(app.state, "serves_spa", False))}


# The idle proof and retirement fence cover a standalone ``hermes serve`` child's ledgers only. On
# the gateway's listener the agent work lives on the runner, which retires through its own idle exit
# (``gateway/run_idle_exit.py``); there this route never proves idle nor takes the fence.
_GATEWAY_OWNS_LIFECYCLE = "gateway_owns_lifecycle"


def _mounted_on_gateway(request: Request) -> bool:
    return getattr(request.app.state, "gateway_runner", None) is not None


@router.get("/api/health/idle")
async def get_health_idle(request: Request):
    """Token-gated diagnostic snapshot; never a retirement permit. None means cannot prove idle."""
    from hermes_cli.web_server_idle_proof import idle_proof
    _require_token(request)
    if _mounted_on_gateway(request):
        return {"ok": True, "idle": False, "reason": _GATEWAY_OWNS_LIFECYCLE}
    return {"ok": True, **idle_proof()}


@router.post("/api/health/retirement")
async def post_health_retirement(request: Request):
    from hermes_cli.backend_retirement import retirement

    _require_token(request)
    if _mounted_on_gateway(request):
        return {"ok": False, "idle": False, "reason": _GATEWAY_OWNS_LIFECYCLE}
    try:
        body = await request.json()
    except ValueError:
        raise HTTPException(status_code=400, detail="JSON body required")
    if not isinstance(body, dict) or body.get("action") not in ("prepare", "commit", "cancel"):
        raise HTTPException(status_code=400, detail="action must be prepare, commit, or cancel")
    action = body["action"]
    if action == "prepare":
        return await run_in_threadpool(retirement.prepare)
    token = body.get("token")
    if not isinstance(token, str) or not token:
        raise HTTPException(status_code=400, detail="token required")
    return getattr(retirement, action)(token)


# Platform segment mirrors the Platform enum's normalized values: built-in members plus plugin
# directory names (lowercased), which allow hyphens as well as underscores (``reviewer:foo-bar``).
_STATUS_KEY_PLATFORM_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")


def _is_profile_platform_status_key(key: object) -> bool:
    """Accept only the runner's public ``<profile>:<platform>`` key grammar."""
    from hermes_constants import PROFILE_ID_RE

    if not isinstance(key, str):
        return False
    profile, sep, platform = key.partition(":")
    return bool(sep and PROFILE_ID_RE.fullmatch(profile) and _STATUS_KEY_PLATFORM_RE.fullmatch(platform))


def _status_platform_key_allowed(key: object, configured: set[str] | None) -> bool:
    """Whether a runtime-status platform key may appear publicly: namespaced
    ``<profile>:<platform>`` keys are validated against the grammar *unconditionally* (a
    failed config-set load must not fail open into projecting arbitrary keys from a
    process-local JSON file); plain keys are checked against the configured set when it
    loaded, passed through when it did not."""
    if not isinstance(key, str):
        return False
    if ":" in key:
        return _is_profile_platform_status_key(key)
    return configured is None or key in configured


# Per-entry writer-identity stamps (added by gateway.status.write_runtime_status for the
# aggregation ownership check) are process recon — the same class of detail as the
# auth-gated top-level ``gateway_pid`` — and must not project onto the public endpoint.
_PRIVATE_PLATFORM_ENTRY_KEYS = frozenset({"writer_pid", "writer_start_time"})


def _public_platform_entry(value: Any) -> Any:
    """Strip writer-identity stamps from a platform entry before projection."""
    if not isinstance(value, dict):
        return value
    return {k: v for k, v in value.items() if k not in _PRIVATE_PLATFORM_ENTRY_KEYS}


def _merge_profile_gateway_platforms(gateway_platforms: dict, profile_platforms: dict) -> dict:
    """Merge independent per-profile gateway platform states: hosts running separate gateway
    services per profile (``gateway_mode == "multiple"``) persist each profile's platform
    failures in its own ``gateway_state.json``, invisible to the machine-level probe NAS
    reads unless folded in under the validated ``<profile>:<platform>`` grammar. The active
    profile's own map is skipped (already present); existing keys are never overwritten."""
    try:
        from hermes_cli.profiles import get_active_profile_name
        active = get_active_profile_name()
    except Exception:
        active = "default"
    merged = dict(gateway_platforms)
    for prof, plats in (profile_platforms or {}).items():
        if prof == active or not isinstance(plats, dict):
            continue
        for key, value in plats.items():
            if not isinstance(key, str) or ":" in key or not isinstance(value, dict):
                continue
            namespaced = f"{prof}:{key}"
            if not _is_profile_platform_status_key(namespaced):
                continue
            merged.setdefault(namespaced, _public_platform_entry(value))
    return merged


# --- Gateway liveness detection --- Delegated to the single shared ladder in gateway.status so this
# endpoint and /api/messaging/platforms can never disagree about whether the gateway is up (they used to:
# sidebar "running" while the Channels page rendered "The gateway is not running"). When ?profile=<name> was
# given, scope PID and state reads to that profile's directory — gateway identity files (PID, lock, runtime
# status) are written to the per-profile home, not the process-level HERMES_HOME (see issue #69143). Plain
# /api/status keeps the exact zero-arg call so its behavior (and cache signature) is unchanged. The
# module-level probe references are handed to the resolver so the long-standing
# `monkeypatch.setattr(gateway.status, "get_running_pid_cached", ...)` seam used across the test-suite still
# intercepts them.
def _bounded_health_probe():
    """Health probe with the route's blocking-call budget preserved. The resolver only
    reaches this rung when the local PID probe came up empty, so the timeout is paid at
    most once per request and only in the cross-container case that needs it."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(_probe_gateway_health)
        try:
            return future.result(timeout=_GATEWAY_HEALTH_ROUTE_TIMEOUT)
        except concurrent.futures.TimeoutError:
            _log.warning("/api/status gateway health probe exceeded %.2fs; using local status",
                         _GATEWAY_HEALTH_ROUTE_TIMEOUT)
            return False, None
        except Exception:
            return False, None


def _project_gateway_platforms(gateway_platforms: dict, configured: set[str] | None,
                               gateway_running: bool, gateway_state) -> dict:
    """Public projection of a runtime's platform map (see ``_status_platform_key_allowed``
    for the key rules). A cleanly stopped gateway's platform states are stale noise and are
    cleared so a dead process can't report "connected"; a startup_failed gateway's FATAL
    entries are the diagnosis (credential collisions, auth failures) that the single
    exit_reason string can't express, so they are kept — upstream writer-identity/freshness
    filtering already dropped other processes' entries."""
    platforms = {key: _public_platform_entry(value) for key, value in gateway_platforms.items()
                 if _status_platform_key_allowed(key, configured)}
    if gateway_running:
        return platforms
    if gateway_state == "startup_failed":
        return {key: value for key, value in platforms.items()
                if isinstance(value, dict) and value.get("state") == "fatal"}
    return {}


async def _resolve_gateway_status(profile_dir: Optional[Path], health_url) -> dict[str, Any]:
    """Liveness + runtime-state readout (running/pid/state/platforms/exit_reason/updated_at
    plus the raw ``runtime`` document).

    Liveness is delegated to the shared ladder in gateway.status so this endpoint and
    /api/messaging/platforms can never disagree. With ``?profile=<name>`` PID/state reads are
    scoped to that profile's directory (gateway identity files live in the per-profile
    home); plain /api/status keeps the exact zero-arg call so its cache signature is
    unchanged. The module-level probe references are handed to the resolver so the
    ``monkeypatch.setattr(gateway.status, "get_running_pid_cached", ...)`` seam still intercepts.
    """
    local_runtime = (read_runtime_status(path=profile_dir / "gateway_state.json")
                     if profile_dir else read_runtime_status())

    def _probe_liveness_and_platforms():
        liv = resolve_gateway_liveness(
            profile_dir=profile_dir, runtime=local_runtime,
            health_probe=_bounded_health_probe if health_url else None,
            pid_probe=get_running_pid_cached, runtime_reader=read_runtime_status,
            runtime_pid_probe=get_runtime_status_running_pid)
        try:
            cfg_plats = _load_configured_gateway_platforms()
        except (OSError, RuntimeError, ValueError, TypeError):
            cfg_plats = None
        return liv, cfg_plats

    liveness, configured = await run_in_threadpool(_probe_liveness_and_platforms)
    gateway_running = liveness.running
    remote_health_body: dict | None = liveness.health_body

    # Prefer the detailed health endpoint response (has full state) when the local runtime
    # status file is absent or stale (cross-container).
    runtime = local_runtime
    if runtime is None and remote_health_body and remote_health_body.get("gateway_state"):
        runtime = remote_health_body
    # Unscoped, the profile is the process's own home (a pooled ``hermes --profile X serve``).
    own_home = profile_dir or get_process_hermes_home()
    if liveness.runtime is not None:
        # Served by the multiplexer: its record is this profile's runtime, with the profile's own
        # adapters under ``<profile>:<platform>`` re-keyed to the standalone shape.
        # Fold on the profile NAME, never ``profile_dir.name``: ``?profile=default`` resolves the
        # root itself, whose basename (``.hermes``) matched nothing and read as a named id (#123088).
        served_name = profile_name_for_home(own_home)
        runtime = {**liveness.runtime,
                   "platforms": profile_platforms_from_multiplexer(liveness.runtime, served_name or "")}
    elif local_liveness_pid(liveness) is not None:
        # The PID rung answers before the multiplexer rung, and a served profile's gateway.lock is
        # held by the multiplexer itself, so the ladder returns without its record while the
        # profile's own gateway_state.json may be a retired standalone gateway's (#139080). The
        # shared rule (also the messaging card's) picks the multiplexer record only when the lock
        # holder IS the multiplexer and the profile's own record proves no live gateway.
        try:
            runtime = await run_in_threadpool(
                served_profile_runtime, own_home, local_runtime, gateway_pid=local_liveness_pid(liveness)) or runtime
        except Exception:  # health: allow BLE001 -- status route must never 500; traceback is logged
            # A failed lookup keeps the profile's own record.
            _log.warning("/api/status multiplexer record lookup failed", exc_info=True)

    gateway_state = None
    gateway_platforms: dict = {}
    gateway_exit_reason = None
    gateway_updated_at = None
    gateway_heartbeat_stale_s = None
    if runtime:
        gateway_state = runtime.get("gateway_state")
        if not gateway_running:
            # Shared with /api/messaging/platforms: a durable operator stop outranks a retained
            # ``startup_failed`` / watchdog ``degraded`` (kept on disk for diagnostics), so the
            # overview does not alarm on it.
            gateway_state = retained_gateway_state(runtime)
        elif remote_health_body is not None and gateway_state in {None, "stopped"}:
            # The health probe confirmed the gateway is alive, but the local runtime status
            # file may be stale (cross-container): override so the badge is correct.
            gateway_state = "running"
        elif gateway_state in {"running", "degraded", "starting"} and runtime_status_is_stale(runtime):
            # Alive PID, but housekeeping stopped re-stamping the heartbeat: the loop or the
            # housekeeping thread wedged while the file still says 'running' (#113372). Same arm
            # as ``hermes gateway status`` so the sidebar strip and the CLI agree.
            gateway_heartbeat_stale_s = runtime_status_heartbeat_age_s(runtime)
        gateway_platforms = _project_gateway_platforms(
            runtime.get("platforms") or {}, configured, gateway_running, gateway_state)
        gateway_exit_reason = None if gateway_state == "stopped" else runtime.get("exit_reason")
        # Contract: gateway_updated_at is RFC3339 string | null, never a number. ``runtime``
        # may be the local gateway_state.json (legacy gateways wrote epoch floats; hand
        # edits can inject anything) or a remote /health/detailed body — normalize both.
        gateway_updated_at = normalize_updated_at(runtime.get("updated_at"))

    # No runtime info at all but the health probe confirmed alive (no shared volume).
    if gateway_running and gateway_state is None and remote_health_body is not None:
        gateway_state = "running"

    # A live multiplexer's record (the host's own, or the one serving this profile) names every
    # profile a restart would blip ("default, alpha, beta"); a standalone gateway's names none.
    shared_with = (runtime or {}).get("served_profiles") if gateway_running else None
    return {
        "runtime": runtime, "gateway_running": gateway_running, "gateway_pid": liveness.pid,
        "gateway_state": gateway_state, "gateway_platforms": gateway_platforms,
        "gateway_exit_reason": gateway_exit_reason, "gateway_updated_at": gateway_updated_at,
        "gateway_heartbeat_stale_s": gateway_heartbeat_stale_s,
        "gateway_shared_with": [str(p) for p in shared_with] if isinstance(shared_with, list) else None}


def _auth_registrations() -> dict[str, Any]:
    """One read of the dashboard-auth registry as ``{registry key: provider}``, in registration
    order. Both status projections (``auth_providers`` and ``auth_provider_issuers``) come from this
    single snapshot, keyed by the name ``get_provider`` dispatches on, never by re-reading
    ``provider.name``: a provider whose name later reports another provider's must not appear twice
    in one field and under its own key in the other."""
    try:
        from hermes_cli.dashboard_auth.registry import list_provider_entries
        return {entry.name: entry.provider for entry in list_provider_entries()}
    except Exception:  # health: allow BLE001 -- early startup: the registry is not importable yet
        return {}


def _auth_gate_status(registrations: dict[str, Any]) -> dict[str, Any]:
    """Dashboard auth gate readout: gate engaged, registered providers, and the RFC 8252
    native-app capability advertisement ``auth_flows`` the desktop reads to pick the
    system-browser + loopback + PKCE flow over the embedded-webview cookie flow. "cookie" is
    always available in gated mode; "native_pkce" when at least one interactive session
    provider is registered (token-only credentials such as drain, and provisioned-credential
    session providers such as session-token, don't count). Missing
    "native_pkce" ⇒ older gateway ⇒ desktop falls back automatically. ``peer_access`` is the
    peer-pass contract this agent takes on ``/api/peer`` (0: none), which the pass issuer reads."""
    auth_required = bool(getattr(app.state, "auth_required", False))
    auth_providers: list[str] = []
    auth_flows: list[str] = []
    peer_access = 0
    try:
        from hermes_cli.dashboard_auth import list_interactive_providers as _list_interactive_providers
        from hermes_cli.dashboard_auth.peer_pass import peer_access_contract
        auth_providers = list(registrations)
        peer_access = peer_access_contract()
        if auth_required:
            auth_flows.append("cookie")
            if _list_interactive_providers():
                auth_flows.append("native_pkce")
    except Exception:
        # Module not importable yet (early startup) — leave as [].
        pass
    return {"auth_required": auth_required, "auth_providers": auth_providers,
            "auth_flows": auth_flows, "peer_access": peer_access}


def _provider_issuer_id(key: str, provider) -> Optional[str]:
    """``provider.issuer_id`` read once; a plugin property that raises reports None rather than
    failing the public status probe."""
    try:
        issuer_id = provider.issuer_id
    except Exception:  # health: allow BLE001 -- a plugin property must not fail the public probe
        _log.debug("issuer_id of dashboard auth provider %r failed", key, exc_info=True)
        return None
    return issuer_id if isinstance(issuer_id, str) and issuer_id else None


def _loopback_gate_snapshot(request: Optional[Request], registrations: dict[str, Any]) -> dict[str, Any]:
    """What a supervisor on this machine needs to confirm the gate it relies on: the address this
    listener bound (``bound_host``) and each registered provider's public ``issuer_id`` (the Nous
    provider's effective client id). Only for a direct local connection
    (``is_direct_loopback_request``): a tunnel's callers arrive with the public Host or with
    forwarding headers. A local proxy that rewrites Host and strips those headers still passes,
    which is acceptable only because both values are public. Empty for any other caller.

    Issuers are keyed like ``auth_providers``, from the same ``_auth_registrations`` snapshot: a
    provider whose name later reports another provider's must not overwrite that provider's issuer."""
    from hermes_cli.web_server_boundary import is_direct_loopback_request

    if request is None or not is_direct_loopback_request(request):
        return {}
    bound_host = getattr(request.app.state, "bound_host", None)
    return {"bound_host": bound_host if isinstance(bound_host, str) and bound_host else None,
            "auth_provider_issuers": {key: _provider_issuer_id(key, provider)
                                      for key, provider in registrations.items()}}


def _nous_session_validity() -> str:
    """Nous bootstrap-session validity for the NAS health sweep: a hosted agent whose Nous
    auth dies terminally looks HEALTHY to every liveness probe yet every inference turn
    fails, and this is the ONLY signal that surfaces it (local auth-store state, no token
    needed). Best-effort: never let auth classification break the probe."""
    try:
        from hermes_cli.auth import get_nous_session_validity
        return get_nous_session_validity()
    except Exception:
        return "unknown"


_STORAGE_PROBE_CACHE_TTL_S = 2.0
_storage_probe_cache: dict[str, tuple[float, object, dict[str, Any]]] = {}
_fts_none_cache: dict[str, object] = {}


def _status_db_sig(db_path: Path) -> object:
    try:
        st = os.stat(db_path)
    except OSError:
        return None
    wal_mtime = None
    wal_size = None
    try:
        wst = os.stat(f"{db_path}-wal")
        wal_mtime, wal_size = wst.st_mtime_ns, wst.st_size
    except OSError:
        pass
    return (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size, wal_mtime, wal_size)


def _probe_state_db_cached(home: Path) -> dict[str, Any]:
    from gateway.readiness import _probe_state_db
    db_path = Path(home) / "state.db"
    sig = _status_db_sig(db_path)
    now = time.monotonic()
    key = str(db_path)
    cached = _storage_probe_cache.get(key)
    if (sig is not None and cached is not None
            and cached[1] == sig and now - cached[0] < _STORAGE_PROBE_CACHE_TTL_S):
        return cached[2]
    res = _probe_state_db(home)
    if sig is not None and res.get("status") == "ok":
        if len(_storage_probe_cache) >= 32:
            _storage_probe_cache.clear()
        _storage_probe_cache[key] = (now, sig, res)
    else:
        _storage_probe_cache.pop(key, None)
    return res


async def _component_health(gateway: dict[str, Any]) -> dict[str, Any]:
    """Component-level health rollup: counts and status enums only (public payload — no
    messages, paths or other detail that could carry secrets). The storage probe reuses the
    gateway readiness state_db check (read-only, 1s-bounded) off-loop."""
    from hermes_cli.web_server import DASHBOARD_HEALTH
    gateway_running, gateway_state = gateway["gateway_running"], gateway["gateway_state"]
    gateway_platforms = gateway["gateway_platforms"]
    components: dict[str, Any] = {
        "gateway": {
            "status": "ok" if gateway_running and gateway_state in {"running", "draining"} else "degraded",
            "state": gateway_state or ("running" if gateway_running else "stopped")},
        "dashboard": DASHBOARD_HEALTH.snapshot()}
    try:
        storage_check = await run_in_threadpool(_probe_state_db_cached, get_hermes_home())
        components["storage"] = {"status": storage_check.get("status", "degraded")}
        # The one reason enum consumers key off; same latch as readiness and the session lists.
        if storage_check.get("detail") == "corrupt":
            components["storage"]["reason"] = "corrupt"
    except Exception:
        components["storage"] = {"status": "degraded"}
    # ``disabled`` entries are platforms the multiplexer deliberately does not run for a served profile
    # (shared ingress owned by the default) — informational, never a degraded verdict.
    platform_states = [str(value.get("state") or value.get("status") or "").lower()
                       for value in gateway_platforms.values() if isinstance(value, dict)]
    platform_states = [state for state in platform_states if state != "disabled"]
    connected = sum(1 for state in platform_states if state in _HEALTHY_PLATFORM_STATES)
    components["platforms"] = {"status": "ok" if connected == len(platform_states) else "degraded",
                               "configured": len(platform_states), "connected": connected}
    return components


def _advisory_pressure_sync(home: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, mod_name, fn_name in (("memory", "gateway.memory_status", "collect_memory_status"),
                                   ("disk", "gateway.disk_status", "collect_disk_status")):
        try:
            collect = getattr(importlib.import_module(mod_name), fn_name)
            out[key] = collect(home)
        except (ImportError, AttributeError, OSError, RuntimeError, ValueError, TypeError):
            out[key] = {"pressure": "unknown"}
    try:
        _rebuild = _fts_rebuild_status()
        if _rebuild is not None:
            out["fts_rebuild"] = _rebuild
    except (OSError, RuntimeError, ValueError, TypeError):
        logging.getLogger(__name__).debug("Could not read FTS rebuild status", exc_info=True)
    return out


async def _advisory_pressure(status: dict[str, Any], home: Path) -> None:
    """Memory / disk pressure rollups + deferred FTS rebuild progress (coarse numbers/enums
    only; public payload). Deliberately NOT folded into components/overall: pressure is
    advisory, not a liveness verdict, and flipping ``overall`` on it would page NAS's
    availability sweep for a condition the valve is already handling. Read-only, never raise.
    """
    status.update(await run_in_threadpool(_advisory_pressure_sync, home))


def _status_local_reads() -> dict[str, Any]:
    """The probe's synchronous local reads: the raw config.yaml stamp, the install method, the
    auth store and (first call only) git provenance. Run on a worker thread: on the event loop that
    also serves the session WebSocket they stalled every Desktop request behind the disk (#143561)."""
    current_ver, latest_ver = check_config_version()
    return {"version": get_version_info().base_version, "config_version": current_ver,
            "latest_config_version": latest_ver,
            "can_update_hermes": not _dashboard_local_update_managed_externally(),
            "nous_session_valid": _nous_session_validity()}


#: What the Portal stamps on every agent it runs (``HERMES_HOSTING``).
_NOUS_CLOUD_HOSTING = "nous_cloud"


def _hosted_webapp_move() -> Optional[dict[str, Optional[str]]]:
    """Where a Hermes Cloud agent's dashboard is moving: the Webapp's ``state`` and, once the
    gateway serves it, its public ``url``. None anywhere else.

    ``ready`` is the gateway serving the Webapp its config asks for, ``starting`` one still coming
    up or not yet restarted onto that config, ``down`` one that is stopped or cannot serve it, and
    ``not_available`` an agent whose Webapp the Portal has not turned on. Cloud is the Portal's own
    stamp, or the hosted ``/opt/data`` layout with the Webapp the Portal seeds: the Docker image
    shares that layout, so there the layout alone says nothing."""
    # health: allow HX002 -- read-only deployment stamp the Portal sets on its agents, not a setting; DigitalOcean agents keep their home outside /opt/data, so nothing else marks them
    stamped = os.environ.get("HERMES_HOSTING", "").strip() == _NOUS_CLOUD_HOSTING
    if not stamped and not _default_hermes_root_is_opt_data():
        return None
    from hermes_cli import webapp_access
    access = webapp_access.access_status()
    url = access["public_url"] or None
    if not access["enabled"] or not url:
        return {"state": "not_available", "url": None} if stamped else None
    if webapp_access.serves_config(access):
        return {"state": "ready", "url": url}
    coming_up = access["gateway"].get("state") in ("starting", "serving")
    return {"state": "starting" if coming_up else "down", "url": None}


def _fts_rebuild_status() -> Optional[dict[str, Any]]:
    """Deferred FTS rebuild progress of this home's state.db (read-only open), or None."""
    from persistence_assembly import open_persistence_reader, profile_scope, store_exists
    scope = profile_scope()
    db_path = Path(scope.profile_dir) / "state.db"
    sig = _status_db_sig(db_path)
    key = str(db_path)
    if sig is not None and _fts_none_cache.get(key) == sig:
        return None
    if not store_exists(scope):
        return None
    with open_persistence_reader(scope.profile_dir) as _store:
        _rebuild = _store.search.search_index_rebuild_status()
    if _rebuild is None:
        if sig is not None:
            if len(_fts_none_cache) >= 32:
                _fts_none_cache.clear()
            _fts_none_cache[key] = sig
        return None
    _fts_none_cache.pop(key, None)
    return {"pending": True, "total": _rebuild.total, "indexed": _rebuild.indexed,
            "percent": min(100, int(100 * _rebuild.indexed / _rebuild.total))}


#: What the gateway's Webapp answers a caller who has not signed in: liveness, version and the
#: sign-in shape (the native-app login probe and uptime checks read nothing else). Profile names,
#: the install id and host figures wait for sign-in, since a Webapp on a wildcard bind is reachable
#: by everyone on the network. The standalone dashboard keeps its public body: Hermes Cloud reads
#: the profile list there without a session (#60585).
_WEBAPP_SIGNED_OUT_STATUS_KEYS = frozenset({
    "version", "release_date", "gateway_running", "gateway_state", "overall", "components",
    "auth_required", "auth_providers", "auth_flows", "bound_host", "auth_provider_issuers"})


async def _status_caller_verified(request: Request) -> bool:
    """True when the caller carries a credential the auth gate would accept on a gated route
    (session cookie/bearer, native principal, or the loopback session token). ``/api/status`` is
    public, so the gate never verified one. ``None`` is an in-process caller, not a network one."""
    from hermes_cli.web_server import _require_token
    if request is None:
        return True
    if getattr(request.app.state, "auth_required", False) and getattr(request.state, "session", None) is None:
        from hermes_cli.dashboard_auth.middleware import peek_session
        request.state.session = await run_in_threadpool(peek_session, request)
    try:
        _require_token(request)
    except HTTPException:
        return False
    return True


def _webapp_caller_signed_out(request: Request, verified: bool) -> bool:
    """True when this request reached the gateway's Webapp behind its sign-in gate unverified."""
    from hermes_cli.web_server_surface import surface
    return (not verified and surface(request.app.state) == "webapp"
            and bool(getattr(request.app.state, "auth_required", False)))


@router.get("/api/status")
async def get_status(profile: Optional[str] = None,
                     request: Request = None):  # type: ignore[assignment]  # None when awaited in-process
    """Public machine-level liveness probe (``PUBLIC_API_PATHS``): version, gateway state,
    active session count and the auth-gate shape — no bodies, no session content, no secrets.

    ``?profile=`` (dashboard management switcher) uses the config-only contextvar scope, NOT
    _profile_scope: this handler awaits the remote health probe, and _profile_scope holds a
    process-wide lock that must never be held across an await.
    """
    from hermes_cli.web_server import _GATEWAY_HEALTH_URL
    verified = await _status_caller_verified(request)
    signed_out = _webapp_caller_signed_out(request, verified)
    status_scope = None
    # A signed-out caller's ``?profile=`` is ignored: an unknown name's 404 would tell it which exist.
    requested_profile = "" if signed_out else (profile or "").strip()
    profile_dir: Optional[Path] = None
    if requested_profile and requested_profile.lower() != "current":
        profile_dir = _resolve_profile_dir(requested_profile)
        status_scope = _config_profile_scope(requested_profile)
        status_scope.__enter__()

    try:
        def _read_terminal_cfg():
            from hermes_cli import config as _cfg_mod
            cfg_fn = getattr(load_config, "_resolve", None)
            resolved = cfg_fn() if callable(cfg_fn) else load_config
            cfg = (_cfg_mod.load_config_readonly()
                   if resolved is _cfg_mod.load_config
                   else load_config())
            return dict((cfg or {}).get("terminal") or {})

        def _status_sync_bundle():
            loc = _status_local_reads()
            topo = _collect_profile_gateway_topology_cached()
            drain = _resolve_restart_drain_timeout()
            iid = get_install_id()
            if verified:
                blk = real_profile_blocker()
                tcfg = _read_terminal_cfg()
            else:
                blk = None
                tcfg = None
            return loc, topo, drain, iid, blk, tcfg

        local, topology, restart_drain_timeout, install_id, blocker, terminal_cfg = (
            await run_in_threadpool(_status_sync_bundle)
        )
        gateway = await _resolve_gateway_status(profile_dir, _GATEWAY_HEALTH_URL)
        gateway_running, gateway_state = gateway["gateway_running"], gateway["gateway_state"]

        # Topology (cached, TTL 10s) is folded into the platform rollup so per-profile
        # gateway failures show up in the machine-level view (see
        # _merge_profile_gateway_platforms); a ``?profile=`` request is left unmerged.
        if not requested_profile:
            gateway["gateway_platforms"] = _merge_profile_gateway_platforms(
                gateway["gateway_platforms"], topology.get("profile_platforms") or {})

        active_sessions = await _status_active_sessions()

        # Busy/drainable (NAS lifecycle-safety gate) derive from the persisted in-flight turn
        # count + liveness via gateway.status. Liveness keys off gateway_running, NEVER
        # gateway_updated_at — a stale heartbeat is reported separately, not treated as death.
        active_agents = parse_active_agents((gateway["runtime"] or {}).get("active_agents", 0))
        auth_registrations = _auth_registrations()
        auth = _auth_gate_status(auth_registrations)

        status = {
            "version": local["version"], "release_date": __release_date__,
            # `hermes import --keep-host` and /api/ops/transfer/*: a client checks it before a transfer.
            "import_keep_host": 1,
            # One import at a time, action ids with request keys, per-import status and undo
            # ordering (web_routers/import_ops.py).
            "import_operations": 1,
            # /api/ops/transfer/profiles: a computer's agents added beside this machine's own.
            "profile_import": 1,
            "config_version": local["config_version"], "latest_config_version": local["latest_config_version"],
            "can_update_hermes": local["can_update_hermes"],
            "gateway_running": gateway_running, "gateway_state": gateway_state,
            "gateway_platforms": gateway["gateway_platforms"],
            "gateway_exit_reason": gateway["gateway_exit_reason"],
            "gateway_updated_at": gateway["gateway_updated_at"],
            # Seconds since housekeeping last stamped the heartbeat, only when the PID is alive but the
            # stamp is past the freshness TTL (loop/housekeeping wedged, #113372); else null.
            "gateway_heartbeat_stale_s": gateway["gateway_heartbeat_stale_s"],
            # Non-null only for a profile served by the shared multiplexer: every profile that process carries.
            "gateway_shared_with": gateway["gateway_shared_with"],
            "active_agents": active_agents,
            "gateway_busy": derive_gateway_busy(
                gateway_running=gateway_running, gateway_state=gateway_state,
                active_agents=active_agents),
            "gateway_drainable": derive_gateway_drainable(
                gateway_running=gateway_running, gateway_state=gateway_state),
            "restart_drain_timeout": restart_drain_timeout, "active_sessions": active_sessions,
            **auth, "nous_session_valid": local["nous_session_valid"],
            **_loopback_gate_snapshot(request, auth_registrations)}

        # Stable per-install identity (first call may touch disk). Omitted (not null) when
        # unpersistable so older-client behavior and the no-identity fallback stay identical.
        if install_id:
            status["install_id"] = install_id

        # Config blocks whose entries PUT /api/config can remove (`unset`); absent on an older backend,
        # where a client must not offer the removal (the merge would keep the entry). None on a
        # package-managed install, whose config.yaml PUT /api/config refuses to write.
        status["config_unset"] = [] if is_managed() else [".".join(block) for block in UNSETTABLE_CONFIG_BLOCKS]

        # Whether browser.use_real_profile can work here (a supported default Chromium is installed
        # and has a profile), and if not why; false on a headless host such as a cloud agent.
        # Host detail, so verified only.
        if verified:
            # False on a backend with no config.yaml (Remote Config): backup/import, which copy that
            # file, refuse there, so a client disables them up front instead of failing mid-run.
            # The backend shape is deployment detail, and every client that reads it is signed in.
            status["config_file_tooling"] = supports_file_tooling()
            status["real_browser_profile"] = blocker is None
            if blocker:
                status["real_browser_profile_blocker"] = blocker
            # Server-backed File Browser rename (POST /api/fs/rename): clients check this before
            # enabling inline rename so older gateways and unsupported sandboxes keep the F2 guard.
            backend_kind = str((terminal_cfg or {}).get("backend") or "local").strip().lower()
            if backend_kind == "local":
                status["fs_rename"] = True
            elif backend_kind == "ssh":
                from hermes_cli.ssh_workspace_fs import probe_ssh_rename_support_nonblocking
                from hermes_cli.web_routers.files import resolve_ssh_terminal_config

                ssh_profile_key, ssh_terminal = await run_in_threadpool(
                    resolve_ssh_terminal_config, requested_profile or None
                )
                ssh_rename = probe_ssh_rename_support_nonblocking(ssh_profile_key, ssh_terminal)
                status["fs_rename"] = bool(ssh_rename)
                if ssh_rename is None:
                    status["fs_rename_pending"] = True
            else:
                status["fs_rename"] = False

        # dashboard.sessions=gateway: whether chats reach the gateway, or the named reason they don't.
        if request is not None and (relay := getattr(request.app.state, "session_relay", None)) is not None:
            status["session_relay"] = relay.snapshot()

        components = await _component_health(gateway)
        status["components"] = components
        status["overall"] = ("ok" if all(item.get("status") == "ok" for item in components.values())
                             else "degraded")
        await _advisory_pressure(status, profile_dir if profile_dir else get_hermes_home())

        # Profile NAMES and ``gateway_mode`` are low-sensitivity product surface (Hermes Cloud
        # renders the profile list over a gated bind) so they survive the auth gate; the
        # per-gateway ``gateways[]`` carries host ports and stays gated below.
        # An operator's `-p <name> serve --isolated` lists only <name>: a listing choice, not a
        # boundary (hermes_cli/isolated_scope.py).
        status["profiles"] = scope_to_launch_profile(topology["profiles"])
        status["parked_profiles"] = scope_to_launch_profile(topology.get("parked_profiles", []))
        status["isolated_profile"] = isolated_launch_profile()
        status["gateway_mode"] = topology["gateway_mode"]
        status["multiplex_standalone_reason"] = topology.get("multiplex_standalone_reason")

        # Host paths, gateway PID, internal health URL and per-gateway ports are deployment
        # recon a liveness probe never needs, and on a gated bind *any* unauthenticated caller
        # reaches this endpoint — surface them only on a loopback / ``--insecure`` bind.
        if not auth["auth_required"]:
            status.update({
                "hermes_home": str(get_hermes_home()), "config_path": str(get_config_path()),
                "env_path": str(get_env_path()), "gateway_pid": gateway["gateway_pid"],
                "gateway_health_url": _GATEWAY_HEALTH_URL, "gateways": topology["gateways"]})

        # The standalone dashboard of a Hermes Cloud agent is being replaced by its Webapp: a
        # signed-in caller there gets the Webapp's state and, once it serves, the address to move to
        # (the SPA's "dashboard is moving" modal). Never on a loopback bind, and never from the
        # Webapp itself. Asked only for such a caller: it queries the gateway, which the anonymous
        # health probes must not pay for.
        from hermes_cli.web_server_surface import surface
        if (verified and auth["auth_required"] and request is not None
                and surface(request.app.state) == "dashboard"):
            if move := await run_in_threadpool(_hosted_webapp_move):
                status["webapp_state"] = move["state"]
                if move["url"]:
                    status["webapp_url"] = move["url"]

        if not verified:
            redact_status_for_unverified(status)
        if signed_out:
            return {key: value for key, value in status.items() if key in _WEBAPP_SIGNED_OUT_STATUS_KEYS}
        return status
    finally:
        if status_scope is not None:
            status_scope.__exit__(*sys.exc_info())


_CPU_PERCENT_LOCK = threading.Lock()
_CPU_PERCENT_CACHE: Optional[tuple[float, float]] = None
_CPU_PERCENT_TTL_SECONDS = 1.0


@router.get("/api/system/stats")
def get_system_stats():  # sync: FastAPI runs it on a worker
    """Host + process system stats for the System page (stdlib identity; psutil CPU/memory/
    disk/uptime when available). Non-sensitive: no env values, no paths beyond hermes home."""
    import platform as _platform

    info: dict[str, Any] = {
        **_display_system_platform(
            system=_platform.system(), release=_platform.release(), version=_platform.version(),
            platform_label=_platform.platform()),
        "arch": _platform.machine(), "hostname": _platform.node(),
        "python_version": _platform.python_version(),
        "python_impl": _platform.python_implementation(),
        "hermes_version": get_version_info().base_version, "cpu_count": os.cpu_count()}

    def _disk():
        du = psutil.disk_usage(str(get_hermes_home()))
        info["disk"] = {"total": du.total, "used": du.used, "free": du.free, "percent": du.percent}

    def _cpu():
        global _CPU_PERCENT_CACHE
        now = time.monotonic()
        with _CPU_PERCENT_LOCK:
            cached = _CPU_PERCENT_CACHE
        if cached is not None and (now - cached[0]) < _CPU_PERCENT_TTL_SECONDS:
            info["cpu_percent"] = cached[1]
        else:
            # First call primes psutil with a short 50ms window; subsequent calls
            # use non-blocking interval=None (returns exact CPU% since last sample)
            # instead of blocking a worker thread for 100ms on every request.
            val = psutil.cpu_percent(interval=0.05 if cached is None else None)
            with _CPU_PERCENT_LOCK:
                _CPU_PERCENT_CACHE = (time.monotonic(), val)
            info["cpu_percent"] = val
        la = getattr(psutil, "getloadavg", None)
        if la:
            info["load_avg"] = list(la())

    def _uptime():
        info["uptime_seconds"] = int(time.time() - psutil.boot_time())

    def _process():
        proc = psutil.Process()
        info["process"] = {"pid": proc.pid, "rss": proc.memory_info().rss,
                           "create_time": int(proc.create_time()),
                           "num_threads": proc.num_threads()}

    # psutil enriches the picture when present; every probe below is optional.
    try:
        import psutil  # type: ignore
        vm = psutil.virtual_memory()
        info["memory"] = {"total": vm.total, "available": vm.available, "used": vm.used,
                          "percent": vm.percent}
        for fill in (_disk, _cpu, _uptime, _process):
            try:
                fill()
            except Exception:
                pass
        info["psutil"] = True
    except Exception:
        info["psutil"] = False
        # stdlib-only fallbacks for load average where the kernel exposes it.
        try:
            info["load_avg"] = list(os.getloadavg())
        except (OSError, AttributeError):
            pass

    return info


# Curator — background skill-maintenance status + the pause/resume/run-now controls.


@router.get("/api/curator")
async def get_curator_status(profile: Optional[str] = None):
    try:
        from agent import curator
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Curator unavailable: {exc}")

    def _run():
        state = _safe_call(curator, "load_state", {})
        return {
            "enabled": _safe_call(curator, "is_enabled", True),
            "paused": _safe_call(curator, "is_paused", False),
            "interval_hours": _safe_call(curator, "get_interval_hours", None),
            "last_run_at": state.get("last_run_at"),
            **{key: _safe_call(curator, f"get_{key}", None)
               for key in ("min_idle_hours", "stale_after_days", "archive_after_days")}}

    return await config_scoped_to_thread(profile, _run)


@router.put("/api/curator/paused")
async def set_curator_paused(body: CuratorPause, profile: Optional[str] = None):
    from agent import curator
    # ``_state_file()`` is ``get_hermes_home()/skills/.curator_state`` resolved at call
    # time, so the request's home override is what decides which profile pauses.
    await config_scoped_to_thread(profile, lambda: curator.set_paused(bool(body.paused)))
    return {"ok": True, "paused": bool(body.paused)}


def _spawn_action(argv: list, name: str, prefix: str, profile: Optional[str] = None) -> dict:
    """Spawn a background ``hermes -p <profile> <argv>`` action; a spawn failure is
    ``500 "<prefix>: <exc>"``."""
    try:
        proc = _spawn_hermes_action(_profile_cli_args(profile) + argv, name)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"{prefix}: {exc}")
    return {"ok": True, "pid": proc.pid, "name": name}


_LEARNING_GRAPH_CACHE: dict[tuple, tuple[float, bytes, str]] = {}
_LEARNING_GRAPH_TTL_S = 5.0


def _learning_dir_sig(home: Path) -> tuple:
    out = []
    for rel in ("skills", "memories", "memory"):
        try:
            st = (home / rel).stat()
            out.append((st.st_mtime_ns, st.st_size))
        except OSError:
            out.append(None)
    return tuple(out)


@router.post("/api/curator/run")
async def run_curator(profile: Optional[str] = None):
    """Trigger a curator review now (backgrounded; tail via action status). The curator
    archives and rewrites skills, so an unnamed target is refused while this backend
    serves several profiles."""
    _LEARNING_GRAPH_CACHE.clear()
    return _spawn_action(["curator", "run"], "curator-run", "Failed to run curator",
                         destructive_profile(profile, "POST /api/curator/run"))


@router.get("/api/learning/graph")
async def get_learning_graph(request: Request, profile: Optional[str] = None):
    """Learning graph for the desktop panel: profile-scoped learned skills + memory chunks."""
    def _run():
        from agent.learning_graph import build_learning_graph
        home = Path(get_hermes_home())
        key = (str(home), profile or "", _learning_dir_sig(home), id(build_learning_graph))
        now = time.monotonic()
        cached = _LEARNING_GRAPH_CACHE.get(key)
        if cached is not None and (now - cached[0]) < _LEARNING_GRAPH_TTL_S:
            return cached[1], cached[2]
        payload = build_learning_graph()
        body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        etag = f'W/"{hashlib.sha256(body).hexdigest()[:16]}"'
        if len(_LEARNING_GRAPH_CACHE) >= 16:
            _LEARNING_GRAPH_CACHE.clear()
        _LEARNING_GRAPH_CACHE[key] = (time.monotonic(), body, etag)
        return body, etag

    try:
        # _profile_scope takes _SKILLS_PROFILE_LOCK and the graph build reads skills/memories
        # from disk — keep it off the event loop.
        body, etag = await scoped_to_thread(profile, _run)
        if request.headers.get("if-none-match") == etag:
            return Response(status_code=304, headers={"ETag": etag})
        return Response(content=body, media_type="application/json", headers={"ETag": etag})
    except HTTPException:
        raise  # an unknown ?profile= is the scope's 404, not a graph failure
    except Exception:
        _log.exception("GET /api/learning/graph failed")
        raise HTTPException(status_code=500, detail="Failed to build learning graph")


async def _learning_mutation(profile: Optional[str], fn, status: int, fallback: str):
    """Run a learning_mutations call under ``_profile_scope`` off-loop; a non-ok result
    becomes ``HTTPException(status, message)``."""
    _LEARNING_GRAPH_CACHE.clear()
    res = await scoped_to_thread(profile, fn)
    if not res.get("ok"):
        raise HTTPException(status_code=status, detail=res.get("message", fallback))
    return res


@router.get("/api/learning/node")
async def get_learning_node(id: str, profile: Optional[str] = None):
    """Current content of a journey node (skill SKILL.md or memory chunk), for an edit prefill."""
    from agent.learning_mutations import node_detail
    return await _learning_mutation(profile, lambda: node_detail(id), 404, "not found")


@router.delete("/api/learning/node")
async def delete_learning_node(body: LearningNodeRef, profile: Optional[str] = None):
    """Delete a journey node — skills are archived (restorable), memories removed.

    ``?profile=`` is honoured too: a shared-backend Desktop scopes this call by query only, and
    ignoring it archived the same-named skill of the launch profile instead."""
    from agent.learning_mutations import delete_node
    return await _learning_mutation(
        body.profile or profile, lambda: delete_node(body.id), 400, "delete failed")


@router.put("/api/learning/node")
async def update_learning_node(body: LearningNodeEdit, profile: Optional[str] = None):
    """Rewrite a journey node's content (SKILL.md or memory chunk); profile as for DELETE."""
    from agent.learning_mutations import edit_node
    return await _learning_mutation(
        body.profile or profile, lambda: edit_node(body.id, body.content), 400, "edit failed")


# Portal — Nous Portal auth + Tool Gateway routing status (read-only).


_PORTAL_CACHE_LOCK = threading.Lock()
_PORTAL_CACHE_TTL_S = 5.0
_PORTAL_CACHE_MAX = 16
# (hermes_home_str, profile_key) -> (fingerprint, monotonic_ts, body_bytes, etag)
_PORTAL_CACHE: dict[tuple[str, str], tuple[Any, float, bytes, str]] = {}


def _portal_path_sig(path: str) -> Optional[tuple[int, int]]:
    try:
        st = os.stat(path)
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _portal_fingerprint(home_str: str) -> tuple[Any, ...]:
    return (
        home_str,
        _portal_path_sig(os.path.join(home_str, "config.yaml")),
        _portal_path_sig(os.path.join(home_str, ".env")),
        _portal_path_sig(os.path.join(home_str, "auth.json")),
        hash(tuple(sorted(os.environ.items()))),
        id(load_config._resolve()),
    )


@router.get("/api/portal")
async def get_portal_status(profile: Optional[str] = None, request: Request = None):
    # load_config() + auth/subscription snapshots are disk reads on a polled endpoint —
    # keep them off the event loop.
    if request is not None:
        from hermes_constants import get_hermes_home
        from hermes_cli.web_routers.sessions import _conditional_response_from_encoded, _encode_conditional_list
        cache_key = (str(get_hermes_home()), (profile or "").strip())
        now = time.monotonic()
        with _PORTAL_CACHE_LOCK:
            cached = _PORTAL_CACHE.get(cache_key)
        if cached is not None and (now - cached[1]) < _PORTAL_CACHE_TTL_S:
            cached_fp, _ts, body, etag = cached
            if _portal_fingerprint(cached_fp[0]) == cached_fp:
                return _conditional_response_from_encoded(request, body, etag)

    def _read():
        from hermes_cli.secret_snapshot import secret_snapshot_batch
        from hermes_constants import get_hermes_home
        scoped_home = str(get_hermes_home())
        with secret_snapshot_batch():
            return _get_portal_status_sync(), scoped_home

    payload, scoped_home = await config_scoped_to_thread(profile, _read)
    if request is None:
        return payload
    fp = _portal_fingerprint(scoped_home)
    body, etag = _encode_conditional_list(payload)
    with _PORTAL_CACHE_LOCK:
        if len(_PORTAL_CACHE) >= _PORTAL_CACHE_MAX:
            _PORTAL_CACHE.clear()
        _PORTAL_CACHE[cache_key] = (fp, time.monotonic(), body, etag)
    return _conditional_response_from_encoded(request, body, etag)


def _feature_state(feat) -> str:
    if getattr(feat, "managed_by_nous", False):
        return "via Nous Portal"
    if getattr(feat, "active", False):
        return getattr(feat, "current_provider", None) or "active"
    return "not configured"


def _get_portal_status_sync():
    cfg = load_config() or {}
    auth: dict[str, Any] = {}
    try:
        from hermes_cli.auth import get_nous_auth_status_local
        # Refresh-free snapshot so polling never performs an OAuth refresh.
        auth = get_nous_auth_status_local() or {}
    except Exception:
        auth = {}

    features = []
    try:
        from hermes_cli.nous_subscription import get_nous_subscription_features
        feats = get_nous_subscription_features(cfg)
        if feats is not None:
            features = [{"label": getattr(feat, "label", ""), "state": _feature_state(feat)}
                        for feat in feats.items()]
    except Exception:
        _log.exception("portal features failed")

    model_cfg = cfg.get("model") if isinstance(cfg.get("model"), dict) else {}
    return {
        "logged_in": bool(auth.get("logged_in")), "portal_url": auth.get("portal_base_url"),
        "inference_url": auth.get("inference_base_url"),
        "provider": str((model_cfg or {}).get("provider") or ""),
        # Free tier: a token exists, so logged_in stays true for callers that only ask "is there a
        # credential"; surfaces that render an account must branch on free_tier first.
        "free_tier": bool(auth.get("free_tier")), "account_tier": auth.get("account_tier"),
        "subscription_url": "https://portal.nousresearch.com/manage-subscription",
        "features": features}


# Diagnostics: text-output actions spawned in the background, tailed via /api/actions/<name>.


@router.post("/api/ops/prompt-size")
async def run_prompt_size(profile: Optional[str] = None):
    return _spawn_action(["prompt-size"], "prompt-size", "Failed", profile)


@router.post("/api/ops/dump")
async def run_dump(profile: Optional[str] = None):
    return _spawn_action(["dump"], "dump", "Failed", profile)


@router.post("/api/ops/config-migrate")
async def run_config_migrate(profile: Optional[str] = None):
    return _spawn_action(["config", "migrate"], "config-migrate", "Failed", profile)


@router.post("/api/ops/debug-share")
async def run_debug_share_endpoint(body: DebugShareRequest | None = None,
                                   profile: Optional[str] = None):
    """``hermes debug share --nous`` for the System page: upload the redacted report + full logs
    of the scoped profile to Nous-internal storage (never the public paste) and return the
    staff-only view URL / reference id. Refused (400) unless the body carries
    ``nous_consent: true`` from the user confirming the Nous-private notice. Redaction is not
    client-controllable here. Synchronous: the point is the reference the user hands support."""
    from hermes_cli.debug import share_debug_bundle_to_nous
    from hermes_cli.debug_redaction import redact_debug_support_text
    req = body or DebugShareRequest()
    if not req.nous_consent:
        raise HTTPException(status_code=400, detail=(
            "Debug share sends full logs privately to the Nous team and requires explicit "
            "consent (nous_consent: true); update the app if it still sends consent: true"))
    try:
        result = await config_scoped_to_thread(profile, lambda: share_debug_bundle_to_nous(
            log_lines=max(10, min(int(req.lines), 2000)), redact=True))
    except HTTPException:
        raise  # an unknown ?profile= is the scope's 404, not a failed share
    except (OSError, RuntimeError, ValueError) as exc:
        # Unreachable / timed out (OSError), refused or answered without a reference
        # (RuntimeError), or a malformed service URL (ValueError).
        _log.warning("debug share to Nous failed: %s", redact_debug_support_text(exc))
        raise HTTPException(status_code=502,
                            detail=f"Upload failed: {redact_debug_support_text(exc)}")

    return {"ok": True, "destination": "nous", "view_url": result.view_url,
            "upload_id": result.upload_id, "expires_at": result.expires_at, "redacted": True}


@logs_router.get("/api/logs")
async def get_logs(
    file: str = "agent", lines: int = 100, level: Optional[str] = None,
    component: Optional[str] = None, search: Optional[str] = None,
    profile: Optional[str] = None):
    from hermes_cli.logs import _read_tail, LOG_FILES
    log_name = LOG_FILES.get(file)
    if not log_name:
        raise HTTPException(status_code=400, detail=f"Unknown log file: {file}")
    with _config_profile_scope(profile):
        log_path = get_hermes_home() / "logs" / log_name
    if not log_path.exists():
        return {"file": file, "lines": []}

    try:
        from hermes_logging import COMPONENT_PREFIXES
    except ImportError:
        COMPONENT_PREFIXES = {}
    # "ALL"/"all"/empty → no filter (None, not (): _matches_filters treats an empty tuple as
    # "must match a prefix", which silently drops every line).
    min_level = level if level and level.upper() != "ALL" else None
    comp_prefixes = None
    if component and component.lower() != "all":
        comp_prefixes = COMPONENT_PREFIXES.get(component)
        if comp_prefixes is None:
            raise HTTPException(status_code=400, detail=f"Unknown component: {component}. "
                                f"Available: {', '.join(sorted(COMPONENT_PREFIXES))}")
    def _load_logs():
        result = _read_tail(
            log_path, min(lines, 500) if not search else 2000,
            has_filters=bool(min_level or comp_prefixes or search),
            min_level=min_level, component_prefixes=comp_prefixes)
        # _read_tail doesn't support free-text search, so post-filter (case-insensitive
        # substring) here and trim to the requested line count afterward.
        if search:
            needle = search.lower()
            result = [line for line in result if needle in line.lower()][-min(lines, 500):]
        return result

    result = await asyncio.to_thread(_load_logs)
    return {"file": file, "lines": result}

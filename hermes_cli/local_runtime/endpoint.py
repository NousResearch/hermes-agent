"""Endpoint resolution for llamacpp-alias requests (provider integration).

``provider: llamacpp`` with no explicit base_url resolves, in order, to the managed server (state
file), a detected external llama-server, or — during a backend boot race — the managed server once
its state file appears.
"""

from __future__ import annotations

from contextlib import suppress
import json
import logging
import threading
import urllib.request

from agent.deadline import poll_until

LLAMACPP_ALIASES = frozenset({"llamacpp", "llama.cpp", "llama-cpp"})


def child_query(model_id: str) -> str:
    """Query string for a status read of one router child (``/props``, ``/slots``, ``/metrics``).

    The router loads an unloaded model for any request that names it (``--models-autoload``), so a
    status read right after an Eject or an idle unload would load the model straight back.
    ``autoload=false`` makes the router answer 400 "model is not loaded" instead.
    """
    from urllib.parse import quote

    return f"model={quote(model_id)}&autoload=false"

logger = logging.getLogger(__name__)


def _pid_alive(pid: int) -> bool:
    """Liveness for the state file's supervisor-child pid: psutil when available, else True
    (optimistic). On Windows ``os.kill(pid, 0)`` TERMINATES the process — never use it as a probe."""
    if not pid or pid < 0:
        return False
    with suppress(Exception):
        import psutil  # type: ignore

        return psutil.pid_exists(pid)
    return True


def _state_endpoint() -> dict | None:
    from hermes_cli.local_runtime.recovery import (
        is_modern,
        legacy_recorded_process,
        read_state,
        recorded_process,
    )

    state = read_state()
    base_url = state.get("base_url", "")
    if not isinstance(base_url, str) or not base_url:
        return None
    if is_modern(state):
        if recorded_process(state) is None:
            return None
    else:
        if legacy_recorded_process(state) is None:
            return None
    return {"base_url": base_url, "api_key": state.get("api_key", "")}


def managed_root() -> tuple[str, str] | None:
    """(base_root, api_key) of the managed router, or None. Resolved through the
    ownership-guarded reader, not a raw state-file read: on the shared stable port a foreign
    install's server answers /health for anyone, and a raw read would attach callers to someone
    else's server."""
    with suppress(Exception):
        state = _state_endpoint()
        if state is None:
            return None
        base = str(state.get("base_url", "")).rsplit("/v1", 1)[0]
        return (base, str(state.get("api_key", ""))) if base else None
    return None


def managed_get_json(base: str, api_key: str, route: str, timeout_s: float) -> object:
    """Authenticated GET against the managed router; raises on any transport/decode failure."""
    req = urllib.request.Request(f"{base}{route}",
                                 headers={"Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        return json.loads(r.read())


class LocalRuntimeAuthRequired(RuntimeError):
    """A local llama.cpp candidate answered, but refused the credentials Hermes has.

    Distinct from "nothing is listening": something is there and is auth-walled, so reporting it as
    an absent server is false (#164751). Equally, returning the bare URL as a *resolved* endpoint
    would turn every later call into an opaque 401. A 401 is not a llama.cpp fingerprint — only a
    ``build_info`` from an authenticated ``/props`` is — so this is a refusal to guess, and it names
    the endpoint plus the one remedy that works: bind the URL and key explicitly.
    """

    def __init__(self, base_url: str, *, key_rejected: bool = False) -> None:
        self.base_url = base_url
        self.key_rejected = key_rejected
        detail = "rejected the configured API key" if key_rejected else "requires an API key"
        super().__init__(
            f"The local endpoint at {base_url} {detail}, so Hermes could not verify the llama.cpp "
            "fingerprint. Bind that URL and key explicitly (auxiliary.<task>.base_url + api_key, "
            "or a `custom_providers` entry).")


def _port_of(base_url: str) -> int | None:
    """Port out of a DetectedServer ``http://127.0.0.1:<port>/v1`` root."""
    try:
        return int(base_url.rsplit(":", 1)[1].split("/", 1)[0])
    except (IndexError, ValueError):
        return None


def resolve_llamacpp_endpoint(config: dict | None = None,
                              wait_for_boot_s: float = 8.0,
                              api_key: str | None = None) -> dict | None:
    """Managed-first, detection-second endpoint for llamacpp aliases.

    Boot-race rung: on a fresh backend start there is NO state file yet — the lifespan boot thread
    is still spawning the server (≈1-3 s) while the desktop's readiness probe fires the moment the
    WebSocket connects.

    ``api_key`` is a credential the caller bound to this resolution. It is offered only to a port
    that *demanded* one (401 on the unauthenticated probe), and the keyed ``/props`` must then
    return a real ``build_info`` for the endpoint to resolve — that is the fingerprint check. Ports
    nobody configured therefore never see a secret: the default probe list is reached unauthenticated
    first, and a 401 there is only reported when a credential was actually bound to it.
    """
    managed = _state_endpoint()
    if managed:
        return managed

    from hermes_cli.local_runtime.detect import DEFAULT_PROBE_PORTS, detect_server, probe_port

    ports = [int(p) for p in (((config or {}).get("local_runtime") or {}).get("detect_ports") or [])]
    hit = detect_server(extra_ports=tuple(ports))
    if hit and not hit.auth_required:
        return {"base_url": hit.base_url, "api_key": ""}

    bound = (api_key or "").strip() or None
    # Re-probe every port the user configured (a keyless server there must still win over a walled
    # 8080) plus whatever the unauthenticated sweep came back auth-walled on. Configured ports are
    # listed first so a report about the wall names the port the user asked about, not a stranger.
    probes: dict[int, bool] = {port: True for port in ports}
    if hit is not None:
        hit_port = _port_of(hit.base_url)
        if hit_port is not None:
            probes.setdefault(hit_port, hit_port in ports)

    walled: dict[str, bool] = {}
    sole = len(probes) == 1
    for port, configured in probes.items():
        # A credential goes only where it plausibly belongs: a port the user named, or the one
        # candidate left when that candidate is llama-server's own default port (a bound llamacpp
        # key against the only thing listening there is the reporter's case, not a random scan).
        sole_default = sole and port in DEFAULT_PROBE_PORTS
        offered = bool(bound) and (configured or sole_default)
        candidate = probe_port(port, api_key=bound if offered else None)
        if candidate is None:
            continue
        if not candidate.auth_required:
            # auth_key is empty for a server that never asked for a credential, and the bound key
            # for one that did and accepted it — so the endpoint carries exactly the key it needs.
            return {"base_url": candidate.base_url, "api_key": candidate.auth_key}
        if offered:
            walled.setdefault(candidate.base_url, True)    # presented and refused
        elif configured:
            walled.setdefault(candidate.base_url, False)   # the user's port, no key to offer
        # Any other bare 401 is somebody else's service: no fingerprint, no credential, invisible.
    if walled:
        base_url, rejected = next(iter(walled.items()))
        raise LocalRuntimeAuthRequired(base_url, key_rejected=rejected)

    if wait_for_boot_s > 0 and _boot_in_flight(config):
        _kick_managed_boot(config)
        return poll_until(_state_endpoint, wait_for_boot_s, 0.25) or None
    return None


_KICK_LOCK = threading.Lock()


def _load_config_if_none(config: dict | None) -> dict | None:
    if config is not None:
        return config
    from hermes_cli.config import load_config

    return load_config()


def _kick_managed_boot(config: dict | None) -> None:
    """Actively start the managed server when resolution finds it missing — the wait loop assumes
    some OTHER thread is bringing it up, which is true only at backend start."""
    if not _KICK_LOCK.acquire(blocking=False):
        return  # a kick is already in flight

    def _boot() -> None:
        try:
            from hermes_cli.local_runtime.bootstrap import ensure_local_runtime

            ensure_local_runtime(_load_config_if_none(config))
        except Exception:
            logger.warning("on-demand managed-server boot failed", exc_info=True)
        finally:
            _KICK_LOCK.release()

    from agent.memory_provider import spawn_context_thread

    # The caller's profile scope: ``config=None`` resolves (and the boot prices) under it.
    spawn_context_thread(_boot, name="lr-on-demand-boot").start()


def _boot_in_flight(config: dict | None) -> bool:
    """True when the managed runtime is enabled and PM holds an installed engine."""
    with suppress(Exception):
        section = (_load_config_if_none(config) or {}).get("local_runtime") or {}
        if not section.get("enabled"):
            return False
        from hermes_cli.local_runtime.binaries import installed_engine

        return installed_engine(section.get("backend") or "auto") is not None
    return False

"""User-supplied CDP endpoints (live ``/browser connect``, ``BROWSER_CDP_URL``, ``browser.cdp_url``),
dialog-policy config, the per-task CDP supervisor lifecycle, the raw CDP transport both the tool and the
supervisor call, and the supervisor loop's sync bridge."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from typing import Any, Optional

from agent.async_utils import safe_schedule_threadsafe
from agent.proxy_bypass import loopback_connect_kwargs, loopback_request_kwargs
from agent.redaction.cdp_path import redact_cdp_url

logger = logging.getLogger(__name__)

# Same ceiling as the supervisor's live socket (browser/supervisor.py): bounds what one stateless
# ``_cdp_call`` buffers before the tool ever sees it, so a huge DOM/screenshot reply cannot balloon memory.
CDP_MAX_MESSAGE_BYTES = 50 * 1024 * 1024

# Live ``/browser connect`` endpoints, one per profile home (``hermes_home_key()``): a multiplexed
# gateway serves every profile from this process, so a process-wide value would reach them all.
_live_overrides: dict[str, str] = {}
_live_overrides_lock = threading.Lock()
# Per-profile count of live-endpoint publishes. A session records the value it saw before resolving its
# endpoint; ``get_session_info`` closes one whose profile published in between.
_live_generations: dict[str, int] = {}


class _LoopUnavailable(RuntimeError):
    """The supervisor loop refused new work (closed / shutting down)."""


def _redact_cdp_error_text(exc: object) -> str:
    """Redact CDP endpoint credentials from an exception's (or URL's) string form.
    ``websockets`` bakes the raw URL (``?token=`` / ``user:pass@``) into its exception
    messages, so every egress point turning one into log/re-raise text MUST route through
    here; falls back to a fixed sentinel if redaction itself raises (err toward masking)."""
    try:
        return redact_cdp_url(str(exc))
    except Exception:
        return "<error redacted>"


def _schedule(coro, loop, *, timeout: float):
    """Run ``coro`` on the supervisor loop from a sync caller and wait for its result."""
    fut = safe_schedule_threadsafe(coro, loop)
    if fut is None:
        raise _LoopUnavailable("Browser supervisor loop unavailable")
    return fut.result(timeout=timeout)


def _is_discovery_timeout(exc: BaseException, requests_mod: Any) -> bool:
    """Whether a discovery failure was a TIMEOUT however ``requests`` wrapped it. A probe that stalls
    after the response headers arrive raises ``requests.ConnectionError`` around urllib3's
    ``ReadTimeoutError``, which ``isinstance(exc, requests.Timeout)`` misses; a slow browser is still
    there, so seeing this as a changed endpoint would drop the tab the user is looking at."""
    urllib3_exceptions = getattr(getattr(getattr(requests_mod, "packages", None), "urllib3", None),
                                 "exceptions", None)
    timeout_types: tuple[type[BaseException], ...] = (TimeoutError, requests_mod.Timeout)
    if urllib3_exceptions is not None:
        # ReadTimeoutError only: NewConnectionError subclasses ConnectTimeoutError (and hence urllib3's
        # TimeoutError), so matching that base would read a refused connection as a slow browser. An
        # exact ConnectTimeoutError is caught by name below without admitting its subclasses.
        timeout_types += (urllib3_exceptions.ReadTimeoutError,)
    timeout_names = {"ReadTimeoutError", "ConnectTimeoutError", "TimeoutError"}
    seen: set[int] = set()
    stack: list[BaseException] = [exc]
    while stack:
        current = stack.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, timeout_types) or type(current).__name__ in timeout_names:
            return True
        stack.extend(item for item in (current.__cause__, current.__context__) if item is not None)
        stack.extend(arg for arg in current.args if isinstance(arg, BaseException))
    return False


def resolve_cdp_override(cdp_url: str, *, raise_on_timeout: bool = False) -> str:
    """Normalize a CDP endpoint into a concrete websocket URL.

    Full ``ws://.../devtools/browser/...`` endpoints pass through; HTTP discovery roots and bare
    ``ws://host:port`` resolve via ``/json/version`` → ``webSocketDebuggerUrl`` (falls back to the raw value).
    ``raise_on_timeout`` re-raises a discovery timeout as ``TimeoutError`` instead of that fallback: a slow
    browser is not a changed endpoint, and callers comparing the result to a saved URL must not read the raw
    value as "a different browser".
    """
    raw = (cdp_url or "").strip()
    if not raw:
        return ""
    lowered = raw.lower()
    if "/devtools/browser/" in lowered:
        return raw
    discovery_url = raw
    if lowered.startswith(("ws://", "wss://")):
        if not (raw.count(":") == 2 and raw.rstrip("/").rsplit(":", 1)[-1].isdigit() and "/" not in raw.split(":", 2)[-1]):
            return raw
        discovery_url = ("http://" if lowered.startswith("ws://") else "https://") + raw.split("://", 1)[1]
    version_url = discovery_url if discovery_url.lower().endswith("/json/version") else discovery_url.rstrip("/") + "/json/version"
    try:
        import requests  # lazy: shared module object, so test patches still apply
    except ImportError:  # no verifiable endpoint in this build: the raw value is the best answer
        return raw
    try:
        response = requests.get(version_url, timeout=10, **loopback_request_kwargs(version_url))
        response.raise_for_status()
        payload = response.json()
    except Exception as exc:  # health: allow BLE001 -- any discovery failure falls back to the raw endpoint
        if raise_on_timeout and _is_discovery_timeout(exc, requests):
            raise TimeoutError("CDP discovery timed out") from exc
        logger.warning("Failed to resolve CDP endpoint %s via %s: %s", redact_cdp_url(raw),
                       redact_cdp_url(version_url), redact_cdp_url(str(exc)))
        return raw
    ws_url = str(payload.get("webSocketDebuggerUrl") or "").strip()
    if ws_url:
        logger.info("Resolved CDP endpoint %s -> %s", redact_cdp_url(raw), redact_cdp_url(ws_url))
        return ws_url
    logger.warning("CDP discovery at %s did not return webSocketDebuggerUrl; using raw endpoint",
                   redact_cdp_url(version_url))
    return raw


def live_cdp_override() -> str:
    """The current profile's live ``/browser connect`` endpoint, or "".

    On a multiplexed gateway a context with no profile bound answers "" rather than the launch
    profile's endpoint, the way ``get_secret`` fails closed."""
    from agent.secret_scope import is_multiplex_active
    from hermes_constants import get_hermes_home_override, hermes_home_key
    if get_hermes_home_override() is None and is_multiplex_active():
        return ""
    with _live_overrides_lock:
        return _live_overrides.get(hermes_home_key(), "")


def set_live_cdp_override(url: Optional[str]) -> None:
    """Set (or with a falsy ``url`` clear) the current profile's live endpoint and bump its generation."""
    from hermes_constants import hermes_home_key
    key = hermes_home_key()
    with _live_overrides_lock:
        if url:
            _live_overrides[key] = url
        else:
            _live_overrides.pop(key, None)
        _live_generations[key] = _live_generations.get(key, 0) + 1


def live_cdp_generation(home_key: Optional[str] = None) -> int:
    """The current (or ``home_key``'s) profile's live-endpoint generation."""
    from hermes_constants import hermes_home_key
    with _live_overrides_lock:
        return _live_generations.get(home_key or hermes_home_key(), 0)


def env_cdp_url() -> str:
    """``BROWSER_CDP_URL`` from this profile's secret scope. A routed profile reads only its own ``.env``
    (``os.environ`` holds the launch profile's value)."""
    from agent.secret_scope import current_secret_scope, get_secret, serves_routed_profile
    if serves_routed_profile():
        value = (current_secret_scope() or {}).get("BROWSER_CDP_URL")
    else:
        value = get_secret("BROWSER_CDP_URL")
    return (value or "").strip()


def get_cdp_override_raw() -> str:
    """The *configured* CDP override, no network I/O: live ``/browser connect`` > ``BROWSER_CDP_URL`` >
    ``browser.cdp_url``. Is-it-configured gates (check_fns, local-mode checks, doctor) MUST use this:
    a 10 s discovery probe against a stale URL would stall every schema build."""
    from browser.session_cloud import browser_cfg
    return live_cdp_override() or env_cdp_url() or browser_cfg("cdp_url", "", lambda v: str(v or "").strip())


def get_cdp_override() -> str:
    """Resolved CDP override URL, or "". May do HTTP discovery: call only on paths about to connect."""
    raw = get_cdp_override_raw()
    return resolve_cdp_override(raw) if raw else ""


def get_dialog_policy_config() -> tuple[str, float]:
    """``browser.dialog_policy`` + ``browser.dialog_timeout_s``; supervisor defaults when absent/invalid."""
    from browser.session_cloud import browser_cfg
    from browser.supervisor_dialogs import DEFAULT_DIALOG_POLICY, DEFAULT_DIALOG_TIMEOUT_S, _VALID_POLICIES
    policy = str(browser_cfg("dialog_policy", DEFAULT_DIALOG_POLICY) or DEFAULT_DIALOG_POLICY)
    if policy not in _VALID_POLICIES:
        logger.debug("Invalid browser.dialog_policy=%r; using default", policy)
        policy = DEFAULT_DIALOG_POLICY
    try:
        timeout_s = float(browser_cfg("dialog_timeout_s", DEFAULT_DIALOG_TIMEOUT_S) or DEFAULT_DIALOG_TIMEOUT_S)
    except (TypeError, ValueError):
        timeout_s = DEFAULT_DIALOG_TIMEOUT_S
    return policy, (timeout_s if timeout_s > 0 else DEFAULT_DIALOG_TIMEOUT_S)


def ensure_cdp_supervisor(task_id: str) -> None:
    """Start the CDP supervisor for ``task_id`` when an endpoint is reachable (idempotent; restarts on a
    URL change). URL precedence: the CDP override, then the session's own ``cdp_url``. A failed attach
    never breaks the session."""
    cdp_url = get_cdp_override()
    if not cdp_url:
        from browser import session as _bs
        with _bs._cleanup_lock:
            session_cdp = str((_bs._active_sessions.get(task_id) or {}).get("cdp_url") or "")
        cdp_url = resolve_cdp_override(session_cdp) if session_cdp else ""
    if not cdp_url:
        return
    try:
        from browser.supervisor import SUPERVISOR_REGISTRY
        policy, timeout_s = get_dialog_policy_config()
        SUPERVISOR_REGISTRY.get_or_start(task_id=task_id, cdp_url=cdp_url, dialog_policy=policy,
                                         dialog_timeout_s=timeout_s)
    except Exception as exc:  # health: allow BLE001 -- a failed supervisor attach must not break the session
        logger.debug("CDP supervisor attach for task=%s failed (non-fatal): %s", task_id, exc)


def stop_cdp_supervisor(task_id: str) -> None:
    """Stop ``task_id``'s CDP supervisor if one exists."""
    try:
        from browser.supervisor import SUPERVISOR_REGISTRY
        SUPERVISOR_REGISTRY.stop(task_id)
    except Exception as exc:  # health: allow BLE001 -- teardown must never abort on a supervisor error
        logger.debug("CDP supervisor stop for task=%s failed (non-fatal): %s", task_id, exc)


def _run_async(coro):
    """Run an async coroutine from a sync handler, safe inside or outside a loop."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop and loop.is_running():
        import concurrent.futures
        import contextvars
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(contextvars.copy_context().run, asyncio.run, coro).result()
    return asyncio.run(coro)


async def _cdp_call(ws_url: str, method: str, params: dict[str, Any], target_id: Optional[str],
                    timeout: float) -> dict[str, Any]:
    """Make a single CDP call. With ``target_id``, ``Target.attachToTarget(flatten=True)`` multiplexes a
    page-level session over the browser-level WebSocket; without it ``method`` runs at browser level."""
    # health: allow PLC0415 -- deferred: the import costs ~30 ms and only a raw CDP call needs it
    import websockets
    # max_size: reject oversized frames at the socket instead of buffering them; ping_interval=None: CDP
    # servers don't expect pings.
    async with websockets.connect(ws_url, max_size=CDP_MAX_MESSAGE_BYTES, open_timeout=timeout, close_timeout=5,
                                  ping_interval=None, **loopback_connect_kwargs(ws_url)) as ws:
        next_id = 1

        async def _send(req: dict[str, Any], what: str) -> dict[str, Any]:
            nonlocal next_id
            call_id, next_id = next_id, next_id + 1
            await ws.send(json.dumps({"id": call_id, **req}))
            deadline = asyncio.get_running_loop().time() + timeout
            while True:  # ignore events / out-of-order responses
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    raise TimeoutError(f"Timed out {what}")
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=remaining))
                if msg.get("id") == call_id:
                    return msg

        req: dict[str, Any] = {"method": method, "params": params or {}}
        if target_id:
            msg = await _send({"method": "Target.attachToTarget", "params": {"targetId": target_id, "flatten": True}},
                              f"attaching to target {target_id}")
            if "error" in msg:
                raise RuntimeError(f"Target.attachToTarget failed: {msg['error']}")
            session_id = msg.get("result", {}).get("sessionId")
            if not session_id:
                raise RuntimeError("Target.attachToTarget did not return a sessionId")
            req["sessionId"] = session_id

        msg = await _send(req, f"waiting for response to {method}")
        if "error" in msg:
            raise RuntimeError(f"CDP error: {msg['error']}")
        return msg.get("result", {})

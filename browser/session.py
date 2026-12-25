"""Browser sessions for ``browser_exec``: one session per cache key, created in a fixed precedence and
always carrying a ``cdp_url``.

Precedence (``BU_CDP_*`` operator env is honoured earlier, by ``browser_exec``):
CDP override (live ``/browser connect`` > ``BROWSER_CDP_URL`` > ``browser.cdp_url``) > hybrid ``::local``
sidecar (private URL, never the real profile) > cloud provider (``create_session``; on failure a LOCAL
session marked ``fallback_from_cloud``) > local.

The local branch is NOT itself a fallback chain. It tries the consented real profile when
``browser.use_real_profile`` is on, and otherwise (consent off, the profile can't load, or a
no-profile engine like Lightpanda) runs a browser that does not load the real profile, on the
configured engine: the packaged Chromium by default, or Lightpanda only when
``browser.engine: lightpanda`` is set. That browser is fresh unless a persistent profile is
configured (``browser.user_data_dir``, Bot Desktop), which keeps its own cookies across runs.
Lightpanda is a configured engine choice, never a rung tried automatically.

State lives here; sibling modules (``browser_session_*``) late-import this module inside functions.
"""

from __future__ import annotations

import atexit
import logging
import threading
import uuid
from typing import Any, Callable, Optional

from bots.desktop import placement, runtime as desktop_runtime
from browser import lightpanda, session_real_profile
from browser.session_real_profile import real_profile_consented, real_profile_key, sandbox_fallback_note, served_choice
from hermes_cli import browser_connect
from hermes_cli.config import DEFAULT_CONFIG
from hermes_constants import hermes_home_key
from utils import env_int

logger = logging.getLogger(__name__)

LOCAL_SUFFIX = "::local"
# browser_exec's ``local=true`` real-profile route under a cloud backend: its own key, so the cloud route's key
# never resolves to the user's profile (and vice versa).
REAL_PROFILE_SUFFIX = "::rp"
# ``real_profile_choice`` of a session whose choice is not known: it is never reused for the next call.
UNKNOWN_CHOICE = "unknown"

# Inactivity timeout: config.yaml is authoritative; BROWSER_INACTIVITY_TIMEOUT stays a legacy env fallback.
DEFAULT_SESSION_INACTIVITY_TIMEOUT = int(DEFAULT_CONFIG.get("browser", {}).get("inactivity_timeout", 120))


def _get_session_inactivity_timeout() -> int:
    from browser.session_cloud import inactivity_timeout
    return inactivity_timeout(env_int("BROWSER_INACTIVITY_TIMEOUT", DEFAULT_SESSION_INACTIVITY_TIMEOUT))


BROWSER_SESSION_INACTIVITY_TIMEOUT = _get_session_inactivity_timeout()
# Orphan reap cadence: a startup-only reap never recovers a leak that appears in a long-lived process.
BROWSER_ORPHAN_REAP_INTERVAL = 300
MAX_INACTIVITY_CLEANUP_FAILURES = 3

_active_sessions: dict[str, dict[str, Any]] = {}
_session_last_activity: dict[str, float] = {}
# Owner Hermes home per session: the janitor is one process-global thread, so each teardown re-enters the
# OWNING profile's scope (#86402).
_session_owner_homes: dict[str, str] = {}
_cleanup_failures: dict[str, int] = {}  # consecutive janitor failures (#100738)
_cleanup_lock = threading.Lock()  # protects every dict above
_cleanup_thread: Optional[threading.Thread] = None
_cleanup_running = False
_cleanup_done = False

# A session built while its profile published a new live endpoint is closed and rebuilt; bounded so a
# flapping connect/disconnect loop cannot keep a call building browsers forever.
_STALE_ENDPOINT_RETRIES = 2


# ── Env ──────────────────────────────────────────────────────────────────────────────────────────────

def build_browser_env() -> dict:
    """Env for every browser child (Chromium, ``lightpanda serve``, the harness CLI base): the served
    profile's child env WITHOUT credentials, the Bot Desktop DISPLAY when its screen is up, a loopback
    NO_PROXY (a macOS system proxy would capture the local CDP dial, #110565), and a short TMPDIR
    (Chrome's SingletonSocket overflows the AF_UNIX path cap under a deep scratch dir)."""
    from agent.proxy_bypass import add_loopback_no_proxy
    from hermes_constants import socket_safe_tmpdir
    from bots.desktop.runtime import desktop_env
    from terminal_backends.local import served_profile_child_env
    env = add_loopback_no_proxy(desktop_env(served_profile_child_env(inherit_credentials=False)))
    env["TMPDIR"] = socket_safe_tmpdir()
    return env


# ── Bot Desktop fence ────────────────────────────────────────────────────────────────────────────────

def _visible_on_screen(session_info: dict[str, Any]) -> bool:
    """Whether a LOCAL session is a window a human on a shared or host screen could see and type into: a
    headed browser, the real profile and the sandbox's always are, Lightpanda never is, and when headedness
    cannot be read it counts as visible (an unreadable answer must not unfence a browser)."""
    features = session_info.get("features") or {}
    if features.get("lightpanda"):
        return False
    if features.get("real_profile") or features.get("sandbox"):
        return True
    try:
        from browser.session_cloud import is_headed_mode
        return bool(is_headed_mode())
    except Exception:
        logger.warning("Could not tell whether the local browser is headed; fencing it", exc_info=True)
        return True


def shares_bot_desktop_browser(session_info: dict[str, Any]) -> bool:
    """Whether the Bot Desktop lease fences this session. A LOCAL session is the screen a human who took
    over is typing into when a DISPLAY is published for this profile or the human holds its PRIVATE lease
    (headless or not, as before). A shared or host screen is only the browser's screen when the window is
    visible there (:func:`_visible_on_screen`); a headless one keeps running. Cloud / user-supplied CDP
    sessions are another browser, never fenced."""
    if not (session_info.get("features") or {}).get("local"):
        return False
    from bots.desktop import lease as _bd_lease, runtime as _bd_runtime
    if _bd_runtime.published_env().get("DISPLAY") or _private_human_holds(_bd_lease):
        return True
    return _visible_on_screen(session_info)


def _private_human_holds(_bd_lease) -> bool:
    """The profile's own record only; a shared or host takeover says nothing about a browser nobody sees."""
    return _bd_lease.private_holds()


def human_holds_shared_browser(session_info: dict[str, Any]) -> bool:
    """True while a human holds the screen the browser ``session_info`` shares with them; the janitor treats
    that as activity (reaping it mid-login kills the human's session, #110064). Never raises: when the lease cannot be read the session is kept, not reaped."""
    try:
        if not shares_bot_desktop_browser(session_info):
            return False
        from bots.desktop import lease as _bd_lease, runtime as _bd_runtime
        try:
            _bd_runtime.screen_provider()  # a profile whose Screen was never opened is bound, so a held VM counts
        except _bd_runtime.ScreenUnavailable:
            pass  # a provider that cannot answer is not a human's hold; the records still say who holds
        if _bd_lease.human_holds():  # this profile's screen, private or shared (unreadable counts as held)
            return True
        if not _bd_runtime.drives_host_screen():
            return False
        try:
            _bd_lease.agent_admission(drives_host=True)  # only the host record can still refuse
        except _bd_lease.HumanHasControl:
            return True
        return False
    except Exception:
        logger.warning("Could not tell whether a human holds the browser's screen; keeping the session", exc_info=True)
        return True


def _epoch_moved(admitted: tuple) -> bool:
    """Whether any record of the whole admission (this profile's, its shared screen's, the host's) changed
    since ``admitted``, so a takeover through another profile on the screen, even one already handed back,
    voids the result. A record that no longer applies is ignored (starting a screen ends the host's). A
    provider that failed meanwhile raises ``HumanHasControl`` with its own reason."""
    from bots.desktop import lease as _bd_lease, runtime as _bd_runtime
    try:
        now = dict(_bd_runtime.agent_admission().epoch)
    except _bd_lease.HumanHasControl as e:
        if str(e) != _bd_lease.HUMAN_CONTROL_MESSAGE:
            raise
        return True
    return any(now.get(label, epoch) != epoch for label, epoch in admitted) or not now.keys() <= dict(admitted).keys()


def run_fenced(session_info: dict[str, Any], fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """Run ``fn`` under the Bot Desktop lease fence when ``session_info`` is a LOCAL browser the fence covers.

    While a human holds the screen every action AND read against it is refused (the page may show their
    credential); the fence brackets the whole run so a takeover mid-command, even one made through another
    profile on the same screen and already handed back, also voids the result. A provider that cannot answer
    refuses with its own reason.
    """
    if not shares_bot_desktop_browser(session_info):
        return fn()
    from bots.desktop import lease as _bd_lease, runtime as _bd_runtime
    try:
        admitted = _bd_runtime.agent_admission()
    except _bd_lease.HumanHasControl as e:
        return {"success": False, "error": str(e), "code": "human_has_control"}
    result = fn()
    try:
        moved = _epoch_moved(admitted.epoch)
    except _bd_lease.HumanHasControl as e:
        return {"success": False, "error": str(e), "code": "human_has_control"}
    if moved:
        return {"success": False, "code": "human_has_control",
                "error": "A human took over the bot's screen while this browser command ran; its result was "
                         "discarded, but the action may have taken effect. Tell the user what you need. Once they hand "
                         "back control, check the result. Do not repeat a potentially duplicate action while its outcome is unknown."}
    return result


def ensure_screen_for_headed_chromium() -> None:
    """Tool-call boundary for ``bot_desktop.auto_start``: a headed Chromium is about to start, so a headless
    profile gets its screen first. Headless browsing and Lightpanda never bring one up."""
    from browser.session_cloud import is_headed_mode
    if is_headed_mode():
        from bots.desktop.runtime import ensure_started_for_tool
        ensure_started_for_tool()


# ── Session records ──────────────────────────────────────────────────────────────────────────────────

def _session_record(prefix: str, cdp_url: Optional[str], features: dict[str, Any]) -> dict[str, Any]:
    """Fresh session dict with a random ``<prefix>_<hex10>`` session name (log / Lightpanda identity)."""
    return {"session_name": f"{prefix}_{uuid.uuid4().hex[:10]}", "bb_session_id": None,
            "cdp_url": cdp_url, "features": features}


def is_local_sidecar_key(session_key: str) -> bool:
    return session_key.endswith(LOCAL_SUFFIX)


def owner_task_id(session_key: str) -> str:
    """The task a session key belongs to: strips the ``::local`` sidecar suffix and the ``@<home>`` served
    profile tag browser_exec adds (per-turn cleanup is called with the bare task id)."""
    key = session_key[: -len(LOCAL_SUFFIX)] if is_local_sidecar_key(session_key) else session_key
    key = key.removesuffix(REAL_PROFILE_SUFFIX)
    return key.rsplit("@", 1)[0] if "@" in key else key


def real_profile_note(cache_key: Optional[str]) -> Optional[str]:
    """The real-profile fallback note on ``cache_key``'s existing session; never creates or touches one."""
    with _cleanup_lock:
        return (_active_sessions.get(cache_key or "default") or {}).get("real_profile_unavailable")


def session_for_task(task_id: Optional[str]) -> dict[str, Any]:
    """The active session serving ``task_id`` (its exact key, else one whose owner is that task), or {}."""
    task = task_id or "default"
    with _cleanup_lock:
        if task in _active_sessions:
            return _active_sessions[task]
        return next((info for key, info in _active_sessions.items()
                     if owner_task_id(key) == task and not is_local_sidecar_key(key)), {})


# ── Session creation ─────────────────────────────────────────────────────────────────────────────────

def _bot_desktop_target() -> Optional[tuple[str, dict[str, Any]]]:
    """``(launcher key, launch kwargs)`` for the shared Bot Desktop profile while its host screen is up: the
    agent's Chromium and the dock's Browser icon are THE SAME browser (binary + user-data-dir), and a dock
    instance a human already started is attached, never relaunched."""
    from bots.desktop import runtime as _bd_runtime
    if not _bd_runtime.published_env().get("DISPLAY"):
        return None
    from browser import desktop_profile as _bd_browser
    udd = str(_bd_browser.profile_dir())
    return f"profile:{udd}", {"executable": _bd_browser.executable(), "user_data_dir": udd, "ephemeral": False,
                              "extra_args": _bd_browser.SHARED_PROFILE_ARGS}


def _launch_target(cache_key: str) -> tuple[str, dict[str, Any], bool]:
    """``(launcher key, launch kwargs, shared)``. A persistent profile (Bot Desktop, ``browser.user_data_dir``)
    is keyed by its dir so every cache key shares the one Chromium Chromium's singleton allows on it."""
    bot_desktop = _bot_desktop_target()
    if bot_desktop is not None:
        return bot_desktop[0], bot_desktop[1], True
    from browser.session_cloud import user_data_dir
    udd = user_data_dir()
    if udd:
        return f"profile:{udd}", {"user_data_dir": udd, "ephemeral": False}, True
    return cache_key, {}, False


def keeps_sign_ins(cache_key: str) -> bool:
    """Whether the local browser ``cache_key`` has or would get keeps a profile between sessions, so it may be signed
    in as somebody: it can't stand in for a fresh one."""
    with _cleanup_lock:
        existing = _active_sessions.get(cache_key)
    if existing is not None:
        return bool(existing.get("shared_profile"))
    if lightpanda.using_lightpanda_engine():
        return False
    if desktop_runtime.tool_placement() == placement.TERMINAL:
        return True
    ensure_screen_for_headed_chromium()  # as the launch does: an auto-started screen selects the Bot Desktop profile
    return _launch_target(cache_key)[2]


def _create_chromium_session(cache_key: str, *, fresh: bool = False) -> dict[str, Any]:
    """``fresh``: a throwaway profile even where a persistent one is configured, which may be signed in."""
    try:
        # Policy first: a refused placement raises, a terminal placement starts its sandbox screen; neither
        # ever falls back to a host browser.
        where = desktop_runtime.tool_placement()
    except RuntimeError as exc:
        raise RuntimeError(f"The browser cannot run here: {exc}") from exc
    if where == placement.TERMINAL:
        from browser.session_sandbox import create_sandbox_session
        return create_sandbox_session(cache_key)
    from browser.launcher import launch_chromium
    ensure_screen_for_headed_chromium()  # first: an auto-started screen selects the Bot Desktop profile
    launcher_key, kwargs, shared = (cache_key, {}, False) if fresh else _launch_target(cache_key)
    browser, err = launch_chromium(launcher_key, **kwargs)
    if browser is None:
        raise RuntimeError(err or "the local browser could not be started")
    info = _session_record("h", browser.cdp_url, {"local": True})
    info.update(launcher_key=launcher_key, shared_profile=shared)
    logger.info("Created local browser session %s for %s (Chromium pid %s)", info["session_name"], cache_key, browser.pid)
    return info


def _create_lightpanda_session(cache_key: str) -> dict[str, Any]:
    from browser.lightpanda import launch_lightpanda
    from browser.session_cloud import is_local_backend
    info = _session_record("lp", None, {"local": True, "lightpanda": True})
    server, err = launch_lightpanda(info["session_name"], block_private_networks=not is_local_backend())
    if err:
        raise RuntimeError(err)
    info["cdp_url"] = server.cdp_url
    logger.info("Created Lightpanda session %s (port %s) for %s", info["session_name"], server.port, cache_key)
    return info


def _create_local_session(cache_key: str, allow_real_profile: bool = True) -> dict[str, Any]:
    """Local session. The ONE place real profile vs fresh browser is decided: when the consented profile
    can't load, the fresh browser carries ``real_profile_unavailable`` so the first result tells the model it
    is signed out. The hybrid sidecar passes ``allow_real_profile=False``: the user's cookie jar must not
    reach an arbitrary internal host the model chose."""
    if not allow_real_profile:
        return _create_engine_session(cache_key)
    asked = _choice_or_unknown()
    cdp_url, err = session_real_profile.real_profile_cdp()
    if cdp_url and not err:
        info = _session_record("rp", cdp_url, {"local": True, "real_profile": True})
        info.update(launcher_key=real_profile_key(), shared_profile=True,
                    real_profile_choice=served_choice(cdp_url) or UNKNOWN_CHOICE)
        logger.info("Created real-profile local session %s for %s", info["session_name"], cache_key)
        return info
    if not err:  # consent is off; the record says so, and turning it on replaces this session
        return {**_create_engine_session(cache_key), "real_profile_choice": None}
    logger.warning("real-profile unavailable for %s, using a fresh browser: %s", cache_key, err)
    info = _create_engine_session(cache_key, fresh=True)
    note = sandbox_fallback_note if info["features"].get("sandbox") else session_real_profile.real_profile_fallback_note
    # One saved during the launch may be the one that failed: then neither is on record as tried.
    info.update(real_profile_unavailable=note(err),
                real_profile_choice=asked if asked == _choice_or_unknown() else UNKNOWN_CHOICE)
    return info


def _create_engine_session(cache_key: str, *, fresh: bool = False) -> dict[str, Any]:
    if lightpanda.using_lightpanda_engine():
        return _create_lightpanda_session(cache_key)
    return _create_chromium_session(cache_key, fresh=True) if fresh else _create_chromium_session(cache_key)


def _create_cloud_session_or_fallback(cache_key: str, provider) -> dict[str, Any]:
    """Cloud session; on failure (429, quota, outage) a LOCAL launcher session marked ``fallback_from_cloud``.
    ``cdp_url`` is resolved here because some providers return an HTTP discovery URL."""
    from browser.session_cdp import resolve_cdp_override
    try:
        session_info = provider.create_session(cache_key)
        if not session_info or not isinstance(session_info, dict):
            raise ValueError(f"Cloud provider returned invalid session: {session_info!r}")
    except Exception as e:  # health: allow BLE001 -- any provider failure falls back to a local browser
        provider_name = type(provider).__name__
        logger.warning("Cloud provider %s failed (%s); falling back to local Chromium for %s",
                       provider_name, e, cache_key, exc_info=True)
        try:
            local = _create_local_session(cache_key)
        except browser_connect.RealProfileSettingsUnreadable:
            raise
        except Exception as local_error:  # health: allow BLE001 -- report both failures together
            raise RuntimeError(f"Cloud provider {provider_name} failed ({e}) and local "
                               f"fallback also failed ({local_error})") from e
        return {**local, "fallback_from_cloud": True, "fallback_reason": str(e), "fallback_provider": provider_name}
    session_info = dict(session_info)
    if session_info.get("cdp_url"):
        session_info["cdp_url"] = resolve_cdp_override(str(session_info["cdp_url"]))
    return session_info


def _create_session_for_key(cache_key: str, force_local: bool) -> dict[str, Any]:
    """Fresh session (runs OUTSIDE the lock: cloud mode makes a network call, a launch takes seconds)."""
    from browser.session_cdp import get_cdp_override
    from browser.session_cloud import get_cloud_provider
    override = get_cdp_override()
    if override and not force_local:
        logger.info("Created CDP browser session for %s", cache_key)
        return _session_record("cdp", override, {"cdp_override": True})
    if force_local:
        return _create_local_session(cache_key, allow_real_profile=False)
    provider = get_cloud_provider()
    if provider is None:
        return _create_local_session(cache_key)
    return _create_cloud_session_or_fallback(cache_key, provider)


def _backend_dead(session_info: dict[str, Any]) -> bool:
    """True when a local session's process is gone (Chromium crashed or was killed, ``lightpanda serve``
    exited): the next call builds a fresh one instead of handing out a dead endpoint.

    A launcher key is shared by every cache key on one persistent profile, so a live browser on the key is
    not enough: when another key relaunched it after a crash, this record still names the dead endpoint."""
    features = session_info.get("features") or {}
    if features.get("lightpanda"):
        from browser.lightpanda import get_server
        server = get_server(session_info.get("session_name", ""))
        return server is None or not server.is_alive()
    if features.get("sandbox"):
        from browser.session_sandbox import sandbox_browser_alive
        return not sandbox_browser_alive(session_info)
    launcher_key = session_info.get("launcher_key")
    if launcher_key:
        from browser.launcher import get_browser
        browser = get_browser(launcher_key)
        return browser is None or browser.cdp_url != session_info.get("cdp_url")
    return False


def _real_profile_choice() -> Optional[tuple]:
    """Whose browser the user chose for the agent; None with real-profile browsing off. Raises
    ``RealProfileSettingsUnreadable``."""
    return browser_connect.real_profile_choice() if real_profile_consented() else None


def _choice_or_unknown() -> Any:
    try:
        return _real_profile_choice()
    except browser_connect.RealProfileSettingsUnreadable:
        return UNKNOWN_CHOICE


def _choice_changed(session_info: dict[str, Any]) -> bool:
    """True for a local session made for an earlier choice, on the real profile or not: however alive its browser is,
    it is the wrong one now. Raises when the choice can't be read: neither reusing nor closing it would be right."""
    if "real_profile_choice" not in session_info:
        return False
    made_for = session_info["real_profile_choice"]
    return made_for == UNKNOWN_CHOICE or made_for != _real_profile_choice()


def _reuse_or_evict(cache_key: str, *, choice_only: bool = False) -> Optional[dict[str, Any]]:
    """The live session under ``cache_key``, else None once an unusable one is torn down. ``choice_only`` judges
    just the choice it was made for."""
    from browser import session_lifecycle as _lifecycle
    with _cleanup_lock:
        existing = _active_sessions.get(cache_key)
    if existing is None:
        return None
    if not (_choice_changed(existing) or not choice_only
            and (_lifecycle.session_has_expired(existing) or _backend_dead(existing))):
        return existing
    logger.info("Replacing expired, dead or no longer chosen browser session for %s", cache_key)
    _lifecycle.cleanup_single_session(cache_key)
    _lifecycle.update_session_activity(cache_key)  # teardown dropped the entry; track the replacement
    with _cleanup_lock:
        replacement = _active_sessions.get(cache_key)  # another thread may already have rebuilt it
    return replacement if replacement is not None and replacement is not existing else None


def _publish(cache_key: str, session_info: dict[str, Any], home_key: str) -> dict[str, Any]:
    session_info = dict(session_info)
    session_info.setdefault("session_key", cache_key)
    session_info.setdefault("owner_task_id", owner_task_id(cache_key))
    session_info.setdefault("home_key", home_key)  # the profile reaped on /browser connect
    _active_sessions[cache_key] = session_info
    return session_info


def register_real_profile_session(cache_key: str, cdp_url: str) -> dict[str, Any]:
    """Publish the real-profile browser browser_exec reached directly under ``cache_key`` (the record
    ``_create_local_session`` builds), so teardown and the janitor's tab sweep cover its tabs. Teardown of a
    real-profile record only closes this session's tabs; the shared browser itself is never stopped here."""
    _reuse_or_evict(cache_key, choice_only=True)
    with _cleanup_lock:
        existing = _active_sessions.get(cache_key)
        if existing is not None and (existing.get("cdp_url") == cdp_url
                                     or not (existing.get("features") or {}).get("real_profile")):
            return existing
        info = _session_record("rp", cdp_url, {"local": True, "real_profile": True})
        info.update(launcher_key=real_profile_key(), shared_profile=True, real_profile_choice=served_choice(cdp_url) or UNKNOWN_CHOICE)
        return _publish(cache_key, info, hermes_home_key())


def get_session_info(cache_key: Optional[str] = None) -> dict[str, Any]:
    """Get or create the session for ``cache_key`` (thread-safe); starts the inactivity janitor and touches
    activity. A ``::local`` key forces a local browser even with a cloud provider configured."""
    from browser import session_lifecycle as _lifecycle
    from browser.session_cdp import ensure_cdp_supervisor, live_cdp_generation
    key = cache_key or "default"
    _lifecycle.start_cleanup_thread()
    _lifecycle.update_session_activity(key)
    reused = _reuse_or_evict(key)
    if reused is not None:
        return reused

    force_local = is_local_sidecar_key(key)
    home_key = hermes_home_key()
    for attempt in range(_STALE_ENDPOINT_RETRIES + 1):
        generation = live_cdp_generation(home_key)
        session_info = _create_session_for_key(key, force_local)
        with _cleanup_lock:
            if key in _active_sessions:  # created concurrently during the launch: don't leak ours
                winner = _active_sessions[key]
                stale_ours = session_info
                session_info = None
            else:
                winner = stale_ours = None
                # A /browser connect publish while ours was built may mean it resolved the old endpoint:
                # never publish it (a concurrent caller would get a browser being closed); rebuild.
                if live_cdp_generation(home_key) == generation or attempt == _STALE_ENDPOINT_RETRIES:
                    session_info = _publish(key, session_info, home_key)
                    break
        if winner is not None:
            _lifecycle.release_session_backend(key, stale_ours)
            return winner
        logger.info("Browser endpoint changed during session creation for %s; recreating", key)
        _lifecycle.release_session_backend(key, session_info)

    # Cloud / CDP-override sessions get the supervisor here (dialogs, frame tree, vault fill). Local
    # browsers are attached by browser_exec per call under the task id.
    assert session_info is not None
    if not (session_info.get("features") or {}).get("local"):
        ensure_cdp_supervisor(key)
    return session_info


def _atexit_cleanup() -> None:
    """atexit only — NO SIGINT/SIGTERM handlers calling sys.exit(): a SystemExit raised inside a
    prompt_toolkit key-binding callback corrupts the coroutine state and makes the process unkillable."""
    try:
        from browser.session_lifecycle import emergency_cleanup_all_sessions, stop_cleanup_thread
    except ImportError:  # half-updated tree mid-`hermes update` (#112437): nothing resolvable to clean
        return
    emergency_cleanup_all_sessions()
    stop_cleanup_thread()


atexit.register(_atexit_cleanup)

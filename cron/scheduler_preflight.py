"""Cron pre-run preflight: transient provider-resolution error classification, provider-key /
delivery-target / skills checks, and the shared-route adapter view used by satellite profiles.

Split out of ``cron.scheduler``. Import names from this module directly (``cron.scheduler`` only
imports the few it calls itself). Origin-resident helpers and sibling split modules are reached
late-bound (``_sched`` / module refs at the bottom) so monkeypatching the defining module works.
"""

from __future__ import annotations

import contextlib
import contextvars
import errno
import json
import logging
import os
import re
import threading
from typing import Optional

from cron import inbox as _inbox
from cron.env_settings import cron_env_setting
from cron.job_args import cron_send_base_url
from hermes_cli.profile_env import is_process_home

# Log-record parity with the origin module.
logger = logging.getLogger("cron.scheduler")

# Error-string prefixes from ``run_job``; ``run_one_job`` keys off them for last_status and the
# alert-once dedup. ``:silent`` = already alerted on a previous tick — do not deliver again.
BLOCKED_CONFIG_MARKER = "[blocked_config]"
BLOCKED_CONFIG_SILENT_MARKER = "[blocked_config:silent]"

_TRANSIENT_NET_EXC_NAMES = frozenset({
    "ConnectError", "ConnectTimeout", "ReadTimeout", "WriteTimeout", "PoolTimeout", "NetworkError",
    "TimeoutException", "ClientConnectorError", "ClientConnectorDNSError", "ServerTimeoutError",
    "ClientOSError"})
_DNS_FAILURE_NEEDLES = ("nodename nor servname", "name or service not known")
_TRANSIENT_OSERROR_NEEDLES = _DNS_FAILURE_NEEDLES + (
    "temporary failure in name resolution", "network is unreachable")
_TRANSIENT_HTTP_NEEDLES = _TRANSIENT_OSERROR_NEEDLES + (
    "failed to resolve", "connection refused", "timed out", "timeout")
_TRANSIENT_ERRNOS = frozenset({
    errno.ECONNREFUSED, errno.ECONNRESET, errno.EHOSTUNREACH, errno.ENETUNREACH, errno.ENETDOWN,
    errno.ETIMEDOUT, errno.EAGAIN})


def _is_transient_provider_resolve_error(exc: BaseException) -> bool:
    """True when primary provider resolution failed for a transient network reason (DNS blip,
    ConnectError...). Must be eligible for ``fallback_providers`` like AuthError, else a healthy
    fallback rung is never tried and the job dies before the first model call."""
    import socket

    # gaierror carries EAI_* codes, plain OSError carries errno — never mix the namespaces (raw
    # literals like {8, 7, 11} are macOS-only and wrong on Linux).
    eai_transient = {
        getattr(socket, n) for n in ("EAI_NONAME", "EAI_AGAIN", "EAI_FAIL", "EAI_NODATA")
        if hasattr(socket, n)
    }
    from hermes_cli.auth_constants import is_transient_auth_error

    # Walk the cause chain; the scheduler wraps raw transport errors.
    seen: set[int] = set()
    cur: Optional[BaseException] = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        module = type(cur).__module__ or ""
        msg = str(cur).lower()
        # An OAuth token endpoint that failed transiently (5xx, reset) during the resolve: the
        # sign-in is kept, so the run is as re-runnable as one that lost DNS.
        if type(cur).__name__ in _TRANSIENT_NET_EXC_NAMES or is_transient_auth_error(cur):
            return True
        if any(m in module for m in ("httpx", "httpcore", "aiohttp")) and any(
            needle in msg for needle in _TRANSIENT_HTTP_NEEDLES):
            return True
        if isinstance(cur, OSError):
            if isinstance(cur, socket.gaierror):
                if cur.errno in eai_transient:
                    return True
            elif getattr(cur, "errno", None) in _TRANSIENT_ERRNOS:
                return True
            if any(needle in msg for needle in _TRANSIENT_OSERROR_NEEDLES):
                return True
        # Bare exceptions that carry the raw DNS text (format_runtime_provider_error).
        if any(needle in msg for needle in _DNS_FAILURE_NEEDLES):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _cron_preflight_enabled(cfg: dict) -> bool:
    """Preflight is ON unless ``cron.preflight`` is literally ``false``."""
    cron_cfg = (cfg or {}).get("cron")
    return not isinstance(cron_cfg, dict) or cron_cfg.get("preflight", True) is not False


def cron_default_provider(cfg: dict) -> str:
    """``cron.model_provider``: the provider every cron job without its own pin resolves through."""
    cron = cfg.get("cron") if isinstance(cfg, dict) else None
    return str(cron.get("model_provider") or "").strip() if isinstance(cron, dict) else ""


def _preflight_check_provider_key(job: dict, cfg: dict, on_error: Optional[str] = None) -> Optional[str]:
    """READ-ONLY probe: would provider resolution fail for lack of a key? Mirrors run_job's
    requested-provider computation. Skipped when the job has a fallback chain — auth-fallback may
    legitimately rescue a missing primary key. A pinned job has none (``_job_fallback_chain``), so
    its missing key blocks even when the global chain is configured. ``on_error`` is returned when
    the probe itself breaks (the scheduler fails open with None; `cron doctor` passes a reason so
    an unfinished check never reads as recovery)."""
    try:
        if _sched._job_fallback_chain(job, cfg):
            return None
    except Exception:
        return on_error  # scheduler: fail-open, never block on a preflight-internal error

    requested = job.get("provider") or cron_default_provider(cfg) or None
    model = job.get("model") or cron_env_setting("HERMES_MODEL") or ""

    from hermes_cli.auth import AuthError, is_rate_limited_auth_error
    from hermes_cli.auth_constants import is_transient_auth_error
    try:
        from hermes_cli.runtime_provider import resolve_runtime_provider
        kwargs = {"requested": requested, "target_model": model}
        if job.get("base_url"):
            kwargs["explicit_base_url"] = cron_send_base_url(job.get("provider"), job["base_url"])
        kwargs = _sched._default_alias_request(job, cfg) or kwargs  # the route the run sends
        resolve_runtime_provider(**kwargs)
    except AuthError as exc:
        if is_rate_limited_auth_error(exc) or is_transient_auth_error(exc):
            # Quota/rate-limit is not a missing credential: let the real path report it and hold
            # the job through the provider's window (cron/quota_hold.py, #89376). Neither is a
            # token endpoint that failed transiently: the sign-in is kept, the run retries it.
            return None
        return (
            f"provider credential missing: {exc} {_credential_store_scope_label()}. "
            "Set the provider API key in .env (or `hermes setup`) for that home, or pin a "
            "working provider via `hermes cron edit "
            f"{job.get('id')} --provider <p>`."
        )
    except Exception:
        return on_error  # non-auth errors are not a missing-credential verdict; real path reports them
    return None


def _credential_store_scope_label() -> str:
    """``[profile '<name>', HERMES_HOME <path>]`` for the home this preflight read credentials from.

    The verdict must name the store it judged: a scheduler process whose home differs from the
    shell where "the same credential works" (Docker HOME vs HERMES_HOME, a multiplexed satellite
    profile, a gateway launched without the shell's env) otherwise reports a bare "No credentials
    stored" that cannot be told apart from a real login gap (#116213).
    """
    from hermes_cli.profiles import get_active_profile_name
    from hermes_constants import get_hermes_home
    return f"[profile '{get_active_profile_name() or 'default'}', HERMES_HOME {get_hermes_home()}]"


class _RoutePass:
    """What one pass shares: the primary's routes (read on first use) and each route's resolved
    profile directory. ``open`` drops to False when the pass ends: a context copied inside the pass
    (a dispatched job's worker) still references it and must then read fresh."""

    __slots__ = ("dirs", "lock", "open", "routes")

    def __init__(self) -> None:
        self.open = True
        self.routes: list | None = None
        self.dirs: dict = {}
        self.lock = threading.Lock()

    def profile_dir(self, name: str):
        cached = self.dirs.get(name)
        if cached is not None:
            return cached
        resolved = _resolved_profile_dir(name)
        with self.lock:
            if resolved is None:
                return self.dirs.get(name)
            return self.dirs.setdefault(name, resolved)


# The multiplex cron ticker asks for the primary's routes once per served profile per cycle. The
# answer's inputs are the same for every profile in the cycle, and re-deriving them per profile made
# the cycle cost grow with profiles x routes (#138105).
_ROUTE_PASS: contextvars.ContextVar[_RoutePass | None] = contextvars.ContextVar(
    "cron_primary_route_pass", default=None)


@contextlib.contextmanager
def primary_routes_pass():
    """Inside the block, every profile's route lookup shares the first read of the primary's
    ``profile_routes`` published in it (a lookup racing that first read adopts it; a failed read
    is retried) and the first successfully published directory for each profile name; outside it, each
    lookup reads fresh. The multiplex ticker takes one snapshot per cycle, not per profile.
    Recovery and legacy delivery can block between profiles: later profiles and workers that
    look up routes before the pass closes can therefore see a route revoked during that wait.
    Closing the pass affects new lookups, not adapter views already built from the snapshot."""
    shared = _RoutePass()
    token = _ROUTE_PASS.set(shared)
    try:
        yield
    finally:
        shared.open = False
        _ROUTE_PASS.reset(token)


def _primary_profile_routes_for_current_home() -> list:
    """Primary gateway ``profile_routes`` targeting the profile being served; ``[]`` if this IS the
    primary home. Satellite crons are ticked and delivered by the primary gateway (a satellite
    holding its own token is a ``duplicate_credential`` fatal). Reads the primary home's YAML
    layers (user file + managed-scope overlay, top-level or nested ``gateway.``) through the same
    loader ``load_gateway_config()`` uses, without bridging platform config into this process.
    Shared by preflight rescue and delivery-time resolution so they cannot drift.

    Under ``gateway.multiplex_profiles`` a satellite profile's cron jobs are ticked by the primary gateway's
    in-process ticker (#69377) and delivered through the primary gateway's live adapters — the satellite
    home never holds the platform credentials itself (giving it a token of its own is a
    ``duplicate_credential`` fatal).
    """
    return _primary_route_tables_for_current_home()[0]


def _resolved_profile_dir(name: str):
    try:
        from hermes_cli.profiles import get_profile_dir

        return _sched.Path(get_profile_dir(name)).expanduser().resolve(strict=False)
    except Exception:  # health: allow BLE001 -- invalid or unresolvable profile names match no home
        return None


def _primary_route_tables_for_current_home():
    """``(this profile's routes, the shared bot's dispatch routes for every profile)`` from ONE
    read of the primary home's routes, so a send is never judged against a satellite table and a
    dispatch table from different reads. ``([], [])`` if this IS the primary home; ``([], None)``
    if the read fails — no route then lends the shared bot (fail closed)."""
    try:
        from hermes_constants import get_default_hermes_root, get_hermes_home
        primary_home = get_default_hermes_root()
        current_home = _sched.Path(get_hermes_home()).expanduser().resolve(strict=False)
        if primary_home.expanduser().resolve(strict=False) == current_home:
            return [], []  # this IS the primary home — nothing to consult

        shared = _ROUTE_PASS.get()
        if shared is None or not shared.open:
            routes, shared = _primary_routes(primary_home), _RoutePass()  # private to this lookup
        else:
            routes = shared.routes
        if routes is None:
            try:
                routes = _primary_routes(primary_home, strict_managed=True)
            except Exception:  # health: allow BLE001 -- retried fail-open below, as outside a pass
                # A table read without the managed layer serves this lookup only, so later
                # profiles re-read instead of inheriting it after the managed file recovers.
                routes = shared.routes  # unless another lookup published a complete one meanwhile
                if routes is None:
                    try:
                        routes = _primary_routes(primary_home)
                    except Exception:  # health: allow BLE001 -- re-raised unless a table was published
                        routes = shared.routes
                        if routes is None:
                            raise
                    else:
                        with shared.lock:
                            routes = routes if shared.routes is None else shared.routes
            else:
                with shared.lock:
                    if shared.routes is None:
                        shared.routes = routes
                    routes = shared.routes
        return ([route for route in routes if route.enabled and shared.profile_dir(route.profile) == current_home],
                [route for route in routes if route.enabled and route.bot_profile is None])
    except Exception:
        logger.debug("primary-gateway profile-route lookup unavailable", exc_info=True)
        return [], None


def _primary_routes(primary_home, *, strict_managed: bool = False) -> list:
    """Every ``profile_routes`` entry of the primary home, most-specific-first (dispatch order)."""
    # Same layers the primary gateway's own loader reads: routes pinned in the managed scope
    # (/etc/hermes/config.yaml) never reached the raw user-file read (#121212), so preflight
    # false-blocked and routed delivery failed closed on centrally-managed installs.
    from gateway.config_loader import read_yaml_layers
    # The caller runs inside the SATELLITE's secret scope (the gateway drain walks satellites under
    # their own profile scope), and ``${env:...}`` refs resolve through whatever scope is bound,
    # fail-closed. Expanding the primary's YAML there resolved its refs against the satellite's
    # .env: unresolved refs re-logged "keeping the literal placeholder" every housekeeping tick, and
    # a satellite key of the same name was substituted into the primary's config (#148606).
    # Bind only home + secrets: the terminal policy is not read here, and hydrating external
    # secret sources every housekeeping tick is the primary's boot job, not this read's.
    from agent.runtime_scope import bind_state, scope_for_profile
    with bind_state(scope_for_profile(primary_home), hydrate_secrets=False, terminal=False,
                    stamp_home=not is_process_home(primary_home)):
        layered = read_yaml_layers(primary_home.expanduser(), strict_managed=strict_managed)
    routes_raw = layered.get("profile_routes")
    if routes_raw is None and isinstance(layered.get("gateway"), dict):
        routes_raw = layered["gateway"].get("profile_routes")
    if not isinstance(routes_raw, list):
        return []
    from gateway.profile_routing import parse_profile_routes
    return parse_profile_routes(routes_raw)


def _delivery_platform_routed_from_primary_gateway(platform_name: str) -> bool:
    """True when the primary gateway routes this platform to the profile being served.

    scheduler is currently serving (preflight rescue, #97476).
    """
    platform_key = platform_name.lower()
    return any(
        str(route.platform).lower() == platform_key
        for route in _primary_profile_routes_for_current_home()
    )


# Platforms whose send scopes a thread/topic id to the target chat (Telegram topic, Slack thread_ts,
# Matrix thread root, Mattermost root post): a chat-only route may authorize a thread in its chat.
_CHAT_SCOPED_THREAD_PLATFORMS = frozenset({"telegram", "slack", "matrix", "mattermost"})


_READ_DISPATCH_ROUTES = object()  # default: read the primary home's table; None means the read failed


def _platform_key(platform) -> str:
    return str(getattr(platform, "value", platform)).lower()


def _snapshot(items) -> tuple:
    """Thread-safe snapshot of a live dict/set the gateway loop mutates concurrently."""
    for _ in range(3):
        try:
            return tuple(items)
        except RuntimeError:
            continue
    return tuple(items)


class SharedRouteAdapters:
    """Read-only adapter map for a secondary profile. On unowned platforms, ``get(platform, target)``
    resolves the primary native bot only if the inbound route matcher (``ProfileRoute.matches``) accepts
    the target; anything else (unmatched target, disabled route, other profile, or target-less
    ``get(platform)``) is a miss — fail closed, never the default bot. ``dispatch_routes`` are the
    shared bot's routes for every profile (default: the primary home's; ``None`` — the read failed —
    refuses every target); a hit also needs the most specific of them matching the target to name
    the same profile, as dispatch would pick it. Build cron's view with
    ``shared_route_adapters_for_current_home`` so both tables come from one read.

    On platforms in ``own_adapters`` or ``owned``, only the profile's own adapter may send, even
    if that bot disconnects. Other platforms may use a routed native bot or the shared Relay.
    This preserves the per-platform credential boundary of
    ``GatewayRunner._is_shared_bot_satellite(profile, platform)``. Live references (or zero-arg
    callables returning them) are kept rather than snapshotted so in-flight jobs see reconnects and
    credential hot-adds before delivery.

    See #101113.
    """

    def __init__(self, primary_adapters, routes, dispatch_routes=_READ_DISPATCH_ROUTES,
                 own_adapters=None, owned=None) -> None:
        self._own = own_adapters
        self._owned = (
            owned
            if (owned is None or callable(owned) or isinstance(owned, (set, frozenset, list, tuple, dict)))
            else tuple(owned)
        )
        self._primary = primary_adapters if primary_adapters is not None else {}
        self._routes = list(routes or [])
        if dispatch_routes is _READ_DISPATCH_ROUTES:
            dispatch_routes = _primary_route_tables_for_current_home()[1]
        self._dispatch_routes = None if dispatch_routes is None else list(dispatch_routes)

    def _live_own(self):
        own = self._own() if callable(self._own) else self._own
        return own if own is not None else {}

    def _live_owned(self):
        owned = self._owned() if callable(self._owned) else self._owned
        return owned if owned is not None else ()

    def __bool__(self) -> bool:
        return bool(self.relay_adapters()) or (bool(self._primary) and bool(self._routes))

    def relay_adapters(self) -> dict:
        """Expose only the shared Relay; delivery checks fronting and this profile's opt-out."""
        from gateway.config import Platform

        relay = self._primary.get(Platform.RELAY)
        return {Platform.RELAY: relay} if relay is not None else {}

    def owns(self, platform) -> bool:
        """Whether the profile has a bot of its own on *platform* (connected or not)."""
        platform_key = _platform_key(platform)
        if platform_key == "local":
            return False
        own = self._live_own()
        if own and (platform in own or any(_platform_key(p) == platform_key for p in _snapshot(own))):
            return True
        owned = self._live_owned()
        return bool(owned) and (
            platform in owned or any(_platform_key(p) == platform_key for p in _snapshot(owned))
        )

    def get(self, platform, target=None, default=None):
        if _platform_key(platform) == "local":
            return default
        if self.owns(platform):
            return self._live_own().get(platform, default)
        adapter = self._primary.get(platform)
        return adapter if adapter is not None and self.serves(platform, target) else default

    def serves(self, platform, target) -> bool:
        """True when an exact route maps *target* to this profile and dispatch would pick it too;
        the adapter-free half of ``get``, so preflight asks the same question delivery does."""
        if not target or self._dispatch_routes is None or self.owns(platform):
            return False
        platform_key = _platform_key(platform)
        chat_id = str(target.get("chat_id") or "") or None
        thread_id = target.get("thread_id")
        thread_id = str(thread_id) if thread_id else None
        # A cron target carries no inbound guild anchor, so a route's guild_id is matched against
        # itself — the target-exact discriminators (chat_id/thread_id) authorize the send. Without
        # this the documented ``guild_id + chat_id`` Discord route never authorized cron output.
        # A Telegram DM's chat id IS the user id for every bot (#104933), so a ``user_id`` DM route
        # is equally target-exact: feed the target chat id as the user discriminator. Without this
        # the documented ``user_id``-only Telegram DM route never authorized cron output and the
        # credentialless satellite fell to standalone "platform 'telegram' not configured/enabled"
        # (#146336). Other platforms' chat ids live in a separate id space than user ids, so their
        # ``user_id`` routes stay a miss — fail closed.
        # A thread the route does not pin is target-exact only where thread ids live inside the
        # chat; elsewhere (Discord, Feishu) the adapter sends to the thread id alone, so a routed
        # chat_id plus a foreign thread_id would reach any thread the bot sees (#147602).
        thread_escapes = bool(thread_id) and platform_key not in _CHAT_SCOPED_THREAD_PLATFORMS
        for route in self._routes:
            if str(route.platform).lower() != platform_key:
                continue
            if not (route.chat_id or route.thread_id or route.user_id):
                continue  # guild-only routes are not target-exact
            if thread_escapes and route.thread_id != thread_id:
                continue
            route_user_id = (
                str(chat_id) if route.user_id and platform_key == "telegram" else None
            )
            matched = dict(guild_id=route.guild_id, chat_id=chat_id, thread_id=thread_id, user_id=route_user_id)
            if not route.matches(str(route.platform), **matched):
                continue
            if self._dispatch_winner(route, matched, platform_key).profile == route.profile:
                return True
        return False

    def _dispatch_winner(self, route, matched, platform_key):
        """The route dispatch would pick for the target ``route`` matched: a chat-only route matches
        every thread of its chat, but a more specific route pinning one of them to another profile
        takes that thread (#147602). Same predicate and most-specific-first order as
        ``match_profile_route``; each guild is matched against itself, as above. ``route`` is itself
        a candidate, so a winner always exists."""
        candidates = sorted([*self._dispatch_routes, *self._routes], key=lambda r: r.specificity, reverse=True)
        if platform_key == "telegram":  # a DM's chat id is its sender's user id (#104933)
            matched = {**matched, "user_id": matched["chat_id"]}
        return next((r for r in candidates
                     if r.matches(str(route.platform), **{**matched, "guild_id": r.guild_id})), route)


def shared_route_adapters_for_current_home(primary_adapters, own_adapters=None, owned=None) -> SharedRouteAdapters:
    """Read profile and dispatch routes together. The shared Relay needs no native route."""
    routes, dispatch_routes = _primary_route_tables_for_current_home()
    return SharedRouteAdapters(primary_adapters, routes, dispatch_routes=dispatch_routes,
                               own_adapters=own_adapters, owned=owned)


def _resolve_own_adapters(own_adapters):
    if callable(own_adapters):
        resolved = own_adapters()
        return {} if resolved is None else resolved
    return own_adapters


def cron_delivery_adapters(own_adapters, owned, primary_adapters):
    """Use the profile's own bots on platforms it owns. On other platforms the tick and restart-safe
    drain may use the primary's route-matched native bot or the shared Relay."""
    if not primary_adapters:
        return _resolve_own_adapters(own_adapters)
    shared = shared_route_adapters_for_current_home(
        primary_adapters, own_adapters=own_adapters, owned=owned)
    return shared if shared else _resolve_own_adapters(own_adapters)


def has_credential_platform(adapters, owned=None) -> bool:
    """True when the profile has a bot of its own. Any local session (Desktop chat, CLI run, Kanban
    worker) adds a ``LOCAL`` adapter, which holds no platform credential: a profile with only that is
    still a credentialless satellite that may ride routed primary adapters. ``owned`` is the
    profile's ``_profile_bot_platforms`` entry: a bot that dropped leaves the live map while it
    disconnects and reconnects, and borrowing the primary meanwhile would send through the wrong bot."""
    return bool(owned) or any(
        getattr(platform, "value", platform) != "local" for platform in adapters or ())


def shared_route_serves(target: dict) -> bool:
    """The primary's bot serves *target* for the profile being served: an exact primary route maps it here
    (``SharedRouteAdapters.serves``) and the profile has no connected bot of its own on
    ``target["platform"]``, so cron rides the primary's adapter for that platform (per-platform
    ownership, matching ``cron_delivery_adapters``)."""
    routes, dispatch_routes = _primary_route_tables_for_current_home()
    if not SharedRouteAdapters({}, routes, dispatch_routes=dispatch_routes).serves(target["platform"], target):
        return False
    try:
        from gateway.config import load_gateway_config
        connected = load_gateway_config().get_connected_platforms()
    except Exception:
        logger.debug("shared-route check: gateway config unavailable", exc_info=True)
        return True  # the route decides, as when nothing reads this profile's bots
    platform_key = _platform_key(target["platform"])
    return platform_key not in {
        _platform_key(p) for p in (connected or ()) if _platform_key(p) != "local"
    }


def _preflight_check_delivery(job: dict) -> Optional[str]:
    """Check delivery targets resolve to configured platforms. Every destination (``origin`` and
    ``all`` expanded) first goes through delivery's own ``resolve_cron_destination``, so a platform
    that left core is blocked with the install exactly when delivery would name it, and passed when
    a primary route serves the parsed chat. ``origin``/``all`` get no other check (no gateway-config
    load). Unknown platform always blocks; known platform blocks
    only if the gateway config loads AND reports it unconnected; config load failures fail OPEN.
    ``failure_deliver`` gets the same platform rules — a typo'd failure platform would otherwise only
    surface when a failure occurs (NS-788) — but a failure-only destination the resolver cannot reach
    (its ``origin`` or a moved platform without the plugin) never blocks the run: the failure delivery
    attempt reports it."""
    deliver_value = _delivery._normalize_deliver_value(job.get("deliver", "local"))
    failure_deliver_value = _delivery._normalize_deliver_value(
        _delivery._delivery_lane_value(job, for_failure=True))
    lane_values = [(deliver_value, False)]
    if failure_deliver_value != deliver_value:
        lane_values.append((failure_deliver_value, True))
    platform_parts: list[str] = []
    for lane_value, failure_only in lane_values:
        for part in lane_value.split(","):
            part = part.strip()
            if not part or part.lower() == "local":
                continue
            # bot-chat targets deliver via a local subprocess; failures land in last_delivery_error.
            if _delivery.parse_bot_chat_deliver_token(part) is not None:
                continue
            if _delivery.parse_room_deliver_token(part) is not None:
                continue  # Group Chat posts write the room store directly; no adapter needed.
            if _inbox.is_inbox_token(part):
                continue  # Filing marks the run's own session row; no adapter needed.
            for token in _delivery._expand_routing_tokens(part):
                # A dry run of delivery: the same resolver names the install exactly when delivery would.
                target, error = _delivery.resolve_cron_destination(job, token, from_broadcast=part.lower() in _delivery._ROUTING_TOKENS)
                if error and failure_only:
                    # Needed only if the run fails: the failed delivery attempt reports it, the run goes ahead.
                    logger.info("preflight: failure destination '%s' unresolved: %s", token, error)
                    continue
                if error:
                    return f"delivery target '{token}': {error}"
                if token == part and part.lower() not in {"origin", "all"} and not (
                        target and _unloaded.moved_platform_hint(target["platform"])):
                    platform_parts.append(part.split(":", 1)[0].strip())
    if not platform_parts:
        return None

    connected: Optional[set] = None
    for platform_name in platform_parts:
        if not _delivery._is_known_delivery_platform(platform_name):
            return (
                f"delivery platform '{platform_name}' is not a known cron "
                "delivery target. Fix the job's `deliver` value or configure "
                "the platform's gateway credentials."
            )
        if connected is None:
            try:
                from gateway.config import load_gateway_config
                gateway_config = load_gateway_config()
                connected = {p.value for p in gateway_config.get_connected_platforms()}
                connected |= _delivery._relay_fronted_delivery_platforms(connected)
            except Exception:
                logger.debug(
                    "preflight: gateway config unavailable — skipping "
                    "delivery credential check", exc_info=True)
                return None  # fail-open
        # Multiplex: a satellite served by the primary's adapters reads unconnected — no block.
        if (
            platform_name.lower() not in connected
            # Multiplex escape hatch: a satellite profile whose deliveries are routed by the primary
            # gateway's profile_routes is served by the primary's adapters, so its own unconnected reading
            # is a false block (#97476).
            and not _delivery_platform_routed_from_primary_gateway(platform_name)
        ):
            return (
                f"delivery platform '{platform_name}' has no gateway "
                "credentials configured (not connected). Configure it via "
                "`hermes setup` or change the job's `deliver` target."
            )
    return None


# ``skill_view`` payload keys naming missing prerequisites -> label for the preflight verdict.
_SKILL_MISSING_FIELDS = (
    ("missing_required_environment_variables", "env ${}"),
    ("missing_required_commands", "command '{}'"),
    ("missing_credential_files", "credential file {}"))


def _preflight_check_skills(job: dict) -> Optional[str]:
    """Block only on an affirmative ``setup_needed`` verdict from ``skill_view``; skills that fail
    to load fall through to ``_build_job_prompt``'s skipped-skill handling (fail-open)."""
    from cron.scheduler_prompt import _job_skill_names
    skill_names = _job_skill_names(job)
    if not skill_names:
        return None
    from tools.skills_tool import skill_view
    for skill_name in skill_names:
        try:
            payload = json.loads(skill_view(skill_name))
        except Exception:
            continue  # unreadable/missing skill → existing skip handling
        if not isinstance(payload, dict) or not payload.get("success"):
            continue
        if payload.get("setup_needed") or payload.get("readiness_status") == "setup_needed":
            missing = [
                fmt.format(name)
                for key, fmt in _SKILL_MISSING_FIELDS
                for name in payload.get(key) or []
            ]
            detail = ", ".join(missing) or "required setup incomplete"
            return (
                f"attached skill '{skill_name}' is not ready: missing "
                f"{detail}. Provide the missing prerequisites or detach the "
                "skill from this job."
            )
    return None


_REQUIRED_TOOL = re.compile(
    r"(?:(?:you\s+)?must\s+(?P<verb>use|call|invoke)\s+(?P<label>(?:the\s+)?tool\s+)?"
    r"`(?P<name>[A-Za-z_][A-Za-z0-9_]*)`|必ず\s*`(?P<ja>[A-Za-z_][A-Za-z0-9_]*)`\s*ツール)",
    re.IGNORECASE)
_OPTIONAL_TOOL = re.compile(
    r"\b(?:if|unless|when|where|or|otherwise|alternatively|optional(?:ly)?|instead|except|fallback|"
    r"preferably|possibly|maybe|fall\s+back)\b|場合|なら|または|もしくは|禁止|使わない|使用しない",
    re.IGNORECASE)


def _required_tools(prompt: str) -> set[str]:
    """Recognize direct instructions only, never infer requirements from nearby code spans."""
    required = set()
    for sentence in re.split(r"[.!?。;\n]", prompt):
        sentence = sentence.strip()
        if not (_REQUIRED_TOOL.match(sentence) or re.match(r"(?:do not|never|avoid|don't)\b", sentence, re.I)):
            continue
        # A separate prohibition must neither add tools nor cancel an adjacent requirement.
        for clause in re.split(r"(?:,|\b(?:but|and)\b|、)\s*(?=(?:do not|never|avoid|don't|(?:you )?must|必ず))",
                               sentence, flags=re.IGNORECASE):
            match = _REQUIRED_TOOL.match(clause.strip())
            if not match or _OPTIONAL_TOOL.search(clause):
                continue
            name = match["name"] or match["ja"]
            if match["verb"] and match["verb"].lower() == "use" and not match["label"] and not name.startswith("mcp__"):
                # Bare "use" can introduce a format or command. Explicit tool labels and calls
                # remain enforceable even if the tool never registered.
                from tools.schemas import get_all_tool_names
                if name not in get_all_tool_names():
                    continue
            required.add(name)
    return required


def _required_tool_error(prompt: str, cfg: dict, enabled: list[str], disabled: list[str]) -> Optional[str]:
    """Check the stored prompt against the runtime catalog before tool-search deferral."""
    required = _required_tools(prompt)
    if not required:
        return None
    from tools.schemas import get_tool_definitions
    from tools.mcp.manager import mcp_server_reconnecting
    from tools.mcp.schema import sanitize_mcp_name_component
    from tools.toolsets import enabled_mcp_server_names, is_parked_mcp_tool_selected

    available = get_tool_definitions(enabled_toolsets=enabled, disabled_toolsets=disabled,
                                     quiet_mode=True, skip_tool_search_assembly=True)
    missing = required.difference(tool["function"]["name"] for tool in available)
    if not missing:
        return None
    for server in enabled_mcp_server_names(cfg):
        prefix = f"mcp__{sanitize_mcp_name_component(server)}__"
        if mcp_server_reconnecting(server):
            missing = {name for name in missing if not (
                name.startswith(prefix) and is_parked_mcp_tool_selected(name, server, enabled, disabled))}
    if missing:
        return (f"Required tool(s) unavailable: {', '.join(sorted(missing))}. Check enabled_toolsets "
                f"({', '.join(enabled)}), disabled_toolsets ({', '.join(disabled)}), "
                "tool registration and runtime prerequisites.")
    return None


# (job id, server name) pairs already warned about as reconnecting; see _empty_requested_mcp_toolsets.
_RECONNECTING_WARNED: set = set()


def _empty_requested_mcp_toolsets(job: dict, cfg: dict) -> Optional[str]:
    """Reason when an MCP server the job's own ``enabled_toolsets`` names resolves to zero tools.

    Runs AFTER cron MCP discovery. The server's toolset alias is process-global while its tools
    are registered per profile overlay, so under a multiplexer a job can name a server that is
    connected for another profile and build a tool-less agent that ``quiet_mode`` never reports.
    Only servers the job explicitly asked for count; the implicit enabled-server merge does not.
    """
    requested = [str(name) for name in (job.get("enabled_toolsets") or [])]
    if not requested:
        return None
    from tools.toolsets import enabled_mcp_server_names
    from tools.toolsets import resolve_toolset
    from tools.mcp.manager import mcp_server_reconnecting
    missing = [name for name in requested
               if name in enabled_mcp_server_names(cfg) and not resolve_toolset(name)]
    # A server that worked in this process and is parked/self-probing after a network blip
    # (router reboot, DNS failure) is recovering, not misconfigured: the job runs with the tools
    # that did resolve rather than losing a whole tick to a minute of downtime (#112871). Only a
    # server that never connected for this profile is judged below.
    reconnecting = sorted(name for name in missing if mcp_server_reconnecting(name))
    job_id = str(job.get("id", "?"))
    # One WARNING per job+server per outage (like the one-shot blocked_config alert), not one per
    # tick; the entry drops once the server is back so the next outage warns again.
    _RECONNECTING_WARNED.difference_update(
        key for key in list(_RECONNECTING_WARNED) if key[0] == job_id and key[1] not in reconnecting)
    unwarned = [name for name in reconnecting if (job_id, name) not in _RECONNECTING_WARNED]
    if unwarned:
        _RECONNECTING_WARNED.update((job_id, name) for name in unwarned)
        logger.warning(
            "Job '%s': MCP server(s) %s named in enabled_toolsets are reconnecting — running "
            "without their tools until they recover (a server parked on a permanent error blocks "
            "the job instead)", job_id, ", ".join(unwarned))
    if reconnecting:
        missing = [name for name in missing if name not in reconnecting]
    if not missing:
        return None
    # The reason is what the operator reads in the gateway log and the alert. It must say the
    # block is not sticky: a server whose first connection failed on a network blip is parked and
    # self-probed by the MCP layer, and this check re-runs on every dispatch, so the job resumes
    # on its own — two operators misread the old text as a config error to repair by hand (#112871).
    return (
        f"MCP server(s) {', '.join(sorted(missing))} named in this job's enabled_toolsets "
        "resolved to zero tools for this profile (never connected for this profile, or connected "
        "for another profile only). If the server is only temporarily unreachable this clears by itself — "
        "the check re-runs on every dispatch and the job resumes once the server reconnects. "
        "If the name is wrong or belongs to another profile, fix the server or remove it from "
        "the job's toolsets.")


def prepare_no_agent_delivery(job: dict, job_id: str) -> None:
    """Get a no_agent job's delivery ready before its script runs.

    Loads the profile ``.env`` so auto-delivery can resolve ``*_HOME_CHANNEL`` (the agent path's
    per-run dotenv reload never runs for no_agent jobs; existing values win), then dry-runs the
    destination resolver the way agent preflight does. That dry run discovers plugins and loads the
    target-resolution code now, on the tree this process booted on: left for after the script, a
    run spanning an in-place ``hermes update`` imported it from the new tree and the finished run
    was recorded as ``delivery_failed`` with an ImportError. Its verdict is ignored: no_agent jobs
    are not gated by preflight.
    """
    try:
        from hermes_cli.env_loader import load_hermes_dotenv

        load_hermes_dotenv(hermes_home=_sched._get_hermes_home())
    except Exception:
        logger.debug("Job '%s': no_agent .env reload failed", job_id, exc_info=True)
    try:
        _preflight_check_delivery(job)
    except Exception:
        logger.debug("Job '%s': no_agent delivery dry run failed", job_id, exc_info=True)


def _preflight_job_config(job: dict, cfg: dict) -> Optional[str]:
    """Pre-dispatch validation: return a reason (missing key, unconfigured delivery, unready skill)
    so the caller refuses BEFORE building agent machinery or burning an LLM call. Every check fails
    open — preflight blocks only on an affirmative misconfiguration verdict.

    Same fail-before-spend spirit as the fail-loud-on-hidden-tools direction in #27948; alert dedup
    follows the alert-once pattern from the dead-pin auto-pause (#73506).
    """
    for name, check in (
        ("provider_key", lambda: _preflight_check_provider_key(job, cfg)),
        ("skills", lambda: _preflight_check_skills(job)),
        ("delivery", lambda: _preflight_check_delivery(job))):
        try:
            reason = check()
        except Exception:
            logger.debug("preflight check %s raised — failing open", name, exc_info=True)
            continue
        if reason:
            return reason
    return None


# Late-bound origin namespace (see module docstring). Imported LAST so this module is fully
# populated before ``scheduler`` re-exports from it.
from cron import scheduler as _sched
from cron import scheduler_delivery as _delivery
from cron import scheduler_delivery_unloaded as _unloaded

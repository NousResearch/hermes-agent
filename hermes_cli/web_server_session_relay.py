"""Standalone ``hermes serve`` / ``hermes dashboard``: each client ``/api/ws`` socket piped to the gateway.

A standalone backend (no composed session authority, not a Desktop-owned backend) runs every chat turn
in its own process, beside the gateway that owns the same home. With the switch on, the socket the
upgrade gate accepted is relayed instead to that gateway's ticketed ``/api/ws``: the gateway admits and
runs every turn. The one local turn left: where no gateway may be started for the dialed home and none
runs (``attach_only_reason``), the socket keeps the in-process path. Any other unreachable gateway refuses
the socket with a named reason: in the log and the close frame, and on ``/api/status`` for the launch
home only (a named profile's refusal is logged and sent to that client, not shown on status).

Switch: config ``dashboard.sessions`` (``gateway`` | ``legacy``; a runtime-read key, ``config_runtime_keys``;
unset = ``gateway``, or ``legacy`` on an agent Hermes Cloud runs; false/off/no = ``legacy``). ``legacy`` keeps the in-process dispatcher. An old Desktop shell's local pool backend
always keeps it.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import logging
import os
import time
from pathlib import Path
from typing import Any, Callable

_log = logging.getLogger("hermes_cli.web_server")

LEGACY, GATEWAY = "legacy", "gateway"
#: The gateway could not be reached (refused, not started, no ticket, dial failed): nothing ran here.
CLOSE_GATEWAY_UNAVAILABLE = 4513
#: The gateway socket ended without a close frame (1006) or with a code a server may not send.
CLOSE_GATEWAY_LOST = 4514
_UNSENDABLE = frozenset({1005, 1006, 1015})
_KEEPER_MAX_DELAY = 30.0
#: How long a failed send to the client waits for the client's own disconnect to arrive.
_CLOSE_GRACE_S = 0.2
#: Bounded client frames buffered while ``dial_gateway`` is still connecting.
_MAX_EARLY_FRAMES = 64


def sessions_mode(load: Callable[[], dict[str, Any]] | None = None) -> str:
    """``gateway`` or ``legacy`` from ``dashboard.sessions`` of this home's config (or of the config *load*
    returns, for a caller that asks about another home or may only read). Absent or null is ``gateway``, except on an
    agent Hermes Cloud runs (``hosting.hosted_by_nous_cloud``), whose Portal talks to this process: there the
    default stays ``legacy`` and only an explicit ``gateway`` relays. An explicit
    false/off/no/0 is ``legacy``, as is any other value (with a warning) and a config read that raises. A
    ``config.yaml`` the loader cannot parse is set aside by the loader, which returns defaults: unset."""
    from hermes_cli.config import load_config
    from hermes_cli.config_backend import ConfigBackendUnavailable
    try:
        section = (load or load_config)().get("dashboard")
    except (Exception, ConfigBackendUnavailable):  # health: allow BLE001 -- an unreadable config must never stop the backend's startup
        _log.warning("dashboard.sessions unreadable; using legacy", exc_info=True)
        return LEGACY
    value = section.get("sessions") if isinstance(section, dict) else None
    if value is None:
        from hermes_cli.hosting import hosted_by_nous_cloud
        return LEGACY if hosted_by_nous_cloud() else GATEWAY
    raw = str(value).strip().lower()
    if raw in {"false", "off", "no", "0"}:  # YAML reads off/no as false: the way a person turns it off
        return LEGACY
    if raw not in {LEGACY, GATEWAY}:
        _log.warning("dashboard.sessions=%r is not gateway or legacy; using legacy", raw)
        return LEGACY
    return raw


def desktop_pool_backend() -> bool:
    """The local backend an old Desktop shell spawned on its own machine (``HERMES_DESKTOP=1`` plus the
    per-spawn ``HERMES_DASHBOARD_SESSION_TOKEN``): its renderer may speak only the legacy wire, so it
    keeps today's path. Desktop's SSH backend (``serve --isolated --ssh-session-token-file``, no token
    env var) is relayed like any other standalone process (``process_identity.is_desktop_owned_backend``
    covers both)."""
    return os.environ.get("HERMES_DESKTOP") == "1" and os.environ.get("HERMES_DASHBOARD_SESSION_TOKEN", "") != ""


def _relay_wanted(app: Any) -> bool:
    """The switch says ``gateway``, this process has no session authority of its own and it is not
    a Desktop pool backend."""
    if getattr(app.state, "session_authority", None) is not None or getattr(app.state, "gateway_runner", None):
        return False
    return not desktop_pool_backend() and sessions_mode() == GATEWAY


def hosted_rooms_on_gateway(app: Any) -> bool:
    """Whether this process leaves hosted Bot rooms to the gateway: the relay will run here, so every
    ``/api/ws`` socket (hosted-room ones included) reaches the gateway, which runs its own
    ``HostedRoomService``. Not on an attach-only host, where no gateway may run and this process is
    then the only owner, as on main."""
    return _relay_wanted(app) and attach_only_reason() is None


def start_session_relay(app: Any) -> SessionRelay | None:
    """Called by the standalone lifespan: build the relay when ``_relay_wanted``."""
    if not _relay_wanted(app):
        return None
    from hermes_constants import get_hermes_home
    relay = app.state.session_relay = SessionRelay(Path(get_hermes_home()))
    relay.start()
    return relay


class GatewayUnavailable(RuntimeError):
    """No gateway socket for this home. ``reason`` is a bounded code; ``detail`` a repair hint."""

    def __init__(self, reason: str, detail: str | None = None, *, local: bool = False):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason, self.detail = reason, detail
        #: The only obstacle is an attach-only rule and no gateway runs: this process may keep the turn.
        self.local = local


class TicketProfileMismatch(RuntimeError):
    """A profile-bound ticket was presented for a different ``?profile=`` target."""


def rbac_gating_active(home: Path) -> bool:
    """Whether the gateway serving ``home`` runs with an active ``toolset_rbac`` block (Req 21d).

    Gating on binds a signed-in loopback tab to its own login subject; without the block the relay
    keeps today's peer ticket (Req 2/I4). A config that cannot be read counts as active, so a
    failing read never downgrades a guarded tab to a peer ticket.
    """
    try:
        from gateway.toolset_access import load_policy_from_config
        from hermes_cli.config_effective import load_user_config_effective
        return load_policy_from_config(load_user_config_effective(home / "config.yaml", backup=False)) is not None
    except Exception:  # health: allow BLE001 -- fail closed: an unreadable policy keeps gating on
        _log.warning("toolset_rbac policy unavailable while binding the loopback ticket subject", exc_info=True)
        return True


def ticket_subject(identity: dict | None, *, bind_login: bool = False) -> str | None:
    """The subject the relayed ticket names, and whether a login may be claimed (Req 21d).

    A native grant (provider ``local``) keeps its own peer subject (``uid:``/``sid:``/``local:``);
    this host's own OS identity stays ``None`` so the same-user socket mints the peer ticket
    natively, exactly as today. A signed-in tab is bound to its canonical login subject
    ``auth:v1:[provider,issuer,user]`` only while a ``toolset_rbac`` block is active
    (``bind_login``) AND the identity is a proven person login (OIDC/basic,
    :func:`gateway.login_proof.proven_login_subject`); a deployment token, internal child,
    display or peer identity claims no login subject at all (peer ticket). The login is never
    mapped through a principal label or the host owner, and the dial carries the gateway's
    own forward token for it. Without gating the tab claims no subject at all and keeps its
    peer ticket (Req 2/I4).
    """
    if not identity or not identity.get("user_id"):
        return None
    if identity.get("provider") == "local":
        from gateway.owner_identity import host_owner_subject
        subject = str(identity["user_id"])
        return None if subject == host_owner_subject() else subject
    if bind_login:
        # Only a proven person login (OIDC/basic) names a login subject; a deployment token,
        # internal child, display or peer identity keeps its peer ticket (never auth:v1).
        from gateway.login_proof import proven_login_subject
        return proven_login_subject(identity)
    return None


#: Set around the one dial ``relay`` makes for a client signed in to this dashboard: the ticket minted
#: inside it tells the gateway so (``gateway.runtime_bootstrap.DASHBOARD_LOGIN``). The keeper's dial
#: and every other caller of ``dial_gateway`` mint a plain ticket.
_LOGIN_DIAL: contextvars.ContextVar[bool] = contextvars.ContextVar("session_relay_login_dial", default=False)
#: Beside it, where the relayed client's browser reaches this server (``prefix.browser_base``): the gateway
#: only sees this process's own loopback dial.
_BROWSER_BASE: contextvars.ContextVar[str] = contextvars.ContextVar("session_relay_browser_base", default="")


def _browser_base_of(ws: Any) -> str:
    """``prefix.browser_base`` for a client's socket, "" when it cannot be told. Only a card's sign-in
    needs the address, so failing to work it out never keeps a chat from connecting."""
    from hermes_cli.dashboard_auth.prefix import browser_base
    try:
        return browser_base(ws)
    except Exception:  # health: allow BLE001 -- see above: no address is a normal answer here
        _log.debug("session relay: no browser address for this socket", exc_info=True)
        return ""


def signed_in(identity: dict | None) -> bool:
    """Whether the dashboard admitted this socket on a sign-in (a Web app tab, the mobile app, a remote
    Desktop): not a native grant (provider ``local``: a terminal client or the local Desktop, which
    says so itself), not the server's own embedded TUI child, and not a socket with no verified identity."""
    from hermes_cli.dashboard_auth.ws_tickets import INTERNAL_PROVIDER
    return bool(identity and identity.get("user_id")
                and identity.get("provider") not in {None, "", "local", INTERNAL_PROVIDER})


def _reason_text(text: str) -> str:
    """Bound a close reason to <=120 UTF-8 bytes (RFC 6455 caps it at 123), dropping a split character."""
    return text.encode("utf-8")[:120].decode("utf-8", "ignore")


async def _cancel_task(task: asyncio.Task | None) -> None:
    """Cancel ``task`` if present and suppress any cancellation or error."""
    if task is None:
        return
    task.cancel()
    with contextlib.suppress(BaseException):
        await task


async def _settle_dial(task: asyncio.Task) -> None:
    """Cancel ``task``; close any gateway socket it opened in the race so none leaks."""
    task.cancel()
    with contextlib.suppress(BaseException):
        if (gateway := await task) is not None:
            await asyncio.shield(gateway.close())


async def _dial_with_client_watch(
    ws: Any, home: Path, subject: str | None, credential: str | None = None
) -> tuple[Any, list[dict], asyncio.Task | None] | None:
    """Race the client's bounded dial (``_client_dial``) against ``ws.receive()`` so a client disconnect
    cancels the dial promptly while buffering up to ``_MAX_EARLY_FRAMES`` early client frames in arrival order."""
    dial = asyncio.create_task(_client_dial(home, subject, credential))
    reader: asyncio.Task | None = asyncio.create_task(ws.receive())
    early: list[dict] = []
    try:
        while not dial.done():
            await asyncio.wait({dial, reader} if reader is not None else {dial},
                               return_when=asyncio.FIRST_COMPLETED)
            if reader is None or not reader.done():
                continue
            try:
                message = reader.result()
            except Exception:  # health: allow BLE001 -- client socket failed while dialing
                await _settle_dial(dial)
                return None
            if message["type"] == "websocket.disconnect":
                await _settle_dial(dial)
                return None
            early.append(message)
            # Stop reading once the buffer is full; any further frames stay in the ASGI receive
            # queue until `_pipe` starts, matching base behavior instead of dropping burst reconnects.
            reader = (asyncio.create_task(ws.receive())
                      if not dial.done() and len(early) < _MAX_EARLY_FRAMES else None)
        return dial.result(), early, reader
    except GatewayUnavailable:
        await _cancel_task(reader)
        raise
    except BaseException:
        await _cancel_task(reader)
        await asyncio.shield(_settle_dial(dial))
        raise


def attach_only_reason(home: Path | None = None) -> str | None:
    """Why no gateway may be started here for ``home`` (default: the launch home), only attached to:

    - ``windows_service_session``: an elevated session-0 process (an administrator's OpenSSH login, a
      service, a boot task) would start the gateway in session 0, and the user's own desktop windows
      are then refused with ``gateway_other_session`` (``gateway_runtime_attach.windows_service_session``);
    - ``managed_install``: ``home`` or the root it belongs to is a NixOS/Home Manager install, which runs
      the gateway as its own unit (``hermes-agent``) that ``ensure`` does not know; a gateway started here
      would hold the lock against that unit when it comes back. Read from the dialed home, not the launch
      home: a profile-launched serve may dial the managed root.
    """
    from hermes_cli.gateway_runtime_attach import windows_service_session
    if windows_service_session():
        return "windows_service_session"
    from hermes_constants import get_default_hermes_root, get_managed_system
    homes: list[Path | None] = [None]
    if home is not None:
        homes = [Path(home)]
        with contextlib.suppress(Exception):  # health: allow BLE001 -- an unresolvable root reads only the home itself
            homes.append(Path(get_default_hermes_root(home=home)))
    if any(get_managed_system(candidate) in {"nixos", "home-manager"} for candidate in homes):
        return "managed_install"
    return None


#: The whole wait for one socket's gateway: ensuring or discovering it and a restart under the client.
_SETTLE_S = 60.0
#: A client's own dial (``relay``) answers within this, ensure or discovery, ticket and connect together:
#: Desktop and the shared client give up 15 s after dialing when no ``gateway.ready`` came, so a later
#: 4513 would never be read and the client would show a bare readiness timeout instead of the reason.
#: The keeper and direct callers of ``_resolve_gateway`` keep ``_SETTLE_S``.
_CLIENT_DIAL_S = 10.0
#: How long past that deadline a client dial is still waited for (its own steps end by it) before it
#: is cut off: a blocking ensure or ticket query cannot be interrupted, only abandoned.
_CLIENT_DIAL_GRACE_S = 1.0
#: The monotonic deadline of the client dial running in this context; None for the keeper.
_DIAL_DEADLINE: contextvars.ContextVar[float | None] = contextvars.ContextVar("session_relay_dial_deadline",
                                                                             default=None)


def _dial_left(cap: float) -> float:
    """``cap``, cut to the time left before this context's client dial deadline (none for the keeper)."""
    deadline = _DIAL_DEADLINE.get()
    return cap if deadline is None else max(min(cap, deadline - time.monotonic()), 0.0)


def _resolve_gateway(home: Path, settle_s: float | None = None, *, start: bool = True):
    """The gateway serving ``home``: ensured (started if absent, as a client's own start: it ends
    itself once idle), or only discovered where a start here would be wrong (``attach_only_reason``)
    or not asked for (``start`` False: the keeper's redial, so a gateway the user stopped stays stopped).
    A gateway that is going away or coming up (a restart under a connected client) is waited out, so the
    client's reconnect lands on the next one instead of a refusal. ``settle_s`` (default ``_SETTLE_S``)
    bounds the whole call: each ensure/discover is given the time left."""
    from hermes_cli.gateway_runtime import (GatewayDiscovery, attachable, discover_gateway_endpoint,
                                           ensure_gateway_runtime, gateway_profile_home, run_elsewhere_verdict)
    from hermes_cli.gateway_lock_repair import lock_decision
    if (refused := run_elsewhere_verdict(home)) is not None:  # as given: resolving may lead out of the root
        return refused
    with lock_decision(home):  # one decision for the home asked about and its resolved owner
        owner_home = gateway_profile_home(home)
        why = attach_only_reason(owner_home)
        deadline = time.monotonic() + (_SETTLE_S if settle_s is None else settle_s)
        while True:
            left = max(deadline - time.monotonic(), 0.5)
            # Sessions only: a user who never started a gateway must not wake its messaging bots or cron.
            found = (ensure_gateway_runtime(owner_home, timeout=left, idle_exit=True, sessions_only=True)
                     if why is None and start
                     else discover_gateway_endpoint(owner_home, timeout=min(left, 5.0)))
            if attachable(found) or found.state not in {"draining", "starting"} or time.monotonic() >= deadline:
                break
            time.sleep(0.5)
        if attachable(found) or why is None:
            return found
        return GatewayDiscovery(found.state, reason_code=f"attach_only_{why}",
                                detail=f"no running gateway ({found.reason_code or found.state}); start it on this "
                                       "host the usual way, this process never starts one here")


def _local_owner(found) -> bool:
    """No gateway runs (``absent``) and the only reason none is started is an attach-only rule: this process
    is the home's one session owner right now, exactly as on main, so a socket keeps the in-process path."""
    return found.state == "absent" and str(found.reason_code or "").startswith("attach_only_")


def _dial_ticket(home: Path, endpoint, subject: str | None, *, dashboard_login: bool,
                 browser_base: str = "", credential: str | None = None) -> str:
    """Mint the host-scoped ticket for one dial; a login subject rides with the gateway's signature.

    A structured login subject is claimed only together with a forward token the gateway signed
    for exactly it after re-verifying the presented login ``credential`` (``_forward_token`` ->
    ``subject_token``, Req 21a/21b). Without a credential, or when no token can be obtained, the
    dial claims no subject at all and falls back to the peer ticket instead of a forwarded subject
    without binding; under an active policy owner-only surfaces then deny with one WARN (never an
    owner fallback). Peer and native-grant subjects never ask for a token.
    """
    from gateway.runtime_bootstrap import DASHBOARD_LOGIN
    from gateway.session_identity import parse_authenticated_subject
    from hermes_cli.gateway_client import _forward_token, _session_ticket
    via = {"via": DASHBOARD_LOGIN} if dashboard_login else {}
    base = {"browser_base": browser_base} if browser_base else {}
    if subject and parse_authenticated_subject(subject) is not None:
        if not credential:
            _log.info("session relay: no login credential for the login dial; dialing a peer ticket")
            return _session_ticket(home, endpoint, scope="host", **via, **base)
        try:
            token = _forward_token(home, endpoint, subject, credential=credential)
        except (OSError, ValueError) as exc:  # DiscoveryError/GatewayClientError are ValueErrors
            _log.info("session relay: forward token unavailable (%s); dialing a peer ticket", type(exc).__name__)
            return _session_ticket(home, endpoint, scope="host", **via, **base)
        return _session_ticket(home, endpoint, scope="host", subject=subject, subject_token=token,
                               **via, **base)
    return _session_ticket(home, endpoint, scope="host", subject=subject, **via, **base)


async def dial_gateway(home: Path, subject: str | None, *, start: bool = True, credential: str | None = None):
    """Ensure (only discover when ``start`` is False), mint a host-scoped ticket for ``subject`` and open
    the gateway's ``/api/ws``."""
    from websockets.asyncio.client import connect

    from hermes_cli.gateway_client import GATEWAY_WS_PROTOCOL, gateway_ws_target
    from hermes_cli.gateway_runtime import attachable, gateway_profile_home
    from hermes_cli.web_server_boundary import _DESKTOP_ATTACHMENT_WS_MAX_BYTES

    found = await asyncio.to_thread(_resolve_gateway, home, _dial_left(_SETTLE_S), start=start)
    if not attachable(found):
        raise GatewayUnavailable(f"gateway_{found.state}:{found.reason_code or 'not_ready'}", found.detail,
                                 local=_local_owner(found))
    try:
        ticket = await asyncio.to_thread(_dial_ticket, gateway_profile_home(home), found.endpoint, subject,
                                         dashboard_login=_LOGIN_DIAL.get(), browser_base=_BROWSER_BASE.get(),
                                         credential=credential)
    except (OSError, ValueError) as exc:  # DiscoveryError/GatewayClientError are ValueErrors
        raise GatewayUnavailable("ticket_unavailable", type(exc).__name__) from exc
    url, protocols = gateway_ws_target(found.endpoint, ticket)
    try:
        # Frames the client may send here (``ws_max_size``) must fit the other way too: a whole-history
        # ``session.resume`` answer can be as large as an attachment upload.
        # No keepalive ping on this loopback hop (#164247): the gateway answers pings on its agent
        # event loop, which a long tool call can hold past one 20 s cycle, and a single missed pong
        # would drop a healthy relayed socket. A dead local gateway still ends TCP with FIN/RST.
        gateway = await connect(url, subprotocols=protocols, open_timeout=max(_dial_left(10.0), 0.5), proxy=None,
                                max_size=_DESKTOP_ATTACHMENT_WS_MAX_BYTES,
                                ping_interval=None, ping_timeout=None)
    except (OSError, TimeoutError, ValueError) as exc:  # InvalidHandshake is neither: caught below
        raise GatewayUnavailable("dial_failed", f"{type(exc).__name__} at {found.endpoint.api_origin}") from exc
    except Exception as exc:  # health: allow BLE001 -- websockets handshake refusals (403, 1013) have no common base
        raise GatewayUnavailable("dial_refused", type(exc).__name__) from exc
    if gateway.subprotocol != GATEWAY_WS_PROTOCOL:
        await gateway.close()
        raise GatewayUnavailable("protocol_mismatch")
    gateway.hermes_api_origin = found.endpoint.api_origin  # a display ticket it mints is dialed here
    return gateway


async def _client_dial(home: Path, subject: str | None, credential: str | None = None):
    """``dial_gateway`` for a client's own socket, answered inside ``_CLIENT_DIAL_S``: each step gets
    the time left, and a dial still running past the grace is cut off as ``dial_timeout`` (closing any
    gateway socket it opened in the race), so the client reads a 4513 before its readiness wait ends."""
    token = _DIAL_DEADLINE.set(time.monotonic() + _CLIENT_DIAL_S)
    try:
        dial = asyncio.create_task(dial_gateway(home, subject, credential=credential))  # the task copies the deadline
    finally:
        _DIAL_DEADLINE.reset(token)
    try:
        done, _ = await asyncio.wait({dial}, timeout=_CLIENT_DIAL_S + _CLIENT_DIAL_GRACE_S)
    except BaseException:
        await asyncio.shield(_settle_dial(dial))
        raise
    if not done:
        await _settle_dial(dial)
        raise GatewayUnavailable("dial_timeout", f"no gateway answer within {_CLIENT_DIAL_S:g} s")
    return dial.result()


# --- Old request shapes. The in-process dispatcher accepted these; the gateway refuses them with
# 4001 ``invalid_params``. Each is rewritten here and nowhere else, the way current Desktop's own
# canonical adapter (``apps/desktop/src/api/canonical-protocol.ts``) rewrites them, so an older client
# that never negotiates the gateway's wire (Desktop older than v0.23.0, a web dashboard tab loaded
# before the update, scripts) keeps working:
#
# - ``prompt.submit`` with no ``submission_id``/``input_id``: one is minted (the gateway's idempotency key);
# - ``session.create``: ``close_on_disconnect``, ``cols`` dropped; ``reasoning_effort`` -> ``reasoning``,
#   ``fast`` -> ``service_tier``, ``room_plumbing`` -> ``follow_profile_config``, ``idempotency_key`` ->
#   ``request_id``, ``source: desktop`` -> ``gui``;
# - ``session.resume`` with ``lazy``: dropped, the transcript is returned (``omit_messages: false``);
# - ``session.activate`` (a legacy-only verb): ``session.resume`` of the same session.
_SHAPE_METHODS = ("prompt.submit", "session.create", "session.resume", "session.activate")


def _create_params(params: dict) -> dict:
    out = {key: value for key, value in params.items()
           if key not in {"close_on_disconnect", "cols", "reasoning_effort", "fast", "room_plumbing", "idempotency_key"}}
    if isinstance(params.get("reasoning_effort"), str) and params["reasoning_effort"] and "reasoning" not in out:
        out["reasoning"] = params["reasoning_effort"]
    if "service_tier" not in out and isinstance(params.get("fast"), bool):
        out["service_tier"] = "priority" if params["fast"] else "normal"
    if params.get("room_plumbing") is True and "follow_profile_config" not in out:
        out["follow_profile_config"] = True
    if params.get("idempotency_key") and "request_id" not in out:
        out["request_id"] = params["idempotency_key"]
    if out.get("source") == "desktop":
        out["source"] = "gui"
    return out


def fix_up_old_shape(frame: str) -> str:
    """One client text frame as the gateway accepts it; anything else passes through untouched. A frame
    that needs no rewrite is returned as the same object: the relay reads a new object as an old client."""
    if not any(f'"{method}"' in frame for method in _SHAPE_METHODS):
        return frame  # the cheap test first: frames can be attachment-sized
    import json
    try:
        request = json.loads(frame)
    except ValueError:
        return frame
    params = request.get("params") if isinstance(request, dict) else None
    if not isinstance(params, dict):
        return frame
    method = request.get("method")
    if method == "prompt.submit" and not params.get("submission_id") and not params.get("input_id"):
        import uuid
        params = {**params, "submission_id": f"relay-{uuid.uuid4()}"}
    elif method == "session.create":
        if (fixed := _create_params(params)) == params:
            return frame  # already the gateway's shape (current Desktop, the Webapp, mobile)
        params = fixed
    elif method == "session.resume" and "lazy" in params:
        params = {**{k: v for k, v in params.items() if k != "lazy"}, "omit_messages": False}
    elif method == "session.activate":
        request = {**request, "method": "session.resume"}
        params = {k: v for k, v in params.items() if k in {"session_id", "profile"}}
    else:
        return frame
    return json.dumps({**request, "params": params}, ensure_ascii=False)


class SessionRelay:
    """One per standalone process: the gateway keeper and the per-socket pipes."""

    def __init__(self, home: Path):
        self.home = home
        self._state: dict[str, Any] = {"mode": GATEWAY, "state": "starting", "reason": None, "detail": None,
                                       "since": time.time()}
        self._keeper: asyncio.Task | None = None
        self._local_sockets = 0
        self.homes: set[Path] = set()  # whose chats were relayed: a card's OAuth redirect may be for them
        from hermes_cli.web_server_display_relay import DisplayAdmissions
        #: Each display ticket a relayed ``/api/ws`` received: its gateway and browser credential.
        self.display_admissions = DisplayAdmissions()

    def snapshot(self) -> dict[str, Any]:
        """For ``/api/status``: bounded codes only; the detail (paths, remedies) stays in the log."""
        return {**{key: value for key, value in self._state.items() if key != "detail"},
                "local_sockets": self._local_sockets}

    def _note(self, reason: str | None, detail: str | None = None, state: str | None = None) -> None:
        state = state or ("ready" if reason is None else "unavailable")
        if (state, reason) != (self._state["state"], self._state["reason"]):
            if reason is None:
                _log.info("session relay: gateway reachable for %s", self.home)
            elif state == "local":
                _log.warning("session relay: no gateway may be started here and none is running (%s); chats run "
                             "in this process until one is up", reason)
            else:
                _log.warning("session relay: gateway unavailable for %s: %s%s", self.home, reason,
                             f" ({detail})" if detail else "")
            self._state.update(state=state, reason=reason, detail=detail and str(detail)[:500], since=time.time())

    def start(self) -> None:
        self._keeper = asyncio.create_task(self._keep_gateway(), name="session-relay-keeper")

    async def stop(self) -> None:
        if self._keeper is not None:
            self._keeper.cancel()
            await asyncio.gather(self._keeper, return_exceptions=True)

    async def _keep_gateway(self) -> None:
        """Ensure the launch home's gateway once at startup, then hold one ticketed socket to it while
        this process runs. The gateway counts a live ticketed socket as an attached client
        (``gateway/run_idle_exit.py``), so one it auto-started never idle-exits under a running serve,
        whatever its window; once this process ends it exits on its own. Redials after a drop by
        discovery only: a gateway the user stopped is not started again for the keeper, only when a
        client's own socket dials (``relay``)."""
        from websockets.exceptions import ConnectionClosed
        delay, start = 1.0, True
        while True:
            try:
                gateway = await dial_gateway(self.home, None, start=start)
            except GatewayUnavailable as exc:
                start = False
                self._note(exc.reason, exc.detail, "local" if exc.local else None)
                await asyncio.sleep(delay)
                delay = min(delay * 2, _KEEPER_MAX_DELAY)
                continue
            except Exception as exc:  # health: allow BLE001 -- the keeper outlives any one failed attempt
                _log.warning("session relay: keeper dial failed", exc_info=True)
                start = False
                self._note("keeper_error", type(exc).__name__)
                await asyncio.sleep(delay)
                delay = min(delay * 2, _KEEPER_MAX_DELAY)
                continue
            delay, start = 1.0, False
            self._note(None)
            try:
                with contextlib.suppress(ConnectionClosed):
                    async for _frame in gateway:  # drained, so the gateway never sees a stalled peer
                        pass
            finally:
                with contextlib.suppress(Exception):
                    await asyncio.shield(gateway.close())
            _log.info("session relay: gateway socket closed (code=%s); redialing", gateway.close_code)
            await asyncio.sleep(1.0)

    def _is_launch_home(self, home: Path) -> bool:
        return home.resolve() == self.home.resolve()

    def _query_profile_home(self, profile: str) -> Path:
        if profile.lower() == "current":
            return self.home
        from fastapi import HTTPException

        from hermes_cli.web_server_profiles import _resolve_profile_dir
        try:
            return Path(_resolve_profile_dir(profile))
        except HTTPException as exc:  # an unknown or invalid name
            raise GatewayUnavailable("profile_unknown", str(exc.detail)) from exc

    def _home_for(self, ws: Any) -> Path:
        profile = (ws.query_params.get("profile") or "").strip()
        raw_ticket_home = getattr(ws, "_hermes_ticket_profile_home", None)
        query_home = self._query_profile_home(profile) if profile else None
        if raw_ticket_home:
            # Dial the ticket's own path: run-elsewhere markers are checked against the root it
            # lives under, which a symlinked profile's resolved target would lose.
            ticket_home = Path(raw_ticket_home)
            if query_home is not None and query_home.resolve() != ticket_home.resolve():
                raise TicketProfileMismatch(f"ticket profile mismatch for profile={profile!r}")
            return ticket_home
        return query_home if query_home is not None else self.home

    async def _try_local_fallback(self, ws: Any, home: Path, local: Any) -> bool:
        """Take the in-process fallback on an attach-only host with no running gateway.

        Returns True when the socket has been handled (served locally or closed with 1013 for a
        sibling-profile ticket, which standalone in-process has no authority to serve).
        """
        from hermes_cli.gateway_runtime import gateway_profile_home
        if attach_only_reason(gateway_profile_home(home)) is None:
            return False
        found = await asyncio.to_thread(_resolve_gateway, home, 0.0)
        if not _local_owner(found):
            return False
        ticket_home = getattr(ws, "_hermes_ticket_profile_home", None)
        is_launch = self._is_launch_home(home)
        if ticket_home and not is_launch:
            await ws.close(code=1013)
            return True
        if is_launch:  # a named profile's fallback is its own, not the launch home's status
            self._note(f"gateway_{found.state}:{found.reason_code}", found.detail, "local")
        if ticket_home:
            ws._hermes_ticket_profile_home = None
        self._local_sockets += 1  # live in-process sockets, released when each one ends
        try:
            await local()
        finally:
            self._local_sockets -= 1
        return True

    async def relay(self, ws: Any, identity: dict | None, subprotocol: str | None, local=None) -> None:
        """Accept the client, dial the gateway for its profile and pipe frames both ways until either
        end closes; the closing end's code is passed to the other. ``local``: the in-process path (an
        awaitable factory), taken instead when no gateway runs and none may be started here."""
        from hermes_cli.web_session_sockets import admission_of

        # Read once, now: a sign-out clears the live record before it closes this socket, and a
        # ``display.observe`` answer still in flight must stay bound to the browser that asked.
        admitted = admission_of(ws)
        try:
            home: Path | None = self._home_for(ws)
            home_error: GatewayUnavailable | None = None
        except TicketProfileMismatch:
            await ws.close(code=4403)
            return
        except GatewayUnavailable as exc:
            home, home_error = None, exc

        if local is not None and home is not None and await self._try_local_fallback(ws, home, local):
            return
        await (ws.accept(subprotocol=subprotocol) if subprotocol else ws.accept())
        is_launch = home is not None and self._is_launch_home(home)
        try:
            if home is None:
                raise home_error or GatewayUnavailable("profile_unknown")
            # The dial runs as a task, which copies this context when it is created.
            self.homes.add(home)
            login, base = _LOGIN_DIAL.set(signed_in(identity)), _BROWSER_BASE.set(_browser_base_of(ws))
            credential = getattr(ws, "_hermes_ticket_login_proof", None)
            try:
                bind = await asyncio.to_thread(rbac_gating_active, home)
                dialed = await _dial_with_client_watch(ws, home, ticket_subject(identity, bind_login=bind),
                                                       credential if isinstance(credential, str) else None)
            finally:
                _LOGIN_DIAL.reset(login)
                _BROWSER_BASE.reset(base)
        except GatewayUnavailable as exc:
            if is_launch:
                self._note(exc.reason, exc.detail)
            else:
                _log.warning("session relay: refused profile=%s: %s",
                             ws.query_params.get("profile") or home or "unknown", exc)
            with contextlib.suppress(Exception):
                await ws.close(code=CLOSE_GATEWAY_UNAVAILABLE, reason=_reason_text(f"gateway_unavailable: {exc.reason}"))
            return
        if dialed is None:
            return
        (gateway, early, reader), dialed = dialed, None
        if is_launch:
            self._note(None)
        watch = self.display_admissions.watch(getattr(gateway, "hermes_api_origin", None), admitted)
        try:
            # The pipe owns the early frames and the pending read from here: an upload forwarded from
            # either is not held for the life of the socket.
            pipe, reader = self._pipe(ws, gateway, watch, early=early, reader=reader), None
            await pipe
        finally:
            await _cancel_task(reader)
            with contextlib.suppress(Exception):  # cancelled mid-pipe (shutdown): never leak the gateway socket
                await asyncio.shield(gateway.close())

    async def relay_display(self, ws: Any, ticket: str) -> None:
        """The accepted ``/api/display/ws`` viewer piped to the gateway that minted ``ticket``
        (``web_server_display_relay``)."""
        from hermes_cli.web_server_display_relay import relay_display
        await relay_display(self, ws, ticket)

    async def _pipe(
        self,
        ws: Any,
        gateway: Any,
        watch: Any = None,
        *,
        early: list[dict] | None = None,
        reader: asyncio.Task | None = None,
    ) -> None:
        from websockets.exceptions import ConnectionClosed

        from hermes_cli.web_server_session_relay_prompts import OldPromptWire
        prompts = OldPromptWire()  # an older client's approval / clarify prompts, both ways
        ws_send_lock = asyncio.Lock()
        pending, reader = reader, None
        backlog = early if early is not None else []

        def client_close(msg: dict) -> tuple[str, int, str]:
            return "client", int(msg.get("code") or 1000), str(msg.get("reason") or "")

        async def client_close_or_relay(exc: Exception) -> tuple[str, int, str]:
            """A send to the client failed: a client closing on its own reports disconnect on its next
            read, so its code and reason are kept when that read comes within the grace window."""
            loop = asyncio.get_running_loop()
            deadline = loop.time() + _CLOSE_GRACE_S
            with contextlib.suppress(Exception):  # the window ran out, or the read failed as well
                while (left := deadline - loop.time()) > 0:
                    if (msg := await asyncio.wait_for(ws.receive(), left))["type"] == "websocket.disconnect":
                        return client_close(msg)
            return "relay", 1011, type(exc).__name__

        async def client_to_gateway() -> tuple[str, int, str]:
            nonlocal pending
            while True:
                # Nothing already forwarded stays referenced while the next read waits.
                msg = data = text = reply = None
                if backlog:
                    msg = backlog.pop(0)
                elif pending is not None:
                    msg, pending = await pending, None  # dropped once read: a finished task keeps its result
                else:
                    msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    return client_close(msg)
                data = msg.get("bytes")
                if (text := msg.get("text")) is not None:
                    if (data := fix_up_old_shape(text)) is not text:
                        prompts.mark_old()  # this client speaks the old wire: its prompts are translated
                    data, reply = prompts.to_gateway(data)
                    if reply is not None:
                        try:
                            async with ws_send_lock:
                                await ws.send_text(reply)
                        except Exception as exc:  # health: allow BLE001 -- the client leg broke
                            return await client_close_or_relay(exc)
                    if data is None:
                        continue
                    if watch is not None and isinstance(data, str):
                        watch.request(data)
                if data is None:
                    continue
                try:
                    await gateway.send(data)  # waits while the gateway's socket is backed up
                except ConnectionClosed:
                    return "gateway", gateway.close_code or 1006, gateway.close_reason or ""

        async def gateway_to_client() -> tuple[str, int, str]:
            with contextlib.suppress(ConnectionClosed):
                async for data in gateway:  # not read again until the client took the last frame
                    if isinstance(data, str) and (data := prompts.to_client(data)) is None:
                        continue
                    if watch is not None and isinstance(data, str):
                        watch.reply(data)
                    try:
                        async with ws_send_lock:
                            await (ws.send_text(data) if isinstance(data, str) else ws.send_bytes(data))
                    except Exception as exc:  # health: allow BLE001 -- the client leg broke, not the gateway's
                        return "relay", 1011, type(exc).__name__
            return "gateway", gateway.close_code or 1006, gateway.close_reason or ""

        to_gateway = asyncio.create_task(client_to_gateway())
        to_client = asyncio.create_task(gateway_to_client())
        tasks = (to_gateway, to_client)
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            # Both may finish together (the client echoed the gateway's close): the gateway's end wins.
            side, code, reason = (to_client if to_client in done else to_gateway).result()
            if side == "relay":
                # A send to the client failed: a client closing on its own reports disconnect on its next read.
                if not to_gateway.done():
                    await asyncio.wait({to_gateway}, timeout=_CLOSE_GRACE_S)
                if to_gateway.done() and not to_gateway.cancelled() and to_gateway.exception() is None:
                    if (client := to_gateway.result())[0] == "client":
                        side, code, reason = client
        except Exception as exc:  # health: allow BLE001 -- a broken pipe (client read failed) closes both ends
            side, code, reason = "relay", 1011, type(exc).__name__
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await _cancel_task(pending)
        sendable = code if code not in _UNSENDABLE else (1000 if side == "client" else CLOSE_GATEWAY_LOST)
        _log.debug("session relay: %s closed code=%s", side, code)
        with contextlib.suppress(Exception):
            await gateway.close(code=sendable if side == "client" else 1000, reason=_reason_text(reason))
        if side != "client":
            with contextlib.suppress(Exception):
                await ws.close(code=sendable, reason=_reason_text(reason))

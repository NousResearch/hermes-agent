"""Transport-only RPC client. Closing a viewer never stops its authority."""
from __future__ import annotations

import asyncio
from collections import deque
from contextlib import asynccontextmanager, contextmanager, suppress
import contextvars
import json
import os
import sys
from pathlib import Path
import time
from urllib.parse import urlsplit

# The owner's protocol name; session_contract is dependency-free (no config/plugins load).
from gateway.session_contract import CANONICAL_GATEWAY_PROTOCOL as GATEWAY_WS_PROTOCOL

GATEWAY_WS_TICKET_PREFIX = "hermes-gateway-ticket."
# Per-request answer budget. Owner verbs are admissions/reads that answer promptly; the one that
# legitimately runs long passes its own budget (``rpc(..., _timeout=...)``).
DEFAULT_RPC_TIMEOUT = 30
# A typed ``--api-key`` on a resume that the owner does not bind (``rebind_launch_key``): every CLI says this.
RESUME_KEY_MISMATCH = ("--api-key on resume must be the key this session was launched with "
                       "(a session launched without --api-key keeps its profile credentials). "
                       "A session never switches keys: start a new one (without --resume) to use a different key.")
# Canonical ``/compress`` answers only after the summary call(s) and the commit: a long session's
# summary routinely takes more than 30 s (``auxiliary.compression.timeout`` defaults to 120 s per
# request, ``compression.context_total_ceiling_seconds`` to 600 s). Same budget as Desktop's
# ``SESSION_COMPRESS_TIMEOUT_MS`` so every surface gives up at the same point.
COMPRESS_RPC_TIMEOUT = 660
# A full event queue parks the socket reader; a consumer that takes no event for this long has
# stalled and is failed. Same bound as the owner's own send deadline (``tui_gateway/ws.py``).
EVENT_STALL_TIMEOUT = 30
# Events read past a full queue while an RPC answer is awaited (the owner sends a re-attached
# session's frames ahead of its ``session.resume`` answer, and a recovery RPC is awaited from the
# queue's only consumer). Bounded: past either cap the reader waits for the consumer again.
EVENT_OVERFLOW_FRAMES = 16384
EVENT_OVERFLOW_BYTES = 8 * 1024 * 1024
# The largest frame a client socket accepts. A ``session.resume`` answer carries the whole history,
# so this bounds long Bot Chats: any dial that can receive a resume must pass it (``connect_gateway``
# and ``tui_gateway.owner_forward.connect_owner`` both read it, so the two paths cannot drift).
DEFAULT_MAX_FRAME_BYTES = 8 * 1024 * 1024


def gateway_ws_target(endpoint, ticket):
    """``(url, subprotocols)`` for dialing the owner's canonical WebSocket with a session ticket.

    The owner accepts exactly one ticket subprotocol beside ``GATEWAY_WS_PROTOCOL`` and echoes the
    latter; callers check ``ws.subprotocol == GATEWAY_WS_PROTOCOL`` after the upgrade."""
    url = endpoint.api_origin.replace("https:", "wss:").replace("http:", "ws:") + "/api/ws"
    return url, [GATEWAY_WS_PROTOCOL, GATEWAY_WS_TICKET_PREFIX + ticket]


def gateway_owner_keepalive(url: str) -> dict[str, None]:
    """Suppress client pings on loopback owner dials, where a busy loop can starve pongs."""
    from agent.proxy_bypass import is_loopback_host

    host = (urlsplit(url).hostname or "").removesuffix(".")
    return {"ping_interval": None, "ping_timeout": None} if is_loopback_host(host) else {}


class GatewayClientError(ValueError):
    pass


class GatewayControlInterrupted(GatewayClientError):
    """The control connection ended or timed out before a complete reply."""


DISCONNECTED = ("Gateway disconnected; turn outcome is unknown. "
                "Resume the printed session ID to check whether it completed or was interrupted; do not resend the work.")
# A request refused before it reached any socket: nothing is in doubt, so never DISCONNECTED.
NOT_SENT = "Gateway disconnected before the request was sent; nothing was sent."
NO_ANSWER = ("Hermes is taking too long to answer; it may be busy, and it may still finish this. "
            "Wait a moment before trying again; if it keeps happening, run `hermes gateway restart`.")


class GatewayRPCError(GatewayClientError):
    """A received owner refusal, distinct from an ambiguous transport failure.

    ``str(exc)`` is the bounded reason code; ``code`` is the frame's numeric JSON-RPC code (``None``
    when absent or not an int) and ``data`` its bounded, scalar-only ``error.data`` mapping."""

    def __init__(self, reason, code=None, data=None):
        super().__init__(reason)
        self.code = code
        self.data = data or {}

    @property
    def unknown_method(self) -> bool:
        """The owner has no such method (it predates this client): ``-32601``, or only the reason
        name from an owner that sends no code."""
        return self.code == -32601 or str(self) == "unknown_method"


def command_refusal(command, exc) -> str:
    """The line the CLI prints for a refused slash command: the owner's own sentence when it sent one
    (``unsupported_command`` with ``data.detail``), else *command* and the error's text."""
    detail = exc.data.get("detail") if isinstance(exc, GatewayRPCError) and str(exc) == "unsupported_command" else None
    return str(detail or f"{command}: {exc}")


def _bounded_reason(value):
    return value if isinstance(value, str) and value.replace("_", "").isalnum() and len(value) <= 80 else None


#: What ``error.data`` keeps: strings up to this long, lists and key counts up to ``ERROR_DATA_ITEMS``.
ERROR_DATA_TEXT, ERROR_DATA_ITEMS = 200, 16


def _bounded_error_data(data):
    """At most 16 short keys whose values are bool/int/None, short strings or short lists of them;
    anything else (nested objects, raw remote diagnostics) is dropped, never forwarded."""
    def scalar(value):
        return value is None or isinstance(value, (bool, int)) or (
            isinstance(value, str) and len(value) <= ERROR_DATA_TEXT)
    if not isinstance(data, dict):
        return {}
    out = {}
    for key, value in data.items():
        if len(out) >= ERROR_DATA_ITEMS or not isinstance(key, str) or len(key) > 64:
            continue
        if scalar(value):
            out[key] = value
        elif isinstance(value, list) and len(value) <= ERROR_DATA_ITEMS and all(scalar(item) for item in value):
            out[key] = list(value)
    return out


def rpc_error(error):
    """The ``GatewayRPCError`` for one received ``error`` member: only bounded reason codes, never
    raw remote diagnostics. A free-text message (``unknown method: x``) falls back to the bounded
    ``data.reason`` the owner sends beside it, then to ``request_failed``."""
    error = error if isinstance(error, dict) else {}
    data = _bounded_error_data(error.get("data"))
    code = error.get("code")
    reason = _bounded_reason(error.get("message", "request_failed")) or _bounded_reason(data.get("reason"))
    return GatewayRPCError(reason or "request_failed",
                           code if isinstance(code, int) and not isinstance(code, bool) else None, data)


class GatewayUnavailableError(GatewayClientError):
    """No ready owner to dial: ``state`` is ``ensure_gateway_runtime``'s verdict (``draining`` while an
    update holds the install, ``starting`` past the deadline, ...). Nothing was submitted."""

    def __init__(self, message, state, reason_code=None):
        super().__init__(message)
        self.state, self.reason_code = state, reason_code


class EventQueue(asyncio.Queue):
    """The client's bounded event queue plus an ordered overflow behind it: each ``get`` refills the
    queue from the overflow, so items arrive in read order and ``qsize``/``full`` see only the queue."""

    def __init__(self, maxsize):
        super().__init__(maxsize)
        self.overflow = deque()  # (size, item)
        self.overflow_bytes = 0
        self.moved = asyncio.Event()  # an item left the overflow (or an RPC started waiting)

    def _get(self):
        item = super()._get()
        if self.overflow:
            size, held = self.overflow.popleft()
            self.overflow_bytes -= size
            super()._put(held)
        self.moved.set()
        return item

    def hold(self, item, size=0):
        """Queue *item* behind everything already read, never dropping it."""
        if not self.overflow:
            try:
                self.put_nowait(item)
                return
            except asyncio.QueueFull:
                pass
        self.overflow.append((size, item))
        self.overflow_bytes += size


def put_behind(events, item):
    """Queue a local item (ACP's post-ack recovery) behind every frame read so far; never dropped."""
    if isinstance(events, EventQueue):
        events.hold(item)
    else:
        events.put_nowait(item)


# How the interactive CLI names its connection, so ``turn_client()`` reads a prompt typed in it.
CLI_IDENTITY = {"name": "hermes-cli", "kind": "cli"}


def cli_reply_surface(client):
    """Interactive CLI only: old gateways reject ordinary surface names."""
    return {"surface": "cli"} if getattr(client, "reply_surface_supported", False) is True else {}


class GatewayClient:
    def __init__(self, websocket):
        self.websocket = websocket
        self.events = EventQueue(maxsize=4096)
        self.reply_surface_supported = False
        self.observe_computer_supported = False
        self.automatic_turns_supported = False
        self.pending = {}
        self.sequence = 0
        self.reader = None

    def _read_on(self):
        """Keep reading past a full queue: nothing is held, or an awaited answer may sit behind the
        held frames (its waiter may be the queue's only consumer) and the overflow has room."""
        events = self.events
        return not events.overflow or (
            len(events.overflow) < EVENT_OVERFLOW_FRAMES and events.overflow_bytes < EVENT_OVERFLOW_BYTES
            and any(not future.done() for future in self.pending.values()))

    async def _deliver(self, frame, size):
        event = frame.get("params")
        if frame.get("method") == "event" and isinstance(event, dict) and event.get("type") == "gateway.ready":
            payload = event.get("payload")
            self.reply_surface_supported = isinstance(payload, dict) and payload.get("reply_surface") is True
            self.observe_computer_supported = isinstance(payload, dict) and payload.get("observe_computer") is True
            self.automatic_turns_supported = isinstance(payload, dict) and payload.get("automatic_turns") is True
        self.events.hold(frame, size)
        if self._read_on():
            return
        # Frames the socket already buffered (a CLI resumed from Ctrl-Z) are read without yielding,
        # so the consumer has not had a turn yet: wait for it (or for an RPC that needs the reader).
        # Not wait_for: on 3.11 it swallows a close that lands as the wait completes.
        async with asyncio.timeout(EVENT_STALL_TIMEOUT):
            while not self._read_on():
                self.events.moved.clear()
                await self.events.moved.wait()

    async def __aenter__(self):
        self.reader = asyncio.create_task(self._read())
        return self

    async def __aexit__(self, *exc):
        self.reader.cancel()
        with suppress(asyncio.CancelledError):
            await self.reader

    async def _read(self):
        from websockets.exceptions import ConnectionClosed
        try:
            async for raw in self.websocket:
                frame = json.loads(raw)
                future = self.pending.get(frame.get("id"))
                if future is not None and not future.done():
                    if "error" in frame:
                        future.set_exception(rpc_error(frame["error"]))
                    else:
                        future.set_result(frame.get("result", {}))
                elif "method" in frame:
                    await self._deliver(frame, len(raw))
        except (ConnectionClosed, OSError, ValueError, TimeoutError):
            pass
        finally:
            error = GatewayClientError(DISCONNECTED)
            for future in self.pending.values():
                if not future.done():
                    future.set_exception(error)
            # A stalled consumer is failed rather than silently losing terminal events: behind
            # whatever is held, or in place of the oldest queued frame when nothing is.
            if self.events.full() and not self.events.overflow:
                self.events.get_nowait()
            self.events.hold(error)

    async def rpc(self, method, *, _timeout=None, **params):
        """Send one request and await its answer; ``_timeout`` (seconds, never sent on the wire)
        overrides ``DEFAULT_RPC_TIMEOUT`` for a verb that legitimately takes longer (``math.inf``: no
        deadline; the answer, a hang-up or the caller's cancel ends the wait)."""
        from websockets.protocol import State
        if self.websocket.state is not State.OPEN or (self.reader is not None and self.reader.done()):
            # A closing socket (a keepalive timeout fails it, then waits up to close_timeout for the
            # peer) is never written to, and a reader that ended (closed socket, bad frame, stalled
            # consumer) could not read the answer: refuse before writing, so the caller knows nothing left.
            raise GatewayClientError(NOT_SENT)
        self.sequence += 1
        rid = self.sequence
        future = asyncio.get_running_loop().create_future()
        self.pending[rid] = future
        self.events.moved.set()  # a reader waiting on the consumer reads on toward this answer
        from websockets.exceptions import ConnectionClosed
        try:
            try:
                await self.websocket.send(json.dumps({"jsonrpc": "2.0", "id": rid, "method": method, "params": params}))
            except (ConnectionClosed, OSError) as exc:
                # The frame may have left before the socket died: the same unknown outcome as a lost answer.
                raise GatewayClientError(DISCONNECTED) from exc
            budget = DEFAULT_RPC_TIMEOUT if _timeout is None else _timeout
            return await asyncio.wait_for(future, None if budget == float("inf") else budget)
        finally:
            self.pending.pop(rid, None)
            if future.done() and not future.cancelled():
                future.exception()  # retrieved, so a failure nobody awaited is never logged as unretrieved


def private_control_query(home: Path, request: bytes, timeout: float = 5) -> bytes:
    """Send one request line to *home*'s gateway control socket as this OS user; the raw answer.

    The socket authenticates the peer (same user only), which is what lets a private verb answer."""
    if os.name == "nt":
        from gateway.runtime_bootstrap_windows import query_runtime_control
        return query_runtime_control(home, request, timeout)
    from hermes_cli.gateway_runtime_discovery import connect_private
    deadline = time.monotonic() + timeout
    with connect_private(home, timeout) as peer:
        peer.sendall(request)
        data = bytearray()
        while b"\n" not in data:
            budget = deadline - time.monotonic()
            if budget <= 0:
                raise GatewayControlInterrupted("Gateway bootstrap timed out")
            peer.settimeout(budget)
            chunk = peer.recv(4096)
            if not chunk:
                raise GatewayControlInterrupted("Invalid gateway bootstrap response")
            if len(data) + len(chunk) > 65536:
                raise GatewayClientError("Invalid gateway bootstrap response")
            data.extend(chunk)
    return bytes(data)


# An owner that predates ``restart_wait`` refuses the unknown parameter with exactly this answer.
_UNKNOWN_TICKET_PARAMS = "PermissionError: invalid bootstrap parameters"
# ``TicketStore.mint`` refusing a profile the owner does not serve.
_BINDING_REJECTED = "PermissionError: bootstrap binding rejected"


def _session_ticket(home: Path, endpoint, *, purpose="interactive", scope=None, subject=None,
                    refuse_restart_wait=False, via=None, browser_base="", subject_token=None) -> str:
    from hermes_cli.gateway_runtime import control_home_for
    from hermes_cli.gateway_runtime_discovery import DiscoveryError, _identify_response
    # A served secondary's ticket is minted by the multiplexer's socket, bound to the secondary.
    home = control_home_for(home, endpoint)
    # ``subject`` names the principal a same-user caller acts for (the standalone dashboard's
    # authenticated user) instead of the socket UID; a structured login subject needs the gateway's
    # own ``subject_token`` (``_forward_token``) or the socket refuses it (Req 21a/d).
    # ``restart_wait``: the owner refuses the socket at admission if a restart wait has opened by then.
    # ``via``: how the caller came by this dial (the dashboard relaying a signed-in client's chat).
    # ``browser_base``: where that client's browser reaches the dashboard, for a sign-in that returns there.
    newer = {**({"restart_wait": "refuse"} if refuse_restart_wait else {}), **({"via": via} if via else {})}
    params = {"profile_id": endpoint.profile_id, "instance_id": endpoint.instance_id, "purpose": purpose,
              **({"scope": scope} if scope else {}), **({"subject": subject} if subject else {}),
              **({"subject_token": subject_token} if subject_token else {}), **newer,
              **({"browser_base": browser_base} if browser_base else {})}

    def ask() -> bytes:
        return private_control_query(home, json.dumps(
            {"protocol": 1, "id": 1, "verb": "session-ticket", "params": params}).encode() + b"\n")

    answer = ask()
    # An owner older than this client (the code on disk was updated under it) cannot hold the
    # policy; refusing it outright would strand the caller until it restarts. The pre-dial check stands.
    # Newest first, so an owner that knows the older ones keeps them.
    for names in (["browser_base"] if browser_base else [], list(newer)):
        if not names:
            continue
        refused = json.loads(answer.split(b"\n", 1)[0])
        if not isinstance(refused, dict) or refused.get("error") != _UNKNOWN_TICKET_PARAMS:
            break
        for name in names:
            del params[name]
        answer = ask()
    reply = json.loads(answer.split(b"\n", 1)[0])
    if isinstance(reply, dict) and reply.get("error") == _BINDING_REJECTED:
        # The owner does not serve this profile (a parked or standalone one): its final answer,
        # never a restarting owner's reset reply, so no caller re-ensures the owner over it.
        raise DiscoveryError("ticket_binding_rejected")
    grant = _identify_response(answer)
    if any(grant.get(k) != v for k, v in {
        "profile_id": endpoint.profile_id, "instance_id": endpoint.instance_id, "runtime_protocol": 1,
    }.items()) or not isinstance(grant.get("ticket"), str) or not grant["ticket"]:
        raise GatewayClientError("Gateway bootstrap identity changed; retry launch")
    return grant["ticket"]


def _forward_token(home: Path, endpoint, subject, purpose="interactive", credential=None) -> str:
    """Ask the owner's control socket to sign a forward token for a dashboard-login ``subject``.

    The token is the gateway's own proof that the named ``auth:v1`` subject may be minted as a
    ticket for ``endpoint``'s profile and ``purpose``; it lives at most 30 seconds and is spent on
    the ``session-ticket`` dial (``subject_token``). Same private control path as ``_session_ticket``.
    ``credential`` is the login access token the gateway re-verifies before signing (Req 21b);
    without it the owner refuses (no token)."""
    from hermes_cli.gateway_runtime import control_home_for
    from hermes_cli.gateway_runtime_discovery import _identify_response
    home = control_home_for(home, endpoint)
    params = {"profile_id": endpoint.profile_id, "instance_id": endpoint.instance_id,
              "purpose": purpose, "subject": subject, "credential": credential}
    request = json.dumps({"protocol": 1, "id": 1, "verb": "forward-token", "params": params}).encode() + b"\n"
    answer = private_control_query(home, request)
    reply = _identify_response(answer)
    if (any(reply.get(k) != v for k, v in {"profile_id": endpoint.profile_id,
                                           "instance_id": endpoint.instance_id}.items())
            or not isinstance(reply.get("token"), str) or not reply["token"]):
        raise GatewayClientError("Gateway forward token unavailable; retry launch")
    return reply["token"]


def _forward_subject_token(home: Path, endpoint, subject, credential) -> str | None:
    """Gateway-signed forward token for a structured login ``subject``, else None (Req 21a/21b).

    Only a structured ``auth:v1`` subject with a login ``credential`` asks the owner; any failure
    (no/old gateway, refused proof) answers None so the ticket dial claims no forwarded subject
    instead of one without binding. ``credential`` is never logged."""
    if not subject or not credential:
        return None
    from gateway.session_identity import parse_authenticated_subject
    if parse_authenticated_subject(subject) is None:
        return None
    try:
        return _forward_token(home, endpoint, subject, credential=credential)
    except (OSError, ValueError):
        return None


# A restart's after-turn wait admits clients so a human can answer a parked prompt (#139041). A machine
# poller held in it (a Kanban worker reading its card's receipt) keeps the turn the wait is waiting
# on alive, so the restart, and ``hermes update`` behind it, is held until its cap.
_REFUSE_RESTART_WAIT: contextvars.ContextVar[bool] = contextvars.ContextVar("refuse_restart_wait", default=False)


@contextmanager
def outside_restart_wait():
    """``connect_gateway`` calls inside never attach to an owner in its restart's after-turn wait."""
    token = _REFUSE_RESTART_WAIT.set(True)
    try:
        yield
    finally:
        _REFUSE_RESTART_WAIT.reset(token)


@asynccontextmanager
async def connect_gateway(endpoint=None, subject=None, *, max_size=DEFAULT_MAX_FRAME_BYTES, sessions_only=None,
                          early=False, credential=None):
    """Attach to this home's owner. ``endpoint``: an already-discovered ready owner to dial as-is
    (maintenance that must never start a gateway); default ensures one, starting it if needed.
    ``sessions_only``: a gateway this call has to start serves sessions only (no messaging platform,
    no cron ticker, no platform plugin recovery: ``gateway.run_sessions_only``), for a one-shot run
    that answers one prompt and exits. A running gateway is attached to as it is. None: this process
    is such a run (the ``-q`` path's ``HERMES_SINGLE_QUERY_SESSION`` marker).
    ``early``: also attach while the chat platforms are still logging in. Only for a person at a terminal: a
    one-shot or scripted run waits for ready, nobody is there to try again what needs a bot.
    ``subject``: mint the ticket for this principal (the caller's authenticated dashboard user)
    rather than the socket identity; only a peer the owner already trusts may name one.
    ``max_size``: the largest frame accepted; a ``session.resume`` answer carries the whole history.
    Inside ``outside_restart_wait()`` an owner in a restart's after-turn wait is refused as
    ``draining`` (``restart_wait``) instead of attached, and the ticket carries that policy so the
    owner also refuses the socket when the wait opens between discovery and the dial."""
    from websockets.asyncio.client import connect
    from hermes_constants import get_hermes_home
    from hermes_cli.gateway_runtime import (attachable, ensure_gateway_runtime, gateway_profile_home,
                                           run_elsewhere_verdict)
    from hermes_cli.gateway_runtime_discovery import DiscoveryError

    remote = "" if endpoint is not None else os.environ.get("HERMES_TUI_GATEWAY_URL", "").strip()
    protocols = None
    if endpoint is not None:
        dial_home = gateway_profile_home(get_hermes_home())
        token = await asyncio.to_thread(_forward_subject_token, dial_home, endpoint, subject, credential)
        ticket = await asyncio.to_thread(_session_ticket, dial_home, endpoint, subject=subject,
                                         **({"subject_token": token} if token else {}))
        url, protocols = gateway_ws_target(endpoint, ticket)
    elif remote:
        parsed = urlsplit(remote)
        if parsed.scheme not in {"ws", "wss"} or not parsed.hostname:
            raise GatewayClientError("Invalid explicit gateway WebSocket URL; no local fallback")
        url = remote
    else:
        # A per-task overlay home is served by the profile its symlinked lock names (#138949).
        refused = run_elsewhere_verdict(get_hermes_home())  # as given: resolving may lead out of the root
        home = gateway_profile_home(get_hermes_home())
        # A client's own start: the daemon it may launch ends itself once idle (no client, adapter,
        # cron/kanban work or admission), and the next client starts a fresh one.
        if sessions_only is None:
            sessions_only = os.environ.get("HERMES_SINGLE_QUERY_SESSION") == "1"
        early = early and not sessions_only and sys.stdin is not None and sys.stdin.isatty()
        result = refused or await asyncio.to_thread(ensure_gateway_runtime, home, idle_exit=True,
                                                    sessions_only=sessions_only, **({"early": True} if early else {}))
        if not attachable(result) or (_REFUSE_RESTART_WAIT.get() and result.state != "ready"):
            detail = getattr(result, "detail", None)
            if result.reason_code == "runtime_exited" and detail:
                # A multi-line startup report (redacted traceback tail + where the full log is).
                raise GatewayUnavailableError(f"Gateway could not start: {detail}", result.state, result.reason_code)
            detail = f" ({detail})" if detail else ""
            raise GatewayUnavailableError(f"Gateway {result.state}: {result.reason_code or 'not_ready'}{detail}",
                                          result.state, result.reason_code)
        endpoint = result.endpoint
        try:
            policy: dict = {"refuse_restart_wait": True} if _REFUSE_RESTART_WAIT.get() else {}
            # A discovery dial keeps the peer ticket contract (no claimed subject/login).
            ticket = await asyncio.to_thread(_session_ticket, home, endpoint, **policy)
        except DiscoveryError as exc:
            # The control socket refused the ticket: the verdict discovery gives the same refusal.
            detail = exc.bounded_detail(500)
            raise GatewayUnavailableError(f"Gateway inaccessible: {exc.reason}" + (f" ({detail})" if detail else ""),
                                          "inaccessible", exc.reason) from exc
        url, protocols = gateway_ws_target(endpoint, ticket)
    # Explicit URLs can be tunnel entrances even when their address is loopback.
    keepalive = {} if remote else gateway_owner_keepalive(url)
    try:
        # The gateway is a loopback (or explicitly named) peer, never something to route through the
        # user's HTTP(S) proxy; websockets>=14 reads HTTP_PROXY/HTTPS_PROXY by default and a proxy that
        # cannot reach 127.0.0.1 turns every launch into a 10 s open timeout.
        async with connect(url, subprotocols=protocols, open_timeout=10, max_size=max_size,
                           proxy=None, **keepalive) as ws:
            if protocols and ws.subprotocol != GATEWAY_WS_PROTOCOL:
                raise GatewayClientError("Gateway protocol mismatch; update/restart required")
            async with GatewayClient(ws) as client:
                yield client
    except GatewayClientError:
        raise
    except (OSError, TimeoutError) as exc:
        raise GatewayClientError("Gateway connection failed; no local fallback") from exc

"""How a Group Chat's home reaches a member over a machine saved in this home's gateway list.

:func:`resolve` answers where the machine is now and with which sign-in; :func:`open_direct` sends one
RoomLink request there; :func:`rpc` makes one call on the machine's own gateway socket. All of them block,
so no caller may hold a room, route or policy lock (#150271).

Reaching an SSH machine can take a minute. One resolution per machine runs on its own thread and every
caller waits on it for at most its own budget, so a machine that hangs costs each caller that budget and
nothing else. Nothing has been sent when resolving fails: that is always a proven non-admission.
"""

from __future__ import annotations

import http.client
import json
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

#: Reasons only a person can clear. Every other one is a machine that is not reachable now.
ATTENTION_REASONS = frozenset({
    "access_lapsed", "access_revoked", "access_unverified", "local_connection", "machine_removed",
    "member_update_required", "peer_target_mismatch", "peer_target_unsupported", "profile_unknown", "sign_in_required",
    "ssh_auth_failed", "ssh_host_key_changed", "ssh_interactive_auth", "ssh_unsupported_platform"})
_SSH_ATTENTION = frozenset({"auth-failed", "host-key-changed", "interactive-auth", "unsupported-platform"})
#: A resolved machine is reused this long (each SSH resolution runs ssh and two health reads) and a failure
#: this long, so the wait taken before a turn's locks is not taken again under them.
_REUSE_SECONDS, _FAILED_REUSE_SECONDS = 10.0, 3.0
RESOLVE_TIMEOUT_SECONDS = 30.0
#: A Hermes Cloud machine sleeps when idle and takes this long to start for the request that wakes it.
_WAKE_SECONDS, _WAKE_RETRY_SECONDS = 90.0, 2.0

#: Upkeep nobody asked for (renewals, owed revokes) must not wake a sleeping Cloud machine; a message
#: someone sent, and a person seating a member, must.
_upkeep: ContextVar[bool] = ContextVar("room_link_upkeep", default=False)


@contextmanager
def upkeep():
    token = _upkeep.set(True)
    try:
        yield
    finally:
        _upkeep.reset(token)


class MachineUnreachable(RuntimeError):
    """The machine was not reached, and nothing was sent to it."""

    def __init__(self, reason: str):
        super().__init__(f"the member's machine cannot be reached: {reason}")
        self.reason = reason


class MachineRefused(RuntimeError):
    """The machine's gateway answered an RPC with an error."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class ConnectFailed(OSError):
    """No connection was made, so no byte of the request left."""


@dataclass(frozen=True)
class MachineTarget:
    base_url: str
    headers: dict[str, str] = field(repr=False)

    @property
    def bearer(self) -> str:
        return self.headers.get("Authorization", "").removeprefix("Bearer ")


_lock = threading.Lock()
_resolving: dict[tuple[str, str, bool], Future] = {}
#: (connection id, background) -> (saved entry it was resolved from, usable until, answer)
_known: dict[tuple[str, bool], tuple[dict, float, MachineTarget | MachineUnreachable]] = {}


def forget(connection_id: str) -> None:
    """Resolve again next time: the machine did not answer at, or refused, what was resolved."""
    with _lock:
        for background in (True, False):
            _known.pop((connection_id, background), None)


def is_unreachable_reason(reason: str) -> bool:
    """True for bare ``unreachable`` and structured ``unreachable:<hop>:<elapsed>s`` codes."""
    return reason == "unreachable" or reason.startswith("unreachable:")


def _unreachable_detail(hop: str, elapsed: float | None = None) -> str:
    if elapsed is None:
        return f"unreachable:{hop}"
    return f"unreachable:{hop}:{max(0.0, elapsed):.1f}s"


def _reason(exc: Exception, *, hop: str | None = None, elapsed: float | None = None) -> str:
    from hermes_cli import gateway_connections as store
    from hermes_cli.cloud_agents import passes
    from hermes_cli.cloud_agents.state import SIGN_IN_REFUSAL_CODES
    from hermes_cli.gateway_connections_oauth import NotSignedIn
    from hermes_cli.gateway_connections_ssh_transport import SshReachError
    if isinstance(exc, store.NoSuchConnection):
        return "machine_removed"
    if isinstance(exc, passes.MachineAsleep):
        return "asleep"
    if isinstance(exc, NotSignedIn) or (
            isinstance(exc, passes.PassRefused) and exc.code in SIGN_IN_REFUSAL_CODES):
        return "sign_in_required"
    if isinstance(exc, SshReachError) and exc.kind in _SSH_ATTENTION:
        return "ssh_" + exc.kind.replace("-", "_")
    if hop is None:
        return "unreachable"
    kind = "timeout" if isinstance(exc, TimeoutError) else "failed"
    return _unreachable_detail(f"{hop}_{kind}", elapsed)


def _resolve(connection_id: str, rejected: str, background: bool) -> MachineTarget:
    from hermes_cli import gateway_connections_reach as reach
    base_url, headers = reach.resolve_target(connection_id, rejected_token=rejected, background=background)
    if not any(name in headers for name in ("Authorization", reach.SESSION_TOKEN_HEADER)):
        raise MachineUnreachable("sign_in_required")
    return MachineTarget(base_url.rstrip("/"), headers)


def _start(key: tuple[str, str, bool], entry: dict) -> Future:
    from agent.memory_provider import spawn_context_thread
    connection_id, rejected, background = key
    work: Future = Future()

    def run() -> None:
        answer: MachineTarget | MachineUnreachable
        started = time.monotonic()
        try:
            answer = _resolve(connection_id, rejected, background)
        except MachineUnreachable as exc:
            answer = exc
        except Exception as exc:  # health: allow BLE001 -- tunnel, sign-in, portal and list failures all mean not reached
            answer = MachineUnreachable(_reason(exc, hop="resolve", elapsed=time.monotonic() - started))
        reuse = _REUSE_SECONDS if isinstance(answer, MachineTarget) else _FAILED_REUSE_SECONDS
        with _lock:
            _known[(connection_id, background)] = (entry, time.monotonic() + reuse, answer)
            _resolving.pop(key, None)
        work.set_result(answer)
    _resolving[key] = work
    spawn_context_thread(run, name="room-machine-reach").start()
    return work


def resolve(connection_id: str, *, rejected: str = "",
            timeout: float = RESOLVE_TIMEOUT_SECONDS) -> MachineTarget:
    """Where *connection_id* is and how to sign in there; raises :class:`MachineUnreachable`. *rejected*
    is the bearer the machine just answered 401 to. Inside :func:`upkeep` a sleeping Cloud machine is
    refused as ``asleep``; otherwise the request that follows wakes it."""
    from hermes_cli import gateway_connections as store
    background = _upkeep.get()
    try:
        entry = store.find_connection(connection_id)
    except (store.ConnectionStoreBusy, OSError, ValueError) as exc:
        raise MachineUnreachable("unreachable") from exc
    if entry is None or entry.get("kind") == "local":
        raise MachineUnreachable("machine_removed" if entry is None else "local_connection")
    with _lock:
        known = _known.get((connection_id, background))
        if known is not None and not rejected and known[0] == entry and time.monotonic() < known[1]:
            answer = known[2]
        else:
            key = (connection_id, rejected, background)
            answer = _resolving.get(key) or _start(key, entry)
    if isinstance(answer, Future):
        started = time.monotonic()
        try:
            answer = answer.result(timeout=timeout)
        except FutureTimeout:
            raise MachineUnreachable(_unreachable_detail("resolve_timeout", time.monotonic() - started)) from None
    if isinstance(answer, MachineUnreachable):
        raise MachineUnreachable(answer.reason)
    return answer


class _Connect:
    def connect(self) -> None:
        try:
            super().connect()  # type: ignore[misc]  # ty: ignore[missing-attribute]  # mixed into http.client connections
        except OSError as exc:
            raise ConnectFailed(str(exc)) from exc


class _HTTP(_Connect, http.client.HTTPConnection):
    pass


class _HTTPS(_Connect, http.client.HTTPSConnection):
    pass


class _Direct(urllib.request.HTTPHandler, urllib.request.HTTPSHandler):
    def http_open(self, req):
        return self.do_open(_HTTP, req)

    def https_open(self, req):
        return self.do_open(_HTTPS, req)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def open_direct(request: urllib.request.Request, *, timeout: float):
    """Send one request to a saved machine as the relay proxy does: no environment proxy, no redirect
    followed (the request carries that machine's sign-in and a room grant)."""
    from agent.ssl_verify import install_truststore
    install_truststore()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _Direct(), _NoRedirect())
    return opener.open(request, timeout=timeout)


def _socket(connection_id: str, target: MachineTarget, background: bool, timeout: float):
    from hermes_cli import gateway_connections_reach as reach
    from websockets.sync.client import connect
    from websockets.typing import Origin
    ticket = reach.mint_ws_ticket(connection_id, for_base_url=target.base_url, background=background)
    query = {"ticket": ticket} if ticket else {"token": target.headers.get(reach.SESSION_TOKEN_HEADER, "")}
    parts = urllib.parse.urlsplit(target.base_url)
    url = (f"{'wss' if parts.scheme == 'https' else 'ws'}://{parts.netloc}{parts.path}/api/ws?"
           + urllib.parse.urlencode(query))
    extra = {name: value for name, value in target.headers.items()
             if name.lower() not in {"authorization", reach.SESSION_TOKEN_HEADER.lower()}}
    return connect(url, additional_headers=extra or None, origin=Origin(f"{parts.scheme}://{parts.netloc}"),
                   open_timeout=timeout, close_timeout=1, compression=None, proxy=None)


def _answer(ws, method: str, params: dict[str, Any], timeout: float) -> dict[str, Any]:
    request_id, deadline = f"room-{method}", time.monotonic() + timeout
    ws.send(json.dumps({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}))
    while (remaining := deadline - time.monotonic()) > 0:
        frame = json.loads(ws.recv(timeout=remaining))
        if not isinstance(frame, dict) or frame.get("id") != request_id:
            continue  # an event for this socket
        if (error := frame.get("error")) is not None:
            data = error.get("data") if isinstance(error, dict) else None
            raise MachineRefused(str((data or {}).get("reason") or (error or {}).get("message") or "refused"))
        return frame.get("result") or {}
    raise TimeoutError("the machine's gateway did not answer")


def rpc(connection_id: str, method: str, params: dict[str, Any], **options: Any) -> dict[str, Any]:
    """One call on the machine's own gateway socket, signed in as this home already is there. A Cloud
    machine that sleeps is given the time it takes to start."""
    from hermes_cli import gateway_connections as store
    entry = store.find_connection(connection_id) or {}
    wakes = entry.get("kind") == "cloud" and not _upkeep.get()
    deadline = time.monotonic() + (_WAKE_SECONDS if wakes else 0.0)
    while True:
        try:
            return _rpc(connection_id, method, params, **options)
        except MachineUnreachable as exc:
            if not is_unreachable_reason(exc.reason) or time.monotonic() + _WAKE_RETRY_SECONDS >= deadline:
                raise
        time.sleep(_WAKE_RETRY_SECONDS)


def _rpc(connection_id: str, method: str, params: dict[str, Any], *,
         timeout: float = 20.0, reach_timeout: float = RESOLVE_TIMEOUT_SECONDS) -> dict[str, Any]:
    from websockets.exceptions import InvalidStatus
    for attempt in range(2):
        target = resolve(connection_id, timeout=reach_timeout)
        hop, hop_started = "ws_handshake", time.monotonic()
        try:
            with _socket(connection_id, target, _upkeep.get(), timeout) as ws:
                hop, hop_started = "ws_rpc", time.monotonic()
                return _answer(ws, method, params, timeout)
        except MachineRefused:
            raise
        except InvalidStatus as exc:
            forget(connection_id)
            if exc.response.status_code not in {401, 403}:
                raise MachineUnreachable(
                    _unreachable_detail(f"ws_status_{exc.response.status_code}", time.monotonic() - hop_started)
                ) from exc
            if attempt:
                raise MachineUnreachable("sign_in_required") from exc
        except Exception as exc:  # health: allow BLE001 -- socket, ticket and sign-in failures are classified like a resolution's
            forget(connection_id)
            raise MachineUnreachable(_reason(exc, hop=hop, elapsed=time.monotonic() - hop_started)) from exc
    raise AssertionError("unreachable")

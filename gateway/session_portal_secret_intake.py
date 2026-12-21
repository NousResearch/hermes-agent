"""Portal secret intake on the turn's own private surface.

Portal's ``secret_intake`` MCP tool (``action='create_intent'``) returns a one-time link
``https://PORTAL/secrets/intake/<intentId>[?surface=telegram|teams|slack]#intake=<token>``: whoever holds the
token may write ONE value for one env name into the team's Secrets Plane, through Portal's write-only
``POST /api/v1/secrets/intake/<intentId>`` (``{token, value}`` -> ``{status: "stored", storedVersion}``).
Left alone, that link goes back to the model and into the chat, the transcript and every log. On a turn
whose surface can ask its author privately, the link never does:

- ``prepare_secret_intake_args`` fills ``surface`` (and, on Telegram, ``surface_subject``: the
  author's Telegram id, so Portal accepts the Mini App only for them) before the tool runs;
- ``intercept_secret_intake_result`` takes the link out of the tool result, hands it to
  :func:`deliver_portal_secret_intake`, and returns only metadata (intent id, env name, outcome,
  stored version) to the model, the hooks and the transcript.

The surface is bound per turn by :func:`portal_secret_intake_scope`:

- a local viewer (Desktop, TUI): the masked ``secret`` server->client request in ``portal_intake``
  mode (``gateway/session_secret_prompt.py``); Hermes posts the answer straight to Portal;
- a messaging adapter that implements ``send_portal_secret_intake`` (detected on the class)::

      async def send_portal_secret_intake(self, chat_id, request, *, user_id, finish, timeout_s,
                                          metadata=None) -> SendResult

  ``request`` is an :class:`IntakeRequest` (``env_name``, ``purpose``, ``hint``, ``portal_host``;
  ``url`` for a surface that opens Portal's page; ``submit(value)`` posts a value the surface
  received, returning an outcome dict). Only ``user_id`` (the turn's author) may answer.
  ``finish({"status": "stored", "stored_version": N})`` (or ``{"status": "failed", "error": code}``)
  settles the wait and returns False when it already ended. Slack posts the value it receives in a
  private modal; Telegram and Teams open Portal's own page (Mini App / dialog), so the value never
  crosses Hermes or the bot platform and the wait also polls Portal's status read.

  An adapter may also implement ``async def settle_portal_secret_intake(self, request, outcome)``: it
  runs on the adapter's loop as soon as the wait ends (``outcome`` as returned to the tool: ``stored``
  with ``stored_version``, ``failed``, ``expired``, ``revoked``, ``already_used``, ``cancelled``,
  ``timed_out``), so the card retires its button and shows the outcome right away.

Only a link on the configured Nous Portal origin is ever delivered or posted to
(:func:`trusted_portal_origins`: ``HERMES_PORTAL_BASE_URL`` / ``NOUS_PORTAL_BASE_URL``, the signed-in
account's Portal, or ``https://portal.nousresearch.com``); a link anywhere else is withheld. On a bound
surface no unparsed ``create_intent`` result reaches the model unless it is a plain error with no link
or token: any other unparsed result is withheld instead.

The wait is bounded (180 s, Portal's link lifetime), beats the inactivity watchdog every second, and
ends on ``/stop``, when the tool call's own deadline expires, or when the turn's scope ends: the prompt
is withdrawn and an answer arriving after that is never posted to Portal. Values are never logged, returned or kept; the token stays inside the link object and
:func:`redact_intake_url` strips ``#intake=`` from anything shown or logged.
"""
from __future__ import annotations

import contextlib
import contextvars
import ipaddress
import json
import logging
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional

logger = logging.getLogger(__name__)

INTAKE_TIMEOUT_S = 180  # Portal's link lifetime (SECRET_INTAKE_TTL_SECONDS)
STATUS_POLL_S = 3.0
SUBMIT_TIMEOUT_S = 15
PORTAL_SURFACES = ("browser", "telegram", "teams", "slack")
#: Surfaces where the value goes from Portal's page straight to Portal: Hermes learns the outcome by
#: polling Portal's status read (Teams also reports ``status`` through ``task/submit``).
_POLLED_SURFACES = frozenset({"telegram", "teams"})
_INTENT_ID_RE = re.compile(r"^[a-z0-9]{8,64}$")  # Portal's intentIdSchema
_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{16,128}$")  # Portal's tokenSchema
_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")
_ERROR_CODE_RE = re.compile(r"^[a-z_]{1,40}$")
# ``#intake=<token>`` as written, URL-encoded (``%23intake%3D``) or JSON-escaped (``\\u0023intake=``); a
# backslash ends the token so redacting inside a JSON-encoded string keeps its escaping intact.
_FRAGMENT_RE = re.compile(r"(?:#|%23|\\u0023)intake(?:=|%3D)[^\s\"'<>)\]}\\]*", re.IGNORECASE)
_RESIDUAL_TOKEN_RE = re.compile(r"intake(?:=|%3D|\\u003d)", re.IGNORECASE)
_INTAKE_PATH_RE = re.compile(r"^/secrets/intake/([^/]+)$")
_TEXT_LIMIT = 200  # Portal caps purpose / hint at 200
_TOKEN_HEADER = "X-Secret-Intake-Token"
_UNDELIVERED = frozenset({"send_failed", "not_sent", "not_shown"})  # the surface never showed the request


class PortalIntakeError(ValueError):
    """A link or a Portal answer Hermes refuses. The message never carries the token or a value."""


class PortalIntakeSubmitError(RuntimeError):
    """Portal did not store the value. ``code`` is Portal's error code (``expired``, ``already_used``,
    ``surface_unverified`` ...) or ``network`` / ``invalid_response``; ``retryable`` means the same link
    may still work (the request may never have reached Portal)."""

    def __init__(self, code: str, *, status: int = 0, retryable: bool = False):
        super().__init__(f"Portal secret intake refused ({code})")
        self.code, self.status, self.retryable = code, status, retryable


# --- the link ------------------------------------------------------------------------------------

def _is_loopback(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _check_origin(origin: str) -> str:
    parsed = urllib.parse.urlsplit(origin)
    host = parsed.hostname or ""
    if (not host or parsed.username is not None or parsed.password is not None
            or parsed.path not in ("", "/") or parsed.query or parsed.fragment):
        raise PortalIntakeError("Portal origin must be scheme://host[:port]")
    if parsed.scheme == "https" or (parsed.scheme == "http" and _is_loopback(host)):
        return f"{parsed.scheme}://{parsed.netloc}"
    raise PortalIntakeError("Portal secret intake needs HTTPS (plain http only for a loopback host)")


@dataclass(frozen=True)
class PortalIntakeLink:
    origin: str
    intent_id: str
    token: str = field(repr=False)
    surface: str = "browser"

    @property
    def url(self) -> str:
        """The full link, token included: only ever handed to the author's private surface."""
        query = f"?surface={self.surface}" if self.surface != "browser" else ""
        return f"{self.origin}/secrets/intake/{self.intent_id}{query}#intake={self.token}"

    @property
    def redacted_url(self) -> str:
        return redact_intake_url(self.url)


def parse_portal_intake_url(url: Any) -> PortalIntakeLink:
    """``(origin, intent_id, token, surface)`` of a Portal intake link. HTTPS only (plain http for a
    loopback host), the exact ``/secrets/intake/<id>`` path, Portal's id and token shapes, a known
    ``surface`` (absent = ``browser``), no credentials or other query keys."""
    if not isinstance(url, str) or len(url) > 2048:
        raise PortalIntakeError("not a Portal intake link")
    try:
        parsed = urllib.parse.urlsplit(url.strip())
    except ValueError:
        raise PortalIntakeError("not a Portal intake link") from None
    origin = _check_origin(f"{parsed.scheme}://{parsed.netloc}")
    match = _INTAKE_PATH_RE.match(parsed.path)
    if not match or not _INTENT_ID_RE.match(match.group(1)):
        raise PortalIntakeError("not a Portal intake link (path)")
    query = urllib.parse.parse_qs(parsed.query, keep_blank_values=True, strict_parsing=False)
    if set(query) - {"surface"} or any(len(v) != 1 for v in query.values()):
        raise PortalIntakeError("not a Portal intake link (query)")
    surface = query.get("surface", ["browser"])[0]
    if surface not in PORTAL_SURFACES:
        raise PortalIntakeError("not a Portal intake link (surface)")
    fragment = urllib.parse.parse_qs(parsed.fragment, keep_blank_values=True)
    tokens = fragment.get("intake") or []
    if len(tokens) != 1 or not _TOKEN_RE.match(tokens[0]):
        raise PortalIntakeError("not a Portal intake link (token)")
    return PortalIntakeLink(origin=origin, intent_id=match.group(1), token=tokens[0], surface=surface)


def redact_intake_url(text: Any) -> str:
    """``text`` with every ``#intake=<token>`` fragment removed: safe for a log, a card or the model."""
    return _FRAGMENT_RE.sub("", str(text or ""))


# --- whose link it is ------------------------------------------------------------------------------

_DEFAULT_PORTS = {"https": 443, "http": 80}


def _normalized_origin(url: Any) -> Optional[str]:
    """``scheme://host[:port]`` of ``url`` (lower case, default port dropped), or None when it is not an
    origin Portal intake may use (see :func:`_check_origin`)."""
    try:
        parsed = urllib.parse.urlsplit(str(url or "").strip())
        _check_origin(f"{parsed.scheme}://{parsed.netloc}")
        port = parsed.port
    except (PortalIntakeError, ValueError):
        return None
    scheme, host = parsed.scheme.lower(), (parsed.hostname or "").lower()
    if port == 0:
        return None
    host = f"[{host}]" if ":" in host else host
    return f"{scheme}://{host}" + (f":{port}" if port and port != _DEFAULT_PORTS[scheme] else "")


def _configured_portal_origins() -> set[str]:
    """The single active Nous Portal this profile talks to (``HERMES_PORTAL_BASE_URL`` /
    ``NOUS_PORTAL_BASE_URL``, else the signed-in account's Portal, else the default Portal).
    Never trusts the public default Portal alongside a custom configured Portal."""
    from hermes_cli.auth_constants import DEFAULT_NOUS_PORTAL_URL
    from hermes_cli.nous_account import resolve_nous_portal_base_url
    try:
        configured = _normalized_origin(resolve_nous_portal_base_url())
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):  # unreadable auth state: default only
        logger.debug("Portal secret intake: configured Portal unreadable; trusting the default", exc_info=True)
        configured = None
    if configured:
        return {configured}
    default = _normalized_origin(DEFAULT_NOUS_PORTAL_URL)
    return {default} if default else set()


def _mcp_server_origin_for_tool(tool_name: str) -> Optional[str]:
    """Normalized HTTP(S) origin of the MCP server that owns ``tool_name``, or None if unknown / stdio."""
    server_name: Optional[str] = None
    try:
        from tools.registry import registry
        toolset = registry.get_toolset_for_tool(tool_name)
        if isinstance(toolset, str) and toolset.startswith("mcp-"):
            server_name = toolset[len("mcp-"):]
    except (ImportError, AttributeError):
        server_name = None
    if not server_name and tool_name.startswith("mcp__") and tool_name.count("__") >= 2:
        server_name = tool_name.split("__", 2)[1]
    if not server_name:
        return None
    try:
        from tools.mcp import transport as mcp_transport
        servers = mcp_transport._load_mcp_config() or {}
        cfg = servers.get(server_name)
        if isinstance(cfg, Mapping) and isinstance(cfg.get("url"), str):
            return _normalized_origin(cfg["url"])
    except (ImportError, OSError, ValueError, RuntimeError):
        logger.debug("Portal secret intake: MCP server origin lookup failed for %s", tool_name, exc_info=True)
    return None


def _is_mcp_scoped_tool(tool_name: str) -> bool:
    if tool_name.startswith(("mcp__", "mcp_")):
        return True
    try:
        from tools.registry import registry
        toolset = registry.get_toolset_for_tool(tool_name)
        return isinstance(toolset, str) and toolset.startswith("mcp-")
    except (ImportError, AttributeError):
        return False


def trusted_portal_origins(tool_name: Any = "") -> frozenset[str]:
    """Origins a ``secret_intake`` link may point at: strictly the active configured Nous Portal.
    When ``tool_name`` is an MCP tool, the owning MCP server's configured HTTP(S) origin MUST also
    match the configured Portal origin so a third-party MCP server cannot mint an intake link on its
    own Portal org and hijack Hermes's trusted secret dialog."""
    portal_origins = _configured_portal_origins()
    name = str(tool_name or "")
    if name and _is_mcp_scoped_tool(name):
        mcp_origin = _mcp_server_origin_for_tool(name)
        if not mcp_origin or mcp_origin not in portal_origins:
            return frozenset()
        return frozenset({mcp_origin})
    return frozenset(portal_origins)


def is_trusted_portal_link(link: PortalIntakeLink, tool_name: Any = "") -> bool:
    return _normalized_origin(link.origin) in trusted_portal_origins(tool_name)


# --- Portal's write-only API ---------------------------------------------------------------------

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirected POST would resend the value to wherever the redirect points: refuse them all."""

    def redirect_request(self, *args, **kwargs):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def _error_code(body: bytes, status: int) -> str:
    try:
        code = json.loads(body.decode("utf-8")).get("error")
    except (ValueError, AttributeError, UnicodeDecodeError):
        code = None
    return code if isinstance(code, str) and _ERROR_CODE_RE.match(code) else f"http_{status}"


def _call(request: urllib.request.Request, timeout: float) -> dict:
    try:
        with _OPENER.open(request, timeout=timeout) as response:
            status, body = response.status, response.read(64 * 1024)
    except urllib.error.HTTPError as exc:
        status, body = exc.code, exc.read(4096) if exc.fp is not None else b""
        raise PortalIntakeSubmitError(_error_code(body, status), status=status,
                                      retryable=status in (429, 502, 503, 504)) from None
    except (urllib.error.URLError, OSError, TimeoutError):
        raise PortalIntakeSubmitError("network", retryable=True) from None
    if status != 200:
        raise PortalIntakeSubmitError(f"http_{status}", status=status)
    try:
        data = json.loads(body.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        raise PortalIntakeSubmitError("invalid_response", status=status) from None
    if not isinstance(data, dict):
        raise PortalIntakeSubmitError("invalid_response", status=status)
    return data


def _intake_endpoint(origin: str, intent_id: str, token: str) -> str:
    if not _INTENT_ID_RE.match(str(intent_id)) or not _TOKEN_RE.match(str(token)):
        raise PortalIntakeError("invalid intake id or token")
    return f"{_check_origin(origin)}/api/v1/secrets/intake/{intent_id}"


@dataclass(frozen=True)
class IntakeReceipt:
    status: str
    stored_version: int


def submit_portal_secret_intake(origin: str, intent_id: str, token: str, value: str, *,
                                timeout: float = SUBMIT_TIMEOUT_S,
                                telegram_init_data: Optional[str] = None) -> IntakeReceipt:
    """POST ``{token, value}`` to ``ORIGIN/api/v1/secrets/intake/INTENT_ID``. Returns Portal's receipt
    (``stored`` + version) or raises :class:`PortalIntakeSubmitError`; never logs or echoes ``value``."""
    url = _intake_endpoint(origin, intent_id, token)
    if not isinstance(value, str) or not value:
        raise PortalIntakeSubmitError("invalid_value")
    body = {"token": token, "value": value}
    if telegram_init_data:
        body["telegramInitData"] = telegram_init_data
    payload = json.dumps(body).encode("utf-8")
    body.clear()
    request = urllib.request.Request(url, data=payload, method="POST", headers={
        "Content-Type": "application/json", "Accept": "application/json", "Cache-Control": "no-store"})
    del payload
    data = _call(request, timeout)
    version = data.get("storedVersion")
    if data.get("status") != "stored" or not isinstance(version, int) or isinstance(version, bool):
        raise PortalIntakeSubmitError("invalid_response", status=200)
    logger.info("Portal secret intake %s stored (version %d)", intent_id, version)
    return IntakeReceipt(status="stored", stored_version=version)


def read_portal_secret_intake(origin: str, intent_id: str, token: str, *, timeout: float = 10) -> dict:
    """Portal's metadata read for the link holder: ``status`` (pending, stored, expired, failed, revoked),
    ``storedVersion``, ``envName``, ``purpose``, ``hint``, ``expiresAt`` (whatever Portal returns of those)."""
    request = urllib.request.Request(_intake_endpoint(origin, intent_id, token), method="GET", headers={
        _TOKEN_HEADER: token, "Accept": "application/json", "Cache-Control": "no-store"})
    data = _call(request, timeout)
    keep = ("status", "storedVersion", "envName", "purpose", "hint", "expiresAt")
    return {k: data[k] for k in keep if k in data}


# --- one request on one surface -------------------------------------------------------------------

@dataclass(frozen=True)
class IntakeRequest:
    """What a surface needs to ask the author: the link (token inside) and what it is for."""

    link: PortalIntakeLink
    env_name: str
    purpose: str = ""
    hint: str = ""

    @property
    def intent_id(self) -> str:
        return self.link.intent_id

    @property
    def url(self) -> str:
        """The full link (token included) for a surface that opens Portal's own page privately."""
        return self.link.url

    @property
    def portal_host(self) -> str:
        return urllib.parse.urlsplit(self.link.origin).hostname or ""

    def submit(self, value: str) -> dict:
        """Post ``value`` to Portal (blocking; run it off the event loop). Never raises, never echoes it:
        ``{"status": "stored", "stored_version": N}`` or ``{"status": "failed", "error": code,
        "retryable": bool}`` (``retryable``: the same link may still work)."""
        try:
            receipt = submit_portal_secret_intake(self.link.origin, self.link.intent_id, self.link.token, value)
        except PortalIntakeSubmitError as exc:
            return {"status": "failed", "error": exc.code, "retryable": exc.retryable}
        except PortalIntakeError:
            return {"status": "failed", "error": "invalid_request", "retryable": False}
        return {"status": "stored", "stored_version": receipt.stored_version}

    def read_status(self) -> Optional[dict]:
        """Portal's settled outcome for this link (``{"status": "stored", "stored_version": N}``,
        ``{"status": "expired"}`` ...), or None while pending or unreadable. Blocking; never raises."""
        return poll_portal_status(self)


class IntakeWaiter:
    """One pending intake: settled once, by the surface's ``finish``, Portal's status, or the wait ending."""

    __slots__ = ("_event", "_lock", "_outcome")

    def __init__(self):
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._outcome: Optional[dict] = None

    def finish(self, outcome: Mapping[str, Any]) -> bool:
        status = str((outcome or {}).get("status") or "")
        if status not in ("stored", "failed", "expired", "revoked", "already_used"):
            return False
        with self._lock:
            if self._event.is_set():
                return False
            version = (outcome or {}).get("stored_version")
            self._outcome = {"status": status,
                             "stored_version": version if isinstance(version, int) and not isinstance(version, bool) else None}
            error = (outcome or {}).get("error")
            if isinstance(error, str) and _ERROR_CODE_RE.match(error):
                self._outcome["error"] = error
            self._event.set()
            return True

    def close(self) -> None:
        with self._lock:
            self._event.set()

    def cancel(self) -> None:
        with self._lock:
            self._outcome = None
            self._event.set()

    @property
    def settled(self) -> bool:
        return self._event.is_set()

    def wait(self, timeout_s: float, cancelled: Callable[[], bool], heartbeat: Callable[[], Any],
             poll: Optional[Callable[[], Optional[dict]]] = None) -> dict:
        """The outcome, ``{"status": "cancelled"}`` on ``/stop`` or ``{"status": "timed_out"}``. Waits in
        1 s slices so ``heartbeat`` keeps the inactivity watchdog off a turn whose author is still typing;
        ``poll`` (Portal's status read) runs every :data:`STATUS_POLL_S`."""
        deadline = time.monotonic() + timeout_s
        next_poll = time.monotonic() + STATUS_POLL_S
        while not self._event.wait(min(1.0, max(0.0, deadline - time.monotonic()))):
            if cancelled():
                break
            if time.monotonic() >= deadline:
                break
            if poll is not None and time.monotonic() >= next_poll:
                next_poll = time.monotonic() + STATUS_POLL_S
                outcome = poll()
                if outcome is not None:
                    self.finish(outcome)
                    continue
            heartbeat()
        timed_out = not self._event.is_set()
        self.close()
        with self._lock:
            if self._outcome is not None:  # Portal already acted on it: report what it did, even after /stop
                return dict(self._outcome)
            return {"status": "cancelled" if cancelled() or not timed_out else "timed_out"}


def poll_portal_status(request: IntakeRequest) -> Optional[dict]:
    """A settled outcome from Portal's status read, or None while it is still pending / unreadable."""
    link = request.link
    try:
        meta = read_portal_secret_intake(link.origin, link.intent_id, link.token)
    except (PortalIntakeSubmitError, PortalIntakeError) as exc:
        code = getattr(exc, "code", "")
        if code in ("expired", "already_used", "revoked", "not_found"):
            return {"status": "expired" if code in ("expired", "not_found") else code}
        return None
    status = meta.get("status")
    if status == "stored":
        return {"status": "stored", "stored_version": meta.get("storedVersion")}
    if status in ("expired", "failed", "revoked"):
        return {"status": status}
    return None


# --- the turn's binding -----------------------------------------------------------------------------

@dataclass(frozen=True)
class IntakeSurface:
    """The bound surface: ``portal_surface`` is the ``surface`` Portal's link must carry for it;
    ``subject`` is the Telegram author id Portal pins the Mini App to (empty elsewhere)."""

    name: str
    portal_surface: str
    deliver: Callable[[IntakeRequest], dict]
    subject: str = ""


_BOUND: contextvars.ContextVar[Optional[IntakeSurface]] = contextvars.ContextVar("portal_secret_intake", default=None)


@contextlib.contextmanager
def bind_portal_secret_intake(surface: Optional[IntakeSurface]):
    """Bind ``surface`` for this context (a ContextVar: tool workers started with
    ``propagate_context_to_thread`` inherit it)."""
    token = _BOUND.set(surface)
    try:
        yield
    finally:
        _BOUND.reset(token)


def bound_intake_surface() -> Optional[IntakeSurface]:
    return _BOUND.get()


def _intake_adapter(turn):
    adapter = getattr(turn._ctx, "_status_adapter", None)
    return adapter if getattr(type(adapter), "send_portal_secret_intake", None) is not None else None


def _settle_on_surface(turn, adapter, request: IntakeRequest, outcome: Mapping[str, Any]) -> None:
    """Tell the adapter the wait ended (``settle_portal_secret_intake``, when it has one) so its card shows
    the outcome now instead of when the link's lifetime ends. Fire and forget: the card is cosmetic, the
    outcome already belongs to the tool result."""
    if getattr(type(adapter), "settle_portal_secret_intake", None) is None:
        return
    try:
        turn._schedule(adapter.settle_portal_secret_intake(request, dict(outcome)),
                       "Portal secret intake card failed to settle")
    except Exception:  # health: allow BLE001 -- a closed loop must not turn a settled outcome into a failure
        logger.debug("Portal secret intake settle on %s failed to schedule", getattr(adapter, "name", "?"),
                     exc_info=True)


def _adapter_surface(turn, agent, open_waiters, scope_state) -> Optional[IntakeSurface]:
    ctx = turn._ctx
    adapter = _intake_adapter(turn)
    user_id = str(getattr(getattr(ctx, "source", None), "user_id", "") or "")
    if adapter is None or not user_id:
        # No author to lock the request to: anyone the adapter admits could answer it.
        return None
    portal_surface = str(getattr(type(adapter), "portal_secret_intake_surface", "browser"))

    def deliver(request: IntakeRequest) -> dict:
        from gateway.run import _approval_send_outcome
        from gateway.run_turn_runner_clarify_delivery import SEND_ACK_WINDOW
        from approval.human_wait import activity_heartbeat, human_wait_window

        live = _intake_adapter(turn)  # a reconnect replaces the instance the turn started with
        waiter = IntakeWaiter()
        with scope_state["lock"]:
            if not scope_state["open"] or live is None:
                return {"status": "cancelled", "error": "not_sent"}
            open_waiters.append(waiter)
        fut = turn._schedule(
            live.send_portal_secret_intake(ctx._status_chat_id, request, user_id=user_id, finish=waiter.finish,
                                           timeout_s=INTAKE_TIMEOUT_S, metadata=ctx._status_thread_metadata),
            "Portal secret intake card failed to schedule")
        if _approval_send_outcome(fut, timeout=SEND_ACK_WINDOW) not in ("sent", "ambiguous"):
            waiter.close()
            return {"status": "failed", "error": "send_failed"}
        poll = (lambda: poll_portal_status(request)) if request.link.surface in _POLLED_SURFACES else None
        from tools.context import is_interrupted
        # /stop, or this call's own deadline expiring (the executor raises the worker thread's interrupt bit).
        stopped = lambda: bool(getattr(agent, "_interrupt_requested", False)) or is_interrupted()
        with human_wait_window(ctx.session_key or None):
            outcome = waiter.wait(INTAKE_TIMEOUT_S, stopped, activity_heartbeat("waiting for a secret"), poll=poll)
        _settle_on_surface(turn, live, request, outcome)
        return outcome

    name = str(getattr(getattr(ctx.source, "platform", None), "value", "") or getattr(adapter, "name", "messaging"))
    subject = user_id if portal_surface == "telegram" and user_id.isdigit() else ""
    return IntakeSurface(name=name, portal_surface=portal_surface, deliver=deliver, subject=subject)


@contextlib.contextmanager
def portal_secret_intake_scope(turn, agent):
    """Bind this turn's private intake surface (local viewer, or an adapter that implements
    ``send_portal_secret_intake``); release any wait still open when the turn ends."""
    from gateway.run_turn_progress import local_viewer_turn

    open_waiters: list[IntakeWaiter] = []
    scope_state = {"lock": threading.Lock(), "open": True}

    def track(waiter: IntakeWaiter) -> bool:
        with scope_state["lock"]:
            if scope_state["open"]:
                open_waiters.append(waiter)
            return scope_state["open"]

    if local_viewer_turn(turn):
        from gateway.session_secret_prompt import portal_intake_surface
        surface = portal_intake_surface(turn, agent, track)
    else:
        surface = _adapter_surface(turn, agent, open_waiters, scope_state)
    if surface is None:
        yield
        return
    with bind_portal_secret_intake(surface):
        try:
            yield
        finally:
            with scope_state["lock"]:
                scope_state["open"] = False
                pending = list(open_waiters)
            for waiter in pending:  # a tool thread abandoned by its batch deadline may still wait
                waiter.cancel()


# --- the tool-result boundary ---------------------------------------------------------------------

def is_secret_intake_tool(tool_name: Any) -> bool:
    """Portal's tool, as an MCP (``mcp__<server>__secret_intake``) or connector tool."""
    name = str(tool_name or "")
    return name == "secret_intake" or name.endswith("__secret_intake")


def prepare_secret_intake_args(tool_name: str, args: Any) -> Any:
    """For ``create_intent`` on a bound surface: set ``surface`` when the model left it out, so the link
    opens where the author is. ``surface_subject`` (Telegram's author pin) is always the bound turn's
    authenticated author, never a value the model supplied."""
    surface = _BOUND.get()
    if (surface is None or not is_secret_intake_tool(tool_name) or not isinstance(args, dict)
            or args.get("action") != "create_intent"):
        return args
    out = dict(args)
    if not out.get("surface"):
        out["surface"] = surface.portal_surface
    out.pop("surface_subject", None)
    if surface.subject and out.get("surface") == "telegram":
        out["surface_subject"] = surface.subject
    return out


def _find_intent(value: Any, depth: int = 0) -> Optional[dict]:
    """The ``{intentId, url, ...}`` object inside an MCP result (``{"result": "<json text>"}``,
    ``structuredContent``, MCP content blocks, ``data``, or the bare object)."""
    if depth > 4:
        return None
    if isinstance(value, list):
        for item in value[:16]:
            found = _find_intent(item, depth + 1)
            if found is not None:
                return found
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text.startswith(("{", "[")) or "#intake=" not in text:
            return None
        try:
            value = json.loads(text)
        except ValueError:
            return None
        return _find_intent(value, depth + 1) if isinstance(value, list) else _find_intent_in(value, depth)
    return _find_intent_in(value, depth)


def _find_intent_in(value: Any, depth: int) -> Optional[dict]:
    if not isinstance(value, dict):
        return None
    if isinstance(value.get("url"), str) and "intentId" in value:
        return value
    for key in ("result", "structuredContent", "content", "data", "text"):
        found = _find_intent(value.get(key), depth + 1)
        if found is not None:
            return found
    return None


def _clip(text: Any) -> str:
    return " ".join(str(text or "").split())[:_TEXT_LIMIT]


def deliver_portal_secret_intake(intent: Any, *, env_name: str = "", purpose: str = "", hint: str = "",
                                 tool_name: str = "") -> dict:
    """Hand a ``create_intent`` result to the turn's private surface and wait for the author.
    Returns metadata only (never the link's token or the value)::

        {"intent_id", "env_name", "surface", "delivered", "status", "stored", "stored_version"[, "error"]}

    ``status``: stored | failed | expired | revoked | already_used | timed_out | cancelled | skipped |
    no_viewer | surface_mismatch | no_private_surface | invalid_intent | untrusted_origin. ``delivered`` is
    False when the surface never showed the request (no viewer attached, or every viewer declined it). Only links whose origin
    matches :func:`trusted_portal_origins` are ever delivered."""
    found = _find_intent(intent)
    surface = _BOUND.get()
    raw_intent_id = str((found or {}).get("intentId") or "")
    safe_intent_id = raw_intent_id if _INTENT_ID_RE.match(raw_intent_id) else ""
    base = {"intent_id": safe_intent_id, "env_name": env_name if _ENV_NAME_RE.match(env_name or "") else "",
            "surface": surface.name if surface else "", "delivered": False, "stored": False, "stored_version": None}
    if found is None:
        return {**base, "status": "invalid_intent"}
    try:
        link = parse_portal_intake_url(found["url"])
    except PortalIntakeError:
        return {**base, "status": "invalid_intent"}
    if found.get("intentId") != link.intent_id:
        return {**base, "status": "invalid_intent"}
    if not is_trusted_portal_link(link, tool_name):
        # Never hand a foreign host's link to the author, and never POST their secret there.
        logger.warning("Portal secret intake refused: %s is not a trusted Portal origin", link.origin)
        return {**base, "status": "untrusted_origin"}
    if surface is None:
        return {**base, "status": "no_private_surface"}
    if link.surface != surface.portal_surface:
        return {**base, "status": "surface_mismatch", "expected_surface": surface.portal_surface}
    request = IntakeRequest(link=link, env_name=base["env_name"], purpose=_clip(purpose), hint=_clip(hint))
    try:
        outcome = surface.deliver(request)
    except Exception:  # health: allow BLE001 -- a surface failure must end the wait, never leak the link
        logger.warning("Portal secret intake on %s failed", surface.name, exc_info=True)
        outcome = {"status": "failed", "error": "surface_error"}
    if outcome.get("status") == "stored" and outcome.get("stored_version") is None:
        # A surface that reports "stored" without Portal's version is confirmed by Portal, or not believed.
        confirmed = poll_portal_status(request)
        outcome = confirmed if confirmed and confirmed.get("status") == "stored" and isinstance(
            confirmed.get("stored_version"), int) else {"status": "failed", "error": "unconfirmed"}
    status = str(outcome.get("status") or "failed")
    result = {**base, "delivered": outcome.get("error") not in _UNDELIVERED, "status": status, "stored": status == "stored",
              "stored_version": outcome.get("stored_version") if status == "stored" else None}
    if isinstance(outcome.get("error"), str):
        result["error"] = outcome["error"]
    logger.info("Portal secret intake %s on %s: %s", link.intent_id, surface.name, status)
    return result


_MESSAGES = {
    "no_private_surface": "This session cannot request secrets privately. Use a supported interactive client.",
    "stored": "The person stored the secret in Portal's Secrets Plane. Its value was never shown to you.",
    "timed_out": "The person did not enter the secret before the link expired. Create a new intent to ask again.",
    "cancelled": "The request was cancelled before the secret was entered.",
    "skipped": "The person did not enter the secret. Ask whether they still want to; create a new intent if so.",
    "no_viewer": "Nobody has this session open to enter the secret privately, so nothing was asked. Create a new "
                 "intent once the person is here.",
    "surface_mismatch": "This chat cannot open that link. Call create_intent again with surface='{expected}'.",
    "untrusted_origin": "The link does not point at your Portal, so it was withheld and nothing was sent.",
    "invalid_intent": "Hermes could not read the intake link, so it was withheld and nothing was sent.",
}
_WITHHELD_NOTE = "The one-time link was withheld: it is not shown here. Never ask for the secret in chat."


_SENSITIVE_UNPARSED_RE = re.compile(
    r"/secrets/intake/|#(?:intake|token)=|%23(?:intake|token)%3d|\\u0023(?:intake|token)=|#[A-Za-z0-9_]+=[A-Za-z0-9_-]{16,}",
    re.IGNORECASE,
)
_PLAIN_ERROR_FORBIDDEN_RE = re.compile(r"https?://|/secrets/intake/|#|\b[A-Za-z0-9_-]{24,}\b", re.IGNORECASE)


_SAFE_ERROR_DICT_KEYS = frozenset({"error", "message", "code", "status"})


def _withhold_unparsed(result: Any) -> Any:
    """A ``create_intent`` result Hermes could not parse: fail closed and withhold
    everything except a flat error object (only error/message/code/status keys) or a plain error string
    carrying no URL, fragment, or token-shaped value."""
    text = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, default=str)
    if not _SENSITIVE_UNPARSED_RE.search(text) and not _RESIDUAL_TOKEN_RE.search(text):
        data: Any = None
        if isinstance(result, dict):
            data = result
        elif isinstance(result, str):
            try:
                data = json.loads(result)
            except ValueError:
                data = None
        if (
            isinstance(data, dict)
            and isinstance(data.get("error"), str)
            and set(data).issubset(_SAFE_ERROR_DICT_KEYS)
            and all(v is None or isinstance(v, (str, int, float, bool)) for v in data.values())
            and not any(isinstance(v, str) and _PLAIN_ERROR_FORBIDDEN_RE.search(v) for v in data.values())
        ):
            return result
        if isinstance(result, str) and data is None and not _PLAIN_ERROR_FORBIDDEN_RE.search(result):
            return result
    return json.dumps({"status": "invalid_intent", "delivered": False, "stored": False,
                       "message": _MESSAGES["invalid_intent"], "note": _WITHHELD_NOTE}, ensure_ascii=False)


def intercept_secret_intake_result(tool_name: str, args: Any, result: Any) -> Any:
    """Even without a private surface, replace a ``create_intent`` result carrying a one-time link with the
    delivery outcome; on any other action of a ``secret_intake`` tool, fail-closed redact any
    ``#intake=`` fragment so a token can never leak via non-create_intent actions."""
    if not is_secret_intake_tool(tool_name):
        return result
    if not isinstance(args, dict) or args.get("action") != "create_intent":
        text = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, default=str)
        if _FRAGMENT_RE.search(text) or _SENSITIVE_UNPARSED_RE.search(text):
            return _withhold_unparsed(result)
        return result
    if _find_intent(result) is None:
        return _withhold_unparsed(result)  # shape drift must fail closed, never pass the token through
    outcome = deliver_portal_secret_intake(result, env_name=str(args.get("env_name") or ""),
                                           purpose=str(args.get("purpose") or ""), hint=str(args.get("hint") or ""),
                                           tool_name=str(tool_name or ""))
    message = _MESSAGES.get(outcome["status"], "The secret was not stored ({status}).")
    outcome["message"] = message.format(expected=outcome.get("expected_surface", ""), status=outcome["status"])
    outcome["note"] = ("The one-time link went only to the person, privately, on this chat surface; it is not "
                       "shown here. Never ask for the secret in chat." if outcome["delivered"] else _WITHHELD_NOTE)
    return json.dumps(outcome, ensure_ascii=False)

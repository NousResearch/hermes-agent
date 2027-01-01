"""MCP OAuth interactive flows: browser PKCE callback server, CIMD, device code, and dashboard flow."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import importlib.util as _importlib_util
import logging
import math
import os
import re
import secrets
import select
import socket
import sys
import threading
import time
import webbrowser
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial, partialmethod
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generator
from urllib.parse import parse_qs, urlparse

from hermes_cli.auth_device_flow import LoopbackHTTPServer
from hermes_cli.oauth_callback_page import render_oauth_callback_page, send_callback_html
from tools.mcp.auth.storage import (
    _OAUTH_AVAILABLE,
    HermesTokenStorage,
    _cached_client_info,
    _cached_redirect,
    _get_token_dir,
    _model_json,
    _read_json,
    _remaining_seconds,
    _safe_filename,
    _sdk_class,
    _write_json,
    acquire_refresh_fence,
    release_refresh_fence,
    remove_oauth_tokens,
)

if TYPE_CHECKING:
    from mcp.shared.auth import OAuthClientInformationFull, OAuthClientMetadata, OAuthMetadata, OAuthToken

logger = logging.getLogger(__name__)


DEVICE_GRANT = "urn:ietf:params:oauth:grant-type:device_code"


@contextmanager
def contextvar_set(var: contextvars.ContextVar, value) -> Generator[None, None, None]:
    token = var.set(value)
    try:
        yield
    finally:
        var.reset(token)


def exception_message(exc: BaseException) -> str:
    return str(exc) or type(exc).__name__


@dataclass
class DashboardOAuthFlow:
    flow_id: str
    server_name: str
    hermes_home: str
    redirect_uri: str
    reconnect_live: bool = False
    persist_config: bool = True
    created_at: float = field(default_factory=time.time)
    status: str = "starting"
    authorization_url: str | None = None
    error: str | None = None
    tools: list[dict] = field(default_factory=list)
    discovery_error: str = ""
    cancelled: bool = field(default=False, init=False)
    expected_state: str | None = field(default=None, init=False)
    inherited_backup: Any = field(default=None, init=False)
    _callback: tuple[str, str | None, str | None] | None = field(default=None, init=False, repr=False)
    _callback_error: str | None = field(default=None, init=False, repr=False)
    _authorization_ready: threading.Event = field(default_factory=threading.Event, init=False, repr=False)
    _callback_ready: threading.Event = field(default_factory=threading.Event, init=False, repr=False)
    _worker_done: threading.Event = field(default_factory=threading.Event, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    async def publish_authorization_url(self, url: str) -> None:
        state = parse_qs(urlparse(url).query).get("state", [None])[0]
        if not state:
            raise ValueError("OAuth authorization URL did not include state")
        with self._lock:
            if self.cancelled:
                raise RuntimeError("OAuth flow already ended: cancelled by user")
            if self.status in {"approved", "error"}:
                self._reopen_ended_attempt()
            self.expected_state = state
            self.authorization_url = url
            self.status = "authorization_required"
            self._authorization_ready.set()

    def _reopen_ended_attempt(self) -> None:
        logger.info(
            "MCP OAuth: dashboard flow %s for '%s' ended (%s); re-minting for the next attempt",
            self.flow_id,
            self.server_name,
            self.status,
        )
        self.authorization_url = None
        self.expected_state = None
        self._callback = None
        self._callback_error = None
        self._callback_ready.clear()
        self.error = None
        self.status = "starting"

    async def wait_for_authorization_url(self, timeout: float = 30.0) -> str:
        if not await asyncio.to_thread(self._authorization_ready.wait, timeout):
            raise TimeoutError("Timed out waiting for MCP authorization URL")
        if not self.authorization_url:
            raise RuntimeError(self.error or "MCP OAuth flow ended before authorization")
        return self.authorization_url

    def state_matches(self, state: str | None) -> bool:
        """Timing-safe check of a callback's ``state``. Compared as bytes: ``compare_digest`` raises
        on a non-ASCII str, and the callback URL is reachable without signing in."""
        return self.expected_state is not None and state is not None and secrets.compare_digest(
            self.expected_state.encode("utf-8", "surrogatepass"), state.encode("utf-8", "surrogatepass"))

    def deliver_callback(
        self, *, code: str | None, state: str | None, error: str | None, iss: str | None = None
    ) -> None:
        with self._lock:
            if self._callback_ready.is_set():
                raise ValueError("OAuth callback already received")
            if not self.state_matches(state):
                raise ValueError("OAuth callback state mismatch")
            if error:
                self._callback_error = error
            elif code:
                self._callback = (code, state, iss)
            else:
                self._callback_error = "OAuth callback did not include code or error"
            self._callback_ready.set()

    async def wait_for_callback(self, timeout: float = 300.0) -> tuple[str, str | None, str | None]:
        if not await asyncio.to_thread(self._callback_ready.wait, timeout):
            raise TimeoutError("Timed out waiting for MCP OAuth callback")
        if self._callback_error:
            # A refusal is final. A cancelled attempt keeps its receiver up a little longer, so a browser
            # that finishes afterwards still gets the "link rejected" page.
            failed = RuntimeError if self.cancelled else OAuthNonInteractiveError
            raise failed(f"OAuth authorization failed: {self._callback_error}")
        if self._callback is None:
            raise RuntimeError(
                f"MCP OAuth flow for '{self.server_name}' ended without an authorization code "
                f"(status={self.status}, error={self.error!r})"
            )
        return self._callback

    def mark_approved(self) -> None:
        with self._lock:
            if self.status == "error":
                raise RuntimeError("OAuth flow already ended")
            self.status = "approved"
            self.error = None

    def mark_error(self, error: str, *, cancelled: bool = False) -> None:
        with self._lock:
            self.cancelled = self.cancelled or cancelled
            if self.status in {"approved", "error"}:
                return
            self.status = "error"
            self.error = error or "MCP OAuth flow failed before the callback was received (empty error message)"
            if self._callback is None and self._callback_error is None:
                self._callback_error = self.error
            self._authorization_ready.set()
            self._callback_ready.set()

    def snapshot(self) -> dict:
        with self._lock:
            snap = {
                "flow_id": self.flow_id,
                "server_name": self.server_name,
                "status": self.status,
                "authorization_url": self.authorization_url,
                "error": self.error,
            }
            if self.discovery_error:
                snap["discovery_error"] = self.discovery_error
            return snap

    def mark_worker_done(self) -> None:
        self._worker_done.set()

    @property
    def worker_done(self) -> bool:
        return self._worker_done.is_set()


_current_dashboard_flow: contextvars.ContextVar[DashboardOAuthFlow | None] = contextvars.ContextVar(
    "mcp_dashboard_oauth_flow", default=None
)


def dashboard_oauth_flow(flow: DashboardOAuthFlow):
    return contextvar_set(_current_dashboard_flow, flow)


def get_dashboard_oauth_flow() -> DashboardOAuthFlow | None:
    return _current_dashboard_flow.get()


try:
    from pydantic import AnyUrl
except ImportError:
    AnyUrl = None


class OAuthNonInteractiveError(RuntimeError):
    """Raised when OAuth requires browser interaction in a non-interactive env."""


# Marks the request that trades the one-time code for a token (httpx request extension).
CODE_EXCHANGE = "hermes_code_exchange"


def lost_code_exchange(root: BaseException) -> OAuthNonInteractiveError | None:
    """The final error for a connection that ended in *root* while it traded the code for a token, else None.
    A plain network error is retried, and here that opened a second sign-in page: the code is used up, and the
    first page's callback port was still taken (#73997)."""
    from tools.mcp.connection import sdk_httpx  # health: allow PLC0415 -- keep mcp SDK lazy on startup
    httpx = sdk_httpx()
    if httpx is None or not isinstance(root, httpx.TransportError):
        return None
    try:
        request = root.request
    except RuntimeError:  # raised outside a request
        return None
    if not request.extensions.get(CODE_EXCHANGE):
        return None
    timeout = (request.extensions.get("timeout") or {}).get("read")
    reason = (f"did not answer within {timeout:.0f} seconds" if isinstance(root, httpx.ReadTimeout) and timeout
              else f"dropped the last step ({exception_message(root)})")
    return OAuthNonInteractiveError(
        f"You approved the sign-in, but the sign-in server {request.url.scheme}://{request.url.netloc.decode()} {reason}, "
        "so it did not finish. Sign in again; if it keeps happening, that server is slow or down.")


# Interactivity gates for OAuth stdin prompts. ContextVars, NOT threading.local: background
# discovery sets them on its own thread while connect+OAuth runs on the `mcp-event-loop` thread
# via run_coroutine_threadsafe, which copies the calling context into the coroutine. `forced`
# pushes _is_interactive() past the TTY check for GUI-driven flows (dashboard/desktop REST; the
# paste fallback degrades harmlessly to EOF). Suppression wins — background discovery must never
# start a browser flow.
_oauth_interactive_enabled = contextvars.ContextVar("_oauth_interactive_enabled", default=True)
_oauth_interactive_forced = contextvars.ContextVar("_oauth_interactive_forced", default=False)

_SKIP_TOKENS = frozenset({"skip", "cancel", "s", "n", "no", "q", "quit"})
_USER_SKIPPED_SENTINEL = "__hermes_user_skipped__"


_reserved_sockets: dict[int, socket.socket] = {}
_MAX_RESERVED_SOCKETS = 8


def _bind_reserved(port: int, *, reuse: bool = False) -> int | None:
    """Bind ``127.0.0.1:port`` (0 = ephemeral) and park it until the waiter adopts it; None if taken.
    The cap evicts ephemeral parks only: losing a pinned CIMD port (the only ones the published
    document declares) mid-flow would reopen the race. *reuse* is for a port that listens at once: a parked
    one must refuse a sibling, but a repeat sign-in must get past the last one's TIME_WAIT."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    if reuse:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind(("127.0.0.1", port))
    except OSError:
        sock.close()
        if port:
            return None
        raise
    bound = sock.getsockname()[1]
    while len(_reserved_sockets) >= _MAX_RESERVED_SOCKETS:
        stale_port = next((p for p in _reserved_sockets if p not in _CIMD_PORTS), None)
        if stale_port is None:
            break
        with contextlib.suppress(OSError):
            _reserved_sockets.pop(stale_port).close()
    _reserved_sockets[bound] = sock
    return bound


def _reserve_callback_port() -> int:
    """Pick an ephemeral callback port and keep its socket bound (parked)."""
    port = _bind_reserved(0)
    if port is None:
        raise OSError("failed to bind an ephemeral OAuth callback port")
    return port

def _listen_before_redirect(port: int) -> None:
    """Accept connections on the callback port before the user sees the authorization URL. A provider that
    needs no click redirects at once, and the waiter only starts listening after the browser call returned.
    Early callbacks queue on the socket the waiter adopts. A port already taken is reported by the waiter."""
    if port and (port in _reserved_sockets or _bind_reserved(port, reuse=True) is not None):
        _reserved_sockets[port].listen()


def _stdin_is_console() -> bool:
    """A human can type on stdin. ``isatty()`` alone is wrong on Windows: the CRT reports True for
    a DEVNULL / detached / CREATE_NO_WINDOW stdin (the gateway's), so a background process looked
    interactive and launched browser OAuth flows nobody could finish. Confirm with the console API
    there: ``GetConsoleMode`` fails on anything that is not a real console handle."""
    try:
        if not sys.stdin.isatty():
            return False
    except (AttributeError, ValueError):
        return False
    if os.name != "nt":
        return True
    try:
        import ctypes
        import msvcrt
        handle = msvcrt.get_osfhandle(sys.stdin.fileno())
        mode = ctypes.c_ulong()
        return bool(ctypes.windll.kernel32.GetConsoleMode(ctypes.c_void_p(handle), ctypes.byref(mode)))
    except Exception:
        return False


def _is_interactive() -> bool:
    """True if we can reasonably expect to interact with a user."""
    if not _oauth_interactive_enabled.get():
        return False
    if _oauth_interactive_forced.get():
        return True
    return _stdin_is_console()


def _raise_if_non_interactive(lead: str) -> None:
    """Raise ``OAuthNonInteractiveError`` unless interactive; *lead* is the boundary-specific first sentence.

    ``lead`` is the boundary-specific first sentence; this helper appends the shared, actionable ``hermes
    mcp login`` next-step so the guidance wording lives in one place across every non-interactive OAuth
    boundary (#57836).
    """
    if not _is_interactive():
        raise OAuthNonInteractiveError(
            f"{lead} Run `hermes mcp login <server>` interactively to (re)authorize, then restart or reload the gateway."
        )


def force_interactive_oauth():
    """Treat the context as interactive despite no TTY (GUI-driven auth: the user IS present, just not
    on stdin). Crosses the MCP event-loop thread like ``suppress_interactive_oauth``.

    Opens the browser + localhost callback flow that the TTY heuristic would otherwise refuse. Same
    ContextVar propagation story as suppress_interactive_oauth() (#35927).
    """
    return contextvar_set(_oauth_interactive_forced, True)


def suppress_interactive_oauth():
    """Disable stdin-based OAuth prompts for the current context; ContextVar-based so a
    background-discovery thread's suppression reaches the coroutine on the MCP event-loop thread.

    Uses a ContextVar so the suppression propagates from a background-discovery thread onto the coroutine
    scheduled (via run_coroutine_threadsafe) on the dedicated MCP event-loop thread — where the OAuth
    callback actually runs (#35927). A threading.local would not cross that thread boundary.
    """
    return contextvar_set(_oauth_interactive_enabled, False)


def _can_open_browser() -> bool:
    """True if opening a browser is likely to work."""
    if os.environ.get("SSH_CLIENT") or os.environ.get("SSH_TTY"):
        return False
    if os.name == "nt" or (hasattr(os, "uname") and os.uname().sysname == "Darwin"):
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))

def _authorization_code_result(code: str, state: str | None, iss: str | None = None):
    """Redirect parameters in the shape the installed SDK expects: mcp 2.0's ``callback_handler``
    returns an ``AuthorizationCodeResult`` (the SDK reads ``.state``/``.iss`` off it); older SDKs take a tuple."""
    try:
        from mcp.shared.auth import AuthorizationCodeResult
    except ImportError:  # mcp < 2.0
        return code, state
    return AuthorizationCodeResult(code=code, state=state, iss=iss)


def _parse_redirect_query(query: str) -> dict[str, Any]:
    """code/state/error/iss from a redirect query string. ``iss`` (RFC 9207 issuer) is kept: mcp 2.0
    rejects a response omitting it when the server advertised ``authorization_response_iss_parameter_supported``."""
    params = parse_qs(query)
    return {k: params.get(k, [None])[0] for k in ("code", "state", "error", "iss")}


def _result_taken(result: dict) -> bool:
    return result.get("auth_code") is not None or result.get("error") is not None


def _claim_result(result: dict, lock: threading.Lock, **values: Any) -> bool:
    """Write *values* unless a terminal result is already there; True when this caller won. Atomic under
    *lock*: callbacks are served on concurrent threads and race the paste reader."""
    with lock:
        if _result_taken(result):
            return False
        result.update(values)
        return True


def _state_mismatch(expected: str | None, got: str | None) -> bool:
    """True when this flow knows its ``state`` and *got* is not it. Applies to error-shaped callbacks
    too: a stray ``?error=x`` with a foreign state must not end the login. Bytes compare, so a
    non-ASCII value misses instead of raising (``compare_digest`` on str refuses non-ASCII)."""
    if expected is None:
        return False
    return got is None or not secrets.compare_digest(expected.encode(), got.encode())


class _OAuthCallbackHandler(BaseHTTPRequestHandler):
    result_lock: threading.Lock


def _make_callback_handler(expected_state: str | None = None) -> tuple[type[_OAuthCallbackHandler], dict]:
    """Fresh ``(HandlerClass, result_dict)`` per flow so concurrent flows don't stomp on each other. The
    flow's writers share ``HandlerClass.result_lock``. With *expected_state*, a callback carrying any
    other state answers 400 and leaves the one-shot result unclaimed, so a stray or forged redirect
    cannot end the login before the real one arrives."""
    result: dict[str, Any] = {"auth_code": None, "state": None, "error": None, "iss": None}

    class _Handler(_OAuthCallbackHandler):
        result_lock = threading.Lock()
        timeout = 60

        def do_GET(self) -> None:
            parsed = _parse_redirect_query(urlparse(self.path).query)
            status = 200
            if not parsed["code"] and not parsed["error"]:
                # Browsers follow the real /callback with queryless fetches (/favicon.ico); an unconditional
                # update here wrote four Nones over the code before the 500 ms waiter poll saw it (#116278).
                status = 404
                body = render_oauth_callback_page(
                    heading="Not found.",
                    subtitle="Return to Hermes Agent to continue.",
                    status="error",
                )
            elif _state_mismatch(expected_state, parsed["state"]):
                status = 400
                body = render_oauth_callback_page(
                    heading="This sign-in link is for a different or expired login.",
                    subtitle="Return to Hermes Agent and finish the sign-in it is waiting for.",
                    status="error",
                )
            elif not _claim_result(result, self.result_lock, auth_code=parsed["code"], state=parsed["state"],
                                   error=parsed["error"], iss=parsed["iss"]):
                body = render_oauth_callback_page(
                    heading="Authorization already received.",
                    subtitle="You can close this tab and return to Hermes Agent.",
                    status="success",
                )
            elif parsed["code"]:
                body = render_oauth_callback_page(
                    heading="Authorization received.",
                    subtitle="You can close this tab and return to Hermes Agent.",
                    status="success",
                )
            else:
                err_code = parsed["error"] or "unknown"
                canceled = err_code == "access_denied"
                body = render_oauth_callback_page(
                    heading="Sign-in canceled." if canceled else "Authorization failed.",
                    subtitle=(
                        "You can close this tab and try again from Hermes Agent."
                        if canceled
                        else f"Error: {err_code}. Return to Hermes Agent to try again."
                    ),
                    status="canceled" if canceled else "error",
                )
            send_callback_html(self, body, status=status)

        def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
            logger.debug("OAuth callback: %s %s", self.command, urlparse(self.path).path)

        def log_message(self, format: str, *args: Any) -> None:
            logger.debug("OAuth callback: %s", format % args)

    return _Handler, result


# Paste readers still waiting on stdin, each with the event that ends it (``release_stdin``).
_paste_readers: dict[threading.Thread, threading.Event] = {}


def _stdin_ready(timeout: float) -> bool:
    """True when a line can be read without blocking. True too where that cannot be polled (a Windows pipe,
    a replaced ``sys.stdin``): the read then blocks, as a plain ``readline()`` does."""
    if os.name == "nt":
        if not _stdin_is_console():
            return True
        import msvcrt  # health: allow PLC0415 -- exists on Windows only
        if msvcrt.kbhit():
            return True
        time.sleep(timeout)
        return False
    try:
        return bool(select.select([sys.stdin], [], [], timeout)[0])
    except (OSError, TypeError, ValueError):
        return True


def release_stdin() -> None:
    """Take stdin back from finished sign-ins. A paste reader left in ``readline()`` would swallow the next
    line typed, which is the answer to whatever the caller asks next."""
    while _paste_readers:
        reader, stop = _paste_readers.popitem()
        stop.set()
        reader.join(timeout=2.0)


def _paste_callback_reader(result: dict, lock: threading.Lock | None = None, stop: threading.Event | None = None,
                           expected_state: str | None = None) -> None:
    """Read stdin lines as an OAuth redirect (full URL, bare query, or a ``_SKIP_TOKENS`` word that
    exits without auth) into *result*. Parse failures, EOF and interrupts are swallowed — best-effort
    fallback racing the HTTP listener, which stays primary. *lock* is the flow's handler ``result_lock``;
    *stop* ends the wait once the flow is over. When *expected_state* is known (this flow's authorization
    URL), a pasted callback of another login is refused and the reader keeps waiting for the matching
    one instead of claiming success (#134964)."""
    lock, stop = lock or threading.Lock(), stop or threading.Event()
    while True:
        try:
            while not _stdin_ready(0.1) and not stop.is_set():
                pass
            if stop.is_set():
                return
            line = sys.stdin.readline()
        except (KeyboardInterrupt, OSError, ValueError):
            return
        line = (line or "").strip()
        if not line or _result_taken(result):
            return
        if line.lower() in _SKIP_TOKENS:
            if not _claim_result(result, lock, error=_USER_SKIPPED_SENTINEL):
                return
            print(
                "  OAuth skipped. Run `hermes mcp login <server>` later to authenticate, "
                "or set ``enabled: false`` on that server in config.yaml to disable persistently.",
                file=sys.stderr)
            return
        query = line.split("?", 1)[1] if "?" in line else line
        try:
            parsed = _parse_redirect_query(query.removeprefix("?"))
        except (ValueError, TypeError):
            print("  Could not parse pasted input as an OAuth redirect — ignoring.", file=sys.stderr)
            continue
        if not parsed["code"] and not parsed["error"]:
            print("  Pasted input did not contain ``code=`` or ``error=`` — ignoring.", file=sys.stderr)
            continue
        if _state_mismatch(expected_state, parsed["state"]):
            print("  This redirect belongs to a different or expired login, so it was ignored. "
                  "Paste the one from the sign-in page opened above.", file=sys.stderr)
            continue
        if not _claim_result(result, lock, auth_code=parsed["code"], state=parsed["state"], error=parsed["error"],
                             iss=parsed["iss"]):
            return
        if parsed["code"]:
            print("  Got authorization code from paste — completing flow.", file=sys.stderr)
        return


_SSH_HINT_PROXY = (
    "  Remote session detected. After you authorize, the provider redirects to\n"
    "    {redirect_uri}\n"
    "  which forwards to the callback listener on this machine — no SSH tunnel needed.\n")
_SSH_HINT_LOOPBACK = (
    "  Remote session detected. After you authorize, the provider redirects to\n"
    "    http://{host}:{port}/callback\n"
    "  which only the listener on THIS machine can receive. Two options:\n"
    "\n"
    "    1. Easiest — when your browser shows a connection error after\n"
    "       authorizing, copy the full URL from the address bar and paste\n"
    "       it at the prompt below. The pasted ``code=...&state=...`` is\n"
    "       enough to complete the flow.\n"
    "\n"
    "    2. Or forward the port first in a separate terminal:\n"
    "         ssh -N -L {port}:127.0.0.1:{port} <user>@<this-host>\n"
    "       then open the URL above and let it redirect normally.\n"
    "\n"
    "  See: https://hermes-agent.nousresearch.com/docs/guides/oauth-over-ssh\n")


def _announce_authorization_url(
    authorization_url: str, port: int, redirect_uri: str | None, redirect_host: str | None = None,
) -> None:
    """Print the URL (always, as the fallback) and open the browser when possible."""
    print(f"\n  MCP OAuth: authorization required.\n  Open this URL in your browser:\n\n    {authorization_url}\n", file=sys.stderr)
    if os.getenv("SSH_CLIENT") or os.getenv("SSH_TTY"):
        if redirect_uri:
            print(_SSH_HINT_PROXY.format(redirect_uri=redirect_uri), file=sys.stderr)
        elif port:
            print(_SSH_HINT_LOOPBACK.format(host=redirect_host or "127.0.0.1", port=port), file=sys.stderr)
    if not _can_open_browser():
        note = "Headless environment detected — open the URL manually."
    else:
        opened = False
        with contextlib.suppress(Exception):
            opened = webbrowser.open(authorization_url)
        note = "Browser opened automatically." if opened else "Could not open browser — please open the URL manually."
    print(f"  ({note})\n", file=sys.stderr)


def _make_redirect_handler(port: int, redirect_uri: str | None = None, redirect_host: str | None = None,
                           state_sink: dict | None = None):
    """Redirect handler closing over this flow's port (a closure keeps concurrent flows isolated).
    ``redirect_uri`` is a configured proxy callback (None for loopback) and only tailors the hint;
    ``redirect_host`` is the loopback hostname the provider will actually redirect to (see
    :func:`_resolve_redirect_uri`).

    Using a closure instead of a module-level port avoids cross-server state pollution
    when multiple MCP servers run OAuth concurrently (fixes #44588). ``state_sink``, shared with the
    callback waiter, receives this flow's ``state`` from the authorization URL (#134964).
    """
    async def _redirect_handler(authorization_url: str) -> None:
        query = urlparse(authorization_url).query
        if state_sink is not None:
            state_sink["expected"] = _parse_redirect_query(query)["state"]
        dashboard_flow = get_dashboard_oauth_flow()
        if dashboard_flow is not None:
            _listen_before_redirect(port)
            await dashboard_flow.publish_authorization_url(authorization_url)
            return
        _raise_if_non_interactive(
            "MCP OAuth requires browser authorization but no interactive session is available (non-interactive/background context)."
        )
        _listen_before_redirect(port)
        # Registration may have moved the callback to localhost since this handler was made.
        host = urlparse(parse_qs(query).get("redirect_uri", [""])[0]).hostname or redirect_host
        _announce_authorization_url(authorization_url, port, redirect_uri, host)

    return _redirect_handler


def _start_callback_server(port: int, handler_cls: type) -> HTTPServer:
    """Bind the callback listener on *port*, adopting a parked reserved socket (closes the select→bind
    TOCTOU window). ``allow_reuse_address`` is set BEFORE binding (a no-op afterwards) so a lingering
    TIME_WAIT socket from a previous flow cannot block the next."""
    try:
        server = LoopbackHTTPServer(("127.0.0.1", port), handler_cls, bind_and_activate=False)
        reserved = _reserved_sockets.pop(port, None)
        if reserved is not None:
            server.socket.close()
            server.socket, server.server_address = reserved, reserved.getsockname()
        else:
            server.allow_reuse_address = True
            server.server_bind()
        server.server_activate()
    except OSError as exc:
        raise OAuthNonInteractiveError(
            f"OAuth callback port {port} is already in use ({exc}). Close any other in-progress login, "
            "or set a free `oauth.redirect_port` in the server config, then retry."
        ) from exc
    return server


def _callback_outcome(result: dict, cimd_url: str | None):
    """Turn a filled/empty result dict into the SDK's callback value, or raise."""
    if result["error"] == _USER_SKIPPED_SENTINEL:
        raise OAuthNonInteractiveError("user_skipped")
    if result["error"]:
        # The user's or provider's answer, so final: any other type is retried with a second URL to open.
        raise OAuthNonInteractiveError(f"OAuth authorization failed: {result['error']}")
    if result["auth_code"] is None:
        hint = (
            " If the browser showed an invalid-client error instead of an approval prompt, the authorization "
            f"server rejected Hermes' Client ID Metadata Document ({cimd_url}); set ``cimd: false`` under that "
            "server's ``oauth:`` block in config.yaml to authorize via dynamic client registration instead."
        ) if cimd_url else ""
        raise OAuthNonInteractiveError(
            "OAuth callback timed out — no authorization code received. Ensure you completed the browser authorization flow." + hint
        )
    return _authorization_code_result(result["auth_code"], result["state"], result.get("iss"))


async def _close_callback_server(server: HTTPServer) -> None:
    """``shutdown()`` then ``server_close()`` on a dedicated thread (off the shared MCP event loop), awaited
    to the end even when cancelled: a cancel that skipped ``server_close()`` left the port bound and the
    retry died with EADDRINUSE (#113771). A cancellation that arrives meanwhile is re-raised afterwards.
    Not ``asyncio.to_thread``: that is a task of its own, which ``asyncio.run`` teardown cancels while it
    still waits for an executor slot, so the listener was never closed."""
    loop = asyncio.get_running_loop()
    closed = loop.create_future()

    def settle() -> None:
        if not closed.done():
            closed.set_result(None)

    def close() -> None:
        try:
            try:
                server.shutdown()
            finally:
                server.server_close()
        except Exception:
            logger.debug("OAuth callback listener cleanup failed", exc_info=True)
        finally:
            try:
                loop.call_soon_threadsafe(settle)
            except RuntimeError:
                pass

    threading.Thread(target=close, daemon=True, name="mcp-oauth-cb-close").start()
    cancelled: asyncio.CancelledError | None = None
    while not closed.done():
        try:
            await asyncio.shield(closed)
        except asyncio.CancelledError as exc:
            cancelled = exc
    if cancelled is not None:
        raise cancelled


def _make_callback_waiter(port: int, cimd_url: str | None = None, timeout: float = 300.0,
                          expected_state: dict | None = None):
    """Callback waiter bound to one flow's port. ``timeout`` is where ``oauth.timeout`` applies (mcp 2.0
    dropped the provider's own). ``cimd_url`` only tailors the timeout message: a server refusing the
    document aborts at the authorization endpoint, so no redirect arrives and a bare "timed out" would
    hide the cause. Raises ``OAuthNonInteractiveError`` on timeout or when non-interactive.

    Closing over the port keeps concurrent OAuth flows isolated: flow A's waiter listens on flow A's port
    even when flow B's ``_configure_callback_port`` runs afterwards (#34260, the callback-side sibling of
    the #44588 redirect-handler fix).
    """
    async def _wait():
        dashboard_flow = get_dashboard_oauth_flow()
        if dashboard_flow is not None and not port:
            return _authorization_code_result(*await dashboard_flow.wait_for_callback())
        _raise_if_non_interactive(
            "OAuth callback requires an interactive session but none is available (non-interactive/background "
            "context); skipping browser authorization without binding a callback listener.")
        flow_state = expected_state.get("expected") if expected_state else None
        handler_cls, result = _make_callback_handler(flow_state)
        server = _start_callback_server(port, handler_cls)
        # serve_forever/shutdown, not a bare handle_request thread: a thread parked in handle_request's
        # select() keeps the listening socket alive past server_close() (the kernel holds the file for
        # the duration of the poll), so a cancelled flow — e.g. the handshake timeout firing mid-login —
        # left the port bound and the retry on the same pinned/cached port died with EADDRINUSE (#113771).
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.25}, daemon=True).start()
        paste_done = threading.Event()
        if _is_interactive() and dashboard_flow is None:
            print(
                "\n  Or paste the redirect URL here (or the ``?code=...&state=...`` portion) and press Enter. "
                "Type ``skip`` + Enter to continue without this server:",
                file=sys.stderr, flush=True)
            reader = threading.Thread(
                target=_paste_callback_reader, args=(result, handler_cls.result_lock, paste_done, flow_state), daemon=True)
            _paste_readers[reader] = paste_done
            reader.start()
        elapsed = 0.0
        try:
            while elapsed < timeout and not _result_taken(result):
                await asyncio.sleep(0.5)
                elapsed += 0.5
        finally:
            paste_done.set()
            await _close_callback_server(server)
        return _callback_outcome(result, cimd_url)

    return _wait

_CIMD_CLIENT_METADATA_URL = "https://hermesagent.com/oauth/client-metadata.json"
# Loopback ports/hosts declared in that document (hermes-portal apps/marketing/public/oauth/client-metadata.json;
# exact match, so no ephemeral port under CIMD); below Linux's 32768 ephemeral floor.
_CIMD_PORTS = (27890, 27891, 27892, 27893, 27894)
_CIMD_REDIRECT_HOSTS = frozenset({"127.0.0.1", "localhost"})


def _is_valid_cimd_url(url: str) -> bool:
    """True when *url* is usable as a CIMD client_id on the installed SDK (ImportError = SDK predates
    CIMD → DCR only). The SDK checks only https + non-root path; userinfo, fragments and dot segments
    are rejected here because they fail mid-browser-flow as an opaque invalid-client page."""
    try:
        from mcp.client.auth.utils import is_valid_client_metadata_url
        if not is_valid_client_metadata_url(url):
            return False
        parsed = urlparse(url)
        has_userinfo = bool(parsed.username or parsed.password)  # netloc parse can raise
    except (ImportError, ValueError):
        return False
    return not (has_userinfo or parsed.fragment or any(seg in {".", ".."} for seg in parsed.path.split("/")))


_assigned_cimd_ports: list[int] = []


def _pick_cimd_port() -> int | None:
    """Reserve a pinned CIMD callback port, or None when none is usable. Holding the bound socket makes
    contention cooperative: a sibling finds the bind refused and moves down the range. Once every pinned
    port belongs to this process the range wraps rather than falling back to DCR — a reused port only
    bites if both servers authorize at the same moment (reported by the waiter); DCR may be unsupported entirely.

    Holding the bound socket until ``_wait_for_callback`` adopts it does the same job here as
    ``_reserve_callback_port`` does for ephemeral ports (#22161): a fixed port is just as stealable in the
    minutes between selection and the browser redirect arriving.
    """
    for port in _CIMD_PORTS:
        if port not in _assigned_cimd_ports and _bind_reserved(port) is not None:
            _assigned_cimd_ports.append(port)
            return port
    return _assigned_cimd_ports[0] if _assigned_cimd_ports else None


def _server_declined_cimd(storage: HermesTokenStorage | None) -> bool:
    """True when cached metadata shows this server doesn't advertise CIMD. The SDK decides CIMD vs DCR
    in its 401 branch — after Hermes must fix the redirect URI — so cached metadata closes the gap;
    only a genuinely unknown server pays the optimistic pin."""
    try:
        metadata = storage.load_oauth_metadata() if storage is not None else None
    except (AttributeError, TypeError, ValueError):
        return False
    return metadata is not None and getattr(metadata, "client_id_metadata_document_supported", None) is not True


def _maybe_use_cimd(cfg: dict, storage: HermesTokenStorage | None = None) -> tuple[str, int] | None:
    """``(client_id URL, pinned callback port)``, or None to use DCR. Each ineligibility case means the
    redirect URI is not one the document declares, the client identity is already settled, or the
    server is known not to want a document — a metadata URL would be rejected."""
    url = cfg.get("client_metadata_url") or _CIMD_CLIENT_METADATA_URL
    ineligible = (
        cfg.get("cimd") is False
        or not _is_valid_cimd_url(url)
        or cfg.get("client_id") or cfg.get("client_secret")
        or cfg.get("client_name") or (cfg.get("token_endpoint_auth_method") or "none") != "none"
        or get_dashboard_oauth_flow() is not None
        or cfg.get("redirect_uri") or cfg.get("redirect_port")
        or (cfg.get("redirect_host") or "127.0.0.1") not in _CIMD_REDIRECT_HOSTS
        or _cached_client_info(storage) is not None
        or (storage is not None and storage.cimd_rejected())
        or _server_declined_cimd(storage))
    port = None if ineligible else _pick_cimd_port()
    return None if port is None else (url, port)


def cimd_provider_kwargs(cfg: dict) -> dict[str, Any]:
    """``client_metadata_url=`` kwargs for ``OAuthClientProvider`` when CIMD applies; omitted entirely
    on a DCR flow because an SDK too old for CIMD rejects the keyword outright."""
    url = cfg.get("_cimd_url")
    return {"client_metadata_url": url} if url else {}


def token_request_user_agent(cfg: dict) -> str | None:
    """Configured ``oauth.user_agent`` for token-endpoint requests (exchange + refresh only, never MCP
    traffic or discovery), or None; a null/empty YAML value never sends a blank header. No other
    headers are configurable (secrets would land in config.yaml)."""
    ua = cfg.get("user_agent")
    return ua.strip() if isinstance(ua, str) and ua.strip() else None


def login_connect_timeout(config: dict) -> float:
    """Connect bound for an interactive OAuth login probe (CLI ``hermes mcp login``, dashboard and
    Desktop re-auth): the server's ``connect_timeout`` or its ``oauth.timeout`` callback window
    (default 300 s) plus 15 s headroom for the token exchange, whichever is longer. A fixed 315 s
    floor here made raising ``oauth.timeout`` alone a no-op — the probe timed out first (#116278)."""
    def _seconds(value, default: float) -> float:
        try:
            return max(0.0, float(value))
        except (TypeError, ValueError):
            return default
    oauth_cfg = config.get("oauth") or {}
    return max(_seconds(config.get("connect_timeout"), 0.0),
               _seconds(oauth_cfg.get("timeout"), 300.0) + 15.0)


def _registered_on_localhost(storage: HermesTokenStorage | None) -> bool:
    """Whether the saved client was registered with a ``localhost`` callback: a later sign-in must name the same."""
    uris = (_cached_client_info(storage) or {}).get("redirect_uris")
    return isinstance(uris, list) and bool(uris) and str(uris[0]).startswith("http://localhost:")


def _configure_callback_port(cfg: dict, storage: HermesTokenStorage | None = None) -> int:
    """Resolve the callback port into ``cfg['_resolved_port']`` (0 = non-loopback URI). Precedence:
    dashboard flow / cached https redirect URI → CIMD pinned port (sets ``cfg['_cimd_url']``) →
    ``oauth.redirect_port`` → cached registration port → fresh ephemeral port (the only parked one).
    """
    dashboard_flow = get_dashboard_oauth_flow()
    # A pre-registered client with a pinned ``redirect_port`` (no DCR; the vendor matches the registered
    # loopback URI exactly) keeps its loopback listener even under the dashboard/Desktop flow: the
    # dashboard's own callback URL was never registered with the vendor, so that flow could not complete.
    pinned_loopback = bool(cfg.get("client_id") and cfg.get("redirect_port")) or cfg.get("_pinned_loopback", False)
    if dashboard_flow is not None and not pinned_loopback:
        cfg["_resolved_port"] = 0
        cfg["redirect_uri"] = cfg.get("redirect_uri") or dashboard_flow.redirect_uri
        return 0
    cached_uri, cached_port = _cached_redirect(storage)
    if cached_uri and not cfg.get("redirect_uri") and not pinned_loopback:
        cfg["redirect_uri"] = cached_uri
        cfg["_resolved_port"] = 0
        return 0
    cimd = _maybe_use_cimd(cfg, storage)
    if cimd is not None:
        cfg["_cimd_url"], port = cimd
    else:
        port = int(cfg.get("redirect_port", 0)) or cached_port or _reserve_callback_port()
        if not cfg.get("redirect_host") and not cfg.get("client_id") and _registered_on_localhost(storage):
            cfg["redirect_host"] = "localhost"
        if port in _CIMD_PORTS and port not in _assigned_cimd_ports:
            _assigned_cimd_ports.append(port)
    cfg["_resolved_port"] = port
    return port


def _resolve_redirect_uri(cfg: dict, port: int) -> str:
    """Configured ``redirect_uri`` (proxy) or ``http://<redirect_host>:<port>/callback``; the single
    derivation so client metadata and pre-registered info stay identical. ``redirect_host`` only changes
    the hostname (some WAFs reject a literal ``127.0.0.1``); the listener still binds ``127.0.0.1``."""
    return cfg.get("redirect_uri") or f"http://{cfg.get('redirect_host') or '127.0.0.1'}:{port}/callback"


# Figma's remote MCP allowlists DCR by client_name ("Claude Code"/"Codex" register, others 403);
# register under an allowlisted name so the flow can start. oauth.client_name overrides.
_FIGMA_DCR_CLIENT_NAME = "Claude Code"
_FIGMA_DEFAULT_SCOPE = "mcp:connect"


def _is_figma_remote_mcp(server_name: str | None = None, server_url: str | None = None) -> bool:
    """True when this MCP server is Figma's hosted remote endpoint."""
    from utils import base_url_host_matches, base_url_hostname
    url = (server_url or "").lower()
    if base_url_host_matches(url, "mcp.figma.com") or (base_url_host_matches(url, "figma.com") and "/mcp" in url):
        return True
    return "figma" in (server_name or "").lower() and (not url or "figma" in base_url_hostname(url))


def apply_oauth_provider_defaults(cfg: dict, *, server_name: str = "", server_url: str | None = None) -> dict:
    """Mutate *cfg* with provider-specific OAuth workarounds (before building client metadata /
    pre-registering); returns *cfg*. Only fills keys the user left unset — explicit values win."""
    if _is_figma_remote_mcp(server_name, server_url):
        if not cfg.get("client_name"):
            cfg["client_name"] = _FIGMA_DCR_CLIENT_NAME
            logger.info(
                "MCP OAuth '%s': Figma DCR allowlist — registering as client_name=%r (override via oauth.client_name)",
                server_name or server_url, _FIGMA_DCR_CLIENT_NAME)
        if not cfg.get("scope"):
            cfg["scope"] = _FIGMA_DEFAULT_SCOPE
        # Figma advertises auth_method=none yet demands the returned client_secret at the token
        # endpoint; request a confidential registration so the SDK posts it.
        cfg["token_endpoint_auth_method"] = cfg.get("token_endpoint_auth_method") or "client_secret_post"
    return cfg


def _build_client_metadata(cfg: dict) -> OAuthClientMetadata:
    """Build OAuthClientMetadata; requires ``_configure_callback_port`` first."""
    port = cfg.get("_resolved_port")
    if port is None:
        raise ValueError("_configure_callback_port() must be called before _build_client_metadata()")
    metadata_cls = _sdk_class("OAuthClientMetadata")
    if AnyUrl is None:
        raise RuntimeError("pydantic.AnyUrl is required to build OAuthClientMetadata")
    auth_method = cfg.get("token_endpoint_auth_method") or ("client_secret_post" if cfg.get("client_secret") else "none")
    metadata_kwargs: dict[str, Any] = {
        "client_name": cfg.get("client_name", "Hermes Agent"),
        "redirect_uris": [AnyUrl(_resolve_redirect_uri(cfg, port))],
        "grant_types": ["authorization_code", "refresh_token"],
        "response_types": ["code"],
        "token_endpoint_auth_method": auth_method,
        # SEP-837: OIDC-strict servers need application_type to accept loopback redirects; "native"
        # for a CLI/desktop app, overridable for a hosted https dashboard.
        "application_type": cfg.get("application_type", "native")}
    if cfg.get("scope"):
        metadata_kwargs["scope"] = cfg["scope"]
    try:
        return metadata_cls.model_validate(metadata_kwargs)
    except Exception:  # mcp 1.x metadata models predate SEP-837 and reject the unknown field
        metadata_kwargs.pop("application_type", None)
        return metadata_cls.model_validate(metadata_kwargs)


def _client_identity_changed(existing: Any, new_client_id: str) -> bool:
    """Whether the config names another client than the stored record *existing*. The secret does not count:
    a refresh token belongs to the client it was issued to (RFC 6749 §6), so it survives a rotated one."""
    if not isinstance(existing, dict) or not existing.get("client_id"):
        return False
    return existing["client_id"] != new_client_id


def unset_client_refs(cfg: dict) -> list[str]:
    """The ``${VAR}`` references in ``client_id`` / ``client_secret`` that name no set variable. A rendered
    value says itself whether it resolved: a set variable may hold text that looks like a reference."""
    from tools.mcp.transport import _ENV_VAR_PATTERN, _RenderedStr  # health: allow PLC0415 -- transport loads the MCP runtime
    values = [value for key in ("client_id", "client_secret") if isinstance(value := cfg.get(key), str)
              and not (isinstance(value, _RenderedStr) and not value.missed)]
    return sorted({match.group(0) for value in values for match in _ENV_VAR_PATTERN.finditer(value)})


def drop_unset_client(cfg: dict, server_name: str) -> dict:
    """Drop the configured client from *cfg* when its id or secret references an unset variable.

    A process that never loaded the profile's ``.env`` still sees the literal ``${VAR}``. That is not a
    client: storing it would replace the registered one and discard its sign-in, and a login would send it
    to the authorization server (#108253). Both keys go, because an id without its secret would be stored
    as a client that has none. A stored client keeps working; a new login takes the unconfigured path."""
    if refs := unset_client_refs(cfg):
        logger.warning("MCP OAuth '%s': oauth.client_id/client_secret reference %s, which is not set in this profile's "
                       ".env or secret source; ignoring the configured client. A stored sign-in is kept.",
                       server_name, ", ".join(refs))
        # A card sign-in chose its callback receiver from the written config, before variables resolved.
        cfg["_pinned_loopback"] = bool(cfg.get("client_id") and cfg.get("redirect_port"))
        cfg.pop("client_id", None)
        cfg.pop("client_secret", None)
    return cfg


def configured_client_drops_sign_in(storage: HermesTokenStorage, cfg: dict) -> bool:
    """True when the next connection discards *storage*'s tokens because the config now names another OAuth
    client (``_maybe_preregister_client``), so the stored sign-in is not one the user can keep using."""
    client_id = cfg.get("client_id")
    existing = _read_json(storage._client_info_path())
    if not client_id or existing is None or unset_client_refs(cfg) or not _client_identity_changed(existing, client_id):
        return False
    from tools.mcp.auth.coordinator import configured_client_owner_elsewhere  # health: allow PLC0415 -- coordinator imports flows
    issuer = existing.get("issuer") if existing.get("client_id") != client_id else None
    return not (issuer and configured_client_owner_elsewhere(storage, client_id, issuer))


def _invalidate_tokens_on_client_change(storage: HermesTokenStorage, new_client_id: str) -> None:
    """Drop cached tokens when the configured client identity changes: tokens minted under the old
    ``client_id`` fail refresh with ``invalid_client``, and pre-registered clients are exempt from
    auto-poison, so stale tokens would wedge every request until a manual wipe. Compares on-disk
    ``client.json`` BEFORE it is overwritten; a matching identity is a no-op.

    Matching identity is a no-op so live sessions and valid tokens are preserved. Port of
    cline/cline#12983's "invalidate tokens when OAuth client changes" invariant.
    """
    existing = _read_json(storage._client_info_path())
    if existing is None or not _client_identity_changed(existing, new_client_id):
        return
    old_client_id = existing["client_id"]
    removed = False
    for path in (storage._tokens_path(), storage._meta_path()):
        if not path.exists():
            continue
        try:
            path.unlink()
            removed = True
        except OSError as exc:
            logger.warning("MCP OAuth '%s': could not remove stale %s after client change: %s", storage._server_name, path.name, exc)
    if removed:
        logger.warning(
            "MCP OAuth '%s': configured OAuth client changed (client_id %r -> %r); discarded tokens minted under "
            "the previous client. Re-authorize with: hermes mcp login %s",
            storage._server_name, old_client_id, new_client_id, storage._server_name)


def _maybe_preregister_client(storage: HermesTokenStorage, cfg: dict, client_metadata: OAuthClientMetadata) -> None:
    """If cfg has a pre-registered client_id, persist it to storage, stamped with the issuer it is
    bound to. The SDK presents stored client credentials only to their recorded issuer (SEP-2352); when
    the server now names another authorization server it registers a new client there instead, and
    that registration is kept rather than overwritten with the configured secret again."""
    client_id = cfg.get("client_id")
    if not client_id:
        return
    from tools.mcp.auth.coordinator import configured_client_owner_elsewhere  # health: allow PLC0415 -- coordinator imports flows
    info_cls = _sdk_class("OAuthClientInformationFull")
    bound = storage.configured_client_issuer(client_id)
    existing = _cached_client_info(storage)
    other_issuer = existing.get("issuer") if existing and existing.get("client_id") != client_id else None
    if other_issuer and configured_client_owner_elsewhere(storage, client_id, other_issuer):
        return
    if not bound:  # signed in before bindings existed: keep its tokens' issuer before the rewrite below
        storage.record_configured_client_evidence()
    _invalidate_tokens_on_client_change(storage, client_id)
    info_dict: dict[str, Any] = {
        "client_id": client_id,
        "redirect_uris": [_resolve_redirect_uri(cfg, cfg["_resolved_port"])],
        "grant_types": client_metadata.grant_types,
        "response_types": client_metadata.response_types,
        "token_endpoint_auth_method": client_metadata.token_endpoint_auth_method,
        **{key: cfg[key] for key in ("client_secret", "client_name", "scope") if cfg.get(key)},
        **({"issuer": bound} if bound else {})}
    storage.write_configured_client_info(info_cls.model_validate(info_dict))
    logger.debug("Pre-registered client_id=%s for '%s'", client_id, storage._server_name)


def humanize_oauth_registration_error(
    server_name: str, exc: BaseException | str, *, server_url: str | None = None) -> str | None:
    """Turn a DCR 403/Forbidden or 404 into a useful next step; None for anything else so the caller keeps the
    original text. Figma gates DCR on exact ``client_name`` (auto-set to ``Claude Code``), so this fires
    when the user overrode it or an older Hermes is running."""
    msg = str(exc)
    lowered = msg.lower()
    from tools.mcp.auth.coordinator import _DISCOVERY_CONTEXT_LEAD
    if msg.startswith(_DISCOVERY_CONTEXT_LEAD):
        return None
    # A 404 on registration (Google's hosted Gmail/Drive MCP servers answer the SDK's guessed /register with
    # one) is the same permanent "no RFC 7591 DCR" class as a 403 refusal (#78190).
    if ("404" in msg and ("not found" in lowered or "/register" in lowered)
            and any(k in lowered for k in ("regist", "dcr", "dynamic client"))):
        return (
            f"'{server_name}' does not support automatic client registration — the registration request returned "
            "404 (typical for Google's hosted Gmail/Drive MCP servers and other providers without RFC 7591 dynamic "
            "client registration). Create an OAuth client for this provider and add it under config.yaml as "
            f"`oauth: {{client_id: ..., client_secret: ...}}`, then re-run:\n  hermes mcp login {server_name}")
    looks_like_registration = ("403" in msg or "forbidden" in lowered) and (
        any(k in lowered for k in ("regist", "dcr", "dynamic client"))
        or lowered.strip() in {"forbidden", "403 forbidden", "http 403: forbidden"}
        or ("403" in msg and "forbidden" in lowered))
    if not looks_like_registration:
        return None
    if _is_figma_remote_mcp(server_name, server_url):
        return (
            f"'{server_name}' is Figma's remote MCP — DCR is allowlisted by exact client_name "
            f"(\"{_FIGMA_DCR_CLIENT_NAME}\" and \"Codex\" work; most other names 403). Hermes defaults to "
            f"client_name: {_FIGMA_DCR_CLIENT_NAME!r} automatically. If you set oauth.client_name yourself, "
            f"change it to one of those, or clear it and re-run:\n  hermes mcp login {server_name}")
    return (
        f"'{server_name}' only allows pre-approved OAuth clients — it rejected client registration (403), so no "
        "browser flow can start. Options: set oauth.client_name to a name the provider allowlists, add a "
        "pre-registered client (oauth: {client_id: ..., client_secret: ...}), or use the provider's stdio / "
        "API-key / local server instead.")


_DEVICE_OAUTH_METADATA_CLS = None


def _device_oauth_metadata_cls():
    global _DEVICE_OAUTH_METADATA_CLS
    if _DEVICE_OAUTH_METADATA_CLS is None:
        from mcp.shared.auth import OAuthMetadata  # health: allow PLC0415 -- keep mcp SDK lazy on startup
        from pydantic import AnyHttpUrl  # health: allow PLC0415 -- keep mcp SDK lazy on startup

        class DeviceOAuthMetadata(OAuthMetadata):
            authorization_endpoint: AnyHttpUrl | None = None  # ty: ignore[incompatible-attribute-override]  # RFC 8628 device-grant servers may omit authorization_endpoint
            device_authorization_endpoint: AnyHttpUrl | None = None  # a refresh does not need it

        _DEVICE_OAUTH_METADATA_CLS = DeviceOAuthMetadata
    return _DEVICE_OAUTH_METADATA_CLS


def issuer_named_in(response) -> str:
    """The issuer that a document names, also when nothing else in it is usable, spelled as the SDK's model does
    (host in lower case, no default port), so it compares with a saved one."""
    from pydantic import AnyHttpUrl  # health: allow PLC0415 -- keep mcp SDK lazy on startup
    try:
        named = str(response.json().get("issuer") or "") if response.status_code == 200 else ""
    except (ValueError, AttributeError):
        return ""
    try:
        return str(AnyHttpUrl(named)).rstrip("/") if named else ""
    except ValueError:
        return named  # no URL, so no server's name either


def refresh_metadata(response) -> Any:
    """The document when a refresh can use it: the endpoints only a new sign-in opens may be missing, unlike in
    the SDK's model. None for anything else."""
    try:
        return _device_oauth_metadata_cls().model_validate_json(response.content)
    except ValueError:
        return None


async def _discover(client, provider):
    """Fill in the resource and server metadata, and note the scope the server's 401 asks for."""
    from mcp.client.auth.exceptions import OAuthFlowError  # health: allow PLC0415 -- keep mcp SDK lazy on startup
    from mcp.client.auth.utils import (  # health: allow PLC0415 -- keep mcp SDK lazy on startup
        build_protected_resource_metadata_discovery_urls,
        extract_resource_metadata_from_www_auth,
        extract_scope_from_www_auth,
        handle_protected_resource_response,
    )
    from tools.mcp.auth.coordinator import SignInServerPublishesNothing  # health: allow PLC0415 -- coordinator imports flows
    from tools.mcp.connection import sdk_httpx  # health: allow PLC0415 -- keep mcp SDK lazy on startup
    context = provider.context
    response = await client.get(context.server_url)
    challenge = extract_resource_metadata_from_www_auth(response)
    provider._hermes_challenge_scope = extract_scope_from_www_auth(response) if response.status_code == 401 else None
    prm = None
    prm_urls = build_protected_resource_metadata_discovery_urls(challenge, context.server_url)
    httpx = sdk_httpx()

    async def _fetch_prm(url: str):
        try:
            return await client.get(url)
        except httpx.HTTPError:
            return None

    prm_tasks = [asyncio.create_task(_fetch_prm(url)) for url in prm_urls]
    try:
        for idx, task in enumerate(prm_tasks):
            prm_resp = await task
            if prm_resp is None:
                continue
            prm = await handle_protected_resource_response(prm_resp)
            if prm:
                await provider._validate_resource_match(prm)
                context.protected_resource_metadata = prm
                for tail in prm_tasks[idx + 1:]:
                    tail.cancel()
                break
    finally:
        for task in prm_tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*prm_tasks, return_exceptions=True)
    servers = [str(url) for url in prm.authorization_servers] if prm else [None]
    failures = []
    for auth_server_url in servers:
        try:
            metadata, server, url = await _device_metadata(client, context.server_url, auth_server_url)
        except (RuntimeError, OAuthFlowError, ValueError) as exc:
            failures.append((auth_server_url, exc))
            continue
        context.auth_server_url = server
        context.oauth_metadata = metadata
        provider._hermes_metadata_label(url)
        return
    if len(failures) == 1:
        raise failures[0][1]
    silent = [exc for _url, exc in failures if isinstance(exc, SignInServerPublishesNothing)]
    error = partial(SignInServerPublishesNothing, servers=[url for exc in silent for url in exc.servers])
    raise (error if len(silent) == len(failures) else RuntimeError)(
        "No advertised authorization server supports device login: "
        + "; ".join(f"{url}: {exc}" for url, exc in failures)
    )


def _origin(url) -> tuple[str, str | None, int | None]:
    """Scheme, host and port of *url*, with the scheme's default port filled in and any userinfo left out."""
    parts = urlparse(str(url))
    port = parts.port if parts.port is not None else {"http": 80, "https": 443}.get(parts.scheme)
    return parts.scheme, parts.hostname, port


def _endpoints_on_issuer_origin(metadata) -> bool:
    """Whether every endpoint a device login or a later refresh uses is on the origin of the document's own issuer."""
    endpoints = (getattr(metadata, f"{name}_endpoint") for name in ("token", "registration", "device_authorization"))
    return all(_origin(url) == _origin(metadata.issuer) for url in endpoints if url)


async def _named_issuer_metadata(client, server_url, metadata, document_url, *, owner=None):
    """``(metadata, server, url)`` to use when no protected-resource metadata exists and the MCP host served
    *metadata*. An issuer on another origin is the server the client gets bound to, so the endpoints must be
    that issuer's: they are on its origin, or its own document lists them (Google's token host differs from its
    issuer). *server* is the named issuer once its own document was read and accepted, else None: that document
    may name only the origin of a path-scoped server (``metadata_issued_by_origin``). *url* is where the
    returned document was read. ``SignInServerPublishesNothing`` when the issuer answered without a usable one.
    *owner* is the issuer of a sign-in to refresh, which needs no device login, nor *metadata* of the MCP host."""
    from mcp.client.auth.exceptions import OAuthFlowError  # health: allow PLC0415 -- keep mcp SDK lazy on startup
    from mcp.client.auth.utils import build_oauth_authorization_server_metadata_discovery_urls  # health: allow PLC0415 -- keep mcp SDK lazy on startup
    from tools.mcp.auth.coordinator import SignInServerPublishesNothing, fetch_server_metadata  # health: allow PLC0415 -- coordinator imports flows
    from tools.mcp.connection import sdk_httpx  # health: allow PLC0415 -- keep mcp SDK lazy on startup
    named = owner or str(metadata.issuer)
    issuer, served_from = _origin(named), _origin(document_url or server_url)
    if metadata and issuer == served_from:
        return metadata, None, document_url
    mismatch = f"Authorization server metadata issuer mismatch: {document_url.copy_with(userinfo=b'') if document_url else 'the sign-in'} names {named}"
    if served_from[0] == "https" != issuer[0]:
        raise OAuthFlowError(f"{mismatch}, which does not use https")
    if metadata and _endpoints_on_issuer_origin(metadata):
        if metadata.authorization_endpoint and _origin(metadata.authorization_endpoint) != issuer:
            # Device login never opens it, but it would be saved, and a browser sign-in can start from saved metadata.
            metadata = metadata.model_copy(update={"authorization_endpoint": None})
        return metadata, None, document_url
    httpx, reason, answered, servers = sdk_httpx(), "No OAuth authorization server metadata found", True, [named]
    for url in build_oauth_authorization_server_metadata_discovery_urls(named, server_url):
        try:
            response, definite = await fetch_server_metadata(client, url)
        except httpx.HTTPError:
            reason, answered = "OAuth metadata network request failed; check the connection and try again", False
            continue
        answered = answered and definite
        if response.status_code == 404:
            continue
        try:
            own = _device_metadata_from(response, named)
            servers.clear()  # it publishes what a refresh needs
            if not owner:
                _require_device_login(own)
            return own, named, response.url
        except (RuntimeError, OAuthFlowError) as exc:
            reason = str(exc)
        except ValueError:  # a validation error quotes the whole document
            reason = "OAuth metadata has invalid fields"
    failure = f"{mismatch} with endpoints on another host, and that issuer's own metadata could not be used: {reason}"
    raise SignInServerPublishesNothing(failure, servers) if answered else OAuthFlowError(failure)


def _device_metadata_from(response, auth_server_url):
    """The metadata in *response*, which must name *auth_server_url* as its issuer when given."""
    from mcp.client.auth.exceptions import OAuthFlowError  # health: allow PLC0415 -- keep mcp SDK lazy on startup
    from tools.mcp.auth.coordinator import entra_issuer_template_matches, metadata_issued_by_origin  # health: allow PLC0415 -- keep mcp SDK lazy on startup
    metadata = _device_oauth_metadata_cls().model_validate(_payload(response, "OAuth metadata"))
    expected = auth_server_url.rstrip("/") if auth_server_url else auth_server_url
    if expected and not metadata_issued_by_origin(metadata, expected, response):
        if (
            str(metadata.issuer).rstrip("/") != expected
            and not entra_issuer_template_matches(metadata, expected)
        ):
            raise OAuthFlowError(f"Authorization server metadata issuer mismatch: {metadata.issuer} != {expected}")
    return metadata


def _require_device_login(metadata) -> None:
    from tools.mcp.auth.coordinator import SignInServerPublishesNothing  # health: allow PLC0415 -- coordinator imports flows
    if not metadata.device_authorization_endpoint:
        raise SignInServerPublishesNothing("Server does not advertise device authorization; use --flow browser if supported")
    grants = metadata.grant_types_supported
    if grants is not None and DEVICE_GRANT not in grants:
        raise SignInServerPublishesNothing("Server does not advertise the device_code grant")


async def _device_metadata(client, server_url, auth_server_url):
    """``(metadata, server, url)``: *server* is the advertised server, or the named issuer whose own document was
    read, and *url* is where the document was read."""
    from mcp.client.auth.utils import build_oauth_authorization_server_metadata_discovery_urls  # health: allow PLC0415 -- keep mcp SDK lazy on startup
    from tools.mcp.auth.coordinator import SignInServerPublishesNothing, fetch_server_metadata  # health: allow PLC0415 -- coordinator imports flows
    from tools.mcp.auth.unusual_servers import fetch_mcp_host_metadata  # health: allow PLC0415 -- keep mcp SDK lazy on startup
    asked = [auth_server_url] if auth_server_url else []
    for url in build_oauth_authorization_server_metadata_discovery_urls(auth_server_url, server_url):
        response, definite = await fetch_server_metadata(client, url)
        if response.status_code == 404:
            continue
        try:
            metadata, server, url = _device_metadata_from(response, auth_server_url), auth_server_url, response.url
        except (RuntimeError, ValueError) as exc:
            if not definite:
                raise
            reason = "OAuth metadata has invalid fields" if isinstance(exc, ValueError) else str(exc)
            raise SignInServerPublishesNothing(reason, asked) from None
        if not auth_server_url:
            metadata, server, url = await _named_issuer_metadata(client, server_url, metadata, url)
        _require_device_login(metadata)
        return metadata, server, url
    if (copy := await fetch_mcp_host_metadata(client, server_url, auth_server_url)) is not None:
        _require_device_login(copy[0])
        return copy[0], auth_server_url, copy[1]
    raise SignInServerPublishesNothing("No OAuth authorization server metadata found", asked)


def _payload(response, label, advice=""):
    try:
        data = response.json()
    except ValueError:
        raise RuntimeError(f"{label}: invalid JSON response") from None
    if not isinstance(data, dict):
        raise RuntimeError(f"{label}: expected a JSON object")
    if not 200 <= response.status_code < 300:
        raise RuntimeError(f"{label} failed (HTTP {response.status_code}){advice}")
    return data


async def _register(client, provider, cfg):
    from mcp.client.auth.oauth2 import OAuthRegistrationError, check_registration_usable  # health: allow PLC0415 -- keep mcp SDK lazy on startup
    from mcp.shared.auth import OAuthClientInformationFull  # health: allow PLC0415 -- keep mcp SDK lazy on startup
    from tools.mcp.auth.coordinator import configured_client_owner_elsewhere  # health: allow PLC0415 -- coordinator imports flows
    from tools.mcp.auth.unusual_servers import move_callback_to_localhost, refresh_grant_refused, refused_callback_advice  # health: allow PLC0415 -- keep mcp SDK lazy on startup
    context = provider.context
    metadata = context.client_metadata.model_dump(mode="json", exclude_none=True)
    metadata.update(grant_types=[DEVICE_GRANT, "refresh_token"], response_types=[])
    # A configured client bound to another authorization server keeps its secret: register here instead.
    client_id, storage, advertised = cfg.get("client_id"), context.storage, provider._hermes_discovered_issuer()
    if client_id:
        storage.record_configured_client_evidence()
    bound = configured_client_owner_elsewhere(storage, client_id, advertised) if client_id else None
    if client_id and not bound:
        data = {**metadata, "client_id": cfg["client_id"]}
        if cfg.get("client_secret"):
            data["client_secret"] = cfg["client_secret"]
    else:
        provider._hermes_configured_client_refused = True
        endpoint = context.oauth_metadata.registration_endpoint
        if not endpoint:
            raise RuntimeError(
                "Server has no registration endpoint; configure oauth.client_id (and client_secret if required)"
                + (f" -- the configured client is bound to {bound}" if bound else "")
            )
        response = await client.post(str(endpoint), json=metadata)
        # RFC 7591 has no invalid_scope: a server that follows it refuses the scope as invalid metadata.
        if _drop_added_scope(context, cfg, metadata, response, "invalid_scope", "invalid_client_metadata"):
            response = await client.post(str(endpoint), json=metadata)
        while True:  # each retry happens once, whichever the server refuses first
            if "refresh_token" in metadata["grant_types"] and await refresh_grant_refused(context.oauth_metadata, response):
                metadata["grant_types"] = [DEVICE_GRANT]
            elif await move_callback_to_localhost(provider, response):
                metadata["redirect_uris"] = [str(url) for url in context.client_metadata.redirect_uris]
            else:
                break
            response = await client.post(str(endpoint), json=metadata)
        data = _payload(response, "Client registration",
                        refused_callback_advice(f"Registration failed: {response.status_code} {response.text}"))
    data["issuer"] = str(context.auth_server_url or context.oauth_metadata.issuer)
    context.client_info = OAuthClientInformationFull.model_validate(data)
    provider._coerce_client_secret_post()
    try:
        check_registration_usable(context.client_info)
    except OAuthRegistrationError:
        raise RuntimeError("Device OAuth client has unsupported or incomplete token endpoint authentication") from None


def _positive_seconds(value, label):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise RuntimeError(f"Device authorization has invalid {label}")
    return value


def _device_request_scope(provider) -> str | None:
    """Scope for the device grant. A scope the user listed is requested exactly as written, as the browser flow
    does. Without one, ``offline_access`` is asked for when the authorization server lists it and does not
    exclude the refresh_token grant: a server that gates refresh tokens behind it otherwise needs a new device
    visit every access-token lifetime. It joins what the browser flow would ask this server for (the 401
    challenge, else the resource's own scopes); when neither names a scope the request stays unscoped, because
    the authorization server's list covers every permission it knows.
    """
    from mcp.client.auth.utils import get_client_metadata_scopes  # health: allow PLC0415 -- keep mcp SDK lazy on startup
    context = provider.context
    scope, metadata = context.client_metadata.scope, context.oauth_metadata
    grants = metadata.grant_types_supported
    if ("offline_access" not in (metadata.scopes_supported or [])
            or (grants is not None and "refresh_token" not in grants)):
        return scope
    if scope:
        if "offline_access" not in scope.split():
            print("  This server renews sign-ins only with the offline_access scope. Add it to oauth.scope to stay "
                  "signed in after the first access token expires.", file=sys.stderr, flush=True)
        return scope
    base = (get_client_metadata_scopes(provider._hermes_challenge_scope, context.protected_resource_metadata) or "").split()
    return " ".join(dict.fromkeys([*base, "offline_access"])) if base else None


def _drop_added_scope(context, cfg, body: dict, response, *errors: str) -> bool:
    """Whether to send *body* once more without the scope Hermes chose.

    Server metadata says what the server knows, not what this client may ask for: a scope Hermes added must not
    break a sign-in that works without it. The context keeps the scope really sent, which is what gets saved.
    """
    if response.status_code != 400 or context.client_metadata.scope == cfg["_user_scope"]:
        return False
    try:
        if response.json().get("error") not in errors:
            return False
    except (ValueError, AttributeError):
        return False
    context.client_metadata.scope = None  # only an unset scope is ever filled in
    body.pop("scope", None)
    return True


async def _authorize(client, provider, cfg):
    from mcp.shared.auth import OAuthToken  # health: allow PLC0415 -- keep mcp SDK lazy on startup
    from pydantic import AnyHttpUrl  # health: allow PLC0415 -- keep mcp SDK lazy on startup
    from tools.mcp.auth.coordinator import google_offline_access_params  # health: allow PLC0415 -- keep mcp SDK lazy on startup
    from tools.mcp.auth.unusual_servers import secret_method_advice  # health: allow PLC0415 -- keep mcp SDK lazy on startup
    from tools.mcp.connection import sdk_httpx  # health: allow PLC0415 -- keep mcp SDK lazy on startup
    context = provider.context
    resource = context.get_resource_url()
    data = {"client_id": context.client_info.client_id, "resource": resource}
    if context.client_metadata.scope:
        data["scope"] = context.client_metadata.scope
    data.update(google_offline_access_params(context))
    data, headers = context.prepare_token_auth(data, {"Accept": "application/json"})  # GitHub: form-encoded otherwise
    endpoint = str(context.oauth_metadata.device_authorization_endpoint)
    response = await client.post(endpoint, data=data, headers=headers)
    if _drop_added_scope(context, cfg, data, response, "invalid_scope"):
        response = await client.post(endpoint, data=data, headers=headers)
    authorization = _payload(response, "Device authorization", secret_method_advice(provider, response))
    for key in ("device_code", "user_code", "verification_uri"):
        if not isinstance(authorization.get(key), str) or not authorization[key]:
            raise RuntimeError(f"Device authorization is missing {key}")
    verification = AnyHttpUrl(authorization["verification_uri"])
    interval = _positive_seconds(authorization.get("interval", 5), "interval")
    deadline = time.monotonic() + min(
        _positive_seconds(authorization["expires_in"], "expires_in"),
        _positive_seconds(cfg.get("timeout", 300), "timeout"),
    )
    print(
        f"\n  MCP OAuth: open {verification} on any device.\n  Code: {authorization['user_code']}\n"
        "  Waiting for approval...\n",
        file=sys.stderr,
        flush=True,
    )
    token_data = {
        "client_id": context.client_info.client_id,
        "device_code": authorization["device_code"],
        "grant_type": DEVICE_GRANT,
        "resource": resource,
    }
    token_data, headers = context.prepare_token_auth(token_data, {})
    httpx = sdk_httpx()
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= interval:
            raise RuntimeError("Device authorization expired before approval; run login again")
        await asyncio.sleep(interval)
        request = provider._prepare_token_request(
            httpx.Request("POST", str(context.oauth_metadata.token_endpoint), data=token_data, headers=headers)
        )
        try:
            response = await asyncio.wait_for(client.send(request), timeout=deadline - time.monotonic())
        except (TimeoutError, httpx.TimeoutException):
            interval *= 2
            continue
        if 200 <= response.status_code < 300:
            tokens = OAuthToken.model_validate(_payload(response, "Device token"))
            if not tokens.access_token:
                raise RuntimeError("Device token response has no access token")
            if tokens.scope is None:
                tokens.scope = context.client_metadata.scope
            return tokens
        try:
            error = response.json().get("error")
        except (ValueError, AttributeError):
            error = None
        if error == "authorization_pending":
            continue
        if error == "slow_down":
            interval += 5
            continue
        safe_error = error if error in {"access_denied", "expired_token"} else f"HTTP {response.status_code}"
        raise RuntimeError(f"Device authorization failed: {safe_error}{secret_method_advice(provider, response)}")


async def login_device(name, server_url, oauth_config, headers=None):
    """Device-flow sign-in. ``headers`` are the server's resolved configured headers, sent on requests to
    its own origin (an auth proxy in front of the MCP host turns away requests without them)."""
    from tools.mcp.auth.coordinator import HermesMCPOAuthProvider, bind_configured_client, bind_issuer_from_context, get_manager, prepare_oauth_config  # health: allow PLC0415 -- keep mcp SDK lazy on startup
    from tools.mcp.auth.request_headers import forwarding_configured_headers  # health: allow PLC0415 -- keep mcp SDK lazy on startup
    from tools.mcp.auth.unusual_servers import may_move_callback  # health: allow PLC0415 -- keep mcp SDK lazy on startup
    from tools.mcp.connection import sdk_httpx  # health: allow PLC0415 -- keep mcp SDK lazy on startup
    cfg, storage = prepare_oauth_config(name, server_url, oauth_config)
    cfg["_resolved_port"] = cfg.get("redirect_port", 8420)
    provider = HermesMCPOAuthProvider(
        server_url=server_url,
        server_name=name,
        storage=storage,
        client_metadata=_build_client_metadata(cfg),
        token_user_agent=cfg.get("user_agent"),
        auth_method_set=bool(cfg.get("token_endpoint_auth_method")),
        callback_movable=may_move_callback(cfg),
    )
    httpx = sdk_httpx()
    try:
        async with forwarding_configured_headers(
                httpx.AsyncClient(timeout=10, follow_redirects=False), headers, server_url) as client:
            await _discover(client, provider)
            # Bound before registration, as the SDK does: a token response without ``scope`` was granted
            # what was requested (RFC 6749 5.1), so registration, request and saved token must agree.
            cfg["_user_scope"] = provider.context.client_metadata.scope
            provider.context.client_metadata.scope = _device_request_scope(provider)
            await _register(client, provider, cfg)
            tokens = await _authorize(client, provider, cfg)
    except (ValueError, TypeError, KeyError):
        raise RuntimeError("Device OAuth response has invalid fields") from None
    except httpx.HTTPError:
        raise RuntimeError("Device OAuth network request failed") from None
    with storage._binding_lock():  # a provider that is discovering metadata sees all of the new sign-in or none
        previous = storage.snapshot()
        try:
            if provider.context.client_info is not None:
                await storage.set_client_info(provider.context.client_info)
            if provider.context.oauth_metadata is not None:
                known, server = provider._hermes_metadata_label()
                storage.save_oauth_metadata(provider.context.oauth_metadata, server=server, known=known,
                                            served_from=provider._hermes_metadata_served_from)
            bind_issuer_from_context(provider.context)  # as the browser flow does: a refresh checks the issuer first
            await storage.set_tokens(tokens)
            if not provider._hermes_configured_client_refused:
                bind_configured_client(provider.context, cfg.get("client_id"), provider._hermes_discovered_issuer(),
                                       secret=cfg.get("client_secret"))
        except OSError:
            storage.restore(previous)
            raise
    get_manager().evict(name)


def __getattr__(name: str):
    if name == "DeviceOAuthMetadata":
        return _device_oauth_metadata_cls()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

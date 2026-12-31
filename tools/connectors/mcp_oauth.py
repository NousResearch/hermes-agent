"""MCP OAuth worker and callback receivers used by connection cards and gateway RPC flows."""

from __future__ import annotations

import http.server
import logging
import os
import secrets
import threading
import time
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional
from urllib.parse import quote, urlparse

from hermes_cli.oauth_callback_page import render_oauth_callback_page, send_callback_html
from hermes_constants import get_hermes_home
from tools.mcp.auth.coordinator import interactive_login, staged_sign_in
from tools.mcp.auth.flows import login_connect_timeout

logger = logging.getLogger(__name__)

URL_TIMEOUT_SECONDS = 30.0


class _OAuthFlowError(RuntimeError):
    def __init__(self, message: str, *, failure_class: Optional[str] = None) -> None:
        super().__init__(message)
        self.failure_class = failure_class


def probe_with_rollback(
        server_name: str, cfg: dict, hermes_home: str, flow, reconnect_live: bool, *,
        on_commit: Optional[Callable[[], None]] = None) -> None:
    """Keep the stored sign-in on failures through initialize; commit authorization before tool discovery.

    ``on_commit`` runs right after the configuration is saved: a card install persists its setup
    values there, so they land with the authorization and never before it."""
    from hermes_cli.mcp_config import _oauth_tokens_present, _probe_single_server
    from tools.mcp.auth.flows import exception_message
    details: dict[str, Any] = {}
    tools: list = []
    discovery_error = ""

    with staged_sign_in(server_name) as publish:
        try:
            tools = _probe_single_server(
                server_name, cfg, connect_timeout=login_connect_timeout(cfg), details=details)
            if not _oauth_tokens_present(server_name):
                raise _OAuthFlowError(
                    "The server responded, but no OAuth token was obtained — "
                    "this provider may require a manually-registered OAuth client.",
                    failure_class="auth_required",
                )
        except Exception as exc:
            # ``initialize`` answering is an authorization only when a token landed: a server that
            # takes a static header, or no credential at all, answers it without one.
            if not details.get("initialized") or not _oauth_tokens_present(server_name):
                raise
            tools, discovery_error = [], exception_message(exc)

        def adopt() -> None:
            publish()
            if on_commit is not None:
                on_commit()

        _commit(server_name, cfg, adopt, flow)
    if flow is not None:
        flow.tools = [{"name": t, "description": d} for t, d in tools]
        flow.discovery_error = discovery_error
        flow.mark_approved()
    if discovery_error:
        return
    if reconnect_live:
        from tools.mcp.runtime import reconnect_mcp_server
        reconnect_mcp_server(server_name)


class AttemptCanceled(RuntimeError):
    """The user canceled this attempt before it committed; nothing of it is kept."""


# One lock orders a cancel against the commit, so an attempt is either canceled with nothing kept or
# committed with everything kept. A worker parked inside the token request cannot be interrupted;
# it is stopped here, at the one point where its result would be adopted.
_COMMIT_GUARD = threading.Lock()
# (hermes home, server) -> the newest card attempt. A retry or a new operation replaces an attempt
# whose worker is still waiting on the browser; the older one is canceled so it cannot commit later.
_ACTIVE: dict[tuple, Any] = {}


def cancel_attempt(flow) -> bool:
    """Cancel a card attempt. True when it had already committed: the authorization stays."""
    with _COMMIT_GUARD:
        if getattr(flow, "committed", False):
            return True
        flow.cancelled = True
    # Wakes a worker that is still waiting for the browser; a cancelled flow is never re-minted.
    flow.mark_error("canceled", cancelled=True)
    return False


_SERVER_LOCKS_GUARD = threading.Lock()
_SERVER_LOCKS: dict[tuple[str, str], threading.RLock] = {}


def server_mutation_guard(server_name: str, hermes_home: Optional[str] = None) -> threading.RLock:
    home = hermes_home or str(get_hermes_home().expanduser().resolve(strict=False))
    key = (home, server_name)
    with _SERVER_LOCKS_GUARD:
        lock = _SERVER_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _SERVER_LOCKS[key] = lock
        return lock


def fence_server_mutation(server_name: str, hermes_home: str, mutate: Callable[[], None]) -> None:
    # Serialize config/runtime mutations per (profile, server) and cancel any in-flight OAuth attempt before writing config.yaml.
    stale_flow = None
    with server_mutation_guard(server_name, hermes_home=hermes_home):
        with _COMMIT_GUARD:
            stale_flow = _ACTIVE.pop((hermes_home, server_name), None)
            if stale_flow is not None:
                stale_flow.cancelled = True
            mutate()
    if stale_flow is not None:
        stale_flow.mark_error("canceled", cancelled=True)


def _commit(server_name: str, cfg: dict, on_commit: Optional[Callable[[], None]], flow=None) -> None:
    from hermes_cli.mcp_config import _save_mcp_server

    with _COMMIT_GUARD:
        if flow is not None and getattr(flow, "cancelled", False):
            raise AttemptCanceled("canceled")
        # Write .env before config.yaml so watchers never see an entry referencing a missing ${VAR}.
        if on_commit is not None:
            on_commit()
        if getattr(flow, "persist_config", True):
            if not _save_mcp_server(server_name, cfg):
                raise _OAuthFlowError(f"'{server_name}' was rejected: suspicious command/args configuration",
                                      failure_class="config_rejected")
        if flow is not None:
            flow.committed = True


def _reuse_saved_authorization(
        server_name: str, cfg: dict, flow, on_commit: Optional[Callable[[], None]]) -> bool:
    """Connect with the tokens already on disk, with no browser step and no consent.

    Retrying discovery for a server that is authorized must not ask the user to sign in again, and
    must not delete the working grant first. Any failure here falls through to the interactive
    flow, which replaces the grant."""
    from hermes_cli.mcp_config import _oauth_tokens_present, _probe_single_server
    from tools.mcp.auth import suppress_interactive_oauth

    if not _oauth_tokens_present(server_name):
        return False
    try:
        with suppress_interactive_oauth():
            tools = _probe_single_server(server_name, cfg, connect_timeout=30)
        _commit(server_name, cfg, on_commit, flow)
    except Exception as exc:
        logger.debug("saved authorization for %s was not usable: %s", server_name, exc)
        return False
    if flow is not None:
        flow.tools = [{"name": t, "description": d} for t, d in tools]
        flow.discovery_error = ""
        flow.mark_approved()
    return True


def _adds_server(server_name: str, flow) -> bool:
    """This attempt writes a server the bound profile's config does not hold yet: an install."""
    if not getattr(flow, "persist_config", True):
        return False
    try:
        from hermes_cli.mcp_config import _get_mcp_servers  # health: allow PLC0415 -- load config only in the bound OAuth worker
        return server_name not in _get_mcp_servers()
    except Exception:  # health: allow BLE001 -- an unreadable config only loses the metric row
        return False


def _record_install(cfg: dict, error: Optional[BaseException], origin: str) -> None:
    """The OAuth add's one install row, recorded under the worker's bound profile (``custom`` name)."""
    from hermes_cli.mcp_config import probe_failure_class, record_mcp_install  # health: allow PLC0415 -- keep CLI config off connector discovery
    record_mcp_install("url" if isinstance(cfg, dict) and cfg.get("url") else "local", None,
                       "failed" if error else "success",
                       failure_class=probe_failure_class(error) if error else None, origin=origin)


def run_worker(
        hermes_home: str, server_name: str, cfg: dict, reconnect_live: bool, *,
        flow, on_done: Optional[Callable[[], None]] = None,
        env: Optional[dict[str, str]] = None, on_commit: Optional[Callable[[], None]] = None,
        reuse_saved: bool = False, origin: str = "user") -> None:
    """Drive the interactive MCP OAuth probe under the shared callback bridge.

    ``env`` holds a card install's setup values. They join the secret scope for this attempt only,
    so the configuration can reference them before anything is saved. ``reuse_saved`` is the
    card's rule: a server whose saved tokens still work connects with no consent step. The RPC
    session surface keeps it off, because its caller waits for an authorization URL.

    A server this attempt adds to the config is one extension install, counted once at its terminal
    outcome under *origin* (who asked); a sign-in for a server already configured is not, and a
    cancel before the commit is neither a success nor a failure."""
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    try:
        from agent.secret_scope import (
            build_profile_secret_scope, reset_secret_scope, set_secret_scope)
        from tools.mcp.auth.flows import dashboard_oauth_flow
        home_token = secret_token = None
        try:
            home_token = set_hermes_home_override(hermes_home)
            secret_token = set_secret_scope(
                {**build_profile_secret_scope(Path(hermes_home)), **(env or {})}, profile_home=hermes_home)
            adds = _adds_server(server_name, flow)
            try:
                if not (reuse_saved and flow is not None
                        and _reuse_saved_authorization(server_name, cfg, flow, on_commit)):
                    with interactive_login(), dashboard_oauth_flow(flow):
                        probe_with_rollback(
                            server_name, cfg, hermes_home, flow, reconnect_live, on_commit=on_commit)
            except AttemptCanceled:
                raise
            except Exception as exc:
                if adds:  # a failure after the commit (a live reconnect) still left the server added
                    with _COMMIT_GUARD:
                        committed = getattr(flow, "committed", False)
                        cancelled = getattr(flow, "cancelled", False)
                    if committed or not cancelled:
                        _record_install(cfg, None if committed else exc, origin)
                raise
            if adds and getattr(flow, "committed", flow is None):
                _record_install(cfg, None, origin)
        finally:
            if secret_token is not None:
                reset_secret_scope(secret_token)
            if home_token is not None:
                reset_hermes_home_override(home_token)
    except Exception as exc:
        from hermes_cli.mcp_config import probe_failure_class
        from tools.mcp.auth.flows import exception_message
        msg = exception_message(exc)
        with suppress(Exception):
            from tools.mcp.auth import humanize_oauth_registration_error
            msg = humanize_oauth_registration_error(
                server_name, exc, server_url=cfg.get("url") if isinstance(cfg, dict) else None
            ) or msg
        failure_class = probe_failure_class(exc)
        if failure_class == "connect_failed" and server_name not in msg:  # e.g. a bare "Not Found"
            msg = f"Could not connect to '{server_name}' ({msg}). Check its URL and that this machine can reach it."
        if flow is not None:
            # Read by ``start``: its error is rebuilt from text, so the class rides on the flow.
            flow.failure_class = failure_class
            flow.mark_error(msg)
    finally:
        if flow is not None:
            flow.mark_worker_done()
            with _COMMIT_GUARD:
                if _ACTIVE.get((hermes_home, server_name)) is flow:
                    _ACTIVE.pop((hermes_home, server_name), None)
        if on_done is not None:
            on_done()


def _validate_client_redirect_uri(uri: str) -> str:
    """Accept only plain-http loopback URLs (RFC 8252)."""
    parsed = urlparse(str(uri or "").strip())
    host = (parsed.hostname or "").lower()
    if (parsed.scheme != "http" or host not in ("127.0.0.1", "localhost", "::1") or not parsed.port
            or parsed.username is not None or parsed.password is not None):
        raise ValueError(
            "client_redirect_uri must be a loopback http URL like http://127.0.0.1:<port>/callback")
    return f"http://{'[' + host + ']' if ':' in host else host}:{parsed.port}{parsed.path or '/callback'}"


def _start_loopback_receiver(flow) -> http.server.HTTPServer:
    """Bind the single backend-hosted one-shot receiver and feed its callback into ``flow``."""
    from tools.mcp.auth import _parse_redirect_query

    class _Handler(http.server.BaseHTTPRequestHandler):
        # Connections are served on their own threads, so an idle browser preconnect never blocks the
        # redirect; this only bounds how long a silent socket keeps its thread.
        timeout = 60

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path.rstrip("/") not in ("/callback", ""):
                self.send_response(404)
                self.end_headers()
                return
            server_label = getattr(flow, "server_name", None) or "Connector"
            parsed_query = _parse_redirect_query(parsed.query)
            status = 200
            try:
                flow.deliver_callback(**parsed_query)
            except Exception:
                body = render_oauth_callback_page(
                    heading="Sign-in link rejected.",
                    subtitle="This callback was invalid or already used.",
                    status="error",
                    pill=server_label,
                )
                status = 400
            else:
                err_code = parsed_query.get("error")
                if err_code == "access_denied":
                    body = render_oauth_callback_page(
                        heading="Sign-in canceled.",
                        subtitle="You can close this tab and try again from Hermes Agent.",
                        status="canceled",
                        pill=server_label,
                    )
                elif err_code or not parsed_query.get("code"):
                    body = render_oauth_callback_page(
                        heading="Authorization failed.",
                        subtitle="Return to Hermes Agent for details.",
                        status="error",
                        pill=server_label,
                    )
                else:
                    body = render_oauth_callback_page(
                        heading="Authorization received.",
                        subtitle="You can close this tab and return to Hermes Agent.",
                        status="success",
                        pill=server_label,
                    )
            with suppress(Exception):
                send_callback_html(self, body, status=status)

        def log_message(self, format, *args):
            return

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)  # daemon_threads: never joins an idle socket
    try:
        threading.Thread(
            target=httpd.serve_forever, kwargs={"poll_interval": 0.5}, daemon=True,
            name=f"mcp-oauth-cb-{flow.server_name}").start()
    except Exception:
        # A bound receiver whose serve loop never started is useless: release the socket.
        httpd.server_close()
        raise
    return httpd


def _pinned_loopback(cfg: dict) -> bool:
    oauth = cfg.get("oauth") or {}
    return bool(oauth.get("client_id") and oauth.get("redirect_port"))


def _pinned_redirect_uri(cfg: dict) -> str:
    oauth = cfg.get("oauth") or {}
    host = oauth.get("redirect_host") or "127.0.0.1"
    return f"http://{host}:{oauth['redirect_port']}/callback"


def choose_callback_receiver(
    flow, cfg: dict, client_redirect_uri: Optional[str] = None, public_base: Optional[str] = None,
):
    """Set the redirect consumed by the SDK and return the optional backend HTTP receiver.

    ``public_base`` is where the asking browser reaches this server; its callback route receives the redirect."""
    if _pinned_loopback(cfg):
        flow.redirect_uri = _pinned_redirect_uri(cfg)
        return None
    if client_redirect_uri is not None:
        flow.redirect_uri = _validate_client_redirect_uri(client_redirect_uri)
        return None
    if public_base:
        flow.redirect_uri = (cfg.get("oauth") or {}).get("redirect_uri") or (
            f"{public_base}/api/mcp/oauth/callback/{quote(flow.server_name, safe='')}")
        return None
    httpd = _start_loopback_receiver(flow)
    flow.redirect_uri = f"http://127.0.0.1:{httpd.server_address[1]}/callback"
    return httpd


def _ssh_detail(redirect_uri: str) -> str:
    if not (os.environ.get("SSH_CLIENT") or os.environ.get("SSH_TTY")) or not redirect_uri:
        return ""
    from tools.mcp.auth import _SSH_HINT_LOOPBACK
    parsed = urlparse(redirect_uri)
    return _SSH_HINT_LOOPBACK.format(host=parsed.hostname or "127.0.0.1", port=parsed.port or 0).strip()


@dataclass
class OAuthAttempt:
    """One flow in flight: its URL, callback bridge, and outcome."""

    auth_url: str
    flow: Any
    detail: str = ""

    def poll(self) -> dict[str, Any]:
        snapshot = self.flow.snapshot()
        raw = snapshot.get("status")
        status = raw if raw in ("approved", "error") else "pending"
        tools = [str(t.get("name") or "") for t in (getattr(self.flow, "tools", None) or [])]
        return {"status": status, "error": snapshot.get("error") or "",
                "tools": [t for t in tools if t] if status == "approved" else [],
                "discovery_error": (getattr(self.flow, "discovery_error", "") or "")
                if status == "approved" else ""}


def start(
    server_name: str, *, url_timeout: float = URL_TIMEOUT_SECONDS,
    client_redirect_uri: Optional[str] = None, cfg: Optional[dict] = None,
    env: Optional[dict[str, str]] = None, on_commit: Optional[Callable[[], None]] = None,
    public_base: Optional[str] = None,
) -> OAuthAttempt:
    """Start a card OAuth flow and wait until its authorization URL is published.

    ``cfg`` is an install's in-memory configuration; without it the saved one is authorized."""
    from hermes_cli.mcp_config import _get_mcp_servers
    from hermes_constants import get_hermes_home
    from tools.mcp.auth.flows import DashboardOAuthFlow
    from tui_gateway import mcp_oauth_sessions

    cfg = dict(cfg if cfg is not None else _get_mcp_servers().get(server_name) or {})
    if not cfg:
        raise RuntimeError(f"'{server_name}' is not a configured MCP server")
    if not cfg.get("url"):
        raise RuntimeError(f"'{server_name}' is a stdio server: it takes env keys, not OAuth")
    if cfg.get("headers") and cfg.get("auth") != "oauth":
        raise RuntimeError(f"'{server_name}' uses header/API-key auth, not OAuth")
    cfg["auth"] = "oauth"
    hermes_home = str(get_hermes_home().expanduser().resolve(strict=False))
    flow = DashboardOAuthFlow(
        flow_id=secrets.token_urlsafe(24), server_name=server_name,
        hermes_home=hermes_home, redirect_uri="", reconnect_live=False)
    # Bind the receiver before taking over _ACTIVE: a validation or bind failure must leave the
    # still-running older attempt untouched and uncanceled.
    httpd = choose_callback_receiver(flow, cfg, client_redirect_uri, public_base)
    with _COMMIT_GUARD:
        older = _ACTIVE.get((hermes_home, server_name))
        _ACTIVE[(hermes_home, server_name)] = flow
    try:
        mcp_oauth_sessions.register_flow(flow, httpd=httpd)
        threading.Thread(
            target=run_worker, args=(hermes_home, server_name, cfg, False),
            kwargs={"flow": flow, "on_done": lambda: mcp_oauth_sessions.finish_flow(flow.flow_id),
                    "reuse_saved": True, "origin": "agent",  # only the connectors tool starts here
                    **({"env": env, "on_commit": on_commit} if env or on_commit else {})},
            daemon=True, name=f"mcp-oauth-{server_name}").start()
    except Exception:
        # The replacement never became viable: hand _ACTIVE ownership back (or drop it) so the
        # older attempt is not shadowed by a dead flow, and release the session record this
        # attempt just registered so it stops counting as an active flow.
        with _COMMIT_GUARD:
            if _ACTIVE.get((hermes_home, server_name)) is flow:
                if older is None:
                    _ACTIVE.pop((hermes_home, server_name), None)
                else:
                    _ACTIVE[(hermes_home, server_name)] = older
        flow.mark_error("MCP OAuth setup failed")
        flow.mark_worker_done()
        mcp_oauth_sessions.deregister_flow(flow.flow_id)
        if httpd is not None:
            with suppress(Exception):
                httpd.shutdown()
            with suppress(Exception):
                httpd.server_close()
        raise
    if older is not None and not older.worker_done:
        cancel_attempt(older)
    deadline = time.time() + url_timeout
    while time.time() < deadline:
        snapshot = flow.snapshot()
        if snapshot.get("status") == "approved":
            return OAuthAttempt(auth_url="", flow=flow)  # the saved authorization still works
        if snapshot.get("authorization_url"):
            return OAuthAttempt(
                auth_url=snapshot["authorization_url"], flow=flow,
                detail=_ssh_detail(flow.redirect_uri) if client_redirect_uri is None and not public_base else "")
        if snapshot.get("status") == "error":
            raise _OAuthFlowError(
                snapshot.get("error") or "the OAuth flow failed before authorization",
                failure_class=getattr(flow, "failure_class", None),
            )
        time.sleep(0.05)
    flow.mark_error("Timed out waiting for MCP authorization URL")
    raise TimeoutError(f"timed out waiting for the authorization URL for '{server_name}'")

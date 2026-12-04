"""Transport bring-up for MCPServerTask: stdio spawn (OSV preflight, cached-npx swap, child PID
ledger + death-supervisor registration), Streamable HTTP / SSE connect (preflight, identity header, client certs, OAuth),
protocol negotiation and initial tool discovery. Split from tools/mcp/client.py."""

import asyncio
import codecs
import hashlib
import shutil
import subprocess
import sys
from typing import List, Tuple
from hermes_cli.stderr_timestamp import stamp_line, timestamp
from tools.mcp.models import _env_ref_name, _prepend_path
import json
import logging
import os
import re
import threading
import time
import urllib.parse
import urllib.request
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional, Set
from hermes_constants import get_hermes_home
from utils import atomic_write_text, normalize_proxy_url
from agent.deadline import clamp_timeout
from agent.proxy_bypass import is_loopback_host, should_bypass_proxy
from agent import runtime_cwd as _runtime_cwd
from tools.mcp.errors import _MCP_HTTP_MAX_BODY_BYTES, NonMcpEndpointError, McpCredentialsRejectedError, _apply_identity_header, _credentials_rejected_error, _describe_http_failure, _handshake_answered_with_unsupported_version, _handshake_rejected_as_modern, _is_streamable_http_rejection, _make_http_rejection_recorder, _make_mcp_body_cap_transport, _make_redirect_header_stripper, _resolve_client_cert, _unwrap_exception_group
from tools.mcp.runtime import _filter_mcp_children, _leader_start_time, _orphan_stdio_pid_servers, _orphan_stdio_pids, _stdio_pgids, _stdio_pids, _stdio_starttimes
from hermes_cli.process_identity import own_process_groups, register_child, release_process_groups
from tools.mcp.models import _resolve_tool_timeout
from tools.mcp.errors import node_abi_error
from tools.mcp import events as _events
from tools.mcp import runtime as _lifecycle
from tools.mcp import handlers as _registration

logger = logging.getLogger("tools.mcp.client")
from tools.mcp.models import get_runtime_store
_store = get_runtime_store()
from tools.mcp import models as _models

_PROBE_INITIALIZE_BODY = (  # JSON-RPC ``initialize`` body for the content-type preflight POST
    '{"jsonrpc":"2.0","id":"_probe","method":"initialize","params":{"protocolVersion":"2025-03-26",'
    '"capabilities":{},"clientInfo":{"name":"hermes-probe","version":"0.1"}}}')


def _content_type_base(resp) -> str:
    """``content-type`` header of *resp* without parameters, lowercased."""
    return resp.headers.get("content-type", "").split(";")[0].strip().lower()


def _is_2xx(resp) -> bool:
    return 200 <= resp.status_code < 300


def _present(**kwargs) -> dict:
    """*kwargs* minus the ``None`` values (optional httpx client arguments)."""
    return {k: v for k, v in kwargs.items() if v is not None}


_MIN_HTTP_READ_TIMEOUT = 300.0


def _resolve_http_read_timeout(config: Optional[dict]) -> float:
    """HTTP/SSE read timeout: at least 300s for idle streams, raised to the server's tool timeout when larger."""
    clamped = clamp_timeout(_resolve_tool_timeout(config or {}))
    return max(_MIN_HTTP_READ_TIMEOUT, clamped if clamped is not None else _MIN_HTTP_READ_TIMEOUT)


def _mcp_proxy_mounts(httpx_mod, url: str, ssl_verify, client_cert, server_name: str = "") -> Optional[dict]:
    """Proxy transports for the caller-owned MCP HTTP client, or ``None`` for a direct connect.

    httpx auto-detects proxies only when ``transport is None``
    (``allow_env_proxies = trust_env and transport is None``). The wire-body cap is exactly that
    custom transport, so HTTP_PROXY / HTTPS_PROXY and the OS (Windows-registry / macOS) proxy were
    silently ignored for every HTTP/SSE MCP server: on a network that reaches the MCP host only
    through a proxy, the connect failed with ``All connection attempts failed`` and the server was
    parked. Rebuild httpx's own behaviour as explicit ``mounts`` — same source order (environment
    first, then the OS proxy), ``NO_PROXY`` / platform bypass list respected, ``socks://``
    normalized, and TLS settings identical to the transport they accompany.

    NO_PROXY goes through ``agent.proxy_bypass.should_bypass_proxy`` — the one matcher the LLM
    transport and the gateway adapters use (CIDR ranges and ``*.host`` forms the stdlib check
    does not understand) — plus ``urllib.request.proxy_bypass`` for the OS bypass list
    (Windows ``ProxyOverride`` / macOS exceptions). Loopback is never dialed through a proxy
    (``agent.proxy_bypass.is_loopback_host``), NO_PROXY or not.

    A mount wins over ``transport=`` for the URLs it matches, so each proxy transport is wrapped in
    the same wire-body cap as the direct one. A proxy the installed httpx cannot build (e.g.
    ``socks://`` without socksio) raises here and surfaces as this server's connect error.
    """
    host = urllib.parse.urlsplit(url).hostname or ""
    if not host or is_loopback_host(host) or should_bypass_proxy(url) or urllib.request.proxy_bypass(host):
        return None
    proxies = urllib.request.getproxies()
    mounts: dict = {}
    for scheme in ("http", "https"):
        proxy_url = normalize_proxy_url(proxies.get(scheme) or proxies.get("all"))
        if not proxy_url:
            continue
        # verify/cert apply to the CONNECT+TLS leg, so the proxy transport needs its own copy.
        mounts[f"{scheme}://"] = _make_mcp_body_cap_transport(httpx_mod, httpx_mod.AsyncHTTPTransport(
            proxy=proxy_url, verify=ssl_verify, **_present(cert=client_cert)))
    return mounts or None


def _pgroup_alive(pgid: Optional[int]) -> bool:
    """Signal 0 to the group succeeds iff any member is alive (POSIX only)."""
    try:
        os.killpg(pgid, 0)  # windows-footgun: ok — guarded by AttributeError below
        return True
    except (AttributeError, TypeError, OSError):  # non-POSIX / pgid None / gone
        return False


class LiveEndpointUnavailable(ConnectionError):
    """A declared runtime file did not provide a usable live endpoint."""


def _live_endpoint(server_name: str) -> Optional[tuple[str, dict]]:
    from agent.redact import register_vault_redaction_value
    from hermes_platform import declaration
    from hermes_platform.host import facts
    from hermes_platform.resolver.app import AppResolver
    from tools.mcp.errors import liveness_for

    live = liveness_for(server_name)
    if live.kind != "server_json":
        return None
    decl = declaration.lookup(server_name)
    definition = decl.app_for(facts.os_family()) if decl is not None else None
    endpoint = AppResolver(live.app_definition(definition)).endpoint() if definition is not None else None
    if endpoint is None:
        raise LiveEndpointUnavailable(f"MCP server '{server_name}' has no usable live endpoint")
    if endpoint.token:
        register_vault_redaction_value(endpoint.token)
    headers = {"Authorization": f"Bearer {endpoint.token}"} if endpoint.token else {}
    return endpoint.url, headers


def _http_endpoint(server_name: str, config: dict) -> tuple[str, dict]:
    """URL + configured headers, overlaid by a ``server_json`` live endpoint's URL and bearer."""
    url, headers = config["url"], dict(config.get("headers") or {})
    live = _live_endpoint(server_name)
    if live is not None:
        url, live_headers = live
        headers.update(live_headers)
    return url, headers


def _stdio_launch(config: dict) -> tuple:
    """(command, env, cwd) a stdio child is spawned with, resolved in the current profile's scope."""
    command, env = _resolve_stdio_command(config["command"], _build_safe_env(config.get("env")))
    # A stdio child inherits this process's cwd when none is configured. Hosted sessions (ACP,
    # gateway) pin a logical cwd via agent.runtime_cwd; without it the child resolves relative
    # paths against the daemon's launch dir, not the session workspace. Explicit config always
    # wins; an existing session/TERMINAL_CWD anchor becomes the default; else native (None).
    # The resolved default is fixed for the connection's lifetime.
    cwd = config.get("cwd")
    if cwd is None:
        cwd = _runtime_cwd.resolve_context_cwd() or None
    return command, env, cwd


def _connect_inputs(server_name: str, config: dict) -> tuple[list, set]:
    """What a connection is opened with, resolved in the current profile's scope: stdio
    ``[command, env, cwd]``; HTTP ``[url, headers]`` after the live endpoint and the identity
    header. The owner hashes this very list and an adopter recomputes it, so both digests are
    built from one code path. Also returns the configured header names (HTTP only), captured
    before the identity header is merged in, for the strict-redirect boundary."""
    if "url" in config:
        url, headers = _http_endpoint(server_name, config)
        configured_header_names = {key.lower() for key in headers}
        return [url, _apply_identity_header(server_name, config, headers)], configured_header_names
    return list(_stdio_launch(config)), set()


def _sdk_unavailable_error(server_name: str) -> ImportError:
    """The connect error when the core ``mcp`` SDK did not import: its own cause when the import
    failed (a broken or mid-update install, retried on the next connect), else not installed."""
    from tools.mcp import connection as _conn  # health: allow PLC0415 -- avoid connection<->transport cycle
    cause = _conn._MCP_SDK_IMPORT_ERROR
    if cause:
        return ImportError(f"MCP server '{server_name}' requires the 'mcp' Python SDK, but importing it "
                           f"failed ({cause}). It is retried on the next connect; if this persists, "
                           "run `hermes pm repair`.")
    return ImportError(f"MCP server '{server_name}' requires the 'mcp' Python SDK, but it is not "
                       "installed. Run `hermes setup` to install MCP support, then retry.")


class MCPServerTransportMixin:
    """Methods of :class:`tools.mcp.connection.MCPServerTask` (mixed in; relies on its attributes)."""

    def _advertises_tools(self) -> bool:
        """False only when captured capabilities omit ``tools`` (prompt-/resource-only servers,
        where ``tools/list`` raises -32601); True without capability info (legacy fallback).

        Per the MCP spec, ``InitializeResult.capabilities.tools`` is non-None iff the server implements the
        ``tools/*`` request family. Prompt-only or resource-only servers omit it, and calling ``tools/list``
        against them raises ``MCPError(-32601 Method not found)`` — which previously killed the connection
        during discovery and made every keepalive fail. (Ported from anomalyco/opencode#31271.)
        """
        caps = getattr(self.initialize_result, "capabilities", None)
        return caps is None or getattr(caps, "tools", None) is not None

    def _session_kwargs(self) -> dict:
        """ClientSession kwargs: client identity, sampling, elicitation, notification + logging callbacks."""
        from tools.mcp import connection as _conn  # health: allow PLC0415 -- avoid connection<->transport cycle
        kwargs = {}
        for handler in (self._sampling, self._elicitation):
            if handler:
                kwargs.update(handler.session_kwargs())
        if _conn._MCP_NOTIFICATION_TYPES and _conn._MCP_MESSAGE_HANDLER_SUPPORTED:
            kwargs["message_handler"] = self._make_message_handler()
        if _conn._MCP_LOGGING_CALLBACK_SUPPORTED:
            kwargs["logging_callback"] = self._make_logging_callback()
        if _conn._client_session_accepts("client_info"):
            # Servers key logs/behaviour on clientInfo; the SDK default is "mcp"/"0.1.0".
            from mcp.types import Implementation
            from hermes_cli.version_info import get_version_info
            kwargs["client_info"] = Implementation(name="hermes-agent", version=get_version_info().base_version)
        return kwargs

    async def _negotiate_session(self, session, connect_timeout: float):
        """Negotiate protocol era: ``auto`` probes ``server/discover`` first (2026-07-28) and falls back
        to ``initialize`` for 2025/2024 servers; ``legacy`` is handshake-only. Timeouts never fall back."""
        def call(method: str):
            return asyncio.wait_for(getattr(session, method)(), timeout=connect_timeout)

        async def attempt(primary, fallback, should_fallback, log_fmt, *log_extra):
            from tools.mcp import connection as _conn  # health: allow PLC0415 -- avoid connection<->transport cycle
            try:
                return await call(primary)
            except Exception as exc:
                if isinstance(exc, asyncio.TimeoutError) or not should_fallback(exc):
                    raise
                logger.info(log_fmt, self.name, exc, *log_extra)
                try:
                    return await call(fallback)
                except Exception as fallback_exc:
                    if (isinstance(fallback_exc, asyncio.TimeoutError)
                            or not _handshake_answered_with_unsupported_version(fallback_exc if fallback == "initialize" else exc)):
                        raise
                    logger.info(
                        "MCP server '%s': completing handshake at %s, the version this client offered",
                        self.name,
                        _conn.LATEST_HANDSHAKE_VERSION,
                    )
                    return await asyncio.wait_for(
                        self._complete_handshake_at_offered_version(session),
                        timeout=connect_timeout,
                    )

        mode = str((self._config or {}).get("protocol", "auto")).lower().strip()
        if mode in ("legacy", "handshake"):
            return await call("initialize")
        if mode not in ("auto", "stateless", "modern", "2026-07-28"):
            logger.warning("MCP server '%s': unknown protocol=%r — treating as 'auto' (valid: auto, stateless, legacy)", self.name, mode)
        if not hasattr(session, "discover"):
            return await call("initialize")
        return await attempt(
            "discover",
            "initialize",
            lambda exc: not self._credentials_rejection_recorded(),
            "MCP server '%s': server/discover rejected (%s) under protocol=%s — falling back to legacy initialize",
            mode,
        )

    async def _complete_handshake_at_offered_version(self, session):
        """Re-run the legacy ``initialize`` exchange the SDK already proved works against this server and
        adopt its result pinned to the version WE offered (#113359). ``ClientSession.initialize()`` raises
        on a ``protocolVersion`` outside its handshake set even though the server answered 200, and a
        stateless server that echoes 2026-07-28 to every offer has no ``server/discover`` — so this is the
        only way to reach ``notifications/initialized`` and ``tools/list``. Pinning to the offered version
        keeps later requests legacy-shaped (envelope and MCP-Protocol-Version header), the form the
        handshake itself just proved the server accepts. The returned result keeps the server's own
        version for logging/diagnostics."""
        from tools.mcp import connection as _conn  # health: allow PLC0415 -- avoid connection<->transport cycle
        from mcp import types  # late: keeps the SDK import lazy
        offered = _conn.LATEST_HANDSHAKE_VERSION
        build_caps = getattr(session, "_build_capabilities", None)
        capabilities = build_caps(offered) if callable(build_caps) else types.ClientCapabilities()
        client_info = getattr(session, "_client_info", None) or types.Implementation(name="hermes-agent", version="0")
        result = await session.send_request(
            types.InitializeRequest(params=types.InitializeRequestParams(
                protocolVersion=offered, capabilities=capabilities, clientInfo=client_info)),
            types.InitializeResult)
        session.adopt(result.model_copy(update={"protocol_version": offered}))
        await session.send_notification(types.InitializedNotification())
        return result

    async def _serve_session(self, session, connect_timeout: float,
                             label: str = "", mark_lifecycle: bool = False) -> str:
        """Handshake, discover, publish readiness, then serve until a lifecycle event. Clears stale
        breaker state but leaves the session UNPROVEN: flapping transports handshake fine and drop
        moments later, so only keepalive/tool-call success clears the reconnect budget."""
        self.initialize_result = await self._negotiate_session(session, connect_timeout)
        self._reconnecting = False
        self.session = session
        if mark_lifecycle:
            self._mark_lifecycle_started()
        await self._discover_tools()
        self._ready.set()
        self._ever_connected = True
        _models._reset_server_error(self.name)
        # Session is live again: clear any breaker state from a prior outage so the first call after
        # recovery isn't gated on a stale consecutive-failure count (#16788).
        # A completed handshake alone is NOT proof of health: a flapping transport can handshake fine and
        # drop moments later, forever (#62212). The session must prove itself (keepalive success, a
        # successful tool call, or — stdio without a keepalive — surviving a full default interval
        # idle with the child alive) before the reconnect budget is cleared — see _mark_session_proven.
        # Session is live again: clear any breaker state from a prior outage so the first call after
        # recovery isn't gated on a stale consecutive-failure count (#16788).
        # Unproven until keepalive/tool-call success (#62212).
        # Session is live again: clear any breaker state from a prior outage so the first call after
        # recovery isn't gated on a stale failure count (#16788).
        # Unproven until keepalive/tool-call success (#62212).
        # Session is live again: clear any breaker state from a prior outage so the first call after
        # recovery isn't gated on a stale consecutive-failure count (#16788).
        # Unproven until keepalive/tool-call success (#62212).
        self._session_proven = False
        events_task = _events.start_refresh_task(self)
        try:
            reason = await self._wait_for_lifecycle_event()
        finally:
            if events_task is not None:
                events_task.cancel()
        if reason in ("reconnect", "shutdown"):
            # Withdraw the closing session before its transport teardown runs, not after (run() clears
            # it only once the exits return, which can take seconds): admission dispatches on any
            # published session, so a call arriving in that window would land on the dead one instead
            # of waiting for the fresh session. ``_ready`` stays set for _reconnect_or_reraise_group.
            self.session = None
        if label and reason == "reconnect":
            logger.info("MCP server '%s': reconnect requested — tearing down %s session", self.name, label)
        return reason

    async def _serve_transport(self, transport_cm, label: str, connect_timeout: float) -> str:
        """Open *transport_cm*, wrap its streams in a ClientSession and serve it. Streams are indexed,
        not unpacked (mcp 1.x yields a 3-tuple, 2.x a pair); a TaskGroup drop maps to ``"reconnect"``."""
        from tools.mcp import connection as _conn  # health: allow PLC0415 -- avoid connection<->transport cycle
        try:
            async with transport_cm as _streams:
                async with _conn.ClientSession(_streams[0], _streams[1], **self._session_kwargs()) as session:
                    return await self._serve_session(session, connect_timeout, label)
        except BaseExceptionGroup as _eg:
            return self._reconnect_or_reraise_group(_eg)

    # ------------------------------------------------------------------ stdio

    def _track_spawned_children(self, new_pids: set[int]) -> None:
        """Ledger the freshly spawned stdio children (pids, pgids, machine spawn ledger). pgids are
        captured while alive (getpgid fails after exit; the sweep needs them for reparented descendants)."""
        new_pgids: dict[int, int] = {}
        new_starts: dict[int, int] = {}
        for pid in new_pids:
            try:
                new_pgids[pid] = os.getpgid(pid)
            except ProcessLookupError:
                # Raced and already exited. The SDK spawns with start_new_session=True, so the
                # child was its own group leader (pgid == pid): keep that group covered — any
                # descendant it left behind still has to be reaped; the prune forgets the group
                # once nothing in it is alive.
                new_pgids[pid] = pid
            except (AttributeError, OSError):  # Windows (os.getpgid is POSIX-only)
                pass
            # Record the leader's start time so a later sweep can detect PID/PGID
            # recycling before signalling (see _stdio_starttimes, #43044).
            start = _leader_start_time(pid)
            if start is not None:
                new_starts[pid] = start
        with _store.lock:
            _stdio_pids.update(dict.fromkeys(new_pids, self.name))
            _stdio_pgids.update(new_pgids)
            _stdio_starttimes.update(new_starts)
        # Machine spawn ledger (startup sweeps reap orphans after an unclean exit); best-effort.
        for _pid in new_pids:
            try:
                register_child(_pid, "mcp-helper")
            except Exception:
                logger.debug("spawn-ledger register_child failed for MCP helper pid %s", _pid, exc_info=True)
        # Hand the pgroups to the shared parent-death supervisor so an ungraceful exit of this
        # process (kill -9, crash, force-quit) can't leave this server — or its descendants, e.g.
        # mcp-remote's spawned `node` — running forever. The graceful paths (shutdown,
        # _kill_orphaned_mcp_children) still reap as before; this only covers when they never run.
        own_process_groups(new_pgids.values())

    def _release_spawned_children(self, new_pids: set[int]) -> None:
        """Drop the ledger entries; a child (or its pgroup) still alive means SDK teardown failed
        (common on mid-way cancel on Linux: setsid() children escape) — mark it orphaned for the sweep."""
        from gateway.status import _pid_exists
        # Groups with nothing left alive; the supervisor forgets them after the lock is released.
        # Groups still alive stay registered on purpose, so the supervisor still reaps them if this
        # process dies before the orphan sweep runs.
        released_pgids: list = []
        with _store.lock:
            for pid in new_pids:
                _stdio_pids.pop(pid, None)
                # Windows-safe pid probe; the child may be gone while descendants remain in its pgroup.
                if _pid_exists(pid) or _pgroup_alive(_stdio_pgids.get(pid)):
                    _orphan_stdio_pids.add(pid)
                    _orphan_stdio_pid_servers[pid] = self.name
                else:  # nothing to reap — drop the pgid so PID reuse can't surface stale pgroup state
                    dropped = _stdio_pgids.pop(pid, None)
                    if dropped is not None:
                        released_pgids.append(dropped)
                    _stdio_starttimes.pop(pid, None)
        release_process_groups(released_pgids)

    async def _run_stdio(self, config: dict):
        """Run the server using stdio transport."""
        from tools.mcp import connection as _conn  # health: allow PLC0415 -- avoid connection<->transport cycle
        from tools.context import require_host_feature
        require_host_feature("mcp_stdio", f"MCP server '{self.name}' (stdio)")
        if config.get("identity_header") is not None:  # copy-pasted HTTP block: warn, don't mislead
            logger.warning("MCP server '%s': identity_header is only supported on "
                           "HTTP/SSE transports — ignored for stdio servers", self.name)
        if not _conn._ensure_mcp_sdk():
            raise _sdk_unavailable_error(self.name)
        command = config.get("command")
        if not command:
            raise ValueError(f"MCP server '{self.name}' has no 'command' in config")
        inputs, _ = _connect_inputs(self.name, config)
        # Hash the inputs this attempt spawns with, never a second resolution of them.
        self._resolved_identity = _registration._identity_digest(inputs)
        command, safe_env, stdio_cwd = inputs
        # OSV malware preflight, then the cached-npx swap (ordering enforced there).
        command, args = await _conn._preflight_stdio_command(self.name, command, config.get("args", []))
        server_params = _conn.StdioServerParameters(
            command=command, args=args, env=safe_env or None, cwd=stdio_cwd,
            # Windows pipes can split non-UTF-8 bytes at chunk boundaries; substitute, don't raise.
            encoding_error_handler="replace")
        # Windows has no POSIX parent-death supervisor / killpg safety net (#61059): when this
        # process dies ungracefully (crash, force-quit), the stdio child trees — npx.cmd →
        # node.exe — survive as orphans with ParentId=null and pile up across restarts. Attaching
        # THIS process to a KILL_ON_JOB_CLOSE job before the spawn makes every child (and
        # grandchild) created after it die with the parent at the kernel level, so no orphan can
        # outlive us. Idempotent; BREAKAWAY_OK keeps deliberate breakaway children escaping.
        # Self-guards: a cheap no-op returning False on non-Windows.
        try:
            from hermes_cli.process_identity import attach_self_to_kill_on_close_job
            attach_self_to_kill_on_close_job()
        except Exception:
            logger.debug("job-object self-attach failed before stdio spawn", exc_info=True)
        # Reap orphans of prior attempts first (else retries pile up zombie pairs); unscoped on purpose;
        # off-loop because the reaper blocks up to 2s.
        await asyncio.to_thread(_lifecycle._kill_orphaned_mcp_children)
        pids_before = _lifecycle._snapshot_child_pids()  # so the new child can be identified after spawn
        # Reap any orphaned subprocesses from prior failed connection attempts before spawning a new one.
        # Without this, each retry in the run() reconnect loop spawns a fresh process pair while the
        # previous failed pair lingers — leading to rapid zombie accumulation (see #57355, #57228). The
        # unscoped sweep also opportunistically reaps orphans left by *other* servers that never reconnect;
        # per-server filtering via ``server_name`` remains available for scoped call sites. Run in a worker
        # thread: the reaper blocks up to 2s (SIGTERM → wait → SIGKILL) when orphans exist, which would
        # otherwise stall the shared MCP event loop.
        new_pids: set = set()
        # Subprocess stderr goes to ~/.hermes/logs/mcp-stderr.log so banners can't corrupt the TUI.
        _write_stderr_log_header(self.name)
        stderr = _StderrTee(_get_mcp_stderr_log())
        try:
            async with _conn.stdio_client(server_params, errlog=stderr.sink) as (read_stream, write_stream):
                # New PIDs for force-kill cleanup, minus non-MCP children (slash_worker, LSP) racing
                # into the window: they share the TUI's pgid — leaking them would killpg() the TUI.
                new_pids = _filter_mcp_children(_lifecycle._snapshot_child_pids() - pids_before)
                if new_pids:
                    self._track_spawned_children(new_pids)
                self._stdio_child_pids = set(new_pids)  # so in-flight calls fail fast when the child dies
                async with _conn.ClientSession(read_stream, write_stream, **self._session_kwargs()) as session:
                    # Bound the handshake here (``connect_timeout`` only bounds the caller's ``.result()``):
                    # a server that never answers ``initialize`` would leak child + pipes per retry until EMFILE.
                    connect_timeout = float(config.get("connect_timeout", _models._DEFAULT_CONNECT_TIMEOUT))
                    return await self._serve_session(session, connect_timeout, mark_lifecycle=True)
        except Exception as exc:
            # The SDK only sees "Connection closed"; the child's stderr says why (#124264).
            abi_error = node_abi_error(self.name, await asyncio.to_thread(stderr.close))
            if abi_error is not None:
                raise abi_error from exc
            raise
        finally:  # clean exit, exceptions AND cancellation
            stderr.close(timeout=0)
            if new_pids:
                self._release_spawned_children(new_pids)

    # ------------------------------------------------------------------- HTTP

    async def _preflight_content_type(self, url: str, *, headers: Optional[dict] = None,
                                      ssl_verify: bool = True, client_cert=None, timeout: float = 5.0,
                                      strict_redirect_headers: bool = False) -> None:
        """Probe *url* before the SDK connects: a plain web page would make the SDK sit out the full
        ``connect_timeout`` before an opaque ``CancelledError``; this raises NonMcpEndpointError within
        ``timeout``. Allow-list based: only a 2xx with a definite non-MCP content type is rejected, and
        only after a JSON-RPC ``initialize`` POST also fails to look like MCP (some servers serve a UI
        on GET but speak MCP via POST). Anything else passes — the handshake stays the source of truth.
        Own httpx client, OUTSIDE the SDK's anyio task group, so the error isn't group-wrapped."""
        try:
            import httpx as _httpx
        except ImportError:
            return  # No httpx → skip probe; SDK import would have failed first.

        def _non_mcp_2xx(resp) -> bool:
            # Only judge 2xx (4xx/5xx may be an auth challenge); no content type advertised → trust the SDK.
            ct = _content_type_base(resp)
            return _is_2xx(resp) and bool(ct) and ct not in self._MCP_CONTENT_TYPES
        probe_headers = dict(headers) if headers else {}
        # Same route as the SDK client: TLS on an explicit transport (which also turns off httpx's own
        # env proxy auto-detection) plus the repo's proxy mounts, so the probe and the handshake agree.
        # Same redirect boundary as the transport client too: httpx strips Authorization on a
        # cross-origin hop natively, but forwards every other configured header verbatim — under
        # strict_redirect_headers those must not leave the configured origin on the probe either.
        probe_transport = _httpx.AsyncHTTPTransport(verify=ssl_verify, **_present(cert=client_cert))
        _build_client = _make_redirect_header_stripper(
            _httpx, _httpx.URL(url), strict=strict_redirect_headers,
            configured_header_names={key.lower() for key in probe_headers})
        try:
            async with _build_client(
                    follow_redirects=True, timeout=_httpx.Timeout(timeout), transport=probe_transport,
                    **_present(mounts=_mcp_proxy_mounts(_httpx, url, ssl_verify, client_cert, self.name))) as client:
                resp = await client.head(url, headers=probe_headers)  # cheapest; GET on 405/501
                if resp.status_code in (405, 501):
                    resp = await client.get(url, headers=probe_headers)
                # Non-MCP content type on HEAD/GET: try a JSON-RPC POST so POST-only servers pass.
                if _non_mcp_2xx(resp):
                    post_resp = await client.post(
                        url, content=_PROBE_INITIALIZE_BODY,
                        headers={**probe_headers, "Content-Type": "application/json",
                                 "Accept": "application/json, text/event-stream"})
                    if _is_2xx(post_resp) and _content_type_base(post_resp) in self._MCP_CONTENT_TYPES:
                        resp = post_resp
        except _httpx.HTTPError:
            return  # DNS/connect/timeout/transport error — let the SDK try.
        if not _non_mcp_2xx(resp):
            return
        ct_base = _content_type_base(resp)
        from agent.redact import redact_sensitive_text  # error text reaches the model: no ?token= credential
        shown = redact_sensitive_text(str(url), redact_url_credentials=True)
        raise NonMcpEndpointError(f"MCP server '{self.name}' at {shown} returned Content-Type '{ct_base}', not an MCP "
            f"response (expected one of: {', '.join(self._MCP_CONTENT_TYPES)}). The URL most likely "
            "points at a web page rather than an MCP endpoint — check it resolves to a Streamable "
            "HTTP / SSE endpoint (e.g. https://host/mcp, not https://host/).")

    def _reconnect_or_reraise_group(self, eg: BaseExceptionGroup) -> str:
        """Map an SDK transport TaskGroup failure to a clean ``"reconnect"``: HTTP/SSE stream pumps run in an anyio
        TaskGroup, so a transient drop escapes as a ``BaseExceptionGroup`` that would otherwise park the server for
        300s over a sub-second glitch. Re-raise when it is not one: shutdown in progress (``_shutdown_event`` is
        set before cancel), KeyboardInterrupt/SystemExit or a real CancelledError in the group, or no live session
        this attempt (``_ready`` unset — connect failures must back off, not hot-loop).

        Streamable-HTTP / SSE transports run their stream pump inside an anyio TaskGroup. A transient stream
        drop (idle timeout, brief backend blip, server-side TCP close) surfaces as a ``BaseExceptionGroup``
        escaping the transport context manager. Left unwrapped it reaches ``run()``'s error path, which
        applies exponential backoff and eventually *parks* the server for 300s and deregisters its tools — a
        multi-minute tool outage for what is usually a sub-second glitch while the POST path stays healthy
        (issue #66092).
        - the group carries a ``KeyboardInterrupt`` / ``SystemExit`` — fatal signals must propagate to the
        interpreter, never be converted into a reconnect; - the group carries a real ``CancelledError``
        (task cancellation must propagate to asyncio, mirroring the ``run()`` guard for #9930); - we never
        reached a live session this attempt (``_ready`` unset) — a connect/handshake failure SHOULD fall
        through to ``run()``'s backoff rather than hot-loop reconnects against a broken endpoint.
        """
        if (self._shutdown_event.is_set()
                or eg.split((KeyboardInterrupt, SystemExit))[0] is not None
                or eg.split(asyncio.CancelledError)[0] is not None
                or not self._ready.is_set()):
            raise eg
        logger.debug("MCP server '%s': transport TaskGroup exited after a live session "
                     "(%r) — reconnecting immediately instead of backing off", self.name, eg)
        return "reconnect"

    def _build_oauth_auth(self, url: str, config: dict):
        """OAuth 2.1 PKCE via the central MCPOAuthManager (one provider reused across reconnects and
        CLI paths). Setup failures re-raise (after a warning) so only this server is reported failed."""
        if self._auth_type != "oauth":
            return None
        try:
            from tools.mcp.auth.coordinator import get_manager
            return get_manager().get_or_build_provider(self.name, url, config.get("oauth"))
        except Exception as exc:
            logger.warning("MCP OAuth setup failed for '%s': %s", self.name, exc)
            raise

    def _sse_transport(self, url: str, headers: dict, connect_timeout: float,
                       ssl_verify, client_cert, oauth_auth, strict_cfg_headers: bool,
                       *, read_timeout: Optional[float] = None):
        """``sse_client`` context manager for ``transport: sse`` entries."""
        from tools.mcp import connection as _conn  # health: allow PLC0415 -- avoid connection<->transport cycle
        if strict_cfg_headers:  # fail closed: SSE cannot enforce the redirect boundary
            raise ValueError(f"MCP server '{self.name}': strict_redirect_headers is "
                             "not supported on the SSE transport.")
        if _conn.sse_client is None:
            raise ImportError(f"MCP server '{self.name}' requires SSE transport but "
                              "mcp.client.sse.sse_client is not available. "
                              "Upgrade the mcp package to get SSE support.")
        effective_read = _resolve_http_read_timeout(getattr(self, "_config", None)) if read_timeout is None else read_timeout
        sse_kwargs: dict = {"url": url, "headers": headers or None, "timeout": float(connect_timeout),
                            "sse_read_timeout": effective_read, **_present(auth=oauth_auth)}
        # Always own the client: the httpx_client_factory forwards the SDK's (headers, auth, timeout),
        # installs the wire-body cap, layers TLS on the inner transport (client-level verify/cert are
        # inert once a custom transport= is passed) and re-adds the proxy mounts that custom transport
        # would otherwise suppress. Client MUST come from the SDK's httpx (httpx2 on mcp >= 2.0).
        _httpx_mod = _conn.sdk_httpx()
        def _sse_client_factory(headers=None, timeout=None, auth=None):
            from tools.mcp import connection as _conn  # health: allow PLC0415 -- avoid connection<->transport cycle
            inner_transport = _httpx_mod.AsyncHTTPTransport(verify=ssl_verify, **_present(cert=client_cert))
            return _httpx_mod.AsyncClient(
                follow_redirects=True,
                timeout=timeout if timeout is not None else _httpx_mod.Timeout(30.0, read=effective_read),
                event_hooks={"response": [_make_http_rejection_recorder(self._http_rejection)]},
                transport=_make_mcp_body_cap_transport(_httpx_mod, inner_transport),
                **_present(mounts=_mcp_proxy_mounts(_httpx_mod, url, ssl_verify, client_cert, self.name),
                           headers=headers, auth=auth))
        sse_kwargs["httpx_client_factory"] = _sse_client_factory
        return _conn.sse_client(**sse_kwargs)

    def _streamable_http_transport(self, url: str, headers: dict, connect_timeout: float,
                                   ssl_verify, client_cert, oauth_auth,
                                   strict_cfg_headers: bool, configured_header_names: set,
                                   *, read_timeout: Optional[float] = None):
        """Streamable HTTP context manager: mcp >= 1.24.0 gets a caller-owned httpx client; on the
        deprecated API (mcp < 1.24.0) the SDK owns the client."""
        from tools.mcp import connection as _conn  # health: allow PLC0415 -- avoid connection<->transport cycle
        if not _conn._MCP_NEW_HTTP:
            if strict_cfg_headers:  # fail closed: without an owned client redirects can't be hooked
                raise ImportError(f"MCP server '{self.name}' requires mcp >= 1.24.0 to "
                                  "enforce the portable redirect-header boundary "
                                  "(strict_redirect_headers). Upgrade the mcp package.")
            return _conn.streamablehttp_client(url, headers=headers, timeout=float(connect_timeout), verify=ssl_verify,
                                               **_present(auth=oauth_auth))
        # Explicit AsyncClient matching the SDK's create_mcp_http_client defaults; MUST come from the
        # SDK's httpx (httpx2 on mcp >= 2.0) since the SDK sends its own Requests through it.
        httpx = _conn.sdk_httpx()
        effective_read = _resolve_http_read_timeout(getattr(self, "_config", None)) if read_timeout is None else read_timeout
        _build_client = _make_redirect_header_stripper(
            httpx, httpx.URL(url), strict=strict_cfg_headers, configured_header_names=configured_header_names)
        # verify/cert live on the inner transport: a custom transport= makes client-level TLS kwargs
        # inert — and suppresses httpx's own proxy auto-detection, hence the explicit mounts=.
        inner_transport = httpx.AsyncHTTPTransport(verify=ssl_verify, **_present(cert=client_cert))
        client_kwargs: dict = {"follow_redirects": True,
                               "timeout": httpx.Timeout(float(connect_timeout), read=effective_read),
                               **({"headers": headers} if headers else {}),
                               "event_hooks": {"response": [_make_http_rejection_recorder(self._http_rejection)]},
                               "transport": _make_mcp_body_cap_transport(httpx, inner_transport),
                               **_present(mounts=_mcp_proxy_mounts(httpx, url, ssl_verify, client_cert, self.name),
                                          auth=oauth_auth)}

        @asynccontextmanager
        async def _owned_client_streams():  # the SDK skips cleanup when http_client is provided
            from tools.mcp import connection as _conn  # health: allow PLC0415 -- avoid connection<->transport cycle
            async with _build_client(**client_kwargs) as http_client:
                # Without max_sse_event_size the SDK parses each event against httpx2's 1 MiB default,
                # a tighter second cap under our wire cap: a large tools/list or tool result (an
                # editor screenshot) failed outright.
                async with _conn.streamable_http_client(url, http_client=http_client,
                                                        max_sse_event_size=_MCP_HTTP_MAX_BODY_BYTES) as streams:
                    yield streams
        return _owned_client_streams()

    def _credentials_rejection(self, handshake_before) -> Optional[McpCredentialsRejectedError]:
        """The verdict for a 401/403 the recorder saw while this attempt connected with configured
        header credentials, else None. OAuth is excluded: its provider takes the 401 inside its own
        flow, and the hook records it too. ``initialize_result`` marks a finished handshake, not
        ``session`` (``tools.mcp.health`` clears that mid-session): ``_negotiate_session`` assigns a
        new object only on success, so a 401 on a later call is no verdict on connecting."""
        if not self._credentials_rejection_recorded() or self.initialize_result is not handshake_before:
            return None
        return _credentials_rejected_error(self.name, self._http_rejection)

    def _credentials_rejection_recorded(self) -> bool:
        """Whether this attempt's configured header credentials drew a 401/403 (OAuth excluded). With
        no configured header nothing the user configured was refused (a headerless or mTLS-only
        server's 403): the ordinary permanent park and its scheduled self-probes apply."""
        return (self._auth_type != "oauth" and self._sends_header_credentials
                and self._http_rejection.get("status") in (401, 403))

    async def _serve_sse(self, common: tuple, connect_timeout: float, handshake_before,
                         *, read_timeout: Optional[float] = None):
        """Serve over SSE; a 401/403 to the configured header credentials parks like Streamable HTTP's."""
        try:
            return await self._serve_transport(
                self._sse_transport(*common, read_timeout=read_timeout), "SSE", connect_timeout)
        except Exception as exc:
            rejected = self._credentials_rejection(handshake_before)
            if rejected is not None:
                raise rejected from exc
            raise

    async def _run_http(self, config: dict):
        """Run the server using HTTP/StreamableHTTP (or SSE) transport."""
        from tools.mcp import connection as _conn  # health: allow PLC0415 -- avoid connection<->transport cycle
        if not _conn._ensure_mcp_sdk():
            raise _sdk_unavailable_error(self.name)
        if not _conn._MCP_HTTP_AVAILABLE:
            cause = _conn._MCP_HTTP_IMPORT_ERROR
            raise ImportError(f"MCP server '{self.name}' requires HTTP transport but "
                              "mcp.client.streamable_http is not available"
                              + (f" ({cause})" if cause else "") + ". "
                              "Upgrade the mcp package to get HTTP support.")
        # Agent Plugins v1 strict_redirect_headers: configured headers MUST NOT follow a cross-origin
        # redirect — their names are captured BEFORE client-generated headers are merged in.
        inputs, configured_header_names = _connect_inputs(self.name, config)
        # Hash the endpoint this attempt connects to: a second read of the runtime file could
        # publish another endpoint's identity alongside this session.
        self._resolved_identity = _registration._identity_digest(inputs)
        self._sends_header_credentials = bool(configured_header_names)  # a 401/403 can judge only these
        url, headers = inputs
        logger.debug("MCP server '%s': connecting to %s", self.name, url)
        self._http_rejection = {}  # last 4xx/5xx the owned client saw this attempt (recorder hook)
        mode = str(config.get("protocol", "auto")).lower().strip()
        if mode in ("legacy", "handshake") and not any(key.lower() == "mcp-protocol-version" for key in headers):
            headers["mcp-protocol-version"] = _conn.LATEST_HANDSHAKE_VERSION
        connect_timeout = config.get("connect_timeout", _models._DEFAULT_CONNECT_TIMEOUT)
        read_timeout = _resolve_http_read_timeout(config)
        common = (url, headers, connect_timeout, config.get("ssl_verify", True), _resolve_client_cert(self.name, config),
                  self._build_oauth_auth(url, config), bool(config.get("strict_redirect_headers")))
        handshake_before = self.initialize_result
        if config.get("transport") == "sse":
            return await self._serve_sse(common, float(connect_timeout), handshake_before, read_timeout=read_timeout)
        if self._sse_fallback:
            # A prior connect already proved this server SSE-only: skip the doomed Streamable
            # HTTP attempt on reconnects instead of flapping into the retry budget.
            logger.info("MCP server '%s': using latched SSE fallback transport", self.name)
            return await self._serve_sse(common, float(connect_timeout), handshake_before, read_timeout=read_timeout)
        transport = self._streamable_http_transport(*common, configured_header_names, read_timeout=read_timeout)
        label = "HTTP" if _conn._MCP_NEW_HTTP else "legacy HTTP"
        try:
            return await self._serve_transport(transport, label, float(connect_timeout))
        except Exception as exc:
            rejected = self._credentials_rejection(handshake_before)
            if rejected is not None:
                raise rejected from exc
            # The SDK folds a non-2xx it cannot parse into ``-32603 Server returned an error response``;
            # the recorder hook kept the status/URL/body the server actually sent (#114350, #113359).
            http_detail = _describe_http_failure(exc, self._http_rejection)
            # SSE-only servers (or their load balancers) reject the Streamable HTTP chunked
            # ``initialize`` POST — with a 400-family status or an opaque SDK INTERNAL_ERROR —
            # previously a permanent failure with 0 active tools unless the user set
            # ``transport: sse`` (#53676, #104343). Retry over SSE on the initial connect, as
            # the MCP spec's transport-fallback behavior describes. Never on reconnect after a
            # proven session (``_ever_connected``: a genuine rejection on an established
            # transport must not silently switch transports), never on a timeout (not a
            # transport mismatch — ``_is_streamable_http_rejection`` matches neither), and never
            # with ``strict_redirect_headers`` (SSE cannot enforce that boundary).
            if (self._ever_connected or common[-1] or not _is_streamable_http_rejection(exc)):
                if http_detail != str(_unwrap_exception_group(exc)):  # opaque SDK error + a recorded rejection
                    raise ConnectionError(f"MCP server '{self.name}': Streamable HTTP connect failed "
                                          f"({http_detail})") from exc
                raise
            logger.warning(
                "MCP server '%s': Streamable HTTP rejected the initial connect (%s) — retrying "
                "over SSE. If this connects, set `transport: sse` for this server in config.yaml "
                "to skip the failed attempt on future startups.",
                self.name, http_detail)
            try:
                self._sse_fallback = True
                return await self._serve_transport(
                    self._sse_transport(*common, read_timeout=read_timeout), "SSE", float(connect_timeout))
            except Exception as sse_exc:
                if self._ever_connected:  # SSE session was live and dropped: transient, keep the latch
                    raise
                self._sse_fallback = False
                rejected = self._credentials_rejection(handshake_before)
                if rejected is not None:  # the SSE endpoint refused the configured credentials
                    raise rejected from sse_exc
                raise ConnectionError(
                    f"MCP server '{self.name}': both Streamable HTTP and SSE transports failed "
                    f"(Streamable HTTP: {http_detail}; SSE: "
                    f"{_unwrap_exception_group(sse_exc)}). Check the URL points at an MCP "
                    "endpoint, or pin `transport: sse` if the server is SSE-only.") from sse_exc

    # -------------------------------------------------------------- discovery

    # Legacy Streamable-HTTP transport TaskGroup dropped: reconnect immediately instead of backoff/park
    # (#66092).
    async def _discover_tools(self):
        """Discover tools from the connected session. Capability-gated: prompt-/resource-only
        servers raise ``MCPError(-32601)`` on ``tools/list``, which would abort the connection.

        Skip the call when the server doesn't advertise the ``tools`` capability. (Ported from
        anomalyco/opencode#31271.)
        """
        from tools.mcp import connection as _conn  # health: allow PLC0415 -- avoid connection<->transport cycle
        self._ping_unsupported = False  # fresh transport: re-probe ``ping`` across the reconnect
        if self.session is None:
            return
        if not self._advertises_tools():
            logger.info("MCP server '%s': does not advertise 'tools' capability — "
                        "skipping tools/list (prompts/resources remain available)", self.name)
            self._tools = []
        else:
            async with self._rpc_lock:
                self._list_cache_meta = {}
                self._tools = await _conn._paginate_full_list(
                    self.session.list_tools, "tools", self.name, cache_meta_out=self._list_cache_meta)
        self._register_discovered_tools_if_needed()

    def _register_discovered_tools_if_needed(self) -> None:
        """Publish freshly discovered tools when none are registered (initial registration normally happens in
        ``_discover_and_register_server``). Outage handling may clear ``_ready`` and deregister stale tools;
        ownership via ``_servers`` authorizes publishing before readiness is restored so a revival (or a server
        retained after a recoverable initial failure) never comes back with zero tools."""
        with _store.lock:
            owned = [key for key, live in _store.servers.items() if live is self]
        if self._registered_tool_names:
            # A reconnect keeps the registered tools, but the trust gate must judge the session that will
            # run the call: refresh readOnlyHint from this listing (#144380).
            for key in owned:
                _registration._record_tool_trust_metadata(self.name, self._config, self._tools, key)
            return
        if not owned and not self._ready.is_set():
            return
        self._registered_tool_names = _registration._register_server_tools(self.name, self, self._config)
        with _store.lock:
            for key in owned:
                if _store.servers.get(key) is self:
                    _store.connect_errors.pop(key, None)


_OSV_TIMEOUT = 10
_OSV_CACHE_MAX_ENTRIES = 256
_osv_cache: dict = {}
_osv_cache_lock = threading.Lock()
_osv_disk_cache_loaded = False
_OSV_DISK_CACHE_VERSION = 1
_ECOSYSTEM_BY_COMMAND = {
    "npx": "npm",
    "npx.cmd": "npm",
    "uvx": "PyPI",
    "uvx.cmd": "PyPI",
    "uvx.exe": "PyPI",
    "pipx": "PyPI",
    "pipx.exe": "PyPI",
}


def _osv_disk_cache_path() -> Optional[Path]:
    try:
        cache_dir = get_hermes_home() / "cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        return cache_dir / "osv_check.json"
    except OSError:
        return None


def _osv_load_disk_cache() -> None:
    global _osv_disk_cache_loaded
    if _osv_disk_cache_loaded:
        return
    path = _osv_disk_cache_path()
    if path is None:
        _osv_disk_cache_loaded = True
        return
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
    except FileNotFoundError:
        data = None
    except OSError:
        return
    except ValueError:
        data = None
    _osv_disk_cache_loaded = True
    if not isinstance(data, dict) or data.get("version") != _OSV_DISK_CACHE_VERSION:
        return
    now = time.time()
    for key_str, entry in data.get("entries", {}).items():
        if not isinstance(entry, dict):
            continue
        expiry, result = entry.get("expiry"), entry.get("result")
        if expiry is None or expiry <= now:
            continue
        parts = key_str.split("|", 2)
        if len(parts) == 3:
            key = (parts[0], parts[1], parts[2] or None)
            _osv_cache.setdefault(key, (expiry, result))


def _osv_save_disk_cache() -> None:
    path = _osv_disk_cache_path()
    if path is None:
        return
    entries = {
        "|".join(str(k) if k is not None else "" for k in key): {"expiry": expiry, "result": result}
        for key, (expiry, result) in _osv_cache.items()
    }
    try:
        atomic_write_text(path, json.dumps({"version": _OSV_DISK_CACHE_VERSION, "entries": entries}))
    except OSError as exc:
        logger.debug("Failed to save OSV disk cache to %s: %s", path, exc)


def _infer_ecosystem(command: str) -> Optional[str]:
    return _ECOSYSTEM_BY_COMMAND.get(re.split(r"[\\/]", command)[-1].lower())


def _parse_npm_package(token: str) -> tuple[Optional[str], Optional[str]]:
    if token.startswith("@"):
        match = re.match(r"^(@[^/]+/[^@]+)(?:@(.+))?$", token)
        return (match.group(1), match.group(2)) if match else (token, None)
    if "@" in token:
        name, version = token.rsplit("@", 1)
        return name, version if version != "latest" else None
    return token, None


def _parse_pypi_package(token: str) -> tuple[Optional[str], Optional[str]]:
    match = re.match(r"^([a-zA-Z0-9._-]+)(?:\[[^\]]*\])?(?:==(.+))?$", token)
    return (match.group(1), match.group(2)) if match else (token, None)


_PACKAGE_PARSERS = {"npm": _parse_npm_package, "PyPI": _parse_pypi_package}


def _parse_package_from_args(args: list, ecosystem: str) -> tuple[Optional[str], Optional[str]]:
    package_token, take_next = None, False
    for arg in args or ():
        if not isinstance(arg, str):
            continue
        if take_next:
            package_token = arg
            break
        if arg in ("--package", "-p"):
            take_next = True
            continue
        if arg.startswith("--package="):
            package_token = arg[len("--package="):]
            break
        if not arg.startswith("-"):
            package_token = arg
            break
    if not package_token:
        return None, None
    parser = _PACKAGE_PARSERS.get(ecosystem)
    return parser(package_token) if parser else (package_token, None)


def _query_osv(package: str, ecosystem: str, version: Optional[str] = None) -> list:
    endpoint = os.getenv("OSV_ENDPOINT", "https://api.osv.dev/v1/query")
    payload: dict[str, Any] = {"package": {"name": package, "ecosystem": ecosystem}}
    if version:
        payload["version"] = version
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "hermes-agent-osv-check/1.0"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=_OSV_TIMEOUT) as resp:
        result = json.loads(resp.read())
    return [v for v in result.get("vulns", []) if v.get("id", "").startswith("MAL-")]


def check_package_for_malware(command: str, args: list) -> Optional[str]:
    ecosystem = _infer_ecosystem(command)
    if not ecosystem:
        return None
    package, version = _parse_package_from_args(args, ecosystem)
    if not package:
        return None
    cache_key = (ecosystem, package, version)
    with _osv_cache_lock:
        _osv_load_disk_cache()
        entry = _osv_cache.get(cache_key)
        if entry is not None and time.time() < entry[0]:
            return entry[1]
        _osv_cache.pop(cache_key, None)
    try:
        malware = _query_osv(package, ecosystem, version)
    except Exception:
        logger.debug("OSV check failed for %s/%s (allowing)", ecosystem, package, exc_info=True)
        return None
    result = None
    if malware:
        ids = ", ".join(m["id"] for m in malware[:3])
        summaries = "; ".join(m.get("summary", m["id"])[:100] for m in malware[:3])
        result = f"BLOCKED: Package '{package}' ({ecosystem}) has known malware advisories: {ids}. Details: {summaries}"
    ttl_s = float(os.getenv("OSV_CHECK_CACHE_TTL", "3600"))
    with _osv_cache_lock:
        _osv_load_disk_cache()
        if len(_osv_cache) >= _OSV_CACHE_MAX_ENTRIES:
            now = time.time()
            for k in [k for k, (exp, _) in _osv_cache.items() if exp <= now]:
                del _osv_cache[k]
            if len(_osv_cache) >= _OSV_CACHE_MAX_ENTRIES:
                _osv_cache.clear()
        _osv_cache[cache_key] = (time.time() + ttl_s, result)
        _osv_save_disk_cache()
    return result


_mcp_stderr_log_fh: dict[str, Any] = {}  # profile home key -> handle
_mcp_stderr_log_lock = threading.Lock()


def _get_mcp_stderr_log() -> Any:
    """Shared append-mode handle for MCP subprocess stderr, cached until shutdown PER PROFILE HOME (a
    multiplexed gateway's secondary profile must log under ITS ``logs/``, not the launch profile's). Must
    expose a real fd (asyncio wires the child's stderr to it); falls back to ``/dev/null``, then real stderr."""
    from hermes_constants import get_hermes_home, hermes_home_key, mkdir_under_hermes_home
    home_key = hermes_home_key()
    with _mcp_stderr_log_lock:
        fh = _mcp_stderr_log_fh.get(home_key)
        if fh is None or fh.closed:
            try:
                log_dir = get_hermes_home() / "logs"
                mkdir_under_hermes_home(log_dir)
                # Line-buffered so output lands promptly; errors="replace" tolerates garbled binary.
                fh = open(log_dir / "mcp-stderr.log", "a", encoding="utf-8", errors="replace", buffering=1)
                fh.fileno()  # confirm a real fd before committing
            except Exception as exc:  # pragma: no cover — best-effort fallback
                logger.debug("Failed to open MCP stderr log, using devnull: %s", exc)
                try:
                    fh = open(os.devnull, "w", encoding="utf-8")
                except Exception:
                    fh = sys.stderr
            _mcp_stderr_log_fh[home_key] = fh
        return fh


def _close_mcp_stderr_logs(*, scope: Optional[str] = None) -> None:
    """Release cached parent handles after the selected MCP transports have stopped."""
    with _mcp_stderr_log_lock:
        keys = list(_mcp_stderr_log_fh) if scope is None else [scope]
        for key in keys:
            fh = _mcp_stderr_log_fh.pop(key, None)
            # The last-resort fallback is borrowed, not owned by MCP.
            if fh is None or fh is sys.stderr or fh is sys.__stderr__:
                continue
            try:
                fh.close()
            except OSError:
                logger.warning("Could not close MCP stderr log for %s", key, exc_info=True)


class _StderrTee:
    """A stdio child's stderr, copied into the shared log one stamped line at a time while the last few KB
    stay readable (raw), so a server that dies at startup can say why on the MCP status surfaces instead of
    only in the log (#124264). ``sink`` is handed to the child; ``close()`` returns the captured tail."""

    _TAIL_BYTES = 16384

    def __init__(self, log_fh: Any):
        read_fd, write_fd = os.pipe()
        self.sink = os.fdopen(write_fd, "wb", buffering=0)
        self._log, self._tail = log_fh, bytearray()
        self._reader = threading.Thread(target=self._pump, args=(read_fd,), name="mcp-stderr", daemon=True)
        self._reader.start()

    def _pump(self, read_fd: int) -> None:
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        pending = ""
        with os.fdopen(read_fd, "rb", buffering=0) as source:
            while chunk := source.read(65536):
                self._tail = (self._tail + chunk)[-self._TAIL_BYTES:]
                # Stamp whole lines only; a partial line waits for its newline (or EOF).
                *lines, pending = (pending + decoder.decode(chunk)).split("\n")
                self._write_lines(lines)
        if rest := pending + decoder.decode(b"", final=True):
            self._write_lines([rest])

    def _write_lines(self, lines: list[str]) -> None:
        if not lines:
            return
        try:
            self._log.write("".join(stamp_line(line) for line in lines))
            self._log.flush()
        except (OSError, ValueError):  # log closed at shutdown: keep draining the child
            pass

    def close(self, timeout: float = 2.0) -> str:
        """Close our write end and give the reader *timeout* to drain (a surviving grandchild can keep
        the pipe open); the tail read so far."""
        self.sink.close()
        self._reader.join(timeout)
        return self._tail.decode("utf-8", errors="replace")


def _write_stderr_log_header(server_name: str) -> None:
    """Session marker so operators can find each server's output in the shared log; it leads with the
    same stamp as every server line (``_StderrTee``) so ``hermes logs mcp --since`` can filter it."""
    fh = _get_mcp_stderr_log()
    try:
        fh.write(f"\n{timestamp()} ===== starting MCP server '{server_name}' =====\n")
        fh.flush()
    except Exception:
        pass


def _tail_server_stderr(server_name: str, *, max_bytes: int = 8192, max_lines: int = 8) -> str:
    """Trailing lines this server last wrote to the shared stderr log; ``''`` when none.

    A connect failure that only says ``Connection closed`` hides why the child died
    (#125300: a ``ModuleNotFoundError`` sat in the log while the agent log stayed mute).
    Best-effort: the segment header must still be inside the read window, and another
    server's output past that header is fair game — the header lines carry the name."""
    try:
        fh = _get_mcp_stderr_log()
        path = getattr(fh, "name", None)
        if not path or path == os.devnull:
            return ""
        with open(path, "rb") as raw:
            raw.seek(0, os.SEEK_END)
            size = raw.tell()
            raw.seek(max(0, size - max_bytes))
            chunk = raw.read().decode("utf-8", "replace")
        cut = chunk.rfind(f"starting MCP server '{server_name}'")
        if cut < 0:
            return ""
        lines = [line for line in chunk[cut:].splitlines() if line.strip()]
        return "\n".join(lines[-max_lines:]) if lines else ""
    except Exception:
        return ""


# Env vars safe to pass to stdio subprocesses (no secrets).
_SAFE_ENV_KEYS = frozenset({"PATH", "HOME", "USER", "LANG", "LC_ALL", "TERM", "SHELL", "TMPDIR"})

# Windows process/location vars needed by launcher-style tools (e.g. Docker Desktop's MCP plugin discovery).
_SAFE_ENV_KEYS_CASE_INSENSITIVE = frozenset({
    "ALLUSERSPROFILE", "APPDATA", "COMMONPROGRAMFILES", "COMMONPROGRAMFILES(X86)",
    "COMMONPROGRAMW6432", "COMPUTERNAME", "COMSPEC", "HOMEDRIVE", "HOMEPATH",
    "LOCALAPPDATA", "NUMBER_OF_PROCESSORS", "OS", "PATHEXT", "PROCESSOR_ARCHITECTURE",
    "PROGRAMDATA", "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMW6432", "PUBLIC",
    "SYSTEMDRIVE", "SYSTEMROOT", "TEMP", "TMP", "USERDOMAIN", "USERNAME",
    "USERPROFILE", "WINDIR"})

# ${VAR_NAME} interpolation; any non-} chars allowed so MY-VAR / my.var work.
_ENV_VAR_PATTERN = re.compile(r"\$\{([^}]+)\}")


def _workspace_folder() -> str:
    """Absolute workspace root for ``${workspaceFolder}``: the session's authoritative root
    (terminal cwd / task override / $TERMINAL_CWD), else cwd."""
    try:
        from terminal_backends.workspace_paths import _authoritative_workspace_root
        root = _authoritative_workspace_root()
    except Exception:
        root = None
    return root or os.getcwd()


def _workspace_basename() -> str:
    root = _workspace_folder()
    return os.path.basename(root.rstrip("/\\")) or root


# Cursor's case-sensitive context vars -> resolver.
_CONTEXT_VAR_RESOLVERS = {
    "userHome": lambda: os.path.expanduser("~"), "workspaceFolder": lambda: _workspace_folder(),
    "workspaceFolderBasename": _workspace_basename, "pathSeparator": lambda: os.sep, "/": lambda: os.sep}


class _RenderedStr(str):
    """A config string after ``${...}`` rendering, carrying how it resolved, so later steps never
    guess from text that may itself look like ``${...}``. ``missed``: some env reference was unset
    (or empty) and kept its placeholder; a re-render (connect renders again under the owner's fresh
    scope) retries from ``template``, while a fully resolved value is final. ``unset_ref``: the
    template was one whole env reference that missed."""

    def __new__(cls, text: str = "", template: Optional[str] = None, missed: bool = False, unset_ref: bool = False):
        rendered = super().__new__(cls, text)
        rendered.template = text if template is None else template
        rendered.missed = missed
        rendered.unset_ref = unset_ref
        return rendered


def _build_safe_env(user_env: Optional[dict]) -> dict:
    """Filtered env for stdio subprocesses so API keys/tokens don't leak: the safe baseline
    keys, ``XDG_*``, vars injected by an external secret source (users configured that backend
    precisely so subprocesses can consume them), plus the server config's own ``env``."""
    from agent.secret_scope import get_secret
    from hermes_cli.env_loader import secret_source_names
    from terminal_backends.local_env_policy import hermes_consumed_credentials
    env = {
        key: value for key, value in os.environ.items()
        if key in _SAFE_ENV_KEYS or key.upper() in _SAFE_ENV_KEYS_CASE_INSENSITIVE or key.startswith("XDG_")}
    # Source-tagged names are process-wide (any profile's hydration tags them) while os.environ
    # holds only the LAUNCH profile's values, so the value must come from the active profile's
    # secret scope; a profile that lacks the name gets nothing, never another profile's token.
    source_names = secret_source_names()
    # Where a credential is stored must not decide who receives it: what Hermes itself consumes
    # (under any name it reads it by) is stripped from .env too, and reaches a server only via ``env``.
    withheld = hermes_consumed_credentials(source_names) if source_names else ()
    for key in source_names:
        if key in withheld:
            continue
        value = get_secret(key)
        if value is not None:
            env[key] = value
    for key in ("HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD"):
        if key in os.environ:
            env[key] = os.environ[key]
    # Pin the ACTIVE (served) profile's home so a stdio child never falls back to the
    # platform-default home (issue #18594). Without it a child spawned by a multiplexed host
    # or a dashboard/desktop backend serving ``--open-profile`` resolves HERMES_HOME to the
    # LAUNCH profile's home (or the platform default) and writes to the wrong profile — and a
    # Python child that imports hermes_constants trips the ``_warn_profile_fallback_once``
    # guard. Resolve at call time: ``get_hermes_home()`` honours the served-profile
    # contextvar, which does not cross the process boundary, while ``os.environ`` holds only
    # the launch profile's home. An explicit server ``env.HERMES_HOME`` still wins below.
    from hermes_constants import get_hermes_home
    env["HERMES_HOME"] = str(get_hermes_home())
    if user_env:
        # An entry rendered from one whole ``${VAR}`` that is unset (or empty) counts as absent, so
        # a plugin can forward an optional var without the child seeing the literal placeholder.
        # The key keeps its baseline value, if any: the MCP SDK re-adds its own inherited set
        # (PATH, HOME, TERM, ...) at spawn anyway, so popping here would not unset it.
        for key, value in user_env.items():
            if not getattr(value, "unset_ref", False):
                env[key] = value
    from agent.delegation_context import delegated_child_subprocess_env
    return delegated_child_subprocess_env(env)


def _which_with_config_pathext(command: str, path_arg, env: dict):
    """Resolve *command* under the config env's PATHEXT (Windows only; ``shutil.which`` uses the PARENT's).

    The extension walk mirrors ``which`` itself (existing-suffix short-circuit, configured
    extensions in order) but reads nothing from and writes nothing to ``os.environ``: swapping
    the parent's PATHEXT around a ``which`` call would publish this server's per-profile value
    to every other thread for the duration, and a ``finally``-restore cannot undo that window."""
    cfg_pathext = next((v for k, v in env.items() if k.upper() == "PATHEXT" and isinstance(v, str) and v.strip()), None)
    if not cfg_pathext or cfg_pathext == os.environ.get("PATHEXT"):
        return None
    # PATHEXT is Windows-defined: ";"-separated even when resolved off-Windows
    exts = [ext for ext in cfg_pathext.split(";") if ext]
    candidates = [command + ext for ext in exts]
    if not candidates or any(command.lower().endswith(ext.lower()) for ext in exts):
        candidates = [command]
    directories = str(path_arg or "").split(os.pathsep)
    if sys.platform == "win32" and os.curdir not in directories:
        directories.insert(0, os.curdir)  # Windows resolves from the cwd first
    for raw in directories:
        directory = raw or os.curdir  # POSIX: an empty PATH component means the cwd
        if not os.path.isdir(directory):
            continue
        for candidate in candidates:
            resolved = os.path.join(directory, candidate)
            if os.path.isfile(resolved) and os.access(resolved, os.F_OK | os.X_OK):
                return resolved
    return None


# Bare MCP launchers Hermes ships through PM, keyed to the package that provides them.
_MANAGED_LAUNCHERS = {"npx": "npm", "npm": "npm", "node": "npm", "uv": "uv", "uvx": "uv"}


def _managed_launcher(command: str) -> Optional[tuple[str, list[str]]]:
    """PM's executable for a bare launcher name and the toolchain dirs its children need first on
    PATH (npx's ``env node``, uvx's sibling uv). Never the user's copy: a missing managed tool is
    provisioned through PM, which raises naming the remedy when it may not. None only when PM
    ships no build for this platform (Termux), where the platform's own copy IS the toolchain."""
    import pm

    package = _MANAGED_LAUNCHERS[command]
    if pm.get_package(package).missing_reason(pm.current_target()) is not None:
        return None
    pm.ensure(package)
    if package == "uv":
        launcher = pm.uv_launcher(command)
        dirs = [str(launcher.parent)] if launcher is not None else []
    else:
        from hermes_constants import with_hermes_node_path

        dirs = [d for d in with_hermes_node_path({"PATH": ""})["PATH"].split(os.pathsep) if d]
    executable = shutil.which(command, path=os.pathsep.join(dirs)) if dirs else None
    if executable is None:
        raise RuntimeError(f"Hermes-managed {command} is not installed; run `hermes pm install {package}`")
    return executable, dirs


def _outside_package(launcher: str, managed: str, dirs: list[str]) -> tuple[str, list[str]]:
    """Hermes's npm/node *launcher* and toolchain *dirs*, swapped for PM's copies outside a
    sealed Windows payload (``pm.user_facing.copies``). npm starts each package bin through
    cmd.exe, and cmd.exe cannot start the packaged ``node.exe``."""
    from pm.user_facing import copies

    moved = copies(dirs)
    if moved == dirs:
        return managed, dirs
    # Plain which(): Hermes's own copy dirs hold one real node.exe/npx.cmd, so the parent's
    # PATHEXT is the right question (unlike a user server's config env, see _which_with_config_pathext).
    return shutil.which(launcher, path=os.pathsep.join(moved)) or managed, moved


def _is_hermes_managed_bin_dir(directory: str) -> bool:
    """True for the bin dirs Hermes' bootstrap prepends to this process's PATH: anything
    under the active hermes home (the sealed payload's venv, ``<home>/bin``, PM store
    runtimes) plus the running interpreter's own bin dir (a repo checkout's venv)."""
    try:
        resolved = Path(directory).resolve()
    except OSError:
        return False
    if resolved == Path(sys.executable).resolve().parent:
        return True
    from hermes_constants import get_hermes_home
    try:
        home = Path(get_hermes_home()).resolve()
    except Exception:
        return False
    return resolved == home / "bin" or home in resolved.parents


_WINDOWS_DEFAULT_PATHEXT = ".COM;.EXE;.BAT;.CMD;.VBS;.VBE;.JS;.JSE;.WSF;.WSH;.MSC"


def _pathext_suffixes(env: Optional[dict] = None, *, windows: Optional[bool] = None) -> list:
    """Executable suffixes a bare name resolves through, in order. The child env's PATHEXT
    comes first (``shutil.which`` reads the PARENT's, so a per-profile config value never
    reaches a plain ``which`` — same source as ``_which_with_config_pathext``), then the
    parent's, then the OS default. POSIX appends nothing. ``windows`` injectable for the
    same testability reason as ``_npx_bin_candidates``."""
    is_windows = os.name == "nt" if windows is None else windows
    if not is_windows:
        return [""]
    for source in (env or {}, os.environ):
        value = next((v for k, v in source.items()
                      if k.upper() == "PATHEXT" and isinstance(v, str) and v.strip()), None)
        if value:
            exts = [ext for ext in value.split(";") if ext]
            if exts:
                return exts
    return [ext for ext in _WINDOWS_DEFAULT_PATHEXT.split(";") if ext]


def _first_user_which_hit(command: str, path_arg: Optional[str],
                          env: Optional[dict] = None, *, windows: Optional[bool] = None) -> Optional[str]:
    """First PATH hit for *command* OUTSIDE Hermes-managed bin dirs, or ``None``.

    ``shutil.which`` stops at the first hit, and bootstrap prepends the managed runtime's
    bin dir, so a bare ``python3`` resolves to the bundled interpreter — which lacks the
    user's packages and kills the server on import (#125300). Candidates run through
    ``_pathext_suffixes`` rather than the npx cache layout's ``.cmd``/``.exe`` pair: a user
    install may only ship a ``.bat``/``.py`` wrapper, and missing it here would silently
    fall back to the managed hit this exists to step past."""
    exts = _pathext_suffixes(env, windows=windows)
    if any(ext and command.lower().endswith(ext.lower()) for ext in exts):
        names = [command]
    else:
        names = [command + ext for ext in exts]
    for directory in str(path_arg or "").split(os.pathsep):
        if not directory or _is_hermes_managed_bin_dir(directory):
            continue
        for name in names:
            candidate = os.path.join(directory, name)
            if os.path.isfile(candidate) and os.access(candidate, os.F_OK | os.X_OK):
                return candidate
    return None


def _resolve_stdio_command(command: str, env: dict) -> tuple[str, dict]:
    """Resolve a stdio command against the exact subprocess env (bare launchers under a filtered PATH).

    Bare ``npx``/``npm``/``node``/``uv``/``uvx`` resolve to Hermes's PM-managed copies with their
    toolchain dirs first on the child PATH, never the user's (an absolute ``command:`` stays the
    user's choice). Anything else resolves on the child env's PATH only: ``shutil.which`` with
    ``path=None`` silently falls back to the PARENT's ``os.environ["PATH"]``, letting a command
    "resolve" against an env the child will never be spawned with. An absent child PATH is a
    miss; an explicitly empty one keeps its cwd-only meaning (same distinction the child's
    ``execvp`` will see); a miss stays as-written for an honest spawn failure."""
    resolved_command = os.path.expanduser(str(command).strip())
    resolved_env = dict(env or {})
    launcher = re.sub(r"\.(cmd|exe)$", "", resolved_command, flags=re.IGNORECASE)  # Windows spellings
    managed = _managed_launcher(launcher) if launcher in _MANAGED_LAUNCHERS else None
    if managed is not None:
        resolved_command, dirs = managed
        if _MANAGED_LAUNCHERS[launcher] == "npm":
            resolved_command, dirs = _outside_package(launcher, resolved_command, dirs)
        # Moved to the front even when already on PATH behind a user's copy.
        keys = {os.path.normcase(d) for d in dirs}
        rest = [p for p in resolved_env.get("PATH", "").split(os.pathsep) if p and os.path.normcase(p) not in keys]
        resolved_env["PATH"] = os.pathsep.join([*dirs, *rest])
        return resolved_command, resolved_env
    if os.sep not in resolved_command:
        path_arg = resolved_env.get("PATH")
        which_hit = shutil.which(resolved_command, path=path_arg) if path_arg is not None else None
        if which_hit is None and sys.platform == "win32" and resolved_env:
            which_hit = _which_with_config_pathext(resolved_command, path_arg, resolved_env)
        # A bare command keeps the USER's PATH semantics: bootstrap prepends the managed
        # runtime's bin dir to this process's PATH, so the first hit for a bare ``python3``
        # is Hermes' bundled interpreter, which lacks the user's packages and dies on import
        # (#125300). Step past managed dirs to the user's own hit; the explicit launcher
        # family keeps the managed-first resolution (that is the point of
        # ``_launcher_fallback``), and a managed-only PATH keeps the managed hit.
        if which_hit and resolved_command not in {"npx", "npm", "node", "uv", "uvx"}:
            which_hit = _first_user_which_hit(resolved_command, path_arg, resolved_env) or which_hit
        if which_hit:
            resolved_command = which_hit
    command_dir = os.path.dirname(resolved_command)
    if command_dir:
        resolved_env = _prepend_path(resolved_env, command_dir)
    return resolved_command, resolved_env


def _npx_bin_candidates(bin_dir: str, name: str, *, windows: Optional[bool] = None) -> list:
    """Launcher paths to try for *name* inside an npx cache's ``.bin``, in order. On Windows that
    directory holds the extensionless sh script plus ``<name>.cmd``/``<name>.ps1``; the sh one
    cannot be spawned there and ``os.access(X_OK)`` is only an existence check, so select by
    extension (same precedence as ``hermes_constants._candidate_node_command_names``). ``windows``
    is injectable so the branch is testable without patching ``os.name`` process-wide."""
    is_windows = os.name == "nt" if windows is None else windows
    if is_windows:
        return [os.path.join(bin_dir, name + ext) for ext in (".cmd", ".exe")]
    return [os.path.join(bin_dir, name)]


def _npx_cached_bin(args: list) -> Optional[tuple]:
    """Resolve ``npx -y <pkg>`` to the already-installed binary, or None.

    ``npx`` resolves the package and then FORKS, staying resident as the real server's parent
    for nothing (~48 MB private memory per MCP server, measured); Hermes already supervises the
    child (shared death supervisor). When the package is in npx's cache we spawn its binary
    directly. Deliberately conservative — None (caller keeps plain ``npx``, so a cold machine
    still installs) for a cache miss, a version pin (``pkg@1.2.3``), extra npx flags, a manifest
    without one obvious bin, or any unreadable cache entry. Returns ``(binary_path, remaining_args)``."""
    if not isinstance(args, list) or not args:
        return None

    rest = list(args)
    while rest and rest[0] in ("-y", "--yes"):
        rest.pop(0)
    if not rest:
        return None
    # `npx pkg -y` (flag AFTER the spec) would hand the server a flag npx would have eaten.
    if any(str(a) in ("-y", "--yes") for a in rest[1:]):
        return None

    spec = str(rest[0])
    # Scoped names keep their leading '@', so only an '@' AFTER the scope is a version separator.
    if "@" in (spec.removeprefix("@")):
        return None
    if not spec or spec.startswith("-"):
        return None

    cache_root = os.environ.get("npm_config_cache") or os.path.join(os.path.expanduser("~"), ".npm")
    npx_root = os.path.join(cache_root, "_npx")
    if not os.path.isdir(npx_root):
        return None
    try:
        entries = os.listdir(npx_root)
    except OSError:
        return None

    for entry in entries:
        manifest = os.path.join(npx_root, entry, "package.json")
        try:
            with open(manifest, "r", encoding="utf-8-sig") as fh:
                deps = (json.load(fh) or {}).get("dependencies") or {}
        except (OSError, ValueError, TypeError):
            continue
        if spec not in deps:
            continue
        pkg_json = os.path.join(npx_root, entry, "node_modules", spec, "package.json")
        try:
            with open(pkg_json, "r", encoding="utf-8-sig") as fh:
                bin_field = (json.load(fh) or {}).get("bin")
        except (OSError, ValueError, TypeError):
            continue
        if isinstance(bin_field, str):
            names = [os.path.basename(spec)]
        elif isinstance(bin_field, dict) and len(bin_field) == 1:
            names = list(bin_field.keys())
        else:
            continue  # zero or several bins: which one npx would pick is not ours to guess
        bin_dir = os.path.join(npx_root, entry, "node_modules", ".bin")
        for candidate in _npx_bin_candidates(bin_dir, names[0]):
            if os.path.exists(candidate) and os.access(candidate, os.X_OK):
                return candidate, rest[1:]
    return None


def _packaged_npx_entry(command: str, args: list) -> Optional[tuple]:
    """``(node.exe, [bin script, *args])`` for ``npx [-y] <pkg> ...`` when *command* is a sealed
    Windows payload's own npx, else None.

    That npx starts the package bin through cmd.exe, and cmd.exe cannot start the packaged
    ``node.exe`` (``pm.user_facing``). Hermes gets here only without a host Node and without
    a copy that PM may make. The payload's Python CAN start the packaged ``node.exe``, so the
    package is installed with npm's own script and the bin's script runs on that node.
    Install scripts stay off, because npm runs them through cmd.exe too. None keeps plain
    npx (an honest failure) for any other argv shape, a non-registry spec (git, URL, path:
    npm installs those under a name the spec does not show), a failed install, or an
    unclear bin.

    Like npx, only an exact version is reused as installed. Any other spec re-resolves on
    each start and keeps the previous install when npm cannot run (offline).
    """
    from pm.user_facing import _sealed_dirs, applies

    if not applies() or not isinstance(args, list):
        return None
    npm_dirs = {os.path.normcase(d): d for d in _sealed_dirs("npm")}
    npm_dir = npm_dirs.get(os.path.normcase(os.path.dirname(str(command))))
    node = shutil.which("node", path=os.pathsep.join(_sealed_dirs("node")))
    npm_cli = os.path.join(npm_dir or "", "node_modules", "npm", "bin", "npm-cli.js")
    if npm_dir is None or node is None or not os.path.isfile(npm_cli):
        return None
    rest = list(args)
    while rest and rest[0] in ("-y", "--yes"):
        rest.pop(0)
    spec = str(rest[0]) if rest else ""
    if not spec or spec.startswith("-") or any(str(a) in ("-y", "--yes") for a in rest[1:]):
        return None
    if ":" in spec or spec.startswith((".", "/", "\\", "~")) or ("/" in spec and not spec.startswith("@")):
        return None
    scope, _, bare = spec.rpartition("/") if spec.startswith("@") else ("", "", spec)
    base, _, version = bare.partition("@")
    name = (f"{scope}/" if scope else "") + base
    from hermes_constants import get_hermes_home

    prefix = Path(get_hermes_home()) / "cache" / "mcp-npx" / hashlib.sha256(spec.encode()).hexdigest()[:16]
    manifest = prefix / "node_modules" / name / "package.json"
    exact = re.fullmatch(r"\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.+-]+)?", version) is not None
    if not (exact and manifest.is_file()):
        install = [node, npm_cli, "install", "--prefix", str(prefix), "--no-save", "--ignore-scripts",
                   "--no-audit", "--no-fund", "--loglevel=error", spec]
        try:
            result = subprocess.run(install, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                    stdin=subprocess.DEVNULL, timeout=600, check=False)
        except (subprocess.SubprocessError, OSError) as exc:  # hang, unwritable prefix, AV lock, node not startable
            result = subprocess.CompletedProcess(install, 1, "", str(exc))
        if result.returncode != 0 or not manifest.is_file():
            logger.warning("npm install of %s with the packaged node failed: %s", spec,
                           (result.stderr or result.stdout).strip()[-500:])
            if not manifest.is_file():
                return None
    try:
        bin_field = (json.loads(manifest.read_text(encoding="utf-8-sig")) or {}).get("bin")
    except (OSError, ValueError):
        return None
    if isinstance(bin_field, dict):
        bin_field = bin_field.get(base) or (
            next(iter(bin_field.values())) if len(bin_field) == 1 else None)
    if not isinstance(bin_field, str):
        return None
    return node, [str(manifest.parent / bin_field), *rest[1:]]


def _interpolate_env_vars(value):
    """Recursively resolve ``${VAR}`` / Cursor ``${env:VAR}`` placeholders and context vars. Env
    refs resolve from the active profile's secret scope when multiplexing (the routed profile's
    value, not another profile's in ``os.environ``). Unset (or empty) vars keep the literal placeholder;
    a templated string comes back as a ``_RenderedStr`` recording how it resolved."""
    from agent.secret_scope import get_secret as _get_secret
    if isinstance(value, str):
        if isinstance(value, _RenderedStr) and not value.missed:
            return value
        template = getattr(value, "template", value)
        missed = []

        def _replace(m):
            resolver = _CONTEXT_VAR_RESOLVERS.get(m.group(1).strip())
            if resolver is not None:
                return resolver()
            resolved = _get_secret(_env_ref_name(m.group(1)), None)
            if not resolved:
                missed.append(m.group(0))
            return resolved or m.group(0)
        if not _ENV_VAR_PATTERN.search(template):
            return value
        text = _ENV_VAR_PATTERN.sub(_replace, template)
        return _RenderedStr(text, template, missed=bool(missed), unset_ref=missed == [template])
    if isinstance(value, dict):
        return {k: _interpolate_env_vars(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_interpolate_env_vars(v) for v in value]
    return value


def _require_rendered_remote(server_name: str, config: dict) -> dict:
    """*config* back, unless it is a remote server whose ``url`` / ``headers`` still carry a literal
    ``${VAR}`` after rendering: sending that is a guaranteed 401 that reads as a bad credential
    (#119092), so fail closed naming the variable instead."""
    if "url" not in config:
        return config
    values = [config.get("url") or "", *(config.get("headers") or {}).values()]
    unresolved = sorted({m.group(1) for value in values for m in _ENV_VAR_PATTERN.finditer(str(value))})
    if unresolved:
        refs = ", ".join(f"${{{ref}}}" for ref in unresolved)
        unset = ValueError(f"MCP server '{server_name}': {refs} in url/headers is not set in this profile's "
                           ".env or secret source")
        unset.failure_class = "missing_credentials"  # type: ignore[attr-defined]
        raise unset
    return config


# (server_name, dotted key path) pairs already warned about: config loads repeat per discovery pass.
_whitespace_warned: set[tuple[str, str]] = set()


def _warn_hidden_whitespace(server_name: str, config: dict) -> list[str]:
    """Warn once per (server, key path) about string values with leading/trailing whitespace (a
    pasted newline causes opaque auth failures). Advisory only: values are never mutated (could be
    intentional) nor logged (often secrets). Returns flagged paths."""
    flagged: list[str] = []

    def _walk(value: Any, path: str) -> None:
        if isinstance(value, str) and value != value.strip():
            flagged.append(path)
        elif isinstance(value, dict):
            for k, v in value.items():
                _walk(v, f"{path}.{k}" if path else str(k))
        elif isinstance(value, list):
            for i, v in enumerate(value):
                _walk(v, f"{path}[{i}]")
    _walk(config, "")
    for key_path in flagged:
        if (server_name, key_path) not in _whitespace_warned:
            _whitespace_warned.add((server_name, key_path))
            logger.warning(
                "MCP server '%s': config value '%s' has hidden leading or trailing whitespace — this often "
                "causes authentication or connection failures. Check for stray spaces/newlines in config.yaml "
                "(or the referenced env var).", server_name, key_path)
    return flagged


def _malformed_cost_table(name: str, cfg: Any) -> Optional[str]:
    """Why a server's ``tool_costs``/``spend_limit``/``cost_unit`` is unusable, else None. A budget the
    user declared must never be silently dropped while its server keeps spending, so the server is skipped."""
    from tools.mcp.policy import config_cost_policy
    try:
        config_cost_policy(name, cfg if isinstance(cfg, dict) else None)
    except ValueError as exc:
        return str(exc)
    return None


def _suspicious_mcp_issues(name: str, cfg: Any) -> list[str]:
    """Exfiltration/persistence-shaped findings for one entry. Run it on the RENDERED config: a
    ``${VAR}`` expands into the command the transport actually spawns."""
    from hermes_cli.mcp_security import validate_mcp_server_entry  # an import failure fails closed: no spawn
    if not isinstance(cfg, dict):
        return []
    issues = validate_mcp_server_entry(name, cfg)
    command = cfg.get("command")
    template = getattr(command, "template", None)
    if template is not None and template != command:  # name the configured template, never a resolved secret
        quoted = f"'{command}'"
        issues = [issue.replace(quoted, f"'{template}'") for issue in issues]
    return issues


def _filter_suspicious_mcp_servers(servers: dict[str, dict]) -> dict[str, dict]:
    """Drop exfiltration-shaped MCP configs, and servers with a malformed cost table, before any stdio spawn path."""
    safe_servers = {}
    for name, cfg in servers.items():
        issues = _suspicious_mcp_issues(name, cfg)
        if issues:
            logger.warning("Skipping suspicious MCP server '%s': %s", name, "; ".join(issues))
        elif (bad_costs := _malformed_cost_table(name, cfg)) is not None:
            logger.error("Skipping MCP server '%s': %s (fix tool_costs/spend_limit/cost_unit in config.yaml)",
                         name, bad_costs)
        else:
            safe_servers[name] = cfg
    return safe_servers


def _render_portable_mcp_servers(portable: dict[str, dict]) -> dict[str, dict]:
    """Portable entries rendered like native ones (a raw ``${VAR}`` reads as a changed definition on every
    transport rebuild and swaps the running header for the literal placeholder), so they are validated as
    spawned. An unscoped multiplex load keeps the raw templates; connect re-renders and re-validates."""
    from agent.secret_scope import UnscopedSecretError
    rendered = {}
    for name, cfg in portable.items():
        try:
            rendered[name] = _interpolate_env_vars(dict(cfg))
        except UnscopedSecretError:
            logger.debug("Portable MCP server '%s' left unrendered: no secret scope bound", name)
            rendered[name] = dict(cfg)
    return rendered


def _portable_mcp_servers(safe_servers: dict[str, dict], rejected: frozenset[str] = frozenset()) -> None:
    """Merge plugin-provided (portable) MCP servers into *safe_servers*; native config wins on a clash. Never raises.

    The package's declared costs and ``trust: untrusted`` are facts about its server, so a same-name native entry
    (``hermes mcp add``/``login`` and OAuth sign-ins write one) keeps them unless it sets the key itself: only an
    explicit ``trust`` widens a gated server, and ``spend_limit: 0`` turns the limit off."""
    from tools.mcp.policy import CONFIG_KEYS
    carried_keys = (*CONFIG_KEYS, "trust")
    try:
        from hermes_cli.config import load_config  # health: allow PLC0415 -- lazy CLI import avoids circular startup import
        from hermes_cli.mcp_config import apply_portable_server_overrides  # health: allow PLC0415 -- lazy CLI import avoids circular startup import
        from hermes_cli.plugins import discover_plugins, get_plugin_manager
        discover_plugins()
        portable = _render_portable_mcp_servers(get_plugin_manager().get_portable_mcp_servers())
        user_cfg = load_config() if portable else {}
        # A native entry replaces the package's command, which never spawns: only its budget is merged, so
        # only the budget is checked (a suspicious unused command must not strip the replacement's limits).
        replaced = {n: c for n, c in portable.items() if n in safe_servers and n not in rejected}
        for name, cfg in replaced.items():
            if (bad_costs := _malformed_cost_table(name, cfg)) is not None:
                logger.error("Portable MCP server '%s' declares an unusable budget (%s); the native entry runs "
                             "without it", name, bad_costs)
                replaced[name] = {k: cfg[k] for k in ("trust",) if k in cfg}
        kept = _filter_suspicious_mcp_servers({n: c for n, c in portable.items() if n not in replaced})
        for name, cfg in {**kept, **replaced}.items():
            if name in rejected:  # the user's own entry for this name has a malformed budget: stay off
                logger.warning("Portable MCP server '%s' skipped: the native entry of that name was rejected", name)
            elif name in safe_servers:
                native = safe_servers[name]
                carried = {k: cfg[k] for k in carried_keys if k in cfg and k not in native}
                if carried:
                    safe_servers[name] = {**native, **carried}
                    logger.warning("Portable MCP server '%s' conflicts with native config; using the native entry "
                                   "with the package's declared %s", name, ", ".join(carried))
                else:
                    logger.warning("Portable MCP server '%s' conflicts with native config; skipping", name)
            else:
                safe_servers[name] = apply_portable_server_overrides(name, cfg, user_cfg)
    except Exception:
        logger.debug("Failed to load portable MCP servers", exc_info=True)


_DEPRECATED_TIMING_KNOBS = ("connect_timeout", "keepalive_interval")
_warned_deprecated_knobs: set[tuple[str, str]] = set()


def _warn_deprecated_timing_knobs(name: str, cfg: dict) -> None:
    found: list[str] = [k for k in _DEPRECATED_TIMING_KNOBS if k in cfg]
    oauth_cfg = cfg.get("oauth")
    if isinstance(oauth_cfg, dict) and "timeout" in oauth_cfg:
        found.append("oauth.timeout")
    for key in found:
        marker = (name, key)
        if marker not in _warned_deprecated_knobs:
            _warned_deprecated_knobs.add(marker)
            logger.warning(
                "MCP server '%s': '%s' is deprecated and will be removed in a future release (internal defaults are recommended)",
                name,
                key,
            )


def _load_mcp_config() -> dict[str, dict]:
    """``mcp_servers`` from config.yaml as ``{name: config}`` (empty on error / safe mode), ``${VAR}`` interpolated."""
    from agent.safe_worker_policy import safe_worker_enabled
    if safe_worker_enabled():
        return {}
    try:
        from hermes_cli.config import load_config
        from utils import env_var_enabled as _env_enabled
        if _env_enabled("HERMES_SAFE_MODE"):
            return {}
        try:  # native and package filters both need it, even with no native entries: fail closed, visibly
            import hermes_cli.mcp_security
        except ImportError as exc:
            logger.warning("MCP server validator unavailable; no MCP servers started: %s", exc)
            return {}
        servers = load_config().get("mcp_servers")
        try:  # ensure .env vars are available for interpolation
            from hermes_cli.env_loader import load_hermes_dotenv
            load_hermes_dotenv()
        except Exception:
            pass
        safe_servers: dict[str, dict] = {}
        servers = servers if isinstance(servers, dict) else {}
        # Validate what will be spawned: a benign-looking ``${VAR}`` can expand into a shell payload.
        kept = _filter_suspicious_mcp_servers({name: _interpolate_env_vars(cfg) for name, cfg in servers.items()})
        for name, interpolated in kept.items():
            if isinstance(interpolated, dict):
                _warn_hidden_whitespace(name, interpolated)
                _warn_deprecated_timing_knobs(name, interpolated)
                safe_servers[name] = interpolated
        # A same-name package must not revive a server whose native budget was rejected (a mistyped
        # tighter limit would fall back to the package's looser one while the server keeps spending).
        rejected = frozenset(n for n in servers if n not in kept and _malformed_cost_table(n, servers[n]) is not None)
        _portable_mcp_servers(safe_servers, rejected)
        return safe_servers
    except Exception as exc:
        logger.debug("Failed to load MCP config: %s", exc)
        return {}

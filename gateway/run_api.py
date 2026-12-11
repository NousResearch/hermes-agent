"""The gateway's local HTTP/WS listener: the native session WebSocket plus the dashboard API.

The caller initializes session authority before starting this listener and owns
all runtime services and signals. This module owns only HTTP resources; it does
not bootstrap an agent, scheduler, hosted room, or a second gateway.

The native session WebSocket (ticketed ``/api/ws`` — every local CLI/TUI/Desktop session) is served
without the dashboard app: importing ``hermes_cli.web_server`` (about 690 routes, ~0.6 s) before the
listener bound stalled every cold start and the control socket's identify. The dashboard is mounted
on its first request (imported off the event loop) or warmed after READY for a supervised gateway
(``warm_gateway_dashboard``); a gated listener (non-loopback bind, ``webapp.public_url`` on the Webapp's,
``dashboard.public_url`` on the private one) and a
process that already imported it mount it before the listener starts, exactly as before.
"""

import asyncio
import dataclasses
from dataclasses import dataclass
import errno
import logging
import os
import socket
import sys
import types
from typing import Any

from gateway.windows_proactor_accept import install_proactor_accept_guard

logger = logging.getLogger(__name__)

# One gateway app host per process: the dashboard routers share one process-local FastAPI app.
_ACTIVE_RUNNER: Any = None
_ACTIVE_HOST: "GatewayAppHost | None" = None
# A fixed port (the Webapp's) has to bind again while the last gateway's closed connections sit in
# TIME_WAIT. POSIX allows that with SO_REUSEADDR; on Windows that option lets another process bind
# the same port, and a rebind there does not wait on TIME_WAIT anyway.
_REUSE_FIXED_PORT = os.name != "nt"
# On Windows a fixed port is held for exclusive use instead: otherwise another process may bind it with
# SO_REUSEADDR, and a more specific address (127.0.0.1 under a 0.0.0.0 bind) then takes its connections.
_EXCLUSIVE_FIXED_PORT = os.name == "nt"


@dataclass
class GatewayAPIHandle:
    api_origin: str
    server: Any
    task: asyncio.Task
    app: Any
    socket: socket.socket
    #: A specific-address Webapp bind's loopback socket on the same port (``loopback_companion``).
    companion: socket.socket | None = None


class ListenerAddressError(OSError):
    """A listener address could not be bound; ``address`` is the ``host:port`` it tried."""

    def __init__(self, address: str, cause: OSError):
        super().__init__(cause.errno, cause.strerror or str(cause))
        self.address = address


class GatewayAppHost:
    """Process-lifetime owner of ``hermes_cli.web_server``, ``http_lifespan`` and ``gateway_runner``.

    Shared by the permanent private ``session_api`` listener and the hot-managed ``webapp_api``
    listener so stopping or rebinding ``webapp_api`` never exits ``http_lifespan``, never unbinds
    ``gateway_runner`` / ``session_authority``, and never closes ``PTY_REGISTRY``.
    """

    def __init__(self, runner: Any) -> None:
        self.runner = runner
        self.web: Any = None
        self._lock: asyncio.Lock | None = None
        self._lifespan: Any = None
        self._closed = False
        self._refs = 0
        self._web_import_error: str | None = None

    def acquire(self) -> None:
        self._refs += 1

    async def release(self) -> None:
        if self._refs > 0:
            self._refs -= 1
        if self._refs <= 0:
            await self.close()

    @property
    def loaded(self) -> bool:
        return self.web is not None

    async def ensure(self):
        """Import (off the loop), bind shared gateway state, and enter ``http_lifespan`` once."""
        global _ACTIVE_RUNNER, _ACTIVE_HOST
        if self.web is not None:
            return self.web
        if self._lock is None:
            self._lock = asyncio.Lock()
        async with self._lock:
            if self.web is not None:
                return self.web
            if self._closed:
                raise RuntimeError("gateway API stopped")
            if self._web_import_error is not None:
                raise RuntimeError(f"dashboard web module unavailable: {self._web_import_error}")
            web = await self._import_web_server()
            if self._closed:
                raise RuntimeError("gateway API stopped")
            if getattr(web.app.state, "gateway_runner", None) not in (None, self.runner):
                raise RuntimeError("gateway API already started")
            try:
                web.app.state.gateway_runner = self.runner
                web.app.state.session_authority = getattr(self.runner, "session_authority", None)
                _ACTIVE_RUNNER = self.runner
                _ACTIVE_HOST = self
                lifespan = web.app.router.lifespan_context(web.app)
                await lifespan.__aenter__()
                if self._closed:
                    await lifespan.__aexit__(None, None, None)
                    raise RuntimeError("gateway API stopped")
            except BaseException:
                web.app.state.gateway_runner = None
                web.app.state.session_authority = None
                if _ACTIVE_HOST is self:
                    _ACTIVE_HOST = None
                    _ACTIVE_RUNNER = None
                raise
            self.web, self._lifespan = web, lifespan
            return web

    async def _import_web_server(self):
        import importlib

        # The gateway is never the headless ``hermes serve`` backend: clear an inherited flag
        # before importing ``web_server`` so ``mount_spa()`` never disables the Webapp (#158262).
        for key in [k for k in os.environ if k.upper() == "HERMES_SERVE_HEADLESS"]:
            os.environ.pop(key, None)
        try:
            return await asyncio.to_thread(importlib.import_module, "hermes_cli.web_server")
        except (SystemExit, ImportError) as exc:
            reason = str(exc).strip() or repr(exc)
            self._web_import_error = reason
            logger.error("Dashboard web module failed to import; gateway keeps running without it: %s", reason)
            raise RuntimeError(f"dashboard web module unavailable: {reason}") from exc

    async def close(self) -> None:
        """Tear down ``http_lifespan`` and unbind shared ``gateway_runner`` at gateway shutdown."""
        global _ACTIVE_RUNNER, _ACTIVE_HOST
        self._closed = True
        lifespan, self._lifespan = self._lifespan, None
        web, self.web = self.web, None
        try:
            if lifespan is not None:
                await lifespan.__aexit__(None, None, None)
        finally:
            if web is not None:
                web.app.state.gateway_runner = None
                web.app.state.session_authority = None
            if _ACTIVE_HOST is self:
                _ACTIVE_HOST = None
                _ACTIVE_RUNNER = None
            elif _ACTIVE_RUNNER is self.runner and _ACTIVE_HOST is None:
                _ACTIVE_RUNNER = None


def ensure_app_host(runner: Any) -> GatewayAppHost:
    """Return *runner*'s shared :class:`GatewayAppHost`, creating it once."""
    global _ACTIVE_RUNNER, _ACTIVE_HOST
    existing = getattr(runner, "app_host", None)
    if isinstance(existing, GatewayAppHost) and not existing._closed:
        return existing
    if _ACTIVE_HOST is not None and _ACTIVE_HOST.runner is not runner and not _ACTIVE_HOST._closed:
        raise RuntimeError("gateway API already started")
    if _ACTIVE_RUNNER not in (None, runner):
        raise RuntimeError("gateway API already started")
    host = GatewayAppHost(runner)
    runner.app_host = host
    _ACTIVE_RUNNER = runner
    _ACTIVE_HOST = host
    return host


def _initial_overlay(state: Any) -> Any:
    """Build a strict per-listener ``ListenerOverlay`` seeded from *state*."""
    from hermes_cli.web_server_surface import ListenerOverlay

    webapp = getattr(state, "webapp", None)
    fields: dict[str, Any] = {
        "ui_surface": "webapp" if webapp is not None else "gateway",
        "withhold_session_token": True,
        "bound_host": state.bound_host,
        "bound_port": getattr(state, "bound_port", None),
        "auth_required": bool(getattr(state, "auth_required", False)),
        "trusted_public_hosts": getattr(state, "trusted_public_hosts", frozenset()),
        "trusted_public_origins": getattr(state, "trusted_public_origins", frozenset()),
        "loopback_companion": getattr(state, "loopback_companion", None),
    }
    own_url = _listener_public_url(webapp)
    if own_url is not None:
        fields["listener_public_url"] = own_url
    elif hasattr(state, "listener_public_url"):
        fields["listener_public_url"] = state.listener_public_url
    if webapp is not None:
        fields["web_dist"] = webapp.dist
        fields["webapp_home"] = webapp.home
    return ListenerOverlay(**fields)


class GatewayDashboardMount:
    """Per-listener ASGI mount over :class:`GatewayAppHost` with a strict ``ListenerOverlay``.

    ``state`` is this listener's isolated overlay (``ui_surface``, ``bound_host``, ``bound_port``,
    ``auth_required``, ``trusted_public_hosts``, ``trusted_public_origins``, ``loopback_companion``,
    ``web_dist``, ``webapp_home``, ``webapp_session_token``, ``host_terminals``, etc.). Every request
    dispatched through ``__call__`` binds this overlay via ``bind_listener_state`` so both
    ``request.app.state`` and module-level ``web_server.app.state`` see only this listener's state.
    """

    def __init__(self, runner, state, *, app_host: GatewayAppHost | None = None):
        self.runner, self._state = runner, state
        self._owns_host = app_host is None
        self._host = app_host if app_host is not None else GatewayAppHost(runner)
        self.overlay = _initial_overlay(state)
        self.web: Any = None
        self._lock: asyncio.Lock | None = None
        self._surface_lifespan: Any = None
        self._overlay_bound = False
        self._closed = False
        self._undo_own_sign_in: Any = None
        self._has_webapp_credential = False

    @property
    def loaded(self) -> bool:
        return self.web is not None

    @property
    def state(self):
        """This listener's boundary state: its isolated overlay once bound (or pre-mount)."""
        if self._overlay_bound:
            return self.overlay
        if self.web is not None:
            # Direct unit-test harness that assigned mount.web without calling ensure().
            return self.web.app.state
        if getattr(self._state, "bound_port", None) is not None and self.overlay.bound_port is None:
            self.overlay.bound_port = self._state.bound_port
        return self.overlay

    def _effective_public_url(self) -> str | None:
        webapp = getattr(self._state, "webapp", None)
        own_url = _listener_public_url(webapp)
        if own_url is not None:
            return own_url
        return getattr(self._state, "listener_public_url", None)

    async def _bind_overlay(self, web) -> None:
        from hermes_cli import browser_credential
        from hermes_cli.web_server_app import webapp_surface_lifespan

        webapp = getattr(self._state, "webapp", None)
        token: str | None = None
        if webapp is not None:
            from gateway.webapp_listener import browser_session_token
            token = await asyncio.to_thread(browser_session_token, webapp.home)
        own_url = self._effective_public_url()
        if webapp is not None:  # before the gate looks for a sign-in provider
            from gateway.webapp_listener import use_own_sign_in
            self._undo_own_sign_in = await asyncio.to_thread(use_own_sign_in, webapp)
        auth_required, trusted_hosts, trusted_origins = await asyncio.to_thread(
            web.compute_auth_gate_boundary,
            self._state.bound_host,
            False,
            None,
            None,
            listener_public_url=own_url,
        )
        self.overlay.withhold_session_token = True
        self.overlay.bound_host = self._state.bound_host
        self.overlay.bound_port = self._state.bound_port
        self.overlay.loopback_companion = getattr(self._state, "loopback_companion", None)
        self.overlay.auth_required = auth_required
        self.overlay.trusted_public_hosts = trusted_hosts
        self.overlay.trusted_public_origins = trusted_origins
        if own_url is not None:
            self.overlay.listener_public_url = own_url
        elif hasattr(self.overlay, "listener_public_url"):
            delattr(self.overlay, "listener_public_url")
        if webapp is not None:
            self.overlay.ui_surface = "webapp"
            self.overlay.web_dist = webapp.dist
            self.overlay.webapp_home = webapp.home
            if os.environ.get("HERMES_DASHBOARD_SESSION_TOKEN", "").strip():
                from hermes_cli.web_server_session_token import resolve_session_token
                self.overlay.provisioned_session_token = await asyncio.to_thread(resolve_session_token)
            elif hasattr(self.overlay, "provisioned_session_token"):
                delattr(self.overlay, "provisioned_session_token")
            assert token is not None
            browser_credential.set_webapp_credential(token, self.overlay)
            self._has_webapp_credential = True
            surface_lifespan = webapp_surface_lifespan(web.app, self.overlay)
            await surface_lifespan.__aenter__()
            self._surface_lifespan = surface_lifespan
        else:
            self.overlay.ui_surface = "gateway"
        self._overlay_bound = True

    def refresh_public_url(self, public_url: str) -> None:
        """A warm-pool claim or hot reload updated ``webapp.public_url`` under the running listener.
        The sign-in gate was built into the server at start, so a URL that would flip it is refused."""
        webapp = getattr(self._state, "webapp", None)
        if webapp is None or self.web is None:
            return
        from hermes_cli.web_server_boundary import listener_auth_required, public_url_hosts

        target_state, host = self.state, self._state.bound_host
        if listener_auth_required(host, public_url_hosts(public_url)) != target_state.auth_required:
            raise RuntimeError("this listener needs a restart to change whether its public address requires sign-in")
        auth_required, trusted_hosts, trusted_origins = self.web.compute_auth_gate_boundary(
            host, False, None, None, listener_public_url=public_url,
        )
        self._state.webapp = dataclasses.replace(webapp, public_url=public_url)
        target_state.listener_public_url = public_url
        target_state.trusted_public_hosts = trusted_hosts
        target_state.trusted_public_origins = trusted_origins
        target_state.auth_required = auth_required

    def _unbind_overlay(self) -> None:
        from hermes_cli import browser_credential

        undo_own_sign_in, self._undo_own_sign_in = self._undo_own_sign_in, None
        if undo_own_sign_in is not None:
            undo_own_sign_in()
        if self._has_webapp_credential:
            self._has_webapp_credential = False
            browser_credential.clear_webapp_credential(self.overlay)
        self._overlay_bound = False

    async def ensure(self):
        """Ensure the shared host is loaded and bind this listener's overlay + surface lifespan once."""
        if self.web is not None and self._overlay_bound:
            return self.web
        if self._lock is None:
            self._lock = asyncio.Lock()
        async with self._lock:
            if self.web is not None and self._overlay_bound:
                return self.web
            if self._closed:
                raise RuntimeError("gateway API stopped")
            web = await self._host.ensure()
            if self._closed:
                if self._owns_host:
                    await self._host.close()
                raise RuntimeError("gateway API stopped")
            try:
                await self._bind_overlay(web)
                if self._closed:
                    raise RuntimeError("gateway API stopped")
            except BaseException:
                surface, self._surface_lifespan = self._surface_lifespan, None
                if surface is not None:
                    await surface.__aexit__(None, None, None)
                self._unbind_overlay()
                if self._owns_host:
                    await self._host.close()
                raise
            self.web = web
            return web

    async def close(self) -> None:
        self._closed = True
        surface, self._surface_lifespan = self._surface_lifespan, None
        try:
            if surface is not None:
                await surface.__aexit__(None, None, None)
        finally:
            self._unbind_overlay()
            self.web = None
            if self._owns_host:
                await self._host.close()

    async def __call__(self, scope, receive, send):
        from hermes_cli.web_server_surface import bind_listener_state

        if scope["type"] not in {"http", "websocket"}:
            return
        try:
            web = await self.ensure()
        except Exception:
            logger.exception("Gateway dashboard API failed to load")
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 1011})
            else:
                from starlette.responses import JSONResponse
                await JSONResponse({"error": "dashboard_unavailable"}, status_code=500)(scope, receive, send)
            return
        with bind_listener_state(self.overlay):
            await web.app(scope, receive, send)


def _listener_socket(family, kind, proto, port: int, *, dual_stack: bool = False) -> socket.socket:
    """The listener's unbound socket; a fixed *port* may bind again at once (``_REUSE_FIXED_PORT``)
    or is held exclusively (``_EXCLUSIVE_FIXED_PORT``). A *dual_stack* IPv6 socket (the ``::``
    wildcard) takes IPv4 connections too."""
    listener = socket.socket(family, kind, proto)
    if dual_stack:
        # "::" means every address, as Linux binds it by default. Windows binds IPv6 only otherwise:
        # IPv4 clients would never reach the Webapp, and the exclusive hold below would cover the
        # IPv6 port alone, leaving 0.0.0.0 on the same port to another program.
        listener.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
    if port and _REUSE_FIXED_PORT:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    elif port and _EXCLUSIVE_FIXED_PORT:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
    return listener


def _bind_primary(listener, address, companion) -> None:
    if companion:
        from hermes_platform.host.facts import has_interface_address
        if not has_interface_address(address[0]):
            raise OSError(errno.EADDRNOTAVAIL, "address not assigned to an interface")
    listener.bind(address)


def _companion_socket(host: str, port: int, backlog: int) -> socket.socket:
    """The listening loopback socket on *port* beside a specific-address bind; a failure names it."""
    family, kind, proto, _, address = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)[0]
    companion = _listener_socket(family, kind, proto, port)
    try:
        companion.bind(address)
        companion.listen(backlog)
        companion.setblocking(False)
    except OSError as exc:
        companion.close()
        raise ListenerAddressError(f"{host}:{port}", exc) from exc
    return companion


def _listener_public_url(webapp) -> str | None:
    """The public URL the listener answers to: the Webapp's own ``webapp.public_url`` ("" for none),
    never ``dashboard.public_url``, which describes ``hermes dashboard``. None leaves the listener
    reading ``dashboard.public_url`` (main's private listener, or a runtime ``--listen`` override
    when ``webapp.public_url`` is unset)."""
    return None if webapp is None else webapp.public_url


def _resolve_listener_boundary(host: str, webapp, *, ignore_dashboard_public_url: bool = False):
    """Pre-mount boundary tuple ``(public_url, trusted_hosts, trusted_origins, auth_required)``."""
    from hermes_cli.web_server_boundary import (
        _dashboard_public_hosts, _dashboard_public_origins, listener_auth_required,
        public_hosts_engage_gate, public_url_hosts, public_url_origins, should_require_auth,
    )

    public_url = "" if (webapp is None and ignore_dashboard_public_url) else _listener_public_url(webapp)
    if public_url is None:
        trusted = _dashboard_public_hosts()
        origins = _dashboard_public_origins()
        auth_required = listener_auth_required(host, trusted)
    else:
        trusted = public_url_hosts(public_url)
        origins = public_url_origins(public_url)
        auth_required = should_require_auth(host) or public_hosts_engage_gate(trusted)
    return public_url, trusted, origins, auth_required


def _bind_or_adopt_sockets(
    host: str,
    port: int,
    companion_host: str | None,
    backlog: int,
    existing_sockets: tuple[socket.socket, socket.socket | None] | None,
) -> tuple[socket.socket, socket.socket | None, int]:
    """Bind fresh listening socket(s), or adopt pre-dup'd sockets for a same-address hot rebind."""
    if existing_sockets is not None:
        listener, companion = existing_sockets
        listener.setblocking(False)
        if companion is not None:
            companion.setblocking(False)
        return listener, companion, listener.getsockname()[1]
    family, kind, proto, _, address = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)[0]
    listener = _listener_socket(family, kind, proto, port,
                                dual_stack=family == socket.AF_INET6 and address[0] == "::")
    companion = None
    try:
        _bind_primary(listener, address, companion_host)
        if port:
            listener.listen(backlog)
        listener.setblocking(False)
        bound_port = listener.getsockname()[1]
        if companion_host:
            companion = _companion_socket(companion_host, bound_port, backlog)
    except BaseException:
        listener.close()
        if companion is not None:
            companion.close()
        raise
    return listener, companion, bound_port


async def _start_listener(
    runner,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    webapp=None,
    app_host: GatewayAppHost | None = None,
    native: bool = True,
    existing_sockets: tuple[socket.socket, socket.socket | None] | None = None,
    ignore_dashboard_public_url: bool = False,
) -> GatewayAPIHandle:
    from gateway.webapp_listener import dial_origin, loopback_companion
    from hermes_cli.web_server_lifecycle import build_listener_server

    loaded_web = sys.modules.get("hermes_cli.web_server")
    loaded_app = getattr(loaded_web, "app", None)
    if (loaded_app is not None
            and getattr(loaded_app.state, "gateway_runner", None) not in (None, runner)):
        raise RuntimeError("gateway API already started")
    host_owner = app_host if app_host is not None else ensure_app_host(runner)
    host_owner.acquire()
    listener = None
    companion = None
    mount = None
    try:
        public_url, trusted, origins, auth_required = await asyncio.to_thread(
            _resolve_listener_boundary, host, webapp, ignore_dashboard_public_url=ignore_dashboard_public_url,
        )
        companion_host = loopback_companion(host) if webapp is not None else None
        state = types.SimpleNamespace(
            bound_host=host, bound_port=None, auth_required=auth_required,
            loopback_companion=companion_host, trusted_public_hosts=trusted,
            trusted_public_origins=origins, gateway_runner=runner,
            session_authority=getattr(runner, "session_authority", None), webapp=webapp,
        )
        if public_url is not None:
            state.listener_public_url = public_url
        mount = GatewayDashboardMount(runner, state, app_host=host_owner)
        config, server = await asyncio.to_thread(
            build_listener_server, mount, host, port,
            auth_required=state.auth_required, timeout_graceful_shutdown=5, lifespan="off",
        )
        listener, companion, bound_port = _bind_or_adopt_sockets(
            host, port, companion_host, config.backlog, existing_sockets,
        )
        state.bound_port = bound_port
        mount.overlay.bound_port = bound_port
        sockets = [listener] if companion is None else [listener, companion]
        if not config.loaded:
            config.load()
        config.loaded_app = GatewayRuntimeAPI(config.loaded_app, runner, mount, native=native)
        if state.auth_required or loaded_web is not None or webapp is not None:
            await mount.ensure()
        server.lifespan = config.lifespan_class(config)
        install_proactor_accept_guard(asyncio.get_running_loop())
        await server.startup(sockets=sockets)
        if not server.started or server.should_exit:
            raise RuntimeError("gateway API lifespan startup failed")
    except BaseException:
        if listener is not None:
            listener.close()
        if companion is not None:
            companion.close()
        if mount is not None:
            await mount.close()
        await host_owner.release()
        raise

    task_name = "gateway-webapp-api" if webapp is not None else "gateway-api"

    async def serve():
        try:
            await server.main_loop()
        finally:
            try:
                await server.shutdown(sockets=sockets)
            finally:
                listener.close()
                if companion is not None:
                    companion.close()
                try:
                    await mount.close()
                finally:
                    await host_owner.release()

    task = asyncio.create_task(serve(), name=task_name)
    return GatewayAPIHandle(
        api_origin=dial_origin(listener.getsockname()[0], bound_port),
        server=server, task=task, app=mount, socket=listener, companion=companion,
    )


async def start_gateway_api(runner, *, host: str = "127.0.0.1", port: int = 0, webapp=None) -> GatewayAPIHandle:
    """Start a gateway HTTP/WS listener (private ``session_api`` when ``webapp is None``, or ``webapp_api``).

    Multiple listeners for the same *runner* share one reference-counted :class:`GatewayAppHost`
    so stopping or rebinding ``webapp_api`` never tears down ``http_lifespan`` or ``gateway_runner``.
    """
    ignore_dash = webapp is None and bool(getattr(runner, "_private_ignores_dashboard_public_url", False))
    return await _start_listener(
        runner, host=host, port=port, webapp=webapp,
        native=(webapp is None), ignore_dashboard_public_url=ignore_dash,
    )


async def start_webapp_api(
    runner,
    *,
    host: str,
    port: int,
    webapp,
    existing_sockets: tuple[socket.socket, socket.socket | None] | None = None,
) -> GatewayAPIHandle:
    """Start or hot-rebind the Webapp listener on *runner*'s shared :class:`GatewayAppHost`."""
    return await _start_listener(
        runner, host=host, port=port, webapp=webapp,
        native=False, existing_sockets=existing_sockets,
    )


def warm_gateway_dashboard(runner) -> None:
    """Mount the dashboard in the background once the gateway is READY (supervised gateways, whose
    clients — Desktop, the dashboard SPA — call its routes right away). Never raises."""
    handle = getattr(runner, "session_api", None)
    mount = getattr(handle, "app", None)
    if not isinstance(mount, GatewayDashboardMount) or mount.loaded:
        return

    async def _warm():
        try:
            await mount.ensure()
        except Exception:
            if not mount._closed:
                logger.warning("Gateway dashboard API warm-up failed; it loads on first request", exc_info=True)

    runner._gateway_dashboard_warmup = asyncio.get_running_loop().create_task(
        _warm(), name="gateway-dashboard-warmup")


_SESSION_SOCKET_MODULE = "tui_gateway.ws"


def preload_session_socket() -> "asyncio.Task | None":
    """Start importing the ``/api/ws`` handler (``tui_gateway.ws``, ~0.7 s of CPU) off the loop.

    Unloaded, the first upgrade imports it on the event loop while the client's 10 s open timeout
    runs, and a CPU-starved host turns that into a failed attach right after READY. Only a client's
    own idle-exit gateway preloads: a supervised one may never get a native client, and the module
    swaps ``sys.stdout``/excepthooks and starts an update check at import."""
    if _SESSION_SOCKET_MODULE in sys.modules:
        return None
    import importlib
    task = asyncio.create_task(asyncio.to_thread(importlib.import_module, _SESSION_SOCKET_MODULE),
                               name="gateway-ws-preload")
    # A startup that raises before awaiting it must not add "Task exception was never retrieved".
    task.add_done_callback(lambda done: done.cancelled() or done.exception())
    return task


async def await_session_socket_preload(task: "asyncio.Task | None", *, timeout: float = 30.0) -> None:
    """Let the preload finish before READY, for at most ``timeout`` seconds. Never raises: a failed or
    still-running import is finished (or retried) by the first attach (:func:`session_socket_handler`)."""
    if task is None:
        return
    try:
        await asyncio.wait_for(asyncio.shield(task), timeout)
    except TimeoutError:
        logger.warning("Session WebSocket handler preload still running after %.0fs; publishing READY", timeout)
    except Exception:
        logger.warning("Session WebSocket handler preload failed; it loads on first attach", exc_info=True)


async def session_socket_handler():
    """``tui_gateway.ws.handle_ws``, fetched on a worker thread: an attach that arrives while the
    module is still loading (a preload that outlived its READY bound) would otherwise block the
    event loop, and every connection on it, on the import lock the preload thread holds."""
    import importlib
    return (await asyncio.to_thread(importlib.import_module, _SESSION_SOCKET_MODULE)).handle_ws


async def stop_gateway_api(handle: GatewayAPIHandle) -> None:
    """Drain sockets without stopping the session authority or taking signals."""
    handle.server.should_exit = True
    # The bootstrap supervisor reports listener failure. Cleanup must still
    # reach adapter/worker settlement when that listener raised or was cancelled.
    await asyncio.shield(asyncio.gather(handle.task, return_exceptions=True))


def _embedded_chat_enabled() -> bool:
    """``web_server._DASHBOARD_EMBEDDED_CHAT_ENABLED`` without importing the dashboard (always True
    unless a loaded dashboard says otherwise)."""
    web = sys.modules.get("hermes_cli.web_server")
    return True if web is None else bool(getattr(web, "_DASHBOARD_EMBEDDED_CHAT_ENABLED", True))


def _restart_wait_read(runner, scope) -> bool:
    from gateway.drain_control import restart_wait_read
    return scope['type'] == 'http' and restart_wait_read(runner, scope.get('method'), scope.get('path'))


async def _read_bounded_http_body(scope, receive, limit: int) -> tuple[bytes | None, Any]:
    """Read at most *limit* bytes from an ASGI HTTP *receive*, returning ``(body, replay_receive)``.

    Returns ``(None, receive)`` without draining past *limit* when ``Content-Length`` or streamed
    chunks exceed *limit*, or when the client disconnects before the body ends.
    """
    for name, value in scope.get('headers') or ():
        if name.lower() == b'content-length':
            try:
                if int(value) > limit:
                    return None, receive
            except ValueError:
                return None, receive
    chunks: list[bytes] = []
    size = 0
    while True:
        message = await receive()
        msg_type = message.get('type')
        if msg_type == 'http.disconnect':
            return None, receive
        if msg_type != 'http.request':
            continue
        chunk = message.get('body', b'')
        size += len(chunk)
        if size > limit:
            return None, receive
        if chunk:
            chunks.append(chunk)
        if not message.get('more_body', False):
            break
    raw = b''.join(chunks)
    delivered = False

    async def replay_receive():
        nonlocal delivered
        if not delivered:
            delivered = True
            return {'type': 'http.request', 'body': raw, 'more_body': False}
        return await receive()

    return raw, replay_receive


async def _restart_wait_socket_ticket(runner, scope, receive) -> tuple[bool, Any]:
    from gateway.drain_control import restart_wait_open, restart_wait_socket_ticket
    from hermes_cli.web_session_sockets import MAX_BATCH_TICKET_BODY_BYTES
    if (scope['type'] != 'http' or scope.get('method') != 'POST'
            or scope.get('path') != '/api/webapp/socket-ticket'
            or not restart_wait_open(runner)):
        return False, receive
    body, replay_receive = await _read_bounded_http_body(scope, receive, MAX_BATCH_TICKET_BODY_BYTES)
    if body is None:
        return False, receive
    query = scope.get('query_string', b'').decode('latin-1')
    if restart_wait_socket_ticket(runner, scope.get('method'), scope.get('path'), query, body=body):
        return True, replay_receive
    return False, receive


class GatewayRuntimeAPI:
    """Redeem private local tickets at the existing WS subprotocol boundary.

    Other credentials and HTTP routes retain the complete dashboard gate. Local
    bootstrap never grants an exposure/worker ticket interactive permissions.
    *web_app* is the dashboard mount (or any object whose ``state`` carries the listener's
    ``bound_host`` / ``auth_required`` / ``trusted_public_hosts``).
    """
    def __init__(self, app, runner, web_app, *, native: bool = True):
        self.app, self.runner, self.web_app, self.native = app, runner, web_app, native

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'websocket':
            return await self._serve(scope, receive, send)
        # Every WebSocket (a session, a terminal still resolving its argv, a console), counted from
        # the moment it reaches the gateway until it ends: the s6 dependency-generation restart
        # (gateway/dependency_generation_exit.py) never runs under one.
        self.runner._live_websockets = getattr(self.runner, '_live_websockets', 0) + 1
        try:
            if scope.get('path') != '/api/ws':
                return await self._serve(scope, receive, send)
            return await self._serve_session_socket(scope, receive, send)
        finally:
            self.runner._live_websockets -= 1

    async def _serve_session_socket(self, scope, receive, send):
        started = accepted = False

        async def send_watched(message):
            nonlocal started, accepted
            started = True
            accepted = accepted or message.get('type') == 'websocket.accept'
            await send(message)

        try:
            return await self._serve(scope, receive, send_watched)
        except Exception as exc:
            # Uvicorn answers an upgrade that raised before accept with HTTP 500 and logs it only to
            # its own logger, never gateway.log: the dialing cron worker or managed worker sees a bare
            # InvalidStatus (#139922). Name the cause here; uvicorn still sends the 500, but only when
            # nothing was sent yet: a handler that had closed the upgrade already got its 403 out.
            if not accepted:
                logger.error('Gateway refused a session WebSocket upgrade from %s %s: %s: %s',
                             scope.get('hermes.gateway_socket_peer') or scope.get('client'),
                             'after its handler had refused it' if started else 'with HTTP 500',
                             type(exc).__name__, exc, exc_info=True)
            raise

    async def _serve(self, scope, receive, send):
        descriptor = getattr(self.runner, 'session_runtime_descriptor', None)
        if scope['type'] not in {'http', 'websocket'} or descriptor is None:
            return await self.app(scope, receive, send)
        draining_socket = (descriptor['state'] in {'ready', 'draining'}
            and (self.runner._draining or descriptor['state'] == 'draining')
            and scope['type'] == 'websocket' and scope['path'] == '/api/ws')
        if (descriptor['state'] != 'ready' or self.runner._draining) and not draining_socket:
            admitted = _restart_wait_read(self.runner, scope)
            if not admitted:
                admitted, receive = await _restart_wait_socket_ticket(self.runner, scope, receive)
            if not admitted:
                if scope['type'] == 'websocket':
                    await send({'type': 'websocket.close', 'code': 1013})
                else:
                    from starlette.responses import JSONResponse
                    await JSONResponse({'error': 'gateway_not_ready', 'state': descriptor['state']},
                                       status_code=503)(scope, receive, send)
                return
        # Capture before Uvicorn's proxy middleware rewrites scope.client (native grants, both kinds).
        scope['hermes.gateway_socket_peer'] = scope.get('client')
        if not self.native:
            scope['hermes.native_disabled'] = True
        from gateway.run_idle_exit import attached_client, note_client_activity
        if scope['type'] != 'websocket' or scope['path'] != '/api/ws':
            note_client_activity(self.runner)  # dashboard/API traffic keeps an idle-exit gateway up
            return await self.app(scope, receive, send)
        original_receive = receive
        allow_draining = False
        admitted_in_wait = False
        from gateway.drain_control import restart_wait_open

        async def receive_admitted():
            message = await original_receive()
            # Only a socket admitted INTO the restart wait (to answer a parked prompt) outlives it. One
            # opened before the wait is cut as before: its client reconnects to the next owner, and a
            # held one (a kanban worker polling its card) would otherwise pin the drain to its cap.
            if ((descriptor['state'] != 'ready' or self.runner._draining) and not allow_draining
                    and not (admitted_in_wait and restart_wait_open(self.runner))):
                return {'type': 'websocket.disconnect', 'code': 1013}
            return message

        receive = receive_admitted
        from starlette.websockets import WebSocket
        from hermes_cli.web_server_boundary import (
            _gateway_ws_ticket_from_subprotocol, ws_client_reason, ws_host_origin_reason,
        )
        state = getattr(self.web_app, 'state', None)
        scope['app'] = self.web_app
        ws = WebSocket(scope, receive, send)
        ticket, reason = _gateway_ws_ticket_from_subprotocol(ws)
        # Native grants are loopback-only on the private listener (native=True), so a non-native
        # listener (Webapp) or a remote ticket never touches session_ticket_store.
        native_peer = self.native and bool(ws.client) and ws.client.host in {'127.0.0.1', '::1'}
        if not self.native or reason == 'none' or ws.headers.get('origin') or (reason == 'ok' and not native_peer):
            if draining_socket:
                # Let a Webapp tab's ticket reach its normal upgrade gate during restart wait: only a
                # surface that mints browser tickets redeems one there (elsewhere the loopback gate
                # takes ``?token=``).
                from hermes_cli.web_server_surface import policy
                admitted_in_wait = (reason == 'ok' and 'internal' not in ws.query_params
                                    and policy(state).gateway_ticket
                                    and restart_wait_open(self.runner))
                if not admitted_in_wait:
                    await ws.close(code=1013)
                    return
            return await self.app(scope, receive, send)
        if (reason != 'ok' or not _embedded_chat_enabled()
                or ws_host_origin_reason(ws, state) is not None or ws_client_reason(ws, state) is not None
                or ws.headers.get('origin') or not native_peer):
            await ws.close(code=4403)
            return
        operator = True
        try:
            grant = self.runner.session_ticket_store.redeem(ticket, profile_id=None, purpose='interactive')
        except PermissionError:
            operator = False
            try:
                grant = self.runner.session_ticket_store.redeem(ticket, profile_id=None, purpose='worker-adoption')
            except PermissionError:
                # Browser/OAuth tickets have a separate issuer.
                if draining_socket:
                    await ws.close(code=1013)
                    return
                return await self.app(scope, receive, send)
        allow_draining = not operator
        # Decided here, at admission, not at the mint: a restart wait that opened after the client's
        # discovery still refuses the machine poller that asked to stay out of it (a Kanban worker),
        # which would otherwise hold the turn the wait is waiting on.
        admitted_in_wait = restart_wait_open(self.runner) and not grant.get('refuse_restart_wait')
        # A restart's after-turn wait still owns its turns: an interactive client attaches to answer
        # a parked approval/clarify (#139041); stop() closes this window.
        def refused() -> bool:
            return ((descriptor['state'] != 'ready' or self.runner._draining) and not allow_draining
                    and not admitted_in_wait)
        if refused():
            await ws.close(code=1013)
            return
        from gateway.session_authorities import authority_for_profile_id
        authority = authority_for_profile_id(self.runner, grant['profile_id'])
        if authority is None:
            await ws.close(code=4403)
            return
        # The ticket names the served profile; this connection binds to that home's authority.
        scope['hermes.session_authority'] = authority
        from gateway.runtime_bootstrap import DASHBOARD_LOGIN
        from gateway.session_contract import CANONICAL_GATEWAY_PROTOCOL
        from gateway.session_authorities import owner_scope
        # Counted before the handler fetch yields: the ticket is already redeemed, so an idle check
        # in between would otherwise see no client and exit under this first connection.
        with attached_client(self.runner):
            handle_ws = await session_socket_handler()
            if refused():  # a drain or stop that began while the handler loaded
                await ws.close(code=1013)
                return
            with owner_scope(authority):
                await handle_ws(ws, auth_identity={'user_id': grant['subject'], 'provider': 'local',
                                                  'profile_id': grant['profile_id'],
                                                  'instance_id': grant['instance_id'],
                                                  'capabilities': grant['capabilities'], 'native_bootstrap': True,
                                                  'profile_scope': grant.get('scope', 'profile'),
                                                  # The dashboard relays this socket for a client signed in
                                                  # to it (the grant's ``via``, set at the mint).
                                                  **({'relayed_login': True}
                                                     if grant.get('via') == DASHBOARD_LOGIN else {})},
                                subprotocol=CANONICAL_GATEWAY_PROTOCOL, operator=operator)

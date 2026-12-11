"""Runtime API listener startup, bounded Webapp address-wait retries, and private-listener fallback."""
from __future__ import annotations

import asyncio
from contextlib import suppress
import errno
import logging
from pathlib import Path
import socket
import sys
import time
from typing import Any
from urllib.parse import urlsplit

# Log-record parity with gateway/run_runtime.py.
logger = logging.getLogger("gateway.run_runtime")

# A specific ``webapp.host`` (a LAN or tailnet address) may not be assigned to an interface yet when this
# gateway starts: Tailscale, Headscale or WireGuard hand the address to the interface a moment after their
# daemon reports ready, and a DHCP lease lands the same way. The bind then fails with EADDRNOTAVAIL, and
# the gateway keeps running with the Webapp off (see below) — nothing crashes, so no Restart= policy
# retries it and the address stays dark until someone restarts the gateway by hand. Wait, bounded, for the
# address to appear, then bind again. Only EADDRNOTAVAIL is waited out, so a busy port or a refused bind
# still reports at once.
WEBAPP_ADDRESS_WAIT_SECONDS = 20.0
_WEBAPP_ADDRESS_POLL_SECONDS = 0.5


async def _wait_for_address_retry(runner, delay: float) -> None:
    """Sleep up to *delay* seconds for the address to appear, waking at once on shutdown."""
    shutdown_event = getattr(runner, "_shutdown_event", None)
    if isinstance(shutdown_event, asyncio.Event):
        if shutdown_event.is_set():
            return
        with suppress(TimeoutError):
            await asyncio.wait_for(shutdown_event.wait(), timeout=delay)
        return
    await asyncio.sleep(delay)


async def _close_listener_if_stopping(run_api, runner, handle) -> bool:
    """Close a freshly started listener if shutdown began while it was binding; True when closed."""
    from gateway.run_common import startup_should_abort
    if not startup_should_abort(runner):
        return False
    stop_api = getattr(run_api, "stop_gateway_api", None)
    if callable(stop_api):
        await stop_api(handle)
    return True


class ApiPortError(ValueError):
    """``gateway.api_port`` is not a port: a configuration verdict, not a retryable fault."""


def private_listener_port() -> int:
    """``gateway.api_port`` for main's private loopback listener, else 0 (ephemeral).

    Pinning it lets an SSH ``PermitOpen`` rule or an OS sandbox allow only known loopback ports. A value that
    is not a port fails rather than falling back to a random port such a rule would block anyway.
    """
    from gateway.webapp_listener import configured_port
    from hermes_cli.config import load_config_readonly

    section = load_config_readonly().get("gateway")
    value = section.get("api_port") if isinstance(section, dict) else None
    # Not False or 0.0: equal to 0, but not a port.
    if value in (None, "", "0") or (type(value) is int and value == 0):
        return 0
    port = configured_port(value)
    if port is None:
        # No value in the message: an expanded ${VAR} may hold anything, and this lands in service logs.
        raise ApiPortError("gateway.api_port must be 0 or a port number (1-65535)")
    return port


def _start_private_listener(run_api, runner):
    """Main's private listener on 127.0.0.1, on ``gateway.api_port`` when pinned."""
    port = private_listener_port()
    return run_api.start_gateway_api(runner, **({"port": port} if port else {}))


def exit_on_invalid_api_port() -> None:
    """Exit EX_CONFIG (the generated units park on it) for a bad ``gateway.api_port``, before ``--replace``
    stops a running gateway for a launch that cannot start."""
    try:
        private_listener_port()
    except ApiPortError as exc:
        from gateway.restart import GATEWAY_FATAL_CONFIG_EXIT_CODE
        logger.error("Gateway exiting %d: %s", GATEWAY_FATAL_CONFIG_EXIT_CODE, exc)
        print(exc, file=sys.stderr, flush=True)
        raise SystemExit(GATEWAY_FATAL_CONFIG_EXIT_CODE) from None


async def _start_gateway_api_waiting_for_address(run_api, runner, *, host, port, webapp, wait_seconds):
    """Start the gateway's listener, waiting out a specific ``webapp.host`` an interface has not been given yet.

    A failed start leaves nothing behind (``start_gateway_api`` closes its listener and clears its
    runner), so retrying is safe. Only EADDRNOTAVAIL on an enabled Webapp with a specific
    non-loopback, non-wildcard address is retried: loopback/wildcard binds, a private listener,
    a busy port, a refused bind and the loopback companion's own failure (``ListenerAddressError``)
    are reported at once, as before. Returns ``None`` when shutdown or restart starts before the
    listener is published.
    """
    from gateway.run_common import startup_should_abort
    from gateway.webapp_listener import loopback_companion

    wait_for_address = wait_seconds > 0 and webapp is not None and bool(loopback_companion(host))
    deadline = time.monotonic() + wait_seconds
    warned = False

    async def _start():
        # Without the Webapp the listener is main's: the same call, a private port (ephemeral unless pinned).
        return await (run_api.start_gateway_api(runner, host=host, port=port, webapp=webapp)
                      if webapp is not None else _start_private_listener(run_api, runner))

    while True:
        if startup_should_abort(runner):
            return None
        try:
            handle = await _start()
        except run_api.ListenerAddressError:
            raise  # the loopback socket beside a specific address: its address does not appear later
        except OSError as exc:
            if startup_should_abort(runner):
                return None
            remaining = deadline - time.monotonic()
            if not wait_for_address or exc.errno != errno.EADDRNOTAVAIL or remaining <= 0:
                raise
            if not warned:
                logger.warning("Webapp: %s is not assigned to any interface yet; retrying for up to %.0fs",
                               host, remaining)
                warned = True
            await _wait_for_address_retry(runner, min(_WEBAPP_ADDRESS_POLL_SECONDS, remaining))
        else:
            if await _close_listener_if_stopping(run_api, runner, handle):
                return None
            return handle


def _webapp_unavailable_reason(exc: BaseException, *, host: str, port: int, run_api) -> str:
    """Format the operator-facing reason when Webapp startup falls back to the private listener."""
    from gateway.webapp_listener import BrowserCredentialError, loopback_companion

    if isinstance(exc, SystemExit):
        return str(exc.code).strip()  # the gate's own message names the fix
    if isinstance(exc, BrowserCredentialError):
        return str(exc)  # names the file and why it cannot be stored
    if isinstance(exc, OSError) and exc.filename:  # the browser credential's file, not the port
        return f"could not use {exc.filename} ({exc.strerror or exc})"
    cause = (exc.strerror or exc) if isinstance(exc, OSError) else exc
    # Only the specific address itself; a loopback socket that cannot bind (``::1`` with IPv6
    # loopback off) keeps the OS's words.
    if (loopback_companion(host) and isinstance(exc, OSError) and exc.errno == errno.EADDRNOTAVAIL
            and not isinstance(exc, run_api.ListenerAddressError)):
        cause = "the address is not assigned to any network interface on this machine"
    # A specific address's loopback socket names its own address (run_api.ListenerAddressError).
    address = getattr(exc, "address", None) or f"{host}:{port}"
    return f"could not listen on {address} ({cause})"


def _webapp_lifecycle_lock(runner: Any) -> asyncio.Lock:
    """Return the single per-runner lock serializing ``webapp-reload``, ``webapp-sign-out``, and ``apply-claim``."""
    lock = getattr(runner, "_webapp_lifecycle_lock", None)
    if lock is None:
        lock = asyncio.Lock()
        runner._webapp_lifecycle_lock = lock
    return lock


def _bound_port_of(handle: Any) -> int | None:
    if handle is None:
        return None
    state = getattr(getattr(handle, "app", None), "state", None)
    bound = getattr(state, "bound_port", None)
    if isinstance(bound, int) and bound > 0:
        return bound
    origin = getattr(handle, "api_origin", None)
    if isinstance(origin, str) and origin:
        try:
            return urlsplit(origin).port
        except ValueError:
            return None
    return None


def _serving_status(host: str, port: int) -> dict[str, Any]:
    from gateway.webapp_listener import bind_origin, dial_origin

    status: dict[str, Any] = {"state": "serving", "url": dial_origin(host, port), "reason": None}
    if own := bind_origin(host, port):
        status["address"] = own
    return status


def _watch_webapp_task(runner: Any, handle: Any) -> None:
    """Watch ``webapp_api.task``: unexpected death marks Webapp unavailable without crashing the gateway."""
    task = getattr(handle, "task", None)
    if task is None or not callable(getattr(task, "add_done_callback", None)):
        return

    def _on_done(done: asyncio.Task) -> None:
        if getattr(runner, "webapp_api", None) is not handle:
            return
        if getattr(runner, "_draining", False) or getattr(getattr(handle, "server", None), "should_exit", False):
            return
        exc = None if done.cancelled() else done.exception()
        reason = f"Webapp listener stopped unexpectedly ({exc})" if exc is not None else "Webapp listener stopped unexpectedly"
        logger.error("Webapp listener exited unexpectedly; gateway stays up: %s", reason, exc_info=exc)
        runner.webapp_api = None
        runner.webapp_status = {"state": "unavailable", "url": None, "reason": reason}

    task.add_done_callback(_on_done)


async def _record_webapp_failure(
    runner: Any,
    home: Path,
    exc: BaseException,
    *,
    host: str,
    port: int,
    run_api: Any,
    rotate_credential: bool = True,
) -> dict[str, Any]:
    from gateway.webapp_listener import BrowserCredentialError, browser_session_token

    reason = _webapp_unavailable_reason(exc, host=host, port=port, run_api=run_api)
    logger.error("Webapp unavailable: %s", reason)
    runner.webapp_status = {"state": "unavailable", "url": None, "reason": reason}
    if rotate_credential and not isinstance(exc, BrowserCredentialError):
        # Open tabs keep sending their credential to whatever answers on the Webapp's port, and that
        # is not this gateway now. Replace it, so one captured there never opens this gateway; the
        # tabs sign in again once the Webapp is back.
        try:
            await asyncio.to_thread(browser_session_token, home, rotate=True)
        except OSError as write_error:
            logger.warning("Could not replace the Webapp's browser credential: %s", write_error)
    return dict(runner.webapp_status)


def _port_collision_reason(runner: Any, port: int) -> str | None:
    session_port = _bound_port_of(getattr(runner, "session_api", None))
    if session_port is not None and port == session_port:
        return (
            f"webapp.port ({port}) collides with the gateway's private API port ({session_port}); "
            "choose a different webapp.port"
        )
    return None


async def _stop_webapp_handle(runner: Any, handle: Any, run_api: Any, *, close_sockets: bool = True) -> None:
    if handle is None:
        return
    if close_sockets:
        from hermes_cli import web_session_sockets
        web_session_sockets.close_all()
    if getattr(runner, "webapp_api", None) is handle:
        runner.webapp_api = None
    stop_api = getattr(run_api, "stop_gateway_api", None)
    if callable(stop_api):
        await stop_api(handle)


async def _close_host_if_present(runner: Any) -> None:
    app_host = getattr(runner, "app_host", None)
    if app_host is not None and callable(getattr(app_host, "close", None)):
        await app_host.close()


async def _abort_dual_startup(runner: Any, run_api: Any, private: Any) -> None:
    stop_api = getattr(run_api, "stop_gateway_api", None)
    if private is not None and hasattr(private, "server") and callable(stop_api):
        await stop_api(private)
    runner.session_api = None
    runner.webapp_api = None
    await _close_host_if_present(runner)


async def _start_boot_webapp(
    runner: Any,
    home: Path,
    run_api: Any,
    private: Any,
    *,
    host: str,
    port: int,
    webapp: Any,
    address_wait: float,
) -> bool:
    """Start the initial Webapp listener at boot under ``_webapp_lifecycle_lock``.

    Returns False if shutdown/abort interrupted startup (after tearing down *private*).
    """
    from gateway.run_common import startup_should_abort

    collision = _port_collision_reason(runner, port)
    if collision is not None:
        logger.error("Webapp unavailable: %s", collision)
        runner.webapp_status = {"state": "unavailable", "url": None, "reason": collision}
        return True
    try:
        webapp_handle = await _start_gateway_api_waiting_for_address(
            run_api, runner, host=host, port=port, webapp=webapp, wait_seconds=address_wait,
        )
    except (Exception, SystemExit) as exc:  # health: allow BLE001 -- Webapp listener bind/credential/auth-gate failures keep private session_api alive and record reason in webapp_status
        if startup_should_abort(runner):
            await _abort_dual_startup(runner, run_api, private)
            return False
        await _record_webapp_failure(runner, home, exc, host=host, port=port, run_api=run_api)
        return True
    except BaseException:
        # CancelledError / KeyboardInterrupt: tear down the private listener we started and propagate.
        await _abort_dual_startup(runner, run_api, private)
        raise
    if webapp_handle is None:
        await _abort_dual_startup(runner, run_api, private)
        return False
    runner.webapp_api = webapp_handle
    _watch_webapp_task(runner, webapp_handle)
    runner.webapp_status = _serving_status(host, port)
    return True


async def start_gateway_runtime_api(runner, *, address_wait: float = WEBAPP_ADDRESS_WAIT_SECONDS):
    from gateway import run_api, run_runtime
    from gateway.run_common import startup_should_abort
    from gateway.webapp_listener import (
        STARTING, listener_plan, register_control_verbs, resolve_listen_override,
    )
    from hermes_constants import get_hermes_home

    home = get_hermes_home()
    loop = asyncio.get_running_loop()
    runner._webapp_loop = loop
    if getattr(runner, "_listen_override", None) is None:
        runner._listen_override = resolve_listen_override()
    if not hasattr(runner, "webapp_api"):
        runner.webapp_api = None
    lock = _webapp_lifecycle_lock(runner)
    # The bootstrap registered these before its control socket answered; a runner started without it
    # (an embedded gateway) gets them here, before the listener's slow start.
    register_control_verbs(runner, home, loop=loop)
    async with lock:
        host, port, webapp, unusable = await asyncio.to_thread(
            listener_plan, home, listen=runner._listen_override,
        )
        already_reloaded = getattr(runner, "_webapp_reload_applied_seq", 0) > 0 or runner.webapp_api is not None
        if not already_reloaded:
            # A webapp: block that asks for the Webapp but cannot be used is reported with its reason.
            runner.webapp_status = ({"state": "unavailable", "url": None, "reason": unusable} if unusable
                                    else {"state": "off", "url": None, "reason": None} if webapp is None
                                    else dict(STARTING))
        api_port = await asyncio.to_thread(private_listener_port)
        runner._private_ignores_dashboard_public_url = (webapp is not None or unusable is not None) and api_port == 0
        try:
            private = await _start_private_listener(run_api, runner)
        except BaseException:
            if startup_should_abort(runner):
                await _abort_dual_startup(runner, run_api, None)
                return
            await _close_host_if_present(runner)
            raise
        if await _close_listener_if_stopping(run_api, runner, private):
            runner.session_api = None
            await _close_host_if_present(runner)
            return
        runner.session_api = private

        if not already_reloaded and webapp is not None:
            started = await _start_boot_webapp(
                runner, home, run_api, private,
                host=host, port=port, webapp=webapp, address_wait=address_wait,
            )
            if not started:
                return

    runner.session_runtime_descriptor['api_origin'] = runner.session_api.api_origin
    for authority in run_runtime._authorities(runner):
        await run_runtime._recover_profile_bot_mailbox(runner, authority)


def _dup_handle_sockets(handle: Any) -> tuple[socket.socket, socket.socket | None] | None:
    """Duplicate *handle*'s listening socket(s) for a zero-gap same-address hot rebind."""
    primary = getattr(handle, "socket", None)
    if primary is None:
        return None
    dup_primary = primary.dup()
    dup_companion = None
    try:
        dup_primary.setblocking(False)
        companion = getattr(handle, "companion", None)
        if companion is not None:
            dup_companion = companion.dup()
            dup_companion.setblocking(False)
    except BaseException:
        _close_socket_pair((dup_primary, dup_companion))
        raise
    return dup_primary, dup_companion


def _close_socket_pair(pair: tuple[socket.socket, socket.socket | None] | None) -> None:
    if pair is None:
        return
    for sock in pair:
        if sock is not None:
            with suppress(OSError):
                sock.close()


def _same_host(left: Any, right: Any) -> bool:
    if left is None or right is None:
        return left is None and right is None
    from gateway.webapp_listener import _bare_host, _canonical_host

    return _canonical_host(_bare_host(str(left))) == _canonical_host(_bare_host(str(right)))


def _classify_bind_transition(old_handle: Any, host: str, port: int) -> str:
    """Classify the bind transition from *old_handle* to *(host, port)*:
    ``"none"``, ``"same"`` (identical normalized host/port/companion -> dup),
    ``"overlapping"`` (same port, different host or companion -> stop old first), or
    ``"disjoint"`` (different port -> start new before stopping old)."""
    from gateway.webapp_listener import loopback_companion

    if old_handle is None:
        return "none"
    old_state = getattr(getattr(old_handle, "app", None), "state", None)
    old_port = _bound_port_of(old_handle)
    if old_state is None or old_port != port:
        return "disjoint"
    if (
        _same_host(getattr(old_state, "bound_host", None), host)
        and _same_host(getattr(old_state, "loopback_companion", None), loopback_companion(host))
    ):
        return "same"
    return "overlapping"


def _prevalidate_webapp_sync(host: str, webapp: Any) -> bool:
    """Validate browser credential + pure auth gate before closing an active Webapp listener.
    Returns ``auth_required``."""
    from gateway.run_api import _listener_public_url
    from gateway.webapp_listener import browser_session_token, use_own_sign_in
    from hermes_cli import web_server

    browser_session_token(webapp.home)
    own_url = _listener_public_url(webapp)
    undo = use_own_sign_in(webapp)
    try:
        auth_required, _hosts, _origins = web_server.compute_auth_gate_boundary(
            host, False, None, None, listener_public_url=own_url,
        )
    finally:
        if undo is not None:
            undo()
    return auth_required


def _can_refresh_in_place(old_handle: Any, host: str, port: int, webapp: Any, new_auth_required: bool) -> bool:
    """True when *old_handle* already binds *(host, port)* with the same auth gate and sign-in client."""
    from gateway.webapp_listener import loopback_companion
    from hermes_cli.dashboard_auth import listener_client
    from hermes_cli.webapp_access import sign_in_client

    old_state = getattr(getattr(old_handle, "app", None), "state", None)
    if old_state is None:
        return False
    if not _same_host(getattr(old_state, "bound_host", None), host) or _bound_port_of(old_handle) != port:
        return False
    if not _same_host(getattr(old_state, "loopback_companion", None), loopback_companion(host)):
        return False
    if bool(getattr(old_state, "auth_required", False)) != new_auth_required:
        return False
    # If Web Access added, updated, or removed its own Nous Portal client, cycle so listener_client swaps.
    desired_client = sign_in_client(webapp.home)
    if desired_client != listener_client.current():
        return False
    return True


async def _cycle_webapp_listener(
    runner: Any,
    home: Path,
    run_api: Any,
    old_handle: Any,
    *,
    host: str,
    port: int,
    webapp: Any,
    address_wait: float,
) -> dict[str, Any]:
    from gateway.webapp_listener import STARTING, webapp_status_snapshot

    collision = _port_collision_reason(runner, port)
    if collision is not None:
        await _stop_webapp_handle(runner, old_handle, run_api, close_sockets=True)
        logger.error("Webapp unavailable: %s", collision)
        runner.webapp_status = {"state": "unavailable", "url": None, "reason": collision}
        return webapp_status_snapshot(runner)

    try:
        new_auth_required = await asyncio.to_thread(_prevalidate_webapp_sync, host, webapp)
    except (Exception, SystemExit) as exc:  # health: allow BLE001 -- invalid credential/auth-gate during hot reload must never crash the gateway
        await _stop_webapp_handle(runner, old_handle, run_api, close_sockets=True)
        await _record_webapp_failure(
            runner, home, exc, host=host, port=port, run_api=run_api, rotate_credential=False,
        )
        return webapp_status_snapshot(runner)

    if old_handle is not None and await asyncio.to_thread(
        _can_refresh_in_place, old_handle, host, port, webapp, new_auth_required,
    ):
        old_url = getattr(old_handle.app.state, "listener_public_url", None)
        if webapp.public_url is not None and old_url != webapp.public_url:
            old_handle.app.refresh_public_url(webapp.public_url)
        runner.webapp_status = _serving_status(host, port)
        return webapp_status_snapshot(runner)

    old_state = getattr(getattr(old_handle, "app", None), "state", None)
    transition = _classify_bind_transition(old_handle, host, port)
    duped = None
    if transition == "same":
        try:
            duped = _dup_handle_sockets(old_handle)
        except OSError as exc:
            logger.error("Webapp socket dup() failed during hot rebind; keeping live listener: %s", exc)
            return webapp_status_snapshot(runner)

    runner.webapp_status = dict(STARTING)
    if transition == "overlapping":
        # Same port on a different host (e.g. 127.0.0.1:P <-> 0.0.0.0:P or specific IP with
        # loopback_companion): pre-validation already passed, so release the old bind first to
        # avoid EADDRINUSE against our own retiring listener.
        await _stop_webapp_handle(runner, old_handle, run_api, close_sockets=True)
        old_handle = None

    try:
        if duped is not None:
            new_handle = await run_api.start_webapp_api(
                runner, host=host, port=port, webapp=webapp, existing_sockets=duped,
            )
            duped = None  # ownership transferred to new_handle
        else:
            new_handle = await _start_gateway_api_waiting_for_address(
                run_api, runner, host=host, port=port, webapp=webapp, wait_seconds=address_wait,
            )
    except (Exception, SystemExit) as exc:  # health: allow BLE001 -- hot-reload bind/auth/credential failure records unavailable and keeps session_api alive
        _close_socket_pair(duped)
        await _stop_webapp_handle(runner, old_handle, run_api, close_sockets=True)
        await _record_webapp_failure(runner, home, exc, host=host, port=port, run_api=run_api)
        return webapp_status_snapshot(runner)

    if new_handle is None:
        await _stop_webapp_handle(runner, old_handle, run_api, close_sockets=True)
        runner.webapp_status = {"state": "off", "url": None, "reason": None}
        return webapp_status_snapshot(runner)

    runner.webapp_api = new_handle
    _watch_webapp_task(runner, new_handle)
    runner.webapp_status = _serving_status(host, port)
    if old_handle is not None:
        auth_flipped = bool(getattr(old_state, "auth_required", False)) != new_auth_required
        await _stop_webapp_handle(runner, old_handle, run_api, close_sockets=auth_flipped)
    return webapp_status_snapshot(runner)


async def drain_webapp_reloads(
    runner: Any,
    home: Path,
    *,
    address_wait: float | None = None,
) -> dict[str, Any]:
    """Drain queued ``webapp-reload`` sequence numbers until ``_webapp_reload_applied_seq`` catches up."""
    from gateway.webapp_listener import webapp_status_snapshot

    result = webapp_status_snapshot(runner)
    while getattr(runner, "_webapp_reload_applied_seq", 0) < getattr(runner, "_webapp_reload_seq", 0):
        target_seq = runner._webapp_reload_seq
        try:
            result = await reload_webapp_listener(runner, home=home, address_wait=address_wait)
        finally:
            if getattr(runner, "_webapp_reload_applied_seq", 0) < target_seq:
                runner._webapp_reload_applied_seq = target_seq
    return result


async def reload_webapp_listener(
    runner: Any,
    home: Path | None = None,
    *,
    address_wait: float | None = None,
) -> dict[str, Any]:
    """Reconcile ``runner.webapp_api`` with current ``config.yaml`` without restarting the gateway.

    Runs serialized under ``runner._webapp_lifecycle_lock`` in the launch profile scope. Never
    touches ``runner.session_api``, ``GatewayAppHost``, ``PTY_REGISTRY``, or active agent turns.
    """
    from gateway import run_api
    from gateway.webapp_listener import STARTING, listener_plan, webapp_status_snapshot
    from hermes_cli.dashboard_auth.registry import refresh_dashboard_auth_providers
    from hermes_constants import get_hermes_home
    from tui_gateway.launch_profile_policy import launch_profile_scope_if_multiplexed

    target_home = Path(home) if home is not None else get_hermes_home()
    wait = WEBAPP_ADDRESS_WAIT_SECONDS if address_wait is None else address_wait
    async with _webapp_lifecycle_lock(runner):
        if getattr(runner, "_draining", False):
            raise RuntimeError("Cannot reload Webapp while the gateway is draining.")
        with launch_profile_scope_if_multiplexed():
            host, port, webapp, unusable = await asyncio.to_thread(
                listener_plan, target_home, listen=getattr(runner, "_listen_override", None),
            )
            await asyncio.to_thread(refresh_dashboard_auth_providers)
            old_handle = getattr(runner, "webapp_api", None)
            if webapp is None:
                if old_handle is not None:
                    runner.webapp_status = dict(STARTING)
                    await _stop_webapp_handle(runner, old_handle, run_api, close_sockets=True)
                runner.webapp_status = (
                    {"state": "unavailable", "url": None, "reason": unusable}
                    if unusable
                    else {"state": "off", "url": None, "reason": None}
                )
                return webapp_status_snapshot(runner)
            return await _cycle_webapp_listener(
                runner, target_home, run_api, old_handle,
                host=host, port=port, webapp=webapp, address_wait=wait,
            )

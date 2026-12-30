"""Serve-process lifecycle: parent death watchdog, port-conflict preflight, READY announcement, browser open, trusted proxies.
"""

import asyncio
import contextlib
import logging
import ipaddress
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional
from utils import atomic_json_write

if TYPE_CHECKING:  # pragma: no cover - annotation only
    import uvicorn

# Same logger the code used before extraction (record parity).
_log = logging.getLogger("hermes_cli.web_server")


def _process_start_marker(pid: int) -> str:
    """Return a cross-runtime marker for the current incarnation of ``pid``.

    ``ProcessLookupError`` means the process is absent; other failures stay
    distinct so callers fail safe rather than killing a healthy backend.
    """
    if sys.platform == "linux":
        try:
            stat_line = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        except FileNotFoundError as exc:
            raise ProcessLookupError(pid) from exc

        # Field 2 (comm) may contain spaces/parens; split after its final ')'
        # so field 3 is index 0 and field 22 (starttime) is index 19.
        fields = stat_line.rsplit(")", 1)[1].strip().split()
        if len(fields) < 20 or not fields[19].isdigit():
            raise OSError(f"invalid /proc stat data for PID {pid}")
        return f"linux:{fields[19]}"

    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        process_query_limited_information = 0x1000
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
        kernel32.GetProcessTimes.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        handle = kernel32.OpenProcess(process_query_limited_information, False, pid)
        if not handle:
            error = ctypes.get_last_error()
            if error in (87, 1168):  # invalid parameter / not found
                raise ProcessLookupError(pid)
            raise OSError(error, f"OpenProcess failed for PID {pid}")

        creation, exit_time, kernel, user = (wintypes.FILETIME() for _ in range(4))
        try:
            if not kernel32.GetProcessTimes(
                handle, ctypes.byref(creation), ctypes.byref(exit_time), ctypes.byref(kernel), ctypes.byref(user)
            ):
                raise OSError(ctypes.get_last_error(), f"GetProcessTimes failed for PID {pid}")
        finally:
            kernel32.CloseHandle(handle)

        filetime = (creation.dwHighDateTime << 32) | creation.dwLowDateTime
        return f"win:{filetime + 504911232000000000}"

    result = subprocess.run(["ps", "-p", str(pid), "-o", "lstart="], capture_output=True, text=True, encoding="utf-8",
                            errors="replace", check=False)
    marker = result.stdout.strip()
    if result.returncode == 0 and marker:
        return f"ps:{marker}"
    # Only known "missing pid" signals become ProcessLookupError; anything else stays OSError so the
    # watchdog degrades to pid liveness instead of exiting on a healthy backend.
    if (result.returncode == 1 and not marker) or "no such process" in result.stderr.lower():
        raise ProcessLookupError(pid)
    raise OSError(f"ps could not inspect PID {pid}: {result.stderr.strip()}")


def _valid_parent_start_marker(marker: str) -> bool:
    prefix, separator, value = marker.partition(":")
    if not separator or not value or value != value.strip():
        return False
    if prefix in ("linux", "win", "winms"):
        return value.isdigit()
    if prefix != "ps":
        return False
    # ``ps -o lstart=`` renders as ``Sat Aug 29 15:04:31 2026``. A marker split
    # on whitespace somewhere in the env plumbing arrives as ``ps:Sat`` -- a
    # real-looking identity that can never match, so the watchdog would exit a
    # live backend. Require a full value (#98132).
    tokens = value.split()
    has_year = any(token.isdigit() and len(token) == 4 for token in tokens)
    has_time = any(":" in token for token in tokens)
    return len(tokens) >= 4 and has_year and has_time


def _parent_start_marker_mismatch_is_conclusive(actual: str, expected: str) -> bool:
    """Whether a marker mismatch proves the Desktop parent was replaced.

    ``linux:`` jiffies and ``win:``/``winms:`` FILETIME markers are machine
    values; a mismatch there is PID-reuse evidence. The POSIX fallback (macOS
    has no ``/proc``) is ``ps -o lstart=`` -- a wall-clock string rendered in
    the current TZ/locale. Electron caches it once per app lifetime while the
    backend re-renders it per spawn, so a timezone change (or DST, or column
    padding) makes the SAME instant differ byte-for-byte. Any ``ps:`` mismatch
    is therefore inconclusive (#95693, #93958).
    """
    return not (actual.startswith("ps:") or expected.startswith("ps:"))


def _parent_start_markers_match(actual: str, expected: str) -> bool:
    """Compare parent markers across Desktop generations.

    Old Windows Desktop sends .NET ticks (``win:``); new builds send Electron's
    creation time in Unix ms (``winms:``) to avoid launching PowerShell. The
    backend reads the exact FILETIME and normalizes only for ``winms``.
    """
    if actual == expected:
        return True
    if not actual.startswith("win:") or not expected.startswith("winms:"):
        return False

    try:
        dotnet_ticks = int(actual.removeprefix("win:"))
        expected_unix_ms = int(expected.removeprefix("winms:"))
    except ValueError:
        return False

    dotnet_ticks_at_unix_epoch = 621_355_968_000_000_000
    actual_unix_ms = (dotnet_ticks - dotnet_ticks_at_unix_epoch) // 10_000
    return actual_unix_ms == expected_unix_ms


def _warm_gateway_module() -> None:
    """Pre-import heavy modules so the event loop is not stalled on first use.

    Cold Windows installs pay .pyc compilation + Defender scans (15-30s) on
    these chains; the first WS RPC burst (setup.status, setup.runtime_check,
    gateway.ready→resolve_skin, model.options) pulled them in on the loop
    thread (#60800). Warm them all off-loop while the socket is already open.
    """
    for mod in (
        "hermes_cli.gateway",
        "hermes_cli.auth",  # provider auth state
        "providers",  # provider plugin discovery (below) imports every profile's module chain
        "hermes_cli.runtime_provider",
        "hermes_cli.skin_engine",  # resolve_skin() config + skin engine init
        "hermes_cli.inventory",  # provider catalogs + models.dev cache
        "hermes_cli.model_switch",
    ):
        try:
            __import__(mod)
        except Exception:  # health: allow BLE001 -- best-effort warm-up; the real import reports
            _log.debug("warm-up import of %s failed", mod, exc_info=True)
    try:
        # Provider plugins carry their own auth chains (token exchange, CLI probes): warm them too.
        import providers
        providers.list_providers()
    except Exception:  # health: allow BLE001 -- best-effort warm-up; discovery reports on real use
        _log.debug("warm-up provider discovery failed", exc_info=True)


def _resolve_restart_drain_timeout() -> float:
    try:
        from hermes_cli.gateway import _get_restart_drain_timeout
        return _get_restart_drain_timeout()
    except ImportError:
        from gateway.restart import DEFAULT_GATEWAY_RESTART_DRAIN_TIMEOUT
        return DEFAULT_GATEWAY_RESTART_DRAIN_TIMEOUT


def _eager_reconcile_own_session_db() -> None:
    """Bring this process's own state.db schema current at startup — read-only first.

    The dashboard is a view layer; the gateway owns the writer. A healthy store
    must never see a second writer from this process (its close-time checkpoint
    and a possible FTS rebuild are the two-writer corruption vector, #107688 /
    #100896). Access-mode semantics
    (no bootstrap of a missing store; one additive catch-up of a store that lags
    SCHEMA_SQL, only while no gateway owns it, #79531 / #140315) live in the routers' own-store opener,
    :func:`hermes_cli.web_server_sessions._open_session_db_at_path`. Never
    raises: an unfixable store still gets the per-poll read-probe heal.
    """
    try:
        from hermes_cli.web_server_sessions import _open_session_db_for_profile

        _open_session_db_for_profile(None, read_only=True).close()
    except Exception as exc:
        _log.warning(
            "startup schema reconcile of state.db failed (%s); session "
            "reads will report the store unavailable until owner recovery", exc,
        )


def _read_bound_port(server: "uvicorn.Server", fallback: int) -> int:
    """Read the OS-assigned port from the live uvicorn socket (ephemeral port-0 discovery)."""
    if server.servers and server.servers[0].sockets:
        return server.servers[0].sockets[0].getsockname()[1]
    return fallback


def _write_dashboard_ready_file(actual_port: int) -> None:
    """Publish the port through an atomic ready file when ``HERMES_DESKTOP_READY_FILE`` is set.

    Windows Desktop launches via ``pythonw.exe`` (no console flash) cannot use
    stdout for the port announcement, so Electron waits for this JSON instead.
    """
    target = os.environ.get("HERMES_DESKTOP_READY_FILE")
    if not target:
        return

    try:
        atomic_json_write(Path(target), {"port": int(actual_port)}, indent=None, separators=(",", ":"))
    except Exception as exc:
        _log.warning("Failed to write dashboard ready file %r: %s", target, exc)


def _maybe_open_browser(host: str, actual_port: int, open_browser: bool, initial_profile: str) -> None:
    """Open the dashboard URL in the user's browser if appropriate.

    Skips headless Linux (no DISPLAY/WAYLAND_DISPLAY) so a TUI browser can't
    SIGHUP the server; maps ``0.0.0.0``/``::`` binds to ``127.0.0.1``.
    """
    if not open_browser:
        return

    import webbrowser

    from hermes_constants import is_wsl

    # WSL has no DISPLAY/WAYLAND_DISPLAY but can still open the Windows-side
    # browser, so it counts as having a display.
    _is_wsl = is_wsl()

    _has_display = (
        sys.platform != "linux"
        or _is_wsl
        or bool(os.environ.get("DISPLAY"))
        or bool(os.environ.get("WAYLAND_DISPLAY"))
    )
    if not _has_display:
        _log.debug(
            "Skipping browser-open: no DISPLAY or WAYLAND_DISPLAY detected "
            "(headless Linux). Pass --no-open to suppress this detection."
        )
        return

    from hermes_cli.url_utils import format_url_host

    _display_host = host if host not in ("0.0.0.0", "::") else "127.0.0.1"
    _open_url = f"http://{format_url_host(_display_host)}:{actual_port}"
    if initial_profile:
        from urllib.parse import quote
        _open_url += f"/?profile={quote(initial_profile)}"

    def _open():
        try:
            time.sleep(1.0)
            if _is_wsl:
                # webbrowser.open() on WSL often fails silently (no native
                # browser registered in the Linux side); delegate to the
                # Windows host via powershell.exe instead.
                try:
                    import subprocess

                    subprocess.Popen(
                        [
                            "powershell.exe",
                            "-NoProfile",
                            "-Command",
                            f"Start-Process '{_open_url}'",
                        ],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    return
                except Exception:
                    pass  # Fall through to standard webbrowser.
            webbrowser.open(_open_url)
        except Exception:
            pass

    threading.Thread(target=_open, daemon=True).start()


def _terminal_stdout():
    """The process's real stdout when it is an open terminal, else None.

    ``sys.stdout`` may point elsewhere (importing the TUI gateway points it at stderr), so the
    terminal test is made on the stream a one-use link would be written to. A missing or closed
    stream counts as not interactive.
    """
    out = sys.__stdout__
    try:
        return out if out is not None and out.isatty() else None
    except (OSError, ValueError):
        return None


def _announce_launch_link(state, host: str, actual_port: int, open_browser: bool, initial_profile: str) -> None:
    """Hand the operator this start's one-use launch link (``web_routers.webapp.launch_url``): the
    dashboard's pages never carry the session token. Printed always; opened in the browser too when
    asked. A launch ticket only this OS user's connection can spend may cross a browser launcher's
    argv; elsewhere (macOS, the BSDs, WSL) the link reaches the browser through a user-only page."""
    from urllib.parse import quote

    from agent.memory_provider import spawn_context_thread
    from gateway.webapp_listener import _one_use_links_work
    from hermes_cli.gateway_runtime_discovery import login_session_uid
    from hermes_cli.url_utils import format_url_host
    from hermes_cli.web_routers.webapp import LAUNCH_TICKET_TTL_SECONDS, launch_url
    from hermes_cli.webapp_launcher import _open, _open_privately
    from hermes_constants import get_hermes_home

    origin = f"http://{format_url_host(host if host not in ('0.0.0.0', '::') else '127.0.0.1')}:{actual_port}"
    query = f"?profile={quote(initial_profile)}" if initial_profile else ""
    checked = _one_use_links_work()
    login_uid = login_session_uid(os.getpid())
    out = _terminal_stdout()
    # Optional output: a closed or failing stream never aborts the start.
    with contextlib.suppress(OSError, ValueError):
        if out is None:
            # Service-manager output and pipes end up in logs: never a live link there.
            print("  Run `hermes dashboard` in a terminal on this computer for a one-use link that opens it.",
                  file=sys.__stdout__ or sys.stderr, flush=True)
        else:
            print(f"  Open Hermes with this one-use link (valid for {LAUNCH_TICKET_TTL_SECONDS} seconds; "
                  "run `hermes dashboard` again for a new one):", file=out, flush=True)
            print(f"  {launch_url(state, origin, query, checked=checked, login_uid=login_uid)}", file=out, flush=True)
    if open_browser:
        url = launch_url(state, origin, query, checked=checked, login_uid=login_uid)
        spawn_context_thread(lambda: _open(url) if checked else _open_privately(get_hermes_home(), url),
                             name="dashboard-launch-open").start()


def _is_serve_orphaned(
    desktop_pid: int,
    expected_start_marker: Optional[str] = None,
    *,
    pid_exists=None,
    process_start_marker=None,
) -> bool:
    """True when the exact Desktop process that owns this backend is gone.

    ``HERMES_PARENT_PID`` is the Electron PID, not necessarily our PPID (the
    Windows ``hermes.exe`` launcher adds shims), so never compare getppid().
    The start marker (newer Desktops) defeats PID recycling; PID-only probing
    stays for older ones. Any inconclusive failure keeps serving (fail-safe).
    """
    try:
        if expected_start_marker is not None:
            probe = process_start_marker or _process_start_marker
            try:
                actual_marker = probe(int(desktop_pid))
            except ProcessLookupError:
                return True
            except Exception:
                actual_marker = None

            if actual_marker is not None:
                if _parent_start_markers_match(actual_marker, expected_start_marker):
                    return False
                if _parent_start_marker_mismatch_is_conclusive(actual_marker, expected_start_marker):
                    return True
                # Inconclusive marker: degrade to PID liveness instead of exiting.

        if pid_exists is None:
            from gateway.status import _pid_exists

            pid_exists = _pid_exists
        return not bool(pid_exists(int(desktop_pid)))
    except Exception:
        return False


#: Ceiling on the post-orphan graceful unwind before the hard exit takes over.
#: The desktop is already gone, so nothing escalates for us and this is the
#: whole budget: comfortably past the 5s exit-flush budget
#: (``HERMES_TUI_EXIT_FLUSH_BUDGET_S``), still short enough to keep the reap prompt.
_ORPHAN_EXIT_CEILING_S = 10.0


def _request_orphan_shutdown() -> threading.Timer:
    """Ask this backend to shut itself down, with a hard-exit backstop.

    ``os._exit`` here skipped the flush-on-kill handlers this same process
    installs before serving (#96095, ``install_exit_flush_signal_handlers``)
    and every ``atexit`` hook, so an unclean desktop exit dropped the in-memory
    transcripts that a SIGTERM from a live desktop persists to ``state.db``.
    Raise SIGTERM instead, and keep the reap guaranteed the way ``cli.py``'s
    ``_arm_exit_watchdog`` does: a daemon timer that ``os._exit``\\ s if the
    unwind stalls (it survives ``Py_FinalizeEx``'s non-daemon thread joins).
    ``raise_signal`` reaches Python's handler on Windows too, where
    ``os.kill(pid, SIGTERM)`` would terminate the process without running it.

    Returns the armed ceiling timer.
    """
    ceiling = threading.Timer(_ORPHAN_EXIT_CEILING_S, os._exit, args=(0,))
    ceiling.daemon = True
    ceiling.start()
    signal.raise_signal(signal.SIGTERM)
    return ceiling


def _start_parent_death_watchdog() -> None:
    """Exit when the exact desktop parent that spawned this backend dies.

    Desktop passes its PID and, in newer versions, a start marker (defeats PID
    reuse) plus a per-spawn nonce (makes mixed-version plumbing fail safe:
    marker without nonce or vice versa disables the watchdog).
    """
    raw_pid = os.environ.get("HERMES_PARENT_PID")
    # Empty inherited values mean "absent", not "marker present but blank".
    start_marker = os.environ.get("HERMES_PARENT_START_MARKER") or None
    nonce = os.environ.get("HERMES_PARENT_NONCE") or None

    try:
        desktop_pid = int(raw_pid or "")
    except (TypeError, ValueError):
        return
    if desktop_pid <= 0:
        return

    has_marker = start_marker is not None
    if has_marker != (nonce is not None):
        return
    if has_marker and (not _valid_parent_start_marker(start_marker or "") or not nonce or nonce != nonce.strip()):
        # Disarming is fail-safe (the backend keeps serving) but must not be
        # traceless: this backend will never reap itself if the Desktop dies.
        _log.warning(
            "Parent-death watchdog disabled: unusable HERMES_PARENT_START_MARKER=%r / nonce; "
            "falling back to no parent tracking for desktop PID %s.",
            start_marker,
            desktop_pid,
        )
        return

    try:
        poll = max(0.5, float(os.environ.get("HERMES_SERVE_WATCHDOG_POLL_S", "2.0")))
    except (TypeError, ValueError):
        poll = 2.0

    def _loop() -> None:
        while not _is_serve_orphaned(desktop_pid, start_marker):
            time.sleep(poll)
        try:
            _log.warning(
                "Parent-death watchdog: desktop PID %s appears orphaned (expected_start_marker=%r); shutting down.",
                desktop_pid,
                start_marker,
            )
        except Exception:
            pass
        _request_orphan_shutdown()

    threading.Thread(target=_loop, daemon=True, name="serve-parent-watchdog").start()


# Port-conflict sentinel (#93608): uvicorn's bind_socket() turns EADDRINUSE into
# a bare ERROR + exit 1, indistinguishable from a crash for the Desktop spawn.
# We probe the exact bind first and emit ONE machine-readable stdout line plus a
# distinct exit code. 75 == BSD EX_TEMPFAIL, the codebase's "transient
# environmental condition" convention (gateway/restart.py, kanban_db.py).
PORT_IN_USE_EXIT_CODE = 75
_PORT_IN_USE_SENTINEL = "BACKEND_PORT_IN_USE port={port}"


def _is_addr_in_use_error(exc: OSError) -> bool:
    """True when ``exc`` is the platform's address-in-use bind failure."""
    import errno

    # POSIX, Linux, macOS, WinSock; WSAEADDRINUSE also surfaces as winerror.
    return exc.errno in {errno.EADDRINUSE, 98, 48, 10048} or getattr(exc, "winerror", None) == 10048


def _port_bind_conflict(host: str, port: int) -> bool:
    """Probe whether binding ``host:port`` would fail with EADDRINUSE.

    ``port == 0`` (ephemeral) never conflicts, so it is skipped. Any probe
    error other than address-in-use returns ``False`` so uvicorn surfaces it
    with its normal diagnostics (bad host, EACCES, …). After a backend
    migration retired the old backend, this home's gateway on *port* is a
    conflict whatever the OS would allow (``web_server_port_holder``).
    """
    if not port:
        return False
    from hermes_cli.web_server_port_holder import gateway_port_after_migration
    if gateway_port_after_migration(port) is not None:
        return True
    import socket as _socket

    family = _socket.AF_INET6 if ":" in host else _socket.AF_INET
    try:
        probe = _socket.socket(family, _socket.SOCK_STREAM)
    except OSError:
        return False
    try:
        _exclusive = getattr(_socket, "SO_EXCLUSIVEADDRUSE", None)
        if sys.platform == "win32" and _exclusive is not None:
            # Windows SO_REUSEADDR binds over a live LISTEN socket and can never
            # detect a conflict; SO_EXCLUSIVEADDRUSE fails with 10048 exactly
            # when another socket holds the port (#93608).
            probe.setsockopt(_socket.SOL_SOCKET, _exclusive, 1)
        else:
            # Match uvicorn's own bind flags so the probe conflicts exactly when
            # its bind would: TIME_WAIT remnants pass, a live LISTEN fails.
            probe.setsockopt(_socket.SOL_SOCKET, _socket.SO_REUSEADDR, 1)
        probe.bind((host, port))
    except OSError as exc:
        return _is_addr_in_use_error(exc)
    except Exception:
        return False
    finally:
        probe.close()
    return False


def _write_machine_sentinel_line(line: str) -> None:
    """Write a machine-parsed sentinel line to the REAL stdout (fd 1).

    ``tui_gateway.server`` redirects ``sys.stdout`` to stderr at import (#94724),
    so a ``print()`` sentinel never reaches the Desktop's stdout pipe; fd 1 is
    untouched. If fd 1 is unwritable (pythonw.exe) fall back to ``print()`` for
    humans only — pythonw spawns discover the port via the ready file. Never
    raises.
    """
    try:
        os.write(1, (line + "\n").encode())
    except OSError:
        try:
            print(line, flush=True)
        except Exception:
            pass


def _report_port_in_use(host: str, port: int, *, headless: Optional[bool] = None) -> int:
    """Print the machine sentinel + a human hint naming the holder; return the exit code.

    The sentinel line is always first. When this home's gateway holds the address (proved by the
    gateway itself and its live listener, ``web_server_port_holder``) the hint says so and the code is EX_CONFIG: a
    retry never frees the port, so a supervisor should stop. Anything else keeps the generic
    hint and :data:`PORT_IN_USE_EXIT_CODE`."""
    from gateway.restart import GATEWAY_FATAL_CONFIG_EXIT_CODE
    from hermes_cli.web_server_port_holder import (
        describe_gateway_holder, gateway_holding_port, gateway_port_after_migration,
    )

    _write_machine_sentinel_line(_PORT_IN_USE_SENTINEL.format(port=port))
    # After a backend migration the gateway on *port* is the holder for any address of that port.
    holder = gateway_holding_port(port, host=host) or gateway_port_after_migration(port)
    if holder is not None:
        print("\n".join(describe_gateway_holder(holder, host, port, headless=headless)), flush=True)
        return GATEWAY_FATAL_CONFIG_EXIT_CODE
    print(
        f"  Port {port} on {host} is already in use — likely another "
        "'hermes serve' / 'hermes dashboard' backend or the Hermes gateway. "
        "Stop the other process, or pass --port <other> "
        "(--port 0 picks a free ephemeral port).",
        flush=True,
    )
    return PORT_IN_USE_EXIT_CODE


_DEFAULT_DASHBOARD_FORWARDED_ALLOW_IPS = ("127.0.0.1", "::1")


def hsts_app(served_app, dashboard_config: dict[str, Any]):
    """*served_app*, sending ``Strict-Transport-Security: max-age=86400`` when ``dashboard.hsts`` is true.

    Off unless asked for: a browser applies the header to the host NAME on every port, so for a day it
    stops opening any other service it reached at plain ``http://`` under that name. Sent only on a
    request uvicorn resolved to ``https``. Hermes serves no TLS itself, so that is ``X-Forwarded-Proto``
    from a trusted proxy on a listener behind the sign-in gate, and never a plain-HTTP response
    (RFC 6797 section 7.2). The wrapper sits outside the app, so redirects and the 500 Starlette builds
    for an unhandled error carry the header too; a value the app set itself is kept.
    """
    if dashboard_config.get("hsts") is not True:
        return served_app

    async def app(scope, receive, send):
        if scope.get("type") != "http" or scope.get("scheme") != "https":
            await served_app(scope, receive, send)
            return

        async def send_with_hsts(message):
            if message.get("type") == "http.response.start":
                headers = list(message.get("headers") or [])
                if not any(name.lower() == b"strict-transport-security" for name, _value in headers):
                    message = {**message, "headers": [*headers, (b"strict-transport-security", b"max-age=86400")]}
            await send(message)

        await served_app(scope, receive, send_with_hsts)

    return app


def _dashboard_forwarded_allow_ips(dashboard_config: dict[str, Any]) -> list[str]:
    """Return the bounded proxy addresses uvicorn may trust: loopback plus valid config entries.

    Invalid or unbounded (/0, '*') ``dashboard.trusted_proxies`` entries fail
    closed so client-supplied forwarding headers never become request metadata.
    """
    configured = dashboard_config.get("trusted_proxies", [])
    if configured in (None, ""):
        configured = []
    elif isinstance(configured, str):
        configured = [configured]
    elif not isinstance(configured, (list, tuple)):
        _log.warning(
            "dashboard.trusted_proxies must be a list of IP addresses or CIDR networks; "
            "ignoring %r",
            configured,
        )
        configured = []

    trusted = list(_DEFAULT_DASHBOARD_FORWARDED_ALLOW_IPS)
    for raw_entry in configured:
        if not isinstance(raw_entry, str) or not raw_entry.strip():
            _log.warning(
                "Ignoring invalid dashboard.trusted_proxies entry %r; expected an IP "
                "address or CIDR network",
                raw_entry,
            )
            continue

        entry = raw_entry.strip()
        try:
            if "/" in entry:
                network = ipaddress.ip_network(entry, strict=False)
                if network.prefixlen == 0:
                    raise ValueError("unbounded network")
                normalized = str(network)
            else:
                normalized = str(ipaddress.ip_address(entry))
        except ValueError:
            _log.warning(
                "Ignoring unsafe dashboard.trusted_proxies entry %r; use a bounded IP "
                "address or CIDR network, never '*' or a /0 network",
                raw_entry,
            )
            continue

        if normalized not in trusted:
            trusted.append(normalized)

    if trusted != list(_DEFAULT_DASHBOARD_FORWARDED_ALLOW_IPS):
        _log.info("Dashboard trusted proxies: %s", ", ".join(trusted))

    return trusted


def _uvicorn_console_logging() -> None:
    """uvicorn's default console logging, without its ``dictConfig``.

    ``uvicorn.Config``'s default ``log_config`` runs ``dictConfig``, which calls
    ``logging.shutdown()`` on every live handler: a multiplexed gateway's profile log routers are
    already installed when its listener is built, and a closed router stays closed. The listeners
    pass ``log_config=None`` and get uvicorn's handlers here instead: ``uvicorn`` to stderr,
    ``uvicorn.access`` to stdout, neither propagating into the Hermes log files.
    """
    from uvicorn.config import LOGGING_CONFIG
    from uvicorn.logging import AccessFormatter, DefaultFormatter

    formats = LOGGING_CONFIG["formatters"]
    for name, stream, formatter_cls, fmt in (
        ("uvicorn", sys.stderr, DefaultFormatter, formats["default"]["fmt"]),
        ("uvicorn.access", sys.stdout, AccessFormatter, formats["access"]["fmt"]),
    ):
        logger = logging.getLogger(name)
        logger.propagate = False
        # No console on this stream (Windows pythonw / a detached service: CPython sets the missing
        # stdio to None). uvicorn's ColourizedFormatter reads sys.stdout.isatty() when use_colors is
        # unset, and StreamHandler(None) adopts the same None stream and raises on the first emit --
        # both crashed the gateway before any adapter started (#144932).
        if stream is None:
            continue
        if not logger.handlers:  # a second listener in this process keeps the first one's
            handler = logging.StreamHandler(stream)
            # Passed explicitly: the formatter must judge the stream it actually writes to, and the
            # default would read sys.stdout even for the stderr handler.
            handler.setFormatter(formatter_cls(fmt, use_colors=getattr(stream, "isatty", lambda: False)()))
            logger.addHandler(handler)
    # LOGGING_CONFIG's level for the parent; uvicorn.Config sets only the child loggers' levels.
    logging.getLogger("uvicorn").setLevel(logging.INFO)


def build_listener_server(served_app, host: str, port: int, *, auth_required: bool,
                          ws_ping: Optional[tuple[Optional[float], Optional[float]]] = None,
                          timeout_graceful_shutdown: Optional[float] = 3, lifespan: str = "auto"):
    """uvicorn ``Config`` + ``Server`` for a dashboard or gateway-session listener (FastAPI-free, so
    the gateway can build its session listener without importing the dashboard app).

    WS keepalive ping runs ON the agent event loop; a GIL-holding worker call can starve it for
    minutes, so uvicorn misses the pong and drops a healthy local socket (#53773/#48445/#50005).
    The ping only detects half-open connections (proxy 524, dropped tunnels), impossible on
    loopback where a dead client sends a real FIN/RST -> WebSocketDisconnect. So: no ping on
    loopback; non-loopback sits behind a Cloudflare Tunnel (~100s idle) and keeps a config-driven
    cadence (dashboard.ws_ping_interval/_timeout, #79635) defaulting to 20/20, failed only after
    two consecutive missed pongs while the detection budget stays under that idle cap (#165247: one
    miss is a suspended client, not a gone peer). An explicit ``null``/``0`` turns the ping off for
    a local-only ``0.0.0.0`` bind (#88617). Both rules live in ``web_server_keepalive``, shared
    with ``web_server._build_uvicorn_server``. *ws_ping* overrides the cadence (SSH-isolated
    Desktop backends).
    """
    import uvicorn
    from hermes_cli.config import load_config
    from hermes_cli.web_server_boundary import _DESKTOP_ATTACHMENT_WS_MAX_BYTES, _LOOPBACK_HOST_VALUES
    from hermes_cli.web_server_keepalive import listener_ws_ping, listener_ws_protocol

    try:
        dash_cfg = load_config().get("dashboard") or {}
    except Exception:  # health: allow BLE001 -- same fail-open read as web_server._build_uvicorn_server: a broken config.yaml must not stop the listener
        dash_cfg = {}
    from tui_gateway import event_replay
    event_replay.configure(coalesce_deltas=dash_cfg.get("replay_coalesce_deltas") is not False)

    # permessage-deflate runs zlib on the event loop for every outbound frame, and the gateway sends
    # one frame per streamed token of every running session: under load it was the largest single
    # cost on the loop. Loopback bytes are free, so only a listener remote peers reach (a non-loopback
    # bind, or a loopback bind behind a public URL / tunnel, which engages the auth gate) compresses.
    per_message_deflate = auth_required or host not in _LOOPBACK_HOST_VALUES
    if ws_ping is None:
        ws_ping = listener_ws_ping(host, dash_cfg)
    _uvicorn_console_logging()
    config = uvicorn.Config(
        hsts_app(served_app, dash_cfg), host=host, port=port, log_level="warning", log_config=None,
        # Off by default so _ws_client_is_allowed sees the real peer, not
        # X-Forwarded-For. Gated mode runs behind a TLS terminator and needs
        # X-Forwarded-Proto for cookie Secure flags.
        proxy_headers=auth_required,
        # Loopback-only unless the operator trusts a bounded upstream proxy, so
        # spoofed X-Forwarded-* from arbitrary callers is never honoured.
        forwarded_allow_ips=_dashboard_forwarded_allow_ips(dash_cfg),
        # Two-strike policy (web_server_keepalive): extends the transport's own failure path when
        # the cadence fits the tunnel idle cap; otherwise the auto-resolved transport (pings off /
        # one cycle already owns the budget / no sansio keepalive). Either way the drain guard
        # aborts a peer that stopped reading (a frozen client sends no FIN).
        ws=listener_ws_protocol(ws_ping),
        ws_ping_interval=ws_ping[0],
        ws_ping_timeout=ws_ping[1],
        ws_per_message_deflate=per_message_deflate,
        ws_max_size=_DESKTOP_ATTACHMENT_WS_MAX_BYTES,
        # Desktop sends a single SIGTERM and escalates to SIGKILL ~5s later;
        # uvicorn's default (None) waits on lingering ASGI tasks forever, so a
        # mid-turn request orphans the backend past that budget (#76244). 3s
        # leaves room for lifespan shutdown + cron_stop before the kill.
        timeout_graceful_shutdown=timeout_graceful_shutdown,
        lifespan=lifespan,
    )
    from hermes_cli.web_server_idle_loop import quiet_when_idle
    return config, quiet_when_idle(uvicorn.Server(config))

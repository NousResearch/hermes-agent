"""MCP runtime: background event loop, process-tree orphan reaping, shutdown, and reconciliation."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import errno
import logging
import os
import signal as _signal
import threading
import time
from collections.abc import Generator, Iterable
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Optional

import psutil

from hermes_cli.process_identity import release_process_groups
from hermes_constants import get_hermes_home
from tools.context import is_interrupted
from tools.mcp.models import ServerSpec
from tools.mcp.models import (
    _key_name,
    _key_scope,
    _parse_boolish,
    _resolve_server_key,
    _resolve_tool_timeout,
    _server_key,
    mcp_server_enabled,
)

logger = logging.getLogger("tools.mcp.client")
from tools.mcp.models import get_runtime_store
_store = get_runtime_store()
from tools.mcp import models as _models

_stdio_pids: dict[int, str] = {}
_orphan_stdio_pids: set[int] = set()
_orphan_stdio_pid_servers: dict[int, str] = {}
_stdio_pgids: dict[int, int] = {}
_stdio_starttimes: dict[int, int] = {}

_STDIO_SPAWN_ID = "HERMES_MCP_SPAWN_ID"


class _LockCookie:
    def __init__(self, fh: Any) -> None:
        self._fh = fh

    def release(self) -> None:
        if self._fh is None:
            return
        with contextlib.suppress(Exception):
            if os.name == "posix":
                import fcntl

                fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
            else:
                import portalocker

                portalocker.unlock(self._fh)
        with contextlib.suppress(Exception):
            self._fh.close()
        self._fh = None


def _acquire_lock_on_fh(fh: Any) -> bool:
    if os.name == "posix":
        import fcntl

        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
                return False
            raise
        return True
    import portalocker

    try:
        portalocker.lock(fh, portalocker.LOCK_EX | portalocker.LOCK_NB)
    except portalocker.LockException:
        return False
    return True


def _try_acquire_mcp_discovery_lock() -> Any:
    try:
        lock_path = str(get_hermes_home() / ".mcp-discovery.lock")
        fh = open(lock_path, "w", encoding="utf-8")
    except Exception:
        return _models._LOCK_UNAVAILABLE
    try:
        acquired = _acquire_lock_on_fh(fh)
    except Exception:
        fh.close()
        return _models._LOCK_UNAVAILABLE
    if acquired:
        return _LockCookie(fh)
    fh.close()
    return None


def _mcp_loop_exception_handler(loop, context):
    exc = context.get("exception")
    if not (isinstance(exc, RuntimeError) and "Event loop is closed" in str(exc)):
        loop.default_exception_handler(context)


def _running_loop() -> Optional[asyncio.AbstractEventLoop]:
    with _store.lock:
        loop = _store.loop
    return loop if loop is not None and loop.is_running() else None


def _run_on_mcp_loop(coro_or_factory, timeout: float = 30):
    from agent.async_utils import safe_schedule_threadsafe  # health: allow PLC0415 -- avoid runtime<->agent startup import

    loop = _running_loop()
    if loop is None:
        if asyncio.iscoroutine(coro_or_factory):
            coro_or_factory.close()
        raise RuntimeError("MCP event loop is not running")
    coro = coro_or_factory() if callable(coro_or_factory) else coro_or_factory
    future = safe_schedule_threadsafe(coro, loop, logger=logger, log_message="MCP scheduling failed")
    if future is None:
        raise RuntimeError("MCP event loop unavailable (failed to schedule)")
    start_time = time.monotonic()
    deadline = None if timeout is None else start_time + timeout
    while True:
        if is_interrupted():
            future.cancel()
            raise InterruptedError("User sent a new message")
        remaining = 0.1 if deadline is None else deadline - time.monotonic()
        if remaining <= 0:
            future.cancel()
            raise TimeoutError(
                f"MCP call timed out after {time.monotonic() - start_time:.1f}s "
                f"(configured timeout: {float(timeout):.1f}s)"
            )
        try:
            return future.result(timeout=min(0.1, remaining))
        except concurrent.futures.TimeoutError:
            if future.done():
                return future.result()


def _signal_reconnect(server: Any) -> bool:
    event = getattr(server, "_reconnect_event", None)
    if event is None:
        return False
    loop = _store.loop
    if isinstance(event, asyncio.Event) and loop is not None and loop.is_running():
        loop.call_soon_threadsafe(event.set)
    else:
        event.set()
    return True


def _should_wake_parked_server(srv: Any, *, owner_secret_scope: Any = None) -> bool:
    """Whether a parked/disconnected cached server should be woken by background discovery or reconcile.

    Shared by ``reconcile_mcp_servers_with_config()`` and ``_select_new_servers()`` so
    periodic housekeeping ticks respect park backoff and rejected credentials:
    - OAuth auth park wakes only when the credential stamp changed.
    - Header-auth park wakes only when its header-auth inputs changed.
    - Ordinary parks wake at most once (while not ``_park_quiet`` and ``_parked_probe_failures == 0``).
    """
    auth_park = getattr(srv, "_auth_park", None)
    if auth_park is not None:
        return bool(auth_park[0].credential_stamp() != auth_park[1])
    if getattr(srv, "_header_auth_park", None) is not None:
        if owner_secret_scope is not None:
            with owner_secret_scope():
                return not srv._header_auth_inputs_unchanged()
        return not srv._header_auth_inputs_unchanged()
    return not (getattr(srv, "_park_quiet", False) or getattr(srv, "_parked_probe_failures", 0))


def _can_proactively_wake(server: Any) -> bool:
    if getattr(server, "_in_connect_attempt", False) is True:
        return False
    if isinstance(getattr(server, "_auth_park", None), tuple):
        return False
    if isinstance(getattr(server, "_header_auth_park", None), str):
        return False
    if getattr(server, "_park_quiet", False) is True:
        return False
    park_reason = getattr(server, "_park_reason", None)
    return not (isinstance(park_reason, str) and "permanent" in park_reason)


def _wake_if_disconnected(server: Any) -> bool:
    """Wake a server task only if it is still disconnected and wake-eligible when the loop runs."""
    event = getattr(server, "_reconnect_event", None)
    if event is None:
        return False

    def _wake() -> None:
        if getattr(server, "session", None) is not None and _server_is_ready(server):
            return
        if not _can_proactively_wake(server):
            return
        event.set()

    loop = _store.loop
    if isinstance(event, asyncio.Event) and loop is not None and loop.is_running():
        loop.call_soon_threadsafe(_wake)
    else:
        _wake()
    return True


def reconnect_mcp_server(server_name: str) -> bool:
    with _store.lock:
        server = _store.servers.get(_resolve_server_key(server_name))
    return server is not None and _signal_reconnect(server)


def wake_disconnected_mcp_servers(*, timeout: float = 15.0) -> list[str]:
    """Signal reconnect and wait in parallel for configured live tasks in the current scope whose session is None."""
    scope = _models._mcp_registry_scope()
    with _store.lock:
        parked = [
            (_key_name(key), srv)
            for key, srv in _store.servers.items()
            if _store.scope_keys.get(key) == scope and getattr(srv, "session", None) is None
        ]
    if not parked:
        return []
    if len(parked) == 1:
        name, srv = parked[0]
        return [name] if _signal_reconnect_and_wait(name, srv, op_description="explicit reload", timeout=timeout) else []

    def _wake_one(item: tuple[str, Any]) -> str | None:
        name, srv = item
        ok = _signal_reconnect_and_wait(name, srv, op_description="explicit reload", timeout=timeout)
        return name if ok else None

    with ThreadPoolExecutor(max_workers=min(8, len(parked))) as pool:
        results = list(pool.map(_wake_one, parked))
    return [name for name in results if name is not None]


def _failure_seq(srv: Any) -> int:
    seq = getattr(srv, "_connect_failure_seq", 0)
    return seq if isinstance(seq, int) and not isinstance(seq, bool) else 0


def _server_is_ready(srv: Any) -> bool:
    ready = getattr(srv, "_ready", None)
    is_set = getattr(ready, "is_set", None)
    return bool(is_set()) if callable(is_set) else True


def _wait_for_server_session_ready(
    srv: Any,
    *,
    old_session: Any = None,
    timeout: float = 15.0,
    stop_on_failure_after: Optional[int] = None,
    abort_event: Optional[threading.Event] = None,
) -> bool:
    step = 0.05
    iterations = max(1, int(max(float(timeout), 0.0) / step))
    for i in range(iterations):
        session = getattr(srv, "session", None)
        if session is not None and session is not old_session and _server_is_ready(srv):
            return True
        if abort_event is not None and abort_event.is_set():
            return False
        if stop_on_failure_after is not None and _failure_seq(srv) > stop_on_failure_after:
            return False
        shutdown = getattr(srv, "_shutdown_event", None)
        if isinstance(shutdown, asyncio.Event) and shutdown.is_set():
            return False
        if i < iterations - 1:
            time.sleep(step)
    return False


def _wake_if_disconnected_and_wait(
    server_name: str,
    srv: Any,
    *,
    op_description: str,
    timeout: float = 5.0,
    stop_on_failure: bool = True,
) -> bool:
    """Conditional wake for on-demand revival: accept an already-ready session, join an
    in-progress connect, refuse ineligible parks on the loop, and wake only transient parks."""
    if getattr(srv, "session", None) is not None and _server_is_ready(srv):
        return True
    loop = _store.loop
    if loop is None or not loop.is_running():
        return False
    start_failure_seq = _failure_seq(srv) if stop_on_failure else None
    blocked = threading.Event()

    def _wake() -> None:
        if getattr(srv, "session", None) is not None and _server_is_ready(srv):
            return
        if getattr(srv, "_in_connect_attempt", False) is True:
            return
        if not _can_proactively_wake(srv):
            blocked.set()
            return
        reconnect_event = getattr(srv, "_reconnect_event", None)
        if hasattr(reconnect_event, "set"):
            reconnect_event.set()

    logger.info("MCP server '%s': %s requesting conditional wake", server_name, op_description)
    loop.call_soon_threadsafe(_wake)
    return _wait_for_server_session_ready(
        srv,
        old_session=None,
        timeout=timeout,
        stop_on_failure_after=start_failure_seq,
        abort_event=blocked,
    )


def _signal_reconnect_and_wait(
    server_name: str,
    srv: Any,
    *,
    op_description: str,
    timeout: float = 15.0,
    stop_on_failure: bool = False,
) -> bool:
    loop = _store.loop
    if loop is None or not loop.is_running():
        return False

    old_session = (
        getattr(srv, "session", None)
        if (_server_is_ready(srv) and getattr(srv, "_in_connect_attempt", False) is not True)
        else None
    )
    start_failure_seq = _failure_seq(srv) if stop_on_failure else None

    def _request_reconnect() -> None:
        if getattr(srv, "_in_connect_attempt", False) is True:
            return
        cur_session = getattr(srv, "session", None)
        if cur_session is not None and cur_session is not old_session and _server_is_ready(srv):
            return
        ready = getattr(srv, "_ready", None)
        if hasattr(ready, "clear"):
            ready.clear()
        reconnect_event = getattr(srv, "_reconnect_event", None)
        if hasattr(reconnect_event, "set"):
            reconnect_event.set()

    logger.info("MCP server '%s': %s requesting transport reconnect", server_name, op_description)
    loop.call_soon_threadsafe(_request_reconnect)
    return _wait_for_server_session_ready(
        srv,
        old_session=old_session,
        timeout=timeout,
        stop_on_failure_after=start_failure_seq,
    )


def _ensure_mcp_loop():
    
    with _store.lock:
        if _store.loop is not None and _store.loop.is_running():
            return
        loop = _store.loop = asyncio.new_event_loop()
        loop.set_exception_handler(_mcp_loop_exception_handler)
        _store.thread = threading.Thread(target=loop.run_forever, name="mcp-event-loop", daemon=True)
        # A second profile must not replace the loop between start() and
        # run_forever(). The first callback needs no store lock.
        ready = threading.Event()
        loop.call_soon(ready.set)
        _store.thread.start()
        ready.wait()


def _stop_mcp_loop(*, only_if_idle: bool = False) -> bool:
    
    with _store.lock:
        if only_if_idle and (_store.servers or _store.connecting or _store.loop_borrowers):
            logger.debug("Leaving MCP event loop running; active servers are registered or connecting")
            return False
        loop, thread = _store.loop, _store.thread
        _store.loop = _store.thread = None
    if loop is None:
        return True
    future = None
    if loop.is_running():
        from agent.async_utils import safe_schedule_threadsafe

        future = safe_schedule_threadsafe(
            _drain_and_stop_mcp_loop(),
            loop,
            logger=logger,
            log_message="MCP loop drain: failed to schedule",
            log_level=logging.WARNING,
        )
        if future is not None:
            try:
                future.result(timeout=_models._MCP_LOOP_DRAIN_TIMEOUT + 1)
            except TimeoutError:
                logger.warning("Timed out waiting for MCP loop drain after %.1fs", _models._MCP_LOOP_DRAIN_TIMEOUT + 1)
            except BaseException as exc:
                logger.warning("Error draining MCP loop tasks: %s", exc)
    elif not loop.is_closed():
        try:
            loop.run_until_complete(_drain_mcp_loop_tasks(timeout=_models._MCP_LOOP_DRAIN_TIMEOUT))
        except BaseException as exc:
            logger.warning("Error draining stopped MCP loop tasks: %s", exc)
    if future is None and loop.is_running():
        loop.call_soon_threadsafe(loop.stop)
    if thread is not None:
        thread.join(timeout=5)
        if thread.is_alive():
            logger.warning("MCP event loop thread did not stop within 5.0s")
    try:
        loop.close()
    except Exception as exc:
        logger.warning("Unable to close MCP event loop cleanly: %s", exc)
    from tools.mcp.auth.coordinator import get_manager as _get_oauth_manager  # health: allow PLC0415 -- avoid runtime<->auth.coordinator cycle

    with _store.lock:
        no_replacement_loop = _store.loop is None
    _get_oauth_manager().close(loop=loop, clear_entries=no_replacement_loop)
    _kill_orphaned_mcp_children(include_active=True)
    return True


def _stop_mcp_loop_if_idle() -> bool:
    return _stop_mcp_loop(only_if_idle=True)


@contextmanager
def borrowed_mcp_loop() -> Generator[None]:
    """The MCP loop for a connection that registers no server. The last borrower out stops an idle loop:
    stopping it earlier cancels every other connection still running on it."""
    with _store.lock:
        _store.loop_borrowers += 1
    try:
        _ensure_mcp_loop()
        yield
    finally:
        with _store.lock:
            _store.loop_borrowers -= 1
        _stop_mcp_loop_if_idle()


async def _drain_mcp_loop_tasks(*, timeout: Optional[float] = None) -> None:
    if timeout is None:
        timeout = _models._MCP_LOOP_DRAIN_TIMEOUT
    current = asyncio.current_task()
    pending = [t for t in asyncio.all_tasks() if t is not current and not t.done()]
    if not pending:
        return
    logger.debug("Draining %d pending task(s) from the MCP loop", len(pending))
    for task in pending:
        task.cancel()
    done, still_pending = await asyncio.wait(pending, timeout=timeout)
    for task in done:
        if not task.cancelled():
            task.exception()
    if still_pending:
        logger.warning("%d MCP loop task(s) still pending after %.1fs drain", len(still_pending), timeout)


async def _drain_and_stop_mcp_loop() -> None:
    loop = asyncio.get_running_loop()
    try:
        await _drain_mcp_loop_tasks(timeout=_models._MCP_LOOP_DRAIN_TIMEOUT)
    finally:
        loop.call_soon(loop.stop)


def _leader_start_time(pid: int) -> Optional[int]:
    from gateway.status import get_process_start_time

    try:
        return get_process_start_time(pid)
    except Exception:
        return None


def _snapshot_child_pids() -> set[int]:
    my_pid = os.getpid()
    try:
        task_dir = f"/proc/{my_pid}/task"
        found: set[int] = set()
        for tid in os.listdir(task_dir):
            try:
                with open(f"{task_dir}/{tid}/children", encoding="utf-8-sig") as f:
                    found.update(int(p) for p in f.read().split() if p.strip())
            except (FileNotFoundError, OSError, ValueError):
                continue
        return found
    except (FileNotFoundError, OSError, ValueError):
        pass
    try:
        return {c.pid for c in psutil.Process(my_pid).children()}
    except Exception:
        return set()


def _stdio_spawn_pids(before: set[int], spawn_id: str) -> set[int]:
    """The SDK returns streams, not a PID. Only this transport received this spawn ID."""
    pending = _snapshot_child_pids() - before
    matched = set()
    # Linux can expose an empty environment during exec. Share one retry budget
    # across the original candidates; never widen the snapshot or infer ownership.
    for delay in (0, 0.005, 0.02, 0.05):
        if not pending:
            break
        if delay:
            time.sleep(delay)
        retry = set()
        for pid in pending:
            try:
                env = psutil.Process(pid).environ()
            except (psutil.Error, OSError, SystemError):
                continue
            if not env:
                retry.add(pid)
            elif env.get(_STDIO_SPAWN_ID) == spawn_id:
                matched.add(pid)
        pending = retry
    return matched if len(matched) == 1 else set()


def _clear_connect_cooldowns(keys=None) -> None:
    if keys is None:
        _store.connect_retry_after.clear()
        _store.connect_failures.clear()
    else:
        for key in keys:
            _store.connect_retry_after.pop(key, None)
            _store.connect_failures.pop(key, None)


def _reregister_orphaned_adopters() -> None:
    with _store.lock:
        pending = dict(_store.orphaned_adopters)
        _store.orphaned_adopters.clear()
    if not pending:
        return
    from agent.secret_scope import build_profile_secret_scope, reset_secret_scope, set_secret_scope
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from tools.mcp import manager as _discovery  # health: allow PLC0415 -- avoid runtime<->manager cycle
    from tools.mcp.transport import _load_mcp_config

    for adopter, names in pending.items():
        home_token = secret_token = None
        try:
            home_token = set_hermes_home_override(adopter)
            secret_token = set_secret_scope(build_profile_secret_scope(Path(adopter)), profile_home=adopter)
            servers = {n: c for n, c in (_load_mcp_config() or {}).items() if n in names}
            if servers:
                _discovery.register_mcp_servers(servers)
        except Exception:
            logger.debug("MCP: re-registration for profile scope %s failed", adopter, exc_info=True)
        finally:
            if secret_token is not None:
                reset_secret_scope(secret_token)
            if home_token is not None:
                reset_hermes_home_override(home_token)


def shutdown_mcp_servers(*, scope: Optional[str] = None, names: Optional[set] = None, timeout: float = 15.0):
    """Shut down MCP servers cleanly.

    Passing neither ``scope`` nor ``names`` stops every server across all scopes.
    Passing ``scope=None`` with ``names={...}`` stops only the named unscoped servers;
    passing a concrete ``scope`` restricts shutdown to that profile scope.
    """
    wildcard = scope is None and names is None
    with _store.lock:
        selected = [key for key in _store.servers if wildcard or _store.scope_keys.get(key) == scope]
        if names is not None:
            selected = [key for key in selected if _key_name(key) in names]
        servers_snapshot = [_store.servers[key] for key in selected]
        if names is not None:
            selected_status = set(selected)
        elif wildcard:
            selected_status = (
                set(_store.servers)
                | set(_store.scope_keys)
                | set(_store.tool_scopes)
                | set(_store.connecting)
                | set(_store.connect_errors)
            )
        else:
            selected_status = {key for key, owner in _store.scope_keys.items() if owner == scope}
        if not wildcard:
            for key in selected:
                for adopter in _store.tool_scopes.get(key, ()):
                    if adopter is not None and adopter != scope:
                        _store.orphaned_adopters.setdefault(adopter, set()).add(_key_name(key))

    def clear_selected_status():
        _store.connecting.difference_update(selected_status)
        for key in selected_status:
            _store.connect_errors.pop(key, None)
            _store.scope_keys.pop(key, None)
            _store.tool_scopes.pop(key, None)
            _store.adopted_identities.pop(key, None)

    if servers_snapshot:
        async def _shutdown():
            results = await asyncio.gather(*(server.shutdown() for server in servers_snapshot), return_exceptions=True)
            for server, result in zip(servers_snapshot, results):
                if isinstance(result, Exception):
                    logger.debug("Error closing MCP server '%s': %s", server.name, result)
            with _store.lock:
                for key in selected:
                    _store.servers.pop(key, None)
                    _store.scope_keys.pop(key, None)
                clear_selected_status()
                _clear_connect_cooldowns(None if wildcard else selected_status)

        with _store.lock:
            loop = _store.loop
        if loop is not None and loop.is_running():
            from agent.async_utils import safe_schedule_threadsafe

            future = safe_schedule_threadsafe(_shutdown(), loop, logger=logger, log_message="MCP shutdown: failed to schedule")
            if future is not None:
                try:
                    future.result(timeout=timeout)
                except BaseException as exc:
                    logger.debug("Error during MCP shutdown: %s", exc)

    with _store.lock:
        if not servers_snapshot:
            clear_selected_status()
        _clear_connect_cooldowns(None if wildcard else selected_status)
    _stop_mcp_loop(only_if_idle=not wildcard)
    if names is None:
        from tools.mcp.transport import _close_mcp_stderr_logs

        _close_mcp_stderr_logs(scope=scope)


def _take_reapable_pids(include_active: bool, server_name: Optional[str]) -> tuple[dict[int, str], dict[int, int], dict[int, int]]:
    def _owned(entries: dict[int, str]) -> dict[int, str]:
        return {pid: owner for pid, owner in entries.items() if server_name is None or owner == server_name}

    with _store.lock:
        pids = _owned({opid: _orphan_stdio_pid_servers.get(opid, "orphan") for opid in _orphan_stdio_pids})
        _orphan_stdio_pids.difference_update(pids)
        for opid in pids:
            _orphan_stdio_pid_servers.pop(opid, None)
        if include_active:
            active = _owned(_stdio_pids)
            pids.update(active)
            for pid in active:
                _stdio_pids.pop(pid, None)
        pgids = {pid: _stdio_pgids.pop(pid) for pid in pids if pid in _stdio_pgids}
        starts = {pid: _stdio_starttimes.pop(pid) for pid in pids if pid in _stdio_starttimes}
    return pids, pgids, starts


def _signal_mcp_process(
    pid: int, sig: int, server_name: str, pgid: Optional[int], my_pgid: Optional[int], expected_start: Optional[int] = None
) -> None:
    if expected_start is not None:
        current = _leader_start_time(pid)
        if current is not None:
            try:
                from gateway.status import start_time_fingerprints_match  # health: allow PLC0415 -- avoid runtime<->gateway cycle

                if not start_time_fingerprints_match(expected_start, current):
                    logger.debug(
                        "Skip signalling MCP pid %d (%s): start-time mismatch — PID was recycled",
                        pid,
                        server_name,
                    )
                    return
            except (TypeError, ValueError):
                pass
    killpg = getattr(os, "killpg", None)
    if pgid is not None and killpg is not None:
        if my_pgid is not None and pgid == my_pgid:
            logger.warning(
                "MCP server '%s' pgid %d matches gateway pgid; skipping killpg and using per-pid kill",
                server_name,
                pgid,
            )
        else:
            try:
                killpg(pgid, sig)
                return
            except (ProcessLookupError, PermissionError, OSError) as exc:
                logger.debug("killpg(%d, %d) failed for MCP server '%s': %s; falling back to kill(pid)", pgid, sig, server_name, exc)
    try:
        os.kill(pid, sig)
    except (ProcessLookupError, PermissionError, OSError):
        pass
    if os.name == "nt":
        _kill_windows_process_tree(pid, sig)


def _kill_windows_process_tree(pid: int, sig: int) -> None:
    try:
        descendants = psutil.Process(pid).children(recursive=True)
    except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
        return
    for child in descendants:
        with contextlib.suppress(Exception):
            child.terminate()
    if sig == getattr(_signal, "SIGKILL", _signal.SIGTERM):
        _, alive = psutil.wait_procs(descendants, timeout=0)
        for child in alive:
            with contextlib.suppress(Exception):
                child.kill()


def _group_alive(pgid: Optional[int], my_pgid: Optional[int]) -> bool:
    if pgid is None or pgid == my_pgid or not hasattr(os, "killpg"):
        return False
    try:
        os.killpg(pgid, 0)  # windows-footgun: ok — POSIX-only, guarded by hasattr
        return True
    except OSError:
        return False


def _kill_orphaned_mcp_children(include_active: bool = False, server_name: Optional[str] = None) -> None:
    pids, pgids, starts = _take_reapable_pids(include_active, server_name)
    if not pids:
        return
    try:
        my_pgid = os.getpgrp()
    except (AttributeError, OSError):
        my_pgid = None
    for pid, owner in pids.items():
        _signal_mcp_process(pid, _signal.SIGTERM, owner, pgids.get(pid), my_pgid, starts.get(pid))
        logger.debug("Sent SIGTERM to orphaned MCP process %d (%s)", pid, owner)
    time.sleep(2)
    sigkill = getattr(_signal, "SIGKILL", _signal.SIGTERM)
    from gateway.status import _pid_exists

    for pid, owner in pids.items():
        if _pid_exists(pid) or _group_alive(pgids.get(pid), my_pgid):
            _signal_mcp_process(pid, sigkill, owner, pgids.get(pid), my_pgid, starts.get(pid))
            logger.warning("Force-killed MCP process %d (%s) after SIGTERM timeout", pid, owner)
    release_process_groups(pgids.values())


def _commit_view_policy_update(name: str, key: Any, srv: Any, new_cfg: dict[str, Any], scope: Any) -> bool:
    from tools.mcp import handlers as _registration  # health: allow PLC0415 -- avoid registration<->runtime cycle
    from tools.registry import registry  # health: allow PLC0415 -- avoid registry<->mcp import cycle

    if getattr(srv, "_tools", None) is None or getattr(srv, "session", None) is None:
        return False
    old_registered = set(getattr(srv, "_registered_tool_names", ()))
    old_timeout = getattr(srv, "tool_timeout", None)
    srv.tool_timeout = _resolve_tool_timeout(new_cfg)
    try:
        new_registered = _registration._register_server_tools(name, srv, new_cfg)
    except Exception:
        if old_timeout is not None:
            srv.tool_timeout = old_timeout
        raise
    dropped = old_registered - set(new_registered)
    own_key = _server_key(name, scope, current=False)
    parallel_safe = _parse_boolish(new_cfg.get("supports_parallel_tool_calls", False), default=False)
    with _store.lock:
        shared_scopes = set(_store.tool_scopes.get(key, ()))
        if parallel_safe:
            _store.parallel_safe.add(own_key)
        else:
            _store.parallel_safe.discard(own_key)
    shared_elsewhere = bool(shared_scopes - {scope})
    for stale_tool in dropped:
        registry.deregister(stale_tool, scope=scope)
        if not shared_elsewhere:
            _registration._forget_mcp_tool_server(stale_tool)
    srv._registered_tool_names = sorted(old_registered | set(new_registered)) if shared_elsewhere else new_registered
    srv._config = new_cfg
    logger.info("MCP server '%s': hot-applied updated tool/policy config without reconnecting", name)
    return True


def _apply_view_policy_update(name: str, key: Any, srv: Any, new_cfg: dict[str, Any], scope: Any) -> bool:
    refresh_lock = getattr(srv, "_refresh_lock", None)
    if refresh_lock is not None and _running_loop() is not None:
        async def _serialized() -> bool:
            async with refresh_lock:
                return _commit_view_policy_update(name, key, srv, new_cfg, scope)

        return bool(_run_on_mcp_loop(_serialized, timeout=15.0))
    return _commit_view_policy_update(name, key, srv, new_cfg, scope)


def _server_is_wedged(server: Any) -> bool:
    """True when a cached server's background run task has already exited (can never wake)."""
    task = getattr(server, "_task", None)
    done_fn = getattr(task, "done", None)
    if callable(done_fn):
        try:
            return bool(done_fn())
        except Exception:
            logger.debug("MCP server wedged-task probe failed", exc_info=True)
            return False
    return False


def _server_needs_enable_recovery(name: str, server: Any) -> bool:
    """Whether an already-cached server needs teardown + fresh discovery on an explicit ``enable``."""
    if getattr(server, "session", None) is None or _server_is_wedged(server):
        return True
    registered = getattr(server, "_registered_tool_names", None)
    if getattr(server, "_was_parked", False) and not registered:
        return True
    advertises_fn = getattr(server, "_advertises_tools", None)
    advertises = True
    if callable(advertises_fn):
        try:
            advertises = bool(advertises_fn())
        except Exception:
            logger.debug("MCP server '%s': _advertises_tools probe failed", name, exc_info=True)
            advertises = True
    if advertises and not registered:
        try:
            from tools.registry import registry  # health: allow PLC0415 -- avoid registry<->mcp cycle
            if not registry.get_tool_names_for_toolset(f"mcp-{name}"):
                return True
        except Exception:
            logger.debug("MCP server '%s': registry toolset lookup failed during enable recovery", name, exc_info=True)
            return True
    return False


def recover_enabled_mcp_server(name: str, *, scope: Any = None) -> bool:
    """Make an explicit ``enable`` idempotent for a server already cached in an unhealthy state."""
    from agent.tool_snapshot import reprobe_tool_availability  # health: allow PLC0415 -- avoid mcp<->agent startup import

    if scope is None:
        scope = _models._mcp_registry_scope()
    with _store.lock:
        key = _resolve_server_key(name, scope, current=False)
        for mapping in (_store.connect_errors, _store.connect_failures, _store.connect_retry_after):
            mapping.pop(key, None)
            mapping.pop(name, None)
        server = _store.servers.get(key)
        connecting = key in _store.connecting
    if server is None or connecting:
        return False
    if not _server_needs_enable_recovery(name, server):
        return False
    logger.info(
        "MCP server '%s': explicit enable tearing down unhealthy/tool-less cached session for clean reconnect",
        name,
    )
    shutdown_mcp_servers(scope=scope, names={name})
    with contextlib.suppress(Exception):
        reprobe_tool_availability()
    return True


def reconcile_mcp_servers_with_config() -> dict[str, list[str]]:
    from tools.mcp import handlers as _registration  # health: allow PLC0415 -- avoid registration<->runtime cycle
    from tools.mcp import transport as _config  # health: allow PLC0415 -- avoid config<->runtime cycle
    from tools.mcp import manager as _discovery  # health: allow PLC0415 -- avoid discovery<->runtime cycle
    from tools.registry import current_session_tool_scope, session_tool_scope  # health: allow PLC0415 -- avoid registry<->mcp cycle

    if current_session_tool_scope() is not None:
        # config.yaml lists the profile's servers. A session tool scope owns only the editor's
        # servers, which are never in it: reconcile the profile, not the session (#143502).
        with session_tool_scope(None):
            return reconcile_mcp_servers_with_config()

    with _discovery._owner_secret_scope():
        servers = _config._load_mcp_config()
    specs = {name: ServerSpec.from_config(name, cfg) for name, cfg in servers.items() if isinstance(cfg, dict)}
    wanted = {name for name, spec in specs.items() if spec.view_policy.enabled}
    scope = _models._mcp_registry_scope()
    with _store.lock:
        owned = [key for key, owner in _store.scope_keys.items() if owner == scope]
        live_by_name = {_key_name(key): (key, _store.servers[key]) for key in owned if key in _store.servers}
        connecting = {_key_name(key) for key in owned if key in _store.connecting}
        lazy_in_scope = {key: cfg for key, cfg in _store.lazy_configs.items() if _key_scope(key) == scope}
    lazy = {
        key
        for key, saved_cfg in lazy_in_scope.items()
        if (name := _key_name(key)) not in wanted
        or (isinstance(saved_cfg, dict) and ServerSpec.from_config(name, saved_cfg) != specs[name])
    }
    live = set(live_by_name)
    stale = sorted(live - wanted)
    changed = sorted(
        name
        for name in (live & wanted)
        if (live_cfg := getattr(live_by_name[name][1], "_config", None))
        and isinstance(live_cfg, dict)
        and ServerSpec.from_config(name, live_cfg).transport_identity != specs[name].transport_identity
    )
    policy_changed = sorted(
        name
        for name in ((live & wanted) - set(changed))
        if (live_cfg := getattr(live_by_name[name][1], "_config", None))
        and isinstance(live_cfg, dict)
        and ServerSpec.from_config(name, live_cfg).view_policy != specs[name].view_policy
    )
    policy_needs_teardown: list[str] = []
    for name in policy_changed:
        key, srv = live_by_name[name]
        try:
            if not _apply_view_policy_update(name, key, srv, servers[name], scope):
                policy_needs_teardown.append(name)
        except Exception:
            logger.warning("MCP server '%s': hot policy update failed; restarting server", name, exc_info=True)
            policy_needs_teardown.append(name)
    wedged = sorted(name for name in (live & wanted) if _server_is_wedged(live_by_name[name][1]))
    teardown = sorted(set(stale) | set(changed) | set(policy_needs_teardown) | set(wedged))
    if teardown:
        logger.info("MCP server(s) %s removed, disabled, wedged, or config changed; disconnecting", ", ".join(teardown))
        shutdown_mcp_servers(scope=scope, names=set(teardown))
    for key in lazy:
        _discovery._forget_lazy_server(key)
    with _store.lock:
        parked_candidates = [
            _store.servers[key]
            for name in wanted
            if (key := _resolve_server_key(name, scope, current=False)) in _store.servers
            and key not in _store.connecting
            and getattr(_store.servers[key], "_was_parked", False)
            and getattr(_store.servers[key], "session", None) is None
            and not _discovery._connect_cooldown_active(name)
        ]
    for srv in parked_candidates:
        if _should_wake_parked_server(srv, owner_secret_scope=_discovery._owner_secret_scope):
            _signal_reconnect(srv)
    _registration.reconcile_adopter_utilities(servers, scope)
    added = _discovery._awaiting_connect(wanted, scope)
    if added:
        _discovery.discover_mcp_tools()
    elif teardown:
        _reregister_orphaned_adopters()
    return {
        "removed": teardown + sorted(_key_name(k) for k in lazy),
        "added": added,
        "pending": sorted(connecting - wanted),
    }


def refresh_live_mcp_server_tools() -> None:
    scope = _models._mcp_registry_scope()
    with _store.lock:
        live = [
            srv
            for key, srv in _store.servers.items()
            if _store.scope_keys.get(key) == scope
            and getattr(srv, "session", None) is not None
            and callable(getattr(srv, "_refresh_tools", None))
        ]
    if not live or _running_loop() is None:
        return

    async def _refresh_all() -> None:
        await asyncio.gather(*(srv._refresh_tools() for srv in live), return_exceptions=True)

    try:
        _run_on_mcp_loop(_refresh_all, timeout=30.0)
    except Exception:
        logger.debug("MCP live tool refresh skipped", exc_info=True)


def visible_mcp_server_names(scope: Optional[str] = None) -> set[str]:
    with _store.lock:
        return {_key_name(key) for key in _store.servers if _models._server_visible_in_scope(key, scope)}


def owned_mcp_server_names(scope: Optional[str]) -> set[str]:
    """Return server names owned strictly by ``scope`` (``None`` = launch profile only, never wildcard)."""
    with _store.lock:
        return {
            _key_name(key)
            for key in _store.servers
            if _store.scope_keys.get(key, _key_scope(key)) == scope
        }


def connected_mcp_server_names() -> set[str]:
    with _store.lock:
        return {_key_name(key) for key in _store.servers}


def filter_mcp_tools_for_servers(tool_names: Iterable[str], server_names: set[str]) -> list[str]:
    with _store.lock:
        return [name for name in tool_names if _store.tool_server_names.get(name) in server_names]


def live_mcp_server_names_in_scope(names: Iterable[str], scope: Optional[str]) -> list[str]:
    with _store.lock:
        return [
            name
            for name in names
            if (key := _server_key(name, scope)) in _store.servers and _store.servers[key].session
        ]


def get_live_mcp_server_if_idle(name: str) -> tuple[bool, Any]:
    key = _resolve_server_key(name)
    with _store.lock:
        if key in _store.connecting:
            return True, None
        return False, _store.servers.get(key)


def live_mcp_servers_in_scope(names: Iterable[str], scope: Optional[str]) -> list[Any]:
    with _store.lock:
        return [
            server
            for name in names
            if (server := _store.servers.get(_server_key(name, scope))) is not None
        ]


@contextmanager
def capture_connected_servers(sink: list[Any]) -> Generator[None, None, None]:
    token = _models._connect_server_claim.set(sink.append)
    try:
        yield
    finally:
        _models._connect_server_claim.reset(token)

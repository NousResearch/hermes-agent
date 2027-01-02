"""Per-profile ``MCPManager`` and MCP server discovery, status, probe, and registration."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import contextvars
import json
import logging
import re
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Generator, Iterable, List, Mapping, Optional, Set, Tuple

from agent import secret_scope
from agent.async_utils import consume_detached_task_result, safe_schedule_threadsafe
from agent.i18n import t
from agent.redact import redact_sensitive_text
from agent.runtime_scope import bind_profile_scope
from hermes_cli import mcp_startup
from hermes_constants import get_hermes_home, hermes_home_key
from tools.mcp import connection as _conn
from tools.mcp import errors as _errors
from tools.mcp import handlers as _registration
from tools.mcp import models as _models
from tools.mcp import runtime as _lifecycle
from tools.mcp import runtime as _loop
from tools.mcp import schema as _schema
from tools.mcp import runtime as _runtime
from tools.mcp import saved_tools as _saved
from tools.mcp import transport as _config
from tools.mcp.config_values import configured_args
from tools.mcp.models import (
    MCPRuntimeStore,
    _caller_policy_key,
    _has_pending_teardown,
    _key_name,
    _key_scope,
    _key_visible_in_scope,
    _parse_boolish,
    _resolve_server_key,
    _server_key,
    _track_teardown_tasks,
    current_registry_scope,
    get_runtime_store,
    mcp_server_enabled,
)
from tools.mcp.policy import _check_circuit_breaker
from tools.mcp.schema import MCP_TOOL_NAME_PREFIX
from tools.mcp.server_icons import extract_server_icons
from tools.mcp.unsent_calls import KNOWN_DOWN_WAIT_SEC, wake_while_refused
from hermes_cli.profile_env import is_process_home

logger = logging.getLogger("tools.mcp.client")

_SAVED_RETRY_INTERVAL_SEC = 5.0
_saved_retry_at: dict[_models.ServerKey, float] = {}
_store = get_runtime_store()


_DISCOVERY_CONNECT_CONCURRENCY = 4
_DISCOVERY_TEARDOWN_TIMEOUT = 4.0


def _discovery_connect_concurrency() -> int:
    """``mcp.discovery_concurrency`` from config (0 = unlimited); a non-integer or negative value
    warns and falls back to the default rather than silently running unbounded."""
    try:
        from hermes_cli.config import load_config
        raw = (load_config().get("mcp") or {}).get("discovery_concurrency", _DISCOVERY_CONNECT_CONCURRENCY)
    except Exception:
        return _DISCOVERY_CONNECT_CONCURRENCY
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        logger.warning("mcp.discovery_concurrency=%r is not a non-negative integer; using %d",
                       raw, _DISCOVERY_CONNECT_CONCURRENCY)
        return _DISCOVERY_CONNECT_CONCURRENCY
    return raw


def _record_connect_failure(
    server_name: str,
    retry_after: Optional[float] = None,
    config: Optional[Mapping[str, Any]] = None,
    *,
    retry_at: Optional[float] = None,
    retry_identity: Optional[_models.TransportIdentity] = None,
    rate_limited: bool = False,
) -> None:
    """Stamp a geometric, capped retry cooldown after a failed connect (under ``_lock``); a rate-limited
    server's ``retry_after`` extends it so no discovery pass or lazy connect asks again before then. That
    extension remembers the endpoint (*config*) that asked for it: it does not hold a different one."""
    key = _server_key(server_name)
    n = _store.connect_failures.get(key, 0) + 1
    _store.connect_failures[key] = n
    now = time.monotonic()
    backoff = min(_models._CONNECT_RETRY_BASE_BACKOFF_SEC * (2 ** (n - 1)), _models._CONNECT_RETRY_MAX_BACKOFF_SEC)
    raw_wait = max(0.0, retry_at - now) if retry_at is not None else (retry_after or 0.0)
    wait = min(raw_wait, _models._PARKED_RETRY_INTERVAL)  # the recorder's one Retry-After cap
    _store.connect_retry_after[key] = now + max(backoff, wait)
    scoped = wait > 0 or rate_limited
    if scoped and retry_identity is not None:
        _store.connect_retry_identity[key] = retry_identity
    elif scoped and config is not None:
        _store.connect_retry_identity[key] = _models.ServerSpec.from_config(server_name, config).transport_identity
    else:
        _store.connect_retry_identity.pop(key, None)


def _clear_connect_failure(server_name: str) -> None:
    """Clear the connect-cooldown state after a successful connection."""
    key = _server_key(server_name)
    _store.connect_failures.pop(key, None)
    _store.connect_retry_after.pop(key, None)
    _store.connect_retry_identity.pop(key, None)


def _connect_cooldown_active(server_name: str, config: Optional[Mapping[str, Any]] = None) -> bool:
    """True if ``server_name`` is still within its retry cooldown (this scope's connection: one
    profile's failing ``x`` must not shadow another profile's healthy ``x``). A Retry-After cooldown
    does not hold *config* when it names a different endpoint than the one that was rate limited."""
    key = _server_key(server_name)
    deadline = _store.connect_retry_after.get(key)
    if deadline is None or time.monotonic() >= deadline:
        return False
    identity = _store.connect_retry_identity.get(key)
    return (identity is None or config is None
            or _models.ServerSpec.from_config(server_name, config).transport_identity == identity)


def _owner_scope_home() -> Optional[Path]:
    """The profile home whose secret scope MCP credential reads must resolve under, or None for a
    single-profile process (scope key ``None``).

    The owner is the profile the connection is keyed under (``_mcp_registry_scope()``), never the
    ambient one, so a served profile is never handed another profile's token (#111151). A scope the
    caller already bound is rebuilt rather than trusted: a bound mapping is a snapshot, and the
    gateway's boot-time one is taken before the profile's external secret source may have answered
    (#119092) — the rebuild retries that hydration (cached once it succeeds)."""
    scope_key = _models._effective_caller_scope()
    if scope_key is None:
        return None
    from agent.secret_scope import current_secret_scope_home
    return Path(current_secret_scope_home() or scope_key)


async def _install_owner_secret_scope():
    """Bind the connection OWNER's profile secret scope when the caller has none; else None.

    ``MCPServerTask.start`` ensure_futures the run task, which copies THIS context, so one
    binding covers transport bring-up (``_build_safe_env`` stdio child env) and every later
    revival inside that task; unscoped, those ``get_secret`` reads fail closed under multiplexing
    and the server parks with zero tools (#113746). ``${VAR}`` refs are interpolated earlier, at
    config load, under :func:`_owner_secret_scope`.
    """
    from agent.secret_scope import set_secret_scope
    home = _owner_scope_home()
    if home is None:
        return None
    return set_secret_scope(await asyncio.to_thread(_owner_secret_mapping, home), profile_home=str(home))


_HYDRATE_RETRY_INTERVAL_SEC = 30.0
_hydrate_retry_after: dict[str, float] = {}


def _owner_secret_mapping(home: Path) -> dict[str, str]:
    """The owner's FRESH secret mapping. The launch profile's is ``launch_secret_scope`` (its files
    over the frozen launch env): a credential injected only by systemd ``Environment=`` /
    ``op run`` / Compose has no file to rebuild from, so a files-only rebuild dropped it, left the
    header literal ``${VAR}`` and parked a server that worked. A served profile gets its own ``.env``
    + external sources only. A source that did not fully hydrate is retried at most once per
    interval per home: every retry is a helper subprocess, and connect/reconnect loops are tight."""
    from hermes_cli import env_loader
    from hermes_constants import hermes_home_key
    key = hermes_home_key(home)
    if time.monotonic() >= _hydrate_retry_after.get(key, 0.0):
        env_loader.hydrate_profile_secret_sources(home)
        if key not in env_loader._APPLIED_HOMES:
            _hydrate_retry_after[key] = time.monotonic() + _HYDRATE_RETRY_INTERVAL_SEC
    if is_process_home(home):
        from tui_gateway.launch_profile_policy import launch_secret_scope
        return launch_secret_scope(home)
    return secret_scope.build_profile_secret_scope(home)


@contextmanager
def _owner_secret_scope():
    """Sync twin of :func:`_install_owner_secret_scope` for the config load in the caller's thread.

    ``_load_mcp_config`` interpolates ``${VAR}`` header/URL refs through ``get_secret`` and swallows
    the resulting ``UnscopedSecretError`` into ``{}``, so an unscoped discover / reconcile / status /
    probe for a routed profile saw ZERO servers — stdio siblings included — before the connect-site
    binding could ever run (#113746). Same owner rule; scope key ``None`` binds nothing."""
    from agent.secret_scope import reset_secret_scope, set_secret_scope
    home = _owner_scope_home()
    if home is None:
        yield
        return
    token = set_secret_scope(_owner_secret_mapping(home), profile_home=str(home))
    try:
        yield
    finally:
        reset_secret_scope(token)


async def _connect_server(name: str, config: dict) -> _conn.MCPServerTask:
    """Create an MCPServerTask, start it, return once ready (tear down with ``server.shutdown()``
    on the same loop). Raises on bad config, missing HTTP support or connect failure."""
    server = _conn.MCPServerTask(name)
    claim = _models._connect_server_claim.get()
    if claim is not None:
        claim(server)
    # The run task copies this context: don't retain the discovery closure for its life.
    claim_token = _models._connect_server_claim.set(None) if claim is not None else None
    scope_token = None
    try:
        scope_token = await _install_owner_secret_scope()
        config = _config._require_rendered_remote(name, _config._interpolate_env_vars(config))
        if issues := _config._suspicious_mcp_issues(name, config):
            raise ValueError(f"Refusing suspicious MCP server '{name}': {'; '.join(issues)}")
        await server.start(config)
    except asyncio.CancelledError:
        raise
    except BaseException:
        if claim is None:
            try:
                await server.shutdown()
            except Exception as shutdown_exc:
                logger.debug("MCP server '%s' shutdown during orphan-reap failed: %s", name, shutdown_exc)
        raise
    finally:
        if scope_token is not None:
            from agent.secret_scope import reset_secret_scope
            reset_secret_scope(scope_token)
        if claim_token is not None:
            _models._connect_server_claim.reset(claim_token)
    return server


def _request_lazy_reconnect(server_name: str, server: _conn.MCPServerTask) -> bool:
    """Wake a recycled stdio server and wait briefly for a fresh session."""
    loop = _loop._running_loop() if server._is_recycled_stdio() else None
    if loop is None:
        return False

    def _wake() -> None:
        server._ready.clear()
        server._reconnect_event.set()

    loop.call_soon_threadsafe(_wake)

    async def _await_ready() -> bool:
        deadline = time.monotonic() + _models._RECYCLED_RECONNECT_TIMEOUT
        while time.monotonic() < deadline:
            if server.session is not None and server._ready.is_set():
                return True
            await asyncio.sleep(0.05)
        return False

    try:
        return bool(_loop._run_on_mcp_loop(_await_ready, timeout=_models._RECYCLED_RECONNECT_TIMEOUT))
    except Exception as exc:
        logger.warning("MCP server '%s': lazy reconnect after stdio recycle failed: %s", server_name, exc)
        return False


def _resolve_server_lazy(name: str, config: dict) -> bool:
    """True when ``mcp_servers.<name>.lazy`` defers connect to first tool use (default off).

    Gated per-server by ``mcp_servers.<name>.lazy`` in config (default OFF), following the same per-server
    key pattern as ``idle_timeout_seconds``. Design from #56832 (Vansh5632).
    """
    return _parse_boolish(config.get("lazy", False), default=False)


def _rate_limit_from_error(
    exc: Optional[BaseException],
) -> tuple[Optional[float], Optional[float], Optional[_models.TransportIdentity], bool]:
    if exc is None:
        return None, None, None, False
    node = next((n for n in _errors._iter_exception_nodes(exc)
                 if isinstance(n, _errors.McpRateLimitedError)), None)
    if node is None:
        return None, None, None, False
    return node.retry_after, node.retry_at, node.retry_identity, True


def _is_lazy(key) -> bool:
    """A ``lazy: true`` server that has not started: nothing to connect until its first call. (The other entries of
    ``lazy_configs`` stand in for a server that has not answered: :func:`offer_saved_tools`.) Under ``_lock``."""
    return key in _store.lazy_configs and key not in _saved.stand_ins


def has_saved_tools_only(server_name: str) -> bool:
    """Its tools come from the last successful connection, because it has not answered in this process."""
    with _store.lock:
        return _resolve_server_key(server_name) in _saved.stand_ins


def _register_saved_tools(name: str, config: dict) -> bool:
    """Whether *name*'s tools are known: it is connected, or they are registered from its last successful connection."""
    scope = _models._mcp_registry_scope()
    with _saved.saved_tools_lock:
        with _store.lock:
            key = _resolve_server_key(name, scope, current=False)
            if key in _store.servers or key in _store.lazy_configs:
                return True
        with _schema._cache_lock:
            entry = _schema._load_all().get(name)
        fingerprint = _schema.config_fingerprint(config)
        if not isinstance(entry, dict) or entry.get("fingerprint") != fingerprint:
            return False
        if not _registration._register_from_cache_sync(name, config, entry):
            return True  # it had none, or the user turned them all off
        # A list past the server's own ``ttl_ms`` is offered too, but a ``lazy: true`` server then connects as before.
        if not (_resolve_server_lazy(name, config) and _schema.get_cached_entry(name, fingerprint)):
            _saved.stand_ins.add(_server_key(name))
    return True


def offer_saved_tools(allowed: Optional[list[str]] = None) -> Optional[list[str]]:
    """Give every enabled server that is not connected the tools of its last successful connection, so an agent built
    now has the tool list it will have once they answer. Returns the servers it has to wait for, because nobody knows
    their tools and they have neither answered nor failed; None when no server is configured."""
    with _models.profile_registration_scope():
        configs = _config._filter_suspicious_mcp_servers(
            {name: cfg for name, cfg in _enabled_configs().items() if allowed is None or name in allowed})
        unknown = [name for name, config in configs.items() if not _register_saved_tools(name, config)]
    return mcp_servers_unanswered(unknown) if configs else None


def mcp_servers_unanswered(names: Iterable[str]) -> list[str]:
    """Those of *names* that have neither connected nor failed yet."""
    with _models.profile_registration_scope():
        scope = _models._mcp_registry_scope()
        with _store.lock:
            keys = {name: _resolve_server_key(name, scope, current=False) for name in names}
            return sorted(name for name, key in keys.items()
                          if key not in _store.servers and key not in _store.connect_errors)


def _await_first_connection(server_name: str, key) -> None:
    """For a call to a server known only by its saved tools: wait for the attempt that is under way, or start one,
    for ``mcp_startup.first_connection_wait`` at most. A failed attempt ends it."""
    from tools.context import is_interrupted  # health: allow PLC0415 -- as in _run_discovery_pass
    with _store.lock:
        failed = key in _store.connect_errors and key not in _store.connecting
    attempt = _connect_in_background(server_name) if failed or not mcp_startup.mcp_discovery_in_flight() else None
    give_up_at = time.monotonic() + mcp_startup.first_connection_wait()
    while time.monotonic() < give_up_at and not is_interrupted():
        retrying = attempt is not None and attempt.is_alive()
        with _store.lock:
            connecting = retrying or key in _store.connecting
            if key in _store.servers or (key in _store.connect_errors and not connecting):
                return
        if not (connecting or mcp_startup.mcp_discovery_in_flight()):
            return
        time.sleep(0.05)


@dataclass(slots=True)
class _ConnectAttemptState:
    aborted: threading.Event
    pass_tasks: dict[str, asyncio.Task[Any]]
    claimed_by_name: dict[str, list[_conn.MCPServerTask]]
    pending_names: set[str]
    owner_keys: dict[str, _models.ServerKey]


def _new_attempt_state(
    names: Iterable[str], owner_keys: Optional[Mapping[str, _models.ServerKey]] = None
) -> _ConnectAttemptState:
    name_list = list(names)
    return _ConnectAttemptState(
        aborted=threading.Event(),
        pass_tasks={},
        claimed_by_name={name: [] for name in name_list},
        pending_names=set(name_list),
        owner_keys=(
            dict(owner_keys) if owner_keys is not None else {name: _server_key(name) for name in name_list}
        ),
    )


async def _shutdown_and_track_teardown(
    key: _models.ServerKey, server: _conn.MCPServerTask, timeout: float
) -> None:
    _track_teardown_tasks(key, (server._task,))
    try:
        await server.shutdown(timeout=timeout)
    finally:
        _track_teardown_tasks(key, (server._task,))


def _track_remaining_teardowns(
    pass_tasks: Mapping[str, asyncio.Task[Any]],
    claimed_by_name: Mapping[str, list[_conn.MCPServerTask]],
    owner_keys: Optional[Mapping[str, _models.ServerKey]] = None,
    *,
    exclude_task: Optional[asyncio.Task[Any]] = None,
) -> None:
    with _store.lock:
        adopted = {id(s) for s in _store.servers.values()}
        names = set(pass_tasks) | set(claimed_by_name)
        snapshots = {
            name: (
                owner_keys[name] if owner_keys is not None and name in owner_keys else _server_key(name),
                pass_tasks.get(name),
                list(claimed_by_name.get(name, ())),
            )
            for name in names
        }
    for key, pass_task, servers in snapshots.values():
        pending: list[Optional[asyncio.Task[Any]]] = []
        if pass_task is not None and pass_task is not exclude_task and not pass_task.done():
            pending.append(pass_task)
        for srv in servers:
            if id(srv) not in adopted and srv._task is not None and not srv._task.done():
                pending.append(srv._task)
        if pending:
            _track_teardown_tasks(key, pending)


def _aborted_connect_error(
    name: str,
    pass_tasks: Mapping[str, asyncio.Task[Any]],
    claimed_by_name: Mapping[str, list[_conn.MCPServerTask]],
    fallback_exc: Optional[BaseException] = None,
) -> Optional[BaseException]:
    task = pass_tasks.get(name)
    err = task.exception() if task is not None and task.done() and not task.cancelled() else None
    claimed_rl = next(
        (rl for srv in reversed(claimed_by_name.get(name, ()))
         if (rl := srv._rate_limit_error()) is not None),
        None,
    )
    _, _, _, rate_limited = _rate_limit_from_error(err)
    if claimed_rl is not None and (err is None or rate_limited):
        return claimed_rl
    return err if err is not None else fallback_exc


def _connect_in_background(server_name: str) -> Optional[threading.Thread]:
    """Try a server known only by its saved tools again. At most every ``_SAVED_RETRY_INTERVAL_SEC``, but not before a
    rate-limited server asked for it."""
    with _store.lock:
        key = _resolve_server_key(server_name)
        now = time.monotonic()
        if key in _store.connecting or _has_pending_teardown(key) or now < _saved_retry_at.get(key, 0.0):
            return None
        _saved_retry_at[key] = now + _SAVED_RETRY_INTERVAL_SEC
        if key not in _store.connect_retry_identity:
            _store.connect_retry_after.pop(key, None)

    def reconnect() -> None:
        from tools.mcp.auth import suppress_interactive_oauth  # health: allow PLC0415 -- avoid manager<->auth cycle
        with suppress_interactive_oauth():  # nobody waits for it: it must not open a sign-in
            _ensure_lazy_server_connected(server_name)

    thread = threading.Thread(target=contextvars.copy_context().run,  # health: allow HX012 -- runs in the caller's context
                              args=(reconnect,), name=f"mcp-reconnect-{server_name}", daemon=True)
    thread.start()
    return thread


def _write_connect_failure(
    name: str,
    message: str,
    retry_after: Optional[float],
    retry_at: Optional[float],
    config: Optional[Mapping[str, Any]],
    retry_identity: Optional[_models.TransportIdentity],
    rate_limited: bool,
    *,
    pending_names: Optional[set[str]] = None,
) -> None:
    key = _server_key(name)
    _store.connecting.discard(key)
    _store.connect_errors[key] = message
    _record_connect_failure(
        name, retry_after, config, retry_at=retry_at,
        retry_identity=retry_identity, rate_limited=rate_limited)
    if pending_names is not None:
        pending_names.discard(name)


def _note_connect_failure(name: str, exc: BaseException, config: Optional[Mapping[str, Any]] = None) -> str:
    """Record a failed connect of *config* (under ``_lock``): error text for status, cooldown stamp."""
    message = _errors._format_connect_error(exc)
    retry_after, retry_at, retry_identity, rate_limited = _rate_limit_from_error(exc)
    with _store.lock:
        _write_connect_failure(name, message, retry_after, retry_at, config, retry_identity, rate_limited)
    return message


def _stderr_tail_note(name: str) -> str:
    """Operator-facing stderr tail for a connect-failure log line (#125300).

    ``Connection closed`` alone hides why the child died — the reason sits in the shared
    mcp-stderr.log. The stored status message stays single-line; only the log line quotes
    the child's output."""
    from tools.mcp.transport import _tail_server_stderr
    tail = _tail_server_stderr(name)
    if not tail:
        return ""
    indented = "\n".join(f"    {line}" for line in tail.splitlines())
    return f"\n  child stderr tail (full log: mcp-stderr.log):\n{indented}"


def _note_connect_success(name: str, *, pending_names: Optional[set[str]] = None) -> None:
    """Clear connecting/error/cooldown state after a successful connect (under ``_lock``)."""
    with _store.lock:
        key = _server_key(name)
        _store.connecting.discard(key)
        _store.connect_errors.pop(key, None)
        _clear_connect_failure(name)
        if pending_names is not None:
            pending_names.discard(name)


def _adopt_server(
    name: str,
    server: _conn.MCPServerTask,
    *,
    aborted: Optional[threading.Event] = None,
    clear_connecting: bool = False,
    pending_names: Optional[set[str]] = None,
) -> bool:
    """Publish *server* into ``_servers`` under the connecting scope's key (under ``_lock``)."""
    with _saved.saved_tools_lock, _store.lock:
        if aborted is not None and aborted.is_set():
            return False
        key = _server_key(name)
        _store.servers[key] = server
        _store.scope_keys[key] = _models._mcp_registry_scope()
        if clear_connecting:
            _store.connecting.discard(key)
            _store.connect_errors.pop(key, None)
            _clear_connect_failure(name)
            if pending_names is not None:
                pending_names.discard(name)
        return True


def _finish_aborted_lazy_connect(
    server_name: str,
    key: _models.ServerKey,
    config: dict,
    exc: BaseException,
    state: _ConnectAttemptState,
) -> bool:
    with _store.lock:
        state.aborted.set()
        needs_drain = any(not t.done() for t in state.pass_tasks.values()) or any(
            s._task is not None and not s._task.done() and not s._shutdown_event.is_set()
            for s in state.claimed_by_name[server_name]
        )
    if needs_drain:
        _drain_aborted_discovery(state.pass_tasks, state.claimed_by_name, owner_keys=state.owner_keys)
    message = ""
    with _store.lock:
        task = state.pass_tasks.get(server_name)
        task_failed = task is not None and task.done() and not task.cancelled() and task.exception() is not None
        adopted_live = server_name not in state.pending_names and not task_failed
        if not adopted_live:
            err = _aborted_connect_error(server_name, state.pass_tasks, state.claimed_by_name, fallback_exc=exc)
            message = _errors._format_connect_error(err or exc)
            retry_after, retry_at, retry_identity, rate_limited = _rate_limit_from_error(err)
            _write_connect_failure(
                server_name, message, retry_after, retry_at, config, retry_identity, rate_limited,
                pending_names=state.pending_names)
    if adopted_live:
        _note_connect_success(server_name)
        with _store.lock:
            server = _store.servers.get(_models._live_owner_key(key))
        return server is not None and server.session is not None
    logger.warning("Lazy MCP connect failed for '%s': %s%s",
                   server_name, message, _stderr_tail_note(server_name))
    return False


def _ensure_lazy_server_connected(server_name: str) -> bool:
    """Connect a lazily-registered server on demand (sync; blocks). Honours the cooldown and the
    ``_server_connecting`` dedup set; routes through ``_discover_and_register_server`` so
    park/recycle/cooldown bookkeeping stays in one place. True when a live session exists.

    See #50394.
    """
    active_scope = _models._mcp_registry_scope()
    with _store.lock:
        key = _resolve_server_key(server_name, active_scope, current=False)
        rebind_to_profile = (
            _models._is_session_tool_scope(active_scope)
            and _key_scope(key) != active_scope
            and key in _store.lazy_configs
        )
    if rebind_to_profile:
        from tools.registry import session_tool_scope  # health: allow PLC0415 -- avoid registry<->mcp cycle

        with session_tool_scope(None):
            return _ensure_lazy_server_connected(server_name)
    with _store.lock:
        key = _resolve_server_key(server_name)
        server = _store.servers.get(key)
        if server is not None and server.session is not None:
            return True
        config = _store.lazy_configs.get(key)
        if (not config or _connect_cooldown_active(server_name, config)
                or key in _store.connecting or _has_pending_teardown(key)):
            return False
        _store.connecting.add(key)
        _store.connect_errors.pop(key, None)
    logger.info("MCP server '%s': lazy start on first use", server_name)
    _loop._ensure_mcp_loop()
    connect_timeout = config.get("connect_timeout", _models._DEFAULT_CONNECT_TIMEOUT)
    state = _new_attempt_state((server_name,), owner_keys={server_name: key})

    async def _connect_lazy() -> list[str]:
        with _store.lock:
            if state.aborted.is_set():
                raise asyncio.CancelledError()
            task = asyncio.create_task(
                _discover_and_register_server(
                    server_name, config, aborted=state.aborted,
                    claimed_sink=state.claimed_by_name[server_name],
                    pending_names=state.pending_names,
                )
            )
            state.pass_tasks[server_name] = task
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if task.done():
                if not task.cancelled():
                    task.exception()
            else:
                task.add_done_callback(consume_detached_task_result)
            raise

    try:
        _loop._run_on_mcp_loop(_connect_lazy, timeout=float(connect_timeout) + 30.0)
    except BaseException as exc:
        return _finish_aborted_lazy_connect(server_name, key, config, exc, state)
    _note_connect_success(server_name, pending_names=state.pending_names)
    with _store.lock:
        server = _store.servers.get(_models._live_owner_key(key))
    return server is not None and server.session is not None


def _get_connected_server_for_call(server_name: str) -> Optional[_conn.MCPServerTask]:
    """Return a connected server; the single first-use connect point for lazy servers and
    the wake-up point for recycled stdio ones.

    Also the single first-use connect point for lazy (schema-cache registered) servers, so raw tool calls
    AND the resource/prompt utility handlers all trigger the deferred spawn (#56832).
    """
    with _store.lock:
        key = _resolve_server_key(server_name)
        server = _store.servers.get(key)
        is_lazy, saved_only = _is_lazy(key), key in _saved.stand_ins
    if saved_only and server is None:
        _await_first_connection(server_name, key)
    elif saved_only and server is not None and server.session is None:
        _loop._wake_if_disconnected(server)
    elif is_lazy and (server is None or server.session is None):
        _ensure_lazy_server_connected(server_name)
    elif server is not None and server.session is None and server._is_recycled_stdio():
        _request_lazy_reconnect(server_name, server)
    else:
        return server
    with _store.lock:
        return _store.servers.get(_models._live_owner_key(key))


async def _discover_and_register_server(
    name: str,
    config: dict,
    *,
    aborted: Optional[threading.Event] = None,
    claimed_sink: Optional[list[_conn.MCPServerTask]] = None,
    pending_names: Optional[set[str]] = None,
) -> list[str]:
    """Connect one server, register its tools; return the registered names."""
    claimed: list[_conn.MCPServerTask] = []

    def _claim(srv: _conn.MCPServerTask) -> None:
        claimed.append(srv)
        if claimed_sink is not None:
            claimed_sink.append(srv)

    claim_token = _models._connect_server_claim.set(_claim)
    try:
        server = await asyncio.wait_for(_connect_server(name, config),
                                        timeout=config.get("connect_timeout", _models._DEFAULT_CONNECT_TIMEOUT))
    except BaseException as exc:
        server = claimed[0] if claimed else None
        # The connect timeout cut short a retry made after a 429: report the rate limit, not the timeout.
        # (That timeout can surface as a CancelledError no outer cancel asked for; a real cancel propagates.)
        current = asyncio.current_task()
        timed_out = isinstance(exc, TimeoutError) or (
            isinstance(exc, asyncio.CancelledError) and not getattr(current, "cancelling", lambda: 1)())
        rate_limited = server._rate_limit_error() if server is not None and timed_out else None
        task = server._task if server is not None else None
        task_cancelling = task.cancelling() if task is not None and hasattr(task, "cancelling") else 0
        can_park = (not isinstance(exc, asyncio.CancelledError) and server is not None
                    and server._error is not None and task is not None and not task.done() and not task_cancelling)
        if can_park and _adopt_server(name, server, aborted=aborted):
            pass
        elif server is not None:
            await _shutdown_and_track_teardown(_server_key(name), server, _DISCOVERY_TEARDOWN_TIMEOUT)
        if timed_out and server is not None:
            rate_limited = server._rate_limit_error() or rate_limited
        if rate_limited is not None:
            raise rate_limited from exc
        raise
    finally:
        _models._connect_server_claim.reset(claim_token)
    if not _adopt_server(name, server, aborted=aborted, clear_connecting=True, pending_names=pending_names):
        await _shutdown_and_track_teardown(_server_key(name), server, _DISCOVERY_TEARDOWN_TIMEOUT)
        raise asyncio.CancelledError()
    registered_names = _registration._register_server_tools(name, server, config)
    server._registered_tool_names = list(registered_names)
    logger.info("MCP server '%s' (%s): registered %d tool(s): %s", name,
                "HTTP" if "url" in config else "stdio", len(registered_names), ", ".join(registered_names))
    return registered_names


def _select_new_servers(servers: dict[str, dict]) -> dict[str, dict]:
    """Pick connect candidates (enabled, not connected/connecting/lazy, not in backoff) and
    refresh per-server bookkeeping. Known servers without a live session are parked or
    mid-reconnect with tools deregistered, so nothing else can nudge them: signal a reconnect."""
    with _store.lock:
        current_scope = _models._mcp_registry_scope()
        keys = {k: _resolve_server_key(k, current_scope, current=False) for k in servers}
        new_servers = {
            k: v for k, v in servers.items()
            if keys[k] not in _store.servers and keys[k] not in _store.connecting
            and not _has_pending_teardown(keys[k])
            and not _is_lazy(keys[k])
            and mcp_server_enabled(v) and not _connect_cooldown_active(k, v)}
        stale_cached = [_store.servers[keys[k]] for k, v in servers.items()
                        if keys[k] in _store.servers and mcp_server_enabled(v)
                        and getattr(_store.servers[keys[k]], "session", None) is None]
        for srv_name in new_servers:
            _store.connecting.add(keys[srv_name])
            _store.scope_keys[keys[srv_name]] = current_scope
            _store.connect_errors.pop(keys[srv_name], None)
        for srv_name, srv_cfg in servers.items():
            own_key = _server_key(srv_name, current_scope, current=False)
            if _parse_boolish(srv_cfg.get("supports_parallel_tool_calls", False), default=False):
                _store.parallel_safe.add(own_key)
            else:
                _store.parallel_safe.discard(own_key)
    for srv in stale_cached:
        auth_park = getattr(srv, "_auth_park", None)
        if auth_park is not None:
            wake = auth_park[0].credential_stamp() != auth_park[1]
        elif getattr(srv, "_header_auth_park", None) is not None:
            with _owner_secret_scope():
                wake = not srv._header_auth_inputs_unchanged()
        else:
            wake = not (getattr(srv, "_park_quiet", False) or getattr(srv, "_parked_probe_failures", 0))
        if wake:
            _loop._signal_reconnect(srv)
    return new_servers


def _register_lazy_from_cache(new_servers: dict[str, dict]) -> tuple[dict[str, dict], int, int]:
    """Register ``lazy: true`` servers from a valid schema-cache entry without connecting
    (missing/stale entry or failed registration -> eager). Returns (eager servers, lazy tool
    count, lazy server count)."""
    eager_servers: dict[str, dict] = dict(new_servers)
    lazy_registered = 0
    lazy_server_count = 0
    try:
        from tools.mcp.schema import config_fingerprint, get_cached_entry
    except Exception:  # pragma: no cover - cache module missing
        return eager_servers, 0, 0
    for name, cfg in new_servers.items():
        if not _resolve_server_lazy(name, cfg):
            continue
        entry = get_cached_entry(name, config_fingerprint(cfg))
        if not entry or not (entry.get("tools") or entry.get("utility_tools")):
            continue
        with _store.lock:
            _store.connecting.discard(_server_key(name))
        try:
            names = _registration._register_from_cache_sync(name, cfg, entry)
        except Exception as exc:
            logger.warning("Failed lazy MCP registration for '%s': %s", name, exc)
            with _store.lock:
                _store.connecting.add(_server_key(name))
            continue
        eager_servers.pop(name, None)
        lazy_registered += len(names)
        lazy_server_count += 1
    return eager_servers, lazy_registered, lazy_server_count


async def _teardown_unadopted_servers(
    claimed_by_name: Mapping[str, list[_conn.MCPServerTask]], deadline: float
) -> None:
    if (remaining := max(0.0, deadline - time.monotonic())) <= 0:
        return
    with _store.lock:
        adopted = {id(s) for s in _store.servers.values()}
    unadopted = [s for lst in claimed_by_name.values() for s in list(lst)
                 if id(s) not in adopted and s._task is not None and not s._task.done()]
    not_shutting = [s for s in unadopted if not s._shutdown_event.is_set()]
    if not_shutting:
        await asyncio.gather(*(s.shutdown(timeout=remaining) for s in not_shutting), return_exceptions=True)
    still_running = [s._task for s in unadopted if s._task is not None and not s._task.done()]
    if still_running and (remaining := max(0.0, deadline - time.monotonic())) > 0:
        done, _ = await asyncio.wait(still_running, timeout=remaining)
        for task in done:
            if not task.cancelled():
                task.exception()


async def _teardown_pass_tasks(
    pass_tasks: Mapping[str, asyncio.Task[Any]],
    claimed_by_name: Mapping[str, list[_conn.MCPServerTask]],
    timeout: float,
    owner_keys: Optional[Mapping[str, _models.ServerKey]] = None,
) -> None:
    deadline, current = time.monotonic() + timeout, asyncio.current_task()
    _track_remaining_teardowns(pass_tasks, claimed_by_name, owner_keys, exclude_task=current)
    try:
        with _store.lock:
            tasks = [task for task in pass_tasks.values() if task is not current]
        live = [task for task in tasks if not task.done()]
        for task in tasks:
            if task.done() and not task.cancelled():
                task.exception()
        for task in live:
            if not (hasattr(task, "cancelling") and task.cancelling()):
                task.cancel()
        if live:
            done, pending = await asyncio.wait(live, timeout=max(0.0, deadline - time.monotonic()) + 0.25)
            for task in done:
                if not task.cancelled():
                    task.exception()
            for task in pending:
                task.add_done_callback(consume_detached_task_result)
        await _teardown_unadopted_servers(claimed_by_name, deadline)
    finally:
        _track_remaining_teardowns(pass_tasks, claimed_by_name, owner_keys, exclude_task=current)


def _drain_aborted_discovery(
    pass_tasks: Mapping[str, asyncio.Task[Any]],
    claimed_by_name: Mapping[str, list[_conn.MCPServerTask]],
    *,
    owner_keys: Optional[Mapping[str, _models.ServerKey]] = None,
) -> None:
    with _store.lock:
        if not pass_tasks and not any(claimed_by_name.values()):
            return
    if (loop := _loop._running_loop()) is None:
        return
    future = safe_schedule_threadsafe(
        _teardown_pass_tasks(pass_tasks, claimed_by_name, _DISCOVERY_TEARDOWN_TIMEOUT, owner_keys),
        loop, logger=logger, log_message="MCP discovery teardown: failed to schedule")
    if future is not None:
        try:
            future.result(timeout=_DISCOVERY_TEARDOWN_TIMEOUT + 1.0)
        except (TimeoutError, concurrent.futures.CancelledError, RuntimeError) as exc:
            logger.debug("MCP discovery teardown did not finish cleanly: %s", exc)
            _track_remaining_teardowns(pass_tasks, claimed_by_name, owner_keys)
    else:
        _track_remaining_teardowns(pass_tasks, claimed_by_name, owner_keys)


async def _discover_all(
    new_servers: dict[str, dict],
    *,
    aborted: Optional[threading.Event] = None,
    pass_tasks: Optional[dict[str, asyncio.Task[Any]]] = None,
    claimed_by_name: Optional[dict[str, list[_conn.MCPServerTask]]] = None,
    pending_names: Optional[set[str]] = None,
) -> None:
    """Connect every candidate concurrently; record per-server outcome.

    Concurrency is bounded: every stdio server spawns child processes, so an
    unbounded gather turns a config with many servers into a simultaneous
    N-process spawn burst (RAM/CPU spike, EMFILE risk) on every backend boot.
    """
    stdio_specs = [
        (cfg["command"], configured_args(cfg))
        for cfg in new_servers.values()
        if isinstance(cfg, dict) and cfg.get("command")
    ]
    if len(stdio_specs) > 1:
        try:
            await asyncio.wait_for(
                asyncio.to_thread(_config.prefetch_packages_for_malware, stdio_specs),
                timeout=_conn._OSV_MALWARE_CHECK_TIMEOUT_S,
            )
        except Exception:
            logger.debug("OSV batch prefetch failed (per-server preflight will handle it)", exc_info=True)

    # With more servers than may connect at once, those an agent waits for go first.
    new_servers = dict(sorted(new_servers.items(), key=lambda item: has_saved_tools_only(item[0])))
    claimed = claimed_by_name if claimed_by_name is not None else {name: [] for name in new_servers}
    cap = _discovery_connect_concurrency()
    semaphore = asyncio.Semaphore(cap) if cap > 0 else None

    async def _connect(name: str, cfg: dict) -> None:
        """One server, its outcome recorded as soon as it is known: a sibling can take a minute longer."""
        try:
            async with semaphore or contextlib.nullcontext():
                if aborted is not None and aborted.is_set():
                    return
                await _discover_and_register_server(
                    name, cfg, aborted=aborted, claimed_sink=claimed.setdefault(name, []),
                    pending_names=pending_names)
        except BaseException as exc:
            if (aborted is not None and aborted.is_set()) or (
                isinstance(exc, asyncio.CancelledError)
                and getattr(asyncio.current_task(), "cancelling", lambda: 1)()
            ):
                raise  # most likely the whole pass was stopped; if not, it is recorded below
            if not _record_failed_connect(name, cfg, exc, aborted=aborted, pending_names=pending_names):
                raise
        else:
            _note_connect_success(name, pending_names=pending_names)

    with _store.lock:
        if aborted is not None and aborted.is_set():
            return
        tasks = {name: asyncio.create_task(_connect(name, cfg)) for name, cfg in new_servers.items()}
        if pass_tasks is not None:
            pass_tasks.update(tasks)
    if not tasks:
        return
    try:
        await asyncio.wait(tasks.values())
    except asyncio.CancelledError:
        if pass_tasks is None:
            await _teardown_pass_tasks(tasks, claimed, _DISCOVERY_TEARDOWN_TIMEOUT)
        else:
            for task in tasks.values():
                if task.done():
                    if not task.cancelled():
                        task.exception()
                else:
                    task.add_done_callback(consume_detached_task_result)
        raise
    for name, task in tasks.items():
        result = asyncio.CancelledError() if task.cancelled() else task.exception()
        if isinstance(result, BaseException) and not (aborted is not None and aborted.is_set()):
            _record_failed_connect(name, new_servers.get(name, {}), result, aborted=aborted, pending_names=pending_names)


def _record_failed_connect(
    name: str,
    cfg: dict,
    exc: BaseException,
    *,
    aborted: Optional[threading.Event] = None,
    pending_names: Optional[set[str]] = None,
) -> bool:
    message = _errors._format_connect_error(exc)
    retry_after, retry_at, retry_identity, rate_limited = _rate_limit_from_error(exc)
    with _store.lock:
        if aborted is not None and aborted.is_set():
            return False
        _write_connect_failure(
            name, message, retry_after, retry_at, cfg, retry_identity, rate_limited,
            pending_names=pending_names)
    command = cfg.get("command")
    logger.warning("Failed to connect to MCP server '%s'%s: %s%s", name,
                   f" (command={command})" if command else "", message, _stderr_tail_note(name))
    return True


def _run_discovery_pass(new_servers: dict[str, dict]) -> None:
    """Run ``_discover_all`` on the MCP loop with the interrupt flag parked; tear down
    in-flight connects and clean up ``_server_connecting`` when the pass dies early."""
    from tools.context import is_interrupted as _is_interrupted, set_interrupt as _set_interrupt
    _was_interrupted = _is_interrupted()
    if _was_interrupted:
        _set_interrupt(False)
    state = _new_attempt_state(new_servers)
    try:
        if mcp_startup.discovery_stopped():  # after the clear: a later stop finds the wait below
            raise InterruptedError("this discovery was stopped before it connected")
        cap = _discovery_connect_concurrency() or len(new_servers) or 1
        waves = max(1, -(-len(new_servers) // cap))
        timeout = min(120 * waves, _models._MCP_DISCOVERY_PASS_MAX_SEC)
        _loop._run_on_mcp_loop(
            lambda: _discover_all(
                new_servers, aborted=state.aborted, pass_tasks=state.pass_tasks,
                claimed_by_name=state.claimed_by_name, pending_names=state.pending_names),
            timeout=timeout)
    except (TimeoutError, InterruptedError) as _e:
        how = "timed out" if isinstance(_e, TimeoutError) else "interrupted"
        with _store.lock:
            state.aborted.set()
        _drain_aborted_discovery(state.pass_tasks, state.claimed_by_name, owner_keys=state.owner_keys)
        with _store.lock:
            stale = [
                n for n in new_servers
                if n in state.pending_names and _models._live_owner_key(state.owner_keys[n]) in _store.connecting
            ]
            if stale and mcp_startup.discovery_stopped():  # not a failure: no error, no retry cooldown
                for _sn in stale:
                    _store.connecting.discard(_models._live_owner_key(state.owner_keys[_sn]))
            elif stale:
                logger.warning("MCP discovery %s while %d server(s) were still connecting; clearing stale "
                               "connecting set: %s", how, len(stale), ", ".join(stale))
                for _sn in stale:
                    key = _models._live_owner_key(state.owner_keys[_sn])
                    err = _aborted_connect_error(_sn, state.pass_tasks, state.claimed_by_name)
                    retry_after, retry_at, retry_identity, rate_limited = _rate_limit_from_error(err)
                    msg = _errors._format_connect_error(err) if err is not None else f"Connection attempt {how} during discovery"
                    _store.connecting.discard(key)
                    _store.connect_errors.setdefault(key, msg)
                    _record_connect_failure(
                        _sn, retry_after, new_servers.get(_sn), retry_at=retry_at,
                        retry_identity=retry_identity, rate_limited=rate_limited)
        raise
    finally:
        if _was_interrupted:
            _set_interrupt(True)


def _connected_summary(names, *, lazy_tools: int = 0,
                       lazy_servers: int = 0) -> tuple[int, int, list[tuple[str, str]]]:
    """(tool count, connected count, ``[(failed name, reason)]``) for candidate names, plus lazy
    servers. The reason is the recorded connect error; a candidate this pass never attempted (still
    inside its retry cooldown from an earlier failure) has none."""
    with _store.lock:
        keys = {n: _server_key(n) for n in names}
        connected = [n for n in names
                     if keys[n] in _store.servers and keys[n] not in _store.connect_errors]
        tool_count = sum(len(getattr(_store.servers[keys[n]], "_registered_tool_names", [])) for n in connected)
        failed = [(n, _store.connect_errors.get(keys[n]) or "not attempted (in retry cooldown)")
                  for n in names if n not in connected]
    return tool_count + lazy_tools, len(connected) + lazy_servers, failed


def _log_summary(prefix: str, names, **lazy) -> None:
    """Log ``<prefix> N tool(s) from M server(s) (K failed: name (reason), ...)`` when anything
    happened. The failures are named on the summary line itself (#114746): the count alone left
    the failing server identifiable only by elimination, and a candidate skipped for its retry
    cooldown never gets a per-server WARNING at all."""
    new_tool_count, connected_count, failed = _connected_summary(names, **lazy)
    if new_tool_count or failed or lazy.get("lazy_servers"):
        summary = f"{prefix} {new_tool_count} tool(s) from {connected_count} server(s)"
        if failed:
            summary += f" ({len(failed)} failed: " + "; ".join(
                f"{name} ({reason})" for name, reason in failed) + ")"
        if lazy.get("lazy_servers"):
            summary += f" ({lazy['lazy_servers']} lazy, not spawned yet)"
        logger.info(summary)


def register_mcp_servers(servers: dict[str, dict]) -> list[str]:
    """Connect ``{name: config}`` servers and register their tools; idempotent for connected
    names, ``enabled: false`` skipped without disconnecting. Returns every MCP tool name."""
    from agent.safe_worker_policy import safe_worker_enabled
    if safe_worker_enabled():
        return []
    if not _conn._ensure_mcp_sdk():
        logger.debug("MCP SDK not available -- skipping explicit MCP registration")
        return []
    servers = _config._filter_suspicious_mcp_servers(servers)
    # Inside an editor turn only the session's own servers register under its scope; config,
    # plugin and connector servers are the profile's (``profile_registration_scope``).
    with _models.profile_registration_scope():
        try:
            return _register_mcp_servers(servers)
        finally:
            _lifecycle._reregister_orphaned_adopters()


def _register_mcp_servers(servers: dict[str, dict]) -> list[str]:
    scoped_healed = _registration.register_connected_into_current_scope(servers)
    if not servers:
        logger.debug("No explicit MCP servers provided")
        return _registration._existing_tool_names() if _models._mcp_registry_scope() is not None else []
    new_servers = _select_new_servers(servers)
    if scoped_healed:
        logger.info("MCP: registered %d already-connected server(s) into this profile scope", scoped_healed)
    if not new_servers:
        return _registration._existing_tool_names()
    new_servers, lazy_registered, lazy_server_count = _register_lazy_from_cache(new_servers)
    if not new_servers:
        if lazy_registered:
            logger.info("MCP: registered %d lazy tool(s) from schema cache (no processes spawned)",
                        lazy_registered)
        return _registration._existing_tool_names()
    _loop._ensure_mcp_loop()
    _run_discovery_pass(new_servers)
    _log_summary("MCP: registered", new_servers, lazy_tools=lazy_registered, lazy_servers=lazy_server_count)
    return _registration._existing_tool_names()


def _acquire_discovery_lock_with_retry():
    """Cross-process guard: a lock loser waits for the holder then discovers itself; unavailable
    locking or an expired wait runs unguarded (fail-soft). None / _LOCK_UNAVAILABLE = unguarded."""
    cookie = _loop._try_acquire_mcp_discovery_lock()
    if cookie is not None:
        return cookie
    logger.debug("Another process holds MCP discovery lock -- retrying with backoff")
    for _ in range(_models._MCP_DISCOVERY_LOCK_MAX_RETRIES):
        time.sleep(_models._MCP_DISCOVERY_LOCK_RETRY_DELAY_S)
        cookie = _loop._try_acquire_mcp_discovery_lock()
        if cookie is not None:
            break
    if cookie is None:
        logger.warning("MCP discovery lock still held after %d retries -- running discovery unguarded",
                       _models._MCP_DISCOVERY_LOCK_MAX_RETRIES)
    elif cookie is not _models._LOCK_UNAVAILABLE:
        logger.debug("Retry succeeded -- acquired MCP discovery lock")
    return cookie


def discover_mcp_tools(allowed_mcp_names: Optional[list[str]] = None) -> list[str]:
    """Entry point: load config, connect servers, register tools. [] without the ``mcp``
    package; idempotent (only servers missing from a previous call are retried).

    ``allowed_mcp_names``: spawn only the MCP servers named in it (built-in toolset names in the
    list simply don't match); ``None`` spawns every configured server. Used by
    ``hermes -z -t <toolsets>`` to skip cold-starting servers the caller doesn't need (10-60s
    each); it only affects which servers start, not which names ``-t`` validation can see."""
    from agent.safe_worker_policy import safe_worker_enabled
    if safe_worker_enabled():
        return []
    with _models.profile_registration_scope():  # config.yaml lists the profile's servers
        return _discover_mcp_tools(allowed_mcp_names)


def _discover_mcp_tools(allowed_mcp_names: Optional[list[str]]) -> list[str]:
    with _owner_secret_scope():
        servers = _config._load_mcp_config()
    if not servers:
        logger.debug("No MCP servers configured")
        return []
    if allowed_mcp_names is not None:
        allowed_set = {str(n) for n in allowed_mcp_names}
        filtered = {name: cfg for name, cfg in servers.items() if name in allowed_set}
        if len(filtered) != len(servers):
            logger.debug("MCP discovery filter: spawning %d/%d configured server(s) per --toolsets filter "
                         "(skipped: %s)", len(filtered), len(servers), ",".join(sorted(set(servers) - set(filtered))))
        servers = filtered
        if not servers:
            logger.debug("No MCP servers in --toolsets filter; skipping MCP load entirely")
            return []
    if not _conn._ensure_mcp_sdk():
        logger.debug("MCP SDK not available -- skipping MCP tool discovery")
        return []
    offer_saved_tools(allowed_mcp_names)  # for every agent built from here on, whether they answer or not
    cookie = _acquire_discovery_lock_with_retry()
    try:
        if mcp_startup.discovery_stopped():  # its config may be stale: a successor's servers are not its to judge
            raise InterruptedError("this discovery was stopped before it connected")
        with _store.lock:
            keys = {name: _resolve_server_key(name) for name in servers}
            new_server_names = [name for name, cfg in servers.items()
                                if keys[name] not in _store.servers and keys[name] not in _store.connecting
                                and mcp_server_enabled(cfg)]
            prior_lazy = set(_store.lazy_configs)
        tool_names = register_mcp_servers(servers)
        if new_server_names:
            with _store.lock:
                lazy_now = [n for n in new_server_names if _is_lazy(keys[n])]
                newly_lazy = [n for n in lazy_now if keys[n] not in prior_lazy]
                lazy_tools = sum(len(_store.lazy_tool_names.get(keys[n], [])) for n in newly_lazy)
            _log_summary("  MCP:", [n for n in new_server_names if n not in lazy_now],
                         lazy_tools=lazy_tools, lazy_servers=len(newly_lazy))
        return tool_names
    finally:
        if cookie not in (None, _models._LOCK_UNAVAILABLE):
            cookie.release()


def reconcile_mcp_servers_with_config() -> dict[str, list[str]]:
    from tools.mcp.runtime import reconcile_mcp_servers_with_config as _reconcile  # health: allow PLC0415 -- focused reconcile module

    return _reconcile()


def _unregistered(wanted: set[str], scope) -> set[str]:
    with _store.lock:
        known = {name for name in wanted
                 if (key := _resolve_server_key(name, scope, current=False)) in _store.servers
                 or key in _store.connecting or _is_lazy(key)}
    return wanted - known


def _awaiting_connect(wanted: set[str], scope, configs: Optional[Mapping[str, Mapping[str, Any]]] = None) -> list[str]:
    candidates = _unregistered(wanted, scope)
    with _store.lock:
        return sorted(name for name in candidates
                      if not _connect_cooldown_active(name, (configs or {}).get(name))
                      and not _has_pending_teardown(_resolve_server_key(name, scope, current=False)))


def retry_mcp_connections_now(names=None) -> None:
    """Let an explicit reload retry enabled servers in this profile once (or *names*, in the caller's
    scope), without changing automatic discovery's backoff or another profile's same-named server."""
    names = _enabled_config_names() if names is None else names
    with _store.lock:
        for name in names:
            _clear_connect_failure(name)


def _enabled_configs() -> dict[str, dict]:
    with _owner_secret_scope():
        servers = _config._load_mcp_config()
    return {name: cfg for name, cfg in servers.items() if mcp_server_enabled(cfg)}


def _enabled_config_names() -> set[str]:
    return set(_enabled_configs())


def _not_connected(wanted: set[str], scope) -> set[str]:
    with _store.lock:
        serving_nothing = {name for name in wanted
                           if ((key := _resolve_server_key(name, scope, current=False)) in _store.servers
                               and (key in _store.connect_errors
                                    or getattr(_store.servers[key], "_park_reason", None) is not None))
                           or (key in _store.lazy_configs and key in _store.connect_errors)}
    return _unregistered(wanted, scope) | serving_nothing


def mcp_servers_not_connected() -> list[str]:
    """Enabled ``mcp_servers`` entries the current registry scope has no live, connecting or lazy
    registration for, in connect cooldown or not, or whose registration (lazy included) is parked or
    failed its connect: after a reload, the servers that did not connect."""
    with _models.profile_registration_scope():
        return sorted(_not_connected(_enabled_config_names(), _models._mcp_registry_scope()))


def mcp_servers_ready() -> list[str]:
    """Enabled ``mcp_servers`` entries the current registry scope serves now: live, or lazily registered
    and not failed on its first use."""
    return mcp_reload_outcome()[0]


def mcp_reload_outcome() -> tuple[list[str], list[str]]:
    """``(ready, not connected)`` from one read of the config: :func:`mcp_servers_ready` and
    :func:`mcp_servers_not_connected`, as a finished reload reports them."""
    with _models.profile_registration_scope():  # config entries are the profile's
        wanted, scope = _enabled_config_names(), _models._mcp_registry_scope()
        failed = _not_connected(wanted, scope)
    with _store.lock:
        registered = {name for name in wanted
                      if (key := _resolve_server_key(name, scope, current=False)) in _store.servers
                      or key in _store.lazy_configs}
    return sorted(registered - failed), sorted(failed)


def mcp_reload_unconnected_note(any_ready: bool, failed: list[str]) -> str:
    """The line a finished reload adds for configured servers that did not connect: they are named
    beside what did reload, and only when none connected does it say so."""
    line = t("gateway.reload_mcp.not_connected", names=", ".join(failed))
    return line if any_ready else f"{t('gateway.reload_mcp.none_connected')}\n{line}"


def mcp_reload_notes(any_ready: bool, failed: list[str], *extra: str) -> list[str]:
    """A finished reload's reply notes: :func:`mcp_reload_unconnected_note` when a server did not connect,
    then each non-empty *extra* line (an opt-out that did not save)."""
    return [*([mcp_reload_unconnected_note(any_ready, failed)] if failed else []), *filter(None, extra)]


def mcp_servers_awaiting_connect() -> list[str]:
    """Enabled ``mcp_servers`` entries the current registry scope has no live, connecting or lazy
    registration for, whose connect cooldown has lapsed: added to config since the last discovery
    run, or one whose earlier connect failed. Read-only — what the next :func:`discover_mcp_tools`
    would connect."""
    with _models.profile_registration_scope():
        enabled = _enabled_configs()
        return _awaiting_connect(set(enabled), _models._mcp_registry_scope(), enabled)


_RESTART_LOCK = threading.Lock()


def restart_mcp_servers_with_new_inputs(names: set[str]) -> list[str]:
    """Reconnect each live server in *names* whose resolved launch inputs (stdio command/env/cwd,
    HTTP url/headers) no longer hash to what it connected with, e.g. after a plugin settings form
    saved a new ``${VAR}`` its ``env`` passes through. A server whose inputs did not change keeps
    its connection. Returns the names restarted.

    Serialized: a second save waits for the first reconnect, then compares against what THAT one
    connected with, so a newer key is never lost to an older in-flight start. A connection this
    profile only borrows (same inputs as another profile's) is left running for its owner; this
    profile just detaches and connects its own."""
    with _RESTART_LOCK:
        scope = _models._mcp_registry_scope()
        owned, borrowed = [], []
        with _owner_secret_scope():
            servers = _config._load_mcp_config()
            for name in sorted(names):
                config = servers.get(name)
                with _store.lock:
                    key = _resolve_server_key(name, scope, current=False)
                    server = _store.servers.get(key)
                recorded = getattr(server, "_resolved_identity", None)
                if config is None or recorded is None or not mcp_server_enabled(config):
                    continue
                if _registration._adopter_identity_digest(name, _config._interpolate_env_vars(config)) != recorded:
                    (owned if key == _server_key(name, scope, current=False) else borrowed).append((name, key))
        if not owned and not borrowed:
            return []
        changed = sorted(name for name, _key in owned + borrowed)
        logger.info("MCP server(s) %s: launch inputs changed; reconnecting", ", ".join(changed))
        if owned:
            _lifecycle.shutdown_mcp_servers(scope=scope, names={name for name, _key in owned})
        for _name, key in borrowed:
            _registration._remove_server_scope(key, scope)
        for name in changed:
            _clear_connect_failure(name)
        discover_mcp_tools()
        return changed


def _forget_lazy_server(key) -> None:
    """Drop a schema-cache (lazy) registration whose config entry is gone: its cached tools would
    otherwise stay callable and spawn the server on first use."""
    with _store.lock:
        _saved.stand_ins.discard(key)
        _store.lazy_configs.pop(key, None)
        _store.lazy_fingerprints.pop(key, None)
        cached_names = _store.lazy_tool_names.pop(key, None) or []
    for tool_name in cached_names:
        _registration._deregister_mcp_tool_all_scopes(key, tool_name)


def is_mcp_tool_parallel_safe(tool_name: str) -> bool:
    """True when the tool's server opted into ``supports_parallel_tool_calls`` (provenance
    captured at registration, never the ambiguous ``mcp__{server}__{tool}`` shape)."""
    if not tool_name.startswith(MCP_TOOL_NAME_PREFIX):
        return False
    with _store.lock:
        server_name = _store.tool_server_names.get(tool_name)
        return bool(server_name and _caller_policy_key(server_name) in _store.parallel_safe)


def get_mcp_status(
    configured: Optional[dict[str, dict]] = None,
    *,
    include_runtime: bool = True,
    include_icons: bool = False,
) -> list[dict]:
    """Per-server status dicts for banner/TUI: name, transport, tools, connected, disabled,
    status (connected / disabled / connecting / failed / lazy / configured) and error for failed.
    Reads cached runtime state only; never connects.

    ``include_icons`` is opt-in: advertised ``icon_url`` / ``icon_url_dark`` rows inflate a
    status payload, so only the desktop MCP page asks for them. Session info and the local
    inventory keep the compact shape.

    ``lazy`` is a registered-but-not-spawned server (``lazy: true``, tools from the schema
    cache): its tools are callable and the process starts on first use. Reporting it as
    ``configured`` (never registered) misreads a working setup (#111717)."""
    if configured is None:
        with _owner_secret_scope():
            configured = _config._load_mcp_config()
    else:
        configured = dict(configured)
    if not configured:
        return []
    current_scope = _models._mcp_registry_scope()
    with _store.lock:
        def visible(key) -> bool:
            return include_runtime and _models._server_visible_in_scope(key, current_scope)

        active_servers = {_key_name(k): s for k, s in _store.servers.items() if visible(k)}
        connecting = {_key_name(k) for k in _store.connecting if visible(k)}
        connect_errors = {_key_name(k): e for k, e in _store.connect_errors.items() if visible(k)}
        lazy_tools = {_key_name(k): len(v) for k, v in _store.lazy_tool_names.items()
                      if include_runtime and _key_visible_in_scope(k, current_scope)
                      and _is_lazy(k)}

    result: list[dict] = []
    for name, cfg in configured.items():
        enabled = mcp_server_enabled(cfg)
        server = active_servers.get(name)
        live = server is not None and server.session is not None
        parked = server is not None and not live and server._park_reason is not None
        status = ("connected" if live else "disabled" if not enabled else "connecting" if name in connecting
                  else "failed" if name in connect_errors or parked else "lazy" if name in lazy_tools
                  else "configured")
        entry = {"name": name, "transport": cfg.get("transport", "http") if "url" in cfg else "stdio",
                 "tools": 0, "connected": False, "disabled": status == "disabled", "status": status}
        if live:
            entry["connected"] = True
            entry["tools"] = (len(server._registered_tool_names) if hasattr(server, "_registered_tool_names")
                              else len(server._tools))
            if server._sampling:
                entry["sampling"] = dict(server._sampling.metrics)
            if getattr(server, "_dropped_tools", None):
                # Offered by the server but discarded because their definition fails the SDK's wire
                # schema (see tools/mcp/listing_guard.py); agent.log has the reasons.
                entry["dropped_tools"] = sorted(server._dropped_tools)
        elif status == "failed" and name in connect_errors:
            entry["error"] = connect_errors[name]
        elif status == "lazy":
            entry["tools"] = lazy_tools[name]
        if include_icons and enabled and server is not None:
            # Retain advertised icons across idle retention and reconnects: `initialize_result`
            # outlives the live session so chat rows keep their icon.
            init_result = getattr(server, "initialize_result", None)
            if init_result is not None:
                icon_url, icon_url_dark = extract_server_icons(init_result)
                if icon_url:
                    entry["icon_url"] = icon_url
                if icon_url_dark:
                    entry["icon_url_dark"] = icon_url_dark
        entry["needs_auth"] = bool(server is not None and not live and server._auth_park is not None)
        if server is not None and not live and server._header_auth_park is not None:
            entry["credentials_rejected"] = True
        result.append(entry)
    return result


_DOWN_REASON_MAX_CHARS = 200
_URL_IN_TEXT_RE = re.compile(r"(https?://)(?:[^\s/@'\"]*@)?([^\s/?#'\"]+)[^\s'\"]*", re.IGNORECASE)


def _model_safe_connect_error(error: str) -> str:
    """*error* for the model: an HTTP error quotes the server's URL, whose userinfo, path or query may
    be its credential, so a URL keeps only scheme and host. Redacted before it is cut to length."""
    text = redact_sensitive_text(_URL_IN_TEXT_RE.sub(r"\1\2", error), force=True, redact_url_credentials=True)
    return " ".join(text.split())[:_DOWN_REASON_MAX_CHARS]


def mcp_servers_down(selected: Callable[[str], bool]) -> list[dict[str, str]]:
    """``{"name", "reason"}`` for each enabled server *selected* admits that serves no tools now, so a tool
    lookup that misses can say the server is down instead of implying it was never set up (#156262).
    One whose tools are still registered is not down: its next call reconnects it (idle timeout, lazy)."""
    from tools.registry import registry  # health: allow PLC0415 -- avoid registry<->mcp cycle
    with _models.profile_registration_scope():
        status = [entry for entry in get_mcp_status()
                  if not registry.get_tool_names_for_toolset(f"mcp-{entry['name']}")]
    rows = []
    for entry in status:
        name = entry["name"]
        if entry["status"] not in {"failed", "connecting", "configured"} or not selected(name):
            continue
        if entry["needs_auth"]:
            reason = f"needs sign-in: the user can run `hermes mcp login {name}`"
        elif entry.get("credentials_rejected"):
            reason = "its configured credentials were rejected"
        elif entry["status"] == "failed":
            error = _model_safe_connect_error(str(entry.get("error") or ""))
            reason = f"failed to connect: {error}" if error else "lost its connection"
        else:
            reason = "has not connected yet"
        rows.append({"name": name, "reason": reason})
    return sorted(rows, key=lambda row: row["name"])


def _parked_tool_refusal(server_name: str, server: _conn.MCPServerTask) -> Optional[str]:
    if isinstance(getattr(server, "_auth_park", None), tuple):
        return (
            f"MCP server '{server_name}' is disconnected and requires re-authentication. "
            f"Run `hermes mcp login {server_name}` to re-authenticate. "
            f"Do NOT retry this tool — ask the user to re-authenticate."
        )
    if isinstance(getattr(server, "_header_auth_park", None), str):
        return (
            f"MCP server '{server_name}' is disconnected because its configured credentials were rejected. "
            f"Do NOT retry this tool — ask the user to check the credentials for `mcp_servers.{server_name}`."
        )
    park_reason = getattr(server, "_park_reason", None)
    if isinstance(park_reason, str) and "permanent" in park_reason:
        return (
            f"MCP server '{server_name}' is disconnected after a permanent error and cannot be revived automatically. "
            f"Do NOT retry this tool — ask the user to check the server configuration and logs."
        )
    if getattr(server, "_park_quiet", False) is True:
        return (
            f"MCP server '{server_name}' is parked due to a single-instance resource conflict. "
            f"Run an explicit MCP refresh or reconnect once the other instance releases it."
        )
    shutdown_ev = getattr(server, "_shutdown_event", None)
    task = getattr(server, "_task", None)
    if (isinstance(shutdown_ev, asyncio.Event) and shutdown_ev.is_set()) or (task is not None and task.done()):
        return f"MCP server '{server_name}' is not connected."
    return None


def _unwrap_tool_error_message(raw: str) -> str:
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict) and parsed.get("error"):
            return str(parsed["error"])
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    return raw


def _find_parked_mcp_server(tool_name: str) -> Optional[tuple[Any, str, _conn.MCPServerTask]]:
    if not isinstance(tool_name, str) or not tool_name.startswith(MCP_TOOL_NAME_PREFIX):
        return None
    current_scope = _models._mcp_registry_scope()
    profile_only = _parked_profile_fallback.get()
    from tools.registry import registry  # health: allow PLC0415 -- avoid registry<->mcp cycle
    missing_in_registry = registry.get_entry(tool_name) is None
    with _store.lock:
        for key, srv in _store.servers.items():
            if not _models._server_visible_in_scope(key, current_scope):
                continue
            parked_names = getattr(srv, "_parked_tool_names", None)
            in_parked = isinstance(parked_names, (set, frozenset)) and tool_name in parked_names
            if profile_only and _store.scope_keys.get(key, _key_scope(key)) != current_scope \
                    and current_scope not in _store.tool_scopes.get(key, ()):
                continue  # another session's private server: not this profile's, whatever None sees
            if current_scope is None or _store.scope_keys.get(key) == current_scope:
                if in_parked:
                    return key, _key_name(key), srv
                continue
            if missing_in_registry and current_scope in _store.tool_scopes.get(key, ()):
                adopter_tools = getattr(srv, "_adopter_tool_names", None)
                in_adopter = isinstance(adopter_tools, dict) and tool_name in adopter_tools.get(current_scope, ())
                if in_adopter or in_parked:
                    return key, _key_name(key), srv
    return None


def lookup_parked_mcp_tool(tool_name: str) -> Optional[str]:
    """Read-only lookup returning the owning MCP server name for a parked tool in scope, or None."""
    with _parked_tool_scope(tool_name):
        match = _find_parked_mcp_server(tool_name)
    return match[1] if match is not None else _dropped_tool_server(tool_name)


def _dropped_tool_server(tool_name: str) -> Optional[str]:
    """The server that offered *tool_name* last time and answered without it. Chats that started on the saved list
    still show it to the model."""
    scope = _models._mcp_registry_scope()
    with _store.lock:
        return next((_key_name(key) for key, (_new, gone) in _saved.saved_list_changes.items()
                     if tool_name in gone and _models._server_visible_in_scope(key, scope)), None)


def tools_new_since_saved() -> set[str]:
    """Tools that servers turned out to have beyond their saved list: a chat that started without them stays so."""
    scope = _models._mcp_registry_scope()
    with _store.lock:
        return {name for key, (new, _gone) in _saved.saved_list_changes.items()
                if _models._server_visible_in_scope(key, scope) for name in new}


def _parked_tool_scope(tool_name: str):
    """Where a parked tool is matched, granted and revived: inside an editor turn, a tool the bound
    session does not own itself is the serving profile's (its own or one it adopted), so the
    profile scope decides; the session's own editor tools stay under the session (#143502)."""
    if _models._is_session_tool_scope(_models._mcp_registry_scope()) and _find_parked_mcp_server(tool_name) is None:
        return _profile_parked_scope()
    return contextlib.nullcontext()


# Set while a parked tool is matched under the profile on an editor turn's behalf: the profile's
# own and adopted keys only. A single-profile scope is None, which otherwise sees every key, a
# sibling editor session's private servers included.
_parked_profile_fallback: contextvars.ContextVar = contextvars.ContextVar("mcp_parked_profile_fallback", default=False)


@contextmanager
def _profile_parked_scope():
    from tools.registry import session_tool_scope  # health: allow PLC0415 -- avoid registry<->mcp cycle

    token = _parked_profile_fallback.set(True)
    try:
        with session_tool_scope(None):
            yield
    finally:
        _parked_profile_fallback.reset(token)


def try_revive_parked_tool(tool_name: str, *, timeout: float = KNOWN_DOWN_WAIT_SEC) -> Optional[str]:
    """Revive a transiently parked MCP server on demand when *tool_name* belonged to it.

    Returns ``None`` if *tool_name* does not match a parked server visible in the active scope
    OR if revival succeeded and re-registered *tool_name*; otherwise returns a truthful error
    message describing why the tool is unavailable.
    """
    with _parked_tool_scope(tool_name):
        return _try_revive_parked_tool(tool_name, timeout=timeout)


def _try_revive_parked_tool(tool_name: str, *, timeout: float) -> Optional[str]:
    current_scope = _models._mcp_registry_scope()
    match = _find_parked_mcp_server(tool_name)
    if match is None:
        server_name = _dropped_tool_server(tool_name)
        return server_name and (f"MCP server '{server_name}' no longer offers the tool '{tool_name}'. The call was not "
                                f"sent. A new chat or /reload mcp shows its current tools.")
    key, server_name, server = match
    with _store.lock:
        owner_scope = _store.scope_keys.get(key)
    is_adopter = current_scope is not None and owner_scope != current_scope
    already_live = getattr(server, "session", None) is not None and _loop._server_is_ready(server)
    if not already_live:
        if is_adopter and current_scope is not None:
            grant_status = _registration.check_adopter_pre_wake_grant(key, server_name, server, current_scope)
            if grant_status == "unavailable":
                return (
                    f"MCP server '{server_name}' connection identity could not be resolved right now. "
                    f"Retry once the endpoint or secret source is reachable."
                )
            if grant_status != "allow":
                return f"MCP server '{server_name}' is not enabled or configured for this session."
        refusal = _parked_tool_refusal(server_name, server)
        if refusal is not None:
            return refusal
        breaker = _check_circuit_breaker(server_name)
        if breaker is not None:
            wake_while_refused(server)
            return _unwrap_tool_error_message(breaker)
        reconnected = _loop._wake_if_disconnected_and_wait(
            server_name,
            server,
            op_description=f"on-demand revival for {tool_name}",
            timeout=timeout,
            stop_on_failure=True,
        )
        if not reconnected:
            refusal = _parked_tool_refusal(server_name, server)
            if refusal is not None:
                return refusal
            _models._bump_server_error(server_name)
            return (
                f"Failed: MCP server '{server_name}' is unreachable: it stays disconnected after several attempts. The "
                f"call was not sent and nothing ran there. Hermes tries again with the next call. Do NOT retry "
                f"immediately: go on without this server, or ask the user to check it."
            )
        _models._reset_server_error(server_name)
    from tools.registry import registry  # health: allow PLC0415 -- avoid registry<->mcp cycle
    if registry.get_entry(tool_name) is None and is_adopter and current_scope is not None:
        _registration.restore_adopter_overlay_for_server(key, server_name, server, current_scope)
    if registry.get_entry(tool_name) is None:
        return (
            f"MCP server '{server_name}' reconnected, but tool '{tool_name}' is not registered in this session."
        )
    return None


def mcp_server_reconnecting(name: str) -> bool:
    """True when this profile's connection to *name* connected once in this process and is now
    between sessions (degraded/parked) after a transient failure: the run task is alive and
    self-probing, so the outage is environmental and heals on its own. A server that never
    connected here (wrong URL, other profile's credentials) is not reconnecting, and neither is one
    parked on a PERMANENT error (revoked credentials, endpoint gone): its self-probe fails the same
    way every time, so callers must treat it as blocked rather than wait forever. Reads cached
    state; never connects."""
    with _store.lock:
        server = _store.servers.get(_resolve_server_key(name))
    if server is None or server.session is not None or not server._ever_connected:
        return False
    if server._park_reason and "permanent" in server._park_reason:
        return False
    return server._task is None or not server._task.done()


def probe_mcp_server_tools() -> dict[str, list[tuple]]:
    """Connect each enabled server, list ``(tool_name, description)``, disconnect; nothing is
    registered and failed servers are omitted."""
    if not _conn._ensure_mcp_sdk():
        return {}
    with _owner_secret_scope():
        enabled = {k: v for k, v in (_config._load_mcp_config() or {}).items() if mcp_server_enabled(v)}
    if not enabled:
        return {}
    result: dict[str, list[tuple]] = {}
    probed_servers: list[_conn.MCPServerTask] = []

    async def _probe_all():
        coros = [asyncio.wait_for(_connect_server(name, cfg),
                                  timeout=cfg.get("connect_timeout", _models._DEFAULT_CONNECT_TIMEOUT))
                 for name, cfg in enabled.items()]
        outcomes = await asyncio.gather(*coros, return_exceptions=True)
        for name, outcome in zip(enabled, outcomes):
            if isinstance(outcome, BaseException):
                logger.debug("Probe: failed to connect to '%s': %s", name, outcome)
                continue
            probed_servers.append(outcome)
            result[name] = [(t.name, getattr(t, "description", "") or "") for t in outcome._tools]
        await asyncio.gather(*(s.shutdown() for s in probed_servers), return_exceptions=True)

    try:
        with _loop.borrowed_mcp_loop():
            _loop._run_on_mcp_loop(_probe_all, timeout=120)
    except Exception as exc:
        logger.debug("MCP probe failed: %s", exc)
    return result


def has_registered_mcp_tools() -> bool:
    """True if any MCP server has registered TOOLS (not merely connected), so the per-turn
    refresh hook stays idle for zero-tool servers."""
    with _store.lock:
        return bool(_store.tool_server_names)


def get_registered_mcp_server_names() -> set:
    """Server names that registered at least one tool (live, filtered — not config.yaml)."""
    with _store.lock:
        return set(_store.tool_server_names.values())


_managers_lock = threading.Lock()
_managers: dict[str, MCPManager] = {}


class MCPManager:
    """Profile-scoped entry point for MCP discovery, status, reconcile, wake, and shutdown."""

    def __init__(self, home: Path) -> None:
        self.home: Path = home.expanduser().resolve(strict=False)
        self.scope_key: str = hermes_home_key(self.home)
        self.store: MCPRuntimeStore = _store

    @contextmanager
    def _bound_home(self) -> Generator[None, None, None]:
        if hermes_home_key(get_hermes_home()) == self.scope_key:
            yield
            return
        with bind_profile_scope(self.home):
            yield

    def status(
        self,
        servers: Mapping[str, dict[str, Any]] | None = None,
        *,
        include_runtime: bool = True,
    ) -> list[dict[str, Any]]:
        with self._bound_home():
            return get_mcp_status(
                dict(servers) if servers is not None else None,
                include_runtime=include_runtime,
            )

    def connected_names(self) -> set[str]:
        with self._bound_home():
            return _runtime.owned_mcp_server_names(current_registry_scope())

    def discover(self, allowed_names: list[str] | None = None) -> list[str]:
        with self._bound_home():
            return discover_mcp_tools(allowed_mcp_names=allowed_names)

    def retry_connections_now(self) -> None:
        with self._bound_home():
            retry_mcp_connections_now()

    def reconcile(self) -> dict[str, list[str]]:
        with self._bound_home():
            return _runtime.reconcile_mcp_servers_with_config()

    def wake_disconnected(self, *, timeout: float = 15.0) -> list[str]:
        with self._bound_home():
            return _runtime.wake_disconnected_mcp_servers(timeout=timeout)

    def refresh_tools(self) -> None:
        with self._bound_home():
            _runtime.refresh_live_mcp_server_tools()

    def reconnect(self, server_name: str) -> bool:
        with self._bound_home():
            return _runtime.reconnect_mcp_server(server_name)

    def shutdown(self, *, names: Optional[set[str]] = None, timeout: float = 15.0) -> None:
        with self._bound_home():
            scope = current_registry_scope()
            target_names = names
            if scope is None and target_names is None:
                target_names = _runtime.owned_mcp_server_names(None)
                if not target_names:
                    return
            _runtime.shutdown_mcp_servers(scope=scope, names=target_names, timeout=timeout)


def get_mcp_manager(home: str | Path | None = None) -> MCPManager:
    """Return the cached ``MCPManager`` for ``home`` (defaulting to the active profile home)."""
    resolved = (Path(home) if home is not None else get_hermes_home()).expanduser().resolve(strict=False)
    key = hermes_home_key(resolved)
    with _managers_lock:
        mgr = _managers.get(key)
        if mgr is None:
            mgr = MCPManager(resolved)
            _managers[key] = mgr
        return mgr


def shutdown_all_managers(*, timeout: float = 15.0) -> None:
    """Shut down every active MCP server across all profiles and clear cached managers."""
    _runtime.shutdown_mcp_servers(timeout=timeout)
    with _managers_lock:
        _managers.clear()

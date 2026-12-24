"""Service-level orchestration for LSP clients.

:class:`LSPService` bridges the synchronous file_operations layer and the async
:class:`agent.lsp.client.LSPClient`: one asyncio loop in a background thread, one lazily
spawned client per ``(server_id, workspace_root)`` — servers flagged ``multi_root`` (pyright) get ONE
client per ``server_id`` and further roots (typically sibling git worktrees) are attached to the running
process via ``workspace/didChangeWorkspaceFolders`` — and a **broken-set** of pairs that failed
to spawn/initialize (retried only after ``lsp.broken_retry_seconds``; never, by default).
:meth:`LSPService.resolve_server` decides, without spawning or installing anything, which server
would check a file.  Off unless config enables it.
"""
from __future__ import annotations

import asyncio
import fnmatch
import logging
import math
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

from agent.lsp import eventlog
from agent.lsp.client import DIAGNOSTICS_DOCUMENT_WAIT, LSPClient
from agent.lsp.edit_check import EditChecks
from agent.lsp.servers import (
    SERVERS, UNTRUSTED_SAFE_SERVERS, ServerContext, ServerDef, custom_servers, resolve_command, servers_for_file,
)
from agent.lsp.workspace import (
    clear_cache, is_shared_root, is_trusted_workspace, operator_workspace_roots, resolve_workspace_for_file,
)

logger = logging.getLogger("agent.lsp.manager")

DEFAULT_IDLE_TIMEOUT = 600  # seconds; servers idle for >10min get reaped
MIN_IDLE_TIMEOUT = 30  # floor for config values; must exceed any per-op wait budget

_Key = tuple[str, str]


@dataclass(frozen=True)
class ResolveResult:
    """Which server would check a file: ``server`` at ``root`` when ``reason`` is empty, else why the file
    gets no LSP check (``server`` / ``root`` then name the candidate that was ruled out, when there is one)."""
    server: Optional[ServerDef] = None
    root: Optional[str] = None
    reason: str = ""

    @property
    def runnable(self) -> bool:
        return self.server is not None and not self.reason


def _float_or(value: Any, default: float) -> float:
    try:
        return float(value) if value is not None else default
    except (TypeError, ValueError):
        return default


def _path_list(value: Any) -> Optional[list[str]]:
    """A config list of paths, ``~``-expanded; ``None`` when the value is not a list of strings."""
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(p, str) for p in value):
        return None
    return [os.path.expanduser(p) for p in value if p]


def _parse_exclude_roots(value: Any) -> Optional[list[str]]:
    """``lsp.exclude_roots``; ``None`` (fail closed: every root excluded) for a malformed value."""
    if (roots := _path_list(value)) is None:
        eventlog.event_log.warning(
            "lsp.exclude_roots must be a list of glob patterns, e.g. ['~/big-monorepo', '/srv/*/vendor'] "
            "(got %s); LSP is skipped for every workspace until the key is fixed", type(value).__name__)
    return roots


def parse_trusted_workspaces(value: Any) -> list[str]:
    """``lsp.trusted_workspaces``; a malformed value trusts nothing extra."""
    if (roots := _path_list(value)) is None:
        eventlog.event_log.warning(
            "lsp.trusted_workspaces must be a list of directories, e.g. ['~/code/my-app'] (got %s); only the "
            "workspaces you launched Hermes or opened a session in are trusted until the key is fixed",
            type(value).__name__)
    return roots or []


def _client_key(srv: ServerDef, root: str, trusted: bool) -> _Key:
    """Cache key for the client serving ``root``: multi-root servers share one process per
    ``server_id`` across trusted roots; everything else, untrusted roots included, is keyed per
    resolved project root (a shared process keeps the trust its first root spawned it with)."""
    return (srv.server_id, "" if srv.multi_root and trusted else root)


class _BackgroundLoop:
    """A daemon thread owning one asyncio loop; :meth:`run` blocks on a coroutine."""

    def __init__(self) -> None:
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._ready = threading.Event()

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run_forever, name="hermes-lsp-loop", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=5.0)

    def _run_forever(self) -> None:
        loop = self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._ready.set()
        try:
            loop.run_forever()
        finally:
            # ``loop.stop()`` returns from run_forever immediately and leaves every in-flight
            # task pending: a reader parked on the server's stdout, the shutdown coroutine that
            # hit its caller's timeout, a server->client request handler.  Closing the loop
            # strands those coroutines -- the GC finalises them with no running loop, so
            # LSPClient._reader_loop's cleanup dies with "RuntimeError: no running event loop"
            # at exit.  Cancel and drain them here, while the loop can still run.
            self._drain_pending(loop)
            try:
                loop.close()
            except Exception:
                pass

    @staticmethod
    def _drain_pending(loop: asyncio.AbstractEventLoop) -> None:
        """Cancel tasks still queued on a stopped loop and let it run their cleanup to completion.

        A cancelled task's ``finally`` needs the loop running to make progress (``_cleanup_process``
        reaps the server from there), so this has to happen before ``loop.close()``, not after.
        """
        try:
            pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
            for task in pending:
                task.cancel()
            if pending:
                # Bounded: a task that swallows CancelledError would otherwise wedge exit.  One
                # that outlives the cap is still reported by ``loop.close()`` as "Task was
                # destroyed but it is pending!" -- the cap trades that warning for a guaranteed
                # exit.  Work already handed to a worker thread (Windows' ``taskkill /T /F``, up
                # to 15s) keeps running there once its await is cancelled; only the reaping
                # bookkeeping after it is skipped.
                loop.run_until_complete(asyncio.wait(pending, timeout=2.0))
        except Exception:  # loop already closed, or run_until_complete refused to restart it
            logger.debug("LSP background loop: draining pending tasks failed", exc_info=True)

    def run(self, coro, *, timeout: Optional[float] = None) -> Any:
        """Submit a coroutine to the loop and block for its result (or raise)."""
        from agent.async_utils import safe_schedule_threadsafe
        if self._loop is None:
            if asyncio.iscoroutine(coro):
                coro.close()
            raise RuntimeError("background loop not started")
        if (fut := safe_schedule_threadsafe(coro, self._loop)) is None:
            raise RuntimeError("background loop not running")
        try:
            return fut.result(timeout=timeout)
        except Exception:
            fut.cancel()
            raise

    def stop(self) -> None:
        loop, self._loop = self._loop, None
        thread, self._thread = self._thread, None
        if loop is None:
            return
        try:
            loop.call_soon_threadsafe(loop.stop)
        except RuntimeError:
            pass
        if thread is not None:
            thread.join(timeout=5.0)  # covers _drain_pending's 2s cap before loop.close()


class LSPService:
    """The process-wide LSP service; use :func:`agent.lsp.get_service` rather than constructing directly."""

    def __init__(
        self, *, enabled: bool, wait_mode: str, wait_timeout: float, install_strategy: str,
        binary_overrides: Optional[dict[str, list[str]]] = None,
        env_overrides: Optional[dict[str, dict[str, str]]] = None,
        init_overrides: Optional[dict[str, dict[str, Any]]] = None,
        disabled_servers: Optional[list[str]] = None,
        idle_timeout: float = DEFAULT_IDLE_TIMEOUT,
        extra_servers: Optional[list[ServerDef]] = None,
        broken_retry_seconds: float = 0.0,
        warmup_timeout: float = 0.0,
        exclude_roots: Any = None,
        trusted_workspaces: Any = None,
    ) -> None:
        self._enabled = enabled
        self._wait_mode = wait_mode if wait_mode in {"document", "full"} else "document"
        self._wait_timeout = wait_timeout
        self._install_strategy = install_strategy
        self._binary_overrides = binary_overrides or {}
        self._env_overrides = env_overrides or {}
        self._init_overrides = init_overrides or {}
        self._disabled_servers = set(disabled_servers or [])
        self._idle_timeout = idle_timeout
        self._extra_servers: list[ServerDef] = list(extra_servers or [])
        self._broken_retry = max(0.0, broken_retry_seconds)
        self._warmup_timeout = max(0.0, warmup_timeout)
        # ``None`` = misconfigured → fail closed (every root excluded) until the user fixes the key: a
        # bare string here means "exclude that workspace", and excluding nothing would re-pay the stall it
        # was meant to avoid.
        self._exclude_roots: Optional[list[str]] = _parse_exclude_roots(exclude_roots)
        self._trusted_workspaces: list[str] = parse_trusted_workspaces(trusted_workspaces)
        self._untrusted_skipped: set = set()  # (server_id, root) pairs denied by workspace trust
        self._operator_roots = frozenset(operator_workspace_roots())  # see _note_operator_roots

        self._loop = _BackgroundLoop()
        if self._enabled:
            self._loop.start()

        # Per-(server_id, workspace_root) state
        self._clients: dict[_Key, LSPClient] = {}
        # (server_id, root) → monotonic deadline after which the pair may be retried (inf = lifetime).
        self._broken: dict[_Key, float] = {}
        self._spawning: dict[_Key, asyncio.Future] = {}
        self._last_used: dict[_Key, float] = {}
        self._state_lock = threading.Lock()
        self._idle_reaper_task: Optional[asyncio.Task] = None
        self._edit_checks = EditChecks()  # loop-thread state of start_edit_check

        if self._enabled and self._idle_timeout > 0:
            self._loop.run(self._start_idle_reaper(), timeout=2.0)

    @classmethod
    def create_from_config(cls) -> Optional[LSPService]:
        """Build a service from ``hermes_cli.config``; ``None`` if config can't load."""
        try:
            from hermes_cli.config import load_config_readonly
            from hermes_cli.config_version_stamp import lsp_reset_pending
            cfg = load_config_readonly()
        except Exception as e:
            logger.debug("LSP config load failed: %s", e)
            return None
        lsp_cfg = cfg.get("lsp") if isinstance(cfg, dict) else None
        lsp_cfg = lsp_cfg if isinstance(lsp_cfg, dict) else {}
        # Use the same profile/worker snapshot; never consult a second home or mutate the cache.
        reset_pending = isinstance(cfg, dict) and lsp_reset_pending(cfg)
        try:
            idle_timeout = float(lsp_cfg.get("idle_timeout", DEFAULT_IDLE_TIMEOUT))
        except (TypeError, ValueError):
            idle_timeout = DEFAULT_IDLE_TIMEOUT
        if 0 < idle_timeout < MIN_IDLE_TIMEOUT:
            # Below the per-op wait budget the reaper could kill a client mid-flight and the outer
            # timeout would then mark the pair broken for the process lifetime.  Clamp (0 still disables).
            idle_timeout = MIN_IDLE_TIMEOUT
        servers_cfg = lsp_cfg.get("servers") or {}
        servers = {n: c for n, c in servers_cfg.items() if isinstance(c, dict)} if isinstance(servers_cfg, dict) else {}
        return cls(
            enabled=not reset_pending and lsp_cfg.get("enabled") is True,
            wait_mode=lsp_cfg.get("wait_mode", "document"),
            wait_timeout=float(lsp_cfg.get("wait_timeout", DIAGNOSTICS_DOCUMENT_WAIT)),
            install_strategy="manual" if reset_pending else lsp_cfg.get("install_strategy", "manual"),
            binary_overrides={n: c["command"] for n, c in servers.items()
                              if isinstance(c.get("command"), list) and c["command"]},
            env_overrides={n: {k: str(v) for k, v in c["env"].items()} for n, c in servers.items()
                           if isinstance(c.get("env"), dict)},
            init_overrides={n: c["initialization_options"] for n, c in servers.items()
                            if isinstance(c.get("initialization_options"), dict)},
            disabled_servers=[n for n, c in servers.items() if c.get("disabled")],
            idle_timeout=idle_timeout,
            extra_servers=custom_servers(servers),
            broken_retry_seconds=_float_or(lsp_cfg.get("broken_retry_seconds"), 0.0),
            warmup_timeout=_float_or(lsp_cfg.get("warmup_timeout"), 0.0),
            exclude_roots=lsp_cfg.get("exclude_roots"),
            trusted_workspaces=lsp_cfg.get("trusted_workspaces"),
        )

    def _candidates(self, file_path: str) -> list[ServerDef]:
        """Non-disabled servers for ``file_path``, most preferred first: config-declared servers (they may
        claim an extension ahead of a built-in), built-ins whose ``lsp.servers.<id>.command`` the user set,
        then registry order."""
        builtin = sorted(servers_for_file(file_path),
                         key=lambda s: s.server_id not in self._binary_overrides)  # stable: registry order
        # Disabling a server disables the native checker standing in for it: "typescript disabled" still
        # means no TypeScript checking after the default moved to tsrs.
        return [s for s in (*servers_for_file(file_path, self._extra_servers), *builtin)
                if s.server_id not in self._disabled_servers and s.defers_to not in self._disabled_servers]

    def _declined(self, srv: ServerDef, file_path: str) -> bool:
        """True iff ``srv`` hands this file's project to the server it stands in for (``agent.lsp.compat``)."""
        if srv.declines is None or srv.server_id in self._binary_overrides:  # a pinned command is a choice
            return False
        ws_root, gated = resolve_workspace_for_file(file_path)
        if not (ws_root and gated):
            return False
        return srv.declines(srv.resolve_root(file_path, ws_root) or ws_root)

    def _eligible(self, file_path: str) -> list[ServerDef]:
        """The file's candidates, minus any that hand its project to another checker."""
        return [s for s in self._candidates(file_path) if not self._declined(s, file_path)]

    def _server_for(self, file_path: str) -> Optional[ServerDef]:
        """The first candidate not declining the project and not broken for the file's root; the last
        such candidate when every one is broken, so callers still see (and report) why the file gets no
        diagnostics."""
        # A declining checker is never a candidate, not even as the last resort: it would give the
        # project a different verdict (a pinned, broken pyright never hands a pyright project to ty).
        cands = self._eligible(file_path)
        for srv in cands[:-1]:
            key = self._broken_key(srv, file_path)
            if key is None or not self._is_broken(key):
                return srv
        return cands[-1] if cands else None

    def handles_extension(self, ext: str) -> bool:
        """True iff a config-declared or built-in server claims ``ext`` (pre-write capture decision)."""
        return any(ext.lower() in s.extensions for s in (*self._extra_servers, *SERVERS))

    # ---- public API ----

    def is_active(self) -> bool:
        """Return True iff this service should be consulted at all."""
        return self._enabled

    def _broken_key(self, srv: ServerDef, file_path: str) -> Optional[_Key]:
        """``(server_id, per-server root)`` broken-set key, or ``None`` when the file isn't gated in.

        Falls back to the workspace root when the per-server resolver fails —
        the same key ``_get_or_spawn`` would have used when it failed.
        """
        ws_root, gated = resolve_workspace_for_file(file_path)
        if not (ws_root and gated):
            return None
        return (srv.server_id, self._root_for(srv, file_path, ws_root))

    def resolve_server(self, file_path: str) -> ResolveResult:
        """The server that would check ``file_path`` now, decided without spawning or installing.
        Candidates that decline the project (``agent.lsp.compat``) or are broken for their root are passed
        over.  For the first other one: a root under ``lsp.exclude_roots`` ends the search (excluded); no
        binary, or a command lookup that raises, passes the file to the next candidate; an untrusted
        workspace ends the search (untrusted); otherwise it is the server.  A broken candidate is passed
        over before its root is tested, so its exclusion cannot hide a later, allowed one.  Under ``install_strategy: auto`` a missing binary still counts: the spawn installs it."""
        if not self._enabled:
            return ResolveResult(reason="disabled")
        cands = self._eligible(file_path)
        if not cands:
            return ResolveResult(reason="no server")
        ws_root, gated = resolve_workspace_for_file(file_path)
        if not (ws_root and gated):
            return ResolveResult(cands[0], reason="no workspace")
        self._note_operator_roots()
        skipped: Optional[tuple[ServerDef, str, str]] = None
        for srv in cands:
            root = self._root_for(srv, file_path, ws_root)
            if self._is_broken((srv.server_id, root)):
                skipped = skipped or (srv, root, "broken")
                continue
            if self._root_excluded(root):
                eventlog.log_root_excluded(srv.server_id, root, file_path, invalid=self._exclude_roots is None)
                return ResolveResult(srv, root, "excluded")
            why_not = self._cannot_spawn(srv, root)
            if why_not:
                skipped = skipped or (srv, root, why_not)
                continue
            if self._untrusted_denied(srv, root, file_path, self._trusted(root)):
                return ResolveResult(srv, root, "untrusted")
            return ResolveResult(srv, root)
        if skipped is None:
            return ResolveResult(reason="no server")
        skip_srv, skip_root, skip_reason = skipped
        if skip_reason == "broken":
            eventlog.log_skipped_broken(skip_srv.server_id, skip_root, file_path,
                                        retry_in=self._broken_retry_in((skip_srv.server_id, skip_root)))
        elif skip_reason == "no binary":
            eventlog.log_server_unavailable(skip_srv.server_id, skip_srv.server_id)
        return ResolveResult(skip_srv, skip_root, skip_reason)

    @staticmethod
    def _root_for(srv: ServerDef, file_path: str, ws_root: str) -> str:
        """Per-server root; the workspace root when the resolver fails (the key ``_get_or_spawn`` uses then)."""
        try:
            return srv.resolve_root(file_path, ws_root) or ws_root
        except Exception:
            logger.debug("LSP root resolution failed for %s", file_path, exc_info=True)
            return ws_root

    def _running_client(self, srv: ServerDef, root: str) -> bool:
        with self._state_lock:
            client = self._clients.get(self._live_key(srv, root))
        return client is not None and client.is_running

    def _cannot_spawn(self, srv: ServerDef, root: str) -> str:
        """Why a spawn of ``srv`` at ``root`` is not worth trying, "" when it is: a client is already
        running, ``install_strategy: auto`` leaves a missing binary to the spawn's install attempt, or the
        command is found the way the spawn finds it.  A lookup that raises is reported once and passes the
        file on."""
        if self._install_strategy == "auto" or self._running_client(srv, root):
            return ""
        try:
            found = resolve_command(srv, root, self._context(root, self._trusted(root))) is not None
        except Exception as exc:
            logger.debug("LSP command lookup failed for %s", srv.server_id, exc_info=True)
            eventlog.log_probe_failed(srv.server_id, exc)
            return "probe failed"
        return "" if found else "no binary"

    def _may_start(self, srv: ServerDef, file_path: str) -> bool:
        """True iff the spawn fallback should try ``srv``: not broken for its root, root not excluded
        (tested, and logged, before the command lookup an excluded server must not pay for) and a spawn can
        yield a server.  A file outside any workspace answers True: ``_get_or_spawn`` rejects and logs it."""
        key = self._broken_key(srv, file_path)
        if key is None:
            return True
        if self._is_broken(key):
            return False
        if self._root_excluded(key[1]):
            eventlog.log_root_excluded(srv.server_id, key[1], file_path, invalid=self._exclude_roots is None)
            return False
        return not self._cannot_spawn(srv, key[1])

    def _context(self, root: str, trusted: bool) -> ServerContext:
        return ServerContext(
            workspace_root=root, install_strategy=self._install_strategy, binary_overrides=self._binary_overrides,
            env_overrides=self._env_overrides, init_overrides=self._init_overrides, trusted=trusted,
        )

    def _note_operator_roots(self) -> None:
        """Remember this thread's ``operator_workspace_roots``.  Called where a tool thread enters (it sees
        the session's cwd; the loop thread that spawns servers does not), so trust is per process: a
        workspace any session was opened in stays trusted until shutdown."""
        if not (roots := operator_workspace_roots()) <= self._operator_roots:
            with self._state_lock:  # rebind, never mutate: other threads read the old set lock-free
                self._operator_roots = self._operator_roots | roots

    def _trusted(self, root: str) -> bool:
        return is_trusted_workspace(root, self._trusted_workspaces, self._operator_roots)

    def _live_key(self, srv: ServerDef, root: str) -> _Key:
        """The client key for ``root`` (under ``_state_lock``): a multi-root server started while
        ``root`` was untrusted keeps its own client after ``root`` becomes trusted, so it is found and
        released rather than orphaned."""
        own = (srv.server_id, root)
        return own if own in self._clients or own in self._spawning else _client_key(srv, root, self._trusted(root))

    def _untrusted_denied(self, srv: ServerDef, root: str, file_path: str, trusted: bool) -> bool:
        """True iff ``srv`` may run project code and ``root`` is not a trusted workspace (deny by default:
        only ``UNTRUSTED_SAFE_SERVERS`` start in a checkout the operator has not trusted)."""
        if trusted or srv.server_id in UNTRUSTED_SAFE_SERVERS:
            return False
        with self._state_lock:
            self._untrusted_skipped.add((srv.server_id, root))
        eventlog.log_untrusted_skipped(srv.server_id, root, file_path)
        return True

    def _root_excluded(self, root: str) -> bool:
        """Recheck the server-specific root, which may differ from the Git workspace."""
        if self._exclude_roots is None or is_shared_root(root):
            return True
        return any(fnmatch.fnmatchcase(root, pat) or fnmatch.fnmatchcase(root, pat.rstrip(os.sep) + os.sep + "*")
                   for pat in self._exclude_roots)

    def _is_broken(self, key: _Key) -> bool:
        """Broken-set membership; an entry whose retry deadline passed is dropped so the pair gets one more try."""
        deadline = self._broken.get(key)
        if deadline is None:
            return False
        if time.monotonic() >= deadline:
            self._broken.pop(key, None)
            return False
        return True

    def _broken_retry_in(self, key: _Key) -> Optional[float]:
        deadline = self._broken.get(key, math.inf)
        return None if math.isinf(deadline) else max(0.0, deadline - time.monotonic())

    def _mark_broken(self, key: _Key) -> None:
        self._broken[key] = time.monotonic() + self._broken_retry if self._broken_retry > 0 else math.inf

    def _wait_budget(self, file_path: str, srv: ServerDef) -> float:
        """``wait_timeout`` for a root with a running client; ``max(wait_timeout, warmup_timeout)`` for a
        cold root, whose first request also pays the spawn/initialize and the server's initial program build."""
        if self._warmup_timeout <= self._wait_timeout:
            return self._wait_timeout
        key = self._broken_key(srv, file_path)
        if key is None:
            return self._wait_timeout
        return self._wait_timeout if self._running_client(srv, key[1]) else self._warmup_timeout

    def start_edit_check(self, file_path: str, *, pre_text: Optional[str], post_text: Optional[str] = None,
                         owner: Optional[str] = None, carry: tuple = (), resolved: Optional[ResolveResult] = None):
        """Non-blocking post-write check (``agent.lsp.edit_check``): a Future of the diagnostics the edit
        introduced, or None when :meth:`resolve_server` (or the caller's ``resolved``) finds no runnable
        server.  ``owner`` = the editing session; ``carry`` = its undelivered notes for the file this check
        takes over.  ``pre_text`` / ``post_text`` = the edit's own before/after content: the check diagnoses
        these snapshots, never whatever another session has written to the file since."""
        resolved = resolved or self.resolve_server(file_path)
        if resolved.server is None or resolved.reason:  # ``not resolved.runnable``, spelled out for the type checker
            return None
        from agent.lsp import edit_check
        return edit_check.start(self, file_path, server=resolved.server, pre_text=pre_text, post_text=post_text,
                                owner=owner, carry=carry)

    def _detach_broken(self, file_path: str, exc: BaseException,
                       srv: Optional[ServerDef] = None) -> Optional[LSPClient]:
        """Mark the file's ``(server_id, root)`` pair broken after an outer timeout/error, drop its
        client from the live maps and log the failure once; returns the dropped client for the caller
        to shut down.  The outer timeout cancels the in-flight spawn before ``_get_or_spawn`` could
        record the failure; without this every later write would re-pay the full timeout.  ``srv`` =
        the server the failed operation used: once a sibling operation marks it broken, ``_server_for``
        already answers the next candidate, which must not be marked broken for this failure."""
        srv = srv or self._server_for(file_path)
        key = self._broken_key(srv, file_path) if srv is not None else None
        if key is None:
            return None
        already_broken = self._is_broken(key)
        self._mark_broken(key)
        with self._state_lock:
            ckey = self._live_key(srv, key[1])
            client = self._clients.pop(ckey, None)
            self._last_used.pop(ckey, None)
        if not already_broken:
            eventlog.log_spawn_failed(key[0], key[1], exc)
        return client

    async def _mark_broken_for_file_async(self, file_path: str, exc: BaseException,
                                          srv: Optional[ServerDef] = None) -> None:
        """:meth:`_detach_broken`, then shut the dropped client down on the loop."""
        client = self._detach_broken(file_path, exc, srv)
        if client is not None:
            try:
                await asyncio.wait_for(client.shutdown(), timeout=1.0)
            except Exception:  # best effort on an already-failed server; the pair is marked broken either way
                logger.debug("shutdown of broken LSP client failed", exc_info=True)

    def shutdown(self) -> None:
        """Tear down all clients and stop the background loop."""
        if not self._enabled:
            return
        try:
            self._loop.run(self._shutdown_async(), timeout=10.0)
        except Exception as e:
            logger.debug("LSP shutdown error: %s", e)
        self._loop.stop()
        clear_cache()

    def get_status(self) -> dict[str, Any]:
        """Return a snapshot of the service for ``hermes lsp status``."""
        with self._state_lock:
            clients = [
                {"server_id": c.server_id, "workspace_root": c.workspace_root,
                 "workspace_folders": list(c.workspace_folders), "state": c.state, "running": c.is_running}
                for c in self._clients.values()
            ]
            broken = [key for key, deadline in self._broken.items() if time.monotonic() < deadline]
            untrusted = sorted(pair for pair in self._untrusted_skipped if not self._trusted(pair[1]))
        return {
            "enabled": self._enabled, "wait_mode": self._wait_mode, "wait_timeout": self._wait_timeout,
            "install_strategy": self._install_strategy, "clients": clients, "broken": broken,
            "disabled_servers": sorted(self._disabled_servers),
            "broken_retry_seconds": self._broken_retry, "warmup_timeout": self._warmup_timeout,
            "exclude_roots": list(self._exclude_roots) if self._exclude_roots is not None else "INVALID",
            "trusted_workspaces": list(self._trusted_workspaces), "untrusted_skipped": untrusted,
        }

    # ---- async internals ----

    async def _client_for(self, file_path: str, srv: Optional[ServerDef]) -> tuple[Optional[LSPClient], Optional[ServerDef]]:
        """A client for ``file_path`` from ``srv`` or, when ``srv`` cannot start, from a later candidate
        within this same request.  A later candidate ``_may_start`` rejects (broken, root excluded, or no binary
        or a failed command lookup unless ``install_strategy: auto``) is passed over: a failed spawn marks
        its root broken, and a server installed afterwards must still get its turn.
        Advancing strictly forward never backtracks to an earlier candidate ``resolve_server`` skipped."""
        while True:
            client = await self._get_or_spawn(file_path, srv)
            if client is not None or srv is None:
                return client, srv
            cands = self._eligible(file_path)
            idx = next((i for i, c in enumerate(cands) if c.server_id == srv.server_id), len(cands))
            nxt = next((c for c in cands[idx + 1:] if self._may_start(c, file_path)), None)
            if nxt is None:
                return None, srv
            srv = nxt

    async def _get_or_spawn(self, file_path: str, srv: Optional[ServerDef] = None) -> Optional[LSPClient]:
        srv = srv or self._server_for(file_path)
        if srv is None:
            return None
        if srv.server_id in self._disabled_servers:
            eventlog.log_disabled(srv.server_id, file_path, "disabled in config")
            return None
        ws_root, gated = resolve_workspace_for_file(file_path)
        if not (ws_root and gated):
            eventlog.log_no_project_root(srv.server_id, file_path)
            return None
        root = srv.resolve_root(file_path, ws_root)
        if root is None:
            eventlog.log_disabled(srv.server_id, file_path, "exclude marker hit (server gated off)")
            return None
        if self._root_excluded(root):  # here, not only in resolve_server: a fallback resolves its own root
            eventlog.log_root_excluded(srv.server_id, root, file_path, invalid=self._exclude_roots is None)
            return None
        if self._untrusted_denied(srv, root, file_path, self._trusted(root)):
            return None
        if self._is_broken((srv.server_id, root)):
            return None
        with self._state_lock:
            key = self._live_key(srv, root)
            # Derived with the key: trust only grows, so one read before the lock could store an
            # untrusted spawn under the shared multi-root key every trusted root then attaches to.
            trusted = key[1] == "" or self._trusted(root)
            client = self._clients.get(key)
            if client is not None and client.is_running:
                self._last_used[key] = time.time()
            else:
                client = None
                spawning = self._spawning.get(key)
                owner = spawning is None
                if owner:
                    spawning = self._spawning[key] = asyncio.get_running_loop().create_future()
        if client is not None:
            eventlog.log_active(srv.server_id, root)
            return await self._attach_root(srv, client, root)
        if not owner:
            try:
                # Shielded: cancelling this waiter (its caller timed out) must not cancel the spawn
                # every other waiter of this root shares.
                client = await asyncio.shield(spawning)
            except asyncio.CancelledError:
                if spawning.cancelled():
                    return None  # the owner was cancelled mid-spawn
                raise
            except Exception:
                return None
            return await self._attach_root(srv, client, root) if client is not None else None
        try:
            client = await self._spawn_client(srv, root, trusted)
            if client is None:
                self._mark_broken((srv.server_id, root))
            else:
                with self._state_lock:
                    self._clients[key] = client
                    self._last_used[key] = time.time()
                eventlog.log_active(srv.server_id, root)
            spawning.set_result(client)
            return client
        finally:
            with self._state_lock:
                self._spawning.pop(key, None)
            if not spawning.done():
                spawning.cancel()  # owner cancelled/failed mid-spawn: release the waiters

    @staticmethod
    async def _attach_root(srv: ServerDef, client: LSPClient, root: str) -> LSPClient:
        """Multi-root servers: announce ``root`` to the shared process instead of spawning another."""
        if srv.multi_root:
            await client.add_workspace_folder(root)
        return client

    async def _spawn_client(self, srv: ServerDef, root: str, trusted: bool) -> Optional[LSPClient]:
        """Resolve the binary and start a client; ``None`` (after logging) when either fails."""
        spec = srv.build_spawn(root, self._context(root, trusted))
        if spec is None:
            # Binary not locatable (auto-install off, manual-only, or install failed) — surface once.
            eventlog.log_server_unavailable(srv.server_id, srv.server_id)
            return None
        client = LSPClient(
            server_id=srv.server_id, workspace_root=spec.workspace_root, command=spec.command, env=spec.env,
            cwd=spec.cwd, initialization_options=spec.initialization_options,
            seed_diagnostics_on_first_push=spec.seed_diagnostics_on_first_push or srv.seed_first_push,
        )
        try:
            await client.start()
        except Exception as e:
            eventlog.log_spawn_failed(srv.server_id, root, e)
            return None
        return client

    def _touch(self, client: LSPClient) -> None:
        """Refresh last-used; guarded on membership so a client reaped mid-operation can't resurrect its entry."""
        with self._state_lock:
            for key, c in self._clients.items():
                if c is client:
                    self._last_used[key] = time.time()

    async def _start_idle_reaper(self) -> None:
        self._idle_reaper_task = asyncio.create_task(self._idle_reaper_loop())

    async def _idle_reaper_loop(self) -> None:
        interval = min(60.0, self._idle_timeout)
        while True:
            await asyncio.sleep(interval)
            try:
                await self._reap_idle_once()
            except asyncio.CancelledError:
                raise
            except Exception as e:
                # A transient sweep error must not kill the reaper, or the accumulation leak it fixes comes back.
                logger.debug("LSP idle reaper sweep error: %s", e)

    async def _reap_idle_once(self) -> None:
        cutoff = time.time() - self._idle_timeout
        with self._state_lock:
            idle_keys = [key for key in self._clients if self._last_used.get(key, 0) < cutoff]
            clients = [self._clients.pop(key) for key in idle_keys]
            for key in idle_keys:
                self._last_used.pop(key, None)
        if clients:
            eventlog.log_reaped([(c.server_id, c.workspace_root) for c in clients], self._idle_timeout)
            await asyncio.gather(*(client.shutdown() for client in clients), return_exceptions=True)
        # Externally deleted project roots (rm -rf, a worktree removed by another process) never go
        # idle from the server's point of view — tsserver keeps its multi-GiB heap for a tree that is gone.
        await self._detach_roots(lambda folder: not os.path.isdir(folder), reason="workspace root deleted")

    def release_workspace(self, workspace_root: str) -> int:
        """Shut down the clients serving ``workspace_root`` or any root beneath it; returns how many.

        Called by the worktree cleanup paths BEFORE ``git worktree remove`` so a gateway that outlives the
        session does not keep the language server (and its stdio pipes) alive for a tree that no longer
        exists.  Multi-root servers only drop the folder.  Idempotent; best-effort — never blocks removal.
        """
        if not self._enabled:
            return 0
        root = os.path.abspath(workspace_root)
        try:
            return self._loop.run(self._release_async(root), timeout=15.0)
        except Exception as e:
            logger.debug("LSP release of %s failed: %s", root, e)
            return 0

    async def _release_async(self, root: str) -> int:
        def _under(path: str) -> bool:
            return path == root or path.startswith(root + os.sep)

        # A spawn in flight would insert its client AFTER we detach; let it land first (same loop, so
        # once the future resolves the client is in ``_clients`` and the pass below sees it).
        with self._state_lock:
            pending = [fut for fut in self._spawning.values() if not fut.done()]
            self._broken = {key: deadline for key, deadline in self._broken.items() if not _under(key[1])}
        if pending:
            await asyncio.wait(pending, timeout=10.0)
        released = await self._detach_roots(_under, reason="workspace released")
        clear_cache()
        return released

    async def _detach_roots(self, is_gone: Callable[[str], bool], *, reason: str) -> int:
        """Shared teardown primitive for :meth:`release_workspace` and the reaper.

        Clients whose every workspace folder ``is_gone`` are detached under ``_state_lock`` and shut down;
        multi-root clients that still serve other folders only drop the gone ones.  Returns the number of
        clients shut down.
        """
        with self._state_lock:
            dead_keys = [key for key, c in self._clients.items() if all(map(is_gone, c.workspace_folders))]
            clients = [self._clients.pop(key) for key in dead_keys]
            for key in dead_keys:
                self._last_used.pop(key, None)
            trims = [(c, [f for f in c.workspace_folders if is_gone(f)]) for c in self._clients.values()]
        for client, folders in trims:
            for folder in folders:
                try:
                    await client.remove_workspace_folder(folder)
                except Exception as e:
                    logger.debug("LSP folder removal for %s failed: %s", folder, e)
        if clients:
            eventlog.log_released([(c.server_id, c.workspace_root) for c in clients], reason)
            await asyncio.gather(*(client.shutdown() for client in clients), return_exceptions=True)
        return len(clients)

    async def _shutdown_async(self) -> None:
        if (reaper := self._idle_reaper_task) is not None:
            self._idle_reaper_task = None
            reaper.cancel()
            await asyncio.gather(reaper, return_exceptions=True)
        with self._state_lock:
            clients = list(self._clients.values())
            self._clients.clear()
            self._broken.clear()
            self._last_used.clear()
        await asyncio.gather(*(c.shutdown() for c in clients), return_exceptions=True)


__all__ = ["LSPService", "ResolveResult"]

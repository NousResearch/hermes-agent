"""Internal, experimental SDK worker for explicitly pinned user plugins, not a sandbox.

An admission selects an interpreter and immutable plugin bytes, never a profile
or a set of grants. The real PluginContext owns registration, service scope and
unload. No automatic fallback or replay after starting a worker.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import ExitStack, suppress
from dataclasses import dataclass, replace
import itertools
import logging
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

from hermes_sdk import HostRefusedError, ProtocolError, StaleGenerationError, _runner
from hermes_sdk._runner import Channel, Frame


class _ToolContext(_runner.Context):
    """SDK-only extension for the synchronous tool middleware continuation.

    A wrapped call can itself target a tool in this worker. Pump just that
    nested dispatch while paused in next_call; restore the outer service lease
    before returning to the middleware. No live callback crosses the socket.
    """

    def register_middleware(self, kind: str, callback: Callable[..., Any]) -> None:
        if kind == "tool_execution":

            def around(**kwargs: Any) -> Any:
                return callback(next_call=self._next, **kwargs)

            handler = around
        elif kind == "tool_request":
            handler = callback
        else:
            raise HostRefusedError("unsupported worker middleware")
        self._add(handler, kind="middleware", name=kind)

    def _next(self, args: Frame | None = None) -> Any:
        outer = self.call_id
        if outer is None:
            raise StaleGenerationError("inactive continuation")
        self.wire.send({"type": "next", "id": outer, "args": args})
        while (reply := self.wire.recv()).get("type") == "call":
            try:
                value = self.dispatch(reply)
                result = {"type": "result", "value": value}
            except (
                Exception,  # health: allow BLE001 -- mirror the runner's type-only errors
                asyncio.CancelledError,
            ) as exc:
                result = {
                    "type": "error",
                    "reason": type(exc).__name__,
                    "category": _runner._category(exc),
                }
            finally:
                self.call_id = outer
            self.wire.send(dict(result, id=reply["id"], audit=_runner.audit()))
        if reply.get("id") != outer:
            raise ProtocolError("continuation reply mismatch")
        if reply.get("type") == "failed":
            raise RuntimeError("downstream execution failed")
        if reply.get("type") != "value":
            raise ProtocolError("invalid continuation reply")
        return reply["value"]


if __name__ == "__main__":
    # Launched by absolute filename with -I, never import hermes_cli in the child.
    # Only the middleware worker needs a richer registration context.
    raise SystemExit(_runner.main(int(sys.argv[1]), context_cls=_ToolContext))


@dataclass(frozen=True, slots=True)
class Admission:
    root: Path
    digest: str
    interpreter: str | Path
    version: int = _runner.VERSION
    deadline: float = 5.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.deadline) or self.deadline <= 0:
            raise ValueError("worker deadline must be finite and positive")


_routes: dict[Path, Admission] = {}
_routes_lock = threading.Lock()
_generations = itertools.count(1)
_log = logging.getLogger(__name__)


def admit(route: Admission) -> None:
    """Select the pinned route for future loads only. Never resolve a venv's python symlink."""
    root = Path(route.root).resolve(strict=True)
    with _routes_lock:
        _routes[root] = replace(route, root=root)


def unadmit(root: Path) -> None:
    """Remove the route for future loads; the manager owns already loaded generations."""
    path = Path(root).resolve()
    with _routes_lock:
        _routes.pop(path, None)


def clear_admissions() -> None:
    with _routes_lock:
        _routes.clear()


def bind(ctx: Any, in_host: bool) -> bool:
    """Leave all ordinary loads alone, including configured legacy host isolation."""
    with _routes_lock:
        if not _routes or ctx.manifest.source != "user" or not ctx.manifest.path:
            return False
        route = _routes.get(Path(ctx.manifest.path).resolve())
    if route is None:
        return False
    if in_host:
        raise HostRefusedError("SDK admission cannot replace configured plugin host isolation")
    peer = Broker(ctx, route)
    try:
        ctx.on_unload(peer.close)
        if getattr(ctx, "_load_abandoned", False):
            raise StaleGenerationError("abandoned plugin load")
        peer.activate()
    except BaseException:
        peer.close()
        raise
    return True


class RemoteError(RuntimeError):
    """The callback failed, not the transport. Never retry a plugin invocation."""

    def __init__(self, reason: str, category: str):
        super().__init__(reason)
        self.category = category


def _middleware(root: Path) -> set[str]:
    # PluginManifest does not retain provides_middleware; read only the pinned file.
    import hermes_yaml as yaml

    path = root / "plugin.yaml"
    if not path.is_file():
        return set()
    data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    return set(data.get("provides_middleware", ()) or ())


class Broker:
    """Own a single worker and its generation. Serialize exchanges, not other plugins."""

    def __init__(self, ctx: Any, route: Admission):
        from hermes_constants import get_hermes_home

        self._home = get_hermes_home()
        self.ctx = ctx
        self.route = route
        self.generation = next(_generations)
        self._counter = itertools.count(1)
        self._lock = threading.RLock()  # next_call may synchronously enter our own tool
        self._closed = threading.Event()
        self._cleanup_lock = threading.Lock()
        self.audit: Frame = {}
        if _runner.digest(route.root) != route.digest:
            raise HostRefusedError("artifact changed")
        self._middleware = _middleware(route.root)
        worker = [str(Path(__file__).resolve())] if self._middleware else ["-m", "hermes_sdk._runner"]
        with ExitStack() as stack:
            cwd = stack.enter_context(tempfile.TemporaryDirectory(prefix="sdk-worker-"))
            local, remote = socket.socketpair()
            with remote:
                stack.enter_context(local)
                self.channel = Channel(local)
                stack.callback(self.channel.close)
                local.settimeout(route.deadline)
                self.process = subprocess.Popen(
                    [route.interpreter, "-IB", *worker, str(remote.fileno())],
                    pass_fds=(remote.fileno(),),
                    cwd=cwd,
                    env={"HOME": cwd, "PATH": os.defpath},
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            # Reap before removing the worker's cwd, even on a failed handshake.
            stack.callback(self._reap)
            self._resources = stack.pop_all()

    @property
    def active(self) -> bool:
        return not self._closed.is_set()

    def _check(self) -> None:
        if not self.active:
            raise StaleGenerationError("stale plugin generation")

    def _audit(self, msg: Frame) -> None:
        record = msg.get("audit")
        if not isinstance(record, dict) or record.get("pid") != self.process.pid or record.get("core") != []:
            raise ProtocolError("worker audit mismatch")
        self.audit = record

    def activate(self) -> None:
        with self._lock:
            self._check()
            route = self.route
            self.channel.send(
                {
                    "type": "hello",
                    "version": route.version,
                    "root": str(route.root),
                    "plugin": self.ctx.plugin_id,
                    "digest": route.digest,
                }
            )
            msg = self.channel.recv()
            if msg.get("type") == "refused":
                raise HostRefusedError(msg.get("reason", "worker refused registration"))
            if (
                msg.get("type") != "ready"
                or type(msg.get("version")) is not int
                or msg["version"] != _runner.VERSION
                or msg["version"] != route.version
                or msg.get("digest") != route.digest
            ):
                raise ProtocolError("invalid SDK handshake")
            self._audit(msg)
            self._check()
            self._register(msg["items"])

    def _register(self, items: list[Frame]) -> None:
        from hermes_sdk.hooks import HOOKS

        manifest = self.ctx.manifest
        wanted = (
            {("tool", name) for name in manifest.provides_tools}
            | {("hook", name) for name in manifest.provides_hooks}
            | {("middleware", name) for name in self._middleware}
        )
        actual = [(item["kind"], item["name"]) for item in items]
        # Multiple callbacks per hook or middleware kind are legitimate; tools are unique.
        tool_names = [name for kind, name in actual if kind == "tool"]
        if set(actual) != wanted or len(tool_names) != len(set(tool_names)):
            raise HostRefusedError("manifest mismatch")
        for index, item in enumerate(items):
            kind, name = actual[index]
            if kind == "tool":
                if item["schema"].get("name") != name or item["toolset"] != self.ctx.plugin_id:
                    raise HostRefusedError("tool identity mismatch")
                handle = self.ctx.register_tool(
                    name=name,
                    toolset=item["toolset"],
                    schema=item["schema"],
                    handler=self._tool(index),
                    default_platforms=item.get("default_platforms", ()),
                )
                if handle is None or handle is False:
                    raise HostRefusedError("tool registration refused")
            elif kind == "hook" and name in HOOKS and HOOKS[name].locality != "l":
                self.ctx.register_hook(name, self._callback(index))
            elif kind == "middleware" and name in {"tool_request", "tool_execution"}:
                self.ctx.register_middleware(name, self._callback(index, around=name == "tool_execution"))
            else:
                raise HostRefusedError("unsupported worker registration")

    def _tool(self, index: int) -> Callable[..., Any]:
        def invoke(args: Frame, **kwargs: Any) -> Any:
            return self.call(index, {"args": args})

        return invoke

    def _callback(self, index: int, *, around: bool = False) -> Callable[..., Any]:
        def invoke(**kwargs: Any) -> Any:
            downstream = kwargs.pop("next_call") if around else None
            return self.call(index, kwargs, downstream)

        return invoke

    def _service(self, msg: Frame) -> None:
        if (
            set(msg) != {"type", "id", "op", "key", "value"}
            or not isinstance(msg["key"], str)
            or not msg["key"]
        ):
            raise ProtocolError("invalid service request")
        self._check()
        from hermes_cli.plugins_loader import _plugin_home_scope

        key, arg = msg["key"], msg["value"]
        methods = {
            "setting": lambda: self.ctx.get_config(key, arg),
            "set_setting": lambda: self.ctx.set_config(key, arg),
            "read_state": lambda: self.ctx.state.get(key, arg),
            "write_state": lambda: self.ctx.state.set(key, arg),
        }
        if msg["op"] not in methods:
            raise ProtocolError("unknown service")
        try:
            with _plugin_home_scope(self._home):
                value = methods[msg["op"]]()
        except Exception:  # health: allow BLE001 -- keep host details local
            self.channel.send({"type": "refused", "id": msg["id"]})
        else:
            self.channel.send({"type": "value", "id": msg["id"], "value": value})

    def call(self, index: int, payload: Frame, downstream: Callable[..., Any] | None = None) -> Any:
        limit = time.monotonic() + self.route.deadline
        if not self._lock.acquire(timeout=self.route.deadline):
            raise TimeoutError("worker saturated")
        try:
            self._check()
            ident = f"{self.generation}:{next(self._counter)}"
            self.channel.sock.settimeout(self.route.deadline)
            self.channel.send({"type": "call", "id": ident, "index": index, "payload": payload})
            result, failure = self._receive(ident, limit, downstream)
        except RemoteError:
            raise
        except BaseException:
            self._closed.set()
            self._dispose()
            raise
        finally:
            self._lock.release()
        if failure is not None:
            raise failure
        return result

    def _receive(
        self, ident: str, limit: float, downstream: Callable[..., Any] | None
    ) -> tuple[Any, Exception | None]:
        failure = None
        for _ in range(64):
            remaining = limit - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("worker deadline")
            self.channel.sock.settimeout(remaining)
            msg = self.channel.recv()
            self._check()
            if msg.get("id") != ident:
                raise ProtocolError("reply mismatch")
            kind = msg.get("type")
            if kind == "service":
                self._service(msg)
            elif kind == "next" and downstream is not None:
                # Time in the host's downstream tool is not worker time.
                start = time.monotonic()
                try:
                    result = downstream(msg["args"])
                    reply = {"type": "value", "id": ident, "value": result}
                except Exception as exc:  # health: allow BLE001 -- rethrow after drain
                    failure = exc
                    reply = {"type": "failed", "id": ident}
                downstream = None
                limit += time.monotonic() - start
                self._check()
                self.channel.send(reply)
            elif kind in ("result", "error"):
                self._audit(msg)
                if kind == "error":
                    if failure is not None:
                        return None, failure
                    raise RemoteError(msg["reason"], msg["category"])
                return msg["value"], None
            else:
                raise ProtocolError("unexpected worker message")
        raise ProtocolError("too many service requests")

    def close(self) -> None:
        self._closed.set()  # Fence outstanding work before waiting on its transport lock.
        if not self._lock.acquire(blocking=False):
            # Never wait for a downstream tool that might itself need the loader lock.
            self._dispose()
            return
        try:
            if self.channel.sock.fileno() == -1:
                return
            try:
                self.channel.sock.settimeout(1)
                self.channel.send({"type": "close"})
                msg = self.channel.recv()
                if msg.get("type") == "closed":
                    self._audit(msg)
            except (OSError, EOFError, ProtocolError):
                _log.debug("SDK worker disconnected during close", exc_info=True)
            finally:
                self._dispose()
        finally:
            self._lock.release()

    def _dispose(self) -> None:
        with self._cleanup_lock:
            with suppress(OSError):
                self.channel.sock.shutdown(socket.SHUT_RDWR)
            self._resources.close()

    def _reap(self) -> None:
        try:
            self.process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=2)

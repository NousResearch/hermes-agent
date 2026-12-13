"""One SDK-only worker per inherited socket (``python -IB -m hermes_sdk._runner FD``).

The parent owns admission, deadlines and process reaping. This is a packaging and
protocol boundary, not a Python sandbox. Only one call may be outstanding.
"""

from __future__ import annotations

import asyncio
from contextlib import ExitStack
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
from typing import Any, Callable, NoReturn, Self, TypeAlias

from .types import (
    ContractViolationError,
    HostRefusedError,
    ProtocolError,
    ServiceUnavailableError,
    StaleGenerationError,
)

VERSION = 1
LIMIT = 262144
Frame: TypeAlias = dict[str, Any]
_CORE = frozenset(
    {
        "agent",
        "hermes_agent",
        "hermes_cli",
        "gateway",
        "tools",
        "providers",
        "tui_gateway",
        "persistence",
        "cron",
        "plugins",
        "run_agent",
        "hermes_state",
        "pm",
        "utils",
        "speech",
        "browser",
        "approval",
        "bots",
        "terminal_backends",
        "session_rules",
        "acp_adapter",
        "cli",
        "model_tools",
        "hermes_constants",
        "hermes_bootstrap",
        "hermes_platform",
    }
)


class _Refused(HostRefusedError):
    """A fixed, public handshake diagnostic (never pass arbitrary exception text)."""


def digest(root: Path) -> str:
    """Hash POSIX relative names and content hashes in sorted order. No external links."""
    if root.is_symlink() or not root.is_dir():
        raise ValueError("plugin root must be a directory")
    hasher = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if "__pycache__" in relative.parts:
            continue
        if path.is_symlink():
            raise ValueError("symlink in plugin artifact")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError("non-file in plugin artifact")
        with path.open("rb") as source:
            content = hashlib.file_digest(source, "sha256").digest()
        hasher.update(relative.as_posix().encode() + b"\0" + content)
    return hasher.hexdigest()


def audit() -> Frame:
    """Fail even if core is merely importable, or a core module is already cached."""
    loaded = {name.partition(".")[0] for name in tuple(sys.modules)}
    if loaded & _CORE or any(
        importlib.util.find_spec(name) is not None for name in _CORE
    ):
        raise _Refused("core is visible in child")
    return {
        "pid": os.getpid(),
        "core": [],
        "packages": sorted(
            dist.metadata["Name"] for dist in importlib.metadata.distributions()
        ),
    }


def _object(pairs: list[tuple[str, Any]]) -> Frame:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ProtocolError("duplicate frame member")
    return result


def _bad_number(value: str) -> NoReturn:
    raise ProtocolError("non-finite number")


def _number(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        _bad_number(value)
    return number


class Channel:
    """Bounded, UTF-8 JSON lines. The channel owns both the reader and the socket."""

    def __init__(self, sock: socket.socket):
        self.sock = sock
        self.stream = sock.makefile("rb")

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        try:
            self.stream.close()
        finally:
            self.sock.close()

    def send(self, frame: Frame) -> None:
        if not isinstance(frame, dict):
            raise ProtocolError("object required")
        try:
            raw = (
                json.dumps(frame, separators=(",", ":"), allow_nan=False).encode()
                + b"\n"
            )
        except (TypeError, ValueError, RecursionError) as exc:
            raise ProtocolError("invalid JSON frame") from exc
        if len(raw) > LIMIT:
            raise ProtocolError("frame too large")
        self.sock.sendall(raw)

    def recv(self) -> Frame:
        line = self.stream.readline(LIMIT + 1)
        if not line:
            raise EOFError("channel closed")
        if len(line) > LIMIT or not line.endswith(b"\n"):
            raise ProtocolError("oversize or truncated frame")
        try:
            frame = json.loads(
                line.decode("utf-8"),
                object_pairs_hook=_object,
                parse_float=_number,
                parse_constant=_bad_number,
            )
        except (ValueError, RecursionError) as exc:
            raise ProtocolError("invalid JSON frame") from exc
        if not isinstance(frame, dict):
            raise ProtocolError("object required")
        return frame


class Context:
    """Worker endpoint; registration never grants a live service request outside a call."""

    def __init__(self, plugin_id: str, wire: Channel):
        self.plugin_id = plugin_id
        self.wire = wire
        self.handlers: list[Callable[..., Any]] = []
        self.items: list[Frame] = []
        self.call_id: int | str | None = None
        self.state = self
        self._cleanup = ExitStack()
        self._sealed = False

    def close(self) -> None:
        self._sealed = True
        self._cleanup.close()

    def on_unload(self, callback: Callable[[], None]) -> None:
        if self._sealed:
            raise HostRefusedError("registration closed")
        self._cleanup.callback(callback)

    def _add(self, handler: Callable[..., Any], **item: Any) -> None:
        if self._sealed or not callable(handler):
            raise HostRefusedError("invalid registration")
        self.handlers.append(handler)
        self.items.append(item)

    def register_tool(
        self,
        *,
        name: str,
        toolset: str,
        schema: Frame,
        handler: Callable[..., Any],
        is_async: bool = False,
        override: bool = False,
        default_platforms: tuple[str, ...] = (),
    ) -> bool:
        if override:
            raise _Refused("tool overrides require native execution")
        options: Frame = {}
        if default_platforms:
            options["default_platforms"] = list(default_platforms)
        self._add(
            handler, kind="tool", name=name, toolset=toolset, schema=schema, **options
        )
        return True

    def register_hook(
        self, name: str, callback: Callable[..., Any], *, hold_stream: bool = False
    ) -> None:
        if hold_stream:
            raise _Refused("held transforms require native execution")
        self._add(callback, kind="hook", name=name)

    def service(self, op: str, key: str, value: Any) -> Any:
        if self.call_id is None:
            raise StaleGenerationError("service request outside a call")
        if not isinstance(key, str) or not key:
            raise ContractViolationError("service key must be a non-empty string")
        self.wire.send(
            dict(id=self.call_id, type="service", op=op, key=key, value=value)
        )
        reply = self.wire.recv()
        if (
            type(reply.get("id")) is not type(self.call_id)
            or reply["id"] != self.call_id
        ):
            raise ProtocolError("service reply mismatch")
        if reply.get("type") in ("refused", "error"):
            raise HostRefusedError("service refused")
        if reply.get("type") != "value" or "value" not in reply:
            raise ProtocolError("invalid service reply")
        return reply["value"]

    def get_config(self, key: str, default: Any = None) -> Any:
        return self.service("setting", key, default)

    def set_config(self, key: str, value: Any) -> None:
        self.service("set_setting", key, value)

    def get(self, key: str, default: Any = None) -> Any:
        return self.service("read_state", key, default)

    def set(self, key: str, value: Any) -> None:
        self.service("write_state", key, value)

    def dispatch(self, msg: Frame) -> Any:
        index = msg.get("index")
        payload = msg.get("payload")
        if msg.get("type") != "call" or type(msg.get("id")) not in (int, str):
            raise ProtocolError("invalid call")
        if (
            type(index) is not int
            or not 0 <= index < len(self.handlers)
            or not isinstance(payload, dict)
        ):
            raise ProtocolError("invalid index or payload")
        self.call_id = msg["id"]
        try:
            result = self.handlers[index](**payload)
            return (
                asyncio.run(_resolve(result)) if inspect.isawaitable(result) else result
            )
        finally:
            self.call_id = None


async def _resolve(value: Any) -> Any:
    return await value


def _load(hello: Frame, ctx: Context) -> None:
    if (
        hello.get("type", "hello") != "hello"
        or type(hello.get("version")) is not int
        or hello["version"] != VERSION
    ):
        raise _Refused("protocol mismatch")
    if not all(
        isinstance(hello.get(key), str) and hello[key]
        for key in ("root", "plugin", "digest")
    ):
        raise _Refused("invalid handshake")
    root = Path(hello["root"])
    if not root.is_absolute() or digest(root) != hello["digest"]:
        raise _Refused("artifact changed")
    audit()
    entry = root / "__init__.py"
    spec = importlib.util.spec_from_file_location("sdk_loaded", entry)
    if spec is None or spec.loader is None or not entry.is_file():
        raise _Refused("missing plugin entry")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.register(ctx)
    ctx._sealed = True
    if digest(root) != hello["digest"]:
        raise _Refused("artifact changed")
    ctx.wire.send(
        dict(
            type="ready",
            version=VERSION,
            items=ctx.items,
            digest=hello["digest"],
            audit=audit(),
        )
    )


def _category(exc: BaseException) -> str:
    if isinstance(exc, ProtocolError):
        return "protocol"
    if isinstance(exc, HostRefusedError):
        return "refused"
    if isinstance(exc, ServiceUnavailableError):
        return "unavailable"
    if isinstance(exc, StaleGenerationError):
        return "stale"
    if isinstance(exc, ContractViolationError):
        return "contract"
    if isinstance(exc, asyncio.CancelledError):
        return "cancelled"
    return "plugin"


def _close(ctx: Context) -> Frame:
    try:
        ctx.close()
    except (
        Exception,  # health: allow BLE001 -- report teardown without a traceback
        asyncio.CancelledError,
    ) as exc:
        return {"category": _category(exc), "reason": type(exc).__name__}
    return {}


def _serve(ctx: Context) -> None:
    while True:
        msg = ctx.wire.recv()
        if msg.get("type") == "close":
            diagnostic = _close(ctx)
            ctx.wire.send(dict(type="closed", audit=audit(), **diagnostic))
            return
        try:
            result = ctx.dispatch(msg)
            ctx.wire.send(
                dict(type="result", id=msg["id"], value=result, audit=audit())
            )
        except (
            Exception,  # health: allow BLE001 -- relay type only, never plugin details
            asyncio.CancelledError,
        ) as exc:
            ctx.wire.send(
                dict(
                    type="error",
                    id=msg.get("id"),
                    reason=type(exc).__name__,
                    category=_category(exc),
                    audit=audit(),
                )
            )


def run(wire: Channel, *, context_cls: type[Context] = Context) -> None:
    hello = wire.recv()
    ctx = context_cls(hello.get("plugin", ""), wire)
    try:
        try:
            _load(hello, ctx)
        except (
            Exception,  # health: allow BLE001 -- classify registration failure without exposing its payload
            asyncio.CancelledError,
        ) as exc:
            reason = str(exc) if isinstance(exc, _Refused) else type(exc).__name__
            wire.send(dict(type="refused", reason=reason, category=_category(exc)))
            return
        _serve(ctx)
    finally:
        _close(ctx)


def main(fd: int, *, context_cls: type[Context] = Context) -> int:
    # Never consume unchecked bytecode from the plugin's excluded __pycache__.
    with (
        Channel(socket.socket(fileno=fd)) as wire,
        TemporaryDirectory(prefix="sdk-bytecode-") as cache,
    ):
        sys.pycache_prefix = cache
        try:
            run(wire, context_cls=context_cls)
        except (EOFError, ConnectionError):
            return 0
        except (ProtocolError, _Refused):
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(int(sys.argv[1])))

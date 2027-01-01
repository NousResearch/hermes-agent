"""Wire format for the plugin host: framed JSON-RPC in both directions plus a value codec.

Either side can call the other while a call is in flight (a host tool handler calling
``ctx.dispatch_tool`` re-enters the parent), so every request is served on its own thread (nested
re-entry can go arbitrarily deep; a bounded pool would deadlock) and every outgoing request made
while serving one names it as ``origin``. The origin is a ContextVar, so it follows the work onto
event-loop tasks and ``to_thread`` hops. The parent uses that to run a
nested request in the caller's contextvars (profile home, secret scope, session) instead of the
reader thread's bare context.

Values cross as JSON. Callables and provider objects travel as references the other side turns
back into proxies; dataclasses become :class:`Record` (dict + attribute access); anything else
becomes an :class:`Opaque` placeholder naming its type, so a plugin that touches a live handle it
cannot have fails with a readable error rather than a pickle surprise. Where a core ABC declares
the type (``SecretSource.fetch -> FetchResult``, ``home_path: Path``), :func:`restore` rebuilds it.
"""

from __future__ import annotations

import base64
import contextvars
import dataclasses
import enum
import functools
import importlib
import inspect
import io
import itertools
import json
import logging
import threading
import types
import typing
from collections import abc
from concurrent.futures import Future
from pathlib import PurePath
from typing import IO, Any, Callable, Dict, Optional

logger = logging.getLogger("hermes_cli.plugins")

PROTOCOL_VERSION = 1


class PluginHostError(RuntimeError):
    """The host (or the parent) raised while serving a request; ``type_name`` is the remote class."""

    def __init__(self, type_name: str, message: str):
        super().__init__(f"{type_name}: {message}" if type_name else message)
        self.type_name = type_name
        self.remote_message = message


class PluginHostUnavailable(RuntimeError):
    """The channel is closed: the host process exited or was never started."""


class PluginHostUnsupported(RuntimeError):
    """A ctx method that cannot cross the plugin-host boundary."""


_REMOTE_EXCEPTIONS: dict[str, type[BaseException]] = {
    cls.__name__: cls for cls in (ValueError, TypeError, KeyError, FileNotFoundError, PermissionError,
                                  NotImplementedError, TimeoutError, LookupError, RuntimeError)
}
_REMOTE_EXCEPTIONS["PluginHostUnsupported"] = PluginHostUnsupported


class HostCallableReleased(LookupError):
    """A hosted provider called a host-side callable whose receiver is gone (the per-turn agent was
    collected, or the ref id is unknown). Registered below so it crosses as itself: the child side
    no-ops exactly this and lets every other error through."""


_REMOTE_EXCEPTIONS["HostCallableReleased"] = HostCallableReleased


# Hermes exceptions a plugin catches by class across the host boundary, carrying their ``reason``:
# imported when one arrives (this module imports nothing from hermes_cli). Each takes
# ``(message, reason=...)``. A plugin's own class of the same name is not one of these.
_REASONED_EXCEPTIONS = {"PluginClientRequestError": ("hermes_cli.plugin_rpc", "PluginClientRequestError"),
                        "OAuthError": ("hermes_sdk.services", "OAuthError"),
                        "HttpError": ("hermes_sdk.services", "HttpError")}

# ``terminal_tool`` turns this one into a degraded result, subclasses included. Takes ``(reason, *, retry_hint)``.
_CONNECTION_ERROR = ("terminal_backends.environment", "EnvironmentConnectionError")
# A plugin catches this one by class too. It builds its message from the secret's name, so it takes no reason.
_UNSCOPED_SECRET = ("agent.secret_scope", "UnscopedSecretError")
# The credential pool reads these from what ``refresh_credential`` raises: a dead login is signed out, not retried.
_AUTH_ERROR = ("hermes_cli.auth_constants", "AuthError")
_AUTH_ERROR_FIELDS = ("provider", "code", "relogin_required", "retry_after", "retryable")


def error_payload(exc: BaseException) -> dict[str, Any]:
    """The wire form of ``exc``: its class name, plus the nearest class in ``_REMOTE_EXCEPTIONS``
    (so a ``json.JSONDecodeError`` is still caught by ``except ValueError`` on the other side).
    ``RuntimeError`` is never a base: ``PluginHostError`` already is one and keeps the class name."""
    payload: dict[str, Any] = {"type": type(exc).__name__, "message": str(exc)}
    reasoned = _REASONED_EXCEPTIONS.get(payload["type"])
    if reasoned in {(c.__module__, c.__name__) for c in type(exc).__mro__}:
        payload["module"] = reasoned[0]
        payload["reason"] = str(getattr(exc, "reason", "") or "")
    elif _CONNECTION_ERROR in {(c.__module__, c.__name__) for c in type(exc).__mro__}:
        payload.update(module=_CONNECTION_ERROR[0], reason=str(getattr(exc, "reason", exc)),
                       retry_hint=str(getattr(exc, "retry_hint", "")))
    if _UNSCOPED_SECRET in {(c.__module__, c.__name__) for c in type(exc).__mro__}:
        payload.update(module=_UNSCOPED_SECRET[0], secret_name=str(getattr(exc, "secret_name", "") or ""),
                       developer_detail=str(getattr(exc, "developer_detail", "") or ""))
    if _AUTH_ERROR in {(c.__module__, c.__name__) for c in type(exc).__mro__}:
        payload.update(module=_AUTH_ERROR[0], fields={name: encode(getattr(exc, name, None)) for name in _AUTH_ERROR_FIELDS})
    base = next((c.__name__ for c in type(exc).__mro__
                 if c.__name__ in _REMOTE_EXCEPTIONS and c is not RuntimeError), None)
    if base and base != payload["type"]:
        payload["base"] = base
    return payload


def raise_remote(error: dict[str, Any]) -> None:
    """Re-raise a remote error as the builtin type plugins commonly catch; a subclass of one comes
    back as that base, its own class name kept in the message."""
    type_name = str(error.get("type") or "")
    message = str(error.get("message") or "")
    if error.get("module") == _CONNECTION_ERROR[0]:
        connection_error = getattr(importlib.import_module(_CONNECTION_ERROR[0]), _CONNECTION_ERROR[1])
        raise connection_error(str(error.get("reason") or message), retry_hint=str(error.get("retry_hint") or ""))
    module, attr = _REASONED_EXCEPTIONS.get(type_name, ("", ""))
    if module and error.get("module") == module:
        raise getattr(importlib.import_module(module), attr)(message, reason=str(error.get("reason") or "failed"))
    if error.get("module") == _UNSCOPED_SECRET[0]:
        from agent.secret_scope import UnscopedSecretError
        raise UnscopedSecretError(str(error.get("secret_name") or ""), str(error.get("developer_detail") or ""))
    if error.get("module") == _AUTH_ERROR[0]:
        raise getattr(importlib.import_module(_AUTH_ERROR[0]), _AUTH_ERROR[1])(message, **error["fields"])
    cls = _REMOTE_EXCEPTIONS.get(type_name)
    if cls is not None:
        raise cls(message)
    base = _REMOTE_EXCEPTIONS.get(str(error.get("base") or ""))
    if base is not None:
        raise base(f"{type_name}: {message}" if type_name else message)
    raise PluginHostError(type_name, message)


class Record(dict):
    """A dataclass that crossed the boundary: item AND attribute access, like the original fields."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None


class Opaque:
    """Placeholder for a live object the other process owns (a gateway runner, an SDK client)."""

    def __init__(self, type_name: str, text: str = ""):
        self.type_name, self.text = type_name, text

    def __getattr__(self, name: str) -> Any:
        raise AttributeError(f"{self.type_name!r} is a live object in the Hermes process and is not "
                             f"available inside the plugin host (attribute {name!r})")

    def __bool__(self) -> bool:
        return True

    def __repr__(self) -> str:
        return f"<opaque {self.type_name}>"


# The keys decode() reads as a tag, and the wrapper that marks a plain dict carrying one of them.
_PLAIN_DICT = "__dict__"
_WIRE_TAGS = frozenset({"__record__", "__bytes__", "__opaque__", "__callable__", "__object__", "__handle__",
                        _PLAIN_DICT})


# A value that contains itself stops here. An SDK event may nest 64 levels in one field
# (``hermes_sdk.projection.MAX_DEPTH``), and the argument list, record and field map around it add a few more.
_MAX_DEPTH = 80


def encode(value: Any, refs: Optional[Callable[[Any], Optional[dict]]] = None, _depth: int = 0) -> Any:
    """JSON-safe form of ``value``; ``refs`` may turn callables/objects into reference dicts."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if _depth > _MAX_DEPTH:
        return {"__opaque__": type(value).__name__, "repr": "<too deep>"}
    if isinstance(value, enum.Enum):
        return encode(value.value, refs, _depth + 1)
    if isinstance(value, PurePath):
        return str(value)
    if isinstance(value, (bytes, bytearray)):
        return {"__bytes__": base64.b64encode(bytes(value)).decode("ascii")}
    if isinstance(value, (dict, types.MappingProxyType)):  # a read-only mapping is plain data too
        plain = {str(k): encode(v, refs, _depth + 1) for k, v in value.items()}
        # A dict that happens to carry a tag key ({"__record__": ...} in a plugin's JSON) is data, not a
        # tag: wrapped, so decode() hands it back as the same dict instead of a Record or a proxy.
        return {_PLAIN_DICT: plain} if _WIRE_TAGS.intersection(plain) else plain
    if isinstance(value, (list, tuple, set, frozenset)):
        return [encode(v, refs, _depth + 1) for v in value]
    if isinstance(value, Opaque):
        return {"__opaque__": value.type_name, "repr": value.text}
    if refs is not None:
        ref = refs(value)
        if ref is not None:
            return ref
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = {f.name: getattr(value, f.name, None) for f in dataclasses.fields(value)}
        return {"__record__": type(value).__name__, "fields": encode(fields, refs, _depth + 1)}
    dump = getattr(value, "model_dump", None)  # pydantic models
    if callable(dump) and not isinstance(value, type):
        try:
            data = dump()
            if isinstance(data, (dict, types.MappingProxyType)):
                return {"__record__": type(value).__name__, "fields": encode(data, refs, _depth + 1)}
            if data is None or isinstance(data, (list, tuple, str, int, float, bool)):
                return encode(data, refs, _depth + 1)
        except Exception:
            pass
    try:
        text = repr(value)[:200]
    except Exception:
        text = ""
    return {"__opaque__": type(value).__name__, "repr": text}


def decode(value: Any, resolve: Optional[Callable[[dict], Any]] = None) -> Any:
    """Inverse of :func:`encode`; ``resolve`` turns ``__callable__``/``__object__`` refs into proxies."""
    if isinstance(value, list):
        return [decode(v, resolve) for v in value]
    if not isinstance(value, dict):
        return value
    if set(value) == {_PLAIN_DICT} and isinstance(value[_PLAIN_DICT], dict):
        return {k: decode(v, resolve) for k, v in value[_PLAIN_DICT].items()}
    if "__record__" in value:
        fields = decode(value.get("fields"), resolve)
        return Record(fields) if isinstance(fields, dict) else fields
    if "__bytes__" in value:
        return base64.b64decode(value["__bytes__"])
    if "__opaque__" in value:
        return Opaque(str(value["__opaque__"]), str(value.get("repr") or ""))
    if ("__callable__" in value or "__object__" in value or "__handle__" in value) and resolve is not None:
        return resolve(value)
    return {k: decode(v, resolve) for k, v in value.items()}


def restore(value: Any, hint: Any) -> Any:
    """``value`` as decoded, rebuilt as the type ``hint`` declares: JSON carries dicts, lists and
    scalars, so a ``FetchResult`` arrives as a :class:`Record`, a ``Path`` as ``str``, an enum as its
    value, a ``frozenset`` as a list. A value that does not fit stays as decoded, so the consumer's
    own type check still names it."""
    if value is None or hint is None or hint is Any:
        return value
    origin = typing.get_origin(hint)
    if origin in (typing.Union, types.UnionType):
        arms = [arm for arm in typing.get_args(hint) if arm is not type(None)]
        if len(arms) > 1 and isinstance(value, Record):
            # The record lost its class name on the wire; its field names pick the one matching arm.
            arms = [arm for arm in arms if isinstance(arm, type) and dataclasses.is_dataclass(arm)
                    and {f.name for f in dataclasses.fields(arm)} == set(value)]
        return restore(value, arms[0]) if len(arms) == 1 else value
    if origin is not None:
        return _restore_container(value, origin, typing.get_args(hint))
    if isinstance(value, Record):
        from agent.memory_provider import MemoryStore, SessionMemory

        if hint is MemoryStore:
            hint = SessionMemory
    if not isinstance(hint, type):
        return value
    try:
        if isinstance(value, hint):
            return value
        if dataclasses.is_dataclass(hint) and isinstance(value, Record):
            hints = typing.get_type_hints(hint)
            return hint(**{f.name: restore(value[f.name], hints.get(f.name))
                           for f in dataclasses.fields(hint) if f.init and f.name in value})
        if issubclass(hint, (enum.Enum, PurePath)):
            return hint(value)
    except (TypeError, ValueError, NameError):
        pass
    return value


_SEQUENCES: dict[Any, type] = {list: list, tuple: tuple, set: set, frozenset: frozenset,
                               abc.Sequence: list, abc.Set: frozenset, abc.Iterable: list}


def _restore_container(value: Any, origin: Any, args: tuple) -> Any:
    if origin in (dict, abc.Mapping) and isinstance(value, dict):
        key_hint, item_hint = args if len(args) == 2 else (None, None)
        return {restore(k, key_hint): restore(v, item_hint) for k, v in value.items()}
    kind = _SEQUENCES.get(origin)
    if kind is None or not isinstance(value, list):
        return value
    if kind is tuple and args and args[-1] is not Ellipsis:  # tuple[str, str]: one hint per slot
        return tuple(restore(v, a) for v, a in zip(value, args)) if len(args) == len(value) else tuple(value)
    return kind(restore(v, args[0] if args else None) for v in value)


def declared_member(cls: type, name: str) -> Optional[Callable[..., Any]]:
    """The function ``cls`` declares for method or property ``name`` (its annotations are the contract)."""
    raw = inspect.getattr_static(cls, name, None)
    if isinstance(raw, property):
        raw = raw.fget
    return raw if inspect.isfunction(raw) else None


@functools.lru_cache(maxsize=512)
def declared_return(cls: type, name: str) -> Any:
    """Return type ``cls`` declares for method/property ``name``; None when undeclared or unresolvable."""
    fn = declared_member(cls, name)
    try:
        return typing.get_type_hints(fn).get("return") if fn is not None else None
    except (NameError, TypeError, AttributeError):
        return None


def restore_arguments(fn: Optional[Callable[..., Any]], args: list, kwargs: dict,
                      override: Optional[Callable[..., Any]] = None) -> tuple[list, dict]:
    """``args``/``kwargs`` for a call to the unbound method ``fn``, each rebuilt as its declared
    parameter type. Positional stays positional and keyword stays keyword: the plugin's override may
    take ``**kwargs`` where the ABC names the parameter. A keyword the ABC does not name (an optional
    parameter the override adds) is rebuilt as the ``override``'s annotation declares."""
    if fn is None:
        return args, kwargs
    try:
        hints = typing.get_type_hints(fn)
        params = list(inspect.signature(fn).parameters.values())[1:]  # drop ``self``
    except (NameError, TypeError, ValueError, AttributeError):
        return args, kwargs
    by_position = [p.name for p in params
                   if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    restored = [restore(value, hints.get(name)) for value, name in zip(args, by_position)]
    restored += list(args[len(restored):])
    by_name = {p.name for p in params
               if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)}
    extra: dict[str, Any] = {}
    if override is not None and set(kwargs) - by_name:
        try:
            extra = typing.get_type_hints(override)
        except (NameError, TypeError, AttributeError):
            pass
    return restored, {k: restore(v, hints.get(k) if k in by_name else extra.get(k)) for k, v in kwargs.items()}


def restore_callback_arguments(fn: Callable[..., Any], args: list, kwargs: dict) -> tuple[list, dict]:
    """``args``/``kwargs`` for a call to the already-bound callback ``fn``, each rebuilt as its
    declared parameter type (an ``AgentNotice`` crosses as a ``Record`` and comes back as the real
    dataclass). Unlike :func:`restore_arguments` there is no ``self`` to drop."""
    try:
        hints = typing.get_type_hints(fn)
        params = list(inspect.signature(fn).parameters.values())
    except (NameError, TypeError, ValueError, AttributeError):
        return args, kwargs
    by_position = [p.name for p in params
                   if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    restored = [restore(value, hints.get(name)) for value, name in zip(args, by_position)]
    restored += list(args[len(restored):])
    by_name = {p.name for p in params
               if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)}
    return restored, {k: restore(v, hints.get(k)) if k in by_name else v for k, v in kwargs.items()}


def is_async_callable(fn: Any) -> bool:
    target = getattr(fn, "__func__", fn)
    return inspect.iscoroutinefunction(target) or inspect.iscoroutinefunction(getattr(fn, "__call__", None))  # noqa: B004 -- __call__ feeds iscoroutinefunction (async instances), not a callability test


def describe_signature(fn: Any) -> Optional[list]:
    """``[[name, kind, has_default], ...]`` so the peer's proxy presents the same parameters (hook
    dispatch passes only the kwargs a callback declares)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return None
    return [[p.name, int(p.kind), p.default is not inspect.Parameter.empty] for p in sig.parameters.values()]


def signature_from(spec: Optional[list]):
    if not spec:
        return None
    try:
        return inspect.Signature([
            inspect.Parameter(name, inspect._ParameterKind(kind),
                              default=None if has_default else inspect.Parameter.empty)
            for name, kind, has_default in spec
        ])
    except (TypeError, ValueError):
        return None


_SERVING: contextvars.ContextVar[Optional[int]] = contextvars.ContextVar("plugin_host_serving", default=None)


def serving_request() -> Optional[int]:
    """The peer request this code is running for (the ``origin`` of any call it makes), if any."""
    return _SERVING.get()


def bind_serving_request(request_id: Optional[int]) -> None:
    """Mark the current context (an event-loop task) as working for peer request ``request_id``."""
    _SERVING.set(request_id)


class Channel:
    """Bidirectional request/response over a pair of byte streams (one JSON document per line)."""

    def __init__(self, reader: IO[bytes], writer: IO[bytes],
                 handler: Callable[[str, dict[str, Any], Optional[int]], Any], *, name: str,
                 on_close: Optional[Callable[[str], None]] = None,
                 context_for_origin: Optional[Callable[[Optional[int]], contextvars.Context]] = None):
        self._reader, self._writer = reader, writer
        self._handler, self._name, self._on_close = handler, name, on_close
        self._context_for_origin = context_for_origin
        self._write_lock = threading.Lock()
        self._ids = itertools.count(1)
        self._pending: dict[int, Future] = {}
        self._pending_lock = threading.Lock()
        self._contexts: dict[int, contextvars.Context] = {}
        self._threads: dict[int, int] = {}  # the thread that sent each in-flight request
        self._closed_reason: Optional[str] = None
        self._thread = threading.Thread(target=self._read_loop, name=f"{name}-reader", daemon=True)

    def start(self) -> Channel:
        self._thread.start()
        return self

    @property
    def closed_reason(self) -> Optional[str]:
        return self._closed_reason

    def context_of(self, request_id: Optional[int]) -> Optional[contextvars.Context]:
        """Caller context recorded when THIS side sent ``request_id`` (still in flight)."""
        return self._contexts.get(request_id) if request_id is not None else None

    def thread_of(self, request_id: Optional[int]) -> Optional[int]:
        """The thread that sent ``request_id`` (still in flight), blocked until it is answered."""
        return self._threads.get(request_id) if request_id is not None else None

    def request(self, method: str, params: dict[str, Any], *, timeout: Optional[float] = None) -> Any:
        if self._closed_reason is not None:
            raise PluginHostUnavailable(self._closed_reason)
        request_id = next(self._ids)
        future: Future = Future()
        with self._pending_lock:
            self._pending[request_id] = future
        self._contexts[request_id] = contextvars.copy_context()
        self._threads[request_id] = threading.get_ident()
        message = {"id": request_id, "method": method, "params": params,
                   "origin": _SERVING.get()}
        try:
            self._send(message)
            return future.result(timeout=timeout)
        finally:
            with self._pending_lock:
                self._pending.pop(request_id, None)
            self._contexts.pop(request_id, None)
            self._threads.pop(request_id, None)

    def notify(self, method: str) -> None:
        """Tell the peer something about the request being served here. No reply is sent."""
        self._send({"method": method, "params": {}, "origin": _SERVING.get()})

    def _send(self, message: dict[str, Any]) -> None:
        data = (json.dumps(message, separators=(",", ":"), allow_nan=True) + "\n").encode("utf-8")
        with self._write_lock:
            if self._closed_reason is not None:
                raise PluginHostUnavailable(self._closed_reason)
            try:
                self._writer.write(data)
                self._writer.flush()
            except (BrokenPipeError, OSError, ValueError) as exc:
                self._close(f"{self._name} channel write failed: {exc}")
                raise PluginHostUnavailable(self._closed_reason or str(exc)) from exc

    def _read_loop(self) -> None:
        reason = f"{self._name} channel closed"
        try:
            # Raw subprocess pipes otherwise make one read syscall per byte of JSON.
            # Keep the buffer local: close() must close the raw pipe without waiting
            # for a blocked readline's lock before the host can be killed.
            reader = self._reader
            if isinstance(reader, io.FileIO):
                reader = io.BufferedReader(reader, buffer_size=64 * 1024)
            for line in iter(reader.readline, b""):
                if not line.strip():
                    continue
                try:
                    message = json.loads(line)
                except ValueError:
                    logger.warning("%s: dropped a malformed frame: %.200r", self._name, line)
                    continue
                if "method" in message:
                    threading.Thread(target=self._serve, args=(message,), daemon=True,
                                     name=f"{self._name}-rpc").start()
                    continue
                with self._pending_lock:
                    future = self._pending.get(message.get("id"))
                if future is not None and not future.done():
                    future.set_result(message)
        except (OSError, ValueError) as exc:
            reason = f"{self._name} channel read failed: {exc}"
        self._close(reason)

    def _serve(self, message: dict[str, Any]) -> None:
        request_id = message.get("id")
        origin = message.get("origin")
        context = self._context_for_origin(origin) if self._context_for_origin else None

        def run() -> dict[str, Any]:
            token = _SERVING.set(request_id)
            try:
                result = self._handler(str(message.get("method")), message.get("params") or {}, origin)
                return {"id": request_id, "result": result}
            except BaseException as exc:  # a plugin may raise anything, SystemExit included
                if not isinstance(exc, Exception):
                    logger.warning("%s: request %s raised %s", self._name, message.get("method"),
                                   type(exc).__name__)
                return {"id": request_id, "error": error_payload(exc)}
            finally:
                _SERVING.reset(token)

        reply = (context or contextvars.copy_context()).run(run)
        if request_id is None:
            return
        try:
            self._send(reply)
        except PluginHostUnavailable:
            pass
        except (TypeError, ValueError) as exc:  # unserializable result slipped past encode()
            self._send({"id": request_id, "error": {"type": "TypeError", "message": str(exc)}})

    def result_of(self, reply: dict[str, Any]) -> Any:
        if "error" in reply:
            raise_remote(reply["error"])
        return reply.get("result")

    def call(self, method: str, params: dict[str, Any], *, timeout: Optional[float] = None) -> Any:
        return self.result_of(self.request(method, params, timeout=timeout))

    def _close(self, reason: str) -> None:
        with self._pending_lock:
            if self._closed_reason is not None:
                return
            self._closed_reason = reason
            pending = list(self._pending.values())
        for future in pending:
            if not future.done():
                future.set_exception(PluginHostUnavailable(reason))
        if self._on_close is not None:
            try:
                self._on_close(reason)
            except Exception:
                logger.debug("%s: on_close raised", self._name, exc_info=True)

    def close(self, reason: str = "closed") -> None:
        self._close(reason)
        for stream in (self._writer, self._reader):
            try:
                stream.close()
            except OSError:
                pass

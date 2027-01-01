"""The plugin host process: imports third-party plugins and serves their callbacks to Hermes.

Started by :class:`hermes_cli.plugin_host.PluginHost` as ``python -m hermes_cli.plugin_host_child``
(optionally under ``plugins.host.launcher``, e.g. a sandbox runner) with the profile's environment.
Plugins get a :class:`RemotePluginContext` that looks like ``PluginContext``: registrations and
queries are forwarded to Hermes, callables and provider objects stay here and are invoked by
reference. Nothing in this module is imported by the Hermes process itself.

stdin/stdout carry the protocol, so the real file descriptors are duplicated for the channel and
fd 0/1 are pointed at /dev/null and stderr before any plugin code runs: a stray ``print()`` in a
plugin lands in the host log instead of corrupting the wire.
"""

from __future__ import annotations

# Spawned as a bare ``sys.executable -P -m``: in a PM install that interpreter carries no dependencies
# until hermes_bootstrap selects the committed environment, so it must be the first import.
try:
    import hermes_bootstrap
except ModuleNotFoundError as exc:
    if exc.name != "hermes_bootstrap" and not "hermes_bootstrap".startswith(f"{exc.name}."):
        raise

import asyncio
import contextvars
import functools
import importlib
import importlib.metadata
import importlib.util
import inspect
import itertools
import logging
import os
import signal
import sys
import threading
import types
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

if TYPE_CHECKING:
    from cron.execution_identity import CronExecution
    from hermes_cli.plugin_events import PluginInventory, SubagentEvent
    from hermes_cli.plugin_sdk.services import ModelHost
    from hermes_sdk import Services

from hermes_cli.middleware import SdkMiddleware
from hermes_cli.plugin_sdk import (declared_computer_use, declared_engine, legacy_entry, memory_registration,
                                   publish_profiles, registration)
from hermes_cli.plugin_host_wire import (
    Channel, HostCallableReleased, Opaque, PROTOCOL_VERSION, PluginHostUnsupported, Record, bind_serving_request,
    declared_member, declared_return, decode, describe_signature, encode, is_async_callable, restore, restore_arguments,
    serving_request,
)
from hermes_cli.plugin_sdk.delivery import on_event_delivered
from hermes_cli.plugins_manifest import PluginManifest
from hermes_cli.skill_catalog.provider import SkillCatalogProvider
from hermes_cli.skill_catalog.validation import CatalogError

logger = logging.getLogger("hermes_cli.plugin_host_child")

_ENTRY_POINTS_GROUP = "hermes_agent.plugins"

# A timed-out parent stops waiting, not the callback running in this process.
_catalog_calls = threading.BoundedSemaphore(4)

# The plugin whose code this request runs (its ``plugin_key``) and the load it runs in: bound per incoming
# request, so it follows that code onto the host loop's tasks; a thread the plugin starts itself has none.
_EXECUTING_PLUGIN: contextvars.ContextVar[tuple[str, Optional[int]]] = contextvars.ContextVar(
    "plugin_host_executing", default=("", None))


class RemoteRegistration:
    """Child-side twin of ``PluginRegistration``: ``dispose()`` releases the Hermes-side entry."""

    def __init__(self, runtime: HostRuntime, handle_id: int, kind: str, key: str):
        self._runtime, self._id, self.kind, self.key = runtime, handle_id, kind, key
        self._disposed = False

    @property
    def active(self) -> bool:
        return not self._disposed

    def dispose(self) -> None:
        if self._disposed:
            return
        self._disposed = True
        self._runtime.channel.call("dispose", {"handle": self._id})


class RemoteFacade:
    """``ctx.state`` / ``ctx.llm`` / ...: every method call runs on the Hermes-side facade."""

    def __init__(self, runtime: HostRuntime, plugin_key: str, load: Optional[int], name: str):
        self._runtime, self._plugin_key, self._load, self._name = runtime, plugin_key, load, name
        self._methods: dict[str, bool] = {}  # method name -> is a coroutine function in Hermes

    def __getattr__(self, attr: str) -> Any:
        if attr.startswith("_"):
            raise AttributeError(attr)
        if attr not in self._methods:
            value = self._runtime.facade_call(self._plugin_key, self._load, self._name, attr, _probe=True)
            if not (isinstance(value, dict) and value.get("__method__")):
                return value  # a plain attribute (``ctx.state.data_dir``): read fresh every time
            self._methods[attr] = bool(value.get("async"))
        call = functools.partial(self._runtime.facade_call, self._plugin_key, self._load, self._name, attr)
        if not self._methods[attr]:
            return call

        async def remote(*args: Any, **kwargs: Any) -> Any:  # ``await ctx.llm.acomplete(...)``
            return await asyncio.to_thread(call, *args, **kwargs)

        remote.__name__ = attr
        return remote


class RemotePluginContext:
    """What ``register(ctx)`` receives inside the host. Mirrors ``PluginContext``'s public surface as
    announced by Hermes at load, so ``hasattr(ctx, "register_x")`` answers the same as in-process."""

    def __init__(self, runtime: HostRuntime, plugin_key: str, info: dict[str, Any]):
        self._runtime, self._plugin_key = runtime, plugin_key
        self._load = info.get("load")
        self._methods = set(info.get("ctx_methods") or ())
        self._facades: dict[str, RemoteFacade] = {}
        self.manifest = types.SimpleNamespace(**(info.get("manifest") or {}))
        self.plugin_id = info.get("plugin_id") or plugin_key
        self.profile_name = info.get("profile_name")

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        from hermes_cli.plugin_isolation import (
            HOST_REMOTE_FACADES, HOST_SKIPPED_CTX_METHODS, HOST_UNSUPPORTED_CTX_METHODS,
        )
        if name in HOST_UNSUPPORTED_CTX_METHODS:
            def unsupported(*_args: Any, **_kwargs: Any) -> Any:
                raise PluginHostUnsupported(
                    f"ctx.{name}() cannot run in the plugin host: {HOST_UNSUPPORTED_CTX_METHODS[name]}; "
                    "the plugin loads only with plugins.isolation: in_process")
            return unsupported
        if name in HOST_SKIPPED_CTX_METHODS:
            def skipped(*_args: Any, **_kwargs: Any) -> None:
                logger.warning("Plugin '%s': ctx.%s() is skipped in the plugin host (%s)",
                               self.manifest.name, name, HOST_SKIPPED_CTX_METHODS[name])
            return skipped
        if name in HOST_REMOTE_FACADES:
            return self._facades.setdefault(name, RemoteFacade(self._runtime, self._plugin_key, self._load, name))
        if name not in self._methods:
            raise AttributeError(f"'PluginContext' object has no attribute {name!r}")
        return functools.partial(self._runtime.ctx_call, self._plugin_key, self._load, name)

    @property
    def _load_abandoned(self) -> bool:
        """This load timed out, or was unloaded or replaced, while the host was still running it."""
        return (self._runtime.loads.get(self._plugin_key) != self._load
                or (self._plugin_key, self._load) in self._runtime.abandoned_loads)

    def on_unload(self, callback: Callable[[], Any]) -> None:
        if not callable(callback):
            raise TypeError("on_unload() callback must be callable")
        # Unlike forwarded registrations, these never pass through the parent's load check.
        with self._runtime._lock:
            if self._runtime.loads.get(self._plugin_key) == self._load:
                self._runtime.unload_callbacks.setdefault(self._plugin_key, []).append(callback)

    def on_released(self, callback: Callable[[], Any]) -> None:
        """Run *callback* once this load is unloaded and Hermes holds none of its objects any more."""
        with self._runtime._lock:
            if self._runtime.loads.get(self._plugin_key) == self._load:
                self._runtime.release_callbacks.setdefault(self._plugin_key, []).append(callback)

    def current_cron_execution(self) -> CronExecution | None:
        from cron.execution_identity import CronExecution
        return restore(self._runtime.ctx_call(self._plugin_key, self._load, "current_cron_execution"), CronExecution)

    def inventory(self) -> PluginInventory:
        from hermes_cli.plugin_events import PluginInventory
        value = self._runtime.ctx_call(self._plugin_key, self._load, "inventory")
        if value is None:
            raise RuntimeError("The plugin is no longer loaded")
        return restore(value, PluginInventory)

    def register_subagent_observer(self, callback: Callable[[SubagentEvent], None]) -> None:
        from hermes_cli.plugin_events import SubagentEvent

        def receive(event: object) -> None:
            callback(restore(event, SubagentEvent))

        self._runtime.ctx_call(self._plugin_key, self._load, "register_subagent_observer", receive)

    def request_approval(self, action: str, reason: str, *, rule_key: str = "") -> bool:
        # Hermes cannot see this host's event loop, so the check on it runs here.
        from hermes_cli.plugin_choices import refuses_event_loop
        return not refuses_event_loop("request_approval") and self._runtime.ctx_call(
            self._plugin_key, self._load, "request_approval", action, reason, rule_key=rule_key) is True

    def cron_delivery_platforms(self, job_id: Optional[str] = None) -> Optional[tuple[str, ...]]:
        result = self._runtime.ctx_call(self._plugin_key, self._load, "cron_delivery_platforms", job_id)
        return None if result is None else tuple(result)

    def webhook_delivery_platforms(self) -> Optional[tuple[str, ...]]:
        result = self._runtime.ctx_call(self._plugin_key, self._load, "webhook_delivery_platforms")
        return None if result is None else tuple(result)

    def register_locale(self, lang: str, source: Any, **kwargs: Any) -> Any:
        # A path names a file of this host's. It is read here, under the host's launcher, and only
        # the catalog crosses: Hermes opens no file a plugin points at.
        from agent.i18n_layers import load_locale_source
        return self._runtime.ctx_call(self._plugin_key, self._load, "register_locale", lang,
                                      load_locale_source(source), **kwargs)

    def register_locale_dir(self, path: Any, *, metadata: Optional[dict] = None) -> list:
        """``PluginContext.register_locale_dir``, with the directory scanned and read in this host."""
        from agent.i18n_layers import scan_locale_dir
        handles = []
        for lang_id, surface, file in scan_locale_dir(Path(path)):
            meta = dict((metadata or {}).get(lang_id) or {})
            try:
                handles.append(RemotePluginContext.register_locale(
                    self, lang_id, file, surface=surface, endonym=meta.get("endonym"),
                    rtl=bool(meta.get("rtl", False))))
            except Exception as exc:  # health: allow BLE001 -- one broken file never disables the pack, as in-process
                logger.warning("Plugin '%s' locale file %s skipped: %s", self.manifest.name, file, exc)
        return handles

    def spawn_task(self, coro: Any, *, name: Optional[str] = None) -> Any:
        return self._runtime.spawn(coro, name=name)


@dataclass
class _ApiRevision:
    revision: str
    app: Any
    modules: dict


@dataclass
class _ApiCache:
    # A validation can finish after its caller timed out. Only a request or the committed remount promotes it.
    lock: threading.Lock = field(default_factory=threading.Lock)
    active: Optional[_ApiRevision] = None
    previous: Optional[_ApiRevision] = None
    candidate: Optional[_ApiRevision] = None


def _take_api_modules(params: dict) -> dict:
    from hermes_cli.web_server_plugin_remount import api_module_names
    names = api_module_names(str(params["plugin"]), params["dashboard_dir"])
    return {name: sys.modules.pop(name) for name in names if name in sys.modules}


def _on_disk(params: dict, revision: str) -> bool:
    from hermes_cli.plugins_revision import source_digest
    return source_digest(params["dashboard_dir"]) == revision


class HostRuntime:
    """Reference tables, the asyncio loop for async plugin code, and the request handler."""

    def __init__(self, reader, writer):
        self.refs: dict[int, Any] = {}
        self.owners: dict[int, tuple[str, Optional[int]]] = {}  # ref -> (plugin_key, load) that handed it out
        self._ids = itertools.count(1)
        self._lock = threading.Lock()
        self.unload_callbacks: dict[str, list[Callable[[], Any]]] = {}
        self.release_callbacks: dict[str, list[Callable[[], Any]]] = {}
        # Unloaded loads Hermes still holds an object of, with what ends them once it lets go of the last one.
        self.retired: dict[tuple[str, Optional[int]], list[Callable[[], Any]]] = {}
        # Callables of unloaded loads that a forced reload still delivers, until it ends (``op_drop_stopped``), and
        # the packages they may import from when they run, as loaded then.
        self.kept: set[int] = set()
        self.kept_modules: dict[str, Any] = {}
        self.modules: dict[str, str] = {}
        self.loads: dict[str, Optional[int]] = {}  # plugin_key -> its current load, as Hermes numbered it
        self.abandoned_loads: set[tuple[str, Optional[int]]] = set()  # loads Hermes stopped waiting for
        self.asgi_apps: dict[str, _ApiCache] = {}
        self.profiles: dict[tuple[str, str], dict[str, Any]] = {}
        self._profile_lock = threading.Lock()
        self._profile_readers: dict[int, Callable[[str], str | None]] = {}
        self._profile_facts: dict[int, dict[str, Callable[..., Any]]] = {}
        self.instance_modules: dict[str, tuple[Path, str, Any]] = {}
        self._instance_gates: dict[str, threading.Lock] = {}
        self._instance_refs: dict[int, str] = {}
        self._instance_namespace_seq = itertools.count(1)
        self.stopped = threading.Event()
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, name="plugin-host-loop", daemon=True).start()
        self.channel = Channel(reader, writer, self.handle, name="plugin-host",
                               on_close=lambda _reason: self.stopped.set())

    # -- references -----------------------------------------------------------------------------
    def _remember(self, owner: tuple[str, Optional[int]], value: Any) -> int:
        with self._lock:
            ref = next(self._ids)
            self.refs[ref] = value
            self.owners[ref] = owner
        return ref

    def ref_for(self, owner: tuple[str, Optional[int]], value: Any, *, allow_objects: bool) -> Optional[dict]:
        if isinstance(value, type):
            return None
        if isinstance(value, SdkMiddleware):
            return {"__callable__": self._remember(owner, value.apply), "sdk_middleware": value.kind}
        if callable(value) and not (allow_objects and _is_provider_object(value)):
            return {"__callable__": self._remember(owner, value), "async": is_async_callable(value),
                    "sig": describe_signature(value), "name": getattr(value, "__name__", "callback"),
                    "qualname": getattr(value, "__qualname__", None),
                    "module": getattr(value, "__module__", None)}
        if allow_objects and _is_provider_object(value):
            return self._describe_object(owner, value)
        return None

    def _describe_object(self, owner: tuple[str, Optional[int]], obj: Any) -> dict:
        """Method table + attribute plan for a provider object; every method runs here, in the host."""
        methods: dict[str, Any] = {}
        instance = sorted(k for k in vars(obj) if not k.startswith("_")) if hasattr(obj, "__dict__") else []
        live: list[str] = list(instance)
        for name in dir(obj):
            if name.startswith("_") or name in instance:
                continue
            raw = inspect.getattr_static(obj, name, None)
            if isinstance(raw, property) or type(raw).__name__ == "cached_property":
                live.append(name)
                continue
            value = getattr(obj, name, None)
            if callable(value):
                methods[name] = {"async": is_async_callable(value), "sig": describe_signature(value)}
            else:
                # Class-level defaults too: an engine that sets ``context_length`` only later in
                # ``update_model()`` must not read as the base-class default forever in Hermes.
                live.append(name)
        return {"__object__": self._remember(owner, obj), "methods": methods, "live": live,
                "type": type(obj).__name__, "owner": owner}

    def resolve_from_parent(self, ref: dict) -> Any:
        if "__handle__" in ref:
            return RemoteRegistration(self, int(ref["__handle__"]), str(ref.get("kind") or ""),
                                      str(ref.get("key") or ""))
        return Opaque("callable" if "__callable__" in ref else "object")

    # -- outgoing ---------------------------------------------------------------------------------
    def _send_call(self, method: str, plugin_key: str, payload: dict[str, Any], *, allow_objects: bool) -> Any:
        refs = functools.partial(self.ref_for, (plugin_key, payload.get("load")), allow_objects=allow_objects)
        payload = {**payload, "plugin": plugin_key,
                   "args": encode(list(payload.pop("args", ())), refs),
                   "kwargs": encode(dict(payload.pop("kwargs", {})), refs)}
        return decode(self.channel.call(method, payload), self.resolve_from_parent)

    def ctx_call(self, plugin_key: str, load: Optional[int], method: str, /, *args: Any, **kwargs: Any) -> Any:
        from hermes_cli.plugin_isolation import HOST_OBJECT_BASES
        if method == "register_skill_catalog":
            from hermes_cli.skill_catalog.identity import describe
            provider, = args
            args = ({"catalog_descriptor": describe(provider).to_wire(), "object_ref": provider},)
        return self._send_call("ctx", plugin_key, {"load": load, "method": method, "args": args, "kwargs": kwargs},
                               allow_objects=method in HOST_OBJECT_BASES)

    def facade_call(self, plugin_key: str, load: Optional[int], facade: str, method: str, /, *args: Any,
                    _probe: bool = False, **kwargs: Any) -> Any:
        payload = {"load": load, "facade": facade, "method": method, "probe": _probe, "args": args, "kwargs": kwargs}
        if facade != "media" or _probe:
            return self._send_call("facade", plugin_key, payload, allow_objects=False)
        from hermes_cli.plugin_media import PluginMedia

        refs: list[int] = []

        def receiver(value: object) -> dict[str, object] | None:
            if not callable(value):
                return None
            if is_async_callable(value):
                raise TypeError("Expected a synchronous receiver")
            refs.append(self._remember((plugin_key, load), value))
            return {"__callable__": refs[-1]}

        try:
            result = self.channel.call("facade", {**payload, "plugin": plugin_key,
                                                  "args": encode(list(args), receiver), "kwargs": encode(kwargs, receiver)})
            return restore(decode(result, self.resolve_from_parent), declared_return(PluginMedia, method))
        finally:
            with self._lock:
                for ref in refs:
                    self.refs.pop(ref, None)
                    self.owners.pop(ref, None)

    def session_event(self, plugin_id: str, session_id: str, event: str, payload: dict) -> Any:
        """``emit_plugin_session_event`` in the gateway process, which holds the sessions, sent as the
        plugin whose code is running (``plugin``). ``payload`` is already plain JSON, so it travels as
        is (no ``encode``: its keys are the plugin's own)."""
        plugin, load = _EXECUTING_PLUGIN.get()
        return self.channel.call("session_event", {"plugin": plugin, "load": load, "plugin_id": plugin_id,
                                                   "session_id": session_id, "event": event, "payload": payload})

    def interrupted(self) -> bool:
        """``hermes_sdk.providers.interrupted``: the interrupt of the Hermes thread this request serves."""
        return serving_request() is not None and self.channel.call("interrupted", {}) is True

    def spawn(self, coro: Any, *, name: Optional[str] = None) -> Any:
        if not inspect.iscoroutine(coro):
            raise TypeError("spawn_task() requires a coroutine object")
        return asyncio.run_coroutine_threadsafe(_on_behalf_of(coro, serving_request()), self.loop)

    # -- incoming ---------------------------------------------------------------------------------
    def handle(self, method: str, params: dict[str, Any], _origin: Optional[int]) -> Any:
        handler = _HANDLERS.get(method)
        if handler is None:
            raise ValueError(f"unknown plugin host request {method!r}")
        ref = params.get("ref")
        plugin, load = (str(params.get("plugin_key") or ""), None) if ref is None else self._owner(ref)
        if ref is None or int(ref) not in self.kept:  # a kept callable still runs as the load that registered it
            load = params["load"] if "load" in params else self.loads.get(plugin)
        token = _EXECUTING_PLUGIN.set((plugin, load))
        try:
            return handler(self, params)
        finally:
            _EXECUTING_PLUGIN.reset(token)

    def _run(self, result: Any) -> Any:
        """Await plugin coroutines on the host loop, still attributed to the request being served
        (their ``ctx`` calls then run in that caller's session, not a bare context)."""
        if inspect.isawaitable(result):
            return asyncio.run_coroutine_threadsafe(_on_behalf_of(result, serving_request()), self.loop).result()
        return result

    def _owner(self, ref: Any) -> tuple[str, Optional[int]]:
        return self.owners.get(int(ref), ("", None))

    def _encode_result(self, owner: tuple[str, Optional[int]], value: Any) -> Any:
        def refs(obj: Any) -> Optional[dict]:
            if _provider_base(obj) is not None:  # e.g. the engine ``clone_for_agent`` returns
                return self._describe_object(owner, obj)
            return self.ref_for(owner, obj, allow_objects=False)

        return encode(value, refs)

    def _decode_args(self, params: dict[str, Any]):
        return decode(params.get("args") or [], self._resolve_host_ref), \
            decode(params.get("kwargs") or {}, self._resolve_host_ref)

    def _resolve_host_ref(self, ref: dict) -> Any:
        if "__callable__" in ref:
            return self._host_callable_proxy(ref)
        return self.resolve_from_parent(ref)

    def _host_callable_proxy(self, ref: dict) -> Callable[..., Any]:
        """A host-side callable that arrived inside a call's arguments (``notice_callback``): calling
        it sends ``host_invoke`` back to the parent. A weakly-held ref (positive id) the parent has
        since released no-ops; a scoped continuation (negative id, e.g. ``next_call``) raises."""
        ref_id, async_ref = int(ref["__callable__"]), bool(ref.get("async"))
        is_continuation = ref_id < 0 or ref.get("name") in {"next_call", "cli_echo", "cli_wait"}

        def invoke(*args: Any, **kwargs: Any) -> Any:
            try:
                return decode(self.channel.call("host_invoke", {"ref": ref_id,
                                                                "args": encode(list(args)),
                                                                "kwargs": encode(dict(kwargs))}), None)
            except HostCallableReleased:
                if is_continuation:
                    raise
                logger.debug("plugin host callable %s was released; dropping the call", ref.get("name"))
                return None

        if not async_ref:
            return invoke

        async def async_invoke(*args: Any, **kwargs: Any) -> Any:
            return await asyncio.to_thread(invoke, *args, **kwargs)

        return async_invoke

    def op_hello(self, _params: dict[str, Any]) -> dict[str, Any]:
        return {"protocol": PROTOCOL_VERSION, "pid": os.getpid(), "python": sys.version.split()[0]}

    def op_load(self, params: dict[str, Any]) -> dict[str, Any]:
        plugin_key = str(params["plugin_key"])
        # Request workers can start out of order, and import itself can outlive a reload.
        load = params.get("load")
        with self._lock:
            current = self.loads.get(plugin_key)
            if current is not None and load is not None and current > load:
                return {}
            self.loads[plugin_key] = load
        target = _import_plugin(params)
        register = target if callable(target) and not isinstance(target, types.ModuleType) \
            else registration(target)
        if not callable(register):
            raise AttributeError(f"Plugin '{params.get('name')}' has no register() function")
        module_name = getattr(target, "__name__", None) or getattr(register, "__module__", None)
        with self._lock:
            if self.loads.get(plugin_key) != load:
                return {}
            self.modules[plugin_key] = str(module_name or "")
        self._run(register(RemotePluginContext(self, plugin_key, params)))
        return {"module": module_name, "legacy_entry": legacy_entry(target)}

    def op_abandon_load(self, params: dict[str, Any]) -> None:
        """Served on its own thread, so it arrives while ``op_load`` is still importing or in setup."""
        with self._lock:
            self.abandoned_loads.add((str(params["plugin_key"]), params.get("load")))

    def op_load_instance(self, params: dict[str, Any]) -> Any:
        """Category plugins (memory provider, context engine, cron scheduler): import the directory,
        run ``register(ctx)`` capturing the one ``capture`` registration, else instantiate the first
        subclass of ``base``. Other registrations reach Hermes only when it bound a ctx for them."""
        key = str(params["plugin_key"])
        path, name = Path(params["path"]), str(params["module_name"])
        # Serialise replacements of one plugin, never the calls already using its previous instance.
        gate = self._instance_gates.setdefault(key, threading.Lock())
        with gate:
            with self._lock:
                if self._instance_gates.get(key) is not gate:
                    return None
                active = self.instance_modules.get(key)
                self.loads[key] = params.get("load")
            previous = active[2] if active and active[:2] == (path, name) else None
            # A post-unload activation must start fresh even if a proxy still owns the old module.
            namespace = f"{name}__load_{params.get('load')}"
            if (previous is not None and namespace == previous.__name__) or namespace in sys.modules:
                namespace = f"{namespace}__{next(self._instance_namespace_seq)}"
            candidate, result = self._pick_instance(params, path, namespace, previous)
            if result is None:
                return None
            with self._lock:
                ref = result["__object__"]
                live = self._instance_gates.get(key) is gate
                if live:
                    self._instance_refs[ref] = candidate.__name__
                    self.instance_modules[key] = (path, name, candidate)
                    self.modules[key] = candidate.__name__
                else:
                    # An unload won while the factory was running. Do not resurrect its references.
                    self.refs.pop(ref, None)
                    self.owners.pop(ref, None)
            if not live:
                self._discard_instance_module(candidate.__name__)
                return None
            if active and active[2] is not candidate:
                self._discard_instance_module(active[2].__name__)
            return result

    def _pick_instance(self, params: dict[str, Any], path: Path, name: str, previous: Any) -> tuple[Any, Any]:
        from providers.plugin_reload import tree_fingerprint

        candidate = result = None
        try:
            if previous is not None and _unfrozen_tree(previous) == (params.get("load"), tree_fingerprint(path)):
                candidate = previous  # one import per version, however often Hermes asks for an instance
            else:
                candidate = _load_category_package(path, name, load=params.get("load"))
            replacing = previous is not None and candidate is not previous
            result = self._build_instance(params, candidate, replacing=replacing)
        except Exception:
            if previous is None or candidate is previous:
                raise
        finally:
            if candidate is not None and result is None:
                self._discard_instance_module(candidate.__name__)
        if result is not None or previous is None or candidate is previous:
            return candidate, result
        logger.warning("Could not replace category plugin %s; retaining the last working revision", params["plugin_key"])
        return previous, self._build_instance(params, previous, replacing=False)

    def _discard_instance_module(self, name: str) -> None:
        """A held proxy may still import a sibling from this revision."""
        from hermes_cli.plugins_loader import _evict_modules

        if name not in self.kept_modules and name not in self.modules.values() and name not in self._instance_refs.values():
            _evict_modules(name)

    def _release_instance_refs(self) -> None:
        with self._lock:
            released = {self._instance_refs.pop(ref) for ref in self._instance_refs.keys() - self.refs.keys()}
        for name in released:
            self._discard_instance_module(name)

    def _build_instance(self, params: dict[str, Any], module: Any, *, replacing: bool) -> Any:
        plugin_key = str(params["plugin_key"])
        base = _import_base(str(params["base"]))
        capture = str(params["capture"])
        captured: list[Any] = []
        ctx = _CapturingContext(self, plugin_key, params, capture, base, captured,
                                forward=bool(params.get("forward")))

        def describe():
            if capture == "register_context_engine" and (engine := declared_engine(module, ctx)) is not None:
                return self._describe_object((plugin_key, params.get("load")), engine)
            if capture == "register_computer_use_provider" and (driver := declared_computer_use(module, ctx)) is not None:
                return self._describe_object((plugin_key, params.get("load")), driver)
            if capture == "register_memory_provider" and (collect := memory_registration(module)) is not None:
                collect(ctx)
                return self._describe_object((plugin_key, params.get("load")), captured[0])
            register = registration(module)
            if callable(register):
                try:
                    self._run(register(ctx))
                except Exception as exc:
                    if replacing:
                        raise
                    if not captured:
                        logger.debug("register() failed for %s: %s", params.get("name"), exc)
            if not captured:
                for attr in dir(module):
                    value = getattr(module, attr, None)
                    if isinstance(value, type) and issubclass(value, base) and value is not base:
                        try:
                            captured.append(value())
                            break
                        except Exception:
                            logger.debug("Skipping incompatible plugin class %s", attr, exc_info=True)
                            continue
            if not captured:
                return None
            return self._describe_object((plugin_key, params.get("load")), captured[0])

        if not replacing:
            return describe()

        # Registration alone is not a usable replacement. Keep cleanup local through
        # class fallback and proxy description, including the no-provider result.
        ctx._staged_unload = []
        result = None
        try:
            result = describe()
        finally:
            pending, ctx._staged_unload = ctx._staged_unload, None
            if result is None:
                for callback in reversed(pending):
                    try:
                        self._run(callback())
                    except Exception:
                        logger.warning("Failed to clean up candidate %s", plugin_key, exc_info=True)
        if result is not None:
            for callback in pending:
                ctx.on_unload(callback)
        return result

    def op_profile_call(self, params: dict[str, Any]) -> Any:
        """Run one overridden method (or callable field) of a model-provider profile, loading the
        plugin on first use. A held proxy and its replacement share a path, not a module version."""
        key = str(params["path"]), str(params["module_name"])
        request = serving_request()
        if request is None:
            raise RuntimeError("Missing provider request")
        with self._profile_lock:
            profiles = self.profiles.get(key)
            if profiles is None:
                # Hermes' identity for the loaded package: the files may have changed since.
                manifest = PluginManifest(**identity) if (identity := params.get("manifest")) else None
                captured = capture_profiles(*key, read_secret=self._profile_secret,
                                            host=_RelayedModelHost(self._profile_fact), manifest=manifest,
                                            pinned=params.get("pinned"))
                profiles = self.profiles[key] = {p.name: p for p in captured}
        # Bind secret reader and model host AFTER capture_profiles so factories cannot capture caller secrets.
        self._profile_readers[request] = self._host_callable_proxy({"__callable__": params["secret_reader"]})
        self._profile_facts[request] = {str(name): self._host_callable_proxy({"__callable__": ref})
                                        for name, ref in params["model_host"].items()}
        try:
            from hermes_cli.plugin_host_profiles import wire_result
            attr = str(params["attr"])
            target = getattr(profiles[str(params["profile"])], attr)
            args, kwargs = self._decode_args(params)
            return encode(wire_result(attr, self._run(target(*args, **kwargs))))
        finally:
            self._profile_readers.pop(request, None)
            self._profile_facts.pop(request, None)

    def _profile_secret(self, name: str) -> str | None:
        request = serving_request()
        read = self._profile_readers.get(request) if request is not None else None
        return read(name) if read is not None else None

    def _profile_fact(self, name: str) -> Callable[..., Any]:
        request = serving_request()
        facts = self._profile_facts.get(request) if request is not None else None
        if facts is None:
            raise RuntimeError("Model services answer only inside a provider call")
        return facts[name]

    def _asgi_app(self, params: dict[str, Any], *, strict: bool = False) -> Any:
        """Stage validated updates separately until a request carries the new revision.
        Delayed requests can still use the previous app without republishing it."""
        key = str(Path(str(params["dashboard_dir"])) / str(params["api_file"]))
        revision = str(params.get("revision") or "")
        cache = self.asgi_apps.get(key) or self.asgi_apps.setdefault(key, _ApiCache())
        active = cache.active
        if active and (not revision or revision == active.revision):
            return active.app
        with cache.lock:
            active = cache.active
            if active and (not revision or revision == active.revision):
                return active.app
            candidate = cache.candidate
            if not candidate or candidate.revision != revision:
                if (not strict and cache.previous and cache.previous.revision == revision
                        and not _on_disk(params, revision)):
                    return cache.previous.app  # a delayed request; a rollback to that code is mounted afresh
                try:
                    candidate = self._stage_asgi_app(params, revision)
                except Exception:
                    if not active or strict:
                        raise
                    logger.warning("Updated dashboard api %s failed to load; keeping previous app", key, exc_info=True)
                    return active.app
            if strict:
                cache.candidate = candidate
            else:
                _take_api_modules(params)
                sys.modules.update(candidate.modules)
                cache.previous, cache.active, cache.candidate = active, candidate, None
                if active:
                    active.app.state.dashboard.retired = True
            return candidate.app

    def _stage_asgi_app(self, params: dict, revision: str) -> _ApiRevision:
        """Keep candidate modules off the active import path until promotion."""
        previous = _take_api_modules(params)
        try:
            app = self._import_asgi_app(params)
        finally:
            modules = _take_api_modules(params)
            sys.modules.update(previous)
        return _ApiRevision(revision, app, modules)

    def _import_asgi_app(self, params: dict[str, Any]) -> Any:
        """Import the API file afresh and wrap its router."""
        from fastapi import FastAPI
        api_path = Path(str(params["dashboard_dir"])) / str(params["api_file"])
        module_name = f"hermes_dashboard_plugin_{params['plugin']}"
        spec = importlib.util.spec_from_file_location(module_name, api_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load dashboard api {api_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        from hermes_cli.plugin_events import dashboard_router
        dashboard = _RelayedDashboard(self, params)
        router = dashboard_router(module, str(params["plugin"]), dashboard)
        app = FastAPI()
        app.state.dashboard = dashboard
        app.include_router(router)
        return app

    def op_asgi_load(self, params: dict[str, Any]) -> Any:
        """Load the plugin's dashboard API at ``revision`` now, raising when it does not import: the
        dashboard asks before it reports an update as live. A failure leaves the loaded app serving.
        ``promote``: the dashboard committed to ``revision``, so it replaces the active app now."""
        self._asgi_app(params, strict=not params.get("promote"))
        return encode(True)

    def op_asgi(self, params: dict[str, Any]) -> Any:
        """Serve one dashboard API request with the plugin's FastAPI ``router``."""
        app = self._asgi_app(params)

        async def request() -> dict[str, Any]:
            import httpx
            from hermes_cli.plugin_host_http_auth import with_hosted_admission
            transport = httpx.ASGITransport(app=with_hosted_admission(app, params.get("authenticated")))
            async with httpx.AsyncClient(transport=transport, base_url="http://plugin-host") as client:
                response = await client.request(
                    str(params["method"]), str(params["path"]), params=str(params.get("query") or ""),
                    headers=[tuple(h) for h in params.get("headers") or []],
                    content=decode(params.get("body")) or b"")
            return {"status": response.status_code, "headers": list(response.headers.multi_items()),
                    "body": response.content}

        return encode(self._run(request()))

    def op_invoke(self, params: dict[str, Any]) -> Any:
        ref = int(params["ref"])
        fn = self.refs.get(ref)
        if fn is None:
            raise LookupError(f"plugin host callable {ref} was released")
        args, kwargs = self._decode_args(params)
        if params.get("report_delivery"):
            on_event_delivered.set(functools.partial(self.channel.notify, "event_delivered"))
        return self._encode_result(self._owner(ref), self._run(fn(*args, **kwargs)))

    def op_obj_invoke(self, params: dict[str, Any]) -> Any:
        ref = int(params["ref"])
        obj = self.refs.get(ref)
        if obj is None:
            raise LookupError(_RELEASED.format(ref))
        method = str(params["method"])
        if method.startswith("_"):
            raise AttributeError(method)
        args, kwargs = self._decode_args(params)
        base = _provider_base(obj)
        if base is not None:  # the ABC's annotations say what Hermes passed (``home_path: Path``)
            args, kwargs = restore_arguments(_contract(base, method), args, kwargs,
                                             declared_member(type(obj), method))
        catalog = issubclass(type(obj), SkillCatalogProvider)
        if catalog and not _catalog_calls.acquire(blocking=False):
            return encode(CatalogError("busy", "Catalog providers are busy. Try again later.").payload)
        try:
            value = self._run(getattr(obj, method)(*args, **kwargs))
            if method == "create_environment":
                from agent.terminal_env_provider import TerminalEnvironmentProvider
                if base is TerminalEnvironmentProvider:
                    from terminal_backends.plugin import leave_plugin_host
                    value = leave_plugin_host(value)
            return self._encode_result(self._owner(ref), value)
        finally:
            if catalog:
                _catalog_calls.release()

    def op_obj_getattr(self, params: dict[str, Any]) -> Any:
        obj = self.refs.get(int(params["ref"]))
        name = str(params["name"])
        if obj is None:
            raise LookupError(_RELEASED.format(params["ref"]))
        if name.startswith("_") or not hasattr(obj, name):
            return {"__missing__": name}
        return self._encode_result(self._owner(params["ref"]), getattr(obj, name))

    def op_release(self, params: dict[str, Any]) -> list[tuple[str, Optional[int]]]:
        """Drop objects whose Hermes-side proxies were garbage-collected; the unloaded loads that ended with them.
        One Hermes only let go of stays until its load is unloaded: an owner without a load marks it."""
        with self._lock:
            for ref, collected in params.get("refs") or ():
                owner = self.owners.pop(ref, None)
                if collected or owner in self.retired:
                    self.refs.pop(ref, None)
                elif owner is not None:
                    self.owners[ref] = (owner[0], None)
        self._release_instance_refs()
        return self._end_released_loads()

    def op_drop_stopped(self, params: dict[str, Any]) -> list[tuple[str, Optional[int]]]:
        """A plugin that did not come back after its unload is disabled or removed: only a sandbox, whose command
        may still run, and a chat transport, which is about to be disconnected, stay usable. ``kept``: a reload
        has ended, also one that failed and loaded nothing again, so only the callables it kept go, and a package
        that no new load has replaced."""
        if params.get("kept"):
            from hermes_cli.plugins_loader import release_package
            with self._lock:
                for ref in self.kept:
                    self.refs.pop(ref, None)
                    self.owners.pop(ref, None)
                self.kept.clear()
                modules, self.kept_modules = self.kept_modules, {}
            self._release_instance_refs()
            for module_name, module in modules.items():
                if sys.modules.get(module_name) is module and module_name not in self._instance_refs.values():
                    release_package(module_name)
            return self._end_released_loads()
        with self._lock:
            for ref, owner in list(self.owners.items()):
                if ref not in self.kept and owner in self.retired and owner[0] not in self.loads and (
                        (base := _provider_base(self.refs[ref])) is None
                        or base.__name__ not in {"HostSandbox", "PlatformAdapter"}):
                    del self.refs[ref], self.owners[ref]
        self._release_instance_refs()
        return self._end_released_loads()

    def _end_released_loads(self) -> list[tuple[str, Optional[int]]]:
        """End each unloaded load Hermes holds no object of any more: from here its services refuse."""
        with self._lock:
            held = {owner for ref, owner in self.owners.items()
                    if owner in self.retired and (ref in self.kept or _outlives_unload(self.refs[ref]))}
            ended = {owner: self.retired.pop(owner) for owner in list(self.retired) if owner not in held}
        for callbacks in ended.values():
            for callback in callbacks:
                callback()
        return list(ended)

    def op_config_schema(self, params: dict[str, Any]) -> Any:
        """A memory provider's ``config_schema.py`` ``CONFIG_SCHEMA`` (user code: it runs here)."""
        path = Path(str(params["path"]))
        spec = importlib.util.spec_from_file_location(f"_hermes_memory_config_schema.{path.parent.name}", path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return encode(getattr(module, "CONFIG_SCHEMA", None))

    def op_obj_setattr(self, params: dict[str, Any]) -> None:
        obj = self.refs.get(int(params["ref"]))
        name = str(params["name"])
        if obj is None or name.startswith("_"):
            raise AttributeError(name)
        setattr(obj, name, decode(params.get("value"), None))

    def op_unload(self, params: dict[str, Any]) -> dict[str, Any]:
        plugin_key = str(params["plugin_key"])
        errors = []
        for callback in reversed(self.unload_callbacks.pop(plugin_key, [])):
            try:
                self._run(callback())
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {exc}")
        keeps = False
        with self._lock:
            # An object, and the services it was handed, stay until Hermes drops its proxy (``op_release``): a
            # command finishes through its sandbox, a chat stays connected. Nothing holds a callable, except
            # while a forced reload still delivers it (``keep``): then also not a later unload of the plugin,
            # which ends the load that failed in that reload.
            for ref in [r for r, owner in self.owners.items()
                        if owner[0] == plugin_key and (owner[1] is None or not _outlives_unload(self.refs[r]))]:
                if ref in self.kept or (params.get("keep") and _provider_base(self.refs[ref]) is None):
                    self.kept.add(ref)
                    keeps = True
                    continue
                self.refs.pop(ref, None)
                self.owners.pop(ref, None)
            # A load without a current entry counts as abandoned anyway.
            load = self.loads.pop(plugin_key, None)
            self.retired[plugin_key, load] = self.release_callbacks.pop(plugin_key, [])
            self.abandoned_loads = {entry for entry in self.abandoned_loads if entry[0] != plugin_key}
            module_name = self.modules.pop(plugin_key, "")
            self._instance_gates.pop(plugin_key, None)
            category = self.instance_modules.pop(plugin_key, None)
            if keeps and category is not None:
                # A retained hook can import siblings even after its provider proxy is gone.
                self.kept_modules[module_name] = category[2]
        held = (plugin_key, load) not in self._end_released_loads()
        if category is not None:
            self._release_instance_refs()
            self._discard_instance_module(module_name)
        elif module_name:
            from hermes_cli.plugins_loader import _PackageSource, release_package

            # Installed packages require release before the next import. Only directory
            # packages can stay alive alongside the replacement for retained callbacks.
            module = sys.modules.get(module_name)
            if keeps and isinstance(getattr(module, "__loader__", None), _PackageSource):
                self.kept_modules[module_name] = module
            else:
                release_package(module_name)
        return {"errors": errors, "held": held}

    def op_shutdown(self, _params: dict[str, Any]) -> None:
        for plugin_key in list(self.unload_callbacks):
            self.op_unload({"plugin_key": plugin_key})
        self.stopped.set()


_HANDLERS: dict[str, Callable[[HostRuntime, dict[str, Any]], Any]] = {
    "hello": HostRuntime.op_hello, "load": HostRuntime.op_load,
    "abandon_load": HostRuntime.op_abandon_load, "load_instance": HostRuntime.op_load_instance,
    "asgi": HostRuntime.op_asgi, "asgi_load": HostRuntime.op_asgi_load, "profile_call": HostRuntime.op_profile_call,
    "invoke": HostRuntime.op_invoke,
    "obj_invoke": HostRuntime.op_obj_invoke, "obj_getattr": HostRuntime.op_obj_getattr,
    "obj_setattr": HostRuntime.op_obj_setattr, "unload": HostRuntime.op_unload,
    "release": HostRuntime.op_release, "drop_stopped": HostRuntime.op_drop_stopped,
    "config_schema": HostRuntime.op_config_schema,
    "shutdown": HostRuntime.op_shutdown,
}


class _CapturingContext(RemotePluginContext):
    """``register(ctx)`` for a category plugin: the category's own registration is kept here; the rest
    forward to Hermes when it bound a context (memory providers), else are no-ops."""

    def __init__(self, runtime: HostRuntime, plugin_key: str, info: dict[str, Any], capture: str,
                 base: type, captured: list[Any], *, forward: bool):
        super().__init__(runtime, plugin_key, info)
        self._capture, self._base, self._captured, self._forward = capture, base, captured, forward
        self._staged_unload: list[Callable[[], Any]] | None = None

    def on_unload(self, callback: Callable[[], Any]) -> None:
        if self._staged_unload is None:
            super().on_unload(callback)
        elif callable(callback):
            self._staged_unload.append(callback)
        else:
            raise TypeError("on_unload() callback must be callable")

    def _receive(self, obj: object, *_args: object, **_kwargs: object) -> None:
        if isinstance(obj, self._base) and not self._captured:
            self._captured.append(obj)

    def register_memory_provider(self, provider: object) -> None:
        if self._capture == "register_memory_provider":
            self._receive(provider)
        elif self._forward:
            super().__getattr__("register_memory_provider")(provider)

    def __getattr__(self, name: str) -> Any:
        if name == self._capture:
            return self._receive
        if not self._forward and (name.startswith("register_") or name in {"subscribe"}):
            return lambda *_args, **_kwargs: None
        return super().__getattr__(name)

    # The base class defines these two, so ``__getattr__`` never sees them: same rules as the rest.
    def register_locale(self, *args: Any, **kwargs: Any) -> Any:
        return self._locale_call(super().register_locale, *args, **kwargs)

    def register_locale_dir(self, *args: Any, **kwargs: Any) -> Any:
        return self._locale_call(super().register_locale_dir, *args, **kwargs)

    def _locale_call(self, register: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        try:
            return register(*args, **kwargs) if self._forward else None
        except Exception as exc:  # health: allow BLE001 -- a secondary registration must not cost the provider itself
            logger.warning("Plugin '%s' failed to register a locale: %s", self.manifest.name, exc)
            return None


def _import_base(ref: str) -> type:
    module, attr = ref.split(":")
    return getattr(importlib.import_module(module), attr)


def _provider_base(value: Any) -> Optional[type]:
    """The provider ABC (``HOST_OBJECT_BASES``) ``value`` implements. Only an already-imported base
    can match: a plugin object subclassing it imported it."""
    from hermes_cli.plugin_isolation import loaded_host_bases
    return next((base for base in loaded_host_bases() if isinstance(value, base)), None)


def _contract(base: type, method: str) -> Optional[Callable[..., Any]]:
    """What *base* declares for *method*, or the optional platform protocol that adds it."""
    if method == "webhook":
        from gateway.platform_adapter import PlatformAdapter, WebhookTransport
        if base is PlatformAdapter:
            base = WebhookTransport
    return declared_member(base, method)


_RELEASED = "plugin host object {} was released: its plugin was disabled, removed or replaced"


def _outlives_unload(value: Any) -> bool:
    """Whether Hermes may still use *value* once its plugin unloaded. Not these two: a table keeps them after a
    disable, which would go on answering ``@prefix:`` references."""
    base = _provider_base(value)
    return base is not None and base.__name__ not in {"ContextReferenceProvider", "SecretSource"}


def _is_provider_object(value: Any) -> bool:
    """A plugin-defined instance (provider/engine), as opposed to a function or bound method."""
    return not isinstance(value, (types.FunctionType, types.MethodType, types.BuiltinFunctionType,
                                  functools.partial, type)) and type(value).__module__ != "builtins"


async def _on_behalf_of(awaitable: Any, origin: Optional[int]) -> Any:
    bind_serving_request(origin)  # this task's context only; tasks it spawns inherit it
    return await awaitable


def _unfrozen_tree(module: Any) -> Any:
    """The (load, files) a package was imported from when it could not be frozen; None for a frozen one."""
    return vars(module).get("__plugin_tree__")


def _load_category_package(path: Path, name: str, *, load: Any = None) -> types.ModuleType:
    from hermes_cli.plugins_loader import load_package
    from hermes_cli.plugins_revision import UnfreezablePluginLayout
    from providers.plugin_reload import tree_fingerprint

    try:
        return load_package(path, name, category=True)
    except UnfreezablePluginLayout:
        tree = load, tree_fingerprint(path)  # read first: a tree that moves during the import is imported again
        module = load_package(path, name, category=False)
        vars(module)["__plugin_tree__"] = tree
        # Per-load category namespaces are never reused; ensure release_package() evicts them.
        loader = getattr(module, "__loader__", None)
        if hasattr(loader, "revision"):
            loader.revision = None
        return module


def _import_plugin(params: dict[str, Any]) -> Any:
    """Import a directory plugin under the module name Hermes assigned, or resolve an entry point."""
    if params.get("entrypoint"):
        for ep in importlib.metadata.entry_points().select(group=_ENTRY_POINTS_GROUP):
            if ep.name == params.get("name"):
                return ep.load()
        raise ImportError(f"Entry point '{params.get('name')}' not found in group '{_ENTRY_POINTS_GROUP}'")
    from hermes_cli.plugins_loader import load_package

    return load_package(Path(str(params["path"])), str(params["module_name"]))


def _take_protocol_streams():
    """Duplicate stdin/stdout for the channel, then point fd 0 at /dev/null and fd 1 at stderr."""
    reader = os.fdopen(os.dup(0), "rb")  # windows-footgun: ok — binary protocol stream
    writer = os.fdopen(os.dup(1), "wb")  # windows-footgun: ok — binary protocol stream
    devnull = os.open(os.devnull, os.O_RDONLY)
    os.dup2(devnull, 0)
    os.close(devnull)
    os.dup2(2, 1)
    sys.stdin = open(os.devnull, encoding="utf-8-sig")
    sys.stdout = sys.stderr
    return reader, writer


def capture_profiles(path: str, module_name: str, *, read_secret: Callable[[str], str | None] = lambda name: None,
                     host: ModelHost | None = None, manifest: PluginManifest | None = None,
                     pinned: dict[str, Any] | None = None) -> list[Any]:
    """Import a model-provider plugin and return the profiles it passes to ``register_provider``.

    *pinned*: ``HostedRevision.wire()``, the code to run instead of what *path* holds now."""
    import providers
    providers.list_providers()  # bundled + known profiles register before the capture window
    captured: list[Any] = []
    providers_mod: Any = providers
    original = providers_mod.register_provider
    providers_mod.register_provider = captured.append
    try:
        if pinned is not None:
            from hermes_cli.plugin_host_profiles import loaded_manifest
            from hermes_cli.plugins_loader import load_pinned_package
            sources = decode(pinned["sources"])
            manifest = manifest or loaded_manifest(Path(path), {Path(name): body for name, body in sources.items()})
            module = load_pinned_package(Path(path), module_name, sources, str(pinned["code"]))
        elif module_name.startswith("_hermes_user_provider_"):
            # A held provider may import a sibling for the first time after a replacement.
            module = _load_category_package(Path(path), module_name)
        else:
            module = _import_plugin({"path": path, "module_name": module_name, "name": Path(path).name})
        publish_profiles(module, captured.append, read_secret=read_secret, host=host, manifest=manifest)
    finally:
        providers_mod.register_provider = original  # type: ignore[assignment]
    return captured


class _RelayedDashboard:
    """A dashboard router's own ``Services`` and platforms, resolved by Hermes for this host's profile. The
    plugin need not be loaded here (``plugin_sdk.dashboard.HostedDashboards``). One per mounted revision of the
    API: work a replaced revision left running gets no services, not even ones it captured."""

    def __init__(self, runtime: HostRuntime, params: dict[str, Any]) -> None:
        self._runtime = runtime
        self._route = {"plugin": str(params["plugin"]), "dashboard_dir": str(params["dashboard_dir"])}
        self._bound: Optional[tuple[str, Services]] = None
        self.retired = False

    def _ask(self, op: str, **params: Any) -> Any:
        from hermes_cli.plugin_sdk.adapters import DISPOSED_ERROR
        if self.retired:
            raise RuntimeError(DISPOSED_ERROR)
        return self._runtime.channel.call("dashboard", {**self._route, **params, "op": op})

    def services(self) -> Services:
        from hermes_cli.plugin_sdk.services import bind_services
        info = self._ask("services")
        bound = self._bound
        if bound is None or bound[0] != info["plugin_key"]:
            ctx = RemotePluginContext(self._runtime, info["plugin_key"], info)
            bound = info["plugin_key"], bind_services(ctx, is_disposed=lambda: self.retired)
            self._bound = bound
        return bound[1]

    def reconcile_platforms(self, *, wait: bool) -> None:
        self._ask("reconcile_platforms", wait=wait)


class _RelayedModelHost:
    """A model package's host facts, answered by the Hermes process serving the current call."""

    def __init__(self, fact: Callable[[str], Callable[..., Any]]) -> None:
        self._fact = fact

    def login_dir(self) -> Path:
        return Path(self._fact("login_dir")())

    def inherited_login_dir(self) -> Path | None:
        folder = self._fact("inherited_login_dir")()
        return None if folder is None else Path(folder)

    def cli_prefix(self) -> str:
        return str(self._fact("cli_prefix")())

    def owner_setting(self, key: str) -> tuple[object, ...]:
        return tuple(self._fact("owner_setting")(key))

    def plugin_setting(self, key: str) -> tuple[object, ...]:
        return tuple(self._fact("plugin_setting")(key))

    def process_env(self, keep: tuple[str, ...]) -> dict[str, str]:
        return {str(name): str(value) for name, value in self._fact("process_env")(keep).items()}

    def serves_other_profile(self) -> bool:
        return bool(self._fact("serves_other_profile")())

    def owner_secret(self, name: str) -> str | None:
        value = self._fact("owner_secret")(name)
        return None if value is None else str(value)

    def is_owner_path(self, name: str, path: str) -> bool | None:
        same = self._fact("is_owner_path")(name, path)
        return None if same is None else bool(same)

    def env_present(self, names: tuple[str, ...]) -> frozenset[str]:
        return frozenset(self._fact("env_present")(names))

    def logins(self, provider: str, operation: str, arguments: Mapping[str, object]) -> object:
        return _owned_logins(self._fact("logins")(provider, operation, dict(arguments)))


def _owned_logins(value: Any) -> object:
    """A pooled-login answer with its records and tuples rebuilt."""
    from hermes_sdk.models import OwnedLogin

    if isinstance(value, Record):
        return OwnedLogin(**value)
    return tuple(map(_owned_logins, value)) if isinstance(value, list) else value


def _host_unsupported_reason(profile: Any) -> str | None:
    """Why *profile* cannot run behind the plugin host (Hermes then refuses it), or None."""
    from providers.base import ProviderProfile
    if type(profile).create_client is not ProviderProfile.create_client:
        return "it overrides create_client(), which returns a live SDK client"
    return None


def _extraction_entry(profile: Any) -> dict[str, Any]:
    reason = _host_unsupported_reason(profile)
    if reason is not None:
        return {"name": profile.name, "in_process": reason}
    return describe_profile(profile)


def describe_profile(profile: Any) -> dict[str, Any]:
    """Profile data (instance fields) plus the methods and callable fields that must run here."""
    from providers.base import ProviderProfile
    fields: dict[str, Any] = {}
    calls: dict[str, Any] = {}
    for name, value in vars(profile).items():
        if name.startswith("_"):
            continue
        if callable(value):
            calls[name] = {"async": is_async_callable(value), "sig": describe_signature(value), "field": True}
        else:
            fields[name] = encode(value)
    for name in dir(type(profile)):
        if name.startswith("_") or name in fields or name in calls:
            continue
        attr = getattr(type(profile), name)
        if attr is getattr(ProviderProfile, name, object()):
            continue
        if isinstance(inspect.getattr_static(profile, name), property) or not callable(attr):
            fields[name] = encode(getattr(profile, name))
            continue
        calls[name] = {"async": is_async_callable(attr), "sig": describe_signature(getattr(profile, name)),
                       "field": False}
    return {"name": profile.name, "type": type(profile).__name__, "fields": fields, "calls": calls}


def extract_profiles_main(path: str, module_name: str) -> int:
    """``--extract-profiles``: one-shot, credential-free; prints the profiles as JSON on stdout."""
    import json
    reader, writer = _take_protocol_streams()
    try:
        with reader:
            pinned = json.loads(reader.read() or b"null")
        payload = {"profiles": [_extraction_entry(p) for p in capture_profiles(path, module_name, pinned=pinned)]}
    except Exception as exc:
        payload = {"error": f"{type(exc).__name__}: {exc}"}
    writer.write(json.dumps(payload).encode("utf-8"))
    writer.flush()
    return 0


def _leave_interrupt_to_hermes(_signum: int, _frame: Optional[types.FrameType]) -> None:
    """A terminal's Ctrl-C reaches this process too. Hermes decides what stops (a CLI action's
    ``CliContext.wait``); the host ends when its channel closes. A handler, unlike SIG_IGN, is not
    inherited by processes a plugin starts."""


def main() -> int:
    signal.signal(signal.SIGINT, _leave_interrupt_to_hermes)
    reader, writer = _take_protocol_streams()
    from agent.ssl_verify import install_truststore
    install_truststore()
    from hermes_logging import DisplayNameFormatter
    stderr_handler = logging.StreamHandler(sys.stderr)
    stderr_handler.setFormatter(DisplayNameFormatter("%(levelname)s %(name)s: %(message)s"))
    logging.basicConfig(handlers=[stderr_handler], level=os.environ.get("HERMES_PLUGIN_HOST_LOG_LEVEL", "WARNING"))
    runtime = HostRuntime(reader, writer)
    from hermes_cli import plugin_events
    plugin_events._session_event_forwarder = runtime.session_event
    from hermes_sdk import providers as sdk_providers
    sdk_providers._remote_interrupt = runtime.interrupted
    runtime.channel.start()
    runtime.stopped.wait()
    runtime.channel.close("host shutdown")
    return 0


if __name__ == "__main__":
    code = (extract_profiles_main(sys.argv[2], sys.argv[3]) if sys.argv[1:2] == ["--extract-profiles"]
            else main())
    sys.stderr.flush()
    # A plugin thread stuck in a handler must not keep the host alive once Hermes has gone.
    os._exit(code)

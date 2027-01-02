"""Parent side of the plugin host: one process per profile that runs its third-party plugins.

With ``plugins.isolation: host`` the loader hands a general Python plugin to :class:`PluginHost`
instead of importing it. The host process imports it and runs ``register(ctx)``; every ``ctx`` call
arrives here and is replayed on the plugin's real :class:`~hermes_cli.plugins.PluginContext`, with
the plugin's callables and provider objects swapped for proxies that call back into the host. From
then on the rest of Hermes sees ordinary registrations — the registry, hook dispatch, the ledger,
unload and ``hermes plugins list`` do not know the plugin lives elsewhere, and neither does the
plugin: its code is unchanged and never learns which process or tenant it serves.

Requests the host makes while Hermes is waiting on it (a tool handler calling ``ctx.dispatch_tool``)
run in the caller's context — same profile home, secret scope and session — via the wire's
``origin`` field; spontaneous ones (a ``spawn_task`` loop) run bound to this profile's home.

When the host dies every proxy raises :class:`PluginHostUnavailable`: tool calls return an error,
hooks fail like any raising callback, and Hermes itself keeps running. A fresh host is then started
and its plugins reloaded (bounded restarts; a plugin that killed the host while loading stays out).
"""

from __future__ import annotations

from hermes_cli.skill_catalog.provider import SkillCatalogProvider

import asyncio
import contextlib
import contextvars
import dataclasses
import inspect
import functools
import importlib
import itertools
import logging
import os
import queue
import secrets
import subprocess
import sys
import threading
import time
import weakref
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional

from hermes_cli.middleware import SdkMiddleware
from hermes_cli.plugin_host_wire import (
    Channel, HostCallableReleased, Opaque, PluginHostUnavailable, PluginHostUnsupported, declared_return,
    decode, encode, is_async_callable, restore, restore_callback_arguments, signature_from,
)
from hermes_cli.plugin_sdk.delivery import event_delivered, on_event_delivered
from hermes_cli._startup_fast import project_root_str
from hermes_cli.plugin_sdk.adapters import DISPOSED_ERROR
from hermes_cli.plugins_loader import PluginHomeMoved, _plugin_home_scope

if TYPE_CHECKING:
    from hermes_cli.plugin_sdk.services import ModelHost
    from hermes_cli.plugins_manifest import PluginManifest

logger = logging.getLogger("hermes_cli.plugins")

_HOST_MODULE = "hermes_cli.plugin_host_child"
_START_TIMEOUT_SECS = 30.0
_SHUTDOWN_GRACE_SECS = 3.0
_ABANDON_ACK_SECS = 1.0
# Keyword arguments that cross to the host as callables the plugin may call back only while that one
# invocation runs: the middleware continuation, and a CLI action's terminal line and Ctrl-C wait.
_CONTINUATIONS = ("next_call", "cli_echo", "cli_wait", "cli_choose", "cli_checklist", "cli_ask", "cli_confirm", "cli_model",
                  "cli_read_input", "cli_open_browser")
# A host that dies is restarted (its plugins reloaded) at most this many times per window; a plugin
# that kills the host while loading is not reloaded, so one bad plugin cannot crash-loop the rest.
_RESTART_BUDGET = 3
_RESTART_WINDOW_SECS = 600.0


def _hosted_ambient_credentials(home: Path, own: Optional[bool] = None,
                                template_env: Optional[dict[str, str]] = None) -> dict[str, str]:
    """``env_vars`` of this home's hosted ``ambient_credentials`` providers (``GH_TOKEN``-style names the
    child-env scrub always strips), read the way that provider reads them in-process: ``get_secret``
    under the home's scope, so the launch home keeps its shell value and a routed home never gets it.
    *own* and *template_env* are ``build_profile_secret_scope``'s *process_home* and *template_env*."""
    from agent.runtime_scope import bind_state, scope_for_profile
    from agent.secret_scope import build_profile_secret_scope, get_secret
    from hermes_cli.plugin_host_profiles import is_hosted_profile
    from providers import list_providers
    names = {name for p in list_providers() if p.ambient_credentials and is_hosted_profile(p) for name in p.env_vars}
    if not names:
        return {}
    with bind_state(scope_for_profile(home), secrets=build_profile_secret_scope(home, process_home=own,
                                                                                template_env=template_env),
                    home_override=False, terminal=False):
        return {name: value for name in sorted(names) if (value := get_secret(name))}


class PluginHost:
    """One host process for one :class:`~hermes_cli.plugins.PluginManager` (one profile home)."""

    def __init__(self, manager: Any):
        self._manager = manager
        self._home = Path(manager.owner_home)
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._channel: Optional[Channel] = None
        self._load_lock = threading.Lock()
        self._contexts: dict[str, Any] = {}
        # The current load of each plugin_key: a request (and the tasks it spawns) carries the load it ran
        # in, so code left running from an unloaded load is not taken for a reload of the same plugin.
        self._loads: dict[str, int] = {}
        self._load_ids = itertools.count(1)
        # Contexts whose ``unload`` is still running in the host: their cleanup may use them until it returns.
        self._retiring: dict[tuple[str, int], Any] = {}
        # Contexts of unloaded loads whose objects Hermes still holds: those may use them until the last is released.
        self._held: dict[tuple[str, int], Any] = {}
        self._wake: Optional[queue.SimpleQueue] = None  # a finalizer may put here: its put() is reentrant
        from hermes_cli.plugin_sdk.dashboard import HostedDashboards
        self._dashboards = HostedDashboards(manager, self._contexts, self._loads)
        self._handles: dict[int, Any] = {}
        self._handle_ids = itertools.count(1)
        # Host-side callables a hosted provider may call back (``notice_callback`` crossed inside an
        # ``obj_invoke``), held weakly: a bound callback pins its receiver (a gateway builds a fresh
        # agent per turn), so the reference dies with the receiver instead of pinning the process,
        # and a stored stale callback resolves to the released no-op on the child side.
        self._host_callables: dict[int, Any] = {}
        self._host_callable_ids = itertools.count(1)
        self._base_context = self._build_base_context()
        from hermes_cli.plugin_isolation import home_moved_refusal
        # Built through the name, so kept only if it still leads here after the build (as a start's last check).
        self._context_stale = home_moved_refusal(self._home) is not None
        self._loading: Optional[str] = None
        self._stopping = False
        self._deaths: list[float] = []
        self._last_failure = 0
        # Bumped per host process: a proxy made for an earlier process must not address this one
        # (object ids restart at 1, so a stale id would silently land on a different object).
        self._generation = 0
        self._releases: list = []
        self.info: dict[str, Any] = {}

    # -- lifecycle ----------------------------------------------------------------------------------
    @property
    def pid(self) -> Optional[int]:
        return self._proc.pid if self._proc is not None else None

    @property
    def home(self) -> Path:
        return self._home

    def _serving_home(self, retiring: bool = False) -> Path:
        """The home a request from the host is served under: the manager's own, never the caller's binding, and
        read per request, because a linked profile can be renamed while this process stays up (``_home`` is the
        name it started under). An unload's cleanup still runs once no name leads there, as ``unload`` does."""
        try:
            return Path(self._manager.owner_home)
        except PluginHomeMoved:
            if not retiring:
                raise
            return Path(self._manager.home_path)

    @property
    def alive(self) -> bool:
        return (self._channel is not None and self._channel.closed_reason is None
                and self._proc is not None and self._proc.poll() is None)

    def reloading(self) -> bool:
        """Whether another thread is loading or unloading this profile's plugins now."""
        lock = self._manager._discovery_lock
        if not lock.acquire(blocking=False):
            return True
        lock.release()
        return False

    def _build_base_context(self) -> contextvars.Context:
        # A fresh context, not a copy of whichever caller created the host: requests with no
        # caller (a ``spawn_task`` loop) must not inherit that caller's session or approvals.
        context = contextvars.Context()

        def bind() -> None:
            from hermes_cli.plugin_sdk.backends import host_start_secrets, no_caller
            from hermes_constants import set_hermes_home_override
            no_caller.set(True)
            set_hermes_home_override(self._home)
            from agent.secret_scope import is_multiplex_active, set_secret_scope
            from tui_gateway.launch_profile_policy import owner_secret_scope
            if is_multiplex_active():  # the launch profile keeps its env-only keys; any other has its files only
                secrets = owner_secret_scope(self._home)
                # health: allow HX016 -- a bound Scope would keep this name after a linked profile is renamed
                set_secret_scope(secrets, profile_home=str(self._home))
                host_start_secrets.set(secrets)

        context.run(bind)
        return context

    def _launcher(self, own: bool) -> tuple[list, Optional[dict[str, str]]]:
        """The host's launcher, and the env its ``.env`` templates resolved against (``launcher_for``)."""
        from hermes_cli.plugin_isolation import launcher_for
        # For the home this start took (``_home``), not ``owner_home`` read again nor the caller's binding, either
        # of which can name a link renamed since. Not in the host's context either: its secret scope is the one
        # built with the host, not the files as they are at this start.
        return launcher_for(self._home, own)

    def _env(self, own: bool, templates: Optional[dict[str, str]], launcher: list) -> dict[str, str]:
        from hermes_cli.plugin_isolation import home_moved_refusal, lending_launcher
        # Building the env reads the provider registry (the child-env builder's blocklist, at its first import or
        # the registry's first read) and scans the home's provider plugins for ambient credentials; either imports
        # them, in Hermes for an in-process home: not through a moved name.
        if (moved := home_moved_refusal(self._home)) is not None:
            raise PluginHomeMoved(moved)

        def build() -> dict[str, str]:  # imported here too: a first import reads the registry for the bound home
            with lending_launcher(launcher):  # and that read can run a cold provider extraction
                from terminal_backends.local import served_profile_child_env
                return served_profile_child_env(target_home=self._home, inherit_credentials=True, own_profile=own,
                                                template_env=templates)

        env = self._base_context.run(build)

        def ambient() -> dict[str, str]:  # a cold provider extraction here runs under this start's launcher
            with lending_launcher(launcher):
                return _hosted_ambient_credentials(self._home, own, templates)

        # The build read through the name too, and the scan rereads the plugin dirs once their stamps are due.
        if (moved := home_moved_refusal(self._home)) is not None:
            raise PluginHomeMoved(moved)
        env.update(self._base_context.run(ambient))
        repo_root = project_root_str()
        # Absolute entries only: the host starts in the profile home, where an empty or relative entry
        # (``PYTHONPATH=:/x``) would put that home back on the import path that -P keeps it off.
        inherited = env.get("PYTHONPATH")
        entries = [os.path.abspath(p or os.curdir) for p in inherited.split(os.pathsep)] if inherited else []
        env["PYTHONPATH"] = os.pathsep.join([repo_root, *entries])
        env.setdefault("HERMES_PLUGIN_HOST_LOG_LEVEL", "WARNING")
        from hermes_cli.plugin_isolation import HOST_PROCESS_ENV
        env[HOST_PROCESS_ENV] = "1"
        return env

    def ensure_started(self) -> Channel:
        with self._lock:
            if self.alive and self._channel is not None:
                return self._channel
            # A demand load can beat the reader thread to noticing a dead host.
            if self._channel is not None and not self._stopping:
                self._handle_exit(self._generation)
            if self._over_budget():
                raise PluginHostUnavailable("plugin host restart limit reached; retry after the crash window")
            self._stopping = False
            home = Path(self._manager.owner_home)  # at each start: a renamed link's old name leads nowhere
            if home != self._home or self._context_stale:
                previous, self._home = self._home, home
                self._context_stale = True  # built through the name: kept once this start's last check passes
                try:
                    self._base_context = self._build_base_context()
                except BaseException:
                    self._home = previous  # so the next start builds the context for the new home again
                    raise
            from hermes_cli.plugin_isolation import home_moved_refusal, is_launch_home
            own = is_launch_home(self._home)  # one answer for the launcher and the child's env
            launcher, templates = self._launcher(own)  # the launcher's .env, resolved once for the child's env too
            # -P: the host starts in the profile home, which ``-m`` would otherwise put first on sys.path, so a
            # ``hermes_cli/`` package there (a home a plugin's backend writes) would run instead of ours.
            argv = [*launcher, sys.executable, "-P", "-m", _HOST_MODULE]
            env = self._env(own, templates, launcher)
            # Every read above went through the name: if it was repointed meanwhile, they read another directory.
            if (moved := home_moved_refusal(self._home)) is not None:
                raise PluginHomeMoved(moved)
            self._context_stale = False
            proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    env=env, cwd=str(self._home), bufsize=0)
            threading.Thread(target=_pump_stderr, args=(proc, self._home.name), daemon=True,
                             name=f"plugin-host-{proc.pid}-stderr").start()
            self._generation += 1
            generation = self._generation
            assert proc.stdout is not None and proc.stdin is not None
            channel = Channel(proc.stdout, proc.stdin, self._handle,
                              name=f"plugin-host[{proc.pid}]",
                              on_close=functools.partial(self._on_channel_close, self._generation),
                              context_for_origin=self._context_for_origin).start()
            self._proc, self._channel = proc, channel
            self._releases = []
            self._held.clear()
            self._wake = None
        try:
            self.info = channel.call("hello", {}, timeout=_START_TIMEOUT_SECS)
        except Exception as exc:
            self._shutdown(failed_generation=generation)
            raise PluginHostUnavailable(f"plugin host failed to start ({' '.join(argv)}): {exc}") from exc
        logger.info("Plugin host started for %s (pid %s)", self._home, proc.pid)
        return channel

    def _exit_reason(self) -> str:
        proc = self._proc
        code = proc.poll() if proc is not None else None
        if proc is not None and code is None:
            try:
                code = proc.wait(timeout=0.5)  # the pipe closes a moment before the exit status lands
            except subprocess.TimeoutExpired:
                pass
        return (f"the plugin host for this profile exited (code {code}); Hermes restarts it and reloads "
                f"its plugins automatically" if code is not None else "the plugin host is not running")

    def _on_channel_close(self, generation: int, reason: str) -> None:
        if (wake := self._wake) is not None:
            wake.put(None)
        with self._lock:
            if self._stopping or generation != self._generation:
                return  # a deliberate shutdown, or a late close from a host already replaced
            self._handle_exit(generation)

    def _handle_exit(self, generation: int) -> None:
        # Under _lock, the first observer owns the reload as well as the count.
        # A demand start may replace the process before its reader reports EOF.
        if generation <= self._last_failure:
            return
        self._record_failure(generation)
        culprit = self._loading
        keys = [k for k in self._contexts.copy() if k != culprit and k in self._manager._plugins]
        # Do not wait for an exit status while holding the lifecycle lock.
        code = self._proc.poll() if self._proc is not None else None
        logger.warning("Plugin host for %s exited%s%s", self._home, f" (code {code})" if code is not None else "",
                       f" while loading plugin '{culprit}'" if culprit else "")
        if keys:
            threading.Thread(target=self._restart, args=(keys,), daemon=True,
                             name="plugin-host-restart").start()

    def _record_failure(self, generation: int) -> None:
        # Under _lock: EOF, a failed hello and the next caller can all see the same exit.
        if generation > self._last_failure:
            self._last_failure = generation
            now = time.monotonic()
            self._deaths = [t for t in self._deaths if now - t < _RESTART_WINDOW_SECS] + [now]

    def _over_budget(self) -> bool:
        # No new exit will prune the history while starts are blocked.
        deaths = self._deaths
        return (len(deaths) > _RESTART_BUDGET
                and time.monotonic() - deaths[-_RESTART_BUDGET - 1] < _RESTART_WINDOW_SECS)

    def _restart_refused(self, what: str) -> bool:
        if not self._over_budget():
            return False
        logger.error("Plugin host for %s died %d times in %.0fs; not restarting it again (%s)",
                     self._home, len(self._deaths), _RESTART_WINDOW_SECS, what)
        return True

    def _restart(self, keys: list) -> None:
        with self._lock:
            if self._stopping or self._restart_refused("plugins: " + ", ".join(keys)):
                return
            delay = 0.5 * len(self._deaths)
        time.sleep(delay)
        manager = self._manager
        for key in keys:
            loaded = manager._plugins.get(key)
            if loaded is None or not loaded.enabled:
                continue
            manager.unload(key)
            try:
                manager._load_plugin(loaded.manifest)
            except PluginHomeMoved as exc:  # unloaded above: it stays down rather than run under no profile name
                logger.error("Not reloading plugin '%s' after its host exited: %s", key, exc)

    def shutdown(self) -> None:
        self._shutdown()

    def _shutdown(self, failed_generation: Optional[int] = None) -> None:
        with self._lock:
            if failed_generation is not None:
                # Hello runs outside the lock. Never tear down a newer caller's host.
                if self._stopping or failed_generation != self._generation:
                    return
                self._record_failure(failed_generation)
            self._stopping = True
            proc, channel = self._proc, self._channel
            self._proc = self._channel = None
        if channel is not None:
            if channel.closed_reason is None:
                try:
                    channel.call("shutdown", {}, timeout=_SHUTDOWN_GRACE_SECS)
                except Exception:
                    logger.debug("Plugin host shutdown RPC failed; closing the channel", exc_info=True)
            # A read error marks the channel closed without closing its pipes. EOF on stdin
            # lets the interpreter exit even when we can no longer send it a shutdown RPC.
            channel.close("shutdown")
        self._retiring.clear()
        self._held.clear()
        if proc is not None:
            try:
                proc.wait(timeout=_SHUTDOWN_GRACE_SECS)
            except subprocess.TimeoutExpired:
                # The host ignored EOF. ``proc`` may be only its launcher (a Windows venv python.exe, a
                # ``plugins.host.launcher`` wrapper): killing that alone would leave the interpreter running.
                from hermes_cli._subprocess_compat import kill_process_tree  # the rare path pays the import
                kill_process_tree(proc)
                try:
                    proc.wait(timeout=_SHUTDOWN_GRACE_SECS)
                except subprocess.TimeoutExpired:
                    logger.warning("Plugin host for %s (pid %s) outlived its kill", self._home, proc.pid)

    # -- loading ------------------------------------------------------------------------------------
    def load(self, manifest: Any, ctx: Any, *, module_name: Optional[str], entrypoint: bool) -> str:
        """Import ``manifest``'s plugin in the host and replay its registrations onto ``ctx``."""
        from hermes_cli.plugins import PluginContext, manifest_key
        plugin_key = manifest_key(manifest)
        # Claimed before ensure_started() can block on a host start, so a load abandoned at its deadline there
        # cannot take the key back from a newer load of this plugin when it resumes (see the except branch).
        with self._load_lock:
            if ctx._load_abandoned:
                return ""
            load_id = next(self._load_ids)
            self._loads[plugin_key] = load_id
            self._contexts[plugin_key] = ctx
        # Set before the last check below, so a deadline that passes after it always reaches the host.
        ctx._on_abandon = functools.partial(self._abandon_load, plugin_key, load_id)
        params = {
            "plugin_key": plugin_key, "load": load_id, "plugin_id": ctx.plugin_id,
            "name": manifest.name,
            "path": manifest.path, "module_name": module_name, "entrypoint": entrypoint,
            "manifest": {k: getattr(manifest, k, None) for k in (
                "name", "version", "description", "author", "source", "path", "key", "kind",
                "data_namespace")},
            "ctx_methods": sorted(n for n in dir(PluginContext) if not n.startswith("_")),
        }
        try:
            channel = self.ensure_started()
            # After the start: a restart can move the host to another home (a renamed link's old name).
            with _plugin_home_scope(self._serving_home()):
                params["profile_name"] = ctx.profile_name
            with self._load_lock:
                if self._contexts.get(plugin_key) is not ctx:
                    return ""
                if ctx._load_abandoned:
                    # No load was sent, so drop only our claim, not host-side state.
                    self._contexts.pop(plugin_key)
                    self._loads.pop(plugin_key)
                    return ""
                self._loading = plugin_key
            try:
                result = channel.call("load", params)
            finally:
                if self._contexts.get(plugin_key) is ctx:
                    self._loading = None
        except BaseException:
            # register() may have queued host-side on_unload callbacks before raising: run them, as
            # the in-process failure path does, so the failed load leaves nothing behind in the host.
            # Only while this load still owns the key: a deadline-abandoned load can fail after a newer
            # load of the same plugin took it over, and the host's state is keyed by plugin, not load.
            # Best effort: a failing cleanup must not replace the load error being re-raised.
            if self._contexts.get(plugin_key) is ctx:
                try:
                    self._unload(plugin_key)
                except Exception:
                    logger.warning("Plugin '%s' cleanup after a failed load failed", plugin_key, exc_info=True)
            raise
        ctx.on_unload(functools.partial(self._unload, plugin_key))
        if ctx._load_abandoned and self._contexts.get(plugin_key) is ctx:
            # The deadline passed while the host was loading: that ctx ignores on_unload, so release it here.
            self._unload(plugin_key)
        if (result or {}).get("legacy_entry") is True:
            self._manager.legacy_notices.report(plugin_key, manifest.source)
        return str((result or {}).get("module") or module_name or "")

    def _abandon_load(self, plugin_key: str, load_id: int) -> None:
        """Tell the host this load timed out, so it does not start ``setup`` once a stalled import returns.
        Best effort: a host too stuck to answer cannot hold up the loading thread for long."""
        from agent.memory_provider import spawn_context_thread

        channel = self._channel
        if channel is None:
            return

        def notify() -> None:
            try:
                channel.call("abandon_load", {"plugin_key": plugin_key, "load": load_id}, timeout=_ABANDON_ACK_SECS)
            except Exception:
                logger.debug("Plugin host did not confirm the timeout of '%s'", plugin_key, exc_info=True)

        # Its own thread: the pipe write itself blocks when a stuck host has stopped reading.
        worker = spawn_context_thread(notify, name="plugin-host-abandon")
        worker.start()
        worker.join(_ABANDON_ACK_SECS)

    def load_instance(self, plugin_dir: Path, *, module_name: str, base_ref: str, capture: str,
                      ctx: Any = None, before_reload: Optional[Callable[[], None]] = None) -> Any:
        """Load a category plugin (memory provider, context engine, cron scheduler) in the host and
        return a proxy that is an instance of ``base_ref``. ``ctx`` receives its other registrations.

        The proxy outlives a host crash: its next use loads the plugin into the new host (after
        ``before_reload``, which drops the registrations the old load forwarded) and carries on."""
        load = functools.partial(self._load_instance_ref, Path(plugin_dir), module_name=module_name,
                                 base_ref=base_ref, capture=capture, ctx=ctx)
        ref = load()
        if ref is None:
            return None

        def reload() -> dict[str, Any]:
            if self._restart_refused(f"{capture} plugin {Path(plugin_dir).name}"):
                raise PluginHostUnavailable(self._exit_reason())
            if before_reload is not None:
                before_reload()
            fresh = load()
            if fresh is None:
                raise PluginHostUnavailable(f"plugin {Path(plugin_dir).name!r} no longer loads in the plugin host")
            return fresh

        return self._object_proxy(ref, _import_ref(base_ref), reload=reload)

    def _load_instance_ref(self, plugin_dir: Path, *, module_name: str, base_ref: str, capture: str,
                           ctx: Any) -> Optional[dict[str, Any]]:
        channel = self.ensure_started()
        plugin_key = f"{capture}:{Path(plugin_dir).name}"
        if ctx is not None:
            self._contexts[plugin_key] = ctx
        elif capture in {"register_computer_use_provider", "register_context_engine"}:
            from hermes_cli.plugin_sdk import category_context

            owner = category_context(plugin_dir, self._manager)
            if owner is None:
                self._contexts.pop(plugin_key, None)
            else:
                self._contexts[plugin_key] = owner
        from hermes_cli.plugins import PluginContext
        params = {
            # One load per key until it unloads: a fresh instance of the same plugin is not a reload.
            "plugin_key": plugin_key, "load": self._loads.setdefault(plugin_key, next(self._load_ids)),
            "plugin_id": getattr(ctx, "plugin_id", Path(plugin_dir).name),
            "name": Path(plugin_dir).name, "path": str(plugin_dir), "module_name": module_name,
            "base": base_ref, "capture": capture, "forward": ctx is not None,
            "manifest": {"name": Path(plugin_dir).name, "path": str(plugin_dir), "source": "user"},
            "ctx_methods": sorted(n for n in dir(PluginContext) if not n.startswith("_")),
        }
        self._loading = plugin_key
        try:
            ref = channel.call("load_instance", params)
        finally:
            self._loading = None
        if ref is not None:
            ref["generation"] = self._generation
        return ref

    def config_schema(self, path: Path) -> Any:
        """Run a user memory provider's ``config_schema.py`` here and return its ``CONFIG_SCHEMA``."""
        self.ensure_started()
        return self._call("config_schema", {"path": str(path)})

    def profile_call(self, plugin_dir: str, module_name: str, profile: str, attr: str,
                     args: tuple, kwargs: dict, manifest: PluginManifest | None) -> Any:
        """Run a model-provider profile's overridden method / callable field in the host. *manifest*: the
        package's as its proxy loaded (None: it had no valid one), so a later edit on disk never moves a held
        profile to other settings, logins or data."""
        from agent.secret_scope import get_secret
        from hermes_cli.plugin_sdk.services import ModelSecrets, ProfileModelHost

        def loaded() -> PluginManifest:
            if manifest is None:
                raise ValueError("Expected a model-provider manifest when this package loaded")
            return manifest

        def read_secret(name: str) -> str | None:
            return ModelSecrets(loaded(), get_secret).get(name)

        def require_host() -> ModelHost:
            return ProfileModelHost(loaded(), Path(plugin_dir))

        entries = [] if manifest is None else [*manifest.requires_env, *manifest.optional_env]
        env_names = [entry.get("name") if isinstance(entry, dict) else entry for entry in entries]
        identity = None if manifest is None else {  # YAML may read an unquoted name as a date
            "name": "" if manifest.name is None else str(manifest.name),
            "key": "" if manifest.key is None else str(manifest.key),
            "optional_env": [str(name) for name in env_names if name]}
        channel = self.ensure_started()
        ref = -1 - secrets.randbits(128)
        self._host_callables[ref] = _ContinuationRef(read_secret, channel)
        facts = _model_host_refs(require_host)
        self._host_callables.update({fact_ref: _ContinuationRef(fn, channel) for fact_ref, fn in facts.values()})
        try:
            return self._call("profile_call", {"path": plugin_dir, "module_name": module_name, "profile": profile,
                                               "attr": attr, "args": encode(list(args)), "kwargs": encode(kwargs),
                                               "secret_reader": ref, "manifest": identity,
                                               "model_host": {name: fact_ref for name, (fact_ref, _) in facts.items()}},
                              generation=self._generation)
        finally:
            self._host_callables.pop(ref, None)
            for fact_ref, _ in facts.values():
                self._host_callables.pop(fact_ref, None)

    def asgi_request(self, plugin_name: str, dashboard_dir: str, api_file: str, method: str, path: str,
                     query: str, headers: list, body: bytes, *, timeout: Optional[float] = None,
                     authenticated: bool = False, revision: str = "") -> dict[str, Any]:
        """One dashboard ``/api/plugins/<name>/`` request, served by the plugin's router in the host;
        ``TimeoutError`` when no answer comes within ``timeout`` seconds (the host is left running).
        ``revision``: the code revision the dashboard mounted; the host re-imports the API when it
        loaded another one (the plugin was updated)."""
        from hermes_cli.plugin_isolation import refuse_moved_plugin_dir
        self.ensure_started()
        self._dashboards.serve(plugin_name, dashboard_dir)
        # The request waited in its profile's queue, and the host may have just started or have releases to flush
        # first, since the lookup read ``dashboard_dir``: its name is checked right before the host is sent it.
        return self._call("asgi", {"plugin": plugin_name, "dashboard_dir": dashboard_dir, "api_file": api_file,
                                   "method": method, "path": path, "query": query,
                                   "authenticated": authenticated is True, "revision": revision,
                                   "headers": [list(h) for h in headers], "body": encode(body)},
                          timeout=timeout, before_send=lambda: refuse_moved_plugin_dir(dashboard_dir))

    def asgi_load(self, plugin_name: str, dashboard_dir: str, api_file: str, revision: str, *,
                  timeout: Optional[float] = None, promote: bool = False) -> None:
        """Have the host import the plugin's dashboard API at ``revision`` now; raises when it does not
        import (the host keeps serving the version it had). The dashboard validates an update with
        this before it sends ``revision`` with requests and reports the update as live. ``promote``: it
        did, so the version the host had is replaced now rather than at the next request."""
        from hermes_cli.plugin_isolation import refuse_moved_plugin_dir
        self.ensure_started()
        self._dashboards.serve(plugin_name, dashboard_dir)
        self._call("asgi_load", {"plugin": plugin_name, "dashboard_dir": dashboard_dir, "api_file": api_file,
                                 "revision": revision, "promote": promote},
                   timeout=timeout, before_send=lambda: refuse_moved_plugin_dir(dashboard_dir))

    def _unload(self, plugin_key: str) -> None:
        with self._load_lock:
            ctx, load = self._contexts.pop(plugin_key, None), self._loads.pop(plugin_key, None)
        channel = self._channel
        if channel is None or channel.closed_reason is not None:
            return
        if ctx is not None and load is not None:
            self._retiring[plugin_key, load] = self._held[plugin_key, load] = ctx
        reply: dict[str, Any] = {}
        # A forced reload delivers this load's hooks and middleware until it ends: the host keeps them callable,
        # and the load's services usable, until the ``drop_stopped`` queued here.
        keep = self._manager._after_kept_callbacks(functools.partial(self.drop_stopped, kept=True))
        try:
            reply = channel.call("unload", {"plugin_key": plugin_key, "keep": keep}) or {}
        finally:
            self._retiring.pop((plugin_key, load), None)
            for handle_id, handle in list(self._handles.items()):
                if handle.plugin_key == plugin_key:  # released by this unload; it would keep its provider alive
                    self._handles.pop(handle_id, None)
            if not reply.get("held"):
                self._held.pop((plugin_key, load), None)
        if self._held and self._wake is None:
            self._wake = queue.SimpleQueue()
            threading.Thread(target=self._send_releases, args=(channel, self._wake), daemon=True,
                             name="plugin-host-release").start()
        for error in reply.get("errors") or []:
            logger.warning("Plugin '%s' on_unload callback failed in the plugin host: %s", plugin_key, error)

    def drop_stopped(self, kept: bool = False) -> None:
        """After a sweep, or the unload of one plugin: the plugins that are not loaded now were stopped. *kept*:
        the sweep has ended, and with it the delivery of the callbacks it kept."""
        channel = self._channel
        if self._held and channel is not None and channel.closed_reason is None:
            for plugin_key, load in channel.call("drop_stopped", {"kept": kept}) or ():
                self._held.pop((plugin_key, load), None)

    def _send_releases(self, channel: Channel, wake: queue.SimpleQueue) -> None:
        """Tell the host at once when Hermes lets go of an object, not with the next call: letting go of an
        unloaded load's last one is what ends that load."""
        while channel.closed_reason is None:
            try:
                self._flush_releases(channel)
            except PluginHostUnavailable:
                return
            wake.get()

    def _flush_releases(self, channel: Channel, timeout: Optional[float] = None) -> None:
        if self._releases:
            released, self._releases = self._releases, []
            for plugin_key, load in channel.call("release", {"refs": released}, timeout=timeout) or ():
                self._held.pop((plugin_key, load), None)

    # -- parent -> host -----------------------------------------------------------------------------
    def _call(self, method: str, params: dict[str, Any], *, generation: Optional[int] = None,
              timeout: Optional[float] = None, returns: Any = None,
              before_send: Optional[Callable[[], None]] = None) -> Any:
        """``returns`` is the type a core ABC declares for the result; the reply is rebuilt as it. ``before_send``
        runs once the queued releases are flushed, right before *method* is sent."""
        channel = self._channel
        deadline = time.monotonic() + timeout if timeout is not None else None
        try:
            if channel is None:
                raise PluginHostUnavailable("not started")
            if generation is not None and generation != self._generation:
                raise PluginHostUnavailable("this object belonged to a plugin host process that has exited")
            self._flush_releases(channel, timeout)
            if before_send is not None:
                before_send()
            timeout = max(0, deadline - time.monotonic()) if deadline is not None else None
            resolve = functools.partial(self._resolve_result_ref, base=_host_object_base(returns))
            return restore(decode(channel.call(method, params, timeout=timeout), resolve), returns)
        except PluginHostUnavailable as exc:
            raise PluginHostUnavailable(self._exit_reason()) from exc

    def _release(self, generation: int, ref: int, collected: bool = True) -> None:
        """Finalizer of an object proxy (any thread, GC time): queue only (see ``_send_releases``). Not *collected*:
        Hermes is done with the object, which someone may still call until its plugin's load is unloaded."""
        if generation == self._generation:
            self._releases.append((ref, collected))
            if (wake := self._wake) is not None:
                wake.put(None)

    def invoke(self, ref: int, args: tuple, kwargs: dict, *, generation: Optional[int] = None,
               returns: Optional[type] = None) -> Any:
        continuations = {name: kwargs[name] for name in _CONTINUATIONS if callable(kwargs.get(name))}
        if not continuations:
            return self._call("invoke", {"ref": ref, "args": encode(list(args)), "kwargs": encode(kwargs),
                                         "report_delivery": on_event_delivered.get() is not None},
                              generation=generation, returns=returns)
        # A continuation must not be guessable from a provider callback's sequential ref.
        ids = {name: -1 - secrets.randbits(128) for name in continuations}
        for name, fn in continuations.items():
            self._host_callables[ids[name]] = _ContinuationRef(fn, self._channel)
        try:
            def encode_continuation(value: Any) -> Optional[dict]:
                name = next((name for name, fn in continuations.items() if value is fn), None)
                return None if name is None else {"__callable__": ids[name], "name": name}

            return self._call("invoke", {"ref": ref, "args": encode(list(args)),
                                         "kwargs": encode(kwargs, encode_continuation)}, generation=generation)
        finally:
            for callback_id in ids.values():
                self._host_callables.pop(callback_id, None)

    def obj_invoke(self, slot: _ObjectSlot, method: str, args: tuple, kwargs: dict, returns: Any = None) -> Any:
        ref, generation = slot.live()
        return self._call("obj_invoke", {"ref": ref, "method": method,
                                         "args": encode(list(args), self._callable_refs()),
                                         "kwargs": encode(kwargs, self._callable_refs())},
                          generation=generation, returns=returns)

    def _callable_refs(self) -> Callable[[Any], Optional[dict]]:
        """Refs for one ``obj_invoke``: a host-side callable in the call's arguments (``notice_callback``)
        registers so the hosted provider can call it back through ``host_invoke``. Held weakly — a bound
        callback dies with its receiver (a gateway's per-turn agent), so nothing is pinned, no later
        call has to release an earlier one, and a stored stale callback resolves to the released no-op
        on the child side."""
        def refs(obj: Any) -> Optional[dict]:
            if not callable(obj) or isinstance(obj, type):
                return None
            try:
                entry: Any = weakref.WeakMethod(obj)
            except TypeError:
                try:
                    entry = weakref.ref(obj)
                except TypeError:
                    entry = _StrongRef(obj)  # an unweakrefable callable is held strongly
            if len(self._host_callables) > 256:
                self._purge_dead_host_callables()
            ref_id = next(self._host_callable_ids)
            self._host_callables[ref_id] = entry
            return {"__callable__": ref_id, "async": is_async_callable(obj),
                    "name": getattr(obj, "__name__", "callback")}

        return refs

    def _purge_dead_host_callables(self) -> None:
        for ref_id, entry in list(self._host_callables.items()):
            if entry() is None:
                self._host_callables.pop(ref_id, None)

    def obj_getattr(self, slot: _ObjectSlot, name: str, returns: Any = None) -> Any:
        ref, generation = slot.live()
        value = self._call("obj_getattr", {"ref": ref, "name": name}, generation=generation, returns=returns)
        if isinstance(value, dict) and set(value) == {"__missing__"}:
            raise AttributeError(name)
        return value

    def obj_setattr(self, slot: _ObjectSlot, name: str, value: Any) -> None:
        ref, generation = slot.live()
        self._call("obj_setattr", {"ref": ref, "name": name, "value": encode(value)}, generation=generation)

    # -- host -> parent -----------------------------------------------------------------------------
    def _context_for_origin(self, origin: Optional[int]) -> contextvars.Context:
        channel = self._channel
        caller = channel.context_of(origin) if channel is not None else None
        context = (caller or self._base_context).copy()
        if caller is not None and not caller:
            # A fresh thread's context is empty: it needs the base's home binding, but a caller is waiting.
            from hermes_cli.plugin_sdk.backends import no_caller
            context.run(no_caller.set, False)
        sender = channel.thread_of(origin) if channel is not None else None
        if sender is not None:
            # The host call is served on a fresh thread while the tool's own thread waits on the plugin:
            # a Stop aimed at that thread must reach waits inside it (``ctx.request_client``).
            from tools.context import acting_for_tid
            if context.run(acting_for_tid.get) is None:
                context.run(acting_for_tid.set, sender)
        return context

    def _handle(self, method: str, params: dict[str, Any], _origin: Optional[int]) -> Any:
        if method == "ctx":
            return self._serve_ctx(params)
        if method == "facade":
            return self._serve_facade(params)
        if method == "session_event":
            return self._serve_session_event(params)
        if method == "dashboard":
            return self._dashboards.handle(params)
        if method == "interrupted":
            from tools.context import is_interrupted
            return is_interrupted()
        if method == "dispose":
            handle = self._handles.pop(int(params["handle"]), None)
            if handle is not None:
                handle.dispose()
            return None
        if method == "host_invoke":
            return self._serve_host_invoke(params, _origin)
        if method == "event_delivered":  # served in the context of the hook call it reports on
            return event_delivered()
        raise ValueError(f"unknown plugin host request {method!r}")

    def _serve_host_invoke(self, params: dict[str, Any], origin: Optional[int] = None) -> Any:
        """A hosted provider calling a host-side callable that crossed inside a call's arguments
        (``notice_callback``). Arguments are rebuilt as the callback's declared parameter types, so
        the ``AgentNotice`` a provider sent arrives as the real dataclass, not a ``Record``."""
        entry = self._host_callables.get(int(params["ref"]))
        if isinstance(entry, _ContinuationRef) and not entry.belongs_to(self._channel, origin):
            raise HostCallableReleased("unrelated middleware invocation")
        fn = entry() if entry is not None else None
        if fn is None:
            raise HostCallableReleased("plugin host callable was released")
        args = decode(params.get("args") or [], self._resolve_ref)
        kwargs = decode(params.get("kwargs") or {}, self._resolve_ref)
        args, kwargs = restore_callback_arguments(fn, args, kwargs)
        with self._callback_home(origin):
            result = fn(*args, **kwargs)
            if asyncio.iscoroutine(result):
                result = _run_on_gateway_loop(result)
            return self._encode_for_host(result)

    def _callback_home(self, origin: Optional[int]) -> Any:
        """What a host-side callable runs under: the context of the caller waiting on the plugin, else (the
        plugin's own thread) the profile's current name, refused like a ``ctx`` request once none leads there.
        ``_base_context``, which a request with no caller is served in, is bound to the name the host started under."""
        if self._channel is not None and self._channel.context_of(origin) is not None:
            return contextlib.nullcontext()
        home = self._serving_home()
        if home == self._home:
            return contextlib.nullcontext()
        from agent.runtime_scope import bind_state, scope_for_profile
        from agent.secret_scope import build_profile_secret_scope, is_multiplex_active
        if not is_multiplex_active():
            return _plugin_home_scope(home)
        return bind_state(scope_for_profile(home), secrets=build_profile_secret_scope(home), terminal=False)

    def _plugin_ctx(self, params: dict[str, Any]) -> tuple[Any, bool, bool]:
        """The caller's ctx, whether the load it names may still use it, and whether that load is only
        running its cleanup."""
        plugin_key, load = str(params.get("plugin")), params.get("load")
        retiring = self._retiring.get((plugin_key, load))
        if retiring is not None:
            return retiring, True, True
        held = self._held.get((plugin_key, load))
        if held is not None:
            return held, True, False
        ctx = self._contexts.get(plugin_key)
        if ctx is None and plugin_key.startswith(self._dashboards.PREFIX):
            raise RuntimeError(DISPOSED_ERROR)
        if ctx is None:
            raise LookupError(f"plugin {params.get('plugin')!r} is not loaded in this host")
        return ctx, load == self._loads.get(plugin_key), False

    def _serve_ctx(self, params: dict[str, Any]) -> Any:
        from hermes_cli.plugin_isolation import (
            HOST_OBJECT_BASES, HOST_SKIPPED_CTX_METHODS, HOST_UNSUPPORTED_CTX_METHODS, HOST_UNSUPPORTED_HOOKS,
        )
        ctx, live, retiring = self._plugin_ctx(params)
        method = str(params.get("method") or "")
        # register() may already be running when its deadline expires. Its remote context
        # must not register against a later load of the same plugin. Cleanup, and an object still held, may
        # use the ctx, but what they register would outlive the load: its registrations are already released.
        unloaded = retiring or (params.get("plugin"), params.get("load")) in self._held
        if not live or (unloaded and (method.startswith("register_") or method == "subscribe")):
            return None
        if (method.startswith("_") or method in HOST_UNSUPPORTED_CTX_METHODS
                or method in HOST_SKIPPED_CTX_METHODS or method in {"on_unload", "spawn_task"}):
            raise PluginHostUnsupported(f"ctx.{method}() cannot be called across the plugin host")
        base = _import_ref(HOST_OBJECT_BASES[method]) if method in HOST_OBJECT_BASES else None
        resolve = functools.partial(self._resolve_ref, base=base)
        args = decode(params.get("args") or [], resolve)
        kwargs = decode(params.get("kwargs") or {}, resolve)
        if method == "register_skill_catalog":
            from hermes_cli.skill_catalog.identity import Descriptor
            tagged, = args
            descriptor = Descriptor.from_wire(tagged["catalog_descriptor"])
            provider = tagged["object_ref"]
            if base is None or not isinstance(provider, base):
                raise ValueError("Invalid catalog reference.")
            object.__setattr__(provider, "_skill_catalog_descriptor", descriptor)
            args = [provider]
        if method == "register_hook":
            hook = args[0] if args else kwargs.get("hook_name")
            reason = HOST_UNSUPPORTED_HOOKS.get(hook)
            if reason:
                raise PluginHostUnsupported(f"Hook {hook!r} cannot run in the plugin host: {reason}")
        # The host reads its plugin's locale files and sends the catalog (RemotePluginContext); a
        # path here would be a file this process opens for the plugin, outside the host's launcher.
        if method == "register_locale_dir" or (method == "register_locale" and not isinstance(
                args[1] if len(args) > 1 else kwargs.get("source"), dict)):
            raise PluginHostUnsupported(f"ctx.{method}() takes a catalog, not a path, across the plugin host")
        with _plugin_home_scope(self._serving_home(retiring)):
            result = getattr(ctx, method)(*args, **kwargs)
        return self._encode_for_host(result)

    def _serve_session_event(self, params: dict[str, Any]) -> bool:
        """A hosted plugin's ``emit_plugin_session_event``: looked up in this host's profile, the one
        every plugin it runs belongs to (a plugin thread's call has no caller scope of its own).

        Sent as the plugin whose code made the call (``plugin``, in its load ``load``); False, as before
        this was forwarded, unless that load is the plugin's current one and ``plugin_id`` is its own."""
        from hermes_cli.plugin_events import emit_plugin_session_event
        plugin = str(params.get("plugin") or "")
        load = params.get("load")
        ctx = self._held.get((plugin, load)) or (self._contexts.get(plugin) if load == self._loads.get(plugin) else None)
        if ctx is None or getattr(ctx, "plugin_id", None) != params.get("plugin_id"):
            logger.warning("Plugin host session event %r refused: sender %r (load %r) is not that loaded plugin",
                           params.get("plugin_id"), params.get("plugin"), params.get("load"))
            return False
        with _plugin_home_scope(self._serving_home()):
            return emit_plugin_session_event(str(params.get("plugin_id")), params.get("session_id", ""),
                                             str(params.get("event")), params.get("payload"))

    def _serve_facade(self, params: dict[str, Any]) -> Any:
        from hermes_cli.plugin_isolation import HOST_REMOTE_FACADES
        ctx, live, retiring = self._plugin_ctx(params)
        # A ctx kept from an earlier load must not read or write the current load's state. Refused, not
        # answered with None: the plugin would take a dropped write for a saved one.
        if params.get("load") is None or not live:
            raise HostCallableReleased(f"plugin {params.get('plugin')!r} was reloaded; this ctx is no longer valid")
        facade, method = str(params.get("facade") or ""), str(params.get("method") or "")
        if facade not in HOST_REMOTE_FACADES or method.startswith("_"):
            raise PluginHostUnsupported(f"ctx.{facade}.{method} is not available in the plugin host")
        with _plugin_home_scope(self._serving_home(retiring)):
            target = getattr(getattr(ctx, facade), method)
            if not callable(target):
                return self._encode_for_host(target)
            if params.get("probe"):
                return {"__method__": True, "async": inspect.iscoroutinefunction(target)}
            args = decode(params.get("args") or [], self._resolve_ref)
            kwargs = decode(params.get("kwargs") or {}, self._resolve_ref)
            result = target(*args, **kwargs)
            if asyncio.iscoroutine(result):
                result = _run_on_gateway_loop(result)
            return self._encode_for_host(result)

    def _encode_for_host(self, value: Any) -> Any:
        from hermes_cli.plugins_ledger import PluginRegistration

        def refs(obj: Any) -> Optional[dict]:
            if isinstance(obj, PluginRegistration):
                handle_id = next(self._handle_ids)
                self._handles[handle_id] = obj
                return {"__handle__": handle_id, "kind": obj.kind, "key": obj.key}
            return None

        return encode(value, refs)

    # -- proxies ------------------------------------------------------------------------------------
    def _resolve_ref(self, ref: dict[str, Any], base: Optional[type] = None) -> Any:
        if "__callable__" in ref:
            return self._callable_proxy(ref, returns=base)
        if "__object__" in ref:
            if base is None:
                raise PluginHostUnsupported(f"a {ref.get('type', 'plugin')} object cannot be passed here "
                                            "across the plugin host")
            return self._object_proxy(ref, base)
        raise PluginHostUnsupported("registration handles are owned by the plugin host")

    def _resolve_result_ref(self, ref: dict[str, Any], base: Optional[type] = None) -> Any:
        """A provider object a hosted method returned (``ContextEngine.clone_for_agent``): a proxy when
        the contract declares that provider type, otherwise a placeholder (and the host drops it)."""
        if "__object__" in ref and base is None:
            self._release(self._generation, int(ref["__object__"]))
            return Opaque(str(ref.get("type") or "object"))
        return self._resolve_ref(ref, base)

    def _callable_proxy(self, ref: dict[str, Any], returns: Optional[type] = None) -> Callable[..., Any]:
        ref_id, generation = int(ref["__callable__"]), self._generation

        async def async_proxy(*args: Any, **kwargs: Any) -> Any:
            return await asyncio.to_thread(self.invoke, ref_id, args, kwargs, generation=generation)

        def sync_proxy(*args: Any, **kwargs: Any) -> Any:
            return self.invoke(ref_id, args, kwargs, generation=generation, returns=returns)

        if "sdk_middleware" in ref:
            return SdkMiddleware(ref["sdk_middleware"], sync_proxy)
        proxy: Any = async_proxy if ref.get("async") else sync_proxy
        signature = signature_from(ref.get("sig"))
        if signature is not None:
            proxy.__signature__ = signature  # type: ignore[attr-defined]
        proxy.__name__ = str(ref.get("name") or "callback")
        proxy.__qualname__ = str(ref.get("qualname") or proxy.__name__)
        # Tool override policy and hook attribution key on the defining module.
        proxy.__module__ = str(ref.get("module") or __name__)
        proxy.__hermes_plugin_host_ref__ = ref_id  # type: ignore[attr-defined]
        return proxy

    def _object_proxy(self, ref: dict[str, Any], base: type,
                      reload: Optional[Callable[[], dict[str, Any]]] = None) -> Any:
        """An instance of ``base`` whose methods and public attributes live in the host. Attributes
        Hermes assigns go to the plugin's object when they can cross; live handles stay local."""
        host = self
        slot = _ObjectSlot(self, ref, reload)
        # Members the contract keeps on the Hermes side (``ContextEngine._host_owned_members``) resolve on the
        # proxy through ``base``: what they hold cannot cross back from the plugin host.
        host_owned: frozenset[str] = frozenset(getattr(base, "_host_owned_members", ()))
        live: set[str] = {str(name) for name in ref.get("live") or () if name not in host_owned}
        namespace: dict[str, Any] = {}
        for name, meta in (ref.get("methods") or {}).items():
            if name not in host_owned:
                namespace[name] = _method_proxy(host, slot, name, meta, declared_return(base, name))

        def __getattribute__(self_: Any, name: str) -> Any:
            if name in live:
                return host.obj_getattr(slot, name, declared_return(base, name))
            return object.__getattribute__(self_, name)

        def __getattr__(self_: Any, name: str) -> Any:
            if name.startswith("_"):
                raise AttributeError(name)
            try:
                return host.obj_getattr(slot, name)
            except PluginHostUnavailable as exc:  # ``hasattr``/``getattr(x, n, None)`` probes stay probes
                raise AttributeError(name) from exc

        def __setattr__(self_: Any, name: str, value: Any) -> None:
            if not name.startswith("_") and not _holds_live_handle(value):
                host.obj_setattr(slot, name, value)
                live.add(name)
                return
            live.discard(name)
            object.__setattr__(self_, name, value)

        namespace.update(__getattribute__=__getattribute__, __getattr__=__getattr__, __setattr__=__setattr__,
                         __module__=__name__, __hermes_plugin_host_ref__=slot,
                         __repr__=lambda self_: f"<plugin-host {ref.get('type')} #{slot.ref}>")
        cls = type(f"Hosted{ref.get('type') or base.__name__}", (base,), namespace)
        cls.__abstractmethods__ = frozenset()
        proxy = object.__new__(cls)
        slot.track(proxy)
        return proxy


class _ObjectSlot:
    """Which host object (id + host generation) a proxy addresses; re-resolved after a host restart
    when the proxy knows how to load its plugin again."""

    def __init__(self, host: PluginHost, ref: dict[str, Any], reload: Optional[Callable[[], dict[str, Any]]]):
        self._host, self._reload = host, reload
        self.owner = ref.get("owner")  # the plugin and load that handed it out
        self.ref, self.generation = int(ref["__object__"]), int(ref.get("generation") or host._generation)
        self._finalizer: Optional[weakref.finalize] = None
        self._proxy: Optional[weakref.ref] = None

    def track(self, proxy: Any) -> None:
        self._proxy = weakref.ref(proxy)
        self._finalizer = weakref.finalize(proxy, self._host._release, self.generation, self.ref)

    def live(self) -> tuple:
        if (self.generation != self._host._generation or not self._host.alive) and self._reload is not None:
            fresh = self._reload()
            if self._finalizer is not None:
                self._finalizer.detach()
            self.ref, self.generation = int(fresh["__object__"]), int(fresh["generation"])
            proxy = self._proxy() if self._proxy is not None else None
            if proxy is not None:
                self.track(proxy)
        return self.ref, self.generation

    def let_go(self) -> None:
        self._host._release(self.generation, self.ref, collected=False)

    def retired(self) -> bool:
        """The plugin was reloaded, disabled or removed since it made this object, or its host process ended. Not
        while that reload is still running: there is no replacement yet."""
        if self.owner is None or self._reload is not None:
            return False
        if self.generation != self._host._generation or not self._host.alive:
            return True
        plugin, load = self.owner
        return self._host._loads.get(plugin) != load and not self._host.reloading()


class _StrongRef:
    """A strong reference with :class:`weakref.ref`'s call shape, for callables that cannot be
    referenced weakly (a ``functools.partial``); it never reads as released."""

    __slots__ = ("_obj",)

    def __init__(self, obj: Any):
        self._obj = obj

    def __call__(self) -> Any:
        return self._obj


def _model_host_refs(host: Callable[[], ModelHost]) -> dict[str, tuple[int, Callable[..., object]]]:
    """A fresh ref for each fact a hosted model package reads from this process, resolved when asked."""
    facts: dict[str, Callable[..., object]] = {
        "login_dir": lambda: host().login_dir(),
        "inherited_login_dir": lambda: host().inherited_login_dir(),
        "cli_prefix": lambda: host().cli_prefix(),
        "owner_setting": lambda key: host().owner_setting(key),
        "plugin_setting": lambda key: host().plugin_setting(key),
        "process_env": lambda keep: host().process_env(tuple(keep)),
        "env_present": lambda names: host().env_present(tuple(names)),
        "logins": lambda provider, operation, arguments: host().logins(provider, operation, arguments),
        "serves_other_profile": lambda: host().serves_other_profile(),
        "owner_secret": lambda name: host().owner_secret(name),
        "is_owner_path": lambda name, path: host().is_owner_path(name, path),
    }
    return {name: (-1 - secrets.randbits(128), fn) for name, fn in facts.items()}


class _ContinuationRef(_StrongRef):
    """The sender is blocked on exactly one call for the lifetime of this ref."""

    def __init__(self, fn: Callable, channel: Optional[Channel]):
        super().__init__(fn)
        self.channel = channel
        self.sender = threading.get_ident()

    def belongs_to(self, channel: Optional[Channel], origin: Optional[int]) -> bool:
        return channel is not None and channel is self.channel and channel.thread_of(origin) == self.sender


def _holds_live_handle(value: Any) -> bool:
    """True when ``value`` would reach the host only as an opaque placeholder (an agent, a client)."""
    found = False

    def refs(obj: Any) -> Optional[dict]:
        nonlocal found
        if callable(obj) or not (dataclasses.is_dataclass(obj) or hasattr(obj, "model_dump")):
            found = True
        return None

    encoded = encode(value, refs)
    return found or (isinstance(encoded, dict) and "__opaque__" in encoded)


def is_hosted_object(obj: Any) -> bool:
    """``obj`` is a proxy for a plugin object whose code runs in the plugin host (``plugins.isolation:
    host``): its methods run there and anything they return that is not plain data arrives as an
    :class:`Opaque` placeholder."""
    return "__hermes_plugin_host_ref__" in vars(type(obj))


def is_retired_object(obj: Any) -> bool:
    """``obj`` is a hosted object its plugin no longer stands behind (:meth:`_ObjectSlot.retired`): whoever
    keeps one asks the plugin's current provider for a new one."""
    return is_hosted_object(obj) and type(obj).__hermes_plugin_host_ref__.retired()


def let_go_of_object(obj: Any) -> None:
    """Hermes is done with *obj*: from now on it does not keep its load, and that load's services, past an
    unload. Until then a reply still being written can go out through it."""
    if is_hosted_object(obj):
        type(obj).__hermes_plugin_host_ref__.let_go()


def _run_on_gateway_loop(coro: Any) -> Any:
    """A facade coroutine (``platform_actions``) uses adapters bound to the gateway's event loop, so
    it runs there when a gateway is up; otherwise on a private loop. Always called off-loop (a
    channel thread), never from the loop itself."""
    try:
        from gateway.run import _gateway_runner_ref
        runner = _gateway_runner_ref()
    except Exception:
        runner = None
    loop = getattr(runner, "_gateway_loop", None)
    if loop is not None and loop.is_running() and not loop.is_closed():
        return asyncio.run_coroutine_threadsafe(coro, loop).result()
    return asyncio.run(coro)


def _method_proxy(host: PluginHost, slot: _ObjectSlot, name: str, meta: dict[str, Any],
                  returns: Any) -> Callable[..., Any]:
    async def async_method(self_: Any, *args: Any, **kwargs: Any) -> Any:
        return await asyncio.to_thread(host.obj_invoke, slot, name, args, kwargs, returns)

    def sync_method(self_: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(self_, SkillCatalogProvider):
            request, = args
            remaining = max(0, request['context']['deadline_ms'] / 1000 - time.time())
            ref, generation = slot.live()
            return host._call("obj_invoke", {"ref": ref, "method": name,
                "args": encode(list(args)), "kwargs": encode(kwargs)}, generation=generation,
                returns=returns, timeout=remaining)
        return host.obj_invoke(slot, name, args, kwargs, returns)

    method: Any = async_method if meta.get("async") else sync_method
    method.__name__ = method.__qualname__ = name
    signature = signature_from(meta.get("sig"))
    if signature is not None:  # callers introspect accepted kwargs; bound access drops ``self`` again
        self_param = inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD)
        method.__signature__ = signature.replace(parameters=[self_param, *signature.parameters.values()])
    return method


def _host_object_base(hint: Any) -> Optional[type]:
    """``hint`` when it is a provider ABC a hosted object may stand in for (``HOST_OBJECT_BASES``)."""
    from hermes_cli.plugin_isolation import loaded_host_bases
    if hint is not None and "agent.terminal_env_provider" in sys.modules:
        from agent.terminal_env_provider import HostSandbox, TerminalEnvironment
        if hint is TerminalEnvironment:
            return HostSandbox
    if isinstance(hint, type) and any(hint is base for base in loaded_host_bases()):
        return hint
    return None


def _import_ref(ref: str) -> type:
    module, attr = ref.split(":")
    return getattr(importlib.import_module(module), attr)


def _pump_stderr(proc: subprocess.Popen, label: str) -> None:
    """Plugin output and host logs go to the Hermes log, tagged with the host's profile."""
    stream = proc.stderr
    if stream is None:
        return
    for raw in iter(stream.readline, b""):
        line = raw.decode("utf-8", "replace").rstrip()
        if line:
            logger.info("plugin host [%s]: %s", label, line)

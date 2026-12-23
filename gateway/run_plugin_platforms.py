"""``reconcile-plugin-platforms``: apply ONE plugin's platform changes, from that plugin's own dashboard.

The same diff as ``reconcile-platforms`` (:mod:`gateway.run_platform_reconcile`), cut down to the platforms
whose current registration the plugin owns. Everything else the profile's files may hold (another plugin's
edited platform, a built-in one, a plugin the new credentials would install) is neither applied nor
acknowledged: the watcher's next tick still sees it as a change.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from gateway.run_platform_reconcile import (
    _VERB_WAIT_SECS, PlatformConfigUnreadable, _platform_owner, _receipt, _runner_read_env, _unreadable_receipt,
    declared_platform_env, foreign_env_prefixes, load_platform_config_strict, plan_platform_changes,
    publish_runner_owned_settings, requested_profile,
)
from hermes_cli.profile_env import invalidate_env_file_cache


def _owned(plugin_key: str, known: Iterable[Any]) -> set:
    """The platforms ``plugin_key`` registers, by the registrations alone: *known* are the ones this gateway
    already runs or tried. Reads no configuration. Call inside the profile's scope."""
    from gateway.config import Platform
    from gateway.platform_registry import platform_registry
    from hermes_cli.plugins import discover_plugins, settled_plugin_registrations
    discover_plugins()  # idempotent
    with settled_plugin_registrations():
        names = {p.value for p in known} | platform_registry.registered_names()
        return {Platform(name) for name in names if _platform_owner(name) == plugin_key}


def _env_owner(plugin_key: str, owned: set) -> Callable[[str], bool]:
    """Whether an env name belongs to the *owned* platforms: their prefixes and the names their entries or
    ``plugin_key``'s manifest declare, except one that a longer (or, for a declared name, any) prefix of
    another platform or of Hermes claims, or, for a manifest's name, another plugin's entry. Call inside the profile's scope."""
    from gateway.platform_registry import platform_registry
    from hermes_cli.plugins import settled_plugin_registrations
    from hermes_cli.profile_channels import platform_env_prefixes
    names = {p.value for p in owned}
    mine = {prefix for name in names for prefix in platform_env_prefixes(name)}
    others = foreign_env_prefixes(names)
    declared: set = set()
    with settled_plugin_registrations():
        for entry in filter(None, map(platform_registry.get, names)):
            declared |= {*_runner_read_env(entry), *(entry.own_policy_env or ()),
                         *declared_platform_env(entry, plugin_key)}

    def longest(name: str, prefixes: Iterable[str]) -> int:
        return max((len(p) for p in prefixes if name.startswith(p)), default=0)

    def owns(name: str) -> bool:
        own = longest(name, mine)
        return (own > 0 or name in declared) and own >= longest(name, others)

    return owns


async def reconcile_plugin_platforms(runner: Any, profile_name: Optional[str], plugin_key: str) -> dict:
    """Loop thread. The receipt of what this applied, also recorded for the next ``reconcile-platforms`` answer."""
    from gateway.run_sessions_only import SESSIONS_ONLY_RECONCILE_ERROR, runner_sessions_only
    if not getattr(runner, "_running", False):
        return {"applied": False, "pending": True, "error": "gateway is not running yet"}
    if runner_sessions_only(runner):
        return {"applied": False, "error": SESSIONS_ONLY_RECONCILE_ERROR}
    primary = getattr(runner, "_primary_profile_name", None) or "default"
    async with runner._reconcile_lock():
        if profile_name not in (None, primary):
            return await _reconcile_secondary(runner, profile_name, plugin_key)
        if not runner._primary_config_is_file_backed():
            return {"applied": False, "error": "this gateway runs an explicit config, not the profile's files"}
        return await _reconcile_primary(runner, primary, plugin_key)


async def _reconcile_primary(runner: Any, primary: str, plugin_key: str) -> dict:
    home = runner._primary_platform_home()
    built = getattr(runner, "_primary_build_prints", None)
    if built is None:
        built = runner._primary_build_prints = {}
    live = {*runner.adapters, *(getattr(runner, "_failed_platforms", None) or {})}
    known = {*built, *live}

    def read() -> tuple:
        from contextlib import nullcontext
        from gateway.run import _profile_runtime_scope
        with _profile_runtime_scope(home) if runner._multiplex_on() else nullcontext():
            owned = _owned(plugin_key, known)
            if not owned:
                return None, {}, owned, {}
            owns_env = _env_owner(plugin_key, owned)
        fresh, wanted, blocked, _installed = runner._read_primary_platforms(home, [], owns_env)
        return fresh, wanted, owned, blocked

    try:
        fresh, wanted, owned, blocked = await runner._run_housekeeping_in_executor(read)
    except PlatformConfigUnreadable as exc:
        return _unreadable_receipt(primary, exc, runner._primary_platform_states())
    if not owned:
        return _receipt(primary, (), (), (), runner._primary_platform_states(), {})
    # Only this read's verdict on the plugin's own platforms: the others' reasons are the last full read's.
    names = {p.value for p in owned}
    previous = getattr(runner, "_primary_blocked_platforms", None) or {}
    runner._primary_blocked_platforms = {**{n: why for n, why in previous.items() if n not in names},
                                         **{n: why for n, why in blocked.items() if n in names}}
    plan = plan_platform_changes({p: bp for p, (_c, bp) in wanted.items() if p in owned},
                                 {p: bp for p, bp in built.items() if p in owned}, live)
    for platform in plan.forget:
        built.pop(platform, None)
    publish_runner_owned_settings({p: c for p, c in runner.config.platforms.items() if p in owned}, fresh.platforms)
    try:
        await runner._execute_primary_plan(plan, fresh, wanted, built, f"plugin {plugin_key}")
    finally:
        runner._primary_platform_plan = None
    return runner._recorded(_receipt(primary, plan.start, plan.restart, plan.stop, runner._primary_platform_states(),
                                     dict(getattr(runner, "_primary_blocked_platforms", None) or {})))


async def _reconcile_secondary(runner: Any, name: str, plugin_key: str) -> dict:
    home = (runner._served_profile_homes or {}).get(name)
    if home is None or name not in (getattr(runner, "_profile_configs", None) or {}):
        return {"applied": False, "error": f"profile '{name}' is not served by this gateway"}
    home = Path(home)
    known = {*((getattr(runner, "_profile_build_prints", None) or {}).get(name) or {}),
             *runner._secondary_running_platforms(name)}

    def read() -> tuple:
        from gateway.run import _own_policy_open_startup_violation, _profile_runtime_scope
        with _profile_runtime_scope(home):
            owned = _owned(plugin_key, known)
        if not owned:
            return None, owned, None
        invalidate_env_file_cache(home / ".env")
        with _profile_runtime_scope(home):
            fresh = load_platform_config_strict()
            return fresh, owned, _own_policy_open_startup_violation(fresh)

    try:
        fresh, owned, violation = await runner._run_housekeeping_in_executor(read)
    except PlatformConfigUnreadable as exc:
        return _unreadable_receipt(name, exc, runner._secondary_platform_states(name))
    if not owned:
        return _receipt(name, (), (), (), runner._secondary_platform_states(name), {})
    if violation:  # the profile's own rescan parks it for this
        return {"applied": False, "profile": name, "error": f"profile '{name}' enables {violation}"}
    from gateway.run_adapters_recovery import _SecondaryConnectBatch
    wanted = await runner._secondary_wanted_prints(home, {p: c for p, c in fresh.platforms.items() if p in owned})
    before = runner._open_profile_receipts([], [name])
    claimed = runner._live_resource_claims(getattr(runner, "_primary_profile_name", None) or "default")
    batch = _SecondaryConnectBatch()
    await runner._execute_secondary_plan(name, home, fresh, wanted, claimed, batch, among=owned)
    await runner._connect_staged_profile_adapters(batch, claimed)
    return runner._close_profile_receipts(before, {})[name]


def reconcile_plugin_platforms_verb(runner: Any, loop: asyncio.AbstractEventLoop):
    """Control-socket ``reconcile-plugin-platforms`` ``{"home": <profile home>, "plugin": <plugin key>}``. Runs on
    the socket executor; an apply longer than the verb's window goes on and answers ``pending``."""

    def _handler(params: Optional[dict] = None) -> dict:
        params = params or {}
        plugin_key = params.get("plugin")
        if not isinstance(plugin_key, str) or not plugin_key:
            return {"applied": False, "error": "a plugin key is required"}
        name, refused = requested_profile(runner, params)
        if refused is not None:
            return refused
        future = asyncio.run_coroutine_threadsafe(reconcile_plugin_platforms(runner, name, plugin_key), loop)
        try:
            return future.result(timeout=_VERB_WAIT_SECS)
        except concurrent.futures.TimeoutError:
            return {"applied": True, "pending": True}

    return _handler

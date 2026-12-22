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
    load_platform_config_strict, plan_platform_changes, publish_runner_owned_settings, requested_profile,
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


def _env_owner(owned: set) -> Callable[[str], bool]:
    """Whether an env name belongs to the *owned* platforms: their prefixes and the names their entries declare,
    except one that a longer (or, for a declared name, any) prefix of another platform or of Hermes claims."""
    from gateway.config import Platform
    from gateway.platform_registry import platform_registry
    from hermes_cli.profile_channels import platform_env_prefixes
    mine = {prefix for p in owned for prefix in platform_env_prefixes(p.value)}
    names = {p.value for p in Platform} | platform_registry.registered_names()
    others = {prefix for name in names - {p.value for p in owned} for prefix in platform_env_prefixes(name)}
    others |= {"GATEWAY_", "HERMES_"}
    declared: set = set()
    for entry in filter(None, (platform_registry.get(p.value) for p in owned)):
        declared |= {*_runner_read_env(entry), *(entry.own_policy_env or ()),
                     *(n for n in entry.required_env if isinstance(n, str))}

    def longest(name: str, prefixes: set) -> int:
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
                return None, {}, owned
            owns_env = _env_owner(owned)
        fresh, wanted, _blocked, _installed = runner._read_primary_platforms(home, [], owns_env)
        return fresh, wanted, owned

    try:
        fresh, wanted, owned = await runner._run_housekeeping_in_executor(read)
    except PlatformConfigUnreadable as exc:
        return _unreadable_receipt(primary, exc, runner._primary_platform_states())
    if not owned:
        return _receipt(primary, (), (), (), runner._primary_platform_states(), {})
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
    config = (getattr(runner, "_profile_configs", None) or {}).get(name)
    if home is None or config is None:
        return {"applied": False, "error": f"profile '{name}' is not served by this gateway"}
    home = Path(home)
    adapters = runner._profile_adapters.setdefault(name, {})
    queued = (getattr(runner, "_profile_failed_platforms", None) or {}).get(name) or {}
    prints = getattr(runner, "_profile_build_prints", None)
    if prints is None:
        prints = runner._profile_build_prints = {}
    built = prints.setdefault(name, {})
    known = {*built, *adapters, *queued}

    def read() -> tuple:
        from gateway.run import (
            _own_policy_open_startup_violation, _platform_has_bot_credential, _profile_runtime_scope)
        with _profile_runtime_scope(home):
            owned = _owned(plugin_key, known)
        if not owned:
            return None, owned, {}, None
        invalidate_env_file_cache(home / ".env")
        with _profile_runtime_scope(home):
            fresh = load_platform_config_strict()
            wanted = {p: runner._secondary_build_print(home, p, c) for p, c in fresh.platforms.items()
                      if p in owned and c.enabled and _platform_has_bot_credential(p, c)}
            return fresh, owned, wanted, _own_policy_open_startup_violation(fresh)

    try:
        fresh, owned, wanted, violation = await runner._run_housekeeping_in_executor(read)
    except PlatformConfigUnreadable as exc:
        return _unreadable_receipt(name, exc, runner._secondary_platform_states(name))
    if not owned:
        return _receipt(name, (), (), (), runner._secondary_platform_states(name), {})
    if violation:  # the profile's own rescan parks it for this
        return {"applied": False, "profile": name, "error": f"profile '{name}' enables {violation}"}
    plan = plan_platform_changes(wanted, {p: bp for p, bp in built.items() if p in owned}, {*adapters, *queued})
    before = runner._open_profile_receipts([], [name])
    runner._profile_platform_plans = {**(getattr(runner, "_profile_platform_plans", None) or {}), name: plan}
    claimed = runner._live_resource_claims(getattr(runner, "_primary_profile_name", None) or "default")
    for platform in plan.forget:
        built.pop(platform, None)
    for platform in (*plan.stop, *plan.restart):
        await runner._retire_secondary_platform(name, home, platform, queued, claimed)
        built.pop(platform, None)
    runner._disown_removed_secondary_bots(name, wanted, among=owned)
    for platform in owned:
        if platform in fresh.platforms:
            config.platforms[platform] = fresh.platforms[platform]
        else:
            config.platforms.pop(platform, None)
    await _start_secondary(runner, name, home, [(p, fresh.platforms[p]) for p in (*plan.restart, *plan.start)], claimed)
    return runner._close_profile_receipts(before, {})[name]


async def _start_secondary(runner: Any, name: str, home: Path, items: list, claimed: dict) -> None:
    from gateway.run_adapters_recovery import _SecondaryConnectBatch, _StagedProfileAdapter
    batch = _SecondaryConnectBatch()
    checkpoint = batch.checkpoint()
    try:
        for platform, platform_config in items:
            adapter = await runner._prepare_one_profile_platform(
                name, home, platform, platform_config, runner._multiplex_on(), runner._profile_adapters[name])
            if adapter is not None:
                runner._stage_or_defer_adapter(_StagedProfileAdapter(name, home, platform, adapter), claimed, batch)
    except BaseException:
        batch.rollback(runner._release_secondary_claims, checkpoint)
        raise
    await runner._connect_staged_profile_adapters(batch, claimed)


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

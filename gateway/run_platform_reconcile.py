"""Hot platform reconcile: a running gateway starts, restarts or stops ONE platform adapter when a
served profile's platform configuration changes, instead of waiting for a gateway restart.

Every served profile is covered, the launch (primary) profile of a single-profile gateway included:
its ``.env`` / ``config.yaml`` signature is watched by ``_profile_reconcile_watcher``; a plugin that
registers a platform mid-run fires the ``on_plugin_loaded`` subscription (``run_plugin_rewire``); the
``reconcile-platforms`` control verb (dashboard/Desktop save, ``hermes config set``) runs it at once and
answers each platform's live state, so a caller can say "applied" or "restart needed" truthfully.

A platform whose plugin is not installed yet arrives the same way: when the profile's credential layer
(its ``.env``) changed, the reconcile first runs the gateway-start plugin recovery for that profile
(``gateway.run_startup.recover_left_core_in``: the catalog plugin of a platform it now has credentials
for), then starts what the installed plugin registers. A gateway start runs that recovery beside the
start (:func:`recover_plugins_for_start`), never long ahead of the platforms that are ready: a plugin
it (or another installer) lands later is started by this reconcile once it loads.

The diff is generic: every build attempt (boot's and a mid-run one, through the one prepare path) records
a :class:`BuildPrint` of what it read (typed settings, ``extra``, plugin registration, the ``.env`` values
the platform owns); a reconcile compares the prints of what the reloaded config wants (enabled, and under
multiplex carrying a credential in that profile's scope). Wanted and never attempted: started; attempted
from other inputs: rebuilt; attempted but no longer wanted: retired. Adapters no build attempt owns (the
LOCAL session adapter) are never touched. Retiring waits (bounded by ``agent.restart_drain_timeout``) for
the turns the retiring adapter answers, so a disabled bot delivers the reply it is producing. A reconnect
already in flight for a retired slot discards what it built instead of publishing it.

Tools and system prompt of an already-running session never change here (prompt-cache invariant): a
plugin's tools reach the next session, as with ``/skills install``.
"""
from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import threading
import time
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional, cast

from gateway.run_shutdown import _log_suppressed
from hermes_cli.config_backend import ConfigBackendUnavailable
from hermes_cli.profile_env import invalidate_env_file_cache, load_env_file
from hermes_cli.config_env_refs import process_env_key
from hermes_cli.env_loader import pinned_env_keys

if TYPE_CHECKING:
    from gateway.run import GatewayRunner

logger = logging.getLogger(__name__)

# ``_instantiate_adapter`` stamps these into ``extra`` at build time; they are runner settings, not
# platform build material, and would read as a change on every comparison.
_RUNNER_STAMPED_EXTRA = frozenset({"group_sessions_per_user", "thread_sessions_per_user"})
# The runner, not the adapter, reads these (delivery target): a /sethome is not a rebuild.
_RUNNER_OWNED_FIELDS = frozenset({"home_channel"})
_TURN_POLL_SECS = 0.5
# While the boot warm-up runs, the launch profile's files are looked at this often (see ``_watch_platforms_during_warmup``).
_WARMUP_POLL_SECS = 1.0
# The control verb answers within this; a longer connect keeps running and the answer says ``pending``.
_VERB_WAIT_SECS = 10.0
# A gateway start gives its plugin recovery this head start: an install that lands within it is in the
# runner's first config (served by the start itself); a longer one (a clone, another installer's lock)
# goes on beside the start and its platform is started live when it lands.
_RECOVERY_HEAD_START_SECS = 5.0


# ── build prints ─────────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class BuildPrint:
    """Log-safe hashes of what one adapter build read: ``config`` = the platform's typed settings and
    ``extra`` plus whether a plugin registers it and which plugin that is, by its plugin key (two plugins
    can share a manifest name; it used to be the registration alone, so a platform another plugin took
    over kept its old adapter) and that plugin's code revision (an updated plugin's adapter is rebuilt
    from the new code; one a reload merely re-imported keeps running); ``env`` = the profile ``.env``
    values the platform owns (its env prefixes, and the names its entry or its plugin's manifest declares),
    which adapters read directly at connect (Slack's app token never reaches the config). ``env`` None =
    not taken (a reconnect-queued entry rereads env at its next attempt).
    ``ready``: the registered entry's requirements probe (``check_fn``) as this read saw it, None when not
    taken or once an adapter was built. Requirements can turn met through state no config or ``.env`` holds
    (a pairing file a plugin writes): an attempt that built nothing because they were unmet is retried
    once they are met, never while they stay unmet, and a built adapter never restarts over its probe."""
    config: str
    env: Optional[str] = None
    ready: Optional[bool] = None
    plugin: str = ""  # owner + revision alone, for explicit configs that do not track file edits

    def differs(self, other: BuildPrint) -> bool:
        return self.config != other.config or (
            self.env is not None and other.env is not None and self.env != other.env) or (
            self.ready is False and other.ready is True)

    def built(self) -> BuildPrint:
        """This print once an adapter was built from it: its requirements no longer decide anything."""
        return replace(self, ready=None) if self.ready is not None else self


def _digest(material: Any) -> str:
    raw = json.dumps(material, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8", "surrogatepass")).hexdigest()[:16]


def _runner_read_env(entry: Any) -> frozenset:
    """Env names the RUNNER reads per message/delivery (the entry's declared gates, its home channel):
    a change there applies without rebuilding the adapter, so it is not build material."""
    names = {getattr(entry, attr, "") for attr in (
        "allowed_users_env", "allow_all_env", "group_allowed_chats_env", "allow_bots_env", "cron_deliver_env_var")}
    return frozenset(n for n in names if n)


def _claimed_platform_env(mine: set) -> tuple[set, tuple]:
    """``(names, prefixes)`` the registry entries of every platform but *mine* (platform names) claim outright.
    Never imports an adapter: one not loaded yet claims what its manifest requires."""
    from gateway.platform_registry import platform_registry
    from hermes_cli.profile_channels import config_env_table_keys
    others = [entry for entry in platform_registry.loaded_entries() if entry.name not in mine]
    names = {name for name, platform in config_env_table_keys(others).items() if platform not in mine}
    for entry in others:
        names |= {*entry.required_env, *_runner_read_env(entry), *(entry.own_policy_env or ())}
    for name in platform_registry.registered_names() - mine:
        names |= platform_registry.activation_env(name)
    return names, tuple(prefix for entry in others for prefix in entry.shared_env_prefixes or ())


def _owner_siblings(owner: str) -> set:
    """Every platform name the plugin ``owner`` (a plugin key) registers, none for "": platforms without an
    owner are no siblings. Call inside ``settled_plugin_registrations()``."""
    from gateway.platform_registry import platform_registry
    return {name for name in platform_registry.registered_names() if _platform_owner(name) == owner} if owner else set()


def declared_platform_env(entry: Any, owner: str) -> set:
    """The env names, whatever their prefix, a platform reads as declared by its registered entry
    (``required_env``) and by the manifest of the plugin ``owner`` (a plugin key), reserved names left out.
    The entry's own names are the platform's even when another shares them; a manifest speaks for the whole
    plugin, so a name only it declares is every one of its platforms' unless another plugin's entry claims it
    or it is a gate the runner reads for a sibling platform (no adapter reads that one).
    Call inside ``settled_plugin_registrations()``."""
    from gateway.platform_registry import platform_registry
    from hermes_cli.plugins import get_plugin_manager
    from hermes_cli.plugins_context import _BLOCKED_SECRET_ENV_VARS
    from hermes_cli.plugins_settings.fields import declared_env_names
    loaded = get_plugin_manager()._plugins.get(owner) if owner else None
    names = {n for n in getattr(entry, "required_env", None) or () if isinstance(n, str) and n}
    names = {n for n in names if n.upper() not in _BLOCKED_SECRET_ENV_VARS}
    manifest = declared_env_names(loaded.manifest) - names if loaded is not None else frozenset()
    if not manifest:
        return names
    siblings = _owner_siblings(owner)
    claimed, prefixes = _claimed_platform_env({entry.name} | siblings)
    gates = {n for e in platform_registry.loaded_entries() if e.name in siblings for n in _runner_read_env(e)}
    gates -= _runner_read_env(entry)
    claimed, prefixes = claimed | gates, (*prefixes, *(f"{n}_" for n in gates))
    return names | {n for n in manifest if n not in claimed and not n.startswith(prefixes)}


def foreign_env_prefixes(mine: set) -> tuple:
    """The env prefixes of Hermes itself and of every platform but *mine* (platform names): a declared name
    under one of them belongs to its prefix's owner."""
    from gateway.config import Platform
    from gateway.platform_registry import platform_registry
    from hermes_cli.profile_channels import platform_env_prefixes
    names = {p.value for p in Platform} | platform_registry.registered_names()
    return ("GATEWAY_", "HERMES_", *(prefix for name in names - mine for prefix in platform_env_prefixes(name)))


def _platform_owner(name: str) -> str:
    """The plugin that owns platform ``name``'s registration: the plugin key (path-derived, so two plugins
    with one manifest name differ) of the newest active platform registration this scope's plugin manager
    holds for the name, the same record before and after a not-yet-imported platform loads. When that
    manager holds none (a platform core registers itself, or a registration made outside this scope), the
    registered entry's ``plugin_name``, "" without one. Never loads or resolves the entry. Call inside
    ``settled_plugin_registrations()``."""
    from gateway.platform_registry import platform_registry
    from hermes_cli.plugins import get_plugin_manager
    held = next((r for r in reversed(get_plugin_manager()._registration_order)
                 if r.active and r.kind == "platform" and r.key == name), None)
    if held is not None and held.plugin_key:
        return held.plugin_key
    entry, loader = platform_registry.snapshot_registration(name, scope=platform_registry.current_scope_key())
    if entry is None and loader is not None and name in platform_registry.pending_names():
        return ""
    entry = entry or platform_registry.snapshot_registration(name)[0]
    return str(getattr(entry, "plugin_name", "") or "")


def _owner_revision(owner: str) -> str:
    """The code revision of the plugin ``owner`` (a plugin key) as its current load read it, "" when
    this scope's manager holds no such plugin (a platform core registers). It is a digest of the
    plugin's source, never a load count: a forced re-discovery re-imports every plugin, and only the
    one whose code changed may read as changed. Call inside ``settled_plugin_registrations()``."""
    if not owner:
        return ""
    from hermes_cli.plugins import get_plugin_manager
    from hermes_cli.plugins_revision import plugin_revision
    return plugin_revision(get_plugin_manager()._plugins.get(owner))


def _requirements_met(entry: Any) -> Optional[bool]:
    """The registered entry's passive requirements probe (no install); None without an entry."""
    check = getattr(entry, "check_fn", None) if entry is not None else None
    if check is None:
        return None
    with _log_suppressed(logging.DEBUG, "check_fn for %s raised", getattr(entry, "name", "?"), exc_info=True):
        return bool(check())
    return False


def platform_build_print(platform: Any, platform_config: Any, home: Optional[Path], *,
                         dotenv: Optional[dict] = None) -> BuildPrint:
    """The :class:`BuildPrint` of building ``platform`` from ``platform_config`` with ``home``'s ``.env``
    (None: config only), or with ``dotenv``, the ``.env`` values already in the environment adapters
    read. Blocking (reads ``.env``, may resolve a deferred plugin entry, runs the entry's requirements
    probe): run off-loop."""
    from gateway.platform_registry import platform_registry
    from hermes_cli.plugins import settled_plugin_registrations
    # Read between sweeps: mid force-reload (another plugin installed or enabled) every plugin platform is
    # briefly unregistered, which read as "changed" and restarted live adapters nothing touched.
    with settled_plugin_registrations():
        registered = platform.value in platform_registry.registered_names()  # no load, no probe side effects
        entry = platform_registry.get(platform.value) if registered and home is not None else None
        owner = _platform_owner(platform.value) if registered else ""
        revision = _owner_revision(owner)
        declared = declared_platform_env(entry, owner) if entry is not None else set()
        siblings = _owner_siblings(owner) if declared else set()
    settings = {f.name: getattr(platform_config, f.name) for f in fields(platform_config)
                if f.compare and f.name not in _RUNNER_OWNED_FIELDS}
    settings["extra"] = {k: v for k, v in (settings.get("extra") or {}).items() if k not in _RUNNER_STAMPED_EXTRA}
    config = _digest([settings, registered, owner, revision])
    plugin = _digest([owner, revision]) if revision else ""
    if home is None:
        return BuildPrint(config, plugin=plugin)
    from hermes_cli.profile_channels import platform_env_prefixes
    skip = _runner_read_env(entry)
    prefixes = platform_env_prefixes(platform.value)
    if dotenv is None:
        dotenv = load_env_file(Path(home) / ".env")
    if declared:
        # A sibling's prefix is not foreign: the plugin's declared credential is read by each of its platforms.
        foreign = foreign_env_prefixes({platform.value} | siblings)
        declared = {n for n in declared if not n.startswith(foreign)}
    owned = {k: v for k, v in dotenv.items()
             if (k.startswith(prefixes) or k in declared)
             and k not in skip and not k.startswith(tuple(f"{n}_" for n in skip))}
    return BuildPrint(config, _digest(owned), _requirements_met(entry), plugin)


@dataclass(frozen=True)
class PlatformPlan:
    """One profile's adapter changes: ``start`` has no adapter yet, ``restart`` is live on stale build
    material, ``stop`` is live but no longer wanted; ``forget`` was attempted, never came up, and is no
    longer wanted (nothing to tear down)."""
    start: tuple
    restart: tuple
    stop: tuple
    forget: tuple = ()

    def __bool__(self) -> bool:
        return bool(self.start or self.restart or self.stop)


def plan_platform_changes(wanted: dict, built: dict, live) -> PlatformPlan:
    """``wanted``: platform -> :class:`BuildPrint` the config asks for; ``built``: platform -> the print
    its last build attempt read; ``live``: platforms with an adapter or a queued reconnect. Only platforms
    a build attempt owns are ever stopped: runtime-owned adapters (the LOCAL session adapter) have none."""
    changed = {p for p in wanted if p in built and built[p].differs(wanted[p])}
    gone = [p for p in built if p not in wanted]
    return PlatformPlan(
        start=tuple(p for p in wanted if p not in built or (p in changed and p not in live)),
        restart=tuple(p for p in wanted if p in changed and p in live),
        stop=tuple(p for p in gone if p in live),
        forget=tuple(p for p in gone if p not in live),
    )


def _turn_platform(session_key: str) -> str:
    """The platform of a ``build_session_key`` key (``agent:<ns>:<platform>:...``)."""
    parts = str(session_key).split(":")
    return parts[2] if len(parts) > 2 else ""


_PLUGIN_RELOAD_REASONS = frozenset({"plugin-reloaded", "reload-plugins"})


def _receipt(profile: str, started, restarted, stopped, states: dict, reasons: dict, installed=()) -> dict:
    """The one ``reconcile-platforms`` answer shape, primary and secondary alike. ``installed``: plugins
    this reconcile installed for the profile (its credentials named a platform that had none)."""
    return {"applied": True, "profile": profile, "changed": bool(started or restarted or stopped),
            "started": [p.value for p in started], "restarted": [p.value for p in restarted],
            "stopped": [p.value for p in stopped], "platforms": states, "reasons": reasons,
            "installed": list(installed)}


def _unserved_receipt(profile: str, stopped) -> dict:
    """The answer for a profile its own apply parked (a config the multiplexer refuses) or dropped:
    nothing of it runs any more; ``stopped`` is what ran before."""
    return {"applied": False, "profile": profile, "changed": bool(stopped), "started": [], "restarted": [],
            "stopped": sorted(p.value for p in stopped), "platforms": {}, "reasons": {}, "installed": [],
            "reason": "not_served",
            "error": f"profile '{profile}' is no longer served by this gateway (parked or removed); see its log"}


class PlatformConfigUnreadable(Exception):
    """A served profile's ``config.yaml`` cannot be loaded: the reconcile keeps the last good
    configuration (adapters, runner settings, ``os.environ``) and acknowledges nothing, so the next
    readable edit is applied as usual."""


def _unreadable_receipt(profile: str, error: Exception, states: dict, installed=()) -> dict:
    """The ``reconcile-platforms`` answer when the profile's config cannot be read: nothing applied,
    every platform keeps running as it was (``platforms``), and why (``error``). ``installed``: plugins
    the recovery ahead of the read installed all the same."""
    return {"applied": False, "profile": profile, "changed": False, "started": [], "restarted": [],
            "stopped": [], "platforms": states, "reasons": {}, "installed": list(installed),
            "reason": "config_unreadable",
            "error": f"config.yaml cannot be read; the running gateway kept its current platforms ({error})"}


def load_platform_config_strict():
    """The live reconcile's ONE config read: the startup loader's fallback to ``.env`` /
    ``gateway.json`` on a YAML failure would read as "every YAML-only platform is gone"."""
    from gateway.config import load_gateway_config
    try:
        return load_gateway_config(strict=True)
    except Exception as exc:  # any read failure keeps the last good config
        raise PlatformConfigUnreadable(f"{type(exc).__name__}: {' '.join(str(exc).split())}") from exc


def publish_runner_owned_settings(live_platforms: dict, fresh_platforms: dict) -> None:
    """Copy the settings the runner (not the adapter) reads, e.g. ``home_channel``, from a fresh load
    into the live platform configs in place: no rebuild is owed, and every holder of the live object
    (the delivery router, the adapter built from it) sees the new value. A served profile needs none:
    its rescan replaces the cached config the runner reads."""
    for platform, current in live_platforms.items():
        new = fresh_platforms.get(platform)
        if new is None or new is current:
            continue
        for name in _RUNNER_OWNED_FIELDS:
            if getattr(current, name) != getattr(new, name):
                setattr(current, name, getattr(new, name))


def profile_route_rows(routes) -> list[dict]:
    """``gateway.profile_routes`` as ``gateway_state.json`` records it: each parsed route's set fields."""
    from dataclasses import asdict
    return [{k: v for k, v in asdict(r).items() if v is not None} for r in routes or []]


def publish_profile_routes(runner, fresh) -> bool:
    """Make a fresh load's ``gateway.profile_routes`` the live table. Every inbound message resolves its
    profile from ``runner.config.profile_routes`` at that moment (``_profile_name_for_source``), so an
    edited table applies to the next message with no adapter rebuild and no restart; the applied table is
    recorded in ``gateway_state.json`` so a client can tell a saved route from an active one."""
    new = list(getattr(fresh, "profile_routes", None) or [])
    if new == list(getattr(runner.config, "profile_routes", None) or []):
        return False
    runner.config.profile_routes = new
    logger.info("profile_routes reloaded: %d route(s) now apply", len(new))
    from gateway.status import publish_runtime_status
    publish_runtime_status(profile_routes=profile_route_rows(new))
    return True


def _read_dotenv(home: Path) -> dict:
    return load_env_file(home / ".env")


def _credential_print(home: Path) -> str:
    """Digest of ``home``'s ``.env``: the layer a platform's credentials arrive in (``hermes config set``,
    the dashboard / Desktop save, an edit). Only its change re-runs the plugin recovery, so other config
    writes never re-attempt an install that keeps failing."""
    try:
        return hashlib.sha256((home / ".env").read_bytes()).hexdigest()
    except OSError:
        return ""


@dataclass(frozen=True)
class BootPlatformBaseline:
    """The launch profile's files as the gateway start's config read saw them: what the platform watcher
    compares against once the runner runs. Taken just before that read, so an edit landing anywhere in
    the boot after it (the plugin-recovery head start, MCP discovery) reads as a change."""
    home: Path
    credential_print: str
    dotenv: dict
    signature: tuple


def boot_platform_baseline(home: Path) -> BootPlatformBaseline:
    """Blocking."""
    from gateway.run_profile_reconcile import profile_serve_signature
    home = Path(home)
    return BootPlatformBaseline(home, _credential_print(home), _read_dotenv(home), profile_serve_signature(home))


def _dependency_blocked(config: Any) -> dict:
    """Blocking. Configured plugin platforms (activation evidence present) the config sweep left out
    because their dependency probe fails in this process: ``{name: why}``. A dependency installed after
    the gateway started is not importable here until it restarts, so the save is not live."""
    from gateway.platform_activation import configured_plugin_entries
    from gateway.platform_registry import platform_registry
    names = {p.value for p in config.platforms}
    blocked = {}
    for entry in configured_plugin_entries(platform_registry, yaml_cfg={}, platform_names=config.platforms):
        if entry.name in names:
            continue
        with _log_suppressed(logging.DEBUG, "check_fn for %s raised", entry.name, exc_info=True):
            if entry.check_fn():
                continue
        blocked[entry.name] = ("the running gateway cannot import this platform's Python dependencies "
                               "(installed after it started, or missing); restart the gateway")
    return blocked


_CHANGE_LISTS = ("started", "restarted", "stopped", "installed")


class PlatformChangeLedger:
    """What the reconciles applied that no ``reconcile-platforms`` answer has reported yet.

    The rule: every platform a reconcile started, restarted or stopped, and every plugin it installed, is
    reported to exactly ONE answer for that profile, the first one given after that reconcile finished.
    It holds for every path that applies a served profile's platforms, because each records here at the
    one apply boundary it goes through, under the reconcile lock:

    - the launch profile (``_reconcile_primary_locked``): watcher tick, plugin-load trigger, the gateway-
      start plugin recovery landing late, an ask's own apply, the apply of an ask that answered ``pending``;
    - every named profile (``_apply_profile_diff``): the profile watcher's tick, ``rescan-profiles``,
      ``serve-profile``, a plugin-load trigger, an ask's own apply, and the plugins its recovery installed.

    - Change lists ACCUMULATE: every reconcile merges its lists in; nothing ever replaces them, so a later
      reconcile that found nothing left to do cannot erase an earlier one's start.
    - Each record also replaces the profile's platform states and reasons with the ones that reconcile
      read as it finished. :meth:`drain` takes the lists AND that latest snapshot in one locked step, so
      an answer pairs every change it reports with the state after the newest of them: a reconcile that
      finishes between an ask's own apply and its drain is reported with its own states, never older ones.
    - An answer drains on the thread that returns it, as the last step before it returns (nothing waits
      after the drain, so the whole answer stays inside the caller's wait), after the reconcile it waited
      for finished; an ask that stops waiting leaves everything for the next ask.
    - No saved answer is ever replayed: an ask always reconciles the files as they stand first.

    Recorded on the loop thread, drained on the control socket's: hence the lock."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._lists: dict = {}
        self._latest: dict = {}  # profile -> the newest receipt's non-list fields (states, reasons, ...)

    def record(self, receipt: dict) -> None:
        profile = receipt.get("profile")
        if profile is None:
            return
        with self._lock:
            self._latest[profile] = {k: v for k, v in receipt.items() if k not in _CHANGE_LISTS}
            if not any(receipt.get(k) for k in _CHANGE_LISTS):
                return
            lists = self._lists.setdefault(profile, {k: [] for k in _CHANGE_LISTS})
            for key in _CHANGE_LISTS:
                lists[key].extend(v for v in receipt.get(key) or () if v not in lists[key])

    def drain(self, profile: str) -> Optional[dict]:
        """The answer for ``profile`` as of the newest record: its unreported lists (taken) and its
        states. None when nothing was ever recorded for it (or it left the served set since)."""
        with self._lock:
            latest = self._latest.get(profile)
            if latest is None:
                return None
            lists = self._lists.pop(profile, None) or {k: [] for k in _CHANGE_LISTS}
        return {**latest, **lists, "changed": bool(lists["started"] or lists["restarted"] or lists["stopped"])}

    def forget(self, profile: str) -> None:
        """A profile newly served: nothing a previous serving of that name applied is owed to it."""
        with self._lock:
            self._lists.pop(profile, None)
            self._latest.pop(profile, None)


class GatewayPlatformReconcileMixin:
    """Per-profile platform adapter reconcile (primary and multiplexed secondaries)."""

    _primary_platform_signature: Optional[tuple] = None
    _boot_platform_baseline: Optional[BootPlatformBaseline] = None  # the gateway start's, before its config read
    _primary_platform_plan: Optional[PlatformPlan] = None
    _primary_credential_print: Optional[str] = None
    _primary_dotenv: Optional[dict] = None  # the .env values the last read put into os.environ (standalone)
    _primary_installing: bool = False  # the reconcile is installing a plugin the new credentials need
    _unreadable_signatures: Optional[dict] = None  # profile -> the file signature whose config failed to load
    _platform_change_ledger: Optional[PlatformChangeLedger] = None

    @property
    def _unreadable_platform_configs(self) -> dict:
        if self._unreadable_signatures is None:
            self._unreadable_signatures = {}
        return self._unreadable_signatures

    def _note_unreadable_platform_config(self, profile: str, signature, error: Exception) -> None:
        """One WARNING per unreadable edit, not one per watcher tick."""
        if self._unreadable_platform_configs.get(profile) != signature:
            logger.warning("Platform reconcile: profile '%s' config.yaml cannot be read; keeping its current "
                           "platforms until it is fixed: %s", profile, error)
        self._unreadable_platform_configs[profile] = signature

    # ── triggers ─────────────────────────────────────────────────────────────────────────────────

    async def _note_boot_platform_signature(self) -> None:
        """Startup, before any adapter is built: the files the boot config was read from are the baseline,
        so an edit landing during a slow startup reads as a change at the watcher's start. The gateway
        start took them just before its read; a runner started some other way reads them now."""
        from hermes_constants import hermes_home_key
        home = self._primary_platform_home()
        with _log_suppressed(logging.DEBUG, "primary platform baseline failed", exc_info=True):
            baseline = self._boot_platform_baseline
            if baseline is None or hermes_home_key(baseline.home) != hermes_home_key(home):
                baseline = await asyncio.to_thread(boot_platform_baseline, home)
            self._primary_credential_print = baseline.credential_print
            self._primary_dotenv = baseline.dotenv
            self._primary_platform_signature = baseline.signature

    def _primary_config_is_file_backed(self) -> bool:
        """Only a config ``load_gateway_config()`` produced belongs to this home's config.yaml/.env.
        An explicit ``gateway --config <file>`` or programmatic ``GatewayConfig`` keeps its own
        platforms: reconciling it against the home's files would replace the caller's platforms
        when an unrelated write (such as onboarding state) touches config.yaml."""
        cfg = getattr(self, "config", None)
        return bool(getattr(cfg, "loaded_from_home", True))

    async def _start_primary_platform_watch(self) -> None:
        """Watcher start: apply at once whatever changed since boot read its config, and a platform plugin
        that loaded after that read (one a default-plugins pass installed while the gateway booted): its
        ``on_plugin_loaded`` event fired before the runner subscribed or ran, so nothing else starts it."""
        if not self._primary_config_is_file_backed():
            return
        late_plugin = await asyncio.to_thread(self._plugin_platform_unknown_to_boot_config)
        if self._primary_platform_signature is None:
            await self._note_boot_platform_signature()
            if not late_plugin:
                return
        with _log_suppressed(logging.WARNING, "startup platform reconcile failed", exc_info=True):
            if late_plugin:
                await self.reconcile_profile_platforms(None, reason="plugin-loaded-during-start")
            else:
                await self._reconcile_primary_platforms_if_changed(reason="startup")

    async def _watch_platforms_during_warmup(self) -> None:
        """READY, and this watch with it, no longer wait for the boot warm-up, so an edit made while the
        gateway still boots can land after the watch's first look: apply it now, not a rescan interval later.
        Ends with the warm-up (after one last look), or once the inbound gate stops waiting for it."""
        warmup = self._startup_warmup_task  # ty: ignore[unresolved-attribute]  # GatewayStartupWarmupMixin
        while warmup is not None and self._running and not warmup.done() and (  # ty: ignore[unresolved-attribute]
                time.monotonic() < self._startup_warmup_deadline):  # ty: ignore[unresolved-attribute]
            await asyncio.wait({warmup}, timeout=_WARMUP_POLL_SECS)
            try:
                await self._reconcile_primary_platforms_if_changed(reason="startup")
            except (Exception, ConfigBackendUnavailable):  # health: allow BLE001 -- the next look retries
                logger.warning("startup platform reconcile failed", exc_info=True)

    def _plugin_platform_unknown_to_boot_config(self) -> bool:
        """An installed (not bundled) plugin registers a platform the runner's config has no entry for.
        Boot's config read skips a plugin platform nobody registered yet (``Platform._missing_``), so this
        holds for one that loaded after it, and for one the profile does not configure (the reconcile then
        finds nothing to start). Bundled platforms resolve before registering, so they never count and
        stay unloaded: importing every adapter here held the event loop ~1 s right after READY."""
        from gateway.config import Platform
        from gateway.platform_registry import platform_registry
        bundled, _aliases = Platform._bundled_plugin_platforms()
        configured = {platform.value for platform in (getattr(getattr(self, "config", None), "platforms", None) or {})}
        def unknown(name: str) -> bool:
            return name not in configured and name not in bundled
        return any(entry.source == "plugin" and unknown(entry.name)
                   for entry in platform_registry.configured_entries(unknown))

    async def _reconcile_primary_platforms_if_changed(self, reason: str = "watcher") -> None:
        """Watcher tick: rebuild the launch profile's changed platforms when its config/.env changed."""
        if not self._primary_config_is_file_backed():
            return
        from gateway.run_profile_reconcile import profile_serve_signature
        signature = await asyncio.to_thread(profile_serve_signature, self._primary_platform_home())
        primary = getattr(self, "_primary_profile_name", None) or "default"
        if signature not in (self._primary_platform_signature, self._unreadable_platform_configs.get(primary)):
            await self.reconcile_profile_platforms(None, reason=reason)

    def _schedule_platform_reconcile(self, profile_name: Optional[str], reason: str) -> None:
        """Loop-thread entry for event triggers (a plugin registering a platform, a cancelled reconnect
        that settled late): reconcile in the background."""
        if not getattr(self, "_running", False):
            return
        task = asyncio.ensure_future(self.reconcile_profile_platforms(profile_name, reason=reason))
        self._retain_background_task(task)

    # ── reconcile ────────────────────────────────────────────────────────────────────────────────

    async def reconcile_profile_platforms(self, profile_name: Optional[str], *, reason: str) -> dict:
        """Apply one profile's platform diff now; ``None`` (or the primary's name) = the launch profile.
        Returns ``{"applied", "profile", "changed", "started", "restarted", "stopped", "platforms": {platform:
        state}, "reasons": {platform: why it is unavailable}}`` for every served profile alike: what THIS
        reconcile did; the apply recorded it in the :class:`PlatformChangeLedger` for the next answer."""
        return await self._reconcile_platforms(profile_name, reason=reason)

    async def answer_platform_reconcile(self, profile_name: Optional[str]) -> dict:
        """The control verb's apply (loop thread): reconcile the files the caller wrote. The verb then
        drains the ledger (:func:`reconcile_platforms_verb`); an ask that stops waiting drains nothing."""
        return await self.reconcile_profile_platforms(profile_name, reason="control-socket")

    @property
    def platform_change_ledger(self) -> PlatformChangeLedger:
        if self._platform_change_ledger is None:
            self._platform_change_ledger = PlatformChangeLedger()
        return self._platform_change_ledger

    async def _reconcile_platforms(self, profile_name: Optional[str], *, reason: str) -> dict:
        from gateway.run_profile_reconcile import profile_serve_signature
        primary = getattr(self, "_primary_profile_name", None) or "default"
        if not getattr(self, "_running", False):
            return {"applied": False, "pending": True, "error": "gateway is not running yet"}
        from gateway.run_sessions_only import SESSIONS_ONLY_RECONCILE_ERROR, runner_sessions_only
        if runner_sessions_only(self):
            return {"applied": False, "error": SESSIONS_ONLY_RECONCILE_ERROR}
        if profile_name not in (None, primary):
            if (self._served_profile_homes or {}).get(profile_name) is None:
                return {"applied": False, "error": f"profile '{profile_name}' is not served by this gateway"}
            async with self._reconcile_lock():
                return await self._reconcile_secondary_locked(profile_name, reason)
        async with self._reconcile_lock():
            # Taken before the read: an edit landing during this apply is seen by the next tick.
            signature = await asyncio.to_thread(profile_serve_signature, self._primary_platform_home())
            return await self._reconcile_primary_locked(primary, signature, reason)

    async def _reconcile_primary_locked(self, primary: str, signature, reason: str) -> dict:
        try:
            if self._primary_config_is_file_backed():
                plan, installed, own_write = await self._apply_primary_platform_plan(reason)
            else:
                plan = await self._refresh_explicit_plugins(reason)
                installed, own_write = [], None
        except PlatformConfigUnreadable as exc:
            # Not acknowledged: the edit that makes it readable again is applied as usual.
            self._note_unreadable_platform_config(primary, signature, exc)
            return self._recorded(_unreadable_receipt(primary, exc, self._primary_platform_states()))
        finally:
            self._primary_platform_plan = None
        # The plugin recovery's install marker is this apply's own write to config.yaml, not an edit.
        self._primary_platform_signature = signature if own_write is None else (own_write, *signature[1:])
        self._unreadable_platform_configs.pop(primary, None)
        return self._recorded(_receipt(primary, plan.start, plan.restart, plan.stop, self._primary_platform_states(),
                                       dict(getattr(self, "_primary_blocked_platforms", None) or {}), installed))

    def _recorded(self, receipt: dict) -> dict:
        self.platform_change_ledger.record(receipt)
        return receipt

    async def _reconcile_secondary_locked(self, profile_name: str, reason: str) -> dict:
        _result, receipts = await self._apply_profile_diff(
            dict(self._served_profile_homes or {}), [], [], [profile_name], reason=reason)
        return receipts[profile_name]

    # ── named-profile receipts (``_apply_profile_diff`` brackets every named-profile apply) ──────────

    @property
    def _profile_installs(self) -> dict:
        installs = getattr(self, "_profile_installs_pending", None)
        if installs is None:
            installs = self._profile_installs_pending = {}
        return installs

    def _note_profile_installs(self, profile_name: str, installed) -> None:
        """A named profile's plugin recovery installed ``installed``: owed to its apply's receipt."""
        self._profile_installs.setdefault(profile_name, []).extend(installed)

    def _open_profile_receipts(self, added, changed) -> dict:
        """Before a named-profile apply: what each profile it applies runs now (its receipt's baseline).
        A newly served profile owes nothing a previous serving of its name applied."""
        plans = getattr(self, "_profile_platform_plans", None) or {}
        for name in added:
            self.platform_change_ledger.forget(name)
        for name in (*added, *changed):
            plans.pop(name, None)
            self._profile_installs.pop(name, None)  # the gateway start's install, not this apply's
        return {name: self._secondary_running_platforms(name) for name in (*added, *changed)}

    def _close_profile_receipts(self, before: dict, unreadable: dict) -> dict:
        """After the apply, still under its lock: each applied profile's receipt, recorded in the ledger.
        One the apply parked or dropped records that it is no longer served (its newest state), never
        the states an earlier apply left. ``{profile: receipt}``."""
        plans = getattr(self, "_profile_platform_plans", None) or {}
        served = self._served_profile_homes or {}
        receipts = {}
        for name, was in before.items():
            plan = plans.pop(name, PlatformPlan((), (), ()))
            installed = self._profile_installs.pop(name, [])
            if name not in served:
                receipts[name] = self._recorded(_unserved_receipt(name, was))
                continue
            states = self._secondary_platform_states(name)
            if name in unreadable:
                receipts[name] = self._recorded(_unreadable_receipt(name, unreadable[name], states, installed))
                continue
            started = tuple(p for p in self._secondary_running_platforms(name)
                            if p not in was and p not in plan.restart)
            receipts[name] = self._recorded(_receipt(name, started, plan.restart, plan.stop, states, {}, installed))
        return receipts

    def platform_plan_in_flight(self, profile_name: Optional[str]) -> Optional[PlatformPlan]:
        """The plan a still-running reconcile of ``profile_name`` (None = the launch profile) applies."""
        if profile_name is None:
            return self._primary_platform_plan
        return (getattr(self, "_profile_platform_plans", None) or {}).get(profile_name)

    def _secondary_running_platforms(self, profile_name: str) -> set:
        queued = (getattr(self, "_profile_failed_platforms", None) or {}).get(profile_name) or {}
        return {*(self._profile_adapters.get(profile_name) or {}), *queued}

    def _primary_platform_home(self) -> Path:
        from hermes_constants import get_default_hermes_root, get_process_hermes_home
        return Path(get_default_hermes_root() if self._multiplex_on() else get_process_hermes_home())

    def _primary_platform_wanted(self, platform, platform_config) -> bool:
        """Boot's and the reconcile's one filter: enabled, and under multiplex only with a credential in
        the default profile's own secrets (a secondary may own the token instead)."""
        from gateway.config import Platform
        from gateway.run import _platform_has_bot_credential
        from hermes_cli.pool_claim import is_pool_unclaimed
        if not platform_config.enabled or (platform is Platform.RELAY and is_pool_unclaimed()):
            return False  # an unclaimed warm-pool slot has no login to provision the relay with
        return not self._multiplex_on() or _platform_has_bot_credential(platform, platform_config)

    def _primary_build_print(self, platform, platform_config) -> BuildPrint:
        """Blocking. Under multiplex, runs inside the primary profile's runtime scope so ``check_fn``
        sees that profile's ``get_hermes_home()`` and secrets at boot and on reconcile alike."""
        home = self._primary_platform_home()
        if self._multiplex_on():  # ty: ignore[missing-attribute]
            from gateway.run import _profile_runtime_scope
            with _profile_runtime_scope(home):
                return platform_build_print(platform, platform_config, home)
        # Standalone adapters read os.environ: hash the .env values the last read put there (boot's are
        # the baseline's), not the file now, or an edit since that read is in the print and no adapter.
        return platform_build_print(platform, platform_config, home, dotenv=self._primary_dotenv)

    async def _prepare_primary_adapter(self, platform, platform_config, build_print: BuildPrint, *,
                                       defer_install: bool = False, deps_verdicts: Optional[dict] = None):
        """Create + wire one primary adapter (no connect): boot's per-platform step, shared with a
        mid-run start. Records the build print; a platform with no adapter is flagged unavailable and,
        when it can heal on its own, queued for the reconnect watcher. Returns the adapter or None.

        *defer_install* (boot): a platform whose dependencies must be installed first installs in the
        background (:meth:`_start_after_deferred_install`) instead of here. Boot builds the platforms one
        after another and connects none before the last is built, so an install inline (up to uv's
        30-minute timeout on a slow link) kept every other platform offline (#147606)."""
        from gateway.config import Platform
        from gateway.platform_registry import platform_registry
        prints = getattr(self, "_primary_build_prints", None)
        if prints is None:
            prints = self._primary_build_prints = {}
        prints[platform] = build_print
        if defer_install and await self._run_in_executor_with_context(  # ty: ignore[missing-attribute]
                platform_registry.needs_install, platform.value):
            logger.info("Platform '%s' dependencies missing — installing them in the background; the other "
                        "platforms start now", platform.value)
            self._mark_adapter_unavailable(  # ty: ignore[missing-attribute]
                platform.value, platform, retrying=True, needs_attention=False)
            # Held from the watcher (it would run a second install): the slot keeps the platform live for
            # the reconcile and reads "retrying" until the install's task starts it.
            slot = self._failed_platforms[platform] = self._reconnect_queue_entry(  # ty: ignore[missing-attribute]
                platform, None, platform_config, attempts=0, delay=float("inf"))
            slot["deferred_install"] = True  # the watcher skips it even after a pause/resume re-arms next_retry
            tasks = getattr(self, "_deferred_install_tasks", None)
            if tasks is None:
                tasks = self._deferred_install_tasks = set()
            task = asyncio.ensure_future(self._start_after_deferred_install(
                platform, slot, build_print, bool(self._platform_lock_takeover_on_start)))  # ty: ignore[missing-attribute]
            tasks.add(task)
            task.add_done_callback(tasks.discard)
            return None
        if deps_verdicts and platform in deps_verdicts:  # a deferred install's verdict, for this build only
            adapter = await self._create_adapter_off_loop_deps(  # ty: ignore[missing-attribute]
                platform, platform_config, deps_verdicts)
        else:
            adapter = await self._create_adapter_off_loop_deps(platform, platform_config)
        if adapter:
            prints[platform] = build_print.built()
            # Under multiplexing the default profile needs the same whole-handler runtime scope as a
            # secondary (authorization and prompt rendering run before the agent-turn scope).
            self._wire_adapter_handlers(adapter)
            return adapter
        if platform.value in {m.value for m in Platform.__members__.values()}:
            logger.warning("No adapter available for %s", platform.value)
        else:
            logger.warning("No adapter for '%s' -- is the plugin installed? (platform is enabled in "
                           "config.yaml but no plugin registered it)", platform.value)
        # Only a platform that can heal on its own is queued for the reconnect watcher; either way flag
        # it so the unserved enabled platform is visible.
        heals = self._adapter_may_heal(platform, platform_config)
        self._mark_adapter_unavailable(platform.value, platform, retrying=heals, needs_attention=True)
        if heals:
            self._failed_platforms[platform] = self._startup_retry_entry(platform, None, platform_config)
        return None

    def _recover_primary_plugins(self, home: Path) -> list:
        """Blocking. When ``home``'s credential layer changed since the last look: the gateway-start
        plugin recovery for it (a platform whose credentials just arrived gets its catalog plugin, loaded
        in this process), so the reconcile below starts it. Returns the installed plugin names."""
        from gateway.run_startup import recover_left_core_in
        from hermes_constants import get_process_hermes_home, hermes_home_key
        credentials = _credential_print(home)
        if credentials == self._primary_credential_print:
            return []
        self._primary_installing = True
        try:
            # The launch home's secret sources were hydrated at boot (as recover_left_core_at_gateway_start).
            launch = hermes_home_key(home) == hermes_home_key(get_process_hermes_home())
            installed = recover_left_core_in(home, hydrate_secrets=not launch)
        finally:
            self._primary_installing = False
        self._primary_credential_print = credentials
        if installed:
            logger.info("Platform reconcile: installed %s for the credentials this profile now has", installed)
        return installed

    def _load_primary_platforms_now(self) -> tuple:
        """Blocking (off-loop). ``(config, wanted prints, blocked, installed, own write)``: the launch profile's gateway
        config as the files say now (after :meth:`_recover_primary_plugins`), the build print of every
        platform it wants, the configured plugin platforms the config sweep dropped because their
        dependencies do not import here, the plugins the recovery installed, and the config layer's signature
        after the recovery's own write (None: it installed nothing). Standalone re-reads
        ``.env`` changes into ``os.environ`` first (:meth:`_apply_dotenv_changes`: its adapters read it
        there); under multiplex the default profile's scope is the credential source, never ``os.environ``."""
        from gateway.run_profile_reconcile import profile_serve_signature
        home = self._primary_platform_home()
        credentials = self._primary_credential_print
        installed = self._recover_primary_plugins(home)
        # config.yaml as the recovery left it (its install marker), before the read below: an edit to it
        # landing meanwhile is read and applied too; a later one, or any .env edit, is seen by the next tick.
        own_write = profile_serve_signature(home)[0] if installed else None
        try:
            return (*self._read_primary_platforms(home, installed), own_write)
        except PlatformConfigUnreadable:
            self._primary_credential_print = credentials  # the fixed config re-runs this recovery too
            raise

    def _read_primary_platforms(self, home: Path, installed: list,
                                owns_env: Optional[Callable[[str], bool]] = None) -> tuple:
        """*owns_env*: a read for some platforms only. Just the names it accepts reach ``os.environ``, from the
        ``.env`` and from the YAML bridge; every other platform's settings in the result may be out of date."""
        from gateway.platforms._shared import bridge_env_only
        from gateway.run import _profile_runtime_scope
        bridge = contextlib.nullcontext() if owns_env is None else bridge_env_only(owns_env)
        if self._multiplex_on():
            invalidate_env_file_cache(home / ".env")
            with _profile_runtime_scope(home):
                fresh = load_platform_config_strict()
                wanted = [(p, c) for p, c in fresh.platforms.items() if self._primary_platform_wanted(p, c)]
                prints = {p: (c, platform_build_print(p, c, home)) for p, c in wanted}
        else:
            undo = self._apply_dotenv_changes(home, owns_env)
            try:
                with bridge:
                    fresh = load_platform_config_strict()
            except PlatformConfigUnreadable:
                undo()  # the running adapters keep reading the environment they were built from
                raise
            wanted = [(p, c) for p, c in fresh.platforms.items() if self._primary_platform_wanted(p, c)]
            prints = {p: (c, self._primary_build_print(p, c)) for p, c in wanted}
        return fresh, prints, _dependency_blocked(fresh), installed

    def _apply_dotenv_changes(self, home: Path, owns: Optional[Callable[[str], bool]] = None):
        """Standalone: what changed in ``home``'s ``.env`` since the last read, into ``os.environ`` (its
        adapters read it there). A key leaves ``os.environ`` only when the ``.env`` held it and no longer
        does: a value the process was launched with (Docker ``-e``, a unit's ``Environment=``) and the
        ``.env`` never named is not the ``.env``'s to remove. Returns the undo for a reconcile that
        cannot go on (its config is unreadable): the environment and the last read, as they were.
        *owns*: apply only the names it accepts; the last read keeps the others as they were, so the next
        full read still finds their changes."""
        import os
        from hermes_constants import is_launch_only_env_key
        current = _read_dotenv(home)
        previous = self._primary_dotenv
        # The managed .env's names stay as first read: no adapter reads the user's value of one, so an edit
        # to it neither reaches os.environ nor counts as a change of its platform.
        pinned = pinned_env_keys()
        current = {**{k: v for k, v in current.items() if process_env_key(k) not in pinned},
                   **{k: v for k, v in (previous or {}).items() if process_env_key(k) in pinned}}
        if owns is not None:
            current = {**{k: v for k, v in (previous or {}).items() if not owns(k)},
                       **{k: v for k, v in current.items() if owns(k)}}
        before = {}
        for key, value in current.items():
            if process_env_key(key) in pinned or (owns is not None and not owns(key)):
                continue
            if not is_launch_only_env_key(key) and os.environ.get(key) != value:
                before.setdefault(key, os.environ.get(key))
                os.environ[key] = value
        for key, value in (previous or {}).items():
            if key not in current and os.environ.get(key) == value:
                before.setdefault(key, value)
                os.environ.pop(key, None)
        self._primary_dotenv = current

        def _undo() -> None:
            for key, value in before.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
            self._primary_dotenv = previous
        return _undo

    def _restart_pending_or_draining(self) -> bool:
        """True once a graceful restart has been requested or cutover drain has begun."""
        return bool(getattr(self, "_restart_requested", False) or getattr(self, "_draining", False))

    async def _refresh_explicit_plugins(self, reason: str) -> PlatformPlan:
        """Only plugin code is reloadable for --config and caller-supplied settings.
        Never apply home config or dotenv edits, or adopt unmanaged adapters."""
        config = getattr(self, "config", None)
        if config is None or reason not in _PLUGIN_RELOAD_REASONS:
            return PlatformPlan((), (), ())
        if self._restart_pending_or_draining():
            logger.info("Skipping %s plugin hot-reload while gateway restart is pending or draining", reason)
            return PlatformPlan((), (), ())
        items = []
        built = getattr(self, "_primary_build_prints", None) or {}
        for platform, previous in list(built.items()):
            settings = config.platforms.get(platform)
            if not previous.plugin or settings is None:
                continue
            current = await asyncio.to_thread(self._primary_build_print, platform, settings)
            if self._restart_pending_or_draining():
                return PlatformPlan((), (), ())
            if current.plugin and previous.plugin != current.plugin:
                items.append((platform, settings, current))
        plan = PlatformPlan((), tuple(p for p, _, _ in items), ())
        if plan:
            self._primary_platform_plan = plan
            plan = await self._retire_primary_plan(plan, reason)
            if plan.restart:
                await self._hot_start_primary_platforms([item for item in items if item[0] in plan.restart])
        return plan

    async def _apply_primary_platform_plan(self, reason: str) -> tuple:
        """``(plan applied, plugins installed first, config signature after their install marker or None)``."""
        if reason in _PLUGIN_RELOAD_REASONS and self._restart_pending_or_draining():
            logger.info("Skipping %s platform reconcile while gateway restart is pending or draining", reason)
            return PlatformPlan((), (), ()), [], None
        fresh, wanted, blocked, installed, own_write = (
            await self._run_housekeeping_in_executor(self._load_primary_platforms_now))
        if reason in _PLUGIN_RELOAD_REASONS and self._restart_pending_or_draining():
            return PlatformPlan((), (), ()), installed, own_write
        self._primary_blocked_platforms = blocked
        built = getattr(self, "_primary_build_prints", None)
        if built is None:
            built = self._primary_build_prints = {}
        live = {*self.adapters, *(getattr(self, "_failed_platforms", None) or {})}
        plan = plan_platform_changes({p: bp for p, (_c, bp) in wanted.items()}, built, live)
        for platform in plan.forget:
            built.pop(platform, None)
        # Runner-read settings (the home channel) are live at once, whatever the adapter plan says.
        publish_runner_owned_settings(self.config.platforms, fresh.platforms)
        publish_profile_routes(self, fresh)
        plan = await self._execute_primary_plan(plan, fresh, wanted, built, reason)
        return plan, installed, own_write

    async def _execute_primary_plan(self, plan: PlatformPlan, fresh, wanted: dict, built: dict, reason: str) -> PlatformPlan:
        if not plan:
            return plan
        self._primary_platform_plan = plan  # what a ``pending`` verb answer reports while this runs
        logger.info("Platform reconcile (%s): start=%s restart=%s stop=%s", reason,
                    [p.value for p in plan.start], [p.value for p in plan.restart], [p.value for p in plan.stop])
        plan = await self._retire_primary_plan(plan, reason)
        for platform in plan.stop:
            built.pop(platform, None)
            if platform in fresh.platforms:
                self.config.platforms[platform] = fresh.platforms[platform]  # ty: ignore[missing-attribute]
            else:
                self.config.platforms.pop(platform, None)  # ty: ignore[missing-attribute]
        if plan.restart or plan.start:
            await self._hot_start_primary_platforms([(p, *wanted[p]) for p in (*plan.restart, *plan.start)])
        return plan

    async def _hot_start_primary_platforms(self, items: list, deps_verdicts: Optional[dict] = None) -> None:
        """Boot's prepare -> connect -> publish-or-queue path for platforms started mid-run. Under multiplex
        the whole create/connect runs in the default profile's scope: its adapters read their secrets
        there, and ``os.environ`` still holds the boot-time values. *deps_verdicts* reach these adapter
        builds only (see :meth:`_create_adapter_off_loop_deps`)."""
        from contextlib import nullcontext
        from gateway.run import _async_profile_runtime_scope, _dispose_unused_adapter
        scope = (_async_profile_runtime_scope(self._primary_platform_home()) if self._multiplex_on()
                 else nullcontext())
        primary = getattr(self, "_primary_profile_name", None) or "default"
        holder = object()  # this start's hold on the bots it checked, until they publish or fail
        async with scope:
            pending = []
            try:
                for platform, platform_config, build_print in items:
                    self.config.platforms[platform] = platform_config
                    adapter = await self._prepare_primary_adapter(platform, platform_config, build_print,
                                                                  deps_verdicts=deps_verdicts)
                    if adapter is None:
                        continue
                    if self._primary_claim_refused(platform, adapter):
                        await _dispose_unused_adapter(adapter)
                        continue
                    # Held from the check (no await between) through publication: a secondary profile's
                    # reconnect checking the same bot meanwhile sees it owned, so one bot never gets two
                    # consumers (a deferred secondary install landing beside this start, #147606).
                    self._hold_secondary_claims(  # ty: ignore[missing-attribute]
                        primary, platform, holder, self._adapter_claims(platform, adapter))  # ty: ignore[missing-attribute]
                    pending.append((platform, platform_config, adapter))
                if self._restart_pending_or_draining():
                    # Boot's abort path calls stop(). A running gateway may still be
                    # waiting for idle. Hand only already-prepared replacements to recovery.
                    for _, _, adapter in pending:
                        await _dispose_unused_adapter(adapter)
                    raw = None
                else:
                    raw = await self._start_connect_pending(pending)
                await self._start_aggregate_connect_results(raw or [], [], [])
                self._queue_aborted_hot_starts(pending, raw)
            finally:
                for platform, _config, _adapter in pending:
                    self._release_secondary_claims(primary, platform, holder)  # ty: ignore[missing-attribute]
        self.delivery_router.adapters = self.adapters
        if getattr(self, "_failed_platforms", None):
            self._ensure_reconnect_watcher_running()

    def _queue_aborted_hot_starts(self, pending: list, raw: Optional[list]) -> None:
        """Recover cancelled starts without overriding the aggregate's terminal failure decisions."""
        runner = cast("GatewayRunner", self)
        if not getattr(self, "_running", False):
            return
        if (getattr(self, "_stop_task", None) is not None
                or getattr(self, "_stop_requested_by_signal", False)
                or getattr(self, "_planned_takeover_shutdown", False)):
            return  # real shutdown in progress — never resurrect adapters being stopped
        failed = self._failed_platforms
        if failed is None:
            failed = self._failed_platforms = {}
        # None means the whole batch was torn down. Otherwise only explicit aborts
        # need recovery. A non-retryable failure deliberately has no reconnect slot.
        aborted = None if raw is None else {
            row[0] for row in raw if not isinstance(row, Exception) and row[3] == "aborted"
        }
        for platform, platform_config, adapter in pending:
            if aborted is not None and platform not in aborted:
                continue
            if platform in runner.adapters or platform in failed:
                continue
            if not self._primary_platform_wanted(platform, platform_config):
                continue
            failed[platform] = runner._reconnect_queue_entry(
                platform, adapter, platform_config, attempts=0, delay=0.0, queued=True)
            runner._update_platform_runtime_status(
                platform.value, platform_state="retrying", error_code=None,
                error_message="hot start did not connect replacement; queued for reconnect",
            )
            logger.warning("Platform reconcile: %s hot start did not land an adapter; queued for reconnect",
                           platform.value)

    def _deferred_install_serial(self) -> asyncio.Lock:
        """Boot's installs run one at a time, as boot ran them: a background one and a secondary profile's
        inline one alike. A lazy install refuses after 10 s on the shared dependency lock, and a refusal
        would park a platform whose install just had to wait."""
        if getattr(self, "_deferred_install_lock", None) is None:
            self._deferred_install_lock = asyncio.Lock()
        return self._deferred_install_lock

    @contextlib.asynccontextmanager
    async def _install_turn(self, platform):
        """Hold :meth:`_deferred_install_serial` around an inline build only when that build would run the
        platform's installer: a platform with nothing to install never waits behind a background install
        (boot awaits every secondary's preparation before it opens the inbound gate)."""
        from gateway.platform_registry import platform_registry
        if await self._run_in_executor_with_context(platform_registry.needs_install, platform.value):  # ty: ignore[missing-attribute]
            async with self._deferred_install_serial():
                yield
        else:
            yield

    async def _start_after_deferred_install(self, platform, slot: dict, build_print: BuildPrint,
                                            takeover: bool) -> None:
        """Boot's deferred platform: install its dependencies off the loop while boot goes on, then, once
        the gateway runs, start it through the mid-run start (claim check, cold connect, queue on failure)
        unless its slot was retired or replaced meanwhile. The cold connect keeps boot's ``--replace``
        authority (*takeover*), for that connect only; the install's verdict is reused, never re-run."""
        from gateway.platform_registry import platform_registry
        try:
            async with self._deferred_install_serial():
                # Retired (disabled) or shutting down while it waited its turn: no rebuild for nothing.
                if (self._failed_platforms.get(platform) is not slot  # ty: ignore[missing-attribute]
                        or self._startup_should_abort()):  # ty: ignore[missing-attribute]
                    return
                deps_ok = await self._run_in_executor_with_context(  # ty: ignore[missing-attribute]
                    platform_registry.ensure_deps, platform.value)
            while not getattr(self, "_running", False):
                if self._startup_should_abort():  # ty: ignore[missing-attribute]
                    return
                await asyncio.sleep(0.2)
            # Under the reconcile's lock, as every other platform change: a reconcile never sees this
            # platform neither queued nor connected, and a slot it retired or replaced stays retired.
            async with self._reconcile_lock():  # ty: ignore[missing-attribute]
                # Paused (`/platforms pause`) while it installed: it stays queued and paused, for resume.
                if self._failed_platforms.get(platform) is not slot or slot.get("paused"):  # ty: ignore[missing-attribute]
                    return
                del self._failed_platforms[platform]  # ty: ignore[missing-attribute]
                takeovers = getattr(self, "_deferred_takeover_platforms", None)
                if takeovers is None:
                    takeovers = self._deferred_takeover_platforms = set()
                if takeover:
                    takeovers.add(platform)
                try:
                    # Handed to this platform's adapter build only: never a context the connect, its tasks
                    # or a watcher started here inherit, nor runner state another profile's build reads.
                    await self._hot_start_primary_platforms([(platform, slot["config"], build_print)],
                                                            deps_verdicts={platform: deps_ok})
                finally:
                    takeovers.discard(platform)
        except Exception:
            logger.error("Platform '%s': start after its dependency install failed", platform.value, exc_info=True)
        finally:
            # Not started here (a restart pending that may yet be cancelled, an error): the watcher owns
            # the slot from now on, as for any queued platform, instead of holding it forever. A paused
            # slot keeps its pause: only `/platforms resume` re-arms it.
            if self._failed_platforms.get(platform) is slot:  # ty: ignore[missing-attribute]
                slot.pop("deferred_install", None)
                slot["hot_start"] = build_print  # the watcher starts it as this task would have
                if not slot.get("paused"):
                    slot["next_retry"] = time.monotonic()

    async def _hot_start_queued_platform(self, platform, slot: dict) -> None:
        """The watcher's start of a deferred boot platform its install task left queued (paused then
        resumed, an error): the mid-run start under the reconcile's lock, as that task's, so the claim
        check runs against the owners live now and a bot another profile took meanwhile is refused."""
        try:
            async with self._reconcile_lock():  # ty: ignore[missing-attribute]
                if self._failed_platforms.get(platform) is not slot or slot.get("paused"):  # ty: ignore[missing-attribute]
                    return
                del self._failed_platforms[platform]  # ty: ignore[missing-attribute]
                await self._hot_start_primary_platforms([(platform, slot["config"], slot["hot_start"])])
        except Exception:
            logger.error("Platform '%s': start after its dependency install failed", platform.value, exc_info=True)

    def _primary_claim_refused(self, platform, adapter) -> bool:
        """A secondary profile already polls this bot / binds this listener: never a second consumer."""
        primary = getattr(self, "_primary_profile_name", None) or "default"
        owners = {c: n for c, n in self._current_claim_owners().items() if n != primary}
        for kind, claim in zip(("credential", "listener"), self._adapter_claims(platform, adapter)):
            if claim is not None and self._refuse_duplicate_claim(claim, owners, primary, platform, kind):
                return True
        return False

    async def _retire_primary_plan(self, plan: PlatformPlan, reason: str) -> PlatformPlan:
        """Limit the receipt and replacement builds to platforms we actually retired."""
        reloading = reason in _PLUGIN_RELOAD_REASONS
        retired = set()
        for platform in (*plan.stop, *plan.restart):
            if not reloading:
                await self._retire_primary_platform(platform)
                continue
            if self._restart_pending_or_draining():
                break
            if not await self._retire_primary_platform(platform, defer_on_restart=True):
                break
            retired.add(platform)
        if not reloading or not self._restart_pending_or_draining():
            return plan
        applied = replace(plan, start=(), stop=tuple(p for p in plan.stop if p in retired),
                          restart=tuple(p for p in plan.restart if p in retired))
        self._primary_platform_plan = applied
        return applied

    async def _retire_primary_platform(self, platform, *, defer_on_restart: bool = False) -> bool:
        """Return False if a plugin reload yielded to restart before taking the adapter down."""
        adapter = self.adapters.get(platform)
        if defer_on_restart and adapter is not None:
            # Keep serving until the last await before removal. A restart can be
            # requested while we wait for a long-running turn to finish.
            await self._await_adapter_turns(platform, adapter)
            if self._restart_pending_or_draining():
                return False
        (getattr(self, "_failed_platforms", None) or {}).pop(platform, None)
        if adapter is None:
            return True
        if not defer_on_restart:
            await self._await_adapter_turns(platform, adapter)
        if self.adapters.get(platform) is adapter:
            self.adapters.pop(platform, None)
        await self._bounded_adapter_teardown(adapter, platform)
        self._update_platform_runtime_status(platform.value, platform_state="disabled",
                                             error_code=None, error_message=None)
        return True

    def _note_secondary_build(self, profile_name: str, platform, build_print: BuildPrint) -> None:
        prints = getattr(self, "_profile_build_prints", None)
        if prints is None:
            prints = self._profile_build_prints = {}
        prints.setdefault(profile_name, {})[platform] = build_print.built()

    def _secondary_build_print(self, profile_home: Path, platform, platform_config) -> BuildPrint:
        """Blocking; call inside the profile's scope (its plugin registry decides ``registered``)."""
        return platform_build_print(platform, platform_config, profile_home)

    async def _secondary_wanted_prints(self, profile_home: Path, platforms: dict) -> dict:
        """The build print of every one of *platforms* a named profile wants: enabled, with a credential in
        its own scope."""
        from contextvars import copy_context
        from gateway.run import _platform_has_bot_credential, _profile_runtime_scope
        with _profile_runtime_scope(profile_home, hydrate_secrets=False):
            wanted = {p: c for p, c in platforms.items() if c.enabled and _platform_has_bot_credential(p, c)}
            ctx = copy_context()
        return await asyncio.to_thread(
            ctx.run, lambda: {p: self._secondary_build_print(profile_home, p, c) for p, c in wanted.items()})

    async def _execute_secondary_plan(self, profile_name: str, profile_home: Path, fresh, wanted: Optional[dict],
                                      claimed: dict, batch, *, among: Optional[set] = None) -> None:
        """Apply a named profile's loaded config *fresh*: publish it, retire what *wanted* (its
        :meth:`_secondary_wanted_prints`; None on a first serve, which has nothing to retire) no longer
        covers, and stage what is missing into *batch* for the caller to connect. A failure releases what it
        staged. *among*: only these platforms; the profile's others keep their config and adapters."""
        from gateway.run_adapters_recovery import _StagedProfileAdapter
        configs = getattr(self, "_profile_configs", None)
        if configs is None:
            configs = self._profile_configs = {}
        if among is None:
            configs[profile_name] = fresh
        else:
            for platform in among:
                if platform in fresh.platforms:
                    configs[profile_name].platforms[platform] = fresh.platforms[platform]
                else:
                    configs[profile_name].platforms.pop(platform, None)
        if wanted is not None:
            await self._retire_stale_profile_platforms(profile_name, profile_home, wanted, claimed, among=among)
        multiplex = self._multiplex_on()  # ty: ignore[missing-attribute]
        profile_map = self._profile_adapters.setdefault(profile_name, {})  # ty: ignore[missing-attribute]
        checkpoint = batch.checkpoint()
        try:
            for platform, platform_config in fresh.platforms.items():
                if among is not None and platform not in among:
                    continue
                if platform_config.enabled:
                    self._renew_systemd_boot_during_prep(batch, platform)  # ty: ignore[missing-attribute]
                adapter = await self._prepare_one_profile_platform(  # ty: ignore[missing-attribute]
                    profile_name, profile_home, platform, platform_config, multiplex, profile_map,
                    defer_install=batch.defer_installs)
                if adapter is not None:
                    self._stage_or_defer_adapter(  # ty: ignore[missing-attribute]
                        _StagedProfileAdapter(profile_name, profile_home, platform, adapter), claimed, batch)
        except BaseException:
            batch.rollback(self._release_secondary_claims, checkpoint)  # ty: ignore[missing-attribute]
            raise

    async def _retire_stale_profile_platforms(self, profile_name: str, profile_home: Path, wanted: dict,
                                              claimed: dict, *, among: Optional[set] = None) -> None:
        """Retire live adapters whose platform is no longer *wanted* (platform -> build print) or whose print
        changed; :meth:`_execute_secondary_plan` then builds whatever is missing (the restart's second
        half). A retired adapter's claims leave ``claimed``: its own rebuild is not a duplicate. *among*:
        judge only these platforms."""
        profile_map = self._profile_adapters.get(profile_name) or {}
        queued = (getattr(self, "_profile_failed_platforms", None) or {}).get(profile_name) or {}
        built = (getattr(self, "_profile_build_prints", None) or {}).setdefault(profile_name, {})
        judged = built if among is None else {p: bp for p, bp in built.items() if p in among}
        plan = plan_platform_changes(wanted, judged, {*profile_map, *queued})
        for platform in plan.forget:
            built.pop(platform, None)
        plans = getattr(self, "_profile_platform_plans", None)
        if plans is None:
            plans = self._profile_platform_plans = {}
        plans[profile_name] = plan
        for platform in (*plan.stop, *plan.restart):
            await self._retire_secondary_platform(profile_name, profile_home, platform, queued, claimed)
            built.pop(platform, None)
            logger.info("Platform reconcile: %s %s (profile: %s)", platform.value,
                        "restarting" if platform in plan.restart else "stopped", profile_name)
        self._disown_removed_secondary_bots(profile_name, wanted, among)

    def _disown_removed_secondary_bots(self, profile_name: str, wanted: dict, among: Optional[set] = None) -> None:
        """The profile's bot ownership outlives a disconnect (cron and delivery keep its routed homes off
        the primary's bot meanwhile), not the bot's removal from its config: drop the record for a bot the
        config no longer wants once nothing runs, is queued or still holds its claim. A held one (a fatal
        teardown, a cancelled reconnect still settling) gets a rescan when its hold is released.
        *among*: judge only these platforms (``wanted`` says nothing about the others)."""
        held = {*(getattr(self, "_secondary_held_claims", None) or {}),
                *(key for _owner, key, _claims in (getattr(self, "_teardown_held_claims", None) or {}).values())}
        running = self._secondary_running_platforms(profile_name)
        owned = (getattr(self, "_profile_bot_platforms", None) or {}).get(profile_name) or set()
        for platform in (owned if among is None else owned & among) - wanted.keys() - running:
            if (profile_name, platform) in held:
                self._rescan_on_release.add((profile_name, platform))  # ty: ignore[missing-attribute]
            else:
                self._disown_secondary_platform(profile_name, platform)  # ty: ignore[missing-attribute]

    async def _retire_secondary_platform(self, profile_name, profile_home, platform, queued, claimed) -> None:
        from gateway.run import _profile_runtime_scope
        task = queued.pop(platform, None)
        if isinstance(task, asyncio.Task) and not task.done():
            task.cancel()  # awaited: its claim hold must be gone before the rebuild below
            _done, unsettled = await asyncio.wait([task], timeout=self._adapter_disconnect_timeout_secs())
            if unsettled:
                # Still releasing (its hold blocks the rebuild below): rebuild once it settles. When the
                # task holds the claim its release is that moment, and it already brings a rescan.
                logger.info("Platform reconcile: %s reconnect still settling; rebuilding when it does "
                            "(profile: %s)", platform.value, profile_name)
                key = (profile_name, platform)
                hold = (getattr(self, "_secondary_held_claims", None) or {}).get(key)
                if hold is not None and hold[0] is task:
                    self._rescan_on_release.add(key)  # ty: ignore[missing-attribute]
                else:
                    task.add_done_callback(
                        lambda _t: self._schedule_platform_reconcile(profile_name, "reconnect-settled"))
        profile_map = self._profile_adapters.get(profile_name) or {}
        adapter = profile_map.get(platform)
        if adapter is None:
            return
        await self._await_adapter_turns(platform, adapter)
        if profile_map.get(platform) is adapter:
            profile_map.pop(platform, None)
        claims = self._adapter_claims(platform, adapter)
        for claim in claims:
            if claim is not None and claimed.get(claim) == profile_name:
                del claimed[claim]
        self._hold_secondary_claims(profile_name, platform, adapter, claims)
        try:
            with _profile_runtime_scope(profile_home, hydrate_secrets=False):
                await self._bounded_adapter_teardown(adapter, platform, profile=profile_name)
        finally:
            self._release_secondary_claims(profile_name, platform, adapter)
        self._update_platform_runtime_status(f"{profile_name}:{platform.value}", platform_state="disabled",
                                             error_code=None, error_message=None)

    async def _await_adapter_turns(self, platform, adapter) -> None:
        """Wait until no in-flight turn is answered by ``adapter`` (the bot that received it, whatever
        profile it routed to), bounded by ``agent.restart_drain_timeout``: a retired adapter delivers the
        reply it owes. A turn with no known source counts when it runs on the same platform."""
        from hermes_cli.gateway import _get_restart_drain_timeout
        deadline = time.monotonic() + await asyncio.to_thread(_get_restart_drain_timeout)

        def _answers(key: str) -> bool:
            source = self._get_cached_session_source(key)
            answering = self._delivery_adapter_for(source) if source is not None else None
            if answering is not None:
                return answering is adapter
            return _turn_platform(key) == platform.value

        def _busy() -> list:
            return [key for key in self._snapshot_running_agents() if _answers(key)]

        busy = _busy()
        if busy:
            logger.info("Platform reconcile: %s waits for %d in-flight turn(s) before it goes down",
                        platform.value, len(busy))
        while busy and time.monotonic() < deadline and getattr(self, "_running", False):
            await asyncio.sleep(_TURN_POLL_SECS)
            busy = _busy()

    # ── live state ───────────────────────────────────────────────────────────────────────────────

    # ``unavailable``: wanted, yet no adapter runs or is queued (no plugin/dependency, refused claim,
    # non-retryable connect failure). Every other state needs nothing a restart would add.
    def _primary_platform_states(self) -> dict:
        failed = getattr(self, "_failed_platforms", None) or {}
        states = {p.value: ("connected" if p in self.adapters else "retrying" if p in failed
                            else "disabled" if not c.enabled
                            else "unavailable" if self._primary_platform_wanted(p, c) else "not_configured")
                  for p, c in self.config.platforms.items()}
        for name in getattr(self, "_primary_blocked_platforms", None) or {}:
            states.setdefault(name, "unavailable")
        return states

    def _secondary_platform_states(self, profile_name: str) -> dict:
        from gateway.config import SHARED_LISTENER_MIRROR_PLATFORMS, Platform
        from gateway.run import _platform_has_bot_credential, _profile_runtime_scope
        cfg = (getattr(self, "_profile_configs", None) or {}).get(profile_name)
        home = (self._served_profile_homes or {}).get(profile_name)
        live = self._profile_adapters.get(profile_name) or {}
        queued = (getattr(self, "_profile_failed_platforms", None) or {}).get(profile_name) or {}
        states = {}
        if cfg is None or home is None:
            return states
        with _profile_runtime_scope(home, hydrate_secrets=False):
            for p, c in cfg.platforms.items():
                states[p.value] = (
                    "connected" if p in live else "retrying" if p in queued else "disabled" if not c.enabled
                    # Served through the default profile's listener / shared ingress (startup's skips).
                    else "shared" if p is Platform.RELAY or p.value in SHARED_LISTENER_MIRROR_PLATFORMS
                    else "unavailable" if _platform_has_bot_credential(p, c) else "not_configured")
        return states


def requested_profile(runner: Any, params: dict) -> tuple[Optional[str], Optional[dict]]:
    """``(profile name, refusal)`` for a verb's ``home``: name None = the launch profile."""
    from hermes_constants import get_process_hermes_home, hermes_home_key
    requested = Path(str(params.get("home") or get_process_hermes_home())).expanduser()
    key = hermes_home_key(requested)
    if key in (hermes_home_key(runner._primary_platform_home()), hermes_home_key(get_process_hermes_home())):
        return None, None
    served = (getattr(runner, "_served_profile_homes", None) or {}).items()
    name = next((str(n) for n, h in served if hermes_home_key(h) == key), None)
    if name is None:
        return None, {"applied": False, "error": "home is not served by this gateway", "home": str(requested)}
    return name, None


def reconcile_platforms_verb(runner: Any, loop: asyncio.AbstractEventLoop):
    """Control-socket ``reconcile-platforms`` ``{"home": <profile home>}`` (default: the gateway's own):
    apply that served profile's platform diff now and answer its per-platform live state. Runs on the
    socket executor: marshal onto the loop, bounded; a longer connect answers ``pending``."""
    import concurrent.futures

    def _deliver(receipt: dict) -> dict:
        """This thread returns the answer, so it drains the ledger (PlatformChangeLedger), and waits on
        nothing after. The drain is one cut: the unreported changes with the states of the newest
        reconcile that recorded any (this ask's own, or one that finished after it)."""
        profile = receipt.get("profile")
        if profile is None:
            return receipt
        answer = runner.platform_change_ledger.drain(profile)
        if answer is None:  # it left the served set since: what it applied is owed to no one
            return {**receipt, **{k: [] for k in _CHANGE_LISTS}, "changed": False}
        return answer

    def _handler(params: Optional[dict] = None) -> dict:
        name, refused = requested_profile(runner, params or {})
        if refused is not None:
            return refused
        future = asyncio.run_coroutine_threadsafe(runner.answer_platform_reconcile(name), loop)
        try:
            return _deliver(future.result(timeout=_VERB_WAIT_SECS))
        except concurrent.futures.TimeoutError:
            # The reconcile runs on; what it applies stays in the ledger for the next ask.
            # Still connecting (or draining a turn): name what it is doing, so callers can say so.
            plan = runner.platform_plan_in_flight(name) or PlatformPlan((), (), ())
            return {"applied": True, "pending": True, "starting": [p.value for p in plan.start],
                    "restarting": [p.value for p in plan.restart], "stopping": [p.value for p in plan.stop],
                    "installing": name is None and bool(getattr(runner, "_primary_installing", False))}

    return _handler


def _recover_beside_start() -> asyncio.Future:
    """The left-core / catalog plugin recovery for the homes the runner loads first, on its own thread."""
    from agent.memory_provider import spawn_context_thread
    from gateway.run_catalog_recovery import start_recovery
    from gateway.run_startup import recover_left_core_at_gateway_start
    loop = asyncio.get_running_loop()
    future = loop.create_future()

    def _settle(outcome, error) -> None:
        if not future.done():
            future.set_exception(error) if error is not None else future.set_result(outcome)

    def _run() -> None:
        try:
            with start_recovery():
                outcome, error = recover_left_core_at_gateway_start(), None
        except Exception as exc:  # health: allow BLE001 -- handed to the awaiting start, never lost
            outcome, error = None, exc
        if not loop.is_closed():
            loop.call_soon_threadsafe(_settle, outcome, error)

    # A daemon thread, not the loop's executor: a clone that hangs must not hold a gateway stop.
    spawn_context_thread(_run, name="gateway-start-plugin-recovery").start()
    return future


async def recover_plugins_for_start(*, skip: bool = False) -> tuple:
    """Gateway start: run the plugin recovery beside the start instead of ahead of it, so an install (or a
    wait on another installer's lock) never holds back the platforms that are ready. ``(installed, rest)``:
    ``installed`` True when it finished within :data:`_RECOVERY_HEAD_START_SECS` and installed a platform
    plugin (the runner's config must be re-read); ``rest`` the recovery still running, else None (hand it
    to :func:`start_recovered_platforms`). ``skip``: a ``--sessions-only`` boot connects no platform, so it
    installs no platform plugin either."""
    if skip:
        return False, None
    recovery = _recover_beside_start()
    done, _pending = await asyncio.wait({recovery}, timeout=_RECOVERY_HEAD_START_SECS)
    if done:
        return bool(recovery.result()), None
    logger.info("Plugin install for this profile's platforms continues beside the start; "
                "the platforms it brings start when it lands")
    return False, recovery


def start_recovered_platforms(runner: Any, recovery: Optional[asyncio.Future]) -> None:
    """Once the runner runs: when the still-running recovery installs a platform plugin, reconcile the
    launch profile, which starts the platform the plugin registers (a runner not running ignores it)."""
    if recovery is None:
        return

    def _done(future: asyncio.Future) -> None:
        if future.cancelled():
            return
        if future.exception() is not None:
            logger.warning("gateway-start plugin recovery failed: %s", future.exception())
        elif future.result():
            runner._schedule_platform_reconcile(None, "plugin-installed")
    recovery.add_done_callback(_done)

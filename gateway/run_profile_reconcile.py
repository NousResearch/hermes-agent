"""Hot-serve for ``gateway.multiplex_profiles``: keep the served-profile set in step with ``profiles/``
while the multiplexer runs, instead of snapshotting it once at boot.

Three things were start-time snapshots: the secondary adapter set (``_start_secondary_profile_adapters``),
the ``served_profiles`` record in ``gateway_state.json`` (``_record_served_profiles``) and the cron
ticker's ``profile_homes`` list. Everything else (``/p/<profile>/`` prefixes, profile-route eligibility,
handoff/kanban watchers, shared ingress) already reads ``profiles_to_serve()`` / ``_profile_adapters``
live, so reconciling those three is enough for a profile created after boot to be served.

``reconcile_served_profiles`` runs on the loop under one lock, triggered by the ``rescan-profiles`` control
verb (``hermes_cli/profiles.py`` create/delete fire it through the control socket) and by the supervised
``_profile_reconcile_watcher`` every ``_PROFILE_RESCAN_INTERVAL_SECS`` as the safety net. A served profile whose ``config.yaml``/``.env``
changed since its adapters were last built is re-scanned too: creators make the profile first and add the
bot token afterwards, and without this an adapter-less profile would stay adapter-less forever.

The same watcher tick (on every gateway, multiplexed or not) re-syncs a home's shell hooks when its
``shell-hooks-allowlist.json`` (or ``config.yaml``) changed: a non-TTY gateway skips unconsented hooks, so consent recorded
afterwards must register them without a restart (#132993). That re-runs hook registration only, never
an adapter rebuild.
"""
from __future__ import annotations

import asyncio
import logging
from functools import partial
from pathlib import Path
from typing import Any, Dict, Optional

import home_retirement
from gateway.run_platform_reconcile import GatewayPlatformReconcileMixin
from gateway.run_shutdown import _log_suppressed
from hermes_cli.config_backend import ConfigBackendUnavailable
from utils import file_cache_version

logger = logging.getLogger(__name__)

_PROFILE_RESCAN_INTERVAL_SECS = 30.0
_PROFILE_SIGNATURE_FILES = (".env",)  # config.yaml: the config backend's version, below
# Bound for one own-gateway liveness probe (``live_gateway_pid_for_home``): the control-socket
# read it can end in has no timeout of its own — on Windows the named pipe stalls there until
# its peer answers — so the await needs one. A healthy identify answers in milliseconds.
_OWN_GATEWAY_PROBE_TIMEOUT_SECS = 5.0
_RETIRE_WAIT_SECS = 10.0


def _release_retired_homes(in_service: list[Path]) -> None:
    """The watcher's tick: homes whose last work has ended since they were retired, or that went unserved."""
    from hermes_cli.plugins import retire_removed_homes
    try:
        retire_removed_homes()
        home_retirement.release_idle(keep=in_service)
    except (Exception, ConfigBackendUnavailable):  # nobody awaits it, and a SystemExit in a task ends the loop
        logger.warning("Releasing retired profiles failed; retrying next cycle", exc_info=True)


def _stat_signature(path: Path) -> Optional[tuple]:
    try:
        return file_cache_version(path, always_digest=True)  # stored, compared on a later tick
    except OSError:
        return None


def profile_serve_signature(home: Path) -> tuple:
    """Change detector for a served profile's credentials/config: the config backend's signature
    of its config layer, then ``file_cache_version`` of ``.env``. Each is hashed every time
    (``always_digest``) where it is a file: it is compared long after it was taken, and a racy
    digest going empty would read as a change and reconnect the profile's adapters. A remote layer
    changes with no local file change, so its signature is the backend's version. A config backend
    outage raises ``ConfigBackendUnavailable``; the reconcile cycle contains it and retries."""
    from hermes_cli.config_backend import config_version_or_none, supports_file_tooling
    cfg = Path(home) / "config.yaml"
    sig = [_stat_signature(cfg) if supports_file_tooling() else config_version_or_none(cfg)]
    for name in _PROFILE_SIGNATURE_FILES:
        try:
            sig.append(file_cache_version(Path(home) / name, always_digest=True))
        except OSError:
            sig.append(None)
    return tuple(sig)


async def record_served_profiles_off_loop(runner, active: str, profile_homes) -> None:
    """``runner._record_served_profiles`` with any missing signature hashed in a worker first, so
    ``_note_served_profiles``'s refill (the launch profile at startup) reads no file on the loop."""
    profile_homes = list(profile_homes)
    sigs = getattr(runner, "_served_profile_signatures", None)
    sigs = sigs if isinstance(sigs, dict) else {}
    missing = [(str(name), Path(home)) for name, home in profile_homes if not sigs.get(str(name))]
    if missing:
        fresh = await asyncio.to_thread(lambda: {name: profile_serve_signature(home) for name, home in missing})
        runner._served_profile_signatures = {**sigs, **fresh}
    runner._record_served_profiles(active, profile_homes)


async def _profiles_to_serve_off_loop(**flags) -> list[tuple[str, Path]]:
    """``profiles_to_serve(multiplex=True, **flags)`` in a worker thread: the listing stats every
    profile's ``config.yaml`` and parked marker, and under host memory starvation one such stat on
    the loop outlasted the liveness watchdog, which exited the gateway with code 75 (#165417)."""
    from hermes_cli.profiles import profiles_to_serve
    return await asyncio.to_thread(partial(profiles_to_serve, multiplex=True, **flags))


def _added_profile_candidate() -> Optional[Path]:
    """Blocking preflight of ``_multiplex_for_added_profile``: the launch home when this gateway is
    standalone only because the host had one profile and a second one (counting parked and
    run-elsewhere profiles, which can come back without a host restart) exists now, else None."""
    from hermes_cli.gateway_multiplex_mode import (
        AUTO_MIGRATION_OPTED_OUT_REASON, SINGLE_PROFILE_REASON, recorded_standalone_reason)
    from hermes_cli.profiles import profiles_to_serve
    from hermes_constants import get_default_hermes_root, get_process_hermes_home
    if recorded_standalone_reason() not in (SINGLE_PROFILE_REASON, AUTO_MIGRATION_OPTED_OUT_REASON):
        return None
    launch = get_process_hermes_home().resolve()
    if launch != get_default_hermes_root().resolve():
        return None  # only the default home runs the multiplexer (``_launch_home_may_multiplex``)
    if len(profiles_to_serve(multiplex=True, include_parked=True, include_run_elsewhere=True)) < 2:
        return None
    return launch


def _added_profile_blocker(launch: Path) -> Optional[str]:
    """Why a single-profile boot must not start multiplexing now that a second profile exists: the
    ``gateway.auto_multiplex_migration: false`` opt-out on the default profile, else boot's preflight."""
    from hermes_cli.gateway_migrate_guards import auto_migration_opted_out
    from hermes_cli.gateway_multiplex_mode import AUTO_MIGRATION_OPTED_OUT_REASON, implicit_multiplex_blocker
    if auto_migration_opted_out(launch):
        return AUTO_MIGRATION_OPTED_OUT_REASON
    return implicit_multiplex_blocker()


def _watch_plugin_updates(homes: tuple[Path, ...], multiplex: bool, audit: bool) -> None:
    """Run off the event loop. Do not create managers or discover providers just to watch them."""
    import sys
    from gateway.run import _profile_runtime_scope
    from gateway.run_turn import GatewayTurnMixin
    from hermes_constants import hermes_home_key
    from hermes_cli.plugins_revision import reconcile_publications

    plugins = sys.modules.get("hermes_cli.plugins")
    providers = sys.modules.get("providers")
    for home in homes:
        try:
            key = hermes_home_key(home.absolute())
            manager = getattr(plugins, "_plugin_managers_by_home", {}).get(key)
            active = getattr(providers, "has_active_provider_plugins", None)
            check_providers = active is not None and active(key)
            if manager is None and not check_providers:
                continue
            scope = (_profile_runtime_scope(home) if multiplex else GatewayTurnMixin._standalone_launch_scope())
            with scope:
                if manager is not None:
                    reconcile_publications(manager, audit=audit)
                if check_providers and providers is not None:
                    providers.refresh_published_home()  # needs no tool manager
        except BlockingIOError:
            # Said at every audit only: an install that was interrupted holds updates back until one recovers it.
            logger.log(logging.WARNING if audit else logging.DEBUG,
                       "Plugin updates in %s are on hold: an install is in progress or was interrupted", home)
        except (Exception, ConfigBackendUnavailable):
            logger.warning("Plugin revision check failed for %s; retaining the active version", home, exc_info=True)


class GatewayProfileReconcileMixin(GatewayPlatformReconcileMixin):
    """Runtime reconciliation of the multiplexed served-profile set (hot add / unroute / credential-add);
    each profile's own platform adapters follow its config through the platform reconcile base."""

    _served_profile_homes: Optional[dict[str, Path]] = None
    _served_profile_signatures: Optional[dict[str, tuple]] = None
    _profile_reconcile_lock: Optional[asyncio.Lock] = None
    _profile_own_gateway_warned: Optional[set[str]] = None
    _profile_probe_timeout_warned: Optional[set[str]] = None
    _hook_consent_signatures: Optional[dict[str, Optional[tuple]]] = None
    _single_profile_blocker_logged: Optional[str] = None

    # ── state helpers ─────────────────────────────────────────────────────────────────────────────

    def _reconcile_lock(self) -> asyncio.Lock:
        if self._profile_reconcile_lock is None:
            self._profile_reconcile_lock = asyncio.Lock()
        return self._profile_reconcile_lock

    def served_profile_names(self) -> list:
        """Profiles this multiplexer currently serves (active first), from the live bookkeeping."""
        homes = self._served_profile_homes or {}
        active = getattr(self, "_primary_profile_name", None) or "default"
        return ([active] if active in homes or not homes else []) + sorted(n for n in homes if n != active)

    def _note_served_profiles(self, profile_homes) -> None:
        """Called by ``_record_served_profiles``: remember the served set and each home's signature."""
        homes = {str(name): Path(home) for name, home in profile_homes}
        self._served_profile_homes = homes
        sigs = self._served_profile_signatures if isinstance(self._served_profile_signatures, dict) else {}
        self._served_profile_signatures = {name: sigs.get(name) or profile_serve_signature(home)
                                           for name, home in homes.items()}

    # ── watcher ───────────────────────────────────────────────────────────────────────────────────

    async def _profile_reconcile_watcher(self, interval: float = _PROFILE_RESCAN_INTERVAL_SECS) -> None:
        """Supervised safety net, every ``interval`` seconds: re-sync shell hooks whose consent changed
        (every gateway), then rescan ``profiles/`` when multiplexing (creators signal the control
        socket for an immediate rescan); a gateway standalone only because the host had one profile
        starts multiplexing here once a second one exists."""
        await self._start_primary_platform_watch()
        await self._watch_platforms_during_warmup()
        releasing: Optional[asyncio.Future] = None
        checking: Optional[asyncio.Task] = None
        tick = 0
        try:
            while self._running:
                await asyncio.sleep(interval)
                if not self._running:
                    return
                try:
                    await self._sync_hooks_on_consent_change()
                    # Every gateway: the launch profile's own platforms follow its config/.env too.
                    await self._reconcile_primary_platforms_if_changed()
                    await self._reconcile_cron_scheduler()
                    # One background pass at a time, after startup. Slow media cannot stall the loop.
                    multiplex = self._multiplex_on()  # ty: ignore[missing-attribute] -- supplied by GatewayRunner
                    if checking is None or checking.done():
                        from hermes_constants import get_process_hermes_home
                        homes = (get_process_hermes_home(), *(self._served_profile_homes or {}).values())
                        checking = asyncio.create_task(asyncio.to_thread(
                            _watch_plugin_updates, tuple(dict.fromkeys(map(Path, homes))), multiplex, tick % 10 == 0))
                        tick += 1
                    # Not awaited: it runs plugin code, and a plugin that hangs must not end the rescans.
                    if releasing is None or releasing.done():
                        releasing = asyncio.ensure_future(asyncio.to_thread(_release_retired_homes, self._homes_in_service()))
                    # A standalone gateway never runs a profile reconcile from the watcher, unless it is the
                    # single-profile boot that starts multiplexing in place for a newly created profile.
                    if multiplex or await self._multiplex_for_added_profile():
                        await self.reconcile_served_profiles(reason="watcher")
                except asyncio.CancelledError:
                    raise
                except (Exception, ConfigBackendUnavailable):  # a config outage is a SystemExit by design
                    logger.warning("Served-profile reconcile failed; retrying next cycle", exc_info=True)
        finally:
            # Drain the asyncio wrappers without waiting for plugin code already running in a thread.
            workers = [task for task in (checking, releasing) if task is not None]
            for task in workers:
                task.cancel()
            await asyncio.gather(*workers, return_exceptions=True)

    async def _reconcile_cron_scheduler(self) -> None:
        """A second profile on the host moves an external cron provider to the built-in ticker even
        when this gateway does not multiplex; see ``fall_back_to_builtin_cron``. Best-effort: a
        failed listing is retried on the next rescan and never blocks the profile reconcile."""
        from gateway.run_bootstrap import fall_back_to_builtin_cron
        with _log_suppressed(logging.WARNING, "cron scheduler fallback check failed; retrying next rescan",
                             exc_info=True):
            await fall_back_to_builtin_cron(self)

    async def _sync_hooks_on_consent_change(self) -> None:
        """Re-sync the shell hooks of each home (launch + served) whose consent allowlist or config
        changed since the last tick, under that home's scope: hooks consented since start register, revoked ones stop
        firing. A home seen for the first time syncs once (consent may have landed after startup
        registered). Hook registration only: adapters and sessions are never touched."""
        from hermes_constants import get_process_hermes_home
        homes = {Path(h) for h in (get_process_hermes_home(), *(self._served_profile_homes or {}).values())}
        self._hook_consent_signatures = await asyncio.to_thread(
            self._resync_changed_hook_consent, homes, self._hook_consent_signatures or {})

    def _resync_changed_hook_consent(self, homes, seen: dict) -> dict:
        """Blocking half of ``_sync_hooks_on_consent_change``; returns the signatures it applied. The
        key covers ``config.yaml`` too: a sync that read an empty/unreadable config applied nothing,
        so its recovery must re-run it. A failed sync is left unrecorded and retried next tick."""
        from agent.shell_hooks import ALLOWLIST_FILENAME, sync_from_config
        from gateway.run import _load_gateway_config, _profile_runtime_scope
        from gateway.run_turn import GatewayTurnMixin
        current = {}
        for home in (h.resolve() for h in homes):
            sig = tuple(_stat_signature(home / name) for name in (ALLOWLIST_FILENAME, "config.yaml"))
            if seen.get(str(home), ()) == sig:
                current[str(home)] = sig
                continue
            load = partial(_load_gateway_config, home / "config.yaml")
            scope = (_profile_runtime_scope(home) if self._multiplex_on()
                     else GatewayTurnMixin._standalone_launch_scope())
            try:
                with scope:
                    sync_from_config(load)
            except Exception:  # health: allow BLE001 -- one home's failure never blocks the others
                logger.warning("shell-hook re-sync failed for %s; retrying next cycle", home, exc_info=True)
                continue
            current[str(home)] = sig
        return current

    # ── reconcile ─────────────────────────────────────────────────────────────────────────────────

    async def reconcile_served_profiles(self, *, reason: str = "request") -> dict[str, Any]:
        """Diff ``profiles/`` (what exists now) against the served set (the process reservation):
        reserve + build the runtime and start adapters for new profiles, tear down, unroute and
        unreserve deleted ones, (re)build adapters for served profiles whose config/.env changed.
        Other profiles' adapters are never touched. A new profile whose home another gateway owns or
        whose store is unusable is parked (logged, not served) and left for an explicit rescan.
        Returns ``{"added", "removed", "rescanned", "parked", "served_profiles"}``."""
        from gateway.run import MultiplexConfigError
        result: dict[str, Any] = {"added": [], "removed": [], "rescanned": [], "parked": [], "reason": reason}
        await self._reconcile_cron_scheduler()
        if not self._multiplex_on() and not await self._multiplex_for_added_profile():
            return {**result, "multiplex": False, "served_profiles": self.served_profile_names()}
        if not self._running or self._served_profile_homes is None:
            # Startup enumerates profiles/ itself; a rescan before it finishes has nothing to diff against.
            return {**result, "pending": True, "served_profiles": self.served_profile_names()}
        async with self._reconcile_lock():
            active = getattr(self, "_primary_profile_name", None) or "default"
            live = {str(name): Path(home) for name, home in await _profiles_to_serve_off_loop()}
            listed = set(live)  # a probe skip below is not a deletion: it never clears a parked verdict
            known = dict(self._served_profile_homes or {})
            from gateway.status import live_gateway_pid_for_home

            blocked = set()
            timed_out = set()
            warned = self._profile_own_gateway_warned or set()
            timeout_warned = self._profile_probe_timeout_warned or set()
            for name in list(live):
                if name == active or name in known:
                    continue
                # The probe can end in a control-socket read that has no timeout of its own
                # (a Windows named pipe stalls there until its peer answers). Inline on the
                # loop thread it parked shutdown_watchdog liveness probes and the multiplexer
                # was hard-killed with exit 75 (#132547). Probe off the loop, bounded: a
                # stalled probe only wedges one bounded housekeeping worker for this cycle
                # (wait_for cancels the still-queued await), never the event loop.
                try:
                    pid = await asyncio.wait_for(
                        self._run_housekeeping_in_executor(live_gateway_pid_for_home, live[name]),
                        timeout=_OWN_GATEWAY_PROBE_TIMEOUT_SECS)
                except TimeoutError:
                    # Unprovable is not "own gateway running": skip it this cycle without
                    # warning about (or remembering) a gateway that may not exist. Warn once
                    # per stall; a peer that stays wedged repeats at DEBUG every cycle.
                    timed_out.add(name)
                    log = logger.debug if name in timeout_warned else logger.warning
                    log("[MULTIPLEX] Own-gateway probe for profile '%s' timed out; "
                        "not serving it this cycle", name)
                    del live[name]
                    continue
                if pid is not None:
                    blocked.add(name)
                    if name not in warned:
                        logger.warning("[MULTIPLEX] Profile '%s' still runs its own gateway; "
                                       "stop it before the host can serve this profile", name)
                    del live[name]
            self._profile_own_gateway_warned = blocked
            self._profile_probe_timeout_warned = timed_out
            sigs = self._served_profile_signatures or {}
            from gateway.run_runtime import unpark_profile
            for name in [n for n in self._parked_profile_names() if n not in listed]:
                unpark_profile(self, name)
            parked = self._parked_profile_names()
            # The watcher never re-parks the same profile every cycle; a creator's explicit signal does.
            retry_parked = reason == "control-socket"
            added = [n for n in live if n not in known and n != active and (retry_parked or n not in parked)]
            removed = [n for n in known if n not in live and n != active]
            unreadable = getattr(self, "_unreadable_signatures", None) or {}
            # Signatures hash each served profile's ``config.yaml``/``.env`` (``always_digest``), so
            # they are read in a worker thread: this runs on the loop every cycle, and a slow read
            # there parked the liveness watchdog until it hard-killed the gateway (exit 75).
            candidates = [n for n in live if n in known and n != active and n not in added]
            live_signatures = (await asyncio.to_thread(
                lambda: {n: profile_serve_signature(live[n]) for n in candidates}) if candidates else {})
            changed = [n for n in candidates if live_signatures[n] not in (sigs.get(n), unreadable.get(n))]
            current = {n: h for n, h in live.items() if n in known or n == active}
            return await self._apply_profile_changes(
                current, added, removed, changed, reason=reason, live=live, result=result)

    async def _apply_profile_changes(self, current, added, removed, changed, *, reason,
                                     live=None, result=None):
        """Apply a selected diff under the reconcile lock, shared by the watcher and the
        serve/unserve control verbs. New profiles first get a runtime (reservation + store); one
        whose home another gateway owns or whose store is unusable is parked, not served."""
        result, _receipts = await self._apply_profile_diff(
            current, added, removed, changed, reason=reason, live=live, result=result)
        return result

    async def _apply_profile_diff(self, current, added, removed, changed, *, reason,
                                  live=None, result=None) -> tuple:
        """``(result, {profile: platform receipt})``: the one apply every named-profile path goes
        through; each served profile it applied records its receipt in the PlatformChangeLedger."""
        from gateway.run import MultiplexConfigError
        from gateway.run_platform_reconcile import PlatformConfigUnreadable
        from gateway.run_runtime import park_profile, unpark_profile
        active = getattr(self, "_primary_profile_name", None) or "default"
        result = dict(result or {"added": [], "removed": [], "rescanned": [], "parked": [], "reason": reason})
        result.setdefault("parked", [])
        live = live if live is not None else dict(current)
        known = dict(self._served_profile_homes or {})
        sigs = self._served_profile_signatures or {}
        if not (added or removed or changed):
            return {**result, "served_profiles": self.served_profile_names()}, {}
        before = self._open_profile_receipts(added, changed)
        for name in removed:
            await self._unserve_profile(name, known[name])
            result["removed"].append(name)
        for name in list(added):
            reason_ = await self._serve_profile_runtime(name, live[name])
            if reason_ is not None:
                added.remove(name)
                park_profile(self, name, reason_)
                result["parked"].append(name)
                continue
            unpark_profile(self, name)
            current[name] = live[name]
        claimed = self._live_resource_claims(active)
        transient_failed = set()
        config_parked = set()
        for name in added + changed:
            # Only acknowledge the configuration observed before connecting;
            # a setup save during an awaited handshake needs another scan.
            # Off the loop for the same reason as the watcher's signatures above.
            scan_signature = await asyncio.to_thread(profile_serve_signature, current[name])
            if name in changed:
                self._drop_stale_platform_verdicts(name)
            try:
                connected = await self._start_one_profile_adapters(name, current[name], claimed)
            except MultiplexConfigError as exc:
                # Runtime config refusal is a real park, not an adapter-less served profile:
                # withdraw the authority/tickets, release the reservation and publish the
                # terminal parked verdict.  A control-socket rescan can explicitly retry it.
                logger.error("[MULTIPLEX] Profile '%s' not served: %s", name, exc)
                home = current.pop(name)
                await self._unserve_profile(name, home)
                park_profile(self, name, str(exc))
                result["parked"].append(name)
                config_parked.add(name)
                continue
            except PlatformConfigUnreadable as exc:
                # Its adapters and cached config stay as they are; the signature stays unacknowledged.
                self._note_unreadable_platform_config(name, scan_signature, exc)
                result.setdefault("unreadable", {})[name] = str(exc)
                continue
            except Exception:
                logger.error("[MULTIPLEX] Failed to start adapters for profile '%s'", name, exc_info=True)
                connected = 0
                # A transient failure is not the deliberate park above: leave the signature
                # unacknowledged so the next reconcile retries the connect.
                transient_failed.add(name)
            else:
                sigs[name] = scan_signature
                (getattr(self, "_unreadable_signatures", None) or {}).pop(name, None)
            if name in added:
                logger.info("[MULTIPLEX] Now serving profile '%s' (%s adapter(s) connected; %s)", name, connected, reason)
                result["added"].append(name)
            else:
                logger.info("[MULTIPLEX] Re-scanned profile '%s' after config/.env change (%s adapter(s) connected)", name, connected)
                result["rescanned"].append(name)
        if config_parked:
            added = [name for name in added if name not in config_parked]
        self._served_profile_signatures = sigs
        # A profile deleted while an adapter above was still connecting must not be recorded back
        # (the deleter's signal timed out against this lock and rmtree already ran).
        live_now = {str(name) for name, _home in await _profiles_to_serve_off_loop()}
        for name in [n for n in current if n not in live_now and n != active]:
            await self._unserve_profile(name, current.pop(name))
            result["removed"].append(name)
            added = [n for n in added if n != name]
        await record_served_profiles_off_loop(self, active, list(current.items()))
        # ``_note_served_profiles`` fills a missing signature with the current one; that refill
        # would park a transiently-failed profile exactly like the config-error case above.
        for name in transient_failed:
            if isinstance(self._served_profile_signatures, dict):
                self._served_profile_signatures.pop(name, None)
            # A cached config with no live adapters is owed a home-channel notice nothing can
            # deliver, and the planned-restart marker then never clears.
            configs = getattr(self, "_profile_configs", None)
            if isinstance(configs, dict):
                configs.pop(name, None)
        receipts = self._close_profile_receipts(before, result.get("unreadable") or {})
        if added:
            from gateway.run_runtime import recover_served_native_rows
            await recover_served_native_rows(self)
            await self._after_profiles_added([(n, current[n]) for n in added])
        result["served_profiles"] = self.served_profile_names()
        return result, receipts

    def _drop_stale_platform_verdicts(self, name: str) -> None:
        """Before a changed profile's rescan, drop its ``<name>:<platform>`` status entries for
        platforms with no live or queued adapter: the rescan re-publishes every verdict that still
        holds, so a fatal/disabled entry about a credential the user just removed can't outlive it."""
        from gateway.run import _write_runtime_status_quiet
        live = set((getattr(self, "_profile_adapters", None) or {}).get(name) or {})
        live |= set((getattr(self, "_profile_failed_platforms", None) or {}).get(name) or {})
        noted = getattr(self, "_unserved_secondary_platforms", None)
        if isinstance(noted, set):
            noted -= {entry for entry in noted if entry[0] == name}
        _write_runtime_status_quiet(drop_profile_platforms=name,
                                    keep_platforms={f"{name}:{getattr(p, 'value', p)}" for p in live})

    def _parked_profile_names(self) -> list:
        """Profiles that exist but could not be served (unusable store, home owned elsewhere); boot's
        ``initialize_gateway_runtime`` parks into the same published ``name -> reason`` map."""
        from gateway.run_runtime import parked_profile_map
        return list(parked_profile_map(self))

    async def _multiplex_for_added_profile(self) -> bool:
        """Start multiplexing in place when this gateway booted standalone ONLY because the host had
        one profile and a second now exists (#141623). Boot settles the mode once, so without this a
        profile created afterwards (Desktop's New Agent, ``hermes profile create``) was never served:
        every ticket, session and delete for it was refused until a manual restart.

        No restart and no drain: the launch env is frozen and unscoped secret reads fail closed
        (``activate_multi_profile_hosting``, the hosted-room precedent), the launch home becomes the
        first entry of the reservation, and the caller's ordinary hot-serve reconcile serves the new
        profile. Turns already running keep their bound scope; the launch profile's later work binds
        its own scope through ``_standalone_launch_scope`` and the re-wired primary handlers. Any
        other standalone verdict, or a preflight blocker now, leaves the gateway as it is; nothing is
        latched, so the next rescan or watcher tick retries once the blocker clears. The switch is an
        automatic migration, so ``gateway.auto_multiplex_migration: false`` holds it back the same way
        (re-read on every rescan: setting it back to true converges without a restart). True when armed."""
        from hermes_cli.gateway_multiplex_mode import (
            AUTO_MIGRATION_OPTED_OUT_REASON, MultiplexDecision, log_multiplex_decision, record_multiplex_decision)
        # Serialized with reconcile: a second rescan (watcher + creator) resuming mid-activation
        # reset the reservation the first one's reconcile had already grown.
        async with self._reconcile_lock():
            if self._multiplex_on():
                return True  # a concurrent rescan activated while this one waited
            if not self._running or getattr(self, "_draining", False):
                return False  # shutdown began: never arm fail-closed secrets under drain-time work
            launch = await asyncio.to_thread(_added_profile_candidate)
            if launch is None:
                return False
            blocker = await self._run_housekeeping_in_executor(_added_profile_blocker, launch)
            if blocker is not None:
                if blocker != self._single_profile_blocker_logged:
                    logger.warning("[MULTIPLEX] A new profile exists but this gateway stays standalone: %s", blocker)
                    self._single_profile_blocker_logged = blocker
                if blocker == AUTO_MIGRATION_OPTED_OUT_REASON:
                    # Published so `gateway ensure` refuses the new profile naming the opt-out (Desktop shows
                    # that detail) instead of "only one profile exists".
                    record_multiplex_decision(MultiplexDecision(False, "guard", blocker))
                return False
            # Hashed before the switch below: an await after it would let a rescan see multiplexing
            # armed with no served set yet.
            launch_signature = await asyncio.to_thread(profile_serve_signature, launch)
            if not self._running or getattr(self, "_draining", False):
                return False  # shutdown began during the preflight awaits
            from hermes_constants import hermes_home_key
            from tools.mcp.models import rekey_unscoped_connections
            from tui_gateway.launch_profile_policy import activate_multi_profile_hosting
            activate_multi_profile_hosting()
            rekey_unscoped_connections(hermes_home_key(launch))
            self.config.multiplex_profiles = True
            self.config._runtime_profile_homes = (("default", launch),)
            registry = getattr(self, "session_authorities", None)
            if registry is not None:
                registry.multiplexed = True
            for adapter in list(self.adapters.values()):
                adapter.set_message_handler(self._primary_message_handler())
                adapter.set_busy_session_handler(self._primary_busy_session_handler())
                adapter.set_platform_event_handler(self._primary_platform_event_handler())
            self._served_profile_signatures = {**(self._served_profile_signatures or {}), "default": launch_signature}
            self._record_served_profiles("default", [("default", launch)])
            log_multiplex_decision(MultiplexDecision(True, "default", "a second profile was created"))
            logger.info("[MULTIPLEX] A second profile exists; serving every profile from this process (no restart)")
            return True

    async def _serve_profile_runtime(self, name: str, home: Path) -> Optional[str]:
        """Grow the reservation by *home* and build its session authority (boot's per-secondary
        steps). Returns the park reason — reservation released — when another gateway owns the home
        (a stray per-profile daemon) or its store cannot be opened; None when served. An
        adapters-only runner (no authority registry) grows the reservation alone."""
        from gateway.run_runtime import release_profile_home, reserve_profile_home_in_worker, serve_profile_runtime
        from gateway.runtime_ownership import OwnershipConflict
        renewed = asyncio.ensure_future(asyncio.to_thread(home_retirement.renew, home))
        await asyncio.wait({renewed}, timeout=_RETIRE_WAIT_SECS)
        if not renewed.done():
            logger.error("[MULTIPLEX] Profile '%s' not served yet: its old plugins are still unloading", name)
            return "its old plugins are still unloading"
        renewed.result()
        try:
            await reserve_profile_home_in_worker(self, name, home)
        except (OwnershipConflict, OSError) as exc:
            logger.error("[MULTIPLEX] Profile '%s' not served: %s", name, exc)
            return f"home owned by another gateway: {exc}"
        if getattr(self, "session_authorities", None) is None:
            return None
        from gateway.run_mcp_startup import queue_mcp_discovery
        from hermes_cli.mcp_startup import drop_boot_mcp_discovery
        queued = queue_mcp_discovery([(name, home)])
        try:
            await serve_profile_runtime(self, name, home)
        except (Exception, ConfigBackendUnavailable) as exc:  # unservable now: parked, retried by rescan
            drop_boot_mcp_discovery(queued)
            if self.session_authorities.for_home(home) is not None:
                # Retirement of the failed attempt missed its deadline: its writer may still use
                # this home, so the reservation and authority stay; the profile is parked (no
                # adapters) and the batch goes on for every other profile.
                logger.error("[MULTIPLEX] Profile '%s' not served (%s); a turn outlived its Stop, "
                             "ownership retained", name, exc, exc_info=True)
                return f"stopping after a failed serve; ownership retained: {exc}"
            logger.error("[MULTIPLEX] Profile '%s' not served: its session store is unusable (%s): %s",
                         name, home, exc, exc_info=True)
            release_profile_home(self, home)
            return f"session store unusable: {exc}"
        return None

    def _live_resource_claims(self, active: str) -> dict[tuple, str]:
        """Startup's ``claimed`` map rebuilt from what is live now: primary claims plus every connected
        secondary's credential/listener, so a hot-added profile reusing a token is parked, never a
        second poller."""
        claimed = self._primary_resource_claims(active)
        for profile_name, adapters in (getattr(self, "_profile_adapters", None) or {}).items():
            for platform, adapter in list(adapters.items()):
                for claim in self._adapter_claims(platform, adapter):
                    if claim is not None:
                        claimed[claim] = profile_name
        return claimed

    async def _after_profiles_added(self, profile_homes) -> None:
        """Per-profile startup side effects for hot-added profiles: log routing + scoped MCP discovery."""
        from gateway.run import _enable_multiplex_log_routing
        from gateway.run_mcp_startup import start_mcp_discovery
        with _log_suppressed(logging.DEBUG, "log routing refresh failed", exc_info=True):
            _enable_multiplex_log_routing(self.config)
        start_mcp_discovery(self, profile_homes)

    def _homes_in_service(self) -> list[Path]:
        from hermes_constants import get_process_hermes_home
        return [get_process_hermes_home(), *(self._served_profile_homes or {}).values()]

    async def _retire_profile_home(self, name: str, home: Path) -> None:
        """Release what this process remembers of an unserved profile: plugins, their modules, parsed files. In a
        worker (plugin teardown is plugin code) and bounded; what still runs there is left to the watcher's tick."""
        from hermes_constants import hermes_home_key
        key = hermes_home_key(home)
        rewired = (getattr(self, "_plugin_rewire_unsubscribe", None) or {}).pop(key, None)
        if rewired is not None:
            rewired()
        if key in {hermes_home_key(served) for served in self._homes_in_service()}:
            return  # another name still served leads to the same directory
        home_retirement.retire(home)
        released = asyncio.ensure_future(asyncio.to_thread(home_retirement.release_soon, home))
        await asyncio.wait({released}, timeout=_RETIRE_WAIT_SECS)
        if not released.done():
            logger.warning("[MULTIPLEX] Profile '%s': its plugins are still unloading", name)

    async def _unserve_profile(self, name: str, home: Path) -> None:
        """Stop and unroute one profile: cancel its reconnects, tear down its adapters, drop its
        bookkeeping and release this process's handles into its home so the deleter's rmtree succeeds.
        The releasing process is not always the deleter (#130244): under multiplexing THIS gateway
        process routes the profile's logs and owns its scoped MCP servers, so both must be released
        here too or the deleter's rmtree still fails on ``logs/.__agent.lock`` / ``mcp-stderr.log``.

        The whole teardown runs inside the removed profile's own runtime scope: adapter disconnect
        hooks, the agent-cache eviction (provider/memory shutdown) and the state/memory handle
        release all read config and credentials at call time, and this coroutine runs on the
        reconcile task with no profile bound — unscoped they resolved against the LAUNCH home, so a
        teardown hook needing this profile's credential failed closed (or, worse, borrowed the launch
        profile's). Secrets are not re-hydrated: teardown must not block the loop on a source fetch.
        """
        from gateway.run import _profile_runtime_scope, _write_runtime_status_quiet
        from gateway.run_runtime import release_profile_home, unserve_profile_runtime
        # Retire before teardown; a False verdict (writer outlived its Stop) is honoured below.
        retired = getattr(self, 'session_authorities', None) is None or await unserve_profile_runtime(self, home)
        pending = (getattr(self, "_profile_failed_platforms", None) or {}).pop(name, None) or {}
        tasks = [t for t in pending.values() if isinstance(t, asyncio.Task) and not t.done()]
        # Its adapters stay in the map (live owners of their bots) while the reconnects cancel; the retiring
        # mark keeps anything finishing meanwhile (a fatal teardown, a startup handoff) from queuing another.
        retiring = getattr(self, "_retiring_profiles", None)
        if retiring is None:
            retiring = self._retiring_profiles = set()
        retiring.add(name)
        try:
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.wait(tasks, timeout=self._adapter_disconnect_timeout_secs())
        finally:
            retiring.discard(name)
        with _profile_runtime_scope(Path(home), hydrate_secrets=False):
            adapters = (getattr(self, "_profile_adapters", None) or {}).pop(name, None) or {}
            for platform, adapter in adapters.items():  # no await since the pop: each holds its bot until torn down
                self._hold_secondary_claims(name, platform, adapter, self._adapter_claims(platform, adapter))
            try:
                for platform, adapter in list(adapters.items()):
                    await self._bounded_adapter_teardown(adapter, platform, profile=name)
                    self._release_secondary_claims(name, platform, adapter)  # its bot is free once it is down
            finally:
                # The profile's holds go, but an adapter it did not pop (a fatal teardown, an initial connect) keeps
                # its own while its bot is up, moved out of the (profile, platform) slot a re-serve takes: it blocks
                # only OTHER profiles, and its owner's own finally releases it however it ends.
                held = getattr(self, "_secondary_held_claims", None) or {}
                for key in [key for key in held if key[0] == name]:
                    owner, claims = held.pop(key)
                    if not isinstance(owner, asyncio.Future) and not any(owner is popped for popped in adapters.values()):
                        teardown = getattr(self, "_teardown_held_claims", None)
                        if teardown is None:
                            teardown = self._teardown_held_claims = {}
                        teardown[id(owner)] = (owner, key, claims)
            # Its ``<name>:<platform>`` runtime entries describe a profile that no longer exists.
            _write_runtime_status_quiet(drop_profile_platforms=name)
            for attr in ("pairing_stores", "_busy_text_modes_by_profile", "_busy_input_modes_by_profile",
                         "_busy_text_timing_by_profile", "_human_delay_by_profile", "_profile_configs",
                         "_profile_bot_platforms"):
                store = getattr(self, attr, None)
                if isinstance(store, dict):
                    store.pop(name, None)
            if isinstance(self._served_profile_homes, dict):
                self._served_profile_homes.pop(name, None)
            if isinstance(self._served_profile_signatures, dict):
                self._served_profile_signatures.pop(name, None)
            from gateway.session import _session_key_namespace
            prefix = _session_key_namespace(name) + ":"
            cache = getattr(self, "_agent_cache", None)
            for key in [k for k in list(cache or {}) if str(k).startswith(prefix)]:
                with _log_suppressed(logging.DEBUG, "agent eviction failed for %s", key, exc_info=True):
                    self._evict_cached_agent(key)
            if not retired:
                # A writer outlived its Stop and may still write this home: the profile leaves the
                # served set (ingress is gone above) but keeps its reservation and store handles until
                # this process exits. Raising here aborted the reconcile for every other profile.
                logger.error("[MULTIPLEX] Profile '%s' unrouted, but a turn outlived its Stop; ownership retained", name)
                return
            # The reservation (gateway.lock) is released LAST: a deleter waiting on it may rmtree the
            # home as soon as it goes, so every handle this process holds there must close first.
            try:
                with _log_suppressed(logging.DEBUG, "profile store release failed", exc_info=True):
                    from persistence_assembly import close_stores_under
                    close_stores_under(home)
                with _log_suppressed(logging.DEBUG, "memory-store release failed", exc_info=True):
                    from plugins.memory import import_provider_module  # catalog plugin since it left core
                    import_provider_module("holographic", "store").MemoryStore.release_all_under(home)
                # The gateway process is a second holder the CLI-side delete cannot reach: its routed
                # log files (logs/.__agent.lock, logs/.__errors.lock) and its scoped MCP servers'
                # mcp-stderr.log handle live HERE, so unserve must release them in this process too
                # (#130244) — the same two calls ``delete_profile`` makes for the deleting process.
                # Both calls BLOCK (the log release stops/joins the QueueListener, which can be inside
                # a ConcurrentRotatingFileHandler emit waiting on another process's rotation lock; the
                # MCP shutdown waits on future.result for the MCP loop), so they run off the loop in a
                # worker thread — otherwise every other served profile's events stall behind them.
                # ``asyncio.to_thread`` copies the context, so the surrounding
                # ``_profile_runtime_scope`` home/secret override stays visible in the worker.
                with _log_suppressed(logging.DEBUG, "scoped MCP shutdown failed", exc_info=True):
                    from hermes_constants import hermes_home_key
                    from hermes_cli.mcp_startup import stop_boot_mcp_discovery
                    from tools.mcp.runtime import shutdown_mcp_servers
                    await asyncio.to_thread(stop_boot_mcp_discovery, hermes_home_key(home))
                    await asyncio.to_thread(shutdown_mcp_servers, scope=hermes_home_key(home))
                with _log_suppressed(logging.DEBUG, "profile log handler release failed", exc_info=True):
                    from hermes_logging import release_profile_log_handlers
                    await asyncio.to_thread(release_profile_log_handlers, home)
                with _log_suppressed(logging.WARNING, "profile release failed", exc_info=True):
                    await self._retire_profile_home(name, home)
            finally:
                release_profile_home(self, home)
            logger.info("[MULTIPLEX] Profile '%s' unserved — %d adapter(s) stopped and unrouted", name, len(adapters))


def _profile_lifecycle_verb(runner, *, serve: bool):
    """Build on the owning loop; socket handlers themselves run on executor threads."""
    loop = asyncio.get_running_loop()

    async def apply(name):
        from hermes_cli.profiles import profile_is_parked
        if not runner._multiplex_on() or not runner._running or runner._served_profile_homes is None:
            return {"error": "host multiplexer is not ready"}
        async with runner._reconcile_lock():
            active = getattr(runner, "_primary_profile_name", None) or "default"
            if not isinstance(name, str) or not name or name == active:
                return {"error": "a non-launch profile name is required"}
            known = dict(runner._served_profile_homes)
            if not serve:
                if name not in known:
                    return {"error": f"profile '{name}' is not served"}
                await runner._unserve_profile(name, known.pop(name))
                await record_served_profiles_off_loop(runner, active, list(known.items()))
                return {"unserved": name, "served_profiles": runner.served_profile_names()}
            installed = dict(await _profiles_to_serve_off_loop(include_parked=True))
            if name not in installed:
                return {"error": f"unknown profile '{name}'"}
            if name != "default" and await asyncio.to_thread(profile_is_parked, installed[name]):
                return {"error": f"profile '{name}' is parked (gateway.parked)"}
            if name in known:
                return {"error": f"profile '{name}' is already served"}
            known[name] = installed[name]
            result = await runner._apply_profile_changes(known, [name], [], [], reason="control-socket")
            if name not in result["served_profiles"]:
                return {"error": f"profile '{name}' was removed or parked during startup"}
            return {"served": name, "served_profiles": result["served_profiles"]}

    # name -> the latest request's operation, kept until a caller has read its outcome: a ``pending``
    # answer is followed (``follow``) to the verb's own result, never to a served list that changes
    # mid-operation (an unserve retires the authority before its adapters are torn down).
    operations: dict = {}

    def handler(params):
        name = params.get("name")
        key = name if isinstance(name, str) else ""
        if params.get("follow"):
            future = operations.get(key)
            if future is None:
                return {"error": f"no {'serve' if serve else 'unserve'} of '{name}' is in flight"}
        else:
            future = operations[key] = asyncio.run_coroutine_threadsafe(apply(name), loop)
        try:
            answer = future.result(timeout=5.0)
        except TimeoutError:
            # Keep running: the client must not interpret an incomplete teardown as stopped.
            return {"pending": True, "follow": True, "served_profiles": runner.served_profile_names()}
        except Exception as exc:
            from storage_user_copy import error_type_name
            logger.warning("Profile lifecycle request failed", exc_info=True)
            answer = {"error": f"{error_type_name(exc)}: {exc}"}
        if operations.get(key) is future:
            del operations[key]
        return answer

    return handler


def unserve_profile_verb(runner):
    return _profile_lifecycle_verb(runner, serve=False)


def serve_profile_verb(runner):
    return _profile_lifecycle_verb(runner, serve=True)


def _mcp_config_reconciler(runner=None):
    """Housekeeping chore keeping live MCP servers in step with ``mcp_servers`` on disk, every tick
    after the first (startup discovery owns that one). Reconciling on DRIFT rather than only on a
    config EDIT is what brings back a server whose FIRST connect failed (#112445): it never reached
    ``_servers``, so the parked self-probe — a property of a task that connected once — cannot revive
    it, and its config never changes. The reconcile is a cached config read plus set compares when
    nothing moved; a server dropped from config is torn down (a parked one otherwise self-probes
    every ``_PARKED_RETRY_INTERVAL`` for the life of the process) and a missing one is reconnected
    only once its per-server connect cooldown (30s→600s backoff) has lapsed, so a chronically failing
    server is retried on that schedule, not every tick. Interactive OAuth is suppressed — this runs
    on a housekeeping thread nobody is watching."""
    primed: set = set()

    def _reconcile_current(label: str) -> None:
        from tools.mcp.auth import suppress_interactive_oauth
        from tools.mcp.manager import reconcile_mcp_servers_with_config
        if label not in primed:
            primed.add(label)
            return  # first tick: startup discovery already reflects this config (or is still running)
        with suppress_interactive_oauth():
            result = reconcile_mcp_servers_with_config()
        if result["removed"] or result["added"]:
            logger.info("MCP servers reconciled with config (%s): removed=%s added=%s",
                        label, result["removed"], result["added"])

    return lambda: _for_each_served_profile(runner, _reconcile_current)


def _for_each_served_profile(runner, body) -> None:
    """Run ``body(profile_label)`` once per served profile, inside that profile's runtime scope.

    Housekeeping runs on a bare thread with no turn on the stack, so nothing binds a profile for it:
    ``get_hermes_home()`` and ``get_secret()`` see the LAUNCH profile's values, and under
    ``gateway.multiplex_profiles`` a fail-closed credential read logs ``no profile secret scope on a
    multiplexed call`` on every tick (the skills-sync pulls resolved Nous credentials this way, four
    WARNINGs per hourly tick per chore). A single-profile gateway runs ``body`` once, unscoped:
    there the process env IS the profile's own value — unless a hosted room already flipped the
    process-wide guard (#112878), in which case the launch profile's OWN scope is bound, as
    ``run_turn.py::_standalone_launch_scope`` does for turns."""
    from gateway.run import _multiplex_profile_homes, _profile_runtime_scope
    config = getattr(runner, "config", None)
    if not getattr(config, "multiplex_profiles", False):
        from gateway.run_turn import GatewayTurnMixin
        with GatewayTurnMixin._standalone_launch_scope():
            body("default")
        return
    for profile_name, profile_home in _multiplex_profile_homes(config):
        # One boundary per profile: callers (``_housekeeping_chore``) catch only at the tick level,
        # so one profile's unreadable store or broken .env abandoned every profile after it, on
        # every tick. The launch store failing is reachable (``_init_session_db`` tolerates it and
        # keeps running), and serve defers every served profile's sweep to this loop.
        try:
            with _profile_runtime_scope(Path(profile_home)):
                body(str(profile_name))
        except Exception as exc:
            logger.debug("Housekeeping for profile %s skipped: %s", profile_name, exc)


def profile_scoped_chore(runner, chore):
    """Wrap a zero-arg housekeeping chore that reads the profile's home, config or credentials so it
    runs once per served profile under that profile's scope (see ``_for_each_served_profile``)."""
    return lambda: _for_each_served_profile(runner, lambda _label: chore())


def _identity_verb_error(exc: Exception) -> str:
    """``<class>: <message>`` for a failed identity verb, naming the class the store raised underneath: a
    collision is a ``ValueError``, a store failure the SQLite error the contract error chains."""
    from persistence.housekeeping.profile_identity import ProfileIdentityCollision
    from storage_user_copy import error_type_name
    name = ValueError.__name__ if isinstance(exc, ProfileIdentityCollision) else error_type_name(exc)
    return f"{name}: {exc}"


def _refresh_live_local_policies(runner, profile_dir: Path, profile_store) -> None:
    """Refresh any cached LocalSessionAdapter policies for *profile_dir* after a live
    ``migrate-profile-identity`` rekey, serialized behind each session's ``mutation_lock`` on
    the gateway event loop so a concurrent settings edit is never overwritten."""
    registry = getattr(runner, "session_authorities", None)
    authority = registry.for_home(profile_dir) if registry is not None else None
    if authority is None:
        return
    from gateway.config import Platform
    from gateway.session_local_recovery import local_adapter_map
    from gateway.session_policy import restore_policy
    from persistence.core.errors import AuthorityRefusal
    adapter = local_adapter_map(authority).get(Platform.LOCAL)
    policies = getattr(adapter, "policies", None)
    if not policies:
        return

    def _apply_one(chat_id: str) -> None:
        if chat_id not in policies:
            return
        try:
            receipt = profile_store.bindings.receipt(chat_id)
        except (AuthorityRefusal, KeyError):
            return
        policies[chat_id] = restore_policy(receipt.policy)

    loop = getattr(runner, "_loop", None)
    if loop is not None and loop.is_running():
        sessions = getattr(authority, "sessions", None) or {}

        async def _apply_locked() -> None:
            for chat_id in list(policies):
                lock = getattr(sessions.get(chat_id), "mutation_lock", None)
                if lock is not None:
                    async with lock:
                        _apply_one(chat_id)
                else:
                    _apply_one(chat_id)

        asyncio.run_coroutine_threadsafe(_apply_locked(), loop).result(timeout=5.0)
        return

    for chat_id in list(policies):
        _apply_one(chat_id)


def migrate_profile_identity_verb(runner):
    """Build the ``migrate-profile-identity`` control-verb handler for ``hermes profile rename``
    (#111926). The live multiplexer owns the routing index in memory and writes it back
    periodically, so a CLI-side rewrite of ``agent:<old>:*`` would be clobbered on the next save;
    the CLI therefore asks this process to rekey both durable stores AND ``SessionStore._entries``.
    Runs on the control-socket executor thread; ``rekey_profile_routing`` takes the store lock."""

    def _handler(params: dict) -> dict:
        old, new = str(params.get("old") or "").strip(), str(params.get("new") or "").strip()
        if not old or not new or old == new:
            return {"ok": False, "error": "old/new required and must differ"}
        store = getattr(runner, "session_store", None)
        if store is None:
            return {"ok": False, "error": "live gateway has no session store"}
        acquired = []
        try:
            from persistence_assembly import open_persistence, profile_scope, store_exists
            db_counts: dict[str, dict[str, int]] = {}
            if (routing := getattr(store, "_routing_persistence", None)) is not None:
                db_counts["routing"] = routing.profile_identity.rekey_profile(old, new).as_dict()
            routing_home = getattr(store, "_routing_home", None)
            scope = profile_scope(home=Path(routing_home) / "profiles" / new) if routing_home else None
            if scope is not None and store_exists(scope):
                profile_store = open_persistence(scope)
                acquired.append(profile_store)
                db_counts["profile"] = profile_store.profile_identity.rekey_profile(old, new).as_dict()
                _refresh_live_local_policies(runner, scope.profile_dir, profile_store)
            rekeyed = store.rekey_profile_routing(old, new)
            return {"ok": True, "rekeyed": rekeyed, "db": db_counts}
        except Exception as exc:
            logger.warning("Profile identity migration failed for %r->%r: %s", old, new, exc)
            return {"ok": False, "error": _identity_verb_error(exc)}
        finally:
            for profile_store in acquired:
                try:
                    profile_store.close()
                except Exception:
                    logger.debug("Failed to release renamed profile state DB", exc_info=True)

    return _handler


def migrate_group_seats_verb(runner):
    """Build the ``migrate-group-seats`` control-verb handler: a rename asks the gateway that owns ``home``'s
    store to move the group chat seats and member sessions in it (``move_home_seats``)."""

    def _handler(params: dict) -> dict:
        from hermes_cli.profile_identity import move_home_seats
        home = Path(params["home"])
        authority = runner.session_authorities.require(home.resolve())
        try:
            moved, left = move_home_seats(home, params["old"], params["new"])
        except Exception:
            authority.hosted_room_service.seats_owed = True  # no new member session there before a retry
            raise
        return {"moved": moved, "left": left}

    return _handler


def purge_profile_identity_verb(runner):
    """Build the ``purge-profile-identity`` control-verb handler for ``hermes profile delete``
    (#111926, delete side). The live multiplexer owns the routing index in memory and writes it back
    periodically, so a CLI-side DELETE of ``agent:<name>:*`` rows would be undone by its next save;
    the CLI therefore asks this process to drop the durable rows AND ``SessionStore._entries``.

    Deliberately NOT part of ``_unserve_profile()``: that path also unserves names that are still
    alive elsewhere in the identity story — a rename's old name leaves the served set exactly like a
    delete does (its directory is gone either way) — and purging there would race the rekey it is
    supposed to leave intact. Only the delete path invokes this verb. Runs on the control-socket
    executor thread; ``purge_profile_routing`` takes the store lock."""

    def _handler(params: dict) -> dict:
        name = str(params.get("name") or "").strip()
        if not name:
            return {"ok": False, "error": "name required"}
        store = getattr(runner, "session_store", None)
        if store is None:
            return {"ok": False, "error": "live gateway has no session store"}
        try:
            db_counts: dict[str, dict[str, int]] = {}
            if (routing := getattr(store, "_routing_persistence", None)) is not None:
                db_counts["routing"] = routing.profile_identity.purge_profile(name).as_dict()
            dropped = store.purge_profile_routing(name)
            return {"ok": True, "dropped": dropped, "db": db_counts}
        except Exception as exc:
            logger.warning("Profile identity purge failed for %r: %s", name, exc)
            return {"ok": False, "error": _identity_verb_error(exc)}

    return _handler

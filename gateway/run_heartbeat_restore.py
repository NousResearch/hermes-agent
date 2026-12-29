"""Recover heartbeat watches from the gateway's canonical persisted routing index."""
from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger("gateway.run")


def _watched_homes(runner, default_home) -> list:
    """Every home the sweep's ``_profile_scope_for_source`` can resolve an origin to: the gateway home
    plus, under multiplex, the whole served set INCLUDING ``default`` — a ``-p work`` multiplexer's own
    home is not ``~/.hermes``, so dropping ``default`` here would hide its heartbeats forever."""
    from gateway.run import _multiplex_profile_homes

    homes = [default_home]
    if getattr(getattr(runner, "config", None), "multiplex_profiles", False):
        homes += [home for _name, home in _multiplex_profile_homes(runner.config)]
    return list(dict.fromkeys(Path(home) for home in homes))


async def restore_heartbeat_watches(runner) -> None:
    """Retryable startup/poll scan; failed reads never prune existing watches.

    SessionStore owns one routing index across profiles. Its origin and exact key,
    rather than a second heartbeat routing snapshot, also cover pre-upgrade state.
    Run all storage work off-loop so a cold profile DB cannot block adapters.
    """
    from gateway.run import _profile_runtime_scope
    from gateway.run_idle_gates import watched_heartbeat_ids
    from hermes_cli.heartbeat import HeartbeatManager
    from hermes_constants import get_hermes_home

    store = runner.session_store

    def scan():
        restored = []
        # The poller may have been spawned by a named profile's /heartbeat command.
        # Anchor even default origins to the gateway home, not inherited context.
        home = getattr(store, "_routing_home", None) or get_hermes_home()
        # Cheap gate: with no heartbeat persisted in any served profile there is nothing to
        # restore — skip the per-origin profile-scope re-parse over every routed session.
        per_home = [watched_heartbeat_ids(h) for h in _watched_homes(runner, home)]
        if not any(ids is None or ids for ids in per_home):
            return restored
        # Only routes whose session holds an active row anywhere need a profile resolve; the
        # resolved profile still confirms below. An unprovable store keeps the full sweep.
        wanted: set[str] | None = set()
        for ids in per_home:
            if ids is None:
                wanted = None
                break
            wanted.update(ids)
        with _profile_runtime_scope(home):
            # Enter each profile's scope once per scan, not once per routed session: a scope entry
            # hydrates the secret scope and terminal policy, so N sessions cost N parses otherwise.
            # Sources are read through _restored_source so the persisted receiving bot is re-pinned
            # before the scope key is derived; the same source object is what gets registered.
            by_scope: dict = {}
            for entry in store.list_sessions():
                if entry.origin is None or not entry.session_id or entry.suspended:
                    continue
                if wanted is not None and entry.session_id not in wanted:
                    continue
                try:
                    source = runner._restored_source(entry)
                    by_scope.setdefault(runner._profile_scope_key_for_source(source), []).append((entry, source))
                except Exception:
                    logger.debug("heartbeat restore for %s failed", entry.session_key, exc_info=True)
            for group in by_scope.values():
                try:
                    with runner._profile_scope_for_source(group[0][1]):
                        from hermes_cli.config import load_config
                        from gateway.toolset_access import load_policy_from_config
                        try:
                            _hb_policy = load_policy_from_config(load_config() or {})
                        except Exception:
                            logger.warning("toolset_rbac policy unavailable; denying heartbeat restore", exc_info=True)
                            from gateway.toolset_access import deny_policy
                            _hb_policy = deny_policy()
                        for entry, source in group:
                            try:
                                if _hb_policy is not None and not str(getattr(source, "user_id", "") or "").strip():
                                    logger.warning(
                                        "heartbeat restore denied: origin has no user_id (toolset_rbac)")
                                    continue
                                if HeartbeatManager(entry.session_id).is_active():
                                    restored.append((entry.session_key, source, entry.session_id))
                            except Exception:
                                logger.debug("heartbeat restore for %s failed", entry.session_key, exc_info=True)
                except Exception:
                    logger.debug("heartbeat restore scope for %s failed", group[0][0].session_key, exc_info=True)
        return restored

    try:
        candidates = await runner._run_in_executor_with_context(scan)
        for key, source, session_id in candidates:
            # A reset/compression may have published a new owner during the executor hop.
            if store.peek_session_id(key) == session_id:
                runner._register_heartbeat_watch(key, source, session_id)
    except Exception:
        logger.debug("heartbeat restore scan failed; retrying on next poll", exc_info=True)

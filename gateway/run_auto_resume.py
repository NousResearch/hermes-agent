"""The gateway's ``delegation.auto_resume`` scheduler: one watcher per gateway process, a tick per served profile.

The policy (what is due, supersession, the attempt cap) lives in ``agent/subagents/auto_resume.py``; this module
binds each profile's scope (``_profile_runtime_scope``, never ``os.environ``) and performs the continue the way a
parent turn would: a stand-in parent agent built on the parent conversation's own next-turn route with its session id,
the parent conversation's routing bound in a fresh context, then ``delegate_task(action='continue')``'s own entry point. The
continued child's completion goes through the normal completion queue to the parent's conversation.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import time
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

TICK_SECONDS = 15


def _session_route(unit: dict[str, Any]) -> dict[str, str]:
    """``set_session_vars`` kwargs that route a completion back to the parent conversation (its ledger row)."""
    from gateway.session import parse_session_key
    task = unit.get("task") or {}
    key = str(unit.get("origin_session") or "")
    parsed = parse_session_key(key) or {}
    # An api_server parent is addressed by its raw session id (what ``_current_origin_session_id`` reads back).
    chat_id = str(unit.get("origin_session_id") or "") or parsed.get("chat_id", "")
    return {
        "platform": "api_server" if unit.get("origin_session_id") else parsed.get("platform", ""), "chat_id": chat_id,
        "chat_type": parsed.get("chat_type", ""), "thread_id": parsed.get("thread_id", ""),
        "user_id": str(task.get("user_id") or ""), "user_name": str(task.get("user_name") or ""),
        "scope_id": str(task.get("scope_id") or parsed.get("scope_id") or ""), "session_key": key,
        "session_id": str(unit.get("parent_session_id") or ""),
        "ui_session_id": str(unit.get("origin_ui_session_id") or ""),
        # An api_server parent that resumes server history is addressed by its session id (``origin_session_id``).
        **({"session_history_delivery": "1"} if unit.get("origin_session_id") else {}),
    }


def _session_source(runner: Any, unit: dict[str, Any]) -> Any:
    """The parent conversation's ``SessionSource``, rebuilt from its ledger row the way a completion is routed."""
    if unit.get("origin_session_id") and not unit.get("origin_session"):
        from gateway.config import Platform
        from gateway.session import SessionSource
        return SessionSource(platform=Platform.API_SERVER, chat_id=str(unit["origin_session_id"]))
    return runner._build_process_event_source({"session_key": str(unit.get("origin_session") or "")})


def _stand_in_parent(runner: Any, db: Any, record: dict[str, Any], source: Any, route: dict[str, str],
                     policy: Any = None) -> Any:
    """A parent agent for the continue only, on the route the parent conversation's next turn would run on
    (``_resolve_session_agent_runtime``: its ``/model``, channel override or launch policy; its own ``/fast`` tier,
    never the runner-wide one the last turn of another conversation left), with the parent's session id and the
    profile's own store. It runs no turn. Its toolsets are the child's own, so the rebuild keeps every tool it had."""
    from gateway.session_authorities import active_authority
    from gateway.session_worker_construct import session_routing
    from run_agent import AIAgent
    pr = session_routing(active_authority(runner), policy) if policy else runner._provider_routing
    key = route["session_key"] or None
    model, runtime = runner._resolve_session_agent_runtime(source=source, session_key=key)
    tier = (policy.current_service_tier(runner, key) if policy else
            runner._resolve_session_service_tier(source=source, session_key=key))
    turn = runner._resolve_turn_agent_config("", model, runtime, tier=tier)
    parent = AIAgent(model=turn["model"], **turn["runtime"], request_overrides=turn.get("request_overrides"),
                     service_tier=tier,
                     providers_allowed=pr.get("only"), providers_ignored=pr.get("ignore"), providers_order=pr.get("order"),
                     provider_sort=pr.get("sort"), provider_require_parameters=pr.get("require_parameters", False),
                     provider_data_collection=pr.get("data_collection"),
                     quiet_mode=True, verbose_logging=False, session_id=route["session_id"], platform="gateway",
                     gateway_session_key=route["session_key"] or None, skip_memory=True, skip_context_files=True,
                     session_db=db, enabled_toolsets=record.get("toolsets") or None)
    parent._end_session_on_close = False
    parent._oneshot_session = False  # a background continue, never the joined one-shot variant
    return parent


def _continue_as_parent(runner: Any, db: Any, record: dict[str, Any], unit: dict[str, Any], route: dict[str, str],
                        message: str) -> dict[str, Any]:
    from gateway.session_authorities import active_authority
    from gateway.session_local_recovery import restore_completion_route
    from gateway.session_policy import policy_for_source, policy_scope
    from agent.subagents.auto_resume import STAND_IN_FAILED
    from agent.subagents.continuation import continue_subagent
    try:
        # As a completion's delivery does: boot leaves an automatically ended local parent unrestored, and without
        # its frozen policy the stand-in would run on the launch route.
        restore_completion_route(runner, str(unit.get("origin_session") or ""))
        source = _session_source(runner, unit)
        policy = policy_for_source(runner, source)
    except Exception as exc:  # health: allow BLE001 -- OUR stand-in failed, not the child's route: a later tick retries
        return {"error": f"{STAND_IN_FAILED}: {type(exc).__name__}: {exc}"}
    with policy_scope(policy, authority=active_authority(runner) if policy else None):
        try:
            parent = _stand_in_parent(runner, db, record, source, route, policy)
        except Exception as exc:  # health: allow BLE001 -- as above
            logger.warning("automatic resume of %s: no stand-in parent", record["subagent_id"], exc_info=True)
            return {"error": f"{STAND_IN_FAILED}: {type(exc).__name__}: {exc}"}
        try:
            return json.loads(continue_subagent(record["subagent_id"], message, parent, background=True, auto=True))
        finally:
            parent.release_clients()


def _start_continue(runner: Any, record: dict[str, Any], unit: dict[str, Any], message: str) -> Optional[str]:
    """Continue one claimed child; None once it is dispatched, else the refusal text. Runs on a worker thread in the
    profile's scope, inside a fresh context so the parent's routing binding never leaks into another task."""
    from gateway.session_context import reset_session_vars, set_session_vars
    from persistence_assembly import open_persistence, profile_scope
    reset_session_vars()
    route = _session_route(unit)
    # An api_server parent has no push channel: its result is persisted for its next request, as at dispatch.
    set_session_vars(**route, async_delivery=not unit.get("origin_session_id"), cron_session="")
    with open_persistence(profile_scope()) as db:  # the bound profile's store, never the launch profile's
        out = _continue_as_parent(runner, db, record, unit, route, message)
    if out.get("status") == "dispatched":
        return None
    from agent.subagents.background import ADMISSION_FAILED
    if out.get("reason") == ADMISSION_FAILED:
        return f"{ADMISSION_FAILED}: {out.get('error')}"
    return str(out.get("error") or out.get("note") or "the continue returned no dispatch")


def _profile_homes(runner: Any) -> list[tuple[str, Path]]:
    from hermes_constants import get_hermes_home
    homes = dict(getattr(runner, "_served_profile_homes", None) or {})
    primary = getattr(runner, "_primary_profile_name", None) or "default"
    homes.setdefault(primary, get_hermes_home())
    return [(name, Path(home)) for name, home in homes.items()]


def _capacity() -> int:
    """The bound profile's ``delegation.max_concurrent_children`` minus the units THIS profile has running."""
    from hermes_constants import get_hermes_home
    from agent.subagents.background import active_count
    from agent.subagents.config import _get_max_concurrent_children
    return _get_max_concurrent_children() - active_count(home=get_hermes_home())


def tick_profiles(runner: Any) -> list[str]:
    """One scheduler pass over every served profile, each under its own scope (blocking: run off the loop)."""
    from gateway.run import _profile_runtime_scope
    from persistence_assembly import profile_scope, store_exists
    from agent.subagents.auto_resume import tick
    resumed: list[str] = []
    for name, home in _profile_homes(runner):
        if not store_exists(profile_scope(home=home)):
            continue
        try:
            with _profile_runtime_scope(home, None):
                start = (lambda record, unit, message:
                         contextvars.copy_context().run(_start_continue, runner, record, unit, message))
                resumed += tick(start, capacity=_capacity())
        except Exception:  # health: allow BLE001 -- one profile's failure must not stop the others
            logger.warning("delegation auto-resume pass failed for profile %r", name, exc_info=True)
    return resumed


def tick_needed(runner: Any) -> bool:
    """Whether the worker pass has any work beyond the cached disabled/absent probe."""
    from agent.subagents import auto_resume
    from agent.subagents.resumable import _PENDING_HAND_BACKS
    if _PENDING_HAND_BACKS:
        return True
    from hermes_constants import get_process_hermes_home
    from gateway.run_profile_reconcile import _quick_file_sig
    from hermes_cli.config_backend import supports_file_tooling
    home = get_process_hermes_home()
    cache = getattr(runner, "_auto_resume_enabled_cache", None)
    if supports_file_tooling():
        sig = _quick_file_sig(home, ("config.yaml", ".env"))
        if cache is None or cache[0] != (str(home), sig):
            cache = runner._auto_resume_enabled_cache = ((str(home), sig), auto_resume.enabled())
        enabled = cache[1]
    else:
        enabled = auto_resume.enabled()
    if enabled:
        return True
    from persistence_assembly import profile_scope, store_exists
    scopes = getattr(runner, "_auto_resume_scopes", None)
    file_backed = supports_file_tooling()
    for _, home in _profile_homes(runner):
        key = (str(home), _quick_file_sig(home, ("config.yaml",)) if file_backed else None)
        if scopes is not None and key in scopes:
            scope = scopes[key]
        else:
            scope = profile_scope(home=home)
            if file_backed:
                if scopes is None:
                    scopes = runner._auto_resume_scopes = {}
                if len(scopes) < 64:
                    scopes[key] = scope
        if not store_exists(scope):
            continue
        key = str(scope.profile_dir)
        sig = auto_resume._db_sig(scope.profile_dir)
        cached = auto_resume._OWES_ABSENT.get(key)
        if cached is None or cached[0] != sig or time.monotonic() - cached[1] >= 60.0:
            return True
    return False


class GatewayAutoResumeMixin:
    """``_delegation_auto_resume_watcher``: resumes stopped subagents when ``delegation.auto_resume`` is on."""

    async def _delegation_auto_resume_watcher(self, interval: float = TICK_SECONDS) -> None:
        await asyncio.sleep(5)  # platforms connect and boot recovery runs first
        while self._running:
            try:
                if await asyncio.to_thread(tick_needed, self):
                    await asyncio.to_thread(tick_profiles, self)
            except Exception as exc:  # health: allow BLE001 -- the watcher keeps its cadence
                logger.debug("delegation auto-resume watcher error: %s", exc)
            await asyncio.sleep(interval)

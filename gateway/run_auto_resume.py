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
from pathlib import Path
from typing import Any, Optional

from agent.child_identity import ChildIdentity
from utils.unchanged_empty import UnchangedEmpty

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


def _auto_resume_rbac(unit: dict[str, Any], route: dict[str, str]):
    """(policy, subject, cap) for an auto-resumed child under an active toolset_rbac policy.

    Requirement 10/auto_resume: the ledger ``task.user_id`` is the creator identity; the child
    runs with that identity's current role (cap). Missing user_id (e.g. an api_server origin)
    denies: subject is None while policy is active.
    """
    try:
        from hermes_cli.config import load_config
        from gateway.toolset_access import cron_role_cap, load_policy_from_config, subject_from_origin
        policy = load_policy_from_config(load_config() or {})
    except Exception:
        logger.warning("toolset_rbac policy unavailable; denying auto-resume", exc_info=True)
        from gateway.toolset_access import deny_policy
        return deny_policy(), None, None
    if policy is None:
        return None, None, None
    task = unit.get("task") or {}
    user_id = str(task.get("user_id") or "")
    platform = str(route.get("platform") or "")
    if platform == "api_server":
        platform = "api_server"  # closed surface -> deny below
    subject = subject_from_origin(platform, user_id) if user_id and platform else None
    if subject is None:
        return policy, None, None
    ok, cap = cron_role_cap(policy, subject)
    if not ok:
        return policy, None, None
    return policy, subject, cap


def _stand_in_parent(runner: Any, db: Any, record: dict[str, Any], source: Any, route: dict[str, str],
                     policy: Any = None, unit: Optional[dict[str, Any]] = None) -> Any:
    """A parent agent for the continue only, on the route the parent conversation's next turn would run on
    (``_resolve_session_agent_runtime``: its ``/model``, channel override or launch policy; its own ``/fast`` tier,
    never the runner-wide one the last turn of another conversation left), with the parent's session id and the
    profile's own store. It runs no turn. Its toolsets are the child's own, so the rebuild keeps every tool it had."""
    from gateway.session_authorities import active_authority
    from gateway.run import _load_gateway_config
    from gateway.session_worker_construct import session_routing
    from gateway.session_execution import coding_score_floor
    from run_agent import AIAgent
    pr = session_routing(active_authority(runner), policy) if policy else runner._provider_routing
    config = policy.config(active_authority(runner), secrets=False) if policy else _load_gateway_config()
    key = route["session_key"] or None
    model, runtime = runner._resolve_session_agent_runtime(source=source, session_key=key)
    tier = (policy.current_service_tier(runner, key) if policy else
            runner._resolve_session_service_tier(source=source, session_key=key))
    turn = runner._resolve_turn_agent_config("", model, runtime, tier=tier)
    rbac_policy, rbac_subject, rbac_cap = (
        _auto_resume_rbac(unit, route) if unit is not None else (None, None, None))
    if rbac_policy is not None and rbac_subject is None:
        raise PermissionError("delegation auto-resume denied: ledger task has no verified user_id (toolset_rbac)")
    toolsets = record.get("toolsets") or None
    if rbac_policy is not None and rbac_cap is not None:
        toolsets = ([t for t in toolsets if t in rbac_cap] if toolsets is not None else sorted(rbac_cap))
    parent = AIAgent(model=turn["model"], **turn["runtime"], request_overrides=turn.get("request_overrides"),
                     service_tier=tier,
                     providers_allowed=pr.get("only"), providers_ignored=pr.get("ignore"), providers_order=pr.get("order"),
                     provider_sort=pr.get("sort"), provider_require_parameters=pr.get("require_parameters", False),
                     provider_data_collection=pr.get("data_collection"),
                     openrouter_min_coding_score=coding_score_floor(None, config, policy),
                     quiet_mode=True, verbose_logging=False, session_id=route["session_id"], platform="gateway",
                     gateway_session_key=route["session_key"] or None, skip_memory=True, skip_context_files=True,
                     skip_memory_prompt=bool(policy and policy.ignore_rules),  # the resumed child inherits it
                     session_db=db, enabled_toolsets=toolsets,
                     # The resumed child's hooks name who asked for it; a record from before that was saved has only
                     # the route's user.
                     child_identity=ChildIdentity(sender_id=record.get("sender_id", route["user_id"]) or ""))
    if rbac_policy is not None:
        parent._toolset_policy = rbac_policy
        parent._rbac_subject = rbac_subject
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
            parent = _stand_in_parent(runner, db, record, source, route, policy, unit=unit)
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
    from gateway.session_private_reply import resumed_private_turn
    from persistence_assembly import open_persistence, profile_scope
    reset_session_vars()
    route = _session_route(unit)
    # An api_server parent has no push channel: its result is persisted for its next request, as at dispatch.
    set_session_vars(**route, async_delivery=not unit.get("origin_session_id"), cron_session="",
                     turn_event=resumed_private_turn(route, (unit.get("task") or {}).get("private_to")))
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


# Profiles whose last pass had nothing to do: auto-resume off and no report owed. Entering a profile's scope reads
# its config and .env and the pass opens its store twice, so an untouched profile is left alone.
_idle_profiles = UnchangedEmpty()


def _profile_pass(runner: Any, home: Path, resumed: list[str]) -> bool:
    """One profile's pass; False when the next one can be skipped until the profile's files change."""
    from gateway.run import _profile_runtime_scope
    from persistence_assembly import profile_scope, store_exists
    from agent.subagents.auto_resume import nothing_to_do, tick
    if not store_exists(profile_scope(home=home)):
        return False
    with _profile_runtime_scope(home, None):
        if nothing_to_do():
            return False
        start = (lambda record, unit, message:
                 contextvars.copy_context().run(_start_continue, runner, record, unit, message))
        resumed += tick(start, capacity=_capacity())
    return True


def tick_profiles(runner: Any) -> list[str]:
    """One scheduler pass over every served profile, each under its own scope (blocking: run off the loop)."""
    from agent.subagents.auto_resume import hand_backs_pending
    from gateway.run_idle_gates import store_files
    from hermes_cli.config_backend import supports_file_tooling
    resumed: list[str] = []
    # A hand-back is retried from any profile, and a remote config changes without moving a local file.
    always = hand_backs_pending() or not supports_file_tooling()
    for name, home in _profile_homes(runner):
        def run_pass(home: Path = home) -> bool:
            return _profile_pass(runner, home, resumed)
        try:
            if always:
                run_pass()
            else:
                _idle_profiles.has_work(str(home), (*store_files(home), home / "config.yaml", home / ".env"), run_pass)
        except Exception:  # health: allow BLE001 -- one profile's failure must not stop the others
            logger.warning("delegation auto-resume pass failed for profile %r", name, exc_info=True)
    return resumed


class GatewayAutoResumeMixin:
    """``_delegation_auto_resume_watcher``: resumes stopped subagents when ``delegation.auto_resume`` is on."""

    async def _delegation_auto_resume_watcher(self, interval: float = TICK_SECONDS) -> None:
        await asyncio.sleep(5)  # platforms connect and boot recovery runs first
        while self._running:
            self._auto_resume_pass_running = True  # an idle exit waits for a claimed child to be dispatched
            try:
                await asyncio.to_thread(tick_profiles, self)
            except Exception as exc:  # health: allow BLE001 -- the watcher keeps its cadence
                logger.debug("delegation auto-resume watcher error: %s", exc)
            finally:
                self._auto_resume_pass_running = False
            await asyncio.sleep(interval)

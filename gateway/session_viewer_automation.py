"""``session.automation``: the classic CLI's /goal, /subgoal, /loop and /heartbeat managers, run here.

Main's HermesCLI held a ``GoalManager`` / ``LoopManager`` / ``HeartbeatManager`` in its own process:
they wrote ``state_meta`` through a read-write SessionDB and called the goal judge (an auxiliary
model). Over the session authority the gateway is the single writer and runs every model call, so
the viewer's managers are thin proxies (``hermes_cli/gateway_automation.py``) and each mutation or
judgement is one call of this verb, executed against the session's physical row under the owning
profile's runtime scope and the session's own workspace (quality gates run in its cwd).

The viewer keeps main's timing: it calls ``evaluate_after_turn`` / ``complete_tick`` after its turn
returns and queues the continuation itself. A session whose viewer drives its automation this way is
recorded in ``authority.viewer_automation``; the gateway's own post-turn goal/loop hooks skip it, so
a turn is never judged twice or continued twice.
"""
from __future__ import annotations

import asyncio
import dataclasses
from contextlib import nullcontext
from pathlib import Path

from storage_user_copy import error_type_name
from persistence.core.errors import AuthorityRefusal

_CALLS = {
    "goal": frozenset({"state", "set", "pause", "resume", "clear", "mark_done", "add_subgoal", "remove_subgoal",
                       "clear_subgoals", "add_gate", "remove_gate", "clear_gates", "wait_on", "wait_on_session",
                       "wait_for_seconds", "stop_waiting", "is_waiting", "evaluate_after_turn", "start_blocker_verify", "abandon_blocker_verify", "command"}),
    "loop": frozenset({"state", "set", "pause", "resume", "clear", "fire_tick", "abandon_tick", "complete_tick",
                       "goal_blocks_tick"}),
    "heartbeat": frozenset({"state", "set", "pause", "resume", "clear", "due_prompt", "abandon_fire"}),
}
_READS = frozenset({"state", "is_waiting", "goal_blocks_tick"})
# /heartbeat set and resume start the CLI's watchdog when they return a state (cli_commands_mixin);
# only it calls due_prompt.
_WATCHDOG_CALLS = frozenset({"set", "resume", "due_prompt"})
_FIELDS = frozenset({"session_id", "profile", "kind", "call", "args", "kwargs"})
_ERRORS = (RuntimeError, ValueError, IndexError)


def viewer_driven(authority, session_id, registry="viewer_automation") -> bool:
    """Whether a local viewer drives this session's goal/loop judging (see the module doc), or with
    ``viewer_heartbeat`` its heartbeat ticks: only while that viewer's connection still holds its
    subscription, so a TUI or Desktop attached after it left gets the gateway's own drivers again."""
    connection = getattr(authority, registry, {}).get(session_id) if authority is not None else None
    return bool(connection is not None and connection.subscriptions.get(session_id))


def _max_turns(runner):
    configured = getattr(runner, "_goal_max_turns_from_config", None)
    if configured is not None:
        return configured()
    from hermes_cli.goals import DEFAULT_MAX_TURNS
    return DEFAULT_MAX_TURNS


def _manager(runner, kind, target):
    if kind == "goal":
        from hermes_cli.goals import GoalManager
        return GoalManager(session_id=target, default_max_turns=_max_turns(runner))
    if kind == "loop":
        from hermes_cli.loops import LoopManager
        return LoopManager(session_id=target)
    from hermes_cli.heartbeat import HeartbeatManager
    return HeartbeatManager(session_id=target)


def _wire(value):
    """A manager return value as JSON: states and gates keep their own serialisation."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "to_json"):
        return {"__state__": value.to_json()}
    if hasattr(value, "to_dict"):
        return {"__gate__": value.to_dict()}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    if isinstance(value, dict):
        return {str(k): _wire(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_wire(v) for v in value]
    return str(value)


def _special(mgr, kind, target, call, args, kwargs):
    """Calls that are more than one manager method; ``None`` when ``call`` is a plain method."""
    if kind == "goal" and call == "command":
        # The whole /goal command (main's ``dispatch_goal_command``): ``/goal draft`` drafts its
        # contract with the auxiliary model, which runs here, never in the viewer.
        from hermes_cli.goal_command import dispatch_goal_command
        arg, last_user = (list(args) + ["", None])[:2]
        return dispatch_goal_command(mgr, str(arg or ""), authorize_gate=lambda: None, last_user_message=last_user)
    if kind == "goal" and call == "evaluate_after_turn":
        # The viewer can still mirror an older goal. Check the original timestamp here too.
        reply = kwargs.get("user_message") or ""
        if mgr.awaiting_user() and not mgr.state.accepts_reply_at(kwargs.get("submitted_at")):
            reply = ""
        with mgr.unless_replaced():
            decision = mgr.evaluate_after_turn(str((args or [""])[0] or ""),
                                               user_initiated=kwargs.get("user_initiated") is True,
                                               user_message=reply,
                                               verify_at=kwargs.get("verify_at") or 0.0,
                                               count_reply_misses=bool(kwargs.get("count_reply_misses", True)))
            if mgr.superseded:
                decision = mgr.continue_after_edit(decision) or decision
        if mgr.superseded:
            mgr.refresh()
            return {"should_continue": False, "message": "", "verdict": "superseded"}
        return decision
    if kind == "goal" and call == "set" and isinstance(kwargs.get("contract"), dict):
        from hermes_cli.goals import GoalContract
        kwargs = {**kwargs, "contract": GoalContract.from_dict(kwargs["contract"])}
        return mgr.set(*args, **kwargs)
    if kind == "loop" and call == "goal_blocks_tick":
        from hermes_cli.loops import goal_blocks_loop_tick
        return goal_blocks_loop_tick(target)
    if call == "state":
        return None
    return _NOT_SPECIAL


_NOT_SPECIAL = object()


def _runs_judge(mgr, call, args, kwargs) -> bool:
    """Whether this call can reach the goal judge; only then does it need the session's model route."""
    if call == "complete_tick":
        return mgr.judges_tick(str((args or [kwargs.get("last_response")])[0] or ""))
    return call == "evaluate_after_turn" and mgr.judges_after_turn()


def invoke(runner, kind, target, call, args, kwargs, judge_scope=nullcontext) -> dict:
    """Run one call against ``target``'s persisted state: ``{state, value}`` or ``{state, error}``.
    ``judge_scope()`` is entered only around a call that can run the goal judge."""
    mgr = _manager(runner, kind, target)
    out: dict
    with judge_scope() if _runs_judge(mgr, call, args, kwargs) else nullcontext():
        try:
            value = _special(mgr, kind, target, call, args, kwargs)
            if value is _NOT_SPECIAL:
                value = getattr(mgr, call)(*args, **kwargs)
            out = {"value": _wire(value)}
        except _ERRORS as exc:
            out = {"error": {"type": error_type_name(exc), "message": str(exc)}}
    state = mgr.state
    out["state"] = state.to_json() if state is not None else None
    return out


def _parse(params):
    if set(params) - _FIELDS:
        raise AuthorityRefusal("invalid_params")
    kind, call = params.get("kind"), params.get("call")
    args, kwargs = params.get("args") or [], params.get("kwargs") or {}
    if (kind not in _CALLS or call not in _CALLS[kind] or not isinstance(args, list)
            or not isinstance(kwargs, dict) or not all(isinstance(k, str) and not k.startswith("_") for k in kwargs)):
        raise AuthorityRefusal("invalid_params")
    return kind, call, args, kwargs


async def automation(connection, ref, params):
    kind, call, args, kwargs = _parse(params)
    if not isinstance(ref.session_id, str) or not ref.session_id:
        raise AuthorityRefusal("invalid_params")
    from gateway.session_busy_controls import authorize
    authorize(connection, ref, params, "session:control")
    authority = connection.authority
    live = authority.sessions[ref.session_id]
    from gateway.session_ancillary import physical_target
    target = physical_target(authority, ref)
    if not hasattr(authority, "viewer_automation"):
        authority.viewer_automation = {}
    # A long check comes on a socket of its own that follows no session (``_Remote._judged``): the CLI's
    # connection stays the driver, or the gateway's own hooks would judge and tick beside it.
    if connection.subscriptions.get(ref.session_id) or not viewer_driven(authority, ref.session_id):
        authority.viewer_automation[ref.session_id] = connection
    runner = authority.runner
    home = Path(authority.profile_id)
    if kind == "loop" and call == "set":
        if "files" in kwargs:  # paths this gateway retained, never a client's
            raise AuthorityRefusal("invalid_params", field="files")
        if attachments := kwargs.pop("attachments", None):  # staged uploads, as ``slash.exec attachments``
            from gateway.session_busy_controls import steer_attachments
            paths, mimes = await steer_attachments(authority, attachments)
            kwargs["files"] = [{"path": path, "mime": mime} for path, mime in zip(paths, mimes)]

    def run():
        from gateway.run import _profile_runtime_scope
        from gateway.session_commands import _session_workspace
        with _profile_runtime_scope(home), _session_workspace(runner, live.source):
            # The viewer's turn has ended: judge on this chat's route, not the config default (#170166).
            return invoke(runner, kind, target, call, args, kwargs,
                          judge_scope=lambda: runner._goal_judge_runtime(live.source, None))
    from gateway.session_persistence import authority_persistence
    meta = authority_persistence(authority).state_meta
    rows = lambda: tuple(meta.get(f"{k}:{target}") for k in ("goal", "loop", "heartbeat"))
    # A "read" can still write: is_waiting / goal_blocks_tick clear a satisfied goal barrier.
    before = rows() if call in _READS else None
    # The judge and gates block for seconds: off the loop, with the caller's context (profile scope).
    result = await asyncio.to_thread(run)
    if kind == "heartbeat" and call in _WATCHDOG_CALLS and (call == "due_prompt" or result.get("value") is not None):
        # The CLI's watchdog runs from these on: from then on the gateway poller leaves the ticks to it.
        if not hasattr(authority, "viewer_heartbeat"):
            authority.viewer_heartbeat = {}
        authority.viewer_heartbeat[ref.session_id] = connection
    if before is None or rows() != before:
        # The classic CLI drives this session's automation: other viewers (Ink, Desktop) repaint from the event.
        from gateway.session_control_actions import publish
        publish(authority, ref.session_id)
    return result

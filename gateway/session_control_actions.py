"""Desktop's goal / loop / heartbeat / subgoal card buttons (``session.control``) on the owner.

``session.control.read`` was served, so the cards rendered as controllable, while every button
answered -32601. Each action is the typed slash command the button stands for, run through
``execute_command`` (the gateway's own /goal /loop /subgoal handlers, with their
capability, local-source, admission and busy rules), answered with the owner's control snapshot.
"""
import asyncio
import logging

from persistence.core.errors import AuthorityRefusal, PersistenceError

logger = logging.getLogger(__name__)

_ACTION_COMMANDS = {
    'goal.pause': ('goal', 'pause'), 'goal.resume': ('goal', 'resume'),
    'goal.clear': ('goal', 'clear'), 'goal.unwait': ('goal', 'unwait'),
    'loop.pause': ('loop', 'pause'), 'loop.resume': ('loop', 'resume'), 'loop.stop': ('loop', 'stop'),
}
_GOAL_MUTATIONS = frozenset({'goal.edit', 'subgoal.add', 'subgoal.remove', 'subgoal.clear'})
# A heartbeat saved before /heartbeat retired into `/loop … --later --forever` keeps its card; its buttons
# act on that row directly (no typed command names it any more: /loop's controls answer the loop first).
_HEARTBEAT_ACTIONS = {'heartbeat.pause': 'pause', 'heartbeat.resume': 'resume', 'heartbeat.clear': 'stop'}
_ENVELOPE = ('type', 'output', 'notice', 'message', 'display')
_CONTROL_LABELS = {
    'heartbeat.pause': 'Pausing the heartbeat',
    'heartbeat.resume': 'Resuming the heartbeat',
    'heartbeat.clear': 'Clearing the heartbeat',
    'goal.edit': 'Editing the goal',
    'subgoal.add': 'Adding a subgoal',
    'subgoal.remove': 'Removing a subgoal',
    'subgoal.clear': 'Clearing subgoals',
}


def _created_at_ok(args):
    """``expected_created_at`` (the goal round a dialog was opened against) is optional and numeric."""
    value = args.get('expected_created_at', 0)
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate(action, args):
    if action == 'goal.edit':
        if (not isinstance(args, dict) or not {'text', 'expected_title'} <= set(args)
                or set(args) - {'text', 'expected_title', 'expected_created_at'} or not _created_at_ok(args)
                or not isinstance(args['expected_title'], str)
                or not isinstance(args['text'], str) or not args['text'].strip()):
            raise AuthorityRefusal('invalid_params')
        return
    if not isinstance(args, dict) or set(args) - {'text', 'index', 'expected_title', 'expected_created_at'}:
        raise AuthorityRefusal('invalid_params')
    guards = {'expected_title', 'expected_created_at'} & set(args)
    if guards and (action != 'subgoal.add' or not isinstance(args.get('expected_title', ''), str)
                   or not _created_at_ok(args)):
        raise AuthorityRefusal('invalid_params')
    if action == 'subgoal.remove' and (type(args.get('index')) is not int or args['index'] < 1):
        raise AuthorityRefusal('invalid_params')
    if action == 'subgoal.add' and (not isinstance(args.get('text'), str) or not args['text'].strip()):
        raise AuthorityRefusal('invalid_params')
    if action not in _ACTION_COMMANDS and action not in _GOAL_MUTATIONS and action not in _HEARTBEAT_ACTIONS:
        raise AuthorityRefusal('invalid_params')


async def _heartbeat(connection, ref, params, action):
    """A saved heartbeat's card button, with the typed commands' capability, local-source and admission
    rules; a resumed heartbeat re-registers with the gateway's poller, a cleared one leaves it."""
    from pathlib import Path
    from gateway.platforms.base import MessageEvent
    from gateway.run import _profile_runtime_scope
    from gateway.session_busy_controls import authorize
    from gateway.session_local import refuse_unless_local_command
    from hermes_cli.loops import heartbeat_control_output
    authority = connection.authority
    authorize(connection, ref, params, 'session:control')
    live = authority.sessions[ref.session_id]
    refuse_unless_local_command(
        authority.runner, live.source, label=_CONTROL_LABELS.get(action, 'This session control'))
    authority._require_admission_open()
    runner = authority.runner
    word = _HEARTBEAT_ACTIONS[action]
    with _profile_runtime_scope(Path(authority.profile_id)):
        mgr, entry = await runner._get_heartbeat_manager_for_event(MessageEvent(text='/loop', source=live.source))
        if mgr is None or not mgr.has_heartbeat():
            return {'type': 'exec', 'output': 'No active loop.'}
        output = heartbeat_control_output(mgr, word)
        key = runner._session_key_for_source(live.source)
        if word == 'resume':
            runner._register_heartbeat_watch(key, live.source, entry.session_id)
        elif word == 'stop':
            runner._unregister_heartbeat_watch(key)
    return {'type': 'exec', 'output': output}


async def _goal_mutation(connection, ref, params, action, args):
    """An objective or criterion button on the session's goal manager. A goal that is gone or an index that no longer exists is a refusal the card shows; the typed /subgoal command reports the same cases as text."""
    from pathlib import Path
    from agent.i18n import t
    from gateway.platforms.base import MessageEvent
    from gateway.run import _profile_runtime_scope
    from gateway.session_busy_controls import authorize
    from gateway.session_local import refuse_unless_local_command
    authority = connection.authority
    authorize(connection, ref, params, 'session:control')
    live = authority.sessions[ref.session_id]
    refuse_unless_local_command(
        authority.runner, live.source, label=_CONTROL_LABELS.get(action, 'This session control'))
    authority._require_admission_open()
    with _profile_runtime_scope(Path(authority.profile_id)):
        mgr, _entry = await authority.runner._get_goal_manager_for_event(
            MessageEvent(text='/goal', source=live.source))
        if mgr is None:
            raise AuthorityRefusal('command_unavailable', detail=t('gateway.goal.unavailable'))
        if not mgr.has_goal():
            raise AuthorityRefusal('goal_not_active', detail=t('gateway.subgoal.no_goal'))
        try:
            if action == 'goal.edit':
                mgr.edit(**args)
                return {'type': 'exec'}
            if action == 'subgoal.add':
                added = mgr.add_subgoal(args['text'].strip(), expected_title=args.get('expected_title'),
                                        expected_created_at=args.get('expected_created_at'))
                output = t('gateway.subgoal.added', index=len(mgr.state.subgoals), text=added)
            elif action == 'subgoal.remove':
                removed = mgr.remove_subgoal(args['index'])
                output = t('gateway.subgoal.removed', index=args['index'], text=removed)
            else:
                count = mgr.clear_subgoals()
                output = (t('gateway.subgoal.cleared_one' if count == 1 else 'gateway.subgoal.cleared_other', count=count)
                          if count else t('gateway.subgoal.none_to_clear'))
        except IndexError as exc:
            raise AuthorityRefusal('invalid_params', field='index', detail=str(exc)) from exc
        except (RuntimeError, ValueError) as exc:
            raise AuthorityRefusal('invalid_params', detail=str(exc)) from exc
    return {'type': 'exec', 'output': output}


def has_running_goal(authority, ref):
    """A steer should yield a goal's in-flight draft, not finish it before the correction."""
    from gateway.session_ancillary import physical_target
    from gateway.session_persistence import authority_persistence
    from hermes_cli.goals import GoalState
    store = authority_persistence(authority)
    try:
        # get_many: a pooled read. get() waits for the store's writer, and Stop and corrections must not.
        raw, = store.state_meta.get_many(('goal:' + store.lineage.tip(physical_target(authority, ref)),))
        state = GoalState.from_json(raw) if raw else None
        return bool(state and state.status == 'active')
    except (PersistenceError, KeyError, ValueError):
        # An unavailable binding must not stop a live agent receiving ordinary user input.
        return False


def _pause_current_goal(authority, ref, interrupted_at):
    """Use the goal card's physical target, including a compression that raced delivery."""
    from gateway.run_goals import goal_round_key
    from gateway.session_ancillary import physical_target
    from gateway.session_persistence import authority_persistence
    from hermes_cli.goals import GoalState

    store = authority_persistence(authority)
    for _ in range(3):
        key = 'goal:' + store.lineage.tip(physical_target(authority, ref))
        raw, = store.state_meta.get_many((key,))  # pooled read, see has_running_goal; replace() compares
        if not raw:
            return None
        state = GoalState.from_json(raw)
        if state is None or state.status != 'active' or max(state.created_at, state.resumed_at) > interrupted_at:
            return None
        state.status = 'paused'
        state.paused_reason = 'Interrupted by user. Use /goal resume to continue.'
        state.clear_wait()
        if store.state_meta.replace(key, raw, state.to_json()):
            return goal_round_key(state)
    raise AuthorityRefusal('storage_unavailable')


async def pause_interrupted_goal(authority, ref, interrupted_at):
    """A human correction took precedence. Never replay accepted input on a bookkeeping error."""
    from gateway.session_automation import queued_goal_wakes, withdraw_queued
    from gateway.session_persistence import authority_persistence

    live = authority.sessions.get(ref.session_id)
    if live is None:
        return
    try:
        stopped = await asyncio.to_thread(_pause_current_goal, authority, ref, interrupted_at)
        if not stopped:
            return
        await publish_async(authority, ref.session_id)
        # The execution-time round check also suppresses a late admission from a racing judge.
        rows = await asyncio.to_thread(authority_persistence(authority).admissions.list, session_id=ref.session_id)
        for row in queued_goal_wakes(rows, live.route, stopped):
            await withdraw_queued(authority, row)
    except (PersistenceError, ValueError, KeyError, RuntimeError, OSError):
        logger.warning('Unable to settle goal after user interruption for %s', ref.session_id, exc_info=True)


def publish(authority, session_id, *, only_if_present=False, only_if_changed=False):
    """Push one live session's control snapshot to every viewer as ``session.control.update``.

    Desktop, Ink and the classic CLI paint the goal/loop/heartbeat cards from this event and run the loop
    countdown off its ``next_due_at``, so every place that moves that state on the owner publishes: the
    slash commands, a fired or settled loop wakeup, a judged turn, a tool that changed it mid-turn.
    ``only_if_present`` skips a session with no automation state (a plain turn's event stream stays
    unchanged); ``only_if_changed`` also skips one whose snapshot matches the last one published.
    """
    live = authority.sessions.get(session_id) if authority is not None else None
    if live is None:
        return
    live.control_seq += 1
    ticket = live.control_seq
    try:
        snapshot = _read_control_snapshot(authority, session_id)
    except AuthorityRefusal:  # unreadable row: the change itself already landed; the next publish repaints
        logger.debug('session.control.update skipped for %s', session_id, exc_info=True)
        return
    _publish_snapshot(authority, live, session_id, snapshot, ticket,
                      only_if_present=only_if_present, only_if_changed=only_if_changed)


async def publish_async(authority, session_id, *, only_if_present=False, only_if_changed=False):
    """``publish`` with the snapshot read in a worker thread: three state.db meta reads per publish
    (after every tool and every turn) were a measured loop stall under load. Publishes keep the order
    they were scheduled in: each takes a ticket on the loop, and a snapshot whose read finished after a
    later-scheduled one already published is dropped (that one read state at least as new)."""
    live = authority.sessions.get(session_id) if authority is not None else None
    if live is None:
        return
    live.control_seq += 1
    ticket = live.control_seq
    try:
        snapshot = await asyncio.to_thread(_read_control_snapshot, authority, session_id, scoped=True)
    except AuthorityRefusal:
        logger.debug('session.control.update skipped for %s', session_id, exc_info=True)
        return
    if authority.sessions.get(session_id) is not live:  # closed or re-mounted while the read ran
        return
    _publish_snapshot(authority, live, session_id, snapshot, ticket,
                      only_if_present=only_if_present, only_if_changed=only_if_changed)


def _read_control_snapshot(authority, session_id, *, scoped=False):
    from gateway.session_ancillary import control_snapshot
    from gateway.session_contract import SessionRef
    ref = SessionRef(authority.profile_id, session_id)
    if not scoped:
        return control_snapshot(authority, ref)
    from gateway.session_authorities import owner_scope
    with owner_scope(authority):  # a worker thread inherits no profile scope it was not given
        return control_snapshot(authority, ref)


def _publish_snapshot(authority, live, session_id, snapshot, ticket, *, only_if_present, only_if_changed):
    if live.control_published_seq > ticket:  # a later-scheduled publish already painted newer state
        return
    if (only_if_present and not snapshot['revision']) or (only_if_changed and snapshot['revision'] == live.control_revision):
        return
    live.control_published_seq = ticket
    live.control_revision = snapshot['revision']
    live.event_stream.publish(session_id, {'control': snapshot}, event_type='session.control.update')


async def control(connection, ref, params):
    if set(params) - {'session_id', 'profile', 'action', 'args'} or not ref.session_id:
        raise AuthorityRefusal('invalid_params')
    action = params.get('action')
    if not isinstance(action, str):
        raise AuthorityRefusal('invalid_params')
    args = {} if params.get('args') is None else params['args']
    action = action.strip()
    _validate(action, args)
    if ref.session_id not in connection.authority.sessions:
        raise AuthorityRefusal('not_found')
    scope = {key: params[key] for key in ('session_id', 'profile') if key in params}
    # Other viewers (another Desktop window, Ink) repaint their cards from session.control.update, not the
    # reply: execute_command publishes it for the automation commands, the criterion buttons here.
    if action in _GOAL_MUTATIONS:
        result = await _goal_mutation(connection, ref, scope, action, args)
        publish(connection.authority, ref.session_id)
    elif action in _HEARTBEAT_ACTIONS:
        result = await _heartbeat(connection, ref, scope, action)
        publish(connection.authority, ref.session_id)
    else:
        from gateway.session_commands import execute_command
        name, arg = _ACTION_COMMANDS[action]
        result = await execute_command(connection, ref, {**scope, 'name': name, 'arg': arg}, dispatch=True)
    from gateway.session_ancillary import read
    snapshot = await read(connection, ref, scope, kind='control')
    return {**snapshot, 'dispatch': {key: result.get(key) for key in _ENVELOPE},
            **({'goal_resume': result['goal_resume']} if result.get('goal_resume') else {})}

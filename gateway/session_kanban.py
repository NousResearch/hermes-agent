"""Trusted dispatcher claims enter the ordinary owner's durable admission queue."""
import asyncio
import contextlib
from contextlib import closing
from dataclasses import asdict, replace
import threading
import json
from pathlib import Path
import sqlite3

from persistence.core.errors import AuthorityRefusal


def build_kanban_policy(connection, params, config):
    from hermes_cli import kanban_db as kb
    from hermes_cli.profiles import resolve_profile_env
    authority, actor = connection.authority, connection.actor
    if not connection.native_owner or 'session:create' not in actor.capabilities:
        raise AuthorityRefusal('permission_denied')
    if actor.profile_id != authority.profile_id:
        raise AuthorityRefusal('profile_mismatch')
    if (set(params) not in ({'board', 'task_id', 'run_id', 'claim_lock'}, {'board', 'task_id', 'run_id', 'claim_lock', 'db'})
            or any(not isinstance(params[k], str) or not params[k] for k in ('board', 'task_id', 'claim_lock'))
            or type(params['run_id']) is not int):
        raise AuthorityRefusal('invalid_params')
    try:
        board = kb._require_slug(params['board'])
        path = Path(params['db']).resolve(strict=True) if 'db' in params else kb.kanban_db_path(board=board).resolve()
        with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as conn:
            conn.row_factory = sqlite3.Row
            task = kb.get_task(conn, params['task_id'])
            run = conn.execute('SELECT * FROM task_runs WHERE id=?', (params['run_id'],)).fetchone()
            if (task is None or run is None or task.status != 'running' or run['status'] != 'running'
                    or task.current_run_id != params['run_id'] or run['task_id'] != task.id
                    or task.claim_lock != params['claim_lock'] or run['claim_lock'] != task.claim_lock):
                raise AuthorityRefusal('stale_kanban_claim')
            if Path(resolve_profile_env(task.assignee)).resolve() != Path(authority.profile_id).resolve():
                raise AuthorityRefusal('profile_mismatch')
            bound = conn.execute("SELECT payload FROM task_events WHERE task_id=? AND run_id=? AND kind='owner_admitted' ORDER BY id DESC LIMIT 1",
                                 (task.id, task.current_run_id)).fetchone()
            if bound and json.loads(bound[0])['request_id'] != 'kanban:' + json.dumps([board, task.id, task.current_run_id], separators=(',', ':')):
                raise AuthorityRefusal('stale_kanban_claim')
            context = kb.build_worker_context(conn, task.id)
            skills = list(task.skills or ())
            if kb._retry_status_for_run(conn, task.id, task.current_run_id) == 'review':
                # Same rule as the dispatcher's review lane: the reviewer always loads sdlc-review.
                skills = list(dict.fromkeys([*skills, 'sdlc-review']))
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise AuthorityRefusal('invalid_kanban_claim') from exc
    cwd = task.workspace_path
    private = {}
    policy = kanban_launch_policy(task, cwd, config, private)
    context = dict(params, workspace=cwd, branch=task.branch_name, tenant=task.tenant,
        profile=task.assignee, workspaces_root=str(kb.workspaces_root(board=board).resolve()),
        skills=skills, goal_mode=task.goal_mode, goal_max_turns=task.goal_max_turns,
        goal_text='\n\n'.join(p for p in (task.title, task.body) if p), context=context,
        max_runtime_seconds=task.max_runtime_seconds, accept_hooks=True)
    context['db'] = str(path)
    request = json.loads(policy.request_json)
    request.update(source='kanban', board=board, task_id=task.id, run_id=task.current_run_id)
    return replace(policy, source='kanban', platform='cli', toolsets=tuple(sorted(set(policy.toolsets) | {'kanban'})),
                   request_json=json.dumps(request, sort_keys=True), kanban_json=json.dumps(context)), private


def kanban_launch_policy(task, cwd, config, private=None):
    """The launch policy a claimed card runs, its model resolved by ``task_model`` (shared with the
    dispatcher's pre-spawn refusal). Refuses ``invalid_params`` (field ``model``) only when nothing
    can name one, before a receipt or a worker exists."""
    from gateway.session_policy import build_policy
    from hermes_cli.kanban_worker_preflight import missing_model_detail, task_model
    params = {'source': 'cli', 'cwd': cwd}
    for name, value in (('model', task.model_override), ('provider', task.provider_override), ('reasoning', task.reasoning_effort)):
        if value:
            params[name] = value
    policy = build_policy(params, config, private_secrets={} if private is None else private)
    if policy.model is None:
        model, unresolved = task_model(task, config)
        if unresolved:
            from hermes_constants import get_hermes_home
            raise AuthorityRefusal('invalid_params', field='model', detail=missing_model_detail(task.assignee, get_hermes_home()))
        policy = replace(policy, model=model)
    return policy


# Kanban context fields that identify the ATTEMPT (R1 condition 1): a change in any of
# them since the previous attempt forces a new session, never a resumed transcript.
_IDENTITY_CONTEXT_FIELDS = ('board', 'task_id', 'workspace', 'branch', 'tenant', 'profile',
    'skills', 'goal_mode', 'goal_max_turns', 'max_runtime_seconds', 'workspaces_root')
# Launch-policy fields frozen at admission: the route, model, surface and tools the
# previous attempt ran with. A drift in any of them is a different session. The policy
# carries no ``provider`` attribute (it lives in the request JSON, compared below with
# ``reasoning``): a pick that drifts there refuses here, under its request field name.
_IDENTITY_POLICY_FIELDS = ('source', 'platform', 'cwd', 'model', 'toolsets')


def _transcript_unsettled(messages):
    """Whether the transcript's tip answers every tool call it made. A tip left
    mid-call by the interrupted attempt is not a safe boundary: the call has no
    result, so a resumed session would answer a call the model made in another
    attempt. Only the assistant tail is inspected (bounded, no full re-read)."""
    open_calls = set()
    for message in messages:
        role = message.get('role')
        if role == 'assistant':
            open_calls = {call.get('id') for call in (message.get('tool_calls') or [])
                          if isinstance(call, dict) and call.get('id')}
        elif role == 'tool':
            open_calls.discard(message.get('tool_call_id'))
    return bool(open_calls)


def _require_resume_identity(previous, policy):
    """Refuse (``AuthorityRefusal``) unless ``policy`` is the previous attempt's frozen
    identity: same route/model/provider/surface, same request apart from the run id,
    same card context apart from the run id and claim lock. Checked BEFORE the restore,
    so a drifted card never reaches the old transcript."""
    import json
    for name in _IDENTITY_POLICY_FIELDS:
        if getattr(previous, name) != getattr(policy, name):
            raise AuthorityRefusal('resume_identity_changed', field=name)
    old_request = json.loads(previous.request_json or '{}')
    new_request = json.loads(policy.request_json or '{}')
    # The union, not just the old keys: an added pick (a ``reasoning`` the previous
    # attempt ran without) is a drift too, not a silent pass.
    for name in sorted(set(old_request) | set(new_request)):
        if name in ('run_id', 'follow_profile_config'):
            continue  # the attempt identity and an owner-adopted follow flag are re-resolved
        if old_request.get(name) != new_request.get(name):
            raise AuthorityRefusal('resume_identity_changed', field='request:' + str(name))
    old_context = json.loads(previous.kanban_json or 'null')
    new_context = json.loads(policy.kanban_json or 'null')
    if not isinstance(old_context, dict) or not isinstance(new_context, dict):
        raise AuthorityRefusal('resume_identity_changed', field='kanban_json')
    for name in _IDENTITY_CONTEXT_FIELDS:
        if old_context.get(name) != new_context.get(name):
            raise AuthorityRefusal('resume_identity_changed', field=name)


def resume_previous_session(authority, previous_session_id, policy):
    """Continue *previous_session_id*'s transcript under the CURRENT claim (R1 Option A).

    Boundary checks are read-only first — the receipt must be restorable, the
    transcript safe (``assert_resume_safe``) and settled at its tip, no approval or
    clarification pending, no admission left ``unknown`` — then the identity check,
    then the restore and a controlled re-baptism of ONLY the run identity in the
    route's live policy: the stored receipt, its request and its transcript are never
    rewritten. Raises on any refusal; the caller falls back to a new session with no
    user-visible error.
    """
    from gateway.config import Platform
    from gateway.session_local_recovery import local_adapter_map, restorable_receipt, restore_local_session
    from gateway.session_policy import policy_for_source, restore_policy
    from gateway.session_persistence import authority_persistence
    from storage_limits import resolved_max_resume_messages
    store = authority_persistence(authority)
    receipt, entry = restorable_receipt(authority, previous_session_id)
    target = entry.session_id
    store.messages.assert_resume_safe(target, max_messages=resolved_max_resume_messages())
    rows = [message.as_openai_message() for message in store.messages.read_conversation(target)]
    if _transcript_unsettled(rows):
        raise AuthorityRefusal('resume_unsafe_transcript')
    route = receipt['route']
    from approval.slash_confirm import get_pending as confirm_pending
    from approval.clarify_gateway import get_pending_for_session as clarify_pending
    if confirm_pending(route) or clarify_pending(route):
        raise AuthorityRefusal('resume_pending_approval')
    if any(row.status in ('unknown', 'queued', 'started') for row in store.admissions.list(session_id=previous_session_id)):
        raise AuthorityRefusal('resume_unsettled_admission')
    _require_resume_identity(restore_policy(receipt['policy']), policy)
    ref = restore_local_session(authority, previous_session_id)
    live = authority.sessions[previous_session_id]
    source = live.source
    route_policy = policy_for_source(authority.runner, source)
    if route_policy is None or route_policy.kanban_json is None:
        raise AuthorityRefusal('resume_policy_missing')
    # The re-baptism: the route's live policy keeps the restored receipt's route,
    # model and secrets, and takes this run's frozen card context (run id, claim
    # lock, db, fresh worker brief). Nothing in the receipt itself moves.
    adapter = local_adapter_map(authority)[Platform.LOCAL]
    adapter.policies[source.chat_id] = replace(route_policy, kanban_json=policy.kanban_json)
    evict = getattr(getattr(authority, 'runner', None), '_evict_cached_agent', None)
    if callable(evict):
        evict(live.route)
    return ref


def _resume_decision(params, policy, config):
    """The board-side resume decision for this attempt, or None (today's behaviour)."""
    from hermes_cli.kanban_db_connect import connect_closing
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_session_resume import decide_resume
    context = json.loads(policy.kanban_json or '{}')
    with connect_closing(Path(context['db'])) as conn:
        task = kb.get_task(conn, params['task_id'])
        if task is None:
            return None
        return decide_resume(conn, task, params['run_id'], config=config)


async def run_task(connection, params):
    if not connection.native_owner or 'session:create' not in connection.actor.capabilities:
        raise AuthorityRefusal('permission_denied')
    from gateway.run import _load_gateway_config
    from gateway.session_local import create_local_session
    from gateway.session_contract import Submission
    from persistence.authority.bindings import local_session_id
    from gateway.session_persistence import authority_persistence
    from gateway.session_policy import restore_policy
    from persistence_assembly import store_location
    authority = connection.authority
    store = authority_persistence(authority)
    # Resolved off-loop up front: no await separates the saved-claim check from session
    # creation. The Kanban claim check and its marker share one off-loop transaction; a
    # concurrent retry of the same attempt meets that marker (same session) or a stale claim.
    owner_db = str(await asyncio.to_thread((store_location(store.scope) or store.scope.profile_dir).resolve))
    # The dispatcher attempt is the durable request identity, including after the
    # task closes. Retry checks the saved claim, never reinterprets updated cards.
    request_id = 'kanban:' + json.dumps([params.get('board'), params.get('task_id'), params.get('run_id')], separators=(',', ':'))
    sid = local_session_id(authority.profile_id, connection.actor.subject, request_id)
    saved = store.bindings.receipt(sid) if store.sessions.get(sid) is not None else None
    resume = None  # the conditional-resume decision, when this attempt took one
    if saved is not None:
        policy = restore_policy(saved.policy)
        context = json.loads(policy.kanban_json or '{}')
        if (not connection.native_owner or set(params) not in ({'board', 'task_id', 'run_id', 'claim_lock'}, {'board', 'task_id', 'run_id', 'claim_lock', 'db'})
                or any(params[k] != context.get(k) for k in params)):
            raise AuthorityRefusal('permission_denied')
        from gateway.session_local_recovery import restore_local_session
        ref = restore_local_session(authority, sid)
    else:
        config = _load_gateway_config()
        policy, private = build_kanban_policy(connection, params, config)
        # Conditional resume (R1 Option A): after an infrastructure interruption the
        # new run may continue the previous attempt's session. Off by default, and
        # every refusal (boundary, identity, authority) falls back to a new session
        # with no user-visible error.
        resume = None
        ref = None
        from hermes_cli.kanban_session_resume import resume_session_enabled
        if resume_session_enabled(config):
            try:
                resume = _resume_decision(params, policy, config)
            except Exception:
                import logging
                logging.getLogger(__name__).exception('kanban resume decision failed; new session')
            if resume is not None and resume.resume:
                try:
                    ref = resume_previous_session(authority, resume.session_id, policy)
                except Exception:
                    import logging
                    logging.getLogger(__name__).exception(
                        'kanban resume of %s refused; new session', resume.session_id)
                    ref = None
                    # The decision said resume, the restore refused: the card records
                    # the refusal (auditable) and the run starts a new session.
                    resume = replace(resume, session_id=None,
                                     reasons=(*resume.reasons, 'resume_application_failed'))
        if ref is None:
            ref = create_local_session(authority, connection.actor, {'request_id': request_id},
                                       trusted_policy=policy, trusted_secrets=private)
    from hermes_cli.kanban_db_connect import connect_closing
    from hermes_cli import kanban_db as kb
    import os
    import psutil
    from hermes_cli.process_identity import worker_birth
    context = json.loads(policy.kanban_json)

    def admit_claim():
        # The Kanban DB is the cross-profile dispatch bus (busy_timeout up to 120 s): the claim
        # check and its marker share one write transaction, off the owner loop.
        with connect_closing(Path(context['db'])) as conn, kb.write_txn(conn):
            # Either this exact attempt was already admitted to this session (retry after a
            # crash between session creation and admission), or the claim is still current
            # now; a reclaimed/closed task never reaches resume/submit.
            marker = conn.execute("SELECT payload FROM task_events WHERE task_id=? AND run_id=? AND kind='owner_admitted' ORDER BY id DESC LIMIT 1",
                                  (params['task_id'], params['run_id'])).fetchone()
            if marker:
                if json.loads(marker[0])['session_id'] != ref.session_id:
                    raise AuthorityRefusal('stale_kanban_claim')
            else:
                task = kb.get_task(conn, params['task_id'])
                if not (task and task.status == 'running' and task.current_run_id == params['run_id'] and task.claim_lock == params['claim_lock']):
                    raise AuthorityRefusal('stale_kanban_claim')
                kb._append_event(conn, task.id, 'owner_admitted',
                    {'db': owner_db, 'session_id': ref.session_id,
                     'request_id': request_id, 'pid': os.getpid(), 'birth': worker_birth(psutil.Process())},
                    run_id=task.current_run_id)
                if resume is not None and resume.journal:
                    # Explicit, auditable, and never any session content: which attempt
                    # this run continued (or why it refused to), nothing of its transcript.
                    from hermes_cli.kanban_session_resume import (RESUME_EVENT_KIND,
                        RESUME_REFUSED_EVENT_KIND)
                    entry = {'request_id': request_id, 'previous_run_id': resume.previous_run_id,
                             'previous_outcome': resume.previous_outcome}
                    if resume.resume:
                        entry['session_id'] = ref.session_id
                        kind = RESUME_EVENT_KIND
                    else:
                        entry.update(reasons=list(resume.reasons))
                        kind = RESUME_REFUSED_EVENT_KIND
                    kb._append_event(conn, task.id, kind, entry, run_id=task.current_run_id)
    from gateway.session_runtime_workers import tracked_write
    await tracked_write(authority, admit_claim)
    await connection.resume(ref, {})
    # Finite like the `chat -q` worker it replaced: nobody can answer an approval or clarify in a
    # card (approvals.single_query_mode applies). Never unattended: that is `-z`'s auto-approval.
    # A retry of an attempt admitted before cards were finite resubmits its committed payload,
    # so the store returns the original receipt instead of admission_conflict.
    committed = None if saved is None else await asyncio.to_thread(store.admissions.find,
        principal_id=connection.actor.subject, session_id=ref.session_id, request_id=request_id)
    payload: dict = {'text': f'work kanban task {params["task_id"]}'}
    if committed is None or 'finite' in committed.payload:
        payload['finite'] = True
    # The dispatcher's trusted producer marker (#134889 KB-8): nobody waits on a card attempt, so one
    # lost across an owner restart settles interrupted instead of pausing the card session. An
    # attempt main committed without it resubmits unmarked (same digest, original receipt).
    card = None
    if committed is None or 'kanban_card_v1' in committed.payload:
        card = {'board': context.get('board'), 'task_id': params['task_id'], 'run_id': params['run_id']}
    receipt = await authority.submit(connection.actor, Submission(request_id, ref, payload, 'queue'),
                                     _kanban_card=card)
    return {'session_id': ref.session_id, 'receipt': asdict(receipt)}


def bind_worker_context(frame):
    """Only the adopted private exec calls this, before tool discovery imports."""
    import os
    context = json.loads(frame['policy'].get('kanban_json') or 'null')
    if context is None:
        return
    if frame['policy']['source'] != 'kanban':
        raise ValueError('invalid_kanban_policy')
    env = {'HERMES_KANBAN_TASK': context['task_id'], 'HERMES_KANBAN_BOARD': context['board'],
        'HERMES_KANBAN_DB': context['db'], 'HERMES_KANBAN_RUN_ID': str(context['run_id']),
        'HERMES_KANBAN_CLAIM_LOCK': context['claim_lock'], 'HERMES_KANBAN_WORKSPACE': context['workspace'],
        'HERMES_KANBAN_WORKSPACES_ROOT': context['workspaces_root'], 'HERMES_PROFILE': context['profile'],
        'HERMES_SESSION_SOURCE': 'kanban'}
    for key, value in (('HERMES_KANBAN_BRANCH', context['branch']), ('HERMES_TENANT', context['tenant'])):
        if value:
            env[key] = value
    if context['goal_mode']:
        env['HERMES_KANBAN_GOAL_MODE'] = '1'
    from hermes_cli.kanban_db_dispatch import _worker_terminal_timeout_env
    for key in ('TERMINAL_TIMEOUT', 'TERMINAL_MAX_FOREGROUND_TIMEOUT'):
        value = _worker_terminal_timeout_env(context['max_runtime_seconds'], os.environ.get(key))
        if value:
            env[key] = value
    from hermes_cli.kanban_db_connect import connect_closing
    from hermes_cli import kanban_db as kb
    with connect_closing(Path(context['db'])) as conn:
        with kb.write_txn(conn):
            task = kb.get_task(conn, context['task_id'])
            if (task is None or task.status != 'running' or task.current_run_id != context['run_id']
                    or task.claim_lock != context['claim_lock']):
                raise AuthorityRefusal('stale_kanban_claim')
            # The dispatcher's spawned worker stays the run's pid (reclaim, timeout and operator
            # kills target it; ``_watch_submitter`` ties this interpreter's life to it). The bound
            # interpreter is recorded beside it so a sweep can tell when the attempt is truly gone.
            from hermes_cli.kanban_db_dispatch import UNVERIFIED_WORKER_FINGERPRINT, _process_fingerprint
            fingerprint = _process_fingerprint(os.getpid()) or UNVERIFIED_WORKER_FINGERPRINT
            kb._append_event(conn, task.id, 'worker_bound', {'pid': os.getpid(), 'claim_lock': context['claim_lock'],
                             'started_at': fingerprint}, run_id=context['run_id'])
            claimed = conn.execute("SELECT payload, created_at FROM task_events WHERE task_id=? AND run_id=? AND kind='claimed' ORDER BY id DESC LIMIT 1",
                                   (task.id, context['run_id'])).fetchone()
    # Heartbeats extend the claim by the TTL the dispatcher claimed it with (a spawned worker
    # inherited it from the dispatcher's environment); this daemon's own default is not that.
    expires = json.loads(claimed[0]).get('expires') if claimed else None
    if isinstance(expires, int) and claimed[1]:
        env['HERMES_KANBAN_CLAIM_TTL_SECONDS'] = str(max(1, expires - int(claimed[1])))
    _watch_submitter(Path(context['db']), context['run_id'])
    os.environ.update(env)
    os.chdir(context['workspace'])


_TURNS_DONE = threading.Event()


def _watch_submitter(db, run_id):
    """The dispatcher's spawned worker is this attempt's handle: killing it (an operator, a
    timeout, an OOM kill) must end the attempt, as it did when the worker ran the agent itself.
    Exiting hard leaves no ``worker_result``, so the dead-worker sweep books this run's crash.
    The run row is re-read each tick: the dispatcher records the pid only after its spawn returns."""
    import os
    from hermes_cli.kanban_db_dispatch import _worker_alive

    def watch():
        with closing(sqlite3.connect(db.resolve().as_uri() + '?mode=ro', uri=True)) as conn:
            while not _TURNS_DONE.wait(1.0):
                try:
                    row = conn.execute('SELECT worker_pid, worker_started_at FROM task_runs WHERE id=?', (run_id,)).fetchone()
                except sqlite3.Error:
                    continue
                if row and row[0] and row[0] != os.getpid() and not _worker_alive(row[0], row[1]):
                    os._exit(1)
    threading.Thread(target=watch, name='kanban-submitter-watch', daemon=True).start()


def run_worker_turns(agent, frame, history):
    from gateway.session_managed_worker import worker_turn_scope
    from gateway.session_surface import arm_surface_turn
    with worker_turn_scope(frame):
        # The agent consumes explicit one-turn attributes, not the ContextVar: arm them exactly as
        # the in-process runner does (voice route marker + surface note on the user message).
        arm_surface_turn(agent)
        return _run_worker_turns(agent, frame, history)


@contextlib.contextmanager
def _worker_workspace(frame):
    """A managed worker's chat turn in its session's workspace, as the in-process turn runner binds it
    (#140665): the session id as the terminal task id, the route as the session key (persistent Docker
    keys the workspace container from it) and the frozen cwd as the session's mount. Yields the task
    id, or None for a frame with no session scope (nothing is bound then)."""
    session_id = (frame.get('scope') or {}).get('session_id')
    if not session_id:
        yield None
        return
    from gateway.session_authorities import served_profile_name
    from gateway.session_context import clear_session_vars, set_session_vars
    from gateway.session_policy import bind_turn_workspace, restore_policy
    from session_keys import profile_from_session_key
    policy = restore_policy(frame['policy'])
    route = frame.get('route') or session_id
    # The profile its in-process turns bind, so persistent Docker keys the container they and the
    # session's side agents use (#140665): a served secondary's name, which its routes carry
    # (``agent:<name>:``); none for the launch home, whatever its name (``hermes -p beta gateway``
    # keys ``agent:main:``, and only the default profile runs the multiplexer).
    profile = served_profile_name(frame.get('home'))
    tokens = set_session_vars(session_key=route, session_id=session_id,
                              profile=profile if profile_from_session_key(route) == profile else '')
    try:
        bind_turn_workspace(policy, session_id)
        yield session_id
    finally:
        clear_session_vars(tokens)


def _run_worker_turns(agent, frame, history):
    context = json.loads(frame['policy'].get('kanban_json') or 'null')
    if context is None:
        from gateway.session_display import worker_display_kwargs
        author = frame.get('turn_author')
        with _worker_workspace(frame) as task_id:
            return agent.run_conversation(frame['text'], conversation_history=history, **worker_display_kwargs(),
                                          **({'task_id': task_id} if task_id else {}),
                                          **({'turn_author': author} if author is not None else {}))
    from hermes_cli.turn_exit import credential_failure_flags, turn_exit_code
    code, last_output, steer = 1, '', None
    try:
        result = _run_task_turns(agent, frame, history, context)
        code = turn_exit_code(result, kanban_worker=True)
        if isinstance(result, dict):
            # Redact before the tail cut: a cut through a PEM header or a token prefix
            # leaves a body the redactor no longer recognises.
            from hermes_cli import kanban_db as kb
            last_output = kb.redact_review_value(str(result.get('final_response') or ''))[-500:]
            # A steer the closed claim kept from running (``_run_card_turn``) is named on the attempt's
            # own record as well as returned on the result; nothing runs it.
            steer = kb.redact_review_value(str(result.get('pending_steer') or '').strip()) or None
        return result
    except Exception as exc:
        code = turn_exit_code(None, kanban_worker=True, **credential_failure_flags(exc))
        raise
    finally:
        _record_worker_result(context, code, last_output, steer)


def record_start_failure(frame, exc):
    """The worker died before any turn ran (agent construction resolves credentials): book the
    one-shot CLI's credential exit (75 quota wall / 78 re-login / 1) instead of a bare crash."""
    context = json.loads(frame['policy'].get('kanban_json') or 'null')
    if context is None:
        return
    from hermes_cli.turn_exit import credential_failure_flags, turn_exit_code
    _record_worker_result(context, turn_exit_code(None, kanban_worker=True, **credential_failure_flags(exc)), '')


def _record_worker_result(context, code, last_output, pending_steer=None):
    _TURNS_DONE.set()
    import os
    from hermes_cli.kanban_db_connect import connect_closing
    from hermes_cli import kanban_db as kb
    with connect_closing(Path(context['db'])) as conn, kb.write_txn(conn):
        if _bound_worker_matches(conn, context):
            # Closing a run clears its claim/PID and replaces metadata; keep the
            # result in the immutable attempt event stream instead.
            kb._append_event(conn, context['task_id'], 'worker_result',
                {'pid': os.getpid(), 'claim_lock': context['claim_lock'], 'exit_code': code,
                 'last_output': last_output, **({'pending_steer': pending_steer} if pending_steer else {})},
                run_id=context['run_id'])


def record_worker_loss(policy, reason, *, pid=None, bound=False):
    """Append a run-scoped ``worker_lost`` event for this attempt to the card's board.

    Dropped when the card has moved past the run (it says nothing about the current attempt).
    Never raises: the caller's own loss handling must not depend on the board write.
    """
    try:
        context = json.loads(policy.kanban_json or 'null')
        if not context:
            return
        from hermes_cli.kanban_db_connect import connect_closing
        from hermes_cli import kanban_db as kb
        run_id = int(context['run_id'])
        with connect_closing(Path(context['db'])) as conn, kb.write_txn(conn):
            row = conn.execute('SELECT status, current_run_id FROM tasks WHERE id=?',
                               (context['task_id'],)).fetchone()
            if row is None or row[0] != 'running' or row[1] != run_id:
                return
            kb._append_event(conn, context['task_id'], 'worker_lost',
                             {'reason': str(reason)[:200], 'claim_lock': context['claim_lock'],
                              'run_id': run_id, 'pid': pid, 'bound': bool(bound)},
                             run_id=run_id)
    except Exception:
        import logging
        logging.getLogger(__name__).exception('kanban worker_lost record failed')


def _bound_worker_matches(conn, context):
    import os
    row = conn.execute("SELECT payload FROM task_events WHERE task_id=? AND run_id=? AND kind='worker_bound' ORDER BY id DESC LIMIT 1",
        (context['task_id'], context['run_id'])).fetchone()
    bound = json.loads(row[0]) if row else {}
    return (bound.get('pid'), bound.get('claim_lock')) == (os.getpid(), context['claim_lock'])


def _bound_claim_is_live(context):
    """Retry proof for a managed worker: the frame's exact run/claim lease is live and unexpired,
    and THIS interpreter is the one ``bind_worker_context`` bound to it. The run's worker_pid is
    the dispatcher's spawned submitter here, so pid identity comes from ``worker_bound`` instead."""
    from agent.kanban_turn_recovery import worker_claim_is_live
    if not worker_claim_is_live(task_id=context['task_id'], db_path=context['db'], run_id=str(context['run_id']),
                                claim_lock=context['claim_lock'], verify_pid=False):
        return False
    try:
        with closing(sqlite3.connect(Path(context['db']).resolve().as_uri() + '?mode=ro', uri=True)) as conn:
            return _bound_worker_matches(conn, context)
    except sqlite3.Error:
        return False


def worker_result(path, params):
    """Read only the dispatcher's exact attempt; never infer success from admission settlement."""
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True)) as conn:
        row = conn.execute("SELECT payload FROM task_events WHERE run_id=? AND task_id=? AND kind='worker_result' ORDER BY id DESC LIMIT 1",
            (params['run_id'], params['task_id'])).fetchone()
        result = json.loads(row[0]) if row else {}
        return result if result.get('claim_lock') == params['claim_lock'] else {}


def worker_exit_code(path, params):
    return worker_result(path, params).get('exit_code', 1)


# Who wrote a card attempt's prompts: the dispatcher, never the operator, so memory providers do not
# file "work kanban task t_..." and the worker's progress notes as the human's own turns (#137406).
# Not a ``bot:<profile>`` id: a Bot Mode profile named ``kanban`` would share its memory key.
KANBAN_TURN_AUTHOR = {'id': 'kanban:dispatcher', 'name': 'Kanban dispatcher', 'is_bot': True}


def _stored_conversation(agent):
    """The agent's stored conversation: read through its storage interface handle when it holds one on
    its own store, else from its store (a managed worker's client store)."""
    from agent.agent_init_session import agent_interface
    store = agent_interface(agent)
    if store is None:
        return agent._session_db.get_messages_as_conversation(agent.session_id)
    return [message.as_openai_message() for message in store.messages.read_conversation(agent.session_id)]


def _holds_steer(result):
    """True when *result* hands back a /steer; after ``_run_card_turn`` the claim closed under it."""
    return isinstance(result, dict) and bool(str(result.get('pending_steer') or '').strip())


def _run_card_turn(agent, context, prompt, history, **author):
    """One card turn, then each /steer it handed back (``pending_steer``) as the next turn on this
    task, as the person's literal text, while this frame's bound claim is live. Taken off the result
    before its turn runs, so a turn that raises never delivers it twice. With the claim gone the
    steer stays on the returned result: never run under an unprovable claim, never overwritten."""
    result = agent.run_conversation(prompt, conversation_history=history, **author)
    while _holds_steer(result):
        if not _bound_claim_is_live(context):
            return result
        steer = str(result.pop('pending_steer')).strip()
        result = agent.run_conversation(steer, conversation_history=result.get('messages') or _stored_conversation(agent))
    return result


def _run_task_turns(agent, frame, history, context):
    from agent.skill_commands import build_preloaded_skills_prompt
    skills, loaded, missing = build_preloaded_skills_prompt(context['skills'], task_id=agent.session_id)
    if missing and not loaded:
        raise ValueError('kanban_skills_unavailable')
    prompt = '\n\n'.join(p for p in (skills, context['context'], frame['text']) if p)
    result = _run_card_turn(agent, context, prompt, history, turn_author=KANBAN_TURN_AUTHOR)

    def recover(nudge):
        nonlocal result
        prior = result.get('messages') if isinstance(result, dict) else None
        result = _run_card_turn(agent, context, nudge, prior or _stored_conversation(agent),
                                turn_author=KANBAN_TURN_AUTHOR)
    # Same in-place retry as the one-shot CLI worker (agent/kanban_turn_recovery.py), but the
    # carrier is this frame's bound claim, never the owner process's environment.
    from agent.kanban_turn_recovery import recover_failed_kanban_turns
    # A held steer means the claim was not live: no recovery or goal turn may run under it, and
    # none may replace the result that carries the steer to the receipt and the worker record.
    recover_failed_kanban_turns(recover, lambda: None if _holds_steer(result) else result,
                                task_id=context['task_id'], claim_check=lambda: _bound_claim_is_live(context))
    from hermes_cli.turn_exit import turn_exit_code
    # Only a settled turn may continue the goal loop: an exhausted or denied recovery reaches
    # the honest exit path without re-entering the model under an unprovable claim.
    if _holds_steer(result) or not context['goal_mode'] or turn_exit_code(result, kanban_worker=True) != 0:
        return result
    from hermes_cli.goals import DEFAULT_MAX_TURNS, run_kanban_goal_loop
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect_closing
    def status():
        if _holds_steer(result):  # a goal turn's claim closed under its steer: stop before another turn
            return 'claim_closed'
        with connect_closing() as conn:
            return kb.goal_run_status(conn, context['task_id'], context['run_id'])
    def block(reason):
        with connect_closing() as conn:
            kb.block_task(conn, context['task_id'], reason=reason, expected_run_id=context['run_id'])
    def turn(prompt):
        nonlocal result
        result = _run_card_turn(agent, context, prompt, _stored_conversation(agent), turn_author=KANBAN_TURN_AUTHOR)
        return result.get('final_response', '')
    run_kanban_goal_loop(task_id=context['task_id'], goal_text=context['goal_text'], run_turn=turn,
        task_status_fn=status, block_fn=block, max_turns=context['goal_max_turns'] or DEFAULT_MAX_TURNS,
        first_response=result.get('final_response', ''))
    return result

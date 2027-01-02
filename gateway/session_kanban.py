"""Trusted dispatcher claims enter the ordinary owner's durable admission queue."""
import asyncio
import contextlib
from contextlib import closing
from dataclasses import asdict, replace
import threading
import json
import logging
import math
import time
from pathlib import Path
import sqlite3

from persistence.core.errors import AuthorityRefusal


def _blocked_predecessor(conn, task):
    # Never scan past an intervening completion, failure, or reassignment.
    from hermes_cli import kanban_db as kb
    row = conn.execute(
        'SELECT id, outcome, profile, step_key, metadata FROM task_runs '
        'WHERE task_id=? AND id<? ORDER BY id DESC LIMIT 1', (task.id, task.current_run_id)).fetchone()
    if (row and row['outcome'] == 'blocked' and row['profile'] == task.assignee
            and row['step_key'] == task.current_step_key):
        sid = kb._json_dict(row['metadata']).get('worker_session_id')
        if sid and kb._latest_event(conn, task.id, 'blocked', row['id']):
            return row['id'], sid
    return None


def _prior_binding(store, owner, context):
    # The board is shared. Only consider the current principal's own preceding
    # attempt on this card. An id in run metadata alone never selects a transcript.
    from persistence.authority.bindings import local_session_id
    run_id, stamp = context['blocked_predecessor']
    request = 'kanban:' + json.dumps([context['board'], context['task_id'], run_id], separators=(',', ':'))
    sid = local_session_id(owner.profile_id, owner.principal_id, request)
    if not store.sessions.get(sid):
        return None
    prior = store.bindings.restorable(store.bindings.receipt(sid))
    if stamp not in prior.lineage or prior.policy.get('source') != 'kanban':
        return None
    original = json.loads(prior.policy['kanban_json'])
    if any(context[k] != original.get(k) for k in ('board', 'db', 'task_id', 'profile', 'tenant', 'workspace')):
        return None
    target = store.sessions.get(prior.current_target)
    if target is None or target.archived:
        return None
    return prior


def blocked_attempts(authority, ref, policy):
    """Seed the next worker's first turn. Keep its claim, policy and writable session independent."""
    from gateway.session_persistence import authority_persistence
    from persistence.conversation.messages import ConversationRequest
    from persistence.core.errors import PersistenceError

    context = json.loads(policy.kanban_json)
    if not context.get('blocked_predecessor'):
        return
    store = authority_persistence(authority)
    try:
        owner = store.bindings.receipt(ref.session_id)
        # Each worker persists only its own messages. Keep earlier blocked
        # attempts in order, but never follow an id forward or across a gap.
        while context.get('blocked_predecessor') and context['blocked_predecessor'][0] < context['run_id']:
            prior = _prior_binding(store, owner, context)
            if prior is None:
                break
            rows = store.messages.read_conversation(prior.current_target, ConversationRequest(repair_alternation=True))
            if not rows:
                return
            yield [msg.as_openai_message() for msg in rows if msg.role != 'session_meta']
            context = json.loads(prior.policy['kanban_json'])
    except PersistenceError:
        # An expired or deleted predecessor must not strand the new claim.
        return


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
            predecessor = _blocked_predecessor(conn, task)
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
    if predecessor:
        context['blocked_predecessor'] = predecessor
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
    if saved is not None:
        policy = restore_policy(saved.policy)
        context = json.loads(policy.kanban_json or '{}')
        if (not connection.native_owner or set(params) not in ({'board', 'task_id', 'run_id', 'claim_lock'}, {'board', 'task_id', 'run_id', 'claim_lock', 'db'})
                or any(params[k] != context.get(k) for k in params)):
            raise AuthorityRefusal('permission_denied')
        from gateway.session_local_recovery import restore_local_session
        ref = restore_local_session(authority, sid)
    else:
        policy, private = build_kanban_policy(connection, params, _load_gateway_config())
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


def _credential_failure_meta(exc):
    """Structured ``(failure_reason, failure_resets_at)`` for a rate-limited credential ``AuthError``."""
    from hermes_cli.auth import AuthError, is_rate_limited_auth_error
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, AuthError) and is_rate_limited_auth_error(exc):
            retry_after = getattr(exc, 'retry_after', None)
            resets_at = (
                time.time() + float(retry_after)
                if isinstance(retry_after, (int, float)) and not isinstance(retry_after, bool)
                and math.isfinite(retry_after) and retry_after > 0 else None
            )
            return 'rate_limit', resets_at
        exc = exc.__cause__ or exc.__context__
    return None, None


def _pool_deadline(pool, model, endpoint):
    """``(deadline, is_local)`` for an attached pool, or None when it has no future deadline."""
    if pool is None or not model or not endpoint:
        return None
    try:
        first, local = pool.next_available_deadline(model=model, endpoint_url=endpoint)
    except (AttributeError, TypeError, ValueError, OverflowError, RuntimeError, OSError):
        # Never log credential data from a pool adapter.
        logging.getLogger(__name__).warning('Kanban: pool reset unavailable; keeping worker estimate')
        return None
    if first is None or not math.isfinite(first):
        return None
    return first, bool(local)


def _primary_recovery(agent):
    """``(deadline, is_local, available_now)`` for the route a fallback turn restores, or None."""
    rt = getattr(agent, '_primary_runtime', None) or {}
    provider = str(rt.get('provider') or '').strip().lower()
    base_url = str(rt.get('base_url') or '')
    model = str(rt.get('model') or '').strip()
    if rt.get('explicit_credential') or not provider or not base_url or not model:
        return None
    try:
        from agent.custom_entry_pool import load_runtime_pool, snapshot_pool_matches
        pool = load_runtime_pool(provider, base_url, rt.get('requested_provider'), rt)
        if pool is None or not snapshot_pool_matches(pool, rt):
            return None
        deadline = _pool_deadline(pool, model, base_url)
        if deadline is not None:
            return deadline[0], deadline[1], False
        # No future deadline and no serving entry (fail closed) is different from "can serve now":
        # an available primary keeps the retry short instead of waiting out the fallback's window.
        return (None, False, True) if pool.has_available_now(model=model, endpoint_url=base_url) else None
    except (AttributeError, TypeError, ValueError, OverflowError, RuntimeError, OSError):
        logging.getLogger(__name__).warning('Kanban: primary route recovery unavailable')
        return None


def _quota_reset(agent, provider, model, last_reset):
    """``(reset_epoch_or_None, cleared)`` for a rate-limited worker's report.

    The failed credential need not be the first one back in rotation. A fallback turn also weighs
    the primary route it restores, so a later fallback window never holds a card whose primary
    reopens sooner; ``cleared`` says an earlier local retry timer beat every dated reset, so the
    receipt must stay undated and its text must not re-assert a window."""
    from agent.custom_entry_pool import pool_matches_runtime
    now = time.time()
    candidates = []
    if last_reset is not None and math.isfinite(last_reset) and last_reset > now:
        candidates.append((last_reset, False))
    pool = getattr(agent, '_credential_pool', None)
    endpoint = getattr(agent, 'base_url', None)
    fallback = bool(getattr(agent, '_fallback_activated', False))
    # The attached pool serves the fallback route, which the card leaves on its next dispatch:
    # only the route it returns to (the primary snapshot) may date the wait.
    if pool is not None and model and endpoint and not fallback:
        try:
            requested = getattr(agent, 'requested_provider', None)
            attached = pool_matches_runtime(pool, provider, requested, base_url=endpoint)
        except (AttributeError, TypeError, ValueError, OverflowError, RuntimeError, OSError):
            attached = False
        if attached and (deadline := _pool_deadline(pool, model, endpoint)) is not None:
            candidates.append(deadline)
    if fallback and (primary := _primary_recovery(agent)) is not None:
        if primary[2]:
            return None, True
        candidates.append((primary[0], primary[1]))
    if not candidates:
        return last_reset, False
    first, local = min(candidates)
    if first <= now:
        return last_reset, False
    # A local retry timer is not a provider reset: leave the card undated for the short backoff.
    return (None, True) if local else (first, False)


def _run_worker_turns(agent, frame, history):
    context = json.loads(frame['policy'].get('kanban_json') or 'null')
    if context is None:
        from agent.reply_quote import with_reply_context
        from gateway.reply_delivery import managed_reply_kwargs
        from gateway.session_display import worker_display_kwargs
        display = {**worker_display_kwargs(), **managed_reply_kwargs(frame)}
        author = frame.get('turn_author')
        # HADESK-838: frame the quote for the model only; the managed worker's row keeps frame['text'].
        model_text = with_reply_context(
            frame['text'], (display.get('persist_user_display_metadata') or {}).get('reply_to'))
        # Only a model input the quote actually framed needs the clean persist twin: a plain worker
        # call keeps exactly the kwargs it had before the quote support existed.
        persist = {'persist_user_message': frame['text']} if model_text != frame['text'] else {}
        with _worker_workspace(frame) as task_id:
            return agent.run_conversation(model_text, conversation_history=history,
                                          **persist, **display,
                                          **({'task_id': task_id} if task_id else {}),
                                          **({'turn_author': author} if author is not None else {}))
    from hermes_cli.turn_exit import credential_failure_flags, turn_exit_code
    code, last_output, steer = 1, '', None
    failure_reason, failure_resets_at = None, None
    provider = getattr(agent, 'provider', None)
    model = getattr(agent, 'model', None)
    try:
        result = _run_task_turns(agent, frame, history, context)
        code = turn_exit_code(result, kanban_worker=True)
        provider = getattr(agent, 'provider', None) or provider
        model = getattr(agent, 'model', None) or model
        if isinstance(result, dict):
            # Redact before the tail cut: a cut through a PEM header or a token prefix
            # leaves a body the redactor no longer recognises.
            from hermes_cli import kanban_db as kb
            last_output = kb.redact_review_value(str(result.get('final_response') or ''))[-500:]
            # A steer the closed claim kept from running (``_run_card_turn``) is named on the attempt's
            # own record as well as returned on the result; nothing runs it.
            steer = kb.redact_review_value(str(result.get('pending_steer') or '').strip()) or None
            raw_reason = result.get('failure_reason')
            if isinstance(raw_reason, str) and raw_reason.strip():
                failure_reason = raw_reason.strip()
            raw_resets = result.get('failure_resets_at')
            if isinstance(raw_resets, (int, float)) and not isinstance(raw_resets, bool):
                failure_resets_at = float(raw_resets)
        return result
    except Exception as exc:
        flags = credential_failure_flags(exc)
        code = turn_exit_code(None, kanban_worker=True, **flags)
        if flags.get('credentials_rate_limited'):
            failure_reason, failure_resets_at = _credential_failure_meta(exc)
        raise
    finally:
        cleared = False
        if failure_reason in ('rate_limit', 'upstream_rate_limit', 'billing'):
            from hermes_cli.kanban_db import KANBAN_RATE_LIMIT_EXIT_CODE
            if code == KANBAN_RATE_LIMIT_EXIT_CODE:
                failure_resets_at, cleared = _quota_reset(agent, provider, model, failure_resets_at)
        _record_worker_result(
            context, code, last_output, steer,
            failure_reason=failure_reason, failure_resets_at=failure_resets_at,
            failure_resets_at_cleared=cleared, provider=provider, model=model,
        )


def record_start_failure(frame, exc):
    """The worker died before any turn ran (agent construction resolves credentials): book the
    one-shot CLI's credential exit (75 quota wall / 78 re-login / 1) instead of a bare crash."""
    context = json.loads(frame['policy'].get('kanban_json') or 'null')
    if context is None:
        return
    from hermes_cli.turn_exit import credential_failure_flags, turn_exit_code
    flags = credential_failure_flags(exc)
    failure_reason, failure_resets_at = (
        _credential_failure_meta(exc) if flags.get('credentials_rate_limited') else (None, None)
    )
    policy = frame.get('policy') or {}
    _record_worker_result(
        context, turn_exit_code(None, kanban_worker=True, **flags), '',
        failure_reason=failure_reason, failure_resets_at=failure_resets_at,
        provider=policy.get('provider'), model=policy.get('model'),
    )


def _record_worker_result(
    context, code, last_output, pending_steer=None, *,
    failure_reason=None, failure_resets_at=None, failure_resets_at_cleared=False,
    provider=None, model=None,
):
    _TURNS_DONE.set()
    import os
    from hermes_cli.kanban_db_connect import connect_closing
    from hermes_cli import kanban_db as kb
    payload = {
        'pid': os.getpid(), 'claim_lock': context['claim_lock'], 'exit_code': code,
        'last_output': last_output,
    }
    if pending_steer:
        payload['pending_steer'] = pending_steer
    if isinstance(failure_reason, str) and failure_reason:
        payload['failure_reason'] = failure_reason
    if (isinstance(failure_resets_at, (int, float)) and not isinstance(failure_resets_at, bool)
            and math.isfinite(failure_resets_at) and failure_resets_at > 0):
        payload['failure_resets_at'] = float(failure_resets_at)
    if failure_resets_at_cleared:
        payload['failure_resets_at_cleared'] = True
    if isinstance(provider, str) and provider:
        payload['provider'] = provider
    if isinstance(model, str) and model:
        payload['model'] = model
    if isinstance(context.get('profile'), str) and context['profile']:
        payload['agent'] = context['profile']
    with connect_closing(Path(context['db'])) as conn, kb.write_txn(conn):
        if _bound_worker_matches(conn, context):
            # Closing a run clears its claim/PID and replaces metadata; keep the
            # result in the immutable attempt event stream instead.
            kb._append_event(conn, context['task_id'], 'worker_result', payload, run_id=context['run_id'])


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
        return agent._session_db.get_messages_as_conversation(agent.session_id, repair_alternation=True)
    from persistence.conversation.messages import ConversationRequest
    return [message.as_openai_message() for message in store.messages.read_conversation(
        agent.session_id, ConversationRequest(repair_alternation=True))]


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
    if not history and context.get('blocked_predecessor'):
        history = json.loads(frame['policy']['request_json']).get('blocked_history', history)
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
    from hermes_cli.goals import judge_on_agent_route
    run_kanban_goal_loop(task_id=context['task_id'], goal_text=context['goal_text'], run_turn=turn,
        task_status_fn=status, block_fn=block, max_turns=context['goal_max_turns'] or DEFAULT_MAX_TURNS,
        first_response=result.get('final_response', ''), judge_scope=lambda: judge_on_agent_route(agent))
    return result

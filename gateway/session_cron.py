"""Trusted cron producer and owner execution of the existing scheduler contract.

Public callers name a persisted job, never supply agent policy or arbitrary jobs.
The ordinary admission ledger owns execution; the scheduler owns final delivery.
"""
import asyncio
from contextvars import ContextVar
from dataclasses import asdict, replace
import json
import logging
import os
from pathlib import Path
import sqlite3
import threading

from gateway.session_contract import SessionActor, SessionRef
from gateway.session_persistence import authority_persistence
from persistence.authority.bindings import cron_request_id
from persistence.authority.vocabulary import CRON_PRINCIPAL_ID
from persistence.core.errors import STORE_FAILURES, AuthorityRefusal

logger = logging.getLogger(__name__)
_execution: ContextVar[tuple | None] = ContextVar('cron_owner_execution', default=None)
_owners = {}


def bind_owner(authority):
    home = authority_persistence(authority).scope.profile_dir
    _owners[home] = (os.getpid(), authority, asyncio.get_running_loop())


def unbind_owner(authority):
    home = authority_persistence(authority).scope.profile_dir
    bound = _owners.get(home)
    if bound is not None and bound[1] is authority:
        del _owners[home]


def owner_for_home(home):
    bound = _owners.get(Path(home).resolve())
    if bound is not None and bound[0] == os.getpid() and not bound[2].is_closed():
        return bound[1:]
    return None


async def _admit_local_delivery(authority, chat_id, text, metadata, request_id=None):
    from gateway.config import Platform
    from gateway.session_authorities import owner_scope
    from gateway.session_automation import admit_route_wake
    from gateway.session_local_recovery import local_adapter_map, restore_local_session
    from gateway.session_route_recovery import mountable, restore_routed_session
    with owner_scope(authority):
        live = authority.sessions.get(chat_id)
        if live is None and mountable(authority, chat_id):
            # A messaging conversation a reminder set from the app names (gateway/session_detached.py),
            # not mounted (a restart): it mounts off the chat, or on it when the chat names it again.
            restore_routed_session(authority, chat_id)
        elif live is None or live.source is None or live.source.platform == Platform.LOCAL:
            restore_local_session(authority, chat_id)  # a chat closed before this fire, as for completions
        source = authority.sessions[chat_id].source
        # Off the chat its app viewers take it (as a note); back on the chat (its /resume) it is that
        # conversation's own turn there.
        adapter = (local_adapter_map(authority)[Platform.LOCAL] if source.platform == Platform.LOCAL
                   else authority.runner._adapter_for_source(source))
        return await admit_route_wake(authority.runner, adapter, source, text, 'cron', metadata, request_id=request_id)


# How long a delivery waits for the owner's answer. Running out does NOT cancel the admission: it may
# still commit afterwards, so the outcome is unknown (never a refusal).
DELIVERY_ANSWER_SECONDS = 60


def deliver_to_local_chat(home, chat_id, text, *, diagnostic=False, as_bot=False, request_id=None, refused=None):
    """Admit a cron result into local chat *chat_id*'s FIFO; at the head it is written into the chat's
    history as a note, never a turn (``session_completion_notes``); *as_bot* writes it as the profile's
    own (``assistant``) message, never a turn even when the note would otherwise wake one. A local chat
    has no push transport (``LocalSessionAdapter.send`` only acknowledges a turn's own output), so only
    the owner in this process can deliver. Called off the owner loop; None once admitted, else the error.
    *request_id*: the producer's own stable id (``route_wake_identity``), so a retry of an admission that
    landed but was not confirmed replays it rather than queueing the text twice. *refused()* is called
    when the error is definitive (nothing was or will be admitted: no owner, an unknown chat, a
    refusal, no committed route); an error without that call (the owner's answer timed out) may still
    be followed by the admission landing."""
    owner = owner_for_home(home)
    if owner is None:
        if refused is not None:
            refused()
        return f"local chat {chat_id}: no gateway in this process owns its session"
    authority, loop = owner
    metadata = {**({'notification_category': 'diagnostic'} if diagnostic else {}),
                **({'completion_posts_as_bot': True} if as_bot else {})}
    future = asyncio.run_coroutine_threadsafe(_admit_local_delivery(authority, chat_id, text, metadata, request_id),
                                              loop)
    if request_id is not None:
        _track_attempt(request_id, future, loop)
    try:
        admitted = future.result(timeout=DELIVERY_ANSWER_SECONDS)
    except (AuthorityRefusal, KeyError) as exc:  # unknown chat, refused admission
        if refused is not None:
            refused()
        return f"local chat {chat_id}: delivery not confirmed: {exc!r}"
    except TimeoutError as exc:  # a stalled owner: the admission may still land
        return f"local chat {chat_id}: delivery not confirmed: {exc!r}"
    if not admitted:
        if refused is not None:
            refused()
        return f"local chat {chat_id}: delivery refused: the chat has no committed route"
    return None


# Every delivery attempt under a producer's request id whose admission coroutine is still running on its
# owner's loop, in this process (only the owner's process can submit one). An answer that timed out leaves
# its attempt here until the coroutine finishes: until then its admission may still commit.
_attempts = {}
_attempts_lock = threading.Lock()


def _track_attempt(request_id, future, loop):
    entry = (future, loop)
    with _attempts_lock:
        _attempts.setdefault(request_id, []).append(entry)

    def done(_future):
        with _attempts_lock:
            left = [e for e in _attempts.get(request_id, ()) if e is not entry]
            if left:
                _attempts[request_id] = left
            else:
                _attempts.pop(request_id, None)
    future.add_done_callback(done)


def _attempt_may_commit(request_id):
    """Whether an attempt under *request_id* is still running on a live owner loop (its admission may
    still commit). One whose loop has closed never will."""
    with _attempts_lock:
        return any(not future.done() and not loop.is_closed() for future, loop in _attempts.get(request_id, ()))


class Deferred(str):
    """A refusal whose post stays held where it is until an outcome is known, without holding back other
    posts (``awareness.posts.flush``)."""

    deferred = True


def _admitted_on(store, chat_id, request_id):
    """Whether the admission ledger holds *request_id* (``route_wake_identity``'s third part: the
    producer's own id) on *chat_id*'s compression lineage, in any status: admitted, so delivered."""
    for session_id in store.lineage.lineage(chat_id) or (chat_id,):
        for row in store.admissions.list(session_id=session_id, pending_only=False):
            if row.request_id == request_id:
                return True
            try:
                identity = json.loads(row.request_id)
            except (TypeError, ValueError):
                continue
            if isinstance(identity, list) and len(identity) == 3 and identity[2] == request_id:
                return True
    return False


def _still_canonical(authority, loop, store, chat_id):
    """Whether *chat_id* (a logical chat) is still the profile's canonical Bot Chat, as a fresh post
    would resolve it now (which may move an unadoptable title holder aside or mint a new chat)."""
    tip = asyncio.run_coroutine_threadsafe(_canonical_bot_chat_tip(authority), loop).result(timeout=60)
    if not tip:
        return False
    return chat_id in {tip, _bound_chat(store, tip) or tip} or chat_id in set(store.lineage.lineage(tip) or ())


async def _canonical_bot_chat_tip(authority):
    """The profile's Bot Chat tip, found by its title; minted through the Bot Chat door when there is
    none (``session_bot._create_bot_chat``: lookup and creation under the titled-create lock, so a
    chat Desktop or a delivery minted meanwhile is adopted, never doubled), born hidden as Bot Mode
    requires. A chat minted here opens the way New Agent creation opens one: its intro turn is
    admitted first, so the post queued behind it (the FIFO) lands after the bot introduced itself.
    An intro still owed (refused, or a restart between titling and admission) is admitted before the
    chat is returned, under the same stable id. '' when the door minted nothing and no chat holds the
    title."""
    from gateway.session_bot import _create_bot_chat, displaceable_bot_chat
    store = authority_persistence(authority)
    actor = _actor(authority, None)
    row = await asyncio.to_thread(store.sessions.get_by_title, 'Bot Chat')
    # A title held by a conversation no delivery can adopt (an API row, a messaging row, unkept local
    # history) is moved aside and a fresh hidden Bot Chat minted, as ``session_bot._target`` does:
    # otherwise every post would be refused by that row for good.
    displaced = None if row is None else await asyncio.to_thread(displaceable_bot_chat, authority, row, actor.subject)
    if row is None or displaced is not None:
        ref = await _create_bot_chat(authority, actor, displace=displaced, hidden=True, intro=True)
        if ref is not None:
            await _admit_owed_intro(authority, actor, ref.session_id, ref)
            return ref.session_id
        row = await asyncio.to_thread(store.sessions.get_by_title, 'Bot Chat')
        if row is None:
            return ''
    await _admit_owed_intro(authority, actor, row.session_id)
    return await asyncio.to_thread(store.lineage.tip, row.session_id) or row.session_id


def _intro_owed(store, session_id):
    """Whether *session_id* (a Bot Chat minted for an intro) still owes it: marked, and nothing but its own
    intro was ever admitted there. Once anything else opened the conversation (the owner wrote in it, a
    delivery landed) a late intro would no longer open it, so the mark is dropped instead (False)."""
    from gateway.session_intro import BOT_CHAT_INTRO_PENDING, is_intro_admission
    row = store.sessions.get(session_id)
    if row is None or not (row.model_config or {}).get(BOT_CHAT_INTRO_PENDING):
        return False
    if any(not is_intro_admission({'request_id': a.request_id})
           for a in store.admissions.list(session_id=session_id, pending_only=False)):
        store.sessions.patch_model_config(session_id, {BOT_CHAT_INTRO_PENDING: None})
        return False
    return True


async def _admit_owed_intro(authority, actor, session_id, ref=None):
    """Admit *session_id*'s owed intro under its stable request id (an exact replay of one already admitted
    returns that admission), then drop the mark. A refusal propagates: the caller posts nothing, keeps its
    text, and the next attempt admits the intro first. A chat that owes nothing (any chat minted before this
    mark, or by Desktop) is left as it is."""
    from bots.roster_probe import BOT_INTRO_PROMPT
    from gateway.session_contract import Submission
    from gateway.session_intro import BOT_CHAT_INTRO_PENDING, intro_request_id
    from functools import partial
    from gateway.session_runtime_workers import tracked_write
    store = authority_persistence(authority)
    # _intro_owed may drop the mark: a tracked write, as the mark's own write (session_bot._title_bot_chat).
    if not await tracked_write(authority, partial(_intro_owed, store, session_id)):
        return
    if ref is None:
        ref = await _owed_intro_target(authority, actor, session_id)
    await authority.submit(actor, Submission(request_id=intro_request_id(session_id), ref=ref,
                                             payload={'text': BOT_INTRO_PROMPT}, intent='queue'))
    await tracked_write(authority, partial(store.sessions.patch_model_config, session_id, {BOT_CHAT_INTRO_PENDING: None}))


def _bound_chat(store, session_id):
    """The chat whose receipt binds *session_id* (``resolve_local_target``'s read, in a worker), with its
    lineage refusal; None for a row with no local binding."""
    row = store.sessions.get(session_id)
    if row is None:
        raise AuthorityRefusal('not_found')
    marks = store.bindings.binding_marks(row.chat_id or session_id, lineage_of=session_id if row.chat_id else None)
    if not (marks.policy or marks.legacy):
        return None
    if row.chat_id and marks.lineage_owner != row.chat_id:
        raise AuthorityRefusal('storage_unavailable')
    return row.chat_id or session_id


async def _owed_intro_target(authority, actor, session_id):
    """The ref an existing chat's owed intro is admitted on (one found by its title after a refused intro
    or a restart), restored as the async owner paths restore a receipt: the compression catch-up commits
    in a tracked worker (``adopt_before_restore``) and receipt preparation runs in a worker. Publication
    and authorization stay on the owner loop, where route repair can still consult storage."""
    from gateway.session_local_adoption import adopt_before_restore
    from gateway.session_local_recovery import prepare_local_session, publish_local_session
    chat_id = await asyncio.to_thread(_bound_chat, authority_persistence(authority), session_id)
    if chat_id is None:  # unbound history: adoption stays resolve_local_target's (a chat minted for an intro is bound)
        from gateway.session_local_migration import resolve_local_target
        return resolve_local_target(authority, actor, session_id)
    await adopt_before_restore(authority, chat_id)
    # catch_up=False: the catch-up just committed; one landing since refuses, and the next attempt retries.
    prepared = await asyncio.to_thread(prepare_local_session, authority, chat_id, catch_up=False)
    ref = publish_local_session(authority, chat_id, prepared)
    authority.authorize(actor, ref, 'session:read')
    return ref


def post_to_bot_chat(home, text, request_id=None, before_post=None, *, target=None, pin=None, unpin=None,
                     release=None):
    """Post *text* as the profile's own message into its canonical Bot Chat, created on first need:
    ``(error, chat_id)``, error None once admitted; *chat_id* is the chat's live tip (what the producer
    marks and indexes), while the text is queued on the logical chat its receipt binds. A note at the FIFO head, never a turn
    (``deliver_to_local_chat``'s *as_bot*). Only the owner in this process can do it.
    *before_post(chat_id)* runs once the chat is known and before the text is admitted; when it
    raises nothing is posted (the producer's own mark on the chat precedes the message).

    *target* / *pin* / *unpin*: the post's durable logical chat. The admission's identity is its route's,
    and an unanswered admission is not cancelled (it may still commit later), so a post whose outcome is
    unknown must be retried on the SAME chat: the canonical title moved meanwhile would otherwise take
    the retry as a second message. *target* (the chat a previous attempt was bound to) is therefore
    sticky while that chat exists, whatever it is titled now (compression followed to its tip); a
    deleted one is resolved afresh. Immediately before submitting, *pin(chat)* binds the post:
    ``'acquired'`` (this attempt newly bound it, and nobody shares it yet), ``'shared'`` (it already
    was bound to that chat: inherited, or a concurrent attempt's; this voids any release by its
    acquirer) or falsy (bound elsewhere: nothing is posted). A raise posts nothing. Only an attempt that
    acquired the binding releases it, through *unpin(chat)*, on its OWN definitive refusal (nothing was
    or will be admitted); a binding it inherited or shares is never released, since an earlier
    attempt's outcome there may still be unknown. Failures before submitting never bind.

    An inherited binding refused definitively by a chat that is no longer the canonical Bot Chat (handed
    off to a messaging platform, say) is settled from what is known: admitted there under *request_id*
    (the admission ledger) is delivered; otherwise, once no attempt there can still commit, *release(chat)*
    lets go of it and the post goes to the canonical Bot Chat as a fresh post. While an earlier attempt
    there may still commit, the refusal is ``Deferred``: the post stays bound, and it holds back nothing else."""
    owner = owner_for_home(home)
    if owner is None:
        return 'no gateway in this process owns the Bot Chat', ''
    authority, loop = owner
    store = authority_persistence(authority)
    try:
        sticky = bool(target) and store.sessions.get(target) is not None
        if sticky:
            chat_id = str(store.lineage.tip(target) or target)
        else:
            chat_id = asyncio.run_coroutine_threadsafe(_canonical_bot_chat_tip(authority), loop).result(timeout=60)
            # The tip is the physical transcript: once the chat compressed, a continuation with no creation
            # receipt of its own. Delivery restores and queues on the chat that receipt binds (as
            # ``resolve_local_target`` maps a physical id), read here, off the owner loop. Unbound history
            # keeps the tip, as before.
            target = chat_id and (_bound_chat(store, chat_id) or chat_id)
    except (AuthorityRefusal, TimeoutError, sqlite3.Error, OSError, *STORE_FAILURES) as exc:
        # A refusal, a stalled owner or a failing store: nothing posted, the caller keeps the text to retry.
        return f'the Bot Chat could not be opened: {exc!r}', ''
    if not chat_id:
        return 'the Bot Chat could not be created', ''
    if before_post is not None:
        try:
            before_post(chat_id)
        except Exception as exc:  # health: allow BLE001 -- not posted; the caller keeps the text to post again
            return f'the Bot Chat could not be prepared: {exc!r}', chat_id
    binding = 'shared'
    if pin is not None:
        try:
            binding = pin(target)
        except Exception as exc:  # health: allow BLE001 -- not posted; the caller keeps the text to post again
            return f'the Bot Chat could not be bound: {exc!r}', chat_id
        if not binding:
            return 'the post is bound to another chat by a concurrent attempt', chat_id
    refusals = []
    try:
        error = deliver_to_local_chat(home, target, text, as_bot=True, request_id=request_id,
                                      refused=lambda: refusals.append(True))
    except (sqlite3.Error, OSError, *STORE_FAILURES) as exc:  # not confirmed: retried under the same request id
        return f'the Bot Chat post was not confirmed: {exc!r}', chat_id
    if error is not None and refusals and binding == 'acquired' and unpin is not None:
        try:
            unpin(target)
        except Exception:  # health: allow BLE001 -- still bound: the retry goes to the same chat, which is safe
            logger.debug('awareness post: unbinding a refused chat failed', exc_info=True)
    if error is not None and refusals and binding == 'shared' and sticky and request_id and release is not None:
        return _settle_inherited(home, text, request_id, before_post, error, target, chat_id, pin, unpin, release)
    return error, chat_id


def _settle_inherited(home, text, request_id, before_post, error, target, chat_id, pin, unpin, release):
    """``post_to_bot_chat``'s settlement of an inherited binding its chat refused definitively."""
    owner = owner_for_home(home)
    if owner is None:
        return error, chat_id
    authority, loop = owner
    store = authority_persistence(authority)
    try:
        # Running attempts first: once none can commit, the ledger read after it is the final answer.
        if _attempt_may_commit(request_id):
            return Deferred(error), chat_id
        if _admitted_on(store, target, request_id):
            return None, chat_id  # an earlier attempt's admission landed there: delivered
        if _still_canonical(authority, loop, store, target):
            return error, chat_id  # the chat that takes posts refused: the post waits there, as before
        released = release(target)
    except (AuthorityRefusal, TimeoutError, sqlite3.Error, OSError, *STORE_FAILURES) as exc:
        return Deferred(f'{error}; its earlier outcome could not be checked: {exc!r}'), chat_id
    except Exception as exc:  # health: allow BLE001 -- unknown outcome: the post stays bound, holding nothing back
        return Deferred(f'{error}; its binding could not be released: {exc!r}'), chat_id
    if not released:
        return Deferred(f'{error}; another attempt moved its binding'), chat_id
    return post_to_bot_chat(home, text, request_id, before_post, pin=pin, unpin=unpin)


def current_execution():
    return _execution.get()


def bind_execution(authority, session_id, job_id, execution_id):
    """Bind this context's cron admission ``(authority, session_id, job_id, execution_id)``, the
    layout ``current_execution()`` readers index; returns the ``ContextVar`` reset token."""
    return _execution.set((authority, session_id, job_id, execution_id))


def _actor(authority, actor):
    if actor is None:
        return SessionActor(CRON_PRINCIPAL_ID, authority.profile_id,
                         frozenset({'session:create', 'session:submit', 'session:read', 'session:control'}), 'cron-ticker')
    if actor.profile_id != authority.profile_id:
        raise AuthorityRefusal('profile_mismatch')
    if not {'session:create', 'session:submit', 'session:control'} <= actor.capabilities:
        raise AuthorityRefusal('permission_denied')
    # Cron fires belong to the profile scheduler, not the transport that observes
    # them. The same execution ID from ticker and CLI must dedupe together.
    return SessionActor(CRON_PRINCIPAL_ID, authority.profile_id, actor.capabilities, actor.transport_id)


def _create(authority, actor, params):
    from cron.jobs import get_job
    from persistence.authority.bindings import local_session_id
    from gateway.session_local_recovery import restore_local_session
    from gateway.session_policy import build_policy, bind_launch_key
    from gateway.run import _load_gateway_config
    from cron.scheduler import _load_cron_job_config
    from gateway.config import Platform
    from gateway.session import SessionSource, SessionEntry
    from gateway.session_lifecycle import _now

    if set(params) != {'job_id', 'request_id', 'extra_prompt'}:
        raise AuthorityRefusal('invalid_params')
    jid, request_id, extra = params['job_id'], params['request_id'], params['extra_prompt']
    if (not isinstance(jid, str) or not jid or not isinstance(request_id, str)
            or not request_id or len(request_id) > 256 or (extra is not None and not isinstance(extra, str))):
        raise AuthorityRefusal('invalid_params')
    execution_id, request_id = request_id, cron_request_id(jid, request_id)
    sid = local_session_id(authority.profile_id, actor.subject, request_id)
    if authority_persistence(authority).sessions.get(sid) is not None:
        return restore_local_session(authority, sid), request_id
    if ':' in execution_id:
        # Fresh admissions only: ``cron:<job>:<execution>`` then splits at its one ``:`` after the
        # job. Ledger ids are hex, so only a hand-made id has one; an identity admitted before this
        # guard keeps its exact retry above, and run history files it by its stored policy.
        raise AuthorityRefusal('invalid_params')
    job = get_job(jid)
    if job is None or job.get('no_agent'):
        raise AuthorityRefusal('not_found')
    config = _load_gateway_config()
    private = {}
    launch = {'source': 'cli', 'request_id': request_id, 'toolsets': []}
    if job.get('workdir'):
        launch['cwd'] = job['workdir']
    policy = build_policy(launch, config, private_secrets=private)
    policy = replace(policy, source='cron', platform='cron', model=_load_cron_job_config(job, jid, job.get('name') or jid).model,
                     request_json=json.dumps({'cron_job': job, 'extra_prompt': extra, 'request_id': request_id}))
    policy = bind_launch_key(authority, sid, policy, None, config_secrets=private)
    from gateway.session_local_recovery import local_source
    source = local_source(authority, sid, actor.subject)
    route = authority.runner.session_store._generate_session_key(source)
    now = _now()
    entry = SessionEntry(route, sid, now, now, origin=source, platform=Platform.LOCAL)
    # The staged creation receipt: ``operation('submit')`` commits it off the owner loop.
    return {'profile_id': authority.profile_id, 'principal_id': actor.subject, 'request_id': request_id,
            'session_id': sid, 'route': route, 'entry': entry.to_dict(), 'policy': asdict(policy)}, request_id


# What a message typed into a scheduled job's session settles with (see ``execute``); its text is
# ``gateway.errors.cron_session_read_only``, rendered in the owning profile's language.
CRON_SESSION_READ_ONLY_SURFACE = {'layer': 'gateway', 'code': 'cron_session_read_only', 'retryable': False}

# Run-side verdicts run_job stamps on the job dict for the firing scheduler's bookkeeping tail
# (cron/quota_hold.py parks past a closed usage window; cron/unreachable_retry.py re-runs a
# never-reached model or a turn the locked store stopped before any tool ran). They cross the
# authority boundary inside the cron result.
RUN_JOB_FLAGS = ('_model_unreachable', '_session_storage_busy', '_quota_hold_seconds')


async def operation(authority, name, params, actor=None):
    actor = _actor(authority, actor)
    from gateway.session_authorities import require_serving
    require_serving(authority)  # released ownership: nothing here is ours to touch
    # Only new work is fenced by a drain. ``recover``/``status``/``cancel`` observe or stop work
    # already admitted, which the drain is waiting for: refusing them makes the firer give up
    # (CronExecutionUnknown pauses the job) on every restart that overlaps a cron run.
    if name == 'recover':
        from persistence.authority.bindings import local_session_id
        if (set(params) != {'job_id', 'request_id', 'extra_prompt'}
                or any(not isinstance(params[k], str) or not params[k] for k in ('job_id', 'request_id'))
                or (params['extra_prompt'] is not None and not isinstance(params['extra_prompt'], str))):
            raise AuthorityRefusal('invalid_params')
        request_id = cron_request_id(params['job_id'], params['request_id'])
        sid = local_session_id(authority.profile_id, actor.subject, request_id)
        rows = await asyncio.to_thread(authority_persistence(authority).admissions.list, session_id=sid, pending_only=False)
        from gateway.owner_identity import same_owner
        row = next((r for r in rows if r.request_id == request_id and same_owner(r.principal_id, actor.subject)), None)
        if row is None:
            # ``consumes_prepared``: this owner reads gate output a firer forwards on the admission
            # journal (cron/scheduler_pregate.py) AND sees that firer's journal: it echoes the
            # nonce the firer just wrote beside it, so a remote owner (or a stale marker) never matches.
            from cron.scheduler_authority import journal_path
            try:
                nonce = journal_path(params['job_id'], params['request_id']).with_suffix('.pregate').read_text(encoding='utf-8-sig')
            except OSError:
                nonce = ''
            if nonce:
                return {'status': 'missing', 'result': None, 'consumes_prepared': nonce}
            return {'status': 'missing', 'result': None}
        state = await operation(authority, 'status', {'session_id': sid, 'admission_id': row.admission_id}, actor)
        from gateway.session_local_recovery import restore_local_session
        restore_local_session(authority, sid)
        from gateway.config import Platform
        from gateway.session_local_recovery import local_adapter_map
        policy = local_adapter_map(authority)[Platform.LOCAL].policies[sid]
        frozen = json.loads(policy.request_json)
        if frozen['extra_prompt'] != params['extra_prompt']:
            raise AuthorityRefusal('admission_conflict')
        state['job'] = frozen['cron_job']
        # The receipt a firer whose submit answer was lost polls, exactly as if it had arrived.
        state.update(session_id=sid, admission_id=row.admission_id)
        return state
    if name == 'submit':
        authority._require_admission_open()
        from gateway.session_authorities import owner_scope
        # The job id, jobs file and gateway config belong to the OWNING profile.
        with owner_scope(authority):
            ref, request_id = _create(authority, actor, params)
        from functools import partial
        from gateway.session_runtime_workers import tracked_write
        if isinstance(ref, dict):
            # The creation commit waits on the writer off the owner loop, like session.create (N50).
            from gateway.session_local import commit_local_session
            from gateway.session_local_recovery import restore_local_session
            await tracked_write(authority, partial(
                commit_local_session, authority_persistence(authority), epoch=authority.epoch, receipt=ref))
            ref = restore_local_session(authority, ref['session_id'])
        from gateway.session_authority import admission_row
        store = authority_persistence(authority)
        receipt = await tracked_write(authority, lambda: admission_row(store.admissions.admit(
            epoch=authority.epoch, principal_id=actor.subject, session_id=ref.session_id, request_id=request_id,
            payload={'text': params['extra_prompt'] or ''}, gate=authority.gate_refusal())[0]),
            then=partial(authority._admitted, ref, None), ordered=True, after=partial(authority._schedule_admitted, ref))
        return {'session_id': ref.session_id, 'admission_id': receipt.admission_id}
    if set(params) != {'session_id', 'admission_id'} or name not in {'status', 'cancel'}:
        raise AuthorityRefusal('invalid_params')
    ref = SessionRef(authority.profile_id, params['session_id'])
    authority.authorize(actor, ref, 'session:submit')
    # The firer polls this every <= 2 s per running job: one worker hop reads the row (and a terminal
    # row's saved result), so slow storage delays the poll, never the owner loop.
    row, saved = await asyncio.to_thread(_read_admission, authority_persistence(authority), params['admission_id'],
                                         name == 'status')
    from gateway.owner_identity import same_owner
    if row is None or row['target_session_id'] != ref.session_id or not same_owner(row['principal_id'], actor.subject):
        raise AuthorityRefusal('permission_denied')
    if name == 'cancel':
        if row['status'] == 'queued':
            row = await authority.cancel_or_claimed(actor, ref, row['admission_id']) or {'status': 'terminal'}
        if row['status'] == 'started':
            # The claim commits before execute() registers its event; latching the
            # cancellation on the admission here means that window cannot lose it.
            _cancellations(authority).setdefault(row['admission_id'], threading.Event()).set()
        return {'ok': True}
    result, flags = None, {}
    if row['status'] == 'terminal':
        result = saved['result'].get('cron_result') if saved else None
        flags = (saved['result'].get('cron_job_flags') or {}) if saved else {}
        if result is None:
            result = [False, '', '', row.get('outcome') or 'unknown_execution']
    from cron.scheduler_liveness import owner_progress
    return {'status': row['status'], 'result': result, 'job_flags': flags,
            'progress_at': owner_progress.get(row['request_id'].rsplit(':', 1)[-1])}


def _read_admission(store, admission_id, with_result):
    """``(row, saved result)`` of a cron admission, read in a worker thread; the result only for a
    terminal row a ``status`` poll asked about (``cancel`` never reads it)."""
    from gateway.session_authority import admission_row
    row = admission_row(store.admissions.get(admission_id=admission_id))
    if not with_result or row is None or row['status'] != 'terminal':
        return row, None
    from gateway.session_results import admission_result
    return row, admission_result(store, admission_id)


def _cancellations(authority):
    cancellations = getattr(authority, '_cron_cancellations', None)
    if cancellations is None:
        cancellations = authority._cron_cancellations = {}
    return cancellations


async def rpc(connection, name, params):
    return await operation(connection.authority, name, params, connection.actor)


def scheduler_execution_id(job_id, request_id):
    """The scheduler's execution id this admission carries: ``_create`` admits under
    ``cron:<job>:<request_id>`` and the ticker's ``request_id`` IS its ``cron/executions`` row id."""
    return request_id.removeprefix(cron_request_id(job_id, ''))


def _run_identified(run_job, job, execution_id, **kwargs):
    """``run_job`` inside this fire's cron identity (``ctx.current_cron_execution()``).

    The scheduler binds it in the FIRING thread, but the owner executes on its own loop, whose
    context never saw that binding; re-bind it here from the same ledger row, in the profile scope
    the caller entered (so the row and the profile name are this profile's)."""
    from cron.execution_identity import enter_cron_execution, exit_cron_execution
    from cron.executions import get_execution
    token = enter_cron_execution(job, execution_id, get_execution(execution_id) or {})
    try:
        return run_job(job, execution_id=execution_id, **kwargs)
    finally:
        exit_cron_execution(token)


def _local_cron_policy(authority, source):
    """The chat's frozen cron policy from the LOCAL adapter map, or None.

    Read-only on the owner loop: never mutates ``runner._profile_adapters`` and never resolves a
    transport through ``runner._adapter_for_source`` (execution owns transport resolution and
    missing-policy reporting)."""
    from gateway.config import Platform
    if source is None or source.platform != Platform.LOCAL:
        return None
    chat_id = getattr(source, 'chat_id', None)
    if chat_id is None:
        return None
    runner = authority.runner
    registry = getattr(runner, 'session_authorities', None)
    name = registry.profile_name(authority) if registry is not None else None
    adapters = ((getattr(runner, '_profile_adapters', None) or {}).get(name) if name is not None
                else getattr(runner, 'adapters', None))
    adapter = (adapters or {}).get(Platform.LOCAL)
    policy = getattr(adapter, 'policies', {}).get(chat_id)
    return policy if policy is not None and policy.source == 'cron' else None


def refuses_input(authority, ref, row, policy=None):
    """Whether *row* is input a scheduled job's session refuses read-only: anything but that session's
    own frozen fire. With no *policy* given, the session's current one decides; a session that is not
    (or no longer, once an Inbox item is continued) a scheduled job's refuses nothing here."""
    source = getattr(authority.sessions.get(ref.session_id), 'source', None)
    if policy is None:
        policy = _local_cron_policy(authority, source)
        if policy is None:
            return False
    data = json.loads(policy.request_json)
    return (row['payload'] != {'text': data['extra_prompt'] or ''}
            or row['request_id'] != data['request_id']
            or source is None
            or row['principal_id'] != source.user_id)


async def execute(authority, ref, row, policy):
    from cron.scheduler import run_job
    from gateway.run import _profile_runtime_scope
    data = json.loads(policy.request_json)
    if refuses_input(authority, ref, row, policy):
        # A cron session only runs its own frozen fire; anything else typed into it fails with a
        # descriptor the viewer can render (and offer a new chat for), never a generic failure.
        from agent.i18n import t
        text = t('gateway.errors.cron_session_read_only')
        authority.pending_results[row['admission_id']] = {'result': {
            'final_response': '', 'messages': [], 'failed': True, 'completed': False,
            'error': text, 'error_surface': dict(CRON_SESSION_READ_ONLY_SURFACE)},
            'usage': {}}
        return text
    cancellations = _cancellations(authority)
    cancel = cancellations.setdefault(row['admission_id'], threading.Event())
    execution_id = scheduler_execution_id(data['cron_job']['id'], row['request_id'])
    # The frozen snapshot predates the fire's ledger row; the run's progress stamps need its id.
    job = dict(data['cron_job'], execution_id=execution_id)
    token = bind_execution(authority, ref.session_id, job['id'], execution_id)
    try:
        from cron.cancellation import CancelRequest, _CombinedCancelEvent

        from agent.runtime_scope import bind_turn, claim_fence
        with (_profile_runtime_scope(authority_persistence(authority).scope.profile_dir),
              bind_turn(ref.session_id, row['admission_id'], claim_fence(row))):
            # The forwarded ``cron.cancel`` carries no reason, so the operator's marker is read here
            # first: a stopped agent run reports "cancelled on request", not a lost fire claim.
            stop = _CombinedCancelEvent(CancelRequest(execution_id), cancel)
            result = await asyncio.to_thread(_run_identified, run_job, job, execution_id,
                                             extra_prompt=data['extra_prompt'], cancel_event=stop)
        # run_job stamps run-side verdicts on ITS job copy (quota hold, unreachable model); the
        # firing scheduler's bookkeeping reads them off its own dict, so they ride the result.
        flags = {key: job[key] for key in RUN_JOB_FLAGS if key in job}
        authority.pending_results[row['admission_id']] = {
            'result': {'final_response': result[2], 'cron_result': list(result), 'cron_job_flags': flags,
                       'failed': not result[0], 'completed': result[0]}, 'usage': {}}
        if not result[0]:
            raise RuntimeError(result[3] or 'cron execution failed')
        return result[2]
    finally:
        from cron.scheduler_liveness import owner_progress
        owner_progress.pop(execution_id, None)
        _execution.reset(token)
        cancellations.pop(row['admission_id'], None)

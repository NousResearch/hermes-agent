"""The session owner's side of the prompt ledger (``gateway/session_prompt_ledger.py``).

Opening a prompt that has a viewer timeout stamps ``created_at`` and ``deadline_at`` on what viewers
get, so a reconnecting viewer counts down from the original deadline. A clarify record carries the
clarify wait's own window even when the frame has none (a messaging card, a managed worker's prompt);
an approval record has a deadline only when its frame has one. The record is
written after the prompt is published: synchronously on an agent thread, and as an unawaited worker
job when opened on the event loop, so a crash in that window loses the record (the prompt then
behaves as if it had none). For an in-process approval the wait's settle observer writes ``settled``
on the agent thread before it acts; a managed worker's prompt is settled when its ``prompt_settled``
frame arrives. A failed write is logged.

``respond`` lets this owner's live waiter take each answer to a prompt it holds; the record refuses
an answer for another generation or past the deadline first, and notes the answer only once the
waiter accepted it. A prompt no live waiter holds is decided by the record: a repeat for the same
generation after an answer the record took gets ``already_resolved``, even after an owner restart;
an answer for another generation, a late answer to an open prompt, or one to a prompt an earlier
owner's wait settled is refused. A clarify question an earlier owner asked is restored on attach while the turn that asked
is still ``unknown``, with its choices and remaining time. The first person to answer it owns the
answer, which is admitted as their next input under a request id derived from the prompt id: their
retry after a lost acknowledgement gets ``already_resolved`` and adds nothing (it is admitted then
only when an owner died between the answer and its admission and the turn is still ``unknown``), a
skip stays final, and another person's answer gets ``already_resolved`` and adds no input. Viewers get
``clarify.settled`` once a restored question is answered, skipped or its turn resolved. At owner start
every approval of an earlier owner is invalidated: consent given to a process that died is never
applied by its successor.

A ledger the store cannot read or write leaves the live prompt to the in-memory waiter, which
arbitrates within one process.
"""
from __future__ import annotations

import asyncio
import logging
import time

from gateway import session_prompt_ledger as ledger
from gateway.session_authority import keyed_turn
from gateway.session_persistence import authority_persistence
from gateway.session_runtime_workers import track_mutation
from persistence.authority.vocabulary import ADMITTED_REQUEST_CONFLICT
from persistence.core.errors import AuthorityRefusal

logger = logging.getLogger(__name__)
_RESTORED_REQUEST_PREFIX = 'clarify-restored:'
_UNAVAILABLE = object()
# (session id, prompt id) -> [lock, holder + waiters] of the restored answers in flight. One owner
# serves a store, so in-process serialisation covers every answer to its prompts.
_restored_turns = {}


def _deadline(created_at, timeout_s):
    return created_at + timeout_s if isinstance(timeout_s, (int, float)) and timeout_s > 0 else None


def _quietly(write):
    try:
        write()
    except Exception:  # health: allow BLE001 -- the ledger never breaks a live prompt or an owner start
        logger.warning('prompt ledger write failed; the live prompt keeps its in-memory waiter', exc_info=True)


def _state_meta(authority):
    return authority_persistence(authority).state_meta


def _write(write):
    """Run a ledger write now on an agent thread, or in a worker, unawaited, on the event loop (the
    caller holds the stream lock or cannot block)."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        _quietly(write)
        return
    loop.run_in_executor(None, _quietly, write)


def _clarify_window(authority):
    """The owning profile's clarify wait (``<= 0``: unlimited), which every clarify waiter enforces."""
    from approval.clarify_gateway import get_clarify_timeout
    from gateway.session_authorities import owner_scope
    with owner_scope(authority):
        return get_clarify_timeout()


def _rbac_approval_data(live, data):
    """*data* with the permanent (Always) tier stripped while an active ``toolset_rbac`` policy
    refuses this session's ACP subject the owner role (design §3/§7).

    Only an ACP session is capped here: its source carries the connection's verified
    ``SessionActor.subject``, and the ACP bridge downstream of this owner-side prompt cannot see
    that actor. Gating off leaves *data* untouched (Req 2); fail-closed, an unreadable or invalid
    policy caps too. The one WARN comes from the policy loader or from ``is_owner``, never here.
    """
    subject = getattr(getattr(live, 'source', None), 'rbac_subject', None)
    if getattr(subject, 'surface', None) != 'acp':
        return data
    from gateway.toolset_access import is_owner, load_policy_from_config
    try:
        from hermes_cli.config import load_config
        policy = load_policy_from_config(load_config() or {})
    except Exception:  # health: allow BLE001 -- an unreadable policy caps the tier
        logger.warning('toolset_rbac policy unavailable; capping the ACP approval tier', exc_info=True)
        return {**data, 'allow_permanent': False}
    if policy is None:
        return data
    if policy.invalid:
        return {**data, 'allow_permanent': False}  # the loader already logged the rejection
    return data if is_owner(policy, subject) else {**data, 'allow_permanent': False}


def open_approval(authority, session_id, generation, route, data, *, timeout_s=None):
    """Publishes first, then records (see the module docstring for durability)."""
    from approval.gate import observe_gateway_settle
    from gateway.config import Platform
    from gateway.session_busy_controls import dismiss_if_input_waits
    from gateway.session_contract import SessionRef
    from gateway.session_prompt_hooks import control_opened
    live = authority.sessions[session_id]
    created_at = time.time()
    deadline_at = _deadline(created_at, timeout_s if timeout_s is not None else data.get('timeout_s'))
    apps_only = getattr(live.source, 'platform', None) == Platform.LOCAL
    # A copy: the agent-side entry stays as it was raised (gate 3 on the ACP surface).
    prompt_data = _rbac_approval_data(live, data)
    shown = {}

    def register():
        shown.update(live.controls.register(session_id, route, generation, prompt_data, timeout_s=timeout_s,
                                            created_at=created_at, deadline_at=deadline_at, apps_only=apps_only))
        control_opened(authority, session_id, live.controls, data['request_id'])

    authority.with_running_generation(session_id, generation, register)
    prompt_id = data['request_id']
    # Viewers hear the end of the wait from the wait itself, whether or not the ledger can be written.
    observe_gateway_settle(route, prompt_id, lambda reason: live.controls.close(session_id, prompt_id, reason))

    def write():
        ledger.record_open(_state_meta(authority), session_id=session_id, kind='approval', prompt_id=prompt_id,
                           generation=generation, epoch=authority.epoch, choices=shown.get('choices'),
                           created_at=created_at, deadline_at=deadline_at)
        observe_gateway_settle(route, prompt_id, lambda _reason: settle_prompt(authority, session_id, prompt_id))

    def opened():  # in one job: a withdrawal settles the record only once it is written
        _quietly(write)
        if shown.get('optional'):
            dismiss_if_input_waits(authority, SessionRef(authority.profile_id, session_id))
    _write(opened)


def open_clarify(authority, session_id, generation, entry, *, timeout_s=None):
    """Publishes first, then records (see the module docstring for durability). A send acknowledged
    after its wait began keeps that wait's window; one acknowledged after the wait ended opens nothing."""
    from gateway.session_prompt_hooks import control_opened
    live = authority.sessions[session_id]
    # (start, deadline) of a wait already running (``clarify_gateway.wait_for_response``): a fresh
    # window would count the send delay twice. A frame without a viewer timeout stays unstamped.
    window = getattr(entry, 'wait_window', None)
    created_at = time.time() if window is None else window[0]
    deadline_at = _deadline(created_at, timeout_s) if window is None or timeout_s is None else window[1]
    shown = {}

    def register():
        # The waiter already returned (answered, cleared, timed out) and ran its final snapshot. A
        # managed worker's prompt has no local waiter: its responder decides, as in ``snapshot``.
        if entry.clarify_id not in live.controls.remote_responders and entry.event.is_set():
            return
        shown.update(live.controls.register_clarify(session_id, generation, entry, timeout_s=timeout_s,
                                                    created_at=created_at, deadline_at=deadline_at))
        control_opened(authority, session_id, live.controls, entry.clarify_id)

    authority.with_running_generation(session_id, generation, register)
    if not shown:
        return

    def write():  # the window's profile-scope reads stay off the loop and can never stop the publish
        if window is not None:
            recorded = window[1]
        elif timeout_s is not None:
            recorded = deadline_at
        else:
            recorded = _deadline(created_at, _clarify_window(authority))
        ledger.record_open(
            _state_meta(authority), session_id=session_id, kind='clarify', prompt_id=entry.clarify_id,
            generation=generation, epoch=authority.epoch, choices=shown.get('choices'), created_at=created_at,
            deadline_at=recorded, question=shown.get('question', ''), multi_select=bool(shown.get('multi_select')))
    _write(write)


async def renew_clarify(authority, session_id, prompt_id) -> bool:
    """Someone is filling in a card for the live question *prompt_id*: its wait starts over, in memory
    and in the record that refuses late answers."""
    deadline_at = authority.sessions[session_id].controls.renew_clarify(prompt_id)
    if deadline_at is None:
        return False
    await _ledger_call(lambda: ledger.renew(_state_meta(authority), session_id, prompt_id, deadline_at=deadline_at))
    return True


def settle_prompt(authority, session_id, prompt_id):
    """The live wait for *prompt_id* ended (answered natively, timed out or withdrawn)."""
    _write(lambda: ledger.settle(_state_meta(authority), session_id, prompt_id))


def reconcile_owner_prompts(persistence, epoch):
    """Owner start (a worker thread): invalidate every earlier owner's approvals, expire missed deadlines."""
    _quietly(lambda: ledger.reconcile_at_boot(persistence.state_meta, epoch=epoch, now=time.time()))


def restored_prompts(authority, session_id, lost_generations) -> tuple[dict, ...]:
    """Worker read for ``attach``: clarify questions an earlier owner of *session_id* left open in a turn
    of *lost_generations* (the generations of its ``unknown`` admissions)."""
    try:
        return ledger.restorable(_state_meta(authority), session_id, epoch=authority.epoch, now=time.time(),
                                 lost_generations=lost_generations)
    except Exception:  # health: allow BLE001 -- a ledger read never fails an attach
        logger.warning('restoring open prompts failed for %s', session_id, exc_info=True)
        return ()


async def _ledger_call(call):
    """*call* in a worker: its result, or ``_UNAVAILABLE`` when the ledger cannot be used. Refusals propagate."""
    try:
        return await asyncio.to_thread(call)
    except AuthorityRefusal as exc:
        if exc.reason != 'storage_unavailable' or exc.field != 'prompt_ledger':
            raise
    except Exception:  # health: allow BLE001 -- an unusable ledger leaves the answer to the live waiter
        logger.warning('prompt ledger unavailable; the answer is arbitrated in memory only', exc_info=True)
    return _UNAVAILABLE


def _admitted(store, session_id, prompt_id, principal):
    return store.admissions.find(principal_id=principal, session_id=session_id,
                                 request_id=_RESTORED_REQUEST_PREFIX + prompt_id) is not None


def _restored_answer(authority, session_id, prompt_id, *, kind, generation, principal, skipped):
    store = authority_persistence(authority)
    lost = {row.generation for row in store.admissions.list(session_id=session_id) if row.status == 'unknown'}
    verdict, record = ledger.answer(store.state_meta, session_id, prompt_id, kind=kind, generation=generation,
                                    epoch=authority.epoch, now=time.time(), principal=principal,
                                    lost_generations=lost, skipped=skipped)
    # The same person's retry repairs an answer the ledger took but no admission followed (an owner that
    # died in between) while the asking turn is still lost; never one a Discard or a skip decided.
    if (verdict == 'already_resolved' and generation in lost and not skipped and not record.get('skipped')
            and record.get('delivery') == ledger.RESTORED and record.get('principal_id') == principal
            and not _admitted(store, session_id, prompt_id, principal)):
        return 'accepted', record
    return verdict, record


def _release_unadmitted(authority, session_id, prompt_id, principal) -> bool:
    """Reopen *principal*'s restored answer unless its admission committed (True): ``submit`` can raise
    after the commit (its pending publish reads storage), and reopening then would let a second
    person's answer become a second input."""
    store = authority_persistence(authority)
    if _admitted(store, session_id, prompt_id, principal):
        return True
    ledger.release(store.state_meta, session_id, prompt_id, principal=principal)
    return False


def _settle_shown(authority, session_id, generation, prompt_id):
    """Viewers drop the restored question: its answer (or skip) is taken."""
    live = authority.sessions.get(session_id)
    if live is not None:
        live.controls.settle_restored(session_id, generation, prompt_id)


def _answer_value(kind, response):
    """The text of a well-formed answer (a clarify ``answer``, an approval ``choice``), or None. A batched
    schedule card's approval also names the jobs it keeps (``include``); *live_answer* carries that
    selection, and ``PendingControls.respond`` checks it against the card's rows."""
    if not isinstance(response, dict):
        return None
    field = 'answer' if kind == 'clarify' else 'choice'
    keys = set(response)
    if kind == 'approval' and isinstance(response.get('include'), list):
        keys.discard('include')
    return response[field] if keys == {field} and isinstance(response[field], str) else None


async def gate_answer(authority, actor, ref, generation, prompt_id, response, kind, live_answer):
    """``respond`` past authorization: the reply to one answer. *live_answer* is the in-memory
    waiter's path (``PendingControls.respond`` under the running generation)."""
    value = _answer_value(kind, response)
    if not isinstance(prompt_id, str) or not prompt_id or value is None:
        return await live_answer()  # malformed: the live path owns the refusal
    if prompt_id in authority.sessions[ref.session_id].controls.pending:
        await _ledger_call(lambda: ledger.check_live_answer(
            _state_meta(authority), ref.session_id, prompt_id, kind=kind, generation=generation, epoch=authority.epoch,
            now=time.time()))
        receipt = await live_answer()
        if receipt.get('status') == 'resolved':
            await _ledger_call(lambda: ledger.record_live_answer(_state_meta(authority), ref.session_id, prompt_id,
                                                                 now=time.time()))
        return receipt
    # A tracked task owns the answer, shielded: a cancelled caller frees neither the prompt's turn nor
    # its retry before a failed answer's reopen ran (``keyed_turn`` alone would let the retry commit first).
    return await asyncio.shield(track_mutation(authority, _answer_restored(
        authority, actor, ref, generation, prompt_id, value, kind, live_answer)))


async def _answer_restored(authority, actor, ref, generation, prompt_id, value, kind, live_answer):
    # One answer at a time per prompt: a failed answer's reopen must not interleave with a retry's commit.
    async with keyed_turn(_restored_turns, (ref.session_id, prompt_id)):
        result = await _ledger_call(lambda: _restored_answer(authority, ref.session_id, prompt_id, kind=kind,
                                                             generation=generation, principal=actor.subject,
                                                             skipped=not value.strip()))
        if result is _UNAVAILABLE or result[0] == 'untracked':
            return await live_answer()
        verdict, record = result
        if verdict != 'accepted':
            return {'status': 'already_resolved', 'prompt_id': prompt_id}
        try:
            await _admit_restored_answer(authority, actor, ref, record, value)
        except Exception:
            committed = await _ledger_call(lambda: _release_unadmitted(
                authority, ref.session_id, prompt_id, actor.subject))
            if committed is True:
                _settle_shown(authority, ref.session_id, generation, prompt_id)
            raise
        _settle_shown(authority, ref.session_id, generation, prompt_id)
        return {'status': 'resolved', 'prompt_id': prompt_id}


async def _admit_restored_answer(authority, actor, ref, record, value):
    """Queue a restored question's answer as the person's next input, keyed by the prompt id: a retry
    replays this exact admission, and a different answer after it was admitted changes nothing. A
    skipped question (blank) adds nothing."""
    if not value.strip():
        return
    from gateway.session_contract import Submission
    question = str(record.get('question') or '').strip()
    text = f'(Reply to your question: {question})\n{value}' if question else value
    try:
        await authority.submit(actor, Submission(request_id=_RESTORED_REQUEST_PREFIX + record['prompt_id'], ref=ref,
                                                 payload={'text': text}, intent='queue'))
    except AuthorityRefusal as exc:
        if exc.reason != 'admission_conflict' or exc.field != ADMITTED_REQUEST_CONFLICT['field']:
            raise  # only a request-id conflict proves this answer was already admitted

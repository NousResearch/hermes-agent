"""Transport-only cron execution; output/delivery remain with the firing scheduler."""
import asyncio
import hashlib
import json
import logging
import uuid
from contextlib import AsyncExitStack
from typing import Any

from hermes_cli import gateway_client

logger = logging.getLogger(__name__)
ATTACH_RETRY_DELAYS = (2.0, 5.0)


class _AttachExhausted(RuntimeError):
    """No owner connection was established for a fresh fire."""


class _CancelledBeforeSubmit(Exception):
    """The firing scheduler owns cancellation bookkeeping for a run we have not sent."""


def _check_cancelled(event):
    if event is not None and event.is_set():
        raise _CancelledBeforeSubmit


async def _wait_to_retry(delay, cancel_event):
    # The operator's marker can be written by another process; the combined event only has is_set().
    if cancel_event is None:
        await asyncio.sleep(delay)
        return
    loop = asyncio.get_running_loop()
    deadline = loop.time() + delay
    while (remaining := deadline - loop.time()) > 0:
        _check_cancelled(cancel_event)
        await asyncio.sleep(min(remaining, .1))


async def _attach_for_fire(stack, *, fresh, cancel_event):
    # Retry only context entry. Even before submit, a gate can have side effects or raise
    # the same OSError as a ticket request. The caller owns the connection through teardown.
    for delay in (*ATTACH_RETRY_DELAYS, None):
        _check_cancelled(cancel_event)
        try:
            client = await stack.enter_async_context(gateway_client.connect_gateway())
        except (OSError, gateway_client.GatewayClientError) as exc:
            # A WebSocket-open failure is wrapped; a definite owner verdict is not retryable.
            cause = exc.__cause__ if type(exc) is gateway_client.GatewayClientError else exc
            transient = isinstance(cause, (OSError, gateway_client.GatewayControlInterrupted))
            if not fresh or not transient or isinstance(cause, PermissionError):
                raise
            if delay is None:
                # A bare TimeoutError would tell the operator to add a backup model provider.
                raise _AttachExhausted(
                    f'Gateway did not answer before the run was sent ({type(cause).__name__}, '
                    f'{len(ATTACH_RETRY_DELAYS) + 1} attempts); the job was not started') from exc
            logger.warning('Cron gateway attach failed (%s); retrying in %.0fs', type(cause).__name__, delay)
            await _wait_to_retry(delay, cancel_event)
        else:
            _check_cancelled(cancel_event)
            return client


class CronExecutionUnknown(RuntimeError):
    """The owner may have accepted this fire; never book it as failed or re-fire."""


def job_executes_in_gateway(job: dict) -> bool:
    """Whether *job*'s work runs inside the gateway process via ``run_canonical_job``.

    Only script-only jobs (``no_agent=True``) execute inside an external worker process; every
    other job submits its turn back to the gateway over RPC, so a gateway restart ends the fire
    even when the observing worker owns its own transient systemd scope.
    """
    return not bool(job.get("no_agent"))


def external_worker_is_restart_safe(job: dict, dispatch_mode: str) -> bool:
    """True only when the worker owns its own scope AND executes *job* outside the gateway."""
    return dispatch_mode == "scoped" and not job_executes_in_gateway(job)


def external_worker_work_label(job: dict) -> str:
    """Log description of where an external worker's job actually executes."""
    return "gateway (a restart ends this fire)" if job_executes_in_gateway(job) else "worker"


def journal_path(job_id, request_id):
    from hermes_constants import get_hermes_home
    key = hashlib.sha256(json.dumps([job_id, request_id]).encode()).hexdigest()
    return get_hermes_home() / 'cron' / 'admissions' / (key + '.json')


def _pause_identity(paused):
    """The exact pause this recovery uncertainty caused, so only that pause is ever lifted."""
    return {'paused_at': paused.get('paused_at'), 'reason': paused.get('paused_reason')} if paused else True


def replayable_completions(job_id, completions):
    """The recorded completion ids whose admission journal still exists: only journal recovery
    can replay a completion into ``mark_job_run``, so an id without one is a dead tombstone."""
    return [eid for eid in completions or () if journal_path(job_id, eid).exists()]


def pause_for_unknown(job_id, execution_id, reason):
    """The firer pauses the job for this fire's unverified admission and records that exact pause
    on the fire's journal, so the receipt that later proves the run terminal can lift it."""
    from cron.jobs import pause_job
    from utils import atomic_json_write
    paused = pause_job(job_id, reason=reason)
    journal = journal_path(job_id, execution_id)
    if paused and journal.exists():
        record = json.loads(journal.read_text(encoding='utf-8-sig'))
        record['pause_recorded'] = _pause_identity(paused)
        atomic_json_write(journal, record, mode=0o600, fsync_dir=True)


def _lift_pause(job_id, pause):
    """A verified terminal receipt resolved the uncertainty that paused the schedule: resume it iff
    the job is still held by exactly that pause (an operator's own pause/resume is never touched)."""
    from cron.jobs import get_job, resume_job
    job = get_job(job_id) if isinstance(pause, dict) else None
    if (job is not None and job.get('state') == 'paused'
            and (job.get('paused_at'), job.get('paused_reason')) == (pause['paused_at'], pause['reason'])):
        try:
            resume_job(job_id)
        except ValueError:  # a one-shot whose instant has passed stays paused for the operator
            pass


def run_canonical_job(job, *, extra_prompt=None, cancel_event=None, execution_id=None, pregate=None, booked=None):
    """Admit and observe one agent fire.

    ``pregate()`` -> ``(early_result, prepared)``: the firer's gates (cron/scheduler_pregate.py), run
    only for a fresh identity and only once the owner receiving this submission affirms it consumes
    forwarded output (in-process owner, or ``consumes_prepared`` on this connection's ``recover``).
    An early result returns with nothing admitted; ``prepared`` rides the journal record, outside
    params. ``booked``: the result a finished ledger identity already booked; such an identity is
    only observed (its existing admission) and never submitted again."""
    from gateway.session_cron import owner_for_home, operation
    from hermes_constants import get_hermes_home
    from storage_user_copy import error_type_name
    from utils import atomic_json_write

    request_id = execution_id or job.get('execution_id')
    if not request_id:
        request_id = job['execution_id'] = uuid.uuid4().hex
    params = {'job_id': job['id'], 'request_id': request_id,
              'extra_prompt': extra_prompt}
    root = get_hermes_home() / 'cron' / 'admissions'
    journal = journal_path(params['job_id'], params['request_id'])
    record: dict[str, Any] = {'params': params, 'receipt': None}
    attempted = journal.exists()
    if attempted:
        record = json.loads(journal.read_text(encoding='utf-8-sig'))
        if record['params'] != params:
            raise CronExecutionUnknown('cron admission identity conflict')
    fresh = not attempted and booked is None
    # Once a submit may have reached the owner, only poll() can cancel that admission.
    fresh_cancel = cancel_event if fresh else None
    owner = owner_for_home(get_hermes_home())

    def write_journal():
        root.mkdir(parents=True, exist_ok=True)
        atomic_json_write(journal, record, mode=0o600, fsync_dir=True)

    async def save():
        # ``observe`` runs on the owner loop when this process owns the profile: the fsynced journal
        # write (file and directory) waits in a worker, and still completes before the next step.
        await asyncio.to_thread(write_journal)

    def failed(exc):
        error = str(exc) if isinstance(exc, _AttachExhausted) else f'{error_type_name(exc)}: {exc}'
        return False, f'# Cron Job: {job["id"]} (FAILED)\n\n{error}\n', '', error

    def gate():
        if pregate is None:
            return None
        _check_cancelled(fresh_cancel)
        early, prepared = pregate()
        if early is None:
            record['prepared'] = prepared
        return early

    async def observe(call):
        nonlocal attempted
        if booked is not None:
            state = await call('recover', params)
            if state['status'] == 'missing':
                return tuple(record.get('refusal') or booked)
            return await poll(call, {'session_id': state['session_id'], 'admission_id': state['admission_id']})
        _check_cancelled(fresh_cancel)
        attempted = True
        await save()
        if fresh_cancel is not None and fresh_cancel.is_set():
            # Cancelled during fsync. This fresh journal is ours and no submit has crossed the wire.
            await asyncio.to_thread(journal.unlink, missing_ok=True)
            raise _CancelledBeforeSubmit
        try:
            receipt = await call('submit', params)
        except Exception as exc:
            # A returned owner exception is definite; a transport disconnect is not. Even an
            # owner error after commit must retain the admitted identity, so verify its absence.
            if owner is not None or isinstance(exc, gateway_client.GatewayRPCError):
                state = await call('recover', params)
                if state['status'] == 'missing':
                    error = f'{error_type_name(exc)}: {exc}'
                    result = [False, f'# Cron Job: {job["id"]} (FAILED)\n\n{error}\n', '', error]
                    record['refusal'] = result
                    record['job'] = dict(job)
                    await save()
                    return tuple(result)
                if state['status'] not in {'queued', 'started', 'terminal'}:
                    raise
                # Admitted before the answer was lost: observe it through the recovered receipt.
                receipt = {'session_id': state['session_id'], 'admission_id': state['admission_id']}
            else:
                raise
        return await record_and_poll(call, receipt)

    async def record_and_poll(call, receipt):
        nonlocal attempted
        attempted = True
        record['receipt'] = receipt
        await save()
        return await poll(call, receipt)

    async def poll(call, receipt):
        delay, progress = .1, None
        while True:
            if cancel_event is not None and cancel_event.is_set():
                await call('cancel', receipt)
            state = await call('status', receipt)
            if state.get('progress_at') not in (None, progress):
                # The owner's agent is still working: refresh OUR ledger row (the owner's stamp is
                # fenced to the row's owner), once per owner stamp, so the stale-claim sweep measures
                # the run's silence. A wedged owner stops stamping and the sweep still fires.
                from cron.executions import touch_execution_progress
                progress = state['progress_at']
                await asyncio.to_thread(touch_execution_progress, request_id)
            if state['status'] == 'terminal':
                job.update(state.get('job_flags') or {})
                # The run's own session holds its answer; delivery names it (see _deliver_result).
                job['_run_session_id'] = receipt.get('session_id')
                return tuple(state['result'])
            if state['status'] == 'unknown':
                raise CronExecutionUnknown('unknown_execution: cron admission was not replayed')
            await asyncio.sleep(delay)
            delay = min(delay * 2, 2.0)

    async def remote():
        async with AsyncExitStack() as stack:
            client = await _attach_for_fire(stack, fresh=fresh, cancel_event=fresh_cancel)

            async def call(op, data):
                return await client.rpc('cron.' + op, **data)
            if pregate is not None and fresh:
                # Negotiated on the connection that will receive the submission: an owner that does
                # not affirm it reads forwarded output would run the gates again, so it gets none.
                # A fresh nonce in a marker beside this journal; an owner that echoes it reads this journal.
                marker, nonce = journal.with_suffix('.pregate'), uuid.uuid4().hex
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.write_text(nonce, encoding='utf-8')
                try:
                    probe = await call('recover', params)
                finally:
                    marker.unlink(missing_ok=True)
                if probe.get('status') in {'queued', 'started', 'terminal', 'unknown'}:
                    # The owner knows this identity even though the firer had no journal.
                    receipt = {'session_id': probe['session_id'], 'admission_id': probe['admission_id']}
                    return await record_and_poll(call, receipt)
                if probe.get('status') == 'missing' and probe.get('consumes_prepared') == nonce:
                    try:
                        early = await asyncio.to_thread(gate)
                    except OSError as exc:
                        # connect_gateway would report the script's I/O error as a failed WebSocket.
                        return failed(exc)
                    if early is not None:
                        return tuple(early)
            return await observe(call)

    try:
        if owner is not None:
            authority, loop = owner
            try:
                current = asyncio.get_running_loop()
            except RuntimeError:
                current = None
            if current is loop:
                raise RuntimeError('cron synchronous execution must run off the owner event loop')
            if fresh:
                early = gate()  # this process's own owner reads forwarded output
                if early is not None:
                    return tuple(early)
            return asyncio.run_coroutine_threadsafe(
                observe(lambda op, data: operation(authority, op, data)), loop).result()
        return asyncio.run(remote())
    except _CancelledBeforeSubmit:
        return False, '', '', 'Cancelled before submission'
    except Exception as exc:
        if attempted:
            raise CronExecutionUnknown(f'Cron execution unverified; reconcile {journal}: {exc}') from exc
        return failed(exc)


def _retire_deleted_job(state, params, journal):
    """Retire the admission of a job deleted before its receipt was recovered, publishing nothing.

    The live tail refuses a deleted job's output and delivery through its fire-claim fence, and
    lets them through only for a run that removed its own record (``self_removal_delivery_allowed``,
    a marker local to that run). Recovery fences on no claim and is never that run, so a missing
    record means the operator deleted the job: saving would re-create the output directory
    ``remove_job`` deleted and delivering would announce a job that no longer exists."""
    from cron.executions import recover_receipted_execution
    from cron.jobs import get_job
    if state['status'] not in {'missing', 'terminal'} or get_job(params['job_id']) is not None:
        return False
    if state['status'] == 'terminal':
        recover_receipted_execution(params['request_id'], params['job_id'], success=False,
                                    error='Cron job removed before its result was recovered')
    journal.unlink(missing_ok=True)
    return True


def reconcile_pending(*, allow_connect=True):
    """Observe prepared fires; never submit missing or interrupted work.

    With allow_connect=False, a headless tick leaves durable receipts for the next
    live owner instead of ensuring or spawning a gateway.
    """
    from gateway.session_cron import owner_for_home, operation
    from hermes_constants import get_hermes_home
    from cron.executions import FIRER_FINISHED_STATES, execution_owner_live, get_execution
    from cron.jobs import get_job, pause_job
    from cron.scheduler import (_RunDelivery, _FireOwnership, _apply_agent_failure_marker,
                                _fire_secret_scope, _save_compose_deliver)
    from cron.scheduler_bookkeeping import fail_empty_response, finish_completed_run
    from utils import atomic_json_write

    root = get_hermes_home() / 'cron' / 'admissions'
    for journal in sorted(root.glob('*.json')):
        try:
            record = json.loads(journal.read_text(encoding='utf-8-sig'))
            params = record['params']
            if journal != journal_path(params['job_id'], params['request_id']):
                raise ValueError('cron journal identity conflict')
            if execution_owner_live(params['request_id'], params['job_id']):
                # Its firer (this process included) still owns the row and its tail: re-saving the
                # output or re-marking the job on every tick would duplicate its side effects.
                continue
            row = get_execution(params['request_id'])
            if row is not None and row['job_id'] == params['job_id'] and row['status'] in FIRER_FINISHED_STATES:
                # The firer booked this attempt's terminal outcome itself (ownership lost, shutdown
                # interrupt, a crashed tail): the receipt is not a result to save or deliver again.
                journal.unlink(missing_ok=True)
                continue
            if 'refusal' in record:
                state = {'status': 'terminal', 'result': record['refusal'], 'job': record['job']}
            else:
                owner = owner_for_home(get_hermes_home())
                if owner is None and not allow_connect:
                    continue
                async def observe():
                    if owner is not None:
                        return await operation(owner[0], 'recover', params)
                    async with gateway_client.connect_gateway() as client:
                        return await client.rpc('cron.recover', **params)
                if owner is not None:
                    state = asyncio.run_coroutine_threadsafe(observe(), owner[1]).result(timeout=20)
                else:
                    state = asyncio.run(observe())
            if _retire_deleted_job(state, params, journal):
                continue
            if state['status'] == 'missing':
                # The owner holds no admission for this fire: a definite non-admission, booked as
                # the same failed run the in-submit refusal books. Only ``unknown`` pauses.
                current = get_job(params['job_id'])
                error = 'Cron admission missing: the owner never admitted this fire'
                state = {'status': 'terminal', 'job': current,
                         'result': [False, f'# Cron Job: {params["job_id"]} (FAILED)\n\n{error}\n', '', error]}
            if state['status'] != 'terminal':
                if state['status'] == 'unknown' and not record.get('pause_recorded'):
                    reason = 'Canonical cron unknown; no automatic re-execution'
                    record['pause_recorded'] = _pause_identity(pause_job(params['job_id'], reason=reason))
                    atomic_json_write(journal, record, mode=0o600, fsync_dir=True)
                continue
            success, output, answer, error = state['result']
            job = dict(state['job'], **(state.get('job_flags') or {}))
            job['execution_id'] = params['request_id']
            job['_run_session_id'] = state.get('session_id')
            # The same result verdicts as the ordinary tail: an agent-declared [CRON_FAILURE] and a
            # blank answer are failures, whichever process books them.
            success, error, declared = _apply_agent_failure_marker(job, success, error, answer)
            delivery = _RunDelivery(job, success, error, agent_declared=declared)
            # The canonical receipt supplies the result; a dead scheduler's fire claim does not
            # authorize replay and must not prevent finishing its durable bookkeeping.
            fence = _FireOwnership(dict(job, fire_claim=None))
            # The fire body resolves delivery inside the firing profile's secret scope
            # (_install_fire_secret_scope); recovery runs on the tick path, which installs none, so
            # the recovery tail must bind the same scope itself: the delivery lookup reads
            # <PLATFORM>_HOME_CHANNEL through get_secret and fails closed under multiplexing (#151918).
            with _fire_secret_scope():
                _save_compose_deliver(delivery, fence, answer, output, adapters=None, loop=None,
                                     verbose=False, execution_token=None)
                fail_empty_response(delivery, answer)
            if finish_completed_run(delivery, None, params['request_id'], recovered=True):
                _lift_pause(params['job_id'], record.get('pause_recorded'))
        except Exception:
            logger.warning('Cron receipt recovery deferred: %s', journal, exc_info=True)

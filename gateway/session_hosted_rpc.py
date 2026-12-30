"""Private hosted-room producer over the gateway's canonical local-session FIFO.

One instance belongs to a durable room/member/profile binding. The service supplies
its principal and current-membership check; neither is taken from RPC payloads.
"""
from __future__ import annotations

import asyncio
from dataclasses import asdict, replace
from functools import partial
import hashlib
import json
from pathlib import Path
import uuid

from gateway.owner_identity import same_owner
from gateway.room_delegations import child_activity, completion_context, describe
from gateway.session_contract import SessionRef, Submission
from gateway.session_persistence import authority_persistence
from persistence.core.errors import AuthorityRefusal
from persistence.gateway.hosted_rooms import DriverValidationError, HostedTaskIdentity
from session_rules.hosted_tasks import validate_room_followup

_RESULTLESS_OUTCOMES = frozenset({'interrupted', 'cancelled'})
HOSTED_OBSERVATIONS = frozenset({'room_observe'})
# Encoded receipts per ``results`` read; under the 512 KiB private-socket response line.
_RESULTS_BUDGET_BYTES = 384 * 1024


def hosted_request_id(task, generation):
    """The admission request id for one exact room task attempt."""
    if type(generation) is not int or generation < 1:
        raise AuthorityRefusal('invalid_params')
    return 'hosted:' + json.dumps([task, generation], sort_keys=True, separators=(',', ':'))


def observation_task(room_id, params):
    try:
        return HostedTaskIdentity(room_id, params.get('task_id'), params.get('thread_id'), params.get('turn_id'))
    except DriverValidationError as exc:
        raise AuthorityRefusal('invalid_params') from exc


def completed_admission_id(row):
    if row is None or row.status != 'terminal' or row.outcome != 'completed':
        raise AuthorityRefusal('permission_denied')
    return row.admission_id


def followup_prompt(store, session_id, owner, task, prompt, reference):
    """The signed/attested room task supplies a reference, never another session's transcript."""
    if reference is None:
        return prompt
    try:
        reference = validate_room_followup(reference)
    except DriverValidationError as exc:
        raise AuthorityRefusal('invalid_params') from exc
    parent = observation_task(task.room_id, reference)
    if parent.thread_id != task.thread_id:
        raise AuthorityRefusal('permission_denied')
    row = store.admissions.find(principal_id=owner, session_id=session_id,
                               request_id=hosted_request_id(asdict(parent), reference['execution_generation']))
    result = completion_context(store, session_id=session_id, admission_id=completed_admission_id(row),
                                delegation_ids=reference['delegation_ids'])
    return prompt + '\n\n' + result


class RoomWorkspaceUnavailable(AuthorityRefusal):
    """The member could not enter the room directory and never submitted the turn."""
    refused_before_submit = True

    def __init__(self, reason='workspace_unavailable'):
        super().__init__(reason)


class RoomWorkspaceBusy(AuthorityRefusal):
    """A competing write won before admission. The room driver can safely requeue."""
    not_admitted = True

    def __init__(self):
        super().__init__('session_busy')


class HostedRoomAuthorityRPC:
    accepts_attachments = True  # submit resolves event-bound bytes per member

    def __init__(self, authority, loop, *, room_id, member_id, profile, principal,
                 authorize, hosted_guard=None, workspace_for_task=None, timeout=30):
        self.authority, self.loop = authority, loop
        self.room_id, self.member_id, self.profile = room_id, member_id, profile
        self.principal, self.authorizer, self.timeout = principal, authorize, timeout
        self.hosted_guard = hosted_guard  # (task, generation) -> the admission's hosted member check
        self.workspace_for_task = workspace_for_task
        self.callbacks = {}
        binding = json.dumps([room_id, member_id, profile], separators=(',', ':'))
        self.creation_id = 'hosted:' + hashlib.sha256(binding.encode()).hexdigest()
        from persistence.authority.bindings import local_session_id
        self.ref = SessionRef(authority.profile_id, local_session_id(
            authority.profile_id, principal.subject, self.creation_id))

    def _call(self, operation, **params):
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is self.loop:
            raise AuthorityRefusal('invalid_params')
        if not self.loop.is_running():
            raise AuthorityRefusal('runtime_draining')
        future = asyncio.run_coroutine_threadsafe(self._dispatch(operation, params), self.loop)
        # A timeout is ambiguous: never cancel an admission or claim not_admitted.
        return future.result(self.timeout)

    async def _dispatch(self, operation, params):
        from gateway.session_authorities import async_owner_scope, owner_scope
        if operation in HOSTED_OBSERVATIONS:
            async with async_owner_scope(self.authority):
                return await self._dispatch_owned(operation, params)
        with owner_scope(self.authority):
            return await self._dispatch_owned(operation, params)

    async def _dispatch_owned(self, operation, params):
        if (params.get('profile', self.profile) != self.profile
                or self.principal.profile_id != self.authority.profile_id):
            raise AuthorityRefusal('profile_mismatch')
        if (params.get('source', 'bot_room') != 'bot_room'
                or params.get('session_id', self.ref.session_id) != self.ref.session_id
                or params.get('title', f'Group: {self.room_id}') != f'Group: {self.room_id}'):
            raise AuthorityRefusal('permission_denied')
        task, generation = params.get('task'), params.get('execution_generation')
        if operation == 'submit' and (not isinstance(task, HostedTaskIdentity)
                or task.room_id != self.room_id or type(generation) is not int or generation < 1):
            raise AuthorityRefusal('invalid_params')
        handler = getattr(self, '_' + operation)
        if operation in HOSTED_OBSERVATIONS:
            return await asyncio.to_thread(self._observe, operation, handler, params)
        if self.authorizer(operation, task, generation) is not True:
            raise AuthorityRefusal('permission_denied')
        return await handler(params)

    async def _resolve_exact(self, params):
        if authority_persistence(self.authority).sessions.get(self.ref.session_id) is None:
            return None
        return await self._resume(params)

    async def _create(self, params):
        store = authority_persistence(self.authority)
        if store.sessions.get(self.ref.session_id) is not None:
            return await self._resume(params)
        from gateway.run import _load_gateway_config, _resolve_gateway_model
        from gateway.session_policy import build_policy
        from gateway.session_local import commit_local_session, stage_local_session
        from gateway.session_local_recovery import restore_local_session
        from gateway.session_runtime_workers import tracked_write
        from agent.skill_utils import parse_config_string_list
        private = {}
        config = _load_gateway_config()
        # A room has no clarification reply (group controls expose approvals only), so a member
        # turn that called clarify would block for clarify_timeout with its question unseen. As
        # for cron, freeze it out; the member asks its question in the room reply instead.
        agent = dict(config.get('agent') or {})
        agent['disabled_toolsets'] = sorted(
            set(parse_config_string_list(agent.get('disabled_toolsets'))) | {'clarify'})
        policy = build_policy({'source': 'gui'}, {**config, 'agent': agent}, private_secrets=private)
        policy = replace(policy, source='bot_room', platform='bot_room',
                         model=policy.model or _resolve_gateway_model(policy.config()),
                         toolsets=tuple(sorted(set(policy.toolsets) | {'bot_room'})))
        staged = stage_local_session(self.authority, self.principal, {'request_id': self.creation_id},
                                     trusted_policy=policy, trusted_secrets=private)
        # Creation commit and label run off the owner loop (N90); a concurrent duplicate converges.
        if isinstance(staged, dict):
            await tracked_write(self.authority, partial(
                commit_local_session, store, epoch=self.authority.epoch, receipt=staged))
            restore_local_session(self.authority, staged['session_id'])
        await tracked_write(self.authority, partial(
            store.hosted_rooms.label_room_session, epoch=self.authority.epoch, session_id=self.ref.session_id,
            title=f'Group: {self.room_id}'))
        return await self._resume(params)

    async def _resume(self, params):
        await self.authority.resolve(self.principal, self.ref)
        return {'session_id': self.ref.session_id, 'title': f'Group: {self.room_id}'}

    def _rows(self, *, pending_only=False):
        """The member session's hosted admissions, oldest first. Finished ones stay for good, so a poll
        asks for the pending ones and reads any finished one it needs by id (``_finished``)."""
        self.authority.authorize(self.principal, self.ref, 'session:read')
        return self._hosted_rows(authority_persistence(self.authority).admissions.list(
            session_id=self.ref.session_id, pending_only=pending_only))

    def _finished(self, *, task=None, generation=None):
        """The finished admissions a poll still has to report: the one of attempt *generation* of *task*
        when it is given, else those whose callback waits here."""
        self.authority.authorize(self.principal, self.ref, 'session:read')
        admissions = authority_persistence(self.authority).admissions
        if task is not None:
            found = admissions.match(session_id=self.ref.session_id, request_id=hosted_request_id(task, generation))
        else:
            found = [row for row in map(lambda key: admissions.get(admission_id=key), tuple(self.callbacks))
                     if row is not None]
        return [entry for entry in self._hosted_rows(found) if entry[0]['status'] == 'terminal']

    def _hosted_rows(self, records):
        from gateway.session_authority import admission_row
        rows = [admission_row(record) for record in records]
        result = []
        for row in rows:
            if not same_owner(row['principal_id'], self.principal.subject) or not row['request_id'].startswith('hosted:'):
                continue
            try:
                task, generation = json.loads(row['request_id'][7:])
                identity = HostedTaskIdentity(**task)
                if identity.room_id != self.room_id or type(generation) is not int:
                    raise ValueError('invalid hosted identity')
            except (TypeError, ValueError, KeyError) as exc:
                raise AuthorityRefusal('storage_unavailable') from exc
            result.append((row, identity, generation))
        return result

    def _terminal(self, row, task, generation, *, notify=True):
        from gateway.session_results import admission_result
        saved = admission_result(authority_persistence(self.authority), row['admission_id'])
        # Unknown discard and queued cancellation never ran: no result exists to recover.
        if saved is None and row['outcome'] not in _RESULTLESS_OUTCOMES:
            raise AuthorityRefusal('storage_unavailable')
        value = saved['result'] if saved is not None else {}
        status = {'completed': 'settled', 'interrupted': 'cancelled', 'cancelled': 'cancelled'}.get(row['outcome'], 'failed')
        receipt = {'status': status, 'text': value.get('final_response', ''),
                   'message_id': row['admission_id'], 'settlement_id': row['admission_id'],
                   'task_id': task.task_id, 'execution_generation': generation}
        live = self.authority.sessions.get(self.ref.session_id)
        tools, omitted = live.event_stream.tool_records_for(row['generation']) if live is not None else ([], 0)
        if tools:
            receipt['tools'] = tools  # display-only: the room shows them under the reply, never to a model
            if omitted:
                receipt['tools_omitted'] = omitted
        if status == 'settled':
            descriptor = describe(authority_persistence(self.authority), session_id=self.ref.session_id,
                                  admission_id=row['admission_id'])
            if descriptor is not None:
                receipt['room_followup'] = descriptor
        callback = self.callbacks.pop(row['admission_id'], None)
        if callback is not None and notify:
            callback(receipt)
        return receipt

    def _observe(self, operation, handler, params):
        from gateway.session_authorities import require_serving
        require_serving(self.authority)
        if ('session:read' not in self.principal.capabilities
                or self.authorizer(operation, None, None) is not True):
            raise AuthorityRefusal('permission_denied')
        task = observation_task(self.room_id, params)
        request_id = hosted_request_id(asdict(task), params.get('execution_generation'))
        store = authority_persistence(self.authority)
        # The producer already derives the room member's session ID from the owner.
        # Check its durable owner too, without restoring a cold session or touching idle timers.
        session = store.sessions.get(self.ref.session_id)
        if session is None:
            raise AuthorityRefusal('not_found')
        if session.source != 'bot_room' or not same_owner(session.user_id, self.principal.subject):
            raise AuthorityRefusal('permission_denied')
        row = store.admissions.find(principal_id=self.principal.subject, session_id=self.ref.session_id,
                                    request_id=request_id)
        return handler(store, row, params)

    def _room_observe(self, store, row, params):
        if row is None:
            return None
        cohort = (describe(store, session_id=self.ref.session_id, admission_id=row.admission_id)
                  if row.status == 'terminal' and row.outcome == 'completed' else None)
        return {
            'children': child_activity(store, session_id=self.ref.session_id, admission_id=row.admission_id),
            **({'room_followup': cohort} if cohort is not None else {}),
        }

    def _workspace_move(self, task):
        from agent.runtime_cwd import resolve_agent_cwd
        from gateway.session_mutation_policy import workspace_terminal
        from gateway.session_policy import restore_policy
        if self.workspace_for_task is None:
            return None
        cwd = self.workspace_for_task(task)
        if cwd is None:
            return None  # The room has never selected a folder.
        # An explicit reset uses the same profile-scoped default as _create.
        cwd = cwd or str(resolve_agent_cwd())
        if not Path(cwd).is_absolute() or not Path(cwd).is_dir():
            raise RoomWorkspaceUnavailable()
        store = authority_persistence(self.authority)
        sid = self.ref.session_id
        row = store.sessions.get(sid)
        policy = restore_policy(store.bindings.receipt(sid).policy)
        if policy.source != 'bot_room':
            raise AuthorityRefusal('permission_denied')
        if policy.cwd == cwd and json.loads(policy.terminal_json) == workspace_terminal(policy, cwd, store.scope.profile_dir):
            return None
        return {'session_id': sid, 'request_id': 'room-workspace:' + uuid.uuid4().hex,
                'expected_revision': row.runtime_revision, 'expected_generation': row.runtime_generation,
                'operation': 'workspace', 'payload': {'cwd': cwd}}

    async def _prepare_workspace(self, task):
        from gateway.session_mutations import mutate_session
        from persistence.core.errors import MUTATION_GUARD_REFUSALS
        # Refresh a stale revision once. Only explicit pre-admission refusals
        # can be retried safely. A lost submit reply remains ambiguous.
        for attempt in range(2):
            move = await asyncio.to_thread(self._workspace_move, task)
            if move is None:
                return
            try:
                await mutate_session(self.authority, self.principal, self.ref, move)
                return
            except MUTATION_GUARD_REFUSALS as exc:
                raise RoomWorkspaceBusy() from exc
            except AuthorityRefusal as exc:
                if exc.reason in {'revision_conflict', 'stale_generation'} and attempt == 0:
                    continue
                if exc.reason in {'revision_conflict', 'stale_generation', 'session_busy'}:
                    raise RoomWorkspaceBusy() from exc
                if exc.reason in {'invalid_params', 'workspace_unavailable'}:
                    raise RoomWorkspaceUnavailable() from exc
                raise

    async def _submit(self, params):
        task, generation = params['task'], params['execution_generation']
        request_id = hosted_request_id(asdict(task), generation)
        # Refuse unknown before submit: submit itself schedules the queue on retries.
        rows = self._rows(pending_only=True)
        if any(row['status'] == 'unknown' for row, _, _ in rows):
            raise AuthorityRefusal('unknown_execution')
        # Commit the room member's frozen policy before admission. A failed
        # move must never let the turn run against the previous project.
        if self.workspace_for_task and not authority_persistence(self.authority).admissions.match(
                session_id=self.ref.session_id, request_id=request_id):
            await self._prepare_workspace(task)
        from gateway.session_hosted_attachments import prepare_before_submit, submission_payload
        from gateway.session_ingress_media import capture_lease
        # One lease from capture through the admission commit: documents ride in the prompt text,
        # so submit's own lease does not hold them, and an older row's release could unlink a
        # shared content-addressed capture in between.
        reference = params.get('room_followup')
        prompt = await asyncio.to_thread(prepare_before_submit, partial(
            followup_prompt, authority_persistence(self.authority), self.ref.session_id, self.principal.subject,
            task, params['prompt'], reference)) if reference is not None else params['prompt']
        with capture_lease():
            payload = await asyncio.to_thread(prepare_before_submit, partial(
                submission_payload, self, prompt, params.get('attachments')))
            hosted = self.hosted_guard(task, generation) if self.hosted_guard is not None else None
            receipt = await self.authority.submit(self.principal, Submission(
                request_id, self.ref, payload, 'queue'), hosted=hosted)
        self.callbacks[receipt.admission_id] = params['on_terminal']
        if receipt.status in {'queued', 'started'}:
            waiter = self.authority.waiters.get(receipt.admission_id)
            if waiter is None:
                waiter = self.loop.create_future()
                self.authority.waiters[receipt.admission_id] = waiter
            waiter.add_done_callback(lambda done: self._completed(receipt.admission_id, done))
        if receipt.status == 'terminal':
            for row, identity, gen in self._finished():
                if row['admission_id'] == receipt.admission_id:
                    self._terminal(row, identity, gen)
        return asdict(receipt)

    def _completed(self, admission_id, future):
        if future.cancelled() or admission_id not in self.callbacks:
            return
        if future.exception() is not None:
            # A paused FIFO remains queued/unknown; polling or an explicit
            # resolution will publish its eventual durable terminal outcome.
            return
        if self.authorizer('terminal', None, None) is not True:
            self.callbacks.pop(admission_id, None)
            return
        for row, task, generation in self._finished():
            if row['admission_id'] == admission_id:
                self._terminal(row, task, generation)

    async def _history(self, params):
        from gateway.session_local_recovery import local_history, prepare_history
        # Authorize (restoring a cold room session) before the read names its live entry, and again after
        # the await (``_rows``): a delete in between answers not_found, never a KeyError.
        self.authority.authorize(self.principal, self.ref, 'session:read')
        prepared = await prepare_history(self.authority, self.ref)
        rows = self._rows()
        history = self.authority.unless_deleted(
            self.ref, lambda: list(local_history(self.authority, self.ref, prepared)))
        for row, task, generation in rows:
            if row['status'] == 'terminal':
                receipt = self._terminal(row, task, generation)
                history.append({**receipt, 'role': 'assistant', 'content': receipt['text']})
        return history

    async def _results(self, params):
        """Terminal receipts only, never the transcript: one bounded response line.

        ``admission_ids`` narrows the read to the caller's pending callbacks. Each text
        keeps just over the driver's persisted bound, so its own truncation (and notice)
        is unchanged; newest receipts win the byte budget and the rest follow next poll.
        ``attempt`` (``[task identity, generation]``) reads only that attempt's receipt.
        """
        attempt = params.get('attempt')
        if attempt is not None and not (isinstance(attempt, (list, tuple)) and len(attempt) == 2
                                        and isinstance(attempt[0], dict) and type(attempt[1]) is int):
            raise AuthorityRefusal('invalid_params')
        wanted = params.get('admission_ids')
        if wanted is not None and (not isinstance(wanted, list) or len(wanted) > 256
                                   or not all(isinstance(i, str) and i for i in wanted)):
            raise AuthorityRefusal('invalid_params')
        from tui_gateway.hosted_room_driver import MAX_TERMINAL_TEXT_BYTES
        receipts, used = [], 0
        rows = self._rows() if attempt is None else self._finished(task=attempt[0], generation=attempt[1])
        for row, task, generation in reversed(rows):
            if row['status'] != 'terminal' or (wanted is not None and row['admission_id'] not in wanted):
                continue
            receipt = self._terminal(row, task, generation)
            raw = receipt['text'].encode('utf-8')
            if len(raw) > MAX_TERMINAL_TEXT_BYTES:
                receipt['text'] = raw[:MAX_TERMINAL_TEXT_BYTES + 4].decode('utf-8', 'ignore')
            used += len(json.dumps(receipt))
            if receipts and used > _RESULTS_BUDGET_BYTES:
                break
            receipts.append(receipt)
        return receipts[::-1]

    async def _info(self, params):
        # Pending first: a turn that settles between the two reads is still running in this answer and delivered by the
        # next. The other way round it would be in neither, and a room recovering it would give its answer up.
        pending = self._rows(pending_only=True)
        still_running = {row['admission_id'] for row, _, _ in pending}
        for row, task, generation in self._finished():
            if row['admission_id'] not in still_running:
                self._terminal(row, task, generation)
        current = next(iter(pending), None)
        result = {'active': current is not None and current[0]['status'] != 'unknown',
                  'task_id': current[1].task_id if current else None,
                  'execution_generation': current[2] if current else None,
                  'status': current[0]['status'] if current else 'idle'}
        live = self.authority.sessions.get(self.ref.session_id)
        if current is not None and current[0]['status'] == 'started' and live is not None:
            # The member's current tool and last frame, for the room's "scout · terminal · 7s".
            result.update(live.event_stream.progress_for(current[0]['generation']))
        snapshot = await self.authority.attach(self.principal, self.ref, history=False)  # prompts only
        if snapshot.prompts:
            prompt = next((p for p in snapshot.prompts if p.get('kind') == 'approval'), None)
            if prompt:
                result.update(status='waiting_for_approval', pending_approval={
                    **prompt, 'request_id': prompt['prompt_id'],
                    'choices': [c for c in prompt['choices'] if c in {'once', 'deny'}]})
        return result

    async def _interrupt(self, params):
        rows = self._rows()
        current = next(((row, task) for row, task, _ in rows if row['status'] in {'started', 'unknown', 'queued'}), None)
        if current is None or current[1].task_id != params['expected_task_id']:
            raise AuthorityRefusal('stale_generation')
        row, _ = current
        if row['status'] == 'unknown':
            raise AuthorityRefusal('unknown_execution')
        if row['status'] == 'queued':
            row = await self.authority.cancel_or_claimed(self.principal, self.ref, row['admission_id'])
        if row is not None:
            await self.authority.interrupt(self.principal, self.ref, row['generation'])
        return {'interrupted': True, 'status': 'interrupted'}

    async def _withdraw(self, params):
        """The room cancelled this attempt before it ran: cancel its admission still queued here, so the
        member's queue and its viewers stop showing it (#150885). A row the drain already claimed is
        left to the attempt's own Stop."""
        generation = params['execution_generation']
        if type(generation) is not int or generation < 1 or not isinstance(params.get('expected_task_id'), str):
            raise AuthorityRefusal('invalid_params')
        withdrawn = 0
        for row, task, hosted_generation in self._rows():
            if (row['status'] == 'queued' and task.task_id == params['expected_task_id']
                    and hosted_generation == generation):
                if await self.authority.cancel_or_claimed(self.principal, self.ref, row['admission_id']) is None:
                    withdrawn += 1
        return {'withdrawn': withdrawn}

    async def _discard(self, params):
        generation = params['execution_generation']
        if type(generation) is not int or generation < 1:
            raise AuthorityRefusal('invalid_params')
        matches = [(row, task) for row, task, hosted_generation in self._rows()
                   # A terminal row is an earlier discard's committed outcome (interrupted, or the retained
                   # answer it recovered): replaying the exact call returns that same receipt.
                   if row['status'] in {'unknown', 'terminal'}
                   and task.task_id == params['expected_task_id']
                   and hosted_generation == generation]
        if len(matches) != 1:
            raise AuthorityRefusal('stale_generation')
        row, task = matches[0]
        # The public fence is hosted; the canonical CAS uses its own generation.
        if row['status'] == 'unknown':
            await self.authority.resolve_unknown(
                self.principal, self.ref, row['admission_id'], row['generation'])
            # Resolution commits a retained captured answer as ``completed``, not interrupted:
            # report the outcome it committed, so the room settles that answer, never a cancel.
            row = next(r for r, _, _ in self._rows() if r['admission_id'] == row['admission_id'])
        # The discarding caller settles the room task from this reply. The attempt's own terminal
        # callback would settle it a second time and, for a local member, re-enter the room's
        # preparation from the loop while the caller waits on this reply.
        return {**self._terminal(row, task, generation, notify=False), 'discarded': True}

    async def _approve(self, params):
        if params['choice'] not in {'once', 'deny'}:
            raise AuthorityRefusal('invalid_params')
        snapshot = await self.authority.attach(self.principal, self.ref, history=False)  # prompts only
        prompt = next((p for p in snapshot.prompts if p.get('prompt_id') == params['request_id']
                       and p.get('kind') == 'approval'), None)
        if prompt is None:
            raise AuthorityRefusal('stale_generation')
        return await self.authority.respond(self.principal, self.ref,
            snapshot.handle.execution_generation, params['request_id'], {'choice': params['choice']})

    def resolve_exact(self, *, profile, title, source):
        return self._call('resolve_exact', profile=profile, title=title, source=source)

    def create(self, *, profile, title, source):
        return self._call('create', profile=profile, title=title, source=source)

    def resume(self, *, profile, session_id, source):
        return self._call('resume', profile=profile, session_id=session_id, source=source)

    def submit(self, *, profile, session_id, prompt, source, task, execution_generation, on_terminal,
               member_id=None, attachments=None, room_followup=None):
        # One producer per member binding: a task for another member reached the wrong producer.
        if member_id is not None and member_id != self.member_id:
            raise AuthorityRefusal('permission_denied')
        return self._call('submit', profile=profile, session_id=session_id, source=source,
                          prompt=prompt, task=task, execution_generation=execution_generation, on_terminal=on_terminal,
                          attachments=attachments, **({'room_followup': room_followup} if room_followup is not None else {}))

    def room_observe(self, *, task_id, execution_generation, thread_id, turn_id):
        return self._call('room_observe', task_id=task_id, execution_generation=execution_generation,
                          thread_id=thread_id, turn_id=turn_id)

    def history(self, *, profile, session_id, source):
        return self._call('history', profile=profile, session_id=session_id, source=source)

    def results(self, *, profile, session_id, source, admission_ids=None, attempt=None):
        return self._call('results', profile=profile, session_id=session_id, source=source,
                          admission_ids=admission_ids, **({'attempt': attempt} if attempt is not None else {}))

    def info(self, *, profile, session_id, source):
        return self._call('info', profile=profile, session_id=session_id, source=source)

    def interrupt(self, *, profile, session_id, source, expected_task_id):
        return self._call('interrupt', profile=profile, session_id=session_id, source=source, expected_task_id=expected_task_id)

    def discard(self, *, profile, session_id, source, expected_task_id, execution_generation):
        return self._call('discard', profile=profile, session_id=session_id, source=source,
                          expected_task_id=expected_task_id, execution_generation=execution_generation)

    def withdraw(self, *, profile, session_id, source, expected_task_id, execution_generation):
        return self._call('withdraw', profile=profile, session_id=session_id, source=source,
                          expected_task_id=expected_task_id, execution_generation=execution_generation)

    def approve(self, *, session_id, request_id, choice):
        return self._call('approve', session_id=session_id, request_id=request_id, choice=choice)

"""Exact operator controls for canonical hosted attempts, never legacy replay."""
from gateway import hosted_room_driver as tasks
from persistence.core.errors import AuthorityRefusal
from tui_gateway.hosted_room_driver import HostedRoomBinding, discarded_receipt
from tui_gateway.hosted_room_prepare_stall import RETRY_TASK_PREFIX
from tui_gateway.hosted_room_service import attempt_action, task_member_id

_GRANT_ERRORS = frozenset({'invalid_room_grant', 'room_reauthorization_required'})


class HostedControls:
    def _control_task(self, room_id, member_id, task_id, execution_generation):
        if (type(execution_generation) is not int or execution_generation < 1
                or not isinstance(member_id, str) or not member_id
                or not isinstance(task_id, str) or not task_id):
            raise AuthorityRefusal('invalid_params')
        gateway, epoch = self._owned_authority(room_id)
        task = next((t for t in tasks.list_tasks(self.store, placement=self.placement, room_id=room_id)
                     if t['identity'].task_id == task_id), None)
        if (task is None or task['execution_generation'] != execution_generation
                or task_member_id(task) != member_id):
            raise AuthorityRefusal('stale_generation')
        if not any(m.get('member_id') == member_id
                   and m.get('profile') == task['payload']['target_profile']
                   for m in self._room(room_id)['members']):
            raise AuthorityRefusal('permission_denied')
        return task, HostedRoomBinding(room_id, gateway, epoch)

    def discard_room_task(self, room_id, *, member_id, task_id, execution_generation):
        with self._policy_lock:
            task, binding = self._control_task(room_id, member_id, task_id, execution_generation)
            cancel_id = f'discard:{execution_generation}'
            if task['status'] == 'cancelled' and task.get('cancel_id') == cancel_id:
                return task
            if not self._member_is_peer(room_id, member_id):
                return self._discard_local(binding, task, cancel_id)
        # The member's gateway is asked over the network: never under the policy lock.
        return self._discard_peer(binding, task, cancel_id)

    def _discard_local(self, binding, task, cancel_id):
        if task['status'] not in {'indeterminate', 'deferred'}:
            raise AuthorityRefusal('stale_generation')
        rpc = self._resolve_member_transport(binding, task)
        profile = task['payload']['target_profile']
        ref = getattr(rpc, 'ref', None)
        # A cross-profile owner transport has no cached ref until it resolves
        # the canonical room session.
        session_id = ref.session_id if ref is not None else self.runtime._resume_exact(
            rpc, binding.room_id, profile)
        # Canonical receipt commits first. If the driver write fails, exact
        # RPC replay must recover it rather than invent another execution.
        discarded = {}
        if session_id is not None:
            try:
                discarded = rpc.discard(profile=profile, source='bot_room', session_id=session_id,
                                        expected_task_id=task['identity'].task_id,
                                        execution_generation=task['execution_generation'])
            except AuthorityRefusal as exc:
                if exc.reason != 'stale_generation':
                    raise
                # The canonical session has no receipt for this deferred task.
                # It is safe to retire only when its live admission belongs to a
                # different task (or there is no admission at all).
                info = rpc.info(profile=profile, source='bot_room', session_id=session_id)
                if info.get('task_id') == task['identity'].task_id:
                    raise
        lease = self.runtime._ensure_lease(binding)
        if task['status'] == 'deferred':
            # A deferred row cannot settle directly. Reopen it only after the
            # canonical, exact discard has accepted this same unknown admission;
            # this does not submit or requeue the original prompt.
            task = self.runtime._fenced(tasks.reopen_deferred_task, binding, task, lease)
        # Resolving the lost attempt may commit its retained answer: settle and publish that.
        receipt = discarded_receipt(discarded or {}, task)
        if receipt is not None:
            result = self.runtime._resolve_indeterminate(binding, task, lease, receipt)
        else:
            result = self.runtime._fenced(tasks.resolve_indeterminate_cancellation,
                binding, task, lease, cancel_id=cancel_id)
        self.runtime._set_blocked(binding.room_id, False)
        self.runtime.wakeup()
        return result

    def _discard_peer(self, binding, task, cancel_id):
        """Discard a deferred peer turn the way Disband ends it, since its member's gateway may still
        run it, and never start it there: the member's gateway is asked which run this turn's
        admission key started, closing the key when it started none (``close_peer_admission``). A
        closed key settles the turn at once. A found run is stopped, and the turn settles only once
        that gateway confirms the run ended. A member gateway that is unreachable, or too old to
        answer that question, keeps the turn: nothing here can prove what it did with the admission."""
        from tui_gateway.hosted_room_peer_http import PeerRunsHTTPError
        if task['status'] != 'deferred':
            raise AuthorityRefusal('unsupported_operation')
        try:
            closed = self.close_peer_admission(binding, task)
        except PeerRunsHTTPError as exc:
            if exc.error_code in _GRANT_ERRORS:
                raise AuthorityRefusal(exc.error_code) from exc
            if exc.status_code in {404, 405}:
                raise AuthorityRefusal('peer_unreachable', detail=(
                    "the member's gateway is too old to confirm this turn never started; "
                    'update it, then Discard again')) from exc
            raise AuthorityRefusal('peer_unreachable') from exc
        except RuntimeError as exc:  # no live route to the member's gateway
            raise AuthorityRefusal('peer_unreachable') from exc
        if not closed and not self._stop_deferred_peer(binding.room_id, task):
            raise AuthorityRefusal('session_busy', detail=(
                "the member's gateway has not confirmed this turn's run stopped; Discard again once it has"))
        result = tasks.cancel_task(self.store, task['identity'], placement=self.placement, cancel_id=cancel_id,
                                   expected_cancel_generation=task['cancel_generation'],
                                   clock=self.runtime.clock)
        self.runtime.wakeup()
        return result

    def retry_room_task(self, room_id, *, member_id, task_id, execution_generation):
        if isinstance(task_id, str) and task_id.startswith(RETRY_TASK_PREFIX):
            # A stalled room preparation, not an attempt: the shared service retries it.
            return super().retry_room_task(
                room_id, task_id=task_id, member_id=member_id, execution_generation=execution_generation)
        local = not self._member_is_peer(room_id, member_id)
        if local:
            # Every daemon is asked before the policy lock (a reverse RPC under it deadlocks real
            # gateways); a deferred turn is never admitted meanwhile, and the requeue is fenced.
            self._local_retry_probe(room_id, member_id, task_id, execution_generation)
        with self._policy_lock:
            task, binding = self._control_task(room_id, member_id, task_id, execution_generation)
            # Unknown is not non-admission. Never advance its hosted generation
            # while leaving the canonical unknown head behind it.
            if task['status'] == 'indeterminate':
                raise AuthorityRefusal('unknown_execution')
            if task['status'] != 'deferred':
                raise AuthorityRefusal('stale_generation')
            if local:
                lease = self.runtime._ensure_lease(binding)
                return self.runtime._requeue(tasks.requeue_deferred_task, task, lease, room_id)
        return self._retry_peer(binding, task)

    def _local_retry_probe(self, room_id, member_id, task_id, execution_generation):
        """Refuse Retry while any home could still run this generation. A turn from before attempt
        homes were recorded may run at an older home of its profile, which must first answer that
        it holds nothing; then the home the Stop is asked at must be idle (unless it is gone)."""
        from gateway.session_hosted_member_homes import moved_attempt_gone, unsettled_legacy_homes
        task, binding = self._control_task(room_id, member_id, task_id, execution_generation)
        if task['status'] != 'deferred':
            return  # refused under the lock
        held = unsettled_legacy_homes(self, room_id, task)
        if held:
            raise AuthorityRefusal('session_busy', field='home', detail=(
                f'an older home of this profile may still run this turn: {held[0]}'))
        if moved_attempt_gone(self, room_id, task):
            return
        rpc, profile = self._resolve_member_transport(binding, task), task['payload']['target_profile']
        ref = getattr(rpc, 'ref', None)
        # A fresh transport to another profile's daemon learns its session id by resolving it.
        session_id = ref.session_id if ref is not None else self.runtime._resume_exact(rpc, room_id, profile)
        if session_id is None:
            return  # that daemon answered: no room session, nothing runs
        info = rpc.info(profile=profile, source='bot_room', session_id=session_id)
        if info.get('status') == 'unknown':
            raise AuthorityRefusal('unknown_execution')
        if info.get('active'):
            raise AuthorityRefusal('session_busy')

    def _retry_peer(self, binding, task):
        """A member on another gateway may still hold this generation: replay it under its own key
        first, never start another (``HostedRoomRuntime._retry_deferred``). Called outside the
        policy lock, since it waits on the member's gateway."""
        from tui_gateway.hosted_room_peer_http import PeerRunsHTTPError
        try:
            try:
                return self.runtime.retry_indeterminate(
                    task['identity'], execution_generation=task['execution_generation'])
            except PeerRunsHTTPError as exc:
                # A lost Discard reply leaves this attempt deferred. Only a confirmed closed
                # key proves cancellation; a conflicting admitted run must keep the turn.
                if exc.error_code != 'idempotency_key_conflict' or not self.close_peer_admission(binding, task):
                    raise
                result = tasks.cancel_task(self.store, task['identity'],
                    placement=self.placement, cancel_id=f"discard:{task['execution_generation']}",
                    expected_cancel_generation=task['cancel_generation'], clock=self.runtime.clock)
                self.runtime.wakeup()
                return result
        except PeerRunsHTTPError as exc:
            raise AuthorityRefusal(
                exc.error_code if exc.error_code in _GRANT_ERRORS else 'peer_unreachable') from exc

    def _attempt_actions(self, room_id, tasks_shown):
        """Exact controls on this gateway: Discard an unknown attempt, Retry a deferred one. A peer
        member's unknown attempt is the peer's to control; its deferred one offers Retry and Discard.
        Reads only the rows ``status`` already selected."""
        actions = []
        for task in tasks_shown:
            if task['status'] not in {'indeterminate', 'deferred'}:
                continue
            peer = self._member_is_peer(room_id, task_member_id(task))
            if task['status'] == 'indeterminate' and peer:
                continue
            actions.append(attempt_action('discard' if task['status'] == 'indeterminate' else 'retry', task))
            if peer or task['status'] == 'deferred':
                actions.append(attempt_action('discard', task))
        return actions

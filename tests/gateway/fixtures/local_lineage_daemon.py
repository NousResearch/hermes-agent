"""Pause only after a real reset or a stored compression-lineage handoff and durable queued admission.

Compaction no longer rotates sessions; the handoff is published straight through the persistence lineage API, as
releases before in-place-only compaction stored it, so a cold daemon still recovers such a lineage."""
import copy
import os
import runpy
import signal
from types import SimpleNamespace

from approval.yolo import with_session_yolo
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from session_rules.recovery import without_projected_orphans
from session_rules.session_ids import new_session_id
from gateway.session_authority import SessionAuthority, admission_row
from tests.fixtures.storage_read import conversation

schedule = SessionAuthority._schedule


def boundary(self, ref):
    store = self.persistence
    pending = [admission_row(record) for record in store.admissions.list(session_id=ref.session_id)]
    text = pending[-1]['payload'].get('text') if pending else None
    if text in {'RECOVER_RESET', 'TAMPERED_QUEUE'}:
        return
    if text == 'RECOVER_SAFE':
        for logical_id, live in self.sessions.items():
            agent = self.agent(SimpleNamespace(session_id=logical_id))
            if agent is None:
                continue
            if agent.model == 'frozen-reset':
                self.runner.session_store.reset_session(live.route)
                continue
            old = agent.session_id
            holder = 'lineage-fixture'
            assert store.coordination.try_acquire_compression_lock(session_id=old, holder=holder)
            try:
                history = without_projected_orphans(copy.deepcopy(conversation(store, old)))
                child = CompressionChild(
                    session_id=new_session_id(), source=store.sessions.get(old).source, model=agent.model,
                    model_config=with_session_yolo(agent._session_init_model_config, old),
                    system_prompt=agent._cached_system_prompt or '')
                store.lineage.publish_compression_child(
                    old, child, [NewMessage.from_live(m) for m in history], compression_lock_holder=holder,
                    require_lease_refresh=True, lease_ttl_seconds=300)
            finally:
                store.coordination.release_compression_lock(session_id=old, holder=holder)
        os.kill(os.getpid(), signal.SIGSTOP)
    return schedule(self, ref)


SessionAuthority._schedule = boundary
runpy.run_module('gateway.run', run_name='__main__')

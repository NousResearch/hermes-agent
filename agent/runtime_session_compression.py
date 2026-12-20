"""Concrete worker compression APIs; scope and receipts stay in RuntimeSessionStore."""
import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable
    from threading import RLock
    from typing import Any

logger = logging.getLogger(__name__)

from agent.conversation_compression_archive import compaction_storage_message


def _handoff_rows(messages):
    """Project live compaction dicts onto the owner's closed handoff fields.

    Micro-compaction and proactive prune hand over the live list, whose dicts carry worker-local
    bookkeeping (``_db_persisted``, ``_micro_compact_marker``, a tool row's wire ``name``, risk tags)
    that SessionDB's insert simply never reads. The owner's boundary stays closed; sending those keys
    would fail the receipt and leave the journal stuck pending, refusing every later write.
    """
    from persistence.workers.vocabulary import HANDOFF_MESSAGE_FIELDS
    return [{k: v for k, v in m.items() if k in HANDOFF_MESSAGE_FIELDS} if isinstance(m, dict) else m
            for m in messages]


# What the owner's held-row compare (held_row_mismatches) reads from a row that carries its stored
# digest: the row is addressed by _row_id or message_uid and compared by the digest alone.
_CAS_DIGEST_FIELDS = ('role', '_row_id', 'message_uid', '_db_persisted', '_db_row_snapshot')


def _held_cas_row(message):
    """One held row for ``held_for_cas``. A row with a stored-row digest travels as its identity and
    digest only, since the owner compares nothing else for it; sending its body too doubled a
    prune's receipt and could push it past the journal cap (#150588). A persisted row without a
    digest keeps its handoff body, which is what the owner compares then. Unpersisted rows are
    dropped by the caller: the owner skips them."""
    from persistence.workers.vocabulary import HANDOFF_MESSAGE_FIELDS
    if isinstance(message.get('_db_row_snapshot'), str):
        return {k: message[k] for k in _CAS_DIGEST_FIELDS if k in message}
    return {k: v for k, v in message.items() if k in HANDOFF_MESSAGE_FIELDS or k == '_db_persisted'}


class RuntimeSessionCompressionMixin:
    if TYPE_CHECKING:
        # RuntimeSessionStore owns the transport, journal lock and receipt operations.
        compaction_prompt: bool
        rpc: Callable[..., dict]
        scope: dict[str, Any]
        journal: dict[str, Any]
        lock: RLock

        def _session(self, session_id): ...
        def _apply(self, operation, payload) -> dict: ...
        def update_system_prompt(self, session_id, system_prompt): ...

    def _append_compression_messages(self, session_id, messages, compression_lock_holder,
                                     turn_lease_holder, turn_lease_ttl_seconds):
        self._session(session_id)
        result = self._apply('compression.append', dict(messages=messages,
            compression_lock_holder=compression_lock_holder, turn_lease_holder=turn_lease_holder,
            turn_lease_ttl_seconds=turn_lease_ttl_seconds))
        from agent.runtime_session_store import apply_row_annotations
        apply_row_annotations(messages, result['annotations'])
        return result['count']

    def get_session(self, session_id):
        if session_id != self.scope['session_id']:
            from agent.runtime_session_store import WorkerPersistenceError
            ids = self._apply('compression.lineage', {'target': self.scope['session_id']})['readable_ids']
            if session_id not in ids:
                raise WorkerPersistenceError('permission_denied')
        return self._apply('compression.context', {'target': session_id})['session']

    def get_compression_lineage(self, session_id):
        return self._apply('compression.lineage', {'target': session_id})['lineage']

    def get_conversation_root(self, session_id):
        return self._apply('compression.lineage', {'target': session_id})['root']

    def get_tool_rotation_root(self, session_id):
        return self._apply('compression.lineage', {'target': session_id})['tool_root']

    def get_compression_tip(self, session_id):
        return self._apply('compression.lineage', {'target': session_id})['tip']

    def resolve_resume_session_id(self, session_id):
        return self._apply('compression.lineage', {'target': session_id})['resume']

    def declared_scope_identity(self, session_id):
        return tuple(self._apply('compression.lineage', {'target': session_id})['identity'])

    def is_explicit_fork_child(self, session_id):
        return self.declared_scope_identity(session_id)[0]

    def latest_conversation_boundary(self, session_key, source):
        return self._apply('compression.boundary', {'session_key': session_key, 'source': source})['value']

    def get_messages_as_conversation(self, session_id, include_ancestors=False, include_inactive=False,
                                     repair_alternation=False, include_row_ids=False, include_compacted=False):
        return self._apply('compression.history', dict(target=session_id, include_ancestors=include_ancestors,
            include_inactive=include_inactive, repair_alternation=repair_alternation,
            include_row_ids=include_row_ids, include_compacted=include_compacted))['messages']

    def get_active_message_watermark(self, session_id):
        self._session(session_id)
        return self._apply('compression.watermark', {})['value']

    def owner_takes_compaction_prompt(self):
        """Whether the owner serving now advertised ``system_prompt`` in ``compression.archive``. A successor
        that reattached to a detached worker was never asked, so it counts as one that did not."""
        return self.compaction_prompt and getattr(self.rpc, 'successor_epoch', None) in (None, self.scope.get('epoch'))

    def _store_prompt_after_commit(self, session_id, system_prompt):
        """An older owner's second write. The transcript is already durable, so a failure here must not
        reach the caller as an aborted compaction; the store still keeps its own failure and journal."""
        try:
            self.update_system_prompt(session_id, system_prompt)
        except Exception:  # health: allow BLE001 -- the compaction itself committed
            logger.warning('Compaction of %s committed but its system prompt was not stored', session_id, exc_info=True)

    def archive_and_compact(self, session_id, compacted_messages, model_config_patch=None,
                            watermark=None, lock_holder=None, tail_count=0, carried_messages=None,
                            covered_ids=None, unresolved_held=None, held_for_cas=None, system_prompt=None):
        self._session(session_id)
        # A carried message names an exact durable original (its _row_id) to rewind rather than
        # archive (#118900); the owner resolves identities against its own store. Held-row
        # coverage travels the same way: the owner proves it inside the commit transaction.
        carried = [compaction_storage_message(m) for m in carried_messages or [] if isinstance(m, dict)]
        unresolved = None if unresolved_held is None else [
            compaction_storage_message(m) for m in unresolved_held if isinstance(m, dict)]
        # The lease-less staleness fence (#124102): the owner re-verifies the caller's held rows
        # inside its commit transaction. The projection keeps the closed handoff fields plus the
        # persistence marker the CAS compare reads; anything else stays worker-local.
        cas = None if held_for_cas is None else [
            _held_cas_row(compaction_storage_message(m))
            for m in held_for_cas if isinstance(m, dict) and m.get('_db_persisted')]
        payload = dict(
            messages=_handoff_rows([compaction_storage_message(m) for m in compacted_messages]),
            model_config_patch=model_config_patch, watermark=watermark, lock_holder=lock_holder,
            tail_count=tail_count, carried_messages=carried, covered_ids=covered_ids,
            unresolved_held=unresolved, held_for_cas=cas)
        with self.lock:  # no adoption between reading the capability and journaling the entry it allows
            atomic = system_prompt is not None and self.owner_takes_compaction_prompt()
            if atomic:
                payload['system_prompt'] = system_prompt
            result = self._apply('compression.archive', payload)
            if system_prompt is not None and not atomic:
                self._store_prompt_after_commit(session_id, system_prompt)
        from agent.conversation_compression_archive import post_commit_annotations
        from agent.runtime_session_store import apply_row_annotations
        with post_commit_annotations():
            apply_row_annotations(compacted_messages, result['annotations'])
        # The worker's local context version (the prompt-cache clock's compaction witness): every
        # in-place rewrite archives through here, a prune or micro-compaction included.
        self.context_rewrites = getattr(self, 'context_rewrites', 0) + 1
        return result['value']

    def publish_compression_child(self, *, parent_session_id, child_session_id, source, messages,
            model=None, model_config=None, system_prompt=None, cwd=None, profile_name=None,
            compression_lock_holder=None, require_compression_lease=True, require_lease_refresh=False,
            lease_ttl_seconds=300.0, watermark=None, watermark_ceiling=None,
            excluded_tail_ids=None, excluded_tail_uids=None):
        self._session(parent_session_id)
        result = self._apply('compression.publish', dict(child_session_id=child_session_id, source=source,
            messages=_handoff_rows(messages), model=model, model_config=model_config, system_prompt=system_prompt,
            cwd=cwd, profile_name=profile_name, compression_lock_holder=compression_lock_holder,
            require_compression_lease=require_compression_lease, require_lease_refresh=require_lease_refresh,
            lease_ttl_seconds=lease_ttl_seconds, watermark=watermark, watermark_ceiling=watermark_ceiling,
            **({'excluded_tail_ids': list(excluded_tail_ids)} if excluded_tail_ids is not None else {}),
            **({'excluded_tail_uids': list(excluded_tail_uids)} if excluded_tail_uids is not None else {})))
        from agent.runtime_session_store import apply_row_annotations
        apply_row_annotations(messages, result['annotations'])

    def _compression_receipt_journal(self, candidate, result):
        assignment = result.get('worker_assignment')
        if assignment:
            from agent.runtime_session_store import WorkerPersistenceError
            if assignment['parent'] != self.scope['session_id']:
                raise WorkerPersistenceError('outbox_scope_mismatch')
            candidate = dict(candidate, scope=dict(self.scope, session_id=assignment['session_id']))
        return candidate

    def try_acquire_compression_lock(self, session_id, holder, ttl_seconds=300.0):
        self._session(session_id)
        return self._apply('compression.lock.acquire', {'holder': holder, 'ttl_seconds': ttl_seconds})['value']

    def refresh_compression_lock(self, session_id, holder, ttl_seconds=300.0):
        self._session(session_id)
        return self._apply('compression.lock.renew', {'holder': holder, 'ttl_seconds': ttl_seconds})['value']

    def reopen_orphaned_compression_session(self, session_id):
        self._session(session_id)
        return self._apply('compression.reopen', {})['value']

    def release_compression_lock(self, session_id, holder):
        self._apply('compression.cleanup', {'target': session_id, 'holder': holder})

    def get_compression_lock_holder(self, session_id):
        self._session(session_id)
        return self._apply('compression.lock.holder', {})['value']

    def record_compression_failure_cooldown(self, session_id, cooldown_until, error=None):
        self._session(session_id)
        self._apply('compression.cooldown.record', {'cooldown_until': cooldown_until, 'error': error})

    def restore_compression_failure_cooldown_row(self, session_id, snapshot):
        self._session(session_id)
        self._apply('compression.cooldown.restore', {'snapshot': snapshot})

    def clear_compression_failure_cooldown(self, session_id):
        self._session(session_id)
        self._apply('compression.cooldown.clear', {})

    def set_compression_fallback_streak(self, session_id, streak):
        self._session(session_id)
        self._apply('compression.fallback', {'value': max(0, int(streak))})

    def set_compression_ineffective_count(self, session_id, count):
        self._session(session_id)
        self._apply('compression.ineffective', {'value': max(0, int(count))})

    def set_compression_recovery_deadline(self, session_id, deadline):
        self._session(session_id)
        try:
            value = max(0.0, float(deadline or 0.0))
        except (TypeError, ValueError):
            value = 0.0
        self._apply('compression.recovery', {'value': value or None})

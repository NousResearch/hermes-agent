"""Reference implementation of ``SessionRuntimeRepository`` in memory, every verb implemented.

The verbs live in ``runtime_meta`` (epoch, picks, policy refresh, viewer closes, retirement reads, the ledger-gated ends) and ``mutation`` (``prepare_mutation``, ``mutate``), with the command handlers in ``mutation_commands`` and the guards and local snapshot in ``mutation_guards``. Every public method runs under the backend-wide lock, so a verb is one atomic step. The local policy receipt and history-control bindings are the binding reference's own stored values, so both repositories read one store.

Reference limits: ``mutate`` with ``Reset``, ``Branch`` or ``Compress`` runs its fences and then refuses ``CapabilityUnsupported`` (see ``mutation_commands``); the rewind receipt's ``target_message`` is the reference's replay projection of the row.
"""

from __future__ import annotations

import copy
from typing import Any, Mapping, Sequence

from persistence.authority.external_messages import ExternalAppendOutcome, ExternalMessage, ExternalMessageReceipt
from persistence.conversation.messages import NewMessage
from persistence.core.errors import AuthorityRefusal

from session_rules.state_compat import FEATURE_MARKER_PREFIX

from .._authority import AuthorityState, authority_state, record_retirement
from ..backend import register_repository
from ..conversation.lineage import compression_tip
from ..conversation.transcript_store import insert_rows
from .bindings_lineage import local_physical_target
from .mutation import RECEIPT_FAILPOINT, MutationMixin
from .runtime_meta import RuntimeMetaMixin

__all__ = ["RECEIPT_FAILPOINT", "InMemorySessionRuntimeRepository"]


class InMemorySessionRuntimeRepository(MutationMixin, RuntimeMetaMixin):
    """See ``persistence.authority.runtime.SessionRuntimeRepository`` for the contract each method implements."""

    def __init__(self, backend: Any) -> None:
        self._backend = backend

    def _state(self) -> AuthorityState:
        return authority_state(self._backend, self._backend.scope)

    def _tables(self) -> dict[str, Any]:
        return self._backend.scope_store(self._backend.scope)

    def append_external_messages(self, *, epoch: int, session_id: str,
                                 messages: Sequence[ExternalMessage]) -> ExternalAppendOutcome:
        state, store = self._state(), self._backend
        with state.guarded():
            state.require_epoch(state.snapshot, epoch)
            sessions = self._tables().get("sessions", {})
            if session_id not in sessions:
                raise AuthorityRefusal("not_found")
            physical = local_physical_target(store, store.scope, state.snapshot["meta"], sessions, session_id)
            target = compression_tip(store, store.scope, physical)
            store.messages._write_guards(store.scope, target)
            transcript = store.messages._created(store.scope, target)
            receipts = state.snapshot.setdefault("external_messages", {})
            results, inserted = [], []
            for item in messages:
                key = (session_id, item.client_id)
                if item.client_id is not None and key in receipts:
                    original, receipt = receipts[key]
                    if original != item:
                        raise AuthorityRefusal("client_id_conflict", field="client_id")
                else:
                    message = NewMessage(role=item.role, content=item.content, observed=item.observed)
                    row, = insert_rows(store.messages._ns(store.scope), transcript, [message])
                    assert row.message.message_uid
                    receipt = ExternalMessageReceipt(row.id, row.message.message_uid, target, item.role, item.client_id)
                    inserted.append(row.id)
                    if item.client_id is not None:
                        receipts[key] = (item, receipt)
                results.append(receipt)
            return ExternalAppendOutcome(session_id, tuple(results), tuple(inserted))

    # ── fixture seeding seams ─────────────────────────────────────────────────

    def seed_local_receipt(self, session_id: str, receipt: Mapping[str, Any]) -> None:
        """Store ``receipt`` where the binding reference keeps a local policy receipt."""
        from .bindings import _RECEIPT_PREFIX

        with self._state().transaction() as staged:
            staged.authority["meta"][_RECEIPT_PREFIX + session_id] = copy.deepcopy(dict(receipt))

    def seed_retirement(self, session_id: str, *, expires: bool = False) -> None:
        """Record the retirement marker of ``session_id`` alone; ``expires`` makes it a sweep's marker."""
        with self._state().transaction() as staged:
            record_retirement(staged.authority, session_id, expires=expires)

    def seed_state_feature(self, name: str) -> None:
        """Store the saved-state marker a build declaring feature ``name`` writes."""
        with self._state().transaction() as staged:
            staged.authority["meta"][FEATURE_MARKER_PREFIX + name] = "{}"


register_repository("runtime", InMemorySessionRuntimeRepository, {"authority_fences": True})

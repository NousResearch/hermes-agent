"""Server-side cancel-by-input-id, batch queued-first cancel, and pre-admission tombstones.

Serializes ``prompt.cancel`` against ``SessionAuthority.submit()`` under the session's
``mutation_lock`` (and drains any shielded in-flight ``_ordered_writes`` admission commit before
checking ``admissions.find``):
- If a caller's ``request_id`` is already admitted, it is resolved to its ``admission_id`` and
  cancelled/interrupted through the existing authority primitives.
- If it has not reached the authority yet, a bounded in-memory tombstone is recorded on the live
  session so any delayed ``prompt.submit`` carrying ``(principal_id, request_id)`` settles
  immediately as ``terminal/cancelled`` without queueing or executing. (Tombstones live on the
  live session and are cleared if the session is evicted and later restored.)
- Batch mode (``input_ids`` / ``admission_ids``) resolves all targets on the authority and cancels
  every ``queued`` admission BEFORE interrupting any ``started`` admission so a stopping turn's
  drain cannot claim and execute a queued sibling.
"""
from __future__ import annotations

from dataclasses import asdict

from gateway.session_contract import AdmissionReceipt, SessionActor, SessionRef, Submission
from gateway.session_persistence import authority_persistence
from persistence.core.errors import AuthorityRefusal

_MAX_TOMBSTONES = 256


def _tombstone_receipt(authority, ref: SessionRef) -> AdmissionReceipt:
    return AdmissionReceipt(
        admission_id='',
        ref=ref,
        sequence=0,
        status='terminal',
        outcome='cancelled',
        authority_epoch=authority.epoch,
        execution_generation=None,
    )


def _record_tombstone(live, principal_id: str, input_id: str) -> None:
    tombstones = live.cancelled_requests
    key = (principal_id, input_id)
    tombstones[key] = True
    tombstones.move_to_end(key)
    while len(tombstones) > _MAX_TOMBSTONES:
        tombstones.popitem(last=False)


def cancelled_input_receipt(authority, actor: SessionActor, request: Submission) -> AdmissionReceipt | None:
    """Return a cancelled terminal receipt when ``(actor.subject, request.request_id)`` was
    tombstoned before arrival. Caller must hold ``live.mutation_lock``."""
    live = authority.sessions[request.ref.session_id]
    if (actor.subject, request.request_id) not in live.cancelled_requests:
        return None
    return _tombstone_receipt(authority, request.ref)


async def _drain_ordered_writes(authority) -> None:
    """Wait for any shielded in-flight ordered admission commit to finish before reading."""
    order = getattr(authority, '_ordered_writes', None)
    if order is not None:
        async with order:
            pass


async def resolve_or_tombstone_input(
    authority, actor: SessionActor, ref: SessionRef, input_id: object,
) -> tuple[str | None, AdmissionReceipt | None]:
    """Resolve ``input_id`` to its ``admission_id`` or tombstone it under ``live.mutation_lock``."""
    authority.authorize(actor, ref, 'session:control')
    if not isinstance(input_id, str) or not input_id:
        raise AuthorityRefusal('invalid_params')
    live = authority.sessions[ref.session_id]
    async with live.mutation_lock:
        await _drain_ordered_writes(authority)
        authority.authorize(actor, ref, 'session:control')
        row = await authority_persistence(authority).aio.admissions.find(
            principal_id=actor.subject, session_id=ref.session_id, request_id=input_id,
        )
        if row is not None:
            return row.admission_id, None
        _record_tombstone(live, actor.subject, input_id)
        return None, _tombstone_receipt(authority, ref)


async def _resolve_batch_targets(
    authority, actor: SessionActor, ref: SessionRef, input_ids: list[str], admission_ids: list[str],
) -> tuple[list[str], dict[str, str], list[str], list[str]]:
    live = authority.sessions[ref.session_id]
    cancelled_input_ids: list[str] = []
    terminal_input_ids: list[str] = []
    admission_to_input: dict[str, str] = {}
    resolved_admissions: list[str] = []
    async with live.mutation_lock:
        await _drain_ordered_writes(authority)
        authority.authorize(actor, ref, 'session:control')
        admissions_repo = authority_persistence(authority).aio.admissions
        for iid in dict.fromkeys(input_ids):
            row = await admissions_repo.find(
                principal_id=actor.subject, session_id=ref.session_id, request_id=iid,
            )
            if row is None:
                _record_tombstone(live, actor.subject, iid)
                cancelled_input_ids.append(iid)
                terminal_input_ids.append(iid)
            else:
                resolved_admissions.append(row.admission_id)
                admission_to_input[row.admission_id] = iid
    all_admissions = list(dict.fromkeys([*resolved_admissions, *admission_ids]))
    return all_admissions, admission_to_input, cancelled_input_ids, terminal_input_ids


def _record_cancelled_queued(
    receipt: AdmissionReceipt,
    aid: str,
    admission_to_input: dict[str, str],
    cancelled_queued_admission_ids: list[str],
    cancelled_queued_input_ids: list[str],
) -> None:
    if receipt.status != 'terminal' or receipt.outcome != 'cancelled' or receipt.execution_generation is not None:
        return
    cancelled_queued_admission_ids.append(aid)
    if aid in admission_to_input:
        cancelled_queued_input_ids.append(admission_to_input[aid])


async def cancel_batch(controls, ref: SessionRef, input_ids: list[str], admission_ids: list[str]) -> dict:
    """Resolve and cancel a batch of ``input_ids`` and ``admission_ids`` queued-first."""
    authority, actor = controls.authority, controls.actor
    authority.authorize(actor, ref, 'session:control')
    if (
        any(not isinstance(iid, str) or not iid for iid in input_ids)
        or any(not isinstance(aid, str) or not aid for aid in admission_ids)
    ):
        raise AuthorityRefusal('invalid_params')

    all_admissions, admission_to_input, cancelled_input_ids, terminal_input_ids = (
        await _resolve_batch_targets(authority, actor, ref, input_ids, admission_ids)
    )
    queued_ids: list[str] = []
    started_generations: list[int] = []
    final_receipts: dict[str, AdmissionReceipt] = {}
    for aid in all_admissions:
        try:
            receipt = await authority.receipt(actor, ref, aid)
        except AuthorityRefusal as exc:
            if exc.reason == 'not_found':
                continue
            raise
        if receipt.status == 'queued':
            queued_ids.append(aid)
        elif receipt.status == 'started' and receipt.execution_generation is not None:
            # A transferred steer also reads started (as its receiving claim): only interrupt
            # when this admission's own persisted row is the started claim.
            persisted = await authority_persistence(authority).aio.admissions.get(admission_id=aid)
            if persisted is not None and persisted.status == 'started':
                started_generations.append(receipt.execution_generation)
            elif persisted is not None and persisted.status == 'queued':
                queued_ids.append(aid)  # a gateway stop returned the claim in between
        else:
            final_receipts[aid] = receipt

    # Pass 1: withdraw every queued admission before interrupting any running turn.
    cancelled_queued_admission_ids: list[str] = []
    cancelled_queued_input_ids: list[str] = list(cancelled_input_ids)
    for aid in queued_ids:
        try:
            claimed = await authority.cancel_or_claimed(actor, ref, aid)
        except AuthorityRefusal as exc:
            if exc.reason != 'stale_generation':
                raise
            final_receipts[aid] = await authority.receipt(actor, ref, aid)
            continue
        if claimed is not None and claimed.get('generation') is not None:
            started_generations.append(claimed['generation'])
        else:
            receipt = await authority.receipt(actor, ref, aid)
            final_receipts[aid] = receipt
            _record_cancelled_queued(
                receipt, aid, admission_to_input,
                cancelled_queued_admission_ids, cancelled_queued_input_ids,
            )

    # Pass 2: interrupt running turns after all queued work has been withdrawn.
    for generation in dict.fromkeys(started_generations):
        try:
            await controls.interrupt(ref, {'execution_generation': generation})
        except AuthorityRefusal as exc:
            if exc.reason != 'stale_generation':
                raise

    for aid, iid in admission_to_input.items():
        receipt = final_receipts.get(aid) or await authority.receipt(actor, ref, aid)
        if receipt.status == 'terminal':
            terminal_input_ids.append(iid)
            if receipt.outcome in {'cancelled', 'interrupted'}:
                cancelled_input_ids.append(iid)

    out = asdict(_tombstone_receipt(authority, ref))
    out['cancelled_input_ids'] = list(dict.fromkeys(cancelled_input_ids))
    out['terminal_input_ids'] = list(dict.fromkeys(terminal_input_ids))
    out['cancelled_queued_admission_ids'] = list(dict.fromkeys(cancelled_queued_admission_ids))
    out['cancelled_queued_input_ids'] = list(dict.fromkeys(cancelled_queued_input_ids))
    return out

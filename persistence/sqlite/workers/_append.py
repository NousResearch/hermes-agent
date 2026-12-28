"""Receipted transcript append with atomic same-turn delegation admission on the owner's connection."""

from persistence.core.errors import DelegationClaimLostError
from persistence.workers.vocabulary import row_annotations

from ..conversation._store.messages import _append_messages_in_transaction


def worker_append_result(holder, conn, session_id, messages, **kwargs):
    """Receipt a rejected carrier so its worker can retire it and append ordinary text.

    Transcript repair and insertion share the savepoint: a refused carrier must not leave a repaired prefix
    behind, while the enclosing worker transaction still commits the refusal receipt.
    """
    carrier = any('_delegation_delivery_claims' in message for message in messages)
    if carrier:
        conn.execute('SAVEPOINT delegation_carrier_append')
    try:
        count = _append_messages_in_transaction(holder, conn, session_id, messages, **kwargs)
    except DelegationClaimLostError:
        if not carrier:
            raise
        conn.execute('ROLLBACK TO delegation_carrier_append')
        return {'count': 0, 'annotations': [], 'delegation_claim_lost': True}
    finally:
        if carrier:
            conn.execute('RELEASE delegation_carrier_append')
    return {'count': count, 'annotations': row_annotations(messages)}

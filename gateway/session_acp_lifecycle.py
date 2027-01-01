"""ACP v0.9 has no per-session destroy: the last viewer leaving an idle ACP session ends it (#118216).

The in-process adapter stamped ``ended_at`` at its stdio shutdown; under the gateway the ACP process
is only a viewer, so the owner stamps it when the last subscription goes or the gateway stops. Without
a writer, source='acp' rows stay open forever and the ended-session guard keeps prune/archive away.
A later ``session/load`` + prompt reopens the row (``session_local_recovery.reopen_local_session``).
"""
import logging

from gateway.session_persistence import authority_persistence
from persistence.core.errors import AuthorityRefusal

ACP_END_REASON = 'acp_disconnect'


def end_idle_acp_session(authority, session_id, *, target_id=None):
    """End *session_id* iff it is an ACP-created local session with no viewer and an idle FIFO. A *target_id*
    the sweep already read from the receipt (``acp_session_targets``) skips the per-session receipt read."""
    live = authority.sessions.get(session_id)
    if live is not None and live.subscribers:
        return False
    store = authority_persistence(authority)
    receipt = None
    if target_id is None:
        try:
            receipt = store.bindings.receipt(session_id)
        except AuthorityRefusal:
            return False  # not a local session: no ACP policy to end
        if receipt.policy.get('source') != 'acp':
            return False
    try:
        # Without it the receipt names the target, and a receipt naming none (a non-object entry, a
        # missing key) ends nothing rather than failing its caller.
        if receipt is not None:
            target_id = receipt.entry['session_id']
        return bool(store.bindings.end_idle(epoch=authority.epoch, session_id=session_id,
                                            target_id=target_id, reason=ACP_END_REASON,
                                            require_current_target=True))
    except (AuthorityRefusal, KeyError, TypeError):
        logging.getLogger(__name__).warning('ACP session %s not ended', session_id, exc_info=True)
        return False


def end_idle_viewer_session(authority, session_id, reason):
    """``session.detach {end_reason}`` from the last viewer: end *session_id*'s idle local row with the
    viewer's own reason (main's classic CLI ``end_session(sid, 'cli_close')`` and its switch reasons).
    ACP rows keep their own reason; a busy FIFO keeps the row open, as for ACP."""
    live = authority.sessions.get(session_id)
    if live is not None and live.subscribers:
        return False
    store = authority_persistence(authority)
    try:
        receipt = store.bindings.receipt(session_id)
    except AuthorityRefusal:
        return False  # not a local session: nothing this verb may end
    if receipt.policy.get('source') == 'acp':
        return end_idle_acp_session(authority, session_id)
    try:
        return bool(store.bindings.end_idle(epoch=authority.epoch, session_id=session_id,
                                            target_id=receipt.entry['session_id'], reason=reason))
    except (AuthorityRefusal, KeyError, TypeError):
        logging.getLogger(__name__).warning('local session %s not ended', session_id, exc_info=True)
        return False


async def reopen_if_reattached(authority, session_id, ended):
    """On the owner loop after the close committed: a viewer attached meanwhile, so the session
    it watches is live again (the stamp would make active work prune/archive eligible)."""
    live = authority.sessions.get(session_id)
    if ended and live is not None and live.subscribers:
        import asyncio
        store = authority_persistence(authority)
        target = store.bindings.receipt(session_id).entry['session_id']
        await asyncio.to_thread(store.sessions.reopen, target)
    return ended


def end_idle_acp_sessions(authority):
    """Gateway shutdown: every ACP session nobody is viewing, attached this run or not.

    One store read: each ACP receipt with the target it names (``acp_session_targets``), so no receipt is
    read per session and the receipts of every other surface are never parsed."""
    targets = authority_persistence(authority).bindings.acp_session_targets()
    return sum(end_idle_acp_session(authority, sid, target_id=target) for sid, target in targets)

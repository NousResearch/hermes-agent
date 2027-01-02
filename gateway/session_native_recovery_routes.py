"""Rebuild queued native routes from currently verified connector provenance."""
import asyncio
import logging
from typing import Any

from gateway.session_envelope import restore_native_source
from gateway.session_persistence import authority_persistence
from persistence.core.errors import AuthorityRefusal, CorruptStoreError

logger = logging.getLogger(__name__)

# Background retries of a late connection's durable recovery (seconds before each attempt).
_RECOVERY_RETRY_DELAYS = (5, 30, 120, 300)


def _latest_native(authority: Any, owner: str) -> Any:
    """The session's newest native admission payload, or None (one newest-first read, not its history)."""
    row = authority_persistence(authority).admissions.latest_admission(session_id=owner,
                                                                       payload_marker='native_text_v1')
    return row.payload if row is not None else None


def recovered_native_source(runner: Any, authority: Any, entry: Any, owner: str) -> Any:
    """Old routing entries may lack a receiving bot; a verified admission names it.

    Never infer a primary transport from an unverified stored profile. The regular
    recovery preflight still checks every queued sender before scheduling any work.
    """
    payload = _latest_native(authority, owner)
    if payload is not None:
        try:
            return restore_native_source(payload, runner)
        except AuthorityRefusal:
            pass  # the authority reports the precise refusal without consuming the queue
    return runner._restored_source(entry)


def verified_restored_relay_source(runner: Any, entry: Any) -> Any:
    """Verify a settled Relay lane too, without trusting an old primary-bot guess."""
    from gateway.session_authorities import serving_authorities

    for authority in serving_authorities(runner):
        try:
            payload = _latest_native(authority, authority.logical_owner(entry.session_id))
        except CorruptStoreError:  # keep looking, even past the launch profile's store: another one may have the chat
            logger.error('The chat database of %s is damaged, skipping its record of a Relay chat',
                         authority.profile_id, exc_info=True)
            continue
        if payload is None:
            continue
        envelope = payload['native_text_v1']
        if envelope.get('route') != entry.session_key or 'relay' not in envelope.get('provenance', {}):
            continue
        try:
            return restore_native_source(payload, runner)
        except AuthorityRefusal:
            continue  # no current verified connector: keep the ordinary fail-closed selector
    return None


async def recover_after_late_connection(runner: Any, current: Any = None) -> None:
    """A late connection retries every served profile's durable FIFO; a bot's first login after the start,
    only the chats of that bot: another one may still refuse the answers. *current* returns its adapter of
    the moment, or None while it cannot send: a retry may meet a newer one. A failure here is a recovery
    failure, not a connection failure: it is logged and retried in the background, never raised into the
    reconnect watcher, which would dispose the adapter it has just published."""
    from gateway.session_authorities import serving_authorities

    for authority in serving_authorities(runner):
        if not await _try_recover(runner, authority, current):
            runner._retain_background_task(asyncio.create_task(_retry_recovery(runner, authority, current)))


async def _try_recover(runner: Any, authority: Any, current: Any = None) -> bool:
    from gateway.run_runtime import recover_profile_native_sessions

    only = current() if current is not None else None
    if current is not None and only is None:
        return False
    try:
        await recover_profile_native_sessions(runner, authority, only=only)
        return current is None or current() is only  # replaced meanwhile: this pass may have found nothing
    except Exception:
        logger.warning("Native recovery after a late connection failed (%s)",
                       getattr(authority, 'profile_id', '?'), exc_info=True)
        return False


async def _retry_recovery(runner: Any, authority: Any, current: Any = None) -> None:
    for delay in _RECOVERY_RETRY_DELAYS:
        await asyncio.sleep(delay)
        if not getattr(runner, '_running', True) or await _try_recover(runner, authority, current):
            return
    logger.error("Native recovery for %s gave up; queued input waits for a new message or the next restart",
                 getattr(authority, 'profile_id', '?'))

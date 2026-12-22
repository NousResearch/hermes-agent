"""Deliver a Bot DM reply that settled after its sender's waiter exited (#125337).

A live DM receipt is the only durable record of a bot-to-bot request. When the sender's bounded
runner exits while the target still works, the reply settles into a file nobody polls again: the
answer is stranded and the sender was told it would never wake. The gateway owns the recovery:
the settle hooks (``session_bot._record_reply``/``refresh_receipt``), owner-startup recovery and
the housekeeping sweep admit the answer into the sender's own Bot Chat, exactly once per
delivery, marked as late. The sender's runner stamps ``waiter_gone_at`` when it exits pending,
and admission pins ``reply_deadline`` — either makes a late answer due.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

from bots.dm_delivery import MESSAGE_MAX_CHARS
from gateway.session_bot_mailbox import mailbox_lock, scan_receipts, write_receipt
from gateway.session_contract import SessionActor
from gateway.platforms.event import MessageEvent
from persistence.core.errors import AuthorityRefusal

logger = logging.getLogger(__name__)

# A deadline-driven delivery is due this long past the sender's budget: ``waiter_gone_at`` is the
# sender runner's own proof it exited; the lapsed deadline is the fallback when it died without
# stamping. Clock skew and a slow stamp read get the grace.
_LATE_GRACE_SECONDS = 60
# The wake text is capped like any DM body; a longer answer points at its receipt.
_LATE_REPLY_MAX_CHARS = MESSAGE_MAX_CHARS


def late_reply_identity(delivery_id: str) -> str:
    """The author's admission identity for one delivery's late reply: stable, so a replay and
    the housekeeping sweep can never admit the same answer twice."""
    return 'bot:' + delivery_id + ':late'


def late_reply_due(record: dict, now: float | None = None) -> bool:
    """Whether a settled receipt's answer owes a late delivery: settled with a reply, nothing
    delivered it yet, and the sender is provably gone (its runner stamped ``waiter_gone_at``) or
    its budget lapsed past the grace. Receipts from older builds carry no deadline and are never
    due on the deadline path."""
    if record.get('late_reply_at') or record.get('status') != 'settled':
        return False
    if not str(record.get('reply') or '').strip():
        return False
    if record.get('waiter_gone_at'):
        return True
    deadline = record.get('reply_deadline')
    if isinstance(deadline, bool) or not isinstance(deadline, (int, float)):
        return False
    return (now if now is not None else time.time()) > deadline + _LATE_GRACE_SECONDS


def _author_local_profile(record: dict) -> str | None:
    """The local profile the request came from, or None when this install cannot answer for the
    author: no author, a non-bot author, or a peer/relay-qualified id (``bot:<origin>/<profile>``)
    that lives on another machine."""
    author = record.get('author')
    if not isinstance(author, dict) or author.get('is_bot') is not True:
        return None
    ident = author.get('id')
    if not isinstance(ident, str) or not ident.startswith('bot:') or '/' in ident:
        return None
    return ident[len('bot:'):] or None


def _profile_home(home: Path, profile: str) -> Path | None:
    from bots.roster_probe import _hermes_root, _roster

    for name, directory in _roster(_hermes_root(Path(home))):
        if name == profile:
            return directory
    return None


def _late_reply_text(record: dict) -> str:
    from bots.roster_probe import _handle, _hermes_root, _roster
    from gateway.session_authorities import served_profile_name

    home = Path(record['profile_home'])
    names = [name for name, _ in _roster(_hermes_root(home))]
    who = _handle(served_profile_name(home), names)
    reply = str(record.get('reply') or '')
    if len(reply) > _LATE_REPLY_MAX_CHARS:
        reply = reply[:_LATE_REPLY_MAX_CHARS - 60].rstrip() + '\n… [truncated: the full reply is in the delivery receipt]'
    return (f"Reply from @{who} to your request {record['delivery_id']} (your wait ended before it "
            f"finished):\n\n{reply}\n\n[Delivered late by the gateway. Do not resend and do not "
            f"treat this as a new request.]")


async def _admit_late_reply(author_authority, record) -> None:
    """Admit the answer into the sender's Bot Chat under the delivery's late identity."""
    from gateway.session_bot import _target
    from gateway.session_persistence import authority_persistence

    store = authority_persistence(author_authority)
    row = store.sessions.get_by_title('Bot Chat')
    target = None if row is None else store.sessions.get(store.lineage.tip(row.session_id))
    if target is None:
        raise AuthorityRefusal('not_found')
    actor = SessionActor(target.user_id, author_authority.profile_id,
                         frozenset({'session:submit', 'session:read'}), 'bot-late-reply')
    _ref, live, entry = await _target(author_authority, actor)
    identity = late_reply_identity(record['delivery_id'])
    event = MessageEvent(text=_late_reply_text(record), source=live.source, internal=True,
                         message_id=identity,
                         metadata={'gateway_session_key': live.route,
                                   'gateway_session_id': entry.session_id})
    event.set_turn_origin('delegation_result')
    await author_authority.admit_automation(author_authority.runner._adapter_for_source(live.source),
                                            event, identity)


async def deliver_late_reply_if_due(authority, home, record) -> bool:
    """Deliver one settled receipt's answer into its sender's Bot Chat, exactly once. The caller
    holds this home's mailbox lock (every hook does); the ``late_reply_at`` stamp rides the same
    lock. False — unstamped — when the sender is not answerable from this install yet: startup
    recovery and the housekeeping sweep retry where possible."""
    if not late_reply_due(record):
        return False
    profile = _author_local_profile(record)
    if profile is None:
        logger.debug('Bot delivery %s: late reply has no local author to wake', record.get('delivery_id'))
        return False
    author_home = _profile_home(Path(record['profile_home']), profile)
    if author_home is None:
        return False  # the author's profile is not on this install's roster yet: retried
    from gateway.session_authorities import authority_for_home

    author_authority = authority_for_home(authority.runner, author_home)
    if author_authority is None or getattr(author_authority, 'retiring', False):
        return False  # not served yet: retried when it is
    try:
        await _admit_late_reply(author_authority, record)
    except AuthorityRefusal as exc:
        logger.debug('Bot delivery %s: late reply refused (%s)', record.get('delivery_id'), exc.reason)
        return False
    except Exception:
        logger.warning('Bot delivery %s: late reply delivery failed', record.get('delivery_id'), exc_info=True)
        return False
    record['late_reply_at'] = time.time()
    await write_receipt(home, record)
    logger.info('Bot delivery %s: late reply (%d chars) delivered to %s',
                record['delivery_id'], len(str(record.get('reply') or '')), profile)
    return True


async def sweep_late_replies(authority) -> int:
    """The housekeeping sweep: refresh every canonical receipt of this home and deliver the ones
    that became due since their settle hook ran (a sender served later, a runner that died
    without stamping). Returns how many it delivered."""
    from gateway.session_bot import _result
    from gateway.session_persistence import authority_persistence

    home = authority_persistence(authority).scope.profile_dir
    delivered = 0
    async with mailbox_lock(authority):
        _, records = await scan_receipts(home)
        for path, record in records:
            if not record or record.get('profile_home') != str(home) or not record.get('admission_id'):
                continue
            try:
                record.update(_result(authority, record))
            except AuthorityRefusal:
                continue
            if await deliver_late_reply_if_due(authority, home, record):
                delivered += 1
    return delivered


def schedule_late_bot_replies(runner, loop) -> None:
    """Housekeeping entry: sweep every served profile's receipts on the gateway loop."""
    from agent.async_utils import safe_schedule_threadsafe

    if loop is None:
        return
    safe_schedule_threadsafe(_sweep_served(runner), loop, logger=logger,
                             log_message='Bot late-reply sweep failed to schedule')


async def _sweep_served(runner) -> None:
    from gateway.session_authorities import serving_authorities

    for authority in serving_authorities(runner):
        try:
            await sweep_late_replies(authority)
        except Exception:
            logger.debug('Bot late-reply sweep failed for %s',
                         getattr(authority, 'profile_id', '?'), exc_info=True)
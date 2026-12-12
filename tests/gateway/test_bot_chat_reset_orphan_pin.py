"""A local reset leaves the "Bot Chat" title on the ended transcript; producers still reach the chat (#155563).

``/new`` or the context-overflow auto-reset (``reset_target``) ends the titled row ``session_reset`` and
advances the chat's creation receipt and route to a fresh transcript, but the title stays behind.
The producer pinned the title holder's compression tip, the ended row, while the gateway's ``_target``
serves the receipt's current target, so every cron and peer-DM beat was refused ``admission_conflict``
for good. The producer now pins the routed transcript of the title holder's own bound lineage; a pin
taken before the reset still conflicts, and a row that only copies another chat's ``chat_id`` is never
pinned to that chat's route.
"""
from pathlib import Path

import pytest

from persistence.core.errors import AuthorityRefusal

from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_session
from tests.gateway import test_peer_dm_bot_chat_headless as _headless_gateway

headless = _headless_gateway.headless
_local_owner = _headless_gateway._local_owner


def _home(authority):
    from persistence_assembly import store_location
    return Path(store_location(authority.persistence.scope)).parent.resolve()


async def _deliver(authority, key, pinned):
    from gateway.session_authorities import served_profile_name
    from gateway.session_bot import deliver
    home = _home(authority)
    return await deliver(_local_owner(authority), dict(id=key * 32, profile=served_profile_name(home),
                                                       message='cron beat', **({'session_id': pinned} if pinned else {})))


async def _first_beat(headless):
    """The first beat mints the bound Bot Chat. Waits for its receipt to settle, not just its turn to
    start: a reset refuses ``session_busy`` while the admission is still ``started``."""
    from tests.waiting import async_wait_until
    from bots.live_delivery import _bot_chat_tip, read_delivery_result
    home = _home(headless.authority)
    root = (await _deliver(headless.authority, 'a', _bot_chat_tip(home)))['session_id']
    await async_wait_until(lambda: (read_delivery_result(home, 'a' * 32) or {}).get('status') == 'settled',
                           timeout=10, interval=.05)
    assert len(headless.executed) == 1
    return root


async def _reset_bot_chat(headless):
    """A local reset then moves the chat's route to a fresh child."""
    db = headless.authority.persistence
    root = await _first_beat(headless)
    child = 'bot-chat-reset-successor'
    db.bindings.reset_target(epoch=headless.authority.epoch, parent_session_id=root,
                             entry=dict(db.bindings.receipt(root).entry, session_id=child))
    assert (session_row(db, root)['title'], session_row(db, root)['end_reason']) == ('Bot Chat', 'session_reset')
    assert db.bindings.receipt(root).current_target == child
    return root, child


@pytest.mark.asyncio
async def test_a_beat_after_a_reset_pins_the_routed_successor_and_lands_once(headless):
    from tests.waiting import async_wait_until
    from bots.live_delivery import _bot_chat_tip
    db = headless.authority.persistence
    root, child = await _reset_bot_chat(headless)
    pinned = _bot_chat_tip(_home(headless.authority))
    assert pinned == child
    landed = await _deliver(headless.authority, 'b', pinned)
    assert landed['session_id'] == root, landed  # the FIFO's logical owner is the chat, not a segment
    await async_wait_until(lambda: len(headless.executed) == 2, timeout=10, interval=.05)
    assert [sid for sid, _, _ in headless.executed] == [root, root]
    # The ended transcript keeps its id, title and end reason; nothing was archived or moved aside.
    old = session_row(db, root)
    assert (old['title'], old['end_reason'], old['archived']) == ('Bot Chat', 'session_reset', 0)
    assert db.sessions.get_by_title('Bot Chat').session_id == root
    # A retry of the same delivery id answers with its receipt; it is never admitted twice.
    retry = await _deliver(headless.authority, 'b', _bot_chat_tip(_home(headless.authority)))
    assert retry['delivery_id'] == landed['delivery_id']
    assert len(headless.executed) == 2


@pytest.mark.asyncio
async def test_a_pin_read_before_the_reset_is_still_refused(headless):
    from bots.live_delivery import _bot_chat_tip
    db = headless.authority.persistence
    root = await _first_beat(headless)
    stale = _bot_chat_tip(_home(headless.authority))
    assert stale == root
    db.bindings.reset_target(epoch=headless.authority.epoch, parent_session_id=root,
                             entry=dict(db.bindings.receipt(root).entry, session_id='moved-on'))
    # The route moved between the producer's read and admission: the gateway's pin check holds.
    with pytest.raises(AuthorityRefusal) as refused:
        await _deliver(headless.authority, 'c', stale)
    assert refused.value.reason == 'admission_conflict'
    assert len(headless.executed) == 1


@pytest.mark.asyncio
async def test_an_unreadable_receipt_leaves_the_refusal_to_the_gateway(headless):
    # Raised in the producer, the refusal reads as an unreachable authority: cron parks the output
    # and reports the profile not running on every tick. Pinned to the tip, the gateway refuses it.
    from persistence.sqlite.conversation._store.local import POLICY_PREFIX
    from bots.live_delivery import _bot_chat_tip
    db = headless.authority.persistence
    root, _ = await _reset_bot_chat(headless)
    raw_holder(db)._execute_write(lambda conn: conn.execute(
        'UPDATE state_meta SET value=? WHERE key=?', ('[]', POLICY_PREFIX + root)))
    pinned = _bot_chat_tip(_home(headless.authority))
    assert pinned == root
    with pytest.raises(AuthorityRefusal) as refused:
        await _deliver(headless.authority, 'c', pinned)
    assert refused.value.reason == 'storage_unavailable'
    assert len(headless.executed) == 1


@pytest.mark.asyncio
async def test_a_title_holder_copying_a_bound_chat_id_never_borrows_that_route(headless):
    from bots.live_delivery import _bot_chat_tip
    db = headless.authority.persistence
    root, child = await _reset_bot_chat(headless)
    db.sessions.set_archived(root, True)  # frees the title for an unrelated row
    seed_session(db, 'unrelated_title_holder', 'tui', title='Bot Chat')
    raw_holder(db)._execute_write(lambda conn: conn.execute(
        'UPDATE sessions SET chat_id=? WHERE id=?', (root, 'unrelated_title_holder')))
    assert db.sessions.get_by_title('Bot Chat').session_id == 'unrelated_title_holder'
    # Not a segment of the receipt's lineage: the pin stays on the row itself, never on ``child``.
    pinned = _bot_chat_tip(_home(headless.authority))
    assert pinned == 'unrelated_title_holder'
    assert db.bindings.receipt(root).current_target == child

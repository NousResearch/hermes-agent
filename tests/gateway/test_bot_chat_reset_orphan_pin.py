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
    from gateway.platforms.api_server_bot_chat import bot_chat_tip
    from gateway.session_group_controls import _bot_sessions
    db = headless.authority.persistence
    root, child = await _reset_bot_chat(headless)
    pinned = _bot_chat_tip(_home(headless.authority))
    assert pinned == child
    local = _local_owner(headless.authority)
    assert _bot_sessions(headless.authority, local.actor)['canonical_session']['resolved_id'] == child
    listed = await _headless_gateway._rpc(local, 'session.list', title='Bot Chat')
    assert listed['sessions'][0]['resolved_id'] == child
    assert bot_chat_tip(headless.authority, child)['id'] == child
    with pytest.raises(AuthorityRefusal) as refused:
        await _deliver(headless.authority, 'c', root)
    assert refused.value.reason == 'admission_conflict'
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
async def test_both_rosters_name_every_id_the_chat_was_stored_under(headless):
    from gateway.session_group_controls import _bot_sessions
    from tui_gateway.server import _canonical_session_row
    db = headless.authority.persistence
    root, child = await _reset_bot_chat(headless)
    db.bindings.reset_target(epoch=headless.authority.epoch, parent_session_id=child,
                             entry=dict(db.bindings.receipt(root).entry, session_id='second'))
    # An older version compacted the chat into a new session before it had a receipt.
    seed_session(db, 'before-receipt', 'desktop', end_reason='compression')
    raw_holder(db)._execute_write(lambda conn: conn.execute(
        'UPDATE sessions SET parent_session_id=? WHERE id=?', ('before-receipt', root)))
    for row in (_bot_sessions(headless.authority, _local_owner(headless.authority).actor)['canonical_session'],
                _canonical_session_row(db, _home(headless.authority))):
        assert (row['id'], row['resolved_id'], list(row['earlier_ids'])) == (root, 'second', ['before-receipt', child])


@pytest.mark.asyncio
async def test_registry_movement_never_changes_the_turn_owner(headless, monkeypatch):
    import asyncio
    from bots.live_delivery import _bot_chat_tip
    from gateway.session_group_controls import _bot_sessions
    from tui_gateway.server import _canonical_session_row
    from bots.live_delivery import read_delivery_result
    from tests.waiting import async_wait_until

    authority = headless.authority
    local = _local_owner(authority)
    db = authority.persistence
    root, child = await _reset_bot_chat(headless)
    db.sessions.set_title(root, 'Old bot')
    db.sessions.set_title(child, 'Bot Chat')
    release = asyncio.Event()
    entered = asyncio.Event()

    async def hold(*args):
        entered.set()
        await release.wait()
        return 'done'

    monkeypatch.setattr('gateway.session_finite.execute_finite_admission', hold)
    try:
        await _deliver(authority, 'd', _bot_chat_tip(_home(authority)))
        await async_wait_until(entered.is_set, timeout=10, interval=.05)
        for holder in (child, root, child):
            if db.sessions.get_by_title('Bot Chat').session_id != holder:
                db.sessions.set_title(child if holder == root else root, 'Old child' if holder == root else 'Old bot')
                db.sessions.set_title(holder, 'Bot Chat')
            title = db.sessions.get(root).title
            live = await _headless_gateway._rpc(local, 'session.active_list')
            assert [(r['id'], r['title']) for r in live['sessions'] if r['status'] == 'working'] == [(root, title)]
            listed = await _headless_gateway._rpc(local, 'session.list', title='Bot Chat')
            for row in (_bot_sessions(authority, local.actor)['canonical_session'],
                        _canonical_session_row(db, _home(authority)), listed['sessions'][0]):
                assert (row['id'], row['resolved_id'], row['title']) == (root, child, title)
    finally:
        release.set()
        await async_wait_until(lambda: (read_delivery_result(_home(authority), 'd' * 32) or {}).get('status') == 'settled',
                               timeout=10, interval=.05)


@pytest.mark.asyncio
async def test_standalone_peer_forwards_reset_root_once_to_current_owner(headless, monkeypatch):
    from types import SimpleNamespace
    from gateway.config import PlatformConfig
    from gateway.platforms.api_server import APIServerAdapter

    root, child = await _reset_bot_chat(headless)
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    adapter._session_db = headless.authority.persistence
    ready = SimpleNamespace(state='ready', endpoint=SimpleNamespace(instance_id='fixture'))
    monkeypatch.setattr('hermes_cli.gateway_runtime.discover_gateway_endpoint', lambda home, timeout: ready)
    from bots import live_delivery
    discover = live_delivery.find_canonical_live_owner

    def reset_after_discovery(home):
        pin = discover(home)
        db = headless.authority.persistence
        db.bindings.reset_target(epoch=headless.authority.epoch, parent_session_id=child,
                                 entry=dict(db.bindings.receipt(root).entry, session_id='second'))
        return pin

    monkeypatch.setattr(live_delivery, 'find_canonical_live_owner', reset_after_discovery)
    sent = []

    def deliver(home, params):
        sent.append((params['session_id'], params['message']))
        return {'delivery_id': params['id']}

    monkeypatch.setattr('bots.live_delivery.authority_delivery', deliver)
    try:
        result = await adapter._admit_to_live_bot_chat(root, 'peer turn', _headless_gateway.AUTHOR)
        assert sent == [(child, 'peer turn')]
        assert result is not None

        # The in-process adapter must carry its discovery pin too. Reset
        # just before admission: the FIFO rejects instead of retargeting.
        from gateway import session_bot
        from gateway.platforms.api_server_bot_chat import admit_peer_turn
        admit = session_bot.deliver

        async def reset_before_admission(connection, params):
            db = headless.authority.persistence
            db.bindings.reset_target(epoch=headless.authority.epoch, parent_session_id='second',
                                     entry=dict(db.bindings.receipt(root).entry, session_id='third'))
            return await admit(connection, params)

        monkeypatch.setattr(session_bot, 'deliver', reset_before_admission)
        _, record = await admit_peer_turn(headless.authority.runner, root, 'peer turn', _headless_gateway.AUTHOR)
        assert record['reason'] == 'admission_conflict'
        assert len(headless.executed) == 1
    finally:
        adapter._response_store.close()
        adapter._run_idempotency_store.close()


@pytest.mark.asyncio
async def test_a_title_holder_copying_a_bound_chat_id_never_borrows_that_route(headless):
    from bots.live_delivery import _bot_chat_tip
    db = headless.authority.persistence
    root, child = await _reset_bot_chat(headless)
    assert _bot_chat_tip(_home(headless.authority)) == child
    db.sessions.set_archived(root, True)  # frees the title for an unrelated row
    seed_session(db, 'unrelated_title_holder', 'tui', title='Bot Chat')
    raw_holder(db)._execute_write(lambda conn: conn.execute(
        'UPDATE sessions SET chat_id=? WHERE id=?', (root, 'unrelated_title_holder')))
    assert db.sessions.get_by_title('Bot Chat').session_id == 'unrelated_title_holder'
    # Not a segment of the receipt's lineage: the pin stays on the row itself, never on ``child``.
    pinned = _bot_chat_tip(_home(headless.authority))
    assert pinned == 'unrelated_title_holder'
    assert db.bindings.receipt(root).current_target == child

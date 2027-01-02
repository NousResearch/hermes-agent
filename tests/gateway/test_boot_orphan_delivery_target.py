"""A boot's orphan arming must not end a chat that exists only to receive deliveries (#158321 LC-55).

``arm_startup_orphan_closes`` arms a close for every open, viewerless local row a restart restores
(#143547 LC-37). The canonical ``Bot Chat`` is the row every bot, cron and peer delivery resolves by
exact title; by design it never gains a viewer of its own, so it was closed ``STARTUP_IDLE_S`` (6 h)
after every boot and every title-resolved delivery to it failed ``not_found`` until someone renamed
the dead holder. A chat a client can view is still armed: only the delivery target is exempt.
"""
import asyncio

import pytest

from tests.gateway.test_local_session_orphan_end import (
    _attach, _capture_timers, _create, _owner, _stored_close, _viewer,
)
from tests.fixtures.storage_read import session_row
from tests.waiting import async_wait_until


async def _delivery_only_bot_chat(authority):
    """The canonical Bot Chat the delivery door resolves by title, minted with no viewer at all."""
    from gateway.session_bot import _target
    ref, _live, _entry = await _target(authority, _viewer(authority).actor)
    return ref.session_id


async def _minted_owner(tmp_path, monkeypatch):
    """An owner holding the delivery door's Bot Chat, minted with no viewer at all."""
    from gateway import run
    first, _ = await _owner(tmp_path, monkeypatch)
    # The Bot Chat follows its profile: its creation reads the profile's config by path.
    monkeypatch.setattr(run, '_load_gateway_config',
                        lambda *_path: {'platform_toolsets': {'cli': []}, 'model': {'default': 'fixture'}})
    return first, await _delivery_only_bot_chat(first)


async def _boot(tmp_path, monkeypatch):
    """A restarted owner under a delivery-only Bot Chat and one chat a viewer had open."""
    from gateway.session_local_recovery import recover_local_sessions
    armed = _capture_timers(monkeypatch)
    first, bot_chat = await _minted_owner(tmp_path, monkeypatch)
    viewed = _create(first, 'a chat someone watched').session_id
    await _attach(first, viewed)
    authority, finalized = await _owner(tmp_path, monkeypatch)
    recover_local_sessions(authority, schedule=True)
    return authority, finalized, bot_chat, viewed, {fire.args[1]: delay for delay, fire in armed}, armed


def _compress(db, session_id, child_ids):
    """Two compressions of *session_id*, publishing segments the way the compressor does: the parent
    ends with ``compression``, ``_resolve_title_conflict`` clears its title and
    ``_carry_session_state_to_child`` sets it on the new tip, so the title rides the last segment."""
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage
    parent = session_id
    for child in child_ids:
        db.lineage.publish_compression_child(
            parent, CompressionChild(session_id=child, source='gui'),
            [NewMessage.from_live({'role': 'user', 'content': f'summary of {parent}'})],
            require_compression_lease=False)
        db.sessions.set_title(parent, None)
        db.sessions.set_title(child, 'Bot Chat')
        parent = child
    return parent


def _fire(armed, session_id):
    next(fire for _, fire in armed if fire.args[1] == session_id)()


@pytest.mark.asyncio
async def test_a_delivery_only_bot_chat_survives_the_six_hour_sweep(tmp_path, monkeypatch):
    import gateway.session_viewer_close as viewer_close

    authority, finalized, bot_chat, viewed, delays, armed = await _boot(tmp_path, monkeypatch)
    # The six-hour arm (the fake clock is the captured callback, fired below instead of after 6 h).
    assert delays[viewed] > viewer_close.STARTUP_IDLE_S - 60
    assert bot_chat not in delays
    for _, fire in armed:
        fire()
    await async_wait_until(lambda: finalized == ['startup_orphan_reap'])
    assert session_row(authority.persistence, viewed)['end_reason'] == 'startup_orphan_reap'
    row = session_row(authority.persistence, bot_chat)
    assert row['ended_at'] is None and row['end_reason'] is None
    assert _stored_close(authority.persistence, bot_chat) is None


@pytest.mark.asyncio
async def test_an_orphaned_viewer_chat_is_still_closed(tmp_path, monkeypatch):
    import gateway.session_viewer_close as viewer_close

    authority, finalized, _bot_chat, viewed, delays, armed = await _boot(tmp_path, monkeypatch)
    assert delays[viewed] > viewer_close.STARTUP_IDLE_S - 60  # a chat a client can view is armed
    _fire(armed, viewed)
    await async_wait_until(lambda: finalized == ['startup_orphan_reap'])
    row = session_row(authority.persistence, viewed)
    assert row['ended_at'] is not None and row['end_reason'] == 'startup_orphan_reap'


@pytest.mark.asyncio
async def test_a_compressed_bot_chat_is_not_armed_at_boot(tmp_path, monkeypatch):
    """Compression moves the title to the tip and leaves the receipt id at the root, so the delivery
    target is the whole lineage, never just the row that holds the title now."""
    from gateway.session_local_adoption import adopt_local_compressions
    from gateway.session_local_recovery import recover_local_sessions

    armed = _capture_timers(monkeypatch)
    first, bot_chat = await _minted_owner(tmp_path, monkeypatch)
    tip = _compress(first.persistence, bot_chat, [bot_chat + '-c1', bot_chat + '-c1-c2'])
    authority, finalized = await _owner(tmp_path, monkeypatch)
    await adopt_local_compressions(authority)
    recover_local_sessions(authority, schedule=True)
    assert authority.persistence.sessions.get_by_title('Bot Chat').session_id == tip  # the title rides the tip
    assert bot_chat not in {fire.args[1] for _, fire in armed}
    for _, fire in armed:
        fire()
    await asyncio.sleep(0)
    row = session_row(authority.persistence, tip)
    assert row['ended_at'] is None and row['end_reason'] is None and finalized == []

"""The auto-created Bot Chat target can be replaced: rename and delete spend its creation identity.

``gateway.session_bot._create_bot_chat`` mints the profile's Bot Chat when none is titled so. The
creation identity of an earlier target is immutable (a retry of it must converge, and a deleted one
must never be resurrected), so a rename or canonical delete must lead to a FRESH creation instead of
replaying the old one: retitling the renamed session back, or refusing on the retired id.
"""
from types import SimpleNamespace
from unittest import mock

import pytest
import pytest_asyncio

from gateway.session_contract import SessionActor
from tests.fixtures.storage_read import session_row


@pytest_asyncio.fixture
async def bot(tmp_path, monkeypatch):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    # A following Bot Chat reads the profile config by path.
    monkeypatch.setattr(run, '_load_gateway_config',
                        lambda *_path: {'platform_toolsets': {'cli': []}, 'model': {'default': 'fixture'}})
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    runner = SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False,
                             _evict_cached_agent=lambda route: None)
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='fixture')
    owner = SessionActor('uid:1000', 'default', frozenset({'session:create', 'session:read', 'session:submit'}), 'native')
    try:
        yield SimpleNamespace(authority=authority, owner=owner, home=tmp_path)
    finally:
        store.close_all_db_handles()


async def _target_id(bot):
    from gateway.session_bot import _target
    ref, _live, _entry = await _target(bot.authority, bot.owner)
    return ref.session_id


@pytest.mark.asyncio
async def test_renamed_or_deleted_bot_chat_gets_a_fresh_replacement(bot):
    from gateway.session_ingress_media import native_inputs_root
    from session_retention import after_sessions_removed
    db = bot.authority.persistence
    first = await _target_id(bot)
    assert await _target_id(bot) == first  # converges: resolved by title, never re-created

    db.sessions.set_title(first, 'Planning notes')
    second = await _target_id(bot)
    assert second != first
    assert session_row(db, first)['title'] == 'Planning notes'  # the rename stands
    assert session_row(db, second)['title'] == 'Bot Chat'

    removed = db.sessions.delete(second, media_root=str(native_inputs_root()))
    after_sessions_removed(db, db.scope.profile_dir, removed, reason='delete', primary=second,
                           sessions_dir=bot.home / 'sessions')
    assert removed
    bot.authority.sessions.pop(second, None)
    third = await _target_id(bot)
    assert third not in (first, second)  # a replacement, not the retired id
    assert session_row(db, second) is None
    assert session_row(db, third)['title'] == 'Bot Chat'
    assert await _target_id(bot) == third


def _creation_row(bot):
    from gateway.session_bot import _bot_chat_creation_id
    from persistence.authority.bindings import local_session_id
    sid = local_session_id('default', bot.owner.subject, _bot_chat_creation_id(bot.authority, bot.owner))
    return sid, session_row(bot.authority.persistence, sid)


@pytest.mark.asyncio
async def test_a_hidden_bot_chat_is_born_hidden_in_its_first_write(bot):
    """The row is hidden from its insertion: stopping right after the creation write (before any title
    or flag write) leaves no listed chat."""
    from gateway import session_bot

    with mock.patch.object(session_bot, '_title_bot_chat', side_effect=RuntimeError('stopped after the insert')), \
            pytest.raises(RuntimeError):
        await session_bot._create_bot_chat(bot.authority, bot.owner, hidden=True)
    sid, row = _creation_row(bot)
    assert row is not None and row['title'] is None and row['hidden']
    ref = await session_bot._create_bot_chat(bot.authority, bot.owner, hidden=True)
    row = session_row(bot.authority.persistence, ref.session_id)
    assert (ref.session_id, row['title'], bool(row['hidden'])) == (sid, 'Bot Chat', True)


@pytest.mark.asyncio
async def test_a_visible_creation_an_older_build_left_untitled_is_hidden_before_its_title(bot):
    """An older build committed the row visible and stopped before its title: the retry resumes that same
    creation (same request shape), and the row is hidden before it ever carries the title."""
    from functools import partial
    from pathlib import Path
    from gateway import session_bot
    from gateway.session_local import commit_local_session, stage_local_session, staged_creation_source
    from gateway.session_runtime_workers import tracked_write

    request_id = session_bot._bot_chat_creation_id(bot.authority, bot.owner)
    params = {'request_id': request_id, 'source': staged_creation_source(bot.authority, bot.owner, request_id, 'gui'),
              'cwd': str(Path.home()), 'follow_profile_config': True}
    receipt = stage_local_session(bot.authority, bot.owner, params)
    db = bot.authority.persistence
    await tracked_write(bot.authority, partial(commit_local_session, db, epoch=bot.authority.epoch, receipt=receipt))
    sid, row = _creation_row(bot)
    assert row is not None and not row['hidden']  # the older build's visible, untitled row

    titled_while = []
    kind = type(db.sessions)
    real = kind.set_title

    def set_title(self, session_id, title):
        titled_while.append(bool(session_row(db, session_id)['hidden']))
        return real(self, session_id, title)
    with mock.patch.object(kind, 'set_title', set_title):
        ref = await session_bot._create_bot_chat(bot.authority, bot.owner, hidden=True)
    row = session_row(db, ref.session_id)
    assert (ref.session_id, row['title'], bool(row['hidden']), titled_while) == (sid, 'Bot Chat', True, [True])

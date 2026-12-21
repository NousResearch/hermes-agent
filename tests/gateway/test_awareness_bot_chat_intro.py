"""A Bot Chat the awareness path mints opens like one New Agent creation mints: born hidden in the
creating write, titled ``Bot Chat``, and its first admitted input is the bot's intro prompt, so the
alert queued behind it lands after the bot introduced itself (never a bare chat without its intro)."""
from types import SimpleNamespace

import pytest
import pytest_asyncio

from tests.fixtures.storage_read import session_row


@pytest_asyncio.fixture
async def authority(tmp_path, monkeypatch):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(run, '_load_gateway_config',
                        lambda *_path: {'platform_toolsets': {'cli': []}, 'model': {'default': 'fixture'}})
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    runner = SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False,
                             _evict_cached_agent=lambda route: None)
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='fixture')
    try:
        yield authority
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_minted_bot_chat_is_born_hidden_and_opens_with_the_intro(authority, monkeypatch):
    from bots.roster_probe import BOT_INTRO_PROMPT
    from gateway.session_cron import _canonical_bot_chat_tip

    hidden_writes = []
    sessions = authority.persistence.sessions
    original = sessions.set_hidden
    monkeypatch.setattr(sessions, 'set_hidden', lambda sid, value: hidden_writes.append(sid) or original(sid, value))
    submitted = []
    real_submit = authority.submit

    async def submit(actor, request, **kw):
        submitted.append(request)
        return await real_submit(actor, request, **kw)

    monkeypatch.setattr(authority, 'submit', submit)

    chat = await _canonical_bot_chat_tip(authority)
    row = session_row(authority.persistence, chat)
    assert row['title'] == 'Bot Chat' and row['hidden']
    assert hidden_writes == [chat]
    assert [(r.ref.session_id, r.payload['text']) for r in submitted] == [(chat, BOT_INTRO_PROMPT)]

    # The next post finds the chat by its name: no second chat, no second intro.
    assert await _canonical_bot_chat_tip(authority) == chat
    assert len(submitted) == 1


@pytest.mark.asyncio
async def test_a_bot_chat_title_held_by_an_unadoptable_api_row_is_moved_aside(authority):
    """An ``api_`` row an older gateway minted holds the title: like the Bot Chat door
    (``session_bot._target``), the awareness path moves it aside and mints a fresh hidden chat
    instead of returning that row, which every delivery would be refused by for good."""
    from gateway.session_cron import _canonical_bot_chat_tip
    from tests.fixtures.storage_read import session_row as row_of
    from tests.fixtures.storage_seed import seed_session

    db = authority.persistence
    seed_session(db, 'api_legacy_123', 'api_server')
    db.sessions.set_title('api_legacy_123', 'Bot Chat')
    chat = await _canonical_bot_chat_tip(authority)
    assert chat and chat != 'api_legacy_123'
    assert row_of(db, chat)['title'] == 'Bot Chat' and row_of(db, chat)['hidden']
    assert row_of(db, 'api_legacy_123')['title'] != 'Bot Chat'
    assert await _canonical_bot_chat_tip(authority) == chat

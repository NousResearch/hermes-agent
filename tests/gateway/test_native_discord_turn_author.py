"""Offline native ledger -> real restored turn -> in-process deferred tool dispatch."""
from contextvars import copy_context
from datetime import UTC, datetime
import json
from types import SimpleNamespace as NS

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.run import GatewayRunner
from gateway.session_authority import SessionAuthority, initialize_session_authority
from gateway.session_context import clear_session_vars, set_session_vars
from gateway.session_ingress_context import native_callback
from gateway.session_contract import SessionRef
from hermes_constants import get_hermes_home
from plugins.platforms.discord.adapter import DiscordAdapter
from tools.calls import handle_function_call
from tools.registry import registry


@pytest.mark.asyncio
@pytest.mark.parametrize('case', ['live', 'missing', 'bot', 'stale', 'restart', 'duplicate',
                                  'wrong-actor', 'wrong-channel', 'wrong-profile', 'cron',
                                  'cli', 'delegated', 'folded', 'plain-restore'])
async def test_discord_turn_author(tmp_path, monkeypatch, case):
    from tools import schemas

    monkeypatch.setattr(SessionAuthority, '_schedule', lambda self, ref: None)
    monkeypatch.setenv('DISCORD_ALLOWED_USERS', '42')
    runner = GatewayRunner(GatewayConfig())
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token='fixture-only', typing_indicator=False))
    runner.adapters = {Platform.DISCORD: adapter}
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='author-test')
    runner._wire_adapter_handlers(adapter)
    home = get_hermes_home()
    source = adapter.build_source(chat_id='77', chat_type='group', user_id='42', guild_id='88', message_id='101')
    from gateway.platforms.event import MessageEvent
    raw = NS(id=101, author=NS(id=42, bot=case == 'bot'), channel=NS(id=77), guild=NS(id=88),
             created_at=datetime.now(UTC))
    event = MessageEvent(text='offline author fixture', source=source, raw_message=raw, message_id='101',
                         timestamp=raw.created_at)
    if case != 'missing':
        # Inject at the trusted adapter edge, not the codec or the execution context. The transport
        # is not connected, and the real native callback, role/route checks and ledger still run.
        from gateway import session_discord_author as author
        author.observe(adapter, event, raw)
    with native_callback(runner, event, home):
        receipt = await authority.admit_native(event)
        if case == 'duplicate':
            assert (await authority.admit_native(event)).admission_id == receipt.admission_id
    rows = authority.persistence.admissions.list(session_id=receipt.ref.session_id, pending_only=False)
    assert len(rows) == 1
    assert set(rows[0].payload['native_text_v1']) <= {'source', 'route', 'event', 'timestamp', 'provenance'}
    if case == 'stale':
        now = author.monotonic()
        monkeypatch.setattr(author, 'monotonic', lambda: now + 10000)
    if case == 'restart':
        # New authority instance sharing the persisted ledger: no process-local handoff survives.
        old = authority
        authority = SessionAuthority(runner, profile_id=old.profile_id, instance_id=old.instance_id,
                                     epoch=old.epoch, persistence=old.persistence)
        authority.sessions.update(old.sessions)
    ref = SessionRef(authority.profile_id, receipt.ref.session_id)
    seen, copied = [], []
    schema = {'name': 'test_discord_turn_author', 'description': 'Read test turn author',
              'parameters': {'type': 'object', 'properties': {}}}

    def tool(args, **kwargs):
        from gateway.session_discord_author import current_author
        return json.dumps({'actor': current_author()})

    def dispatch():
        return json.loads(handle_function_call('tool_call', {'calls': [{'name': schema['name'], 'arguments': {}}]}))

    async def handler(restored):
        assert restored.raw_message is None
        if case == 'plain-restore':
            from gateway.session_envelope import restore_native
            restored = restore_native(rows[0].payload, runner)
        if case == 'folded':
            restored.user_id = ''
        tokens = set_session_vars(platform='' if case == 'cli' else 'discord',
                                  chat_id='77' if case != 'wrong-channel' else '79', scope_id='88',
                                  actor_id='42' if case != 'wrong-actor' else '43', user_id='42',
                                  profile=restored.source.profile or ('wrong' if case == 'wrong-profile' else ''),
                                  message_id='101', turn_event=restored,
                                  cron_session='1' if case == 'cron' else '')
        try:
            copied.append(copy_context())
            if case == 'delegated':
                monkeypatch.setattr('hermes_cli.plugin_session.in_delegated_child', lambda **kw: True)
            import asyncio
            seen.append(await asyncio.to_thread(dispatch))
        finally:
            clear_session_vars(tokens)

    monkeypatch.setattr(runner, '_handle_message', handler)
    monkeypatch.setattr('hermes_cli.plugins._delivery_manager', lambda: NS(_middleware={}))
    monkeypatch.setattr(schemas, 'get_tool_definitions', lambda *a, **kw: [{'type': 'function', 'function': schema}])
    registry.register(name=schema['name'], toolset='test', schema=schema, handler=tool)
    try:
        await authority._drain(ref)
        assert seen == [{'actor': '42' if case in ('live', 'duplicate') else None}]
        assert copied[0].run(dispatch) == {'actor': None}
        if case == 'duplicate':
            with native_callback(runner, event, home):
                assert (await authority.admit_native(event)).status == 'terminal'
            await authority._drain(ref)
            assert len(seen) == 1
    finally:
        registry.deregister(schema['name'])
        runner.session_store.close_all_db_handles()


@pytest.mark.parametrize('case', ['text', 'recovered', 'image', 'bot', 'old', 'mismatch'])
def test_only_fresh_direct_human_text_is_observed(case):
    from datetime import timedelta
    from gateway.platforms.event import MessageEvent, MessageType
    from gateway.session_discord_author import observe_text

    adapter = DiscordAdapter(PlatformConfig(enabled=True, token='fixture-only', typing_indicator=False))
    source = adapter.build_source(chat_id='77', chat_type='group', user_id='42', guild_id='88', message_id='101')
    created = datetime.now(UTC) - timedelta(seconds=600 if case == 'old' else 0)
    raw = NS(id=101, author=NS(id=43 if case == 'mismatch' else 42, bot=case == 'bot'),
             channel=NS(id=77), guild=NS(id=88), created_at=created)
    event = MessageEvent(text='offline fixture', source=source, message_id='101', timestamp=created)
    observe_text(adapter, event, raw, recovered=case == 'recovered',
                 msg_type=MessageType.PHOTO if case == 'image' else MessageType.TEXT)
    assert (getattr(event, '_discord_author_observation', None) is not None) == (case == 'text')

"""Optional native wake proofs keep routing, mention gates and silence unchanged."""
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.pairing import PairingStore
from gateway.profile_routing import parse_profile_routes
from hermes_cli.plugins import PluginManager
from hermes_constants import get_hermes_home, hermes_home_key
from tests.gateway.test_slack_wake_external_bot_messages import _make_adapter


@pytest.fixture
def rig(tmp_path, monkeypatch):
    from gateway.run import GatewayRunner
    home = tmp_path / 'home'
    home.mkdir()
    names = ['profile-a', 'other']
    for name in names:
        (home / 'profiles' / name).mkdir(parents=True)
        (home / 'profiles' / name / 'config.yaml').write_text('{}')
    monkeypatch.setenv('HERMES_HOME', str(home))
    served = [('default', home)] + [(n, home / 'profiles' / n) for n in names]
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(multiplex_profiles=True)
    runner.config.profile_routes = parse_profile_routes([])
    runner._primary_profile_name = 'default'
    runner.pairing_store = PairingStore(profile='default')
    runner.pairing_stores = {}
    adapter = _make_adapter()
    adapter.gateway_runner = runner
    adapter.set_owner_profile('profile-a')
    adapter._fetch_thread_parent_text = AsyncMock(return_value='Task handoff, no mention')
    adapter.config.extra['allowed_channels'] = ['CCHANNEL1']
    adapter.config.extra['thread_followup_silence'] = True
    runner.adapters = {}
    runner._profile_adapters = {'profile-a': {Platform.SLACK: adapter}, 'other': {}}
    homes = {name: path for name, path in served}
    managers = {hermes_home_key(path): PluginManager(scope_key=hermes_home_key(path)) for path in homes.values()}
    seen = []

    async def proof(source, message_id, bot_user_id):
        seen.append((get_hermes_home(), source, message_id, bot_user_id))
        return {'action': 'wake'}

    managers[hermes_home_key(homes['profile-a'])]._hooks['slack_thread_wake'] = [proof]
    with patch('hermes_cli.profiles.profiles_to_serve', return_value=served), \
            patch('hermes_cli.profiles.get_profile_dir', side_effect=lambda n: homes[n]), \
            patch('hermes_cli.profiles.profile_exists', side_effect=lambda n: n in homes), \
            patch('hermes_cli.plugins._delivery_manager', side_effect=lambda: managers[hermes_home_key()]):
        yield SimpleNamespace(adapter=adapter, runner=runner, homes=homes, managers=managers, seen=seen)


async def gate(rig, **changes):
    data = dict(channel_id='CCHANNEL1', routing_text='Could someone review this?', bot_uid='U_BOT_OWN',
                is_mentioned=False, is_thread_reply=True, event_thread_ts='1790000000.000001',
                user_id='USTAFF001', team_id='TTEAM0001', is_dm=False, force_process=False,
                message_ts='1790000002.000001', sender_is_bot=False)
    return await rig.adapter._channel_gate_allows(**(data | changes))


@pytest.mark.asyncio
async def test_standalone_reply_and_cold_restart_use_proof_without_session_or_markers(rig):
    for _ in range(2):
        assert not rig.adapter._bot_message_ts and not rig.adapter._mentioned_threads
        assert await gate(rig)
        # Rebuild the adapter, not only its cache: a restart keeps no send marker or session.
        fresh = _make_adapter()
        fresh.gateway_runner = rig.runner
        fresh.set_owner_profile('profile-a')
        fresh._fetch_thread_parent_text = AsyncMock(return_value='Task handoff, no mention')
        fresh.config.extra.update(allowed_channels=['CCHANNEL1'], thread_followup_silence=True)
        rig.runner._profile_adapters['profile-a'][Platform.SLACK] = fresh
        rig.adapter = fresh
    assert len(rig.seen) == 2
    home, source, message, bot = rig.seen[0]
    assert home == rig.homes['profile-a']
    assert source.profile == 'profile-a' and source.scope_id == 'TTEAM0001'
    assert source.thread_id == '1790000000.000001' and message == '1790000002.000001'
    assert bot == 'U_BOT_OWN'
    assert not rig.adapter._bot_message_ts and not rig.adapter._mentioned_threads
    assert rig.adapter._slack_reply_expected('ordinary team chatter', bot,
        channel_id='CCHANNEL1', addressed=False, opens_own_session=False, channel_thread_followup=True) is False
    assert rig.adapter._slack_reply_expected('<@U_BOT_OWN> please explain', bot,
        channel_id='CCHANNEL1', addressed=True, opens_own_session=False, channel_thread_followup=True) is True


@pytest.mark.asyncio
@pytest.mark.parametrize('changes', [
    {'channel_id': 'COTHER001'}, {'is_thread_reply': False, 'event_thread_ts': None},
    {'is_dm': True}, {'sender_is_bot': True}, {'team_id': ''}, {'user_id': ''},
    {'message_ts': ''}, {'message_ts': '1790000000.000001'}, {'message_ts': 'bad'},
])
async def test_bad_sources_do_not_invoke_proof(rig, changes):
    assert not await gate(rig, **changes)
    assert not rig.seen


@pytest.mark.asyncio
@pytest.mark.parametrize('flag', ['strict_mention', 'thread_require_mention', 'ignore_other_user_mentions'])
async def test_existing_mention_and_other_person_gates_still_win(rig, flag):
    rig.adapter.config.extra[flag] = True
    assert not await gate(rig, routing_text='<@UOTHER001> thanks')
    assert not rig.seen
    assert await gate(rig, routing_text='<@U_BOT_OWN> please check', is_mentioned=True)
    assert not rig.seen


@pytest.mark.asyncio
async def test_routed_profile_not_receiving_or_default_profile_selects_hook(rig):
    rig.runner.config.profile_routes = parse_profile_routes([dict(name='other-runtime', platform='slack',
        bot_profile='profile-a', profile='other', chat_id='CCHANNEL1')])
    assert not await gate(rig)
    assert not rig.seen
    other_seen = []
    async def other_proof(source, **kwargs):
        other_seen.append((get_hermes_home(), source.profile))
        return {'action': 'wake'}
    rig.managers[hermes_home_key(rig.homes['other'])]._hooks['slack_thread_wake'] = [other_proof]
    assert await gate(rig)
    assert other_seen == [(rig.homes['other'], 'other')]
    assert not rig.seen


@pytest.mark.asyncio
async def test_rejected_or_broken_routing_never_falls_back_to_receiving_hook(rig):
    from gateway.profile_routing import ProfileRouteRejected
    for error in [ValueError('broken route'), ProfileRouteRejected('missing')]:
        with patch.object(rig.runner, '_profile_name_for_source', side_effect=error):
            assert not await gate(rig)
    assert not rig.seen


@pytest.mark.asyncio
@pytest.mark.parametrize('result', [None, {}, {'action': 'allow'}, {'action': True}, True])
async def test_only_explicit_wake_directive_counts(rig, result):
    callback = AsyncMock(return_value=result)
    rig.managers[hermes_home_key(rig.homes['profile-a'])]._hooks['slack_thread_wake'] = [callback]
    assert not await gate(rig)
    callback.assert_awaited_once()


@pytest.mark.asyncio
async def test_failed_proof_does_not_disable_direct_mentions(rig):
    callback = AsyncMock(side_effect=OSError('fixture source offline'))
    rig.managers[hermes_home_key(rig.homes['profile-a'])]._hooks['slack_thread_wake'] = [callback]
    assert not await gate(rig)
    assert await gate(rig, is_mentioned=True)


@pytest.mark.asyncio
async def test_no_opt_in_hook_preserves_native_no_wake_and_direct_mention(rig):
    rig.managers[hermes_home_key(rig.homes['profile-a'])]._hooks.pop('slack_thread_wake')
    assert not await gate(rig)
    assert await gate(rig, is_mentioned=True)
    assert not rig.seen


@pytest.mark.asyncio
async def test_outer_timeout_preserves_native_no_wake_and_direct_mention(rig):
    import asyncio
    wait_for = asyncio.wait_for

    async def immediate_deadline(awaitable, timeout):
        return await wait_for(awaitable, timeout=0)

    with patch('gateway.platforms.thread_wake.asyncio.wait_for', side_effect=immediate_deadline):
        assert not await gate(rig)
        assert await gate(rig, is_mentioned=True)
    assert not rig.seen


@pytest.mark.asyncio
async def test_actual_message_handler_carries_timestamp_human_and_scope_to_native_hook(rig):
    from unittest.mock import Mock
    adapter = rig.adapter
    event = dict(channel='CCHANNEL1', channel_type='channel', ts='1790000002.000001',
                 thread_ts='1790000000.000001', team='TTEAM0001', user='USTAFF001',
                 client_msg_id='fixture-natural-shape', text='Could someone review this?')
    adapter._prefilter_inbound = AsyncMock(return_value=(event, 'TTEAM0001', 'CCHANNEL1'))
    adapter._lookup_assistant_thread_metadata = Mock(return_value={})
    adapter._agent_view_context_for_event = Mock(return_value={})
    adapter._remember_channel_team = Mock()
    adapter._authorization_check = lambda *args, **kwargs: True
    adapter._resolve_user_is_bot = AsyncMock(return_value=False)
    adapter._remember_processed_message_ts = Mock()
    adapter._hydrate_thread_context = AsyncMock(return_value=('', [], []))
    adapter._collect_inbound_media = AsyncMock(return_value=([], [], [], event['text']))
    adapter._resolve_user_name = AsyncMock(return_value='Staff')
    adapter._resolve_channel_name = AsyncMock(return_value='general')
    adapter._humanize_user_mentions = AsyncMock(side_effect=lambda text, **kwargs: text)
    adapter._channel_prompt_with_identity = Mock(return_value='')
    adapter.handle_message = AsyncMock()
    await adapter._handle_slack_message_impl(event)
    adapter.handle_message.assert_awaited_once()
    message = adapter.handle_message.call_args.args[0]
    assert message.source.profile == 'profile-a' and message.source.scope_id == 'TTEAM0001'
    assert message.message_id == event['ts'] and message.source.thread_id == event['thread_ts']
    assert message.reply_expected is False
    assert len(rig.seen) == 1
    rig.seen.clear()
    adapter.handle_message.reset_mock()
    adapter._authorization_check = lambda *args, **kwargs: False
    await adapter._handle_slack_message_impl(event)
    adapter.handle_message.assert_not_awaited()
    assert not rig.seen

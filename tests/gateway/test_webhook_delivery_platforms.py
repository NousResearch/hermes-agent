"""A webhook-triggered turn tells plugins where its route already delivers the reply
(``plugin_session.webhook_delivery_platforms()`` / ``ctx.webhook_delivery_platforms()``): only the
validated target names, carried by the committed admission, never its secrets or chat ids."""
import contextvars
import dataclasses
import hashlib
import hmac
import json
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.event import MessageEvent
from gateway.platforms.webhook import WebhookAdapter
from tests.fixtures.storage_holder import raw_holder
from tests.gateway.fixtures.webhook_route_authority import mount_authority

SECRET = 'route-secret'


def _source(platform='local'):
    from gateway.config import Platform
    from gateway.session import SessionSource
    return SessionSource(platform=Platform(platform), chat_id='c', chat_type='dm', user_id='u')


def _bound(event):
    """What a plugin reads while ``event`` is the bound turn, through both public forms."""
    from gateway.session_context import clear_session_vars, set_session_vars
    from hermes_cli.plugin_session import webhook_delivery_platforms
    from hermes_cli.plugins import PluginManifest
    from hermes_cli.plugins_context import PluginContext
    ctx = PluginContext(PluginManifest(name='notifier'), SimpleNamespace())
    tokens = set_session_vars(platform='local', chat_id='s', session_key='s', session_id='agent-s', turn_event=event)
    try:
        first = webhook_delivery_platforms()
        assert ctx.webhook_delivery_platforms() == first
        return first
    finally:
        clear_session_vars(tokens)


@pytest.fixture()
def push_platform():
    """A plugin-registered ``push`` platform, as a mobile connector registers it."""
    from gateway.platform_registry import PlatformEntry, platform_registry
    platform_registry.register(PlatformEntry(
        name='push', label='Push', adapter_factory=lambda cfg: None, check_fn=lambda: True, source='plugin'))
    try:
        yield
    finally:
        platform_registry.unregister('push')


ROUTES = {
    'to-bot-chat': {'prompt': '{text}', 'deliver': 'bot-chat'},
    'to-push': {'prompt': '{text}', 'deliver': 'push', 'deliver_extra': {'chat_id': 'device-1'}},
    'to-telegram': {'prompt': '{text}', 'deliver': 'telegram',
                    'deliver_extra': {'chat_id': '-1001', 'token': 'private-secret'}},
    'to-log': {'prompt': '{text}', 'deliver': 'log'},
    'to-github': {'prompt': '{text}', 'deliver': 'github_comment',
                  'deliver_extra': {'repo': '{repo}', 'pr_number': '{number}'}},
}


@pytest.mark.asyncio
async def test_each_route_s_committed_turn_names_only_its_targets(push_platform):
    """Through the real adapter, durable admission and restore: the committed row restores into the
    turn event the gateway binds, and the plugin reads the route's targets from it. A body field
    named like the private slot changes nothing, and the admission envelope carries no new key."""
    from gateway.session_envelope import _snapshot_native, restore_native
    adapter = WebhookAdapter(PlatformConfig(enabled=True, extra={'secret': SECRET, 'routes': ROUTES}))
    admitted = {}

    async def observe(event):
        admitted[event.source.chat_id] = event
    adapter.handle_message = observe
    app = web.Application()
    mount_authority(app, adapter)
    app.router.add_post('/webhooks/{route_name}', adapter._handle_webhook)
    expected = {'to-bot-chat': ('bot-chat',), 'to-push': ('push',), 'to-telegram': ('telegram',), 'to-log': (),
                'to-github': ('github_comment',)}
    async with TestClient(TestServer(app)) as client:
        for number, route in enumerate(expected, start=1):
            body = json.dumps({'text': 'hello', 'repo': 'owned/repo', 'number': number,
                               '_webhook_delivery_platforms': ['discord'],
                               'webhook_delivery_platforms': ['discord']}).encode()
            headers = {'X-GitHub-Delivery': f'delivery-{route}', 'X-Hub-Signature-256':
                       'sha256=' + hmac.new(SECRET.encode(), body, hashlib.sha256).hexdigest()}
            response = await client.post(f'/webhooks/{route}', data=body, headers=headers)
            assert response.status == 202, await response.text()
        runner = adapter._message_handler.__self__
        rows = raw_holder(runner.session_authority.persistence)._read_all(
            'SELECT payload_json FROM session_admissions')
        payloads = [json.loads(row['payload_json']) for row in rows]
        assert len(payloads) == len(expected)
        seen = {}
        for payload in payloads:
            envelope = payload['native_text_v1']
            assert 'webhook_delivery_platforms' not in json.dumps(payload)
            restored = restore_native(payload, runner)
            route = restored.source.chat_name.split('/', 1)[1]
            seen[route] = _bound(restored)
            # The event the adapter admitted already reads the same, before any restore.
            assert admitted[restored.source.chat_id].webhook_delivery_platforms() == seen[route]
            # The private slot plays no part in the admission envelope (and so its fingerprint).
            again = _snapshot_native(runner, restored, envelope.get('provenance'), encoded_source=envelope['source'])
            restored._webhook_delivery_platforms = None
            unset = _snapshot_native(runner, restored, envelope.get('provenance'), encoded_source=envelope['source'])
            assert again == unset
            # Restore stamps local time over the pinned epoch; every other envelope field round-trips.
            assert {k: v for k, v in again['native_text_v1'].items() if k != 'timestamp'} == {
                k: v for k, v in envelope.items() if k != 'timestamp'}
    assert seen == expected


def test_a_turn_no_webhook_route_started_reads_nothing():
    assert _bound(None) is None  # a context that bound only a route
    assert _bound(MessageEvent(text='typed', source=_source('telegram'))) is None
    from hermes_cli.plugin_session import webhook_delivery_platforms
    assert webhook_delivery_platforms() is None  # outside a turn


def test_a_non_webhook_admission_envelope_is_unchanged_by_the_slot(tmp_path, monkeypatch):
    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner
    from gateway.session_envelope import _snapshot_native
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / 'sessions'))
    try:
        event = MessageEvent(text='hi', source=_source('telegram'), message_id='m1')
        encoded = event.source.to_dict()
        plain = _snapshot_native(runner, event, None, encoded_source=encoded)
        event.set_webhook_delivery_platforms('push')
        assert _snapshot_native(runner, event, None, encoded_source=encoded) == plain
    finally:
        runner.session_store.close_all_db_handles()


@pytest.mark.parametrize('deliver, expected', [
    ('push', ('push',)), (' Telegram ', ('telegram',)), ('log', ()), ('', ()), ('LOG', ()),
    (['push', 'Push', 'log', ' ', 'discord'], ('push', 'discord')), (('github_comment',), ('github_comment',)),
    (None, None), (7, None), (['push', 3], None),
])
def test_targets_are_normalized_names_and_log_means_none(deliver, expected):
    event = MessageEvent(text='x', source=_source('webhook'))
    event.set_webhook_delivery_platforms(deliver)
    assert event.webhook_delivery_platforms() == expected


def test_ingress_cannot_name_the_targets():
    from gateway.session_envelope import restore_native
    event = MessageEvent(text='x', source=_source('webhook'),
                         metadata={'_webhook_delivery_platforms': ('push',), 'webhook_delivery_platforms': ('push',)})
    assert event.webhook_delivery_platforms() is None
    with pytest.raises(TypeError):
        MessageEvent(text='x', source=_source('webhook'), _webhook_delivery_platforms=('push',))
    # A stored envelope naming the slot in its event fields cannot restore it either.
    payload = {'text': 'x', 'native_text_v1': {
        'source': _source('webhook').to_dict() | {'is_bot': False}, 'route': 'r',
        'event': {'_webhook_delivery_platforms': ['push']}, 'timestamp': '2026-01-01T00:00:00'}}
    with pytest.raises(TypeError):
        restore_native(payload)


def test_a_pre_gateway_dispatch_rewrite_keeps_the_targets():
    original = MessageEvent(text='x', source=_source('webhook'))
    original.set_webhook_delivery_platforms('push')
    rewritten = dataclasses.replace(original, text='rewritten by a plugin')
    assert rewritten._webhook_delivery_platforms is None  # a run-owned slot is not copied ...
    rewritten._rewritten_from = original
    assert _bound(rewritten) == ('push',)  # ... the rewrite chain answers for it


def test_a_delegated_child_reads_nothing_of_its_parent_s_turn():
    from agent.subagents.child_run import _ChildRun
    from gateway.session_context import clear_session_vars, set_session_vars
    from hermes_cli.plugin_session import webhook_delivery_platforms
    seen = []

    class Child:
        session_id, model, provider = 'child', 'some/model', 'openrouter'

        def run_conversation(self, **kwargs):
            seen.append(webhook_delivery_platforms())
            return {'completed': True, 'final_response': 'ok'}

    event = MessageEvent(text='x', source=_source('webhook'))
    event.set_webhook_delivery_platforms('push')
    tokens = set_session_vars(platform='webhook', chat_id='s', session_key='s', session_id='agent-s', turn_event=event)
    try:
        seen.append(webhook_delivery_platforms())
        _ChildRun(Child(), SimpleNamespace(_current_task_id=None), 0, 'Probe', None, None).await_child()
    finally:
        clear_session_vars(tokens)
    assert seen == [('push',), None]


@pytest.mark.parametrize('fork', ['plugin_fork:notifier', 'side_question', 'background_review'])
def test_a_detached_fork_reads_nothing_of_its_parent_s_turn(fork):
    from agent.turn_facade import bind_detached_fork_origin
    from gateway.session_context import clear_session_vars, set_session_vars
    from hermes_cli.plugin_session import webhook_delivery_platforms
    event = MessageEvent(text='x', source=_source('webhook'))
    event.set_webhook_delivery_platforms('push')
    tokens = set_session_vars(platform='webhook', chat_id='s', session_key='s', session_id='agent-s', turn_event=event)
    try:
        seen = [webhook_delivery_platforms()]
        with bind_detached_fork_origin(fork):
            seen.append(webhook_delivery_platforms())
            copied = contextvars.copy_context()
        seen.append(copied.run(webhook_delivery_platforms))
        seen.append(webhook_delivery_platforms())
    finally:
        clear_session_vars(tokens)
    assert seen == [('push',), None, None, ('push',)]


HOSTED_PLUGIN = '''
from hermes_cli import plugin_session


def register(ctx):
    def hook(**kw):
        answer = ctx.webhook_delivery_platforms()
        return [plugin_session.webhook_delivery_platforms(), answer, type(answer).__name__]
    ctx.register_hook("post_llm_call", hook)
'''


@pytest.mark.platforms('any')  # the host is a child process
def test_a_hosted_plugin_reads_a_tuple_through_ctx_and_nothing_at_module_level(tmp_path, monkeypatch):
    from gateway.session_context import clear_session_vars, set_session_vars
    from hermes_cli.plugins import PluginManager
    from tests.hermes_cli.plugin_host_support import _home_with_plugins
    _home_with_plugins(tmp_path, monkeypatch, {'hostedwebhook': HOSTED_PLUGIN}, isolation='host')
    manager = PluginManager()
    manager.discover_and_load()

    def turn(deliver):
        event = MessageEvent(text='x', source=_source('webhook'))
        event.set_webhook_delivery_platforms(deliver)
        tokens = set_session_vars(platform='webhook', chat_id='s', session_key='s', session_id='agent-s',
                                  turn_event=event)
        try:
            return manager.invoke_hook('post_llm_call', session_id='agent-s')
        finally:
            clear_session_vars(tokens)
    try:
        assert manager._plugins['hostedwebhook'].error is None
        # The hook's own return crosses back as JSON (a list); its type name is read in the host.
        assert contextvars.Context().run(turn, 'push') == [[None, ['push'], 'tuple']]
        assert contextvars.Context().run(turn, 'log') == [[None, [], 'tuple']]
        assert contextvars.Context().run(turn, None) == [[None, None, 'NoneType']]
        assert contextvars.Context().run(manager.invoke_hook, 'post_llm_call') == [[None, None, 'NoneType']]
    finally:
        manager.unload()
        manager._plugin_host().shutdown()

"""``gateway.chats_follow_provider_config``: a local chat takes its provider's address and key from the profile's present
config and keeps its own provider and model.

Without the setting a chat keeps the provider settings of its creation. A profile that two gateways serve in turn, one
of them with other values (a managed address, another value behind ``${NAME}``), then has chats that call the wrong
address or are refused. The rule here: once a chat was created or opened with the setting on, its next turn goes where
a new chat with the same provider and model would go, with the same key, on both sides and as often as they alternate.

Real: SessionStore, SessionAuthority, AuthorityConnection, config.yaml, the managed directory, a new owner over the same
store for each start, and the turn's own route resolution. No endpoint answers, except in the last test: real gateway
processes and two model servers that record what they are sent.
"""
import asyncio
import json
import sqlite3
import threading
from contextlib import asynccontextmanager
from dataclasses import replace
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.fixtures.storage_read import session_row
from tests.waiting import async_wait_until

OWN, PINNED, OTHER = (f'http://127.0.0.1:{port}/v1' for port in (1, 2, 3))
VAR, SETTING = '${LAB_KEY}', {'gateway': {'chats_follow_provider_config': True}}
LEFT = ('launch_credentials_unavailable', 'model.provider')  # the profile no longer has the chat's provider or address
# form: (config.yaml, what the managed scope pins inside, (address, key) outside, (address, key) inside)
FORMS = {
    'address': ({'model': {'provider': 'custom', 'default': 'm', 'base_url': OWN, 'api_key': VAR}},
                {'model': {'base_url': PINNED}}, (OWN, 'key-real'), (PINNED, 'key-placeholder')),
    'address-and-pointer': ({'model': {'provider': 'custom', 'default': 'm', 'base_url': OWN, 'key_env': 'LAB_KEY'}},
                            {'model': {'base_url': PINNED}}, (OWN, 'key-real'), (PINNED, 'key-placeholder')),
    'address-without-provider': ({'model': {'default': 'm', 'base_url': OWN, 'api_key': VAR}},
                                 {'model': {'base_url': PINNED}}, (OWN, 'key-real'), (PINNED, 'key-placeholder')),
    'entry': ({'model': {'provider': 'desk', 'default': 'm'}, 'providers': {'desk': {'base_url': OWN, 'api_key': VAR}}},
              {'providers': {'desk': {'base_url': PINNED}}}, (OWN, 'key-real'), (PINNED, 'key-placeholder')),
    'legacy-entry': ({'model': {'provider': 'custom:desk', 'default': 'm'},
                      'custom_providers': [{'name': 'desk', 'base_url': OWN, 'api_key': VAR}]},
                     {'custom_providers': [{'name': 'desk', 'base_url': PINNED, 'key_env': 'LAB_KEY'}]},
                     (OWN, 'key-real'), (PINNED, 'key-placeholder')),
    'local-models': ({'model': {'provider': 'llamacpp', 'default': 'm'}, 'local_runtime': {'enabled': True}},
                     {'providers': {'llamacpp': {'base_url': PINNED, 'key_env': 'HERMES_LOCAL_MODEL_KEY'}},
                      'local_runtime': {'enabled': False}}, (OWN, 'key-boot'), (PINNED, 'key-placeholder')),
    'key-only': ({'model': {'provider': 'custom', 'default': 'm', 'base_url': OWN, 'api_key': VAR}}, {},
                 (OWN, 'key-real'), (OWN, 'key-placeholder')),
    'key-only-entry': ({'model': {'provider': 'desk', 'default': 'm'},
                        'providers': {'desk': {'base_url': OWN, 'api_key': VAR}}}, {},
                       (OWN, 'key-real'), (OWN, 'key-placeholder')),
}


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """The profile's files, the managed directory, and starts of a gateway over them."""
    from gateway import run
    from hermes_cli.local_runtime import endpoint
    from hermes_cli.managed_scope import invalidate_managed_cache
    from hermes_constants import get_hermes_home
    home, managed = get_hermes_home(), tmp_path / 'managed'
    home.mkdir(parents=True, exist_ok=True)
    managed.mkdir()
    monkeypatch.setattr(run, '_hermes_home', home)
    monkeypatch.setattr(endpoint, 'resolve_llamacpp_endpoint', lambda config=None, **_: {
        'base_url': OWN, 'api_key': 'key-boot'})
    starts = []

    def profile(config):
        (home / 'config.yaml').write_text(json.dumps(config))

    @asynccontextmanager
    async def gateway(inside=False, pins=None):
        """One gateway start. *inside*: with the managed scope *pins* and a placeholder for every key."""
        from gateway.config import GatewayConfig
        from gateway.run_turn_prepare import GatewayTurnPrepareMixin
        from gateway.session import SessionStore
        from gateway.session_authority import initialize_session_authority
        from gateway.session_controls import AuthorityConnection
        (managed / 'config.yaml').write_text(json.dumps(pins if inside and pins else {}))
        monkeypatch.setenv('HERMES_MANAGED_DIR', str(managed))
        monkeypatch.setenv('LAB_KEY', 'key-placeholder' if inside else 'key-real')
        monkeypatch.setenv('LAB_TEAM_KEY', 'team-placeholder' if inside else 'team-real')
        if inside:
            monkeypatch.setenv('HERMES_LOCAL_MODEL_KEY', 'key-placeholder')
        else:
            monkeypatch.delenv('HERMES_LOCAL_MODEL_KEY', raising=False)
        invalidate_managed_cache()
        store = SessionStore(home / 'sessions', GatewayConfig())
        runner = SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False,
                                 _cached_agent_for=lambda route: None, _evict_cached_agent=lambda route: None,
                                 _set_session_reasoning_override=lambda route, value: None, _handle_message=None,
                                 _peek_session_state=lambda key: None)
        runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
        runner._resolve_session_agent_runtime = (
            lambda **kw: GatewayTurnPrepareMixin._resolve_session_agent_runtime(runner, **kw))
        starts.append(store)
        authority = await initialize_session_authority(
            runner, profile_id=str(home), instance_id=f'start-{len(starts)}')
        owner = AuthorityConnection(authority, object(), {'user_id': 'human'})
        try:
            yield _Gateway(authority, owner, home)
        finally:
            await owner.close()
            store.close_all_db_handles()
    yield SimpleNamespace(profile=profile, gateway=gateway, home=home)
    invalidate_managed_cache()


class _Gateway:
    def __init__(self, authority, owner, home):
        self.authority, self.owner, self.home, self.count = authority, owner, home, 0

    async def call(self, method, **params):
        reply = await self.owner.dispatch({'id': 1, 'method': method, 'params': params})
        assert 'result' in reply, reply
        return reply['result']

    async def create(self, **choices):
        self.count += 1
        return (await self.call('session.create', **{'source': 'gui', 'cwd': str(self.home), **choices},
                                request_id=f'{self.authority.instance_id}-{self.count}'))['session_id']

    async def open(self, sid):
        await self.call('session.resume', session_id=sid)

    async def reply(self, sid, operation, **payload):
        row = session_row(self.authority.persistence, sid)
        self.count += 1
        return await self.owner.dispatch({'id': 1, 'method': 'session.mutate', 'params': {
            'session_id': sid, 'operation': operation, 'payload': payload,
            'request_id': f'{self.authority.instance_id}-edit-{self.count}',
            'expected_revision': row['runtime_revision'], 'expected_generation': row['runtime_generation']}})

    async def edit(self, sid, operation, **payload):
        reply = await self.reply(sid, operation, **payload)
        assert 'result' in reply and reply['result'].get('status') not in ('confirmation_required', 'refused'), reply

    async def pick(self, sid, **payload):
        await self.edit(sid, 'model', **payload)

    def policy(self, sid):
        """The chat's policy, restored without a client when nobody opened it."""
        from gateway.session_local_recovery import restore_local_session
        from gateway.session_policy import policy_for_source
        if sid not in self.authority.sessions:
            restore_local_session(self.authority, sid)
        return policy_for_source(self.authority.runner, self.authority.sessions[sid].source)

    def runtime(self, sid):
        """``(model, runtime)`` of the chat's next turn, in the policy scope a turn enters."""
        from gateway.session_policy import policy_scope
        with policy_scope(self.policy(sid), authority=self.authority):
            return self.authority.runner._resolve_session_agent_runtime(source=self.authority.sessions[sid].source)

    def route(self, sid):
        model, runtime = self.runtime(sid)
        return model, runtime.get('base_url'), runtime.get('api_key')

    def outcome(self, sid):
        """The next turn's route, or the reason and field it is refused with, and the fallbacks of its config."""
        from persistence.core.errors import AuthorityRefusal
        try:
            return self.route(sid), self.policy(sid).config(self.authority).get('fallback_providers')
        except AuthorityRefusal as refusal:
            return (refusal.reason, refusal.field), None


@pytest.mark.asyncio
@pytest.mark.parametrize('picks', [False, True], ids=['no-pick', 'own-pick'])
@pytest.mark.parametrize('begun_inside', [False, True], ids=['begun-outside', 'begun-inside'])
@pytest.mark.parametrize('form', FORMS)
async def test_a_chat_reaches_the_present_address_with_the_present_key_on_both_sides(lab, form, begun_inside, picks):
    """The setting stands in the managed scope only, so the other gateway knows it from the chat's mark alone. A chat
    with its own ``/model`` pick on the profile's provider makes it on the side where it was not begun."""
    config, pins, outside, inside = FORMS[form]
    lab.profile(config)
    pins, model, sid = {**pins, **SETTING}, 'm', None
    for turn in range(4):
        here = begun_inside == (turn % 2 == 0)
        async with lab.gateway(here, pins) as gw:
            if sid is None:
                sid = await gw.create()
            else:
                await gw.open(sid)
            if picks and turn == 1:
                model = 'picked'
                await gw.pick(sid, model=model)
            assert gw.route(sid) == (model, *(inside if here else outside)), (turn, here)
            assert gw.route(sid) == gw.route(await gw.create(**({} if model == 'm' else {'model': model})))


@pytest.mark.asyncio
@pytest.mark.parametrize('begun_inside', [False, True], ids=['begun-outside', 'begun-inside'])
@pytest.mark.parametrize('how', ['at-creation', 'later'])
async def test_a_chat_on_another_provider_than_the_profiles_keeps_it(lab, how, begun_inside):
    config = {**FORMS['address'][0], 'providers': {'team': {'base_url': OTHER, 'api_key': '${LAB_TEAM_KEY}'}}, **SETTING}
    lab.profile(config)
    pins, choice, sid = FORMS['address'][1], {'model': 'x', 'provider': 'team'}, None
    for turn in range(4):
        here = begun_inside == (turn % 2 == 0)
        if turn == 2:  # the user's new default model is not this chat's
            lab.profile({**config, 'model': {**config['model'], 'default': 'new-default'}})
        async with lab.gateway(here, pins) as gw:
            if sid is None:
                sid = await gw.create(**(choice if how == 'at-creation' else {}))
                if how == 'later':
                    await gw.pick(sid, **choice)
            else:
                await gw.open(sid)
            assert gw.route(sid) == ('x', OTHER, 'team-placeholder' if here else 'team-real')
    async with lab.gateway(True, {**pins, 'providers': {'team': {'base_url': PINNED}}}) as gw:
        assert gw.route(sid) == ('x', PINNED, 'team-placeholder')


@pytest.mark.asyncio
async def test_a_chat_on_local_models_keeps_them_beside_another_profile_default(lab):
    """The profile runs a server of the user's, the chat Hermes's own: both are plain endpoints outside."""
    _, pins, outside, inside = FORMS['local-models']
    lab.profile({'model': {'provider': 'custom', 'default': 'm', 'base_url': OTHER}, 'local_runtime': {'enabled': True},
                 **SETTING})
    async with lab.gateway() as gw:
        sid = await gw.create(provider='llamacpp', model='local')
        assert gw.route(sid) == ('local', *outside)
    for here in (True, False, True):
        async with lab.gateway(here, pins) as gw:
            assert gw.route(sid) == ('local', *(inside if here else outside))


@pytest.mark.asyncio
@pytest.mark.parametrize('picked', [False, True], ids=['no-pick', 'own-pick'])
async def test_a_chat_keeps_its_model_when_the_users_address_or_default_model_changes(lab, picked):
    lab.profile({'model': {'provider': 'custom', 'default': 'm', 'base_url': OWN, 'api_key': 'key-one'}, **SETTING})
    async with lab.gateway() as gw:
        sid = await gw.create()
        if picked:
            await gw.pick(sid, model='picked')
    model = 'picked' if picked else 'm'
    lab.profile({'model': {'provider': 'custom', 'default': 'new', 'base_url': OTHER, 'api_key': 'key-two'}})
    async with lab.gateway() as gw:
        assert gw.route(sid) == (model, OTHER, 'key-two')
    # Without a key for the new address, the old one is not sent there.
    lab.profile({'model': {'provider': 'custom', 'default': 'new', 'base_url': PINNED}})
    async with lab.gateway() as gw:
        await gw.open(sid)
        assert gw.route(sid)[:2] == (model, PINNED) and gw.route(sid)[2] not in ('key-one', 'key-two')
    # The profile left the plain address the chat was on for another provider: what was said to a server of the user's
    # is not sent there. The chat is refused, like one whose key was removed, until the user picks a model.
    lab.profile({'model': {'provider': 'desk', 'default': 'new'},
                 'providers': {'desk': {'base_url': OTHER, 'api_key': 'key-desk'}}})
    async with lab.gateway() as gw:
        await gw.open(sid)
        assert gw.outcome(sid)[0] == LEFT
        await gw.pick(sid, model='new', provider='desk')
        assert gw.route(sid) == ('new', OTHER, 'key-desk')


@pytest.mark.asyncio
@pytest.mark.parametrize('before', [
    {'model': {'provider': 'deepseek', 'default': 'm', 'base_url': OWN, 'api_key': 'key-one'}},
    {'model': {'provider': 'custom', 'default': 'm', 'base_url': OWN, 'key_env': 'LAB_KEY'}},
    {'model': {'provider': 'gone', 'default': 'm'}, 'providers': {'gone': {'base_url': OWN, 'api_key': 'key-one'}}},
    {'model': {'provider': 'custom', 'default': 'm', 'base_url': OWN}},
], ids=['built-in-at-an-address', 'pointer', 'removed-entry', 'no-key'])
async def test_a_chat_whose_provider_left_the_profile_gets_no_other_key(lab, monkeypatch, before):
    """No other key and no other provider: a chat that had a key is refused before its turn starts. A server without a
    key goes on answering at its address, as without the setting."""
    from gateway.session_policy import policy_scope
    from persistence.core.errors import AuthorityRefusal
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'key-unrelated')
    lab.profile({**before, **SETTING})
    async with lab.gateway() as gw:
        sid = await gw.create()
        assert gw.route(sid)[:2] == ('m', OWN) and gw.policy(sid).follows_provider
    lab.profile({'model': {'provider': 'desk', 'default': 'new'}, 'providers': {'desk': {'base_url': OTHER, 'api_key': 'key-desk'}},
                 'fallback_providers': [{'provider': 'desk', 'model': 'f'}]})
    async with lab.gateway() as gw:
        await gw.open(sid)
        if set(before['model']) == {'provider', 'default', 'base_url'}:
            assert gw.route(sid) == ('m', OWN, 'no-key-required')
            await gw.pick(sid, model='other')  # a plain name stays on the chat's own server
            assert gw.route(sid) == ('other', OWN, 'no-key-required')
        else:
            assert gw.outcome(sid)[0] == LEFT
            with pytest.raises(AuthorityRefusal), policy_scope(gw.policy(sid), authority=gw.authority):
                pytest.fail('the turn started')
        await gw.pick(sid, model='new', provider='desk')
        assert gw.route(sid) == ('new', OTHER, 'key-desk')


@pytest.mark.asyncio
async def test_a_chat_begun_inside_sends_no_key_to_that_address_once_the_profile_left_it(lab):
    config, pins, _, inside = FORMS['address-and-pointer']
    lab.profile(config)
    async with lab.gateway(True, {**pins, **SETTING}) as gw:
        sid = await gw.create()
        assert gw.route(sid) == ('m', *inside)
    lab.profile({'model': {'provider': 'desk', 'default': 'new'}, 'providers': {'desk': {'base_url': OTHER, 'key_env': 'LAB_KEY'}}})
    async with lab.gateway() as gw:
        await gw.open(sid)
        assert gw.outcome(sid)[0] == LEFT


@pytest.mark.asyncio
async def test_a_config_that_only_mentions_the_mark_marks_no_chat(lab):
    lab.profile({**FORMS['address'][0], 'agent': {'personalities': {'p': 'explain provider_followed'}}})
    async with lab.gateway() as gw:
        sid = await gw.create()
        assert 'provider_followed' in gw.policy(sid).config_json and not gw.policy(sid).followed_sections
        assert gw.route(sid) == ('m', OWN, 'key-real')


@pytest.mark.asyncio
@pytest.mark.parametrize('choice', [
    {'model': 'x', 'provider': 'custom', 'base_url': OTHER}, {'model': 'fast'},
    {'model': 'm', 'provider': 'custom', 'base_url': OWN, 'safe_mode': True},
    {'model': 'm', 'provider': 'custom', 'base_url': OWN, 'ignore_user_config': True},
], ids=['launch-address', 'alias-address', 'safe-mode', 'ignore-user-config'])
async def test_an_address_picked_for_the_chat_and_a_bypass_launch_are_not_touched(lab, choice):
    lab.profile({**FORMS['address'][0], **SETTING, 'model_aliases': {
        'fast': {'model': 'x', 'provider': 'custom', 'base_url': OTHER}}})
    async with lab.gateway() as gw:
        sid = await gw.create(**{'source': 'cli', **choice})
        before = gw.route(sid)
        assert before[1] == choice.get('base_url', OTHER)
    for here in (True, False):
        async with lab.gateway(here, FORMS['address'][1]) as gw:
            await gw.open(sid)
            assert gw.route(sid) == before


@pytest.mark.asyncio
async def test_a_typed_alias_with_its_own_address_keeps_it(lab):
    config = {**FORMS['address'][0], 'model_aliases': {
        'fast': {'model': 'x', 'provider': 'custom', 'base_url': OTHER}, 'same': {'model': 'y', 'base_url': OWN}}}
    lab.profile(config)
    async with lab.gateway() as gw:
        before, plain = await gw.create(), await gw.create()
        await gw.pick(before, model='fast')
        assert gw.route(before)[:2] == ('x', OTHER)
    async with lab.gateway(True, {**FORMS['address'][1], **SETTING}) as gw:
        after = await gw.create()
        await gw.pick(after, model='fast')
        assert gw.route(after)[:2] == ('x', OTHER)
        for sid in (before, plain, after):
            await gw.open(sid)
        assert [gw.route(sid)[:2] for sid in (before, plain, after)] == [('x', OTHER), ('m', PINNED), ('x', OTHER)]
        assert gw.route(before)[2] not in ('key-real', 'key-placeholder')
        await gw.pick(after, model='another')  # a plain name selects the profile's server again
    async with lab.gateway() as gw:
        assert [gw.route(sid)[:2] for sid in (before, after)] == [('x', OTHER), ('another', OWN)]


@pytest.mark.asyncio
async def test_a_chat_that_follows_its_whole_profile_keeps_its_pick_at_the_present_address(lab):
    """A Bot Chat: its pick holds until the profile selects another model, as without the setting."""
    config, pins, outside, inside = FORMS['address']
    lab.profile(config)
    async with lab.gateway() as gw:
        sid = await gw.create(follow_profile_config=True)
        await gw.pick(sid, model='picked')
    for here in (True, False, True):
        async with lab.gateway(here, {**pins, **SETTING}) as gw:
            await gw.open(sid)
            assert gw.route(sid) == ('picked', *(inside if here else outside))
    lab.profile({'model': {**config['model'], 'default': 'new'}})
    async with lab.gateway() as gw:
        assert gw.route(sid) == ('new', *outside)


@pytest.mark.asyncio
async def test_a_chat_created_to_stay_frozen_does_not_follow(lab):
    lab.profile({**FORMS['address'][0], **SETTING})
    async with lab.gateway() as gw:
        sid = await gw.create(follow_profile_config=False)
        lab.profile({'model': {**FORMS['address'][0]['model'], 'base_url': OTHER}, **SETTING})
        await gw.open(sid)
        assert gw.route(sid) == ('m', OWN, 'key-real')


@pytest.mark.asyncio
async def test_a_launch_key_stays_with_its_launch(lab):
    lab.profile({**FORMS['address'][0], **SETTING})
    async with lab.gateway() as gw:
        sid = await gw.create(api_key='key-launch')
        await gw.open(sid)
        assert gw.route(sid) == ('m', OWN, 'key-launch')
        lab.profile({'model': {**FORMS['address'][0]['model'], 'base_url': OTHER}, **SETTING})
        assert gw.route(sid) == ('m', OWN, 'key-launch')


@pytest.mark.asyncio
async def test_without_the_setting_a_chat_is_stored_and_runs_as_before(lab):
    from persistence.core.errors import AuthorityRefusal
    lab.profile(FORMS['address'][0])
    async with lab.gateway() as gw:
        sid = await gw.create()
    async with lab.gateway(True, FORMS['address'][1]) as gw:
        await gw.open(sid)
        assert 'provider_followed' not in gw.policy(sid).config_json and not gw.policy(sid).followed_sections
        with pytest.raises(AuthorityRefusal, match='launch_credentials_unavailable'):
            gw.route(sid)
    async with lab.gateway() as gw:
        assert gw.route(sid) == ('m', OWN, 'key-real')


@pytest.mark.asyncio
async def test_only_the_provider_settings_follow_and_no_key_is_stored(lab):
    config = {**FORMS['entry'][0], **SETTING, 'agent': {'reasoning_effort': 'low'}, 'platform_toolsets': {'cli': ['web']}}
    lab.profile(config)
    async with lab.gateway() as gw:
        sid = await gw.create()
        await gw.pick(sid, model='picked')
        lab.profile({**config, 'agent': {'reasoning_effort': 'high'}, 'platform_toolsets': {'cli': ['terminal']}})
        policy = gw.policy(sid)
        running = policy.config(gw.authority)
        # A chat that is open keeps its tools and its reasoning level until it is opened again.
        assert 'web' in policy.current_toolsets(running) and running['agent']['reasoning_effort'] == 'low'
    async with lab.gateway(True, FORMS['entry'][1]) as gw:
        await gw.open(sid)
        await gw.pick(sid, model='again')
        await gw.edit(sid, 'reasoning', effort='medium')
        assert 'web' not in gw.policy(sid).toolsets
        stored = json.dumps(dict(gw.authority.persistence.bindings.receipt(sid).policy))
    assert 'key-real' not in stored and 'key-placeholder' not in stored


@pytest.mark.asyncio
@pytest.mark.parametrize('choices', [{}, {'follow_profile_config': True}], ids=['chat', 'bot-chat'])
async def test_a_chat_opened_while_it_works_follows_from_a_later_open(lab, choices):
    from gateway.session_contract import SessionRef, Submission
    lab.profile(FORMS['address'][0])
    async with lab.gateway() as gw:
        sid = await gw.create(**choices)
        entered, release = asyncio.Event(), asyncio.Event()

        async def turn(event):
            entered.set()
            await release.wait()
            return 'ok'
        gw.authority.runner._handle_message = turn
        ref = SessionRef(gw.authority.profile_id, sid)
        await gw.authority.submit(gw.owner.actor, Submission('running', ref, {'text': 'RUNNING'}, 'queue'))
        await asyncio.wait_for(entered.wait(), 10)
        lab.profile({**FORMS['address'][0], **SETTING})
        viewer = type(gw.owner)(gw.authority, object(), {'user_id': 'human'})
        try:
            async def reopen():
                reply = await viewer.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': sid}})
                assert 'result' in reply, reply
            await reopen()
            assert not gw.policy(sid).follows_provider
            release.set()
            await async_wait_until(lambda: gw.authority._handle(ref).execution_state == 'idle', timeout=10,
                                   what='the running turn to end')
            await reopen()
            assert gw.policy(sid).follows_provider and gw.route(sid) == ('m', OWN, 'key-real')
        finally:
            release.set()
            await viewer.close()


# A model server at the profile's own address, others at their own, with each way to give an alias its key.
ALIASES = {'near': {'model': 'x', 'provider': 'custom', 'base_url': OWN},
           'keyed': {'model': 'x', 'provider': 'custom', 'base_url': OTHER, 'api_key': 'key-alias'},
           'pointer': {'model': 'x', 'provider': 'custom', 'base_url': OTHER, 'key_env': 'LAB_TEAM_KEY'},
           'key-only': {'model': 'x', 'provider': 'custom', 'key_env': 'LAB_TEAM_KEY'}}


@pytest.mark.asyncio
@pytest.mark.parametrize('follows_profile', [False, True], ids=['chat', 'bot-chat'])
@pytest.mark.parametrize('launch, pick, first', [
    ({'model': 'x', 'provider': 'custom', 'base_url': OWN}, None, (OWN, 'key-real')),
    ({'model': 'near'}, None, (OWN, 'key-real')),
    ({}, 'near', (OWN, 'key-real')),
    ({}, 'keyed', (OTHER, 'key-alias')),
    ({}, 'nested', (OTHER, 'key-nested')),
    ({}, 'pointer', (OTHER, 'team-real')),
    ({}, 'key-only', (OWN, 'key-real')),  # an alias without an address runs on the profile's
], ids=['launch-address', 'launch-alias', 'near', 'keyed', 'nested', 'pointer', 'key-only'])
async def test_a_chat_on_a_picked_address_or_key_runs_as_without_the_setting(lab, launch, pick, first, follows_profile):
    """The same steps with the setting off and on: address, key, refusals and fallbacks are the same at each of them,
    also after the profile gave its aliases, its server and its fallbacks other values."""
    config = {**FORMS['address'][0], 'providers': {'desk': {'base_url': PINNED, 'api_key': 'key-desk'}},
              'fallback_providers': [{'provider': 'desk', 'model': 'f'}], 'model_aliases': ALIASES}
    config['model'] = {**config['model'], 'aliases': {'nested': {**ALIASES['keyed'], 'api_key': 'key-nested'}}}
    moved = {name: {**entry, 'base_url': PINNED, 'api_key': 'key-moved'} for name, entry in ALIASES.items()}
    later = {**config, 'model_aliases': moved, 'fallback_providers': [{'provider': 'desk', 'model': 'g'}],
             'model': {**config['model'], 'base_url': PINNED, 'aliases': {'nested': moved['keyed']}}}
    if follows_profile:
        launch = {**launch, 'follow_profile_config': True}
    seen = []
    for setting in ({}, SETTING):
        lab.profile({**config, **setting})
        async with lab.gateway() as gw:
            sid = await gw.create(**launch)
            if pick:
                await gw.pick(sid, model=pick)
            steps = [gw.outcome(sid)]
            if not (follows_profile and pick == 'nested'):  # a Bot Chat loses that key, with the setting off as well
                assert steps[0][0] == ('x', *first)
            lab.profile({**later, **setting})
            steps.append(gw.outcome(sid))
        async with lab.gateway() as gw:
            steps.append(gw.outcome(sid))
            await gw.open(sid)
            steps.append(gw.outcome(sid))
        seen.append(steps)
    assert seen[1] == seen[0]


@pytest.mark.asyncio
@pytest.mark.parametrize('form', ['address', 'address-and-pointer', 'entry', 'legacy-entry', 'local-models'])
async def test_a_model_picked_before_the_setting_was_on_follows_and_an_alias_does_not(lab, form):
    """What a chat is on comes from the chat itself. The aliases say nothing: one it runs on can be gone by now, and one
    it never used can name its model and address."""
    config, pins, outside, inside = FORMS[form]
    lab.profile({**config, 'model_aliases': ALIASES})
    async with lab.gateway() as gw:
        plain, picked, alias = [await gw.create() for _ in range(3)]
        await gw.pick(picked, model='picked')
        await gw.pick(alias, model='pointer')
    lab.profile({**config, 'model_aliases': {'unused': {'model': 'm', 'provider': 'custom', 'base_url': outside[0]},
                                             'other': {'model': 'picked', 'provider': 'custom', 'base_url': outside[0]}}})
    for here in (True, False):
        async with lab.gateway(here, {**pins, **SETTING}) as gw:
            for sid in (plain, picked, alias):
                await gw.open(sid)
            present = inside if here else outside
            assert [gw.route(sid) for sid in (plain, picked)] == [('m', *present), ('picked', *present)]
            assert gw.route(alias) == ('x', OTHER, 'team-placeholder' if here else 'team-real')
            assert not gw.policy(alias).follows_provider


@pytest.mark.asyncio
@pytest.mark.parametrize('choices', [{}, {'follow_profile_config': True}], ids=['chat', 'bot-chat'])
async def test_a_second_pick_stays_on_the_provider_of_the_first(lab, choices):
    lab.profile({**FORMS['address'][0], 'providers': {'team': {'base_url': OTHER, 'api_key': '${LAB_TEAM_KEY}'}}, **SETTING})
    async with lab.gateway() as gw:
        sid = await gw.create(**choices)
        await gw.pick(sid, model='x', provider='team')
        await gw.pick(sid, model='y')
        assert gw.route(sid) == ('y', OTHER, 'team-real') and gw.policy(sid).follows_provider


@pytest.mark.asyncio
async def test_a_plain_pick_with_the_setting_on_brings_a_chat_back_to_the_profile(lab):
    config, pins, outside, inside = FORMS['entry']
    lab.profile({**config, 'model_aliases': ALIASES})
    async with lab.gateway(True, {**pins, **SETTING}) as gw:
        sid = await gw.create()
        await gw.pick(sid, model='pointer')
        assert gw.route(sid) == ('x', OTHER, 'team-placeholder')
        await gw.pick(sid, model='again', provider='desk')
        assert gw.route(sid) == ('again', *inside)
    async with lab.gateway() as gw:
        assert gw.route(sid) == ('again', *outside)


@pytest.mark.asyncio
@pytest.mark.parametrize('address', [OWN, PINNED], ids=['same-address', 'moved-address'])
async def test_a_chat_keeps_the_protocol_of_its_own_model(lab, address):
    """One server, two protocols: ``api_mode`` stands beside the default model and speaks for that one only."""
    model = {'provider': 'custom', 'default': 'claude', 'base_url': OWN, 'api_key': 'key-one', 'api_mode': 'anthropic_messages'}
    lab.profile({'model': model, **SETTING})
    async with lab.gateway() as gw:
        sid = await gw.create()
        lab.profile({'model': {**model, 'default': 'deepseek', 'api_mode': 'chat_completions', 'base_url': address}, **SETTING})
        assert gw.route(sid) == ('claude', address, 'key-one')
        assert gw.runtime(sid)[1]['api_mode'] == 'anthropic_messages'
        assert gw.runtime(await gw.create())[1]['api_mode'] == 'chat_completions'
        # A correction of the protocol of the model the chat runs reaches it.
        lab.profile({'model': {**model, 'api_mode': 'chat_completions'}, **SETTING})
        assert gw.runtime(sid)[1]['api_mode'] == 'chat_completions'


@pytest.mark.asyncio
async def test_without_a_readable_config_a_chat_is_refused_and_goes_on_once_it_is_back(lab):
    lab.profile({**FORMS['address'][0], **SETTING})
    async with lab.gateway() as gw:
        sid = await gw.create()
        (lab.home / 'config.yaml').unlink()
        assert gw.outcome(sid)[0] == ('launch_credentials_unavailable', 'config.yaml')
        reply = await gw.reply(sid, 'model', model='picked')
        assert 'launch_credentials_unavailable' in json.dumps(reply.get('error')), reply
        lab.profile({**FORMS['address'][0], **SETTING})
        assert gw.route(sid) == ('m', OWN, 'key-real')
        await gw.pick(sid, model='picked')
        assert gw.route(sid) == ('picked', OWN, 'key-real')


@pytest.mark.asyncio
async def test_an_editor_chat_can_be_forked_after_its_key_changed(lab, monkeypatch):
    from gateway import session_local_mcp
    from gateway.session_contract import SessionRef
    from gateway.session_policy_credentials import recover_config_secrets
    # Its servers are not the subject, and their client is an optional package.
    monkeypatch.setattr(session_local_mcp, 'rebind_editor_mcp', lambda authority, child, policy, servers: (policy, False))
    config, pins, _, inside = FORMS['address']
    lab.profile({**config, **SETTING, 'auxiliary': {'vision': {'provider': 'custom', 'base_url': OTHER, 'api_key': 'key-side'}}})
    async with lab.gateway() as gw:
        sid = await gw.create(source='acp')
    async with lab.gateway(True, pins) as gw:
        assert gw.route(sid) == ('m', *inside)

        async def gate():
            return {'snapshot': {}}
        prepared, _ = await session_local_mcp.prepare_branch_editor(
            gw.authority, SessionRef(gw.authority.profile_id, sid), [], gate)
        child = replace(gw.policy(sid), config_secret_ref=prepared['config_secret_ref'])
        assert recover_config_secrets(gw.authority, child) == {('auxiliary', 'vision', 'api_key'): 'key-side'}


@pytest.mark.platforms('linux')
def test_real_gateways_send_a_chats_turns_to_their_own_address(tmp_path):
    """One profile, a managed directory, real gateway processes in turn. Each address records the keys it is sent."""
    from tests.fixtures.child_env import hermes_child_env
    from tests.gateway.fixtures.local_recovery_probe import Model, daemon, rpc, websocket

    class Recorder(Model):
        def do_POST(self):
            self.server.keys.append(self.headers.get('Authorization'))
            super().do_POST()

    root, home, user, managed = (Path(__file__).resolve().parents[2], tmp_path / 'state', tmp_path / 'user',
                                 tmp_path / 'managed')
    home.mkdir(mode=0o700)
    user.mkdir()
    managed.mkdir()
    peers = {}
    for name in ('own', 'pinned'):
        peers[name] = peer = ThreadingHTTPServer(('127.0.0.1', 0), Recorder)
        peer.requests, peer.keys = [], []
        threading.Thread(target=peer.serve_forever, daemon=True).start()
    urls = {name: f'http://127.0.0.1:{peer.server_port}/v1' for name, peer in peers.items()}
    (home / 'config.yaml').write_text(json.dumps({
        'gateway': {'multiplex_profiles': False}, 'compression': {'enabled': False},
        'model': {'provider': 'desk', 'default': 'm'},
        'providers': {'desk': {'base_url': urls['own'], 'api_key': VAR}},
        'auxiliary': {'title_generation': {'enabled': False}}, 'platform_toolsets': {'cli': []}}))

    def settled(name):
        with sqlite3.connect(home / 'state.db') as db:
            row = db.execute('SELECT status FROM session_admissions WHERE request_id=?', (name,)).fetchone()
        return row and row[0] == 'terminal'

    async def turns(desc, chats, name):
        async with websocket(home, desc) as ws:
            async def call(method, **params):
                reply = await rpc(ws, method, **params)
                assert 'result' in reply, reply
                return reply['result']
            created = await call('session.create', source='tui', request_id=name, toolsets=[])
            for sid in (*chats, created['session_id']):
                text = f'{name} {sid}'
                await call('session.resume', session_id=sid)
                await call('prompt.submit', session_id=sid, input_id=text, text=text)
                await async_wait_until(lambda: settled(text), timeout=30, what=text)
            return [*chats, created['session_id']]

    chats = []
    try:
        for name, key in (('own', 'key-real'), ('pinned', 'key-placeholder'), ('own', 'key-real')):
            (managed / 'config.yaml').write_text(json.dumps(
                {'providers': {'desk': {'base_url': urls['pinned']}}, **SETTING} if name == 'pinned' else {}))
            env = hermes_child_env(('PATH', 'LANG', 'TZ', 'TIRITH_ENABLED'))
            env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
                       HERMES_MANAGED_DIR=str(managed), LAB_KEY=key, PYTHONUNBUFFERED='1')
            for peer in peers.values():
                peer.requests.clear()
                peer.keys.clear()
            with daemon(root, home, env, barrier=False) as (_, desc):
                chats = asyncio.run(turns(desc, chats, f'{name}-{len(chats)}'))
            silent = peers['pinned' if name == 'own' else 'own']
            assert not silent.keys, f'{name}: a chat called the other address'
            asked = [json.dumps(request['messages'][-1]) for request in peers[name].requests]
            assert all(any(sid in text for text in asked) for sid in chats), f'{name}: a chat was not answered'
            assert set(peers[name].keys) == {f'Bearer {key}'}
    finally:
        for peer in peers.values():
            peer.shutdown()
            peer.server_close()

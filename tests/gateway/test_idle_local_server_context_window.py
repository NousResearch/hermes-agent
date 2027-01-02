"""An idle chat on the local server keeps the window that server gave it (#171933)."""
import json
from types import SimpleNamespace

import pytest

from agent.compaction import context_accounting
from gateway.session_tui_reads import _idle_lookup
from tests.gateway import test_tui_context_breakdown_scope as scope

owner = scope.owner
MODEL, SERVER = 'qwen4-8b-instruct', 'http://127.0.0.1:18080/v1'


@pytest.mark.asyncio
async def test_an_idle_chat_on_the_local_server_shows_its_own_window(owner):
    """The turn runs the local server as a bare ``custom`` endpoint, which never equals the agent's provider
    name, so the chat's own route was dropped and the model's name matched a hosted model's 131K."""
    def profile(**model):
        (owner.home / 'config.yaml').write_text(json.dumps({'model': {'default': MODEL, 'provider': 'llamacpp', **model}}))

    async def window():
        return (await owner.call('session.context_breakdown', session_id=sid))['context_max']

    profile()
    sid, stored = await scope._agentless_session(owner, 'local', {'version': 'v', 'tools': []}, follow_profile_config=True)
    assert await window() == 0  # never ran: no number rather than a hosted model's

    def ran(provider, model=MODEL):
        owner.authority.persistence.sessions.patch_model_config(stored, {
            '_context_route': {'model': model, 'provider': 'custom', 'base_url': SERVER, 'context_length': 65_536},
            'gateway_runtime': {'model': model, 'provider': provider, 'base_url': SERVER}})
    ran('llamacpp')
    assert await window() == 65_536
    profile(context_length=32_768)
    assert await window() == 32_768  # an explicit setting wins
    profile()
    ran('basalt-pc')
    assert await window() == 0  # the same model on another provider: its window is not the local server's
    ran('llamacpp', model='another-model')
    assert await window() == 0


@pytest.mark.parametrize(('requested', 'block', 'held_url', 'expected'), [
    ('llamacpp', {}, SERVER, 65_536),
    ('llama.cpp', {}, SERVER, 65_536),  # another accepted name for the same server
    ('work-relay', {}, SERVER, 0),  # an unrelated custom endpoint
    ('llamacpp', {}, 'http://127.0.0.1:9999/v1', 0),  # the chat has moved to another address since
    ('llamacpp', {'base_url': 'http://127.0.0.1:9999/v1'}, SERVER, 0),  # the setting names another address now
])
def test_an_idle_chat_on_a_server_started_outside_hermes_keeps_its_window(
    tmp_path, monkeypatch, requested, block, held_url, expected,
):
    """Hermes only detects that server, so the runtime records both of the chat's routes as ``custom``: the
    name the turn asked for, saved by the turn itself, is what ties them to the local server."""
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    config = {'model': {'default': MODEL, 'provider': 'llamacpp', **block}}
    saved = {}
    agent = SimpleNamespace(
        model=MODEL, provider='custom', requested_provider=requested, base_url=SERVER, session_id='s1',
        _session_db=SimpleNamespace(patch_session_model_config=lambda _sid, patch: saved.update(patch)))
    monkeypatch.setattr(context_accounting, '_known_window', lambda _agent: 65_536)
    context_accounting.persist_usage_anchor(agent, {'prompt_tokens': 41_000})
    saved['gateway_runtime'] = {'model': MODEL, 'provider': 'custom', 'base_url': held_url}
    assert _idle_lookup(config, MODEL, SimpleNamespace(model_config=saved)) == expected


@pytest.mark.asyncio
async def test_an_idle_chat_on_a_named_provider_shows_that_providers_window(owner):
    """The agent's default is another provider; the chat's own entry sets the window for all of its models."""
    model, url = 'qwen4-35b-a3b-basalt-nvfp4', 'http://127.0.0.1:18085/v1'

    def profile(window):
        (owner.home / 'config.yaml').write_text(json.dumps({
            'model': {'default': 'deepseek-v4', 'provider': 'openrouter'},
            'providers': {'basalt-pc': {'api': url, 'context_length': window}}}))
    profile(900_000)
    sid, stored = await scope._agentless_session(owner, 'named', {'version': 'v', 'tools': []},
                                                 model=model, provider='basalt-pc', follow_profile_config=True)
    owner.authority.persistence.sessions.patch_model_config(stored, {
        '_context_route': {'model': model, 'provider': 'custom', 'base_url': url, 'context_length': 900_000}})
    assert (await owner.call('session.context_breakdown', session_id=sid))['context_max'] == 900_000
    profile(400_000)
    assert (await owner.call('session.context_breakdown', session_id=sid))['context_max'] == 400_000


BASALT, BASALT_MOVED, TEAM = 'http://127.0.0.1:18085/v1', 'http://127.0.0.1:18086/v1', 'http://127.0.0.1:18090/v1'
NAMED = {'basalt-pc': {'api': BASALT, 'context_length': 900_000}}


def _record(url, provider='custom', asked='basalt-pc'):
    return {'model': MODEL, 'provider': provider, 'base_url': url, 'requested_provider': asked}


def test_a_chat_picked_on_a_named_provider_reads_that_entrys_window(tmp_path, monkeypatch):
    """The profile default is another provider and a turn on a named entry records a bare ``custom`` bucket:
    the entry config names answers, with its own configured window, never the default route's name match."""
    from gateway.session_tui_reads import _idle_route
    from persistence.workers.vocabulary import CONTEXT_ROUTE_MODEL_CONFIG_KEY

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    config = {'model': {'default': 'deepseek-v4', 'provider': 'basalt-pc'}, 'providers': NAMED}
    row = SimpleNamespace(model_config={CONTEXT_ROUTE_MODEL_CONFIG_KEY: _record(BASALT)})
    assert _idle_route(config, MODEL, row) == ('basalt-pc', BASALT)
    assert _idle_lookup(config, MODEL, row) == 900_000
    assert _idle_lookup(config, MODEL) == 900_000  # a chat that has not run yet reads the same entry

    # Config carries no provider of its own (a pick only the row kept): the row's selection answers, at the
    # entry's declared address, rather than the resolver's ``qwen`` catch-all.
    picked = SimpleNamespace(model_config={'provider': 'basalt-pc', 'base_url': BASALT,
                                           CONTEXT_ROUTE_MODEL_CONFIG_KEY: _record(BASALT)})
    unnamed = {'model': {'default': 'deepseek-v4'}, 'providers': NAMED}
    assert _idle_route(unnamed, MODEL, picked) == ('basalt-pc', BASALT)
    assert _idle_lookup(unnamed, MODEL, picked) == 900_000


def test_a_named_entries_window_never_survives_a_switch_away_from_it(tmp_path, monkeypatch):
    """A profile that moved from entry A to entry B with the model unchanged runs B: A's saved reading is
    not B's window, and a top-level pick (``model_in_transaction``) outranks the nested route it left."""
    from gateway.session_tui_reads import _idle_route
    from persistence.workers.vocabulary import CONTEXT_ROUTE_MODEL_CONFIG_KEY

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    entries = {**NAMED, 'team-gw': {'api': TEAM, 'context_length': 64_000}}
    config = {'model': {'default': MODEL, 'provider': 'team-gw'}, 'providers': entries}
    followed = SimpleNamespace(model_config={CONTEXT_ROUTE_MODEL_CONFIG_KEY: _record(BASALT)})
    assert _idle_route(config, MODEL, followed) == ('team-gw', TEAM)
    assert _idle_lookup(config, MODEL, followed) == 64_000

    # The committed pick rewrote the top-level provider and left the nested route on the old entry.
    picked = SimpleNamespace(model_config={
        'provider': 'team-gw',
        'gateway_runtime': {'model': MODEL, 'provider': 'basalt-pc', 'base_url': BASALT},
        CONTEXT_ROUTE_MODEL_CONFIG_KEY: _record(BASALT)})
    assert _idle_route(config, MODEL, picked) == ('team-gw', TEAM)
    assert _idle_lookup(config, MODEL, picked) == 64_000
    # Config names no provider: the row's top-level pick still outranks the nested route left beside it.
    unnamed = {'model': {'default': MODEL}, 'providers': entries}
    assert _idle_route(unnamed, MODEL, picked) == ('team-gw', TEAM)
    assert _idle_lookup(unnamed, MODEL, picked) == 64_000


def test_a_bare_model_base_url_outranks_a_stale_row_pick():
    """A frozen ``model.base_url`` with no provider (an edited endpoint) is the route: a pick from an earlier
    entry never answers for it."""
    from gateway.session_tui_reads import _idle_route
    from persistence.workers.vocabulary import CONTEXT_ROUTE_MODEL_CONFIG_KEY

    stale = SimpleNamespace(model_config={'provider': 'basalt-pc', 'base_url': BASALT,
                                          CONTEXT_ROUTE_MODEL_CONFIG_KEY: _record(BASALT)})
    provider, url = _idle_route({'model': {'default': MODEL, 'base_url': SERVER}}, MODEL, stale)
    assert url.rstrip('/') == SERVER.rstrip('/') and provider != 'basalt-pc'


def test_a_moved_named_entry_answers_at_the_address_config_declares_now(tmp_path, monkeypatch):
    """An entry moved from one port to another: the route is the address config declares now, so the window
    saved at the old one is not inherited — and the moved entry's own override still sets the window."""
    from gateway.session_tui_reads import _idle_route
    from persistence.workers.vocabulary import CONTEXT_ROUTE_MODEL_CONFIG_KEY

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    row = SimpleNamespace(model_config={CONTEXT_ROUTE_MODEL_CONFIG_KEY: {
        **_record(BASALT), 'context_length': 900_000}})
    moved = {'model': {'default': MODEL, 'provider': 'basalt-pc'}, 'providers': {'basalt-pc': {'api': BASALT_MOVED}}}
    assert _idle_route(moved, MODEL, row) == ('basalt-pc', BASALT_MOVED)
    assert _idle_lookup(moved, MODEL, row) == 0  # the old server's window is not this one's
    override = {**moved, 'providers': {'basalt-pc': {'api': BASALT_MOVED, 'context_length': 900_000}}}
    assert _idle_lookup(override, MODEL, row) == 900_000


@pytest.mark.parametrize(('config_provider', 'row_provider'), [
    ('openrouter', 'llamacpp'),  # the profile moved off the local server
    ('llamacpp', 'basalt-pc'),  # the row was recorded on another provider
])
def test_a_local_server_route_never_answers_for_another_providers_row(
    tmp_path, monkeypatch, config_provider, row_provider,
):
    """The local server's address is runtime state of the route the session runs now: a row recorded on (or
    switched to) another provider keeps no local escape hatch."""
    from gateway.session_tui_reads import _idle_route
    from persistence.workers.vocabulary import CONTEXT_ROUTE_MODEL_CONFIG_KEY

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    config = {'model': {'default': MODEL, 'provider': config_provider}}
    row = SimpleNamespace(model_config={
        'gateway_runtime': {'model': MODEL, 'provider': row_provider, 'base_url': SERVER},
        CONTEXT_ROUTE_MODEL_CONFIG_KEY: {**_record(SERVER, asked=row_provider), 'context_length': 65_536}})
    provider, url = _idle_route(config, MODEL, row)
    assert provider == config_provider
    assert url.rstrip('/') != SERVER.rstrip('/')


def test_idle_local_window_does_not_seed_a_credential_pool(tmp_path, monkeypatch):
    """The status-bar meter runs without a resolved route identity. Looking up a local cache row must
    not resolve (and persist) the route's credential pool: the chat answers from what it saved."""
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    row = SimpleNamespace(model_config={'_context_route': {
        'model': MODEL, 'provider': 'custom', 'base_url': SERVER, 'context_length': 65_536}})
    config = {'model': {'default': MODEL, 'provider': 'basalt-pc', 'base_url': SERVER},
              'providers': {'basalt-pc': {'api': SERVER, 'api_key': 'sk-local'}}}

    import agent.model_metadata_auth as auth

    def must_not_resolve(*_args, **_kwargs):
        raise AssertionError("an offline idle read resolved the route credential")

    monkeypatch.setattr(auth, "probe_api_key", must_not_resolve)
    assert not (tmp_path / 'auth.json').exists()
    assert _idle_lookup(config, MODEL, row) == 65_536
    assert not (tmp_path / 'auth.json').exists()

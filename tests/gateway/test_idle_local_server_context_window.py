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


def test_a_cold_chat_on_a_named_provider_keeps_that_providers_window(tmp_path, monkeypatch):
    """The profile default is another provider, so a turn's ``custom`` bucket never equals it: the row's own
    pick names the entry the chat runs on, and the window is that entry's, not the default route's catalog
    catch-all (#171933)."""
    from gateway.session_tui_reads import _idle_route
    from persistence.workers.vocabulary import CONTEXT_ROUTE_MODEL_CONFIG_KEY

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    url = 'http://127.0.0.1:18085/v1'
    config = {'model': {'default': 'deepseek-v4', 'provider': 'openrouter'},
              'providers': {'basalt-pc': {'api': url, 'context_length': 900_000}}}
    # A Desktop model pick: the row holds the entry, the turn recorded the bare ``custom`` bucket.
    picked = SimpleNamespace(model_config={
        'model': MODEL, 'provider': 'basalt-pc', 'base_url': url,
        'gateway_runtime': {'model': MODEL, 'provider': 'basalt-pc', 'base_url': url},
        CONTEXT_ROUTE_MODEL_CONFIG_KEY: {'model': MODEL, 'provider': 'custom', 'base_url': url,
                                         'requested_provider': 'basalt-pc'}})
    assert _idle_route(config, MODEL, picked) == ('basalt-pc', url)
    assert _idle_lookup(config, MODEL, picked) == 900_000
    # A CLI ``-m`` chat: only the pick (no route beside the call), so the entry's address answers.
    recorded = SimpleNamespace(model_config={
        'provider': 'basalt-pc',
        CONTEXT_ROUTE_MODEL_CONFIG_KEY: {'model': MODEL, 'provider': 'custom', 'base_url': url}})
    assert _idle_lookup(config, MODEL, recorded) == 900_000
    # The entry's address moved after the turn: the saved reading is not its window any more.
    moved = {**config, 'providers': {'basalt-pc': {'api': 'http://127.0.0.1:18086/v1', 'context_length': 900_000}}}
    assert _idle_route(moved, MODEL, picked) == ('basalt-pc', 'http://127.0.0.1:18085/v1')
    assert _idle_lookup(moved, MODEL, picked) == 0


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

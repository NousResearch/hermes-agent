"""A cold Codex meter uses the saved route's extended window (#175598)."""
from types import SimpleNamespace

import pytest

from gateway.session_tui_reads import _idle_lookup
from persistence.workers.vocabulary import CONTEXT_ROUTE_MODEL_CONFIG_KEY


@pytest.mark.parametrize(('row_change', 'config_change', 'expected'), [
    ({}, {}, 872_000),
    (None, {}, 0),
    ({'model': 'gpt-6.3-astra'}, {}, 0),
    ({'provider': 'custom'}, {}, 0),
    ({}, {'base_url': 'https://other.example/v1'}, 0),
    ({}, {'context_length': 700_000}, 700_000),
])
def test_idle_extended_codex_window_prefers_matching_saved_route(tmp_path, monkeypatch, row_change, config_change, expected):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    model = 'gpt-6.3-astra-900k'
    route = {'model': model, 'provider': 'openai-codex', 'base_url': 'https://chatgpt.com/backend-api/codex'}
    config = {'model': {'default': model, 'provider': route['provider'], **config_change}}
    row = None if row_change is None else SimpleNamespace(model_config={CONTEXT_ROUTE_MODEL_CONFIG_KEY: {
        **route, 'context_length': 872_000, **row_change}})
    assert _idle_lookup(config, model, row) == expected


def test_idle_codex_window_ignores_unscoped_persistent_cache(tmp_path, monkeypatch):
    from agent.model_metadata import save_context_length

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    model, url = 'gpt-6.3-astra-900k', 'https://chatgpt.com/backend-api/codex'
    config = {'model': {'default': model, 'provider': 'openai-codex'}}
    row = SimpleNamespace(model_config={CONTEXT_ROUTE_MODEL_CONFIG_KEY: {
        'model': model, 'provider': 'openai-codex', 'base_url': url, 'context_length': 872_000}})
    save_context_length(model, url, 850_000)
    assert _idle_lookup(config, model, row) == 872_000  # Codex resolves per-account; the URL cache does not


def test_standard_codex_alias_keeps_known_offline_window(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    model = 'gpt-6.3-astra'
    config = {'model': {'default': model, 'provider': 'openai-codex'}}
    assert _idle_lookup(config, model) == 272_000


@pytest.mark.parametrize(('saved_url', 'config_change', 'expected'), [
    ('https://chatgpt.com/backend-api/codex', {}, 0),
    ('https://proxy.example/codex', {}, 872_000),
    ('https://other.example/codex', {}, 0),
    ('https://chatgpt.com/backend-api/codex', {'context_length': 700_000}, 700_000),
])
def test_idle_codex_window_does_not_inherit_across_proxy_override(
    tmp_path, monkeypatch, saved_url, config_change, expected,
):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setenv('HERMES_CODEX_BASE_URL', 'https://proxy.example/codex')
    model = 'gpt-6.3-astra-900k'
    config = {'model': {'default': model, 'provider': 'openai-codex', **config_change}}
    row = SimpleNamespace(model_config={CONTEXT_ROUTE_MODEL_CONFIG_KEY: {
        'model': model, 'provider': 'openai-codex', 'base_url': saved_url, 'context_length': 872_000}})
    # The environment address is the one the next turn calls: only the window saved there counts.
    assert _idle_lookup(config, model, row) == expected


@pytest.mark.parametrize(('model', 'saved', 'expected'), [
    ('gpt-6.3-astra', 372_000, 372_000),  # the account's window, not the built-in table's 272K
    ('gpt-6.3-astra', None, 272_000),  # nothing saved: the table is the best answer
])
def test_a_standard_codex_chat_prefers_the_window_its_account_gave_it(tmp_path, monkeypatch, model, saved, expected):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    route = {'model': model, 'provider': 'openai-codex', 'base_url': 'https://chatgpt.com/backend-api/codex',
             **({'context_length': saved} if saved else {})}
    config = {'model': {'default': model, 'provider': 'openai-codex'}}
    assert _idle_lookup(config, model, SimpleNamespace(model_config={CONTEXT_ROUTE_MODEL_CONFIG_KEY: route})) == expected


@pytest.mark.parametrize(('provider', 'model', 'entry_url', 'expected'), [
    ('openai-codex', 'acme-support-tuned', 'https://proxy.example/v1', 872_000),  # the entry owns the name
    ('openai-codex', 'acme-support-tuned', 'https://moved.example/v1', 0),  # its address changed since
    ('team-codex', 'gpt-6.3-astra-900k', 'https://proxy.example/v1', 872_000),  # a proxy under its own name
    ('team-codex', 'gpt-6.3-astra-900k', 'https://moved.example/v1', 0),
])
def test_a_codex_entry_with_its_own_address_keeps_the_size_saved_there(
    tmp_path, monkeypatch, provider, model, entry_url, expected,
):
    """Its turns run, and are recorded, as a bare ``custom`` endpoint."""
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    config = {'model': {'default': model, 'provider': provider},
              'providers': {provider: {'base_url': entry_url, 'api_mode': 'codex_responses'}}}
    row = SimpleNamespace(model_config={CONTEXT_ROUTE_MODEL_CONFIG_KEY: {
        'model': model, 'provider': 'custom', 'base_url': 'https://proxy.example/v1', 'context_length': 872_000}})
    assert _idle_lookup(config, model, row) == expected


def test_codex_under_an_alias_uses_the_size_its_account_gave_it(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    model = 'gpt-6.3-astra-900k'
    config = {'model': {'default': model, 'provider': 'chatgpt'}}
    route = {'model': model, 'provider': 'openai-codex', 'base_url': 'https://chatgpt.com/backend-api/codex',
             'context_length': 872_000}
    assert _idle_lookup(config, model, SimpleNamespace(model_config={CONTEXT_ROUTE_MODEL_CONFIG_KEY: route})) == 872_000
    config['model']['context_length'] = 700_000
    assert _idle_lookup(config, model, SimpleNamespace(model_config={CONTEXT_ROUTE_MODEL_CONFIG_KEY: route})) == 700_000

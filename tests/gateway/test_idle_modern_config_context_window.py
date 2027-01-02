"""The idle badge reads modern providers:/model_overrides windows (display-only, #169395 class).

The operator shape: a self-hosted openai-compatible endpoint as a ``providers:`` map entry, a
hyphenated model id the built-in catalog only knows through the ``qwen`` catch-all (131072), and the
provider spelled with the legacy binding (``custom`` / ``custom:<slug>``) an app settings-save
leaves behind. The badge's offline resolver saw neither the entry's pinned window (the modern
``context_window`` field never survives the legacy-entry normalizer) nor a ``model_overrides`` pin
keyed by the route's slug, and rendered the catalog catch-all or dark 0 where the config states the
window; a legacy ``custom`` spelling also refused the session's own saved-route rescue.
"""
from types import SimpleNamespace

import pytest

from gateway.session_tui_reads import _idle_lookup
from persistence.workers.vocabulary import CONTEXT_ROUTE_MODEL_CONFIG_KEY

MODEL = 'Qwen-3.8-Flash-Next'  # hyphenated: the catalog's ``qwen`` catch-all (131072) is a guess here
URL = 'https://infer.example:8000/v1'
WIN = 262_144


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    for var in ('CUSTOM_BASE_URL', 'OPENROUTER_BASE_URL', 'OPENAI_BASE_URL'):
        monkeypatch.delenv(var, raising=False)


def _entry(**over):
    return {'name': 'local-infer', 'base_url': URL, 'model': MODEL, 'api_mode': 'chat_completions', **over}


def _config(provider, **model_block):
    return {'model': {'default': MODEL, 'provider': provider, **model_block}}


def _saved_row(provider='custom', url=URL, window=WIN):
    return SimpleNamespace(model_config={CONTEXT_ROUTE_MODEL_CONFIG_KEY: {
        'model': MODEL, 'provider': provider, 'base_url': url, 'context_length': window}})


# --- (3) a providers: entry's window wins over the catalog catch-all ---------------------------

@pytest.mark.parametrize('entry', [
    _entry(context_window=WIN),                        # entry-level modern pin
    _entry(models={MODEL: {'context_window': WIN}}),   # per-model pin (as the webapp model settings writes it)
])
def test_providers_entry_window_beats_catalog_catchall(isolated_home, entry):
    config = _config('local-infer')
    config['providers'] = {'local-infer': entry}
    assert _idle_lookup(config, MODEL) == WIN  # not the resolver's dark 0, not the catalog's 131072


def test_providers_entry_window_beats_catchall_for_legacy_custom_spelling(isolated_home):
    config = _config('custom', base_url=URL)
    config['providers'] = {'local-infer': _entry(context_window=WIN)}
    assert _idle_lookup(config, MODEL) == WIN


# --- (4) model_overrides ------------------------------------------------------------------------

def test_model_overrides_pin_respected_for_named_provider(isolated_home):
    config = _config('local-infer')
    config['model_overrides'] = {'local-infer': {MODEL: {'context_window': WIN}}}
    assert _idle_lookup(config, MODEL) == WIN


def test_model_overrides_pin_respected_for_legacy_custom_route(isolated_home):
    # The binding names no entry of its own; the route's providers: entry supplies the slug the
    # override section is keyed by.
    config = _config('custom', base_url=URL)
    config['providers'] = {'local-infer': _entry()}
    config['model_overrides'] = {'local-infer': {MODEL: {'context_window': WIN}}}
    assert _idle_lookup(config, MODEL) == WIN


# --- (5) the saved route window -----------------------------------------------------------------

@pytest.mark.parametrize('spelling', ['custom', 'custom:local-infer'])
def test_saved_route_window_honored_for_legacy_custom_spelling(isolated_home, spelling):
    # The app settings-save left the bare binding behind: config names no endpoint, so the route the
    # session actually runs on (its saved row) is the only address there is.
    config = _config(spelling)
    assert _idle_lookup(config, MODEL, _saved_row(provider=spelling)) == WIN


def test_saved_route_window_never_inherited_after_endpoint_edit(isolated_home):
    # The guard #171933 kept: a config that names an endpoint still outranks the row — an edited
    # base_url never inherits the previous server's window, legacy spelling or not.
    config = _config('custom', base_url='https://moved.example:9000/v1')
    assert _idle_lookup(config, MODEL, _saved_row()) == 0


# --- the unconfirmed catalog catch-all may never paint confident on a custom route ---------------

@pytest.mark.parametrize('row', [None, _saved_row(provider='custom:local-infer')])
def test_unconfirmed_catalog_guess_darkens_on_custom_endpoint(isolated_home, row):
    # Bare legacy binding, no endpoint config names: the 131072 the ``qwen`` catch-all guesses is a
    # name-match the endpoint never confirmed — dark, never confident (never 131072).
    assert _idle_lookup(_config('custom'), MODEL, row) == 0


def test_catalog_guess_darkens_on_custom_endpoint_named_only_by_url(isolated_home):
    config = _config('custom', base_url=URL)
    assert _idle_lookup(config, MODEL) == 0


# --- regression guards: existing precedence untouched --------------------------------------------

def test_inline_context_length_still_wins(isolated_home):
    config = _config('local-infer', context_length=700_000)
    config['providers'] = {'local-infer': _entry(context_window=WIN)}
    assert _idle_lookup(config, MODEL) == 700_000


def test_legacy_inline_custom_providers_entry_still_wins(isolated_home):
    config = _config('custom', base_url=URL)
    config['custom_providers'] = [{'name': 'legacy', 'base_url': URL, 'context_length': 555_555}]
    assert _idle_lookup(config, MODEL) == 555_555


def test_saved_custom_slug_entry_route_still_honored(isolated_home):
    # The #171933 rescue stays intact for a binding that still resolves to a configured entry.
    config = _config('custom:local-infer')
    config['providers'] = {'local-infer': _entry()}
    assert _idle_lookup(config, MODEL, _saved_row(provider='custom:local-infer')) == WIN


def test_catalog_guess_still_paints_for_hosted_provider(isolated_home):
    # A built-in provider keeps its known-family answer: the darkening is a custom-route rule.
    assert _idle_lookup(_config('openai'), MODEL) == 131_072

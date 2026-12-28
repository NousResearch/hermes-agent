"""Regression tests for two OpenAI/OpenRouter model-picker bugs.

Bug 1 — OpenAI picker dumped the raw ``/v1/models`` catalog
    ``provider_model_ids("openai")`` hit ``api.openai.com/v1/models`` and
    returned the full 120+ entry catalog (embeddings, whisper, tts, dall-e,
    moderation, gpt-3.5, …). The ``hermes model`` CLI shows only the curated
    agentic list. The picker now intersects the live default-endpoint catalog
    with the curated list (preserving curated order) so both surfaces match.
    Custom OpenAI-compatible endpoints (proxies, gateways) keep the live list
    verbatim so discovery still works.

Bug 2 — OpenRouter appeared authenticated whenever OPENAI_API_KEY was set
    OpenRouter's HermesOverlay carried ``extra_env_vars=("OPENAI_API_KEY",)``.
    ``list_authenticated_providers`` reads ``extra_env_vars`` to decide whether
    a provider has credentials, so any OpenAI user saw a phantom OpenRouter
    row. The overlay entry is removed; runtime credential resolution still
    falls back to OPENAI_API_KEY for explicitly-selected OpenRouter (handled
    in runtime_provider.py, independent of the overlay).

Bug 3 (#176305) — the intersection dropped live-only account-gated ids
    ``_openai_catalog`` built the picker as ``curated ∩ live`` and only
    salvaged live ids matching ``is_astra_model`` (``gpt-6-astra`` /
    ``gpt-6-astra-900k``), so a live-only id under any newer naming —
    ``gpt-6.2-astra``, ``gpt-6.3-astra``, ``-900k`` aliases, ``-healthcare``
    variants — was discarded and the stale curated row won. Both OpenAI
    catalog callers now consult one shared account-gated predicate
    (``is_account_gated_openai_model``): the salvage merge carries live-only
    ids of the Astra/GPT-6.2 families, and the sibling cache gate
    ``_model_requires_account_discovery`` keeps unverified catalog rows from
    advertising them.
"""

import time
from unittest.mock import patch


from hermes_cli import models as M


# --- Bug 1: default OpenAI endpoint filters to curated agentic models -------

def test_default_openai_endpoint_filters_to_curated(monkeypatch):
    """The 126-model /v1/models dump is intersected with the curated list."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    curated = M._PROVIDER_MODELS["openai-api"]
    # Live catalog: every curated model PLUS a pile of non-agentic junk.
    live = list(curated) + [
        "text-embedding-3-large", "whisper-1", "tts-1", "dall-e-3",
        "gpt-3.5-turbo", "davinci-002", "omni-moderation-latest",
    ]
    with patch.object(M, "fetch_api_models", return_value=live):
        result = M.provider_model_ids("openai-api", force_refresh=True)

    # Only curated models survive, in curated order, no junk.
    assert result == list(curated)


def test_default_openai_endpoint_intersects_account_access(monkeypatch):
    """Curated models the account can't access are dropped (intersection)."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    curated = M._PROVIDER_MODELS["openai-api"]
    # Account only serves the first two curated models.
    live = list(curated[:2]) + ["text-embedding-3-large", "whisper-1"]
    with patch.object(M, "fetch_api_models", return_value=live):
        result = M.provider_model_ids("openai-api", force_refresh=True)

    assert result == list(curated[:2])


def test_astra_is_offered_only_by_successful_account_discovery(monkeypatch):
    """A gated preview may enrich the picker only when this API key lists it."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    with patch.object(M, "fetch_api_models", return_value=["gpt-5.6-sol", "gpt-6-astra"]):
        discovered = M.provider_model_ids("openai-api", force_refresh=True)
    with patch.object(M, "fetch_api_models", return_value=["gpt-5.6-sol"]):
        not_entitled = M.provider_model_ids("openai-api", force_refresh=True)
    with patch.object(M, "fetch_api_models", side_effect=RuntimeError("discovery unavailable")):
        discovery_failed = M.provider_model_ids("openai-api", force_refresh=True)

    assert "gpt-6-astra" in discovered
    assert "gpt-6-astra" not in not_entitled
    assert "gpt-6-astra" not in discovery_failed


# --- Bug 3 (#176305): live-only account-gated ids merge into the picker ------

def test_live_only_account_gated_models_merge_into_the_picker(monkeypatch):
    """An account-served id absent from the curated row (``gpt-6.3-astra``) still appears:
    curated∩live leads in curated order, live-only gated ids merge in after it, junk never."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    live = ["gpt-6.2-sol", "text-embedding-3-large", "whisper-1", "tts-1", "gpt-6.3-astra"]
    with patch.object(M, "fetch_api_models", return_value=live):
        result = M.provider_model_ids("openai-api", force_refresh=True)

    assert result == ["gpt-6.2-sol", "gpt-6.3-astra"]


def test_gated_salvage_matches_current_naming_and_variants(monkeypatch):
    """The salvage path recognises GPT-6.2/6.3 naming, ``-900k`` picker aliases and
    ``-healthcare`` route variants, for both ``openai`` and ``openai-api``."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    live = ["gpt-4o", "gpt-6.2-astra-900k", "gpt-6.3-astra", "gpt-6.3-astra-healthcare"]
    for provider in ("openai", "openai-api"):
        with patch.object(M, "fetch_api_models", return_value=live):
            result = M.provider_model_ids(provider, force_refresh=True)
        # ``gpt-4o`` rides the curated intersection; the gated ids ride the salvage merge.
        assert result == live


def test_model_requires_account_discovery_covers_current_gated_naming():
    """The sibling gate recognises every current account-gated naming — the Astra tiers and the
    GPT-6.2 family, including ``-900k`` aliases, ``-healthcare`` routes and ``vendor/`` prefixes —
    so unverified catalog rows never advertise them (#176305)."""
    gated = (
        "gpt-6-astra", "gpt-6-astra-900k", "gpt-6.2-astra", "gpt-6.2-astra-900k",
        "gpt-6.2-sol", "gpt-6.2-sol-900k", "gpt-6.3-astra", "gpt-6.3-astra-900k",
        "gpt-6.3-astra-healthcare", "openai/gpt-6.3-astra",
    )
    for model in gated:
        assert M._model_requires_account_discovery("openai-api", model) is True, model
        assert M._model_requires_account_discovery("openai", model) is True, model
    for model in ("gpt-4o", "gpt-5.4", "gpt-6.1-sol", "gpt-6-sol", "gpt-6-luna"):
        assert M._model_requires_account_discovery("openai-api", model) is False, model


def test_fallback_row_drops_gated_ids_but_keeps_sane_defaults():
    """A curated fallback row (the live fetch failed) keeps its bundled defaults but never
    advertises account-gated ids — only a successful discovery may confirm them."""
    row = {"fp": "fp", "at": time.time(), "fallback": True,
           "models": ["gpt-4o", "gpt-6.2-sol", "gpt-6.3-astra", "gpt-6.3-astra-healthcare"]}
    with patch.object(M, "_load_provider_models_cache", return_value={"openai-api": row}), \
         patch.object(M, "_credential_fingerprint", return_value="fp"), \
         patch.object(M, "_save_provider_models_cache"):
        served = M.cached_provider_model_ids("openai-api")
    assert served == ["gpt-4o"]

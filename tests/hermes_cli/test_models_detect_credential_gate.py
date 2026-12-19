"""Auto-detection must never hand the user a provider they hold no credentials for.

Regression for the "accidental provider" class: ``/model <name>`` on provider A, where the name is
only known to provider B (static catalog or OpenRouter), used to switch the session to B even when
B had no key — an immediate 401 for most vendors, and for OpenRouter (whose runtime resolves with an
empty key instead of raising) a silent switch onto a metered aggregator.
"""

from __future__ import annotations

import pytest

from hermes_cli import models


@pytest.fixture
def no_live_catalog(monkeypatch):
    monkeypatch.setattr(models, "cached_provider_model_ids", lambda provider, **_: [])
    monkeypatch.setattr(models, "_find_openrouter_slug", lambda name: f"vendor/{name}")


@pytest.fixture
def authed(monkeypatch):
    """Pin which providers count as authenticated; everything else has no credentials."""
    from hermes_cli import models_detect

    granted: set[str] = set()
    monkeypatch.setattr(models_detect, "provider_has_credentials", lambda p: p in granted)
    return granted


class TestNoCredentialsNoSwitch:
    def test_openrouter_only_model_stays_when_no_openrouter_key(self, no_live_catalog, authed):
        assert models.detect_provider_for_model("some-model-only-openrouter-has", "deepseek") is None

    def test_openrouter_remap_allowed_with_key(self, no_live_catalog, authed):
        authed.add("openrouter")
        assert models.detect_provider_for_model("some-model-only-openrouter-has", "deepseek") == (
            "openrouter", "vendor/some-model-only-openrouter-has")

    def test_static_vendor_match_requires_that_vendors_credentials(self, no_live_catalog, authed, monkeypatch):
        monkeypatch.setattr(models, "detect_static_provider_for_model", lambda n, c: ("anthropic", n))
        assert models.detect_provider_for_model("claude-something", "deepseek") is None
        authed.add("anthropic")
        assert models.detect_provider_for_model("claude-something", "deepseek") == ("anthropic", "claude-something")

    def test_explicitly_named_provider_is_not_gated(self, no_live_catalog, authed, monkeypatch):
        """``/model nous`` names the provider: hand it back so the credential step can prompt/fail
        loudly instead of silently ignoring the request."""
        monkeypatch.setattr(models, "detect_static_provider_for_model", lambda n, c: ("nous", "hermes-4-405b"))
        assert models.detect_provider_for_model("nous", "deepseek") == ("nous", "hermes-4-405b")


class TestSharedSlugTiebreak:
    """A slug listed by several first-party catalogs goes to the one the user can use (#102775):
    ``gpt-5.6-luna`` sits in both ``openai-api`` and ``openai-codex``, and the first catalog hit
    used to be the only candidate — a Codex-only user was routed to a keyless ``openai-api``
    (``auto``) or left on the current provider (explicit switch)."""

    def test_shared_slug_goes_to_the_credentialed_sibling(self, no_live_catalog, authed):
        authed.add("openai-codex")
        assert models.detect_provider_for_model("gpt-5.6-luna", "deepseek") == ("openai-codex", "gpt-5.6-luna")
        assert models.detect_provider_for_model("gpt-5.6-luna", "auto") == ("openai-codex", "gpt-5.6-luna")

    def test_shared_slug_keeps_first_catalog_when_it_is_usable(self, no_live_catalog, authed):
        authed.update({"openai-api", "openai-codex"})
        assert models.detect_provider_for_model("gpt-5.6-luna", "deepseek") == ("openai-api", "gpt-5.6-luna")
        authed.clear()
        # Nothing usable anywhere: a fresh session still fails loudly on the first guess.
        assert models.detect_provider_for_model("gpt-5.6-luna", "auto") == ("openai-api", "gpt-5.6-luna")

    def test_first_party_home_beats_reseller_relisting(self, no_live_catalog, authed, monkeypatch):
        """A relisting (MiniMax's ``DeepSeek-Flash``) changes ownership nowhere: every ownership
        inference over the real catalogs equals the same inference over catalogs with the relisted
        ids removed. The relisted id itself stays offered; the vendor's own provider wins it."""
        from hermes_cli import models_detect
        from hermes_cli.model_normalize import detect_vendor
        from hermes_cli.models_validate import static_model_provider_conflict as conflict

        authed.update({"minimax", "deepseek", "openrouter"})
        assert models.detect_provider_for_model("deepseek-flash", "anthropic") == ("deepseek", "deepseek-flash")
        assert models.detect_provider_for_model("MiniMax-M9", "minimax") is None
        assert conflict("deepseek-v4-pro", "minimax") is not None and conflict("DeepSeek-Flash", "minimax") is None

        providers, real = models.static_catalog_providers(), models.static_catalog

        def single(ids):
            vendors = {detect_vendor(m) for m in ids}
            return len(vendors) == 1 and None not in vendors

        homes = {p: {m.lower() for m in real(p)} for p in providers
                 if p not in models._AGGREGATOR_PROVIDERS and single(real(p))}
        relisted = {}
        for p in providers:
            foreign = {m for m in real(p) if any(m.lower() in ids for q, ids in homes.items() if q != p)}
            rest = [m for m in real(p) if m not in foreign]
            if foreign and rest and not single(real(p)) and single(rest):
                relisted[p] = {m.lower() for m in foreign}
        assert relisted  # the property must exercise at least one relisting
        probes = sorted({m for p in homes for m in real(p)} | {"deepseek-v4-pro", "deepseek-v9", "MiniMax-M9"})

        def inferences():
            return ({p: models_detect.native_vendor(p) for p in providers},
                    {(p, m): conflict(m, p) is None for p in providers for m in probes
                     if m.lower() not in relisted.get(p, ())})

        on_real = inferences()
        # Main's rules (ownership = the whole static catalog) over the catalogs minus relistings.
        monkeypatch.setattr(models, "static_catalog", lambda p: [m for m in real(p) if m.lower() not in relisted.get(p, ())])
        monkeypatch.setattr(models_detect, "owned_models", lambda p: list(models.static_catalog(models.normalize_provider(p))))
        assert on_real == inferences()

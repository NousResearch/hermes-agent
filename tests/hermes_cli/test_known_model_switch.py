"""A ``/model`` name Hermes already holds for this account is accepted without asking the provider."""

import base64
import json
import threading
import time
from unittest.mock import patch

import pytest

from hermes_cli import models as m
from hermes_cli.models_cache_lock import saved_catalog_lists
from hermes_cli.models_validate import validate_requested_model

KEY, OTHER_KEY = "sk-first-aaaaaaaaaaaaaaaa", "sk-other-bbbbbbbbbbbbbbbb"
PROXY, DEEPSEEK, OPENAI = "https://proxy.example/v1", "https://api.deepseek.com/v1", "https://api.openai.com/v1"


class Listing:
    """Every provider's ``GET /models``: answers *ids* and counts the requests."""

    headers: dict = {}

    def __init__(self):
        self.ids, self.asked = [], 0

    def open(self, _request, **_kwargs):
        self.asked += 1
        return self

    def read(self):
        return json.dumps({"data": [{"id": mid} for mid in self.ids]}).encode()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return None


@pytest.fixture
def listing(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("DEEPSEEK_API_KEY", KEY)
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    fake = Listing()
    monkeypatch.setattr(m, "open_credentialed_url", fake.open)
    monkeypatch.setattr("hermes_cli.urllib_security.open_credentialed_url", fake.open)
    return fake


def _open_picker(slug):
    """The GUI picker's read: it never waits, a background refresh saves the list."""
    m.cached_provider_model_ids(slug, non_blocking=True)
    for thread in threading.enumerate():
        if thread.name == f"model-cache-swr-{slug}":
            thread.join(10)
    return m.cached_provider_model_ids(slug, non_blocking=True)


def _ask(listing, model, provider, key, url, **kw):
    """``(recognized, requests made)`` once the live list no longer names *model*."""
    listing.ids, listing.asked = ["something-else"], 0
    verdict = validate_requested_model(model, provider, api_key=key, base_url=url, **kw)
    return verdict["recognized"], listing.asked


@pytest.mark.parametrize("save, model, provider, key, url", [
    (lambda: m.cached_fetch_api_models(KEY, PROXY), "new-model", "custom:mine", KEY, PROXY),
    (lambda: m.cached_fetch_api_models("", PROXY), "new-model", "custom:mine", "no-key-required", PROXY),
    (lambda: m.cached_provider_model_ids("deepseek"), "new-model", "deepseek", KEY, DEEPSEEK),
    (lambda: _open_picker("openai-api"), "gpt-5.4", "openai-api", KEY, OPENAI),
], ids=["custom", "custom-keyless", "deepseek", "openai"])
def test_a_saved_list_is_trusted_at_any_age_for_its_own_account_only(listing, tmp_path, save, model, provider, key, url):
    listing.ids = [model]
    with patch("time.time", return_value=time.time() - 30 * 86400):
        assert model in save()
    # Resolving a route rewrites the credential store on every switch.
    (tmp_path / "auth.json").write_text('{"updated_at": "later"}')
    mode = {"api_mode": "chat_completions"} if provider.startswith("custom") else {}

    assert _ask(listing, model, provider, key, url, **mode) == (True, 0)
    for other_key, other_url in ((OTHER_KEY, url), (key, url.replace("://", "://eu."))):
        recognized, asked = _ask(listing, model, provider, other_key, other_url, **mode)
        assert not recognized and asked


def test_config_curated_and_login_names_are_known(listing, monkeypatch):
    from hermes_cli.model_switch import switch_model

    monkeypatch.setattr(
        "hermes_cli.runtime_provider.resolve_runtime_provider",
        lambda **_kw: {"provider": "deepseek", "api_key": KEY, "base_url": DEEPSEEK, "api_mode": "chat_completions"})
    listing.ids = ["something-else"]
    curated = m.static_catalog("deepseek")[0]
    for model, entry in (("my-tune", {"models": ["my-tune"]}), (curated, "not a mapping")):
        result = switch_model(model, "deepseek", "x", explicit_provider="deepseek", user_providers={"deepseek": entry})
        assert result.success and not result.warning_message and listing.asked == 0
    assert _ask(listing, "my-tune", "custom:mine", KEY, PROXY, declared=True) == (True, 0)
    assert _ask(listing, curated, "deepseek", KEY, DEEPSEEK) == (True, 0)

    # A login's list follows the login, not the key of the moment, and a fallback list is not the login's.
    fallback = m.CuratedFallbackModels(["gpt-hidden"])
    with patch("hermes_cli.models.provider_model_ids") as live, \
         patch("hermes_cli.codex_models.codex_catalog_credential_identity") as login:
        for saved, now, known in ((["gpt-hidden"], "first", True), (["gpt-hidden"], "second", False), (fallback, "first", False)):
            m.clear_provider_models_cache("openai-codex")
            login.return_value, live.return_value = "first", saved
            m.cached_provider_model_ids("openai-codex")
            login.return_value, live.return_value = now, ["gpt-other"]
            live.reset_mock()
            verdict = validate_requested_model(
                "gpt-hidden", "openai-codex", api_key=KEY, base_url="https://chatgpt.com/backend-api/codex")
            assert (verdict["recognized"], live.called) == (known, not known)


@pytest.mark.parametrize("policy, curated_known", [(False, True), (True, False), (None, False)])
def test_nous_needs_a_current_list_unless_the_key_says_no_policy(listing, monkeypatch, policy, curated_known):
    from hermes_cli.models_pricing import _fetch_nous_pricing

    claims = {} if policy is None else {"policy_present": policy}
    key = f"e30.{base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip('=')}.sig"
    url = "https://inference-api.nousresearch.com"
    curated = m.static_catalog("nous")[0]
    rows = [{"id": "v/allowed", "pricing": {}}, {"id": "v/no-tools", "pricing": {}, "supported_parameters": ["seed"]},
            {"id": "v/image", "pricing": {}, "architecture": {"output_modalities": ["image"]}}]
    monkeypatch.setattr("hermes_cli.models.fetch_nous_recommended_models", lambda *_a, **_kw: {})

    def known(model, **kw):
        return _ask(listing, model, "nous", key, url + "/v1", **kw)[1] == 0

    assert known(curated) is curated_known
    assert known("v/mine", declared=True) is curated_known
    with patch("hermes_cli.models_pricing._get_json", return_value={"data": rows}):
        _fetch_nous_pricing(key, url, force_refresh=True)
    assert known("v/allowed")
    assert not known("v/no-tools", declared=True) and not known("v/image", declared=True)
    with patch("time.monotonic", return_value=time.monotonic() + 3600):
        assert not known("v/allowed")


def test_a_command_line_provider_trusts_the_list_its_own_login_saved(listing):
    from providers.base import ProviderProfile

    profile = ProviderProfile(name="acme-cli", auth_type="external_process")
    with patch("providers.get_provider_profile", return_value=profile), \
         patch("hermes_cli.models._credential_fingerprint") as login, \
         patch("hermes_cli.models.provider_model_ids", return_value=["acme-large"]) as live:
        login.return_value = "first"
        assert m.cached_provider_model_ids("acme-cli") == ["acme-large"]
        live.reset_mock()
        for now, known in (("first", True), ("second", False)):
            login.return_value = now
            assert saved_catalog_lists("acme-cli", "acme-large", "", None) is known
        assert not live.called


def test_a_listing_that_decides_is_still_asked(listing, monkeypatch, tmp_path):
    monkeypatch.setenv("NEBIUS_API_KEY", KEY)
    curated = m.static_catalog("deepseek")[0]
    for model, provider, key, url in (
        ("gpt-5.4", "openai-api", KEY, OPENAI),
        ("my-tune", "nebius-token-factory", KEY, "https://api.tokenfactory.nebius.com/v1"),
        ("gone.gguf", "llamacpp", KEY, "http://127.0.0.1:8080/v1"),
        (curated, "deepseek", lambda: KEY, DEEPSEEK),
    ):
        assert _ask(listing, model, provider, key, url, declared=True)[1], provider
    # The curated list says nothing about a relay, nor a saved list about a key that has no value yet.
    assert _ask(listing, curated, "deepseek", KEY, PROXY)[1]
    assert _ask(listing, "new-model", "custom:mine", lambda: KEY, PROXY, api_mode="chat_completions")[1]

    # A key that lists no chat model gets the curated names in the picker, which prove nothing.
    listing.ids = ["text-embedding-3-small"]
    assert "gpt-5.4" in m.cached_provider_model_ids("openai-api")
    assert _ask(listing, "gpt-5.4", "openai-api", KEY, OPENAI) == (False, 1)

    # Nor does a list that a configured relay answered describe the provider's own host.
    (tmp_path / "config.yaml").write_text(json.dumps({"model": {"provider": "deepseek", "base_url": PROXY}}))
    listing.ids = ["relay-only"]
    assert m.cached_provider_model_ids("deepseek") == ["relay-only"]
    assert _ask(listing, "relay-only", "deepseek", KEY, DEEPSEEK)[1]

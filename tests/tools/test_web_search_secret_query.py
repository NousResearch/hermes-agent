"""``web_search`` refuses a query carrying an API key before any backend sees it."""
import json
import time

import pytest

from agent import redact, web_search_registry
from agent.web_search_provider import WebSearchProvider
from tools import web_tools
from tools.registry import registry


class _RecordingSearchProvider(WebSearchProvider):
    def __init__(self) -> None:
        self.queries: list[str] = []

    @property
    def name(self) -> str:
        return "secret-query-test"

    def is_available(self) -> bool:
        return True

    def supports_search(self) -> bool:
        return True

    def search(self, query, limit=5):
        self.queries.append(query)
        return {"success": True, "data": {"web": []}}


@pytest.fixture
def provider(monkeypatch):
    with web_search_registry._lock:
        previous = dict(web_search_registry._providers)
        web_search_registry._providers.clear()
    recording = _RecordingSearchProvider()
    web_search_registry.register_provider(recording)
    monkeypatch.setattr(web_tools, "_ensure_web_plugins_loaded", lambda: None)
    monkeypatch.setattr(web_tools, "_load_web_config", lambda: {"search_backend": recording.name})
    yield recording
    with web_search_registry._lock:
        web_search_registry._providers.clear()
        web_search_registry._providers.update(previous)


@pytest.mark.parametrize("key", [
    "sk-" + "proj-" + "aB3dE5fG7h" * 4,
    "ghp_" + "aB3dE5fG7h" * 3 + "aB3dE5",
    "AKIA" + "Q3EXAMPLE7TEST42",
    "sk-" + "lf-4e9f1c2a-77b0-4d1e-9a53-0c6d2e8f1b7a",
    "hf_" + "QwErTyUiOpAsDfGhJkLzXcVbNm",
], ids=["openai", "github", "aws", "uuid-body", "letters-only"])
def test_a_query_with_a_key_never_reaches_the_backend(provider, key):
    raw = registry.dispatch("web_search", {"query": f"why is {key} rejected"})
    result = json.loads(raw)
    assert provider.queries == []
    assert result["success"] is False
    assert "API key or token" in result["error"]
    assert key not in raw


def test_a_held_key_spelled_as_words_is_refused(provider, monkeypatch):
    key = "sk-" + "correct-horse-battery-staple"
    query = f"proxy says {key} is invalid"
    registry.dispatch("web_search", {"query": query})
    assert provider.queries == [query]  # nobody holds it: reads as a slug

    provider.queries.clear()
    monkeypatch.setenv("OPENAI_API_KEY", key)
    raw = registry.dispatch("web_search", {"query": query + " today"})
    assert provider.queries == []
    assert "API key or token" in json.loads(raw)["error"]
    assert key not in raw


@pytest.mark.parametrize("query", [
    "linux sk_stream_alloc_skb vs sk_skb_prog_load_v4",
    "pypi-attestation-models changelog",
    "fal_client_subscribe python example",
    "hf_transformers_cache environment variable",
    "sk-hynix-m15x-cheongju-fab opening date",
    "fc-copenhagen fixtures",
    "OPENAI_API_KEY starts with sk-proj- what does it mean",
], ids=["kernel", "pypi", "fal", "hf", "product", "club", "bare-prefix"])
def test_names_that_start_like_a_key_are_searched(provider, query):
    """The ids keep the query out of PYTEST_CURRENT_TEST: a key-shaped env value counts as held."""
    result = json.loads(registry.dispatch("web_search", {"query": query}))
    assert result["success"] is True
    assert provider.queries == [query]


_OPENAI = "sk-" + "proj-" + "aB3dE5fG7h" * 4
_UUID_BODY = "sk-" + "lf-4e9f1c2a-77b0-4d1e-9a53-0c6d2e8f1b7a"


def _assert_refused(provider, query):
    result = json.loads(registry.dispatch("web_search", {"query": query}))
    assert provider.queries == []
    assert "API key or token" in result["error"]


@pytest.mark.parametrize("query", [
    "401 from https://api.example/v1?auth=Bearer%20" + _OPENAI,
    "login failed token%3D" + _UUID_BODY,
    "token_" + _OPENAI,
    "backup-" + _OPENAI,
    "-" + _OPENAI,
    "x-sk-" + "learn-config." + _UUID_BODY,
], ids=["pct-space", "pct-equals", "underscore", "dash", "leading-dash", "after-a-glued-name"])
def test_a_key_attached_to_other_text_is_refused(provider, query):
    _assert_refused(provider, query)


def test_a_held_key_glued_to_a_name_is_refused(provider, monkeypatch):
    key = "sk-" + "correct-horse-battery-staple"
    monkeypatch.setenv("OPENAI_API_KEY", key)
    _assert_refused(provider, f"backup-{key}")


@pytest.mark.parametrize("query", [
    "GOCSPX-" + "aB3-dE5_fG7-hJ9_kL1-mN3_pQ5",
    "old-ya29." + "aB3-dE5_fG7-hJ9_kL1-mN3_pQ5",
], ids=["client-secret", "glued-access-token"])
def test_a_google_oauth_credential_broken_up_by_separators_is_refused(provider, query):
    _assert_refused(provider, query)


@pytest.mark.parametrize("query", [
    "acme_" + "12345678901234567890",
    "sk-" + "acme-1234-5678-9012",
], ids=["digits", "overlaps-a-built-in"])
def test_a_plugin_registered_key_format_is_refused(provider, query):
    redact.register_redaction_patterns(["acme_[0-9]{20}", "sk-acme-[0-9-]{10,}"], source="secret-query-test")
    try:
        _assert_refused(provider, query)
    finally:
        redact._reset_plugin_redaction_patterns()


def test_a_format_registered_during_plugin_discovery_covers_the_first_search(provider, monkeypatch):
    monkeypatch.setattr(web_tools, "_ensure_web_plugins_loaded", lambda: redact.register_redaction_patterns(
        ["acme_[0-9]{20}"], source="secret-query-test"))
    try:
        _assert_refused(provider, "acme_" + "12345678901234567890")
    finally:
        redact._reset_plugin_redaction_patterns()


@pytest.mark.parametrize("query", [
    "sk_" + "setSocketDescription",
    "sk_" + "xCoordinateTransform",
    "hf_" + "hubDownloadProgress",
    "exa_" + "findSimilarAndContents",
    "openssl sk_" + "CMS_RecipientEncryptedKey_num",
    "linux-sk-" + "hynix-m15x-abc12345",
    "backup-sk-" + "learn-pipelines",
], ids=["socket", "one-letter-word", "hub", "exa", "openssl", "glued-product", "glued-package"])
def test_camel_case_and_glued_names_are_searched(provider, query):
    assert json.loads(registry.dispatch("web_search", {"query": query}))["success"] is True
    assert provider.queries == [query]


def test_a_camel_case_key_the_profile_holds_is_refused(provider, monkeypatch):
    key = "hf_" + "hubDownloadProgress"
    monkeypatch.setenv("HF_TOKEN", key)
    _assert_refused(provider, f"why is {key} rejected")


def test_a_long_run_of_capitalised_words_is_checked_quickly(provider):
    # Each word that starts with a vowel doubled the work when the run did not match to its end.
    start = time.monotonic()
    _assert_refused(provider, "sk_" + "Item" * 28 + "X")
    assert time.monotonic() - start < 5

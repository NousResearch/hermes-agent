"""Bedrock windows for models the static table does not list, read from the cached models.dev registry.

Field report: Amazon Ergo-1.0 (launched 2026-12-01) resolved to the 128K default on Bedrock and compressed at
96K in every session, although model_metadata.DEFAULT_CONTEXT_LENGTHS lists ``ergo-1`` at 1,048,576 and the
models.dev ``amazon-bedrock`` registry Hermes already caches lists ``global.amazon.ergo-1.0`` at 1,048,576.
Bedrock's resolver returned before the models.dev step, so a model reached the window only through a row in
BEDROCK_CONTEXT_LENGTHS, and every new release needed one (Opus 5, GPT-6.1 Terra, Kimi K3, Grok 4.7, Ergo).

The registry entries below are copied from models.dev ``amazon-bedrock`` (snapshot 2026-12-16).
"""
from __future__ import annotations

import logging
from unittest.mock import patch

import pytest

RUNTIME_URL = "https://bedrock-runtime.us-east-1.amazonaws.com"
ERGO_WINDOW = 1_048_576


def _entry(context: int) -> dict:
    return {"limit": {"context": context, "output": 8192}, "modalities": {"input": ["text"], "output": ["text"]}}


REGISTRY = {"amazon-bedrock": {"id": "amazon-bedrock", "models": {
    "global.amazon.ergo-1.0": _entry(ERGO_WINDOW),
    "us.amazon.ergo-1.0": _entry(ERGO_WINDOW),
    "global.zai.glm-5.4": _entry(1_000_000),
    "global.moonshotai.kimi-k3.1": _entry(1_048_576),
    "global.xai.grok-4.7": _entry(524_288),
    "meta.llama4-scout-17b-instruct-v1:0": _entry(10_000_000),
    "qwen.qwen3-32b-v1:0": _entry(32_768),
    "global.anthropic.claude-opus-5-5": _entry(1_000_000),
}}}


@pytest.fixture(autouse=True)
def _fresh_bedrock_state():
    from agent import bedrock_adapter
    bedrock_adapter.reset_client_cache()
    yield
    bedrock_adapter.reset_client_cache()


@pytest.fixture
def registry(monkeypatch):
    """The models.dev registry as the cache holds it; records whether any lookup asked for the network."""
    calls = []

    def fake_fetch(force_refresh=False, *, allow_network=True):
        calls.append(allow_network)
        return REGISTRY

    monkeypatch.setattr("agent.models_dev.fetch_models_dev", fake_fetch)
    return calls


@pytest.fixture
def no_registry(monkeypatch):
    """A first-run offline install: no models.dev cache on disk or in memory."""
    monkeypatch.setattr("agent.models_dev.fetch_models_dev", lambda *a, **k: {})


ERGO_FORMS = [
    "global.amazon.ergo-1.0",
    "us.amazon.ergo-1.0",
    "eu.amazon.ergo-1.0",  # not in the registry: resolved through the global. form of the bare id
    "arn:aws:bedrock:us-east-1::foundation-model/amazon.ergo-1.0",
    "arn:aws:bedrock:us-east-1:123456789012:inference-profile/global.amazon.ergo-1.0",
]


class TestModelsDevFillsTheTableGap:
    @pytest.mark.parametrize("model_id", ERGO_FORMS)
    def test_ergo_takes_its_registry_window_in_every_id_form(self, registry, model_id):
        from agent.bedrock_adapter import get_bedrock_context_length
        assert get_bedrock_context_length(model_id, probe=False) == ERGO_WINDOW

    def test_registry_is_read_from_cache_only(self, registry):
        from agent.bedrock_adapter import bedrock_table_context_length
        assert bedrock_table_context_length("global.amazon.ergo-1.0") == ERGO_WINDOW
        assert registry and not any(registry), "a context lookup must never fetch models.dev"

    def test_ergo_logs_no_default_window_warning(self, registry, caplog):
        from agent.bedrock_adapter import get_bedrock_context_length
        with caplog.at_level(logging.WARNING, logger="agent.bedrock_adapter"):
            get_bedrock_context_length("global.amazon.ergo-1.0", probe=False)
        assert "no known context window" not in caplog.text

    def test_registry_corrects_an_overstated_default_downward(self, registry):
        """Qwen3 32B's card is 32K; the 128K default over-claimed it into a provider overflow."""
        from agent.bedrock_adapter import get_bedrock_context_length
        assert get_bedrock_context_length("qwen.qwen3-32b-v1:0", probe=False) == 32_768

    def test_compression_trigger_uses_the_registry_window(self, registry):
        """Through the real resolver and compressor with no live probe: main compressed at 96,000."""
        from agent.context_compressor import ContextCompressor
        with patch("agent.bedrock_adapter.probe_bedrock_context_length", return_value=None):
            compressor = ContextCompressor(
                model="global.amazon.ergo-1.0", provider="bedrock", threshold_percent=0.5,
                base_url=RUNTIME_URL, api_key="aws-sdk", quiet_mode=True,
            )
            assert compressor.context_length == ERGO_WINDOW
            assert compressor.threshold_tokens == ERGO_WINDOW // 2


class TestCuratedRowsStayAuthoritative:
    def test_table_row_wins_over_the_registry(self, registry):
        """Llama 4's measured windows (#106492) are far below the 10M the registry repeats from the card."""
        from agent.bedrock_adapter import get_bedrock_context_length
        assert get_bedrock_context_length("meta.llama4-scout-17b-instruct-v1:0", probe=False) == 128_000

    def test_lower_of_registry_and_catalog_family_wins(self, registry):
        """Grok 4.7: AWS card and registry 524,288, xAI's own docs 500,000; the catalog family row says 500,000."""
        from agent.bedrock_adapter import get_bedrock_context_length
        assert get_bedrock_context_length("global.xai.grok-4.7", probe=False) == 500_000

    def test_claude_rows_are_unchanged(self, registry):
        from agent.bedrock_adapter import get_bedrock_context_length
        assert get_bedrock_context_length("global.anthropic.claude-opus-5-5", probe=False) == 1_000_000
        assert get_bedrock_context_length("us.anthropic.claude-haiku-4-5-20251001-v1:0", probe=False) == 200_000


class TestRowsDoNotCaptureANewerMinorVersion:
    @pytest.mark.parametrize("model_id, window", [
        ("global.zai.glm-5.4", 1_000_000),  # "zai.glm-5" (200K) captured it
        ("global.moonshotai.kimi-k3.1", 1_048_576),  # "moonshotai.kimi-k3" (1M) captured it
    ])
    def test_newer_minor_version_takes_its_registry_window(self, registry, monkeypatch, model_id, window):
        from agent.bedrock_adapter import BEDROCK_CONTEXT_LENGTHS, get_bedrock_context_length
        monkeypatch.delitem(BEDROCK_CONTEXT_LENGTHS, model_id.removeprefix("global."), raising=False)
        assert get_bedrock_context_length(model_id, probe=False) == window

    @pytest.mark.parametrize("model_id, window", [
        ("global.zai.glm-5.4", 200_000),
        ("global.moonshotai.kimi-k3.1", 1_000_000),
    ])
    def test_without_registry_the_older_row_still_beats_the_default(self, no_registry, monkeypatch, model_id, window):
        from agent.bedrock_adapter import BEDROCK_CONTEXT_LENGTHS, get_bedrock_context_length
        monkeypatch.delitem(BEDROCK_CONTEXT_LENGTHS, model_id.removeprefix("global."), raising=False)
        assert get_bedrock_context_length(model_id, probe=False) == window

    @pytest.mark.parametrize("model_id, window", [
        ("mistral.mistral-large-2402-v1:0", 128_000),  # date suffix
        ("zai.glm-4.7-flash", 203_000),  # variant suffix
        ("us.meta.llama4-maverick-17b-instruct-v1:0", 128_000),  # size suffix
        ("zai.glm-5", 200_000),
        ("global.zai.glm-5.3", 1_000_000),
    ])
    def test_suffixed_ids_keep_their_row(self, no_registry, model_id, window):
        from agent.bedrock_adapter import get_bedrock_context_length
        assert get_bedrock_context_length(model_id, probe=False) == window


class TestNoRegistryBehavesAsBefore:
    def test_unknown_model_keeps_the_marked_default_and_warns(self, no_registry, caplog):
        from agent.bedrock_adapter import BEDROCK_DEFAULT_CONTEXT_LENGTH, get_bedrock_context_length
        with caplog.at_level(logging.WARNING, logger="agent.bedrock_adapter"):
            assert get_bedrock_context_length("global.amazon.ergo-1.0", probe=False) == BEDROCK_DEFAULT_CONTEXT_LENGTH
        assert "no known context window" in caplog.text

    def test_zero_argument_registry_stub_does_not_break_resolution(self, monkeypatch):
        """Many suites stub fetch_models_dev with a zero-argument lambda; the cache-only call must survive it."""
        from agent.bedrock_adapter import BEDROCK_DEFAULT_CONTEXT_LENGTH, get_bedrock_context_length
        monkeypatch.setattr("agent.models_dev.fetch_models_dev", lambda: REGISTRY)
        assert get_bedrock_context_length("global.amazon.ergo-1.0", probe=False) == BEDROCK_DEFAULT_CONTEXT_LENGTH

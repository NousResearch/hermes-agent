"""Regression tests: Ollama Cloud's interleaved 404 ``model "<slug>" not found`` body.

Before the fix the classifier fell through ``_404_RULES`` (no adjacent pattern hits the
quoted slug interleaved between ``model`` and ``not found``), then through the catalogue
gate (``provider='custom'`` / ollama.com is not a curated prefix source) and landed in
retryable ``unknown`` — so the turn backed off ``max_retries`` times (17 attempts,
12–14 minutes of futile wall time; 735 NotFoundError lines across 117 sessions on this
install, Dec 12–13). The intended verdict is ``model_not_found``:
``retryable=False, should_fallback=True``, which aborts straight to the model fallback
chain.

Also pinned here: the adjacent phrasings that already classified keep working, and
404s that are NOT about a missing model (wrong path, naked ``Not Found``, a body that
names the slug without a not-found statement) keep their retryable generic verdict.
"""

from types import SimpleNamespace

import pytest

from agent.error_classifier import FailoverReason, classify_api_error


class MockAPIError(Exception):
    """Simulates an OpenAI SDK APIStatusError, as in test_error_classifier.py."""

    def __init__(self, message, status_code=None, body=None, headers=None):
        super().__init__(message)
        self.status_code = status_code
        self.body = body or {}
        self.response = SimpleNamespace(headers=headers or {})


def _ollama_404(message: str) -> MockAPIError:
    """A 404 APIStatusError shaped like Ollama Cloud's (ollama.com/v1) JSON error body."""
    return MockAPIError(
        message,
        status_code=404,
        body={"error": {"message": message, "type": "not_found_error", "param": None, "code": None}},
    )


# ── The defect: interleaved quoted slug on provider 'custom' @ ollama.com ──


class TestOllamaInterleavedQuotedSlug404:
    def test_exact_incident_body_vendor_prefixed_slug(self):
        """The exact body from the incident (735 NotFoundError lines / 117 sessions).

        'model "openai/gpt-6-luna" not found. Try glm-5.3-flash:cloud.' — the quoted
        slug interleaved between 'model' and 'not found' hit no adjacent pattern, and
        provider 'custom' is not a curated catalogue, so the verdict fell to retryable
        unknown and the turn burned 17 backoff retries instead of falling back.
        """
        e = _ollama_404('model "openai/gpt-6-luna" not found. Try glm-5.3-flash:cloud.')
        result = classify_api_error(
            e, provider="custom", model="openai/gpt-6-luna", base_url="https://ollama.com/v1"
        )
        assert result.reason == FailoverReason.model_not_found
        assert result.retryable is False
        assert result.should_fallback is True

    def test_bare_slug_quoted(self):
        """Second observed shape: bare id ('deepseek-flash') in the same interleaved body."""
        e = _ollama_404('model "deepseek-flash" not found. Try glm-5.3-flash:cloud.')
        result = classify_api_error(
            e, provider="custom", model="deepseek-flash", base_url="https://ollama.com/v1"
        )
        assert result.reason == FailoverReason.model_not_found
        assert result.retryable is False
        assert result.should_fallback is True

    def test_single_quoted_slug(self):
        e = _ollama_404("model 'openai/gpt-6.1-sol' not found. Try glm-5.3-flash:cloud.")
        result = classify_api_error(
            e, provider="custom", model="openai/gpt-6.1-sol", base_url="https://ollama.com/v1"
        )
        assert result.reason == FailoverReason.model_not_found
        assert result.retryable is False
        assert result.should_fallback is True

    def test_quoted_slug_without_model_arg(self):
        """Even when the caller did not name the model, the quoted id framing is decisive."""
        e = _ollama_404('model "openai/gpt-6-luna" not found. Try glm-5.3-flash:cloud.')
        result = classify_api_error(e, provider="custom", base_url="https://ollama.com/v1")
        assert result.reason == FailoverReason.model_not_found
        assert result.retryable is False
        assert result.should_fallback is True

    def test_unquoted_named_slug_on_ollama_route(self):
        """Unknown-catalogue gap: ollama.com is not curated, so the prefix gate below can
        never confirm a 'custom' route pointed at it. A 404 whose body names the REQUESTED
        slug as not found is decisive — the host echoed the dead id back."""
        e = _ollama_404("model deepseek-flash not found. Try glm-5.3-flash:cloud.")
        result = classify_api_error(
            e, provider="custom", model="deepseek-flash", base_url="https://ollama.com/v1"
        )
        assert result.reason == FailoverReason.model_not_found
        assert result.retryable is False
        assert result.should_fallback is True

    def test_unquoted_named_slug_off_ollama_keeps_unknown(self):
        """Scope guard: off the ollama route, an unquoted interleaved body from a provider
        with no curated catalogue keeps the generic retryable verdict (no over-broadening)."""
        e = _ollama_404("model deepseek-flash not found.")
        result = classify_api_error(
            e, provider="custom", model="deepseek-flash", base_url="https://relay.example.internal/v1"
        )
        assert result.reason == FailoverReason.unknown
        assert result.retryable is True
        assert result.should_fallback is False


# ── Adjacent forms that already classified (must keep working) ──


class TestAdjacentModelNotFoundFormsStillWork:
    @pytest.mark.parametrize(
        "message",
        [
            "model not found",
            'model_not_found: no such model "openai/gpt-6-luna"',
            "This is not a valid model ID for this endpoint",
            "invalid model: openai/gpt-6-luna",
            "The model `gpt-6-luna` does not exist",
        ],
    )
    def test_adjacent_forms_still_abort_to_fallback(self, message):
        result = classify_api_error(MockAPIError(message, status_code=404))
        assert result.reason == FailoverReason.model_not_found
        assert result.retryable is False
        assert result.should_fallback is True


# ── 404s that are NOT about a missing model must NOT be reclassified ──


class TestNonModel404StaysGeneric:
    @pytest.mark.parametrize(
        "provider,base_url,model,message",
        [
            # Naked path 404 on the ollama route itself (wrong path, proxy glitch):
            # names no model, so it must stay retryable unknown and surface the real error.
            ("custom", "https://ollama.com/v1", "openai/gpt-6-luna", "Not Found"),
            ("custom", "https://ollama.com/v1", "openai/gpt-6-luna", "404 page not found"),
            # Path named, model not named.
            ("custom", "https://ollama.com/v1", "openai/gpt-6-luna", "path /v1/chat/completions not found"),
            # NVIDIA NIM's naked 404 (#78796) with a properly prefixed id: real endpoint problem.
            ("nvidia", "https://integrate.api.nvidia.com/v1", "nvidia/nemotron-3-ultra", "404 page not found"),
        ],
    )
    def test_generic_404s_stay_unknown_and_retryable(self, provider, base_url, model, message):
        result = classify_api_error(
            MockAPIError(message, status_code=404), provider=provider, model=model, base_url=base_url
        )
        assert result.reason == FailoverReason.unknown
        assert result.retryable is True
        assert result.should_fallback is False

    def test_ollama_body_without_not_found_stays_retryable(self):
        """A transient-shaped body (slug named, but no not-found statement) must stay
        retryable — the ollama route shortcut only fires on an explicit not-found."""
        e = _ollama_404('model "openai/gpt-6-luna" is loading. Try again shortly.')
        result = classify_api_error(
            e, provider="custom", model="openai/gpt-6-luna", base_url="https://ollama.com/v1"
        )
        assert result.reason == FailoverReason.unknown
        assert result.retryable is True
        assert result.should_fallback is False

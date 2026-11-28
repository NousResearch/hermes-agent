"""Regression tests for the Anthropic model-picker dropping curated aliases.

Bug — newly-routed curated aliases vanished on a native Anthropic setup
    ``provider_model_ids("anthropic")`` returned the live ``/v1/models`` dump
    verbatim whenever Anthropic credentials were configured. Anthropic's API
    lags behind freshly-routed aliases (e.g. ``claude-fable-5``, which is
    reachable on Anthropic before the models endpoint enumerates it), so the
    curated entry disappeared from the picker. The picker now merges the
    curated ``_PROVIDER_MODELS["anthropic"]`` list with the live catalog —
    curated entries first, live-only models appended, deduped — mirroring the
    OpenAI curated-merge philosophy.
"""

from unittest.mock import patch

from hermes_cli import models as M


def test_anthropic_merge_dedupes_overlap_and_appends_live_only():
    """Models in both lists appear once; live-only models are appended."""
    live = [
        "claude-opus-4-8",          # overlaps curated
        "claude-sonnet-4-6",        # overlaps curated
        "claude-future-9-99",       # live-only, not curated
    ]
    with patch.object(M, "_fetch_anthropic_models", return_value=live):
        result = M.provider_model_ids("anthropic")

    # No duplicates introduced by the merge.
    assert result.count("claude-opus-4-8") == 1
    # Live-only entry is preserved (discovery still works for unknown models).
    assert "claude-future-9-99" in result
    # Curated entries lead, live-only trails.
    curated = list(M._PROVIDER_MODELS["anthropic"])
    assert result[:len(curated)] == curated and result[-1] == "claude-future-9-99"


def test_anthropic_falls_back_to_curated_when_live_unavailable():
    """No creds / live failure -> curated list verbatim (alias still present)."""
    with patch.object(M, "_fetch_anthropic_models", return_value=None):
        result = M.provider_model_ids("anthropic")

    assert result == list(M._PROVIDER_MODELS["anthropic"])


def test_curated_list_holds_only_direct_api_spellings():
    """Curated direct-Anthropic ids are hyphens-only.

    ``claude-fable-5.1`` is the OpenRouter/Nous slug for ``claude-fable-5-1``.
    One dotted entry here listed the model twice in every picker, because the
    curated+live merge keyed on the plain lowercase id.
    """
    curated = list(M._PROVIDER_MODELS["anthropic"])
    assert [m for m in curated if "." in m] == []


def test_dotted_curated_id_does_not_duplicate_its_live_hyphen_form():
    """A dotted curated id folds onto the live hyphen id instead of duplicating it."""
    live = ["claude-fable-5-1", "claude-opus-5-5"]
    with patch.dict(M._PROVIDER_MODELS, {"anthropic": ["claude-fable-5.1", "claude-opus-5-5"]}), \
            patch.object(M, "_fetch_anthropic_models", return_value=live):
        result = M.provider_model_ids("anthropic")

    folded = [m for m in result if m.replace(".", "-") == "claude-fable-5-1"]
    assert len(folded) == 1, f"fable listed twice: {result}"
    assert result.count("claude-opus-5-5") == 1


def test_curated_list_carries_no_model_the_live_api_retired():
    """Curated ids are unioned with live, so a retired id here never disappears.

    ``claude-opus-4-20250514`` / ``claude-sonnet-4-20250514`` were retired by
    Anthropic but stayed in every picker because of that union.
    """
    retired = {"claude-opus-4-20250514", "claude-sonnet-4-20250514"}
    assert retired.isdisjoint(M._PROVIDER_MODELS["anthropic"])


def test_curated_list_offers_the_current_lineup():
    """The newest ids are curated, not left to a live endpoint that lags them.

    The curated list exists precisely because ``/v1/models`` trails freshly
    routed aliases, so omitting a shipped model makes it unselectable until
    the live catalog catches up.
    """
    curated = set(M._PROVIDER_MODELS["anthropic"])
    for model in ("claude-sonnet-5-5", "claude-haiku-5-5", "claude-fable-5-1"):
        assert model in curated, f"{model} missing from the curated Anthropic list"

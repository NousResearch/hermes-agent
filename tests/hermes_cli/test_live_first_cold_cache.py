"""#178465: with an empty cache, an OpenCode picker row lists only models OpenCode may still serve."""

import pytest

from hermes_cli.model_switch_providers import _live_or_curated_ids


@pytest.mark.parametrize("cached, slug, expected", [
    # The row stays: a provider without models disappears from every picker.
    ([], "opencode-go", ["served"]),
    (["live", "ox-alpha-free"], "opencode-go", ["live"]),
    ([], "fireworks", ["models-dev-only", "served", "ox-alpha-free"]),
])
def test_fallback_and_old_cache_rows_offer_no_removed_model(monkeypatch, cached, slug, expected):
    monkeypatch.setattr("hermes_cli.models.cached_provider_model_ids", lambda slug, *, non_blocking=False: cached)
    monkeypatch.setattr("agent.models_dev.list_agentic_models", lambda provider: ["models-dev-only", "served"])
    curated = {slug: ["served", "ox-alpha-free"]}
    assert _live_or_curated_ids(slug, curated, slug, non_blocking=True) == expected

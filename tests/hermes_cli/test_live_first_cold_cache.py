"""Live-first picker fallback contract (#178465, #178502 review).

An earlier version of this change returned ``[]`` on a cold non-blocking read
for live-first providers. That hid the whole provider row from pickers
(``list_picker_providers`` drops model-less rows; the desktop picker filters
them too), so OpenCode Go vanished on every cold open and every gateway
``/model --refresh``. The contract now:

- a cold read still renders the curated floor (stale-for-one-open beats a
  missing provider), with known-delisted slugs scrubbed;
- the models.dev merge is skipped for live-first providers (the registry is
  account-unscoped and lists ids the relay does not serve);
- a warm cache row's known-delisted slugs are scrubbed as well (pre-fix
  entries survive the 1h TTL / 7d stale-serve window);
- non-live-first providers keep the models.dev merge untouched.
"""

from unittest.mock import patch

from hermes_cli.model_switch_providers import _live_or_curated_ids


def _cold_cache(monkeypatch):
    """Empty disk cache: the non-blocking read returns nothing (cold, refresh pending)."""
    monkeypatch.setattr(
        "hermes_cli.models.cached_provider_model_ids",
        lambda slug, *, non_blocking=False: [],
    )


def test_live_first_cold_read_keeps_row_with_curated_floor(monkeypatch):
    """Cold cache: the provider row must stay visible with the curated floor —
    never an empty list that pickers then drop (#178502 review)."""
    _cold_cache(monkeypatch)
    curated = {"opencode-go": ["live-model", "other-model"]}
    incomplete: set[str] = set()
    result = _live_or_curated_ids(
        "opencode-go", curated, "opencode-go", non_blocking=True,
        incomplete=incomplete,
    )
    assert result == ["live-model", "other-model"]
    assert incomplete == {"opencode-go"}


def test_live_first_cold_read_skips_models_dev_merge(monkeypatch):
    """models.dev-only ids (phantoms the relay does not serve) must not be
    merged into a live-first cold read (#178465)."""
    _cold_cache(monkeypatch)
    curated = {"opencode-go": ["live-model"]}
    with patch(
        "agent.models_dev.list_agentic_models",
        return_value=["phantom-model", "live-model"],
    ):
        result = _live_or_curated_ids(
            "opencode-go", curated, "opencode-go", non_blocking=True,
        )
    assert result == ["live-model"]


def test_live_first_fallback_scrubs_known_delisted(monkeypatch):
    """The curated fallback drops slugs the relay still lists but no longer
    serves (the existing ``_OPENCODE_FREE_EXCLUDED_MODELS`` denylist)."""
    _cold_cache(monkeypatch)
    curated = {"opencode-go": ["live-model", "ox-alpha-free", "x-preview-f-free"]}
    result = _live_or_curated_ids(
        "opencode-go", curated, "opencode-go", non_blocking=True,
    )
    assert result == ["live-model"]


def test_live_first_warm_cache_scrubs_known_delisted(monkeypatch):
    """A warm (pre-fix) cache row carrying a known-delisted slug is scrubbed
    on read, not only in the curated fallback."""
    monkeypatch.setattr(
        "hermes_cli.models.cached_provider_model_ids",
        lambda slug, *, non_blocking=False: ["live-model", "ox-alpha-free"],
    )
    result = _live_or_curated_ids(
        "opencode-go", {"opencode-go": ["curated-model"]}, "opencode-go",
        non_blocking=True,
    )
    assert result == ["live-model"]


def test_non_live_first_cold_read_still_merges_models_dev(monkeypatch):
    """Providers outside the live-first set keep the models.dev merge and the
    curated fallback exactly as before."""
    _cold_cache(monkeypatch)
    curated = {"fireworks": ["curated-model"]}
    with patch(
        "agent.models_dev.list_agentic_models",
        return_value=["mdev-model", "curated-model"],
    ):
        result = _live_or_curated_ids(
            "fireworks", curated, "fireworks", non_blocking=True,
        )
    assert "mdev-model" in result
    assert "curated-model" in result

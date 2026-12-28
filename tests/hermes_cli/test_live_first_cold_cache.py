from hermes_cli.model_switch_providers import _live_or_curated_ids


def _cold_cache(monkeypatch):
    """Empty disk cache: the non-blocking read returns nothing (cold, refresh pending)."""
    monkeypatch.setattr(
        "hermes_cli.models.cached_provider_model_ids",
        lambda slug, *, non_blocking=False: [],
    )


def test_live_first_cold_cache_never_resurrects_curated(monkeypatch):
    """#178465: a cold non-blocking read for a live-first provider must not fall
    back to the curated floor (account-unscoped, carries delisted ids)."""
    _cold_cache(monkeypatch)
    curated = {"opencode-go": ["live-model", "delisted-model"]}
    result = _live_or_curated_ids(
        "opencode-go", curated, "opencode-go", non_blocking=True,
        incomplete=set(),
    )
    assert result == []


def test_live_first_blocking_read_still_falls_back(monkeypatch):
    """Blocking reads (explicit refresh / CLI) keep the curated fallback when
    the live fetch genuinely fails — offline insurance is unchanged."""
    _cold_cache(monkeypatch)
    curated = {"opencode-go": ["live-model", "delisted-model"]}
    result = _live_or_curated_ids(
        "opencode-go", curated, "opencode-go", non_blocking=False,
    )
    assert result == ["live-model", "delisted-model"]


def test_non_live_first_cold_cache_keeps_curated_fallback(monkeypatch):
    """Providers outside the live-first set keep the #114215 cold-cache
    behaviour: render curated now, warm in the background."""
    _cold_cache(monkeypatch)
    curated = {"fireworks": ["curated-model"]}
    result = _live_or_curated_ids(
        "fireworks", curated, "fireworks", non_blocking=True,
    )
    assert result == ["curated-model"]

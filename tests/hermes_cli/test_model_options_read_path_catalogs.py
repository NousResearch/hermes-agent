"""``model.options`` is a READ path: opening the picker must not wait on a provider catalog probe.

A normal open (``refresh=False``) used to run live ``/v1/models`` fetches inline — a cold cache
serialized every authed provider and one degraded provider (hanging endpoint, failed auth probe)
held the whole picker for as long as its probe took (#114215). The open now serves cached/curated
rows and refreshes them off-thread; only an explicit refresh (``refresh=True``, the "Refresh
Models" action) is allowed to block on probes.
"""

import threading
import time

import pytest

import hermes_cli.models as models_mod
from hermes_cli.inventory import build_model_options_payload, load_picker_context

_DEAD_PROVIDER = "deepseek"


def _picker_env(monkeypatch, tmp_path, *, hung=None, failed=None):
    """One authenticated provider with an isolated model cache and no network access."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    release = threading.Event()
    live_calls: list[str] = []

    def fake_provider_model_ids(provider, *, force_refresh=False):
        live_calls.append(provider)
        if provider == hung:
            release.wait(30)
        if provider == failed and not release.is_set():
            return models_mod.CuratedFallbackModels(["built-in-model"])
        return ["live-model"]

    monkeypatch.setattr(models_mod, "provider_model_ids", fake_provider_model_ids)
    monkeypatch.setattr(
        "agent.models_dev.fetch_models_dev",
        lambda *a, **k: {_DEAD_PROVIDER: {"env": ["DEEPSEEK_API_KEY"], "name": "DeepSeek"}},
    )
    monkeypatch.setattr("agent.models_dev.PROVIDER_TO_MODELS_DEV", {_DEAD_PROVIDER: _DEAD_PROVIDER})
    monkeypatch.setattr("hermes_cli.providers.HERMES_OVERLAYS", {})
    return live_calls, release


def _drain_background_warms(timeout=10.0) -> None:
    """Let spawned catalog warms finish so a tmp HERMES_HOME can be torn down with no writers left."""
    deadline = time.time() + timeout
    while time.time() < deadline and models_mod._swr_refresh_inflight:
        time.sleep(0.02)


def _row(payload, slug):
    return next((row for row in payload["providers"] if row["slug"] == slug), None)


@pytest.mark.parametrize("stale_live", [False, True], ids=["cold", "stale-live"])
def test_degraded_provider_cannot_stall_the_open(monkeypatch, tmp_path, stale_live):
    """One provider whose probe hangs must not hold the picker: the payload comes back while the
    probe is still in flight, the row renders from curated or last-known live models, and the probe runs
    off the read path. (Pre-fix this assertion only ever ran after the probe returned.)"""
    live_calls, release = _picker_env(monkeypatch, tmp_path, hung=_DEAD_PROVIDER)
    if stale_live:
        entry = models_mod._cache_entry(
            models_mod._credential_fingerprint(_DEAD_PROVIDER),
            ["previous-live-model"],
            at=time.time() - models_mod._PROVIDER_MODELS_STALE_SERVE_MAX - 1,
        )
        models_mod._store_cache_entry(_DEAD_PROVIDER, entry)
    box: dict = {}

    def _open():
        box["payload"] = build_model_options_payload(load_picker_context())

    opener = threading.Thread(target=_open, daemon=True)
    opener.start()
    try:
        opener.join(timeout=15)
        returned_while_hung = "payload" in box
    finally:
        release.set()
        opener.join(timeout=15)
        _drain_background_warms()

    assert returned_while_hung, "the open waited on a degraded provider's catalog probe"
    row = _row(box["payload"], _DEAD_PROVIDER)
    assert row is not None and row["models"], "the degraded row must still render"
    if stale_live:
        assert "previous-live-model" in row["models"]
    assert "live-model" not in row["models"]
    assert _DEAD_PROVIDER in live_calls, "the degraded provider is still probed — off the read path"

    assert row.get("catalog_status") == "pending"
    warmed = _row(build_model_options_payload(load_picker_context()), _DEAD_PROVIDER)
    assert "live-model" in warmed["models"]
    assert "previous-live-model" not in warmed["models"]
    assert "catalog_status" not in warmed


def test_explicit_refresh_still_probes_providers(monkeypatch, tmp_path):
    """``refresh=True`` is the explicit "Refresh Models" action: it is allowed to run live probes."""
    live_calls, recover = _picker_env(monkeypatch, tmp_path, failed=_DEAD_PROVIDER)
    ctx = load_picker_context()
    failed = _row(build_model_options_payload(ctx, refresh=True), _DEAD_PROVIDER)
    recover.set()
    cached = _row(build_model_options_payload(ctx), _DEAD_PROVIDER)
    assert "built-in-model" in failed["models"]
    assert "built-in-model" in cached["models"]
    assert (failed.get("catalog_status"), cached.get("catalog_status")) == ("fallback", "fallback")

    monkeypatch.setattr(models_mod, "_PROVIDER_MODELS_FALLBACK_TTL", 0)
    retrying = _row(build_model_options_payload(ctx), _DEAD_PROVIDER)
    _drain_background_warms()
    assert retrying.get("catalog_status") == "pending"

    live_calls.clear()
    refreshed = _row(build_model_options_payload(ctx, refresh=True), _DEAD_PROVIDER)
    _drain_background_warms()

    assert _DEAD_PROVIDER in live_calls, "an explicit refresh must still probe provider catalogs"
    assert "live-model" in refreshed["models"]
    assert "catalog_status" not in refreshed

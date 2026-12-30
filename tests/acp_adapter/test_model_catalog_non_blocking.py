"""ACP model catalog reads must not block session creation on provider probes.

Regression for the ACP sibling of #114215: ``acp_adapter.model_catalog.build_model_state``
runs on every ACP ``session/new`` / ``session/load`` / ``session/fork`` and called
``build_models_payload(..., refresh=False)`` without ``non_blocking_catalogs=True``,
letting a cold or expired provider catalog stall session creation on live ``/v1/models``
probes instead of serving cached/curated rows and refreshing off-thread.
"""

from __future__ import annotations

import json
import threading
import time

import hermes_cli.inventory as inventory_mod
import hermes_cli.models as models_mod
from acp_adapter.model_catalog import build_model_state
from tests.waiting import wait_until

_DEAD_PROVIDER = "deepseek"
# Capture the real inventory functions before tests/acp_adapter/conftest.py's
# autouse _offline_model_inventory fixture stubs them out.
_REAL_LOAD_PICKER_CONTEXT = inventory_mod.load_picker_context
_REAL_BUILD_MODELS_PAYLOAD = inventory_mod.build_models_payload


def _acp_catalog_env(monkeypatch, tmp_path):
    """Isolated HERMES_HOME with one authenticated provider whose live probe blocks."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setattr(inventory_mod, "load_picker_context", _REAL_LOAD_PICKER_CONTEXT)
    monkeypatch.setattr(inventory_mod, "build_models_payload", _REAL_BUILD_MODELS_PAYLOAD)

    started = threading.Event()
    release = threading.Event()
    live_calls: list[str] = []

    def fake_provider_model_ids(provider, *, force_refresh=False):
        live_calls.append(provider)
        if provider == _DEAD_PROVIDER:
            started.set()
            release.wait(30)
        return ["live-model"]

    monkeypatch.setattr(models_mod, "provider_model_ids", fake_provider_model_ids)
    monkeypatch.setattr(
        "agent.models_dev.fetch_models_dev",
        lambda *a, **k: {_DEAD_PROVIDER: {"env": ["DEEPSEEK_API_KEY"], "name": "DeepSeek"}},
    )
    monkeypatch.setattr("agent.models_dev.PROVIDER_TO_MODELS_DEV", {_DEAD_PROVIDER: _DEAD_PROVIDER})
    monkeypatch.setattr("hermes_cli.providers.HERMES_OVERLAYS", {})
    return live_calls, started, release


def _drain_background_warms() -> None:
    wait_until(
        lambda: not models_mod._swr_refresh_inflight,
        timeout=10.0,
        what="background catalog refresh to finish",
    )


def test_degraded_provider_cannot_stall_acp_model_state(monkeypatch, tmp_path):
    """A hanging provider probe must not block ACP build_model_state on a cold cache."""
    live_calls, started, release = _acp_catalog_env(monkeypatch, tmp_path)
    box: dict = {}

    def _build():
        box["state"] = build_model_state("deepseek-chat", _DEAD_PROVIDER, "")

    worker = threading.Thread(target=_build, daemon=True)
    worker.start()
    try:
        worker.join(timeout=3.0)
        returned_while_hung = "state" in box
    finally:
        release.set()
        worker.join(timeout=15.0)
        _drain_background_warms()

    assert returned_while_hung, "ACP build_model_state waited on a degraded provider's catalog probe"
    state = box["state"]
    assert state is not None
    ids = [m.model_id for m in state.available_models]
    assert any(mid.startswith(f"{_DEAD_PROVIDER}:") for mid in ids), (
        "the degraded provider must still render from curated models"
    )
    assert f"{_DEAD_PROVIDER}:live-model" not in ids
    assert started.wait(timeout=5.0) and _DEAD_PROVIDER in live_calls, (
        "the degraded provider should still be refreshed off-thread"
    )


def test_expired_fallback_cache_serves_stale_rows_without_blocking_acp(monkeypatch, tmp_path):
    """An expired fallback disk-cache row must serve immediately and refresh off-thread."""
    live_calls, started, release = _acp_catalog_env(monkeypatch, tmp_path)
    fp = models_mod._credential_fingerprint(_DEAD_PROVIDER)
    stale_at = time.time() - (models_mod._PROVIDER_MODELS_FALLBACK_TTL + 60)
    (tmp_path / "provider_models_cache.json").write_text(
        json.dumps({
            _DEAD_PROVIDER: {
                "fp": fp,
                "at": stale_at,
                "models": ["deepseek-cached-stale"],
                "fallback": True,
            }
        }),
        encoding="utf-8",
    )
    box: dict = {}

    def _build():
        box["state"] = build_model_state("deepseek-chat", _DEAD_PROVIDER, "")

    worker = threading.Thread(target=_build, daemon=True)
    worker.start()
    try:
        worker.join(timeout=3.0)
        returned_while_hung = "state" in box
    finally:
        release.set()
        worker.join(timeout=15.0)
        _drain_background_warms()

    assert returned_while_hung, "ACP build_model_state blocked on an expired fallback catalog row"
    state = box["state"]
    assert state is not None
    ids = [m.model_id for m in state.available_models]
    assert f"{_DEAD_PROVIDER}:deepseek-cached-stale" in ids
    assert f"{_DEAD_PROVIDER}:live-model" not in ids
    assert started.wait(timeout=5.0) and _DEAD_PROVIDER in live_calls

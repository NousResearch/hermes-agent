"""Regression tests for discovered-model metadata across catalog refreshes.

Bug (#172908): a custom provider's discovered-model catalog is persisted into
``custom_providers[].models``. A pure reorder of the discovered ids compared
unequal to the stored ordering, so the refresh rewrote the mapping and dropped
every per-model ``context_length`` / ``vision`` override. A real membership
change also rebuilt each surviving id as ``{}`` and lost its metadata.
"""

from __future__ import annotations


def test_discovered_catalog_refresh_ignores_model_order(monkeypatch):
    """#172908: a pure reordering is not a catalog change.

    The comment-preserving config writer does not keep ``models:`` key order, so the
    ordered ``list(existing) != model_ids`` test treated a reorder as a stale catalog
    and rewrote the mapping — dropping every per-model ``context_length``/``vision``.
    """
    from hermes_cli.model_switch_providers import (
        _discovered_catalog_stale,
        _save_discovered_models_to_config,
    )

    entry = {
        "name": "Mock Local Two",
        "base_url": "http://127.0.0.1:18124/v1",
        "models": {
            "b": {"context_length": 262144, "vision": True},
            "a": {"context_length": 131072, "vision": True},
        },
        "models_discovered": True,
    }
    assert _discovered_catalog_stale(entry, ["a", "b"]) is False

    save_calls = []
    monkeypatch.setattr("hermes_cli.config.save_config", lambda cfg: save_calls.append(cfg))
    monkeypatch.setattr(
        "hermes_cli.config.load_config", lambda: {"custom_providers": [entry]}
    )

    _save_discovered_models_to_config("http://127.0.0.1:18124/v1", ["a", "b"])

    assert save_calls == [], "same model-ID set in a different order must not rewrite config"
    assert entry["models"]["b"] == {"context_length": 262144, "vision": True}
    assert entry["models"]["a"] == {"context_length": 131072, "vision": True}


def test_discovered_catalog_refresh_carries_surviving_metadata(monkeypatch):
    """#172908: a real membership change keeps metadata for the ids that survive it."""
    from hermes_cli.model_switch_providers import _save_discovered_models_to_config

    entry = {
        "name": "Mock Local Two",
        "base_url": "http://127.0.0.1:18124/v1",
        "models": {
            "b": {"context_length": 262144, "vision": True},
            "a": {"context_length": 131072},
            "gone": {"context_length": 4096},
        },
        "models_discovered": True,
    }
    saved = []
    monkeypatch.setattr("hermes_cli.config.save_config", lambda cfg: saved.append(cfg))
    monkeypatch.setattr(
        "hermes_cli.config.load_config", lambda: {"custom_providers": [entry]}
    )

    _save_discovered_models_to_config(
        "http://127.0.0.1:18124/v1", ["a", "b", "c"]
    )

    assert len(saved) == 1
    models = entry["models"]
    assert list(models) == ["a", "b", "c"]
    assert models["a"] == {"context_length": 131072}
    assert models["b"] == {"context_length": 262144, "vision": True}
    assert models["c"] == {}
    assert "gone" not in models
    assert entry["models_discovered"] is True


def test_legacy_sentinel_migration_keeps_metadata(monkeypatch):
    """#172908: migrating the legacy in-mapping sentinel must not blank metadata."""
    from hermes_cli.model_switch_providers import _save_discovered_models_to_config

    entry = {
        "name": "Local MLX",
        "base_url": "http://127.0.0.1:18124/v1",
        "models": {
            "__discovered_model_catalog__": True,
            "a": {"context_length": 131072, "vision": True},
        },
    }
    saved = []
    monkeypatch.setattr("hermes_cli.config.save_config", lambda cfg: saved.append(cfg))
    monkeypatch.setattr(
        "hermes_cli.config.load_config", lambda: {"custom_providers": [entry]}
    )

    _save_discovered_models_to_config("http://127.0.0.1:18124/v1", ["a"])

    assert len(saved) == 1
    assert entry["models"] == {"a": {"context_length": 131072, "vision": True}}
    assert entry["models_discovered"] is True

"""A current provider's context-window variants must not trigger a provider switch."""

import pytest

from hermes_cli import models, models_detect


_PROVIDER = "test-plugin-provider"


@pytest.mark.parametrize(
    "wanted,catalog,expected",
    [
        pytest.param("claude-fable-5-2", ["claude-fable-5-2[1m]"], "claude-fable-5-2[1m]", id="bare"),
        pytest.param("X", ["X[1m]", "vendor/X", "X"], "X", id="exact-wins"),
        pytest.param("X", ["X[1m]", "vendor/X"], "vendor/X", id="vendor-exact-wins"),
        pytest.param("claude-opus-5", ["claude-opus-5-5[1m]"], None, id="not-a-prefix-match"),
        pytest.param("claude-opus-5", ["claude-opus-5-1m"], None, id="brackets-required"),
        pytest.param("x", ["vendor/X[1M]"], "vendor/X[1M]", id="vendor-and-case"),
        pytest.param("X", ["X[200k]", "vendor/X[1M]", "X[1m]"], "vendor/X[1M]", id="prefer-1m"),
        pytest.param("X", ["X[200K]", "vendor/X[2m]"], "X[200K]", id="first-other-variant"),
        pytest.param("X[1m]", ["X", "X[1m][200k]"], None, id="explicit-suffix-not-rewritten"),
        pytest.param("X[1m]", ["X", "vendor/X[1M]"], "vendor/X[1M]", id="explicit-suffix-exact"),
        pytest.param("X", [], None, id="empty-catalog"),
        pytest.param("X", ["Y[1m]"], None, id="no-match"),
    ],
)
def test_current_provider_catalog_match(monkeypatch, wanted, catalog, expected):
    monkeypatch.setattr(models, "cached_provider_model_ids", lambda provider: catalog if provider == _PROVIDER else [])

    assert models_detect.current_provider_catalog_match(wanted, _PROVIDER) == expected


def test_detect_provider_keeps_current_provider_for_context_variant(monkeypatch):
    served = "claude-fable-5-2[1m]"
    monkeypatch.setattr(models, "cached_provider_model_ids", lambda provider: [served] if provider == _PROVIDER else [])
    monkeypatch.setattr(models, "_find_openrouter_slug", lambda name: None)
    monkeypatch.setattr(models_detect, "provider_has_credentials", lambda provider: provider == "anthropic")

    assert models.detect_provider_for_model("claude-fable-5-2", _PROVIDER) == (_PROVIDER, served)

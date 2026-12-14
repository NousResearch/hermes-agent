"""Configured models extend built-in picker rows."""

from unittest.mock import patch

from hermes_cli.model_switch import list_authenticated_providers


def _provider_row(configured_models, *, max_models=None, entry_extra=None):
    with (
        patch(
            "agent.models_dev.fetch_models_dev",
            return_value={"deepseek": {"env": ["DEEPSEEK_API_KEY"], "name": "DeepSeek"}},
        ),
        patch(
            "agent.models_dev.PROVIDER_TO_MODELS_DEV",
            {"deepseek": "deepseek"},
        ),
        patch(
            "hermes_cli.models.cached_provider_model_ids",
            return_value=["live-a", "shared"],
        ),
        patch("hermes_cli.providers.HERMES_OVERLAYS", {}),
        patch.dict("os.environ", {"DEEPSEEK_API_KEY": "test-key"}),
    ):
        rows = list_authenticated_providers(
            current_provider="deepseek",
            user_providers={"deepseek": {"models": configured_models, **(entry_extra or {})}},
            max_models=max_models,
        )
    return next(row for row in rows if row["slug"] == "deepseek")


def test_configured_models_precede_and_deduplicate_discovered_models():
    row = _provider_row({"configured-x": {}, "shared": {}})

    assert row["models"] == ["configured-x", "shared", "live-a"]
    assert row["total_models"] == 3


def test_discover_models_false_lists_only_configured_models():
    """#169455: ``discover_models: false`` pins a built-in row to its ``models:`` block, as it
    already does for custom endpoints; the live/models.dev catalog is not merged in."""
    row = _provider_row(["configured-x", "shared"], entry_extra={"discover_models": False})

    assert row["models"] == ["configured-x", "shared"]
    assert row["total_models"] == 2


def test_discover_models_false_string_without_models_lists_nothing():
    """A ``"false"`` string counts as false, and an empty ``models:`` leaves nothing to offer
    rather than falling back to the registry (the picker showed 152 for such a row)."""
    row = _provider_row([], entry_extra={"discover_models": "false"})

    assert row["models"] == []
    assert row["total_models"] == 0

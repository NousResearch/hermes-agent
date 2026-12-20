"""A retired image model keeps its successor on active settings surfaces only."""

import asyncio

import pytest

from hermes_cli import tools_config
import hermes_cli.web_routers.tools as tools_router
from hermes_cli.tools_config_providers import _pick_model_from_catalog
from tools.image_generation_catalog import DEFAULT_MODEL, FAL_MODELS


@pytest.mark.parametrize("saved", ["fal-ai/gpt-image-1.5", "fal-ai/gpt-image-2"])
def test_cli_picker_default_keeps_a_renamed_saved_model(monkeypatch, saved):
    monkeypatch.setattr(tools_config, "_prompt_choice", lambda question, rows, default=0: default)
    config = {"image_gen": {"provider": "nous", "model": f" {saved} "}}

    _pick_model_from_catalog(FAL_MODELS, DEFAULT_MODEL, "image_gen", "image", config)

    assert config["image_gen"]["model"] == "openai/gpt-image-2"


@pytest.mark.parametrize("provider, expected", [("fal", "openai/gpt-image-2"), ("nous", None)])
def test_model_catalog_api_reports_successor_only_for_active_row(monkeypatch, provider, expected):
    config = {"image_gen": {"provider": provider, "model": "fal-ai/gpt-image-2"}}
    row = {"name": "FAL.ai", "imagegen_backend": "fal"}
    monkeypatch.setattr(tools_router, "load_config", lambda: config)
    monkeypatch.setattr(tools_router, "_find_toolset_provider_row", lambda *a: row)

    result = asyncio.run(tools_router.get_toolset_models("image_gen"))

    assert result["current"] == expected


@pytest.mark.parametrize("source", ["offline", "image-only", "chat-only"])
def test_openrouter_pickers_keep_the_transparent_background_model(monkeypatch, source):
    from plugins.image_gen.openrouter import _build_providers

    old, new = "openai/gpt-image-1-mini", "openai/gpt-image-2.5-flare"
    provider = next(p for p in _build_providers() if p.name == "openrouter")
    chat = [{"id": provider.default_model()}, {"id": "vendor/live-image"}] if source == "chat-only" else []
    images = [{"id": old}, {"id": new}] if source == "image-only" else []
    monkeypatch.setattr(provider, "_live_models", lambda: chat)
    monkeypatch.setattr(provider, "_image_api_live_models", lambda: images)
    catalog = {m["id"]: m for m in provider.list_models()}
    config = {"image_gen": {"provider": "openrouter", "model": old}}
    row = {"name": "OpenRouter", "image_gen_plugin_name": "openrouter"}
    monkeypatch.setattr(tools_router, "load_config", lambda: config)
    monkeypatch.setattr(tools_router, "_find_toolset_provider_row", lambda *a: row)
    monkeypatch.setattr(tools_router, "_toolset_model_catalog", lambda *a: (catalog, provider.default_model()))
    monkeypatch.setattr(tools_config, "_prompt_choice", lambda question, rows, default=0: default)

    result = asyncio.run(tools_router.get_toolset_models("image_gen"))
    _pick_model_from_catalog(catalog, provider.default_model(), "image_gen", "image", config)

    assert (result["current"], config["image_gen"]["model"]) == (new, new)
    assert old not in catalog
    if source == "chat-only":
        assert "vendor/live-image" in catalog
        assert catalog[new]["display"] == "OpenAI GPT Image 2.5 Flare"

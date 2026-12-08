"""A saved image model id the vendor renamed keeps its model in every settings surface.

FAL moved GPT Image 2 from ``fal-ai/gpt-image-2`` to ``openai/gpt-image-2``.
Generation already resolves the old saved id to the new one; the CLI picker and
the dashboard/desktop model catalog must do the same, or accepting the picker's
default silently rewrites the user's choice to the catalog default.
"""

import asyncio

from hermes_cli import tools_config
import hermes_cli.web_routers.tools as tools_router
from hermes_cli.tools_config_providers import _pick_model_from_catalog
from tools.image_generation_catalog import DEFAULT_MODEL, FAL_MODELS


def test_cli_picker_default_keeps_a_renamed_saved_model(monkeypatch):
    monkeypatch.setattr(tools_config, "_prompt_choice", lambda question, rows, default=0: default)
    config = {"image_gen": {"provider": "nous", "model": "fal-ai/gpt-image-2"}}

    _pick_model_from_catalog(FAL_MODELS, DEFAULT_MODEL, "image_gen", "image", config)

    assert config["image_gen"]["model"] == "openai/gpt-image-2"


def test_model_catalog_api_reports_the_renamed_model_as_current(monkeypatch):
    config = {"image_gen": {"provider": "nous", "model": "fal-ai/gpt-image-2"}}
    monkeypatch.setattr(tools_router, "load_config", lambda: config)
    monkeypatch.setattr(tools_router, "_find_toolset_provider_row", lambda *a, **k: {"name": "Nous Subscription"})
    monkeypatch.setattr(tools_router, "_resolve_toolset_model_plugin", lambda *a, **k: "fal")
    monkeypatch.setattr(tools_router, "_toolset_model_catalog", lambda *a, **k: (FAL_MODELS, DEFAULT_MODEL))

    result = asyncio.run(tools_router.get_toolset_models("image_gen"))

    assert result["current"] == "openai/gpt-image-2"

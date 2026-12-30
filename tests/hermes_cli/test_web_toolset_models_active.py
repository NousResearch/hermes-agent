"""Regression tests for GET /api/tools/toolsets/{name}/models active-provider scoping."""
from __future__ import annotations

import asyncio
from contextlib import nullcontext
from unittest.mock import patch

from hermes_cli.web_models import ToolsetModelSelect
from hermes_cli.web_routers import tools as tools_router

_OPENAI_CATALOG = {
    "gpt-image-2-low": {"display": "GPT Image 2 (Low)"},
    "gpt-image-2-medium": {"display": "GPT Image 2 (Medium)"},
    "gpt-image-2-high": {"display": "GPT Image 2 (High)"},
}


def _rows(*plugin_names: str) -> list[dict]:
    return [{"name": name.title(), "image_gen_plugin_name": name} for name in plugin_names]


def test_get_toolset_models_returns_current_none_for_inactive_provider():
    rows = [
        {"name": "OpenAI Codex", "image_gen_plugin_name": "openai_codex"},
        {"name": "OpenRouter", "image_gen_plugin_name": "openrouter"},
    ]
    catalogs = {
        "openai_codex": ({"chatgpt-image-2": {"display": "ChatGPT Image 2"}}, "chatgpt-image-2"),
        "openrouter": (
            {
                "openai/gpt-5.4-image-2": {"display": "OpenAI: GPT-5.4 Image 2"},
                "google/gemini-3-pro-image": {"display": "Google: Gemini 3 Pro Image"},
            },
            "openai/gpt-5.4-image-2",
        ),
    }
    config = {"image_gen": {"provider": "openai_codex", "model": "chatgpt-image-2", "use_gateway": False}}

    def fake_find(name, _cfg, provider):
        return next((r for r in rows if r["name"] == provider), rows[0])

    def fake_catalog(_name, plugin, _cfg):
        return catalogs[plugin]

    with (
        patch.object(tools_router, "load_config", return_value=config),
        patch.object(tools_router, "_find_toolset_provider_row", side_effect=fake_find),
        patch.object(tools_router, "_toolset_model_catalog", side_effect=fake_catalog),
    ):
        inactive = asyncio.run(tools_router.get_toolset_models("image_gen", provider="OpenRouter"))
        active = asyncio.run(tools_router.get_toolset_models("image_gen", provider="OpenAI Codex"))

    assert inactive["current"] is None
    assert inactive["default"] == "openai/gpt-5.4-image-2"
    assert active["current"] == "chatgpt-image-2"
    assert active["default"] == "chatgpt-image-2"


def test_get_toolset_models_reports_the_provider_scoped_override_as_current():
    config = {"image_gen": {
        "provider": "openai", "model": "gpt-image-2-medium",
        "openai": {"model": "gpt-image-2-high"}}}
    rows = _rows("openai")

    with (
        patch.object(tools_router, "load_config", return_value=config),
        patch.object(
            tools_router, "_find_toolset_provider_row",
            side_effect=lambda _name, _cfg, _provider: rows[0]),
        patch.object(
            tools_router, "_toolset_model_catalog",
            side_effect=lambda *_args: (_OPENAI_CATALOG, "gpt-image-2-medium")),
    ):
        catalog = asyncio.run(tools_router.get_toolset_models("image_gen"))

    # plugins/image_gen/_common.resolve_static_model reads image_gen.<provider>.model first.
    assert catalog["current"] == "gpt-image-2-high"


def test_select_toolset_model_updates_a_scoped_override_only_when_one_exists():
    with (
        patch.object(tools_router, "save_config"),
        patch.object(tools_router, "config_write_allowed_or_409"),
        patch.object(tools_router, "config_write_scope", lambda _profile: nullcontext()),
        patch.object(
            tools_router, "_find_toolset_provider_row",
            side_effect=lambda _name, _cfg, _provider: _rows("openai")[0]),
        patch.object(
            tools_router, "_toolset_model_catalog",
            side_effect=lambda *_args: (_OPENAI_CATALOG, "gpt-image-2-medium")),
    ):
        scoped = {"provider": "openai", "model": "gpt-image-2-medium",
                  "openai": {"model": "gpt-image-2-medium", "base_url": "http://gw/v1"}}
        unscoped = {"provider": "openai", "model": "gpt-image-2-medium"}
        for config in (scoped, unscoped):
            with patch.object(tools_router, "load_config", return_value={"image_gen": config}):
                asyncio.run(tools_router.select_toolset_model(
                    "image_gen", ToolsetModelSelect(model="gpt-image-2-high")))
            assert config["model"] == "gpt-image-2-high"

        assert scoped["openai"] == {"model": "gpt-image-2-high", "base_url": "http://gw/v1"}
        assert "openai" not in unscoped

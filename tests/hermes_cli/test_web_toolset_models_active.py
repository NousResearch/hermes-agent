"""Regression tests for GET /api/tools/toolsets/{name}/models active-provider scoping."""
from __future__ import annotations

import asyncio
from contextlib import nullcontext
from unittest.mock import patch

import pytest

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


_DEEPINFRA_CATALOG = {
    "vendor/old": {"display": "Vendor Old"},
    "vendor/new": {"display": "Vendor New"},
}


def test_deepinfra_webapp_ignores_foreign_top_level_and_writes_scoped_override():
    config = {"image_gen": {"provider": "deepinfra", "model": "vendor/old"}}
    row = _rows("deepinfra")[0]

    with (
        patch.object(tools_router, "load_config", return_value=config),
        patch.object(tools_router, "save_config"),
        patch.object(tools_router, "config_write_allowed_or_409"),
        patch.object(tools_router, "config_write_scope", lambda _profile: nullcontext()),
        patch.object(
            tools_router, "_find_toolset_provider_row",
            side_effect=lambda _name, _cfg, _provider: row),
        patch.object(
            tools_router, "_toolset_model_catalog",
            side_effect=lambda *_args: (_DEEPINFRA_CATALOG, "vendor/new")),
    ):
        before = asyncio.run(tools_router.get_toolset_models("image_gen"))
        asyncio.run(tools_router.select_toolset_model(
            "image_gen", ToolsetModelSelect(model="vendor/new")))

    # deepinfra ignores image_gen.model at runtime, so GET must not show vendor/old
    # and PUT must create image_gen.deepinfra.model even when not previously opted in.
    assert before["current"] == "vendor/new"
    assert config["image_gen"]["deepinfra"] == {"model": "vendor/new"}


def test_deepinfra_webapp_replaces_malformed_scoped_section_on_write():
    config = {"image_gen": {"provider": "deepinfra", "deepinfra": "bad"}}
    row = _rows("deepinfra")[0]

    with (
        patch.object(tools_router, "load_config", return_value=config),
        patch.object(tools_router, "save_config"),
        patch.object(tools_router, "config_write_allowed_or_409"),
        patch.object(tools_router, "config_write_scope", lambda _profile: nullcontext()),
        patch.object(
            tools_router, "_find_toolset_provider_row",
            side_effect=lambda _name, _cfg, _provider: row),
        patch.object(
            tools_router, "_toolset_model_catalog",
            side_effect=lambda *_args: (_DEEPINFRA_CATALOG, "vendor/old")),
    ):
        asyncio.run(tools_router.select_toolset_model(
            "image_gen", ToolsetModelSelect(model="vendor/new")))

    assert config["image_gen"]["deepinfra"] == {"model": "vendor/new"}


@pytest.mark.parametrize(
    ("top_model", "env_model", "scoped_model", "expected"),
    [
        ("pixverse-v6", "veo3.1", "ltx-2.3", "pixverse-v6"),
        (None, "veo3.1", "ltx-2.3", "veo3.1"),
        (None, "  ", "ltx-2.3", "ltx-2.3"),
        (None, None, "ltx-2.3", "ltx-2.3"),
        (None, "bytedance/seedance-2.0/mini/text-to-video", "ltx-2.3", "seedance-2.0-mini"),
        (None, "not-a-real-family", "ltx-2.3", None),
        ("not-a-real-family", "veo3.1", "ltx-2.3", None),
    ],
    ids=[
        "top_level_wins",
        "env_beats_scoped",
        "blank_env_uses_scoped",
        "unset_env_uses_scoped",
        "env_alias_normalized",
        "invalid_env_does_not_fall_through",
        "invalid_top_does_not_fall_through",
    ],
)
def test_video_gen_fal_pickers_match_real_provider_precedence(
    monkeypatch, tmp_path, top_model, env_model, scoped_model, expected,
):
    import hermes_yaml as yaml
    from hermes_cli import tools_config_providers as tcp
    from plugins.video_gen.fal import FALVideoGenProvider

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("FAL_VIDEO_MODEL", raising=False)
    if env_model is not None:
        monkeypatch.setenv("FAL_VIDEO_MODEL", env_model)
    video_cfg: dict = {"provider": "fal"}
    if top_model is not None:
        video_cfg["model"] = top_model
    if scoped_model is not None:
        video_cfg["fal"] = {"model": scoped_model}
    config = {"video_gen": video_cfg}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")

    provider = FALVideoGenProvider()
    catalog = {m["id"]: m for m in provider.list_models()}
    default = provider.default_model()
    row = {"name": "fal.ai", "video_gen_plugin_name": "fal"}

    with (
        patch.object(tools_router, "load_config", return_value=config),
        patch.object(
            tools_router, "_find_toolset_provider_row",
            side_effect=lambda _name, _cfg, _provider: row),
        patch.object(
            tools_router, "_toolset_model_catalog",
            side_effect=lambda *_args: (catalog, default)),
    ):
        webapp = asyncio.run(tools_router.get_toolset_models("video_gen"))

    assert webapp["current"] == expected

    if expected is not None:
        seen_first: list[str] = []

        def _accept_default(_prompt, rows, default=0):
            seen_first.append(rows[0])
            return default

        monkeypatch.setattr(tcp, "_plugin_video_gen_catalog", lambda _p: (catalog, default))
        monkeypatch.setattr("hermes_cli.tools_config._prompt_choice", _accept_default)
        tcp._configure_gen_model_for_plugin("video_gen", "fal", config)
        assert expected in seen_first[0]
        assert config["video_gen"]["model"] == expected


def test_top_wins_image_plugin_ignores_foreign_top_level_and_uses_scoped_fallback():
    krea_catalog = {
        "krea-2-base": {"display": "Krea 2 Base"},
        "krea-2-large": {"display": "Krea 2 Large"},
    }
    config = {"image_gen": {
        "provider": "krea", "model": "gpt-image-2-high", "krea": {"model": "krea-2-large"}}}
    row = _rows("krea")[0]

    config_top_wins = {"image_gen": {
        "provider": "krea", "model": "krea-2-base", "krea": {"model": "krea-2-large"}}}
    with (
        patch.object(
            tools_router, "_find_toolset_provider_row",
            side_effect=lambda _name, _cfg, _provider: row),
        patch.object(
            tools_router, "_toolset_model_catalog",
            side_effect=lambda *_args: (krea_catalog, "krea-2-base")),
    ):
        with patch.object(tools_router, "load_config", return_value=config):
            fallback = asyncio.run(tools_router.get_toolset_models("image_gen"))
        with patch.object(tools_router, "load_config", return_value=config_top_wins):
            top_wins = asyncio.run(tools_router.get_toolset_models("image_gen"))

    assert fallback["current"] == "krea-2-large"
    assert top_wins["current"] == "krea-2-base"


def test_cli_picker_honors_and_updates_or_syncs_scoped_override(monkeypatch):
    from hermes_cli import tools_config_providers as tcp

    seen_first: dict[str, str] = {}

    def pick_second(plugin_label: str):
        def _choose(_prompt, rows, default=0):
            seen_first[plugin_label] = rows[0]
            return 1
        return _choose

    # openai: scoped pin wins on read and updates in place on write
    openai_cfg = {"image_gen": {
        "provider": "openai", "model": "gpt-image-2-medium",
        "openai": {"model": "gpt-image-2-high", "base_url": "http://gw/v1"}}}
    monkeypatch.setattr(tcp, "_plugin_image_gen_catalog", lambda _p: (_OPENAI_CATALOG, "gpt-image-2-low"))
    monkeypatch.setattr("hermes_cli.tools_config._prompt_choice", pick_second("openai"))
    tcp._configure_gen_model_for_plugin("image_gen", "openai", openai_cfg)
    assert "gpt-image-2-high" in seen_first["openai"]
    assert openai_cfg["image_gen"]["model"] == "gpt-image-2-low"
    assert openai_cfg["image_gen"]["openai"] == {"model": "gpt-image-2-low", "base_url": "http://gw/v1"}

    # openai-codex: hyphenated scoped pin wins on read and updates in place on write
    codex_cfg = {"image_gen": {
        "provider": "openai-codex", "model": "gpt-image-2-low",
        "openai-codex": {"model": "gpt-image-2-high"}}}
    monkeypatch.setattr("hermes_cli.tools_config._prompt_choice", pick_second("openai-codex"))
    tcp._configure_gen_model_for_plugin("image_gen", "openai-codex", codex_cfg)
    assert "gpt-image-2-high" in seen_first["openai-codex"]
    assert codex_cfg["image_gen"]["openai-codex"] == {"model": "gpt-image-2-low"}

    # deepinfra: scoped-only read ignores foreign top-level; write creates scoped entry
    di_cfg = {"image_gen": {"provider": "deepinfra", "model": "vendor/old"}}
    monkeypatch.setattr(tcp, "_plugin_image_gen_catalog", lambda _p: (_DEEPINFRA_CATALOG, "vendor/new"))
    monkeypatch.setattr("hermes_cli.tools_config._prompt_choice", pick_second("deepinfra"))
    tcp._configure_gen_model_for_plugin("image_gen", "deepinfra", di_cfg)
    assert "vendor/new" in seen_first["deepinfra"]
    assert di_cfg["image_gen"]["deepinfra"] == {"model": "vendor/old"}


def test_cli_in_tree_fal_picker_leaves_other_provider_scoped_override_alone(monkeypatch):
    from hermes_cli import tools_config_providers as tcp

    cfg = {"image_gen": {"provider": "fal", "model": "fal-a", "openai": {"model": "gpt-image-2-high"}}}
    fake_backend = {
        "config_key": "image_gen", "display": "FAL",
        "catalog_fn": lambda _cfg: ({"fal-a": {"display": "A"}, "fal-b": {"display": "B"}}, "fal-a"),
    }
    monkeypatch.setitem(tcp.IMAGEGEN_BACKENDS, "fal", fake_backend)
    monkeypatch.setattr("hermes_cli.tools_config._prompt_choice", lambda _p, _r, default=0: 1)

    tcp._configure_imagegen_model("fal", cfg)

    assert cfg["image_gen"]["model"] == "fal-b"
    assert cfg["image_gen"]["openai"] == {"model": "gpt-image-2-high"}

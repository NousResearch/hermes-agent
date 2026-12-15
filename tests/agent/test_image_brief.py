"""Draft-only image brief: intent survives an incompatible backend switch and blocks the paid call."""

from __future__ import annotations

import json

import pytest

from agent import image_brief, image_gen_registry
from agent.image_gen_provider import ImageGenProvider


@pytest.fixture(autouse=True)
def _reset_registry():
    image_gen_registry._reset_for_tests()
    yield
    image_gen_registry._reset_for_tests()


def _provider(name, shapes, calls):
    class _P(ImageGenProvider):
        @property
        def name(self):
            return name

        def capabilities(self):
            return {"modalities": ["text"], "aspect_ratios": shapes}

        def generate(self, prompt, aspect_ratio="landscape", **kwargs):
            calls.append((name, aspect_ratio))
            return {"success": True, "image": "/x.png", "model": "m", "prompt": prompt,
                    "aspect_ratio": aspect_ratio, "provider": name}

        def list_models(self):
            return []

    return _P()


def test_portrait_brief_then_square_only_backend_keeps_intent_and_requires_reconfirm(monkeypatch, tmp_path):
    from hermes_cli import plugins as plugins_module
    from tools import image_generation_tool as ig

    calls: list = []
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(plugins_module, "_ensure_plugins_discovered", lambda **kwargs: None)
    image_gen_registry.register_provider(_provider("wide", {"portrait": "1024x1536", "square": "1024x1024"}, calls))
    image_gen_registry.register_provider(_provider("squareonly", ["square"], calls))
    active = {"name": "wide"}
    monkeypatch.setattr(ig, "_read_configured_image_provider", lambda: active["name"])

    brief: dict = {}
    assert image_brief.set_field(brief, "shape", "portrait") is None
    image_brief.set_field(brief, "starter", "poster")
    image_brief.save_brief(image_brief.confirm(brief, ig.active_image_shapes()))
    assert image_brief.plan(image_brief.load_brief(), ig.active_image_shapes())["target"]["size"] == "1024x1536"

    active["name"] = "squareonly"
    result = image_brief.plan(image_brief.load_brief(), ig.active_image_shapes())
    assert (result["intent"], result["target"]["shape"], result["converted"], result["status"]) == (
        "portrait", "square", True, "needs_reconfirm")
    assert image_brief.load_brief()["shape"] == "portrait"
    refused = json.loads(ig._handle_image_generate({"prompt": "poster", "aspect_ratio": "portrait"}))
    assert "/image brief confirm" in refused["error"] and calls == []

    image_brief.save_brief(image_brief.confirm(image_brief.load_brief(), ig.active_image_shapes()))
    assert json.loads(ig._handle_image_generate({"prompt": "poster", "aspect_ratio": "square"}))["success"] is True
    assert calls == [("squareonly", "square")]


def test_cli_brief_edits_never_generate_and_render_localized(monkeypatch, tmp_path):
    from hermes_cli import cli_commands_session_tools as mod
    from tools import image_generation_tool as ig

    printed: list = []
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(mod, "_cp", lambda line: printed.append(str(line)))
    monkeypatch.setattr(ig, "image_generate_tool", lambda *a, **k: pytest.fail("brief must not generate"))
    host = mod.CLICommandsSessionToolsMixin()
    for args in ("shape portrait", "text SUMMER SALE", "shape hexagon", "confirm"):
        host._handle_image_brief(args)
    assert image_brief.load_brief()["preserve_text"] == "SUMMER SALE"
    assert image_brief.load_brief()["confirmed"]["shape"] == "portrait"
    assert any("hexagon" in line for line in printed)
    assert any("SUMMER SALE" in line for line in printed)


@pytest.mark.parametrize("managed_result", [None, json.dumps({"success": False, "fallback_eligible": True, "error": "x"})])
def test_confirmed_brief_never_falls_back_to_another_backend(monkeypatch, tmp_path, managed_result):
    """Managed route unreachable (falls through to FAL) or Krea refusing (FAL fallback): with a pin, refuse."""
    from hermes_cli import plugins as plugins_module
    from tools import image_generation_tool as ig

    calls: list = []
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(plugins_module, "_ensure_plugins_discovered", lambda **kwargs: None)
    image_gen_registry.register_provider(_provider("managed", ["square"], calls))
    monkeypatch.setattr(ig, "_read_configured_image_provider", lambda: None)
    monkeypatch.setattr(ig, "_managed_model_plugin", lambda: ("managed", "m"))
    monkeypatch.setattr(ig, "_maybe_route_managed_model", lambda *a, **k: managed_result)
    monkeypatch.setattr(ig, "image_generate_tool", lambda *a, **k: calls.append("fal") or "{}")
    monkeypatch.setattr("plugins.image_gen.krea.fallback_to_fal_enabled", lambda: True)

    image_brief.save_brief(image_brief.confirm({"shape": "square"}, ig.active_image_shapes()))
    result = json.loads(ig._handle_image_generate({"prompt": "p", "aspect_ratio": "square"}))
    assert result.get("success") is not True and calls == []

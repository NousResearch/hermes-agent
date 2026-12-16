"""A confirmed image brief pins the route generation actually takes: backend, provider id, model, shape."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from agent import image_brief, image_gen_registry


@pytest.fixture(autouse=True)
def _home(monkeypatch, tmp_path):
    from hermes_cli import plugins as plugins_module

    image_gen_registry._reset_for_tests()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(plugins_module, "_ensure_plugins_discovered", lambda **kwargs: None)
    for var in ("OPENROUTER_IMAGE_MODEL", "FAL_IMAGE_MODEL"):
        monkeypatch.delenv(var, raising=False)
    yield tmp_path
    image_gen_registry._reset_for_tests()


def _image_gen_config(tmp_path, **section):
    (tmp_path / "config.yaml").write_text(json.dumps({"image_gen": section}), encoding="utf-8")  # JSON is YAML


def test_managed_fal_model_pins_fal_and_generates(monkeypatch, _home):
    """``provider: nous`` + a FAL catalog model runs on FAL; the brief must confirm FAL, not the Portal."""
    from plugins.image_gen.openrouter import _build_providers
    from tools import image_generation_tool as ig

    for provider in _build_providers():  # the Portal plugin is registered, as in a real install
        image_gen_registry.register_provider(provider)
    _image_gen_config(_home, provider="nous", model="fal-ai/flux-2/klein/9b")
    fal_calls: list = []
    monkeypatch.setattr(ig, "image_generate_tool",
                        lambda prompt, aspect, **kw: fal_calls.append((aspect, kw.get("fal_model")))
                        or json.dumps({"success": True, "image": "https://x/i.png"}))

    caps = ig.active_image_shapes()
    assert (caps["provider"], caps["provider_id"]) == (ig.FAL_PROVIDER_LABEL, "fal")
    image_brief.save_brief(image_brief.confirm({"shape": "square"}, caps))

    result = json.loads(ig._handle_image_generate({"prompt": "p", "aspect_ratio": "landscape"}))
    assert result["success"] is True, result
    # Confirmed shape wins over the per-call aspect ratio; the exact confirmed FAL model runs.
    assert fal_calls == [("square", "fal-ai/flux-2/klein/9b")]
    image_brief.save_brief(image_brief.confirm({"shape": "portrait"}, caps))
    assert json.loads(ig._handle_image_generate({"prompt": "p"}))["success"]
    assert fal_calls[-1][0] == "portrait"
    # Klein edits infer size from the source and cannot honor the confirmed dimensions.
    for source in ({"image_url": "https://example.org/input.png"},
                   {"reference_image_urls": ["https://example.org/input.png"]}):
        refused = json.loads(ig._handle_image_generate({"prompt": "p", **source}))
        assert "confirmed size" in refused.get("error", ""), refused
    assert len(fal_calls) == 2


def test_openrouter_env_and_nested_model_are_pinned_and_passed_exactly(monkeypatch, _home):
    """The effective OpenRouter model (env > nested config > default chain) is what the brief confirms;
    changing it needs a reconfirm, and a pinned call never walks the default fallback chain."""
    import plugins.image_gen.openrouter as orp
    from tools import image_generation_tool as ig

    provider = next(p for p in orp._build_providers() if p.name == "openrouter")
    image_gen_registry.register_provider(provider)
    monkeypatch.setattr(provider, "_credentials", lambda: ("k", "https://or.invalid/api/v1"))
    monkeypatch.setattr(orp, "_select_surface", lambda *a, **k: "chat")
    posted: list = []

    def _post(url, *, payload, **kw):  # zero paid calls: every attempt "times out" (chain-retryable)
        posted.append((payload["model"], payload["image_config"]["aspect_ratio"]))
        return None, SimpleNamespace(kind="timeout", error="timed out", error_type="timeout",
                                     status=None, message="timed out")
    monkeypatch.setattr(orp, "post_json", _post)

    _image_gen_config(_home, provider="openrouter")
    assert ig.active_image_shapes()["model"] == orp.DEFAULT_MODEL
    _image_gen_config(_home, provider="openrouter", openrouter={"model": "nested/model"})
    assert ig.active_image_shapes()["model"] == "nested/model"
    monkeypatch.setenv("OPENROUTER_IMAGE_MODEL", "env/model")
    caps = ig.active_image_shapes()
    assert (caps["provider_id"], caps["model"]) == ("openrouter", "env/model")
    image_brief.save_brief(image_brief.confirm({"shape": "portrait"}, caps))

    monkeypatch.setenv("OPENROUTER_IMAGE_MODEL", "other/model")
    refused = json.loads(ig._handle_image_generate({"prompt": "p"}))
    assert "/image brief confirm" in refused["error"] and posted == []

    # Back on the confirmed model but with the bare default chain: still exactly one model, no fallback.
    monkeypatch.delenv("OPENROUTER_IMAGE_MODEL")
    _image_gen_config(_home, provider="openrouter")
    image_brief.save_brief(image_brief.confirm({"shape": "portrait"}, ig.active_image_shapes()))
    ig._handle_image_generate({"prompt": "p", "aspect_ratio": "landscape"})
    assert posted == [(orp.DEFAULT_MODEL, "9:16")]

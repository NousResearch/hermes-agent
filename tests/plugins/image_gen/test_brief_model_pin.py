"""A confirmed image brief pins the model the bundled providers submit, even when config changes
between the dispatcher's brief check and the provider call. Every provider request is intercepted
at its SDK/HTTP seam: nothing leaves the process."""

from __future__ import annotations

import base64
import importlib
import json
from types import SimpleNamespace

import pytest

from agent import image_brief, image_gen_registry

_PNG = base64.b64encode(bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4"
    "890000000d49444154789c6300010000000500010d0a2db40000000049454e44ae426082")).decode()


@pytest.fixture(autouse=True)
def _home(monkeypatch, tmp_path):
    from hermes_cli import plugins as plugins_module

    image_gen_registry._reset_for_tests()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(plugins_module, "_ensure_plugins_discovered", lambda **kwargs: None)
    for var in ("OPENAI_IMAGE_MODEL", "DEEPINFRA_IMAGE_MODEL", "XAI_IMAGE_MODEL"):
        monkeypatch.delenv(var, raising=False)
    yield tmp_path
    image_gen_registry._reset_for_tests()


def _config(home, provider: str, model: str) -> None:
    section = {"provider": provider, provider: {"model": model}}
    (home / "config.yaml").write_text(json.dumps({"image_gen": section}), encoding="utf-8")  # JSON is YAML


def _openai(monkeypatch, sent):
    plugin = importlib.import_module("plugins.image_gen.openai")
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setattr(plugin, "import_openai", lambda *a: (SimpleNamespace(), None))
    images = SimpleNamespace(generate=lambda **req: sent.append(f"{req['model']}/{req.get('quality')}")
                             or SimpleNamespace(data=[SimpleNamespace(b64_json=_PNG, url=None)], usage=None))
    monkeypatch.setattr(plugin, "_build_client", lambda *a, **k: SimpleNamespace(images=images))
    return plugin.OpenAIImageGenProvider(), {  # model id -> what reaches the wire
        "gpt-image-2.5-flare-high": "gpt-image-2.5-flare/high", "gpt-image-2.5-sunburst-low": "gpt-image-2.5-sunburst/low"}


def _codex(monkeypatch, sent):
    plugin = importlib.import_module("plugins.image_gen.openai-codex")
    monkeypatch.setattr(plugin, "_read_codex_credential", lambda: ("tok", "https://codex.invalid"))
    monkeypatch.setattr(plugin, "_httpx_available", lambda: True)
    monkeypatch.setattr(plugin, "_post_image_request", lambda token, **kw: sent.append(kw["quality"])
                        or {"data": [{"b64_json": _PNG}]})
    return plugin.OpenAICodexImageGenProvider(), {"gpt-image-2-high": "high", "gpt-image-2-low": "low"}


def _deepinfra(monkeypatch, sent):
    plugin = importlib.import_module("plugins.image_gen.deepinfra")
    monkeypatch.setenv("DEEPINFRA_API_KEY", "k")
    monkeypatch.setattr(plugin, "_live_models", list)
    images = SimpleNamespace(generate=lambda **req: sent.append(req["model"])
                             or SimpleNamespace(data=[SimpleNamespace(b64_json=_PNG, url=None)]))
    fake_openai = SimpleNamespace(OpenAI=lambda **kw: SimpleNamespace(images=images))
    monkeypatch.setattr(plugin, "import_openai", lambda *a: (fake_openai, None))
    return plugin.DeepInfraImageGenProvider(), {"bfl/one": "bfl/one", "bfl/two": "bfl/two"}


@pytest.mark.parametrize("rig", [_openai, _codex, _deepinfra], ids=["openai", "openai-codex", "deepinfra"])
@pytest.mark.parametrize("clear_after_check", [False, True])
def test_config_change_after_the_brief_check_cannot_move_the_render(monkeypatch, _home, rig, clear_after_check):
    """Confirmed for model A, config flips to B between the dispatcher's check and the provider call:
    A is what gets submitted. Without a brief the same config change renders B (unpinned untouched),
    and a direct caller naming a model the brief does not pin keeps the provider's own resolution."""
    from tools import image_generation_tool as ig

    sent: list = []
    provider, wire = rig(monkeypatch, sent)
    model_a, model_b = wire
    image_gen_registry.register_provider(provider)
    _config(_home, provider.name, model_a)
    caps = ig.active_image_shapes()
    assert (caps["provider_id"], caps["model"]) == (provider.name, model_a)
    image_brief.save_brief(image_brief.confirm({}, caps))

    real_decision = image_brief.generation_decision

    def _decision_then_config_edit(read_caps):
        decided = real_decision(read_caps)
        _config(_home, provider.name, model_b)  # a concurrent `hermes tools` / dashboard edit
        if clear_after_check:
            image_brief.clear_brief()  # a second window clears the brief while the checked request is in flight
        return decided

    monkeypatch.setattr(image_brief, "generation_decision", _decision_then_config_edit)
    result = json.loads(ig._handle_image_generate({"prompt": "p"}))
    assert result.get("success") is True, result
    assert sent == [wire[model_a]]

    # A caller outside the brief gate (pet sprites) asking another model: config resolution, as before.
    assert provider.generate("p", model="not-the-pinned-model")["success"] is True
    assert sent[-1] == wire[model_b]

    # Unpinned control: no brief, so the edited config is simply what runs.
    image_brief.clear_brief()
    monkeypatch.setattr(image_brief, "generation_decision", real_decision)
    assert json.loads(ig._handle_image_generate({"prompt": "p"})).get("success") is True
    assert sent == [wire[model_a], wire[model_b], wire[model_b]]


def test_xai_edit_under_a_brief_refuses_instead_of_billing_the_fallback_model(monkeypatch, _home):
    """xAI swaps a text-only model for its edit baseline on image edits; under a confirmed brief that
    would bill a model nobody confirmed, so the provider refuses before posting. Unpinned edits keep
    the swap."""
    from tools import image_generation_tool as ig

    plugin = importlib.import_module("plugins.image_gen.xai")
    posted: list = []
    monkeypatch.setattr(plugin, "resolve_xai_http_credentials", lambda: {"api_key": "k", "provider": "xai"})
    monkeypatch.setattr(plugin, "_live_models", dict)
    monkeypatch.setattr(plugin, "post_json", lambda url, *, payload, **kw: posted.append(payload["model"])
                        or (None, SimpleNamespace(kind="timeout", error="timed out", error_type="timeout",
                                                  status=None, message="timed out")))
    image_gen_registry.register_provider(plugin.XAIImageGenProvider())
    _config(_home, "xai", "grok-imagine-image")
    image_brief.save_brief(image_brief.confirm({}, ig.active_image_shapes()))
    edit = {"prompt": "p", "image_url": "data:image/png;base64," + _PNG}

    refused = json.loads(ig._handle_image_generate(edit))
    assert "cannot edit images" in refused.get("error", "") and posted == [], refused

    image_brief.clear_brief()
    ig._handle_image_generate(edit)
    assert posted == [plugin._EDIT_FALLBACK_MODEL]


def _edit_source(home) -> str:
    path = home / "src.png"
    path.write_bytes(base64.b64decode(_PNG))
    return str(path)


def test_pinned_edit_submits_the_checked_model_and_honours_the_brief(monkeypatch, _home):
    """A pinned-correction edit runs the route it checked: a config edit landing after that check
    cannot move the submitted model, and a brief left unconfirmed or confirmed elsewhere refuses."""
    from tools import image_generation_tool as ig

    sent: list = []
    provider, wire = _openai(monkeypatch, sent)
    plugin = importlib.import_module("plugins.image_gen.openai")
    images = SimpleNamespace(edit=lambda **req: sent.append(f"{req['model']}/{req.get('quality')}")
                             or SimpleNamespace(data=[SimpleNamespace(b64_json=_PNG, url=None)], usage=None))
    single_send: list = []
    monkeypatch.setattr(plugin, "_build_client", lambda *a, **k: single_send.append(k.get("single_send"))
                        or SimpleNamespace(images=images))
    model_a, model_b = wire
    image_gen_registry.register_provider(provider)
    _config(_home, "openai", model_a)
    target = ig.pinned_edit_target()
    assert target["supports_edit"] and target["target"]["model"] == model_a
    real_route = ig._resolve_image_route

    def _route_then_config_edit():
        route = real_route()
        _config(_home, "openai", model_b)  # a concurrent `hermes tools` / dashboard edit
        return route

    monkeypatch.setattr(ig, "_resolve_image_route", _route_then_config_edit)
    result = ig.run_confirmed_edit(target["target"], "p", _edit_source(_home), "square")
    assert result.get("success") is True and sent == [wire[model_a]], result
    assert single_send == [True]  # the confirmed upload is sent once, unretried and unredirected
    monkeypatch.setattr(ig, "_resolve_image_route", real_route)

    # Brief confirmed for model A while the active route (and the shown target) is now model B.
    image_brief.save_brief(image_brief.confirm({}, {**ig.active_image_shapes(), "model": model_a}))
    now = ig.pinned_edit_target()["target"]
    assert ig.run_confirmed_edit(now, "p", _edit_source(_home), "square")["error_type"] == "brief_blocked"
    image_brief.save_brief({"shape": "square", "edited": True})  # edited after confirming, not reconfirmed
    assert ig.run_confirmed_edit(now, "p", _edit_source(_home), "square")["error_type"] == "brief_blocked"
    assert sent == [wire[model_a]]


def test_pinned_edit_never_swaps_in_another_model(monkeypatch, _home):
    """xAI's edit-model swap and an unknown FAL model's default fallback both refuse up front."""
    from tools import image_generation_tool as ig

    plugin = importlib.import_module("plugins.image_gen.xai")
    posted: list = []
    monkeypatch.setattr(plugin, "resolve_xai_http_credentials", lambda: {"api_key": "k", "provider": "xai"})
    monkeypatch.setattr(plugin, "_live_models", dict)
    monkeypatch.setattr(plugin, "post_json", lambda url, *, payload, **kw: posted.append(payload["model"]))
    image_gen_registry.register_provider(plugin.XAIImageGenProvider())
    _config(_home, "xai", "grok-imagine-image")
    target = ig.pinned_edit_target()["target"]
    refused = ig.run_confirmed_edit(target, "p", _edit_source(_home), "square")
    assert "cannot edit images" in refused.get("error", "") and posted == [], refused

    (_home / "config.yaml").write_text(json.dumps({"image_gen": {"model": "not-a-fal-model"}}), encoding="utf-8")
    state = ig.pinned_edit_target()
    assert (state["target"]["provider_id"], state["supports_edit"], state["reason"]) == ("fal", False, "edit_unsupported")
    assert ig.run_confirmed_edit(state["target"], "p", _edit_source(_home), "square")["error_type"] == "stale_target"

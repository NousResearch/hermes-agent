"""Draft-only image brief: intent survives an incompatible backend switch and blocks the paid call."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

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
    for args in ("shape portrait", 'text "SUMMER SALE"', 'shape "hexagon"', "confirm"):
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


@pytest.mark.parametrize(("args", "field", "expected"), [
    ('text "SUMMER SALE"', "preserve_text", "SUMMER SALE"),
    ("shape 'portrait'", "shape", "portrait"),
    ('text Joe\'s "Best" Deli', "preserve_text", 'Joe\'s "Best" Deli'),
    ('text "A" and "B"', "preserve_text", '"A" and "B"'),
    ("text 'Don't stop'", "preserve_text", "Don't stop"),
    ('ref "C:\\Users\\me\\new folder\\ref.png"', "reference", "C:\\Users\\me\\new folder\\ref.png"),
    ("ref C:\\Users\\me\\ref.png", "reference", "C:\\Users\\me\\ref.png"),
])
def test_cli_strips_only_outer_quotes(monkeypatch, tmp_path, args, field, expected):
    from hermes_cli import cli_commands_session_tools as mod

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(mod, "_cp", lambda line: None)
    mod.CLICommandsSessionToolsMixin()._handle_image_brief(args)
    assert image_brief.load_brief()[field] == expected


def test_provider_id_is_compared_when_present_and_old_pins_reconfirm():
    caps = {"provider": "Krea", "model": "m", "shapes": {"square": "1024x1024"}}
    legacy = image_brief.confirm({"shape": "square"}, caps)
    assert "provider_id" not in legacy["confirmed"] and image_brief.plan(legacy, caps)["status"] == "confirmed"
    with_id = dict(caps, provider_id="krea")
    assert image_brief.plan(legacy, with_id)["reason"] == "backend_changed"
    pinned = image_brief.confirm({"shape": "square"}, with_id)
    assert image_brief.plan(pinned, dict(with_id, provider="Krea (renamed)"))["status"] == "confirmed"
    assert image_brief.plan(pinned, dict(with_id, provider_id="other"))["reason"] == "backend_changed"


_WORKER = """
import sys
from agent import image_brief
for _ in range(int(sys.argv[1])):
    with image_brief.editing() as brief:
        brief["n"] = str(int(brief.get("n") or 0) + 1)
        brief["preserve_text"] = sys.argv[2] * 4000  # a large body widens any torn-write window
"""


def test_separate_processes_never_lose_or_tear_a_save(tmp_path):
    """Several CLI/server processes editing one profile's brief: every update lands, the file is
    always a whole brief, and no shared temp file is left behind."""
    repo = Path(__file__).resolve().parents[2]
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "HERMES_HOME")}
    env.update(HERMES_HOME=str(tmp_path), PYTHONPATH=str(repo))
    workers = [subprocess.Popen([sys.executable, "-c", _WORKER, "25", marker], cwd=repo, env=env,
                                stdin=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, encoding="utf-8")
               for marker in "abcdef"]
    errors = [w.communicate(timeout=120)[1] for w in workers]
    assert [w.returncode for w in workers] == [0] * 6, errors
    final = json.loads((tmp_path / "image_brief.json").read_text(encoding="utf-8-sig"))
    assert final["n"] == "150" and len(set(final["preserve_text"])) == 1
    assert sorted(p.name for p in tmp_path.iterdir() if "image_brief" in p.name) == [
        "image_brief.json", "image_brief.json.lock"]


@pytest.mark.parametrize("damage", ["{not json", "[]", '{"confirmed": "yes"}',
                                    '{"confirmed": null}', '{"confirmed": {}}', '{"confirmed": {"provider": "p"}}'])
def test_damaged_brief_blocks_generation_until_cleared(monkeypatch, tmp_path, damage):
    from hermes_cli import cli_commands_session_tools as mod
    from tools import image_generation_tool as ig

    printed: list = []
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(mod, "_cp", lambda line: printed.append(str(line)))
    monkeypatch.setattr(ig, "image_generate_tool", lambda *a, **k: pytest.fail("damaged brief must block"))
    monkeypatch.setattr(ig, "_resolve_image_route", lambda: pytest.fail("route lookup before brief validation"))
    (tmp_path / "image_brief.json").write_text(damage, encoding="utf-8")
    with pytest.raises(image_brief.BriefUnreadable):
        image_brief.load_brief()

    refused = json.loads(ig._handle_image_generate({"prompt": "p", "aspect_ratio": "square"}))
    assert "/image brief clear" in refused["error"]
    host = mod.CLICommandsSessionToolsMixin()
    host._handle_image_brief("shape portrait")  # an edit never overwrites a damaged brief
    assert (tmp_path / "image_brief.json").read_text(encoding="utf-8-sig") == damage
    assert "/image brief clear" in printed[-1]
    host._handle_image_brief("clear")
    assert not (tmp_path / "image_brief.json").exists()
    assert image_brief.generation_block(lambda: pytest.fail("no brief, no caps read")) is None

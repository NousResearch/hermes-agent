"""``/api/image-brief``: Desktop edits a profile's draft-only brief; nothing it does generates.

Profile ``b`` has a square-only synthetic image backend installed as a real plugin (it logs every
``generate()`` call); the launch profile has none. Edits, reads and confirms stay in ``b``,
confirm refuses a stale displayed target, and an edit after confirming closes ``b``'s tool guard.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fastapi.testclient import TestClient

import hermes_cli.plugins as plugins_mod
from agent import image_gen_registry
from hermes_cli import web_server
from hermes_cli.plugins import PluginManager

PLUGIN = """
import json
from agent.image_gen_provider import ImageGenProvider
from hermes_constants import get_hermes_home

class SquareOnly(ImageGenProvider):
    name = "w33fixture"
    display_name = "W33 square-only fixture"
    def is_available(self): return True
    def list_models(self): return [{"id": "square-1", "display": "square-1"}]
    def default_model(self): return "square-1"
    def capabilities(self): return {"modalities": ["text"], "aspect_ratios": {"square": "1024x1024"}}
    def generate(self, prompt, aspect_ratio="square", **kwargs):
        with (get_hermes_home() / "generate_calls.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"prompt": prompt}) + "\\n")
        return {"success": True, "image": "/x.png", "model": "square-1", "prompt": prompt,
                "aspect_ratio": aspect_ratio, "provider": "w33fixture"}

def register(ctx):
    ctx.register_image_gen_provider(SquareOnly())
"""


@pytest.fixture
def homes(tmp_path, monkeypatch):
    home_a = tmp_path / ".hermes"
    home_b = home_a / "profiles" / "b"
    plugin = home_b / "plugins" / "w33fixture"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text("name: w33fixture\nversion: 0.0.1\nkind: backend\ndescription: fixture\n",
                                       encoding="utf-8")
    (plugin / "__init__.py").write_text(PLUGIN, encoding="utf-8")
    (home_a / "config.yaml").write_text("{}\n", encoding="utf-8")
    (home_b / "config.yaml").write_text(json.dumps(
        {"image_gen": {"provider": "w33fixture"}, "plugins": {"enabled": ["w33fixture"]}}), encoding="utf-8")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home_a))
    monkeypatch.setattr(plugins_mod, "get_bundled_plugins_dir", lambda: tmp_path / "empty-bundled")
    monkeypatch.setattr(PluginManager, "_scan_entry_points", lambda self: [])
    monkeypatch.setattr(web_server.app.state, "auth_required", False, raising=False)
    plugins_mod._reset_plugin_managers_for_tests()
    image_gen_registry._reset_for_tests()
    yield home_a, home_b
    plugins_mod._reset_plugin_managers_for_tests()
    image_gen_registry._reset_for_tests()


def test_literal_current_is_not_the_launch_profile(homes):
    home, other = homes
    named = other.rename(other.parent / "current")
    client = TestClient(web_server.app)
    client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    path = "/api/image-brief?profile=current"
    state = client.patch(path, json={"shape": "portrait"}).json()
    assert (named / "image_brief.json").is_file() and not (home / "image_brief.json").exists()
    assert client.get(path).json()["brief"] == state["brief"]
    response = client.post("/api/image-brief/confirm?profile=current",
                           json={"brief": state["brief"], "target": state["plan"]["target"]})
    assert response.json()["plan"]["status"] == "confirmed"
    assert client.delete(path).status_code == 200
    assert not (named / "image_brief.json").exists()
    assert client.patch("/api/image-brief?profile=b", json={"shape": "square"}).status_code == 404
    assert not (home / "image_brief.json").exists()


def test_desktop_brief_edits_and_confirm_are_profile_scoped_and_never_generate(homes):
    from hermes_cli.web_server_profiles import _profile_scope
    from tools import image_generation_tool as ig

    home_a, home_b = homes
    client = TestClient(web_server.app, raise_server_exceptions=False)
    client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    assert TestClient(web_server.app).get("/api/image-brief?profile=b").status_code == 401

    state = client.patch("/api/image-brief?profile=b", json={"shape": "portrait", "preserve_text": "SUMMER SALE"}).json()
    assert state["backend"]["shapes"] == {"square": "1024x1024"}
    assert (state["plan"]["intent"], state["plan"]["target"]["shape"], state["plan"]["converted"],
            state["plan"]["status"]) == ("portrait", "square", True, "draft")
    assert client.patch("/api/image-brief?profile=b", json={"shape": "hexagon"}).json()["detail"]["code"] == "invalid_shape"
    assert not (home_a / "image_brief.json").exists()

    stale = dict(state["plan"]["target"], shape="portrait")
    refused = client.post("/api/image-brief/confirm?profile=b", json={"brief": state["brief"], "target": stale})
    assert refused.status_code == 409 and refused.json()["detail"]["state"]["plan"]["status"] == "draft"
    confirmed = client.post("/api/image-brief/confirm?profile=b",
                            json={"brief": state["brief"], "target": state["plan"]["target"]}).json()
    assert confirmed["plan"]["status"] == "confirmed" and confirmed["confirmed"]["size"] == "1024x1024"

    edited = client.patch("/api/image-brief?profile=b", json={"preserve_text": "WINTER SALE"}).json()
    assert (edited["plan"]["status"], edited["plan"]["reason"], edited["confirmed"]) == ("needs_reconfirm", "edited", None)
    with _profile_scope("b"):
        result = json.loads(ig._handle_image_generate({"prompt": "poster", "aspect_ratio": "square"}))
    assert "/image brief confirm" in result["error"]
    assert not (home_b / "generate_calls.jsonl").exists()

    assert client.delete("/api/image-brief?profile=b").json()["exists"] is False
    with _profile_scope("b"):
        assert json.loads(ig._handle_image_generate({"prompt": "poster", "aspect_ratio": "square"}))["success"] is True
    assert len((home_b / "generate_calls.jsonl").read_text(encoding="utf-8-sig").splitlines()) == 1


def test_damaged_brief_answers_unreadable_but_delete_clears_it(homes):
    _home_a, home_b = homes
    client = TestClient(web_server.app, raise_server_exceptions=False)
    client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    (home_b / "image_brief.json").write_text("{torn", encoding="utf-8")
    for method, url, body in (("GET", "", None), ("PATCH", "", {"shape": "square"}),
                              ("POST", "/confirm", {"brief": {}, "target": {"provider": "", "model": "",
                                                                             "shape": "", "size": ""}})):
        response = client.request(method, f"/api/image-brief{url}?profile=b", json=body)
        assert (response.status_code, response.json()["detail"]["code"]) == (409, "brief_unreadable"), method
    assert (home_b / "image_brief.json").read_text(encoding="utf-8-sig") == "{torn"
    assert client.delete("/api/image-brief?profile=b").json()["exists"] is False
    assert not (home_b / "image_brief.json").exists()

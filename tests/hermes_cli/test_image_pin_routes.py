"""``/api/image-pins``: a confirmed pinned edit runs once, only on the shown backend and source.

Profile ``b`` has a real (synthetic) plugin with an edit-capable and a text-only image backend;
each logs every ``generate()`` call. Drift in the source bytes or the backend refuses before any
call, and a text-only backend is refused instead of regenerating from text.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import hermes_cli.plugins as plugins_mod
from agent import image_gen_registry
from hermes_cli import web_server
from hermes_cli.plugins import PluginManager
from tools.image_generation_tool import run_confirmed_edit

PLUGIN = """
import hashlib, json
from pathlib import Path
from agent.image_gen_provider import ImageGenProvider, success_response
from hermes_constants import get_hermes_home

class _Logged(ImageGenProvider):
    def is_available(self): return True
    def list_models(self): return [{"id": self.model, "display": self.model}]
    def default_model(self): return self.model
    def generate(self, prompt, aspect_ratio="square", **kwargs):
        with (get_hermes_home() / "generate_calls.jsonl").open("a", encoding="utf-8") as fh:
            src = kwargs.get("image_url")
            fh.write(json.dumps({"provider": self.name, "prompt": prompt, "aspect_ratio": aspect_ratio,
                                 "image_url": src, "model": kwargs.get("model"),
                                 "sha256": hashlib.sha256(Path(src).read_bytes()).hexdigest() if src else None,
                                 "mode": oct(Path(src).stat().st_mode & 0o777) if src else None}) + "\\n")
        return success_response(image="/edited.png", model=self.model, prompt=prompt, aspect_ratio=aspect_ratio,
                                provider=self.name, modality="image" if kwargs.get("image_url") else "text")

class Editor(_Logged):
    name, display_name, model = "w30edit", "W30 edit fixture", "edit-1"
    def capabilities(self): return {"modalities": ["text", "image"], "max_reference_images": 1}

class TextOnly(_Logged):
    name, display_name, model = "w30text", "W30 text-only fixture", "text-1"

def register(ctx):
    ctx.register_image_gen_provider(Editor())
    ctx.register_image_gen_provider(TextOnly())
"""


def _config(home: Path, provider: str) -> None:
    (home / "config.yaml").write_text(json.dumps(
        {"image_gen": {"provider": provider}, "plugins": {"enabled": ["w30fixture"]}}), encoding="utf-8")


@pytest.fixture
def homes(tmp_path, monkeypatch):
    home_a = tmp_path / ".hermes"
    home_b = home_a / "profiles" / "b"
    plugin = home_b / "plugins" / "w30fixture"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text("name: w30fixture\nversion: 0.0.1\nkind: backend\ndescription: fixture\n",
                                       encoding="utf-8")
    (plugin / "__init__.py").write_text(PLUGIN, encoding="utf-8")
    (home_a / "config.yaml").write_text("{}\n", encoding="utf-8")
    _config(home_b, "w30edit")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home_a))
    monkeypatch.delenv("FAL_KEY", raising=False)
    monkeypatch.setattr(plugins_mod, "get_bundled_plugins_dir", lambda: tmp_path / "empty-bundled")
    monkeypatch.setattr(PluginManager, "_scan_entry_points", lambda self: [])
    monkeypatch.setattr(web_server.app.state, "auth_required", False, raising=False)
    plugins_mod._reset_plugin_managers_for_tests()
    image_gen_registry._reset_for_tests()
    image = home_b / "cache" / "generated" / "images" / "shot.png"
    image.parent.mkdir(parents=True)
    buf = io.BytesIO()
    Image.new("RGB", (64, 32), "white").save(buf, format="PNG")
    image.write_bytes(buf.getvalue())
    yield home_b, image
    plugins_mod._reset_plugin_managers_for_tests()
    image_gen_registry._reset_for_tests()


def _client() -> TestClient:
    client = TestClient(web_server.app, raise_server_exceptions=False)
    client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    return client


def _calls(home: Path) -> list[dict]:
    log = home / "generate_calls.jsonl"
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []


def test_confirmed_pin_edit_runs_once_on_shown_backend_and_unchanged_source(homes):
    home_b, image = homes
    client = _client()
    assert TestClient(web_server.app).get("/api/image-pins/target?profile=b").status_code == 401
    shown = client.get("/api/image-pins/target?profile=b").json()
    assert shown["supports_edit"] is True and shown["target"] == {
        "provider_id": "w30edit", "provider": "W30 edit fixture", "model": "edit-1"}
    digest = hashlib.sha256(image.read_bytes()).hexdigest()
    body = {"confirmed": True, "target": shown["target"], "source": {"path": str(image), "sha256": digest},
            "pins": [{"x": 0.25, "y": 0.5, "note": "make the cup red"}, {"x": 1.0, "y": 0.0, "note": "remove logo"}]}

    refusals = [
        (dict(body, confirmed=False), 400, "not_confirmed"),
        (dict(body, source={"path": str(image), "sha256": "0" * 64}), 409, "source_changed"),
        (dict(body, target=dict(shown["target"], model="edit-2")), 409, "stale_target"),
    ]
    for payload, status, code in refusals:
        response = client.post("/api/image-pins/edit?profile=b", json=payload)
        assert (response.status_code, response.json()["detail"]["code"]) == (status, code)
    assert client.post("/api/image-pins/edit?profile=b",
                       json=dict(body, pins=[{"x": 1.2, "y": 0.5, "note": "x"}])).status_code == 422
    assert _calls(home_b) == []

    done = client.post("/api/image-pins/edit?profile=b", json=body)
    assert done.status_code == 200, done.text
    out = done.json()
    assert (out["image"], out["approximate"], out["result"]["modality"]) == ("/edited.png", True, "image")
    [call] = _calls(home_b)
    # The provider got a private 0600 snapshot of exactly the confirmed bytes, pinned to the shown model.
    assert (call["provider"], call["model"], call["aspect_ratio"]) == ("w30edit", "edit-1", "landscape")
    assert (call["sha256"], call["mode"]) == (digest, "0o600")
    assert call["image_url"] != str(image) and not Path(call["image_url"]).exists()
    assert "25% across, 50% down): make the cup red" in call["prompt"]
    assert "100% across, 0% down): remove logo" in call["prompt"]

    image.write_bytes(image.read_bytes() + b"\0")  # source changed after the pins were placed
    assert client.post("/api/image-pins/edit?profile=b", json=body).json()["detail"]["code"] == "source_changed"
    assert len(_calls(home_b)) == 1


def test_text_only_backend_is_refused_without_switching_or_regenerating(homes, monkeypatch):
    home_b, image = homes
    client = _client()
    shown = client.get("/api/image-pins/target?profile=b").json()
    body = {"confirmed": True, "target": shown["target"],
            "source": {"path": str(image), "sha256": hashlib.sha256(image.read_bytes()).hexdigest()},
            "pins": [{"x": 0.5, "y": 0.5, "note": "brighter sky"}]}
    _config(home_b, "w30text")

    stale = client.post("/api/image-pins/edit?profile=b", json=body)
    assert stale.status_code == 409 and stale.json()["detail"]["code"] == "stale_target"
    now = client.get("/api/image-pins/target?profile=b").json()
    assert (now["supports_edit"], now["reason"], now["target"]["provider_id"]) == (False, "edit_unsupported", "w30text")
    refused = client.post("/api/image-pins/edit?profile=b", json=dict(body, target=now["target"]))
    assert (refused.status_code, refused.json()["detail"]["code"]) == (409, "edit_unsupported")
    # A backend switch landing between the route's check and dispatch also refuses, in-scope.
    monkeypatch.setenv("HERMES_HOME", str(home_b))
    assert run_confirmed_edit(shown["target"], "p", str(image), "square")["error_type"] == "stale_target"
    assert _calls(home_b) == []


def test_sources_outside_the_profiles_image_roots_are_refused(homes, tmp_path):
    home_b, image = homes
    client = _client()
    shown = client.get("/api/image-pins/target?profile=b").json()
    data = image.read_bytes()
    outside = tmp_path / "outside.png"
    outside.write_bytes(data)
    nested = image.parent / "sub" / "nested.png"
    nested.parent.mkdir()
    nested.write_bytes(data)
    escape = image.parent / "escape.png"
    escape.symlink_to(outside)
    other_profile = tmp_path / ".hermes" / "cache" / "generated" / "images" / "a.png"
    other_profile.parent.mkdir(parents=True)
    other_profile.write_bytes(data)
    cached = home_b / "cache" / "images" / "paste.png"
    cached.parent.mkdir(parents=True)
    cached.write_bytes(data)

    def post(path, profile="b"):
        body = {"confirmed": True, "target": shown["target"], "pins": [{"x": 0.5, "y": 0.5, "note": "n"}],
                "source": {"path": str(path), "sha256": hashlib.sha256(data).hexdigest()}}
        response = client.post(f"/api/image-pins/edit?profile={profile}", json=body)
        return response.status_code, response.json().get("detail", {}).get("code")

    for path in (outside, nested, escape, other_profile, image.parent / "sub" / ".." / ".." / "shot.png", "shot.png"):
        assert post(path) == (403, "source_not_allowed"), path
    assert post(image, profile="default") == (403, "source_not_allowed")  # b's image under another profile
    assert _calls(home_b) == []
    assert post(image.parent / "missing.png") == (404, "source_missing")
    assert post(cached)[0] == 200 and post(image)[0] == 200
    assert len(_calls(home_b)) == 2

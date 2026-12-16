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

class Masker(_Logged):
    \"\"\"Synthetic masked editor: paints the mask's fully transparent pixels red on the source.\"\"\"
    name, display_name, model = "w31mask", "W31 mask fixture", "mask-1"
    honest = True
    def capabilities(self):
        return {"modalities": ["text", "image"], "removal_mask": {"format": "alpha-transparent", "models": ["mask-1"]}}
    def generate(self, prompt, aspect_ratio="square", **kwargs):
        from PIL import Image
        logged = super().generate(prompt, aspect_ratio, **kwargs)
        src, mask = Image.open(kwargs["image_url"]).convert("RGB"), Image.open(kwargs["mask_url"])
        with (get_hermes_home() / "generate_calls.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"mask": kwargs["mask_url"], "mask_size": mask.size, "src_size": src.size,
                                 "mask_mode": oct(Path(kwargs["mask_url"]).stat().st_mode & 0o777)}) + "\\n")
        alpha = mask.getchannel("A")
        src.paste((255, 0, 0), mask=alpha.point(lambda a: 255 if a == 0 else 0))
        out = get_hermes_home() / "cache" / "generated" / "images" / "removed.png"
        src.save(out)
        return dict(logged, image=str(out), **({"mask_applied": True} if self.honest else {}))

class MaskIgnorer(Masker):
    name, display_name = "w31ignore", "W31 mask-ignoring fixture"
    honest = False

def register(ctx):
    ctx.register_image_gen_provider(Editor())
    ctx.register_image_gen_provider(TextOnly())
    ctx.register_image_gen_provider(Masker())
    ctx.register_image_gen_provider(MaskIgnorer())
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
    return [json.loads(line) for line in log.read_text(encoding="utf-8-sig").splitlines()] if log.exists() else []


def test_confirmed_pin_edit_runs_once_on_shown_backend_and_unchanged_source(homes):
    home_b, image = homes
    client = _client()
    assert TestClient(web_server.app).get("/api/image-pins/target?profile=b").status_code == 401
    shown = client.get("/api/image-pins/target?profile=b").json()
    assert shown["supports_edit"] is True and shown["target"] == {
        "provider_id": "w30edit", "provider": "W30 edit fixture", "model": "edit-1", "recipient": None}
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



def _mask_b64(size, box, *, mode="RGBA") -> str:
    """Opaque mask of ``size`` with a fully transparent ``box`` (the area to remove)."""
    import base64

    mask = Image.new(mode, size, (0, 0, 0, 255) if mode == "RGBA" else 0)
    if mode == "RGBA":
        mask.paste((0, 0, 0, 0), box)
    buf = io.BytesIO()
    mask.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _removal(shown, image: Path, size, box, **over) -> dict:
    body = {"confirmed": True, "target": shown["target"], "mask_format": "alpha-transparent", "space": "original",
            "source": {"path": str(image), "sha256": hashlib.sha256(image.read_bytes()).hexdigest()},
            "width": size[0], "height": size[1], "mask_png_base64": _mask_b64(size, box)}
    return {**body, **over}


def test_removal_mask_changes_only_the_masked_area_and_keeps_the_original(homes):
    home_b, image = homes
    _config(home_b, "w31mask")
    client = _client()
    shown = client.get("/api/image-pins/target?profile=b").json()
    assert shown["removal_mask"] == {"format": "alpha-transparent", "max_pixels": 16_000_000}
    original = image.read_bytes()
    body = _removal(shown, image, (64, 32), (8, 8, 24, 24))

    refusals = [
        (dict(body, confirmed=False), 400, "not_confirmed"),
        (dict(body, target=dict(shown["target"], model="mask-2")), 409, "stale_target"),
        (dict(body, source=dict(body["source"], sha256="0" * 64)), 409, "source_changed"),
        (dict(body, width=32, height=64, mask_png_base64=_mask_b64((32, 64), (0, 0, 4, 4))),
         422, "mask_dimensions_mismatch"),
        (dict(body, mask_png_base64=_mask_b64((64, 32), (0, 0, 0, 0))), 422, "mask_empty"),
        (dict(body, mask_png_base64=_mask_b64((64, 32), None, mode="L")), 422, "mask_no_alpha"),
        (dict(body, width=5000, height=4000), 413, "too_many_pixels"),
    ]
    for payload, status, code in refusals:
        response = client.post("/api/image-pins/remove?profile=b", json=payload)
        assert (response.status_code, response.json()["detail"]["code"]) == (status, code), code
    # Size is limited before any decode: an oversized base64 string never reaches b64decode.
    assert client.post("/api/image-pins/remove?profile=b",
                       json=dict(body, mask_png_base64="A" * (12 * 1024 * 1024))).status_code == 422
    assert _calls(home_b) == []

    done = client.post("/api/image-pins/remove?profile=b", json=body)
    assert done.status_code == 200, done.text
    out = done.json()
    assert out["target"] == shown["target"] and out["result"]["mask_applied"] is True
    assert out["mask"]["exif_orientation"] == 1 and out["approximate"] is True
    edited = Image.open(out["image"]).convert("RGB")
    assert edited.getpixel((16, 16)) == (255, 0, 0)  # inside the transparent box: removed
    assert edited.getpixel((40, 16)) == (255, 255, 255)  # outside: untouched
    assert image.read_bytes() == original  # the confirmed source is never written
    call, masked = _calls(home_b)
    assert (call["provider"], call["model"], call["sha256"]) == ("w31mask", "mask-1", hashlib.sha256(original).hexdigest())
    assert (masked["mask_size"], masked["mask_mode"]) == ([64, 32], "0o600")
    assert not Path(masked["mask"]).exists()


def test_removal_dimensions_are_the_stored_pixel_grid(homes):
    home_b, image = homes
    _config(home_b, "w31mask")
    raw = Image.new("RGB", (40, 20), "white")
    exif = raw.getexif()
    exif[0x0112] = 6  # stored landscape, displayed portrait (rotate 90 CW)
    rotated = image.parent / "phone.jpg"
    raw.save(rotated, format="JPEG", exif=exif.tobytes(), quality=100)
    client = _client()
    shown = client.get("/api/image-pins/target?profile=b").json()
    # Displayed (post-EXIF) dimensions are refused: the contract space is the stored pixel grid.
    upright = client.post("/api/image-pins/remove?profile=b",
                          json=_removal(shown, rotated, (20, 40), (0, 0, 10, 10)))
    assert (upright.status_code, upright.json()["detail"]["code"]) == (422, "mask_dimensions_mismatch")
    assert upright.json()["detail"]["expected"] == {"width": 40, "height": 20}


# Measured in Chromium (Desktop's renderer): JPEG Exif and PNG eXIf ahead of IDAT are applied;
# WebP EXIF and a PNG eXIf after IDAT are not, so those are brushed on the stored pixels.
_TRANSPOSE = {2: "FLIP_LEFT_RIGHT", 3: "ROTATE_180", 4: "FLIP_TOP_BOTTOM", 5: "TRANSPOSE",
              6: "ROTATE_270", 7: "TRANSVERSE", 8: "ROTATE_90"}
_INVERSE = {**_TRANSPOSE, 6: "ROTATE_90", 8: "ROTATE_270"}
_QUADS = {(0, 0): (255, 255, 255), (1, 0): (0, 255, 0), (0, 1): (0, 0, 255), (1, 1): (255, 255, 0)}


def _late_exif_png(img, exif: bytes) -> bytes:
    import struct
    import zlib

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    data = buf.getvalue()
    chunk = struct.pack(">I", len(exif)) + b"eXIf" + exif + struct.pack(">I", zlib.crc32(b"eXIf" + exif))
    return data[:-12] + chunk + data[-12:]  # just before IEND, after IDAT


@pytest.mark.parametrize("kind", ["jpeg", "png", "png-late", "webp"])
@pytest.mark.parametrize("orientation", range(1, 9))
def test_removal_hits_the_pixels_brushed_on_screen_for_every_exif_orientation(homes, kind, orientation):
    home_b, image = homes
    _config(home_b, "w31mask")
    stored = Image.new("RGB", (48, 32))
    for (qx, qy), colour in _QUADS.items():
        stored.paste(colour, (qx * 24, qy * 16, qx * 24 + 24, qy * 16 + 16))
    exif = Image.Exif()
    exif[0x0112] = orientation
    buf = io.BytesIO()
    if kind == "png-late":
        buf.write(_late_exif_png(stored, exif.tobytes()))
    else:
        options = {"jpeg": {"quality": 100}, "webp": {"lossless": True}}.get(kind, {})
        stored.save(buf, format=kind.upper(), exif=exif.tobytes(), **options)
    source = image.parent / f"shot-{kind}-{orientation}.{kind[:4]}"
    source.write_bytes(buf.getvalue())
    applied = orientation if kind in ("jpeg", "png") else 1
    op = _TRANSPOSE.get(applied)
    displayed = stored.transpose(getattr(Image.Transpose, op)) if op else stored
    dw, dh = displayed.size

    # The user brushes the top-left eighth of what they SEE; Desktop maps it back to stored pixels.
    screen_mask = Image.new("RGBA", (dw, dh), (0, 0, 0, 255))
    screen_mask.paste((0, 0, 0, 0), (0, 0, dw // 4, dh // 4))
    inverse = _INVERSE.get(applied)
    mask = screen_mask.transpose(getattr(Image.Transpose, inverse)) if inverse else screen_mask
    mask_buf = io.BytesIO()
    mask.save(mask_buf, format="PNG")
    import base64

    client = _client()
    shown = client.get("/api/image-pins/target?profile=b").json()
    body = _removal(shown, source, (48, 32), (0, 0, 1, 1), mask_png_base64=base64.b64encode(mask_buf.getvalue()).decode())
    original = source.read_bytes()
    done = client.post("/api/image-pins/remove?profile=b", json=body)
    assert done.status_code == 200, done.text
    assert done.json()["mask"]["exif_orientation"] == applied and done.json()["approximate"] is True
    assert source.read_bytes() == original
    # A tagged source goes as a tag-free PNG; an untagged one as the exact confirmed bytes.
    expected_ext = ".png" if orientation != 1 else {"jpeg": ".jpg", "webp": ".webp"}.get(kind, ".png")
    assert _calls(home_b)[0]["image_url"].endswith(expected_ext)

    edited = Image.open(done.json()["image"]).convert("RGB")
    assert edited.size == (dw, dh)
    near = lambda a, b: all(abs(x - y) <= 24 for x, y in zip(a, b))  # JPEG tolerance
    assert edited.getpixel((dw // 8, dh // 8)) == (255, 0, 0)  # the brushed spot, as seen
    for px, py in ((dw * 3 // 8, dh // 8), (dw * 3 // 4, dh // 4), (dw // 4, dh * 3 // 4), (dw * 3 // 4, dh * 3 // 4)):
        assert near(edited.getpixel((px, py)), displayed.getpixel((px, py))), (px, py)


def test_removal_is_refused_on_backends_without_a_declared_mask(homes, monkeypatch):
    home_b, image = homes
    client = _client()
    edit_only = client.get("/api/image-pins/target?profile=b").json()
    assert edit_only["supports_edit"] is True and edit_only["removal_mask"] is None
    refused = client.post("/api/image-pins/remove?profile=b", json=_removal(edit_only, image, (64, 32), (0, 0, 8, 8)))
    assert (refused.status_code, refused.json()["detail"]["code"]) == (409, "mask_unsupported")
    # The tool layer refuses too, before any call, even when the router check is bypassed.
    monkeypatch.setenv("HERMES_HOME", str(home_b))
    assert run_confirmed_edit(edit_only["target"], "p", str(image), "square",
                              mask_path=str(image))["error_type"] == "mask_unsupported"
    assert _calls(home_b) == []
    # A backend that declares a mask but does not report applying it is a failed removal, not a result.
    _config(home_b, "w31ignore")
    ignorer = client.get("/api/image-pins/target?profile=b").json()
    lied = client.post("/api/image-pins/remove?profile=b", json=_removal(ignorer, image, (64, 32), (0, 0, 8, 8)))
    assert (lied.status_code, lied.json()["detail"]["code"]) == (502, "not_a_masked_edit")


# --- Recipient binding: the real OpenAI plugin + SDK against two loopback endpoints ---------------
@pytest.fixture
def endpoints(homes, monkeypatch):
    """Two loopback OpenAI-compatible endpoints logging every request; profile ``b`` runs OpenAI."""
    import base64
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from plugins.image_gen.openai import OpenAIImageGenProvider

    png = io.BytesIO()
    Image.new("RGB", (8, 8), "red").save(png, format="PNG")
    reply = json.dumps({"data": [{"b64_json": base64.b64encode(png.getvalue()).decode()}]}).encode()
    servers, hits = [], {}

    def serve(name):
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                hits[name].append((self.path, self.headers.get("Authorization")))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        hits[name] = []
        return f"http://127.0.0.1:{server.server_address[1]}"

    urls = {"original": serve("original"), "changed": serve("changed")}
    home_b, image = homes
    (home_b / ".env").write_text("OPENAI_API_KEY=sk-w31-secret\n", encoding="utf-8")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-w31-secret")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    image_gen_registry.register_provider(OpenAIImageGenProvider())

    def point(base_url):
        (home_b / "config.yaml").write_text(json.dumps({"image_gen": {
            "provider": "openai", "openai": {"model": "gpt-image-2.5-sunburst", "base_url": base_url}}}),
            encoding="utf-8")

    yield home_b, image, urls, hits, point
    for server in servers:
        server.shutdown()


def test_recipient_change_in_the_same_profile_refuses_with_zero_calls(endpoints):
    _home_b, image, urls, hits, point = endpoints
    client = _client()
    point(urls["original"] + "/v1")
    shown = client.get("/api/image-pins/target?profile=b").json()
    recipient = shown["target"]["recipient"]
    assert shown["supports_edit"] is True and recipient["origin"] == urls["original"]
    assert recipient["binding"].startswith("rcpt_")
    assert "sk-w31-secret" not in json.dumps(shown) and "/v1" not in json.dumps(shown)
    digest = hashlib.sha256(image.read_bytes()).hexdigest()
    body = {"confirmed": True, "target": shown["target"], "source": {"path": str(image), "sha256": digest},
            "pins": [{"x": 0.5, "y": 0.5, "note": "make it red"}]}

    # Same provider, same model, same profile: only the endpoint moved. Nothing is sent anywhere.
    point(urls["changed"] + "/v1")
    stale = client.post("/api/image-pins/edit?profile=b", json=body)
    assert stale.status_code == 409 and stale.json()["detail"]["code"] == "stale_target"
    assert stale.json()["detail"]["target"]["recipient"]["origin"] == urls["changed"]
    # A path-only change on the same origin is a different route too, and a target without the
    # recipient (an older client) never matches one that binds it.
    point(urls["original"] + "/other")
    assert client.post("/api/image-pins/edit?profile=b", json=body).status_code == 409
    point(urls["original"] + "/v1")
    legacy = dict(body, target={k: v for k, v in shown["target"].items() if k != "recipient"})
    assert client.post("/api/image-pins/edit?profile=b", json=legacy).status_code == 409
    # Credentials in the URL cannot be shown safely: refused, never echoed, never called.
    point(urls["changed"].replace("http://", "http://user:pw-w31@") + "/v1")
    unsafe = client.get("/api/image-pins/target?profile=b").json()
    assert (unsafe["supports_edit"], unsafe["reason"], unsafe["target"]["recipient"]) == (
        False, "recipient_unsupported", None)
    assert "pw-w31" not in json.dumps(unsafe)
    assert client.post("/api/image-pins/edit?profile=b", json=dict(body, target=unsafe["target"])).status_code == 409
    assert hits == {"original": [], "changed": []}

    point(urls["original"] + "/v1")
    done = client.post("/api/image-pins/edit?profile=b", json=body)
    assert done.status_code == 200, done.text
    assert hits == {"original": [("/v1/images/edits", "Bearer sk-w31-secret")], "changed": []}


def test_dispatch_sends_to_the_bound_endpoint_without_rereading_config(endpoints, monkeypatch):
    from tools.image_generation_tool import _dispatch_to_plugin_provider, _resolve_image_route

    home_b, image, urls, hits, point = endpoints
    monkeypatch.setenv("HERMES_HOME", str(home_b))
    point(urls["original"] + "/v1")
    route = _resolve_image_route()
    point(urls["changed"] + "/v1")  # config moves after the route (and its recipient) was checked
    raw = _dispatch_to_plugin_provider("p", "square", image_url=str(image), route=route, model=route.model)
    assert json.loads(raw)["success"] is True
    assert [path for path, _auth in hits["original"]] == ["/v1/images/edits"] and hits["changed"] == []

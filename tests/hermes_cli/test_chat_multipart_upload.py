"""``/api/chat/image-upload`` and ``/api/chat/media-upload`` also take the file itself as multipart.

Desktop streams a picked file this way instead of sending a base64 data URL in JSON. The JSON contract
older clients and the Webapp use is unchanged; each rule here is checked against its JSON twin.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
from io import BytesIO
from pathlib import Path
import re
import tracemalloc

import httpx
import pytest
from fastapi.testclient import TestClient
from starlette import formparsers

from hermes_cli import web_server
from hermes_cli.web_routers import files
from hermes_cli.web_upload_limit import CHAT_IMAGE_MAX_BYTES, CHAT_MEDIA_MAX_BYTES
from tests.hermes_cli.native_gateway_client import native_desktop_client

HEADERS = {"X-Hermes-Session-Token": "upload-test-token"}
IMAGE, CLIP = "/api/chat/image-upload", "/api/chat/media-upload"
PNG = b"\x89PNG\r\n\x1a\n"
FRAMING = 64 * 1024


@pytest.fixture(params=["webapp", None], ids=["webapp", "gateway"])
def client(request, tmp_path, monkeypatch):
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(web_server, "_SESSION_TOKEN", HEADERS["X-Hermes-Session-Token"])
    state = web_server.app.state
    monkeypatch.setattr(state, "auth_required", False, raising=False)
    monkeypatch.setattr(state, "bound_host", "127.0.0.1", raising=False)
    monkeypatch.setattr(state, "ui_surface", request.param, raising=False)
    return TestClient(web_server.app, base_url="http://127.0.0.1", headers=HEADERS)


def _multipart(client, path, name, data, mime):
    return client.post(path, files={"file": (name, data, mime)})


def _json(client, path, name, data, mime):
    data_url = f"data:{mime};base64,{base64.b64encode(data).decode()}"
    return client.post(path, json={"data_url": data_url, "filename": name})


def _payload(head: bytes, size: int) -> bytes:
    """*size* deterministic bytes after *head*, every value included (CRLF and boundary-like runs too)."""
    block = bytes(range(256)) + b"\r\n--boundary\r\n\r\n--" + bytes(reversed(range(256)))
    return (head + block * (size // len(block) + 1))[:size]


@pytest.mark.parametrize("path,name,mime,data", [
    (IMAGE, "shot.png", "image/png", _payload(PNG, 300_001)),
    (IMAGE, "photo.jpeg", "image/jpeg", _payload(b"\xff\xd8\xff\xe0", 3 * 1024 * 1024 + 1)),  # past the 1 MiB spool
    (CLIP, "clip.mp4", "video/mp4", _payload(b"\x00\x00\x00\x18ftypmp42", 5 * 1024 * 1024 + 3)),
    (CLIP, "voice.wav", "application/octet-stream", _payload(b"RIFF", 64 * 1024)),
], ids=["png", "jpeg", "mp4", "wav"])  # without ids pytest puts the megabytes into the test's name
def test_a_streamed_file_is_stored_byte_for_byte_like_its_json_twin(client, path, name, mime, data):
    streamed, legacy = (send(client, path, name, data, mime) for send in (_multipart, _json))

    assert streamed.status_code == legacy.status_code == 200, streamed.text
    mine, theirs = streamed.json(), legacy.json()
    want = hashlib.sha256(data).hexdigest()
    for answer in (mine, theirs):
        assert hashlib.sha256(Path(answer["path"]).read_bytes()).hexdigest() == want
    assert list(mine) == list(theirs)
    assert {k: mine[k] for k in ("ok", "bytes", "mime_type")} == {k: theirs[k] for k in ("ok", "bytes", "mime_type")}
    assert Path(mine["path"]).parent == Path(theirs["path"]).parent
    assert Path(mine["path"]).stat().st_mode == Path(theirs["path"]).stat().st_mode


@pytest.mark.parametrize("path,suffix,mime,data", [
    (IMAGE, "png", "image/png", PNG + b"x"), (CLIP, "wav", "audio/wav", b"RIFF"),
])
@pytest.mark.parametrize("name", ["../../etc/passwd.{}", "/abs/olute.{}", "Über größe (1).{}", ".{}", "a;b=c.{}"])
def test_a_streamed_filename_is_sanitized_like_its_json_twin(client, path, suffix, mime, data, name):
    answers = [send(client, path, name.format(suffix), data, mime) for send in (_multipart, _json)]

    assert answers[0].status_code == answers[1].status_code
    if answers[0].status_code == 200:
        stored = [re.sub(r"^dashboard_\d+_\d+_[0-9a-f]+_", "", a.json()["name"]) for a in answers]
        assert stored[0] == stored[1]
        assert re.fullmatch(r"[A-Za-z0-9_.-]+", stored[0])
        assert Path(answers[0].json()["path"]).parent == Path(answers[1].json()["path"]).parent


@pytest.mark.parametrize("path,name,mime,data", [
    (IMAGE, "a.png", "image/png", b"not an image"),
    (IMAGE, "a.png", "image/png", b""),
    (IMAGE, "a.png", "text/html", PNG),
    (IMAGE, "a.svg", "image/svg+xml", b"<svg onload=alert(1)>"),
    (IMAGE, "a.bmp", "image/bmp", b"BM not a bitmap"),
    (CLIP, "notes.txt", "video/mp4", b"hello"),
    (CLIP, "run.sh", "audio/wav", b"#!/bin/sh"),
])
def test_a_streamed_file_is_refused_like_its_json_twin(client, tmp_path, path, name, mime, data):
    streamed, legacy = (send(client, path, name, data, mime) for send in (_multipart, _json))

    assert (streamed.status_code, streamed.json()) == (legacy.status_code, legacy.json())
    assert streamed.status_code == 400
    assert not list((tmp_path / "hermes-home").rglob("dashboard_*"))


def test_a_streamed_heic_photo_is_stored_as_png(client):
    pillow_heif = pytest.importorskip("pillow_heif")
    from PIL import Image

    pillow_heif.register_heif_opener()
    heic = BytesIO()
    Image.new("RGB", (64, 48), (120, 90, 40)).save(heic, format="HEIF")

    answer = _multipart(client, IMAGE, "IMG_1.HEIC", heic.getvalue(), "image/heic").json()

    stored = Path(answer["path"])
    assert (stored.suffix, answer["mime_type"], answer["bytes"]) == (".png", "image/png", stored.stat().st_size)
    with Image.open(stored) as image:
        assert (image.format, image.size) == ("PNG", (64, 48))


def test_a_streamed_bmp_is_stored_as_png_like_its_json_twin(client):
    from PIL import Image

    bmp = BytesIO()
    image = Image.new("RGB", (2, 1))
    image.putdata([(255, 0, 0), (0, 0, 255)])
    image.save(bmp, format="BMP")

    for send in (_multipart, _json):
        response = send(client, IMAGE, "photo.bmp", bmp.getvalue(), "image/bmp")
        assert response.status_code == 200, response.text
        answer = response.json()
        stored = Path(answer["path"])
        assert (stored.suffix, answer["mime_type"], answer["bytes"]) == (".png", "image/png", stored.stat().st_size)
        with Image.open(stored) as png:
            assert (png.format, png.size) == ("PNG", (2, 1))
            assert [png.convert("RGB").getpixel((x, 0)) for x in (0, 1)] == [(255, 0, 0), (0, 0, 255)]


def test_the_json_contract_still_answers_422_for_a_malformed_body(client):
    for body, kind in ((b"{", "json_invalid"), (b"{}", "missing")):
        answer = client.post(IMAGE, content=body, headers={"Content-Type": "application/json"})
        assert (answer.status_code, answer.json()["detail"][0]["type"]) == (422, kind)


def test_a_form_without_exactly_one_file_is_a_400_a_json_only_gateway_never_gives(client):
    """Desktop sends the empty form to learn, without uploading, whether the gateway streams."""
    empty = client.post(IMAGE, content=b"--b--\r\n", headers={"Content-Type": "multipart/form-data; boundary=b"})
    assert (empty.status_code, empty.json()) == (400, {"detail": "Upload needs one file part"})

    two = client.post(IMAGE, files=[("file", ("a.png", PNG, "image/png")), ("file", ("b.png", PNG, "image/png"))])
    field = client.post(IMAGE, files={"file": ("a.png", PNG, "image/png")}, data={"profile": "other"})
    no_boundary = client.post(IMAGE, content=b"x", headers={"Content-Type": "multipart/form-data"})
    assert [a.status_code for a in (two, field, no_boundary)] == [400, 400, 400]


def _stream(path, total, *, headers, chunk=256 * 1024, content_length=None):
    """POST *total* file bytes chunk by chunk; ``(response, body bytes the server took)``."""
    taken = 0
    name, mime, magic = ("a.png", "image/png", PNG) if path == IMAGE else ("a.mp4", "video/mp4", b"\0\0\0\x18ftyp")

    async def body():
        nonlocal taken
        yield (f'--b\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n'
               f"Content-Type: {mime}\r\n\r\n").encode() + magic
        left = total - len(magic)
        while left > 0:
            piece = b"\0" * min(chunk, left)
            left -= len(piece)
            taken += len(piece)
            yield piece
        yield b"\r\n--b--\r\n"

    async def run():
        transport = httpx.ASGITransport(app=web_server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as http:
            extra = {} if content_length is None else {"Content-Length": str(content_length)}
            return await http.post(path, content=body(), headers={
                **headers, "Content-Type": "multipart/form-data; boundary=b", **extra})

    return asyncio.run(run()), taken


@pytest.fixture
def spools(monkeypatch, tmp_path):
    """The parser's real spool files, kept referenced so GC cannot hide a missing close."""
    opened, real = [], formparsers.SpooledTemporaryFile
    monkeypatch.setattr(formparsers, "SpooledTemporaryFile",
                        lambda *a, **k: opened.append(real(*a, dir=tmp_path, **k)) or opened[-1])
    return opened


@pytest.mark.parametrize("path,cap,detail", [
    (IMAGE, CHAT_IMAGE_MAX_BYTES, "Image is too large; cap is 25 MB"),
    (CLIP, CHAT_MEDIA_MAX_BYTES, "Clip is too large; cap is 64 MB"),
])
def test_an_oversized_stream_is_refused_without_reading_the_rest(client, spools, tmp_path, path, cap, detail):
    declared, taken = _stream(path, 4 * cap, headers=HEADERS, content_length=4 * cap)
    assert (declared.status_code, taken, spools) == (413, 0, [])
    # The Webapp's own middleware answers first there.
    assert declared.json()["detail"] in {detail, "Upload request is too large"}

    chunked, taken = _stream(path, 4 * cap, headers=HEADERS)
    assert (chunked.status_code, chunked.json()) == (413, {"detail": detail})
    assert taken <= cap + FRAMING + 256 * 1024

    lying, taken = _stream(path, 4 * cap, headers=HEADERS, content_length=1)
    assert lying.status_code == 413 and taken <= cap + FRAMING + 256 * 1024

    assert spools and all(spool.closed for spool in spools)
    assert not list((tmp_path / "hermes-home").rglob("dashboard_*"))


@pytest.mark.parametrize("path,cap", [(IMAGE, CHAT_IMAGE_MAX_BYTES), (CLIP, CHAT_MEDIA_MAX_BYTES)])
def test_the_cap_is_exact_and_the_file_never_sits_in_memory(client, spools, path, cap):
    over, _taken = _stream(path, cap + 1, headers=HEADERS)
    assert over.status_code == 413

    tracemalloc.start()
    try:
        exact, _taken = _stream(path, cap, headers=HEADERS)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert exact.status_code == 200, exact.text
    assert Path(exact.json()["path"]).stat().st_size == exact.json()["bytes"] == cap
    assert peak < 8 * 1024 * 1024
    assert all(spool.closed for spool in spools)


def test_an_unauthenticated_stream_is_refused_before_its_body_is_read(client, spools):
    answer, taken = _stream(CLIP, CHAT_MEDIA_MAX_BYTES, headers={})
    assert (answer.status_code, taken, spools) == (401, 0, [])


def test_a_failed_copy_leaves_no_partial_file(client, spools, tmp_path, monkeypatch):
    from hermes_cli import staged_uploads

    def fail(_source, out, _size):
        out.write(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(staged_uploads.shutil, "copyfileobj", fail)
    answer = _multipart(client, CLIP, "a.mp4", b"x" * 10, "video/mp4")
    assert (answer.status_code, answer.json()["detail"]) == (500, "Could not write clip: disk full")
    assert not list((tmp_path / "hermes-home").rglob("dashboard_*"))
    assert all(spool.closed for spool in spools)


def test_a_native_grant_streams_into_its_own_profile_without_a_json_parse(client, tmp_path, monkeypatch):
    """The native gate parses a JSON body to look for a profile selector, and FastAPI parses it again.
    A streamed file has no body selector to look for: the query is the only one, and stays bound."""
    from starlette.requests import Request

    from hermes_cli import profiles

    async def no_json(self):
        pytest.fail("a multipart body was parsed as JSON")

    homes = {name: profiles.create_profile(name, no_alias=True, no_skills=True) for name in ("worker", "other")}
    native = native_desktop_client(monkeypatch, {"worker": homes["worker"]})
    monkeypatch.setattr(Request, "json", no_json)
    monkeypatch.setattr(web_server.app.state, "bound_host", None, raising=False)

    mine = _multipart(native, f"{IMAGE}?profile=worker", "a.png", PNG, "image/png")
    assert mine.status_code == 200, mine.text
    assert Path(mine.json()["path"]).is_relative_to(homes["worker"].resolve())

    # Minted for the launch home (this runner does not serve ``other``), so the selector is refused.
    foreign = _multipart(native, f"{IMAGE}?profile=other", "a.png", PNG, "image/png")
    assert (foreign.status_code, foreign.json()) == (403, {"detail": "profile_scope_mismatch"})
    assert not list(homes["other"].rglob("dashboard_*"))


def test_the_streamed_routes_declare_no_dependency_the_multipart_handler_would_skip():
    routes = [r for r in web_server.app.routes if getattr(r, "path", "") in {IMAGE, CLIP}]
    assert len(routes) == 2
    assert all(route.dependencies == [] for route in routes)
    assert {route.endpoint for route in routes} == {files.upload_chat_image, files.upload_chat_media}

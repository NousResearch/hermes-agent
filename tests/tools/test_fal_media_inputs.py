"""Behaviour contract for FAL image inputs: the managed gateway's fal CDN upload, and direct inlining.

HTTP is faked at the httpx transport, so the real clients (including the SSRF-guarded one used
for the upload URLs the gateway returns) build and send every request.
"""

from __future__ import annotations

import base64
import json
import os
from types import SimpleNamespace

import httpx
import pytest

from tools.fal_media_inputs import prepare_media_inputs

ROUTE = "https://tool-gateway.nousresearch.com/api/uploads/fal"
UPLOAD_URL = "https://v3b.fal.media/files/b/up/still.png?signature=s"
FILE_URL = "https://v3b.fal.media/files/b/up/still.png"


class _FakeNet:
    """Answers httpx requests from a ``{(method, url): response}`` table and records each one."""

    def __init__(self, routes):
        self.routes = routes
        self.requests: list[httpx.Request] = []

    def __call__(self, _transport, request: httpx.Request) -> httpx.Response:
        request.read()
        self.requests.append(request)
        answer = self.routes.get((request.method, str(request.url)))
        if answer is None:
            raise AssertionError(f"unexpected request {request.method} {request.url}")
        return answer(request) if callable(answer) else answer


@pytest.fixture
def net(monkeypatch):
    for proxy in ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "https_proxy", "http_proxy", "all_proxy"):
        monkeypatch.delenv(proxy, raising=False)
    monkeypatch.delenv("TOOL_GATEWAY_URL", raising=False)
    monkeypatch.delenv("TOOL_GATEWAY_DOMAIN", raising=False)
    monkeypatch.delenv("TOOL_GATEWAY_SCHEME", raising=False)
    monkeypatch.setattr("tools.fal_media_inputs.resolve_managed_tool_gateway",
                        lambda vendor: SimpleNamespace(nous_user_token="nous-token"))

    def install(routes):
        fake = _FakeNet(routes)
        monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda transport, request: fake(transport, request))
        return fake
    return install


@pytest.fixture
def png(tmp_path):
    from PIL import Image
    path = tmp_path / "still.png"
    Image.new("RGB", (8, 8), "red").save(path)
    return path


@pytest.fixture
def mp4(tmp_path):
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2" + bytes(64))
    return path


@pytest.fixture
def wav(tmp_path):
    import wave
    path = tmp_path / "tone.wav"
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(8000)
        out.writeframes(bytes(1600))
    return path


def test_local_file_is_uploaded_and_its_file_url_replaces_it(net, png):
    fake = net({
        ("POST", ROUTE): httpx.Response(200, json={"upload_url": UPLOAD_URL, "file_url": FILE_URL, "expires_at": "2026-12-15T00:00:00Z"}),
        ("PUT", UPLOAD_URL): httpx.Response(200),
    })

    out = prepare_media_inputs([str(png), "https://example.com/end.png"], kind="image", managed=True)

    assert out == [FILE_URL, "https://example.com/end.png"]  # remote URL untouched, order kept
    route, put = fake.requests
    assert route.headers["authorization"] == "Bearer nous-token"
    assert json.loads(route.content) == {"file_name": "image.png", "content_type": "image/png", "size_bytes": png.stat().st_size}
    assert put.content == png.read_bytes()
    assert put.headers["content-type"] == "image/png"
    assert "authorization" not in put.headers  # the Nous bearer never goes to fal storage


def test_data_url_is_uploaded_too_on_the_managed_route(net, png):
    fake = net({
        ("POST", ROUTE): httpx.Response(200, json={"upload_url": UPLOAD_URL, "file_url": FILE_URL, "expires_at": "x"}),
        ("PUT", UPLOAD_URL): httpx.Response(200),
    })
    data_url = "data:image/png;base64," + base64.b64encode(png.read_bytes()).decode("ascii")

    assert prepare_media_inputs([data_url], kind="image", managed=True) == [FILE_URL]
    assert json.loads(fake.requests[0].content)["file_name"] == "image.png"
    assert fake.requests[1].content == png.read_bytes()


def test_multipart_answer_puts_each_part_then_completes_with_their_etags(net, png):
    data = png.read_bytes()
    part = 40
    count = -(-len(data) // part)
    parts = [f"https://v3b.fal.media/files/b/up/still.png/multipart/{n}?signature=s" for n in range(1, count + 1)]
    complete = "https://v3b.fal.media/files/b/up/still.png/multipart/complete?signature=s"
    routes = {("POST", ROUTE): httpx.Response(200, json={
        "upload_url": "https://v3b.fal.media/files/b/up/still.png/multipart?signature=s", "file_url": FILE_URL, "expires_at": "x",
        "multipart": {"part_size_bytes": part, "part_urls": parts, "complete_url": complete}})}
    routes.update({("PUT", url): httpx.Response(200, headers={"ETag": f'"etag-{n}"'}) for n, url in enumerate(parts, start=1)})
    routes[("POST", complete)] = httpx.Response(200)
    fake = net(routes)

    assert prepare_media_inputs([str(png)], kind="image", managed=True) == [FILE_URL]

    puts = [r for r in fake.requests if r.method == "PUT"]
    assert [str(r.url) for r in puts] == parts
    assert b"".join(r.content for r in puts) == data
    assert all(len(r.content) == part for r in puts[:-1])
    done = fake.requests[-1]
    assert str(done.url) == complete
    assert json.loads(done.content) == {"parts": [{"partNumber": n, "etag": f'"etag-{n}"'} for n in range(1, count + 1)]}


@pytest.mark.parametrize("multipart", [
    "yes",  # not an object: must not fall back to a single PUT
    {"part_size_bytes": 40, "part_urls": ["https://v3b.fal.media/p/1"], "complete_url": "https://v3b.fal.media/c"},  # too few parts
    {"part_size_bytes": 40, "part_urls": [], "complete_url": "https://v3b.fal.media/c"},
    {"part_size_bytes": 0, "part_urls": ["https://v3b.fal.media/p/1"], "complete_url": "https://v3b.fal.media/c"},
])
def test_malformed_multipart_answer_is_refused_before_any_put(net, png, multipart):
    fake = net({("POST", ROUTE): httpx.Response(200, json={"upload_url": UPLOAD_URL, "file_url": FILE_URL, "expires_at": "x",
                                                           "multipart": multipart})})
    with pytest.raises(ValueError, match="multipart upload answer|upload answer was malformed"):
        prepare_media_inputs([str(png)], kind="image", managed=True)
    assert [r.method for r in fake.requests] == ["POST"]


_FREE_TIER_REFUSAL = httpx.Response(403, json={"error": {
    "code": "FREE_CREDITS_TOOL_NOT_COVERED",
    "message": "Media uploads are not included in free tool credits and require a paid plan."}})


def test_gateway_refusal_surfaces_its_message_and_nothing_is_put(net, mp4):
    fake = net({("POST", ROUTE): _FREE_TIER_REFUSAL})

    with pytest.raises(ValueError) as caught:
        prepare_media_inputs([str(mp4)], kind="video", managed=True)

    message = str(caught.value)
    assert "require a paid plan" in message and "FREE_CREDITS_TOOL_NOT_COVERED" in message and "HTTP 403" in message
    assert "video" in message
    assert [r.method for r in fake.requests] == ["POST"]


def test_free_tier_images_fall_back_to_inline_data_urls(net, png):
    """Uploads are paid-only, but free-tier image edits always worked inline: keep them working."""
    net({("POST", ROUTE): _FREE_TIER_REFUSAL})
    out = prepare_media_inputs([str(png), "https://example.com/a.png"], kind="image", managed=True)
    assert out[0].startswith("data:image/png;base64,") and out[1] == "https://example.com/a.png"


@pytest.mark.parametrize(("kind", "fixture", "mime"), [("video", "mp4", "video/mp4"), ("audio", "wav", "audio/wav")])
def test_video_and_audio_upload_with_their_sniffed_type(net, request, kind, fixture, mime):
    path = request.getfixturevalue(fixture)
    fake = net({
        ("POST", ROUTE): httpx.Response(200, json={"upload_url": UPLOAD_URL, "file_url": FILE_URL, "expires_at": "x"}),
        ("PUT", UPLOAD_URL): httpx.Response(200),
    })
    assert prepare_media_inputs([str(path)], kind=kind, managed=True) == [FILE_URL]
    route, put = fake.requests
    assert json.loads(route.content) == {"file_name": f"{kind}{path.suffix}", "content_type": mime, "size_bytes": path.stat().st_size}
    assert put.content == path.read_bytes() and put.headers["content-type"] == mime


@pytest.mark.parametrize("kind", ["video", "audio"])
def test_wrong_kind_is_refused_before_any_request(net, png, kind):
    fake = net({})
    with pytest.raises(ValueError, match=f"Could not read source {kind}"):
        prepare_media_inputs([str(png)], kind=kind, managed=True)
    assert fake.requests == []


def _noise_png(path, side, mode="RGBA"):
    from PIL import Image
    Image.frombytes(mode, (side, side), os.urandom(side * side * len(mode))).save(path)
    return path


@pytest.mark.parametrize("managed", [True, False])
def test_invalid_entry_anywhere_in_a_list_uploads_nothing(net, png, tmp_path, managed):
    """Every input is read and type-checked before the first upload: a list with one bad entry never
    leaves the good ones public on fal's CDN. Covers an extension that lies about video content."""
    (tmp_path / "fake.mp4").write_bytes(b"this is not a video, whatever the name says" * 4)
    fake = net({})
    with pytest.raises(ValueError, match="not a recognized video"):
        prepare_media_inputs([str(tmp_path / "fake.mp4")], kind="video", managed=managed)
    with pytest.raises(ValueError, match="Could not read source image"):
        prepare_media_inputs([str(png), str(tmp_path / "missing.png")], kind="image", managed=managed)
    assert fake.requests == []


def test_data_urls_are_type_checked_on_the_inline_route(net, wav):
    import base64
    lying = "data:image/png;base64," + base64.b64encode(wav.read_bytes()).decode()
    with pytest.raises(ValueError, match="Could not read source image"):
        prepare_media_inputs([lying], kind="image", managed=False)


def test_data_url_over_the_ingest_cap_still_reaches_fal(net, monkeypatch, png):
    """Under a sandbox, confinement hands host media-cache images over as data: URLs that may exceed the
    50 MiB ingest cap (host files may be 250 MiB). The uploader keeps that larger allowance; the default
    resolver (vision, in-sandbox reads) keeps the ingest cap. Scaled down: ingest cap 32 bytes, PNG 75."""
    import base64

    from tools import image_source
    monkeypatch.setattr(image_source, "_MAX_INGEST_BYTES", 32)
    data_url = "data:image/png;base64," + base64.b64encode(png.read_bytes()).decode()
    with pytest.raises(image_source.SourceTooLarge):
        image_source._resolve_data_url(data_url, image_source._MAX_INGEST_BYTES)
    net({
        ("POST", ROUTE): httpx.Response(200, json={"upload_url": UPLOAD_URL, "file_url": FILE_URL, "expires_at": "x"}),
        ("PUT", UPLOAD_URL): httpx.Response(200),
    })
    assert prepare_media_inputs([data_url], kind="image", managed=True) == [FILE_URL]
    assert prepare_media_inputs([data_url], kind="image", managed=False)[0].startswith("data:image/png;base64,")


def test_inline_route_holds_the_aggregate_budget_past_the_256px_floor(net, tmp_path):
    """16 incompressible 256px alpha PNGs used to come back ~5.6M characters against a 3.5M budget."""
    from tools import fal_media_inputs
    paths = [str(_noise_png(tmp_path / f"r{i}.png", 256)) for i in range(16)]
    out = prepare_media_inputs(paths, kind="image", managed=False)
    assert all(u.startswith("data:image/png;base64,") for u in out)
    assert sum(map(len, out)) <= fal_media_inputs._FAL_INLINE_BUDGET


def test_image_over_the_managed_cap_is_downscaled_before_upload(net, monkeypatch, tmp_path):
    from tools import fal_media_inputs
    monkeypatch.setattr(fal_media_inputs, "_MANAGED_IMAGE_DOWNSCALE_BYTES", 60_000)
    big = _noise_png(tmp_path / "big.png", 512, mode="RGB")
    fake = net({
        ("POST", ROUTE): httpx.Response(200, json={"upload_url": UPLOAD_URL, "file_url": FILE_URL, "expires_at": "x"}),
        ("PUT", UPLOAD_URL): httpx.Response(200),
    })
    assert prepare_media_inputs([str(big)], kind="image", managed=True) == [FILE_URL]
    route, put = fake.requests
    assert json.loads(route.content)["content_type"] == "image/jpeg" and len(put.content) <= 60_000


def test_mixed_kind_batch_validates_every_kind_before_any_upload(net, png, wav, tmp_path):
    """A talking-avatar job's face and speech share one preflight: a bad audio means the face is
    never published; a good pair uploads both with their own sniffed types, in order."""
    from tools.fal_media_inputs import prepare_media_batch
    (tmp_path / "speech.wav").write_bytes(b"definitely not audio" * 8)
    fake = net({})
    with pytest.raises(ValueError, match="Could not read source audio"):
        prepare_media_batch([(str(png), "image"), (str(tmp_path / "speech.wav"), "audio")], managed=True)
    assert fake.requests == []
    fake = net({
        ("POST", ROUTE): httpx.Response(200, json={"upload_url": UPLOAD_URL, "file_url": FILE_URL, "expires_at": "x"}),
        ("PUT", UPLOAD_URL): httpx.Response(200),
    })
    out = prepare_media_batch([(str(png), "image"), ("https://example.com/v.mp4", "video"), (str(wav), "audio")], managed=True)
    assert out == [FILE_URL, "https://example.com/v.mp4", FILE_URL]
    assert [json.loads(r.content)["content_type"] for r in fake.requests if r.method == "POST"] == ["image/png", "audio/wav"]


def test_direct_mixed_batch_counts_only_images_against_the_inline_budget(net, monkeypatch, png, tmp_path):
    """A small face plus a 3 MiB WAV as a data: URL on direct FAL: the audio is uploaded, so it must
    not count toward (or be shrunk by) the 3.5M-character image budget."""
    import wave
    from tools.fal_media_inputs import prepare_media_batch
    speech = tmp_path / "speech.wav"
    with wave.open(str(speech), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(bytes(3 * 1024 * 1024))
    speech_url = "data:audio/wav;base64," + base64.b64encode(speech.read_bytes()).decode()
    uploads = []

    class _Client:
        def upload(self, data, content_type, file_name=None):
            uploads.append((len(data), content_type))
            return "https://v3b.fal.media/files/direct/audio.wav"

    monkeypatch.setattr("tools.fal_media_inputs.import_fal_client", lambda: object())
    monkeypatch.setattr("tools.fal_media_inputs.direct_fal_client", lambda _module: _Client())
    fake = net({})
    face, audio = prepare_media_batch([(str(png), "image"), (speech_url, "audio")], managed=False)
    assert face.startswith("data:image/png;base64,") and base64.b64decode(face.split(",", 1)[1]) == png.read_bytes()
    assert audio == "https://v3b.fal.media/files/direct/audio.wav"
    assert uploads == [(speech.stat().st_size, "audio/wav")] and fake.requests == []


@pytest.mark.parametrize("bad_url", [
    "https://", "https:///speech.wav", "https://[::1/speech.wav", "https://host:99999/speech.wav",
    "https://host:abc/speech.wav", "https://user@host/speech.wav", "https://ho\\st/speech.wav",
])
@pytest.mark.parametrize("managed", [True, False])
def test_malformed_remote_url_fails_the_batch_before_a_local_sibling_is_published(net, monkeypatch, png, bad_url, managed):
    """Remote URLs pass through unfetched, so their syntax is checked while staging: a broken speech
    URL must stop the job before the valid local face goes public. Signed URLs pass untouched."""
    from tools.fal_media_inputs import prepare_media_batch
    monkeypatch.setattr("tools.fal_media_inputs.direct_fal_client",
                        lambda _m: pytest.fail("uploaded before the batch was validated"))
    fake = net({})
    with pytest.raises(ValueError, match="source audio URL is malformed"):
        prepare_media_batch([(str(png), "image"), (bad_url, "audio")], managed=managed)
    assert fake.requests == []
    signed = "https://cdn.example.com/speech.wav?X-Amz-Signature=abc%2Fdef&X-Amz-Expires=600"
    assert prepare_media_batch([(signed, "audio")], managed=managed) == [signed]


@pytest.mark.parametrize(("name", "head", "mime"), [
    ("clip.webm", b"\x1a\x45\xdf\xa3\x9f\x42\x86\x81\x01\x42\x82\x84webm", "video/webm"),
    ("clip", b"\x1a\x45\xdf\xa3\xa3\x42\x86\x81\x01\x42\x82\x88matroska", "video/x-matroska"),
    ("clip", b"RIFF\x00\x10\x00\x00AVI LIST", "video/x-msvideo"),
])
@pytest.mark.parametrize("as_data_url", [False, True])
def test_webm_mkv_avi_are_accepted_by_content(net, tmp_path, name, head, mime, as_data_url):
    from tools.fal_media_inputs import stage_media_batch
    path = tmp_path / name
    path.write_bytes(head + bytes(256))
    source = f"data:application/octet-stream;base64,{base64.b64encode(path.read_bytes()).decode()}" if as_data_url else str(path)
    with stage_media_batch([(source, "video")]) as batch:
        assert batch.staged[0].mime == mime and batch.staged[0].read() == path.read_bytes()


def _peak_bytes_for(paths, monkeypatch):
    """tracemalloc peak while a direct-route video batch is staged and uploaded (sizes recorded only)."""
    import tracemalloc
    sizes = []

    class _Client:
        def upload(self, data, content_type, file_name=None):
            sizes.append(len(data))
            return "https://v3b.fal.media/files/direct/video.mp4"

    monkeypatch.setattr("tools.fal_media_inputs.import_fal_client", lambda: object())
    monkeypatch.setattr("tools.fal_media_inputs.direct_fal_client", lambda _module: _Client())
    import gc
    gc.collect()
    tracemalloc.start()
    try:
        prepare_media_inputs([str(p) for p in paths], kind="video", managed=False)
        return tracemalloc.get_traced_memory()[1], sizes
    finally:
        tracemalloc.stop()


def test_batch_memory_is_one_input_not_the_whole_list(net, monkeypatch, tmp_path):
    """Staging keeps each validated input on anonymous temporary disk, so a long list costs about one
    input of memory. Control: the same measurement over one input."""
    size = 4 * 1024 * 1024
    paths = []
    for n in range(8):
        path = tmp_path / f"clip{n}.mp4"
        path.write_bytes(b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2" + os.urandom(size))
        paths.append(path)
    one, _ = _peak_bytes_for(paths[:1], monkeypatch)
    eight, sizes = _peak_bytes_for(paths, monkeypatch)
    assert sizes == [p.stat().st_size for p in paths]
    # Holding the list would add ~7 inputs over the control; the 2-input slack absorbs allocator and
    # other-thread noise in a loaded parallel run without letting real growth through.
    assert eight < one + 2 * size, (one, eight)
    assert eight < 4 * size, (one, eight)


@pytest.mark.platforms("posix")  # link count and mode are POSIX concepts
def test_staged_inputs_are_anonymous_private_and_released(png):
    from tools.fal_media_inputs import stage_media_inputs
    with stage_media_inputs([str(png), "https://example.com/a.png"], kind="image") as batch:
        (item,) = batch.staged.values()
        info = os.fstat(item.file.fileno())
        assert info.st_nlink == 0 and info.st_mode & 0o077 == 0  # no name on disk, owner-only
        assert item.read() == png.read_bytes() and item.mime == "image/png"
        assert batch.sources[1] == "https://example.com/a.png" and 1 not in batch.staged
    assert item.file.closed


def test_direct_route_uploads_video_with_the_users_fal_key(net, monkeypatch, mp4):
    uploads = []

    class _Client:
        def upload(self, data, content_type, file_name=None):
            uploads.append((data, content_type, file_name))
            return "https://v3b.fal.media/files/direct/clip.mp4"

    monkeypatch.setattr("tools.fal_media_inputs.import_fal_client", lambda: object())
    monkeypatch.setattr("tools.fal_media_inputs.direct_fal_client", lambda _module: _Client())
    fake = net({})
    assert prepare_media_inputs([str(mp4)], kind="video", managed=False) == ["https://v3b.fal.media/files/direct/clip.mp4"]
    assert uploads == [(mp4.read_bytes(), "video/mp4", "video.mp4")] and fake.requests == []


def test_storage_refusing_the_put_is_an_error_not_a_dangling_file_url(net, png):
    net({
        ("POST", ROUTE): httpx.Response(200, json={"upload_url": UPLOAD_URL, "file_url": FILE_URL, "expires_at": "x"}),
        ("PUT", UPLOAD_URL): httpx.Response(403),
    })
    with pytest.raises(ValueError, match="HTTP 403"):
        prepare_media_inputs([str(png)], kind="image", managed=True)


@pytest.mark.parametrize("failing", ["route", "put", "complete"])
def test_unreachable_gateway_or_storage_is_an_error_naming_the_step(net, png, failing):
    """A timeout or dropped connection at any step fails the input with a ValueError (which generate() turns into an
    error response), naming the step and never echoing a presigned URL."""
    complete = "https://v3b.fal.media/files/b/up/still.png/multipart/complete?signature=secret"
    part = "https://v3b.fal.media/files/b/up/still.png/multipart/1?signature=secret"
    answer = {"upload_url": UPLOAD_URL, "file_url": FILE_URL, "expires_at": "x"}
    if failing == "complete":
        answer["multipart"] = {"part_size_bytes": 10 ** 6, "part_urls": [part], "complete_url": complete}

    def boom(request):
        raise httpx.ReadTimeout("timed out", request=request)
    routes = {("POST", ROUTE): boom if failing == "route" else httpx.Response(200, json=answer),
              ("PUT", UPLOAD_URL): boom if failing == "put" else httpx.Response(200),
              ("PUT", part): httpx.Response(200, headers={"ETag": "e1"}),
              ("POST", complete): boom}
    net(routes)

    with pytest.raises(ValueError) as caught:
        prepare_media_inputs([str(png)], kind="image", managed=True)
    message = str(caught.value)
    assert "ReadTimeout" in message and ("gateway" in message if failing == "route" else "fal storage" in message)
    assert "signature" not in message


def test_unreadable_local_file_is_refused_before_any_request(net, tmp_path):
    fake = net({})
    with pytest.raises(ValueError, match="Could not read source image"):
        prepare_media_inputs([str(tmp_path / "missing.png")], kind="image", managed=True)
    assert fake.requests == []


def test_direct_route_inlines_local_files_without_any_request(net, png):
    fake = net({})
    out = prepare_media_inputs([str(png), "https://example.com/a.png"], kind="image", managed=False)
    assert out[0].startswith("data:image/png;base64,")
    assert out[1] == "https://example.com/a.png"
    assert fake.requests == []


@pytest.mark.parametrize("managed", [True, False])
def test_mixed_kind_batch_validates_every_input_before_the_first_upload(net, png, wav, tmp_path, managed):
    """An avatar's face (image) and speech (audio) are one job: a bad speech file must not leave the
    face public on fal's CDN, and a valid pair keeps its order and per-kind routing."""
    from tools.fal_media_inputs import prepare_media_batch
    (tmp_path / "speech.mp3").write_bytes(b"not audio at all" * 8)
    fake = net({})
    with pytest.raises(ValueError, match="source audio"):
        prepare_media_batch([(str(png), "image"), (str(tmp_path / "speech.mp3"), "audio")], managed=managed)
    with pytest.raises(ValueError, match="source audio is empty"):
        prepare_media_batch([(str(png), "image"), ("  ", "audio")], managed=managed)
    assert fake.requests == []
    if not managed:  # direct: the face inlines, a public speech URL passes through untouched
        face, speech = prepare_media_batch([(str(png), "image"), ("https://e.com/a.mp3", "audio")], managed=False)
        assert face.startswith("data:image/png;base64,") and speech == "https://e.com/a.mp3"
        assert fake.requests == []

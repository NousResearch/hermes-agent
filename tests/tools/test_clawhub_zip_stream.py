"""Bound the archive before extraction, without buffering response.content."""

from contextlib import contextmanager
import io
import struct
import tracemalloc
import warnings
import zipfile
import zlib

import httpx
import pytest

from tools import skills_hub_clawhub as clawhub


def _archive():
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("SKILL.md", "# A normal skill")
    return data.getvalue()


def _mock_download(monkeypatch, data, headers):
    responses = []

    @contextmanager
    def stream(*args, **kwargs):
        response = httpx.Response(200, headers=headers, stream=httpx.ByteStream(data))
        responses.append(response)
        try:
            yield response
        finally:
            response.close()

    monkeypatch.setattr(clawhub, "_guarded_http_stream", stream, raising=False)
    monkeypatch.setattr(clawhub.httpx, "get", lambda *a, **k: httpx.Response(200, headers=headers, content=data))
    return responses


@pytest.mark.parametrize("declared", [None, "1", "invalid", "-1"])
def test_actual_stream_size_enforces_cap_despite_header(monkeypatch, declared):
    data = _archive()
    _mock_download(monkeypatch, data, {} if declared is None else {"content-length": declared})
    monkeypatch.setattr(clawhub.ClawHubSource, "ZIP_DOWNLOAD_MAX_BYTES", len(data) - 1, raising=False)
    assert clawhub.ClawHubSource()._download_zip("example", "1") == {}


def test_exact_limit_stream_extracts_without_content_access_and_closes(monkeypatch):
    data = _archive()
    responses = _mock_download(monkeypatch, data, {})
    monkeypatch.setattr(clawhub.ClawHubSource, "ZIP_DOWNLOAD_MAX_BYTES", len(data), raising=False)
    assert clawhub.ClawHubSource()._download_zip("example", "1") == {"SKILL.md": "# A normal skill"}
    assert len(responses) == 1 and responses[0].is_closed


def test_declared_oversize_does_not_read_body(monkeypatch):
    responses = _mock_download(monkeypatch, b"", {"content-length": "101"})
    monkeypatch.setattr(clawhub.ClawHubSource, "ZIP_DOWNLOAD_MAX_BYTES", 100)
    monkeypatch.setattr(httpx.Response, "iter_bytes", lambda *a, **k: pytest.fail("read oversized body"))
    assert clawhub.ClawHubSource()._download_zip("example", "1") == {}
    assert responses[0].is_closed


def _zip_of(members):
    data = io.BytesIO()
    with warnings.catch_warnings(), zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as archive:
        warnings.simplefilter("ignore", UserWarning)  # "Duplicate name": some archives repeat on purpose
        for name, text in members:
            archive.writestr(name, text)
    return data.getvalue()


def _extract(monkeypatch, members):
    data = _zip_of(members)
    assert len(data) < clawhub.ClawHubSource.ZIP_DOWNLOAD_MAX_BYTES  # passes the wire cap
    _mock_download(monkeypatch, data, {})
    return clawhub.ClawHubSource()._download_zip("example", "1")


def _inflating(cap):
    # ~120 KB on the wire inflating to more than the 25 MB the download itself may carry.
    per_member = 400_000  # under the per-file skip, so every member is kept
    return [(f"references/r{i}.md", "a" * per_member) for i in range(cap // per_member + 1)]


def _duplicate_names(cap):
    # Tiny entries whose names are repeated later by oversized ones: the loop counts (and keeps) the
    # tiny entry, skips the oversized duplicate, and a by-name read would return the duplicate's bytes.
    names = [f"references/r{i}.md" for i in range(cap // 600_000 + 1)]
    return [(n, "x") for n in names] + [(n, "a" * 600_000) for n in names]


@pytest.mark.parametrize("shape", [_inflating, _duplicate_names])
def test_decompressed_text_never_exceeds_the_download_cap(monkeypatch, shape):
    cap = clawhub.ClawHubSource.ZIP_DOWNLOAD_MAX_BYTES
    files = _extract(monkeypatch, [("SKILL.md", "# s")] + shape(cap))
    assert sum(len(text) for text in files.values()) <= cap


def test_member_count_is_bounded_and_normal_bundles_extract_intact(monkeypatch):
    cap = clawhub.ClawHubSource.ZIP_EXTRACT_MAX_MEMBERS
    files = _extract(monkeypatch, [("SKILL.md", "# s")] + [(f"references/r{i}.md", "x") for i in range(cap)])
    assert len(files) <= cap
    normal = {"SKILL.md": "# s", "references/a.md": "a"}
    assert _extract(monkeypatch, list(normal.items())) == normal


def test_archive_over_a_bound_is_refused_whole_and_one_at_the_bound_is_kept(monkeypatch):
    cap = clawhub.ClawHubSource.ZIP_EXTRACT_MAX_MEMBERS
    tiny = [(f"references/r{i}.md", "x") for i in range(cap)]
    assert _extract(monkeypatch, [("SKILL.md", "# s")] + tiny) == {}
    assert len(_extract(monkeypatch, tiny)) == cap
    assert _extract(monkeypatch, [("SKILL.md", "# s")] + _inflating(clawhub.ClawHubSource.ZIP_DOWNLOAD_MAX_BYTES)) == {}


def test_repeated_name_yields_the_entry_that_was_measured(monkeypatch):
    members = [("SKILL.md", "# s"), ("references/a.md", "x"), ("references/a.md", "a" * 600_000)]
    assert _extract(monkeypatch, members) == {"SKILL.md": "# s", "references/a.md": "x"}


def _understated(real_size):
    """Archive whose second member declares 1 byte over a deflate stream of ``real_size`` bytes."""
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("SKILL.md", "# s")
        archive.writestr("references/big.md", "a" * real_size)
    raw = bytearray(data.getvalue())
    crc, one = struct.pack("<I", zlib.crc32(b"a")), struct.pack("<I", 1)
    local = raw.index(b"PK\x03\x04", 4)  # second local header: crc at +14, declared size at +22
    central = raw.index(b"PK\x01\x02", raw.index(b"PK\x01\x02") + 4)  # second central record: +16, +24
    raw[local + 14:local + 18], raw[local + 22:local + 26] = crc, one
    raw[central + 16:central + 20], raw[central + 24:central + 28] = crc, one
    return bytes(raw)


def test_member_is_not_inflated_past_its_declared_size(monkeypatch):
    real_size = 64 * 1024 * 1024
    _mock_download(monkeypatch, _understated(real_size), {})
    tracemalloc.start()
    try:
        files = clawhub.ClawHubSource()._download_zip("example", "1")
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert files == {"SKILL.md": "# s", "references/big.md": "a"}
    assert peak < real_size // 4


@pytest.mark.parametrize("method", [zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA])
def test_member_packed_with_another_method_is_left_out(monkeypatch, method):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("SKILL.md", "# s")
        archive.writestr("references/other.md", "a" * 4096, compress_type=method)
    _mock_download(monkeypatch, data.getvalue(), {})
    assert clawhub.ClawHubSource()._download_zip("example", "1") == {"SKILL.md": "# s"}


def test_rate_limit_exhaustion_closes_responses_and_sleeps_only_between_attempts(monkeypatch):
    responses = []
    delays = []

    @contextmanager
    def stream(*args, **kwargs):
        response = httpx.Response(429, headers={"retry-after": ["-1", "1000", "invalid"][len(responses)]})
        responses.append(response)
        try:
            yield response
        finally:
            response.close()

    monkeypatch.setattr(clawhub, "_guarded_http_stream", stream)
    monkeypatch.setattr(clawhub.time, "sleep", delays.append)
    assert clawhub.ClawHubSource()._download_zip("example", "1") == {}
    assert delays == [0, 15]
    assert len(responses) == 3 and all(response.is_closed for response in responses)


@pytest.mark.parametrize("destination", ["https://download.example/bundle", "http://127.0.0.1/private", "https://blocked.example/bundle"])
def test_stream_rechecks_redirect_policy_and_closes_clients(monkeypatch, destination):
    from tools import skills_hub
    from utils import url_safety

    requests = []
    clients = []

    def respond(request):
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(302, headers={"location": destination})
        return httpx.Response(200, content=b"bundle")

    def client(**kwargs):
        result = httpx.Client(transport=httpx.MockTransport(respond), **kwargs)
        clients.append(result)
        return result

    monkeypatch.setattr(url_safety, "create_ssrf_safe_client", client)
    monkeypatch.setattr(skills_hub, "is_safe_url", lambda url: "127.0.0.1" not in url)
    monkeypatch.setattr(skills_hub, "check_website_access", lambda url: {"host": "blocked.example", "rule": "test"} if "blocked.example" in url else None)
    with skills_hub._guarded_http_stream("https://api.example/download", params={"slug": "secret"}) as response:
        if "download.example" in destination:
            assert response.read() == b"bundle"
            assert str(requests[1].url) == destination
        else:
            assert response is None
            assert len(requests) == 1
    assert requests[0].url.params["slug"] == "secret"
    assert clients and all(client.is_closed for client in clients)

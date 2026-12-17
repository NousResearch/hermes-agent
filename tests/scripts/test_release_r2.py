# tests/scripts/test_release_r2.py — contract tests for the Python R2
# release transport (port of tests-js/r2-release.test.mjs). The SigV4
# vectors pin the signer against botocore (the reference implementation,
# 1.43.81) at a FIXED timestamp/creds, so the expected values are
# reproducible fixtures rather than self-consistency:
#   - get-vanilla        generic signer (no x-amz-content-sha256), example.com
#   - r2-put-payload     S3 signer, payload hash signed, region auto
#   - r2-list            S3 signer, ListObjectsV2 with query params
#   - r2-delete          S3 signer, region auto
# The get-vanilla case also reproduces the public aws-sig-v4-test-suite
# request shape (verified by independent spec computation).
#
# Protocol behavior (put/finalize/prune) is tested against a REAL loopback
# HTTP server (http.server on 127.0.0.1) — no fabricated backend output.

from __future__ import annotations

import base64
import hashlib
import html
import http.client
import os
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest
from defusedxml import ElementTree as SafeET

from scripts.releases import r2
from scripts.releases.r2 import (
    auth_header,
    canonical_query,
    canonical_request,
    channel_page_key_for,
    commit_page_key_for,
    commit_prefix_for,
    encode_key_path,
    feed_referenced_keys,
    public_base_url,
    public_url_for,
    referenced_feed_bundle_filenames,
    rfc3986_encode,
    stale_feed_bundle_keys,
)

from scripts.releases.r2_scope import R2Scope, channel_public_base

AKID = "AKIDEXAMPLE"
SECRET = "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY"
NOW = "20150830T123600Z"
EMPTY_SHA = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


def _auth(**kwargs):
    kwargs.setdefault("access_key_id", AKID)
    kwargs.setdefault("secret_key", SECRET)
    kwargs.setdefault("now", NOW)
    return auth_header(**kwargs)


def test_disposable_scope_streams_lists_and_never_touches_production(r2_server, tmp_path, monkeypatch):
    monkeypatch.setenv("R2_DISPOSABLE_RUN", "98765")
    monkeypatch.setenv("GITHUB_REPOSITORY_ID", "12345")
    scope = R2Scope.configured()
    root = f"http://127.0.0.1:{r2_server.server_port}/hermes-releases"
    monkeypatch.setenv("CLOUDFLARE_R2_PUBLIC_URL", root)
    key = "releases/channel-builds/" + "a" * 32 + "/payload.bin"
    r2_server.store[key] = (b"production sentinel", '"production"')
    path = tmp_path / "payload.bin"
    payload = b"x" * (5 * 1024 * 1024 + 1)
    path.write_bytes(payload)
    creds, base, bucket = r2.credentials()
    r2.put_object(creds, base, bucket, key, path, NOW, "application/octet-stream",
                  {"If-None-Match": "*"}, multipart_part_size=5 * 1024 * 1024)
    # Same immutable bytes are reusable, but only inside this run's prefix.
    r2.put_object(creds, base, bucket, key, path, NOW, None, {"If-None-Match": "*"})
    assert r2.get_object(creds, base, bucket, key, NOW) == payload.decode()
    digest = hashlib.sha256(payload).hexdigest()
    r2.download_object(creds, base, bucket, key, tmp_path / "signed", NOW,
                       expected_size=len(payload), expected_sha256=digest)
    r2.download_public_object(channel_public_base(), key, tmp_path / "public",
                              expected_size=len(payload), expected_sha256=digest)
    assert (tmp_path / "signed").read_bytes() == (tmp_path / "public").read_bytes() == payload
    assert r2.list_objects(prefix="releases/")["keys"] == [key]
    assert r2_server.store[key][0] == b"production sentinel"
    assert r2_server.store[scope.key(key)][0] == payload
    for method, url, headers in r2_server.requests:
        parsed = urlsplit(url)
        if parsed.query and "list-type" in parsed.query:
            assert parsed.path == "/hermes-releases"
            assert parse_qs(parsed.query)["prefix"] == [scope.prefix + "releases/"]
        else:
            assert parsed.path.startswith("/hermes-releases/" + scope.prefix)
        if method != "GET" or headers.get("authorization"):
            assert headers["authorization"].startswith("AWS4-HMAC-SHA256 ")
    before = list(r2_server.requests)
    for bad in ("../escape", "/releases/x", "releases/%2e%2e/x", "releases//x"):
        with pytest.raises(ValueError):
            r2.put_object(creds, base, bucket, bad, b"x", NOW, None)
    with pytest.raises(ValueError, match="bucket"):
        r2.list_objects(creds=creds, base=base, bucket=bucket + "/ci-disposable")
    with pytest.raises(ValueError, match="escaped"):
        scope.logical_key("releases/channels/stable.json")
    for bad in (root, "https://elsewhere.example", root + "/ci-disposable/999/98765-1"):
        with pytest.raises(ValueError, match="authority"):
            channel_public_base(bad)
    monkeypatch.setenv("R2_DISPOSABLE_RUN", "../production")
    with pytest.raises(ValueError):
        r2.put_object(creds, base, bucket, key, b"x", NOW, None)
    monkeypatch.delenv("R2_DISPOSABLE_RUN")
    # Scoping is opt-in via R2_DISPOSABLE_RUN alone: there is no fork isolation
    # to assert after the fork-conditional dispatch was dropped.
    assert r2_server.requests == before
    from scripts.releases.channel_disposable import probe
    from scripts.releases.channels import ChannelPublisher, R2ChannelStore
    unscoped = ChannelPublisher(R2ChannelStore(creds, base, bucket), "fixture/fork", root,
                                authorize=lambda *_: None)
    with pytest.raises(ValueError, match="disposable"):
        probe(unscoped, "a" * 40, "1.2.3", "b" * 40)
    assert r2_server.requests == before


# ── SigV4 vectors ───────────────────────────────────────────────────────────

@pytest.mark.parametrize('method,path,query,payload,scope,signature', [
    ('GET', '/', {}, EMPTY_SHA, 'us-east-1/service',
     '33399fd3d4a9d6104710c7c04005f7c959f8b1f8bf41b823587ed36b079e453f'),
    ('PUT', '/hermes-releases/HermesBundled-0.28.0-win-x64.msix', {},
     '44ce7dd67c959e0d3524ffac1771dfbba87d2b6b4b4e99e42034a8b803f8b072', 'auto/s3',
     '05ba50acfb54042fac330848af50877e5fb477c4f2063c2f77f9cc80855eb1e9'),
    ('GET', '/hermes-releases', {'list-type': '2', 'prefix': 'HermesBundled-0.28.0-', 'max-keys': '1000'},
     EMPTY_SHA, 'auto/s3', '3ec423c452a318664c85fbcc25667ad07201aedce688e3bb6b345b4baaa39d90'),
    ('DELETE', '/hermes-releases/HermesBundled-0.28.0+canary.20260818T000000Z-win-arm64.msix', {},
     EMPTY_SHA, 'auto/s3', '40dba7bf7356837cf496d950605dfc2c62d82ca2b30aa45c8c0dc8dab7bc1bd1'),
])
def test_independent_sigv4_vectors(method, path, query, payload, scope, signature):
    host = 'example.com' if scope == 'us-east-1/service' else 'abc123.r2.cloudflarestorage.com'
    headers = {'host': host, 'x-amz-date': NOW}
    signed = 'host;x-amz-date'
    if scope == 'auto/s3':
        headers['x-amz-content-sha256'] = payload
        signed = 'host;x-amz-content-sha256;x-amz-date'
    encoded = canonical_query(query)
    if query:
        assert encoded == 'list-type=2&max-keys=1000&prefix=HermesBundled-0.28.0-'
    region, service = scope.split('/')
    assert _auth(method=method, host=host, path=path, query=encoded, headers=headers,
                 payload_hash=payload, region=region, service=service) == (
        f'AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/{scope}/aws4_request, '
        f'SignedHeaders={signed}, Signature={signature}')


# ── Encoding / layout helpers ───────────────────────────────────────────────

def test_rfc3986_encode_escapes_the_aws_reserved_set_keeps_unreserved():
    assert rfc3986_encode("HermesBundled-0.28.0-win-x64.msix") == "HermesBundled-0.28.0-win-x64.msix"
    assert rfc3986_encode("a b!'()*c") == "a%20b%21%27%28%29%2Ac"


def test_encode_key_path_encodes_segment_wise_preserves_separators():
    assert encode_key_path("HermesBundled-0.28.0-win-x64.msix") == "HermesBundled-0.28.0-win-x64.msix"
    assert encode_key_path("a b/c d") == "a%20b/c%20d"



def test_relative_artifact_path_rejects_windows_reserved_names_without_ntpath(monkeypatch):
    """Windows-reserved names must be rejected even when ntpath.isreserved
    does not exist (release CI legs run on system Pythons older than 3.13;
    commit-builds-summary crashed on the bare AttributeError)."""
    import ntpath

    # Simulate a pre-3.13 ntpath: isreserved absent, as on the ubuntu-24.04
    # system Python the release workflows run on. Red on the old code, which
    # called ntpath.isreserved unconditionally.
    monkeypatch.delattr(ntpath, "isreserved", raising=False)

    def check(bad):
        with pytest.raises(ValueError, match="Invalid release artifact path"):
            r2.relative_artifact_path(bad)

    # DOS device stems in every dotted form, in every component.
    for bad in ("nul", "NUL.txt", "con.tar.gz", "desktop/aux.js", "com1",
                "lpt9.zip", "a/prn.gz", "COM¹.txt", "x/CONOUT$/y"):
        check(bad)
    # Trailing dots and spaces are reserved on Windows (internal ones are not).
    for bad in ("foo.", "foo ", "dir/foo.", "dir/foo..", "dir/foo .tar.gz."):
        check(bad)
    # Real artifact names, including the nested Termux receipt shape, pass.
    for good in ("app.msix", "deb/pool/hermes_0.28.0_aarch64.deb",
                 "HermesBundled-0.28.0-win-x64.msix", "key.asc", "com10.txt",
                 "xcom1.tar.gz", "hermes-agent-setup.exe"):
        assert r2.relative_artifact_path(good) == good



def test_download_page_keys_and_public_urls():
    assert channel_page_key_for("stable") == "releases/stable/index.html"
    assert channel_page_key_for("canary") == "releases/canary/index.html"
    assert r2.channel_dmg_key_for("stable") == "releases/darwin/stable/HermesBundled-mac-arm64.dmg"
    commit = "a" * 40
    assert commit_page_key_for(commit) == f"releases/commit/{commit}/index.html"
    assert commit_prefix_for(commit) == f"releases/commit/{commit}/"
    assert public_url_for("https://cdn.example.com/", "releases/tag/v1/Hermes-1-x64.msix") == (
        "https://cdn.example.com/releases/tag/v1/Hermes-1-x64.msix"
    )
    # Segment-wise encoding: spaces and non-ASCII survive a link.
    assert public_url_for("https://cdn.example.com", "a b/\u00fc.msix") == (
        "https://cdn.example.com/a%20b/%C3%BC.msix"
    )


def test_public_base_url_precedence(monkeypatch):
    # Explicit value, then $CLOUDFLARE_R2_PUBLIC_URL, then the documented
    # production origin — so a local command always names a real page.
    monkeypatch.delenv("CLOUDFLARE_R2_PUBLIC_URL", raising=False)
    assert public_base_url() == "https://hermes-assets.nousresearch.com"
    monkeypatch.setenv("CLOUDFLARE_R2_PUBLIC_URL", "https://cdn.example.com")
    assert public_base_url() == "https://cdn.example.com"
    assert public_base_url("https://explicit.example.com/") == "https://explicit.example.com"


def test_channel_public_base_defaults_to_production(monkeypatch):
    # Unscoped channel administration names the same documented production
    # origin the commit-build path falls back to; the public URL is not a
    # secret, so a local command should not have to hand-set it.
    monkeypatch.delenv("CLOUDFLARE_R2_PUBLIC_URL", raising=False)
    monkeypatch.delenv("R2_DISPOSABLE_RUN", raising=False)
    assert channel_public_base() == "https://hermes-assets.nousresearch.com"
    monkeypatch.setenv("CLOUDFLARE_R2_PUBLIC_URL", "https://cdn.example.com")
    assert channel_public_base() == "https://cdn.example.com"
    assert channel_public_base("https://explicit.example.com/") == "https://explicit.example.com"


@pytest.mark.parametrize('key,content_type,immutable', [
    ('releases/tag/v1.2.3/app.msix', 'application/msix', None),
    ('releases/tag/v1.2.3/app.msixbundle', 'application/msixbundle', None),
    ('releases/win32/stable/X.APPINSTALLER', 'application/appinstaller', None),
    ('releases/win32/stable/stable.appinstaller', 'application/appinstaller', False),
    ('releases/stable/INDEX.HTML', 'text/html; charset=utf-8', False),
    ('releases/canary/index.html', 'text/html; charset=utf-8', False),
    (f'releases/commit/{"a" * 40}/index.html', 'text/html; charset=utf-8', False),
    ('releases/tag/v1.2.3/app.dmg', None, None),
    ('releases/darwin/stable/HermesBundled-mac-arm64.dmg', None, False),
    ('releases/tag/v1.2.3/latest-mac.yml', None, None),
    ('releases/termux/canary/key.asc', 'text/plain', False),
    ('releases/termux/canary/dists/hermes-canary/InRelease', 'text/plain', False),
    ('releases/termux/canary/dists/hermes-canary/Release', 'text/plain', False),
    ('releases/termux/canary/dists/hermes-canary/main/binary-aarch64/Packages.gz', 'application/gzip', False),
    ('releases/termux/canary/dists/hermes-canary/main/binary-aarch64/by-hash/SHA256/abcd', None, True),
    ('releases/termux/canary/pool/h/package.deb', 'application/vnd.debian.binary-package', True),
])
def test_object_headers_on_real_upload(tmp_path, r2_server, key, content_type, immutable):
    file = tmp_path / 'content'
    file.write_bytes(b'header transport fixture')
    r2.put(tag='', key=key, file=file, key_is_full=True)
    assert r2_server.store[key][0] == file.read_bytes()
    headers = next(headers for method, _, headers in r2_server.requests if method == 'PUT')
    assert headers.get('Content-Type') == content_type
    assert headers.get('Cache-Control') == {None: None, False: 'no-store', True: 'public, max-age=31536000, immutable'}[immutable]


def test_canonical_request_reads_mixed_case_header_values():
    # Regression: the canonical line must carry the VALUE of a mixed-case
    # header ('Content-Type'), never a placeholder.
    host = "abc123.r2.cloudflarestorage.com"
    body_hash = "44ce7dd67c959e0d3524ffac1771dfbba87d2b6b4b4e99e42034a8b803f8b072"
    headers = {
        "host": host,
        "x-amz-date": NOW,
        "x-amz-content-sha256": body_hash,
        "Content-Type": "application/msix",
    }
    canon = canonical_request(
        "PUT", "/hermes-releases/HermesBundled-0.28.0-win-x64.msix", "", headers, body_hash
    )
    assert "content-type:application/msix" in canon
    assert "undefined" not in canon
    assert "content-type;host;x-amz-content-sha256;x-amz-date" in canon


# ── C22: canary feed-dir retention (fail-closed, keep-days grace) ───────────

CANARY_FEED_XML = (
    '<?xml version="1.0" encoding="utf-8"?>\n'
    '<AppInstaller Uri="https://r2.example/releases/win32/canary/canary.appinstaller" '
    'Version="0.27.2.9" xmlns="http://schemas.microsoft.com/appx/appinstaller/2017/2">\n'
    '  <MainPackage Name="NousResearch.HermesBundled" Publisher="CN=..." Version="0.27.2.9" '
    'Uri="https://r2.example/releases/win32/canary/HermesBundled-0.27.2.9-win.msixbundle" />\n'
    "</AppInstaller>\n"
)


def test_referenced_feed_bundle_filenames_reads_main_package_only():
    names = referenced_feed_bundle_filenames(CANARY_FEED_XML)
    assert names == ["HermesBundled-0.27.2.9-win.msixbundle"]
    # The AppInstaller ROOT Uri (the feed pointer itself) must NOT count.
    assert "canary.appinstaller" not in names
    assert referenced_feed_bundle_filenames("") == []
    assert referenced_feed_bundle_filenames("<html>ServiceUnavailable</html>") == []
    # A bundle Uri OUTSIDE MainPackage/MainBundle is not a reference.
    assert referenced_feed_bundle_filenames('<Foo Uri="https://x/HermesBundled-1.0.0-win.msixbundle" />') == []


def test_feed_referenced_keys_protects_bundle_and_absolute_tag_uris():
    tag_feed = CANARY_FEED_XML.replace(
        'Uri="https://r2.example/releases/win32/canary/HermesBundled-0.27.2.9-win.msixbundle"',
        'Uri="https://r2.example/releases/tag/canary.20260829T000000Z-v0.27.2/HermesBundled-0.27.2-win-x64.msix"',
    )
    keys = feed_referenced_keys("releases/win32/canary", tag_feed)
    assert "releases/win32/canary/HermesBundled-0.27.2-win-x64.msix" in keys
    assert "releases/tag/canary.20260829T000000Z-v0.27.2/HermesBundled-0.27.2-win-x64.msix" in keys


CANARY_DIR = "releases/win32/canary"
CUTOFF_MS = 1787356800  # 2026-08-21T00:00:00Z


@pytest.mark.parametrize("unknown", [None, float("nan"), float("inf")])
def test_stale_feed_bundle_keys_missing_lastmodified_keeps_object(unknown):
    keys = [f'{CANARY_DIR}/unreferenced.msixbundle']
    metadata = {key: unknown for key in keys}
    doomed = stale_feed_bundle_keys(keys, {CANARY_DIR: [CANARY_FEED_XML]}, metadata, CUTOFF_MS)
    assert doomed == []
    assert stale_feed_bundle_keys(keys, {CANARY_DIR: [None]}, {keys[0]: 0}, CUTOFF_MS) == []


# ── Real loopback HTTP protocol tests ───────────────────────────────────────

class _R2StubHandler(BaseHTTPRequestHandler):
    """Minimal R2-shaped backend: in-memory objects, records requests."""

    server_version = "r2-stub/1"

    def log_message(self, *args):  # keep test output clean
        pass

    def _key(self):
        from urllib.parse import unquote, urlsplit

        path = unquote(urlsplit(self.path).path)
        return path.split("/", 2)[2] if path.count("/") >= 2 else path.lstrip("/")

    def _stored_metadata(self) -> dict[str, str]:
        out = {}
        for name in ("Content-Type", "Cache-Control", "Content-Disposition"):
            value = self.headers.get(name)
            if value is not None:
                out[name] = value
        for name, value in self.headers.items():
            if name.lower().startswith("x-amz-meta-"):
                out[name.lower()] = value
        return out

    def do_GET(self):
        store = self.server.store  # type: ignore[attr-defined]
        self.server.requests.append(("GET", self.path, dict(self.headers)))  # type: ignore[attr-defined]
        if "list-type=2" in self.path:
            body = self.server.listing_xml(parse_qs(urlsplit(self.path).query))  # type: ignore[attr-defined]
            self._send(200, body, {"content-type": "application/xml"})
            return
        key = self._key()
        if key in store:
            body, etag = store[key]
            headers = {**self.server.metadata.get(key, {}), "etag": etag}  # type: ignore[attr-defined]
            if range_header := self.headers.get("Range"):
                match = re.fullmatch(r"bytes=(\d+)-(\d+)", range_header.strip())
                if match:
                    start, end = int(match.group(1)), int(match.group(2))
                    end = min(end, len(body) - 1)
                    headers["content-range"] = f"bytes {start}-{end}/{len(body)}"
                    self._send(206, body[start:end + 1], headers)
                    return
                headers["content-range"] = f"bytes 0-0/{len(body)}"
                self._send(206, body[:1], headers)
                return
            self._send(200, body, headers)
        else:
            self._send(404, b"NoSuchKey")

    def do_HEAD(self):
        self.server.requests.append(("HEAD", self.path, dict(self.headers)))  # type: ignore[attr-defined]
        key = self._key()
        if key in self.server.store:  # type: ignore[attr-defined]
            body, etag = self.server.store[key]  # type: ignore[attr-defined]
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("ETag", etag or '"abc"')
            for name, value in self.server.metadata.get(key, {}).items():  # type: ignore[attr-defined]
                self.send_header(name, value)
            self.end_headers()
        else:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

    def _handle_copy(self, key: str) -> None:
        from urllib.parse import unquote

        server = self.server  # type: ignore[attr-defined]
        copy_source = self.headers["x-amz-copy-source"]
        if not copy_source.startswith("/"):
            return self._send(400, b"<Error><Code>InvalidArgument</Code></Error>")
        parts = unquote(copy_source).split("/", 2)
        dest_bucket = unquote(urlsplit(self.path).path).split("/", 2)[1]
        if len(parts) < 3 or parts[1] != dest_bucket:
            return self._send(404, b"<Error><Code>NoSuchBucket</Code></Error>")
        src_key = parts[2]
        if src_key not in server.store:
            return self._send(404, b"<Error><Code>NoSuchKey</Code></Error>")
        src_body, src_etag = server.store[src_key]
        if self.headers.get("x-amz-copy-source-if-match") and self.headers["x-amz-copy-source-if-match"] != src_etag:
            return self._send(412, b"<Error><Code>PreconditionFailed</Code></Error>")
        server.copy_attempts += 1
        if server.copy_failure == "unavailable":
            return self._send(503, b"<Error><Code>ServiceUnavailable</Code></Error>")
        if server.copy_failure == "dropped" and server.copy_attempts == 1:
            self.close_connection = True
            return None
        if server.copy_failure == "denied" or (server.copy_failure == "transient" and server.copy_attempts == 1):
            code = "AccessDenied" if server.copy_failure == "denied" else "InternalError"
            return self._send(200, f"<Error><Code>{code}</Code></Error>")
        etag = f'"{hashlib.md5(src_body, usedforsecurity=False).hexdigest()}"'
        server.store[key] = (src_body, etag)
        directive = (self.headers.get("x-amz-metadata-directive") or "COPY").upper()
        if directive == "REPLACE":
            server.metadata[key] = self._stored_metadata()
        else:
            server.metadata[key] = dict(server.metadata.get(src_key, {}))
        if key == getattr(server, "corrupt_put", None):
            server.store[key] = (src_body + b"!", '"corrupt"')
        self._send(
            200,
            f'<CopyObjectResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/"><ETag>{etag}</ETag></CopyObjectResult>',
            {"content-type": "application/xml"},
        )

    def do_PUT(self):
        server = self.server  # type: ignore[attr-defined]
        server.requests.append(("PUT", self.path, dict(self.headers)))
        length = int(self.headers.get("Content-Length", "0"))
        data = self.rfile.read(length) if length else b""
        if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
            data = self._read_chunked()
        key = self._key()
        query = parse_qs(urlsplit(self.path).query)
        if key == getattr(server, 'fail_put', None):
            return self._send(400, b'Interrupted upload')
        if "x-amz-copy-source" in self.headers:
            return self._handle_copy(key)
        if "partNumber" in query:
            state = server.multipart
            assert query["uploadId"] == ["a+/="]
            assert self.headers["x-amz-content-sha256"] == hashlib.sha256(data).hexdigest()
            number = int(query["partNumber"][0])
            state.attempts[number] = state.attempts.get(number, 0) + 1
            if state.failure == "part":
                return self._send(400, b"InvalidRequest")
            if state.attempts[number] <= state.outage.get(number, 0):
                # A dropped link: no response at all, as a runner losing its network sees it.
                self.close_connection = True
                return
            if number == 2 and state.attempts[number] == 1:
                return self._send(503, b"")
            etag = '"' + hashlib.md5(data, usedforsecurity=False).hexdigest() + '"'
            state.parts[number] = (data, etag)
            return self._send(200, b"", {"ETag": etag})
        if self.headers.get("If-None-Match") == "*" and key in server.store:
            self._send(412, b"Precondition Failed")
            return
        if self.headers.get('If-Match') and key == getattr(server, 'race_key', None):
            server.store[key] = (server.store[key][0], '"raced"')
        if self.headers.get("If-Match") and self.headers["If-Match"] != server.store.get(key, (b"", None))[1]:
            self._send(412, b"Precondition Failed")
            return
        server.store[key] = (data, self.headers.get("If-Match", '"new"'))
        server.metadata[key] = self._stored_metadata()
        if key == getattr(server, 'corrupt_put', None):
            # Keep HEAD size verification valid; only the readback content lies.
            server.store[key] = (b'x' * len(data), '"corrupt"')
        self._send(200, b"")

    def do_POST(self):
        server, state = self.server, self.server.multipart
        server.requests.append(("POST", self.path, dict(self.headers)))
        query = parse_qs(urlsplit(self.path).query, keep_blank_values=True)
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        assert self.headers["x-amz-content-sha256"] == hashlib.sha256(body).hexdigest()
        key = self._key()
        if "uploads" in query:
            state.created += 1
            state.parts = {}
            if state.reject_existing and key in server.store:
                return self._send(412, b"")
            return self._send(200, b'<InitiateMultipartUploadResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/"><UploadId>a+/=</UploadId></InitiateMultipartUploadResult>')
        assert query["uploadId"] == ["a+/="]
        state.completed += 1
        if state.failure == "complete" or (state.failure == "transient" and state.completed == 1):
            code = "InvalidPart" if state.failure == "complete" else "InternalError"
            return self._send(200, f"<Error><Code>{code}</Code></Error>")
        if state.failure == "disconnect" and state.completed == 1:
            self.close_connection = True
            return
        if self.headers.get("If-None-Match") == "*" and key in server.store:
            return self._send(412, b"")
        parts = SafeET.fromstring(body).findall("{*}Part")
        numbers = [int(part.findtext("{*}PartNumber", "0")) for part in parts]
        assert numbers == sorted(state.parts)
        assert [part.findtext("{*}ETag") for part in parts] == [state.parts[n][1] for n in numbers]
        server.store[key] = (b"".join(state.parts[n][0] for n in numbers), '"multipart"')
        if state.failure == "lost-response" and state.completed == 1:
            self.close_connection = True
            return
        self._send(200, b'<CompleteMultipartUploadResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/"><ETag>done</ETag></CompleteMultipartUploadResult>')

    def do_DELETE(self):
        server = self.server  # type: ignore[attr-defined]
        server.requests.append(("DELETE", self.path, dict(self.headers)))
        if "uploadId=" in self.path:
            server.multipart.aborted += 1
            return self._send(204, b"")
        key = self._key()
        server.store.pop(key, None)
        self._send(204, b"")

    def _read_chunked(self):
        data = b""
        while True:
            size_line = self.rfile.readline().strip()
            size = int(size_line.split(b";")[0], 16)
            if size == 0:
                self.rfile.readline()
                return data
            data += self.rfile.read(size)
            self.rfile.readline()

    def _send(self, status, body, headers=None):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (headers or {}).items():
            self.send_header(k.title(), v)
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def r2_server(monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _R2StubHandler)
    server.store = {}
    server.metadata = {}
    server.requests = []
    server.page_size = 1000
    server.last_modified = {}
    server.copy_failure = None
    server.copy_attempts = 0
    server.multipart = SimpleNamespace(parts={}, attempts={}, failure=None, created=0,
                                       completed=0, aborted=0, reject_existing=False, outage={})

    def listing_xml(query):
        keys = sorted(key for key in server.store if key.startswith(query.get('prefix', [''])[0]))
        token = query.get('continuation-token', ['0'])[0]
        start = int(token.removeprefix('page+/='))
        end = start + server.page_size
        truncated = end < len(keys)
        parts = [f"<ListBucketResult><IsTruncated>{str(truncated).lower()}</IsTruncated>"]
        for key in keys[start:end]:
            lm = server.last_modified.get(key, '2026-08-01T00:00:00Z')
            modified = f'<LastModified>{lm}</LastModified>' if lm is not None else ''
            parts.append(f'<Contents><Key>{html.escape(key)}</Key>{modified}</Contents>')
        if truncated:
            parts.append(f'<NextContinuationToken>page+/={end}</NextContinuationToken>')
        parts.append("</ListBucketResult>")
        return "".join(parts)

    server.listing_xml = listing_xml  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    # Point the transport at the loopback endpoint.
    monkeypatch.setenv("CLOUDFLARE_R2_ACCOUNT_ID", "loopback")
    monkeypatch.setattr(r2, "s3_endpoint", lambda _account: f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("CLOUDFLARE_R2_ACCESS_KEY_ID", AKID)
    monkeypatch.setenv("CLOUDFLARE_R2_SECRET_ACCESS_KEY", SECRET)
    monkeypatch.setenv("CLOUDFLARE_R2_BUCKET", "hermes-releases")
    yield server
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


@pytest.mark.parametrize("failure", [None, "part", "complete", "transient", "disconnect", "lost-response"])
def test_multipart_publication_is_atomic_and_retryable(r2_server, tmp_path, failure):
    path = tmp_path / "bundle.msixbundle"
    payload = b"a" * (5 * 1024 * 1024) + b"b" * (5 * 1024 * 1024) + b"last"
    path.write_bytes(payload)
    state = r2_server.multipart
    state.failure, state.reject_existing = failure, failure is not None
    key = "releases/stable/bundle.msixbundle"
    creds, base, bucket = r2.credentials()

    def upload():
        r2.put_object(creds, base, bucket, key, path, r2.amz_timestamp(),
                      "application/msixbundle", {"If-None-Match": "*"}, multipart_part_size=5 * 1024 * 1024)

    if failure in {"part", "complete"}:
        with pytest.raises(r2.R2RequestError):
            upload()
        assert key not in r2_server.store and state.aborted == 1
        assert not any(method == "HEAD" for method, _, _ in r2_server.requests)
        return
    upload()
    assert r2_server.store[key][0] == payload
    assert state.attempts[2] >= 2
    assert state.created == (2 if failure else 1)
    for method, _, headers in r2_server.requests:
        assert headers["authorization"].startswith("AWS4-HMAC-SHA256 ")
        if method == "POST":
            assert headers["If-None-Match"] == "*"
    metadata = next(headers for method, url, headers in r2_server.requests if "uploads=" in url)
    assert metadata["Content-Type"] == "application/msixbundle" and metadata["Cache-Control"] == "no-store"
    upload()
    path.write_bytes(payload[:-1] + b"!")
    with pytest.raises(ValueError, match="checksum mismatch"):
        upload()
    assert r2_server.store[key][0] == payload


def test_multipart_outage_resumes_the_same_upload_without_resending_parts(r2_server, tmp_path, monkeypatch):
    from scripts.releases import r2_multipart

    monkeypatch.setattr(r2.time, "sleep", lambda _seconds: None)
    path = tmp_path / "Hermes.dmg"
    part = 5 * 1024 * 1024
    payload = b"a" * part + b"b" * part + b"c" * part + b"tail"
    path.write_bytes(payload)
    state = r2_server.multipart
    # Part 3 stays unreachable for longer than one round of per-part retries.
    state.outage = {3: r2_multipart.UPLOAD_PART_ATTEMPTS + 1}
    key = "releases/tag/v1.0.0/Hermes.dmg"
    creds, base, bucket = r2.credentials()

    r2.put_object(creds, base, bucket, key, path, r2.amz_timestamp(), None,
                  {"If-None-Match": "*"}, multipart_part_size=part)

    assert r2_server.store[key][0] == payload
    assert state.created == 1 and state.aborted == 0
    # Part 1 and 4 succeed once and are never resent; part 2's 503 retries in its own loop.
    assert state.attempts[1] == 1 and state.attempts[4] == 1
    assert state.attempts[3] == r2_multipart.UPLOAD_PART_ATTEMPTS + 2


def test_multipart_outage_longer_than_every_round_fails_and_aborts(r2_server, tmp_path, monkeypatch):
    from scripts.releases import r2_multipart

    monkeypatch.setattr(r2.time, "sleep", lambda _seconds: None)
    path = tmp_path / "Hermes.dmg"
    part = 5 * 1024 * 1024
    path.write_bytes(b"a" * part + b"b")
    state = r2_server.multipart
    state.outage = {1: 10_000}
    creds, base, bucket = r2.credentials()

    with pytest.raises((OSError, http.client.HTTPException)):
        r2.put_object(creds, base, bucket, "releases/tag/v1.0.0/Hermes.dmg", path, r2.amz_timestamp(), None,
                      {"If-None-Match": "*"}, multipart_part_size=part)

    rounds = len(r2_multipart.UPLOAD_ROUND_PAUSES) + 1
    assert state.attempts[1] == rounds * r2_multipart.UPLOAD_PART_ATTEMPTS
    # Part 2 (one stub 503, then accepted) is never sent again across rounds.
    assert state.attempts[2] == 2 and state.aborted == 1


def test_cli_reuses_an_immutable_multipart_object(r2_server, tmp_path):
    path = tmp_path / "bundle.msixbundle"
    payload = b"x" * (64 * 1024 * 1024 + 1)
    path.write_bytes(payload)
    r2_server.store["releases/tag/v1.0.0/bundle.msixbundle"] = (payload, '"existing"')
    r2_server.multipart.reject_existing = True
    # Redirect only sockets: CLI and sibling imports must keep one exception identity.
    script = (
        "import http.client, runpy, sys\n"
        f"http.client.HTTPSConnection = lambda *a, **k: http.client.HTTPConnection('127.0.0.1', {r2_server.server_port})\n"
        "sys.argv = ['r2', *sys.argv[1:]]\n"
        "runpy.run_module('scripts.releases.r2', run_name='__main__')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script, "put", "--tag", "v1.0.0", "--key", path.name, "--file", str(path), "--immutable"],
        cwd=Path(__file__).resolve().parents[2], env=os.environ, capture_output=True, text=True, timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert [method for method, _, _ in r2_server.requests] == ["POST", "GET", "HEAD"]


def test_put_streams_a_file_and_verifies_size(r2_server):
    import tempfile

    payload = os.urandom(5 * 1024 * 1024 + 123)  # multi-chunk stream
    with tempfile.NamedTemporaryFile(delete=False) as handle:
        handle.write(payload)
        path = handle.name
    try:
        r2.put("v0.28.0", "artifact.bin", path)
    finally:
        os.unlink(path)
    key = "releases/tag/v0.28.0/artifact.bin"
    stored, _etag = r2_server.store[key]
    assert stored == payload
    puts = [r for r in r2_server.requests if r[0] == "PUT"]
    assert len(puts) == 1
    # Every request carries a signed Authorization header.
    for _method, _path, headers in r2_server.requests:
        assert headers["authorization"].startswith("AWS4-HMAC-SHA256 ")
    # The streamed body's hash was signed as x-amz-content-sha256.
    import hashlib

    expected_hash = hashlib.sha256(payload).hexdigest()
    assert puts[0][2]["x-amz-content-sha256"] == expected_hash


def test_put_page_object_carries_html_type_and_no_store(r2_server):
    """A downloads page must RENDER in a browser: the object it is stored
    under has to arrive as HTML, and it is a mutable pointer, so it must not
    be cached. Without the registered content type R2 serves it as an opaque
    octet-stream download."""
    import tempfile

    page = "<!DOCTYPE html>\n<html lang=\"en\"><body><h1>Hermes stable builds</h1></body></html>\n"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", delete=False) as handle:
        handle.write(page)
        path = handle.name
    try:
        r2.put(tag="", key=r2.channel_page_key_for("stable"), file=path, key_is_full=True)
    finally:
        os.unlink(path)
    stored, _etag = r2_server.store["releases/stable/index.html"]
    assert stored == page.encode("utf-8")
    headers = next(r[2] for r in r2_server.requests if r[0] == "PUT")
    assert headers["Content-Type"] == "text/html; charset=utf-8"
    assert headers["Cache-Control"] == "no-store"


def test_cli_put_of_a_catalog_feed_is_json_that_clients_may_cache_briefly(r2_server, tmp_path):
    """deploy-site.yml mirrors each catalog with `put --key-is-full` and no release tag."""
    feed = tmp_path / "model-catalog.json"
    feed.write_bytes(b'{"version": 1}')
    r2.main(["put", "--key-is-full", "--key", "catalogs/model-catalog.json", "--file", str(feed),
             "--content-type", "application/json"])
    assert r2_server.store["catalogs/model-catalog.json"][0] == b'{"version": 1}'
    headers = next(r[2] for r in r2_server.requests if r[0] == "PUT")
    assert headers["Content-Type"] == "application/json"
    assert headers["Cache-Control"] == "public, max-age=300"


def test_put_immutable_conflict_verifies_remote_bytes(r2_server):
    import tempfile

    existing = b"already published artifact"
    key = "releases/tag/v0.28.0/HermesBundled-0.28.0-mac-arm64.zip"
    r2_server.store[key] = (existing, '"etag-1"')
    with tempfile.NamedTemporaryFile(delete=False) as handle:
        handle.write(existing)
        path = handle.name
    try:
        r2.put("v0.28.0", "HermesBundled-0.28.0-mac-arm64.zip", path, immutable=True)
    finally:
        os.unlink(path)
    # Nothing was overwritten: the remote bytes are unchanged.
    assert r2_server.store[key][0] == existing


def test_put_immutable_conflict_with_corrupt_remote_fails(r2_server):
    import tempfile

    key = "releases/tag/v0.28.0/HermesBundled-0.28.0-mac-x64.zip"
    r2_server.store[key] = (b"corrupt different bytes", '"etag-1"')
    with tempfile.NamedTemporaryFile(delete=False) as handle:
        handle.write(b"local truth")
        path = handle.name
    try:
        with pytest.raises(ValueError, match="checksum mismatch"):
            r2.put("v0.28.0", "HermesBundled-0.28.0-mac-x64.zip", path, immutable=True)
    finally:
        os.unlink(path)
    assert r2_server.store[key][0] == b"corrupt different bytes"


def test_list_cli_paginates_and_decodes_keys(r2_server, capsys):
    r2_server.page_size = 1
    keys = ['releases/tag/v1.2.3/a&b.msix', 'releases/tag/v1.2.3/nested space/b.yml']
    r2_server.store.update({key: (b'x', '"e"') for key in keys})
    r2_server.store['outside.bin'] = (b'outside', '"e"')
    r2_server.last_modified[keys[0]] = '2026-08-18T00:00:00.123Z'
    result = r2.list_objects(prefix='releases/tag/v1.2.3/')
    assert result == {'keys': keys, 'lastModified': {keys[0]: 1787011200, keys[1]: 1785542400}}
    queries = [parse_qs(urlsplit(path).query) for method, path, _ in r2_server.requests if method == 'GET']
    assert len(queries) == 2 and queries[1]['continuation-token'] == ['page+/=1']
    r2.main(['list', '--prefix', 'releases/tag/v1.2.3/'])
    assert capsys.readouterr().out.splitlines() == keys


@pytest.mark.parametrize('bad_feed', [None, b'', b'<html>boom</html>',
    b'<Foo Uri="https://x/old.msixbundle" />', b'<MainPackage Uri="https://x/old.msixbundle" />',
    b'<AppInstaller><MainBundle Uri="https://x/old.msixbundle" />'])
def test_real_prune_retention_and_second_feed_failure(r2_server, capsys, bad_feed):
    tag_reference = 'releases/tag/canary.20260801T000000Z-v0.27.2/live.msixbundle'
    second = f'<AppInstaller><MainBundle Uri="https://cdn.example/{tag_reference}" /></AppInstaller>'
    doomed = {f'{CANARY_DIR}/old.msixbundle', 'releases/tag/canary.20260801T000000Z-v0.27.2/old.zip'}
    kept = {f'{CANARY_DIR}/HermesBundled-0.27.2.9-win.msixbundle', f'{CANARY_DIR}/live.msixbundle',
            f'{CANARY_DIR}/fresh.msixbundle', f'{CANARY_DIR}/unknown.msixbundle', tag_reference,
            'releases/win32/stable/old.msixbundle', 'releases/unknown/old.msixbundle',
            'releases/tag/v0.28.0/old.zip', 'releases/tag/canary.20260904T000000Z-v0.28.0/today.zip'}
    r2_server.store.update({key: (b'artifact', '"e"') for key in doomed | kept})
    r2_server.store[f'{CANARY_DIR}/canary.appinstaller'] = (CANARY_FEED_XML.encode(), '"e"')
    r2_server.store[f'{CANARY_DIR}/second.appinstaller'] = (second.encode() if bad_feed is None else bad_feed, '"e"')
    r2_server.store['releases/win32/stable/stable.appinstaller'] = (CANARY_FEED_XML.encode(), '"e"')
    r2_server.last_modified[f'{CANARY_DIR}/fresh.msixbundle'] = '2026-09-03T00:00:00Z'
    r2_server.last_modified[f'{CANARY_DIR}/unknown.msixbundle'] = None
    r2_server.page_size = 3
    before = dict(r2_server.store)
    if bad_feed is not None:
        with pytest.raises(RuntimeError, match='refusing to prune'):
            r2.prune(keep_days=14, now_epoch=1788547200)
        assert r2_server.store == before
        assert not any(method == 'DELETE' for method, _, _ in r2_server.requests)
        return
    r2.prune(keep_days=14, dry_run=True, now_epoch=1788547200)
    assert {line.removeprefix('(dry-run) would delete r2:') for line in capsys.readouterr().out.splitlines()} == doomed
    assert r2_server.store == before and not any(method == 'DELETE' for method, _, _ in r2_server.requests)
    r2.prune(keep_days=14, now_epoch=1788547200)
    assert set(r2_server.store) == set(before) - doomed


def test_cli_usage_rejects_unknown_flags(capsys):
    with pytest.raises(SystemExit):
        r2.main(["bogus-command"])
    with pytest.raises(SystemExit):
        r2.main(["put", "--wat", "x"])


@pytest.fixture
def bounded_reads(monkeypatch):
    real_read = http.client.HTTPResponse.read
    reads = []

    def bounded_read(response, amount=None):
        assert amount is not None and 0 < amount <= 1024 * 1024
        reads.append(amount)
        return real_read(response, amount)

    monkeypatch.setattr(http.client.HTTPResponse, 'read', bounded_read)
    return reads


def test_verify_remote_artifact_streams_without_buffering(r2_server, bounded_reads):
    """REAL streaming proof: the hash is computed over socket-sized chunks
    against the live loopback server — the artifact is never materialized
    whole (a 2GiB artifact would OOM the buffered path)."""
    import base64
    import hashlib

    payload = os.urandom(3 * 1024 * 1024 + 7)
    key = "releases/tag/v0.28.0/stream-check.zip"
    r2_server.store[key] = (payload, '"e"')
    url = f"http://127.0.0.1:{r2_server.server_port}/hermes-releases/{key}"
    r2.verify_remote_artifact(
        url,
        {"access_key_id": AKID, "secret_key": SECRET},
        NOW,
        expected_size=len(payload),
        digest=base64.b64encode(hashlib.sha512(payload).digest()).decode("ascii"),
    )
    assert len(bounded_reads) > 1
    # Mismatched digest is rejected.
    with pytest.raises(ValueError, match="checksum mismatch"):
        r2.verify_remote_artifact(
            url,
            {"access_key_id": AKID, "secret_key": SECRET},
            NOW,
            expected_size=len(payload),
            digest=base64.b64encode(hashlib.sha512(b"other").digest()).decode("ascii"),
        )


def test_download_streams_verified_bytes_and_preserves_destination_on_failure(r2_server, tmp_path, monkeypatch, bounded_reads):
    import hashlib
    import http.client

    payload = os.urandom(3 * 1024 * 1024 + 7)
    key = "releases/tag/v1.2.3/package.msix"
    r2_server.store[key] = (payload, '"e"')
    target = tmp_path / "downloads" / "package.msix"
    target.parent.mkdir()
    target.write_bytes(b"previous complete file")

    args = dict(creds={"access_key_id": AKID, "secret_key": SECRET},
                base=f"http://127.0.0.1:{r2_server.server_port}", bucket="hermes-releases",
                key=key, file=target, now=NOW, expected_size=len(payload),
                expected_sha256=hashlib.sha256(payload).hexdigest())
    r2.download_object(**args)
    assert target.read_bytes() == payload
    assert len(bounded_reads) > 1
    assert all("authorization" in headers for _, _, headers in r2_server.requests)

    original_get = _R2StubHandler.do_GET
    request_times = []
    refreshed = "20150830T125600Z"

    def transient_get(handler):
        request_times.append(handler.headers['x-amz-date'])
        if len(request_times) == 1:
            handler._send(503, b"retry")
        else:
            original_get(handler)

    monkeypatch.setattr(_R2StubHandler, 'do_GET', transient_get)
    monkeypatch.setattr(r2, 'amz_timestamp', lambda: refreshed)
    monkeypatch.setattr(r2.time, 'sleep', lambda _: None)
    r2.download_object(**args)
    assert request_times == [NOW, refreshed]
    # A body corrupted in transit (right length, wrong bytes) is fetched again, not failed on the spot.
    sent = []

    def corrupt_once(handler):
        sent.append(1)
        if len(sent) == 1:
            handler._send(200, payload[:-1] + bytes([payload[-1] ^ 1]))
        else:
            original_get(handler)

    monkeypatch.setattr(_R2StubHandler, 'do_GET', corrupt_once)
    target.write_bytes(b"previous complete file")
    r2.download_object(**args)
    assert target.read_bytes() == payload and len(sent) == 2
    monkeypatch.setattr(_R2StubHandler, 'do_GET', original_get)

    # A stored object that really differs from its receipt still fails, after the bounded attempts.
    r2_server.store[key] = (b"corrupt replacement", '"e"')
    r2_server.requests.clear()
    with pytest.raises(ValueError, match="checksum mismatch"):
        r2.download_object(**args)
    assert sum(1 for method, _, _ in r2_server.requests if method == "GET") == 3
    assert target.read_bytes() == payload
    assert list(target.parent.iterdir()) == [target]
    del r2_server.store[key]
    with pytest.raises(r2.R2RequestError):
        r2.download_object(**args)
    assert target.read_bytes() == payload
    assert list(target.parent.iterdir()) == [target]



def test_canonical_header_whitespace_is_collapsed():
    canon = canonical_request(
        "PUT", "/p", "", {"host": "h", "Content-Type": "application/msix   extra\tvalue"}, "x"
    )
    assert "content-type:application/msix extra value" in canon


def test_copy_object_sends_signed_server_side_copy_and_verifies_destination(r2_server, monkeypatch):
    creds, base, bucket = r2.credentials()
    src_key = "releases/tag/rc.3-v0.22.0/HermesBundled-0.22.0-mac-arm64.dmg"
    dest_key = r2.channel_dmg_key_for("stable")
    payload = b"signed dmg bytes for server-side copy"
    r2_server.store[src_key] = (payload, '"src-etag"')
    r2_server.metadata[src_key] = {"Cache-Control": "public, max-age=31536000, immutable"}
    monkeypatch.setattr(r2.time, "sleep", lambda _: None)

    source = r2.copy_source(creds, base, bucket, src_key, NOW, expected_size=len(payload))
    assert source == r2.CopySource(key=src_key, size=len(payload), etag='"src-etag"')
    r2.copy_object(
        creds,
        base,
        bucket,
        source,
        dest_key,
        NOW,
        content_type="application/x-apple-diskimage",
        content_disposition='attachment; filename="HermesBundled-mac-arm64.dmg"',
        metadata={"sha256": hashlib.sha256(payload).hexdigest(), "release": "v0.22.0"},
    )

    assert r2_server.store[dest_key][0] == payload
    put_headers = next(headers for method, _, headers in r2_server.requests if method == "PUT")
    assert put_headers["x-amz-copy-source"] == f"/{bucket}/{src_key}"
    assert put_headers["x-amz-copy-source-if-match"] == '"src-etag"'
    assert put_headers["x-amz-metadata-directive"] == "REPLACE"
    assert put_headers["Cache-Control"] == "no-store"
    assert put_headers["Content-Type"] == "application/x-apple-diskimage"
    assert put_headers["Content-Disposition"] == 'attachment; filename="HermesBundled-mac-arm64.dmg"'
    assert put_headers["Content-Length"] == "0"
    assert put_headers["x-amz-content-sha256"] == EMPTY_SHA
    assert all(headers["authorization"].startswith("AWS4-HMAC-SHA256 ") for _, _, headers in r2_server.requests)

    r2_server.copy_failure = "transient"
    r2_server.copy_attempts = 0
    r2.copy_object(creds, base, bucket, source, dest_key, NOW)
    assert r2_server.copy_attempts == 2

    r2_server.copy_failure = "denied"
    with pytest.raises(r2.R2RequestError):
        r2.copy_object(creds, base, bucket, source, dest_key, NOW)
    r2_server.copy_failure = None

    with pytest.raises(ValueError, match="CopyObject size"):
        r2.copy_source(creds, base, bucket, src_key, NOW, expected_size=r2.MAX_SINGLE_COPY_SIZE + 1)
    with pytest.raises(ValueError, match="Invalid release artifact path"):
        r2.copy_source(creds, base, bucket, "../escape.dmg", NOW, expected_size=len(payload))
    with pytest.raises(ValueError, match="Invalid release artifact path"):
        r2.copy_object(creds, base, bucket, source, "../escape.dmg", NOW)
    with pytest.raises(r2.R2RequestError):
        r2.copy_source(creds, base, bucket, "releases/tag/v0.0.0/missing.dmg", NOW, expected_size=len(payload))
    with pytest.raises(ValueError, match="Source artifact size mismatch"):
        r2.copy_source(creds, base, bucket, src_key, NOW, expected_size=len(payload) + 1)

    # An unconditional copy could take a same-size replacement the destination check cannot see.
    def no_etag(**_request):
        return r2.Response(200, [("Content-Length", str(len(payload)))], b"")

    with pytest.raises(r2.R2RequestError, match="ETag"):
        r2.copy_source(creds, base, bucket, src_key, NOW, expected_size=len(payload), fetcher=no_etag)

    # The copy is bound to the checked object: a source that changed after copy_source fails.
    r2_server.store[src_key] = (payload, '"replaced-etag"')
    with pytest.raises(r2.R2RequestError) as changed:
        r2.copy_object(creds, base, bucket, source, dest_key, NOW)
    assert changed.value.status == 412
    r2_server.store[src_key] = (payload, '"src-etag"')

    r2_server.corrupt_put = dest_key
    with pytest.raises(r2.R2RequestError, match="size mismatch"):
        r2.copy_object(creds, base, bucket, source, dest_key, NOW)
    r2_server.corrupt_put = None


def test_copy_object_spends_one_retry_budget(r2_server, monkeypatch):
    """R2 503s and dropped connections share copy_object's three attempts, not three per attempt."""
    creds, base, bucket = r2.credentials()
    src_key = "releases/tag/rc.3-v0.22.0/HermesBundled-0.22.0-mac-arm64.dmg"
    dest_key = r2.channel_dmg_key_for("stable")
    payload = b"signed dmg bytes for server-side copy"
    r2_server.store[src_key] = (payload, '"src-etag"')
    monkeypatch.setattr(r2.time, "sleep", lambda _: None)
    source = r2.copy_source(creds, base, bucket, src_key, NOW, expected_size=len(payload))

    r2_server.copy_failure = "unavailable"
    with pytest.raises(r2.R2RequestError):
        r2.copy_object(creds, base, bucket, source, dest_key, NOW)
    assert r2_server.copy_attempts == 3
    assert dest_key not in r2_server.store

    r2_server.copy_failure = "dropped"
    r2_server.copy_attempts = 0
    r2.copy_object(creds, base, bucket, source, dest_key, NOW)
    assert r2_server.copy_attempts == 2
    assert r2_server.store[dest_key][0] == payload

def test_copy_object_stays_inside_disposable_scope(r2_server, monkeypatch):
    monkeypatch.setenv("R2_DISPOSABLE_RUN", "98765")
    monkeypatch.setenv("GITHUB_REPOSITORY_ID", "12345")
    scope = R2Scope.configured()
    creds, base, bucket = r2.credentials()
    src_key = "releases/tag/rc.1-v1.0.0/HermesBundled-1.0.0-mac-arm64.dmg"
    dest_key = r2.channel_dmg_key_for("stable")
    r2_server.store[dest_key] = (b"production dmg sentinel", '"prod"')
    r2_server.store[scope.key(src_key)] = (b"disposable dmg payload", '"disp"')

    source = r2.copy_source(creds, base, bucket, src_key, NOW, expected_size=len(b"disposable dmg payload"))
    r2.copy_object(creds, base, bucket, source, dest_key, NOW)

    assert r2_server.store[dest_key][0] == b"production dmg sentinel"
    assert r2_server.store[scope.key(dest_key)][0] == b"disposable dmg payload"
    put_headers = next(headers for method, _, headers in r2_server.requests if method == "PUT")
    assert put_headers["x-amz-copy-source"] == f"/{bucket}/{scope.key(src_key)}"


def _stalling_tcp_server(respond=None):
    """Accept loopback connections and hold them silent, or hand each to `respond(conn, release)`, until released."""
    import socket
    import threading

    release = threading.Event()
    accepted, workers = [], []
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(8)
    port = srv.getsockname()[1]

    def loop():
        while not release.is_set():
            try:
                srv.settimeout(0.05)
                conn, _ = srv.accept()
                accepted.append(conn)
            except TimeoutError:
                continue
            except OSError:
                break
            if respond is not None:
                workers.append(threading.Thread(target=respond, args=(conn, release), daemon=True))
                workers[-1].start()

    thread = threading.Thread(target=loop, daemon=True)
    thread.start()

    def close():
        release.set()
        srv.close()
        for conn in accepted:
            conn.close()
        for worker in (thread, *workers):
            worker.join(timeout=2.0)

    return port, accepted, close


def _trickle(prefix: bytes, seconds: float = 10.0):
    """Send `prefix`, then one byte every 20 ms for `seconds`, then hold silent: every socket wait in
    the trickle succeeds, and no read completes."""
    import time

    def respond(conn, release):
        conn.sendall(prefix)
        stop = time.monotonic() + seconds
        while not release.wait(0.02) and time.monotonic() < stop:
            try:
                conn.sendall(b"x")
            except OSError:
                return

    return respond


def test_time_budget_aborts_stalled_signed_request_and_stream_without_oversleeping(monkeypatch):
    import time

    sleeps = []
    monkeypatch.setattr(r2.time, "sleep", sleeps.append)
    port, accepted, close = _stalling_tcp_server()
    creds = {"access_key_id": "test-inert", "secret_key": "test-inert"}
    url = f"http://127.0.0.1:{port}/hermes-releases/releases/tag/rc.1-v0.23.6/linux-evidence.json"
    try:
        start = time.monotonic()
        with pytest.raises(TimeoutError), r2.time_budget(0.25, per_request_timeout=0.08):
            r2.signed_request("GET", url, creds=creds, now=NOW, tries=3)
        # No retry sleep the budget cannot cover (1 s, then 2 s), no second attempt, no 600 s socket wait.
        assert sleeps == []
        assert len(accepted) == 1
        assert time.monotonic() - start < 5.0

        # Nested budget can only tighten an outer budget, never widen it; exiting restores default.
        with r2.time_budget(0.15, per_request_timeout=0.06):
            with r2.time_budget(600.0, per_request_timeout=600.0):
                assert r2._effective_timeout(600.0) <= 0.06
        assert r2._effective_timeout(600.0) == 600.0

        # Streaming verify_remote_artifact also honors the active budget.
        start = time.monotonic()
        with pytest.raises(TimeoutError), r2.time_budget(0.15, per_request_timeout=0.06):
            r2.verify_remote_artifact(url, creds, NOW, expected_size=10, digest="AA==")
        assert time.monotonic() - start < 5.0
    finally:
        close()


@pytest.mark.parametrize("phase", ["headers", "body"])
@pytest.mark.parametrize("reader", ["signed_request", "read_public_receipt", "download_public_object",
                                    "verify_remote_artifact"])
def test_time_budget_bounds_a_response_that_trickles_in(phase, reader, tmp_path):
    import time

    prefix = b"HTTP/1.1 200 OK\r\n" + (b"X-Slow: " if phase == "headers" else b"Content-Length: 1000000\r\n\r\n")
    port, _accepted, close = _stalling_tcp_server(_trickle(prefix))
    base = f"http://127.0.0.1:{port}"
    key = "releases/tag/rc.1-v0.23.6/linux-evidence.json"
    url = f"{base}/hermes-releases/{key}"
    creds = {"access_key_id": "test-inert", "secret_key": "test-inert"}
    read = {
        "signed_request": lambda: r2.signed_request("GET", url, creds=creds, now=NOW),
        "read_public_receipt": lambda: r2.read_public_receipt(base, key),
        "download_public_object": lambda: r2.download_public_object(
            base, key, tmp_path / "artifact", expected_size=1_000_000, expected_sha256="0" * 64),
        "verify_remote_artifact": lambda: r2.verify_remote_artifact(
            url, creds, NOW, expected_size=1_000_000, digest="AA=="),
    }[reader]
    try:
        start = time.monotonic()
        with pytest.raises(TimeoutError), r2.time_budget(0.5):
            read()
        # Every socket wait gets a byte in time, so only a deadline on the whole read ends it before the
        # 10 s trickle does.
        assert time.monotonic() - start < 5.0
    finally:
        close()


def test_time_budget_cuts_the_last_socket_wait_at_the_deadline():
    import time

    # Bytes arrive for 2.5 s, then none: the wait that starts then gets the 0.5 s the budget has left,
    # not the 3 s the connection opened with.
    port, _accepted, close = _stalling_tcp_server(_trickle(b"HTTP/1.1 200 OK\r\nX-Slow: ", seconds=2.5))
    url = f"http://127.0.0.1:{port}/hermes-releases/releases/tag/rc.1-v0.23.6/linux-evidence.json"
    try:
        start = time.monotonic()
        with pytest.raises(TimeoutError), r2.time_budget(3.0):
            r2.signed_request("GET", url, creds={"access_key_id": "test-inert", "secret_key": "test-inert"},
                              now=NOW)
        assert time.monotonic() - start < 5.0
    finally:
        close()


def test_time_budget_skips_put_object_retry_sleeps_it_cannot_cover(monkeypatch):
    sleeps, puts = [], []
    monkeypatch.setattr(r2.time, "sleep", sleeps.append)

    def unavailable(**request):
        puts.append(request["method"])
        raise r2.R2RequestError("PUT", "/releases/stable/latest-linux.yml", 503)

    with pytest.raises(r2.R2RequestError) as raised, r2.time_budget(0.5):
        r2.put_object({"access_key_id": "test-inert", "secret_key": "test-inert"}, "https://r2.invalid",
                      "hermes-releases", "releases/stable/latest-linux.yml", b"version: 0.23.6\n", NOW, None,
                      fetcher=unavailable)
    # The PUT's own 503 ends it: no 1 s retry sleep past a budget that has less than that left.
    assert raised.value.status == 503
    assert sleeps == []
    assert puts == ["PUT"]


def test_ranged_download_reassembles_out_of_order_parts_with_signed_range_and_fresh_timestamps(
    r2_server, tmp_path, monkeypatch
):
    from scripts.releases import r2_multipart

    payload = os.urandom(3 * 1024 + 317)
    digest = hashlib.sha256(payload).hexdigest()
    key = "releases/tag/v1.2.3/bundle.msix"
    r2_server.store[key] = (payload, '"ranged"')

    original_get = _R2StubHandler.do_GET
    part2_arrived = threading.Event()
    timestamps = iter(["20150830T125601Z", "20150830T125602Z", "20150830T125603Z", "20150830T125604Z"])
    monkeypatch.setattr(r2, "amz_timestamp", lambda: next(timestamps))

    def out_of_order_get(handler):
        rng = handler.headers.get("Range", "")
        if rng == "bytes=1024-2047":
            part2_arrived.wait(timeout=5.0)
        elif rng == "bytes=2048-3071":
            part2_arrived.set()
        original_get(handler)

    monkeypatch.setattr(_R2StubHandler, "do_GET", out_of_order_get)
    target = tmp_path / "signed.msix"
    r2.download_object(
        {"access_key_id": AKID, "secret_key": SECRET},
        f"http://127.0.0.1:{r2_server.server_port}",
        "hermes-releases",
        key,
        target,
        NOW,
        expected_size=len(payload),
        expected_sha256=digest,
        part_size=1024,
        ranged=True,
    )
    assert target.read_bytes() == payload
    assert part2_arrived.is_set()
    get_requests = [hdrs for method, _, hdrs in r2_server.requests if method == "GET"]
    assert len(get_requests) == 4
    by_range = {hdrs["Range"]: hdrs for hdrs in get_requests}
    assert set(by_range) == {
        "bytes=0-1023",
        "bytes=1024-2047",
        "bytes=2048-3071",
        f"bytes=3072-{len(payload) - 1}",
    }
    for hdrs in get_requests:
        auth = hdrs["authorization"]
        signed = auth.split("SignedHeaders=", 1)[1].split(",", 1)[0].split(";")
        assert "range" in signed
    # Chunk 0 attempt 1 keeps caller `now`; chunks 1..N-1 mint fresh timestamps.
    assert by_range["bytes=0-1023"]["x-amz-date"] == NOW
    for rng in ("bytes=1024-2047", "bytes=2048-3071", f"bytes=3072-{len(payload) - 1}"):
        assert by_range[rng]["x-amz-date"] != NOW

    # Public archive downloads share the same ranged 206 transport.
    monkeypatch.setattr(_R2StubHandler, "do_GET", original_get)
    r2_server.requests.clear()
    public_target = tmp_path / "public.msix"
    r2.download_public_object(
        f"http://127.0.0.1:{r2_server.server_port}/hermes-releases",
        key,
        public_target,
        expected_size=len(payload),
        expected_sha256=digest,
        part_size=1024,
        ranged=True,
    )
    assert public_target.read_bytes() == payload
    pub_ranges = [hdrs.get("Range") for method, _, hdrs in r2_server.requests if method == "GET"]
    assert len(pub_ranges) == 4 and all(pub_ranges)
    assert r2_multipart.DOWNLOAD_PART_SIZE == 64 * 1024 * 1024


def test_ranged_download_retries_single_failed_or_truncated_part_and_chunk0_timeout(
    r2_server, tmp_path, monkeypatch
):
    payload = os.urandom(3 * 1024 + 500)
    digest = hashlib.sha256(payload).hexdigest()
    key = "releases/tag/v1.2.3/retry.msix"
    r2_server.store[key] = (payload, '"retry"')

    original_get = _R2StubHandler.do_GET
    counts: dict[str, int] = {}
    lock = threading.Lock()
    monkeypatch.setattr(r2, "_wait_for_retry", lambda _delay, events: not any(e.is_set() for e in events))
    stamp_counter = [0]

    def fresh_stamp():
        with lock:
            stamp_counter[0] += 1
            return f"20150830T1256{stamp_counter[0]:02d}Z"

    monkeypatch.setattr(r2, "amz_timestamp", fresh_stamp)

    def flaky_parts(handler):
        rng = handler.headers.get("Range", "")
        with lock:
            counts[rng] = counts.get(rng, 0) + 1
            seen = counts[rng]
        if rng == "bytes=1024-2047" and seen == 1:
            handler._send(503, b"retry")
            return
        if rng == "bytes=2048-3071" and seen == 1:
            # Valid 206 + Content-Range header, but truncated body (500 bytes instead of 1024).
            handler._send(206, payload[2048:2548], {"content-range": f"bytes 2048-3071/{len(payload)}"})
            return
        original_get(handler)

    monkeypatch.setattr(_R2StubHandler, "do_GET", flaky_parts)
    target = tmp_path / "flaky.msix"
    r2.download_object(
        {"access_key_id": AKID, "secret_key": SECRET},
        f"http://127.0.0.1:{r2_server.server_port}",
        "hermes-releases",
        key,
        target,
        NOW,
        expected_size=len(payload),
        expected_sha256=digest,
        part_size=1024,
        ranged=True,
    )
    assert target.read_bytes() == payload
    assert counts["bytes=0-1023"] == 1
    assert counts["bytes=1024-2047"] == 2
    assert counts["bytes=2048-3071"] == 2
    assert counts[f"bytes=3072-{len(payload) - 1}"] == 1

    # Chunk-0 attempt 1 times out mid-body under its own per-attempt budget; attempt 2 gets a fresh budget.
    big_payload = os.urandom(3 * 16384 + 500)
    big_digest = hashlib.sha256(big_payload).hexdigest()
    big_key = "releases/tag/v1.2.3/retry-chunk0.msix"
    r2_server.store[big_key] = (big_payload, '"c0"')
    chunk0_calls = [0]
    clock = [1000.0]
    monkeypatch.setattr(r2.time, "monotonic", lambda: clock[0])
    # Attempt 1 must time out mid-body. The server sends the headers and half the body, then
    # waits. The clock jumps past attempt 1's 90s part budget once the client has read 8 KiB,
    # which is past the headers and into the body, and only then is the rest sent, so the next
    # read observes the expired deadline with part of the body already written. (Jumping the
    # clock in the handler raced: one read could take the headers and the whole body, and
    # attempt 1 succeeded about 1 run in 5.)
    client_read = threading.Event()
    received = [0]
    original_readinto = r2._BudgetedSocketReader.readinto

    def readinto_then_expire(self, buffer):
        from scripts.releases import r2_multipart

        count = original_readinto(self, buffer)
        received[0] += count or 0
        if received[0] >= 8192 and not client_read.is_set():
            clock[0] += r2_multipart.DOWNLOAD_PART_TIMEOUT + 5.0
            client_read.set()
        return count

    monkeypatch.setattr(r2._BudgetedSocketReader, "readinto", readinto_then_expire)

    def chunk0_timeout_once(handler):
        rng = handler.headers.get("Range", "")
        if rng == "bytes=0-16383":
            chunk0_calls[0] += 1
            if chunk0_calls[0] == 1:
                handler.send_response(206)
                handler.send_header("Content-Range", f"bytes 0-16383/{len(big_payload)}")
                handler.send_header("Content-Length", "16384")
                handler.end_headers()
                try:
                    handler.wfile.write(big_payload[:8192])
                    handler.wfile.flush()
                    assert client_read.wait(10)
                    handler.wfile.write(big_payload[8192:16384])
                    handler.wfile.flush()
                except OSError:
                    pass
                return
        original_get(handler)

    monkeypatch.setattr(_R2StubHandler, "do_GET", chunk0_timeout_once)
    target2 = tmp_path / "chunk0-retry.msix"
    r2.download_object(
        {"access_key_id": AKID, "secret_key": SECRET},
        f"http://127.0.0.1:{r2_server.server_port}",
        "hermes-releases",
        big_key,
        target2,
        NOW,
        expected_size=len(big_payload),
        expected_sha256=big_digest,
        part_size=16384,
        ranged=True,
    )
    assert target2.read_bytes() == big_payload
    assert chunk0_calls[0] == 2


def test_ranged_download_chunk0_200_fallback_exits_part_budget(r2_server, tmp_path, monkeypatch):
    from scripts.releases import r2_multipart

    # Exceed io.BufferedReader's 8 KiB buffer so _BudgetedSocketReader.readinto() checks the fake clock mid-body.
    payload = os.urandom(3 * 16384 + 123)
    digest = hashlib.sha256(payload).hexdigest()
    key = "releases/tag/v1.2.3/fallback200.msix"
    r2_server.store[key] = (payload, '"fb"')

    clock = [5000.0]
    monkeypatch.setattr(r2.time, "monotonic", lambda: clock[0])
    seen_ranges = []

    def ignore_range_get(handler):
        seen_ranges.append(handler.headers.get("Range"))
        if handler.headers.get("Range") is None:
            # Advance fake clock past DOWNLOAD_PART_TIMEOUT during the un-ranged fallback read.
            clock[0] += r2_multipart.DOWNLOAD_PART_TIMEOUT + 30.0
        try:
            handler._send(200, payload, {"etag": '"fb"'})
        except OSError:
            pass

    monkeypatch.setattr(_R2StubHandler, "do_GET", ignore_range_get)
    target = tmp_path / "fallback.msix"
    # Outer budget of 600s still covers the fallback, whereas the per-part budget would abort it.
    with r2.time_budget(600.0):
        r2.download_public_object(
            f"http://127.0.0.1:{r2_server.server_port}/hermes-releases",
            key,
            target,
            expected_size=len(payload),
            expected_sha256=digest,
            part_size=16384,
            ranged=True,
        )
    assert target.read_bytes() == payload
    # Exactly one ranged probe (closed without body) followed by one un-ranged single GET.
    assert seen_ranges == ["bytes=0-16383", None]


def test_ranged_download_rejects_nonzero_200_and_mismatched_content_range(r2_server, tmp_path, monkeypatch):
    payload = os.urandom(2 * 1024 + 100)
    digest = hashlib.sha256(payload).hexdigest()
    key = "releases/tag/v1.2.3/badpart.msix"
    r2_server.store[key] = (payload, '"bp"')
    original_get = _R2StubHandler.do_GET
    monkeypatch.setattr(r2, "_wait_for_retry", lambda _delay, events: not any(e.is_set() for e in events))

    target = tmp_path / "out" / "badpart.msix"
    target.parent.mkdir()
    target.write_bytes(b"existing good destination")

    # Nonzero-offset 200 OK must be rejected immediately, never written at an offset.
    def nonzero_200(handler):
        if handler.headers.get("Range") == "bytes=1024-2047":
            handler._send(200, payload)
            return
        original_get(handler)

    monkeypatch.setattr(_R2StubHandler, "do_GET", nonzero_200)
    with pytest.raises(r2.R2RequestError) as raised:
        r2.download_public_object(
            f"http://127.0.0.1:{r2_server.server_port}/hermes-releases",
            key,
            target,
            expected_size=len(payload),
            expected_sha256=digest,
            part_size=1024,
            ranged=True,
        )
    assert raised.value.status == 200
    assert target.read_bytes() == b"existing good destination"
    assert list(target.parent.iterdir()) == [target]

    # Wrong Content-Range must fail without corrupting destination or leaking temp files.
    def bad_content_range(handler):
        if handler.headers.get("Range") == "bytes=1024-2047":
            handler._send(206, payload[1024:2048], {"content-range": f"bytes 0-1023/{len(payload)}"})
            return
        original_get(handler)

    monkeypatch.setattr(_R2StubHandler, "do_GET", bad_content_range)
    with pytest.raises(ValueError, match="Content-Range"):
        r2.download_public_object(
            f"http://127.0.0.1:{r2_server.server_port}/hermes-releases",
            key,
            target,
            expected_size=len(payload),
            expected_sha256=digest,
            part_size=1024,
            ranged=True,
        )
    assert target.read_bytes() == b"existing good destination"
    assert list(target.parent.iterdir()) == [target]


def test_ranged_download_whole_object_corrupt_once_recovers_and_persistent_fails(r2_server, tmp_path, monkeypatch):
    payload = os.urandom(2 * 1024 + 77)
    corrupt = payload[:-1] + bytes([payload[-1] ^ 0xFF])
    digest = hashlib.sha256(payload).hexdigest()
    key = "releases/tag/v1.2.3/corrupt.msix"
    r2_server.store[key] = (payload, '"ok"')
    monkeypatch.setattr(r2.time, "sleep", lambda _: None)

    lock = threading.Lock()
    chunk0_seen = [0]

    def corrupt_first_object(handler):
        rng = handler.headers.get("Range", "")
        with lock:
            if rng == "bytes=0-1023":
                chunk0_seen[0] += 1
            attempt = chunk0_seen[0]
        body = corrupt if attempt == 1 else payload
        match = re.fullmatch(r"bytes=(\d+)-(\d+)", rng)
        assert match is not None
        start, end = int(match.group(1)), min(int(match.group(2)), len(body) - 1)
        handler._send(206, body[start:end + 1], {"content-range": f"bytes {start}-{end}/{len(body)}"})

    monkeypatch.setattr(_R2StubHandler, "do_GET", corrupt_first_object)
    target = tmp_path / "dl" / "corrupt.msix"
    target.parent.mkdir()
    target.write_bytes(b"keep me")
    r2.download_public_object(
        f"http://127.0.0.1:{r2_server.server_port}/hermes-releases",
        key,
        target,
        expected_size=len(payload),
        expected_sha256=digest,
        part_size=1024,
        ranged=True,
    )
    assert target.read_bytes() == payload
    assert chunk0_seen[0] == 2

    # Persistent right-length corruption fails after 3 whole-object attempts, keeping existing destination intact.
    r2_server.store[key] = (corrupt, '"bad"')
    r2_server.requests.clear()
    monkeypatch.undo()
    monkeypatch.setattr(r2.time, "sleep", lambda _: None)
    target.write_bytes(b"keep me")
    with pytest.raises(ValueError, match="checksum mismatch"):
        r2.download_public_object(
            f"http://127.0.0.1:{r2_server.server_port}/hermes-releases",
            key,
            target,
            expected_size=len(payload),
            expected_sha256=digest,
            part_size=1024,
            ranged=True,
        )
    assert sum(1 for m, _, h in r2_server.requests if m == "GET" and h.get("Range") == "bytes=0-1023") == 3
    assert target.read_bytes() == b"keep me"
    assert list(target.parent.iterdir()) == [target]


def test_ranged_download_propagates_outer_time_budget_into_workers(tmp_path):
    import time

    payload = b"a" * 1024 + b"b" * 1024
    digest = hashlib.sha256(payload).hexdigest()

    def serve(conn, release):
        req = b""
        while b"\r\n\r\n" not in req:
            chunk = conn.recv(4096)
            if not chunk:
                return
            req += chunk
        if b"Range: bytes=0-1023" in req or b"range: bytes=0-1023" in req:
            header = (
                f"HTTP/1.1 206 Partial Content\r\n"
                f"Content-Range: bytes 0-1023/{len(payload)}\r\n"
                f"Content-Length: 1024\r\n\r\n"
            ).encode()
            conn.sendall(header + payload[:1024])
            return
        # Worker chunk 1 trickles endlessly; only an outer time_budget propagated to workers stops it fast.
        _trickle(
            f"HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 1024-2047/{len(payload)}\r\n"
            f"Content-Length: 1024\r\n\r\n".encode(),
            seconds=10.0,
        )(conn, release)

    port, _accepted, close = _stalling_tcp_server(serve)
    target = tmp_path / "budget" / "part.msix"
    target.parent.mkdir()
    try:
        start = time.monotonic()
        with pytest.raises(TimeoutError), r2.time_budget(0.5):
            r2.download_public_object(
                f"http://127.0.0.1:{port}/hermes-releases",
                "releases/tag/v1.2.3/part.msix",
                target,
                expected_size=len(payload),
                expected_sha256=digest,
                part_size=1024,
                ranged=True,
            )
        assert time.monotonic() - start < 5.0
        assert not target.exists()
        assert list(target.parent.iterdir()) == []
    finally:
        close()


@pytest.mark.platforms("windows")
def test_ranged_download_windows_ntfs_write_replace_and_cleanup(r2_server, tmp_path, monkeypatch):
    payload = os.urandom(4 * 1024 + 511)
    digest = hashlib.sha256(payload).hexdigest()
    key = "releases/tag/v1.2.3/win-ntfs.msix"
    r2_server.store[key] = (payload, '"win"')

    target = tmp_path / "win" / "win-ntfs.msix"
    target.parent.mkdir()
    target.write_bytes(b"prior ntfs file")
    r2.download_object(
        {"access_key_id": AKID, "secret_key": SECRET},
        f"http://127.0.0.1:{r2_server.server_port}",
        "hermes-releases",
        key,
        target,
        NOW,
        expected_size=len(payload),
        expected_sha256=digest,
        part_size=1024,
        ranged=True,
    )
    assert target.read_bytes() == payload
    assert list(target.parent.iterdir()) == [target]

    # Forced mid-download failure on a worker must join threads and close handle before unlinking (no WinError 32).
    original_get = _R2StubHandler.do_GET

    def fail_part2(handler):
        if handler.headers.get("Range") == "bytes=2048-3071":
            handler._send(404, b"NoSuchKey")
            return
        original_get(handler)

    monkeypatch.setattr(_R2StubHandler, "do_GET", fail_part2)
    target.write_bytes(b"preserve on failure")
    with pytest.raises(r2.R2RequestError):
        r2.download_object(
            {"access_key_id": AKID, "secret_key": SECRET},
            f"http://127.0.0.1:{r2_server.server_port}",
            "hermes-releases",
            key,
            target,
            NOW,
            expected_size=len(payload),
            expected_sha256=digest,
            part_size=1024,
            ranged=True,
        )
    assert target.read_bytes() == b"preserve on failure"
    assert list(target.parent.iterdir()) == [target]


def test_download_default_single_stream_and_slot_pool_bounds_connections_and_honors_cancel(
    r2_server, tmp_path, monkeypatch
):
    from concurrent.futures import ThreadPoolExecutor
    import time
    from scripts.releases import r2_multipart

    payload = os.urandom(4 * 1024 + 99)
    digest = hashlib.sha256(payload).hexdigest()
    key = "releases/tag/v1.2.3/sem.msix"
    r2_server.store[key] = (payload, '"sem"')

    # Default download_object() stays single-stream even when expected_size > part_size.
    single_target = tmp_path / "single.msix"
    r2.download_object(
        {"access_key_id": AKID, "secret_key": SECRET},
        f"http://127.0.0.1:{r2_server.server_port}",
        "hermes-releases",
        key,
        single_target,
        NOW,
        expected_size=len(payload),
        expected_sha256=digest,
        part_size=1024,
    )
    assert single_target.read_bytes() == payload
    get_headers = [hdrs for m, _, hdrs in r2_server.requests if m == "GET"]
    assert len(get_headers) == 1 and "Range" not in get_headers[0]

    # Count client-side connection lifetimes (open -> close) so the assertion directly verifies
    # that _RANGED_SLOTS covers every connection through conn.close() with no handler teardown race.
    slot_pool = r2_multipart._RangedSlotPool(2)
    monkeypatch.setattr(r2_multipart, "_RANGED_SLOTS", slot_pool)
    original_connection = r2._connection
    lock = threading.Lock()
    open_conns = [0]
    peak = [0]
    hit_cap = threading.Event()

    def tracked_connection(url, timeout):
        conn = original_connection(url, timeout)
        with lock:
            open_conns[0] += 1
            peak[0] = max(peak[0], open_conns[0])
            if open_conns[0] == 2:
                hit_cap.set()
        orig_close = conn.close
        closed = [False]

        def tracked_close():
            orig_close()
            with lock:
                if not closed[0]:
                    closed[0] = True
                    open_conns[0] -= 1

        conn.close = tracked_close
        return conn

    original_get = _R2StubHandler.do_GET

    def wait_for_cap(handler):
        hit_cap.wait(timeout=2.0)
        original_get(handler)

    monkeypatch.setattr(r2, "_connection", tracked_connection)
    monkeypatch.setattr(_R2StubHandler, "do_GET", wait_for_cap)
    targets = [tmp_path / f"concurrent-{i}.msix" for i in range(3)]
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [
            pool.submit(
                r2.download_public_object,
                f"http://127.0.0.1:{r2_server.server_port}/hermes-releases",
                key,
                t,
                expected_size=len(payload),
                expected_sha256=digest,
                part_size=1024,
                ranged=True,
            )
            for t in targets
        ]
        for fut in futures:
            fut.result()
    assert all(t.read_bytes() == payload for t in targets)
    assert peak[0] == 2 and open_conns[0] == 0

    # A waiter blocked on occupied slots honors both an outer time_budget expiration and cancel.wake().
    monkeypatch.setattr(_R2StubHandler, "do_GET", original_get)
    monkeypatch.setattr(r2, "_connection", original_connection)
    occupied = r2_multipart._RangedSlotPool(1)
    monkeypatch.setattr(r2_multipart, "_RANGED_SLOTS", occupied)
    holder_ready = threading.Event()
    release_holder = threading.Event()

    def hold_slot():
        with occupied.slot():
            holder_ready.set()
            release_holder.wait(timeout=5.0)

    holder = threading.Thread(target=hold_slot, daemon=True)
    holder.start()
    assert holder_ready.wait(timeout=2.0)
    try:
        start = time.monotonic()
        with pytest.raises(TimeoutError), r2.time_budget(0.15):
            r2.download_public_object(
                f"http://127.0.0.1:{r2_server.server_port}/hermes-releases",
                key,
                tmp_path / "expired.msix",
                expected_size=len(payload),
                expected_sha256=digest,
                part_size=1024,
                ranged=True,
            )
        assert time.monotonic() - start < 2.0

        cancel = threading.Event()
        waiter_result: list[str] = []

        def canceled_waiter():
            try:
                with occupied.slot(cancel):
                    waiter_result.append("acquired")
            except r2_multipart._DownloadCancelled:
                waiter_result.append("cancelled")

        waiter = threading.Thread(target=canceled_waiter, daemon=True)
        waiter.start()
        cancel.set()
        occupied.wake()
        waiter.join(timeout=2.0)
        assert waiter_result == ["cancelled"]
    finally:
        release_holder.set()
        holder.join(timeout=2.0)


def test_failed_part_cancels_siblings_queued_behind_another_transfers_slots(monkeypatch):
    import contextlib
    import io
    from scripts.releases import r2_multipart

    pool = r2_multipart._RangedSlotPool(1)
    monkeypatch.setattr(r2_multipart, "_RANGED_SLOTS", pool)
    queued = threading.Event()
    real_wait = pool._cond.wait

    def wait(timeout=None):
        queued.set()
        return real_wait(timeout)

    monkeypatch.setattr(pool._cond, "wait", wait)
    real_fetch_part = r2_multipart._fetch_part

    def fetch_part(*args, start, **kwargs):
        if start == 1024:  # fails for good once its sibling is queued for a slot
            assert queued.wait(timeout=5.0)
            raise r2.R2RequestError("GET", "/hermes-releases/part.msix", 403)
        return real_fetch_part(*args, start=start, **kwargs)

    monkeypatch.setattr(r2_multipart, "_fetch_part", fetch_part)
    outcome = []

    def download():
        try:
            r2_multipart._download_remaining_parts(
                "http://127.0.0.1:9/hermes-releases/part.msix", "/hermes-releases/part.msix",
                io.BytesIO(), lambda *_args, **_kwargs: {},
                expected_size=3072, part_size=1024, max_workers=2, parent_budget=None,
                part_timeout=5.0, part_idle_timeout=5.0,
            )
        except r2.R2RequestError as error:
            outcome.append(error.status)

    worker = threading.Thread(target=download, daemon=True)
    with contextlib.ExitStack() as other_transfer:
        other_transfer.enter_context(pool.slot())  # an unrelated download holds every slot
        worker.start()
        worker.join(timeout=10.0)
        finished_while_held = not worker.is_alive()
    worker.join(timeout=10.0)
    assert finished_while_held, "the queued sibling kept waiting after the download failed"
    assert outcome == [403]


@pytest.mark.parametrize("protocol", ["HTTP/1.0", "HTTP/1.1"])
@pytest.mark.parametrize("fault", ["chunk0-200", "part-503-once"])
def test_ranged_slot_outlives_every_socket_opened_under_it(r2_server, tmp_path, monkeypatch, protocol, fault):
    import contextlib
    from scripts.releases import r2_multipart

    payload = os.urandom(3 * 1024 + 17)
    digest = hashlib.sha256(payload).hexdigest()
    key = "releases/tag/v1.2.3/slot.msix"
    r2_server.store[key] = (payload, '"slot"')
    # An HTTP/1.0 answer hands its socket to the response; HTTP/1.1 keep-alive leaves it with conn.
    monkeypatch.setattr(_R2StubHandler, "protocol_version", protocol)
    original_get = _R2StubHandler.do_GET
    faults = []

    def faulty_get(handler):
        requested = handler.headers.get("Range")
        if fault == "chunk0-200" and requested == "bytes=0-1023":
            handler._send(200, payload, {"etag": '"slot"'})  # the probe leaves this body unread
            return
        if fault == "part-503-once" and requested == "bytes=1024-2047" and not faults:
            faults.append(requested)
            handler._send(503, b"<Error><Code>SlowDown</Code></Error>")  # an unread error body
            return
        original_get(handler)

    opened = threading.local()
    left_open = []

    class CheckedPool(r2_multipart._RangedSlotPool):
        @contextlib.contextmanager
        def slot(self, cancel=None):
            with super().slot(cancel):
                opened.sockets = []
                try:
                    yield
                finally:
                    # Checked in the holding thread, while its slot is still taken.
                    left_open.extend(sock for sock in opened.sockets if sock.fileno() != -1)
                    del opened.sockets

    real_connection = r2._connection

    def connection(url, timeout):
        conn = real_connection(url, timeout)
        real_connect = conn.connect

        def connect():
            real_connect()
            if hasattr(opened, "sockets"):
                opened.sockets.append(conn.sock)

        conn.connect = connect
        return conn

    monkeypatch.setattr(_R2StubHandler, "do_GET", faulty_get)
    monkeypatch.setattr(r2_multipart, "_RANGED_SLOTS", CheckedPool(6))
    monkeypatch.setattr(r2, "_connection", connection)
    monkeypatch.setattr(r2, "_wait_for_retry", lambda _delay, events: not any(e.is_set() for e in events))
    target = tmp_path / "slot.msix"
    r2.download_public_object(
        f"http://127.0.0.1:{r2_server.server_port}/hermes-releases", key, target,
        expected_size=len(payload), expected_sha256=digest, part_size=1024, ranged=True,
    )
    assert target.read_bytes() == payload
    assert fault != "part-503-once" or faults
    assert left_open == []

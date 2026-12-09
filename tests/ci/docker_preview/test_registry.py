"""The Docker Hub registry client: anonymous, https only, fixed hosts, digests verified.

Every answer comes from a canned transport that fails the test on any request it does not
expect, so nothing here reaches a registry.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import urllib.error
from email.message import Message

import pytest

from scripts.ci.docker_preview import registry
from tests.ci.docker_preview.fakes import CannedRegistry

HOST = "https://registry-1.docker.io"
TOKEN_URL = "https://auth.docker.io/token?service=registry.docker.io&scope=repository:nousresearch/hermes-agent:pull"
TAG = "v0.23.3-pr1234-1a2b3c4"
MANIFEST_URL = f"{HOST}/v2/nousresearch/hermes-agent/manifests/{TAG}"
ACCEPT = ("application/vnd.oci.image.manifest.v1+json, application/vnd.oci.image.index.v1+json, "
          "application/vnd.docker.distribution.manifest.v2+json, application/vnd.docker.distribution.manifest.list.v2+json")
DIGEST = "sha256:" + "a" * 64
TOKEN = registry.Response(200, {"content-type": "application/json"}, json.dumps({"access_token": "anon"}).encode())


def response(status, headers=None, body=b""):
    return registry.Response(status, {k.lower(): v for k, v in (headers or {}).items()}, body)


def test_constants():
    assert registry.TOKEN_URL == TOKEN_URL
    assert registry.ORIGIN == HOST
    assert registry.REGISTRY == "docker.io"
    assert registry.REPOSITORY == "nousresearch/hermes-agent"
    assert registry.IMAGE == "docker.io/nousresearch/hermes-agent"


def test_reads_go_to_the_docker_hub_registry_with_a_token_from_its_token_service():
    calls = []

    def send(method, url, headers, max_bytes):
        calls.append((method, url))
        return TOKEN if method == "GET" else response(404)

    assert registry.head_manifest(send, TAG) is None
    assert calls == [("GET", TOKEN_URL), ("HEAD", MANIFEST_URL)]


def test_the_pull_token_is_anonymous_and_scoped_to_pull():
    transport = CannedRegistry({("GET", TOKEN_URL): TOKEN})

    assert registry.pull_token(transport) == "anon"
    [(_, _, headers)] = transport.calls
    assert "authorization" not in {key.lower() for key in headers}


@pytest.mark.parametrize("answer", [response(401), response(500), response(200, body=b"not json"),
                                    response(200, body=b"[]"), response(200, body=b'{"access_token": ""}'),
                                    response(200, body=b'{"token": 5}'), registry.RegistryError("timeout")])
def test_a_bad_token_answer_is_an_error(answer):
    with pytest.raises(registry.RegistryError):
        registry.pull_token(CannedRegistry({("GET", TOKEN_URL): answer}))


def test_manifest_head_present_with_a_valid_digest():
    transport = CannedRegistry({("GET", TOKEN_URL): TOKEN, ("HEAD", MANIFEST_URL): response(200, {"Docker-Content-Digest": DIGEST})})

    assert registry.head_manifest(transport, TAG) == DIGEST
    assert transport.calls[-1][2] == {"Accept": ACCEPT, "Authorization": "Bearer anon"}


def test_manifest_head_absent_on_404():
    transport = CannedRegistry({("GET", TOKEN_URL): TOKEN, ("HEAD", MANIFEST_URL): response(404)})

    assert registry.head_manifest(transport, TAG) is None
    assert [call[:2] for call in transport.calls] == [("GET", TOKEN_URL), ("HEAD", MANIFEST_URL)]


@pytest.mark.parametrize("answer", [response(200), response(200, {"Docker-Content-Digest": "sha256:abc"}),
                                    response(200, {"Docker-Content-Digest": "sha512:" + "a" * 128}),
                                    response(200, {"Docker-Content-Digest": DIGEST.upper()}),
                                    response(401), response(403), response(429), response(500), response(307),
                                    registry.RegistryError("timeout")])
def test_any_other_head_answer_is_an_error_never_absent(answer):
    transport = CannedRegistry({("GET", TOKEN_URL): TOKEN, ("HEAD", MANIFEST_URL): answer})

    with pytest.raises(registry.RegistryError):
        registry.head_manifest(transport, TAG)


@pytest.mark.parametrize("reference", ["latest", "v0.23.3", "../x", TAG + "/x", "sha256:abc", "", TAG + "\n"])
def test_only_preview_tags_and_digests_are_ever_requested(reference):
    transport = CannedRegistry({})

    with pytest.raises(registry.RegistryError):
        registry.head_manifest(transport, reference)
    assert transport.calls == []


def test_manifest_get_returns_bytes_digest_header_and_media_type():
    body = b'{"schemaVersion": 2}'
    transport = CannedRegistry({("GET", TOKEN_URL): TOKEN, ("GET", MANIFEST_URL): response(
        200, {"Docker-Content-Digest": DIGEST, "Content-Type": "application/vnd.oci.image.manifest.v1+json"}, body)})

    assert registry.get_manifest(transport, TAG) == (body, DIGEST, "application/vnd.oci.image.manifest.v1+json")
    assert transport.calls[-1][2] == {"Accept": ACCEPT, "Authorization": "Bearer anon"}


@pytest.mark.parametrize("answer", [response(404), response(500), response(200, {"Content-Type": "x"}, b"{}")])
def test_manifest_get_errors(answer):
    with pytest.raises(registry.RegistryError):
        registry.get_manifest(CannedRegistry({("GET", TOKEN_URL): TOKEN, ("GET", MANIFEST_URL): answer}), TAG)


CONFIG = b'{"os": "linux"}'
CONFIG_DIGEST = "sha256:" + hashlib.sha256(CONFIG).hexdigest()
BLOB_URL = f"{HOST}/v2/nousresearch/hermes-agent/blobs/{CONFIG_DIGEST}"
STORAGE = "https://production.cloudflare.docker.com/registry-v2/docker/registry/v2/blobs/sha256/x/data?verify=1"


def test_blob_is_returned_when_its_hash_matches():
    transport = CannedRegistry({("GET", TOKEN_URL): TOKEN, ("GET", BLOB_URL): response(200, {}, CONFIG)})

    assert registry.get_blob(transport, CONFIG_DIGEST, 1024) == CONFIG
    assert transport.calls[-1][2] == {"Authorization": "Bearer anon"}


def test_a_cross_origin_redirect_is_requested_once_without_authorization():
    transport = CannedRegistry({("GET", TOKEN_URL): TOKEN, ("GET", BLOB_URL): response(307, {"Location": STORAGE}),
                                ("GET", STORAGE): response(200, {}, CONFIG)})

    assert registry.get_blob(transport, CONFIG_DIGEST, 1024) == CONFIG
    assert [call[:2] for call in transport.calls] == [("GET", TOKEN_URL), ("GET", BLOB_URL), ("GET", STORAGE)]
    assert transport.calls[2][2] == {}


@pytest.mark.parametrize("routes", [
    {("GET", BLOB_URL): response(200, {}, b'{"os": "evil"}')},
    {("GET", BLOB_URL): response(307, {"Location": STORAGE}), ("GET", STORAGE): response(200, {}, b'{"os": "evil"}')},
    {("GET", BLOB_URL): response(307, {"Location": STORAGE}), ("GET", STORAGE): response(307, {"Location": STORAGE})},
    {("GET", BLOB_URL): response(307, {"Location": STORAGE}), ("GET", STORAGE): response(403)},
    {("GET", BLOB_URL): response(307, {"Location": "http://production.cloudflare.docker.com/x"})},
    {("GET", BLOB_URL): response(307, {"Location": f"{HOST}/elsewhere"})},
    {("GET", BLOB_URL): response(307, {"Location": "/v2/nousresearch/hermes-agent/blobs/other"})},
    {("GET", BLOB_URL): response(307)},
    {("GET", BLOB_URL): response(302, {"Location": STORAGE})},
    {("GET", BLOB_URL): response(404)},
    {("GET", BLOB_URL): registry.RegistryError("body over the limit")},
], ids=["hash", "redirect-hash", "redirect-twice", "redirect-403", "redirect-http", "redirect-same-origin",
        "redirect-relative", "redirect-no-location", "302", "404", "too-big"])
def test_blob_failures_are_errors(routes):
    transport = CannedRegistry({("GET", TOKEN_URL): TOKEN, **routes})

    with pytest.raises(registry.RegistryError):
        registry.get_blob(transport, CONFIG_DIGEST, 1024)
    assert all(not call[2] for call in transport.calls if not call[1].startswith(HOST))


@pytest.mark.parametrize("digest", ["sha256:abc", "latest", CONFIG_DIGEST + "/x"])
def test_only_digests_are_ever_requested_as_blobs(digest):
    transport = CannedRegistry({})

    with pytest.raises(registry.RegistryError):
        registry.get_blob(transport, digest, 1024)
    assert transport.calls == []


class FakeResponse:
    def __init__(self, status=200, headers=None, body=b""):
        self.status = status
        self.headers = Message()
        for key, value in (headers or {}).items():
            self.headers[key] = value
        self.body = body

    def read(self, size=-1):
        return self.body if size < 0 else self.body[:size]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class Opener:
    def __init__(self, answer):
        self.answer = answer
        self.requests: list = []

    def open(self, request, timeout=None):
        self.requests.append((request.get_method(), request.full_url, dict(request.header_items()), timeout))
        if isinstance(self.answer, BaseException):
            raise self.answer
        return self.answer


def test_the_https_transport_reads_status_headers_and_capped_body():
    opener = Opener(FakeResponse(200, {"Docker-Content-Digest": DIGEST}, b"12345"))

    answer = registry.https_transport(opener)("GET", f"{HOST}/v2/", {"Accept": "x"}, 5)

    assert (answer.status, answer.headers.get("docker-content-digest"), answer.body) == (200, DIGEST, b"12345")
    assert opener.requests[0][3] == 30


def test_the_https_transport_refuses_a_body_over_its_limit():
    with pytest.raises(registry.RegistryError):
        registry.https_transport(Opener(FakeResponse(200, {}, b"123456")))("GET", f"{HOST}/v2/", {}, 5)


@pytest.mark.parametrize("url", ["http://registry-1.docker.io/v2/", "ftp://x/", "file:///etc/passwd"])
def test_the_https_transport_refuses_anything_but_https(url):
    opener = Opener(FakeResponse())

    with pytest.raises(registry.RegistryError):
        registry.https_transport(opener)("GET", url, {}, 5)
    assert opener.requests == []


def test_the_https_transport_answers_http_errors_and_redirects_as_responses():
    headers = Message()
    headers["Location"] = STORAGE
    error = urllib.error.HTTPError(f"{HOST}/v2/", 307, "Temporary Redirect", headers, None)

    answer = registry.https_transport(Opener(error))("GET", f"{HOST}/v2/", {}, 5)

    assert (answer.status, answer.headers.get("location")) == (307, STORAGE)


@pytest.mark.parametrize("error", [TimeoutError(), urllib.error.URLError("refused"), OSError()])
def test_the_https_transport_turns_connection_failures_into_errors(error):
    with pytest.raises(registry.RegistryError):
        registry.https_transport(Opener(error))("GET", f"{HOST}/v2/", {}, 5)


class TruncatedResponse(FakeResponse):
    """A 200 answer whose body ends before its Content-Length."""

    def read(self, size=-1):
        raise http.client.IncompleteRead(b"123", 2)


def raised(call):
    """The exception ``call`` raised (None when it returned), so the type is an assertion."""
    try:
        call()
    except Exception as error:
        return error
    return None


@pytest.mark.parametrize("answer", [http.client.BadStatusLine("garbage"), TruncatedResponse(200, {}, b"")],
                         ids=["bad-status-line", "truncated-body"])
def test_the_https_transport_turns_http_protocol_failures_into_errors(answer):
    send = registry.https_transport(Opener(answer))

    assert isinstance(raised(lambda: send("GET", f"{HOST}/v2/", {}, 5)), registry.RegistryError)

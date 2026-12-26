"""Index credentials stay on their exact HTTPS origin, including redirects."""
from __future__ import annotations

from email.message import Message
import io
import subprocess
import urllib.request
import urllib.response

import pytest

from hermes_cli import github_api
from pm import update
from pm import packages


class IndexTransport(urllib.request.HTTPHandler, urllib.request.HTTPSHandler):
    def __init__(self, redirects=None, body=b'{}'):
        super().__init__()
        self.redirects = redirects or {}
        self.body = body
        self.sent = []

    def http_open(self, request):
        self.sent.append((request.full_url, dict(request.header_items())))
        headers = Message()
        destination = self.redirects.get(request.full_url)
        if destination:
            headers["Location"] = destination
        response = urllib.response.addinfourl(
            io.BytesIO(self.body), headers, request.full_url, 302 if destination else 200,
        )
        response.msg = "Found" if destination else "OK"
        return response

    https_open = http_open


@pytest.mark.parametrize("url,token", [
    ("https://api.github.com/repos/example/tool/releases", "dummy-gh"),
    ("https://api.github.com:443/repos/example/tool/releases", "dummy-gh"),
    ("https://huggingface.co/api/buckets/example/tool/tree", "dummy-hf"),
    ("https://nodejs.org/dist/index.json", None),
    ("https://registry.npmjs.org/npm", None),
    ("https://evilhuggingface.co/index", None),
    ("https://api.github.com.evil.invalid/index", None),
    ("https://api.github.com:444/index", None),
    ("http://api.github.com/index", None),
])
def test_index_credentials_match_the_exact_origin(monkeypatch, url, token):
    transport = IndexTransport()
    monkeypatch.setattr(urllib.request, "_opener", urllib.request.build_opener(transport))
    monkeypatch.setenv("GH_TOKEN", "dummy-gh")
    monkeypatch.setenv("HF_TOKEN", "dummy-hf")

    assert update._get_json(url) == {}

    headers = {key.lower(): value for key, value in transport.sent[-1][1].items()}
    assert headers.get("authorization") == (f"Bearer {token}" if token else None)
    assert headers["user-agent"] == "hermes-pm"


@pytest.mark.parametrize("reader", ["json", "text", "release-digest"])
@pytest.mark.parametrize("destination,credential_survives", [
    ("https://api.github.com/second", True),
    ("https://unrelated.invalid/second", False),
    ("https://api.github.com:444/second", False),
    ("http://api.github.com/second", False),
])
def test_index_redirects_use_the_credential_safe_opener(monkeypatch, reader, destination, credential_survives):
    origin = "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/b123"
    transport = IndexTransport(
        {origin: destination},
        body=b'{"assets": [{"name": "tool.zip", "digest": "sha256:abc123"}]}',
    )
    monkeypatch.setattr(urllib.request, "_opener", urllib.request.build_opener(transport))
    monkeypatch.setenv("GH_TOKEN", "dummy-gh")

    if reader == "release-digest":
        monkeypatch.setattr(packages, "_release_digest_cache", {})
        package = packages.LlamaCpp()
        assert package.known_sha256("123", "https://github.com/example/tool.zip") == "abc123"
        # A cache hit must retain the parsed result without making another request.
        assert package.known_sha256("123", "https://github.com/example/tool.zip") == "abc123"
    else:
        {"json": update._get_json, "text": update._get_text}[reader](origin)

    assert [url for url, _ in transport.sent] == [origin, destination]
    initial, redirected = [{key.lower(): value for key, value in headers.items()} for _, headers in transport.sent]
    assert initial["authorization"] == "Bearer dummy-gh"
    assert (redirected.get("authorization") == "Bearer dummy-gh") is credential_survives


def _sent_headers(transport):
    return {key.lower(): value for key, value in transport.sent[-1][1].items()}


@pytest.mark.parametrize("env_var", ["GH_TOKEN", "GITHUB_TOKEN"])
def test_env_token_still_wins_and_gh_is_never_consulted(monkeypatch, env_var):
    monkeypatch.setenv(env_var, "env-token")
    probes = []
    monkeypatch.setattr(github_api, "_gh_cli_token", lambda: probes.append(1) or "cli-token")

    assert update._github_headers()["Authorization"] == "Bearer env-token"
    assert probes == []


def test_gh_cli_token_authenticates_github_api_requests(monkeypatch):
    transport = IndexTransport()
    monkeypatch.setattr(urllib.request, "_opener", urllib.request.build_opener(transport))
    monkeypatch.delenv("GH_TOKEN", raising=False)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.setattr(github_api, "_gh_cli_token", lambda: "cli-token")

    assert update._get_json("https://api.github.com/repos/example/tool/releases") == {}

    assert _sent_headers(transport).get("authorization") == "Bearer cli-token"


def test_gh_cli_is_probed_once_per_process(monkeypatch):
    calls = []

    def fake_run(args, **kwargs):
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, "cli-token\n", "")

    monkeypatch.delenv("GH_TOKEN", raising=False)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.setattr(github_api, "_gh_cli_probed", False)
    monkeypatch.setattr(github_api, "_gh_cli_cache", None)
    monkeypatch.setattr(github_api.subprocess, "run", fake_run)

    assert update._github_headers()["Authorization"] == "Bearer cli-token"
    assert update._github_headers()["Authorization"] == "Bearer cli-token"
    assert calls == [["gh", "auth", "token"]]


@pytest.mark.parametrize("url", [
    "https://huggingface.co/api/buckets/example/tool/tree",
    "https://nodejs.org/dist/index.json",
    "https://api.github.com.evil.invalid/index",
    "http://api.github.com/index",
])
def test_other_origins_never_receive_the_gh_cli_token(monkeypatch, url):
    transport = IndexTransport()
    monkeypatch.setattr(urllib.request, "_opener", urllib.request.build_opener(transport))
    monkeypatch.delenv("GH_TOKEN", raising=False)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    probes = []
    monkeypatch.setattr(github_api, "_gh_cli_token", lambda: probes.append(1) or "cli-token")

    assert update._get_json(url) == {}

    assert probes == []
    assert "authorization" not in _sent_headers(transport)


@pytest.mark.parametrize("failure", ["missing", "unauthenticated"])
def test_gh_cli_failure_falls_back_to_anonymous(monkeypatch, failure):
    def fake_run(args, **kwargs):
        if failure == "missing":
            raise FileNotFoundError("gh")
        return subprocess.CompletedProcess(args, 1, "", "not logged in")

    monkeypatch.delenv("GH_TOKEN", raising=False)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.setattr(github_api, "_gh_cli_probed", False)
    monkeypatch.setattr(github_api, "_gh_cli_cache", None)
    monkeypatch.setattr(github_api.subprocess, "run", fake_run)

    assert update._index_headers("https://api.github.com/repos/example/tool/releases") == {
        "User-Agent": "hermes-pm",
    }

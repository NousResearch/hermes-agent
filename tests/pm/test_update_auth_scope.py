"""Index credentials stay on their exact HTTPS origin, including redirects."""
from __future__ import annotations

from email.message import Message
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request
import urllib.response

import pytest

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


@pytest.mark.parametrize("contents,exported,expected", [
    ('export GITHUB_TOKEN="home-marker"  # local', None, "home-marker"),
    ("GH_TOKEN=short-name\nGITHUB_TOKEN=other", None, "short-name"),
    ("GH_TOKEN=home-marker", "shell-marker", "shell-marker"),
    ("GH_TOKEN=${PM_UNRELATED}", None, None),
    ('GITHUB_TOKEN="bad\nvalue"', None, None),
    ("GH_TOKEN=\nGITHUB_TOKEN=", None, None),
    (None, None, None),
])
def test_github_update_uses_only_the_home_token(tmp_path, monkeypatch, contents, exported, expected):
    home = tmp_path / "profile"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    for name in ("GH_TOKEN", "GITHUB_TOKEN", "PM_UNRELATED"):
        monkeypatch.delenv(name, raising=False)
    if exported:
        monkeypatch.setenv("GITHUB_TOKEN", exported)
    if contents is not None:
        (home / ".env").write_text(contents + "\nPM_UNRELATED=private\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("GH_TOKEN=project-marker\n", encoding="utf-8")
    transport = IndexTransport(body=b'[]')
    monkeypatch.setattr(urllib.request, "_opener", urllib.request.build_opener(transport))

    update.github_release_tags("example/tool")

    auth = dict(transport.sent[0][1]).get("Authorization")
    matches = auth == (f"Bearer {expected}" if expected else None)
    assert matches
    assert "PM_UNRELATED" not in os.environ and "GH_TOKEN" not in os.environ
    assert os.environ.get("GITHUB_TOKEN") == exported


def test_pm_runtime_can_authenticate_without_the_application(tmp_path, monkeypatch):
    from pm.runtime import prepare_runtime, runtime_environment

    uv = shutil.which("uv")
    assert uv, "the isolated PM runtime test requires uv"
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(tmp_path / "tools"))
    for key in ("GH_TOKEN", "GITHUB_TOKEN", "PM_UNRELATED"):
        monkeypatch.delenv(key, raising=False)
    (tmp_path / ".env").write_text("GITHUB_TOKEN=home-marker\nPM_UNRELATED=private\n", encoding="utf-8")
    python = prepare_runtime(Path(uv), Path(sys.executable), tmp_path / "runtime")
    # Check the actual request inside the isolated child; never return a header.
    probe = """
import io, os, sys
sys.path.insert(0, sys.argv[1])
from hermes_cli import urllib_security
from pm.update import github_release_tags
def observe(request, **kwargs):
    print(request.get_header('Authorization') == 'Bearer home-marker'
          and 'PM_UNRELATED' not in os.environ and 'GITHUB_TOKEN' not in os.environ)
    return io.BytesIO(b'[]')
urllib_security.open_credentialed_url = observe
github_release_tags('example/tool')
"""
    result = subprocess.run(
        [str(python), "-I", "-B", "-c", probe, str(Path(__file__).resolve().parents[2])],
        env=runtime_environment(), cwd=tmp_path, capture_output=True, text=True, timeout=30, check=True,
    )
    assert result.stdout.strip() == "True"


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

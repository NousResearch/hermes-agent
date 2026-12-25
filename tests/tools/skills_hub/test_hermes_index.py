"""_load_hermes_index: the centralized skills index fetch behind Browse-hub landing and search."""

import json
import os
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest

from tools import skills_hub_http
from tools import skills_hub_search as search
from tools.skills_hub_search import HERMES_INDEX_TTL, _load_hermes_index


@pytest.fixture
def allow_public_skill_fetches(monkeypatch):
    monkeypatch.setattr("tools.skills_hub_http.is_safe_url", lambda _url: True)
    monkeypatch.setattr("tools.skills_hub_http.check_website_access", lambda _url: None)


@pytest.mark.usefixtures("allow_public_skill_fetches")
class TestLoadHermesIndex:
    """Regression coverage for the Skills-Hub index fetch.

    The centralized index is a large body served with Content-Encoding: br.
    httpx's streaming Brotli decoder (brotlicffi 1.2.0.1, pinned for Discord
    attachment decoding) raises DecodingError on payloads this size, which
    used to cascade into a silently-empty Skills Hub. The fetch must therefore
    (a) not ask for Brotli, and (b) survive a DecodingError by retrying
    uncompressed instead of blanking the hub.
    """

    @staticmethod
    def _isolate_cache(monkeypatch, tmp_path):
        """Point the on-disk cache at an empty tmp dir so no real cache leaks in."""
        cache_file = tmp_path / "hermes-index.json"
        monkeypatch.setattr("tools.skills_hub_search._hermes_index_cache_file", lambda: cache_file)
        return cache_file

    def test_fetch_does_not_request_brotli(self, monkeypatch, tmp_path):
        """The index fetch must not negotiate Brotli (the broken decoder path)."""
        self._isolate_cache(monkeypatch, tmp_path)

        captured = {}

        def fake_get(url, *args, **kwargs):
            captured["headers"] = kwargs.get("headers", {})
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = {"skills": [{"name": "x"}]}
            return resp

        monkeypatch.setattr("tools.skills_hub_http._ssrf_safe_http_get", fake_get)

        data = _load_hermes_index()
        assert data == {"skills": [{"name": "x"}]}

        accept = captured["headers"].get("Accept-Encoding", "")
        assert "br" not in [tok.strip() for tok in accept.split(",")], (
            f"index fetch must not request Brotli, got Accept-Encoding={accept!r}"
        )

    def test_persistent_decoding_error_falls_back_to_stale_cache(
        self, monkeypatch, tmp_path
    ):
        """If every attempt fails to decode, serve the stale cache rather than None."""
        cache_file = self._isolate_cache(monkeypatch, tmp_path)
        cache_file.write_text(json.dumps({"skills": [{"name": "stale"}]}))
        # Force the cache to look expired so the network path runs.
        old = time.time() - (HERMES_INDEX_TTL + 100)

        os.utime(cache_file, (old, old))

        def fake_get(url, *args, **kwargs):
            raise httpx.DecodingError("brotli boom")

        monkeypatch.setattr("tools.skills_hub_http._ssrf_safe_http_get", fake_get)

        data = _load_hermes_index()
        assert data == {"skills": [{"name": "stale"}]}

    @pytest.mark.parametrize(
        "mirror_answer",
        [404, {"not": "an index"}, {"skills": "oops"}, UnicodeDecodeError("utf-8", b"\xff", 0, 1, "bad")],
    )
    def test_the_cdn_mirror_is_read_first_and_the_docs_url_when_it_fails(
        self, monkeypatch, tmp_path, mirror_answer
    ):
        """hermes-assets serves the index; a mirror outage or a broken mirror copy falls back to docs."""
        self._isolate_cache(monkeypatch, tmp_path)
        asked = []

        def fake_get(url, *args, **kwargs):
            asked.append(httpx.URL(url).host)
            resp = MagicMock()
            if url.startswith("https://hermes-assets.nousresearch.com/"):
                resp.status_code = mirror_answer if isinstance(mirror_answer, int) else 200
                if isinstance(mirror_answer, Exception):
                    resp.json.side_effect = mirror_answer
                else:
                    resp.json.return_value = mirror_answer
            else:
                resp.status_code = 200
                resp.json.return_value = {"skills": [{"name": "from-docs"}]}
            return resp

        monkeypatch.setattr("tools.skills_hub_http._ssrf_safe_http_get", fake_get)

        assert _load_hermes_index() == {"skills": [{"name": "from-docs"}]}
        assert asked == ["hermes-assets.nousresearch.com", "hermes-agent.nousresearch.com"]

    def test_stalled_hosts_share_one_fetch_allowance(self, monkeypatch, tmp_path):
        """Both hosts stalling must not outlast the single-URL 15s wait: search runs in a 30s fan-out."""
        cache_file = self._isolate_cache(monkeypatch, tmp_path)
        cache_file.write_text(json.dumps({"skills": [{"name": "stale"}]}))
        old = time.time() - (HERMES_INDEX_TTL + 100)
        os.utime(cache_file, (old, old))
        waits = []

        def fake_get(url, *args, timeout=None, **kwargs):
            waits.append(timeout)
            raise httpx.ReadTimeout("stalled")

        monkeypatch.setattr("tools.skills_hub_http._ssrf_safe_http_get", fake_get)

        assert _load_hermes_index() == {"skills": [{"name": "stale"}]}
        assert len(waits) == 2 and sum(waits) <= 15.0


MIRROR, DOCS = search.HERMES_INDEX_URLS


@pytest.fixture
def hosts(monkeypatch, public_dns):
    """Both index hosts, each with its own body and ETag; a host answers 304 only to its own ETag."""
    sites = {url: SimpleNamespace(name=name, etag=etag, up=True) for url, name, etag in
             ((MIRROR, "first", 'W/"1"'), (DOCS, "docs", '"d1"'))}
    requests = []

    def get(url, *, headers, **kwargs):
        site, sent = sites[url], headers.get("If-None-Match")
        requests.append((url, sent))
        if not site.up:
            return httpx.Response(503)
        if sent == site.etag:
            return httpx.Response(304)
        return httpx.Response(200, json={"skills": [{"name": site.name}]}, headers={"ETag": site.etag})

    monkeypatch.setattr(skills_hub_http, "_ssrf_safe_http_get", get)
    return SimpleNamespace(mirror=sites[MIRROR], docs=sites[DOCS], requests=requests)


def _browse():
    return [skill.name for skill in search.HermesIndexSource(auth=search.GitHubAuth()).search("")]


def _advance(monkeypatch, seconds=HERMES_INDEX_TTL + 1):
    now = time.time() + seconds
    monkeypatch.setattr(time, "time", lambda: now)


def test_304_keeps_the_index_fresh_for_another_ttl(hosts, monkeypatch):
    assert _browse() == ["first"]
    _advance(monkeypatch)
    assert _browse() == ["first"]
    _advance(monkeypatch, HERMES_INDEX_TTL - 1)
    assert _browse() == ["first"]
    assert hosts.requests == [(MIRROR, None), (MIRROR, 'W/"1"')]


def test_new_etag_only_validates_the_matching_body(hosts, monkeypatch):
    assert _browse() == ["first"]
    hosts.mirror.name, hosts.mirror.etag = "second", '"2"'
    _advance(monkeypatch)
    assert _browse() == ["second"]
    _advance(monkeypatch)
    assert _browse() == ["second"]
    search._hermes_index_cache_file().write_bytes(b'{"skills":[{"name":"other!"}]}')
    _advance(monkeypatch)
    assert _browse() == ["second"]
    assert [sent for _, sent in hosts.requests] == [None, 'W/"1"', '"2"', None]


def test_an_etag_goes_back_only_to_the_host_that_issued_it(hosts, monkeypatch):
    hosts.mirror.up = False
    assert _browse() == ["docs"]
    _advance(monkeypatch)
    assert _browse() == ["docs"]
    # The mirror comes back carrying the same ETag value: the docs validator must not confirm its body.
    hosts.mirror.up, hosts.mirror.etag = True, hosts.docs.etag
    _advance(monkeypatch)
    assert _browse() == ["first"]
    assert hosts.requests == [
        (MIRROR, None), (DOCS, None),
        (MIRROR, None), (DOCS, '"d1"'),
        (MIRROR, None),
    ]

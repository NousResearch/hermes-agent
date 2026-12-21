"""The release's CDN77 purge covers exactly the mutable R2 objects the run wrote."""
import io
import json
import urllib.error

import pytest

from scripts.releases import cdn77

BASE = "https://hermes-assets.nousresearch.com"
FEED = "releases/darwin/stable/latest-mac.yml"
HEAD = "releases/stable/index.html"
CANARY_DMG = "releases/darwin/canary/HermesBundled-mac-arm64.dmg"
POOL = "releases/termux/canary/pool/main/h/hermes/hermes_1.0+canary.1_all.deb"
BY_HASH = "releases/termux/canary/dists/x/by-hash/SHA256/abc"
CACHE = "ci-cache/something"
OLD_FEED = "releases/linux/stable/latest-linux.yml"
CATALOG = "api/model-catalog.json"
OLD_CATALOG = "api/plugin-catalog.json"


def listing(modified):
    return {"keys": list(modified), "lastModified": modified}


def test_only_keys_written_since_the_run_began_are_purged():
    found = cdn77.updated_keys(listing({FEED: 200, OLD_FEED: 99, HEAD: 100}), since=100)
    assert found == [FEED, HEAD]


def test_objects_that_are_never_overwritten_are_not_purged():
    modified = dict.fromkeys([FEED, POOL, BY_HASH, CACHE], 500)
    assert cdn77.updated_keys(listing(modified), since=100) == [FEED]


def test_paths_are_the_encoded_public_url_path():
    assert cdn77.url_paths([CANARY_DMG, POOL], BASE) == [
        "/releases/darwin/canary/HermesBundled-mac-arm64.dmg",
        "/releases/termux/canary/pool/main/h/hermes/hermes_1.0%2Bcanary.1_all.deb",
    ]
    assert cdn77.url_paths(["a b/*.yml"], BASE + "/mirror") == ["/mirror/a%20b/%2A.yml"]


def test_batches_respect_the_per_request_path_limit():
    paths = [f"/p{n}" for n in range(cdn77.MAX_PATHS * 2 + 1)]
    sizes = [len(chunk) for chunk in cdn77.batches(paths)]
    assert sizes == [cdn77.MAX_PATHS, cdn77.MAX_PATHS, 1]


def http_error(code):
    return urllib.error.HTTPError("u", code, "m", {}, io.BytesIO(b'{"error":"x"}'))


def test_throttling_and_server_errors_are_retried_then_succeed():
    calls, naps = [], []

    def send(request):
        calls.append(request)
        if len(calls) < 3:
            raise http_error(429 if len(calls) == 1 else 503)
        return {"id": "job"}

    assert cdn77.purge_paths("42", "tok", ["/a"], send=send, sleep=naps.append) == {"id": "job"}
    assert len(calls) == 3 and len(naps) == 2
    request = calls[0]
    assert request.full_url == "https://api.cdn77.com/v3/cdn/42/job/purge/paths"
    assert request.get_header("Authorization") == "Bearer tok"
    assert json.loads(request.data) == {"paths": ["/a"]}


def test_a_rejected_purge_raises_without_retrying_or_leaking_the_token():
    calls = []

    def send(request):
        calls.append(request)
        raise http_error(403)

    with pytest.raises(RuntimeError, match="HTTP 403") as caught:
        cdn77.purge_paths("42", "secret-token", ["/a"], send=send, sleep=lambda _: None)
    assert len(calls) == 1 and "secret-token" not in str(caught.value)


@pytest.fixture
def configured(monkeypatch):
    monkeypatch.setenv("CDN77_API_TOKEN", "tok")
    monkeypatch.setenv("CDN77_CDN_ID", "42")
    monkeypatch.setenv("CLOUDFLARE_R2_PUBLIC_URL", BASE)
    monkeypatch.delenv("R2_DISPOSABLE_RUN", raising=False)


def test_purge_lists_releases_and_sends_one_job_for_the_changed_paths(configured, monkeypatch):
    seen = []

    def fake_list(prefix):
        seen.append(prefix)
        if prefix == "api/":
            return listing({CATALOG: 300, OLD_CATALOG: 1})
        return listing({FEED: 300, POOL: 300, OLD_FEED: 1})

    sent = []
    monkeypatch.setattr(cdn77.r2, "list_objects", fake_list)
    count = cdn77.purge(100, send=lambda request: sent.append(json.loads(request.data)) or {"id": "j"})
    assert sorted(seen) == ["api/", "releases/"]
    assert sent == [{"paths": ["/" + CATALOG, "/" + FEED]}]
    assert count == 2


def test_an_unlistable_prefix_still_purges_the_others_then_fails(configured, monkeypatch):
    def fake_list(prefix):
        if prefix == "api/":
            raise cdn77.r2.R2RequestError("GET", "/bucket", 503)
        return listing({FEED: 300})

    sent = []
    monkeypatch.setattr(cdn77.r2, "list_objects", fake_list)
    with pytest.raises(RuntimeError, match="could not list R2 api/"):
        cdn77.purge(100, send=lambda request: sent.append(json.loads(request.data)) or {"id": "j"})
    assert sent == [{"paths": ["/" + FEED]}]


def test_a_quiet_run_purges_nothing(configured, monkeypatch):
    monkeypatch.setattr(cdn77.r2, "list_objects", lambda prefix: listing({FEED: 1}))

    def send(request):
        raise AssertionError("nothing changed, nothing to send")

    assert cdn77.purge(100, send=send) == 0


def test_an_unconfigured_environment_warns_and_does_not_touch_r2(monkeypatch, capsys):
    monkeypatch.delenv("CDN77_API_TOKEN", raising=False)
    monkeypatch.delenv("CDN77_CDN_ID", raising=False)

    def explode(prefix):
        raise AssertionError("must not list R2 when the purge is unconfigured")

    monkeypatch.setattr(cdn77.r2, "list_objects", explode)
    assert cdn77.purge(0) == 0
    assert "::warning::CDN77 purge skipped" in capsys.readouterr().out


def test_dry_run_lists_paths_without_credentials_or_requests(monkeypatch, capsys):
    monkeypatch.delenv("CDN77_API_TOKEN", raising=False)
    monkeypatch.setenv("CLOUDFLARE_R2_PUBLIC_URL", BASE)
    monkeypatch.delenv("R2_DISPOSABLE_RUN", raising=False)
    monkeypatch.setattr(cdn77.r2, "list_objects", lambda prefix: listing({HEAD: 500}))
    assert cdn77.purge(100, dry_run=True) == 1
    assert f"purge /{HEAD}" in capsys.readouterr().out


def test_since_accepts_github_timestamps():
    assert cdn77.parse_since("2026-12-08T10:00:00Z") == cdn77.parse_since("2026-12-08T11:00:00+01:00")
    assert cdn77.parse_since("2026-12-08T10:00:00") == cdn77.parse_since("2026-12-08T10:00:00Z")


def test_prefetch_warms_the_staged_archive_objects_and_never_fails_the_release(monkeypatch, capsys):
    monkeypatch.setenv("CDN77_API_TOKEN", "tok")
    monkeypatch.setenv("CDN77_CDN_ID", "42")
    monkeypatch.setenv("CLOUDFLARE_R2_PUBLIC_URL", BASE)
    calls = []

    def send(request):
        calls.append(request)
        return {"id": "job"}

    assert cdn77.prefetch("rc.2-v1.0.2", ["apps/desktop/release/Hermes 1.0.msixbundle"], send=send) == 1
    assert calls[0].full_url == "https://api.cdn77.com/v3/cdn/42/job/prefetch"
    assert json.loads(calls[0].data) == {"paths": ["/releases/tag/rc.2-v1.0.2/Hermes%201.0.msixbundle"]}

    def rejected(request):
        raise http_error(403)

    assert cdn77.prefetch("rc.2-v1.0.2", ["a.msixbundle"], send=rejected, sleep=lambda _s: None) == 0
    assert "prefetch not queued" in capsys.readouterr().out
    monkeypatch.delenv("CDN77_API_TOKEN")
    assert cdn77.prefetch("rc.2-v1.0.2", ["a.msixbundle"], send=send) == 0
    assert len(calls) == 1

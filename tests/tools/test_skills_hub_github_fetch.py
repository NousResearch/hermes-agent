"""GitHubSource file downloads: which host serves a skill's files, and how many run at once."""

import threading
from unittest.mock import MagicMock, patch

import httpx
import pytest

from tools.skills_hub import _skills_hub_http_client
from tools.skills_hub_github import GitHubAuth, GitHubSource


@pytest.mark.parametrize("raw_status", [200, 404])
def test_pinned_file_comes_from_raw_and_spends_no_api_call(monkeypatch, raw_status):
    """Every file of a skill folder was one Contents API call: an anonymous user (60/h) could
    never install a skill with ~58+ files (remotion-best-practices: 143 calls, rate_limited).
    A pinned file now comes from raw.githubusercontent.com; a raw miss (private repo) still
    falls back to the API."""
    import tools.skills_hub as hub
    hosts = []

    def fake_get(url, **_kw):
        hosts.append(url.split("/")[2])
        ok = "raw.githubusercontent.com" not in url or raw_status == 200
        return httpx.Response(200 if ok else raw_status, content=b"body" if ok else b"")

    monkeypatch.setattr(hub, "_skills_hub_http_get", fake_get)
    auth = MagicMock(spec=GitHubAuth)
    auth.get_headers.return_value = {}
    assert GitHubSource(auth)._fetch_file_bytes("o/r", "s/a b.md", ref="c" * 40) == b"body"
    assert hosts == (["raw.githubusercontent.com"] if raw_status == 200
                     else ["raw.githubusercontent.com", "api.github.com"])


def test_unreachable_raw_host_falls_back_to_the_api_and_is_tried_once(monkeypatch):
    """A DNS-poisoned or NXDOMAIN raw.githubusercontent.com (api.github.com fine) raises
    SSRFConnectionBlocked, a ValueError the raw attempt did not catch: every install failed before
    the API fallback. A dropped-packet firewall costs a 15 s timeout per file, so stop after one."""
    import tools.skills_hub as hub
    from utils.url_safety import SSRFConnectionBlocked
    hosts = []

    def fake_get(url, **_kw):
        hosts.append(url.split("/")[2])
        if "raw.githubusercontent.com" in url:
            raise SSRFConnectionBlocked("DNS resolution failed for: raw.githubusercontent.com")
        return httpx.Response(200, content=b"body")

    monkeypatch.setattr(hub, "is_safe_url", lambda _url: True)
    monkeypatch.setattr(hub, "check_website_access", lambda _url: None)
    monkeypatch.setattr(hub, "_ssrf_safe_http_get", fake_get)
    auth = MagicMock(spec=GitHubAuth)
    auth.get_headers.return_value = {}
    source = GitHubSource(auth)
    assert [source._fetch_file_bytes("o/r", f"s/{i}.md", ref="c" * 40) for i in range(3)] == [b"body"] * 3
    assert hosts == ["raw.githubusercontent.com"] + ["api.github.com"] * 3


class TestGitHubSourceFetchTreeBlobs:
    """Regression for #107548: a skill's tree blobs are fetched concurrently, in the caller's context."""

    def test_blobs_are_fetched_concurrently_in_the_callers_context(self):
        md = "---\nname: demo\ndescription: demo\n---\n\nBody\n"
        paths = ["bin/a.mjs", "bin/b.mjs", "assets/c.html"]
        tree_entries = [{"path": f"skills/demo/{path}", "type": "blob", "mode": "100644"} for path in paths]
        # Every blob request must be in flight at once: a sequential fetch leaves the first one
        # waiting at the barrier until it times out.
        barrier = threading.Barrier(len(paths), timeout=5)
        client = object()
        seen_clients = []

        def fetch_bytes(repo, path, ref=None):
            seen_clients.append(_skills_hub_http_client.get())
            try:
                barrier.wait()
            except threading.BrokenBarrierError:
                return None
            return path.encode()

        source = GitHubSource(auth=MagicMock(spec=GitHubAuth))
        token = _skills_hub_http_client.set(client)
        try:
            with patch.object(source, "_fetch_file_content", return_value=md), \
                 patch.object(source, "_get_repo_tree", return_value=("main", tree_entries)), \
                 patch.object(source, "_fetch_file_bytes", side_effect=fetch_bytes):
                bundle = source.fetch("owner/repo/skills/demo")
        finally:
            _skills_hub_http_client.reset(token)

        assert bundle is not None
        assert list(bundle.files) == ["SKILL.md", *paths]
        assert bundle.files["bin/b.mjs"] == b"skills/demo/bin/b.mjs"
        assert bundle.metadata["source_revision"] == "main"
        # The workers use the caller's pooled SSRF-safe client, not a bare one-shot request.
        assert seen_clients == [client] * len(paths)

    def test_concurrent_blob_fetches_mint_one_app_token(self):
        """A cold GitHub App cache is filled once, before the fan-out: never by each worker."""
        auth = GitHubAuth()
        mints = []

        def mint():
            mints.append(threading.get_ident())
            return f"app-token-{len(mints)}"

        blobs = [(f"skills/demo/{index}.md", f"{index}.md") for index in range(8)]
        barrier = threading.Barrier(len(blobs), timeout=5)
        source = GitHubSource(auth=auth)
        source._raw_unusable = True  # every blob takes the authenticated API path

        def get(url, *, params=None, headers=None, **_kw):
            assert headers is not None
            barrier.wait()
            return MagicMock(status_code=200, content=headers["Authorization"].encode())

        files = {}
        with patch.object(GitHubAuth, "_try_pat", return_value=None), \
             patch.object(GitHubAuth, "_try_gh_cli", return_value=None), \
             patch.object(GitHubAuth, "_try_github_app", side_effect=mint), \
             patch.object(source, "_github_get", side_effect=get):
            assert source._fetch_tree_blobs("owner/repo", blobs, "main", files) is True

        assert mints == [threading.get_ident()]
        assert set(files.values()) == {b"token app-token-1"}

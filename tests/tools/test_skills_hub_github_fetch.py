"""GitHubSource manifest lookup and skill file downloads."""

from unittest.mock import MagicMock, patch

import httpx
import pytest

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


def test_single_manifest_tap_indexes_only_the_named_skill():
    src = GitHubSource(auth=MagicMock())
    src.taps = [tap for tap in src.DEFAULT_TAPS if tap["repo"] == "intel/dokimi"]
    manifest = "---\nname: hermes-memory-review\ndescription: Preview memory edits.\n---\n"
    with patch("tools.skills_hub_github._cached_metas", return_value=None), \
         patch("tools.skills_hub_github._cache_metas"), \
         patch.object(src, "_get_skillsh_groupings", return_value=None), \
         patch.object(src, "_fetch_file_content", return_value=manifest) as fetch:
        results = src.search("memory")
    assert [(s.identifier, s.trust_level) for s in results] == [
        ("intel/dokimi/dokimi/data/skills/hermes-memory-review", "community")
    ]
    fetch.assert_called_once_with("intel/dokimi", "dokimi/data/skills/hermes-memory-review/SKILL.md")


@pytest.mark.parametrize("prefix", ["", "skills/"])
def test_directory_tap_indexes_only_visible_child_directories(prefix):
    src = GitHubSource(auth=MagicMock())
    src.taps = [{"repo": "sample/catalog", "path": prefix}]
    entries = [
        {"type": "dir", "name": "memory-review"}, {"type": "dir", "name": ".config"},
        {"type": "dir", "name": "_draft"}, {"type": "file", "name": "README.md"},
    ]
    listing = MagicMock(status_code=200)
    listing.json.return_value = entries
    manifest = "---\nname: memory-review\ndescription: Preview memory edits.\n---\n"
    with patch("tools.skills_hub_github._cached_metas", return_value=None), \
         patch("tools.skills_hub_github._cache_metas"), \
         patch.object(src, "_github_get", return_value=listing), \
         patch.object(src, "_get_skillsh_groupings", return_value=None), \
         patch.object(src, "_fetch_file_content", return_value=manifest):
        results = src.search("")
    assert [s.identifier for s in results] == [f"sample/catalog/{prefix}memory-review"]

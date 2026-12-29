"""GitHubSource file downloads: which host serves a skill's files."""

from unittest.mock import MagicMock

import httpx
import pytest

import tools.skills_hub as hub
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


def test_tree_less_fetch_rejects_a_linked_directory_but_keeps_json_files(monkeypatch):
    """Without a repo tree each linked path is fetched through the Contents API. A directory answers
    with an ``application/json`` listing, which must reject the fetch; a real ``.json`` support file
    answers raw and is kept, whatever its content looks like."""
    md = "---\nname: demo\ndescription: demo\n---\n\nSee `references/clues/` and `references/data.json`.\n"
    raw_ct = {"content-type": "application/vnd.github.v3.raw; charset=utf-8"}
    listing = (200, b'[{"name": "a.md", "type": "file"}]', {"content-type": "application/json; charset=utf-8"})
    data_json = (200, b'[{"type": "object"}]', raw_ct)

    def serve(routes):
        def fake_get(self, url, **_kw):
            status, body, headers = routes[url.rsplit("/contents/", 1)[1]]
            return httpx.Response(status, content=body, headers=headers)
        return fake_get

    monkeypatch.setattr(hub, "_skills_hub_http_get", lambda *a, **k: httpx.Response(404))
    source = GitHubSource(auth=MagicMock(spec=GitHubAuth))
    monkeypatch.setattr(source, "_get_repo_tree", lambda _repo: None)
    monkeypatch.setattr(source, "_fetch_file_content", lambda *a, **k: md)
    monkeypatch.setattr(GitHubSource, "_github_get", serve({
        "skills/demo/references/clues": listing, "skills/demo/references/data.json": data_json}))
    assert source.fetch("owner/repo/skills/demo") is None

    # The same source (update checks reuse one) must not carry that verdict to a later fetch of the
    # same paths, whether the path is then gone or a file.
    monkeypatch.setattr(GitHubSource, "_github_get", serve({
        "skills/demo/references/clues": (404, b"{}", {"content-type": "application/json; charset=utf-8"}),
        "skills/demo/references/data.json": data_json}))
    assert set(source.fetch("owner/repo/skills/demo").files) == {"SKILL.md", "references/data.json"}
    monkeypatch.setattr(GitHubSource, "_github_get", serve({
        "skills/demo/references/clues": (200, b"# a file here", raw_ct),
        "skills/demo/references/data.json": data_json}))
    assert source.fetch("owner/repo/skills/demo").files["references/clues"] == b"# a file here"

    md_json_only = md.replace("`references/clues/` and ", "")
    source = GitHubSource(auth=MagicMock(spec=GitHubAuth))
    monkeypatch.setattr(source, "_get_repo_tree", lambda _repo: None)
    monkeypatch.setattr(source, "_fetch_file_content", lambda *a, **k: md_json_only)
    bundle = source.fetch("owner/repo/skills/demo")
    assert bundle is not None and bundle.files["references/data.json"] == b'[{"type": "object"}]'


def test_directory_path_is_not_read_as_a_skill_document(monkeypatch):
    """``inspect`` and ``fetch`` read SKILL.md through the same byte fetch: a path that is a directory is a miss."""
    listing = httpx.Response(
        200, content=b'[{"name": "SKILL.md", "path": "demo/SKILL.md", "type": "file"}]',
        headers={"content-type": "application/json; charset=utf-8"})
    monkeypatch.setattr(GitHubSource, "_github_get", lambda self, url, **_kw: listing)
    source = GitHubSource(auth=MagicMock(spec=GitHubAuth))
    assert source._fetch_file_content("owner/repo", "demo") is None


def _serve_skill(monkeypatch, tree, bodies):
    """A GitHubSource over a fake GitHub; returns it with the list of paths whose bytes were requested."""
    requested = []

    def fake_get(url, **_kw):
        path = url.split("/contents/", 1)[-1] if "/contents/" in url else url.split("/", 6)[-1]
        requested.append(path)
        return httpx.Response(200, content=bodies[path]) if path in bodies else httpx.Response(404)

    monkeypatch.setattr(hub, "_skills_hub_http_get", fake_get)
    auth = MagicMock(spec=GitHubAuth)
    auth.get_headers.return_value = {}
    source = GitHubSource(auth)
    monkeypatch.setattr(source, "_get_repo_tree", lambda _repo: tree and ("main", tree))
    if tree:
        source._tree_revisions["owner/repo"] = "c" * 40
    return source, requested


def _blobs(sizes, base="skills/demo/"):
    return [{"path": base + rel, "type": "blob", "mode": "100644", "size": size} for rel, size in sizes.items()]


_MIB = 1024 * 1024
_MD = b"---\nname: demo\ndescription: demo\n---\n\nSee `references/a.bin` and `references/b.bin`.\n"


@pytest.mark.parametrize("sizes, limit", [
    ({"SKILL.md": 9, "big.bin": 32 * _MIB + 1}, "per file"),
    ({"SKILL.md": 32 * _MIB + 1}, "per file"),
    ({"SKILL.md": 1, **{f"f{i}.bin": 32 * _MIB for i in range(8)}}, "in total"),
    ({"SKILL.md": 9, **{f"f{i}": 1 for i in range(10_000)}}, "files (limit"),
])
@pytest.mark.parametrize("identifier", ["skills/demo", "demo", "elsewhere/demo"])
def test_oversized_skill_directory_is_refused_before_any_download(monkeypatch, caplog, sizes, limit, identifier):
    """The repository decides how much a mirrored skill directory holds; the tree lists every size, so a
    directory over a limit is refused without requesting one file, however the identifier names it."""
    base = "deep/er/demo/" if identifier == "elsewhere/demo" else "skills/demo/"
    source, requested = _serve_skill(monkeypatch, _blobs(sizes, base), {base + "SKILL.md": _MD})
    assert source.fetch(f"owner/repo/{identifier}") is None
    assert not [path for path in requested if path.startswith(base)]
    assert limit in caplog.text


def test_skill_directory_at_the_limits_installs(monkeypatch):
    """At the limits, with files that are never downloaded (dotfiles, neighbours) not counted."""
    bodies = {"skills/demo/SKILL.md": _MD, **{f"skills/demo/f{i}": b"x" for i in range(9_999)}}
    sizes = {"SKILL.md": 32 * _MIB, **{f"f{i}": 32 * _MIB if i < 6 else 1 for i in range(9_999)}}
    sizes["f6"] += 256 * _MIB - sum(sizes.values())
    tree = _blobs({".cache": 900 * _MIB, **sizes})
    tree += _blobs({"huge.bin": 900 * _MIB}, "skills/other/")
    # An unrelated oversized directory at the first place looked at does not hide the skill.
    tree += _blobs({"huge.bin": 900 * _MIB}, "demo/")
    source, _ = _serve_skill(monkeypatch, tree, bodies)
    assert len(source.fetch("owner/repo/demo").files) == 10_000


def test_limits_hold_without_a_repo_tree(monkeypatch, caplog):
    """No tree means no sizes: the files fetched so far are counted, SKILL.md included."""
    import tools.skills_hub_github as github
    monkeypatch.setattr(github, "_MAX_SKILL_FILE_BYTES", 1000)
    monkeypatch.setattr(github, "_MAX_SKILL_BYTES", 1500)
    base = "skills/demo/"

    def fetch(a, b, md=_MD):
        source, requested = _serve_skill(monkeypatch, None, {
            base + "SKILL.md": md, base + "references/a.bin": b"x" * a, base + "references/b.bin": b"x" * b})
        return source.fetch("owner/repo/skills/demo"), requested

    assert len(fetch(700, 700)[0].files) == 3
    assert fetch(1001, 1)[0] is None and "per file" in caplog.text
    assert fetch(750, 750)[0] is None and "in total" in caplog.text
    refused, requested = fetch(1, 1, _MD + b"x" * 1000)
    assert refused is None and not [path for path in requested if "references" in path]
    monkeypatch.setattr(github, "_MAX_SKILL_FILES", 2)
    assert fetch(1, 1)[0] is None and "files (limit" in caplog.text

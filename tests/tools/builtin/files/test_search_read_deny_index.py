"""search_files resolves the credential read denylist once per list of results, not once per result path.

Regression for #159084: the result filter rebuilt the denylist (a ``resolve()`` per profile
home and store name) for every result path, so a search slowed down with the number of profiles.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import agent.file_safety as fs
from agent.read_deny_index import read_block_error, read_deny_index
from tools.builtin.files.models import SearchResult
from tools.builtin.files.operations import ShellFileOperations
from tools.builtin.files.result_paths import ResultPaths
from tools.builtin.files.tool import _filter_read_blocked_search_results, search_tool

DENIED = (
    "auth.json", ".env", "auth/google_oauth.json", "mcp-tokens", "mcp-tokens/github.json",
    "vault/vault.key", "skills/.hub/index.json",
)


@pytest.fixture()
def profile_homes(tmp_path, monkeypatch):
    """Session runs in profile ``active``; ``other`` is a sibling. Returns (root, active, sibling)."""
    root = tmp_path / "hermes_root"
    active, sibling = root / "profiles" / "active", root / "profiles" / "other"
    active.mkdir(parents=True)
    sibling.mkdir()
    monkeypatch.setattr(fs, "_hermes_home_path", lambda: active)
    monkeypatch.setattr(fs, "_hermes_root_path", lambda: root)
    return root, active, sibling


def _touch(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_dir():
        path.write_text("x", encoding="utf-8")
    return str(path)


def _count_calls(monkeypatch, name: str) -> list[int]:
    calls = [0]
    original = getattr(fs, name)

    def counted(*args, **kwargs):
        calls[0] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(fs, name, counted)
    return calls


def test_index_gives_the_same_verdict_as_a_fresh_denylist(profile_homes, tmp_path):
    root, active, sibling = profile_homes
    (active / "mcp-tokens").mkdir()
    paths = [_touch(home / rel) for home in (root, active, sibling) for rel in DENIED if rel != "mcp-tokens"]
    paths += [str(active / "mcp-tokens"), _touch(tmp_path / "project" / ".env"), "/proc/self/environ",
              _touch(tmp_path / "project" / "main.py"), _touch(sibling / "notes.md"), str(tmp_path / "missing.txt")]
    index = read_deny_index()
    for path in paths:
        assert read_block_error(path, index) == fs.get_read_block_error(path), path
    assert read_block_error(paths[0], index)
    assert read_block_error(str(tmp_path / "project" / "main.py"), index) is None


def test_filter_drops_credential_hits_from_every_result_shape(profile_homes, tmp_path):
    root, active, sibling = profile_homes
    kept = _touch(tmp_path / "project" / "main.py")
    denied = [_touch(home / rel) for home in (root, active, sibling) for rel in ("auth.json", ".env", "vault/vault.key")]
    result = SearchResult(files=[kept, *denied], counts={kept: 2, **dict.fromkeys(denied, 1)})
    assert _filter_read_blocked_search_results(result, ResultPaths("deny-index")) == 2 * len(denied)
    assert result.files == [kept]
    assert result.counts == {kept: 2}


@pytest.mark.parametrize("query", [
    {"target": "files", "pattern": "*.py"},
    {"target": "content", "pattern": "needle"},
    {"target": "content", "pattern": "needle", "output_mode": "count"},
    {"target": "content", "pattern": "needle", "output_mode": "files_only"},
])
def test_denylist_builds_do_not_grow_with_the_matches(profile_homes, tmp_path, monkeypatch, query):
    """One for the search root, one for the rows, one for the completeness note's hidden files."""
    builds = _count_calls(monkeypatch, "_credential_store_dirs")
    per_size = []
    for size in (2, 40):
        project = tmp_path / f"project{size}"
        project.mkdir()
        for i in range(size):
            (project / f"f{i}.py").write_text("needle\n", encoding="utf-8")
            (project / ".hidden").mkdir(parents=True, exist_ok=True)
            (project / ".hidden" / f"h{i}.py").write_text("needle\n", encoding="utf-8")
        builds[0] = 0
        out = json.loads(search_tool(path=str(project), task_id=f"deny-index-{size}", limit=500, **query))
        assert out.get("total_count", 0) >= size, out
        if query["target"] == "content":
            assert f"{size} more file(s) match there" in out["complete"], out
        per_size.append(builds[0])
    assert per_size[0] == per_size[1] <= 3


def test_profile_created_between_searches_is_denied_in_the_next(profile_homes):
    root, _active, sibling = profile_homes
    _touch(sibling / "notes.json")
    late = root / "profiles" / "late"

    def search() -> list[str]:
        out = json.loads(search_tool(pattern="*.json", target="files", path=str(root / "profiles"), task_id="deny-late"))
        return sorted(out.get("files", []))

    assert search() == [str(sibling / "notes.json")]
    _touch(late / "auth.json")
    _touch(late / "notes.json")
    assert search() == sorted([str(sibling / "notes.json"), str(late / "notes.json")])


def test_a_credential_link_made_while_the_search_runs_is_refused(profile_homes, tmp_path, monkeypatch):
    """The rows are judged by the disk as it is once the search has returned, not as it was before."""
    _root, active, _sibling = profile_homes
    secret = _touch(tmp_path / "project" / "innocent.json")
    search = ShellFileOperations.search

    def search_then_link(self, *args, **kwargs):
        result = search(self, *args, **kwargs)
        (active / "auth.json").symlink_to(secret)
        return result

    monkeypatch.setattr(ShellFileOperations, "search", search_then_link)
    out = json.loads(search_tool(pattern="*.json", target="files", path=str(tmp_path / "project"), task_id="deny-race"))
    assert "1 result(s) omitted" in out["_omitted"], out
    assert not out.get("files")

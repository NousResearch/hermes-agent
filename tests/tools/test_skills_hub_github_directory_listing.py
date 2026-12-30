"""A directory path must never be installed as if it were a file.

The Contents API ignores ``Accept: application/vnd.github.v3.raw`` for a *directory* and answers
with its JSON listing, so ``_fetch_file_bytes`` returns "content" that is really an API dump.
With the git tree available this never surfaces (``_collect_tree_files`` mirrors the tree); without
it, ``fetch()`` resolves referenced paths one at a time and a SKILL.md link to a directory used to
install a support file whose body was a 174 KB JSON array — installed, listed, and unusable.

Also covers the caps on a mirrored bundle: the whole skill directory is downloaded, so the repo
decides the download size, and the tree already carries every size for free.
"""

import json
from unittest.mock import MagicMock

from tools.skills_hub_github import (
    _MAX_SKILL_BUNDLE_BYTES,
    _MAX_SKILL_BUNDLE_FILES,
    _MAX_SKILL_FILE_BYTES,
    GitHubAuth,
    GitHubSource,
    _looks_like_directory_listing,
)

SKILL_MD = """---
name: demo
description: A demo skill.
---

See [the archive](references/archive) for the details.
"""


def _listing(entries=2):
    return json.dumps([
        {"name": f"f{i}.md", "path": f"demo/references/f{i}.md", "type": "file", "size": 10}
        for i in range(entries)
    ]).encode()


def _source(monkeypatch, files):
    """A GitHubSource whose tree lookup misses and whose bytes come from ``files``."""
    auth = MagicMock(spec=GitHubAuth)
    auth.get_headers.return_value = {}
    source = GitHubSource(auth)
    monkeypatch.setattr(source, "_get_repo_tree", lambda repo: None)
    monkeypatch.setattr(source, "_fetch_file_bytes", lambda repo, path, ref=None: files.get(path))
    return source


def test_directory_listing_is_recognized():
    assert _looks_like_directory_listing(_listing()) is True


def test_file_bodies_are_not_mistaken_for_a_listing():
    # Real files that legitimately start with a bracket must still install.
    assert _looks_like_directory_listing(b'"""Skills Hub adapter."""') is False
    assert _looks_like_directory_listing(b"[1, 2, 3]") is False          # JSON, but not a listing
    assert _looks_like_directory_listing(b'[{"name": "x"}]') is False    # no type/path shape
    assert _looks_like_directory_listing(b"[]") is False                 # empty
    assert _looks_like_directory_listing(b"[] not json at all") is False


def test_fallback_refuses_a_referenced_directory(monkeypatch):
    """No tree + a SKILL.md link to a directory: refuse, do not store the listing."""
    source = _source(monkeypatch, {
        "demo/SKILL.md": SKILL_MD.encode(),
        "demo/references/archive": _listing(),
    })
    assert source.fetch("o/r/demo") is None


def test_fallback_still_installs_a_real_referenced_file(monkeypatch):
    """The same link, resolving to a file: installs normally (the guard is shape-based, not path-based)."""
    source = _source(monkeypatch, {
        "demo/SKILL.md": SKILL_MD.encode(),
        "demo/references/archive": b"# real content",
    })
    bundle = source.fetch("o/r/demo")
    assert bundle is not None
    assert bundle.files["references/archive"] == b"# real content"


def test_directory_listing_is_not_parsed_as_skill_metadata(monkeypatch):
    """``inspect`` reads SKILL.md through ``_fetch_file_content``: a listing must read as a miss."""
    auth = MagicMock(spec=GitHubAuth)
    auth.get_headers.return_value = {}
    source = GitHubSource(auth)
    monkeypatch.setattr(source, "_fetch_file_bytes", lambda repo, path, ref=None: _listing())
    assert source._fetch_file_content("o/r", "demo") is None


def _entries(file_count=1, size=10):
    entries = [{"path": "demo/SKILL.md", "type": "blob", "mode": "100644", "size": size}]
    entries += [
        {"path": f"demo/f{i}.bin", "type": "blob", "mode": "100644", "size": size}
        for i in range(file_count)
    ]
    return entries


def _collect(monkeypatch, entries):
    auth = MagicMock(spec=GitHubAuth)
    auth.get_headers.return_value = {}
    source = GitHubSource(auth)
    monkeypatch.setattr(source, "_add_support_file", lambda *a, **k: True)
    return source._collect_tree_files("o/r", "demo", entries, "c" * 40, set(), {"SKILL.md": "x"})


def test_oversized_member_is_refused(monkeypatch):
    assert _collect(monkeypatch, _entries(size=_MAX_SKILL_FILE_BYTES + 1)) is None


def test_too_many_files_is_refused(monkeypatch):
    assert _collect(monkeypatch, _entries(file_count=_MAX_SKILL_BUNDLE_FILES + 1)) is None


def test_oversized_bundle_is_refused(monkeypatch):
    # Each file is under the per-file cap; together they blow the bundle cap.
    per_file = _MAX_SKILL_FILE_BYTES
    count = (_MAX_SKILL_BUNDLE_BYTES // per_file) + 1
    assert _collect(monkeypatch, _entries(file_count=count, size=per_file)) is None


def test_a_normal_bundle_passes_the_caps(monkeypatch):
    assert _collect(monkeypatch, _entries(file_count=3, size=11)) is True

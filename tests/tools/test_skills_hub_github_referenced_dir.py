"""Regression tests: a SKILL.md that references a *directory* must not sink the bundle.

hindsightai/hindsight's hindsight-docs skill references ``references/developer/api/`` (a
directory) in its grep-instruction examples. ``_collect_tree_files`` skipped tree entries, so
the referenced directory never landed in ``files`` and the completeness check classified it
as a symlink escape attempt — a hard rejection of the whole bundle ("Rejected non-regular
referenced file"). A directory is not an escape attempt: it is satisfied by the blobs fetched
under it. Symlinks (mode 120000) keep the hard rejection.
"""

from unittest.mock import MagicMock

import pytest

from tools.skills_hub_github import GitHubAuth, GitHubSource, _tree_members


def _source() -> GitHubSource:
    auth = MagicMock(spec=GitHubAuth)
    auth.get_headers.return_value = {}
    src = GitHubSource(auth)
    # No network in these tests: every blob "download" succeeds with its path as content.
    src._fetch_file_bytes = lambda repo, item_path, **kw: item_path.encode()
    return src


def _entries(*paths_types):
    return [{"path": p, "type": t, "mode": m} for p, t, m in paths_types]


def test_referenced_directory_is_satisfied_by_its_children():
    """The hindsight-docs shape: SKILL.md references ``references/api/`` (a tree entry);
    the blobs under it are fetched, so the reference is satisfied — no rejection."""
    src = _source()
    entries = _entries(
        ("skills/demo/SKILL.md", "blob", "100644"),
        ("skills/demo/references", "tree", "040000"),
        ("skills/demo/references/api", "tree", "040000"),
        ("skills/demo/references/api/retain.md", "blob", "100644"),
    )
    files: dict = {"SKILL.md": b"body"}
    result = src._collect_tree_files(
        "o/r", "skills/demo", entries, "c" * 40,
        {"references/api", "references/api/retain.md"}, files,
    )
    assert result is True
    assert "references/api/retain.md" in files
    # The directory itself is not installed as a file.
    assert "references/api" not in files


def test_referenced_empty_directory_does_not_reject():
    """A referenced directory with no children (empty dir, or prose over-match) warns and
    continues — it is not an escape attempt."""
    src = _source()
    entries = _entries(
        ("skills/demo/SKILL.md", "blob", "100644"),
        ("skills/demo/references", "tree", "040000"),
        ("skills/demo/references/empty", "tree", "040000"),
    )
    files: dict = {"SKILL.md": b"body"}
    result = src._collect_tree_files(
        "o/r", "skills/demo", entries, "c" * 40, {"references/empty"}, files,
    )
    assert result is True
    assert files == {"SKILL.md": b"body"}


def test_referenced_symlink_still_hard_rejects():
    """The escape-attempt guard is preserved: a referenced path that is a symlink (mode
    120000) in the tree still rejects the whole bundle."""
    src = _source()
    entries = _entries(
        ("skills/demo/SKILL.md", "blob", "100644"),
        ("skills/demo/references", "tree", "040000"),
        ("skills/demo/references/evil", "blob", "120000"),
    )
    files: dict = {"SKILL.md": b"body"}
    result = src._collect_tree_files(
        "o/r", "skills/demo", entries, "c" * 40, {"references/evil"}, files,
    )
    assert result is None


def test_missing_referenced_file_still_warns_and_continues():
    """Pre-existing behaviour (#66760/#90081): a referenced path absent from the tree is a
    dangling link — warn, install without it, keep going."""
    src = _source()
    entries = _entries(
        ("skills/demo/SKILL.md", "blob", "100644"),
        ("skills/demo/references", "tree", "040000"),
        ("skills/demo/references/real.md", "blob", "100644"),
    )
    files: dict = {"SKILL.md": b"body"}
    result = src._collect_tree_files(
        "o/r", "skills/demo", entries, "c" * 40,
        {"references/real.md", "references/gone.md"}, files,
    )
    assert result is True
    assert "references/real.md" in files
    assert "references/gone.md" not in files


def test_tree_members_reports_directory_flag():
    """``_tree_members`` distinguishes plain tree entries (is_dir=True) from symlinks
    (is_regular_blob=False, is_dir=False) so callers can tell them apart."""
    entries = _entries(
        ("s/a", "blob", "100644"),
        ("s/sub", "tree", "040000"),
        ("s/link", "blob", "120000"),
    )
    members = list(_tree_members(entries, "s/"))
    by_path = {rel: (regular, is_dir) for rel, _item, regular, is_dir in members}
    assert by_path == {"a": (True, False), "sub": (False, True), "link": (False, False)}


def test_official_source_live_repo_fetch_skips_directory_entries(monkeypatch):
    """The other ``_tree_members`` caller (OptionalSkillSource live-repo fetch) unpacks the
    new 4-tuple and skips directory entries instead of trying to download them as blobs."""
    from tools import skills_hub_official as official

    src = official.OptionalSkillSource.__new__(official.OptionalSkillSource)
    github = MagicMock()
    github._fetch_file_bytes.side_effect = lambda repo, item_path: item_path.encode()
    github._get_repo_tree.return_value = ("sha123", [])
    src._github = github
    src._remote_dirs = {"cat/demo": True}
    src._optional_dir = MagicMock()
    src._auth = None

    entries = _entries(
        ("optional-skills/cat/demo/SKILL.md", "blob", "100644"),
        ("optional-skills/cat/demo/references", "tree", "040000"),
        ("optional-skills/cat/demo/references/a.md", "blob", "100644"),
    )
    github._get_repo_tree.return_value = ("sha123", entries)
    monkeypatch.setattr(official.OptionalSkillSource, "_upstream_pointer_from_content",
                        lambda self, content: None)
    bundle = src._fetch_from_live_repo("cat/demo")
    assert bundle is not None
    assert "SKILL.md" in bundle.files
    assert "references/a.md" in bundle.files
    # The directory entry was skipped, never downloaded.
    assert "references" not in bundle.files
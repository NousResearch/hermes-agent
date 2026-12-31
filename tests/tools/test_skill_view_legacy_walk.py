"""skill_view's legacy flat ``<name>.md`` lookup must not list directories inside skill packages
(every match there is package-owned and rejected), while add/rename/remove stay visible."""

import json
import os
import sys
from unittest.mock import patch

import pytest

from tools.skills_tool import _is_package_owned_markdown, _iter_legacy_flat_md, skill_view


def _sk(name: str) -> str:
    return f"---\nname: {name}\ndescription: d {name}\n---\nbody {name}\n"


def _w(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _view(root, name):
    with patch("tools.skills_tool.SKILLS_DIR", root):
        return json.loads(skill_view(name, preprocess=False))


def test_legacy_lookup_does_not_list_skill_package_internals(tmp_path, monkeypatch):
    root = tmp_path / "skills"
    _w(root / "cat" / "pkg" / "SKILL.md", _sk("pkg"))
    for i in range(5):  # a package with a deep non-support tree (e.g. vendored docs)
        _w(root / "cat" / "pkg" / "docs" / f"d{i}" / "x" / "page.md", "owned")
    _w(root / "cat" / "flat.md", _sk("flat"))
    listed = []
    real = os.scandir

    def counting(p="."):
        listed.append(p)
        return real(p)

    monkeypatch.setattr(os, "scandir", counting)
    assert list(_iter_legacy_flat_md(root, "flat.md")) == [root / "cat" / "flat.md"]
    if sys.version_info >= (3, 13):
        assert str(root) in [os.fspath(p) for p in listed if isinstance(p, (str, os.PathLike))], listed
        pkg = os.path.join(str(root), "cat", "pkg")
        inside = [p for p in listed if isinstance(p, (str, os.PathLike))
                  and (os.fspath(p) + os.sep).startswith(pkg + os.sep)]
        assert not inside, inside
    monkeypatch.setattr(os, "scandir", real)
    assert _view(root, "flat")["path"] == os.path.join("cat", "flat.md")


def _rel(paths, root):
    return [os.path.relpath(p, root) for p in paths]


def _assert_matches_rglob(root, names):
    """Accepted legacy hits equal rglob's in exact order on every supported Python version."""
    for n in names:
        want = _rel([p for p in root.rglob(f"{n}.md") if not _is_package_owned_markdown(p, root)], root)
        got = _rel([p for p in _iter_legacy_flat_md(root, f"{n}.md")
                    if not _is_package_owned_markdown(p, root)], root)
        assert got == want, n


def test_legacy_lookup_sees_add_rename_remove(tmp_path):
    root = tmp_path / "skills"
    _w(root / "cat" / "pkg" / "SKILL.md", _sk("pkg"))
    _w(root / "cat" / "pkg" / "sub" / "owned.md", _sk("owned"))
    _w(root / "Owned.md", _sk("Owned"))  # case variant: the filesystem's own case rule decides
    (root / "a" / "owned.md").mkdir(parents=True)  # rglob matches directories too
    _w(tmp_path / "outside" / "owned.md", _sk("owned"))
    (root / "link").symlink_to(tmp_path / "outside", target_is_directory=True)  # never entered
    # Competing sibling branches with a deeper match: the walk order is rglob's.
    for rel in ("a/sib.md", "a/x/y/sib.md", "b/sib.md", "b/z/sib.md", "c/q/r/s/sib.md", "sib.md"):
        _w(root / rel, _sk("sib"))
    _assert_matches_rglob(root, ["owned", "Owned", "flat", "pkg", "sib"])
    (root / "a" / "owned.md").rmdir()
    (root / "Owned.md").unlink()
    assert _view(root, "owned")["success"] is False  # package-owned markdown never shadows
    assert _view(root, "flat")["success"] is False
    _w(root / "cat" / "flat.md", _sk("flat"))
    assert _view(root, "flat")["path"] == os.path.join("cat", "flat.md")
    (root / "cat" / "flat.md").rename(root / "other.md")
    assert _view(root, "flat")["success"] is False
    assert _view(root, "other")["path"] == "other.md"
    (root / "other.md").unlink()
    assert _view(root, "other")["success"] is False
    (root / "cat" / "pkg" / "SKILL.md").unlink()  # package gone: its markdown becomes a legacy skill
    assert _view(root, "owned")["path"] == os.path.join("cat", "pkg", "sub", "owned.md")
    _assert_matches_rglob(root, ["owned", "flat", "other", "sib"])


@pytest.mark.parametrize("name", ["cat/foo", "../flat", "./foo", "/foo", "alias/foo", "a\\b", "C:foo"])
def test_path_shaped_names_keep_rglob_exactly(tmp_path, name):
    """Multi-component, separator, drive and dot names are rglob's, errors and duplicates included."""
    root = tmp_path / "skills"
    for rel in ("pkg/SKILL.md", "pkg/foo.md", "flat.md", "a/cat/foo.md", "b/x/cat/foo.md"):
        _w(root / rel, _sk("s"))
    _w(tmp_path / "out" / "foo.md", _sk("s"))
    (root / "alias").symlink_to(tmp_path / "out", target_is_directory=True)

    def run(walk):
        try:  # rglob may raise on the call itself or while iterating
            return [os.fspath(p) for p in walk(root, f"{name}.md")]
        except Exception as exc:  # the exception type is the compared result
            return type(exc)

    assert run(_iter_legacy_flat_md) == run(type(root).rglob)

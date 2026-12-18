"""skill_view's legacy flat ``<name>.md`` lookup must not list directories inside skill packages
(every match there is package-owned and rejected), while add/rename/remove stay visible."""

import json
import os
import sys
from unittest.mock import patch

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
        listed.append(os.fspath(p))
        return real(p)

    monkeypatch.setattr(os, "scandir", counting)
    assert _view(root, "flat")["success"] is True
    pkg = os.path.join(str(root), "cat", "pkg") + os.sep
    deep = [p for p in listed if p.startswith(pkg + "docs" + os.sep)]
    # iter_skill_index_files still descends pkg/docs (one listing per dir, 11 dirs);
    # the legacy lookup must not add a second pass over them.
    assert len(deep) <= 11, deep


def _assert_matches_rglob(root, names):
    """Accepted legacy hits equal rglob's (in rglob's order where CPython walks the same way)."""
    for n in names:
        want = [p for p in root.rglob(f"{n}.md") if not _is_package_owned_markdown(p, root)]
        got = [p for p in _iter_legacy_flat_md(root, f"{n}.md") if not _is_package_owned_markdown(p, root)]
        assert (got if sys.version_info >= (3, 13) else set(got)) == (
            want if sys.version_info >= (3, 13) else set(want)), n


def test_legacy_lookup_sees_add_rename_remove(tmp_path):
    root = tmp_path / "skills"
    _w(root / "cat" / "pkg" / "SKILL.md", _sk("pkg"))
    _w(root / "cat" / "pkg" / "sub" / "owned.md", _sk("owned"))
    _w(root / "Owned.md", _sk("Owned"))  # case variant: the filesystem's own case rule decides
    (root / "a" / "owned.md").mkdir(parents=True)  # rglob matches directories too
    _w(tmp_path / "outside" / "owned.md", _sk("owned"))
    (root / "link").symlink_to(tmp_path / "outside", target_is_directory=True)  # never entered
    _assert_matches_rglob(root, ["owned", "Owned", "flat", "pkg"])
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
    _assert_matches_rglob(root, ["owned", "flat", "other"])

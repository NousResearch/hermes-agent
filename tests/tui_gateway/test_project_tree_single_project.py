"""``build_tree(only_project_id=...)``: the drill-in reply for one project, built without the rest.

Expected values come from the full tree, so any difference between the two paths fails here.
"""

from __future__ import annotations

import pytest

from tests.tui_gateway.test_project_tree import _project, _resolver, _session
from tui_gateway import project_tree as pt


def _mixed():
    """Explicit (by id and by folder), auto git repos incl. a linked worktree, a basename
    collision, a non-git workspace, a junk root, and Home rows."""
    projects = [
        _project("p-web", "Web", ["/w/web"]),
        _project("p-ops", "Ops", ["/w/ops"]),
        _project("p-old", "Old", ["/w/old"], archived=True),
    ]
    resolve = _resolver({
        "/w/web": ("/w/web", "/w/web"),
        "/w/api": ("/w/api", "/w/api"),
        "/w/api-wt": ("/w/api", "/w/api-wt"),
        "/a/tools": ("/a/tools", "/a/tools"),
        "/b/tools": ("/b/tools", "/b/tools"),
        "/w/old": ("/w/old", "/w/old"),
        "/junk": ("/junk", "/junk"),
    })
    sessions = [
        _session("/w/web", branch="main", started_at=10, last_active=10),
        _session("", project_id="p-ops", started_at=11, last_active=11),
        _session("/w/ops/sub", started_at=12, last_active=12),
        _session("/w/api", branch="main", started_at=13, last_active=13),
        _session("/w/api-wt", branch="feat", started_at=14, last_active=14),
        _session("/a/tools", branch="main", started_at=15, last_active=15),
        _session("/b/tools", branch="main", started_at=16, last_active=16),
        _session("/w/old", branch="main", project_id="p-old", started_at=17, last_active=17),
        _session("/notes", started_at=18, last_active=18),
        _session("/junk", started_at=19, last_active=19),
        _session("/w/web", project_id="", started_at=20, last_active=20),
        _session("", started_at=21, last_active=21),
    ]
    kwargs = dict(preview_limit=0, hydrate=True, is_junk_root=lambda r: r == "/junk",
                  is_junk_cwd=lambda _c: False, exists=lambda _p: True)
    return projects, sessions, resolve, kwargs


def _ids(tree):
    return [p["id"] for p in tree["projects"]]


def test_fixture_covers_every_tier():
    projects, sessions, resolve, kwargs = _mixed()
    full = pt.build_tree(projects, sessions, [], resolve, **kwargs)
    nodes = full["projects"]
    assert {"p-web", "p-ops"} <= set(_ids(full))
    assert any(p.get("isAuto") for p in nodes)
    assert any(p.get("isNoProject") for p in nodes)
    assert len({p["label"] for p in nodes if p.get("isAuto")}) == sum(1 for p in nodes if p.get("isAuto"))
    assert "tools" not in {p["label"] for p in nodes}  # the basename collision was disambiguated


@pytest.mark.parametrize("pick", ["each", pt.NO_PROJECT_ID, "p-old", "missing"])
def test_one_project_matches_the_full_tree(pick):
    projects, sessions, resolve, kwargs = _mixed()
    full = pt.build_tree(projects, sessions, [], resolve, **kwargs)
    for pid in _ids(full) if pick == "each" else [pick]:
        expected = [p for p in full["projects"] if p["id"] == pid][:1]
        got = pt.build_tree(projects, sessions, [], resolve, only_project_id=pid, **kwargs)
        assert got["projects"] == expected, pid


def test_explicit_project_builds_only_itself(monkeypatch):
    projects, sessions, resolve, kwargs = _mixed()
    built, bucketed = [], []
    real_build, real_buckets = pt._build_repos, pt._auto_buckets
    monkeypatch.setattr(pt, "_build_repos", lambda s, *a, **k: built.append(len(s)) or real_build(s, *a, **k))
    monkeypatch.setattr(pt, "_auto_buckets", lambda *a, **k: bucketed.append(1) or real_buckets(*a, **k))

    got = pt.build_tree(projects, sessions, [], resolve, only_project_id="p-ops", **kwargs)

    assert _ids(got) == ["p-ops"]
    assert built == [2] and bucketed == []

"""Project consolidation: a merge needs a choice for every conflicting field, keeps a shared
folder once, keeps chats filed under the source visible in the target, and undoes completely."""

from __future__ import annotations

import pytest

from hermes_cli import projects_db as pdb
from tui_gateway.methods_projects import _tree_projects
from tui_gateway.project_tree import NO_PROJECT_ID, build_tree


def _owners(conn, sessions: list[dict]) -> dict[str, str]:
    """Which sidebar group each chat lands in, from the tree's real inputs and builder."""
    collected: dict[str, list[dict]] = {}
    build_tree(_tree_projects(pdb, conn), sessions, [], None, preview_limit=0, collect_sessions=collected)
    owners = {s["id"]: group for group, rows in collected.items() for s in rows}
    return {s["id"]: owners.get(s["id"], NO_PROJECT_ID) for s in sessions}


def _state(conn) -> list[dict]:
    return [
        {**p.to_dict(), "folders": sorted((f.path, f.label, f.is_primary) for f in p.folders)}
        for p in pdb.list_projects(conn, include_archived=True)
    ]


def test_merge_requires_a_choice_dedupes_folders_and_rolls_back(tmp_path):
    shared, a_only, b_only, misc = (tmp_path / n for n in ("shared", "a-only", "b-only", "misc"))
    with pdb.connect_closing(tmp_path / "projects.db") as conn:
        a = pdb.create_project(conn, name="Research", folders=[str(a_only), str(shared)],
                               description="Cite every source.", icon="R")
        b = pdb.create_project(conn, name="Agent", folders=[str(b_only), str(shared)],
                               description="Ship small PRs.", allow_duplicate_path=True)
        pdb.set_active(conn, a)
        sessions = [
            {"id": "filed-a", "cwd": str(misc), "project_id": a, "started_at": 1},
            {"id": "filed-b", "cwd": str(misc), "project_id": b, "started_at": 2},
            {"id": "folder-a", "cwd": str(a_only / "src"), "project_id": None, "started_at": 3},
            {"id": "folder-b", "cwd": str(b_only), "project_id": None, "started_at": 4},
            {"id": "unfiled", "cwd": str(misc), "project_id": None, "started_at": 5},
        ]
        before_state, before_owners = _state(conn), _owners(conn, sessions)
        assert before_owners == {"filed-a": a, "filed-b": b, "folder-a": a, "folder-b": b,
                                 "unfiled": before_owners["unfiled"]}
        assert before_owners["unfiled"] not in {a, b}

        # The preview names the conflict; applying without a choice writes nothing.
        plan = pdb.plan_merge(conn, "research", "agent")
        assert [c.field for c in plan.conflicts] == ["description"]
        assert [f.path for f in plan.added_folders] == [str(a_only)]
        assert list(plan.shared_folders) == [str(shared)]
        with pytest.raises(pdb.MergeChoiceRequired) as refused:
            pdb.merge_projects(conn, a, b)
        assert refused.value.fields == ("description",)
        with pytest.raises(pdb.MergeChoiceRequired):
            pdb.merge_projects(conn, a, b, keep={"description": "both"})
        assert _state(conn) == before_state

        pdb.merge_projects(conn, a, b, keep={"description": "source"})
        target = pdb.get_project(conn, b)
        assert sorted(f.path for f in target.folders) == sorted({str(a_only), str(b_only), str(shared)})
        assert (target.description, target.icon) == ("Cite every source.", "R")
        assert pdb.get_project(conn, a).archived and pdb.get_active_id(conn) == b
        # Both memberships survive: the source's filed and folder chats now read as the target's.
        assert _owners(conn, sessions) == {**before_owners, "filed-a": b, "folder-a": b}

        restored = pdb.unmerge_project(conn, a)
        assert restored.id == a and not restored.archived
        assert _state(conn) == before_state
        assert _owners(conn, sessions) == before_owners
        assert pdb.get_active_id(conn) == a
        with pytest.raises(ValueError):
            pdb.unmerge_project(conn, a)

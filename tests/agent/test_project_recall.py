"""Project-only recall beyond ``session_search``: built-in memory and refiling a chat.

A chat inside a project with project-only recall keeps its memory in the project's own store and reads none
of the profile's shared memory; a chat outside never sees the project's memory. A chat may not be refiled
across the boundary in either direction.
"""

import json
import sqlite3
from types import SimpleNamespace

import pytest

from agent.agent_init import _init_memory
from agent.project_recall import refuse_refile_across_boundary
from hermes_cli import projects_db
from persistence.authority.runtime import parse_project_membership
from persistence.core.errors import AuthorityRefusal
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session


@pytest.fixture
def project_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "memories").mkdir()
    (home / "memories" / "MEMORY.md").write_text("shared fact: client is Orion Ltd\n", encoding="utf-8")
    with projects_db.connect_closing() as conn:
        pid = projects_db.create_project(conn, name="Alpha")
        since = projects_db.set_recall_only(conn, pid, True)
        other = projects_db.create_project(conn, name="Shared")
    with open_persistence(profile_scope(home=home)) as db:
        for sid in ("inside", "outside", "early", "fresh"):
            seed_session(db, sid, "desktop")
        for sid in ("inside", "outside", "early"):
            seed_messages(db, sid, {"role": "user", "content": "hello"})
    with sqlite3.connect(home / "state.db") as conn:
        for sid, project, started in (("inside", pid, since + 1), ("outside", None, since + 1), ("early", pid, since - 1)):
            conn.execute("UPDATE sessions SET project_id = ?, started_at = ? WHERE id = ?", (project, started, sid))
    return home, pid, other


def _agent(home, session_id):
    db = open_persistence(profile_scope(home=home))
    agent = SimpleNamespace(enabled_toolsets=["memory"], disabled_toolsets=[], persistence=db, session_id=session_id,
                            platform="desktop")
    _init_memory(agent, {"memory": {"memory_enabled": True, "user_profile_enabled": True}}, True, "desktop")
    db.close()
    return agent


def test_memory_is_two_way_isolated(project_home):
    home, pid, _ = project_home
    inside = _agent(home, "inside")
    assert "Orion" not in (inside._memory_store.format_for_system_prompt("memory") or "")
    assert inside._memory_store.add("memory", "project fact: client is Zephyr Corp")["success"] is True
    assert "Zephyr" in (home / "memories" / "projects" / pid / "MEMORY.md").read_text(encoding="utf-8")
    for sid in ("outside", "early"):
        outside = _agent(home, sid)
        snapshot = outside._memory_store.format_for_system_prompt("memory") or ""
        assert "Orion" in snapshot and "Zephyr" not in snapshot, sid
    assert "Zephyr" in (_agent(home, "inside")._memory_store.format_for_system_prompt("memory") or "")


def test_staged_project_note_is_approved_into_its_own_store_only(project_home):
    """A note staged for approval inside a project lands in that project's store whoever approves it: the
    gateway's shared store or an outside chat's live store. A record naming another profile's store is refused."""
    from approval import write_approval as wa
    from hermes_cli.write_approval_commands import handle_pending_subcommand
    from tools.memory_tool import load_on_disk_store, memory_tool
    home, pid, _ = project_home
    (home / "config.yaml").write_text("memory:\n  write_approval: true\n", encoding="utf-8")
    project_md, shared_md = home / "memories" / "projects" / pid / "MEMORY.md", home / "memories" / "MEMORY.md"
    inside, outside = _agent(home, "inside"), _agent(home, "outside")
    for approver, note in ((load_on_disk_store(), "Zephyr Corp"), (outside._memory_store, "Zephyr Labs")):
        staged = json.loads(memory_tool(action="add", target="memory", content=f"project fact: client is {note}",
                                        store=inside._memory_store))
        assert staged.get("staged") is True, staged
        assert "Approved 1" in handle_pending_subcommand(wa.MEMORY, ["approve", staged["pending_id"]],
                                                         memory_store=approver)
        assert note in project_md.read_text(encoding="utf-8")
        assert note not in shared_md.read_text(encoding="utf-8")
        assert note not in (approver.format_for_system_prompt("memory") or "") + str(approver.memory_entries)
    foreign = wa.stage_write(wa.MEMORY, {"action": "add", "target": "memory", "content": "foreign fact: Vega",
                                         "memory_dir": str(home.parent / "other" / "memories")},
                             summary="add", origin="foreground")
    refused = handle_pending_subcommand(wa.MEMORY, ["approve", foreign["id"]], memory_store=load_on_disk_store())
    assert "Approved 0" in refused and "Vega" not in shared_md.read_text(encoding="utf-8"), refused


def test_refiling_across_the_boundary_is_refused(project_home):
    home, pid, other = project_home
    with open_persistence(profile_scope(home=home)) as db:
        def refile(sid, membership):
            refuse_refile_across_boundary(db, sid, parse_project_membership(membership))
        for sid, membership in (("outside", {"state": "assigned", "project_id": pid}),
                                ("inside", {"state": "detached"}), ("inside", {"state": "auto"}),
                                ("inside", {"state": "assigned", "project_id": other})):
            with pytest.raises(AuthorityRefusal):
                refile(sid, membership)
        # Moves that stay on one side keep working: the shared project, out of it, and a pre-opt-in chat.
        refile("outside", {"state": "assigned", "project_id": other})
        refile("outside", {"state": "detached"})
        refile("early", {"state": "detached"})
        # A new chat filed before its first prompt (Desktop "New chat in <project>") carries nothing: it may enter.
        refile("fresh", {"state": "assigned", "project_id": pid})


def test_opt_in_keeps_a_chat_started_earlier_in_the_same_second_outside(tmp_path, monkeypatch):
    """The opt-in stamp has the sessions' sub-second precision: a chat begun 0.4 s earlier stays outside."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    with projects_db.connect_closing() as conn:
        pid = projects_db.create_project(conn, name="Alpha")
        with monkeypatch.context() as clock:
            clock.setattr(projects_db.time, "time", lambda: 1_800_000_000.9)
            projects_db.set_recall_only(conn, pid, True)
    with open_persistence(profile_scope(home=home)) as db:
        seed_session(db, "before", "desktop")
    with sqlite3.connect(home / "state.db") as conn:
        conn.execute("UPDATE sessions SET project_id = ?, started_at = ? WHERE id = ?", (pid, 1_800_000_000.5, "before"))
    from agent.project_recall import inside_project
    assert inside_project(None, home, "before") is None

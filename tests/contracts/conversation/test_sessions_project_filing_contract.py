"""Contract: ``SessionRepository`` project filing on create and the ``project_id`` listing filter.

A create may file the row in a project (``project_id``) with its workspace (``cwd`` and git fields)
in the same exclusive write; ``SessionQuery(project_id=...)`` admits only rows whose stored
membership equals it (a shared folder, an explicit detach ``""`` and folder inference ``None`` do not).
Refs #147635.
"""

from __future__ import annotations

from persistence import SessionId
from persistence.conversation.sessions import SessionQuery, SessionWindow


def test_create_exclusive_files_the_row_in_a_project_and_its_folder(backend, scope_a):
    store_a = backend.open(scope_a)
    record = store_a.sessions.create_exclusive(
        SessionId("sess-exp"), source="api_server", title="Filed", project_id="p_one", cwd="/work/one",
        git_branch="main", git_repo_root="/work/one")
    # CONTRACT: membership and workspace land in the same creating write and read back as stored.
    assert store_a.sessions.get(SessionId("sess-exp")) == record
    assert (record.project_id, record.cwd, record.git_branch, record.git_repo_root) == (
        "p_one", "/work/one", "main", "/work/one")
    assert record.title == "Filed"


def test_list_sessions_project_id_admits_only_rows_filed_in_that_project(backend, scope_a):
    store_a = backend.open(scope_a)
    store_a.sessions.create_exclusive(SessionId("sess-pa"), source="api_server", project_id="p_a", cwd="/work/a")
    store_a.sessions.create_exclusive(SessionId("sess-pb"), source="api_server", project_id="p_b", cwd="/work/a")
    store_a.sessions.create_exclusive(SessionId("sess-loose"), source="api_server", project_id="", cwd="/work/a")
    store_a.sessions.create_exclusive(SessionId("sess-auto"), source="api_server", cwd="/work/a")

    def listed(**filters):
        return {e.session.session_id for e in store_a.sessions.list_sessions(SessionQuery(**filters), SessionWindow(limit=100))}

    # CONTRACT: the filter matches the stored membership only; a shared folder, a detached row and an
    # unfiled (folder-infer) row are not admitted, and no filter lists them all.
    assert listed(project_id="p_a") == {"sess-pa"}
    assert listed(project_id="p_missing") == set()
    assert {"sess-pa", "sess-pb", "sess-loose", "sess-auto"} <= listed()

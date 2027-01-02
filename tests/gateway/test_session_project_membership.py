"""Tri-state session project membership persistence, canonical wire, and HTTP API contracts."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli import projects_db
from hermes_constants import get_hermes_home
from persistence.core.errors import AuthorityRefusal
from tests.fixtures.storage_seed import seed_messages, seed_session


def _authority_fixture(tmp_path, monkeypatch):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore

    monkeypatch.setattr(run, "_load_gateway_config", lambda: {"platform_toolsets": {"cli": []}})
    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    runner = SimpleNamespace(
        session_store=store,
        _session_db=store.persistence,
        adapters={},
        _draining=False,
        _cached_agent_for=lambda route: None,
    )
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    return store, runner


def _create_project(home: Path, name: str, *, archived: bool = False) -> str:
    with projects_db.connect_closing(Path(home) / "projects.db") as conn:
        pid = projects_db.create_project(conn, name=name)
        if archived:
            projects_db.archive_project(conn, pid)
        return pid


@pytest.mark.asyncio
async def test_session_create_project_id_metadata_validation_and_policy_isolation(tmp_path, monkeypatch):
    """``session.create(project_id=...)`` stamps row metadata only (excluded from frozen policy),
    validates active projects in the owning profile's ``projects.db``, and refuses unknown/archived
    IDs with ``invalid_project``."""
    from gateway.session_authority import initialize_session_authority
    from gateway.session_controls import AuthorityConnection
    from gateway.session_local import create_local_session
    from gateway.session_policy import restore_policy

    store, runner = _authority_fixture(tmp_path, monkeypatch)
    authority = await initialize_session_authority(runner, profile_id="fixture", instance_id="owner")
    actor = AuthorityConnection(authority, object(), {"user_id": "human", "profile_id": "fixture"}).actor
    profile_home = authority.persistence.scope.profile_dir
    work = tmp_path / "work"
    work.mkdir()

    active_id = _create_project(profile_home, "Bundles")
    archived_id = _create_project(profile_home, "Archived", archived=True)
    # A project in a DIFFERENT profile must not pass validation for this profile.
    other_home = tmp_path / "other_profile"
    other_home.mkdir()
    other_profile_id = _create_project(other_home, "Foreign")

    try:
        ref = create_local_session(
            authority,
            actor,
            {
                "request_id": "create-1",
                "source": "gui",
                "cwd": str(work),
                "model": "m",
                "toolsets": [],
                "project_id": active_id,
            },
        )
        receipt = authority.persistence.bindings.receipt(ref.session_id)
        policy = restore_policy(receipt.policy)
        assert not hasattr(policy, "project_id")
        assert "project_id" not in receipt.policy
        row = authority.persistence.sessions.get(receipt.entry["session_id"])
        assert row is not None
        assert row.project_id == active_id

        # Unknown, archived, and foreign-profile project IDs fail with invalid_project.
        for req_id, bad_id in (
            ("bad-unknown", "p_doesnotexist"),
            ("bad-archived", archived_id),
            ("bad-foreign", other_profile_id),
        ):
            with pytest.raises(AuthorityRefusal) as exc_info:
                create_local_session(
                    authority,
                    actor,
                    {
                        "request_id": req_id,
                        "source": "gui",
                        "cwd": str(work),
                        "model": "m",
                        "toolsets": [],
                        "project_id": bad_id,
                    },
                )
            assert exc_info.value.reason == "invalid_project"
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_sidebar_membership_mutation_lineage_inheritance_and_revision_bump(tmp_path, monkeypatch):
    """Sidebar ``project_membership`` supports tri-state edits, propagates across compression lineages,
    inherits on compression and branch (not /new reset), lets branches file independently, and bumps
    ``sessions_list_revision``."""
    from gateway.session_authority import SessionRef, initialize_session_authority
    from gateway.session_controls import AuthorityConnection
    from gateway.session_local import create_local_session
    from gateway.session_mutations import mutate_session
    from persistence import SessionId
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage
    from persistence.conversation.sessions import NewSession, SessionLineageKind

    store, runner = _authority_fixture(tmp_path, monkeypatch)
    authority = await initialize_session_authority(runner, profile_id="fixture", instance_id="owner")
    actor = AuthorityConnection(authority, object(), {"user_id": "human", "profile_id": "fixture"}).actor
    profile_home = authority.persistence.scope.profile_dir
    work = tmp_path / "work"
    work.mkdir()

    proj_a = _create_project(profile_home, "Bundles")
    proj_b = _create_project(profile_home, "Webapp")
    archived_id = _create_project(profile_home, "Old", archived=True)

    try:
        ref = create_local_session(
            authority,
            actor,
            {"request_id": "c1", "source": "gui", "cwd": str(work), "model": "m", "toolsets": []},
        )
        root_id = authority.persistence.bindings.receipt(ref.session_id).entry["session_id"]
        assert authority.persistence.sessions.get(root_id).project_id is None

        # Assign to proj_a and verify both session_projection_revision and digest change.
        rev_before = authority.persistence.maintenance.session_projection_revision()
        digest_before = authority.persistence.maintenance.session_projection_digest()
        res1 = await mutate_session(
            authority,
            actor,
            ref,
            {
                "session_id": ref.session_id,
                "request_id": "m1",
                "expected_revision": 0,
                "operation": "sidebar",
                "payload": {"project_membership": {"state": "assigned", "project_id": proj_a}},
            },
        )
        assert res1["project_id"] == proj_a
        assert authority.persistence.sessions.get(root_id).project_id == proj_a
        rev_after = authority.persistence.maintenance.session_projection_revision()
        digest_after = authority.persistence.maintenance.session_projection_digest()
        assert rev_after != rev_before
        assert digest_after != digest_before

        # Compression child inherits project_id; fork inherits too; /new reset does NOT.
        comp_id = SessionId("comp-child")
        authority.persistence.lineage.publish_compression_child(
            SessionId(root_id),
            CompressionChild(session_id=comp_id, source="gui"),
            (NewMessage(role="assistant", content="compressed summary"),),
            require_compression_lease=False,
        )
        assert authority.persistence.sessions.get(comp_id).project_id == proj_a

        authority.persistence.sessions.create(
            NewSession(
                session_id=SessionId("fork-child"),
                source="gui",
                parent_session_id=comp_id,
                lineage_kind=SessionLineageKind.BRANCH,
            )
        )
        assert authority.persistence.sessions.get(SessionId("fork-child")).project_id == proj_a

        authority.persistence.sessions.create(
            NewSession(
                session_id=SessionId("reset-child"),
                source="gui",
                parent_session_id=comp_id,
                lineage_kind=SessionLineageKind.RESET,
            )
        )
        assert authority.persistence.sessions.get(SessionId("reset-child")).project_id is None

        # Detaching the compression lineage updates BOTH root and comp_id, leaving fork-child untouched.
        comp_ref = SessionRef(profile_id="fixture", session_id=str(comp_id))
        res2 = await mutate_session(
            authority,
            actor,
            comp_ref,
            {
                "session_id": str(comp_id),
                "request_id": "m2",
                "expected_revision": authority.persistence.sessions.get(comp_id).runtime_revision,
                "operation": "sidebar",
                "payload": {"project_membership": {"state": "detached"}},
            },
        )
        assert res2["project_id"] == ""
        assert authority.persistence.sessions.get(root_id).project_id == ""
        assert authority.persistence.sessions.get(comp_id).project_id == ""
        assert authority.persistence.sessions.get(SessionId("fork-child")).project_id == proj_a

        # Fork inherits detached ("") when branched from a detached parent, too.
        authority.persistence.sessions.create(
            NewSession(
                session_id=SessionId("fork-from-detached"),
                source="gui",
                parent_session_id=comp_id,
                lineage_kind=SessionLineageKind.BRANCH,
            )
        )
        assert authority.persistence.sessions.get(SessionId("fork-from-detached")).project_id == ""

        # Resetting to auto writes NULL back across the compression lineage.
        res3 = await mutate_session(
            authority,
            actor,
            comp_ref,
            {
                "session_id": str(comp_id),
                "request_id": "m3",
                "expected_revision": authority.persistence.sessions.get(comp_id).runtime_revision,
                "operation": "sidebar",
                "payload": {"project_membership": {"state": "auto"}},
            },
        )
        assert res3["project_id"] is None
        assert authority.persistence.sessions.get(root_id).project_id is None
        assert authority.persistence.sessions.get(comp_id).project_id is None

        # Assigning to archived project refuses with invalid_project.
        with pytest.raises(AuthorityRefusal) as exc_info:
            await mutate_session(
                authority,
                actor,
                comp_ref,
                {
                    "session_id": str(comp_id),
                    "request_id": "m4",
                    "expected_revision": authority.persistence.sessions.get(comp_id).runtime_revision,
                    "operation": "sidebar",
                    "payload": {"project_membership": {"state": "assigned", "project_id": archived_id}},
                },
            )
        assert exc_info.value.reason == "invalid_project"

        # Assigning to active proj_b succeeds.
        res5 = await mutate_session(
            authority,
            actor,
            comp_ref,
            {
                "session_id": str(comp_id),
                "request_id": "m5",
                "expected_revision": authority.persistence.sessions.get(comp_id).runtime_revision,
                "operation": "sidebar",
                "payload": {"project_membership": {"state": "assigned", "project_id": proj_b}},
            },
        )
        assert res5["project_id"] == proj_b
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_move_to_project_rehomes_a_chat_whose_folder_is_gone(tmp_path, monkeypatch):
    """HADESK-859: a project folder renamed outside Hermes leaves its chats frozen on a dead cwd, and
    every turn is refused with copy that names Move to project as the way out. Assigning such a chat to
    a project moves it into that project's folder; a chat whose folder still exists keeps it, because
    a project assignment stays membership metadata."""
    from gateway.session_authority import initialize_session_authority
    from gateway.session_controls import AuthorityConnection
    from gateway.session_local import create_local_session
    from gateway.session_mutations import mutate_session
    from gateway.session_policy import restore_policy, workspace_ready

    store, runner = _authority_fixture(tmp_path, monkeypatch)
    runner._evict_cached_agent = lambda route: None  # the move publishes a new frozen policy
    authority = await initialize_session_authority(runner, profile_id="fixture", instance_id="owner")
    actor = AuthorityConnection(authority, object(), {"user_id": "human", "profile_id": "fixture"}).actor
    bindings, sessions = authority.persistence.bindings, authority.persistence.sessions
    old, renamed, kept, target = (tmp_path / name for name in ("my-router", "my-router (Legacy)", "kept", "target"))
    for folder in (old, kept, target):
        folder.mkdir()
    with projects_db.connect_closing(Path(authority.persistence.scope.profile_dir) / "projects.db") as conn:
        project = projects_db.create_project(conn, name="Target", primary_path=str(target))

    def cwd_of(ref):
        return restore_policy(bindings.receipt(ref.session_id).policy).cwd

    async def assign(ref, request_id):
        await mutate_session(authority, actor, ref, {
            "session_id": ref.session_id, "request_id": request_id,
            "expected_revision": sessions.get(ref.session_id).runtime_revision, "operation": "sidebar",
            "payload": {"project_membership": {"state": "assigned", "project_id": project}}})

    try:
        bricked = create_local_session(authority, actor, {
            "request_id": "c1", "source": "gui", "cwd": str(old), "model": "m", "toolsets": []})
        healthy = create_local_session(authority, actor, {
            "request_id": "c2", "source": "gui", "cwd": str(kept), "model": "m", "toolsets": []})
        old.rename(renamed)
        assert not workspace_ready(restore_policy(bindings.receipt(bricked.session_id).policy))

        await assign(bricked, "m1")
        await assign(healthy, "m2")

        assert (sessions.get(bricked.session_id).project_id, cwd_of(bricked)) == (project, str(target))
        assert (sessions.get(healthy.session_id).project_id, cwd_of(healthy)) == (project, str(kept))

    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_replayed_older_assignment_rehomes_into_the_current_project(tmp_path, monkeypatch):
    """HADESK-859: the folder repair follows the chat's CURRENT project. A chat filed in A, then in B,
    whose folder then disappears, must not move into A's folder when the A request is replayed (an
    exact retry answers with its stored receipt) while the sidebar shows B. The answer carries the
    post-repair revision, so the client's next write is not refused as stale."""
    from gateway.session_authority import initialize_session_authority
    from gateway.session_controls import AuthorityConnection
    from gateway.session_local import create_local_session
    from gateway.session_mutations import mutate_session
    from gateway.session_policy import restore_policy

    store, runner = _authority_fixture(tmp_path, monkeypatch)
    runner._evict_cached_agent = lambda route: None  # the move publishes a new frozen policy
    authority = await initialize_session_authority(runner, profile_id="fixture", instance_id="owner")
    actor = AuthorityConnection(authority, object(), {"user_id": "human", "profile_id": "fixture"}).actor
    bindings, sessions = authority.persistence.bindings, authority.persistence.sessions
    work, folder_a, folder_b = (tmp_path / name for name in ("work", "a", "b"))
    for folder in (work, folder_a, folder_b):
        folder.mkdir()
    with projects_db.connect_closing(Path(authority.persistence.scope.profile_dir) / "projects.db") as conn:
        project_a = projects_db.create_project(conn, name="A", primary_path=str(folder_a))
        project_b = projects_db.create_project(conn, name="B", primary_path=str(folder_b))
    try:
        chat = create_local_session(authority, actor, {
            "request_id": "c1", "source": "gui", "cwd": str(work), "model": "m", "toolsets": []})
        to_a = {"session_id": chat.session_id, "request_id": "to-a",
                "expected_revision": sessions.get(chat.session_id).runtime_revision, "operation": "sidebar",
                "payload": {"project_membership": {"state": "assigned", "project_id": project_a}}}
        await mutate_session(authority, actor, chat, dict(to_a))
        await mutate_session(authority, actor, chat, {
            **to_a, "request_id": "to-b", "expected_revision": sessions.get(chat.session_id).runtime_revision,
            "payload": {"project_membership": {"state": "assigned", "project_id": project_b}}})
        work.rmdir()

        replayed = await mutate_session(authority, actor, chat, dict(to_a))

        row = sessions.get(chat.session_id)
        assert row.project_id == project_b
        assert restore_policy(bindings.receipt(chat.session_id).policy).cwd == str(folder_b)
        assert replayed["revision"] == row.runtime_revision
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_reupserting_a_branch_keeps_its_auto_membership(tmp_path, monkeypatch):
    """A branch inherits its parent's project once, when its row gains the parent edge. After the
    user resets it to auto (NULL), the constructor upsert the legacy server repeats on every submit
    (``_ensure_session_db_row``) must not copy the parent's project back."""
    from gateway.session_authority import SessionRef, initialize_session_authority
    from gateway.session_controls import AuthorityConnection
    from gateway.session_local import create_local_session
    from gateway.session_mutations import mutate_session
    from persistence import SessionId
    from persistence.conversation.sessions import NewSession, SessionLineageKind

    store, runner = _authority_fixture(tmp_path, monkeypatch)
    authority = await initialize_session_authority(runner, profile_id="fixture", instance_id="owner")
    actor = AuthorityConnection(authority, object(), {"user_id": "human", "profile_id": "fixture"}).actor
    sessions = authority.persistence.sessions
    work = tmp_path / "work"
    work.mkdir()
    project = _create_project(authority.persistence.scope.profile_dir, "Bundles")

    def branch_of(parent: str, child: str) -> NewSession:
        # Owned like a real branch: the parent's login stamp is what lets the actor mutate it.
        return NewSession(session_id=SessionId(child), source="gui", parent_session_id=SessionId(parent),
                          lineage_kind=SessionLineageKind.BRANCH, user_id=sessions.get(SessionId(parent)).user_id)

    try:
        ref = create_local_session(
            authority, actor, {"request_id": "c1", "source": "gui", "cwd": str(work), "model": "m", "toolsets": []},
        )
        parent_id = authority.persistence.bindings.receipt(ref.session_id).entry["session_id"]
        await mutate_session(authority, actor, ref, {
            "session_id": ref.session_id, "request_id": "m1", "expected_revision": 0, "operation": "sidebar",
            "payload": {"project_membership": {"state": "assigned", "project_id": project}},
        })
        sessions.create(branch_of(parent_id, "branch"))
        assert sessions.get(SessionId("branch")).project_id == project

        branch_ref = SessionRef(profile_id="fixture", session_id="branch")
        await mutate_session(authority, actor, branch_ref, {
            "session_id": "branch", "request_id": "m2",
            "expected_revision": sessions.get(SessionId("branch")).runtime_revision, "operation": "sidebar",
            "payload": {"project_membership": {"state": "auto"}},
        })
        sessions.create(branch_of(parent_id, "branch"))
        assert sessions.get(SessionId("branch")).project_id is None

        # A placeholder row minted before its creator (token accounting) has no parent edge yet:
        # the creator's upsert adds it, and that is the write that inherits.
        sessions.create(NewSession(session_id=SessionId("late-branch"), source="unknown"))
        sessions.create(branch_of(parent_id, "late-branch"))
        assert sessions.get(SessionId("late-branch")).project_id == project
    finally:
        store.close_all_db_handles()


def test_import_keeps_the_membership_the_importing_profile_can_honour(tmp_path):
    """An import keeps an explicit detach and a project id the importing profile's ``projects.db``
    holds as an active project; an archived or another profile's id names no project here, so the row
    imports as auto. Adoption from another profile (the second importer) goes through the same rule."""
    from lineage_adoption import adopt_session_lineage
    from persistence_assembly import open_persistence, profile_scope

    home, other_home = tmp_path / "home", tmp_path / "other"
    home.mkdir()
    other_home.mkdir()
    active = _create_project(home, "Bundles")
    archived = _create_project(home, "Old", archived=True)
    foreign = _create_project(other_home, "Foreign")
    filed = {"assigned": active, "detached": "", "archived": archived, "foreign": foreign, "auto": None}

    db = open_persistence(profile_scope(home=home))
    other = open_persistence(profile_scope(home=other_home))
    try:
        result = db.maintenance.import_sessions(
            [{"id": sid, "source": "gui", "project_id": value, "messages": []} for sid, value in filed.items()])
        assert result.ok and result.imported == len(filed), result
        assert {sid: db.sessions.get(sid).project_id for sid in filed} == {
            "assigned": active, "detached": "", "archived": None, "foreign": None, "auto": None}

        for sid in ("assigned", "detached"):
            assert adopt_session_lineage(other, db, sid, retire_donor=False)["ok"]
        assert other.sessions.get("detached").project_id == ""
        assert other.sessions.get("assigned").project_id is None
    finally:
        db.close()
        other.close()


class TestHttpSessionProjectMembership:
    """Real FastAPI HTTP endpoints preserve ``""`` vs ``null``, honor ``model_fields_set``,
    and enforce active-project validation with HTTP 422."""

    @pytest.fixture(autouse=True)
    def _setup_client(self, _isolate_hermes_home):
        try:
            from starlette.testclient import TestClient
        except ImportError:
            pytest.skip("fastapi/starlette not installed")

        from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

        self.home = get_hermes_home()
        self.auth_client = TestClient(app)
        self.auth_client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN

    def test_http_import_keeps_the_membership_this_profile_can_honour(self):
        """The dashboard import (the receipted ``import`` mutation) keeps a detach and an active
        project of this profile; an archived project imports as auto."""
        active_id = _create_project(self.home, "Bundles")
        archived_id = _create_project(self.home, "Archived", archived=True)
        filed = {"imp-assigned": active_id, "imp-detached": "", "imp-archived": archived_id, "imp-auto": None}

        response = self.auth_client.post("/api/sessions/import", json={
            "request_id": "http-import", "expected_revision": 0,
            "sessions": [{"id": sid, "source": "gui", "project_id": value} for sid, value in filed.items()],
        })
        assert response.status_code == 200, response.text
        assert response.json()["imported"] == len(filed)

        listed = {row["id"]: row["project_id"] for row in self.auth_client.get("/api/sessions").json()["sessions"]}
        assert {sid: listed[sid] for sid in filed} == {
            "imp-assigned": active_id, "imp-detached": "", "imp-archived": None, "imp-auto": None}

    def test_http_import_over_the_session_limit_reads_no_project_database(self, monkeypatch):
        """An import the store refuses for size is refused before any project lookup: the body cap
        alone would otherwise let one request open ``projects.db`` once per row."""
        from persistence.sqlite.conversation._store.core import _IMPORT_MAX_SESSIONS
        from persistence.sqlite.housekeeping import _portability

        active_id = _create_project(self.home, "Bundles")
        lookups = []
        real = _portability.is_active_project_id
        monkeypatch.setattr(_portability, "is_active_project_id",
                            lambda home, project_id: lookups.append(project_id) or real(home, project_id))

        response = self.auth_client.post("/api/sessions/import", json={
            "request_id": "http-import-over", "expected_revision": 0,
            "sessions": [{"id": f"over-{i}", "source": "gui", "project_id": active_id}
                         for i in range(_IMPORT_MAX_SESSIONS + 1)],
        })
        assert response.status_code >= 400, response.text
        assert lookups == []

    def test_http_patch_list_and_mutation_snapshot_preserve_tristate(self):
        from persistence_assembly import open_persistence, profile_scope

        active_id = _create_project(self.home, "Bundles")
        archived_id = _create_project(self.home, "Archived", archived=True)

        db = open_persistence(profile_scope())
        try:
            seed_session(db, "sess-1", "gui")
            seed_messages(db, "sess-1", {"role": "user", "content": "hello"})
        finally:
            db.close()

        # Initial mutation-snapshot carries project_id: null explicitly.
        snap0 = self.auth_client.get("/api/sessions/sess-1/mutation-snapshot").json()
        assert snap0["exists"] is True
        assert "project_id" in snap0
        assert snap0["project_id"] is None

        # Assign to active project.
        r1 = self.auth_client.patch(
            "/api/sessions/sess-1",
            json={
                "request_id": "http-1",
                "expected_revision": snap0["runtime_revision"],
                "project_membership": {"state": "assigned", "project_id": active_id},
            },
        )
        assert r1.status_code == 200, r1.text
        assert r1.json()["project_id"] == active_id

        # Title-only PATCH omitting project_membership leaves project_id untouched.
        snap1 = self.auth_client.get("/api/sessions/sess-1/mutation-snapshot").json()
        assert snap1["project_id"] == active_id
        r_title = self.auth_client.patch(
            "/api/sessions/sess-1",
            json={
                "request_id": "http-title",
                "expected_revision": snap1["runtime_revision"],
                "title": "Renamed",
            },
        )
        assert r_title.status_code == 200, r_title.text
        snap_after_title = self.auth_client.get("/api/sessions/sess-1/mutation-snapshot").json()
        assert snap_after_title["project_id"] == active_id

        # Detach writes "" (never coerced to None in /api/sessions or mutation-snapshot!).
        r2 = self.auth_client.patch(
            "/api/sessions/sess-1",
            json={
                "request_id": "http-2",
                "expected_revision": snap_after_title["runtime_revision"],
                "project_membership": {"state": "detached"},
            },
        )
        assert r2.status_code == 200, r2.text
        assert r2.json()["project_id"] == ""

        snap2 = self.auth_client.get("/api/sessions/sess-1/mutation-snapshot").json()
        assert snap2["project_id"] == ""

        listed = self.auth_client.get("/api/sessions").json()["sessions"]
        row = next(item for item in listed if item["id"] == "sess-1")
        assert row["project_id"] == ""

        # Reset to auto writes NULL back.
        r3 = self.auth_client.patch(
            "/api/sessions/sess-1",
            json={
                "request_id": "http-3",
                "expected_revision": snap2["runtime_revision"],
                "project_membership": {"state": "auto"},
            },
        )
        assert r3.status_code == 200, r3.text
        assert r3.json()["project_id"] is None

        # Unknown / archived destination returns 422 invalid_project.
        snap3 = self.auth_client.get("/api/sessions/sess-1/mutation-snapshot").json()
        r_bad = self.auth_client.patch(
            "/api/sessions/sess-1",
            json={
                "request_id": "http-bad",
                "expected_revision": snap3["runtime_revision"],
                "project_membership": {"state": "assigned", "project_id": archived_id},
            },
        )
        assert r_bad.status_code == 422
        assert "invalid_project" in r_bad.text

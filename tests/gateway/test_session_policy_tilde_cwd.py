"""Tilde-form (``~/...``) paths expand against the host home in session cwd and projects_db (#174589).

Clients such as the mobile app can submit a stored home-relative project path verbatim as
``session.create`` ``cwd``. ``build_policy`` previously checked ``Path(cwd).is_absolute()``
before expanding ``~``, refusing unambiguously resolvable directories, and legacy/read paths in
``hermes_cli/projects_db.py`` could keep returning raw ``~/...`` strings.
"""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway.session_local_migration import _adoptable_cwd
from gateway.session_policy import build_policy, restore_policy
from hermes_cli import projects_db as pdb
from persistence.core.errors import AuthorityRefusal

_CFG = {"platform_toolsets": {"cli": ["terminal"], "gui": ["terminal"], "tool": ["terminal"]}}


def _setup_homes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path]:
    fake_home = tmp_path / "home"
    # Keep HERMES_HOME distinct from HOME/.hermes so the live-system DB guard allows temp state.db.
    hermes_home = tmp_path / "hermes_home"
    project_dir = fake_home / "model_router"
    project_dir.mkdir(parents=True)
    hermes_home.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    return fake_home, hermes_home, project_dir


@pytest.mark.parametrize("extra", [{}, {"cwd_explicit": True}, {"cwd_explicit": False}])
def test_build_policy_expands_tilde_cwd_and_keeps_request_identity(tmp_path, monkeypatch, extra):
    _fake_home, _hermes_home, project_dir = _setup_homes(tmp_path, monkeypatch)
    params = {"source": "tool", "cwd": "~/model_router", "model": "fixture", **extra}

    policy = build_policy(params, dict(_CFG))
    assert policy.cwd == str(project_dir)
    assert json.loads(policy.terminal_json)["TERMINAL_CWD"] == str(project_dir)
    # Exact-retry comparison checks the request as the client originally sent it.
    assert json.loads(policy.request_json)["cwd"] == "~/model_router"

    restored = restore_policy(asdict(policy))
    assert restored.cwd == str(project_dir)


def test_build_policy_expands_bare_tilde_cwd(tmp_path, monkeypatch):
    fake_home, _hermes_home, _project_dir = _setup_homes(tmp_path, monkeypatch)
    policy = build_policy({"source": "gui", "cwd": "~", "model": "fixture"}, dict(_CFG))
    assert policy.cwd == str(fake_home)
    assert json.loads(policy.request_json)["cwd"] == "~"


def test_build_policy_refuses_missing_explicit_tilde_cwd(tmp_path, monkeypatch):
    _setup_homes(tmp_path, monkeypatch)
    with pytest.raises(AuthorityRefusal) as caught:
        build_policy({"source": "tool", "cwd": "~/missing_dir", "model": "fixture"}, dict(_CFG))
    assert caught.value.reason == "invalid_params"
    assert caught.value.field == "cwd"


def test_build_policy_non_explicit_missing_tilde_cwd_falls_back(tmp_path, monkeypatch):
    from agent.runtime_cwd import resolve_agent_cwd

    _setup_homes(tmp_path, monkeypatch)
    policy = build_policy(
        {"source": "gui", "cwd": "~/missing_dir", "cwd_explicit": False, "model": "fixture"},
        dict(_CFG),
    )
    assert policy.cwd == str(resolve_agent_cwd())


@pytest.mark.parametrize("bad_cwd", ["relative/place", "~nonexistent_hermes_user_xyz/dir"])
def test_build_policy_still_refuses_non_absolute_and_unknown_user_paths(tmp_path, monkeypatch, bad_cwd):
    _setup_homes(tmp_path, monkeypatch)
    with pytest.raises(AuthorityRefusal) as caught:
        build_policy({"source": "tool", "cwd": bad_cwd, "model": "fixture"}, dict(_CFG))
    assert caught.value.reason == "invalid_params"
    assert caught.value.field == "cwd"


@pytest.mark.asyncio
async def test_session_create_rpc_accepts_tilde_cwd_and_retries_idempotently(tmp_path, monkeypatch):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_controls import AuthorityConnection

    _fake_home, hermes_home, project_dir = _setup_homes(tmp_path, monkeypatch)
    monkeypatch.setattr(run, "_load_gateway_config", lambda: dict(_CFG))
    store = SessionStore(hermes_home / "sessions", GatewayConfig())
    runner = SimpleNamespace(
        session_store=store,
        _session_db=store.persistence,
        adapters={},
        _draining=False,
        _evict_cached_agent=lambda route: None,
        _cached_agent_for=lambda route: None,
        _adapter_for_source=lambda source: None,
    )
    authority = await initialize_session_authority(runner, profile_id=str(hermes_home), instance_id="fixture")
    authority._native_legacy_transports = {}
    connection = AuthorityConnection(authority, object(), {"user_id": "owner"})
    authority._native_legacy_transports = {connection.actor.transport_id: connection.actor}
    params = {"request_id": "tilde-create-1", "source": "gui", "cwd": "~/model_router", "model": "fixture"}
    try:
        first = await connection.dispatch({"id": 1, "method": "session.create", "params": params})
        assert "result" in first, first
        sid = first["result"]["session_id"]
        receipt = authority.persistence.bindings.receipt(sid)
        assert receipt.policy["cwd"] == str(project_dir)
        assert json.loads(receipt.policy["request_json"])["cwd"] == "~/model_router"

        retry = await connection.dispatch({"id": 2, "method": "session.create", "params": params})
        assert "result" in retry, retry
        assert retry["result"]["session_id"] == sid
    finally:
        await connection.close()
        store.close_all_db_handles()


def test_adoptable_cwd_expands_existing_tilde_path(tmp_path, monkeypatch):
    _fake_home, _hermes_home, project_dir = _setup_homes(tmp_path, monkeypatch)
    row = SimpleNamespace(session_id="legacy-tilde")
    assert _adoptable_cwd(row, "~/model_router") == str(project_dir)
    assert _adoptable_cwd(row, "~/missing_dir") is None
    assert _adoptable_cwd(row, "relative/dir") is None


def test_projects_db_legacy_import_expands_tilde_paths(tmp_path, monkeypatch):
    _fake_home, hermes_home, project_dir = _setup_homes(tmp_path, monkeypatch)
    profile_dir = hermes_home / "profiles" / "worker"
    profile_dir.mkdir(parents=True)

    legacy_db = profile_dir / "projects.db"
    with pdb.connect_closing(db_path=legacy_db, migrate=False) as lconn:
        with pdb.write_txn(lconn):
            lconn.execute(
                "INSERT INTO projects (id, slug, name, primary_path, created_at, archived) "
                "VALUES ('p_legacy', 'legacy-proj', 'Legacy', '~/model_router', 1, 0)"
            )
            lconn.execute(
                "INSERT INTO project_folders (project_id, path, label, is_primary, added_at) "
                "VALUES ('p_legacy', '~/model_router', 'main', 1, 1)"
            )

    with pdb.connect_closing(db_path=hermes_home / "projects.db", profile="worker") as sconn:
        proj = pdb.get_project(sconn, "p_legacy", profile="worker")
        assert proj is not None
        assert proj.primary_path == str(project_dir)
        assert [f.path for f in proj.folders] == [str(project_dir)]
        raw_project = sconn.execute("SELECT primary_path FROM projects WHERE id = 'p_legacy'").fetchone()
        raw_folder = sconn.execute("SELECT path FROM project_folders WHERE project_id = 'p_legacy'").fetchone()
        assert raw_project[0] == str(project_dir)
        assert raw_folder[0] == str(project_dir)


def test_projects_db_reads_expand_stored_tilde_paths(tmp_path, monkeypatch):
    _fake_home, hermes_home, project_dir = _setup_homes(tmp_path, monkeypatch)
    with pdb.connect_closing(db_path=hermes_home / "projects.db") as conn:
        with pdb.write_txn(conn):
            conn.execute(
                "INSERT INTO projects (id, slug, name, primary_path, created_at, archived) "
                "VALUES ('p_tilde', 'tilde-proj', 'Tilde', '~/model_router', 1, 0)"
            )
            conn.execute(
                "INSERT INTO project_folders (project_id, path, label, is_primary, added_at) "
                "VALUES ('p_tilde', '~/model_router', 'main', 1, 1)"
            )
            conn.execute(
                "INSERT INTO project_agents (project_id, profile, added_at) VALUES ('p_tilde', 'default', 1)"
            )

        proj = pdb.get_project(conn, "p_tilde")
        assert proj is not None
        assert proj.primary_path == str(project_dir)
        assert [f.path for f in proj.folders] == [str(project_dir)]

        listed = pdb.list_projects(conn)
        assert [p.primary_path for p in listed] == [str(project_dir)]
        assert [f.path for f in listed[0].folders] == [str(project_dir)]

        assert [p.primary_path for p in pdb.list_profile_projects("default")] == [str(project_dir)]
        prof_proj = pdb.get_profile_project("default", "p_tilde")
        assert prof_proj is not None and prof_proj.primary_path == str(project_dir)

        assert pdb.active_project_primary_path(hermes_home, "p_tilde") == str(project_dir)

        found = pdb.project_for_path(conn, str(project_dir))
        assert found is not None and found.id == "p_tilde"


@pytest.mark.platforms("linux", "macos")
def test_projects_db_reads_leave_foreign_non_tilde_paths_untouched(tmp_path, monkeypatch):
    _fake_home, hermes_home, _project_dir = _setup_homes(tmp_path, monkeypatch)
    foreign = r"C:\Users\markl\repo"
    with pdb.connect_closing(db_path=hermes_home / "projects.db") as conn:
        with pdb.write_txn(conn):
            conn.execute(
                "INSERT INTO projects (id, slug, name, primary_path, created_at, archived) "
                "VALUES ('p_win', 'win-proj', 'Win', ?, 1, 0)",
                (foreign,),
            )
            conn.execute(
                "INSERT INTO project_folders (project_id, path, label, is_primary, added_at) "
                "VALUES ('p_win', ?, 'main', 1, 1)",
                (foreign,),
            )
            conn.execute(
                "INSERT INTO project_agents (project_id, profile, added_at) VALUES ('p_win', 'default', 1)"
            )

        proj = pdb.get_project(conn, "p_win")
        assert proj is not None
        assert proj.primary_path == foreign
        assert [f.path for f in proj.folders] == [foreign]

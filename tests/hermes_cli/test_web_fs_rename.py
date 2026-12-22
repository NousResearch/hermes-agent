"""Behavior contracts for server-backed POST /api/fs/rename, /api/status fs_rename, and Webapp relay."""

from __future__ import annotations

import errno
import os
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest
from starlette.testclient import TestClient

from hermes_cli import ssh_workspace_fs, web_server
from hermes_cli.sqlite_safe_read import connect_tracked
from hermes_cli.web_routers import files as file_routes
from hermes_cli.web_routers import webapp_relay_proxy
from tests.hermes_cli.test_webapp_socket_tickets import _SESSION, serve_webapp


@pytest.fixture
def fs_workspace(tmp_path, monkeypatch):
    user = tmp_path / "user"
    home = user / ".hermes"
    home.mkdir(parents=True)
    work = user / "workspace"
    work.mkdir()
    monkeypatch.setattr(Path, "home", lambda: user)
    monkeypatch.setenv("HOME", str(user))
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_DASHBOARD_FILES_ROOT", raising=False)
    monkeypatch.delenv("HERMES_WRITE_SAFE_ROOT", raising=False)
    monkeypatch.setattr(file_routes, "_fs_backend", lambda profile=None: None)
    monkeypatch.setattr(file_routes, "load_config", lambda: {"terminal": {"backend": "local"}})
    previous_auth_required = getattr(web_server.app.state, "auth_required", None)
    web_server.app.state.auth_required = False
    client = TestClient(web_server.app)
    client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    try:
        yield user, home, work, client
    finally:
        client.close()
        if previous_auth_required is None:
            if hasattr(web_server.app.state, "auth_required"):
                delattr(web_server.app.state, "auth_required")
        else:
            web_server.app.state.auth_required = previous_auth_required


def _rename(client: TestClient, path: Path | str, name: str, *, profile: str | None = None):
    params = {"profile": profile} if profile is not None else None
    return client.post("/api/fs/rename", json={"path": str(path), "name": name}, params=params)


def test_rename_requires_authentication(fs_workspace):
    _user, _home, work, _client = fs_workspace
    target = work / "notes.txt"
    target.write_text("hello")
    with TestClient(web_server.app) as anon:
        response = anon.post("/api/fs/rename", json={"path": str(target), "name": "renamed.txt"})
    assert response.status_code == 401
    assert target.read_text() == "hello"
    assert not (work / "renamed.txt").exists()


def test_rename_regular_file_and_directory_in_place(fs_workspace):
    _user, _home, work, client = fs_workspace
    src_file = work / "draft.md"
    src_file.write_text("# draft")

    resp = _rename(client, src_file, "final.md")
    assert resp.status_code == 200, resp.text
    assert resp.json() == {"ok": True, "path": str(work / "final.md")}
    assert not src_file.exists()
    assert (work / "final.md").read_text() == "# draft"

    src_dir = work / "folder"
    src_dir.mkdir()
    (src_dir / "nested.txt").write_text("nested-body")

    dir_resp = _rename(client, src_dir, "renamed-folder")
    assert dir_resp.status_code == 200, dir_resp.text
    assert dir_resp.json() == {"ok": True, "path": str(work / "renamed-folder")}
    assert not src_dir.exists()
    assert (work / "renamed-folder" / "nested.txt").read_text() == "nested-body"


def test_rename_same_name_checks_existence_first(fs_workspace):
    _user, _home, work, client = fs_workspace
    existing = work / "same.txt"
    existing.write_text("keep")

    ok = _rename(client, existing, "same.txt")
    assert ok.status_code == 200
    assert ok.json() == {"ok": True, "path": str(existing)}
    assert existing.read_text() == "keep"

    missing = work / "missing.txt"
    miss = _rename(client, missing, "missing.txt")
    assert miss.status_code == 404


def test_rename_missing_source_returns_404(fs_workspace):
    _user, _home, work, client = fs_workspace
    resp = _rename(client, work / "nope.txt", "still-nope.txt")
    assert resp.status_code == 404


@pytest.mark.parametrize(
    "bad_name",
    ["", "   ", ".", "..", "a/b", "a\\b", "../escape", "sub/file.txt", "null\x00byte"],
)
def test_rename_rejects_invalid_basenames(fs_workspace, bad_name):
    _user, _home, work, client = fs_workspace
    src = work / "keep.txt"
    src.write_text("safe")
    resp = _rename(client, src, bad_name)
    assert resp.status_code == 400
    assert src.read_text() == "safe"


@pytest.mark.parametrize(
    "bad_path_factory",
    [
        lambda _w: "",
        lambda _w: "relative.txt",
        lambda w: f"file://{w}/keep.txt",
        lambda w: f"{w}/sub/../keep.txt",
        lambda w: f"{w}/./keep.txt",
        lambda w: f"{w}/keep\x00.txt",
        lambda _w: r"\\?\C:\Windows\System32\drivers\etc\hosts",
    ],
)
def test_rename_rejects_traversal_and_invalid_source_paths(fs_workspace, bad_path_factory):
    _user, _home, work, client = fs_workspace
    (work / "sub").mkdir()
    src = work / "keep.txt"
    src.write_text("safe")
    resp = _rename(client, bad_path_factory(work), "other.txt")
    assert resp.status_code == 400
    assert src.read_text() == "safe"
    assert not (work / "other.txt").exists()


def test_rename_refuses_existing_destination_file_dir_and_dangling_link(fs_workspace):
    _user, _home, work, client = fs_workspace
    src = work / "src.txt"
    src.write_text("src")

    dst_file = work / "existing.txt"
    dst_file.write_text("existing")
    assert _rename(client, src, dst_file.name).status_code == 409
    assert src.read_text() == "src"
    assert dst_file.read_text() == "existing"

    dst_dir = work / "existing_dir"
    dst_dir.mkdir()
    assert _rename(client, src, dst_dir.name).status_code == 409
    assert src.read_text() == "src"
    assert dst_dir.is_dir()

    if os.name != "nt":
        dangling = work / "dangling_link"
        dangling.symlink_to(work / "does_not_exist")
        assert _rename(client, src, dangling.name).status_code == 409
        assert src.read_text() == "src"
        assert dangling.is_symlink()


@pytest.mark.platforms("posix")
def test_rename_rejects_symlinked_parent_directory(fs_workspace):
    user, _home, work, client = fs_workspace
    outside = user / "outside"
    outside.mkdir()
    secret = outside / "target.txt"
    secret.write_text("untouched")
    escape_dir = work / "linkdir"
    escape_dir.symlink_to(outside, target_is_directory=True)

    resp = _rename(client, escape_dir / "target.txt", "hijacked.txt")
    assert resp.status_code == 400
    assert secret.read_text() == "untouched"
    assert not (outside / "hijacked.txt").exists()


@pytest.mark.platforms("posix")
def test_rename_handles_final_symlink_entry_and_blocks_locked_root_escape(fs_workspace, monkeypatch):
    user, _home, work, client = fs_workspace
    outside = user / "outside"
    outside.mkdir()
    outside_file = outside / "outside.txt"
    outside_file.write_text("outside")

    referent = work / "referent.txt"
    referent.write_text("inside")
    inside_link = work / "inside_link.txt"
    inside_link.symlink_to(referent)

    dangling = work / "dangling.txt"
    dangling.symlink_to(work / "missing_referent.txt")

    # Unlocked workspace: ordinary and dangling symlinks rename lexically without touching referent.
    r1 = _rename(client, inside_link, "inside_link_renamed.txt")
    assert r1.status_code == 200, r1.text
    assert not os.path.lexists(inside_link)
    assert (work / "inside_link_renamed.txt").is_symlink()
    assert referent.read_text() == "inside"

    r2 = _rename(client, dangling, "dangling_renamed.txt")
    assert r2.status_code == 200, r2.text
    assert not os.path.lexists(dangling)
    assert (work / "dangling_renamed.txt").is_symlink()

    # Locked managed root: symlink escaping locked_root is refused, inside symlink still allowed.
    monkeypatch.setenv("HERMES_DASHBOARD_FILES_ROOT", str(work))
    escape_link = work / "escape_link.txt"
    escape_link.symlink_to(outside_file)

    assert _rename(client, escape_link, "escape_renamed.txt").status_code == 403
    assert os.path.lexists(escape_link)
    assert not os.path.lexists(work / "escape_renamed.txt")

    nested = work / "nested_escape_dir"
    nested.mkdir()
    (nested / "bad_link").symlink_to(outside_file)
    assert _rename(client, nested, "nested_renamed").status_code == 403
    assert nested.is_dir()

    assert _rename(client, outside_file, "moved.txt").status_code == 403
    assert outside_file.read_text() == "outside"

    assert _rename(client, work, "work_renamed").status_code == 400
    assert work.is_dir()

    assert _rename(client, work / "inside_link_renamed.txt", "inside_link_v2.txt").status_code == 200
    assert (work / "inside_link_v2.txt").is_symlink()


def test_rename_refuses_protected_roots_and_sensitive_paths(fs_workspace, monkeypatch):
    user, home, work, client = fs_workspace

    # Protected roots and ancestors
    assert _rename(client, Path(work.anchor), "root2").status_code == 400
    assert _rename(client, user, "user2").status_code == 400
    assert _rename(client, home, "hermes2").status_code == 400

    # Sensitive source and destination basenames
    env_file = work / ".env"
    env_file.write_text("SECRET=1")
    assert _rename(client, env_file, "plain.txt").status_code == 403
    assert env_file.read_text() == "SECRET=1"

    plain = work / "plain.txt"
    plain.write_text("hello")
    assert _rename(client, plain, ".env").status_code == 403
    assert _rename(client, plain, "config.yaml").status_code == 403
    assert _rename(client, plain, "auth.json").status_code == 403
    assert plain.read_text() == "hello"

    # Approval-gated login shell rc under HOME
    bashrc = user / ".bashrc"
    bashrc.write_text("# rc")
    assert _rename(client, bashrc, "bashrc.bak").status_code == 403
    assert bashrc.read_text() == "# rc"

    # Nested sensitive entry inside renamed directory
    tree = work / "project_tree"
    (tree / "sub").mkdir(parents=True)
    (tree / "sub" / ".env.local").write_text("TOKEN=x")
    assert _rename(client, tree, "project_tree_2").status_code == 403
    assert tree.is_dir()

    # Symlink pointing to sensitive file
    if os.name != "nt":
        link_to_env = work / "alias.txt"
        link_to_env.symlink_to(env_file)
        assert _rename(client, link_to_env, "alias2.txt").status_code == 403
        assert os.path.lexists(link_to_env)

    # HERMES_WRITE_SAFE_ROOT confinement
    safe_dir = work / "safe_only"
    safe_dir.mkdir()
    monkeypatch.setenv("HERMES_WRITE_SAFE_ROOT", str(safe_dir))
    assert _rename(client, plain, "plain2.txt").status_code == 403
    safe_file = safe_dir / "ok.txt"
    safe_file.write_text("ok")
    assert _rename(client, safe_file, "ok2.txt").status_code == 200
    assert (safe_dir / "ok2.txt").read_text() == "ok"


def test_rename_refuses_live_tracked_sqlite_database_and_parent_dir(fs_workspace):
    _user, _home, work, client = fs_workspace
    db_dir = work / "db_tree"
    db_dir.mkdir()
    db_path = db_dir / "live.sqlite"
    conn = connect_tracked(db_path)
    try:
        conn.execute("CREATE TABLE items (v TEXT)")
        conn.execute("INSERT INTO items VALUES ('ok')")
        conn.commit()
        assert _rename(client, db_path, "live2.sqlite").status_code == 409
        assert _rename(client, db_dir, "db_tree_2").status_code == 409
        assert conn.execute("SELECT v FROM items").fetchone() == ("ok",)
    finally:
        conn.close()


def test_rename_atomic_noreplace_race_and_exdev_handling(fs_workspace, monkeypatch):
    _user, _home, work, client = fs_workspace
    src = work / "race_src.txt"
    src.write_text("src")
    dst = work / "race_dst.txt"

    from hermes_cli import web_fs_rename

    real_noreplace = web_fs_rename._rename_noreplace

    def racy_rename(source: Path, destination: Path) -> None:
        destination.write_text("concurrent-winner")
        real_noreplace(source, destination)

    monkeypatch.setattr(web_fs_rename, "_rename_noreplace", racy_rename)
    assert _rename(client, src, dst.name).status_code == 409
    assert src.read_text() == "src"
    assert dst.read_text() == "concurrent-winner"

    def exdev_rename(_source: Path, _destination: Path) -> None:
        raise OSError(errno.EXDEV, "Invalid cross-device link")

    monkeypatch.setattr(web_fs_rename, "_rename_noreplace", exdev_rename)
    exdev_resp = _rename(client, src, "other_name.txt")
    assert exdev_resp.status_code == 409
    assert src.read_text() == "src"


def test_rename_profile_scoping_and_backend_routing(fs_workspace, monkeypatch):
    _user, _home, work, client = fs_workspace
    src = work / "item.txt"
    src.write_text("body")

    # Unknown profile fails cleanly with 404.
    assert _rename(client, src, "item2.txt", profile="does-not-exist").status_code == 404
    assert src.exists()

    # Non-local unsupported terminal backend refuses with 501.
    monkeypatch.setattr(file_routes, "load_config", lambda: {"terminal": {"backend": "docker"}})
    assert _rename(client, src, "item2.txt").status_code == 501
    assert src.exists()

    # SSH backend routes through backend.rename and maps backend error codes.
    calls = []

    class FakeSshFs:
        def rename(self, path: str, name: str) -> str:
            calls.append((path, name))
            if name == "exists.txt":
                raise ssh_workspace_fs.SshWorkspaceFsError("EEXIST")
            if name == "unsupported.txt":
                raise ssh_workspace_fs.SshWorkspaceFsError("EUNSUPPORTED")
            if name == "fs_unsupported.txt":
                raise ssh_workspace_fs.SshWorkspaceFsError("EFS_UNSUPPORTED")
            return f"/srv/work/{name}"

    monkeypatch.setattr(file_routes, "_fs_backend", lambda profile=None: FakeSshFs())
    ok = _rename(client, "/srv/work/old.txt", "new.txt")
    assert ok.status_code == 200
    assert ok.json() == {"ok": True, "path": "/srv/work/new.txt"}
    assert calls[0] == ("/srv/work/old.txt", "new.txt")
    assert _rename(client, "/srv/work/old.txt", "exists.txt").status_code == 409
    assert _rename(client, "/srv/work/old.txt", "unsupported.txt").status_code == 501
    fs_unsup = _rename(client, "/srv/work/old.txt", "fs_unsupported.txt")
    assert fs_unsup.status_code == 501
    assert fs_unsup.json().get("code") == "atomic_rename_unsupported"


def test_ssh_workspace_rename_guard_and_invalid_inputs():
    fake_env = MagicMock()
    fake_env.cwd = "/srv/project"
    fake_env._remote_home = "/home/dev"
    fake_env.timeout = 30
    fake_env.execute.return_value = {"returncode": 0, "output": ""}
    fs = ssh_workspace_fs.SshWorkspaceFs(fake_env)

    assert fs.rename("/srv/project/old.txt", "new.txt") == "/srv/project/new.txt"
    cmd = fake_env.execute.call_args[0][0]
    assert "renameat2" in cmd
    assert "renamex_np" in cmd
    assert "__HERMES_FS_ERROR__" in cmd

    with pytest.raises(ssh_workspace_fs.SshWorkspaceFsError) as bad_path:
        fs.rename("/srv/project/../escape.txt", "new.txt")
    assert bad_path.value.code == "EINVAL"

    with pytest.raises(ssh_workspace_fs.SshWorkspaceFsError) as bad_name:
        fs.rename("/srv/project/old.txt", "../bad")
    assert bad_name.value.code == "EINVAL"


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("backend", ["local", "ssh"])
def test_a_gateway_store_copy_stays_refused_by_every_workspace_route(fs_workspace, monkeypatch, backend):
    """Renaming the kept copy of a gateway store would give it a name the reads allow, so a rename knows it
    by the same rule as the listing, the reads and the save, on this host and on an SSH machine."""
    user, home, work, client = fs_workspace

    class LocalShellEnv:
        cwd = _remote_home = str(user)
        timeout = 30

        def execute(self, command, *, stdin_data=None, **_kwargs):
            proc = subprocess.run(["bash", "-c", command], input=stdin_data or "", capture_output=True, text=True, check=False)
            return {"output": proc.stdout + proc.stderr, "returncode": proc.returncode}

    if backend == "ssh":
        monkeypatch.setattr(
            file_routes, "_fs_backend", lambda profile=None: ssh_workspace_fs.SshWorkspaceFs(LocalShellEnv()))
    copy = home / "gateway-connections.json.corrupt-1700000000000"
    nested = work / "saved" / "Gateway-Connection-Tokens.json.corrupt-1"
    nested.parent.mkdir()
    backup = work / "gateway-connections.json.bak"
    alias, plain = work / "alias.txt", work / "plain.txt"
    similar = [work / "docs" / name for name in (
        "gateway-connections.md", "gateway-connection.json", "gateway-connection.json.example",
        "gateway-connections.json.example", "gateway-connection-tokens.json.sample")]
    similar[0].parent.mkdir()
    for path in (copy, nested, backup, plain, *similar):
        path.write_text("FAKE", encoding="utf-8")
    alias.symlink_to(copy)

    refused = {
        "the copy": (copy, "notes.txt"),
        "a folder holding one": (nested.parent, "saved2"),
        "a backup made by hand": (backup, "notes.txt"),
        "a link to one": (alias, "alias2.txt"),
        "onto such a name": (plain, copy.name),
    }
    assert {what: _rename(client, *args).status_code for what, args in refused.items()} == dict.fromkeys(refused, 403)
    assert all(os.path.lexists(path) for path, _name in refused.values())

    for route in ("read-text", "read-data-url", "download", "stat"):
        assert client.get(f"/api/fs/{route}", params={"path": str(copy)}).status_code == 403, route
    assert client.post("/api/fs/write-text", json={"path": str(copy), "content": "new"}).status_code == 403
    assert client.get("/api/fs/list", params={"path": str(nested.parent)}).json()["entries"] == []

    # Other files with a similar name, templates among them, and the folder holding them stay usable.
    listed = client.get("/api/fs/list", params={"path": str(work / "docs")}).json()["entries"]
    assert {entry["name"] for entry in listed} == {path.name for path in similar}
    assert {path.name: _rename(client, path, f"{i}.txt").status_code for i, path in enumerate(similar)} == {
        path.name: 200 for path in similar}
    for i, path in enumerate(similar):
        assert _rename(client, path.with_name(f"{i}.txt"), path.name).status_code == 200, path.name
    assert _rename(client, work / "docs", "docs2").status_code == 200
    assert (work / "docs2" / similar[-1].name).read_text(encoding="utf-8") == "FAKE"


def test_status_advertises_fs_rename_capability_for_verified_callers(fs_workspace, monkeypatch):
    _user, _home, _work, client = fs_workspace
    from hermes_cli.web_routers import status as status_routes

    monkeypatch.setattr(status_routes, "load_config", lambda: {"terminal": {"backend": "local"}})
    local_status = client.get("/api/status").json()
    assert local_status["fs_rename"] is True

    monkeypatch.setattr(status_routes, "load_config", lambda: {"terminal": {"backend": "docker"}})
    docker_status = client.get("/api/status").json()
    assert docker_status["fs_rename"] is False

    # SSH advertises fs_rename via the same env-overlayed profile config as _fs_backend,
    # never blocks /api/status on an SSH dial, handles invalid SSH port safely, and
    # never caches transport timeouts as False.
    import threading
    from agent import memory_provider

    monkeypatch.setattr(status_routes, "load_config", lambda: {"terminal": {"backend": "ssh"}})
    monkeypatch.setattr(file_routes, "load_config", lambda: {"terminal": {"backend": "ssh"}})

    # Non-numeric TERMINAL_SSH_PORT must degrade rename to False without breaking /api/status (A19).
    monkeypatch.setattr(
        file_routes,
        "load_env",
        lambda: {"TERMINAL_SSH_HOST": "box.internal", "TERMINAL_SSH_USER": "dev", "TERMINAL_SSH_PORT": "bad-port"},
    )
    bad_port_resp = client.get("/api/status")
    assert bad_port_resp.status_code == 200
    assert bad_port_resp.json()["fs_rename"] is False
    assert bad_port_resp.json().get("fs_rename_pending") is None

    monkeypatch.setattr(
        file_routes,
        "load_env",
        lambda: {"TERMINAL_SSH_HOST": "box.internal", "TERMINAL_SSH_USER": "dev"},
    )
    probe_gate = threading.Event()
    probe_started = threading.Event()
    spawned_threads: list[threading.Thread] = []
    seen_args: list[tuple[str, dict]] = []
    worker_errors: list[BaseException] = []
    real_spawn = memory_provider.spawn_context_thread

    def _track_spawn(*args, **kwargs):
        thread = real_spawn(*args, **kwargs)
        spawned_threads.append(thread)
        return thread

    def _slow_get_ssh(profile_key: str, terminal: dict):
        seen_args.append((profile_key, dict(terminal)))
        probe_started.set()
        if not probe_gate.wait(timeout=5):
            err = AssertionError("probe_gate timed out — /api/status blocked waiting on the SSH dial")
            worker_errors.append(err)
            raise err
        cfg = ssh_workspace_fs._parse_ssh_fs_config(terminal)
        env = MagicMock()
        env.execute.return_value = {"returncode": 0, "output": "__HERMES_PY3_OK__"}
        backend = ssh_workspace_fs.SshWorkspaceFs(env)
        with ssh_workspace_fs._CACHE_LOCK:
            ssh_workspace_fs._BACKENDS[profile_key] = (cfg, backend)
        return backend

    monkeypatch.setattr(memory_provider, "spawn_context_thread", _track_spawn)
    monkeypatch.setattr(ssh_workspace_fs, "get_ssh_workspace_fs", _slow_get_ssh)
    ssh_workspace_fs._BACKENDS.clear()
    ssh_workspace_fs._RENAME_PROBES_IN_FLIGHT.clear()
    try:
        first = client.get("/api/status").json()
        # Status returned BEFORE probe_gate was released -> SSH dial is off the liveness path (A17/A20),
        # and reports fs_rename_pending=True so mounted clients retry until the probe finishes (A18).
        assert not probe_gate.is_set()
        assert first["fs_rename"] is False
        assert first["fs_rename_pending"] is True
        assert probe_started.wait(timeout=5)
        probe_gate.set()
        for thread in spawned_threads:
            thread.join(timeout=5)
            assert not thread.is_alive()
        assert not worker_errors
        after = client.get("/api/status").json()
        assert after["fs_rename"] is True
        assert after.get("fs_rename_pending") is None
        # Status resolved the exact same profile_key ("current") and .env SSH host/user as _fs_backend.
        assert seen_args[0][0] == "current"
        assert seen_args[0][1]["ssh_host"] == "box.internal"
        assert seen_args[0][1]["ssh_user"] == "dev"
    finally:
        probe_gate.set()
        for thread in spawned_threads:
            thread.join(timeout=5)
        ssh_workspace_fs._BACKENDS.clear()
        ssh_workspace_fs._RENAME_PROBES_IN_FLIGHT.clear()

    # SshWorkspaceFs.supports_rename: timeout/transport failure is NOT cached; confirmed OK/missing IS cached.
    env_flaky = MagicMock()
    env_flaky.execute.side_effect = [
        {"returncode": 124, "output": "Command timed out"},
        {"returncode": 0, "output": "__HERMES_PY3_OK__"},
    ]
    ssh_flaky = ssh_workspace_fs.SshWorkspaceFs(env_flaky)
    assert ssh_flaky.supports_rename() is False
    assert ssh_flaky.supports_rename() is True
    assert ssh_flaky.supports_rename() is True
    assert env_flaky.execute.call_count == 2

    env_no_py = MagicMock()
    env_no_py.execute.return_value = {"returncode": 0, "output": "__HERMES_PY3_MISSING__"}
    ssh_no_py = ssh_workspace_fs.SshWorkspaceFs(env_no_py)
    assert ssh_no_py.supports_rename() is False
    assert ssh_no_py.supports_rename() is False
    assert env_no_py.execute.call_count == 1

    # Unverified caller behind auth_required does not receive fs_rename.
    web_server.app.state.auth_required = True
    with TestClient(web_server.app) as anon:
        anon_status = anon.get("/api/status").json()
    assert "fs_rename" not in anon_status


def test_webapp_relay_forwards_fs_rename_to_saved_gateway(tmp_path, monkeypatch):
    from hermes_cli import gateway_connections

    serving_dir = tmp_path / "serving"
    serving_dir.mkdir()
    served = serve_webapp(serving_dir, monkeypatch)
    remote_work = tmp_path / "remote_work"
    remote_work.mkdir()
    remote_file = remote_work / "relayed.txt"
    remote_file.write_text("from-remote")

    monkeypatch.setattr(file_routes, "_fs_backend", lambda profile=None: None)
    monkeypatch.setattr(file_routes, "load_config", lambda: {"terminal": {"backend": "local"}})

    remote_transport = httpx.ASGITransport(app=served.server.app)
    monkeypatch.setattr(
        webapp_relay_proxy,
        "relay_client",
        lambda _state: httpx.AsyncClient(transport=remote_transport, follow_redirects=False),
    )
    saved, _registry = gateway_connections.save_connection(
        {
            "kind": "remote",
            "label": "Remote Box",
            "url": "http://127.0.0.1:8000",
            "authMode": "token",
            "token": web_server._SESSION_TOKEN,
        }
    )

    with TestClient(served.server.app, base_url="http://localhost", headers=_SESSION) as browser:
        relayed_status = browser.get(
            f"/api/relay/{saved['id']}/api/status",
            headers={"Sec-Fetch-Site": "same-origin"},
        )
        assert relayed_status.status_code == 200, relayed_status.text
        assert relayed_status.json().get("fs_rename") is True

        relayed_rename = browser.post(
            f"/api/relay/{saved['id']}/api/fs/rename",
            json={"path": str(remote_file), "name": "relayed_renamed.txt"},
            headers={"Sec-Fetch-Site": "same-origin"},
        )
        assert relayed_rename.status_code == 200, relayed_rename.text
        assert relayed_rename.json() == {"ok": True, "path": str(remote_work / "relayed_renamed.txt")}

    assert not remote_file.exists()
    assert (remote_work / "relayed_renamed.txt").read_text() == "from-remote"


def test_rename_refuses_junction_parent_via_canonical_is_junction(fs_workspace, monkeypatch):
    from hermes_cli import web_fs_rename

    _user, _home, work, client = fs_workspace
    junction_parent = work / "jdir"
    junction_parent.mkdir()
    target = junction_parent / "file.txt"
    target.write_text("payload")

    monkeypatch.setattr(web_fs_rename, "is_junction", lambda p: Path(p) == junction_parent)
    resp = _rename(client, str(target), "renamed.txt")
    assert resp.status_code == 400
    assert "junction" in resp.json()["detail"].lower()
    assert target.exists()


@pytest.mark.platforms("windows")
def test_rename_refuses_windows_junction_parent_without_os_path_isjunction(fs_workspace, monkeypatch):
    import subprocess

    _user, _home, work, client = fs_workspace
    real_dir = work / "real_target"
    real_dir.mkdir()
    real_file = real_dir / "file.txt"
    real_file.write_text("payload")
    junction_dir = work / "junction_dir"
    subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(junction_dir), str(real_dir)],
        check=True,
        capture_output=True,
    )
    monkeypatch.delattr(os.path, "isjunction", raising=False)

    resp = _rename(client, str(junction_dir / "file.txt"), "renamed.txt")
    assert resp.status_code == 400
    assert "junction" in resp.json()["detail"].lower()
    assert real_file.exists()
    assert not (real_dir / "renamed.txt").exists()


@pytest.mark.platforms("linux")
def test_rename_noreplace_uses_linux_raw_syscall_when_libc_wrapper_missing(tmp_path, monkeypatch):
    import ctypes
    import errno
    from hermes_cli import web_fs_rename

    real_cdll = ctypes.CDLL(None, use_errno=True)

    class LibcWithoutWrapper:
        syscall = real_cdll.syscall

    monkeypatch.setattr(web_fs_rename.ctypes, "CDLL", lambda *_a, **_kw: LibcWithoutWrapper())
    monkeypatch.setattr(
        web_fs_rename.os,
        "link",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should have used SYS_renameat2")),
    )
    monkeypatch.setattr(
        web_fs_rename.os,
        "rename",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should have used SYS_renameat2")),
    )

    src = tmp_path / "a.txt"
    dst = tmp_path / "b.txt"
    existing = tmp_path / "c.txt"
    src.write_text("alpha")
    existing.write_text("keep")

    web_fs_rename._rename_noreplace(src, dst)
    assert not src.exists()
    assert dst.read_text() == "alpha"

    with pytest.raises(OSError) as conflict:
        web_fs_rename._rename_noreplace(dst, existing)
    assert conflict.value.errno == errno.EEXIST
    assert existing.read_text() == "keep"
    assert dst.read_text() == "alpha"


@pytest.mark.platforms("posix")
def test_rename_noreplace_fails_closed_for_all_entry_types_without_atomic_primitive(fs_workspace, monkeypatch):
    from hermes_cli import web_fs_rename

    _user, _home, work, client = fs_workspace
    src_file = work / "plain.txt"
    src_file.write_text("data")
    src_dir = work / "folder_a"
    src_dir.mkdir()
    (src_dir / "keep.txt").write_text("ok")
    src_link = work / "dir_link"
    os.symlink(src_dir, src_link)

    class LibcNoRenameat:
        pass

    monkeypatch.setattr(web_fs_rename.ctypes, "CDLL", lambda *_a, **_kw: LibcNoRenameat())
    monkeypatch.setattr(
        web_fs_rename.os,
        "link",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("fallback must not call os.link")),
    )
    monkeypatch.setattr(
        web_fs_rename.os,
        "rename",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("fallback must not call os.rename")),
    )

    for src, target_name in ((src_file, "plain2.txt"), (src_link, "dir_link2"), (src_dir, "folder_b")):
        resp = _rename(client, str(src), target_name)
        assert resp.status_code == 501
        assert resp.json().get("code") == "atomic_rename_unsupported"
        assert os.path.lexists(src)
        assert not os.path.lexists(work / target_name)


def test_map_rename_oserror_maps_enotdir_and_eisdir_to_409():
    import errno
    from hermes_cli import web_fs_rename

    assert web_fs_rename._map_rename_oserror(OSError(errno.ENOTDIR, "Not a directory")).status_code == 409
    assert web_fs_rename._map_rename_oserror(OSError(errno.EISDIR, "Is a directory")).status_code == 409
    with pytest.raises(web_fs_rename.AtomicRenameUnsupportedError):
        web_fs_rename._map_rename_oserror(OSError(errno.ENOTSUP, "Not supported"))


@pytest.mark.platforms("posix")
def test_rename_preserves_trailing_space_source_path_on_local_and_ssh(fs_workspace):
    _user, _home, work, client = fs_workspace
    plain = work / "draft"
    spaced = work / "draft "
    plain.write_text("plain-sibling")
    spaced.write_text("spaced-target")

    resp = _rename(client, str(spaced), "final.txt")
    assert resp.status_code == 200, resp.text
    assert resp.json() == {"ok": True, "path": str(work / "final.txt")}
    assert plain.read_text() == "plain-sibling"
    assert not os.path.lexists(spaced)
    assert (work / "final.txt").read_text() == "spaced-target"

    fake_env = MagicMock()
    fake_env.cwd = str(work)
    fake_env._remote_home = str(_home)
    fake_env.timeout = 30
    fake_env.execute.return_value = {"returncode": 0, "output": ""}
    ssh_fs = ssh_workspace_fs.SshWorkspaceFs(fake_env)
    assert ssh_fs._validate_rename_path("/srv/work/draft ") == "/srv/work/draft "


@pytest.mark.platforms("posix")
def test_rename_aborts_when_directory_contains_unreadable_subtree(fs_workspace):
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root ignores directory read permission bits")

    _user, _home, work, client = fs_workspace
    outer = work / "outer"
    locked = outer / "locked"
    locked.mkdir(parents=True)
    (locked / ".env").write_text("SECRET=1")
    os.chmod(locked, 0o000)
    try:
        resp = _rename(client, str(outer), "outer-moved")
        assert resp.status_code == 403
        assert outer.is_dir()
        assert not (work / "outer-moved").exists()
    finally:
        for candidate in (locked, work / "outer-moved" / "locked"):
            if candidate.exists():
                os.chmod(candidate, 0o700)


@pytest.mark.platforms("windows", "macos")
def test_rename_case_only_updates_on_disk_spelling(fs_workspace):
    _user, _home, work, client = fs_workspace
    src = work / "notes.txt"
    src.write_text("case-check")

    resp = _rename(client, str(src), "Notes.txt")
    assert resp.status_code == 200, resp.text
    assert resp.json() == {"ok": True, "path": str(work / "Notes.txt")}
    entries = os.listdir(work)
    assert "Notes.txt" in entries
    assert "notes.txt" not in entries
    assert (work / "Notes.txt").read_text() == "case-check"


@pytest.mark.platforms("linux")
def test_rename_case_only_and_hardlink_conflict_distinction(fs_workspace, monkeypatch):
    from hermes_cli import web_fs_rename

    _user, _home, work, client = fs_workspace
    # Hardlink with different case on a case-sensitive FS is a distinct entry -> 409.
    a = work / "alpha.txt"
    b = work / "Alpha.txt"
    a.write_text("shared")
    os.link(a, b)
    conflict = _rename(client, str(a), "Alpha.txt")
    assert conflict.status_code == 409
    assert "alpha.txt" in os.listdir(work)
    assert "Alpha.txt" in os.listdir(work)

    # Pure helper: simulated case-insensitive FS where os.listdir only has lowercase spelling
    # and destination aliases the same inode -> recognized as case-only same-entry rename.
    single = work / "beta.txt"
    single.write_text("only")
    orig_lstat = web_fs_rename.os.lstat
    monkeypatch.setattr(
        web_fs_rename.os,
        "lstat",
        lambda p, *args, **kw: orig_lstat(single) if Path(p) == work / "Beta.txt" else orig_lstat(p, *args, **kw),
    )
    assert web_fs_rename._is_case_only_same_entry(single, work / "Beta.txt") is True
    assert web_fs_rename._is_case_only_same_entry(a, b) is False


@pytest.mark.platforms("posix")
def test_ssh_workspace_rename_executes_real_policy_and_atomic_script(tmp_path):
    import subprocess
    import sys

    remote_home = tmp_path / "remote_home"
    remote_work = remote_home / "project"
    remote_work.mkdir(parents=True)

    class LocalExecSshEnv:
        cwd = str(remote_work)
        _remote_home = str(remote_home)
        timeout = 30

        def execute(self, command: str, cwd: str = "", *, timeout=None, stdin_data=None):
            import shlex

            # Substitute remote `python3` with the test interpreter so the exact remote script runs locally.
            argv = shlex.split(command)
            assert argv[:2] == ["python3", "-c"]
            proc = subprocess.run(
                [sys.executable, *argv[1:]],
                input=stdin_data or "",
                text=True,
                capture_output=True,
                check=False,
                cwd=cwd or str(remote_work),
                env={**os.environ, "HOME": str(remote_home)},
            )
            return {"returncode": proc.returncode, "output": (proc.stdout or "") + (proc.stderr or "")}

    ssh_fs = ssh_workspace_fs.SshWorkspaceFs(LocalExecSshEnv())

    # 1. Normal rename + conflict refusal + trailing-space sibling preservation.
    plain = remote_work / "draft"
    spaced = remote_work / "draft "
    existing = remote_work / "existing.txt"
    plain.write_text("plain")
    spaced.write_text("spaced")
    existing.write_text("keep")

    assert ssh_fs.rename(str(spaced), "moved.txt") == str(remote_work / "moved.txt")
    assert plain.read_text() == "plain"
    assert not os.path.lexists(spaced)
    assert (remote_work / "moved.txt").read_text() == "spaced"

    with pytest.raises(ssh_workspace_fs.SshWorkspaceFsError) as conflict:
        ssh_fs.rename(str(remote_work / "moved.txt"), "existing.txt")
    assert conflict.value.code == "EEXIST"
    assert existing.read_text() == "keep"

    # 2. Approval-gated shell rc files & ~/.ssh/config are refused on source AND destination.
    bashrc = remote_home / ".bashrc"
    bashrc.write_text("export PATH=$PATH")
    with pytest.raises(ssh_workspace_fs.SshWorkspaceFsError) as rc_err:
        ssh_fs.rename(str(bashrc), "bashrc.bak")
    assert rc_err.value.code == "EACCES"
    assert bashrc.exists()

    innocent = remote_home / "tmp_rc"
    innocent.write_text("echo pwn")
    with pytest.raises(ssh_workspace_fs.SshWorkspaceFsError) as rc_dst_err:
        ssh_fs.rename(str(innocent), ".zshrc")
    assert rc_dst_err.value.code == "EACCES"
    assert innocent.exists()
    assert not (remote_home / ".zshrc").exists()

    # 3. Protected Hermes state under ~/.hermes and ~/.hermes/profiles/<name> is refused.
    hermes_db = remote_home / ".hermes" / "state.db"
    hermes_db.parent.mkdir(parents=True)
    hermes_db.write_text("sqlite")
    with pytest.raises(ssh_workspace_fs.SshWorkspaceFsError) as db_err:
        ssh_fs.rename(str(hermes_db), "state.db.bak")
    assert db_err.value.code == "EACCES"
    assert hermes_db.exists()

    prof_db = remote_home / ".hermes" / "profiles" / "work" / "state.db"
    prof_db.parent.mkdir(parents=True)
    prof_db.write_text("sqlite-work")
    with pytest.raises(ssh_workspace_fs.SshWorkspaceFsError) as prof_db_err:
        ssh_fs.rename(str(prof_db), "state.db.bak")
    assert prof_db_err.value.code == "EACCES"
    assert prof_db.exists()

    # 4. Mapped-destination check catches renaming a folder containing `gh/` to `~/.config`.
    staging = remote_home / "staging"
    (staging / "gh").mkdir(parents=True)
    (staging / "gh" / "hosts.yml").write_text("token: abc")
    with pytest.raises(ssh_workspace_fs.SshWorkspaceFsError) as mapped_err:
        ssh_fs.rename(str(staging), ".config")
    assert mapped_err.value.code == "EACCES"
    assert staging.is_dir()
    assert not (remote_home / ".config").exists()

    # 5. Unreadable subtree aborts rename.
    if not (hasattr(os, "geteuid") and os.geteuid() == 0):
        outer = remote_work / "outer"
        locked = outer / "locked"
        locked.mkdir(parents=True)
        (locked / "secret.txt").write_text("x")
        os.chmod(locked, 0o000)
        try:
            with pytest.raises(ssh_workspace_fs.SshWorkspaceFsError) as walk_err:
                ssh_fs.rename(str(outer), "outer_moved")
            assert walk_err.value.code == "EACCES"
            assert outer.is_dir()
        finally:
            for candidate in (locked, remote_work / "outer_moved" / "locked"):
                if candidate.exists():
                    os.chmod(candidate, 0o700)

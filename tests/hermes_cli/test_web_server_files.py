"""Tests for the dashboard-managed file browser API."""

import asyncio
import base64
import contextlib
import importlib
import json
import os
import shutil
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from starlette.testclient import TestClient

from hermes_cli import web_server, web_server_files
import hermes_cli.web_routers.chat_image_decode as _rt_chat_image_decode
import hermes_cli.web_routers.files as _rt_files


def _client_with_app_state():
    prev_auth_required = getattr(web_server.app.state, "auth_required", None)
    prev_bound_host = getattr(web_server.app.state, "bound_host", None)
    web_server.app.state.auth_required = False
    web_server.app.state.bound_host = None

    client = TestClient(web_server.app)
    client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    return client, prev_auth_required, prev_bound_host


def _restore_app_state(prev_auth_required, prev_bound_host):
    if prev_auth_required is None:
        delattr(web_server.app.state, "auth_required")
    else:
        web_server.app.state.auth_required = prev_auth_required
    if prev_bound_host is None:
        if hasattr(web_server.app.state, "bound_host"):
            delattr(web_server.app.state, "bound_host")
    else:
        web_server.app.state.bound_host = prev_bound_host


def _close_client(client):
    close = getattr(client, "close", None)
    if close is not None:
        close()


@pytest.fixture
def forced_files_client(monkeypatch, tmp_path):
    root = tmp_path / "data"
    monkeypatch.setenv("HERMES_DASHBOARD_FILES_ROOT", str(root))

    client, prev_auth_required, prev_bound_host = _client_with_app_state()
    try:
        yield client, root
    finally:
        _close_client(client)
        _restore_app_state(prev_auth_required, prev_bound_host)


@pytest.fixture
def local_files_client(monkeypatch, tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.delenv("HERMES_DASHBOARD_FILES_ROOT", raising=False)
    monkeypatch.delenv("HERMES_HOME", raising=False)
    monkeypatch.setenv("HOME", str(home))

    client, prev_auth_required, prev_bound_host = _client_with_app_state()
    try:
        yield client, home
    finally:
        _close_client(client)
        _restore_app_state(prev_auth_required, prev_bound_host)














def _seed_file(client, root, name="out/hello.txt"):
    file_path = root / name
    created = client.post(
        "/api/files/upload",
        json={"path": str(file_path), "data_url": "data:text/plain;base64,aGVsbG8="},
    )
    assert created.status_code == 200
    return file_path


@pytest.mark.parametrize("endpoint", ["/api/files/upload", "/api/fs/write-text"])
def test_atomic_write_failure_preserves_original(forced_files_client, monkeypatch, endpoint):
    import utils.files

    client, root = forced_files_client
    target = _seed_file(client, root)
    previous = target.read_bytes()
    original_replace = utils.files.os.replace

    def fail_target_replace(source, destination, **options):
        if Path(destination).name == target.name:  # its full path, or its name inside the open folder
            assert target.read_bytes() == previous
            raise OSError("simulated write failure")
        return original_replace(source, destination, **options)

    with monkeypatch.context() as patcher:
        patcher.setattr(utils.files.os, "replace", fail_target_replace)
        payload = ({"path": str(target), "data_url": "data:text/plain;base64,bmV3"}
                   if endpoint.endswith("upload") else {"path": str(target), "content": "new"})
        response = client.post(endpoint, json=payload)
    assert response.status_code == 500
    assert target.read_bytes() == previous
    assert set(target.parent.iterdir()) == {target}


@pytest.mark.platforms("posix")
def test_upload_overwrite_keeps_the_file_group(forced_files_client):
    """The atomic replace swaps in a new inode; an overwritten file keeps its owner and group."""
    import os

    client, root = forced_files_client
    target = _seed_file(client, root)
    other = next((g for g in os.getgroups() if g != target.stat().st_gid), None)
    if other is None:
        pytest.skip("needs a supplementary group to tell the groups apart")
    os.chown(target, -1, other)

    response = client.post("/api/files/upload", json={
        "path": str(target), "data_url": "data:text/plain;base64,bmV3", "overwrite": True})

    assert response.status_code == 200, response.text
    assert target.read_bytes() == b"new"
    assert target.stat().st_gid == other


def test_write_text_does_not_reuse_a_precreated_staging_name(forced_files_client):
    """The staging file is created exclusively under an unpredictable name: a file another user
    planted at the old ``.<name>.hermes-tmp-<pid>`` sibling is neither written through nor kept."""
    import os

    client, root = forced_files_client
    target = _seed_file(client, root)
    planted = target.with_name(f".{target.name}.hermes-tmp-{os.getpid()}")
    planted.write_text("planted", encoding="utf-8")

    response = client.post("/api/fs/write-text", json={"path": str(target), "content": "new"})

    assert response.status_code == 200, response.text
    assert target.read_text(encoding="utf-8") == "new"
    assert planted.read_text(encoding="utf-8") == "planted"


@pytest.mark.platforms("posix")
def test_write_text_keeps_the_file_mode(forced_files_client):
    """The staged temp starts at 0600; an existing file keeps its own bits across the replace."""
    import stat

    client, root = forced_files_client
    target = _seed_file(client, root)
    target.chmod(0o751)

    response = client.post("/api/fs/write-text", json={"path": str(target), "content": "new"})

    assert response.status_code == 200, response.text
    assert stat.S_IMODE(target.stat().st_mode) == 0o751




@pytest.mark.parametrize("client_fixture", ["local_files_client", "forced_files_client"])
def test_mkdir_creates_a_folder_the_picker_can_list_and_enter(client_fixture, request):
    """The desktop remote folder picker's New folder: mkdir an absolute child of
    the folder it is browsing, then list the parent and navigate into the result."""
    client, root = request.getfixturevalue(client_fixture)
    root.mkdir(exist_ok=True)
    listed = client.get("/api/fs/list", params={"path": str(root)}).json()
    assert "error" not in listed

    created = client.post("/api/files/mkdir", json={"path": str(root / "fresh project")})

    assert created.status_code == 200
    new_dir = created.json()["path"]
    assert (root / "fresh project").is_dir()
    after = client.get("/api/fs/list", params={"path": str(root)}).json()["entries"]
    assert {"name": "fresh project", "path": new_dir, "isDirectory": True} in after
    assert client.get("/api/fs/list", params={"path": new_dir}).json() == {"entries": []}


def test_download_authenticates_via_query_token(forced_files_client):
    client, root = forced_files_client
    file_path = _seed_file(client, root, name="out/demo.mp4")
    active_content = _seed_file(client, root, name="out/page.html")

    # Drop the session header so only the ?token= query param authenticates —
    # mirrors a browser/shell-opened download that can't set the session header.
    del client.headers[web_server._SESSION_HEADER_NAME]

    ok = client.get(
        "/api/files/download",
        params={"path": str(file_path), "token": web_server._SESSION_TOKEN},
    )
    assert ok.status_code == 200
    assert ok.content == b"hello"
    assert ok.headers["content-disposition"].startswith("attachment;")

    playback = client.get(
        "/api/files/download",
        params={"path": str(file_path), "token": web_server._SESSION_TOKEN},
        headers={"Sec-Fetch-Dest": "video", "Range": "bytes=1-3"},
    )
    assert playback.status_code == 206
    assert playback.content == b"ell"
    assert playback.headers["content-disposition"].startswith("inline;")
    assert playback.headers["x-content-type-options"] == "nosniff"

    rejected = client.get(
        "/api/files/download",
        params={"path": str(active_content), "token": web_server._SESSION_TOKEN},
        headers={"Sec-Fetch-Dest": "video"},
    )
    assert rejected.status_code == 415

    assert client.get(
        "/api/files/download", params={"path": str(file_path), "token": "nope"}
    ).status_code == 401
    assert client.get(
        "/api/files/download", params={"path": str(file_path)}
    ).status_code == 401


@pytest.mark.parametrize("route", ["/api/fs/download", "/api/fs/read-data-url"])
def test_download_resolves_paths_in_the_originating_profile_session(
    local_files_client, monkeypatch, route,
):
    from pathlib import Path
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session

    client, home = local_files_client
    monkeypatch.setattr(Path, "home", lambda: home)
    hermes_home = home / "isolated-hermes"
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    session_cwd = home / "project"
    session_cwd.mkdir()
    gateway_cwd = home / "gateway"
    gateway_cwd.mkdir()
    monkeypatch.chdir(gateway_cwd)
    artifact = session_cwd / "report.txt"
    artifact.write_bytes(b"session artifact")
    (gateway_cwd / artifact.name).write_bytes(b"wrong gateway artifact")
    for profile, sid, cwd in [("default", "origin-session", str(session_cwd)),
                              ("other", "other-session", str(gateway_cwd))]:
        db_home = hermes_home if profile == "default" else hermes_home / "profiles" / profile
        db_home.mkdir(parents=True, exist_ok=True)
        (db_home / "config.yaml").write_text("{}", encoding="utf-8")
        with open_persistence(profile_scope(home=db_home)) as db:
            seed_session(db, sid, "gui", cwd=cwd)
    for path in ("./report.txt", "../project/report.txt", str(artifact), artifact.as_uri()):
        response = client.get(route, params={
            "path": path, "profile": "default", "session_id": "origin-session",
        })
        assert response.status_code == 200, response.text
        data = (base64.b64decode(response.json()["dataUrl"].split(",", 1)[1])
                if route.endswith("read-data-url") else response.content)
        assert data == artifact.read_bytes()
    for profile, session_id in (("other", "origin-session"), ("missing", "origin-session"),
                                ("default", "missing-session"), ("default", "")):
        response = client.get(route, params={
            "path": str(artifact), "profile": profile, "session_id": session_id,
        })
        assert response.status_code == 404, response.text


def test_stream_requires_header_auth_and_supports_ranges(forced_files_client):
    client, root = forced_files_client
    file_path = _seed_file(client, root, name="out/demo.mp4")

    # Electron's main-process proxy supplies the connection credential as a
    # header. The session token grants host shells, so browser media elements
    # use a path-bound ticket instead: the stream URL never accepts the token.
    params = {"path": str(file_path)}

    full = client.get("/api/files/stream", params=params)
    assert full.status_code == 200
    assert full.content == b"hello"
    assert full.headers["content-type"] == "video/mp4"
    assert full.headers["content-disposition"].startswith("inline;")
    assert full.headers["accept-ranges"] == "bytes"
    assert full.headers["x-content-type-options"] == "nosniff"

    partial = client.get(
        "/api/files/stream",
        params=params,
        headers={"Range": "bytes=1-3"},
    )
    assert partial.status_code == 206
    assert partial.content == b"ell"
    assert partial.headers["content-range"] == "bytes 1-3/5"
    assert partial.headers["content-disposition"].startswith("inline;")
    assert partial.headers["x-content-type-options"] == "nosniff"

    head = client.head("/api/files/stream", params=params)
    assert head.status_code == 200
    assert head.content == b""
    assert head.headers["content-length"] == "5"
    assert head.headers["x-content-type-options"] == "nosniff"

    del client.headers[web_server._SESSION_HEADER_NAME]
    assert client.get(
        "/api/files/stream",
        params={"path": str(file_path), "token": web_server._SESSION_TOKEN},
    ).status_code == 401
    assert client.get("/api/files/stream", params=params).status_code == 401


def test_browser_file_urls_authenticate_only_with_route_and_path_bound_tickets(
    forced_files_client, monkeypatch,
):
    """A ticket admits exactly the URL it was minted for: reusable for media
    Range requests, a few retries of that same download, useless for any other file."""
    from hermes_cli import web_server_file_tickets

    client, root = forced_files_client
    # The Webapp mints file tickets: the browser's file routes exist only there.
    monkeypatch.setattr(web_server.app.state, "ui_surface", "webapp", raising=False)
    video = _seed_file(client, root, name="out/demo.mp4")
    other = _seed_file(client, root, name="out/other.mp4")

    def ticket(route, **query):
        response = client.post("/api/files/ticket", json={"route": route, **query})
        assert response.status_code == 200, response.text
        assert response.headers["cache-control"] == "no-store"
        return response.json()["ticket"]

    stream = ticket("stream", path=str(video), profile="default")
    download = ticket("download", path=str(video))
    monkeypatch.setattr(web_server_file_tickets, "STREAM_TTL_SECONDS", 0)
    expired = ticket("stream", path=str(video))
    del client.headers[web_server._SESSION_HEADER_NAME]
    assert client.post("/api/files/ticket", json={"route": "stream", "path": str(video)}).status_code == 401

    params = {"path": str(video), "profile": "default", "ticket": stream}
    for _ in range(2):
        partial = client.get("/api/files/stream", params=params, headers={"Range": "bytes=1-3"})
        assert (partial.status_code, partial.content) == (206, b"ell")
    for foreign in (
        {**params, "path": str(other)},
        {**params, "profile": "other"},
        {"path": str(video), "ticket": stream},
        {**params, "path": [str(video), str(other)]},
    ):
        assert client.get("/api/files/stream", params=foreign).status_code == 401, foreign
    download_route = web_server_file_tickets.ROUTES["download"]
    assert client.get(download_route, params=params).status_code == 401
    assert client.get("/api/files/stream", params={"path": str(video), "ticket": expired}).status_code == 401

    once = {"path": str(video), "ticket": download}
    assert client.get("/api/files/stream", params=once).status_code == 401
    for _ in range(web_server_file_tickets.DOWNLOAD_MAX_REDEMPTIONS):
        assert client.get(download_route, params=once).content == b"hello"
    assert client.get(download_route, params=once).status_code == 401


def test_stream_rejects_non_media_active_content(forced_files_client):
    client, root = forced_files_client

    for name in ("out/page.html", "out/image.svg"):
        file_path = _seed_file(client, root, name=name)
        response = client.get("/api/files/stream", params={"path": str(file_path)})
        assert response.status_code == 415


@pytest.mark.parametrize("locked", [True, False])
def test_stream_file_uri_uses_host_resolution_without_bypassing_policy(
    forced_files_client, monkeypatch, locked,
):
    client, root = forced_files_client
    artifact = _seed_file(client, root, name="out/a b.mp4")
    if not locked:
        monkeypatch.delenv("HERMES_DASHBOARD_FILES_ROOT")

    params = {"path": artifact.as_uri()}
    response = client.get("/api/files/stream", params=params, headers={"Range": "bytes=1-3"})
    assert response.status_code == 206, response.text
    assert response.content == b"ell"
    assert response.headers["content-range"] == "bytes 1-3/5"
    assert response.headers["content-disposition"].startswith("inline;")
    assert response.headers["x-content-type-options"] == "nosniff"
    head = client.head("/api/files/stream", params=params)
    assert head.status_code == 200
    assert head.content == b""
    assert head.headers["content-length"] == "5"

    outside = root.parent / "outside.mp4"
    outside.write_bytes(b"outside")
    assert client.get("/api/files/stream", params={"path": outside.as_uri()}).status_code == (
        403 if locked else 200
    )
    sensitive = root / ".env"
    sensitive.write_text("fixture-only")
    assert client.get("/api/files/stream", params={"path": sensitive.as_uri()}).status_code == 403
    non_media = root / "active.html"
    non_media.write_text("<p>not media</p>")
    assert client.get("/api/files/stream", params={"path": non_media.as_uri()}).status_code == 415
    assert client.get("/api/files/stream", params={"path": (root / "missing.mp4").as_uri()}).status_code == 404

    # Ordinary relative managed paths still resolve under the locked root, not cwd.
    assert client.get("/api/files/stream", params={"path": "out/a b.mp4"}).status_code == (
        200 if locked else 400
    )
    monkeypatch.setattr(web_server, "_MANAGED_FILE_MAX_BYTES", 1)
    # A player source streams one Range at a time, so the whole-file cap that guards the
    # base64 read and attachment download never stops a long recording from playing.
    capped = client.get("/api/files/stream", params=params, headers={"Range": "bytes=1-3"})
    assert capped.status_code == 206, capped.text
    assert capped.content == b"ell"
    assert client.get("/api/files/read", params={"path": str(artifact)}).status_code == 413


@pytest.mark.platforms("windows")
@pytest.mark.parametrize("uri,expected", [
    ("file:///C:/Users/Alice/video%20clip.mp4", "C:/Users/Alice/video clip.mp4"),
    ("file://127.0.0.1/hermes-media-test/video%20clip.mp4", "//127.0.0.1/hermes-media-test/video clip.mp4"),
])
def test_stream_windows_file_uri_reaches_policy_with_absolute_host_path(
    local_files_client, monkeypatch, uri, expected,
):
    from pathlib import Path
    from starlette.responses import Response

    client, _home = local_files_client
    paths = []

    async def capture_response(request, path, *, content_disposition_type, media_only, **_owner):
        paths.append(Path(path))
        assert content_disposition_type == "inline"
        assert media_only is True
        return Response(status_code=204)

    # Exercise Windows URI conversion through the route without requiring a
    # mounted SMB share; real policy/stream I/O is covered by the test above.
    monkeypatch.setattr(_rt_files, "_managed_file_response", capture_response)
    response = client.get("/api/files/stream", params={"path": uri})
    assert response.status_code == 204
    assert paths == [Path(expected).resolve(strict=False)]
    assert paths[0].is_absolute()


def test_managed_reads_resolve_docker_mount_inside_locked_root(
    forced_files_client, monkeypatch,
):
    """#85238: the managed read routes must translate a docker container path
    through the volume translator when its host target sits inside the locked
    managed root (the hosted /opt/data layout bind-mounts /workspace there)."""
    client, root = forced_files_client
    root.mkdir(parents=True, exist_ok=True)
    (root / "report.txt").write_text("container report", encoding="utf-8")
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_DOCKER_VOLUMES", json.dumps([f"{root}:/workspace"]))

    read = client.get("/api/files/read", params={"path": "/workspace/report.txt"})
    download = client.get("/api/files/download", params={"path": "/workspace/report.txt"})
    stream = client.get("/api/files/stream", params={"path": "/workspace/report.txt"})

    assert read.status_code == 200, read.text
    assert base64.b64decode(read.json()["data_url"].split(",", 1)[1]) == b"container report"
    assert download.status_code == 200, download.text
    assert download.content == b"container report"
    # media_only: non-streamable extension 415s — proves resolution reached the file
    assert stream.status_code == 415


def _profile_with_own_workspace(home: Path, profile: str, workspace: Path) -> Path:
    """A named profile whose own policy mounts *workspace* at /workspace."""
    profile_home = home / "profiles" / profile
    profile_home.mkdir(parents=True, exist_ok=True)
    (profile_home / ".env").write_text(
        "TERMINAL_ENV=docker\n"
        f"TERMINAL_DOCKER_VOLUMES={json.dumps([f'{workspace}:/workspace'])}\n",
        encoding="utf-8",
    )
    return profile_home


@pytest.mark.platforms("posix")
def test_managed_reads_resolve_a_container_path_in_the_requested_profile_scope(
    local_files_client, monkeypatch, tmp_path,
):
    """#85238: an agent's container path names the sandbox of the profile that owns
    the session. A managed read that names another profile resolves it THERE, not in
    the backend's own profile, whose sandbox holds a different file."""
    client, home = local_files_client
    monkeypatch.setattr(Path, "home", lambda: home)
    hermes_home = home / "hermes"
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    default_workspace = tmp_path / "default-workspace"
    other_workspace = tmp_path / "other-workspace"
    for workspace, body in ((default_workspace, b"default report"), (other_workspace, b"other report")):
        workspace.mkdir()
        (workspace / "report.txt").write_bytes(body)
    # The backend's own profile mounts its workspace from the process env.
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_DOCKER_VOLUMES", json.dumps([f"{default_workspace}:/workspace"]))
    monkeypatch.delenv("TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE", raising=False)
    monkeypatch.delenv("TERMINAL_CONTAINER_PERSISTENT", raising=False)
    # Another profile mounts its own workspace, from its own policy.
    _profile_with_own_workspace(hermes_home, "other", other_workspace)

    own = client.get("/api/files/download", params={"path": "/workspace/report.txt"})
    assert own.status_code == 200, own.text
    assert own.content == b"default report"

    scoped = client.get("/api/files/download", params={"path": "/workspace/report.txt", "profile": "other"})
    assert scoped.status_code == 200, scoped.text
    assert scoped.content == b"other report"

    read = client.get("/api/files/read", params={"path": "/workspace/report.txt", "profile": "other"})
    assert read.status_code == 200, read.text
    assert base64.b64decode(read.json()["data_url"].split(",", 1)[1]) == b"other report"


@pytest.mark.platforms("posix")
def test_a_stream_ticket_resolves_a_container_path_in_the_requested_profile(
    local_files_client, monkeypatch, tmp_path,
):
    """The Webapp mints a stream ticket for a clip whose session is unknown: the
    ticket pins the file it names, so it must pin the REQUESTED profile's file,
    not the backend's own (#85238)."""
    client, home = local_files_client
    monkeypatch.setattr(Path, "home", lambda: home)
    hermes_home = home / "hermes"
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    workspace = tmp_path / "other-workspace"
    workspace.mkdir()
    (workspace / "clip.mp4").write_bytes(b"other clip")
    # The backend's own profile mounts a different clip: a ticket that pins the
    # launch profile's file answers with the wrong bytes.
    launch_workspace = tmp_path / "launch-workspace"
    launch_workspace.mkdir()
    (launch_workspace / "clip.mp4").write_bytes(b"launch clip")
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_DOCKER_VOLUMES", json.dumps([f"{launch_workspace}:/workspace"]))
    monkeypatch.delenv("TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE", raising=False)
    monkeypatch.delenv("TERMINAL_CONTAINER_PERSISTENT", raising=False)
    _profile_with_own_workspace(hermes_home, "other", workspace)
    # The Webapp mints file tickets.
    monkeypatch.setattr(web_server.app.state, "ui_surface", "webapp", raising=False)

    minted = client.post("/api/files/ticket", json={
        "route": "stream", "path": "/workspace/clip.mp4", "profile": "other",
    })
    assert minted.status_code == 200, minted.text
    # The ticket is the only credential now: it pins the file it names.
    del client.headers[web_server._SESSION_HEADER_NAME]

    response = client.get("/api/files/stream", params={
        "path": "/workspace/clip.mp4", "profile": "other", "ticket": minted.json()["ticket"],
    })

    assert response.status_code == 200, response.text
    assert response.content == b"other clip"


@pytest.mark.platforms("posix")
def test_managed_download_resolves_a_session_in_the_profile_that_owns_it(
    local_files_client, monkeypatch, tmp_path,
):
    """A session id is looked up in the profile the request names: the file it
    names resolves in that profile's sandbox, and a session the profile does not
    own is refused."""
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session

    client, home = local_files_client
    monkeypatch.setattr(Path, "home", lambda: home)
    hermes_home = home / "hermes"
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    workspace = tmp_path / "other-workspace"
    workspace.mkdir()
    (workspace / "report.txt").write_bytes(b"other report")
    session_cwd = tmp_path / "project"
    session_cwd.mkdir()
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_DOCKER_VOLUMES", json.dumps([f"{workspace}:/workspace"]))
    monkeypatch.delenv("TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE", raising=False)
    monkeypatch.delenv("TERMINAL_CONTAINER_PERSISTENT", raising=False)
    profile_home = _profile_with_own_workspace(hermes_home, "other", workspace)
    for db_home in (hermes_home, profile_home):
        db_home.mkdir(parents=True, exist_ok=True)
        (db_home / "config.yaml").write_text("{}", encoding="utf-8")
    for db_home, sid in ((hermes_home, "own-session"), (profile_home, "other-session")):
        with open_persistence(profile_scope(home=db_home)) as db:
            seed_session(db, sid, "gui", cwd=str(session_cwd))

    owned = client.get("/api/files/download", params={
        "path": "/workspace/report.txt", "profile": "other", "session_id": "other-session",
    })
    assert owned.status_code == 200, owned.text
    assert owned.content == b"other report"

    foreign = client.get("/api/files/download", params={
        "path": "/workspace/report.txt", "profile": "other", "session_id": "own-session",
    })
    assert foreign.status_code == 404, foreign.text


def test_managed_read_still_refuses_dotdot_in_container_path(forced_files_client, monkeypatch):
    """``..`` stays refused even when the path would translate inside the mount."""
    client, root = forced_files_client
    (root / "sub").mkdir(parents=True, exist_ok=True)
    (root / "ok.txt").write_text("ok", encoding="utf-8")
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_DOCKER_VOLUMES", json.dumps([f"{root}:/workspace"]))

    response = client.get("/api/files/read", params={"path": "/workspace/sub/../ok.txt"})

    assert response.status_code == 400, response.text


def test_managed_reads_reject_docker_mount_outside_locked_root(
    forced_files_client, monkeypatch, tmp_path,
):
    """Translation must not bypass the locked-root refusal: a container path
    whose host target lives outside the managed root stays 403 (from #85271)."""
    client, _root = forced_files_client
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("not managed", encoding="utf-8")
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_DOCKER_VOLUMES", json.dumps([f"{outside}:/workspace"]))

    for route in ("/api/files/read", "/api/files/download", "/api/files/stream"):
        response = client.get(route, params={"path": "/workspace/secret.txt"})
        assert response.status_code == 403, response.text


_PNG = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\0" * 16).decode()


def test_a_locked_root_still_reads_back_the_images_the_browser_just_uploaded(
    forced_files_client, monkeypatch, tmp_path,
):
    """With ``HERMES_DASHBOARD_FILES_ROOT`` naming a folder that does not hold the profile home, a
    pasted image (``<home>/cache/images``) and a picked file (``<home>/uploads/web-*``) still read
    back through ``/api/fs/read-data-url`` to be sent: they are files this server wrote for the
    browser, not part of the managed tree. Every other file in the profile home stays outside the
    read boundary."""
    client, _root = forced_files_client
    # A picked file arrives through the Webapp's upload route, which exists only on the Webapp.
    monkeypatch.setattr(web_server.app.state, "ui_surface", "webapp", raising=False)
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "uploads").mkdir()
    (home / "uploads" / "notes.txt").write_text("not a staged upload", encoding="utf-8")
    (home / "memories.md").write_text("profile file", encoding="utf-8")

    pasted = client.post(
        "/api/chat/image-upload", json={"data_url": f"data:image/png;base64,{_PNG}", "filename": "p.png"},
    )
    assert pasted.status_code == 200, pasted.text
    picked = client.post("/api/chat/file-upload", files={"file": ("shot.png", base64.b64decode(_PNG), "image/png")})
    assert picked.status_code == 200, picked.text

    for uploaded in (pasted.json()["path"], picked.json()["path"]):
        read_back = client.get("/api/fs/read-data-url", params={"path": uploaded})
        assert read_back.status_code == 200, (uploaded, read_back.text)
        assert read_back.json()["dataUrl"] == f"data:image/png;base64,{_PNG}"
    for other in (home / "uploads" / "notes.txt", home / "memories.md"):
        assert client.get("/api/fs/read-data-url", params={"path": str(other)}).status_code == 403


def test_query_token_does_not_authenticate_other_endpoints(forced_files_client):
    client, root = forced_files_client
    file_path = _seed_file(client, root)

    del client.headers[web_server._SESSION_HEADER_NAME]

    # The query-token escape hatch is scoped to downloads and playback; it must not
    # unlock the rest of the API surface.
    leaked = client.get(
        "/api/files/read",
        params={"path": str(file_path), "token": web_server._SESSION_TOKEN},
    )
    assert leaked.status_code == 401




# ---------------------------------------------------------------------------
# Streaming multipart upload (/api/files/upload-stream) — NS-501
# ---------------------------------------------------------------------------








def test_directory_listing_shows_broken_symlink_placeholder(forced_files_client, tmp_path):
    """Dangling symlinks should appear in listings with broken_link: true."""
    client, root = forced_files_client
    root.mkdir(parents=True, exist_ok=True)

    valid = root / "valid.txt"
    valid.write_text("hello")

    broken = root / "broken_link"
    outside_broken = root / "outside_broken_link"
    try:
        broken.symlink_to(root / "nonexistent_target")
        outside_broken.symlink_to(tmp_path / "outside_nonexistent_target")
    except OSError:
        pytest.skip("filesystem does not allow symlinks")

    resp = client.get("/api/files", params={"path": str(root)})
    assert resp.status_code == 200
    entries = resp.json()["entries"]
    names = [e["name"] for e in entries]
    assert "valid.txt" in names
    assert "broken_link" in names
    assert "outside_broken_link" in names

    broken_entry = next(e for e in entries if e["name"] == "broken_link")
    assert broken_entry["broken_link"] is True
    assert broken_entry["path"] == str(broken)
    assert broken_entry["size"] is None
    assert broken_entry["mtime"] is None
    assert broken_entry["mime_type"] is None
    assert broken_entry["is_directory"] is False

    outside_entry = next(e for e in entries if e["name"] == "outside_broken_link")
    assert outside_entry["broken_link"] is True
    assert outside_entry["path"] == str(outside_broken)


def test_managed_file_entry_reuses_symlink_stat_snapshot(tmp_path, monkeypatch):
    """A target disappearing after its first stat must not turn the listing into a 500."""
    root = tmp_path.resolve()
    target = root / "target.txt"
    target.write_text("x")
    link = root / "link"
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("filesystem does not allow symlinks")

    original_resolve = web_server.Path.resolve
    original_stat = web_server.Path.stat
    resolved_target = original_resolve(link)
    target_stat_calls = 0

    def stable_resolve(path, *args, **kwargs):
        if path == link:
            return resolved_target
        return original_resolve(path, *args, **kwargs)

    def disappearing_target_stat(path, *args, **kwargs):
        nonlocal target_stat_calls
        if path == resolved_target:
            target_stat_calls += 1
            if target_stat_calls == 2:
                raise FileNotFoundError(str(path))
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(web_server.Path, "resolve", stable_resolve)
    monkeypatch.setattr(web_server.Path, "stat", disappearing_target_stat)

    entry = web_server_files._managed_file_entry(
        web_server_files.ManagedFilesPolicy(
            default_path=root,
            locked_root=root,
            can_change_path=False,
        ),
        link,
    )

    assert entry["name"] == "link"
    assert entry["path"] == str(resolved_target)
    assert entry["size"] == 1
    assert target_stat_calls == 1


@pytest.mark.parametrize("client_fixture", ["forced_files_client", "local_files_client"])
def test_directory_listing_skips_vanished_regular_file(request, client_fixture, monkeypatch):
    client, root = request.getfixturevalue(client_fixture)
    root.mkdir(parents=True, exist_ok=True)
    vanished = root / "vanished.txt"
    vanished.write_text("gone", encoding="utf-8")
    (root / "valid.txt").write_text("still here", encoding="utf-8")
    (root / "folder").mkdir()
    original_stat = web_server_files.Path.stat

    def disappearing_stat(path, *args, **kwargs):
        if path == vanished and kwargs.get("follow_symlinks", True):
            vanished.unlink(missing_ok=True)
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(web_server_files.Path, "stat", disappearing_stat)
    response = client.get("/api/files", params={"path": str(root)})

    assert response.status_code == 200
    entries = response.json()["entries"]
    assert [entry["name"] for entry in entries] == ["folder", "valid.txt"]
    assert entries[0]["is_directory"] is True
    assert entries[1]["size"] == len("still here")


@pytest.mark.parametrize("error", [PermissionError("denied"), OSError("I/O error")])
def test_directory_listing_does_not_hide_stat_errors(forced_files_client, monkeypatch, error):
    client, root = forced_files_client
    root.mkdir(parents=True, exist_ok=True)
    target = root / "unreadable.txt"
    target.write_text("x", encoding="utf-8")
    original_stat = web_server_files.Path.stat

    def unreadable_stat(path, *args, **kwargs):
        if path == target and kwargs.get("follow_symlinks", True):
            raise error
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(web_server_files.Path, "stat", unreadable_stat)
    response = client.get("/api/files", params={"path": str(root)})
    assert response.status_code == 500
    assert "Could not stat path" in response.json()["detail"]


def test_managed_write_result_rejects_vanished_file(tmp_path):
    from fastapi import HTTPException

    policy = web_server_files.ManagedFilesPolicy(tmp_path, tmp_path, False)
    missing = tmp_path / "missing.txt"
    with pytest.raises(HTTPException) as exc_info:
        _rt_files._managed_write_result(policy, missing, str(missing))
    assert exc_info.value.status_code == 500


def test_broken_symlink_placeholder_requires_entry_inside_root(tmp_path):
    from fastapi import HTTPException

    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside-link"
    try:
        outside.symlink_to(root / "missing.txt")
    except OSError:
        pytest.skip("filesystem does not allow symlinks")
    policy = web_server_files.ManagedFilesPolicy(root, root, False)
    with pytest.raises(HTTPException) as exc_info:
        web_server_files._managed_file_entry(policy, outside, skip_missing=True)
    assert exc_info.value.status_code == 403


def test_stream_upload_cleans_temp_on_cancellation(forced_files_client):
    """A client disconnect mid-stream (asyncio.CancelledError) must not leak a temp file.

    CancelledError is a BaseException, not an Exception, so it bypasses the
    endpoint's ``except`` clauses entirely. The cleanup therefore lives in a
    ``finally`` keyed on a success flag — without it, every aborted large
    upload (the exact NS-501 scenario) would orphan a partial ``.upload`` temp
    file in the target directory. We invoke the endpoint coroutine directly so
    the BaseException propagates instead of being swallowed by the test client.
    """
    import asyncio

    _client, root = forced_files_client
    target = root / "out" / "aborted.bin"
    target.parent.mkdir(parents=True, exist_ok=True)

    class _AbortingUpload:
        """UploadFile stand-in that yields one chunk then aborts like a dropped client."""

        filename = "aborted.bin"

        def __init__(self):
            self._calls = 0

        async def read(self, _size):
            self._calls += 1
            if self._calls == 1:
                return b"partial chunk before the client vanished"
            raise asyncio.CancelledError()

        async def close(self):
            return None

    request = SimpleNamespace()

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(
            _rt_files.upload_managed_file_stream(
                request=request,
                file=_AbortingUpload(),
                path=str(target),
                overwrite=True,
            )
        )

    # No partial data was promoted into place ...
    assert not target.exists()
    # ... and no .upload temp file was left behind.
    leftovers = [p.name for p in target.parent.iterdir() if ".upload" in p.name]
    assert leftovers == [], f"temp upload files leaked on cancellation: {leftovers}"


def test_sensitive_env_files_hidden_from_listing(forced_files_client):
    """Regression test for #57505: .env files must not appear in directory listings."""
    client, root = forced_files_client

    # Create a regular file and .env variants including shorthand suffixes.
    root.mkdir(parents=True, exist_ok=True)
    regular = root / "config.txt"
    regular.write_text("safe content")
    env_file = root / ".env"
    env_file.write_text("SECRET_KEY=abc123")
    env_local = root / ".env.local"
    env_local.write_text("LOCAL_SECRET=def456")
    env_prod = root / ".env.prod"
    env_prod.write_text("PROD_SECRET=ghi789")

    listing = client.get("/api/files", params={"path": str(root)})
    assert listing.status_code == 200
    names = [e["name"] for e in listing.json()["entries"]]
    assert "config.txt" in names
    assert ".env" not in names
    assert ".env.local" not in names
    assert ".env.prod" not in names












def test_home_credential_stores_hidden_and_unreadable(local_files_client):
    """#95311/#98161: the default managed root is $HOME, so the OS/CLI credential
    stores file_safety guards (~/.netrc, ~/.npmrc, ~/.ssh/, ~/.config/gh/, ...)
    must be neither listed nor readable through the Files API."""
    client, home = local_files_client
    (home / "notes.txt").write_text("safe")
    stores = [
        ".netrc", ".pgpass", ".npmrc", ".pypirc", ".NPMRC",
        ".ssh/id_custom", ".aws/config", ".gnupg/private-keys-v1.d/k.key",
        ".kube/config", ".docker/config.json", ".azure/msal_token_cache.json",
        ".config/gh/hosts.yml", ".config/gcloud/credentials.db", ".Config/GH/hosts.yml",
    ]
    for rel in stores:
        path = home / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("secret")

    names = [e["name"] for e in client.get("/api/files", params={"path": str(home)}).json()["entries"]]
    assert "notes.txt" in names
    for hidden in (".netrc", ".pgpass", ".npmrc", ".pypirc", ".NPMRC", ".ssh", ".aws", ".gnupg", ".kube", ".docker", ".azure"):
        assert hidden not in names, hidden
    config_names = [e["name"] for e in client.get("/api/files", params={"path": str(home / ".config")}).json()["entries"]]
    assert "gh" not in config_names and "gcloud" not in config_names

    for rel in stores:
        resp = client.get("/api/files/read", params={"path": str(home / rel)})
        assert resp.status_code == 403, (rel, resp.status_code)


def test_credential_dir_sequence_needs_consecutive_components(local_files_client):
    """``.config/gh`` is a two-component tree: an unrelated ``gh`` dir elsewhere stays browsable."""
    client, home = local_files_client
    (home / "projects" / "gh").mkdir(parents=True)
    (home / "projects" / "gh" / "readme.md").write_text("ok")
    resp = client.get("/api/files/read", params={"path": str(home / "projects" / "gh" / "readme.md")})
    assert resp.status_code == 200


def test_other_credential_store_basenames_blocked(forced_files_client):
    """Regression: the managed-files guard must cover the same credential
    basenames as gateway.platforms.base._ROOT_CREDENTIAL_FILES and
    agent.file_safety.get_read_block_error, not just .env — an operator can
    point the managed root at HERMES_HOME itself (#57505), which contains
    all of these live secret stores."""
    client, root = forced_files_client
    root.mkdir(parents=True, exist_ok=True)

    for name in (
        "auth.json",
        "auth.lock",
        "credentials",
        "config.yaml",
        ".anthropic_oauth.json",
        "google_token.json",
        "google_client_secret.json",
        "google_oauth_pending.json",
        "google_oauth.json",
        "webhook_subscriptions.json",
        "bws_cache.json",
        "bws_cache.enc.json",
        "op_cache.json",
        "photon-sidecar.json",
    ):
        p = root / name
        p.write_text("SECRET=abc123")
        assert client.get("/api/files/read", params={"path": str(p)}).status_code == 403, name
        assert client.get("/api/files/download", params={"path": str(p)}).status_code == 403, name
        assert client.get("/api/files/stream", params={"path": str(p)}).status_code == 403, name

    listing = client.get("/api/files", params={"path": str(root)})
    names = [e["name"] for e in listing.json()["entries"]]
    assert names == []




def test_credential_dir_trees_blocked_on_subdir_descent(forced_files_client):
    """Regression: mcp-tokens/ (live MCP OAuth tokens) and pairing/ are denied
    as whole directory trees by both canonical guards
    (gateway.platforms.base._ROOT_CREDENTIAL_DIRS and
    agent.file_safety). A basename-only check would still expose their
    per-server files (e.g. ``mcp-tokens/github.json``) once the browser
    descends into the subdir. The managed-files guard must block any path with
    a credential-directory component, not just leaf basenames."""
    client, root = forced_files_client
    root.mkdir(parents=True, exist_ok=True)

    # A per-server MCP token file with a NON-canonical basename that the
    # basename denylist alone would not catch.
    mcp_dir = root / "mcp-tokens"
    mcp_dir.mkdir(parents=True, exist_ok=True)
    mcp_file = mcp_dir / "github.json"
    mcp_file.write_text('{"access_token": "SECRET"}\n')

    pairing_dir = root / "pairing"
    pairing_dir.mkdir(parents=True, exist_ok=True)
    pairing_file = pairing_dir / "device-abc"
    pairing_file.write_text("PAIRING-SECRET\n")

    # The token dirs themselves must not appear in the root listing.
    root_names = [e["name"] for e in client.get(
        "/api/files", params={"path": str(root)}).json()["entries"]]
    assert "mcp-tokens" not in root_names
    assert "pairing" not in root_names

    # Read/download of the per-server files must be denied even though their
    # basenames aren't in _SENSITIVE_MANAGED_FILE_BASENAMES.
    for p in (mcp_file, pairing_file):
        assert client.get("/api/files/read", params={"path": str(p)}).status_code == 403, str(p)
        assert client.get("/api/files/download", params={"path": str(p)}).status_code == 403, str(p)
        assert client.get("/api/files/stream", params={"path": str(p)}).status_code == 403, str(p)

    # Listing the credential dir itself yields nothing exploitable: every child
    # is filtered because the parent component is a credential dir.
    mcp_listing = client.get("/api/files", params={"path": str(mcp_dir)})
    assert [e["name"] for e in mcp_listing.json()["entries"]] == []


_MIGRATION_BACKUPS = ("env.bak", "config.yaml.bak", "launcher-env.json", "launcher-argv.json")


def _route_codes(client, path):
    return [client.get(f"/api/files/{route}", params={"path": str(path)}).status_code
            for route in ("read", "download", "stream")]


def _names(client, folder):
    return [e["name"] for e in client.get("/api/files", params={"path": str(folder)}).json().get("entries", [])]


def test_the_migration_backups_and_record_are_refused_like_env(forced_files_client, monkeypatch):
    """A backend migration's backups (the copy of .env, a hand-started backend's environment and command line)
    and its record, directly under a Hermes home or a profile home, are refused exactly as .env is: never
    listed, read, streamed, downloaded or written. Matched without regard to case."""
    client, root = forced_files_client
    home = root / "hermes-home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    profile = home / "profiles" / "work"
    (home / ".env").parent.mkdir(parents=True)
    (home / ".env").write_text("OPENAI_API_KEY=fixture-only\n", encoding="utf-8")
    (home / "notes.txt").write_text("ordinary\n", encoding="utf-8")
    env = _route_codes(client, home / ".env")
    assert env == [403, 403, 403]
    for base, folder_name, record_name in ((home, "backend_migration", "backend_migration.json"),
                                           (profile, "backend_migration", "backend_migration.json"),
                                           (home / "profiles" / "case", "Backend_Migration", "BACKEND_MIGRATION.json")):
        folder = base / folder_name
        folder.mkdir(parents=True)
        (base / record_name).write_text('{"state": "done"}\n', encoding="utf-8")
        for name in _MIGRATION_BACKUPS:
            (folder / name).write_text("HERMES_DASHBOARD_BASIC_AUTH_PASSWORD=fixture-only\n", encoding="utf-8")

        assert folder_name not in _names(client, base) and record_name not in _names(client, base), base
        assert _names(client, folder) == []
        for path in (base / record_name, *(folder / n for n in _MIGRATION_BACKUPS)):
            assert _route_codes(client, path) == env, path
            written = client.post("/api/fs/write-text", json={"path": str(path), "content": "x"})
            assert written.status_code == 403, (path, written.text)
    assert "notes.txt" in _names(client, home)
    assert client.get("/api/files/read", params={"path": str(home / "notes.txt")}).status_code == 200


def test_an_unrelated_projects_backend_migration_names_are_ordinary_files(forced_files_client, monkeypatch):
    """Outside a Hermes home the two names are a project's own: listed, read, downloaded and written as any file
    (nothing changes for a user who never migrated)."""
    client, root = forced_files_client
    monkeypatch.setenv("HERMES_HOME", str(root / "hermes-home"))
    project = root / "work" / "some-project"
    (project / "backend_migration").mkdir(parents=True)
    readme = project / "backend_migration" / "README.md"
    record = project / "backend_migration.json"
    readme.write_text("# how we migrated our backend\n", encoding="utf-8")
    record.write_text('{"steps": []}\n', encoding="utf-8")

    (project / "OTHER.md").write_text("# ordinary\n", encoding="utf-8")
    (project / "other.json").write_text("{}\n", encoding="utf-8")

    assert {"backend_migration", "backend_migration.json"} <= set(_names(client, project))
    assert _names(client, project / "backend_migration") == ["README.md"]
    for path, ordinary in ((readme, project / "OTHER.md"), (record, project / "other.json")):
        assert _route_codes(client, path) == _route_codes(client, ordinary), path
        assert _route_codes(client, path)[:2] == [200, 200], path
        written = client.post("/api/fs/write-text", json={"path": str(path), "content": "edited\n"})
        assert written.status_code == 200, written.text
        assert path.read_text(encoding="utf-8") == "edited\n"


def test_git_branch_decodes_utf8_under_a_gbk_default_codec(tmp_path, monkeypatch):
    """#83851: the Desktop polls ``/api/fs/default-cwd``; on zh-CN Windows the serve process's default
    subprocess codec is cp936, and git's UTF-8 output (branch names, localized stderr) raised
    UnicodeDecodeError in communicate()'s reader threads on every poll. The branch must round-trip."""
    import shutil
    import subprocess

    git = shutil.which("git")
    if git is None:
        pytest.skip("git not installed")
    branch = "功能/✅-修复"  # UTF-8 bytes that are illegal multibyte sequences in GBK
    subprocess.run([git, "init", "-q", str(tmp_path)], check=True)
    subprocess.run([git, "-C", str(tmp_path), "symbolic-ref", "HEAD", f"refs/heads/{branch}"], check=True)
    # subprocess resolves an unspecified text-mode codec through _text_encoding() → locale.getencoding()
    # (cp936 on zh-CN Windows); patch that seam since run_tests.sh's PYTHONUTF8=1 short-circuits locale.
    monkeypatch.setattr(subprocess, "_text_encoding", lambda: "gbk")

    assert _rt_files._fs_git_branch(str(tmp_path)) == branch


@pytest.mark.require_symlinks
def test_dangling_symlink_does_not_break_directory_listing(forced_files_client):
    """Regression: a dangling symlink in a directory must not 500 the listing.

    Symlinks whose target is currently unavailable (deleted file, unmounted
    external drive, or a Nix/Home Manager profile with /nix/store not mounted)
    should not prevent the rest of the directory from being browsable. The
    broken link is surfaced as an informative entry rather than crashing the
    listing or being misreported as a root escape.
    """
    client, root = forced_files_client
    root.mkdir(parents=True, exist_ok=True)

    real = root / "real.txt"
    real.write_text("still here")

    try:
        (root / "dangling").symlink_to("/nix/store/nonexistent-broken-link-profile")
    except OSError:
        pytest.skip("filesystem does not allow symlinks")

    listing = client.get("/api/files", params={"path": str(root)})
    assert listing.status_code == 200

    entries = {e["name"]: e for e in listing.json()["entries"]}
    assert "real.txt" in entries
    assert entries["real.txt"]["is_directory"] is False

    assert "dangling" in entries
    dangling = entries["dangling"]
    assert dangling["is_directory"] is False
    assert dangling.get("broken_link") is True
    assert dangling["mime_type"] is None
    assert dangling["size"] is None
    assert dangling["mtime"] is None

    # Reading or downloading the broken symlink directly is still an error.
    assert client.get("/api/files/read", params={"path": str(root / "dangling")}).status_code == 404
    assert client.get("/api/files/download", params={"path": str(root / "dangling")}).status_code == 404


def _on_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
        return True
    except RuntimeError:
        return False


def _spy_render(spy):
    # The multi-MB data URL is rendered off the loop too: returned as a dict, FastAPI serialized it on the loop.
    from starlette.responses import JSONResponse

    spy(JSONResponse, "render",
        lambda self, content: isinstance(content, dict) and ({"data_url", "dataUrl"} & content.keys()))


def _route_delete(client, seeded, spy):
    spy(shutil, "rmtree")
    return client.request("DELETE", "/api/files", json={"path": str(seeded.parent), "recursive": True})


def _route_read(client, seeded, spy):
    _spy_render(spy)
    spy(Path, "read_bytes", lambda self, *a, **k: self == seeded)
    return client.get("/api/files/read", params={"path": str(seeded)})


def _route_list(endpoint):
    def _run(client, seeded, spy):
        spy(_rt_files.os, "scandir", lambda target, *a, **k: Path(target) == seeded.parent)
        return client.get(endpoint, params={"path": str(seeded.parent)})
    return _run


def _route_data_url(client, seeded, spy):
    _spy_render(spy)
    spy(_rt_files, "_fs_read_bytes")
    return client.get("/api/fs/read-data-url", params={"path": str(seeded)})


def _route_default_cwd(client, seeded, spy):
    spy(_rt_files, "_fs_git_branch")
    return client.get("/api/fs/default-cwd")


def _route_system_stats(client, seeded, spy):
    psutil = pytest.importorskip("psutil")
    spy(psutil, "cpu_percent")
    return client.get("/api/system/stats")


_OFF_LOOP_ROUTES = {
    "delete": _route_delete, "read": _route_read, "list": _route_list("/api/files"),
    "fs-list": _route_list("/api/fs/list"), "fs-read-data-url": _route_data_url,
    "fs-default-cwd": _route_default_cwd, "system-stats": _route_system_stats,
}


@pytest.mark.parametrize("route", sorted(_OFF_LOOP_ROUTES))
def test_blocking_route_work_never_runs_on_the_event_loop(forced_files_client, monkeypatch, route):
    """An ``async def`` route runs ON the event loop that also serves /api/ws chat streaming and the PTY: a recursive
    delete, a multi-MB read, a directory scan, a git subprocess or psutil's 100 ms CPU sample there froze every other
    request for as long as it ran. The blocking call must happen on a worker thread (#120270; from #120271)."""
    client, root = forced_files_client
    seeded = _seed_file(client, root)
    seen = []

    def spy(owner, name, wanted=lambda *a, **k: True):
        original = getattr(owner, name)

        def wrapper(*args, **kwargs):
            if wanted(*args, **kwargs):
                seen.append(_on_event_loop())
            return original(*args, **kwargs)

        monkeypatch.setattr(owner, name, wrapper)

    response = _OFF_LOOP_ROUTES[route](client, seeded, spy)
    assert response.status_code == 200, response.text
    assert seen and not any(seen), seen



def _refused_writes(client, target):
    """Status codes of upload and upload-stream overwriting *target*."""
    upload = client.post("/api/files/upload", json={
        "path": str(target), "data_url": "data:text/plain;base64,RVZJTD0x", "overwrite": True,
    })
    stream = client.post(
        "/api/files/upload-stream",
        files={"file": ("x", b"EVIL=1", "text/plain")},
        data={"path": str(target), "overwrite": "true"},
    )
    return upload.status_code, stream.status_code


def test_managed_writes_refuse_sensitive_paths(forced_files_client):
    """#85387: upload, upload-stream, mkdir and delete refuse the same credential
    files the read side hides, so an operator who points the managed root at
    HERMES_HOME cannot have .env / config.yaml overwritten or removed through it."""
    client, root = forced_files_client
    root.mkdir(parents=True, exist_ok=True)
    env_file = root / ".env"
    env_file.write_text("SECRET=1")
    config = root / "config.yaml"
    config.write_text("model: safe\n")

    for target in (env_file, config, root / "mcp-tokens" / "github.json"):
        assert _refused_writes(client, target) == (403, 403), target
    assert client.post("/api/files/mkdir", json={"path": str(root / "pairing")}).status_code == 403
    deleted = client.request("DELETE", "/api/files", json={"path": str(env_file), "recursive": False})
    assert deleted.status_code == 403

    assert env_file.read_text() == "SECRET=1"
    assert config.read_text() == "model: safe\n"
    assert sorted(p.name for p in root.iterdir()) == [".env", "config.yaml"]

    plain = _seed_file(client, root, "plain.txt")
    assert client.request("DELETE", "/api/files", json={"path": str(plain)}).status_code == 200


def test_recursive_delete_finds_a_store_whose_folded_path_opens_no_file(local_files_client, monkeypatch):
    """macOS and Windows compare credential locations case-folded; the folded text names no file on a
    case-sensitive volume, so a store must not count as absent because that text does not open."""
    from agent import file_safety
    from hermes_cli.web_routers import managed_delete

    client, home = local_files_client
    user_home = home / "Users" / "Me"
    monkeypatch.setenv("HOME", str(user_home))
    for module in (file_safety, managed_delete, _rt_files):
        monkeypatch.setattr(module, "deny_key", lambda path: str(path).casefold())
    hosts = user_home / ".config" / "gh" / "hosts.yml"
    hosts.parent.mkdir(parents=True)
    hosts.write_text("x")
    assert _delete_tree(client, user_home / ".config") == 403
    assert hosts.is_file()


def _delete_tree(client, path):
    return client.request("DELETE", "/api/files", json={"path": str(path), "recursive": True}).status_code


@pytest.mark.parametrize("client_fixture", ["local_files_client", "forced_files_client"])
def test_recursive_delete_refuses_a_folder_that_holds_a_home_or_credential_store(client_fixture, request, monkeypatch):
    """#116866: a direct delete of ~/.ssh or a Hermes .env is refused, so deleting the folder
    above it is refused too. Any other folder, a project with its own .env included, still deletes."""
    client, root = request.getfixturevalue(client_fixture)
    user_home = root / "users" / "me"
    hermes = root / "state" / "hermes"
    monkeypatch.setenv("HOME", str(user_home))
    monkeypatch.setenv("HERMES_HOME", str(hermes))
    kept = [user_home / "notes.txt", user_home / ".config" / "gh" / "hosts.yml",
            hermes / "platforms" / "pairing" / "p.json", hermes / "auth" / "google_oauth.json",
            hermes / "profiles" / "work" / "SOUL.md"]
    project = root / "code" / "app"
    leftover = hermes / "profiles" / "leftover"
    for file in (*kept, project / ".env", project / "config.yaml", leftover / "logs" / "a.log"):
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("x")
        if file.name == "notes.txt":  # no credential store in the home folder yet
            assert _delete_tree(client, user_home) == 403

    for folder in (user_home, user_home.parent, user_home / ".config", hermes / "platforms", hermes / "auth",
                   hermes / "profiles" / "work", hermes / "profiles", hermes, hermes.parent):
        assert _delete_tree(client, folder) == 403, folder
    not_empty = client.request("DELETE", "/api/files", json={"path": str(hermes / "auth")})
    assert not_empty.status_code == 409
    assert all(file.is_file() for file in kept)

    for folder in (project, leftover):
        assert _delete_tree(client, folder) == 200, folder
        assert not folder.exists()


def test_managed_writes_refuse_a_database_this_process_has_open(forced_files_client):
    """Replacing or deleting a live database loses every later write of the open connection:
    409 as for reads, on the file, its WAL or journal and a folder above it, until the connection closes."""
    from hermes_cli.sqlite_safe_read import connect_tracked

    client, root = forced_files_client
    db = root / "app" / "data" / "live.db"
    db.parent.mkdir(parents=True)
    conn = connect_tracked(str(db))
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE t (a)")
        conn.commit()
        inode = db.stat().st_ino
        for path in (db, db.with_name("live.db-wal")):
            assert _refused_writes(client, path) == (409, 409), path
            assert _delete_tree(client, path) == 409, path
        assert _delete_tree(client, root / "app") == 409
        assert not list(db.parent.glob(".*.upload"))
        assert db.stat().st_ino == inode
        _seed_file(client, root, "app-2/plain.txt")
        assert _delete_tree(client, root / "app-2") == 200
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute("INSERT INTO t VALUES (1)")  # an open write transaction keeps its journal on disk
        journal = db.with_name("live.db-journal")
        assert journal.is_file()
        assert _refused_writes(client, journal) == (409, 409)
        assert _delete_tree(client, journal) == 409
        conn.rollback()
    finally:
        conn.close()
    assert _refused_writes(client, db) == (200, 200)
    assert _delete_tree(client, root / "app") == 200


def _assert_open_database_kept_under_another_case(client, root):
    """One spelling of the folder is open, the requests use the other; both ways round."""
    from hermes_cli.sqlite_safe_read import connect_tracked

    for opened, typed in (("App", "app"), ("app", "App")):
        (root / opened).mkdir(parents=True, exist_ok=True)
        target = root / typed / "live.db"
        with contextlib.closing(connect_tracked(str(root / opened / "live.db"))) as conn:
            conn.execute("CREATE TABLE t (a)")
            conn.commit()
            target.parent.mkdir(exist_ok=True)
            target.touch()
            assert _refused_writes(client, target) == (409, 409)
            assert _delete_tree(client, target) == 409
            assert _delete_tree(client, target.parent) == 409
            assert target.is_file()
        (root / "app-2").mkdir(exist_ok=True)
        with contextlib.closing(connect_tracked(str(root / "app-2" / "live.db"))):  # not inside app
            assert _delete_tree(client, target.parent) == 200
        shutil.rmtree(root / opened, ignore_errors=True)  # still there where the two spellings are two folders


@pytest.mark.platforms("macos")
def test_managed_writes_find_an_open_database_under_another_letter_case(forced_files_client):
    """The default macOS volume opens the same file for either spelling."""
    _assert_open_database_kept_under_another_case(*forced_files_client)


@pytest.mark.platforms("linux")
def test_open_database_checks_fold_case_only_where_the_filesystem_does(forced_files_client, monkeypatch):
    """On Linux ``app`` and ``App`` are two folders, so an open database in one leaves the other alone."""
    from hermes_cli import sqlite_safe_read

    client, root = forced_files_client
    (root / "App").mkdir(parents=True)
    with contextlib.closing(sqlite_safe_read.connect_tracked(str(root / "App" / "live.db"))):
        other = _seed_file(client, root, "app/live.db")
        assert _refused_writes(client, other) == (200, 200)
        assert _delete_tree(client, other) == 200
        assert _delete_tree(client, root / "app") == 200
    monkeypatch.setattr(sqlite_safe_read, "_fold", str.casefold)
    _assert_open_database_kept_under_another_case(client, root)


@pytest.mark.require_symlinks
@pytest.mark.parametrize("link, real, folder", [
    ("users/me/.config/gh", "dotfiles/gh", "users/me/.config"),
    ("users/me/.config/gh", "hops/gh", "hops"),  # hops/gh is itself a link to dotfiles/gh
    ("users/me/.config/gh", "hops-relative/gh", "hops-relative"),
    ("srv/state/hermes/profiles/work", "disk/work", "srv/state/hermes/profiles"),
    ("srv/state/hermes/auth/google_oauth.json", "disk/oauth.json", "srv/state/hermes/auth"),
    ("srv/state/hermes/platforms/pairing", "disk/pairing", "srv/state/hermes/platforms"),
    ("srv/state/hermes", "disk/hermes", "srv/state"),
    ("srv/state", "disk/state", "srv"),  # a link above the Hermes home
    ("users/me", "disk/me", "users"),
])
def test_recursive_delete_refuses_a_folder_that_holds_a_link_to_a_home_or_store(
        local_files_client, monkeypatch, link, real, folder):
    """The data behind the link would survive, but gh loses its login and the profile its place."""
    client, base = local_files_client
    view, outside = base / "view", base / "outside"
    monkeypatch.setenv("HOME", str(view / "users" / "me"))
    monkeypatch.setenv("HERMES_HOME", str(view / "srv" / "state" / "hermes"))
    link, real = view / link, outside / real
    for parent in (link.parent, real.parent):
        parent.mkdir(parents=True, exist_ok=True)
    if real.suffix:
        real.write_text("x")
    elif folder.startswith("hops"):
        (outside / "dotfiles" / "gh").mkdir(parents=True)
        real.symlink_to(Path("..") / "dotfiles" / "gh")
    else:
        real.mkdir()
        (real / "SOUL.md").write_text("x")
    link.symlink_to(os.path.relpath(real, link.parent) if "relative" in folder else real)

    target = (outside if folder.startswith("hops") else view) / folder
    assert _delete_tree(client, target) == 403
    assert link.is_symlink() and link.exists()


@pytest.mark.require_symlinks
def test_recursive_delete_refuses_a_linked_store_of_the_real_home(local_files_client, monkeypatch):
    """A process whose HOME is the profile home still guards the account's own home."""
    client, base = local_files_client
    hermes, me = base / "srv" / "hermes", base / "users" / "me"
    monkeypatch.setenv("HERMES_HOME", str(hermes))
    monkeypatch.setenv("HOME", str(hermes / "home"))
    monkeypatch.setenv("HERMES_REAL_HOME", str(me))
    for folder in (hermes / "home", me / ".config", base / "dotfiles" / "gh"):
        folder.mkdir(parents=True)
    (me / ".config" / "gh").symlink_to(base / "dotfiles" / "gh")
    assert _delete_tree(client, me / ".config") == 403
    assert (me / ".config" / "gh").is_symlink()


@pytest.mark.require_symlinks
def test_recursive_delete_takes_links_that_lead_to_no_home_or_store(local_files_client, monkeypatch):
    client, base = local_files_client
    hermes, outside = base / "state" / "hermes", base / "outside"
    monkeypatch.setenv("HOME", str(base / "me"))
    monkeypatch.setenv("HERMES_HOME", str(hermes))
    outside.mkdir()
    (outside / ".env").write_text("x")
    (outside / "logs").mkdir()
    (base / "me").mkdir()
    (base / "me" / ".ssh").symlink_to(base / "me" / ".ssh")  # every delete below meets this loop
    for link, real in ((hermes / "profiles" / "leftover", outside / "logs"),
                       (base / "code" / "app" / ".env", outside / ".env"),
                       (base / "me" / ".config" / "gh", outside / "gone")):
        link.parent.mkdir(parents=True)
        link.symlink_to(real)
        assert _delete_tree(client, link.parent) == 200, link
        assert not link.parent.exists()
    assert (outside / ".env").is_file() and (outside / "logs").is_dir()


@pytest.mark.require_symlinks
def test_managed_writes_refuse_sensitive_paths_through_symlinks(forced_files_client):
    """A link in either direction is refused: an ordinary name pointing at a credential file,
    and a credential name that is itself a link to an ordinary-looking backing file."""
    client, root = forced_files_client
    root.mkdir(parents=True, exist_ok=True)
    secret = root / "auth.json"
    secret.write_text("SECRET=1")
    alias = root / "notes.txt"
    alias.symlink_to(secret)
    store = root / "settings-store"
    store.write_text("model: safe\n")
    config = root / "config.yaml"
    config.symlink_to(store)

    for target in (alias, config, "config.yaml", "config.yaml ", f"{config} "):
        assert _refused_writes(client, target) == (403, 403), repr(target)
        deleted = client.request("DELETE", "/api/files", json={"path": str(target), "recursive": False})
        assert deleted.status_code == 403, repr(target)

    dangling = root / "draft.txt"
    dangling.symlink_to(root / ".env")  # .env is missing: the resolver keeps the link as target
    assert _refused_writes(client, dangling) == (403, 403)
    assert not (root / ".env").exists()

    assert secret.read_text() == "SECRET=1"
    assert store.read_text() == "model: safe\n"
    assert alias.is_symlink() and config.is_symlink()


@pytest.mark.require_symlinks
def test_managed_writes_refuse_a_credential_name_mid_link_chain(forced_files_client):
    """``alias.txt -> config.yaml -> settings-store``: neither the name sent nor the final target is a
    credential name, but the write lands on what config.yaml points at, so the hop is checked too."""
    client, root = forced_files_client
    root.mkdir(parents=True, exist_ok=True)
    store = root / "settings-store"
    store.write_text("model: safe\n")
    (root / "config.yaml").symlink_to(store)
    alias = root / "alias.txt"
    alias.symlink_to("config.yaml")  # relative hop, resolved against the link's own directory

    for target in (alias, "alias.txt"):
        assert _refused_writes(client, target) == (403, 403), repr(target)
        deleted = client.request("DELETE", "/api/files", json={"path": str(target), "recursive": False})
        assert deleted.status_code == 403, repr(target)

    assert store.read_text() == "model: safe\n"
    assert alias.is_symlink()

    plain = root / "plain-alias.txt"  # an ordinary chain is still writable
    plain.symlink_to(store)
    assert _refused_writes(client, plain) == (200, 200)


@pytest.mark.require_symlinks
def test_managed_writes_refuse_a_credential_dir_behind_a_symlinked_parent(forced_files_client):
    """``alias2.txt -> d/srv.json`` with ``d -> mcp-tokens``: the hop's raw text names ``d``, not the
    credential dir, so each hop is also checked with its parent directory canonicalized."""
    client, root = forced_files_client
    root.mkdir(parents=True, exist_ok=True)
    store = root / "token-store"
    store.write_text("TOKEN=1\n")
    (root / "mcp-tokens").mkdir()
    (root / "mcp-tokens" / "srv.json").symlink_to("../token-store")
    (root / "d").symlink_to("mcp-tokens", target_is_directory=True)
    alias = root / "alias2.txt"
    alias.symlink_to("d/srv.json")

    for target in (alias, "alias2.txt", root / "d" / "srv.json", "d/srv.json"):
        assert _refused_writes(client, target) == (403, 403), repr(target)
        deleted = client.request("DELETE", "/api/files", json={"path": str(target), "recursive": False})
        assert deleted.status_code == 403, repr(target)
    assert store.read_text() == "TOKEN=1\n"


@pytest.mark.require_symlinks
def test_managed_writes_refuse_a_link_chain_past_the_hop_bound(forced_files_client):
    """A chain longer than the 40-hop bound cannot be fully checked, so it is refused; 41 links pins
    the bound itself, not just "somewhere past 40"."""
    client, root = forced_files_client
    root.mkdir(parents=True, exist_ok=True)
    store = root / "plain-store"
    store.write_text("safe\n")
    previous = store
    for i in range(41):
        link = root / f"hop{i}.txt"
        link.symlink_to(previous.name)
        previous = link

    assert _refused_writes(client, previous) == (403, 403)
    assert store.read_text() == "safe\n"


@pytest.mark.require_symlinks
def test_managed_writes_allow_a_plain_chain_of_exactly_the_hop_bound(forced_files_client):
    """A chain of exactly 40 links (the kernel's limit) is fully walked, so a plain target stays writable."""
    client, root = forced_files_client
    root.mkdir(parents=True, exist_ok=True)
    store = root / "plain-store"
    store.write_text("safe\n")
    previous = store
    for i in range(40):
        link = root / f"hop{i}.txt"
        link.symlink_to(previous.name)
        previous = link

    assert _refused_writes(client, previous) == (200, 200)


@pytest.mark.require_symlinks
def test_managed_writes_refuse_a_dangling_symlink_whose_target_is_outside_the_root(forced_files_client, tmp_path):
    """A dangling link does not exist, so containment must use the path a write would publish."""
    client, root = forced_files_client
    root.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside-secret.txt"
    link = root / "draft.txt"
    link.symlink_to(outside)

    assert _refused_writes(client, link) == (403, 403)
    assert not outside.exists()
    assert link.is_symlink()

    saved = client.post("/api/fs/write-text", json={"path": str(link), "content": "EVIL"})
    assert saved.status_code == 403
    assert not outside.exists()
    assert link.is_symlink()

    inside = root / "created.txt"
    alias = root / "alias.txt"
    alias.symlink_to(inside)
    created = client.post("/api/files/upload", json={
        "path": str(alias), "data_url": "data:text/plain;base64,aGVsbG8=", "overwrite": True,
    })
    assert created.status_code == 200
    assert inside.read_text() == "hello"
    assert alias.is_symlink()


@contextlib.contextmanager
def _without_files_router():
    from hermes_cli import web_routers

    saved_mod = sys.modules.pop("hermes_cli.web_routers.files", None)
    had_attr = hasattr(web_routers, "files")
    saved_attr = getattr(web_routers, "files", None)
    if had_attr:
        del web_routers.files
    try:
        yield
    finally:
        if saved_mod is not None:
            sys.modules["hermes_cli.web_routers.files"] = saved_mod
        else:
            sys.modules.pop("hermes_cli.web_routers.files", None)
        if had_attr:
            web_routers.files = saved_attr
        elif hasattr(web_routers, "files"):
            del web_routers.files


def test_files_router_loads_and_guards_migration_stores_against_n1_file_safety(tmp_path, monkeypatch):
    import agent
    import agent.file_safety as real_file_safety

    home = tmp_path / ".hermes"
    (home / "backend_migration").mkdir(parents=True)
    backup = home / "backend_migration" / "config.yaml"
    backup.write_text("backup\n", encoding="utf-8")
    record = home / "backend_migration.json"
    record.write_text('{"state": "done"}\n', encoding="utf-8")

    project = tmp_path / "work" / "project"
    (project / "backend_migration").mkdir(parents=True)
    readme = project / "backend_migration" / "README.md"
    readme.write_text("# docs\n", encoding="utf-8")

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))

    legacy_safety = ModuleType("agent.file_safety")
    for attr, val in vars(real_file_safety).items():
        if attr != "hermes_credential_homes":
            setattr(legacy_safety, attr, val)
    monkeypatch.setitem(sys.modules, "agent.file_safety", legacy_safety)
    monkeypatch.setattr(agent, "file_safety", legacy_safety, raising=False)

    with _without_files_router():
        files_mod = importlib.import_module("hermes_cli.web_routers.files")
        assert files_mod._is_local_sensitive_path(backup) is True
        assert files_mod._is_local_sensitive_path(record) is True
        assert files_mod._is_local_sensitive_path(readme) is False


def test_a_listing_checks_every_store_when_file_safety_was_loaded_before_an_update(tmp_path, monkeypatch):
    """A gateway updated in place mounts the new router on the ``agent.file_safety`` it loaded at boot."""
    import agent
    import agent.file_safety as real_file_safety

    home = tmp_path / ".hermes"
    (home / "backend_migration").mkdir(parents=True)
    (home / "notes.txt").write_text("x", encoding="utf-8")
    keys = tmp_path / "keys"
    keys.mkdir()
    (keys / "id").write_text("x", encoding="utf-8")
    (tmp_path / ".ssh").symlink_to(keys)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(home))

    booted = ModuleType("agent.file_safety")
    vars(booted).update({k: v for k, v in vars(real_file_safety).items() if k != "stores_near"})
    monkeypatch.setitem(sys.modules, "agent.file_safety", booted)
    monkeypatch.setattr(agent, "file_safety", booted)

    with _without_files_router():
        router = importlib.import_module("hermes_cli.web_routers.files")
        assert [e["name"] for e in router._fs_list_entries(home)] == ["notes.txt"]
        assert router._fs_list_entries(keys) == []


def test_files_router_does_not_swallow_missing_file_safety_module(monkeypatch):
    monkeypatch.setitem(sys.modules, "agent.file_safety", None)
    with _without_files_router(), pytest.raises(ModuleNotFoundError):
        importlib.import_module("hermes_cli.web_routers.files")


@pytest.mark.parametrize(("size", "expected"), [((300, 200), (300, 200)), ((4000, 3000), (2048, 1536))])
def test_a_pasted_heic_photo_is_stored_as_png(size, expected):
    """An iPhone photo pasted on macOS arrives as HEIC bytes behind an ``image/png`` data URL; it is
    transcoded to PNG instead of 400 "Unsupported image type", and only camera-sized shots shrink."""
    pillow_heif = pytest.importorskip("pillow_heif")
    from io import BytesIO

    from PIL import Image

    from hermes_cli.web_models import ChatImageUpload

    pillow_heif.register_heif_opener()
    heic = BytesIO()
    Image.new("RGB", size, (120, 90, 40)).save(heic, format="HEIF")
    data_url = "data:image/png;base64," + base64.b64encode(heic.getvalue()).decode()

    data, mime, ext = _rt_chat_image_decode._decode_chat_image_upload(ChatImageUpload(data_url=data_url))

    assert (mime, ext, data[:8]) == ("image/png", ".png", b"\x89PNG\r\n\x1a\n")
    with Image.open(BytesIO(data)) as image:
        assert image.size == expected


def test_a_heic_paste_over_the_pixel_cap_is_refused_before_decoding(monkeypatch):
    pillow_heif = pytest.importorskip("pillow_heif")
    from io import BytesIO

    from fastapi import HTTPException
    from PIL import Image

    from hermes_cli.web_models import ChatImageUpload

    pillow_heif.register_heif_opener()
    heic = BytesIO()
    Image.new("RGB", (64, 64)).save(heic, format="HEIF")
    monkeypatch.setattr(_rt_chat_image_decode, "_HEIF_MAX_DECODE_PIXELS", 64 * 64 - 1)
    load_calls = []
    monkeypatch.setattr(pillow_heif.HeifImageFile, "load", lambda self: load_calls.append(self.size))
    monkeypatch.setattr(Image.Image, "load", lambda self: load_calls.append(self.size))
    data_url = "data:image/png;base64," + base64.b64encode(heic.getvalue()).decode()

    with pytest.raises(HTTPException) as refused:
        _rt_chat_image_decode._decode_chat_image_upload(ChatImageUpload(data_url=data_url))
    assert refused.value.status_code == 400
    assert load_calls == []

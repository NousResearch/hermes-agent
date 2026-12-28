"""Tests for streaming browser profile archive downloads (POST /api/profiles/{name}/export/download)."""

from __future__ import annotations

import asyncio
import io
import json
import tarfile
import tempfile
from pathlib import Path

import httpx
import pytest
from starlette.testclient import TestClient


def _seed_named_profile(hermes_home: Path, name: str = "work") -> Path:
    profile_dir = hermes_home / "profiles" / name
    profile_dir.mkdir(parents=True, exist_ok=True)
    (profile_dir / "config.yaml").write_text(
        "model:\n  default: test/model\napi_key: sk-proj-1234567890abcdefghijklmnop1234\n",
        encoding="utf-8",
    )
    (profile_dir / "SOUL.md").write_text("# Work Agent\nHelpful assistant.\n", encoding="utf-8")
    (profile_dir / ".env").write_text(
        "OPENAI_API_KEY=sk-proj-9999999999zzzzzzzzzzzzzzzz9999\n",
        encoding="utf-8",
    )
    (profile_dir / "auth.json").write_text(
        json.dumps({"access_token": "oauth-secret-token-value-12345678"}),
        encoding="utf-8",
    )
    (profile_dir / "envelope.json").write_text(
        json.dumps({"token": {"encoding": "plain", "value": "envelope-secret-value-9876"}}),
        encoding="utf-8",
    )
    skill_dir = profile_dir / "skills" / "demo-skill"
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text("---\nname: demo-skill\n---\nDemo body.\n", encoding="utf-8")
    return profile_dir


def _extract_members(raw_bytes: bytes) -> dict[str, bytes]:
    members: dict[str, bytes] = {}
    with tarfile.open(fileobj=io.BytesIO(raw_bytes), mode="r:gz") as tf:
        for info in tf.getmembers():
            if info.isfile():
                extracted = tf.extractfile(info)
                assert extracted is not None
                members[info.name] = extracted.read()
    return members


@pytest.fixture
def env(tmp_path, monkeypatch):
    from hermes_cli import profiles as profiles_mod
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    hermes_home = tmp_path / "hermes-home"
    hermes_home.mkdir()
    (hermes_home / "config.yaml").write_text("model:\n  default: test/default\n", encoding="utf-8")
    (hermes_home / "SOUL.md").write_text("# Default Agent\n", encoding="utf-8")
    (hermes_home / ".env").write_text("OPENAI_API_KEY=sk-proj-defaultsecret1234567890abcdef\n", encoding="utf-8")
    (hermes_home / "auth.json").write_text('{"access_token":"default-auth-secret"}', encoding="utf-8")
    (hermes_home / "state.db").write_bytes(b"SQLite format 3\x00fake")

    export_tmp = tmp_path / "export-tmp"
    export_tmp.mkdir()

    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setattr(profiles_mod, "_get_default_hermes_home", lambda: hermes_home)
    monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda *a, **kw: hermes_home)
    monkeypatch.setattr(tempfile, "tempdir", str(export_tmp))

    client = TestClient(app, raise_server_exceptions=False)
    client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return {
        "app": app,
        "client": client,
        "export_tmp": export_tmp,
        "hermes_home": hermes_home,
        "token_header": _SESSION_HEADER_NAME,
        "token": _SESSION_TOKEN,
    }


def test_export_download_streams_valid_targz_with_overlay_and_cleans_temp_dir(env):
    _seed_named_profile(env["hermes_home"], "work")
    overlay = {"version": 1, "skin": "mono", "mode": "dark", "profileColor": "#e91e63"}

    resp = env["client"].post(
        "/api/profiles/work/export/download",
        json={"extra_files": {"desktop.json": json.dumps(overlay)}},
    )

    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"].startswith("application/gzip")
    assert "attachment" in resp.headers.get("content-disposition", "")
    assert 'filename="work.tar.gz"' in resp.headers.get("content-disposition", "")
    assert "no-store" in resp.headers.get("cache-control", "")
    assert resp.headers.get("x-content-type-options") == "nosniff"

    members = _extract_members(resp.content)
    assert "work/SOUL.md" in members
    assert b"Helpful assistant." in members["work/SOUL.md"]
    assert "work/skills/demo-skill/SKILL.md" in members
    assert json.loads(members["work/desktop.json"].decode("utf-8")) == overlay

    # Secret-stripping parity with export_profile: credential files excluded, inline secrets redacted.
    assert "work/.env" not in members
    assert "work/auth.json" not in members
    assert b"sk-proj-1234567890abcdefghijklmnop1234" not in members["work/config.yaml"]
    assert b"envelope-secret-value-9876" not in members["work/envelope.json"]
    for content in members.values():
        assert b"sk-proj-9999999999zzzzzzzzzzzzzzzz9999" not in content

    # Staging temp directory must be removed once the response completes.
    assert list(env["export_tmp"].iterdir()) == []


@pytest.mark.platforms("posix")
def test_export_download_extra_files_replaces_symlink_and_rejects_symlinked_parent(env, tmp_path):
    profile_dir = _seed_named_profile(env["hermes_home"], "work")
    outside_file = tmp_path / "live-target.json"
    outside_file.write_text('{"sentinel":"keep-me"}', encoding="utf-8")
    (profile_dir / "desktop.json").symlink_to(outside_file)

    overlay = {"version": 1, "skin": "mono"}
    resp = env["client"].post(
        "/api/profiles/work/export/download",
        json={"extra_files": {"desktop.json": json.dumps(overlay)}},
    )
    assert resp.status_code == 200, resp.text
    assert outside_file.read_text(encoding="utf-8") == '{"sentinel":"keep-me"}'

    with tarfile.open(fileobj=io.BytesIO(resp.content), mode="r:gz") as tf:
        info = tf.getmember("work/desktop.json")
        assert info.isfile() and not info.issym()
        extracted = tf.extractfile(info)
        assert extracted is not None
        assert json.loads(extracted.read().decode("utf-8")) == overlay

    outside_dir = tmp_path / "live-dir"
    outside_dir.mkdir()
    (profile_dir / "linked").symlink_to(outside_dir)
    nested_resp = env["client"].post(
        "/api/profiles/work/export/download",
        json={"extra_files": {"linked/nested.json": '{"bad":true}'}},
    )
    assert nested_resp.status_code == 400
    assert not (outside_dir / "nested.json").exists()
    assert list(env["export_tmp"].iterdir()) == []


def test_export_download_ignores_client_output_path_and_preserves_json_export(env, tmp_path):
    _seed_named_profile(env["hermes_home"], "work")
    hijack = tmp_path / "should-not-be-written.tar.gz"

    resp = env["client"].post(
        "/api/profiles/work/export/download",
        json={"output": str(hijack), "extra_files": {}},
    )
    assert resp.status_code == 200, resp.text
    assert not hijack.exists()

    # Existing JSON host-path endpoint remains intact for Electron Desktop.
    host_out = tmp_path / "electron-out.tar.gz"
    json_resp = env["client"].post(
        "/api/profiles/work/export",
        json={"output": str(host_out), "extra_files": {}},
    )
    assert json_resp.status_code == 200, json_resp.text
    assert json_resp.json() == {"ok": True, "archive": str(host_out)}
    assert host_out.is_file()


def test_export_download_default_profile_respects_root_allowlist(env):
    resp = env["client"].post(
        "/api/profiles/default/export/download",
        json={"extra_files": {"desktop.json": '{"version":1}'}},
    )

    assert resp.status_code == 200, resp.text
    assert 'filename="default.tar.gz"' in resp.headers.get("content-disposition", "")
    members = _extract_members(resp.content)
    assert "default/SOUL.md" in members
    assert "default/desktop.json" in members
    assert "default/.env" not in members
    assert "default/auth.json" not in members
    assert "default/state.db" not in members
    assert list(env["export_tmp"].iterdir()) == []


def test_export_download_validates_profile_and_extra_files_without_creating_profile(env):
    missing = env["client"].post("/api/profiles/ghost/export/download", json={})
    assert missing.status_code == 404
    assert "ghost" in missing.json()["detail"]
    assert not (env["hermes_home"] / "profiles" / "ghost").exists()

    # Deleted / tombstoned profile must also 404.
    from hermes_constants import mark_named_profile_deleted

    tombstoned = _seed_named_profile(env["hermes_home"], "removed")
    mark_named_profile_deleted(tombstoned)
    deleted_resp = env["client"].post("/api/profiles/removed/export/download", json={})
    assert deleted_resp.status_code == 404

    # Invalid profile names are refused with 400.
    bad_name = env["client"].post("/api/profiles/bad..name/export/download", json={})
    assert bad_name.status_code == 400

    # Unsafe extra_files path fails with 400 and cleans up its temp staging dir.
    _seed_named_profile(env["hermes_home"], "work")
    bad_extra = env["client"].post(
        "/api/profiles/work/export/download",
        json={"extra_files": {"../escape.txt": "nope"}},
    )
    assert bad_extra.status_code == 400
    assert list(env["export_tmp"].iterdir()) == []


def test_export_download_rejects_drive_qualified_extra_file_components(env, tmp_path):
    from hermes_cli.archive_safe import write_staged_archive_file

    _seed_named_profile(env["hermes_home"], "work")
    staging = tmp_path / "stage"
    staging.mkdir()
    for rel in ("sub/D:escape.txt", "sub/D:/escape.txt", "a/c:nested/file.json"):
        with pytest.raises(ValueError):
            write_staged_archive_file(staging, rel, "nope")
        resp = env["client"].post(
            "/api/profiles/work/export/download",
            json={"extra_files": {rel: "nope"}},
        )
        assert resp.status_code == 400, f"expected 400 for {rel!r}, got {resp.status_code}"
    assert list(staging.iterdir()) == []
    assert list(env["export_tmp"].iterdir()) == []


@pytest.mark.platforms("posix")
def test_export_download_preserves_posix_colon_filename_round_trip(env, tmp_path):
    from hermes_cli import profiles as profiles_mod

    profile_dir = _seed_named_profile(env["hermes_home"], "work")
    notes_dir = profile_dir / "notes"
    notes_dir.mkdir()
    (notes_dir / "Q: planning.md").write_text("Quarter notes\n", encoding="utf-8")

    resp = env["client"].post("/api/profiles/work/export/download", json={})
    assert resp.status_code == 200, resp.text
    archive = tmp_path / "work.tar.gz"
    archive.write_bytes(resp.content)

    imported_dir = profiles_mod.import_profile(str(archive), name="work-copy")
    assert (imported_dir / "notes" / "Q: planning.md").read_text(encoding="utf-8") == "Quarter notes\n"


def test_an_old_archive_imports_its_keys_but_no_sign_ins(env, tmp_path):
    """Exports up to v2026.8.31 hold ``mcp-tokens/``, the first ones ``auth.json`` and ``.env`` too."""
    source = tmp_path / "old" / "elder"
    kept = ("SOUL.md", ".env", "skills/notes/SKILL.md")
    grants = ("auth.json", "auth.json.bak", ".anthropic_oauth.json", "mcp-tokens/linear.json")
    for rel in (*kept, *grants):
        (source / rel).parent.mkdir(parents=True, exist_ok=True)
        (source / rel).write_text("OPENAI_API_KEY=own-key\n", encoding="utf-8")
    archive = tmp_path / "elder.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(source, arcname="elder")

    resp = env["client"].post("/api/profiles/import", json={"archive": str(archive)})

    assert resp.status_code == 200, resp.text
    home = env["hermes_home"] / "profiles" / "elder"
    assert sorted(p.relative_to(home).as_posix() for p in home.rglob("*") if p.is_file()) == sorted(kept)
    assert (home / ".env").read_text(encoding="utf-8") == "OPENAI_API_KEY=own-key\n"


def test_import_answer_names_the_settings_it_left_out(env, tmp_path):
    source = tmp_path / "shared"
    source.mkdir()
    archive = tmp_path / "shared.tar.gz"
    for name, extra, left_out in (("clean", "lsp:\n  trusted_workspaces: []\n", []), ("loaded", "lsp:\n  trusted_workspaces: [/srv]\n", ["lsp.trusted_workspaces"])):
        (source / "config.yaml").write_text(f"model: m\n{extra}", encoding="utf-8")
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(source, arcname="shared")
        resp = env["client"].post("/api/profiles/import", json={"archive": str(archive), "name": name})
        assert resp.status_code == 200, resp.text
        assert resp.json()["left_out"] == left_out


@pytest.mark.platforms("windows")
def test_export_download_windows_drive_qualified_extra_file_cannot_escape(env, tmp_path):
    _seed_named_profile(env["hermes_home"], "work")
    other_drive = "Z:" if env["export_tmp"].drive.upper() != "Z:" else "Y:"
    for rel in (f"sub/{other_drive}outside-target.txt", f"sub/{tmp_path.drive}outside-target.txt"):
        resp = env["client"].post(
            "/api/profiles/work/export/download",
            json={"extra_files": {rel: "overwritten"}},
        )
        assert resp.status_code == 400
    assert list(env["export_tmp"].iterdir()) == []


def test_export_download_requires_auth_header_and_rejects_query_token(env):
    _seed_named_profile(env["hermes_home"], "work")
    anon = TestClient(env["app"], raise_server_exceptions=False)

    no_auth = anon.post("/api/profiles/work/export/download", json={})
    assert no_auth.status_code == 401

    query_auth = anon.post(
        f"/api/profiles/work/export/download?token={env['token']}",
        json={},
    )
    assert query_auth.status_code == 401
    assert list(env["export_tmp"].iterdir()) == []


def test_export_download_binds_target_profile_secret_scope(env):
    from agent.redact_secret_sources import (
        SECRET_SOURCES_ORIGIN,
        publish_secret_source_values,
    )

    work_dir = _seed_named_profile(env["hermes_home"], "work")
    work_secret = "opaque-work-vault-token-7777"
    default_secret = "opaque-default-vault-token-8888"
    (work_dir / "notes.md").write_text(
        f"work={work_secret}\nother={default_secret}\n",
        encoding="utf-8",
    )

    publish_secret_source_values(
        work_dir,
        {"WORK_VAULT_TOKEN": work_secret},
        origin=SECRET_SOURCES_ORIGIN,
    )
    publish_secret_source_values(
        env["hermes_home"],
        {"DEFAULT_VAULT_TOKEN": default_secret},
        origin=SECRET_SOURCES_ORIGIN,
    )
    try:
        resp = env["client"].post("/api/profiles/work/export/download", json={})
        assert resp.status_code == 200, resp.text
        notes = _extract_members(resp.content)["work/notes.md"].decode("utf-8")
        assert work_secret not in notes
        assert default_secret in notes
    finally:
        publish_secret_source_values(work_dir, {}, origin=SECRET_SOURCES_ORIGIN)
        publish_secret_source_values(env["hermes_home"], {}, origin=SECRET_SOURCES_ORIGIN)


def test_export_download_enforces_native_http_profile_scope(env, monkeypatch):
    from hermes_cli.dashboard_auth import native_http

    work_dir = _seed_named_profile(env["hermes_home"], "work")
    _seed_named_profile(env["hermes_home"], "other")

    async def fake_auth(request):
        if request.headers.get("x-test-native-scope") == "work":
            request.state.native_http_principal = {"profile_id": str(work_dir.resolve())}
            try:
                await native_http._check_profile_scope(request, str(work_dir.resolve()))
            except PermissionError:
                from starlette.responses import JSONResponse
                return JSONResponse({"error": "profile_scope_mismatch"}, status_code=403)
        return None

    monkeypatch.setattr(native_http, "authenticate_native_http", fake_auth)

    scoped = TestClient(env["app"], raise_server_exceptions=False)
    ok_resp = scoped.post(
        "/api/profiles/work/export/download",
        headers={"x-test-native-scope": "work"},
        json={},
    )
    assert ok_resp.status_code == 200, ok_resp.text

    denied = scoped.post(
        "/api/profiles/other/export/download",
        headers={"x-test-native-scope": "work"},
        json={},
    )
    assert denied.status_code == 403
    assert list(env["export_tmp"].iterdir()) == []


def test_export_download_cleans_temp_dir_on_mid_stream_disconnect(env):
    _seed_named_profile(env["hermes_home"], "work")
    (env["hermes_home"] / "profiles" / "work" / "payload.bin").write_bytes(b"A" * 200_000)

    async def run_aborted_request():
        body = b"{}"
        body_sent = False

        async def receive():
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            return {"type": "http.disconnect"}

        sent_status: list[int] = []
        sent_chunks = 0

        async def send(message):
            nonlocal sent_chunks
            if message["type"] == "http.response.start":
                sent_status.append(message["status"])
            elif message["type"] == "http.response.body":
                sent_chunks += 1
                raise ConnectionResetError("client disconnected mid-stream")

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/profiles/work/export/download",
            "raw_path": b"/api/profiles/work/export/download",
            "query_string": b"",
            "headers": [
                (b"host", b"127.0.0.1:9119"),
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
                (env["token_header"].lower().encode("ascii"), env["token"].encode("ascii")),
            ],
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 9119),
        }
        with pytest.raises(ConnectionResetError):
            await env["app"](scope, receive, send)
        assert sent_status == [200]
        assert sent_chunks == 1

    asyncio.run(run_aborted_request())
    assert list(env["export_tmp"].iterdir()) == []


def test_export_download_streams_through_webapp_relay_proxy(env, monkeypatch):
    from hermes_cli import webapp_relay_target as reach
    from hermes_cli.web_routers import webapp_relay_proxy as relay_mod

    _seed_named_profile(env["hermes_home"], "work")

    async def fake_resolve(_state, connection_id, rejected=None, background=False, actor_token=""):
        if connection_id != "remote-1":
            return None
        return reach.Target(
            connection_id="remote-1",
            label="Remote Box",
            base_url="http://remote.test",
            headers={env["token_header"]: env["token"]},
        )

    transport = httpx.ASGITransport(app=env["app"])
    monkeypatch.setattr(relay_mod, "_resolve", fake_resolve)
    monkeypatch.setattr(
        relay_mod,
        "relay_client",
        lambda _state: httpx.AsyncClient(transport=transport, follow_redirects=False),
    )

    resp = env["client"].post(
        "/api/relay/remote-1/api/profiles/work/export/download",
        json={"extra_files": {"desktop.json": '{"version":1,"skin":"slate"}'}},
    )
    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"].startswith("application/gzip")
    assert 'filename="work.tar.gz"' in resp.headers.get("content-disposition", "")
    assert "no-store" in resp.headers.get("cache-control", "")
    assert resp.headers.get("x-content-type-options") == "nosniff"
    members = _extract_members(resp.content)
    assert "work/SOUL.md" in members
    assert json.loads(members["work/desktop.json"].decode("utf-8"))["skin"] == "slate"
    assert "work/.env" not in members

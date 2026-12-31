""""Add model file" keeps the file routes' limits: a file they refuse where it lies is still refused
once it is in the model library, and the model works all the same."""

from __future__ import annotations

import asyncio
import errno
import os

import pytest
from fastapi.testclient import TestClient

from hermes_cli import web_server
from hermes_cli.local_runtime import bootstrap, presets
from hermes_cli.local_runtime.gguf import read_gguf_header
from hermes_cli.web_routers import local_models
from tests.hermes_cli.test_local_sideload_companions import UNIFIED_128, _model, _projector

NAME = "Real-Q4_K_M.gguf"


@pytest.fixture
def client(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_DASHBOARD_FILES_ROOT", raising=False)
    monkeypatch.setattr("hermes_cli.local_runtime.binaries.installed_engine", lambda backend="auto": object())
    monkeypatch.setattr("hermes_cli.local_runtime.bootstrap.refresh_local_runtime", lambda: True)
    # The library sits in the Hermes home, which is the locked root where a test locks one.
    monkeypatch.setattr(bootstrap, "models_dir", lambda: home / "models")
    test_client = TestClient(web_server.app)
    test_client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    return test_client


def _add(client, path):
    return client.post("/api/local-models/sideload", json={"path": str(path)})


def _downloads(client, path):
    return {client.get(route, params={"path": str(path)}).status_code
            for route in ("/api/files/download", "/api/fs/download")}


def _no_link(*_args, **_kwargs):
    raise OSError(errno.EXDEV, "Invalid cross-device link")


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("other_volume", [False, True])
def test_model_outside_a_locked_root_is_usable_but_stays_refused(client, tmp_path, monkeypatch, other_volume):
    monkeypatch.setenv("HERMES_DASHBOARD_FILES_ROOT", str(tmp_path / ".hermes"))
    src = _model(tmp_path / "mount" / NAME, 64)
    projector = _projector(tmp_path / "mount" / "mmproj-Real-F16.gguf", 64)
    if other_volume:
        monkeypatch.setattr(os, "link", _no_link)
    assert _downloads(client, src) == {403}

    added = _add(client, src)

    assert added.status_code == 200 and added.json()["companions"] == ["mmproj"]
    entry = bootstrap.models_dir() / NAME
    assert _downloads(client, entry) == {403}
    # What the engine is launched with: the listed model, its header and its projector.
    assert bootstrap.staged_models() == [entry]
    assert read_gguf_header(entry).n_embd == 64
    ini = tmp_path / "presets.ini"
    presets.generate_presets(bootstrap.models_dir(), UNIFIED_128, ini)
    assert presets.read_preset_decisions(ini)[entry.stem].keys["mmproj"] == str(projector)
    # Removing it from Hermes leaves the original.
    assert client.delete(f"/api/local-models/models/{entry.stem}").status_code == 200
    assert not entry.is_symlink() and src.is_file()


@pytest.mark.platforms("posix")
def test_link_to_a_refused_file_stays_refused(client, tmp_path):
    env_file = tmp_path / ".hermes" / ".env"
    env_file.write_text("DEMO=placeholder\n", encoding="utf-8")
    alias = tmp_path / "alias.gguf"
    alias.symlink_to(env_file)
    assert _downloads(client, alias) == {403}

    assert _add(client, alias).status_code == 200

    entry = bootstrap.models_dir() / alias.name
    assert _downloads(client, entry) == {403}
    assert entry.readlink() == env_file.resolve()


def test_refused_file_is_not_copied_when_it_cannot_be_linked_by_name(client, tmp_path, monkeypatch):
    def no_symlink(*_args, **_kwargs):
        raise OSError(errno.EPERM, "A required privilege is not held by the client")

    monkeypatch.setenv("HERMES_DASHBOARD_FILES_ROOT", str(tmp_path / ".hermes"))
    monkeypatch.setattr(os, "symlink", no_symlink)
    src = _model(tmp_path / "mount" / NAME, 64)

    refused = _add(client, src)

    assert refused.status_code == 422
    assert NAME in refused.json()["detail"] and "symbolic link" in refused.json()["detail"]
    assert not (bootstrap.models_dir() / NAME).exists()


def test_model_the_file_routes_serve_is_still_hardlinked_or_copied(client, tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_DASHBOARD_FILES_ROOT", str(tmp_path / ".hermes"))
    inside = _model(tmp_path / ".hermes" / "downloads" / NAME, 64)
    assert _add(client, inside).status_code == 200
    entry = bootstrap.models_dir() / NAME
    assert entry.samefile(inside) and not entry.is_symlink()

    monkeypatch.setattr(os, "link", _no_link)
    monkeypatch.setattr(os, "symlink", _no_link)
    other = _model(tmp_path / ".hermes" / "downloads" / "Other-Q4_K_M.gguf", 64)
    assert _add(client, other).status_code == 200
    copied = bootstrap.models_dir() / other.name
    assert copied.read_bytes() == other.read_bytes() and not copied.samefile(other)


def test_model_in_a_second_named_folder_is_served_like_one_in_the_first(client, tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_DASHBOARD_FILES_ROOT", os.pathsep.join([str(tmp_path / ".hermes"), str(tmp_path / "mount")]))
    src = _model(tmp_path / "mount" / NAME, 64)
    assert _add(client, src).status_code == 200
    entry = bootstrap.models_dir() / NAME
    assert entry.samefile(src) and not entry.is_symlink()
    assert _downloads(client, entry) == {200}


@pytest.mark.platforms("posix")
def test_model_outside_a_locked_root_does_not_hide_the_rest_of_the_library(client, tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_DASHBOARD_FILES_ROOT", str(tmp_path / ".hermes"))
    inside = _model(tmp_path / ".hermes" / "downloads" / "Other-Q4_K_M.gguf", 64)
    for src in (inside, _model(tmp_path / "mount" / NAME, 64)):
        assert _add(client, src).status_code == 200

    listing = client.get("/api/files", params={"path": str(bootstrap.models_dir())})

    assert listing.status_code == 200
    assert [e["name"] for e in listing.json()["entries"]] == [inside.name]
    assert _downloads(client, bootstrap.models_dir() / NAME) == {403}


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("folder", [".hermes/downloads", "other-mount"])
def test_adding_a_model_replaces_the_stale_link_of_a_removed_one(client, tmp_path, monkeypatch, folder):
    monkeypatch.setenv("HERMES_DASHBOARD_FILES_ROOT", str(tmp_path / ".hermes"))
    removed = _model(tmp_path / "mount" / NAME, 64)
    assert _add(client, removed).status_code == 200
    removed.unlink()
    src = _model(tmp_path / folder / NAME, 32)

    added = _add(client, src)

    assert added.status_code == 200 and "already_present" not in added.json()
    assert (bootstrap.models_dir() / NAME).samefile(src)
    assert not removed.exists()  # nothing was written through the old link


def test_two_adds_of_one_model_at_once_both_succeed(client, tmp_path, monkeypatch):
    async def yield_then_run(func, *args):
        await asyncio.sleep(0)  # the other request runs here
        return func(*args)

    monkeypatch.setattr(local_models, "run_in_threadpool", yield_then_run)
    body = local_models.SideloadBody(path=str(_model(tmp_path / "downloads" / NAME, 64)))

    async def add_twice():
        return await asyncio.gather(*(local_models.local_models_sideload(body) for _ in range(2)))

    answers = asyncio.run(add_twice())

    assert [a["ok"] for a in answers] == [True, True]
    assert [a.get("already_present", False) for a in answers] == [False, True]

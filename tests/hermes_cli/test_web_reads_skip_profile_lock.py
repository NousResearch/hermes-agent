"""Read-only dashboard routes answer while another request holds ``_SKILLS_PROFILE_LOCK``.

The lock serializes writers' config read-modify-write. Held by a slow request (a Docker health probe, an
entitlement read), it used to stall every config, skills, model and file read in the process."""
from __future__ import annotations

import base64
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from hermes_cli import web_server, web_server_profiles
from hermes_cli.web_routers import tools as tools_routes
from hermes_constants import get_hermes_home

_DEADLINE_S = 20


@pytest.fixture
def client(_isolate_hermes_home):
    return TestClient(web_server.app, headers={web_server._SESSION_HEADER_NAME: web_server._SESSION_TOKEN})


@pytest.fixture
def held_lock():
    """The lock, held by another thread for the whole test."""
    acquired, release = threading.Event(), threading.Event()

    def hold():
        with web_server_profiles._SKILLS_PROFILE_LOCK:
            acquired.set()
            release.wait(_DEADLINE_S * 3)

    holder = threading.Thread(target=hold)
    holder.start()
    assert acquired.wait(5)
    yield release
    release.set()
    holder.join()


@pytest.fixture
def pool():
    pool = ThreadPoolExecutor(4)
    yield pool
    pool.shutdown(wait=False)


def _profile(name: str) -> Path:
    home = get_hermes_home() / "profiles" / name
    for base in (get_hermes_home(), home):
        (base / "image_cache").mkdir(parents=True, exist_ok=True)
        (base / "image_cache" / "a.png").write_bytes(b"\x89PNG " + base.name.encode())
        (base / "skills" / "demo").mkdir(parents=True, exist_ok=True)
        (base / "skills" / "demo" / "SKILL.md").write_text(f"---\nname: demo\ndescription: {base.name}\n---\nbody\n")
        (base / "config.yaml").write_text(f"model:\n  default: vendor/{base.name}\n")
    return home


@pytest.mark.parametrize("path", [
    "/api/config", "/api/config/issues", "/api/config/raw", "/api/env", "/api/skills", "/api/skills/content?name=demo",
    "/api/model/info", "/api/model/moa", "/api/tools/terminal/backends", "/api/fs/default-cwd",
    "/api/fs/list?path={home}/skills", "/api/fs/stat?path={home}/image_cache/a.png",
    "/api/fs/read-data-url?path={home}/image_cache/a.png"])
@pytest.mark.parametrize("profile", ["", "p1"])
def test_read_answers_while_the_lock_is_held(client, held_lock, pool, monkeypatch, path, profile):
    monkeypatch.setattr(tools_routes, "_probe_terminal_backend", lambda name, cfg: ("ready", ""))
    home = _profile("p1") if profile else (_profile("p1"), get_hermes_home())[1]
    path = path.format(home=home)
    if profile:
        path += ("&" if "?" in path else "?") + f"profile={profile}"
    response = pool.submit(client.get, path).result(_DEADLINE_S)
    assert response.status_code == 200, response.text


def test_unlocked_reads_still_answer_for_the_requested_profile(client):
    home = _profile("p1")
    assert client.get("/api/config?profile=p1").json()["model"] == "vendor/p1"
    assert client.get("/api/config/raw?profile=p1").json()["path"] == str(home / "config.yaml")
    assert [s["description"] for s in client.get("/api/skills?profile=p1").json()] == ["p1"]
    url = client.get(f"/api/fs/read-data-url?path={home}/image_cache/a.png&profile=p1").json()["dataUrl"]
    assert base64.b64decode(url.split(",", 1)[1]).endswith(b"p1")


def test_a_slow_backend_probe_does_not_hold_up_other_reads(client, pool, monkeypatch):
    probing, finish = threading.Event(), threading.Event()

    def slow_probe(name, cfg):
        probing.set()
        assert finish.wait(_DEADLINE_S * 2)
        return "ready", ""

    monkeypatch.setattr(tools_routes, "_probe_terminal_backend", slow_probe)
    slow = pool.submit(client.get, "/api/tools/terminal/backends")
    try:
        assert probing.wait(_DEADLINE_S)
        # A writer needs the lock itself, so this also proves the probe does not hold it.
        assert pool.submit(client.put, "/api/config", json={"config": {}}).result(_DEADLINE_S).status_code == 200
        assert pool.submit(client.get, "/api/config").result(_DEADLINE_S).status_code == 200
        assert not slow.done()
    finally:
        finish.set()
    assert slow.result(_DEADLINE_S).status_code == 200


class _WatchedLock:
    """*lock*, telling when a thread asks for it."""

    def __init__(self, lock):
        self._lock, self.wanted = lock, threading.Event()

    def __enter__(self):
        self.wanted.set()
        return self._lock.__enter__()

    def __exit__(self, *exc):
        return self._lock.__exit__(*exc)


def test_writers_still_wait_for_the_lock(client, held_lock, pool, monkeypatch):
    lock = _WatchedLock(web_server_profiles._SKILLS_PROFILE_LOCK)
    monkeypatch.setattr(web_server_profiles, "_SKILLS_PROFILE_LOCK", lock)
    write = pool.submit(client.put, "/api/config", json={"config": {}})
    assert lock.wanted.wait(_DEADLINE_S)
    assert not write.done()
    held_lock.set()
    assert write.result(_DEADLINE_S).status_code == 200

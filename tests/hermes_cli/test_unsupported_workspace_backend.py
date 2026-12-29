"""A plugin terminal backend that runs elsewhere never gets this machine's files in the file pane.

The file routes read the gateway machine's disk for every backend but ssh. For a plugin backend whose
commands run somewhere else, a path names the agent's file there, and the same path on this machine is
another file: it must not be listed, opened or saved in its place. A plugin backend that declares it runs
on this machine, and the built-in backends, keep what they had.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from starlette.testclient import TestClient

from agent.terminal_env_provider import TerminalEnvironmentProvider
from hermes_cli import web_server
from hermes_cli.home_layout import HomeLayout
from hermes_cli.web_routers import files


class _Provider(TerminalEnvironmentProvider):
    def is_available(self):
        return True

    def create_environment(self, **kwargs):
        raise NotImplementedError


def _provider(name: str, *, remote: bool, container: bool) -> TerminalEnvironmentProvider:
    return type(f"_{name.title()}", (_Provider,), {"name": name, "is_remote": remote, "is_container": container})()


@pytest.fixture
def registry():
    from agent import terminal_env_registry

    terminal_env_registry._reset_for_tests()
    yield terminal_env_registry
    terminal_env_registry._reset_for_tests()


@pytest.fixture
def desk(tmp_path, monkeypatch, registry):
    """``(home, work, client)``: a Hermes home, a folder of this machine's files, and a signed-in client."""
    user = tmp_path / "user"
    home = user / ".hermes"
    home.mkdir(parents=True)
    work = user / "project"
    work.mkdir()
    (work / "notes.txt").write_text("THIS MACHINE'S NOTES", encoding="utf-8")
    monkeypatch.setattr(Path, "home", lambda: user)
    monkeypatch.setenv("HOME", str(user))
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_DASHBOARD_FILES_ROOT", raising=False)
    monkeypatch.delenv("HERMES_WRITE_SAFE_ROOT", raising=False)
    monkeypatch.setattr(web_server.app.state, "auth_required", False, raising=False)
    monkeypatch.setattr(web_server.app.state, "bound_host", None, raising=False)
    client = TestClient(web_server.app)
    client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    try:
        yield home, work, client
    finally:
        client.close()


def _use_backend(monkeypatch, name: str) -> None:
    monkeypatch.setattr(files, "load_config", lambda: {"terminal": {"backend": name}})
    monkeypatch.setattr(files, "load_env", dict)


_READS = ["/api/fs/list", "/api/fs/read-text", "/api/fs/read-data-url", "/api/fs/stat", "/api/fs/download",
          "/api/files/stream"]

# A sandbox elsewhere, a remote machine, a container on this machine, and a plugin that is not loaded.
_ELSEWHERE = {
    "sandbox": {"remote": True, "container": True},
    "remotehost": {"remote": True, "container": False},
    "boxed": {"remote": False, "container": True},
    "notloaded": None,
}


def _register(registry, name: str) -> None:
    flags = _ELSEWHERE[name]
    if flags is not None:
        registry.register_provider(_provider(name, **flags))


@pytest.mark.parametrize("backend", sorted(_ELSEWHERE))
@pytest.mark.parametrize("route", _READS)
def test_reads_do_not_answer_from_this_machine(desk, monkeypatch, registry, backend, route):
    _home, work, client = desk
    _register(registry, backend)
    _use_backend(monkeypatch, backend)

    response = client.get(route, params={"path": str(work if route.endswith("list") else work / "notes.txt")})

    assert response.status_code == 501, response.text
    assert backend in response.json()["detail"]
    assert "NOTES" not in response.text and "notes.txt" not in response.text


@pytest.mark.parametrize("backend", sorted(_ELSEWHERE))
def test_save_does_not_change_this_machines_file(desk, monkeypatch, registry, backend):
    _home, work, client = desk
    _register(registry, backend)
    _use_backend(monkeypatch, backend)

    response = client.post("/api/fs/write-text", json={"path": str(work / "notes.txt"), "content": "AGENT'S"})

    assert response.status_code == 501, response.text
    assert (work / "notes.txt").read_text(encoding="utf-8") == "THIS MACHINE'S NOTES"


@pytest.mark.parametrize("backend", ["hostrunner", "modal", "local"])
def test_backends_that_keep_this_machines_files(desk, monkeypatch, registry, backend):
    """A plugin that declares it runs on this machine, and the built-in backends, are served as before."""
    _home, work, client = desk
    registry.register_provider(_provider("hostrunner", remote=False, container=False))
    _use_backend(monkeypatch, backend)

    listing = client.get("/api/fs/list", params={"path": str(work)})
    assert [entry["name"] for entry in listing.json()["entries"]] == ["notes.txt"], listing.text
    read = client.get("/api/fs/read-text", params={"path": str(work / "notes.txt")})
    assert read.status_code == 200 and read.json()["text"] == "THIS MACHINE'S NOTES", read.text
    saved = client.post("/api/fs/write-text", json={"path": str(work / "notes.txt"), "content": "edited"})
    assert saved.status_code == 200, saved.text
    assert (work / "notes.txt").read_text(encoding="utf-8") == "edited"


def test_a_file_pasted_into_chat_still_opens(desk, monkeypatch, registry):
    """A paste is stored on this machine whatever the backend, so it is read back from here."""
    home, _work, client = desk
    _register(registry, "sandbox")
    _use_backend(monkeypatch, "sandbox")
    images = HomeLayout.for_home(home).image_cache_dir
    images.mkdir(parents=True, exist_ok=True)
    pasted = images / "paste.txt"
    pasted.write_text("pasted", encoding="utf-8")

    response = client.get("/api/fs/stat", params={"path": str(pasted)})

    assert response.status_code == 200, response.text


def test_folder_questions_about_this_machine_are_still_answered(desk, monkeypatch, registry):
    """The start folder of this machine's terminal, the repository lookup and rename answer as before."""
    _home, work, client = desk
    _register(registry, "sandbox")
    _use_backend(monkeypatch, "sandbox")

    assert client.get("/api/fs/default-cwd").status_code == 200
    assert client.get("/api/fs/git-root", params={"path": str(work)}).status_code == 200
    renamed = client.post("/api/fs/rename", json={"path": str(work / "notes.txt"), "name": "other.txt"})
    assert renamed.status_code == 501 and renamed.json()["code"] == "rename_backend_unsupported"
    assert (work / "notes.txt").exists()


def test_exporting_a_report_from_this_machine_still_works(desk, monkeypatch, registry):
    """The Desktop app opens a file from its own disk and asks the gateway beside it to export the preview."""
    _home, work, client = desk
    _register(registry, "sandbox")
    _use_backend(monkeypatch, "sandbox")
    (work / "report.md").write_text("# Report\n", encoding="utf-8")

    preflight = client.get("/api/fs/export-report/preflight", params={"path": str(work / "report.md")})

    assert preflight.status_code == 200, preflight.text
    assert preflight.json()["formats"]["md"]["available"] is True


def test_the_backend_is_judged_in_the_requested_profile(desk, registry):
    """Each profile loads its own plugins: one that declares its backend local is served, while the same
    backend name in a profile that has not loaded it is refused."""
    home, work, client = desk
    runner = home / "profiles" / "runner"
    runner.mkdir(parents=True)
    for folder in (home, runner):
        (folder / "config.yaml").write_text("terminal:\n  backend: hostrunner\n", encoding="utf-8")
    registry.register_provider(_provider("hostrunner", remote=False, container=False), scope=str(runner))

    named = client.get("/api/fs/list", params={"path": str(work), "profile": "runner"})
    launch = client.get("/api/fs/list", params={"path": str(work)})

    assert named.status_code == 200 and named.json()["entries"], named.text
    assert launch.status_code == 501, launch.text


def test_a_profiles_plugins_are_loaded_before_its_backend_is_judged(desk, monkeypatch, registry):
    """A profile nobody opened a chat in has not registered its backends yet: they are loaded first, in
    that profile, so a backend that runs on this machine is not mistaken for one that is missing."""
    from hermes_cli import plugins
    from hermes_cli.config import get_hermes_home

    home, work, client = desk
    runner = home / "profiles" / "runner"
    runner.mkdir(parents=True)
    (runner / "config.yaml").write_text("terminal:\n  backend: hostrunner\n", encoding="utf-8")

    def load_plugins(force: bool = False) -> None:
        registry.register_provider(
            _provider("hostrunner", remote=False, container=False), scope=str(get_hermes_home()))

    monkeypatch.setattr(plugins, "discover_plugins", load_plugins)

    listing = client.get("/api/fs/list", params={"path": str(work), "profile": "runner"})

    assert listing.status_code == 200 and listing.json()["entries"], listing.text
    assert registry.get_provider("hostrunner", scope=str(runner)) is not None
    assert registry.get_provider("hostrunner", scope=str(home)) is None

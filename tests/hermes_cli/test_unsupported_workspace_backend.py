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


_SAVED = ["cache/generated/images/a.png", "cache/generated/videos/a.mp4", "cache/generated/audio/a.mp3",
          "cache/browser-use/workspace/task/shot.png", "cache/documents/files/report.pdf", "images/clip_1.png",
          "cache/web/page.md", "cache/exec/out.txt", "cache/delegation/live/d1/task-0.log",
          "cache/terminal-output/out-1.log", "cache/blocked-scripts/blocked-1.sh", "downloads/connectors/sheet.csv",
          "cache/spillover/call_1.txt", "cache/pruned/s_tool.json", "cache/computer_use/elements_1.json",
          "composer-pastes/paste.txt"]


def _save(home: Path, name: str) -> Path:
    target = home / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"SAVED BY HERMES")
    return target


@pytest.mark.parametrize("name", _SAVED)
def test_files_hermes_saved_on_this_machine_still_open(desk, monkeypatch, registry, name):
    """A generated image, a screenshot or a tool's full output is written here whatever the backend."""
    home, _work, client = desk
    _register(registry, "sandbox")
    _use_backend(monkeypatch, "sandbox")
    saved = _save(home, name)

    for route in ("/api/fs/read-text", "/api/fs/read-data-url", "/api/fs/stat", "/api/fs/download"):
        assert client.get(route, params={"path": str(saved)}).status_code == 200, route
    assert client.get("/api/fs/download", params={"path": saved.as_uri()}).content == b"SAVED BY HERMES"
    if saved.suffix in {".mp3", ".mp4"}:
        assert client.get("/api/files/stream", params={"path": str(saved)}).content == b"SAVED BY HERMES"

    written = client.post("/api/fs/write-text", json={"path": str(saved), "content": "changed"})
    assert written.status_code == 501, written.text
    assert client.get("/api/fs/list", params={"path": str(saved.parent)}).status_code == 501
    assert saved.read_bytes() == b"SAVED BY HERMES"


def test_the_saved_folders_open_nothing_else(desk, monkeypatch, registry):
    """Neither the rest of the home, nor a workspace file reached through a saved folder, nor another
    profile's saved files."""
    home, work, client = desk
    _register(registry, "sandbox")
    _use_backend(monkeypatch, "sandbox")
    generated = _save(home, "cache/generated/images/a.png")
    other = _save(home / "profiles" / "other", "cache/generated/images/b.png")
    outside = [_save(home, "cache/other.json"), _save(home, "notes.md"), other,
               generated.parent / ".." / ".." / ".." / ".." / "project" / "notes.txt"]
    assert outside[-1].samefile(work / "notes.txt")

    for path in outside:
        response = client.get("/api/fs/read-text", params={"path": str(path)})
        assert response.status_code == 501, (path, response.text)


def test_saved_files_are_the_requested_profiles_own(desk, registry):
    home, _work, client = desk
    runner = home / "profiles" / "runner"
    runner.mkdir(parents=True)
    for folder in (home, runner):
        (folder / "config.yaml").write_text("terminal:\n  backend: sandbox\n", encoding="utf-8")
    _register(registry, "sandbox")
    saved = str(_save(runner, "cache/generated/images/a.png"))

    assert client.get("/api/fs/download", params={"path": saved, "profile": "runner"}).content == b"SAVED BY HERMES"
    assert client.get("/api/fs/download", params={"path": saved}).status_code == 501


@pytest.mark.platforms("posix")
def test_a_link_in_a_saved_folder_does_not_reach_the_workspace(desk, monkeypatch, registry):
    home, work, client = desk
    _register(registry, "sandbox")
    _use_backend(monkeypatch, "sandbox")
    link = _save(home, "cache/generated/images/a.png").with_name("notes.txt")
    link.symlink_to(work / "notes.txt")

    assert client.get("/api/fs/read-text", params={"path": str(link)}).status_code == 501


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

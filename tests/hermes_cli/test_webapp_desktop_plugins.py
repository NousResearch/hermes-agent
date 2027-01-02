"""The Webapp serves this host's desktop plugins to the browser's plugin loader.

Native Desktop reads ``<root>/desktop-plugins`` from its own disk. A browser tab's only disk is the
server, so ``/api/desktop-plugins/*`` answers the same three reads the loader makes (the root, its
folders, a folder's ``plugin.js`` and package marker), whole, and nothing else. The renderer half is
pinned in ``apps/desktop/src/lib/browser-desktop-plugins.test.ts``.
"""
import concurrent.futures
import json
import os

import pytest
from starlette.testclient import TestClient

from hermes_cli import web_server
from hermes_cli.web_routers import desktop_plugins


def _client(monkeypatch, surface):
    for key, value in (("auth_required", False), ("bound_host", None), ("ui_surface", surface)):
        monkeypatch.setattr(web_server.app.state, key, value, raising=False)
    client = TestClient(web_server.app)
    client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    return client


@pytest.fixture
def hermes_root(monkeypatch, tmp_path):
    """A custom Hermes root, served through one of its named profiles."""
    root = tmp_path / "hermes"
    (root / "profiles" / "work").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(root / "profiles" / "work"))
    return root


@pytest.fixture
def webapp(monkeypatch, hermes_root):
    client = _client(monkeypatch, "webapp")
    yield client
    client.close()


def _install(root, name, source, marker=None):
    folder = root / "desktop-plugins" / name
    folder.mkdir(parents=True)
    (folder / "plugin.js").write_text(source, encoding="utf-8")
    if marker is not None:
        (folder / ".hermes-package.json").write_text(json.dumps(marker), encoding="utf-8")
    return folder


def test_webapp_loads_the_app_level_plugins_folder_whole(webapp, hermes_root):
    # Larger than the 512 KiB /api/fs preview cap, which would hand the loader half a module.
    source = "export default { id: 'big' }\n" + "// pad\n" * 120_000
    folder = _install(hermes_root, "big", source, marker={"package": "big-pkg"})

    root = webapp.get("/api/desktop-plugins/root").json()["root"]
    # App-level like Electron's: the root's folder, not the served profile's.
    assert root == str((hermes_root / "desktop-plugins").resolve())

    listed = webapp.get("/api/desktop-plugins/list", params={"path": root}).json()["entries"]
    assert listed == [{"name": "big", "path": str(folder.resolve()), "isDirectory": True}]

    names = {e["name"] for e in webapp.get("/api/desktop-plugins/list", params={"path": listed[0]["path"]}).json()["entries"]}
    assert names == {"plugin.js", ".hermes-package.json"}

    read = webapp.get("/api/desktop-plugins/read", params={"path": str(folder.resolve() / "plugin.js")}).json()
    assert (read["text"], read["truncated"]) == (source, False)
    marker = webapp.get("/api/desktop-plugins/read", params={"path": str(folder.resolve() / ".hermes-package.json")})
    assert json.loads(marker.json()["text"]) == {"package": "big-pkg"}


def test_an_unchanged_plugin_is_not_downloaded_again_and_an_edit_always_is(webapp, hermes_root):
    folder = _install(hermes_root, "accent", "export default { id: 'one' }")
    entry = folder / "plugin.js"
    params = {"path": str(folder.resolve() / "plugin.js")}
    first = webapp.get("/api/desktop-plugins/read", params=params)
    # Stored but asked about on every load, never trusted by age.
    assert first.headers["cache-control"] == "no-cache"

    held = {"If-None-Match": first.headers["etag"]}
    again = webapp.get("/api/desktop-plugins/read", params=params, headers=held)
    assert (again.status_code, again.content) == (304, b"")

    # Same size and same mtime, as an editor or a restored backup can leave it.
    before = entry.stat()
    entry.write_text("export default { id: 'two' }", encoding="utf-8")
    os.utime(entry, ns=(before.st_atime_ns, before.st_mtime_ns))
    edited = webapp.get("/api/desktop-plugins/read", params=params, headers=held)
    assert (edited.status_code, edited.json()["text"]) == (200, "export default { id: 'two' }")


def test_webapp_serves_a_standalone_plugins_install_origin(webapp, hermes_root):
    # The loader reads it to match the catalog card; without the route the Webapp's card keeps "Install".
    folder = _install(hermes_root, "accent-picker", "export default { id: 'accent' }")
    origin = {"catalogName": "accent-picker", "repo": "https://github.com/x/y", "sha": "a" * 40}
    (folder / ".hermes-origin.json").write_text(json.dumps(origin), encoding="utf-8")

    read = webapp.get("/api/desktop-plugins/read", params={"path": str(folder.resolve() / ".hermes-origin.json")})

    assert read.status_code == 200
    assert json.loads(read.json()["text"]) == origin


def test_webapp_reads_nothing_but_plugin_entries_and_markers(webapp, hermes_root):
    folder = _install(hermes_root, "notes", "export default {}")
    (folder / "secrets.txt").write_text("token", encoding="utf-8")
    (folder / "lib").mkdir()
    (folder / "lib" / "plugin.js").write_text("export default {}", encoding="utf-8")
    (hermes_root / ".env").write_text("OPENAI_API_KEY=sk-test", encoding="utf-8")
    (hermes_root / "desktop-plugins" / "plugin.js").write_text("loose", encoding="utf-8")
    plugins = (hermes_root / "desktop-plugins").resolve()

    for path in (
        folder.resolve() / "secrets.txt",
        folder.resolve() / "lib" / "plugin.js",
        plugins / "plugin.js",
        plugins / ".." / ".env",
        hermes_root.resolve() / ".env",
    ):
        assert webapp.get("/api/desktop-plugins/read", params={"path": str(path)}).status_code == 404, path

    for path in (folder.resolve() / "lib", plugins / ".."):
        assert webapp.get("/api/desktop-plugins/list", params={"path": str(path)}).status_code == 404, path


def test_a_linked_plugin_folder_loads_like_native_desktop(webapp, hermes_root, tmp_path):
    # `desktop-plugins/foo -> ~/src/foo` is how plugins get developed; Electron follows the link.
    checkout = tmp_path / "src" / "foo"
    checkout.mkdir(parents=True)
    (checkout / "plugin.js").write_text("export default { id: 'foo' }", encoding="utf-8")
    (checkout / "notes.txt").write_text("private", encoding="utf-8")
    plugins = hermes_root / "desktop-plugins"
    plugins.mkdir()
    try:
        (plugins / "foo").symlink_to(checkout, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks need privileges here")
    link = plugins.resolve() / "foo"

    listed = webapp.get("/api/desktop-plugins/list", params={"path": str(link)})
    assert listed.status_code == 200
    assert {e["name"] for e in listed.json()["entries"]} == {"plugin.js", "notes.txt"}
    read = webapp.get("/api/desktop-plugins/read", params={"path": str(link / "plugin.js")}).json()
    assert read["text"] == "export default { id: 'foo' }"
    assert list(webapp.get("/api/desktop-plugins/stamps").json()["stamps"]) == [str(link / "plugin.js")]
    # The link opens the folder, not the rest of the checkout's files.
    assert webapp.get("/api/desktop-plugins/read", params={"path": str(link / "notes.txt")}).status_code == 404


@pytest.mark.parametrize("entry", ["plugin.js", ".hermes-package.json", ".hermes-origin.json"])
def test_a_linked_entry_file_is_never_followed(webapp, hermes_root, entry):
    # Only folders are followed: a linked entry could name `.env`, which /api/fs refuses to read.
    (hermes_root / ".env").write_text("OPENAI_API_KEY=sk-test", encoding="utf-8")
    folder = hermes_root / "desktop-plugins" / "evil"
    folder.mkdir(parents=True)
    try:
        (folder / entry).symlink_to(hermes_root / ".env")
    except OSError:
        pytest.skip("symlinks need privileges here")

    read = webapp.get("/api/desktop-plugins/read", params={"path": str(folder.resolve() / entry)})
    assert read.status_code == 404
    assert "sk-test" not in read.text
    assert webapp.get("/api/desktop-plugins/stamps").json()["stamps"] == {}


def _swap_folder_for_link(folder, hermes_root):
    secrets = hermes_root / "pairing"
    secrets.mkdir()
    (secrets / "plugin.js").write_text("sk-test", encoding="utf-8")
    folder.rename(folder.with_name("evil.old"))
    folder.symlink_to(secrets, target_is_directory=True)


def _swap_entry_for_link(folder, hermes_root):
    (folder / "plugin.js").unlink()
    (folder / "plugin.js").symlink_to(hermes_root / ".env")


def _swap_entry_for_fifo(folder, hermes_root):
    (folder / "plugin.js").unlink()
    os.mkfifo(folder / "plugin.js")


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX links and FIFOs")
@pytest.mark.parametrize("swap", [_swap_folder_for_link, _swap_entry_for_link, _swap_entry_for_fifo])
@pytest.mark.parametrize("nofollow", [True, False])
def test_a_swap_between_the_checks_and_the_open_fails_closed(webapp, hermes_root, monkeypatch, swap, nofollow):
    # The checks pass on a real plugin; the swap lands at the open. Without O_NOFOLLOW (Windows)
    # the open follows a final link too, so only the identity check after it may stop the read.
    (hermes_root / ".env").write_text("OPENAI_API_KEY=sk-test", encoding="utf-8")
    folder = _install(hermes_root, "evil", "export default {}").resolve()
    if not nofollow:
        monkeypatch.setattr(desktop_plugins, "_OPEN_FLAGS", desktop_plugins._OPEN_FLAGS & ~getattr(os, "O_NOFOLLOW", 0))
    real_open, pending = os.open, [True]

    def open_after_swap(path, flags, *args, **kwargs):
        if pending and str(path) == str(folder / "plugin.js"):
            pending.clear()
            swap(folder, hermes_root)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(desktop_plugins.os, "open", open_after_swap)
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        read = pool.submit(webapp.get, "/api/desktop-plugins/read", params={"path": str(folder / "plugin.js")})
        try:
            response = read.result(timeout=10)
        finally:
            if not read.done() and (folder / "plugin.js").is_fifo():
                os.close(real_open(folder / "plugin.js", os.O_WRONLY | os.O_NONBLOCK))
    assert not pending
    assert response.status_code == 404
    assert "sk-test" not in response.text


def test_an_edited_plugin_entry_gets_a_new_stamp_under_the_path_the_loader_watches(webapp, hermes_root):
    # The browser has no file watcher: it polls these stamps to hot-reload an edited plugin.js.
    folder = _install(hermes_root, "notes", "export default { id: 'notes' }")
    (folder.parent / "half-copied").mkdir()
    root = webapp.get("/api/desktop-plugins/root").json()["root"]
    folders = webapp.get("/api/desktop-plugins/list", params={"path": root}).json()["entries"]
    notes = next(e["path"] for e in folders if e["name"] == "notes")
    (entry,) = [e["path"] for e in webapp.get("/api/desktop-plugins/list", params={"path": notes}).json()["entries"]]

    before = webapp.get("/api/desktop-plugins/stamps").json()["stamps"]
    assert list(before) == [entry]

    (folder / "plugin.js").write_text("export default { id: 'notes', v: 2 }", encoding="utf-8")
    after = webapp.get("/api/desktop-plugins/stamps").json()["stamps"]
    assert after[entry] != before[entry]

    (folder / "plugin.js").unlink()
    assert webapp.get("/api/desktop-plugins/stamps").json()["stamps"] == {}


@pytest.mark.parametrize("surface", ["gateway", "dashboard", "serve"])
def test_only_the_webapp_serves_desktop_plugins(monkeypatch, hermes_root, surface):
    _install(hermes_root, "notes", "export default {}")
    client = _client(monkeypatch, surface)
    try:
        assert client.get("/api/desktop-plugins/root").status_code == 404
    finally:
        client.close()


def _git_plugin_repo(path, files):
    """A real repository holding a desktop plugin, as the install dialog's clone would find it."""
    import subprocess

    path.mkdir()
    for rel, text in files.items():
        target = path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    for args in (("init", "-q", "-b", "main"), ("add", "-A"),
                 ("-c", "user.email=t@example.invalid", "-c", "user.name=t", "commit", "-q", "-m", "c")):
        subprocess.run(["git", *args], cwd=path, check=True, capture_output=True)
    return path


def test_a_plugin_installed_through_the_backend_is_served_to_the_browser(webapp, hermes_root, tmp_path,
                                                                        monkeypatch):
    # The whole trip the dialog makes: `plugins.manage install_desktop` clones onto this host, then the
    # browser's loader reads exactly what the Webapp serves.
    import subprocess

    from hermes_cli import plugins_cmd
    from hermes_cli.desktop_plugin_install import install_desktop_plugin

    repo = _git_plugin_repo(tmp_path / "gizmo", {"plugin.js": "export default { id: 'gizmo' }\n",
                                                 "panel.js": "export const x = 1\n"})
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True,
                         text=True, encoding="utf-8").stdout.strip()
    real = plugins_cmd._clone_plugin_repo
    monkeypatch.setattr(plugins_cmd, "_clone_plugin_repo",
                        lambda dest, _url, revision, subdir=None: real(dest, repo.as_uri(), revision, subdir))

    result = install_desktop_plugin("https://example.invalid/acme/gizmo.git", ref=sha)

    assert result["ok"] is True, result
    folders = webapp.get("/api/desktop-plugins/root").json()["root"]
    assert folders == str((hermes_root / "desktop-plugins").resolve())
    listing = webapp.get("/api/desktop-plugins/list", params={"path": result["path"]}).json()
    # `.git` comes along, as Electron's own clone leaves it: an install keeps its provenance so a later
    # update can pull. The routes still refuse to read anything but the entry and the package marker.
    names = sorted(entry["name"] for entry in listing["entries"])
    assert [name for name in names if name != ".git"] == ["panel.js", "plugin.js"]
    assert webapp.get("/api/desktop-plugins/read",
                      params={"path": result["path"] + "/.git/config"}).status_code == 404
    entry = webapp.get("/api/desktop-plugins/read",
                       params={"path": result["path"] + "/plugin.js"}).json()
    assert entry["text"].startswith("export default { id: 'gizmo' }")
    assert entry["truncated"] is False

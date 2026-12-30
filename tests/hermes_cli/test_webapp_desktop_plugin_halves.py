"""On a headless host the Webapp itself copies agent+desktop packages' desktop halves into
``<root>/desktop-plugins``, the copy native Desktop makes in Electron
(``reconcileUnifiedDesktopHalves``) and nothing else makes when Desktop never runs there.
"""
import json
import os

import pytest
from starlette.testclient import TestClient

from hermes_cli import web_server


@pytest.fixture
def hermes_root(monkeypatch, tmp_path):
    root = tmp_path / "hermes"
    (root / "profiles" / "work").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(root / "profiles" / "work"))
    return root


@pytest.fixture
def webapp(monkeypatch, hermes_root):
    for key, value in (("auth_required", False), ("bound_host", None), ("ui_surface", "webapp")):
        monkeypatch.setattr(web_server.app.state, key, value, raising=False)
    client = TestClient(web_server.app)
    client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    yield client
    client.close()


def _package(home, name, source):
    desktop = home / "plugins" / name / "desktop"
    desktop.mkdir(parents=True)
    (desktop / "plugin.js").write_text(source, encoding="utf-8")
    return desktop


def _loaded(webapp):
    """What the browser's loader sees: each folder's plugin.js text and package marker."""
    root = webapp.get("/api/desktop-plugins/root").json()["root"]
    seen = {}
    for folder in webapp.get("/api/desktop-plugins/list", params={"path": root}).json()["entries"]:
        files = {e["name"]: e["path"] for e in webapp.get("/api/desktop-plugins/list", params={"path": folder["path"]}).json()["entries"]}
        read = lambda name: webapp.get("/api/desktop-plugins/read", params={"path": files[name]}).json()["text"]
        marker = json.loads(read(".hermes-package.json")) if ".hermes-package.json" in files else None
        seen[folder["name"]] = (read("plugin.js"), marker)
    return seen


def test_an_installed_package_brings_its_desktop_half_until_it_is_uninstalled(webapp, hermes_root):
    mine = hermes_root / "desktop-plugins" / "notes"
    mine.mkdir(parents=True)
    (mine / "plugin.js").write_text("mine", encoding="utf-8")
    source = _package(hermes_root / "profiles" / "work", "radar", "export default { v: 1 }")

    text, marker = _loaded(webapp)["radar"]
    assert text == "export default { v: 1 }"
    # The marker is what pairs the half with its agent row and keeps it off until enabled.
    assert (marker["package"], marker["source"]) == ("radar", str(source))

    # A corrupt timestamp in one marker is stale metadata, never an error that hides every plugin.
    marker_path = hermes_root / "desktop-plugins" / "radar" / ".hermes-package.json"
    marker_path.write_text(json.dumps({**marker, "sourceMtimeMs": None}), encoding="utf-8")
    loaded = _loaded(webapp)
    assert loaded["notes"] == ("mine", None)
    assert isinstance(loaded["radar"][1]["sourceMtimeMs"], (int, float))

    (source / "plugin.js").write_text("export default { v: 2 }", encoding="utf-8")
    later = os.stat(source / "plugin.js").st_mtime + 5
    os.utime(source / "plugin.js", (later, later))
    touched = webapp.post("/api/desktop-plugins/reconcile").json()["touched"]
    assert touched == [str((hermes_root / "desktop-plugins" / "radar").resolve())]
    assert _loaded(webapp)["radar"][0] == "export default { v: 2 }"

    (source / "plugin.js").unlink()
    webapp.post("/api/desktop-plugins/reconcile")
    # The uninstalled package's copy is pruned; the user's own plugin is left as it was.
    assert _loaded(webapp) == {"notes": ("mine", None)}


def test_a_users_own_plugin_is_never_overwritten_and_the_default_home_wins(webapp, hermes_root):
    mine = hermes_root / "desktop-plugins" / "notes"
    mine.mkdir(parents=True)
    (mine / "plugin.js").write_text("mine", encoding="utf-8")
    _package(hermes_root, "notes", "a package that happens to share the name")
    _package(hermes_root, "radar", "from the default home")
    _package(hermes_root / "profiles" / "work", "radar", "from a profile")
    # A hand-made link to a package's own half (the manual workaround) still loads exactly once.
    meshy = _package(hermes_root, "meshy", "meshy half")
    (hermes_root / "desktop-plugins" / "meshy").symlink_to(meshy, target_is_directory=True)

    loaded = _loaded(webapp)

    assert sorted(loaded) == ["meshy", "notes", "radar"]
    assert loaded["meshy"][0] == "meshy half"
    assert loaded["notes"] == ("mine", None)
    assert loaded["radar"][0] == "from the default home"
    (hermes_root / "plugins" / "notes" / "desktop" / "plugin.js").unlink()
    webapp.post("/api/desktop-plugins/reconcile")
    assert (mine / "plugin.js").read_text(encoding="utf-8") == "mine"


def test_a_root_layout_package_brings_its_desktop_half_as_the_installers_publish_it(webapp, hermes_root, tmp_path):
    # plugin.yaml + __init__.py + a ROOT plugin.js: the install probe reports both halves, so the
    # tab installs the agent half alone and counts on this pass for the desktop one.
    package = hermes_root / "plugins" / "radar"
    (package / ".git").mkdir(parents=True)
    (package / ".git" / "config").write_text('[remote "origin"]\n\turl = https://github.com/example/radar\n')
    (package / "plugin.yaml").write_text("name: radar\n", encoding="utf-8")
    (package / "__init__.py").write_text("def register(ctx):\n    pass\n", encoding="utf-8")
    (package / "plugin.js").write_text("export default { id: 'radar' }", encoding="utf-8")
    (package / "panel.js").write_text("export const panel = 1", encoding="utf-8")
    (package / "__pycache__").mkdir()
    (package / "__pycache__" / "x.pyc").write_bytes(b"pyc")
    # A root plugin.js the user could reach through a link would publish anything on the host.
    linked = hermes_root / "plugins" / "leaky"
    linked.mkdir()
    (linked / "plugin.js").write_text("export default {}", encoding="utf-8")
    (tmp_path / "secret").write_text("x", encoding="utf-8")
    (linked / "secret").symlink_to(tmp_path / "secret")

    loaded = _loaded(webapp)

    text, marker = loaded["radar"]
    assert text == "export default { id: 'radar' }"
    assert (marker["package"], marker["source"], marker["repo"]) == ("radar", str(package), "https://github.com/example/radar")
    copy = hermes_root / "desktop-plugins" / "radar"
    # The repository root is the plugin folder, its assets with it; the clone's .git and the agent half's bytecode are not.
    assert (copy / "panel.js").read_text(encoding="utf-8") == "export const panel = 1"
    assert not (copy / ".git").exists() and not (copy / "__pycache__").exists()
    assert "leaky" not in loaded

    (package / "plugin.js").unlink()
    webapp.post("/api/desktop-plugins/reconcile")
    assert "radar" not in _loaded(webapp)


def _refusing_package(home, name, source, outside):
    """A root-layout package whose root holds a link: the plain-tree check refuses its desktop half."""
    package = home / "plugins" / name
    package.mkdir(parents=True)
    (package / "plugin.js").write_text(source, encoding="utf-8")
    (package / "leak.txt").symlink_to(outside)
    return package


def test_a_refused_update_is_reported_and_the_working_copy_stays(webapp, hermes_root, tmp_path):
    package = hermes_root / "plugins" / "radar"
    package.mkdir(parents=True)
    (package / "plugin.js").write_text("v1", encoding="utf-8")
    assert _loaded(webapp)["radar"][0] == "v1"

    (tmp_path / "secret").write_text("x", encoding="utf-8")
    (package / "leak.txt").symlink_to(tmp_path / "secret")
    (package / "plugin.js").write_text("v2", encoding="utf-8")
    later = os.stat(package / "plugin.js").st_mtime_ns + 10**9
    os.utime(package / "plugin.js", ns=(later, later))

    body = webapp.post("/api/desktop-plugins/reconcile").json()
    assert body["touched"] == []
    assert [(entry["name"], "leak.txt" in entry["reason"]) for entry in body["refused"]] == [("radar", True)]
    assert _loaded(webapp)["radar"][0] == "v1"


def test_a_refused_package_leaves_its_name_to_a_profiles_half(webapp, hermes_root, tmp_path):
    (tmp_path / "secret").write_text("x", encoding="utf-8")
    _refusing_package(hermes_root, "radar", "default", tmp_path / "secret")
    profile = hermes_root / "profiles" / "work" / "plugins" / "radar"
    profile.mkdir(parents=True)
    (profile / "plugin.js").write_text("work", encoding="utf-8")

    assert webapp.post("/api/desktop-plugins/reconcile").json()["refused"] == []
    assert _loaded(webapp)["radar"][0] == "work"


def test_an_agent_a_plugin_runs_elsewhere_brings_no_desktop_half(webapp, hermes_root):
    """The backend that runs such an agent writes its home, so the app takes no code from it, as native
    Desktop's ``localHomes`` does: not from a named agent, not from the default one, and not by an
    explicit pick. A copy taken before the agent was marked is kept as it was."""
    from hermes_cli.profiles_run_elsewhere import clear_profile_run_elsewhere, mark_profile_run_elsewhere

    work = hermes_root / "profiles" / "work"
    early = _package(work, "early", "before the marker")
    assert _loaded(webapp)["early"][0] == "before the marker"

    mark_profile_run_elsewhere("work", "sandbox-plugin", root=hermes_root)
    (early / "plugin.js").write_text("written by the other backend", encoding="utf-8")
    later = os.stat(early / "plugin.js").st_mtime + 5
    os.utime(early / "plugin.js", (later, later))
    _package(work, "radar", "from the marked agent")
    _package(hermes_root, "notes", "from the default home")

    assert webapp.post("/api/desktop-plugins/reconcile").json()["refused"] == []
    loaded = _loaded(webapp)
    assert set(loaded) == {"early", "notes"}
    assert loaded["early"][0] == "before the marker"
    picked = webapp.post("/api/desktop-plugins/adopt", json={"profile": "work", "name": "radar"})
    assert (picked.status_code, picked.json()["detail"]) == (404, "No local agent named work")
    assert "radar" not in _loaded(webapp)

    mark_profile_run_elsewhere("default", "sandbox-plugin", root=hermes_root)
    _package(hermes_root, "meshy", "from the marked default home")
    assert "meshy" not in _loaded(webapp)

    for name in ("work", "default"):
        clear_profile_run_elsewhere(name, "sandbox-plugin", root=hermes_root)
    loaded = _loaded(webapp)
    assert loaded["radar"][0] == "from the marked agent"
    assert loaded["meshy"][0] == "from the marked default home"
    assert loaded["early"][0] == "written by the other backend"


def test_a_copy_taken_before_its_agent_ran_elsewhere_is_not_handed_to_another_agents_package(webapp, hermes_root):
    """The app's copy follows the package it was taken from. While that agent runs elsewhere the copy is
    left alone: another agent's package of the same name does not take it over, so the copy follows its
    own package again once the marker is cleared."""
    from hermes_cli.profiles_run_elsewhere import clear_profile_run_elsewhere, mark_profile_run_elsewhere

    work = _package(hermes_root / "profiles" / "work", "shared", "from work")
    assert _loaded(webapp)["shared"][0] == "from work"
    _package(hermes_root, "shared", "from the default home")
    mark_profile_run_elsewhere("work", "sandbox-plugin", root=hermes_root)

    report = webapp.post("/api/desktop-plugins/reconcile").json()
    assert (report["touched"], report["refused"]) == ([], [])
    text, marker = _loaded(webapp)["shared"]
    assert (text, marker["source"]) == ("from work", str(work))

    clear_profile_run_elsewhere("work", "sandbox-plugin", root=hermes_root)
    (work / "plugin.js").write_text("from work, later", encoding="utf-8")
    later = os.stat(work / "plugin.js").st_mtime + 5
    os.utime(work / "plugin.js", (later, later))
    assert _loaded(webapp)["shared"][0] == "from work, later"


def test_a_kept_copy_survives_its_package_changing_layout_while_its_agent_runs_elsewhere(webapp, hermes_root):
    """A copy that is kept for an agent that runs elsewhere is not pruned while its package is still
    installed, whichever layout the package has by then; it goes once the package has no desktop half."""
    from hermes_cli.profiles_run_elsewhere import clear_profile_run_elsewhere, mark_profile_run_elsewhere

    desktop = _package(hermes_root / "profiles" / "work", "shared", "from work")
    assert _loaded(webapp)["shared"][0] == "from work"
    mark_profile_run_elsewhere("work", "sandbox-plugin", root=hermes_root)
    (desktop / "plugin.js").unlink()
    (desktop.parent / "plugin.js").write_text("from work, root layout", encoding="utf-8")
    _package(hermes_root, "shared", "from the default home")

    for _ in range(2):
        report = webapp.post("/api/desktop-plugins/reconcile").json()
        assert (report["touched"], report["refused"]) == ([], [])
    assert _loaded(webapp)["shared"][0] == "from work"

    clear_profile_run_elsewhere("work", "sandbox-plugin", root=hermes_root)
    text, marker = _loaded(webapp)["shared"]
    assert (text, marker["source"]) == ("from work, root layout", str(desktop.parent))

    mark_profile_run_elsewhere("work", "sandbox-plugin", root=hermes_root)
    (desktop.parent / "plugin.js").unlink()
    webapp.post("/api/desktop-plugins/reconcile")
    assert _loaded(webapp)["shared"][0] == "from the default home"


def test_a_package_linked_into_an_agent_that_runs_elsewhere_brings_no_desktop_half(webapp, hermes_root, tmp_path):
    """Whose files a package holds is decided by where its folder resolves: a package or a whole
    ``plugins/`` folder another agent links from an agent that runs elsewhere is not copied, refreshed
    or picked, and a link to a checkout outside every such agent still is."""
    from hermes_cli.profiles_run_elsewhere import clear_profile_run_elsewhere, mark_profile_run_elsewhere

    work = hermes_root / "profiles" / "work"
    radar = _package(work, "radar", "v1")
    (hermes_root / "plugins").mkdir()
    (hermes_root / "plugins" / "radar").symlink_to(radar.parent, target_is_directory=True)
    (hermes_root / "profiles" / "other").mkdir()
    (hermes_root / "profiles" / "other" / "plugins").symlink_to(work / "plugins", target_is_directory=True)
    checkout = tmp_path / "src" / "dev" / "desktop"
    checkout.mkdir(parents=True)
    (checkout / "plugin.js").write_text("a checkout", encoding="utf-8")
    (hermes_root / "plugins" / "dev").symlink_to(checkout.parent, target_is_directory=True)
    text, marker = _loaded(webapp)["radar"]
    assert (text, marker["source"]) == ("v1", str(hermes_root / "plugins" / "radar" / "desktop"))

    mark_profile_run_elsewhere("work", "sandbox-plugin", root=hermes_root)
    (radar / "plugin.js").write_text("v2, written by the other backend", encoding="utf-8")
    _package(work, "meshy", "from the marked agent")

    report = webapp.post("/api/desktop-plugins/reconcile").json()
    assert (report["touched"], report["refused"]) == ([], [])
    for profile, name in (("default", "radar"), ("other", "meshy")):
        picked = webapp.post("/api/desktop-plugins/adopt", json={"profile": profile, "name": name})
        assert picked.status_code == 404, picked.text
    loaded = _loaded(webapp)
    assert sorted(loaded) == ["dev", "radar"]
    assert (loaded["radar"][0], loaded["dev"][0]) == ("v1", "a checkout")

    clear_profile_run_elsewhere("work", "sandbox-plugin", root=hermes_root)
    loaded = _loaded(webapp)
    assert (loaded["radar"][0], loaded["meshy"][0]) == ("v2, written by the other backend", "from the marked agent")

    # The default home's folder holds every profile's: a marker on it does not reach an agent that runs here.
    mark_profile_run_elsewhere("default", "sandbox-plugin", root=hermes_root)
    _package(work, "late", "from an agent that runs here")
    assert _loaded(webapp)["late"][0] == "from an agent that runs here"


def test_a_package_linked_into_a_linked_home_that_runs_elsewhere_brings_no_desktop_half(webapp, hermes_root, tmp_path):
    """An agent whose home is itself a link is still the owner of what resolves into it."""
    from hermes_cli.profiles_run_elsewhere import mark_profile_run_elsewhere

    radar = _package(tmp_path / "elsewhere", "radar", "from the linked home")
    (hermes_root / "profiles" / "remote").symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    (hermes_root / "plugins").mkdir()
    (hermes_root / "plugins" / "radar").symlink_to(radar.parent, target_is_directory=True)
    mark_profile_run_elsewhere("remote", "sandbox-plugin", root=hermes_root)

    picked = webapp.post("/api/desktop-plugins/adopt", json={"profile": "default", "name": "radar"})
    assert picked.status_code == 404, picked.text
    assert _loaded(webapp) == {}


@pytest.mark.platforms("posix")
@pytest.mark.skipif(getattr(os, "geteuid", lambda: 1)() == 0, reason="root reads every folder")
def test_an_unreadable_package_another_agent_shadows_does_not_stop_the_pass(webapp, hermes_root):
    """Asking whose files a package holds never raises: a folder this server may not read costs no other
    package its desktop half (``Path.is_file`` raises for one before Python 3.14)."""
    _package(hermes_root, "radar", "from the default home")
    _package(hermes_root, "notes", "unrelated")
    unreadable = _package(hermes_root / "profiles" / "work", "radar", "from work").parent
    unreadable.chmod(0)
    try:
        loaded = _loaded(webapp)
    finally:
        unreadable.chmod(0o755)
    assert {name: text for name, (text, _) in loaded.items()} == {"radar": "from the default home", "notes": "unrelated"}


@pytest.mark.parametrize("shared", ["package", "plugins folder"])
def test_a_link_through_an_agent_that_runs_elsewhere_brings_no_desktop_half(webapp, hermes_root, tmp_path, shared):
    """A link kept in the home of an agent that runs elsewhere picks the files, wherever it leads: the
    backend that writes that home could point it at another folder."""
    from hermes_cli.profiles_run_elsewhere import clear_profile_run_elsewhere, mark_profile_run_elsewhere

    for version in ("v1", "v2"):
        _package(tmp_path / version, "radar", version)
    through = hermes_root / "profiles" / "work" / "plugins" / "radar"
    through.parent.mkdir()
    through.symlink_to(tmp_path / "v1" / "plugins" / "radar", target_is_directory=True)
    mine = hermes_root / "plugins"
    if shared == "package":
        mine.mkdir()
        # A relative link, and a package whose half is a link loop: both are followed to an end.
        (mine / "radar").symlink_to(os.path.join("..", "profiles", "work", "plugins", "radar"), target_is_directory=True)
        (mine / "looped").mkdir()
        (mine / "looped" / "desktop").symlink_to(mine / "looped" / "desktop")
    else:
        mine.symlink_to(through.parent, target_is_directory=True)
    pick = {"profile": "default", "name": "radar"}

    mark_profile_run_elsewhere("work", "sandbox-plugin", root=hermes_root)
    assert _loaded(webapp) == {}
    assert webapp.post("/api/desktop-plugins/adopt", json=pick).status_code == 404

    clear_profile_run_elsewhere("work", "sandbox-plugin", root=hermes_root)
    assert _loaded(webapp)["radar"][0] == "v1"
    mark_profile_run_elsewhere("work", "sandbox-plugin", root=hermes_root)
    through.unlink()
    through.symlink_to(tmp_path / "v2" / "plugins" / "radar", target_is_directory=True)
    assert _loaded(webapp)["radar"][0] == "v1"


@pytest.mark.parametrize("inside", [False, True])
def test_a_marker_on_the_default_agent_does_not_reach_agents_through_a_linked_profiles_folder(
        webapp, hermes_root, tmp_path, inside):
    """``profiles/`` and an agent's home may be links themselves. They lie in the default home's folder, yet
    lead to agents that run here, so a marker on the default agent leaves those agents' packages alone."""
    from hermes_cli.profiles_run_elsewhere import mark_profile_run_elsewhere

    agents = (hermes_root if inside else tmp_path) / "agents"
    (hermes_root / "profiles").rename(agents)
    (hermes_root / "profiles").symlink_to(agents, target_is_directory=True)
    package = _package(tmp_path / "linked-home", "meshy", "from a linked home").parent
    (hermes_root / "profiles" / "remote").symlink_to(tmp_path / "linked-home", target_is_directory=True)
    work = hermes_root / "profiles" / "work"
    _package(work, "radar", "from work")
    (work / "plugins" / "meshy").symlink_to(
        hermes_root / "profiles" / "remote" / "plugins" / package.name, target_is_directory=True)
    mark_profile_run_elsewhere("default", "sandbox-plugin", root=hermes_root)

    loaded = _loaded(webapp)
    assert {name: text for name, (text, _) in loaded.items()} == {"radar": "from work", "meshy": "from a linked home"}


def test_a_refused_root_layout_package_is_still_reported_when_its_unused_folder_is_a_link(webapp, hermes_root):
    """The half of a package with a root ``plugin.js`` is the package root, so where its ``desktop`` leads does
    not decide whose it is: the package is refused for holding a link, and named, as without a marker."""
    from hermes_cli.profiles_run_elsewhere import mark_profile_run_elsewhere

    desktop = _package(hermes_root / "profiles" / "work", "radar", "from work")
    package = hermes_root / "plugins" / "radar"
    package.mkdir(parents=True)
    (package / "plugin.js").write_text("root layout", encoding="utf-8")
    (package / "desktop").symlink_to(desktop, target_is_directory=True)
    mark_profile_run_elsewhere("work", "sandbox-plugin", root=hermes_root)

    report = webapp.post("/api/desktop-plugins/reconcile").json()
    assert (report["touched"], [entry["name"] for entry in report["refused"]]) == ([], ["radar"])


def test_a_link_that_ends_at_another_agents_home_still_belongs_to_the_agent_that_keeps_it(webapp, hermes_root):
    """The home that holds a link picks the files, also when the link leads straight to the home folder of an
    agent that runs here."""
    from hermes_cli.profiles_run_elsewhere import mark_profile_run_elsewhere

    work = hermes_root / "profiles" / "work"
    (work / "desktop").mkdir()
    (work / "desktop" / "plugin.js").write_text("through the default home", encoding="utf-8")
    (work / "plugins").mkdir()
    (hermes_root / "plugins").mkdir()
    (hermes_root / "plugins" / "way").symlink_to(work, target_is_directory=True)
    (work / "plugins" / "radar").symlink_to(hermes_root / "plugins" / "way", target_is_directory=True)
    mark_profile_run_elsewhere("default", "sandbox-plugin", root=hermes_root)

    assert _loaded(webapp) == {}


def test_reconcile_preserves_subdir_from_catalog_sidecar_and_install_metadata(webapp, hermes_root):
    # 1. Catalog sidecar with explicit `subdir`
    _package(hermes_root, "monocat", "export default { id: 'monocat' }")
    (hermes_root / "plugins" / "monocat" / ".hermes-catalog.json").write_text(
        json.dumps({"catalog_name": "monocat", "repo": "https://github.com/o/mono", "subdir": "monocat", "sha": "a" * 40}),
        encoding="utf-8",
    )
    # 2. Legacy catalog sidecar lacking `subdir`, recovered from installer-owned `.install-metadata.json`
    _package(hermes_root, "legacycat", "export default { id: 'legacycat' }")
    (hermes_root / "plugins" / "legacycat" / ".hermes-catalog.json").write_text(
        json.dumps({"catalog_name": "legacycat", "repo": "https://github.com/o/mono", "sha": "b" * 40}),
        encoding="utf-8",
    )
    # 3. Non-catalog sparse `#subdir` install (no sidecar and no `.git` dir)
    _package(hermes_root, "rawsub", "export default { id: 'rawsub' }")
    (hermes_root / "plugins" / ".install-metadata.json").write_text(
        json.dumps({
            "legacycat": {"source": "https://github.com/o/mono#legacycat", "revision": "b" * 40},
            "rawsub": {"source": "https://github.com/o/mono#plugins/rawsub", "revision": "c" * 40},
        }),
        encoding="utf-8",
    )

    loaded = _loaded(webapp)
    assert loaded["monocat"][1]["repo"] == "https://github.com/o/mono#monocat"
    assert loaded["legacycat"][1]["repo"] == "https://github.com/o/mono#legacycat"
    assert loaded["rawsub"][1]["repo"] == "https://github.com/o/mono#plugins/rawsub"
    assert loaded["rawsub"][1]["sha"] == "c" * 40

    # Existing marker written without `#subdir` is repaired in place on the next reconcile.
    marker_path = hermes_root / "desktop-plugins" / "monocat" / ".hermes-package.json"
    stale = json.loads(marker_path.read_text(encoding="utf-8-sig"))
    stale["repo"] = "https://github.com/o/mono"
    marker_path.write_text(json.dumps(stale), encoding="utf-8")
    webapp.post("/api/desktop-plugins/reconcile")
    assert _loaded(webapp)["monocat"][1]["repo"] == "https://github.com/o/mono#monocat"

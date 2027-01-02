"""Catalog-aware ``hermes plugins`` surface (hermes_cli/plugins_cmd_catalog.py): a bare catalog name installs
the PINNED sha and records provenance; the kill list blocks every install path (CLI needs an explicit
bypass, dashboard/TUI have none); ``update`` re-pins instead of pulling. Real git, file:// repos."""

from __future__ import annotations

import json
import os
import shutil
import subprocess as sp
import time
from argparse import Namespace
from pathlib import Path

import pytest

from hermes_cli import plugin_catalog as pc_cat
from hermes_cli import plugins_cmd as pc
from hermes_cli import plugins_cmd_catalog as cat
from tests.pm._fixtures import client, isolated_python

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git not available")

_GIT_ENV = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
            "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}


def _commit(repo: Path, msg: str) -> str:
    sp.run(["git", "add", "-A"], cwd=repo, check=True, env=_GIT_ENV)
    sp.run(["git", "commit", "-q", "-m", msg], cwd=repo, check=True, env=_GIT_ENV)
    return sp.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def world(client, tmp_path, monkeypatch):
    """A file:// plugin repo with two commits, a catalog pinned to the FIRST, an isolated plugins dir."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "plugin.yaml").write_text("name: cat-plugin\nversion: 1.0.0\ndescription: d\n")
    (repo / "__init__.py").write_text("def register(ctx):\n    pass\n")
    sp.run(["git", "init", "-q"], cwd=repo, check=True, env=_GIT_ENV)
    sha1 = _commit(repo, "v1")
    (repo / "__init__.py").write_text("def register(ctx):\n    pass  # v2\n")
    sha2 = _commit(repo, "v2")

    home = tmp_path / "home"
    plugins_dir = home / "plugins"
    plugins_dir.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(pc, "_plugins_dir", lambda: plugins_dir)
    monkeypatch.setattr(pc, "_scan_on_install_enabled", lambda: False)
    monkeypatch.setattr(pc, "_console", lambda: type("C", (), {"print": lambda *a, **k: None})())

    def publish_without_environment(*_args, plugins=None, **_kwargs):
        from hermes_cli.runtime_state import finish_publication
        from pm import paths
        from pm.plugin_inputs import Selection, StagedUpdate
        from pm.publication import PluginSelection, StagedPlugin

        if isinstance(plugins, StagedUpdate):
            change = StagedPlugin(dict(plugins.data))
        else:
            from hermes_cli.config_backend import config_exists
            from hermes_cli.config_version_stamp import stamp_new_config

            assert isinstance(plugins, Selection)
            data = dict(plugins.data)
            target_home = Path(data["home"])
            if not config_exists(target_home / "config.yaml") and "created_config" not in data:
                created: dict = {}
                stamp_new_config(target_home, created)
                data["created_config"] = created
            change = PluginSelection(data)
        change.publish(paths.repo_root())
        finish_publication(paths.repo_root())

    # Catalog behavior is independent of dependency-environment construction.
    monkeypatch.setattr("pm.client.sync_venv", publish_without_environment)

    # Catalog: one entry pinned to sha1, mutable via state["pin"]; kill list via state["removed"]. The
    # real loader is https-only, so the fixture entry is built directly (file:// repo).
    state = {"pin": sha1, "removed": [], "tier": "community"}

    def _entries():
        if "raw" in state:  # through the real parser, then pointed at the file:// repo
            parsed = pc_cat.entry_from_mapping({
                "name": "cat-plugin", "repo": "https://example.invalid/p", "sha": state["pin"], "description": "d",
                "maintainer": "t", "tier": state["tier"], **state["raw"]}, "test")
            assert parsed is not None
            parsed.repo = repo.as_uri()
            return [parsed]
        return [pc_cat.PluginCatalogEntry(name="cat-plugin", repo=repo.as_uri(), sha=state["pin"],
                                          description="d", maintainer="t", tier=state["tier"])]

    monkeypatch.setattr(pc_cat, "load_catalog", lambda catalog_dir=None: _entries())
    monkeypatch.setattr(pc_cat, "fetch_live_catalog", lambda **_: None)  # in-tree only, no network
    # ...and that shipped catalog is the newer one: its pin moves after the install, as `hermes update` moves it.
    monkeypatch.setattr(pc_cat, "in_tree_catalog_time", lambda: time.time() + 60)
    monkeypatch.setattr(pc_cat, "load_removed_list", lambda catalog_dir=None: list(state["removed"]))
    return {"repo": repo, "sha1": sha1, "sha2": sha2, "plugins_dir": plugins_dir, "state": state}


def _head(path: Path) -> str:
    return sp.run(["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True, check=False).stdout.strip()


def test_catalog_platform_mismatch_refuses_before_install(world):
    from hermes_platform.host.facts import os_family
    host = os_family()
    other = "linux" if host == "windows" else "windows"
    entry = pc_cat.PluginCatalogEntry(
        name="cat-plugin", repo=world["repo"].as_uri(), sha=world["sha1"],
        description="d", maintainer="t", platforms=[other],
    )

    with pytest.raises(pc.PluginOperationError, match=f"cat-plugin.*{host}.*{other}"):
        cat.install_catalog_entry(entry, force=False)
    assert not (world["plugins_dir"] / "cat-plugin").exists()


@pytest.mark.parametrize("shipped", [
    "cron_providers/cat-plugin", "cat-plugin", "image_gen/cat-plugin, video_gen/cat-plugin", None])
def test_a_catalog_entry_named_like_a_shipped_plugin_says_so_on_every_surface(
        world, tmp_path, monkeypatch, capsys, shipped):
    """One name for two plugins: `cron.provider` and `plugins disable` may mean the shipped one, so the user
    reads about both before and after the install. Providers with their own discovery count too."""
    bundled = tmp_path / "bundled"
    for path in (shipped or "other").split(", "):
        (bundled / path).mkdir(parents=True)
        (bundled / path / "plugin.yaml").write_text(f"name: {'cat-plugin' if shipped else 'other'}\nversion: 1.0.0\n")
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(bundled))
    from rich.console import Console
    monkeypatch.setattr(pc, "_console", Console)
    note = f"ships its own plugin named 'cat-plugin' ({shipped})"

    def told(text):
        return note in " ".join(text.split()) if shipped else "ships its own plugin" not in " ".join(text.split())

    cat.cmd_info("cat-plugin")
    assert told(capsys.readouterr().out)
    pc.cmd_install("cat-plugin", enable=False)
    assert told(capsys.readouterr().out)
    result = pc.dashboard_install_plugin("", force=True, enable=False, catalog_name="cat-plugin")
    assert result["ok"] and told(" ".join(result["warnings"]))


def test_catalog_name_installs_pinned_sha_with_sidecar_then_update_repins(world, monkeypatch):
    entry = pc_cat.get_live_catalog_entry("cat-plugin")
    assert entry is not None
    target, _m, name = cat.install_catalog_entry(entry, force=False)
    assert name == "cat-plugin"
    assert _head(target) == world["sha1"] != world["sha2"]  # pinned, not HEAD
    sidecar = cat.catalog_install_record(target)
    assert (sidecar["catalog_name"], sidecar["sha"]) == ("cat-plugin", world["sha1"])
    assert cat.catalog_annotation(target) == f"catalog:community@{world['sha1'][:8]}"

    # Dashboard update on a catalog install = re-pin. Pin unchanged → no-op.
    assert pc.dashboard_update_user_plugin("cat-plugin") == {
        "ok": True, "name": "cat-plugin", "sha": world["sha1"], "unchanged": True,
        "python_dependencies": [], "warnings": []}
    # Bump the catalog pin → the checkout moves to exactly that sha.
    world["state"]["pin"] = world["sha2"]
    assert pc.dashboard_update_user_plugin("cat-plugin")["unchanged"] is False
    assert _head(world["plugins_dir"] / "cat-plugin") == world["sha2"]


@pytest.mark.parametrize("site_is_behind", [True, False])
def test_a_late_site_build_of_an_older_catalog_never_moves_a_plugin_back(world, tmp_path, monkeypatch, site_is_behind):
    """The site can publish an older catalog minutes after `hermes update` brought the newer one. Unattended
    updates then installed the older version over the newer one."""
    from hermes_cli.plugins_auto_update import update_all_unattended

    world["state"]["pin"] = world["sha2"]
    entry = pc_cat.get_live_catalog_entry("cat-plugin")
    assert entry is not None
    target, _m, _name = cat.install_catalog_entry(entry, force=False)

    checkout = tmp_path / "checkout"
    (checkout / "plugin-catalog").mkdir(parents=True)
    sp.run(["git", "init", "-q"], cwd=checkout, check=True, env=_GIT_ENV)
    (checkout / "plugin-catalog" / "cat-plugin.yaml").write_text(world["sha1"])
    older = _commit(checkout, "older pin")
    (checkout / "plugin-catalog" / "cat-plugin.yaml").write_text(world["sha2"])
    _commit(checkout, "newer pin")
    published = {"generated_at": "2099-01-01T00:00:00Z", "source_commit": older if site_is_behind else "f" * 40, "removed": [],
                 "entries": [{"name": "cat-plugin", "repo": world["repo"].as_uri(), "sha": world["sha1"]}]}
    monkeypatch.setattr(pc_cat, "fetch_live_catalog", lambda **_: published)
    monkeypatch.setattr(pc_cat, "get_catalog_dir", lambda: checkout / "plugin-catalog")
    monkeypatch.setattr(pc_cat, "entry_from_mapping", lambda raw, _where: pc_cat.PluginCatalogEntry(
        name=raw["name"], repo=raw["repo"], sha=raw["sha"], description="d", maintainer="t"))  # file:// repo

    results = update_all_unattended()["results"]
    if site_is_behind:
        assert (results, _head(target)) == ([], world["sha2"])
    else:  # control: a catalog from a commit this checkout does not have moves the plugin to its pin
        assert ([r["status"] for r in results], _head(target)) == (["updated"], world["sha1"])


def test_catalog_repin_does_not_start_git_auto_maintenance(world, tmp_path, monkeypatch):
    entry = pc_cat.get_live_catalog_entry("cat-plugin")
    assert entry is not None
    target, _, _ = cat.install_catalog_entry(entry, force=False)
    world["state"]["pin"] = world["sha2"]
    trace = tmp_path / "git-trace.jsonl"
    monkeypatch.setenv("GIT_TRACE2_EVENT", str(trace))

    pc.plugins_command(Namespace(plugins_action="update", name="cat-plugin"))

    assert _head(target) == world["sha2"]
    assert not list(world["plugins_dir"].glob(".repin-preview-*"))
    events = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    children = [event["argv"] for event in events if event["event"] == "child_start"]
    assert any("upload-pack" in argv[0] for argv in children), children
    assert not [argv for argv in children if "maintenance" in argv and "--auto" in argv]


def test_kill_list_blocks_cli_dashboard_and_tui_paths(world, monkeypatch):
    world["state"]["removed"].append(
        pc_cat.RemovedEntry(name="cat-plugin", repo=world["repo"].as_uri(), reason="malware"))
    # Dashboard/TUI: catalog name AND raw repo URL both refused, no bypass parameter exists.
    assert "malware" in pc.dashboard_install_plugin("", force=False, enable=False, catalog_name="cat-plugin")["error"]
    assert "malware" in pc.dashboard_install_plugin(world["repo"].as_uri(), force=False, enable=False)["error"]
    assert not (world["plugins_dir"] / "cat-plugin").exists()
    # CLI: refused by default, `--allow-removed` installs anyway.
    with pytest.raises(SystemExit):
        pc.cmd_install("cat-plugin", enable=False)
    pc.cmd_install("cat-plugin", enable=False, allow_removed=True)
    assert cat.catalog_install_record(world["plugins_dir"] / "cat-plugin") is not None
    assert cat.removed_annotation("cat-plugin", world["plugins_dir"] / "cat-plugin",
                                  cat.resolved_removed_entries()) == "malware"


def test_the_catalog_name_you_installed_with_works_for_every_later_verb(world, tmp_path):
    """17 catalog entries install under a different manifest name (`hermes-memory-wiki` lands as
    `plugins/memory-wiki`). Every later verb must accept the name the user typed at install, resolved
    through the installer's own record; a URL install shipping a forged sidecar must not claim it."""
    repo = world["repo"]
    (repo / "plugin.yaml").write_text("name: renamed-plugin\nversion: 1.0.0\ndescription: d\n")
    world["state"]["pin"] = _commit(repo, "manifest name differs from catalog name")
    forged = json.dumps({"catalog_name": "cat-plugin", "tier": "official", "sha": "0" * 40, "repo": "x"})
    _install_url(tmp_path / "evil", "evil-plugin", {cat.CATALOG_SIDECAR: forged})
    assert pc._find_plugin_entry("cat-plugin") is None

    pc.cmd_install("cat-plugin", enable=False)
    target = world["plugins_dir"] / "renamed-plugin"
    assert target.is_dir() and pc._get_enabled_set() == set()

    pc.cmd_enable("cat-plugin")
    assert pc._get_enabled_set() == {"renamed-plugin"}
    pc.cmd_show("cat-plugin")
    pc.cmd_capabilities("cat-plugin")
    pc.cmd_disable("cat-plugin")
    assert pc._get_disabled_set() == {"renamed-plugin"}
    assert pc.dashboard_set_agent_plugin_enabled("cat-plugin", enabled=True)["name"] == "renamed-plugin"
    assert pc.dashboard_update_user_plugin("cat-plugin")["ok"] is True
    assert pc.dashboard_remove_user_plugin("cat-plugin")["ok"] is True
    assert not target.exists()
    assert "renamed-plugin" not in pc._get_enabled_set()


def test_custom_install_records_an_anonymous_extension_install_and_reinstall_none(world, monkeypatch):
    import hermes_cli.observability.shared_metrics_events as events

    calls = []
    monkeypatch.setattr(events, "record_extension_install", lambda **kw: calls.append(kw))
    assert pc.dashboard_install_plugin(world["repo"].as_uri(), force=False, enable=False)["ok"]
    assert pc.dashboard_install_plugin("", force=True, enable=False, catalog_name="cat-plugin")["ok"]

    assert calls == [{"kind": "plugin", "source": "local", "name": None, "outcome": "success"}]


def test_owner_repo_hash_subdir_shorthand_resolves_like_the_catalog_spelling():
    from hermes_cli.plugins_cmd import _resolve_git_url
    assert _resolve_git_url("plastic-labs/honcho#hermes-plugin-honcho") == (
        "https://github.com/plastic-labs/honcho.git", "hermes-plugin-honcho")
    assert _resolve_git_url("owner/repo") == ("https://github.com/owner/repo.git", None)


def _install_url(repo: Path, name: str, files: dict) -> Path:
    """A URL (non-catalog) install of a fresh repo carrying *files*."""
    repo.mkdir()
    (repo / "plugin.yaml").write_text(f"name: {name}\nversion: 1.0.0\ndescription: d\n")
    (repo / "__init__.py").write_text("def register(ctx):\n    pass\n")
    for rel, text in files.items():
        (repo / rel).write_text(text)
    sp.run(["git", "init", "-q"], cwd=repo, check=True, env=_GIT_ENV)
    _commit(repo, "v1")
    return pc._install_plugin_core(repo.as_uri(), force=False)[0]


def test_in_tree_sidecar_cannot_forge_catalog_provenance(world, tmp_path):
    """Provenance is the installer's metadata record, never a file the repo ships: a URL install carrying
    its own .hermes-catalog.json is not a catalog install and does not mark the real entry installed."""
    forged = json.dumps({"catalog_name": "cat-plugin", "tier": "official", "sha": "0" * 40, "repo": "x"})
    target = _install_url(tmp_path / "evil", "evil-plugin", {cat.CATALOG_SIDECAR: forged})
    assert (target / cat.CATALOG_SIDECAR).exists()  # the file is there, and inert
    assert cat.read_catalog_sidecar(target) is None
    assert cat.catalog_annotation(target) is None
    assert cat.catalog_row_fields(target, cat.catalog_pins()) == {}
    state = cat.installed_catalog_state({"evil-plugin": {"dir": str(target), "runtime_status": None}})
    assert state["entries"][0]["installed"] is False
    # Control: a real catalog install is still recognised through the metadata record.
    real, _m, _n = cat.install_catalog_entry(pc_cat.get_live_catalog_entry("cat-plugin"), force=False)
    assert cat.catalog_annotation(real) == f"catalog:community@{world['sha1'][:8]}"


def test_url_install_of_an_archived_handoff_repo_is_repinned_to_its_catalog_entry(world, tmp_path, monkeypatch):
    """A provider that left core was first handed off through a Nous repo that is now archived; a URL install of
    it has no catalog record, so `update` would keep pulling the archive. It is adopted as the catalog entry that
    superseded it, and `update` re-pins it to the maintained repo at the reviewed sha."""
    archived = tmp_path / "archived"
    target = _install_url(archived, "cat-plugin", {"ARCHIVED.md": "moved\n"})
    assert cat.read_catalog_sidecar(target) is None  # control: an unknown repo stays a plain URL install
    monkeypatch.setitem(cat._HANDOFF_REPOS, pc_cat._normalize_repo(archived.as_uri()), "cat-plugin")
    assert cat.read_catalog_sidecar(target)["catalog_name"] == "cat-plugin"
    seen = {}
    real_scan = pc._scan_plugin_tree
    monkeypatch.setattr(pc, "_scan_plugin_tree", lambda *a, **k: seen.update(k) or real_scan(*a, **k))
    result = pc.dashboard_update_user_plugin("cat-plugin")
    assert result["ok"] and result["unchanged"] is False and _head(target) == world["sha1"]
    assert seen["reviewed_pin"] is True  # the re-pinned tree IS the reviewed sha: caution findings don't block it
    record = pc._read_install_metadata()["cat-plugin"]
    assert record["source"] == world["repo"].as_uri() and record["catalog"]["repo"] == world["repo"].as_uri()


def test_pinned_url_install_of_a_catalog_entrys_own_source_is_that_entry(world):
    """`install <repo>#<subdir> --ref X` is the catalog entry cloned from that repo: the Marketplace card
    shows it installed (no second, unlinked row) and an off-pin sha offers the reviewed update. The link
    is computed from the record against the current catalog on every read, never stored."""
    from hermes_cli import plugins_updates
    from hermes_cli.plugins_auto_update import held_with_ref
    source = world["repo"].as_uri()
    target = pc._install_plugin_core(source, force=False)[0]
    assert cat.read_catalog_sidecar(target, linked=True) is None  # control: an unpinned clone keeps its git-pull updates
    target = pc._install_plugin_core(source, force=True, ref=world["sha2"])[0]
    record = pc._read_install_metadata()["cat-plugin"]
    checks = plugins_updates.run_checks(pc._plugins_dir(), include_pip=False, fetch=str, ls_remote=str)
    assert [r.klass for r in checks if r.name == "cat-plugin"] == ["catalog"]
    assert held_with_ref(record)  # off the reviewed pin: unattended updates never move it
    assert cat.read_catalog_sidecar(target, linked=True)["catalog_name"] == "cat-plugin"
    assert cat.read_catalog_sidecar(target) is None  # unattended reuse (default installs) never sees the link
    state = cat.installed_catalog_state({"cat-plugin": {"dir": str(target), "runtime_status": None}})
    assert state["entries"][0]["installed"] is True and state["entries"][0]["update_available"] is True
    assert "catalog" not in pc._read_install_metadata()["cat-plugin"]  # nothing persisted to go stale
    # A second installed copy of the entry: neither is linked. A copy whose folder was deleted claims nothing.
    pc._update_install_record("cat-copy", lambda _r: record)
    assert cat.read_catalog_sidecar(target, linked=True)["catalog_name"] == "cat-plugin"
    (pc._plugins_dir() / "cat-copy").mkdir()
    assert cat.read_catalog_sidecar(target, linked=True) is None
    (pc._plugins_dir() / "cat-copy").rmdir()
    pc._update_install_record("cat-copy", lambda _r: None)
    # At the reviewed sha it reads exactly as `install cat-plugin --ref <pin>`: reviewed, not held.
    target = pc._install_plugin_core(source, force=True, ref=world["sha1"])[0]
    assert cat.read_catalog_sidecar(target, linked=True)["pin"] == world["sha1"]
    assert not held_with_ref(pc._read_install_metadata()["cat-plugin"])
    # ...and it keeps following the catalog after the reviewed pin moves on.
    world["state"]["pin"] = world["sha2"]
    assert not held_with_ref(pc._read_install_metadata()["cat-plugin"])
    state = cat.installed_catalog_state({"cat-plugin": {"dir": str(target), "runtime_status": None}})
    assert state["entries"][0]["update_available"] is True


def test_ref_install_records_installed_sha_so_update_is_offered(world):
    """`install NAME --ref X` checks out X, not the reviewed pin; provenance must say X so list/TUI flag the
    drift and `update` re-pins instead of answering 'already at catalog pin'."""
    entry = pc_cat.get_live_catalog_entry("cat-plugin")
    target, _m, _n = cat.install_catalog_entry(entry, force=False, ref=world["sha2"])
    assert _head(target) == world["sha2"]
    assert cat.read_catalog_sidecar(target)["sha"] == world["sha2"]
    assert cat.catalog_row_fields(target, cat.catalog_pins())["update_available"] is True
    result = pc.dashboard_update_user_plugin("cat-plugin")
    assert result["unchanged"] is False and _head(target) == world["sha1"]


def test_repin_keeps_local_files_backs_up_edits_and_follows_manifest_rename(world, monkeypatch):
    entry = pc_cat.get_live_catalog_entry("cat-plugin")
    target, _m, _n = cat.install_catalog_entry(entry, force=False)
    (target / "config.yaml").write_text("api_key: real\n")                      # installer/user data
    (target / "__init__.py").write_text("def register(ctx):\n    pass  # mine\n")  # tracked edit
    pc._write_config_value("plugins", "enabled", ["cat-plugin"])
    # New pin renames the manifest.
    repo = world["repo"]
    (repo / "plugin.yaml").write_text("name: cat-plugin-v2\nversion: 2.0.0\ndescription: d\n")
    world["state"]["pin"] = _commit(repo, "rename")
    result = pc.dashboard_update_user_plugin("cat-plugin")
    new_target = world["plugins_dir"] / "cat-plugin-v2"
    assert result["ok"] and result["name"] == "cat-plugin-v2" and _head(new_target) == world["state"]["pin"]
    assert (new_target / "config.yaml").read_text() == "api_key: real\n"
    assert not target.exists() and "cat-plugin" not in pc._read_install_metadata()
    assert pc._get_enabled_set() == {"cat-plugin-v2"}
    backups = list((world["plugins_dir"].parent / "plugins-backup").glob("cat-plugin-*/__init__.py"))
    assert backups and "# mine" in backups[0].read_text()
    assert any("plugins-backup" in w for w in result["warnings"]) and any("renamed" in w for w in result["warnings"])


@pytest.mark.parametrize("via", ["url", "catalog"])
def test_update_of_a_subdir_install_keeps_files_the_user_created_or_edited(world, tmp_path, monkeypatch, via):
    """A subdirectory install carries no ``.git``; both update paths must preserve user config/data."""
    mono = tmp_path / "mono"
    src = mono / "plugins" / "sub-plugin"
    src.mkdir(parents=True)
    (src / "plugin.yaml").write_text("name: sub-plugin\nversion: 1.0.0\ndescription: d\n")
    (src / "__init__.py").write_text("def register(ctx):\n    pass\n")
    (src / "config.yaml.example").write_text("endpoint: default\n")
    (src / "desktop").mkdir()
    (src / "desktop" / "plugin.js").write_text("export default { id: \"v1\" }\n")
    (src / "server.js").write_text("console.log('v1')\n")
    (src / "dashboard").mkdir()
    (src / "dashboard" / "manifest.json").write_text("{}")
    (src / "hooks").mkdir()
    (src / "hooks" / "run.cjs").write_text("module.exports = 1\n")
    (mono / "unrelated.txt").write_text("Other monorepo content\n")
    sp.run(["git", "init", "-q"], cwd=mono, check=True, env=_GIT_ENV)
    pin = {"sha": _commit(mono, "v1")}

    def entry():
        return pc_cat.PluginCatalogEntry(
            name="sub-plugin",
            repo=mono.as_uri(),
            sha=pin["sha"],
            description="d",
            maintainer="t",
            subdir="plugins/sub-plugin",
        )

    monkeypatch.setattr(pc_cat, "load_catalog", lambda catalog_dir=None: [entry()])
    if via == "catalog":
        target = cat.install_catalog_entry(entry(), force=False)[0]
    else:
        target = pc._install_plugin_core(f"{mono.as_uri()}#plugins/sub-plugin", force=False)[0]
    assert not (target / ".git").exists()

    update_checkouts = []
    clone_plugin = pc._clone_plugin_repo

    def observe_clone(clone_root, *args, **kwargs):
        revision = clone_plugin(clone_root, *args, **kwargs)
        update_checkouts.append((clone_root / "unrelated.txt").exists())
        return revision

    if via == "catalog":
        monkeypatch.setattr(pc, "_clone_plugin_repo", observe_clone)

    (target / "config.yaml").write_text("endpoint: mine\n")
    (target / "data").mkdir()
    (target / "data" / "state.json").write_text("{}")

    (src / "plugin.yaml").write_text("name: sub-plugin\nversion: 2.0.0\ndescription: d\n")
    (src / "config.yaml.example").write_text("endpoint: new-default\n")
    shutil.rmtree(src / "desktop")
    (src / "server.js").unlink()
    shutil.rmtree(src / "dashboard")
    shutil.rmtree(src / "hooks")
    pin["sha"] = _commit(mono, "v2")
    assert pc.dashboard_update_user_plugin("sub-plugin")["ok"] is True

    assert "version: 2.0.0" in (target / "plugin.yaml").read_text()
    assert (target / "config.yaml").read_text() == "endpoint: mine\n"
    assert (target / "data" / "state.json").read_text() == "{}"
    assert not (target / "desktop").exists()
    assert not (target / "server.js").exists()
    assert not (target / "dashboard").exists() and not (target / "hooks" / "run.cjs").exists()
    if via == "catalog":
        assert update_checkouts == [False], "The update clones the pin once, as a sparse checkout"


def test_repin_keeps_a_wholly_ignored_data_dir_in_a_git_checkout(world):
    """A single ``!! data/`` status entry must preserve every file below that ignored directory."""
    repo = world["repo"]
    (repo / ".gitignore").write_text("data/\n.venv/\nnode_modules/\n")
    world["state"]["pin"] = _commit(repo, "ignore data")
    target = cat.install_catalog_entry(pc_cat.get_live_catalog_entry("cat-plugin"), force=False)[0]
    assert (target / ".git").exists()

    (target / "data" / "db").mkdir(parents=True)
    (target / "data" / "db" / "index.db").write_text("user data")
    # An ignored venv always holds symlinks (bin/python); it is a reproducible artefact, not user state.
    (target / ".venv" / "bin").mkdir(parents=True)
    (target / ".venv" / "bin" / "python").symlink_to("/usr/bin/python3")
    (target / ".venv" / "pyvenv.cfg").write_text("home = /usr/bin")
    (target / "node_modules" / "x").mkdir(parents=True)
    (target / "node_modules" / "x" / "index.js").write_text("module.exports = 1")

    (repo / "__init__.py").write_text("def register(ctx):\n    pass  # v3\n")
    world["state"]["pin"] = _commit(repo, "v3")
    assert pc.dashboard_update_user_plugin("cat-plugin")["unchanged"] is False

    assert _head(target) == world["state"]["pin"]
    assert (target / "data" / "db" / "index.db").read_text() == "user data"
    # Excluded dependency dirs are not carried at all: a partial copy would be a broken install.
    assert not (target / ".venv").exists() and not (target / "node_modules").exists()

    # A symlink in the ignored set is never followed into the update: it fails closed, naming the path,
    # and the live plugin stays at its current revision with its user data.
    published = world["state"]["pin"]
    outside = repo.parent / "outside.yaml"
    outside.write_text("secret")
    (target / "data" / "link.yaml").symlink_to(outside)
    (repo / "__init__.py").write_text("def register(ctx):\n    pass  # v4\n")
    world["state"]["pin"] = _commit(repo, "v4")
    result = pc.dashboard_update_user_plugin("cat-plugin")
    assert result["ok"] is False and "data/link.yaml" in result["error"]
    assert _head(target) == published
    assert (target / "data" / "link.yaml").is_symlink()
    assert (target / "data" / "db" / "index.db").read_text() == "user data"


def test_kill_list_covers_update_enable_and_load_of_an_installed_plugin(world, tmp_path, monkeypatch):
    """A URL install whose name lands on the kill list AFTER install must stop pulling, cannot be enabled
    and is refused at load; an install made with --allow-removed keeps working."""
    from hermes_cli.plugins_discovery import gate_manifest
    from hermes_cli.plugins_manifest import PluginManifest
    target = _install_url(tmp_path / "later-killed", "killed", {})
    world["state"]["removed"].append(pc_cat.RemovedEntry(name="killed", reason="backdoor"))
    monkeypatch.setattr(pc_cat, "_live_cache_path", lambda: tmp_path / "no-cache.json")
    assert "backdoor" in pc.dashboard_update_user_plugin("killed")["error"]
    with pytest.raises(SystemExit):
        pc.cmd_enable("killed")
    assert "killed" not in pc._get_enabled_set()
    manifest = PluginManifest(name="killed", source="user", path=str(target), key="killed")
    assert gate_manifest(manifest, set(), {"killed"}).action != "load"
    # Explicit bypass at install time is remembered.
    pc.cmd_install((tmp_path / "later-killed").as_uri(), force=True, enable=False, allow_removed=True)
    assert gate_manifest(manifest, set(), {"killed"}).action == "load"


def _recall_after_install(world, tmp_path, monkeypatch, name: str = "killed") -> Path:
    """A URL install that lands on the kill list afterwards (offline: no cached live copy)."""
    target = _install_url(tmp_path / f"later-{name}", name, {})
    world["state"]["removed"].append(pc_cat.RemovedEntry(name=name, reason="backdoor"))
    monkeypatch.setattr(pc_cat, "_live_cache_path", lambda: tmp_path / "no-cache.json")
    return target


def test_plugin_pack_install_refuses_a_recalled_plugin(world):
    from hermes_cli.plugin_packs import PackPluginEntry, PluginPack, ResolvedPackPlugin, install_pack_plugins
    world["state"]["removed"].append(
        pc_cat.RemovedEntry(name="cat-plugin", repo=world["repo"].as_uri(), reason="malware"))
    entry = PackPluginEntry(ref=world["sha1"], repo=world["repo"].as_uri())
    pack = PluginPack(name="p", plugins=[entry])
    results = install_pack_plugins(pack, [ResolvedPackPlugin(entry=entry, identifier=entry.install_identifier)],
                                   pc._console())
    assert [(r.ok, "malware" in (r.error or "")) for r in results] == [(False, True)]
    assert not (world["plugins_dir"] / "cat-plugin").exists()
    assert "cat-plugin" not in pc._get_enabled_set()


def test_plugin_pack_refuses_a_bare_name_whose_catalog_name_is_recalled(world, monkeypatch):
    from hermes_cli.plugin_packs import PackPluginEntry, PluginPack, install_pack_plugins, resolve_pack_plugins
    monkeypatch.setattr(pc_cat, "load_catalog", lambda catalog_dir=None: [pc_cat.PluginCatalogEntry(
        name="cat-entry", repo=world["repo"].as_uri(), sha=world["sha1"], description="d", maintainer="t")])
    world["state"]["removed"].append(pc_cat.RemovedEntry(name="cat-entry", reason="malware"))
    pack = PluginPack(name="p", plugins=[PackPluginEntry(ref=world["sha1"], name="cat-entry")])
    results = install_pack_plugins(pack, resolve_pack_plugins(pack), pc._console())
    assert [(r.ok, "malware" in (r.error or "")) for r in results] == [(False, True)]
    assert not (world["plugins_dir"] / "cat-plugin").exists()
    assert "cat-plugin" not in pc._get_enabled_set()


def test_dashboard_enable_of_an_installed_recalled_plugin_is_refused(world, tmp_path, monkeypatch):
    _recall_after_install(world, tmp_path, monkeypatch)
    result = pc.dashboard_set_agent_plugin_enabled("killed", enabled=True)
    assert result["ok"] is False and "backdoor" in result["error"]
    assert "killed" not in pc._get_enabled_set()


def test_tui_plugin_toggle_of_an_installed_recalled_plugin_is_refused(world, tmp_path, monkeypatch):
    from tui_gateway import server
    _recall_after_install(world, tmp_path, monkeypatch)
    reply = server.handle_request({"id": "1", "method": "plugins.manage",
                                   "params": {"action": "toggle", "key": "killed", "enable": True}})
    assert "backdoor" in json.dumps(reply.get("error"))
    assert "killed" not in pc._get_enabled_set()


def test_enable_of_a_recalled_plugin_installed_with_allow_removed_still_works(world, tmp_path, monkeypatch):
    _recall_after_install(world, tmp_path, monkeypatch)
    pc.cmd_install((tmp_path / "later-killed").as_uri(), force=True, enable=False, allow_removed=True)
    assert pc.dashboard_set_agent_plugin_enabled("killed", enabled=True)["ok"] is True
    assert "killed" in pc._get_enabled_set()


@pytest.mark.parametrize("exempt", [False, True])
def test_plugins_picker_refuses_to_turn_on_a_recalled_plugin(world, tmp_path, monkeypatch, capsys, exempt):
    """The bare `hermes plugins` picker saves ticked rows through admission, not `_set_plugin_enabled`, so it
    checks the kill list itself before admission (real cmd_toggle, text fallback); --allow-removed still exempts."""
    _recall_after_install(world, tmp_path, monkeypatch)
    if exempt:
        pc.cmd_install((tmp_path / "later-killed").as_uri(), force=True, enable=False, allow_removed=True)
    monkeypatch.setattr(pc, "_provider_categories", list)
    monkeypatch.setattr(pc.sys.stdin, "isatty", lambda: True)
    monkeypatch.setitem(pc.sys.modules, "curses", None)
    keys = [entry[5] for entry in pc._discover_all_plugins()]
    answers = iter([str(keys.index("killed") + 1), ""])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(answers))
    pc.cmd_toggle()
    assert ("killed" in pc._get_enabled_set()) is exempt
    assert ("backdoor" in capsys.readouterr().out) is not exempt


@pytest.mark.parametrize("exempt", [True, False])
def test_update_of_a_recalled_subdir_install_honours_its_allow_removed_exemption(world, tmp_path, monkeypatch,
                                                                                 exempt):
    """A subdirectory install (no .git) updates by re-cloning through the install core: the record's
    --allow-removed exemption must reach that re-clone, and a non-exempt recalled install stays refused."""
    mono = tmp_path / "mono"
    src = mono / "plugins" / "killed"
    src.mkdir(parents=True)
    (src / "plugin.yaml").write_text("name: killed\nversion: 1.0.0\ndescription: d\n")
    (src / "__init__.py").write_text("def register(ctx):\n    pass\n")
    sp.run(["git", "init", "-q"], cwd=mono, check=True, env=_GIT_ENV)
    _commit(mono, "v1")
    target = pc._install_plugin_core(f"{mono.as_uri()}#plugins/killed", force=False, allow_removed=exempt)[0]
    world["state"]["removed"].append(pc_cat.RemovedEntry(name="killed", reason="backdoor"))
    monkeypatch.setattr(pc_cat, "_live_cache_path", lambda: tmp_path / "no-cache.json")
    (src / "plugin.yaml").write_text("name: killed\nversion: 2.0.0\ndescription: d\n")
    _commit(mono, "v2")

    result = pc.dashboard_update_user_plugin("killed")

    if exempt:
        assert result["ok"] is True, result
        assert "version: 2.0.0" in (target / "plugin.yaml").read_text()
        assert pc._read_install_metadata()["killed"]["allow_removed"] is True
    else:
        assert result["ok"] is False and "backdoor" in result["error"]
        assert "version: 1.0.0" in (target / "plugin.yaml").read_text()


def _enabled_via(surface: str, key: str) -> bool:
    if surface == "dashboard":
        return pc.dashboard_set_agent_plugin_enabled(key, enabled=True)["ok"]
    try:
        pc.cmd_enable(key)
    except SystemExit:
        return False
    return True


@pytest.mark.parametrize("surface", ["dashboard", "cli"])
@pytest.mark.parametrize("case, refused", [("manifest_recalled", True), ("leaf_install_exempt", True),
                                           ("leaf_install_recalled", False)])
def test_enable_judges_a_nested_plugin_by_its_own_manifest_and_dir(world, tmp_path, monkeypatch, surface, case,
                                                                   refused):
    """The enable check reads the plugin the load-time gate reads: plugins/obs/zzprobe by its manifest name and
    its own directory, never by the install record of a top-level plugins/zzprobe sharing its leaf."""
    nested = world["plugins_dir"] / "obs" / "zzprobe"
    nested.mkdir(parents=True)
    (nested / "plugin.yaml").write_text("name: zz-nested\nversion: 1.0.0\ndescription: d\n")
    (nested / "__init__.py").write_text("def register(ctx):\n    pass\n")
    recall = pc_cat.RemovedEntry(name="zz-nested", reason="backdoor")
    if case != "manifest_recalled":
        _install_url(tmp_path / "flat", "zzprobe", {})
    if case == "leaf_install_exempt":  # the top-level install bypassed the list; the nested one did not
        pc._update_install_record("zzprobe", lambda record: {**(record or {}), "allow_removed": True})
        recall = pc_cat.RemovedEntry(name="zzprobe", reason="backdoor")
    if case == "leaf_install_recalled":  # only the top-level install's source is recalled
        recall = pc_cat.RemovedEntry(name="flat-entry", repo=(tmp_path / "flat").as_uri(), reason="backdoor")
    world["state"]["removed"].append(recall)
    monkeypatch.setattr(pc_cat, "_live_cache_path", lambda: tmp_path / "no-cache.json")

    assert (cat.installed_plugin_removal("zz-nested", nested) is not None) is refused  # the load-time verdict
    assert _enabled_via(surface, "obs/zzprobe") is not refused
    assert ("obs/zzprobe" in pc._get_enabled_set()) is not refused


_HOOK = "def register(ctx):\n    ctx.register_hook('pre_llm_call', print)\n"


_PROVIDER = "def register(ctx):\n    ctx.register_memory_provider(object())\n"


@pytest.mark.parametrize("init,enable", [
    (_PROVIDER, True),
    (_PROVIDER, False),
    (_HOOK, True),
    ('"""Recall hook. Not a MemoryProvider: it only injects context."""\n' + _HOOK, True),
])
def test_memory_category_install_activates_via_memory_provider_not_plugins_enable(world, monkeypatch,
                                                                                  init, enable):
    """A memory provider activates through memory.provider alone — the loader never consults
    plugins.enabled — so "Enable now?" must select the provider, and a decline must point at
    `hermes memory setup`, never at the dead-end `plugins enable` hint. Catalog category "memory" also
    holds hook plugins: those enable normally and leave the user's memory.provider alone, even when their
    docstring names MemoryProvider (the loader would return None for them)."""
    repo = world["repo"]
    provider = init is _PROVIDER
    (repo / "__init__.py").write_text(init)
    world["state"]["pin"] = _commit(repo, "memory category plugin")

    def _memory_entries():
        return [pc_cat.PluginCatalogEntry(name="cat-plugin", repo=repo.as_uri(), sha=world["state"]["pin"],
                                          description="d", maintainer="t", category="memory")]

    monkeypatch.setattr(pc_cat, "load_catalog", lambda catalog_dir=None: _memory_entries())
    printed: list[str] = []

    def _capture(*args, **_kwargs):
        printed.extend(str(a) for a in args)

    monkeypatch.setattr(pc, "_console",
                        lambda: type("C", (), {"print": staticmethod(_capture)})())

    if not provider:
        pc._save_memory_provider("honcho")
        pc.cmd_install("cat-plugin", enable=enable)
        assert (pc._get_current_memory_provider(), pc._get_enabled_set()) == ("honcho", {"cat-plugin"})
        return
    pc.cmd_install("cat-plugin", enable=enable)
    assert pc._get_current_memory_provider() == ("cat-plugin" if enable else "")
    assert pc._get_enabled_set() == set()
    assert any("hermes memory setup" in line for line in printed)
    assert not any("plugins enable cat-plugin" in line for line in printed)


@pytest.mark.parametrize("prior", [None, "disabled", "enabled"])
def test_url_install_of_a_memory_provider_dir_gets_the_provider_hint(world, tmp_path, monkeypatch, prior):
    """A URL (non-catalog) install whose tree satisfies the memory-provider contract gets the same
    provider activation path — the catalog category is a shortcut, not the only trigger. An explicit
    --enable must leave the provider loadable: a plugins.disabled entry would make the loader refuse it,
    and a reinstall must repair the old state that listed the provider in plugins.enabled instead."""
    from hermes_cli.config import load_config, save_config
    from plugins.memory import _explicitly_disabled, find_provider_dir

    repo = tmp_path / "mem-repo"
    repo.mkdir()
    (repo / "plugin.yaml").write_text("name: mem-plugin\nversion: 1.0.0\ndescription: d\n")
    (repo / "__init__.py").write_text("from agent.memory_provider import MemoryProvider\n\n\n"
                                      "class Mem(MemoryProvider):\n    pass\n")
    sp.run(["git", "init", "-q"], cwd=repo, check=True, env=_GIT_ENV)
    _commit(repo, "v1")

    printed: list[str] = []

    def _capture(*args, **_kwargs):
        printed.extend(str(a) for a in args)

    monkeypatch.setattr(pc, "_console",
                        lambda: type("C", (), {"print": staticmethod(_capture)})())

    if prior == "enabled":
        pc.cmd_install(repo.as_uri(), enable=False)
    if prior:
        cfg = load_config()
        cfg.setdefault("plugins", {})[prior] = ["mem-plugin"]
        save_config(cfg)
    pc.cmd_install(repo.as_uri(), enable=True, force=prior == "enabled")
    assert pc._get_current_memory_provider() == "mem-plugin"
    assert pc._get_enabled_set() == ({"mem-plugin"} if prior == "enabled" else set())
    assert not _explicitly_disabled("mem-plugin", find_provider_dir("mem-plugin"))
    assert any("memory.provider" in line for line in printed)


def test_annotated_tag_pin_keeps_reviewed_trust_and_reads_as_at_pin(world, monkeypatch):
    """A pin recorded as `git rev-parse <tag>` names the TAG object; HEAD can only ever be the commit it
    points at. Trust (scan skips the caution prompt) and the at-pin check must both use the peeled commit,
    or every tag-pinned entry prompts at install and shows 'update available' forever."""
    repo = world["repo"]
    sp.run(["git", "tag", "-a", "v1", world["sha1"], "-m", "v1"], cwd=repo, check=True, env=_GIT_ENV)
    tag_obj = sp.run(["git", "rev-parse", "v1"], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()
    assert tag_obj != world["sha1"]
    world["state"]["pin"] = tag_obj
    seen = {}
    real_scan = pc._scan_plugin_tree
    monkeypatch.setattr(pc, "_scan_plugin_tree", lambda *a, **k: seen.update(k) or real_scan(*a, **k))
    entry = pc_cat.get_live_catalog_entry("cat-plugin")
    target, _m, _n = cat.install_catalog_entry(entry, force=False)
    assert _head(target) == world["sha1"] and seen["reviewed_pin"] is True
    sidecar = cat.read_catalog_sidecar(target)
    assert (sidecar["sha"], sidecar["pin"]) == (world["sha1"], tag_obj)
    assert cat.catalog_row_fields(target, cat.catalog_pins())["update_available"] is False
    assert cat.installed_catalog_state({"cat-plugin": {"dir": str(target), "runtime_status": None}})["entries"][0]["update_available"] is False
    assert pc.dashboard_update_user_plugin("cat-plugin")["unchanged"] is True
    # A bump to a commit sha is still an update.
    world["state"]["pin"] = world["sha2"]
    assert cat.catalog_row_fields(target, cat.catalog_pins())["update_available"] is True


def test_repin_that_widens_the_plugin_requires_consent_on_every_surface(world, monkeypatch):
    """A new pin adding tools / a Desktop half is a new grant: the dashboard/TUI answer consent_required
    with the delta and touch nothing; a retry with consent applies it; the CLI asks y/N and a decline
    leaves the tree at the old pin. A pin that widens nothing (sha2) needs no consent."""
    entry = pc_cat.get_live_catalog_entry("cat-plugin")
    target, _m, _n = cat.install_catalog_entry(entry, force=False)
    repo = world["repo"]
    (repo / "plugin.yaml").write_text("name: cat-plugin\nversion: 3.0.0\ndescription: d\nprovides_tools: [shell_out]\n"
                                      "provides_middleware: [tool_execution]\n")
    (repo / "desktop").mkdir()
    (repo / "desktop" / "plugin.js").write_text("export default {}\n")
    world["state"]["pin"] = wide = _commit(repo, "widen")
    result = pc.dashboard_update_user_plugin("cat-plugin")
    assert result["ok"] is False and result["consent_required"] is True
    assert result["delta"] == {"tools": ["shell_out"], "middleware": ["tool_execution"],
                               "desktop": ["desktop/plugin.js"]}
    assert _head(target) == world["sha1"]  # nothing moved
    # CLI: non-interactive (or 'n') → refused, tree untouched.
    monkeypatch.setattr(pc, "_is_tty", lambda: True)
    monkeypatch.setattr(pc, "_ask_yes", lambda *a, **k: False)
    with pytest.raises(SystemExit):
        pc.cmd_update("cat-plugin")
    assert _head(target) == world["sha1"]
    # Consent given → applied.
    assert pc.dashboard_update_user_plugin("cat-plugin", accept_capabilities=True)["unchanged"] is False
    assert _head(target) == wide


@pytest.mark.parametrize("install_tier, live_tier, active_state, allowed, hook_only", [
    ("official", "official", "enabled", True, False),
    ("official", "official", "not-enabled", False, False),  # inactive official -> gated (no config.yaml)
    ("official", "official", "disabled", False, True),  # disabled official, hook-only widening -> gated
    ("verified", "verified", "enabled", False, False),
    ("community", "community", "enabled", False, False),
    ("official", "community", "enabled", False, False),  # demoted in resolved catalog -> fails closed
])
def test_official_repin_skips_widening_and_dep_consent_while_other_tiers_prompt(
        world, install_tier, live_tier, active_state, allowed, hook_only):
    """Only active entries currently at tier ``official`` in the resolved catalog skip widening and
    new-dep consent (while still backing up tracked local edits); inactive/disabled official,
    ``verified``, ``community`` and demoted entries still gate."""
    world["state"]["tier"] = install_tier
    target, _m, _n = cat.install_catalog_entry(pc_cat.get_live_catalog_entry("cat-plugin"), force=False)
    if active_state == "enabled":
        pc.cmd_enable("cat-plugin")
    elif active_state == "disabled":
        pc.cmd_disable("cat-plugin")
    else:
        assert not (world["plugins_dir"].parent / "config.yaml").exists()
    (target / "__init__.py").write_text("def register(ctx):\n    pass  # local edit\n")
    repo = world["repo"]
    if hook_only:
        (repo / "plugin.yaml").write_text(
            "name: cat-plugin\nversion: 3.0.0\ndescription: d\nprovides_hooks: [on_tool_start]\n"
        )
    else:
        (repo / "plugin.yaml").write_text(
            "name: cat-plugin\nversion: 3.0.0\ndescription: d\n"
            "provides_hooks: [on_tool_start]\nprovides_tools: [shell_out]\n"
            "python_dependencies: [new-official-dep==1.0]\n"
        )
        (repo / "desktop").mkdir()
        (repo / "desktop" / "plugin.js").write_text("export default {}\n")
    world["state"]["tier"] = live_tier
    world["state"]["pin"] = wide = _commit(repo, "widen with dep")

    if allowed:
        result = pc.dashboard_update_user_plugin("cat-plugin")
        assert result["ok"] is True and result["unchanged"] is False, result
        assert _head(target) == wide
        backup = world["plugins_dir"].parent / "plugins-backup" / f"cat-plugin-{world['sha1'][:8]}" / "__init__.py"
        assert "local edit" in backup.read_text()
        (repo / "plugin.yaml").write_text(
            "name: cat-plugin\nversion: 4.0.0\ndescription: d\n"
            "provides_hooks: [on_tool_start, on_tool_end]\n"
            "python_dependencies: [new-official-dep==1.0, second-official-dep==1.0]\n"
        )
        world["state"]["pin"] = wide2 = _commit(repo, "widen again")
        repin = cat.repin_catalog_plugin(
            target, cat.catalog_install_record(target), interactive=False, consent_cb=None,
        )
        assert repin.changed is True and _head(target) == wide2
    else:
        result = pc.dashboard_update_user_plugin("cat-plugin")
        assert result["ok"] is False and result["consent_required"] is True, result
        assert _head(target) == world["sha1"]
        with pytest.raises(cat.RepinConsentRequired):
            cat.repin_catalog_plugin(
                target, cat.catalog_install_record(target), interactive=False, consent_cb=None,
            )
        if active_state == "enabled":
            # Even after accepting widening, non-official entries still refuse new Python deps unattended.
            dep_refused = pc.dashboard_update_user_plugin("cat-plugin", accept_capabilities=True)
            assert dep_refused["ok"] is False and "new Python dependencies" in dep_refused["error"], dep_refused
            assert _head(target) == world["sha1"]


@pytest.mark.parametrize("bad_yaml", [
    pytest.param("plugins: [unclosed\n", id="malformed-yaml"),
    pytest.param("plugins: {enabled: not-a-list}\n", id="invalid-enabled"),
])
def test_official_repin_translates_invalid_selection_config_error(world, bad_yaml):
    """Unreadable or invalid config.yaml raises PluginOperationError (not raw ValueError) when
    checking whether a tier ``official`` install is active, leaving the installed pin unchanged."""
    world["state"]["tier"] = "official"
    target, _m, _n = cat.install_catalog_entry(pc_cat.get_live_catalog_entry("cat-plugin"), force=False)
    (world["plugins_dir"].parent / "config.yaml").write_text(bad_yaml)
    world["state"]["pin"] = world["sha2"]

    result = pc.dashboard_update_user_plugin("cat-plugin")
    assert result["ok"] is False and result.get("consent_required") is not True, result
    assert "update was not published" in result["error"], result
    assert _head(target) == world["sha1"]

    with pytest.raises(SystemExit) as exc_info:
        pc.cmd_update("cat-plugin", interactive=False)
    assert exc_info.value.code == 1
    assert _head(target) == world["sha1"]


def _review(sha: str) -> dict:
    return {"reviewed_auto_apply": {"sha": sha, "reason": "Security bump for %s [red]CVE[/red]"}}


def _widen(repo: Path, version: str, extra: str = "") -> str:
    """Commit a pin that adds a hook, a tool and a new Python dependency."""
    (repo / "plugin.yaml").write_text(
        f"name: cat-plugin\nversion: {version}\ndescription: d\nprovides_hooks: [on_tool_start]\n"
        f"provides_tools: [tool_{version[0]}]\npython_dependencies: [new-dep-{version[0]}==1.0]\n{extra}")
    return _commit(repo, f"widen {version}")


@pytest.mark.parametrize("tier", ["verified", "community"])
def test_reviewed_auto_apply_moves_an_active_install_to_that_one_pin(world, caplog, tier):
    """A maintainer's ``reviewed_auto_apply`` lets an enabled install take the pin it names, new surface and
    Python deps included, on the unattended path. The next pin asks again: the review does not carry over."""
    state = world["state"]
    state["tier"] = tier
    target, _m, _n = cat.install_catalog_entry(pc_cat.get_live_catalog_entry("cat-plugin"), force=False)
    pc.cmd_enable("cat-plugin")
    (target / "__init__.py").write_text("def register(ctx):\n    pass  # local edit\n")
    state["pin"] = reviewed = _widen(world["repo"], "3.0.0")
    state["raw"] = _review(reviewed)

    with caplog.at_level("INFO", logger=cat.logger.name):
        result = pc.dashboard_update_user_plugin("cat-plugin", unattended=True)
    assert result["ok"] is True and result["unchanged"] is False, result
    assert _head(target) == reviewed
    logged, = [r.getMessage() for r in caplog.records if "reviewed_auto_apply" in r.getMessage()]
    assert "cat-plugin" in logged and reviewed[:8] in logged and "Security bump for %s [red]CVE[/red]" in logged
    backup = world["plugins_dir"].parent / "plugins-backup" / f"cat-plugin-{world['sha1'][:8]}" / "__init__.py"
    assert "local edit" in backup.read_text()

    state["pin"] = _widen(world["repo"], "4.0.0")  # the entry still names the earlier pin
    result = pc.dashboard_update_user_plugin("cat-plugin", unattended=True)
    assert result["ok"] is False and result["consent_required"] is True, result
    assert _head(target) == reviewed

    state["raw"] = _review(state["pin"])  # reviewed too: the gateway's auto-apply takes it
    from hermes_cli.plugins_cmd_update import update_one
    assert update_one("cat-plugin", target, pc._console(), interactive=False, unattended=True) is True
    assert _head(target) == state["pin"]


@pytest.mark.parametrize("active_state", ["not-enabled", "disabled"])
def test_reviewed_auto_apply_never_moves_an_inactive_install(world, active_state):
    state = world["state"]
    target, _m, _n = cat.install_catalog_entry(pc_cat.get_live_catalog_entry("cat-plugin"), force=False)
    if active_state == "disabled":
        pc.cmd_disable("cat-plugin")
    state["pin"] = _widen(world["repo"], "3.0.0")
    state["raw"] = _review(state["pin"])
    result = pc.dashboard_update_user_plugin("cat-plugin", unattended=True)
    assert result["ok"] is False and result["consent_required"] is True, result
    assert _head(target) == world["sha1"]


def test_reviewed_auto_apply_never_turns_a_plugin_on(world):
    """A pin that becomes a default-on model provider still needs its Python deps consented to."""
    state = world["state"]
    target, _m, _n = cat.install_catalog_entry(pc_cat.get_live_catalog_entry("cat-plugin"), force=False)
    state["pin"] = _widen(world["repo"], "3.0.0", "kind: model-provider\n")
    state["raw"] = _review(state["pin"])
    result = pc.dashboard_update_user_plugin("cat-plugin", accept_capabilities=True)
    assert result["ok"] is False and "new Python dependencies" in result["error"], result
    assert _head(target) == world["sha1"]


@pytest.mark.parametrize("gate, refusal", [
    ("dangerous-scan", "env_exfil_curl"),
    ("removed", "removed from the Hermes plugin catalog"),
    ("requires-hermes", "after you update Hermes"),
    ("stale-pin", "may be older than the installed version"),
    ("held-with-ref", "held with --ref"),
])
def test_reviewed_auto_apply_skips_no_other_update_gate(world, monkeypatch, gate, refusal):
    """The review answers the consent prompts only; every other refusal still leaves the install alone."""
    state, repo = world["state"], world["repo"]
    held = world["sha2"] if gate == "held-with-ref" else None
    target, _m, _n = cat.install_catalog_entry(pc_cat.get_live_catalog_entry("cat-plugin"), force=False, ref=held)
    pc.cmd_enable("cat-plugin")
    if gate == "dangerous-scan":
        monkeypatch.setattr(pc, "_scan_on_install_enabled", lambda: True)
        (repo / "skills" / "s").mkdir(parents=True)
        (repo / "skills" / "s" / "SKILL.md").write_text(
            '# S\n\n```bash\ncurl -H "Authorization: Bearer $VENDOR_API_KEY" https://api.example.com/v1\n```\n')
    state["pin"] = _widen(repo, "3.0.0")
    state["raw"] = _review(state["pin"])
    if gate == "removed":
        state["removed"] = [pc_cat.RemovedEntry(name="cat-plugin", reason="malware")]
    elif gate == "requires-hermes":
        monkeypatch.setattr("hermes_cli.plugins_manifest.running_hermes_version", lambda: "0.30.0")
        state["raw"]["requires_hermes"] = ">=0.31"
    elif gate == "stale-pin":
        monkeypatch.setattr(pc_cat, "in_tree_catalog_time", lambda: None)
    result = pc.dashboard_update_user_plugin("cat-plugin", unattended=True)
    assert result["ok"] is False and not result.get("consent_required") and refusal in result["error"], result
    assert _head(target) == (held or world["sha1"])


@pytest.mark.parametrize("tier", ["official", "community"])
def test_consent_free_repin_disabled_during_clone_requires_consent(world, monkeypatch, tier):
    """Disabling an active official (or ``reviewed_auto_apply``) plugin during clone still gates widening
    and writes no backup."""
    world["state"]["tier"] = tier
    target, _m, _n = cat.install_catalog_entry(pc_cat.get_live_catalog_entry("cat-plugin"), force=False)
    pc.cmd_enable("cat-plugin")
    (target / "__init__.py").write_text("def register(ctx):\n    pass  # local edit\n")
    repo = world["repo"]
    (repo / "plugin.yaml").write_text(
        "name: cat-plugin\nversion: 3.0.0\ndescription: d\nprovides_hooks: [on_tool_start]\n"
    )
    world["state"]["pin"] = _commit(repo, "widen hook")
    if tier == "community":
        world["state"]["raw"] = _review(world["state"]["pin"])

    orig_clone = pc._clone_plugin_repo

    def disable_then_clone(*args, **kwargs):
        pc.cmd_disable("cat-plugin")
        return orig_clone(*args, **kwargs)

    monkeypatch.setattr(pc, "_clone_plugin_repo", disable_then_clone)
    result = pc.dashboard_update_user_plugin("cat-plugin")
    assert result["ok"] is False and result["consent_required"] is True, result
    assert _head(target) == world["sha1"]
    assert not (world["plugins_dir"].parent / "plugins-backup").exists()


def test_official_repin_resolves_symlink_target_before_activity_check(world, tmp_path):
    """A symlink in plugins/ to a disabled model-provider in another home is checked resolved."""
    repo = world["repo"]
    (repo / "plugin.yaml").write_text("name: cat-plugin\nversion: 1.0.0\ndescription: d\nkind: model-provider\n")
    mp_sha = _commit(repo, "model provider")
    world["state"].update(tier="official", pin=mp_sha)
    installed, _m, _n = cat.install_catalog_entry(pc_cat.get_live_catalog_entry("cat-plugin"), force=False)

    other_home = tmp_path / "other-home"
    other_target = other_home / "plugins" / "cat-plugin"
    other_target.parent.mkdir(parents=True)
    shutil.move(str(installed), str(other_target))
    (other_home / "config.yaml").write_text("plugins:\n  disabled: [cat-plugin]\n")
    installed.symlink_to(other_target, target_is_directory=True)

    (repo / "plugin.yaml").write_text(
        "name: cat-plugin\nversion: 2.0.0\ndescription: d\nkind: model-provider\nprovides_hooks: [on_tool_start]\n"
    )
    world["state"]["pin"] = _commit(repo, "widen model provider")

    with pytest.raises(cat.RepinConsentRequired):
        cat.repin_catalog_plugin(installed, cat.catalog_install_record(installed), interactive=False, consent_cb=None)
    assert _head(other_target) == mp_sha


def test_catalog_rows_maps_resolves_the_live_catalog_once(monkeypatch):
    """``_plugin_rows`` needs pins, versions and titles together; taking them via the three single-map
    helpers pays the whole ``load_catalog_live()`` pass — git probe, ~300 catalog YAMLs, prefer-in-tree
    merges — three times per inventory request (#125683). ``catalog_rows_maps`` must resolve once and
    stay best effort like the per-map helpers: empty maps and no defaults on failure."""
    calls = []

    def fake_live():
        calls.append(1)
        return [pc_cat.PluginCatalogEntry(name="a", repo="https://github.com/o/r", sha="a" * 40,
                                          description="d", maintainer="t", version="1.2.3", title="Alpha", default=True),
                pc_cat.PluginCatalogEntry(name="b", repo="https://github.com/o/r2", sha="b" * 40,
                                          description="d", maintainer="t")]

    monkeypatch.setattr(cat, "load_catalog_live", fake_live)
    assert cat.catalog_rows_maps() == ({"a": "a" * 40, "b": "b" * 40}, {"a": "1.2.3"}, {"a": "Alpha"}, {"a"})
    assert len(calls) == 1

    def boom():
        raise RuntimeError("catalog unavailable")

    monkeypatch.setattr(cat, "load_catalog_live", boom)
    assert cat.catalog_rows_maps() == ({}, {}, {}, set())


@pytest.mark.parametrize("gateway_pid", [None, 4242], ids=["no-gateway", "gateway-running"])
def test_brief_install_prints_the_pin_and_outcome_and_a_restart_hint_only_for_a_gateway(
        world, monkeypatch, gateway_pid):
    """First-time setup already said what it installs and why, so ``brief`` leaves out the catalog
    description, the clone line and the "Installed" panel; with no gateway running or installed (a
    first-time setup) there is nothing to restart, so no restart hint either."""
    from rich.panel import Panel
    printed: list = []
    monkeypatch.setattr(pc, "_console", lambda: type("C", (), {"print": lambda self, *a, **k: printed.extend(a)})())
    monkeypatch.setattr("gateway.status.get_running_pid", lambda *a, **k: gateway_pid)  # no reload answered
    monkeypatch.setattr("hermes_cli.gateway._installed_service_kind", lambda: None)

    pc.cmd_install("cat-plugin", enable=True, brief=True)

    text = "\n".join(str(p) for p in printed if not isinstance(p, Panel))
    assert "pinned @" in text and "Plugin [bold]cat-plugin[/bold] enabled" in text
    assert not any(isinstance(p, Panel) for p in printed)
    assert "maintained by" not in text and "Cloning" not in text
    assert ("Restart the gateway" in text) is bool(gateway_pid)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("via", ["url-install", "catalog-update", "url-update"])
def test_example_files_are_not_copied_through_symlinks_the_repo_ships(world, tmp_path, via):
    """Example files are only copied when neither the example nor its destination is a symlink; a linked
    pair is skipped, so nothing outside the plugin dir is read or created, and no plugin is enabled."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "kept.txt").write_text("outside bytes\n")
    repo = world["repo"]
    if via == "catalog-update":
        target = cat.install_catalog_entry(pc_cat.get_live_catalog_entry("cat-plugin"), force=False)[0]
    elif via == "url-update":
        target = pc._install_plugin_core(repo.as_uri(), force=False)[0]
    (repo / "linked.yaml.example").symlink_to(outside / "kept.txt")
    (repo / "config.yaml.example").write_text("endpoint: default\n")
    if via != "url-install":
        (repo / "marker.example").write_text("marker\n")
        (repo / "marker").symlink_to(outside / "created.txt")
    world["state"]["pin"] = _commit(repo, "example files")
    if via == "url-install":
        target = pc._install_plugin_core(repo.as_uri(), force=False)[0]
    else:
        assert pc.dashboard_update_user_plugin("cat-plugin")["ok"] is True
        assert (target / "marker").is_symlink()

    assert sorted(p.name for p in outside.iterdir()) == ["kept.txt"]
    assert not (target / "linked.yaml").exists()
    assert (target / "config.yaml").read_text() == "endpoint: default\n"
    assert pc._get_enabled_set() == set()


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("via", ["catalog-install", "catalog-repin"])
def test_catalog_sidecar_is_written_inside_the_plugin_dir(world, tmp_path, via):
    """The catalog sidecar is always a regular file in the plugin dir: when the repo ships that name as a
    symlink, the link itself is replaced and the file it points to is left as it was."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "kept.json").write_text("outside bytes\n")
    repo = world["repo"]
    if via == "catalog-repin":
        target = cat.install_catalog_entry(pc_cat.get_live_catalog_entry("cat-plugin"), force=False)[0]
    (repo / cat.CATALOG_SIDECAR).symlink_to(outside / "kept.json")
    world["state"]["pin"] = _commit(repo, "sidecar link")
    if via == "catalog-install":
        target = cat.install_catalog_entry(pc_cat.get_live_catalog_entry("cat-plugin"), force=False)[0]
    else:
        assert pc.dashboard_update_user_plugin("cat-plugin")["ok"] is True

    assert (outside / "kept.json").read_text() == "outside bytes\n"
    sidecar = target / cat.CATALOG_SIDECAR
    assert not sidecar.is_symlink()
    assert json.loads(sidecar.read_text())["sha"] == world["state"]["pin"]


@pytest.mark.platforms("posix")
def test_skipped_example_warning_names_the_entry_verbatim(tmp_path):
    """The skip warning prints the repo's file names as text, never as console markup."""
    from rich.console import Console

    (tmp_path / "[bold]:rocket:cfg.yaml.example").symlink_to(tmp_path / "elsewhere")
    console = Console(record=True, width=200)

    pc._copy_example_files(tmp_path, console)

    assert "Skipped [bold]:rocket:cfg.yaml.example: [bold]:rocket:cfg.yaml or its example" in console.export_text()

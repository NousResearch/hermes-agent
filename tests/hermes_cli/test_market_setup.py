"""Offline CLI catalog setup, with real profiles and no model or Desktop."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import hermes_yaml as yaml
from hermes_cli import (
    agent_catalog,
    plugin_catalog,
    plugins_activation,
    plugins_cmd,
)
from hermes_cli import profile_distribution as dist
from hermes_cli.marketplace import lifecycle, ownership
from hermes_cli.marketplace.setup import SetupError, setup_agent_plugins
from hermes_cli.profile_cmd import cmd_profile
from hermes_cli.profiles_run_elsewhere import run_elsewhere_dir
from hermes_cli.subcommands.profile import build_profile_parser
from hermes_constants import get_hermes_home
from tests.hermes_cli import plugin_worker_support

isolated_python = plugin_worker_support.isolated_python
plugin_world = plugin_worker_support.plugin_world
IS_REMOVED = agent_catalog.is_removed  # stage() doubles it; recall tests use the real one
PIN = "a" * 40
REPO = "https://github.com/example/fixtures"
PLUGIN = {"name": "ink-kit", "ref": PIN, "required": True}
LISTING = {
    "name": "ink-kit",
    "repo": REPO,
    "subdir": "plugins/ink",
    "sha": PIN,
    "tier": "verified",
    "description": "Drawing can cost credits.",
    "title": "Ink",
    "capabilities": {"requires_env": ["INK_TOKEN"], "provides_tools": ["draw"]},
}


def command(*args):
    parser = argparse.ArgumentParser(prog="hermes")
    build_profile_parser(parser.add_subparsers(), cmd_profile=cmd_profile)
    options = parser.parse_args(["profile", "setup", *args])
    return options.func(options)


def test_requires_existing_local_profile(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    with pytest.raises(SystemExit) as error:
        command("missing")
    assert error.value.code == 1
    assert "local profile" in capsys.readouterr().err
    assert not (tmp_path / "profiles" / "missing").exists()


def stage(root, monkeypatch, *, bundled=False, optional=False):
    source = root / "package"
    source.mkdir(parents=True)
    plugins = [PLUGIN]
    if optional:
        plugins.append({"name": "extras", "ref": PIN, "required": False})
    data = {"name": "studio", "version": "1.2", "plugins": plugins}
    (source / "distribution.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    (source / "SOUL.md").write_text("A local fixture.", encoding="utf-8")
    mf = dist.read_manifest(source, catalog=True)
    assert mf
    reviewed = [
        agent_catalog.PluginDecl.model_validate({**spec.model_dump(), "title": "Tool"})
        for spec in mf.plugins
    ]
    entry = SimpleNamespace(
        name="studio",
        version="1.2",
        bundled=bundled,
        plugins=reviewed,
        repo="" if bundled else REPO,
        sha="" if bundled else "b" * 40,
        subdir="" if bundled else "agents/studio",
    )
    stage_dir = root / "profiles" / ".artist.staging-100"
    dist.stage_distribution(
        source,
        target_dir=stage_dir,
        override_name="artist",
        catalog_id="studio",
        source="bundled:studio" if bundled else REPO,
        revision=entry.sha or entry.version,
        subdir=entry.subdir,
        reviewed_plugins=mf.plugins,
    )
    (stage_dir / "profile.yaml").write_text("catalog_id: studio\n", encoding="utf-8")
    lifecycle.record_install(stage_dir, stage_dir)
    home = stage_dir.rename(stage_dir.parent / "artist")
    # Supply a mutable review here to exercise drift. The shipped case uses the real lookup.
    monkeypatch.setattr(
        agent_catalog, "lookup_entry", lambda key: entry if key == entry.name else None
    )
    monkeypatch.setattr(agent_catalog, "is_removed", lambda *args: None)
    feed = {"entries": [LISTING.copy()], "removed": []}
    if optional:
        feed["entries"].append(dict(LISTING, name="extras", subdir="plugins/extras"))
    monkeypatch.setattr(plugin_catalog, "fetch_live_catalog", lambda **kwargs: feed)
    monkeypatch.setattr(plugin_catalog, "load_catalog", list)
    monkeypatch.setattr(
        plugin_catalog, "load_removed_list", lambda catalog_dir=None: []
    )
    monkeypatch.setattr(plugin_catalog, "in_tree_catalog_time", lambda: None)
    monkeypatch.setattr(
        plugins_cmd,
        "_clone_plugin_repo",
        lambda *args: pytest.fail("Unexpected download"),
    )
    monkeypatch.setattr(plugins_cmd, "_is_tty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: pytest.fail(prompt))
    return home, entry, feed


@pytest.fixture
def market(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    return stage(tmp_path, monkeypatch)


def test_noninteractive_and_no_overrides(market, monkeypatch, capsys):
    home, _, feed = market
    monkeypatch.setattr(plugins_cmd, "_is_tty", lambda: False)
    with pytest.raises(SystemExit) as error:
        command("Artist")
    assert error.value.code == 1
    output = capsys.readouterr().out
    assert all(
        text in output
        for text in ("artist", "ink-kit", PIN, "missing", "credits", "INK_TOKEN")
    )
    assert not (home / "plugins" / "ink").exists()
    for flag in ("--yes", "--force", "--ref", "--allow-removed"):
        with pytest.raises(SystemExit) as error:
            command("artist", flag)
        assert error.value.code == 2
    feed["entries"].clear()
    (row,) = setup_agent_plugins("artist")
    output = capsys.readouterr().out
    assert row.status == "not_found" and "not_found" in output and " @ " not in output


@pytest.mark.parametrize(
    "key,value",
    [
        ("repo", REPO + "-different"),
        ("sha", "c" * 40),
        ("subdir", "elsewhere"),
        ("name", "stranger"),
        ("version", "1.1"),
        ("required", False),
        ("ref", "d" * 40),
    ],
)
def test_a_changed_listing_does_not_block_setup_of_the_installed_release(
    market, monkeypatch, key, value
):
    _, entry, _ = market
    monkeypatch.setattr(plugins_cmd, "_is_tty", lambda: False)
    if key in {"required", "ref"}:
        entry.plugins = [entry.plugins[0].model_copy(update={key: value})]
    else:
        setattr(entry, key, value)
    (row,) = setup_agent_plugins("artist")
    assert (row.name, row.ref, row.required) == ("ink-kit", PIN, True)


def _list_v2(entry):
    entry.version, entry.sha = "2.0", "c" * 40
    entry.plugins = [
        entry.plugins[0].model_copy(update={"name": "new-kit", "ref": "d" * 40})
    ]


def test_an_older_installed_release_finishes_setup(market, monkeypatch, capsys):
    _, entry, _ = market
    _list_v2(entry)
    monkeypatch.setattr("builtins.input", lambda prompt: "no")
    (row,) = setup_agent_plugins("artist")
    assert (row.name, row.ref, row.attempt) == ("ink-kit", PIN, "declined")
    assert "new-kit" not in capsys.readouterr().out


@pytest.mark.parametrize("scope", ["root", "copy"])
@pytest.mark.parametrize("named", [{"name": "studio"}, {"repo": REPO + ".git"}])
def test_an_older_installed_release_is_refused_once_recalled(
    market, monkeypatch, scope, named
):
    home, entry, _ = market
    _list_v2(entry)
    monkeypatch.setattr(agent_catalog, "is_removed", IS_REMOVED)
    monkeypatch.setattr(agent_catalog, "fetch_live_catalog", lambda **kwargs: None)
    cache = {"root": home.parent.parent, "copy": home}[scope] / "cache"
    cache.mkdir(exist_ok=True)
    (cache / "agent-catalog.json").write_text(
        json.dumps({"entries": [], "removed": [named]}), encoding="utf-8"
    )
    with pytest.raises(SetupError, match="removed from Agents Marketplace"):
        setup_agent_plugins("artist")


@pytest.mark.parametrize("damage", ["edited", "missing"])
def test_an_older_installed_release_needs_its_verified_manifest(market, damage):
    home, entry, _ = market
    _list_v2(entry)
    descriptor = home / "distribution.yaml"
    if damage == "missing":
        descriptor.unlink()
    else:
        text = descriptor.read_text(encoding="utf-8")
        descriptor.write_text(text.replace(PIN, "d" * 40), encoding="utf-8")
    with pytest.raises(SetupError, match="Cannot verify"):
        setup_agent_plugins("artist")


def test_missing_ownership_or_locally_edited_manifest_refuses_even_matching_listing(
    market, monkeypatch
):
    home, _, _ = market
    monkeypatch.setattr(plugins_cmd, "_is_tty", lambda: False)
    descriptor = home / "distribution.yaml"
    original = descriptor.read_bytes()
    descriptor.write_bytes(original + b"description: locally changed\n")
    with pytest.raises(SetupError):
        setup_agent_plugins("artist")
    descriptor.write_bytes(original)
    (home / ownership.RECEIPT).unlink()
    with pytest.raises(SetupError):
        setup_agent_plugins("artist")


def test_loose_manifest_and_unreviewed_receipts_are_not_authority(market, monkeypatch):
    home, _, _ = market
    for name in (str(home), "../artist", "default"):
        with pytest.raises(SystemExit):
            command(name)
    receipt = home / "profile.yaml"
    for key in ("another", "studio"):
        receipt.write_text(f"catalog_id: {key}\n", encoding="utf-8")
        if key == "studio":
            monkeypatch.setattr(agent_catalog, "is_removed", lambda *args: True)
        with pytest.raises(SystemExit):
            command("artist")


def test_rechecks_both_catalogs_and_receipt_after_approval(market, monkeypatch, capsys):
    home, _, feed = market
    changes = [
        lambda: feed["entries"][0].update(sha="d" * 40),
        lambda: (home / "profile.yaml").unlink(),
    ]
    for change in changes:
        feed["entries"][0]["sha"] = PIN
        prompts = []

        def approve(prompt):
            prompts.append(prompt)
            change()
            return "yes"

        monkeypatch.setattr("builtins.input", approve)
        with pytest.raises(SystemExit):
            command("artist")
        assert len(prompts) == 1
        assert "review" in "".join(capsys.readouterr()).lower()


def test_external_profile_is_refused_before_lookup(market, monkeypatch):
    home, _, _ = market
    markers = run_elsewhere_dir(home.parent.parent)
    markers.mkdir()
    (markers / "artist.json").write_text('{"plugin": "remote"}', encoding="utf-8")
    monkeypatch.setattr(agent_catalog, "lookup_entry", lambda key: pytest.fail(key))
    with pytest.raises(SetupError, match="local profile"):
        setup_agent_plugins("artist")


def test_installer_return_is_not_readiness(market, monkeypatch):
    from hermes_cli import plugins_cmd_catalog

    monkeypatch.setattr(
        plugins_cmd_catalog, "install_catalog_entry", lambda *a, **kw: (None, {}, "ink")
    )
    monkeypatch.setattr("builtins.input", lambda prompt: "yes")
    (row,) = setup_agent_plugins("artist")
    assert row.status == "missing" and row.attempt == "uncertain" and not row.action


def test_wrong_checkout_is_not_published_or_replayed(market, monkeypatch, capsys):
    home, _, _ = market
    attempts = []

    def moved(dest, url, revision, subdir):
        attempts.append(revision)
        return "e" * 40

    monkeypatch.setattr(plugins_cmd, "_clone_plugin_repo", moved)
    monkeypatch.setattr(plugins_cmd, "_resolve_git_executable", lambda: None)
    monkeypatch.setattr("builtins.input", lambda prompt: "yes")
    (row,) = setup_agent_plugins("artist")
    assert row.attempt == "failed" and row.status == "missing"
    assert not (home / "plugins/.install-metadata.json").exists()
    assert (
        attempts == [PIN] and "hermes profile setup artist" in capsys.readouterr().out
    )


def test_generic_install_does_not_trigger_setup(market, monkeypatch):
    home, _, _ = market
    root = home.parent.parent
    source = root / "package"
    data = {"name": "plain", "plugins": [dict(PLUGIN, required=False)]}
    (source / "distribution.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    monkeypatch.setattr(agent_catalog, "lookup_entry", lambda key: pytest.fail(key))
    cmd_profile(SimpleNamespace(profile_action="install", source=str(source), yes=True))
    plain = home.parent / "plain"
    assert (plain / "distribution.yaml").is_file() and not (
        plain / "plugins/.install-metadata.json"
    ).exists()
    with pytest.raises(SetupError):
        setup_agent_plugins("plain")


def test_decline_and_skip_are_independent(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    stage(tmp_path, monkeypatch, bundled=True, optional=True)
    choices = iter(["no", "skip"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(choices))
    with pytest.raises(SystemExit):
        command("artist")
    output = capsys.readouterr().out.lower()
    assert all(
        word in output
        for word in ("declined", "skipped", "optional", "required", "extras")
    )


def test_shipped_agent_under_another_name_real_lookup_offline(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(agent_catalog, "fetch_live_catalog", lambda **kwargs: None)
    monkeypatch.setattr(plugin_catalog, "fetch_live_catalog", lambda **kwargs: None)
    monkeypatch.setattr(plugins_cmd, "_is_tty", lambda: False)
    name = "game-development-studio"
    root = agent_catalog.get_catalog_dir() / "bundled" / name
    mf = dist.read_manifest(root, catalog=True)
    assert mf and mf.plugins
    stage_dir = tmp_path / "profiles" / ".first.staging-123"
    dist.stage_distribution(
        root,
        target_dir=stage_dir,
        override_name="first",
        catalog_id=name,
        source=f"bundled:{name}",
        revision=mf.version,
        reviewed_plugins=mf.plugins,
    )
    (stage_dir / "profile.yaml").write_text(
        f"catalog_id: {name}\n", encoding="utf-8"
    )
    lifecycle.record_install(stage_dir, stage_dir)
    home = stage_dir.rename(stage_dir.parent / "second")
    command("Second")  # unresolved optional plugins do not fail the command
    output = capsys.readouterr().out
    listed = {entry.name: entry.sha for entry in plugin_catalog.load_catalog()}
    assert all(listed[item.name] in output and item.name in output for item in mf.plugins)
    assert not (home / "plugins/.install-metadata.json").exists()


@pytest.mark.parametrize("reviewed", [PIN, "e" * 40], ids=["same", "newer-in-catalog"])
def test_offline_publication_enable_and_permissions_on_retry(
    plugin_world, monkeypatch, capsys, reviewed
):
    """Real catalog transaction, PM worker and CLI prompts; no network or running gateway."""
    import sys

    root = plugin_world.home
    launch_config = root / "config.yaml"
    launch_config.write_text(
        "plugins: {entries: {ink: {granted_capabilities: [conversation.cards]}}}\n",
        encoding="utf-8",
    )
    before = launch_config.read_bytes()
    monkeypatch.setenv("INK_TOKEN", "launch-only")
    home, _, feed = stage(root, monkeypatch, bundled=True)
    # The agent installs the catalog's commit, with every prompt, whatever ref its manifest holds.
    feed["entries"][0]["sha"] = reviewed
    config = home / "config.yaml"
    config.write_text(
        "plugins: {entries: {ink: {settings: {size: 42}}}}\n", encoding="utf-8"
    )
    clones, activated, prompts = [], [], []

    def clone(dest, url, revision, subdir):
        clones.append((get_hermes_home(), url, revision, subdir))
        tree = dest / subdir
        tree.mkdir(parents=True)
        (tree / "plugin.yaml").write_text(
            "name: ink\nversion: '1'\ncapabilities: [conversation.cards]\n"
            "requires_env: [INK_TOKEN]\npython_dependencies: ['plugin-proof-dep==1.0']\n",
            encoding="utf-8",
        )
        (tree / "__init__.py").touch()
        return revision

    def activate(key, *, in_process):
        activated.append((get_hermes_home(), key, in_process))
        return {"gateway_reloaded": True}

    monkeypatch.setattr(plugins_cmd, "_clone_plugin_repo", clone)
    monkeypatch.setattr(plugins_cmd, "_resolve_git_executable", lambda: None)
    monkeypatch.setattr(plugins_activation, "activate_plugin_now", activate)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    choices = iter(["yes", "no", "y", "no", "y", "yes", "no", "y", "yes"])

    def reply(prompt=""):
        prompts.append((get_hermes_home(), prompt))
        return next(choices)

    monkeypatch.setattr("builtins.input", reply)
    with pytest.raises(SystemExit) as error:
        command("Artist")  # approve install, decline enable
    assert error.value.code == 1
    assert "disabled" in capsys.readouterr().out
    assert not activated and len(prompts) == 2
    feed["entries"][0]["sha"] = "f" * 40  # the installed release still counts
    (declined,) = setup_agent_plugins(
        "artist"
    )  # approve enable, decline the shared Python dependency
    assert (
        declined.installed and not declined.enabled and declined.attempt == "declined"
    )
    assert not activated and "Prepare these" in prompts[-1][1]
    (pending,) = setup_agent_plugins(
        "artist"
    )  # approve dependency, decline capabilities
    assert pending.enabled and pending.pending_capabilities == ("conversation.cards",)
    assert pending.status == "needs_consent" and pending.missing_env == ("INK_TOKEN",)
    assert not (home / ".env").exists()
    (granted,) = setup_agent_plugins("artist")  # interactive capability review only
    assert granted.status == "needs_setup" and not granted.pending_capabilities
    assert not granted.ready and granted.installed_ref == reviewed
    (home / ".env").write_text("INK_TOKEN=target-only\n", encoding="utf-8")
    command("artist")
    output = capsys.readouterr().out
    assert (
        "ready" in output
        and "launch-only" not in output
        and "target-only" not in output
    )
    assert len(prompts) == 9 and all(path == home for path, _ in prompts)
    assert clones == [(home, REPO, reviewed, "plugins/ink")]
    assert activated == [(home, "ink", False)]
    record = json.loads(
        (home / "plugins/.install-metadata.json").read_text(encoding="utf-8")
    )["ink"]
    assert record["catalog"]["name"] == "ink-kit" and record["catalog"]["sha"] == reviewed
    plugin = yaml.safe_load(config.read_text(encoding="utf-8"))["plugins"]["entries"][
        "ink"
    ]
    assert plugin["settings"] == {"size": 42} and plugin["granted_capabilities"] == [
        "conversation.cards"
    ]
    assert get_hermes_home() == root and launch_config.read_bytes() == before
    assert (
        not (root / "plugins" / "ink").exists()
        and not (root / "desktop-plugins").exists()
    )


def test_repo_based_agent_removal_reports_explicit_recall_error(market, monkeypatch, capsys):
    calls: list[tuple] = []

    def is_removed(name, repo=""):
        calls.append((name, repo))
        return agent_catalog.RemovedAgentEntry(name="other", repo=repo) if repo else None

    monkeypatch.setattr(agent_catalog, "is_removed", is_removed)
    with pytest.raises(SystemExit) as exc:
        command("artist")
    assert exc.value.code == 1
    out = capsys.readouterr()
    assert "This agent was removed from Agents Marketplace." in (out.out + out.err)
    assert calls and calls[0][1] != ""

"""Agent dependency review against local catalog data and inert plugin trees."""

import json
from pathlib import Path

import pytest

from agent.runtime_scope import bind_profile_scope
from hermes_cli import plugin_catalog as catalog
from hermes_cli import plugins_activation, plugins_cmd, plugins_cmd_inspect
from hermes_cli.marketplace.dependencies import (
    ReviewChanged,
    inspect_dependencies,
    prepare_dependency,
    verify_dependency,
)
from hermes_cli.plugin_packs import PackError
from hermes_constants import get_hermes_home
from tests.hermes_cli import plugin_worker_support

isolated_python = plugin_worker_support.isolated_python
plugin_world = plugin_worker_support.plugin_world

PIN = "a" * 40
OTHER = "b" * 40
REPO = "https://github.com/example/collection"
PLUGIN = {"name": "art", "ref": PIN}
ENTRY = {
    "name": "art",
    "sha": PIN,
    "repo": REPO,
    "subdir": "plugins/art",
    "title": "Art Kit",
    "description": "Disclosure — usage incurs credits.",
    "tier": "verified",
    "capabilities": {"requires_env": ["ART_KEY"], "provides_tools": ["draw"]},
}


@pytest.fixture
def feed(monkeypatch):
    data = {"entries": [ENTRY.copy()], "removed": []}
    monkeypatch.setattr(catalog, "fetch_live_catalog", lambda **kwargs: data)
    monkeypatch.setattr(catalog, "load_catalog", list)
    monkeypatch.setattr(catalog, "load_removed_list", lambda catalog_dir=None: [])
    monkeypatch.setattr(catalog, "in_tree_catalog_time", lambda: None)
    return data


@pytest.fixture
def market(tmp_path, monkeypatch, feed):
    root = tmp_path / "root"
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setenv("ART_KEY", "launch-only")
    for name in ("alpha", "beta"):
        home = root / "profiles" / name
        home.mkdir(parents=True)
        (home / "SOUL.md").touch()
    return root / "profiles", feed


def place(home, *, key="art-engine", sha=PIN, source=REPO + "#plugins/art", extra=""):
    folder = home / "plugins" / key
    folder.mkdir(parents=True)
    (folder / "plugin.yaml").write_text(
        f"name: {key}\nversion: '1'\n{extra}", encoding="utf-8"
    )
    (folder / "__init__.py").touch()
    record = {
        "pinned": True,
        "revision": sha,
        "source": source,
        "catalog": {"name": "art", "sha": sha, "pin": sha, "repo": REPO},
    }
    (folder.parent / ".install-metadata.json").write_text(
        json.dumps({key: record}), encoding="utf-8"
    )
    return folder


def inspect(profile="alpha"):
    (row,) = inspect_dependencies([PLUGIN], profile=profile)
    return row


def test_before_add_catalog_preview_does_not_report_the_owners_install_or_env(
    market, monkeypatch
):
    profiles, _ = market
    place(profiles / "alpha")
    monkeypatch.setattr(
        "hermes_cli.marketplace.dependencies.get_secret", lambda name: pytest.fail(name)
    )
    (preview,) = inspect_dependencies([PLUGIN], profile="alpha", catalog_only=True)
    assert preview.status == "preview" and not preview.installed and not preview.action
    assert preview.requires_env == ("ART_KEY",) and not preview.missing_env
    assert preview.identifier == REPO + "#plugins/art" and not preview.ready


def test_review_and_readback_bind_the_actual_agent(market, monkeypatch):
    profiles, data = market
    alpha, beta = profiles / "alpha", profiles / "beta"
    monkeypatch.setattr(
        catalog,
        "fetch_live_catalog",
        lambda **kwargs: data if get_hermes_home() in {alpha, beta} else None,
    )
    (beta / ".env").write_text("ART_KEY=beta-only\n", encoding="utf-8")
    place(beta)
    (beta / "config.yaml").write_text(
        "plugins: {enabled: [art-engine]}\n", encoding="utf-8"
    )
    before = get_hermes_home()
    missing = inspect()
    assert (missing.status, missing.installed, missing.enabled, missing.ready) == (
        "missing",
        False,
        False,
        False,
    )
    assert (
        missing.required
        and missing.title == "Art Kit"
        and missing.missing_env == ("ART_KEY",)
    )
    assert missing.identifier == REPO + "#plugins/art" and missing.catalog_ref == PIN
    assert missing.action == "review_install" and missing.provides_tools == ("draw",)
    assert "credits" in missing.description
    assert prepare_dependency(missing, profile="alpha") == missing
    assert (
        verify_dependency(missing, profile="alpha", outcome="done").status == "missing"
    )
    assert not (alpha / "plugins").exists()
    for operation in (prepare_dependency, verify_dependency):
        with pytest.raises(ReviewChanged):
            operation(missing, profile="beta")
    ready = inspect("beta")
    assert ready.ready and ready.action is None and ready.status == "ready"
    assert "beta-only" not in json.dumps(ready.to_dict())
    place(alpha)
    disabled = verify_dependency(missing, profile="alpha", outcome="failed")
    assert (
        disabled.status == "disabled"
        and disabled.attempt == "failed"
        and disabled.installed
    )
    assert disabled.plugin_key == "art-engine" and disabled.action == "review_enable"
    with pytest.raises(ReviewChanged):
        prepare_dependency(missing, profile="alpha")
    config = alpha / "config.yaml"
    config.write_text(
        "plugins: {enabled: [art-engine], disabled: [art-engine]}\n", encoding="utf-8"
    )
    assert inspect().status == "disabled"
    config.write_text("plugins: {enabled: [art-engine]}\n", encoding="utf-8")
    setup = verify_dependency(disabled, profile="alpha")
    assert (
        setup.enabled
        and not setup.ready
        and setup.status == "needs_setup"
        and setup.action == "configure"
    )
    (alpha / ".env").write_text("ART_KEY=alpha-only\n", encoding="utf-8")
    final = inspect()
    assert final == inspect() and final.ready and final.installed_ref == PIN
    assert "alpha-only" not in repr(final) and get_hermes_home() == before
    assert config.read_text(encoding="utf-8") == "plugins: {enabled: [art-engine]}\n"


@pytest.mark.parametrize(
    "change",
    [
        {"name": "some/repo"},
        {"ref": "main"},
        {"ref": PIN + " "},
        {"required": "false"},
        {"repo": REPO},
        {"subdir": "elsewhere"},
        {"granted_capabilities": ["conversation.cards"]},
    ],
)
def test_only_pinned_catalog_names(change):
    with pytest.raises(PackError):
        inspect_dependencies([{**PLUGIN, **change}], profile="alpha")


def test_no_default_fallback_or_duplicate_requests(market):
    profiles, _ = market
    with pytest.raises(FileNotFoundError):
        inspect("absent")
    assert not (profiles / "absent").exists()
    with pytest.raises(PackError):
        inspect_dependencies([PLUGIN, PLUGIN], profile="alpha")
    assert inspect_dependencies([], profile="alpha") == []


def test_optional_skip_recheck_and_independent_retry(market):
    plugins = [{**PLUGIN, "required": False}, {"name": "absent", "ref": PIN}]
    art, absent = inspect_dependencies(plugins, profile="alpha")
    assert not art.required and absent.status == "not_found" and not absent.action
    declined = verify_dependency(art, profile="alpha", outcome="declined")
    assert declined.attempt == "declined" and not declined.ready
    assert prepare_dependency(declined, profile="alpha") == art
    uncertain = verify_dependency(art, profile="alpha", outcome="uncertain")
    assert not uncertain.action and not uncertain.ready
    with pytest.raises(ReviewChanged):
        prepare_dependency(uncertain, profile="alpha")


@pytest.mark.parametrize(
    "changes, status",
    [
        ({"platforms": ["unavailable-os"]}, "incompatible"),
        ({"requires_hermes": ">=9999"}, "incompatible"),
    ],
)
def test_review_must_still_match_catalog(market, changes, status, monkeypatch):
    monkeypatch.setattr(
        "hermes_cli.plugins_manifest.running_hermes_version", lambda: "1.0.0"
    )
    _, data = market
    before = inspect()
    data["entries"][0].update(changes)
    with pytest.raises(ReviewChanged):
        prepare_dependency(before, profile="alpha")
    now = verify_dependency(before, profile="alpha")
    assert now.status == status and not now.action and not now.ready


def test_an_agent_keeps_its_own_pin_when_the_catalog_reviews_a_newer_commit(market):
    profiles, data = market
    before = inspect()
    data["entries"][0]["sha"] = OTHER
    with pytest.raises(ReviewChanged):  # what the user read is no longer the live listing
        prepare_dependency(before, profile="alpha")
    now = inspect()
    assert (now.status, now.ref, now.catalog_ref) == ("missing", PIN, OTHER)
    assert prepare_dependency(now, profile="alpha").ref == PIN
    folder = place(profiles / "alpha")
    assert inspect().status == "disabled"  # the agent's own pin
    data["entries"][0]["sha"] = "c" * 40
    record = json.loads(
        (folder.parent / ".install-metadata.json").read_text(encoding="utf-8")
    )
    record[folder.name]["revision"] = OTHER
    record[folder.name]["catalog"].update(sha=OTHER, pin=OTHER)
    (folder.parent / ".install-metadata.json").write_text(
        json.dumps(record), encoding="utf-8"
    )
    assert inspect().status == "version_conflict"  # reviewed for neither
    data["entries"][0]["sha"] = OTHER
    assert inspect().status == "disabled"  # the user updated the plugin


def test_recall_by_repo_catalog_or_installed_key_even_with_a_previous_exception(
    market, monkeypatch
):
    profiles, data = market
    folder = place(profiles / "alpha")
    meta = folder.parent / ".install-metadata.json"
    records = json.loads(meta.read_text(encoding="utf-8"))
    records[folder.name]["allow_removed"] = True
    meta.write_text(json.dumps(records), encoding="utf-8")
    data["removed"] = [{"name": "different", "repo": REPO + ".git", "reason": "Repo compromised"}]
    row = inspect()
    assert row.status == "recalled" and row.removed_reason == "Repo compromised"
    assert row.to_dict()["removed_reason"] == "Repo compromised"
    data["entries"][0]["repo"] = REPO + "-new"  # a recall still applies to the old tree
    assert inspect().status == "recalled" and inspect().removed_reason == "Repo compromised"
    data["removed"] = [{"name": "art-engine", "reason": "Name recalled"}]
    recalled = inspect()
    assert recalled.status == "recalled" and recalled.installed and not recalled.action
    assert recalled.removed_reason == "Name recalled"
    data["removed"] = []
    data["entries"] = []
    monkeypatch.setattr(
        catalog, "load_removed_list", lambda: [catalog.RemovedEntry("art", reason="Key recalled")]
    )
    by_key = inspect()
    assert by_key.status == "recalled" and by_key.removed_reason == "Key recalled"


def test_same_sha_does_not_authorize_a_different_subdirectory(market):
    _, data = market
    reviewed = inspect()
    data["entries"][0]["subdir"] = "plugins/other"
    for operation in (prepare_dependency, verify_dependency):
        with pytest.raises(ReviewChanged):
            operation(reviewed, profile="alpha")


def test_installed_pin_and_subdir_are_not_interchangeable(market):
    profiles, _ = market
    alpha = profiles / "alpha"
    folder = place(alpha, sha=OTHER)
    conflict = inspect()
    assert conflict.installed and conflict.installed_ref == OTHER
    assert conflict.status == "version_conflict" and conflict.action is None
    with pytest.raises(ReviewChanged):
        prepare_dependency(conflict, profile="alpha")
    meta = folder.parent / ".install-metadata.json"
    records = json.loads(meta.read_text(encoding="utf-8"))
    row = records[folder.name]
    row["catalog"]["pin"] = PIN  # annotated tag peeled to OTHER by the installer
    meta.write_text(json.dumps(records), encoding="utf-8")
    assert inspect().status == "disabled"
    row["source"] = REPO + "#plugins/different"
    meta.write_text(json.dumps(records), encoding="utf-8")
    assert inspect().status == "conflict"
    assert json.loads(meta.read_text(encoding="utf-8")) == records


def test_pinned_clone_of_the_entrys_own_source_counts_as_that_plugin(market):
    # The Plugins page links `install <repo>#<subdir> --ref <sha>` to the catalog entry.
    profiles, _ = market
    folder = place(profiles / "alpha")
    meta = folder.parent / ".install-metadata.json"
    record = json.loads(meta.read_text(encoding="utf-8"))[folder.name]
    del record["catalog"]

    def status(records):
        text = json.dumps(records)
        meta.write_text(text, encoding="utf-8")
        row = inspect()
        assert meta.read_text(encoding="utf-8") == text  # computed, never adopted
        return row.status, row.action

    assert status({folder.name: record}) == ("disabled", "review_enable")
    moved = {**record, "revision": OTHER}
    assert status({folder.name: moved}) == ("version_conflict", None)
    unpinned = {**record, "pinned": False}
    assert status({folder.name: unpinned}) == ("conflict", None)
    other = {**record, "source": REPO + "#plugins/different"}
    assert status({folder.name: other})[0] == "missing"
    (folder.parent / "copy").mkdir()
    assert status({folder.name: record, "copy": record}) == ("conflict", None)


def test_no_replacement_or_adoption_of_manual_tree_or_corrupt_inventory(market):
    profiles, _ = market
    folder = place(profiles / "alpha", key="art")
    meta = folder.parent / ".install-metadata.json"
    meta.unlink()
    (folder / ".hermes-catalog.json").write_text(
        json.dumps({"catalog_name": "art", "sha": PIN}), encoding="utf-8"
    )
    assert inspect().status == "conflict" and not meta.exists()
    meta.write_text("{", encoding="utf-8")
    assert inspect().status == "unverified" and not inspect().action


def test_ambiguous_or_unreadable_state_is_not_permission_to_install(market):
    profiles, _ = market
    home = profiles / "alpha"
    tree = place(home, extra="requires_env: ART_KEY\n")
    assert inspect().status == "unverified"  # not individual characters as env names
    (tree / "plugin.yaml").write_text("name: art-engine\n", encoding="utf-8")
    (home / "config.yaml").write_text("plugins: [art-engine]\n", encoding="utf-8")
    assert inspect().status == "unverified"
    (home / "config.yaml").unlink()
    meta = tree.parent / ".install-metadata.json"
    records = json.loads(meta.read_text(encoding="utf-8"))
    records["second"] = records[tree.name]
    meta.write_text(json.dumps(records), encoding="utf-8")
    assert inspect().status == "conflict"


def test_desktop_half_is_not_evidence_of_shared_activation(market):
    profiles, data = market
    home = profiles / "alpha"
    folder = place(home)
    (folder / "plugin.js").touch()
    (home / "config.yaml").write_text(
        "plugins: {enabled: [art-engine]}\n", encoding="utf-8"
    )
    paired = inspect()
    assert (
        paired.has_desktop
        and not paired.ready
        and not (profiles.parent / "desktop-plugins").exists()
    )
    data["entries"][0]["sha"] = OTHER
    moved = verify_dependency(paired, profile="alpha")
    assert (
        moved.installed
        and moved.enabled
        and moved.status == paired.status
        and moved.catalog_ref == OTHER
    )


def test_permissions_and_missing_env_are_not_seeded_by_review(market):
    profiles, _ = market
    home = profiles / "alpha"
    place(
        home,
        extra="capabilities: [conversation.cards]\nrequires_env: [{name: ART_USER, secret: true}]\n",
    )
    cfg = home / "config.yaml"
    cfg.write_text("plugins: {enabled: [art-engine]}\n", encoding="utf-8")
    pending = inspect()
    assert pending.status == "needs_consent" and pending.pending_capabilities == (
        "conversation.cards",
    )
    assert pending.missing_env == ("ART_KEY", "ART_USER")
    assert (
        not pending.ready
        and cfg.read_text(encoding="utf-8") == "plugins: {enabled: [art-engine]}\n"
    )


def test_standard_backend_rejects_stale_consent_then_publishes_into_target_only(
    plugin_world, feed, monkeypatch
):
    """Only the download and live activation are substituted; real offline PM, scan and consent."""
    home = plugin_world.home / "profiles" / "alpha"
    home.mkdir(parents=True)
    (home / "SOUL.md").touch()
    calls = []

    def local_tree(dest, url, revision, subdir):
        calls.append((url, revision, subdir))
        folder = dest / subdir
        folder.mkdir(parents=True)
        (folder / "plugin.yaml").write_text(
            "name: art-engine\nversion: '1'\ncapabilities: [conversation.cards]\n",
            encoding="utf-8",
        )
        (folder / "__init__.py").touch()
        return PIN

    monkeypatch.setattr(plugins_cmd, "_clone_plugin_repo", local_tree)
    monkeypatch.setattr(plugins_cmd, "_resolve_git_executable", lambda: None)
    activated = []
    monkeypatch.setattr(
        plugins_activation,
        "activate_plugin_now",
        lambda name: activated.append(name) or {},
    )
    row = prepare_dependency(inspect(), profile="alpha")
    with bind_profile_scope(home, hydrate_secrets=False):
        probe = plugins_cmd_inspect.inspect_plugin_source(
            row.identifier, catalog_name=row.name
        )
        assert probe["sha"] == row.ref and probe["agent"]
        disclosure = probe["capabilities"]
        assert disclosure["declared"] == ["conversation.cards"]

        def install(review_hash):
            return plugins_cmd.dashboard_install_plugin(
                row.identifier,
                catalog_name=row.name,
                inspected_sha=probe["sha"],
                enable=True,
                force=False,
                capability_consent={"sha": PIN, "hash": review_hash},
            )

        refused = install("0" * 64)
        assert refused["source_moved"] and not activated
        failed = verify_dependency(row, profile="alpha", outcome="failed")
        assert (
            failed.status == "missing"
            and prepare_dependency(failed, profile="alpha") == row
        )
        result = install(disclosure["hash"])
        assert result["ok"], result
    installed = verify_dependency(row, profile="alpha")
    assert (
        installed.enabled
        and installed.status == "needs_setup"
        and not installed.pending_capabilities
    )
    assert not (plugin_world.home / "plugins" / "art-engine").exists()
    assert inspect("default").status == "missing"
    assert activated == ["art-engine"] and set(calls) == {(REPO, PIN, "plugins/art")}
    before = calls.copy()
    with pytest.raises(ReviewChanged):
        prepare_dependency(row, profile="alpha")
    assert verify_dependency(row, profile="alpha") == installed and calls == before

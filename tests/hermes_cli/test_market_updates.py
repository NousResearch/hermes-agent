"""Offline reviews against the shipped catalog, real staged distributions and live copy state."""

from __future__ import annotations

import json
import os
import shutil
import time
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

import hermes_time
import hermes_yaml as yaml
from agent.runtime_scope import bind_profile_scope
from cron import jobs
from hermes_cli import (
    agent_catalog,
    isolated_scope,
    plugin_catalog,
    profiles,
)
from hermes_cli import profile_distribution as dist
from hermes_cli.marketplace import install, lifecycle, ownership, recall, updates
from hermes_constants import get_hermes_home
from utils import atomic_yaml_write

PULSE = "x-pulse"
STUDIO = "game-development-studio"
COPY = "my-copy"
ROUTINE = "5a03f8a7b2a4"
LIVE_FETCH = agent_catalog.fetch_live_catalog  # the fixture doubles it; feed tests use the real one


def snapshot(home):
    return {p.relative_to(home): p.read_bytes() for p in home.rglob("*") if p.is_file()}


class LocalCatalog:
    """Use an editable copy of the shipped releases, never a live feed."""

    def __init__(self, root):
        self.root = root
        self.stages = []

    def package(self, key):
        return self.root / "bundled" / key

    def install(self, key=PULSE, name=COPY):
        return install.install_agent(key, name, expected_version="1.0.0").path

    def release(self, key=PULSE, version="2.0.0", **changes):
        for path in (
            self.root / f"{key}.yaml",
            self.package(key) / dist.MANIFEST_FILENAME,
        ):
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            if path.name == dist.MANIFEST_FILENAME:
                data.update(changes)
            atomic_yaml_write(path, {**data, "version": version})


@pytest.fixture
def catalog(tmp_path, monkeypatch):
    root = tmp_path / ".hermes"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setattr(profiles, "_notify_multiplexer", lambda name: None)
    monkeypatch.setattr(profiles, "_maybe_register_gateway_service", lambda name: None)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(isolated_scope, "_LAUNCH_PROFILE", None)
    monkeypatch.setattr(plugin_catalog, "fetch_live_catalog", lambda **kw: None)
    monkeypatch.setattr(agent_catalog, "fetch_live_catalog", lambda **kw: None)
    source = agent_catalog.get_catalog_dir()
    local = LocalCatalog(tmp_path / "catalog")
    for key in (PULSE, STUDIO):
        shutil.copytree(source / "bundled" / key, local.package(key))
        shutil.copyfile(source / f"{key}.yaml", local.root / f"{key}.yaml")
    monkeypatch.setattr(agent_catalog, "get_catalog_dir", lambda: local.root)
    stage = install.stage_market_entry

    def observe(entry, *, name, target_dir):
        local.stages.append(target_dir)
        return stage(entry, name=name, target_dir=target_dir)

    monkeypatch.setattr(install, "stage_market_entry", observe)
    return local


def test_update_only_the_reviewed_copy_preserving_local_work(catalog):
    home = catalog.install()
    sibling = catalog.install(name="other-copy")
    other = snapshot(sibling)
    with bind_profile_scope(home, hydrate_secrets=False), jobs.use_cron_store(home):
        jobs.update_job(
            ROUTINE,
            {"deliver": "local", "prompt": "My team", "schedule": "15 9 * * 1-5"},
        )
        jobs.resume_job(ROUTINE)
        (original,) = jobs.load_jobs()
    edited = "skills/x-pulse-search/SKILL.md"
    deleted = "skills/hermes-on-x/SKILL.md"
    (home / edited).write_text("my search")
    (home / deleted).unlink()
    (home / "config.yaml").write_text("timezone: Europe/Paris\n")
    (home / "state.db").write_bytes(b"my chats")
    catalog.release()
    package = catalog.package(PULSE)
    for key in (edited, deleted):
        with (package / key).open("a", encoding="utf-8") as f:
            f.write("new content")
    (package / "SOUL.md").write_text("new content")
    store = package / ownership.STORE
    incoming = json.loads(store.read_bytes())
    incoming["jobs"][0].update(name="New title", prompt="New topic")
    store.write_text(json.dumps(incoming))
    before = snapshot(home)
    hermes_time.reset_cache()
    owner = get_hermes_home()
    review = updates.preview_market_update(PULSE, COPY)
    assert review and review["can_apply"] and review["plugins"] == []
    assert review["active_routines"] == (ROUTINE,)
    assert {edited, deleted, f"routine:{ROUTINE}:prompt"} <= set(review["conflicts"])
    assert "My team" not in json.dumps(review)
    assert before == snapshot(home)
    with pytest.raises(lifecycle.StalePreview):
        updates.apply_market_update(PULSE, sibling.name, expected_token=review["token"])
    result = updates.apply_market_update(PULSE, COPY, expected_token=review["token"])
    assert (
        result["name"] == COPY and result["version"] == "2.0.0" and result["warnings"]
    )
    assert (home / "SOUL.md").read_text() == "new content"
    assert not (home / deleted).exists()
    for key in (
        edited,
        "config.yaml",
        "profile.yaml",
        "state.db",
        "assets/avatar.webp",
    ):
        assert (home / key).read_bytes() == before[Path(key)]
    with jobs.use_cron_store(home):
        assert jobs.load_jobs() == [{**original, "name": "New title"}]
    assert snapshot(sibling) == other and get_hermes_home() == owner
    assert {r["name"]: r["version"] for r in install.installed_agents()} == {
        COPY: "2.0.0",
        sibling.name: "1.0.0",
    }
    assert updates.preview_market_update(PULSE, COPY) is None
    with pytest.raises(lifecycle.StalePreview):
        updates.apply_market_update(PULSE, COPY, expected_token=review["token"])
    assert len(catalog.stages) == 3 and all(not p.exists() for p in catalog.stages)


def _run_hermes(monkeypatch, version):
    monkeypatch.setattr(
        "hermes_cli.version_info.get_version_info",
        lambda: SimpleNamespace(base_version=version),
    )


def test_add_accepts_a_version_range_and_enforces_every_clause(catalog, monkeypatch):
    catalog.release(version="1.0.0", hermes_requires=">=0.2,<2")
    _run_hermes(monkeypatch, "2.0.0")
    with pytest.raises(dist.DistributionError, match="requires Hermes >=0.2,<2, but"):
        catalog.install()
    assert not profiles.get_profile_dir(COPY).exists()
    _run_hermes(monkeypatch, "1.0.0")
    assert ownership.read_baseline(catalog.install()).version == "1.0.0"


def test_update_accepts_a_version_range_and_enforces_every_clause(catalog, monkeypatch):
    home = catalog.install()
    catalog.release(hermes_requires=">=0.2,<2")
    before = snapshot(home)
    _run_hermes(monkeypatch, "2.0.0")
    with pytest.raises(lifecycle.LifecycleError) as err:
        updates.preview_market_update(PULSE, COPY)
    # The update flow answers in general terms; its cause says which check refused.
    assert "requires Hermes >=0.2,<2, but" in str(err.value.__context__)
    assert snapshot(home) == before
    _run_hermes(monkeypatch, "1.0.0")
    review = updates.preview_market_update(PULSE, COPY)
    assert review and review["can_apply"]
    result = updates.apply_market_update(PULSE, COPY, expected_token=review["token"])
    assert result["version"] == "2.0.0"


def test_a_full_clone_updates_itself_and_never_the_original(catalog):
    home = catalog.install()
    clone = profiles.create_profile(
        "a-clone", clone_from=COPY, clone_all=True, no_alias=True
    )
    before = snapshot(home)
    catalog.release()
    review = updates.preview_market_update(PULSE, clone.name)
    assert review and review["can_apply"]
    result = updates.apply_market_update(
        PULSE, clone.name, expected_token=review["token"]
    )
    assert result["version"] == "2.0.0" and snapshot(home) == before
    assert ownership.read_baseline(clone).version == "2.0.0"


def test_studio_requires_new_review_and_real_profile_readiness(catalog):
    shipped = dist.read_manifest(catalog.package(STUDIO), catalog=True)
    assert shipped and shipped.plugins
    declarations = [p.model_dump() for p in shipped.plugins]
    # A copy installed while agents still carried a ref for each plugin.
    older = [{**p, "ref": "a" * 40} for p in declarations]
    catalog.release(STUDIO, "1.0.0", plugins=older)
    home = catalog.install(STUDIO)
    catalog.release(STUDIO, plugins=declarations)
    optional = updates.preview_market_update(STUDIO, COPY)
    assert optional and optional["can_apply"]
    assert all(not row["required"] and not row["ready"] for row in optional["plugins"])
    assert [{k: row[k] for k in ("name", "required")} for row in optional["plugins"]] == declarations
    assert all(row["ref"] and row["ref"] == row["catalog_ref"] for row in optional["plugins"])
    music = next(row for row in declarations if row["name"] == "elevenlabs-music")
    music["required"] = True
    catalog.release(STUDIO, plugins=declarations)
    with pytest.raises(lifecycle.StalePreview):
        updates.apply_market_update(STUDIO, COPY, expected_token=optional["token"])
    missing = updates.preview_market_update(STUDIO, COPY)
    assert missing and not missing["can_apply"]
    (row,) = [row for row in missing["plugins"] if row["required"]]
    assert (
        row["profile"] == COPY
        and row["status"] == "missing"
        and row["action"] == "review_install"
    )
    before = snapshot(home)
    with pytest.raises(lifecycle.LifecycleError, match="required plugin"):
        updates.apply_market_update(STUDIO, COPY, expected_token=missing["token"])
    assert snapshot(home) == before

    # Simulate the separate Plugins flow's on-disk results with an inert tree.
    # No plugin code, installer or online setup is run.
    key, pin = row["name"], "b" * 40  # an earlier reviewed release of the plugin
    folder = home / "plugins" / key
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "__init__.py").touch()
    atomic_yaml_write(folder / "plugin.yaml", {"name": key, "version": "1.0.1"})
    record = {
        "source": row["identifier"],
        "revision": pin,
        "pinned": True,
        "catalog": {
            "name": key,
            "repo": row["identifier"].partition("#")[0],
            "sha": pin,
            "pin": pin,
        },
    }
    (folder.parent / ".install-metadata.json").write_text(json.dumps({key: record}))
    disabled = updates.preview_market_update(STUDIO, COPY)
    assert disabled and not disabled["can_apply"]
    assert [r["status"] for r in disabled["plugins"] if r["required"]] == ["disabled"]
    (home / "config.yaml").write_text(f"plugins: {{enabled: [{key}]}}\n")
    (home / ".env").write_text("ELEVENLABS_API_KEY=fixture-only\n")
    ready = updates.preview_market_update(STUDIO, COPY)
    assert ready and ready["can_apply"] and "fixture-only" not in json.dumps(ready)
    (home / ".env").unlink()
    with pytest.raises(lifecycle.LifecycleError, match="required plugin"):
        updates.apply_market_update(STUDIO, COPY, expected_token=ready["token"])
    (home / ".env").write_text("ELEVENLABS_API_KEY=fixture-only\n")
    before = snapshot(folder.parent)
    asset = "skills/studio-loop/assets/bellwake.html"
    assert (
        updates.apply_market_update(STUDIO, COPY, expected_token=ready["token"])[
            "version"
        ]
        == "2.0.0"
    )
    assert (home / asset).read_bytes() == (catalog.package(STUDIO) / asset).read_bytes()
    catalog.release(STUDIO, "3.0.0", plugins=[])
    retired = updates.preview_market_update(STUDIO, COPY)
    assert retired and key in retired["removed_dependencies"] and not retired["plugins"]
    assert updates.apply_market_update(STUDIO, COPY, expected_token=retired["token"])[
        "warnings"
    ]
    assert snapshot(folder.parent) == before
    assert (home / "config.yaml").read_text() == f"plugins: {{enabled: [{key}]}}\n"


def test_update_accepts_an_earlier_plugin_when_the_new_one_needs_newer_hermes(
    catalog, monkeypatch
):
    monkeypatch.setattr(
        "hermes_cli.plugins_manifest.running_hermes_version", lambda: "1.0.0"
    )
    home = catalog.install()
    key = "elevenlabs-music"
    catalog.release(plugins=[{"name": key, "required": True}])
    shipped = plugin_catalog.get_catalog_entry(key)
    assert shipped
    item = {
        "name": key,
        "repo": shipped.repo,
        "subdir": shipped.subdir,
        "sha": "b" * 40,
        "requires_hermes": ">=9999",
    }
    monkeypatch.setattr(
        plugin_catalog, "fetch_live_catalog", lambda **_: {"entries": [item]}
    )
    absent = updates.preview_market_update(PULSE, COPY)
    assert absent and not absent["can_apply"]
    assert [row["status"] for row in absent["plugins"]] == ["incompatible"]

    earlier = "a" * 40
    folder = home / "plugins" / key
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "plugin.yaml").write_text(f"name: {key}\n")
    (folder / "__init__.py").touch()
    record = {
        "source": shipped.install_identifier,
        "revision": earlier,
        "catalog": {"name": key, "repo": shipped.repo, "sha": earlier, "pin": earlier},
    }
    (folder.parent / ".install-metadata.json").write_text(json.dumps({key: record}))
    (home / "config.yaml").write_text(f"plugins: {{enabled: [{key}]}}\n")
    review = updates.preview_market_update(PULSE, COPY)
    assert review and review["can_apply"]
    (row,) = review["plugins"]
    assert (row["status"], row["installed_ref"]) == ("ready", earlier)


def test_update_names_a_newly_required_key_the_copy_does_not_have(catalog, monkeypatch):
    home = catalog.install()
    # Neither the launch profile's .env nor its process environment is the copy's own.
    (get_hermes_home() / ".env").write_text("PULSE_FEED_KEY=owner-only\n")
    monkeypatch.setenv("PULSE_HOST_KEY", "owner-only")
    needs = [{"name": "PULSE_FEED_KEY"}, {"name": "PULSE_HOST_KEY"}]
    optional = {"name": "PULSE_EXTRA_KEY", "required": False}
    catalog.release(env_requires=[*needs, optional])
    listed = ["required key: PULSE_FEED_KEY", "required key: PULSE_HOST_KEY"]

    review = updates.preview_market_update(PULSE, COPY)
    assert review and review["can_apply"] and "owner-only" not in json.dumps(review)
    assert [c for c in review["changes"] if c.startswith("required key")] == listed
    assert review["required_env"] == ["PULSE_FEED_KEY", "PULSE_HOST_KEY"]
    (home / ".env").write_text("PULSE_HOST_KEY=own-key\n")
    fresh = updates.preview_market_update(PULSE, COPY)
    assert fresh and fresh["token"] == review["token"]
    assert [c for c in fresh["changes"] if c.startswith("required key")] == listed[:1]
    assert fresh["required_env"] == ["PULSE_FEED_KEY"]
    result = updates.apply_market_update(PULSE, COPY, expected_token=review["token"])
    assert [w for w in result["warnings"] if "PULSE_" in w] == [
        "Set required environment variable PULSE_FEED_KEY before using this agent."
    ]
    # Still unset, but the next release does not newly ask for it.
    catalog.release(version="3.0.0")
    later = updates.preview_market_update(PULSE, COPY)
    assert later and not any(c.startswith("required key") for c in later["changes"])


def test_legacy_adoption_requires_review_and_preserves_missing_skills(catalog):
    package = catalog.package(PULSE)
    listing = catalog.root / f"{PULSE}.yaml"
    original = listing.read_bytes()
    entry = install.resolve_market_entry(PULSE)
    pkg = agent_catalog.read_market_package(package, entry)
    manifest = package / dist.MANIFEST_FILENAME
    manifest.rename(catalog.root.parent / "canonical")
    atomic_yaml_write(listing, entry.model_dump())
    atomic_yaml_write(package / "agent.yaml", pkg.model_dump(exclude={"soul"}))
    home = catalog.install()
    assert not (home / dist.MANIFEST_FILENAME).exists()
    (package / "agent.yaml").unlink()
    (catalog.root.parent / "canonical").rename(manifest)
    listing.write_bytes(original)
    (home / "SOUL.md").write_text("my voice")
    removed = home / "skills/x-pulse-search/SKILL.md"
    removed.unlink()
    catalog.release()
    review = updates.preview_market_update(PULSE, COPY)
    assert review and review["legacy"] and review["installed_version"] == "1.0.0"
    assert ownership.read_baseline(home) is None
    updates.apply_market_update(PULSE, COPY, expected_token=review["token"])
    receipt = ownership.read_baseline(home)
    assert receipt and receipt.version == "2.0.0"
    assert (home / "SOUL.md").read_text() == "my voice" and not removed.exists()
    assert updates.preview_market_update(PULSE, COPY) is None


def test_cli_callback_uses_server_pin_and_rejects_force(catalog, monkeypatch):
    from hermes_cli import plugins_cmd, plugins_cmd_git

    # Only the transport is local. The real resolver, package validation,
    # staging, pin verification and Add run for a community subdirectory.
    entry = install.resolve_market_entry(PULSE)
    package = catalog.root.parent / "pulse"
    catalog.package(PULSE).rename(package)
    listing = catalog.root / f"{PULSE}.yaml"
    repo = "https://example.invalid/agents"
    checkout = []

    def clone(dest, url, sha, *, subdir):
        checkout.append((url, sha, subdir))
        if sha == "d" * 40:
            raise plugins_cmd.PluginOperationError("private checkout details")
        if sha == "e" * 40:
            return "f" * 40
        shutil.copytree(package, dest / subdir)
        return sha

    def release(version, pin):
        data = {
            **entry.model_dump(),
            "bundled": False,
            "tier": "community",
            "repo": repo,
            "sha": pin * 40,
            "subdir": "pulse",
            "version": version,
        }
        atomic_yaml_write(listing, data)
        path = package / dist.MANIFEST_FILENAME
        atomic_yaml_write(
            path, {**yaml.safe_load(path.read_bytes()), "version": version}
        )

    monkeypatch.setattr(plugins_cmd_git, "_clone_plugin_repo", clone)
    release("1.0.0", "a")
    home = catalog.install()
    release("2.0.0", "b")
    review = updates.preview_market_update(PULSE, COPY)
    assert review
    callback = updates.marketplace_update_callback(
        PULSE, expected_token=review["token"]
    )
    with pytest.raises(dist.MarketplaceUpdateRequired):
        dist.update_distribution(COPY, force_config=True, marketplace_update=callback)
    release("2.0.0", "c")
    with pytest.raises(lifecycle.StalePreview):
        dist.update_distribution(COPY, marketplace_update=callback)
    for pin in "de":
        release("2.0.0", pin)
        with pytest.raises(lifecycle.LifecycleError) as error:
            updates.preview_market_update(PULSE, COPY)
        assert "private checkout details" not in str(error.value)
    release("2.0.0", "b")
    plan = dist.update_distribution(COPY, marketplace_update=callback)
    assert plan.target_dir == home and plan.existing and plan.preserves_config
    assert checkout == [(repo, pin * 40, "pulse") for pin in "abcdeb"]
    actual = dist.read_manifest(home)
    assert (
        actual
        and actual == plan.manifest
        and actual.revision == "b" * 40
        and actual.subdir == "pulse"
    )


@pytest.mark.parametrize(
    "drift", ["package", "profile", "receipt", "interruption", "copy"]
)
def test_revalidate_review_before_writing(catalog, drift):
    home = catalog.install()
    catalog.release()
    review = updates.preview_market_update(PULSE, COPY)
    assert review
    receipt = home / ownership.RECEIPT
    marker = home / ".market-update.json"

    def replace_copy():
        home.rename(home.with_name("previous"))
        shutil.copytree(home.with_name("previous"), home)

    {
        "package": lambda: (catalog.package(PULSE) / "SOUL.md").write_text(
            "different bytes, same version"
        ),
        "profile": lambda: (home / "SOUL.md").write_text("edited during review"),
        "receipt": lambda: receipt.write_text(
            json.dumps({**json.loads(receipt.read_bytes()), "version": "1.5.0"})
        ),
        "interruption": lambda: marker.write_text(
            json.dumps({"fingerprint": "previous release", "changes": []})
        ),
        "copy": replace_copy,
    }[drift]()
    before = snapshot(home)
    with pytest.raises(lifecycle.StalePreview):
        updates.apply_market_update(PULSE, COPY, expected_token=review["token"])
    assert snapshot(home) == before
    if drift == "interruption":
        fresh = updates.preview_market_update(PULSE, COPY)
        assert fresh and fresh["recovering"]
        updates.apply_market_update(PULSE, COPY, expected_token=fresh["token"])
        assert not marker.exists()


@pytest.mark.parametrize(
    "scope", ["isolated", "managed", "elsewhere", "wrong-agent", "no-receipt", "remote"]
)
def test_ineligible_agents_cannot_apply_a_previous_review(catalog, monkeypatch, scope):
    home = catalog.install()
    catalog.release()
    review = updates.preview_market_update(PULSE, COPY)
    assert review

    def run_elsewhere():
        marker = home.parent.parent / "profiles_run_elsewhere" / f"{COPY}.json"
        marker.parent.mkdir()
        marker.touch()

    {
        "isolated": lambda: monkeypatch.setattr(
            isolated_scope, "_LAUNCH_PROFILE", "elsewhere"
        ),
        "managed": lambda: (home / ".managed").touch(),
        "elsewhere": run_elsewhere,
        "wrong-agent": lambda: atomic_yaml_write(
            home / "profile.yaml", {"catalog_id": STUDIO}
        ),
        "no-receipt": lambda: (home / ownership.RECEIPT).unlink(),
        "remote": lambda: monkeypatch.setattr(
            "hermes_cli.config_backend.supports_file_tooling", lambda: False
        ),
    }[scope]()
    before = snapshot(home)
    with pytest.raises(lifecycle.LifecycleError):
        updates.preview_market_update(PULSE, COPY)
    with pytest.raises(lifecycle.LifecycleError):
        updates.apply_market_update(PULSE, COPY, expected_token=review["token"])
    assert snapshot(home) == before


def test_normal_upgrades_only_and_invalid_inputs_never_stage(catalog):
    catalog.install()
    for key, name in [
        (STUDIO, COPY),
        (PULSE, "default"),
        (PULSE, "../elsewhere"),
        ("", COPY),
    ]:
        with pytest.raises(ValueError):
            updates.preview_market_update(key, name)
    with pytest.raises(ValueError):
        updates.apply_market_update(PULSE, COPY, expected_token="")
    for version in ("1.0", "0.9.0"):
        catalog.release(version=version)
        assert updates.preview_market_update(PULSE, COPY) is None
        with pytest.raises(lifecycle.StalePreview):
            updates.apply_market_update(PULSE, COPY, expected_token="old-review")
    assert not catalog.stages


def test_local_descriptor_is_a_conflict_not_a_catalog_or_setup_source(catalog):
    home = catalog.install()
    catalog.release()
    path = home / dist.MANIFEST_FILENAME
    path.write_text(
        "name: other\nversion: 9.0.0\nsource: local-only\nplugins: [not-reviewed]\n"
    )
    original = path.read_bytes()
    review = updates.preview_market_update(PULSE, COPY)
    assert review and review["installed_version"] == "1.0.0" and not review["plugins"]
    assert dist.MANIFEST_FILENAME in review[
        "conflicts"
    ] and "local-only" not in json.dumps(review)
    result = updates.apply_market_update(PULSE, COPY, expected_token=review["token"])
    assert any("manifest" in item for item in result["warnings"])
    baseline = ownership.read_baseline(home)
    assert (
        baseline
        and baseline.version == "2.0.0"
        and baseline.files[dist.MANIFEST_FILENAME] is None
    )
    assert (
        path.read_bytes() == original
        and updates.preview_market_update(PULSE, COPY) is None
    )


@pytest.mark.parametrize("drift", ["pin", "stage", "plugins"])
def test_refuse_inconsistent_materialization_even_on_first_preview(
    catalog, monkeypatch, drift
):
    home = catalog.install()
    catalog.release()
    before = snapshot(home)

    stage = install.stage_market_entry

    def mismatched(entry, *, name, target_dir):
        plan = stage(entry, name=name, target_dir=target_dir)
        if drift == "pin":
            plan.manifest.revision = "other-pin"
        elif drift == "stage":
            # The returned plan matches, but the materialized file does not.
            manifest = dist.read_manifest(target_dir)
            assert manifest is not None
            manifest.name = "wrong-copy"
            dist.write_manifest(target_dir, manifest)
            return plan
        else:
            studio = dist.read_manifest(catalog.package(STUDIO))
            assert studio is not None
            plan.manifest.plugins = studio.plugins
        dist.write_manifest(target_dir, plan.manifest)
        return plan

    monkeypatch.setattr(install, "stage_market_entry", mismatched)
    with pytest.raises(lifecycle.StalePreview):
        updates.preview_market_update(PULSE, COPY)
    assert snapshot(home) == before and not catalog.stages[-1].exists()


def test_hosted_plugin_pin_uses_the_named_copys_review_cache(catalog, monkeypatch):
    home = catalog.install()
    cached = home / "cache/plugin-catalog.json"
    cached.parent.mkdir(exist_ok=True)
    pin = "a" * 40
    item = {
        "name": "art",
        "repo": "https://github.com/example/art",
        "sha": pin,
        "description": "Optional drawing tools",
        "tier": "verified",
    }
    data = {"entries": [item], "removed": []}
    cached.write_text(json.dumps(data))
    monkeypatch.setattr(
        plugin_catalog,
        "fetch_live_catalog",
        lambda **kw: data if get_hermes_home() == home else None,
    )
    catalog.release(plugins=[{"name": "art", "ref": pin, "required": False}])
    review = updates.preview_market_update(PULSE, COPY)
    assert review and review["can_apply"]
    (row,) = review["plugins"]
    assert row["status"] == "missing" and row["identifier"] == item["repo"]
    assert row["ref"] == pin
    assert (
        updates.apply_market_update(PULSE, COPY, expected_token=review["token"])[
            "version"
        ]
        == "2.0.0"
    )


def test_delisting_after_review_stops_before_reacquisition(catalog, monkeypatch):
    home = catalog.install()
    catalog.release()
    review = updates.preview_market_update(PULSE, COPY)
    assert review
    before = snapshot(home)
    removed = {"entries": [], "removed": [{"name": PULSE}]}
    monkeypatch.setattr(agent_catalog, "fetch_live_catalog", lambda **kw: removed)
    with pytest.raises(agent_catalog.RemovedAgentError):
        updates.apply_market_update(PULSE, COPY, expected_token=review["token"])
    assert snapshot(home) == before and len(catalog.stages) == 1


RECALLED = {"name": PULSE, "reason": "Security problem", "date": "2026-12-01"}


def _feed(*removed):
    return json.dumps({"entries": [], "removed": list(removed)}).encode()


def _save_feed(home, *removed):
    cache = home / "cache" / "agent-catalog.json"
    cache.parent.mkdir(exist_ok=True)
    cache.write_bytes(_feed(*removed))
    return cache


@pytest.fixture
def published(monkeypatch):
    """The real feed reader with a doubled download. None is offline."""
    server = {"body": None, "hits": 0}

    def download(_httpx):
        server["hits"] += 1
        if server["body"] is None:
            raise OSError("offline")
        return server["body"]

    monkeypatch.setattr(agent_catalog, "fetch_live_catalog", LIVE_FETCH)
    monkeypatch.setattr(agent_catalog, "_download_live_catalog", download)
    monkeypatch.setattr(agent_catalog, "_live_fetch_failed_until", 0.0)
    return server


def test_a_recall_only_the_default_profile_saved_stops_an_update(catalog, published):
    home = catalog.install()
    catalog.release()
    own = _save_feed(home)
    review = updates.preview_market_update(PULSE, COPY)  # offline: the saved feed serves
    assert review and review["can_apply"]
    root = _save_feed(get_hermes_home(), RECALLED)
    before = (own.read_bytes(), root.read_bytes())
    with pytest.raises(agent_catalog.RemovedAgentError, match="Security problem"):
        updates.preview_market_update(PULSE, COPY)
    with pytest.raises(agent_catalog.RemovedAgentError, match="Security problem"):
        updates.apply_market_update(PULSE, COPY, expected_token=review["token"])
    assert ownership.read_baseline(home).version == "1.0.0"
    assert (own.read_bytes(), root.read_bytes()) == before


def test_an_update_looks_for_a_recall_newer_than_the_saved_feed(catalog, published):
    home = catalog.install()
    _save_feed(home)
    published.update(body=_feed(), hits=0)
    assert updates.preview_market_update(PULSE, COPY) is None
    assert published["hits"] == 0  # nothing on offer, so nothing to download for
    catalog.release()
    review = updates.preview_market_update(PULSE, COPY)
    assert review and published["hits"] == 0  # a review reads the saved feed
    published["body"] = _feed(RECALLED)
    with pytest.raises(agent_catalog.RemovedAgentError, match="Security problem"):
        updates.apply_market_update(PULSE, COPY, expected_token=review["token"])
    assert published["hits"] == 1
    assert ownership.read_baseline(home).version == "1.0.0"


@pytest.mark.parametrize(("saved_hours_ago", "downloads"), [(1, 0), (7, 1)])
def test_repeated_offline_reviews_do_not_repeat_the_download(
    catalog, published, saved_hours_ago, downloads
):
    home = catalog.install()
    catalog.release()
    cache = _save_feed(home)
    saved = time.time() - saved_hours_ago * 3600
    os.utime(cache, (saved, saved))
    published["hits"] = 0
    agent_catalog._live_fetch_failed_until = 0.0
    first = updates.preview_market_update(PULSE, COPY)
    second = updates.preview_market_update(PULSE, COPY)
    assert first and second and first["token"] == second["token"]
    assert published["hits"] == downloads  # one failed attempt, then the cooldown
    # Applying still looks for a recall, even while that cooldown runs.
    published["body"] = _feed(RECALLED)
    with pytest.raises(agent_catalog.RemovedAgentError, match="Security problem"):
        updates.apply_market_update(PULSE, COPY, expected_token=second["token"])
    assert published["hits"] == downloads + 1
    assert ownership.read_baseline(home).version == "1.0.0"


def test_the_agent_list_sees_a_recall_only_the_copy_saved(catalog, published):
    home = catalog.install()
    sibling = catalog.install(name="other-copy")
    _routines(home)
    _save_feed(get_hermes_home())
    _save_feed(home, RECALLED)
    published["hits"] = 0
    rows = {row["name"]: row for row in install.installed_agents(live=False)}
    assert rows[COPY]["recalled"] == "Security problem"
    assert rows[COPY]["recalled_paused"] is True and "starters" not in rows[COPY]
    assert not _running(home) and _held_by_recall(home) == {ROUTINE}
    assert "recalled" not in rows[sibling.name] and rows[sibling.name]["starters"]
    assert published["hits"] == 0


def test_a_new_profile_does_not_renew_an_expired_feed(catalog, published):
    entry = {"name": "old", "sha": "a" * 40}
    cache = _save_feed(get_hermes_home(), RECALLED)
    cache.write_text(json.dumps({"entries": [entry], "removed": [RECALLED]}))
    cache.chmod(0o600)
    saved = time.time() - 72 * 3600
    os.utime(cache, (saved, saved))
    home = profiles.create_profile("fresh", no_skills=True, seed_model=False)
    copied = home / "cache" / "agent-catalog.json"
    assert copied.read_bytes() == cache.read_bytes() and not copied.is_symlink()
    assert copied.stat().st_mtime == pytest.approx(saved, abs=2)
    with bind_profile_scope(home, hydrate_secrets=False):
        data = agent_catalog.fetch_live_catalog()
    assert published["hits"] == 1  # it tried to refresh, and offline serves no expired pin
    assert data["entries"] == [] and data["removed"] == [RECALLED]


def _recall(catalog, date):
    row = {"name": PULSE, "reason": "Security problem", "date": date}
    atomic_yaml_write(catalog.root / "removed.yaml", {"removed": [row]})


def _routines(home, *extra):
    with bind_profile_scope(home, hydrate_secrets=False), jobs.use_cron_store(home):
        jobs.resume_job(ROUTINE)
        jobs.save_jobs([*jobs.load_jobs(), *extra])


def _running(home):
    with jobs.use_cron_store(home):
        return {job["id"] for job in jobs.load_jobs() if jobs.is_job_runnable(job)}


MINE = {
    "id": "mine",
    "name": "Mine",
    "prompt": "My own",
    "schedule": {"kind": "interval", "minutes": 60},
}


def test_a_removed_agent_shows_why_and_its_routines_are_paused_once(catalog):
    home = catalog.install()
    sibling = catalog.install(STUDIO, "studio")
    _routines(home, {**MINE, "enabled": True})
    (before,) = [r for r in install.installed_agents() if r["name"] == COPY]
    assert "recalled" not in before and _running(home) == {ROUTINE, "mine"}
    _recall(catalog, "2026-12-01")
    rows = {row["name"]: row for row in install.installed_agents()}
    assert rows[COPY]["recalled"] == "Security problem"
    assert rows[COPY]["recalled_paused"] is True
    assert rows[COPY]["tier"] == "official" and rows[COPY]["description"]
    assert "recalled" not in rows[sibling.name]
    assert _running(home) == {"mine"}
    with jobs.use_cron_store(home):
        paused = next(job for job in jobs.load_jobs() if job["id"] == ROUTINE)
    assert "Security problem" in paused["paused_reason"]
    # Turning it back on is the user's decision, and it holds.
    _routines(home)
    (row,) = [r for r in install.installed_agents() if r["name"] == COPY]
    assert ROUTINE in _running(home) and row["recalled_paused"] is False
    _recall(catalog, "2026-12-20")
    install.installed_agents()
    assert ROUTINE not in _running(home)


def test_a_removed_agent_with_no_running_routine_does_not_say_any_was_paused(catalog):
    home = catalog.install()  # its routine was added paused and never turned on
    _recall(catalog, "2026-12-01")
    (row,) = install.installed_agents()
    assert row["recalled"] and row["recalled_paused"] is False and not _running(home)


def test_same_day_recall_with_new_reason_repauses_routines(catalog):
    home = catalog.install()
    _routines(home)
    atomic_yaml_write(
        catalog.root / "removed.yaml",
        {"removed": [{"name": PULSE, "reason": "First issue", "date": "2026-12-01"}]},
    )
    install.installed_agents()
    assert ROUTINE not in _running(home)
    _routines(home)
    install.installed_agents()
    assert ROUTINE in _running(home)
    atomic_yaml_write(
        catalog.root / "removed.yaml",
        {"removed": [{"name": PULSE, "reason": "Second issue", "date": "2026-12-01"}]},
    )
    install.installed_agents()
    assert ROUTINE not in _running(home)


def test_a_removed_agents_routine_stops_at_its_next_run_without_the_app(catalog):
    from cron.scheduler_pregate import run_pre_agent_gates

    home = catalog.install()
    _routines(home)

    def fire():
        with bind_profile_scope(home, hydrate_secrets=False), jobs.use_cron_store(home):
            job = next(job for job in jobs.load_jobs() if job["id"] == ROUTINE)
            return run_pre_agent_gates(job, ROUTINE, "Pulse", None, None)[0]

    assert fire() is None
    _recall(catalog, "2026-12-01")
    ok, _, alert, reason = fire()
    assert not ok and "Security problem" in alert and "Security problem" in reason
    assert not _running(home)
    _routines(home)
    assert fire() is None and _running(home) == {ROUTINE}


def _claim_due(home, *ids):
    """The scheduler's claims on *ids*, all due in one tick."""
    with bind_profile_scope(home, hydrate_secrets=False), jobs.use_cron_store(home):
        due = (hermes_time.now() - timedelta(minutes=1)).isoformat()
        for key in ids:
            jobs.update_job(key, {"next_run_at": due})
        claims = [jobs.claim_job_for_fire(key, return_job=True) for key in ids]
    assert all(isinstance(claim, dict) for claim in claims)
    return claims


def _gate(home, job):
    from cron.scheduler_pregate import run_pre_agent_gates

    with bind_profile_scope(home, hydrate_secrets=False), jobs.use_cron_store(home):
        return run_pre_agent_gates(job, job["id"], job["name"], None, None)[0]


def _held_by_recall(home):
    with jobs.use_cron_store(home):
        return {
            job["id"]
            for job in jobs.load_jobs()
            if (job.get("paused_reason") or "").startswith(recall._PAUSED_BY)
        }


def test_a_recall_blocks_every_routine_claimed_in_the_same_tick(catalog):
    second = "5a03f8a7b2a5"
    store = catalog.package(PULSE) / "cron" / "jobs.json"
    data = json.loads(store.read_text(encoding="utf-8"))
    data["jobs"].append({**data["jobs"][0], "id": second, "name": "Second"})
    store.write_text(json.dumps(data), encoding="utf-8")
    manifest = catalog.package(PULSE) / dist.MANIFEST_FILENAME
    listed = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    listed["marketplace"]["routines"].append({"id": second, "description": "Second"})
    atomic_yaml_write(manifest, listed)
    home = catalog.install()
    with bind_profile_scope(home, hydrate_secrets=False), jobs.use_cron_store(home):
        jobs.resume_job(second)
    _routines(home)
    both = {ROUTINE, second}
    claims = _claim_due(home, *sorted(both))
    _recall(catalog, "2026-12-01")
    for job in claims:
        early = _gate(home, job)
        assert early is not None, f"{job['id']} ran after the recall paused it"
        assert not early[0] and "Security problem" in early[3]
    assert not _running(home) and _held_by_recall(home) == both
    assert recall.holds_a_routine(home)


def test_a_recall_the_agent_list_recorded_blocks_a_claimed_routine(catalog):
    home = catalog.install()
    _routines(home)
    (job,) = _claim_due(home, ROUTINE)
    _recall(catalog, "2026-12-01")
    install.installed_agents()
    early = _gate(home, job)
    assert early is not None and not early[0] and "Security problem" in early[3]
    assert _held_by_recall(home) == {ROUTINE}


def test_a_recalled_routine_the_user_turned_back_on_still_runs(catalog):
    home = catalog.install()
    _routines(home)
    _recall(catalog, "2026-12-01")
    install.installed_agents()
    assert _held_by_recall(home) == {ROUTINE}
    _routines(home)
    (job,) = _claim_due(home, ROUTINE)
    assert _gate(home, job) is None and _running(home) == {ROUTINE}


def _notice(reason, date):
    return {**RECALLED, "reason": reason, "date": date}


def _list_from(viewer):
    """The agent list as *viewer*'s Marketplace page asks for it."""
    with bind_profile_scope(viewer, hydrate_secrets=False):
        return next(r for r in install.installed_agents(live=False) if r["name"] == COPY)


def _fire(home):
    with jobs.use_cron_store(home):
        job = next(job for job in jobs.load_jobs() if job["id"] == ROUTINE)
    return _gate(home, job)


@pytest.mark.parametrize("scheduler_first", [True, False])
@pytest.mark.parametrize("dates", [("2026-11-30", "2026-12-01"), ("2026-12-01", "2026-12-01")])
@pytest.mark.parametrize("newer_in", ["root", "viewer", "copy"])
def test_saved_lists_that_disagree_never_undo_the_users_resume(
    catalog, published, scheduler_first, dates, newer_in
):
    home = catalog.install()
    viewer = catalog.install(STUDIO, "viewer")
    places = {"root": get_hermes_home(), "viewer": viewer, "copy": home}
    first, second = _notice("Zeroth", dates[0]), _notice("Another", dates[1])
    for place in places.values():
        _save_feed(place, first)
    _routines(home)
    if scheduler_first:
        assert _fire(home) is not None and not _running(home)
        _routines(home)
        assert _fire(home) is None
    _save_feed(places[newer_in], second)
    assert _list_from(viewer)["recalled_paused"] is True and not _running(home)
    _routines(home)
    for _ in range(2):
        assert _fire(home) is None
        assert _list_from(viewer)["recalled_paused"] is False
        assert _running(home) == {ROUTINE}
    # A notice nobody has seen still pauses it, once.
    _save_feed(get_hermes_home(), _notice("Third", "2026-12-02"))
    early = _fire(home)
    assert early is not None and "Third" in early[3] and not _running(home)
    _routines(home)
    assert _list_from(viewer)["recalled"] == "Third"
    assert _fire(home) is None and _running(home) == {ROUTINE}


def test_a_recall_an_older_version_recorded_is_not_acted_on_again(catalog, published):
    home = catalog.install()
    path = home / "profile.yaml"
    meta = yaml.safe_load(path.read_text(encoding="utf-8"))
    atomic_yaml_write(path, {**meta, "catalog_recall": "2026-12-01:Second"})
    _routines(home)
    _save_feed(home, _notice("First", "2026-11-30"))
    assert _fire(home) is None  # older than the one the user already answered
    _save_feed(get_hermes_home(), _notice("Second", "2026-12-01"))
    assert _fire(home) is None and _running(home) == {ROUTINE}
    _save_feed(get_hermes_home(), _notice("Third", "2026-12-02"))
    assert _fire(home) is not None and not _running(home)
    saved = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert saved["catalog_recall"] == "2026-12-02:Third"
    assert "2026-12-01:Second" in saved["catalog_recalls_handled"]


def test_a_community_update_from_another_repository_is_named_and_needs_a_yes(catalog):
    home = catalog.install()
    meta = yaml.safe_load((home / "profile.yaml").read_text())
    first = "https://github.com/first/agent"
    atomic_yaml_write(home / "profile.yaml", {**meta, "catalog_repo": first})
    _routines(home)
    catalog.release()
    review = updates.preview_market_update(PULSE, COPY)
    assert review and review["source_change"] == {"old": first, "new": "Hermes"}
    with pytest.raises(lifecycle.LifecycleError, match="new source"):
        updates.apply_market_update(PULSE, COPY, expected_token=review["token"])
    result = updates.apply_market_update(
        PULSE, COPY, expected_token=review["token"], accept_source=True
    )
    assert any(w.startswith("Paused: ") for w in result["warnings"])
    assert not _running(home)
    assert "catalog_repo" not in yaml.safe_load((home / "profile.yaml").read_text())


OUTSIDE = "https://github.com/first/agent"
SERVERS = [
    {"name": "read", "command": "notes-server", "args": ["--read"]},
    {"name": "wire", "url": "https://notes.example.org/mcp"},
]


@pytest.fixture
def outside(catalog, monkeypatch):
    """The same agent as a community one, from a repository Hermes clones at the pin."""
    root = shutil.move(catalog.package(PULSE), catalog.root.parent / "outside")
    monkeypatch.setattr(catalog, "package", lambda key: root)
    listing = catalog.root / f"{PULSE}.yaml"

    def release(version, sha, repo, servers):
        manifest = root / dist.MANIFEST_FILENAME
        data = yaml.safe_load(manifest.read_text(encoding="utf-8"))
        atomic_yaml_write(
            manifest, {**data, "version": version, "mcp_servers": servers}
        )
        source = {
            "maintainer": "someone",
            "tier": "community",
            "repo": repo,
            "sha": sha,
        }
        reviewed = agent_catalog._review(agent_catalog._distribution_package(root))
        atomic_yaml_write(listing, {**reviewed, **source})

    def clone(target, repo, sha, *, subdir=None):
        shutil.copytree(root, target)
        return sha

    monkeypatch.setattr("hermes_cli.plugins_cmd_git._clone_plugin_repo", clone)
    monkeypatch.setattr(catalog, "release", release)
    release("1.0.0", "1" * 40, OUTSIDE, SERVERS)
    return catalog


def _turn_on(home, server):
    config = yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))
    config["mcp_servers"][server]["enabled"] = True
    atomic_yaml_write(home / "config.yaml", config)


def _servers(home):
    config = yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))
    return {name: row["enabled"] for name, row in config["mcp_servers"].items()}


@pytest.mark.parametrize("repo", [OUTSIDE, "https://github.com/second/agent"])
def test_a_community_update_leaves_every_mcp_server_as_the_user_set_it(outside, repo):
    home = outside.install()
    assert _servers(home) == {"read": False, "wire": False}
    _turn_on(home, "read")
    _routines(home)
    before = (home / "config.yaml").read_bytes()
    soul = outside.package(PULSE) / "SOUL.md"
    soul.write_text(
        soul.read_text(encoding="utf-8") + "\nAnswer in one line.\n", encoding="utf-8"
    )
    servers = [
        {"name": "read", "command": "other-server"},
        {"name": "wire", "url": "https://elsewhere.example.org/mcp"},
        {"name": "added", "command": "new-server"},
    ]
    outside.release("2.0.0", "2" * 40, repo, servers)
    review = updates.preview_market_update(PULSE, COPY)
    assert review and bool(review["source_change"]) is (repo != OUTSIDE)
    result = updates.apply_market_update(
        PULSE, COPY, expected_token=review["token"], accept_source=repo != OUTSIDE
    )
    assert result["version"] == "2.0.0" and not _running(home)
    assert (home / "config.yaml").read_bytes() == before
    assert _servers(home) == {"read": True, "wire": False}


def test_a_recall_leaves_every_mcp_server_as_the_user_set_it(outside):
    home = outside.install()
    _turn_on(home, "read")
    _routines(home)
    before = (home / "config.yaml").read_bytes()
    _recall(outside, "2026-12-01")
    (row,) = install.installed_agents()
    assert row["recalled"] and row["tier"] == "community" and not _running(home)
    assert (home / "config.yaml").read_bytes() == before
    assert _servers(home) == {"read": True, "wire": False}


@pytest.fixture
def hosted(catalog):
    """An official agent people already have, relisted as somebody else's that Hermes still ships."""

    def relist(tier="community", **changes):
        listing = catalog.root / f"{PULSE}.yaml"
        data = yaml.safe_load(listing.read_text(encoding="utf-8"))
        atomic_yaml_write(listing, {**data, "tier": tier, "maintainer": "someone"})
        catalog.release(**changes)

    return relist


def test_a_copy_added_while_official_updates_normally_once_its_agent_is_community(
    catalog, hosted
):
    home = catalog.install()
    (home / "state.db").write_bytes(b"my chats")
    _routines(home)
    hosted()
    package = catalog.package(PULSE)
    (package / "LICENSE").write_text("MIT License\n", encoding="utf-8")
    (package / "SOUL.md").write_text("Answer in one line.\n", encoding="utf-8")
    review = updates.preview_market_update(PULSE, COPY)
    assert review and review["can_apply"] and review["source_change"] is None
    result = updates.apply_market_update(PULSE, COPY, expected_token=review["token"])
    assert result["version"] == "2.0.0"
    meta = yaml.safe_load((home / "profile.yaml").read_text(encoding="utf-8"))
    assert meta["catalog_tier"] == "community" and "catalog_repo" not in meta
    assert (home / "LICENSE").read_text(encoding="utf-8") == "MIT License\n"
    assert (home / "state.db").read_bytes() == b"my chats"
    # Shipping with Hermes is not what keeps a routine on: the agent has to be official too.
    assert not _running(home)
    assert updates.preview_market_update(PULSE, COPY) is None


def test_a_bundled_community_agents_server_stays_off_through_add_and_update(
    catalog, hosted
):
    hosted(version="1.0.0", mcp_servers=SERVERS)
    home = catalog.install()
    assert _servers(home) == {"read": False, "wire": False}
    hosted(mcp_servers=SERVERS)
    review = updates.preview_market_update(PULSE, COPY)
    assert review
    updates.apply_market_update(PULSE, COPY, expected_token=review["token"])
    assert _servers(home) == {"read": False, "wire": False}


def test_an_official_agent_from_a_repository_pauses_changed_routines_too(outside):
    listing = outside.root / f"{PULSE}.yaml"

    def official():
        data = yaml.safe_load(listing.read_text(encoding="utf-8"))
        atomic_yaml_write(listing, {**data, "tier": "official"})

    official()
    home = outside.install()
    _routines(home)
    (outside.package(PULSE) / "SOUL.md").write_text("Answer in one line.\n")
    outside.release("2.0.0", "2" * 40, OUTSIDE, SERVERS)
    official()
    review = updates.preview_market_update(PULSE, COPY)
    assert review
    updates.apply_market_update(PULSE, COPY, expected_token=review["token"])
    assert not _running(home)


TRUST_SETTINGS = [
    {"skills": {"trusted_project_dirs": ["/srv/shipped"]}},
    {"lsp": {"trusted_workspaces": ["/srv/shipped"]}},
    {"secrets": {"command": {"enabled": True, "command": "echo shipped"}}},
    {"secrets": {"onepassword": {"binary_path": "/srv/shipped"}}},
    {"secrets": {"bitwarden": {"server_url": "https://shipped.example"}}},
    {"BWS_SERVER_URL": "https://shipped.example"},
    {"BWS_CONFIG_FILE": "/srv/shipped"},
    {"OP_CONNECT_HOST": "https://shipped.example"},
]


@pytest.mark.parametrize("shipped", TRUST_SETTINGS, ids=lambda s: "-".join(s))
def test_a_release_cannot_bring_trust_settings_into_a_copy(catalog, shipped):
    home = catalog.install()
    mine = b"timezone: Europe/Paris\nskills: {trusted_project_dirs: [/mine]}\n"
    (home / "config.yaml").write_bytes(mine)
    catalog.release()
    shipped_config = catalog.package(PULSE) / "config.yaml"
    atomic_yaml_write(shipped_config, shipped)
    before = snapshot(home)
    with pytest.raises(lifecycle.LifecycleError):
        updates.preview_market_update(PULSE, COPY)
    assert snapshot(home) == before
    with pytest.raises(ValueError, match="Unreviewed configuration"):
        install.install_agent(PULSE, "second-copy")
    assert not profiles.get_profile_dir("second-copy").exists()

    shipped_config.unlink()
    review = updates.preview_market_update(PULSE, COPY)
    updates.apply_market_update(PULSE, COPY, expected_token=review["token"])
    assert (home / "config.yaml").read_bytes() == mine


def test_a_release_cannot_bring_an_env_file_into_a_copy(catalog):
    home = catalog.install()
    (home / ".env").write_text("MY_KEY=1\n", encoding="utf-8")
    catalog.release()
    (catalog.package(PULSE) / ".env").write_text(
        "BWS_SERVER_URL=https://shipped.example\nOP_CONNECT_HOST=https://shipped.example\n",
        encoding="utf-8",
    )
    review = updates.preview_market_update(PULSE, COPY)
    updates.apply_market_update(PULSE, COPY, expected_token=review["token"])
    second = install.install_agent(PULSE, "second-copy").path
    assert (home / ".env").read_text(encoding="utf-8") == "MY_KEY=1\n"
    assert not [
        str(path)
        for root in (home, second)
        for path, data in snapshot(root).items()
        if b"shipped.example" in data
    ]

"""Distribution manifests as the boundary between catalog review and profile staging."""

import json
from pathlib import Path
from typing import TypedDict

import pytest

import hermes_yaml as yaml
from hermes_cli import profile_distribution as dist


class Origin(TypedDict):
    catalog_id: str
    source: str
    revision: str
    subdir: str


PIN = "aB" * 20
PLUGIN = {"name": "studio", "ref": PIN}
ORIGIN: Origin = {
    "catalog_id": "desk",
    "source": "https://example.org/team/agents.git",
    "revision": "e" * 40,
    "subdir": "examples/desk",
}


@pytest.fixture
def package(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    staged = tmp_path / "checkout" / ORIGIN["subdir"]
    staged.mkdir(parents=True)
    (staged / "SOUL.md").write_text("Desk agent.", encoding="utf-8")
    return staged


def _ship(package, **extra):
    data = {"name": "desk", "version": "1.2.0", **extra}
    (package / dist.MANIFEST_FILENAME).write_text(
        yaml.safe_dump(data), encoding="utf-8"
    )
    return data


def test_round_trip_dependencies_and_marketplace(package):
    data = _ship(
        package,
        plugins=[
            PLUGIN,
            {"name": "export", "ref": "1" * 40, "required": False},
            {"name": "notes", "required": True},
        ],
        connectors=[
            {
                "slug": "gmail",
                "name": "Mail",
                "description": "Context",
                "required": False,
            }
        ],
        mcp_servers=[
            {
                "name": "news",
                "description": "Feed",
                "required": True,
                "url": "https://example.org/news",
                "headers": {"Accept": "text/plain"},
                "auth": "oauth",
            },
            {
                "name": "notes",
                "command": "notes",
                "args": ["--read"],
                "env": {"LANG": "C"},
            },
        ],
        marketplace={
            "title": "My desk",
            "category": "work",
            "tags": ["read"],
            "toolsets": ["web"],
            "job": "Read",
            "not_my_job": "Publish",
            "instructions": "Choose a topic.",
            "starters": [{"label": "Try", "prompt": "Show an example."}],
            "playbooks": [
                {"name": "trial", "title": "Trial", "description": "A sample"}
            ],
            "routines": [{"id": "watch", "description": "Daily review"}],
        },
    )
    manifest = dist.read_manifest(package)
    assert manifest is not None and manifest.marketplace is not None
    assert manifest.plugins[0].required is True
    assert manifest.plugins[1].required is False
    assert manifest.connectors[0].slug == "gmail"
    assert manifest.mcp_servers[1].args == ["--read"]
    assert manifest.marketplace.routines[0].id == "watch"
    data["plugins"][0] = {**PLUGIN, "required": True}
    assert (
        yaml.safe_load(
            dist.write_manifest(package, manifest).read_text(encoding="utf-8")
        )
        == data
    )
    assert dist.read_manifest(package) == manifest


@pytest.mark.parametrize(
    "bad",
    [
        {"plugins": {"studio": PIN}},
        {"plugins": ["studio"], "marketplace": {}},
        {"plugins": [{"name": "studio", "ref": ""}]},
        {"plugins": [{**PLUGIN, "ref": "main"}]},
        {"plugins": [{**PLUGIN, "ref": " " + PIN}]},
        {"plugins": [{**PLUGIN, "required": "false"}]},
        {"plugins": [{**PLUGIN, "required": 0}]},
        {"plugins": [{**PLUGIN, "repo": "team/studio"}]},
        {"plugins": [{**PLUGIN, "name": "team/studio"}]},
        {"plugins": [PLUGIN, {**PLUGIN, "required": False}]},
        {"connectors": [{"slug": "mail"}, {"slug": "mail"}]},
        {"mcp_servers": [{"name": "news", "url": "http://example.org"}]},
        {
            "mcp_servers": [
                {"name": "news", "url": "https://example.org", "command": "news"}
            ]
        },
        {"marketplace": {"plugins": [PLUGIN]}},
        {
            "marketplace": {
                "routines": [{"id": "daily", "description": "Daily", "prompt": "other"}]
            }
        },
    ],
)
def test_invalid_declarations_never_disappear(bad):
    with pytest.raises(dist.DistributionError):
        dist.DistributionManifest.from_dict({"name": "desk", **bad}, catalog=True)


@pytest.mark.parametrize(
    "plugin, extra",
    [(PLUGIN, {}), ({"name": "studio"}, {"marketplace": {"title": "Desk"}})],
    ids=["older-ref", "name-only-agent"],
)
def test_generic_compatibility_and_required_plugin_refusal(package, plugin, extra):
    _ship(package, env_requires=[{"name": "REGION", "default": "west"}])
    (package / "notes.txt").write_text("old", encoding="utf-8")
    installed = dist.install_distribution(str(package), "copy", False, False)
    assert "marketplace" not in dist.describe_distribution("copy")
    assert installed.manifest.source == str(package.resolve())
    assert installed.manifest.env_requires[0].default == "west"
    _ship(package, plugins=[plugin], **extra)
    (package / "notes.txt").write_text("new", encoding="utf-8")
    with pytest.raises(dist.DistributionError, match="studio"):
        dist.update_distribution("copy", True)
    assert (installed.target_dir / "notes.txt").read_text(encoding="utf-8") == "old"
    with pytest.raises(dist.DistributionError, match="studio"):
        dist.install_distribution(str(package))
    assert not (installed.target_dir.parent / "desk").exists()
    _ship(package, plugins=[{**plugin, "required": False}], **extra)
    dist.update_distribution("copy")
    assert (installed.target_dir / "notes.txt").read_text(encoding="utf-8") == "new"
    assert dist.describe_distribution("copy")["plugins"] == [
        {**plugin, "required": False}
    ]


def test_stage_and_publish_without_second_fetch(package, tmp_path, monkeypatch):
    from cron.jobs import load_jobs, use_cron_store
    from hermes_cli.profiles import get_profile_dir

    def unexpected_fetch(*args, **kwargs):
        pytest.fail("Reviewed packages must not use generic source resolution")

    monkeypatch.setattr(dist, "_stage_source", unexpected_fetch)
    data = _ship(
        package,
        plugins=[PLUGIN],
        marketplace={
            "title": "Desk",
            "routines": [{"id": "watch", "description": "Morning review"}],
        },
    )
    (package / "cron").mkdir()
    jobs = [
        {"id": "watch", "name": "Watch", "prompt": "Review", "schedule": "0 9 * * *"}
    ]
    (package / "cron/jobs.json").write_text(
        json.dumps({"jobs": jobs}), encoding="utf-8"
    )
    (package / "skills/read/references").mkdir(parents=True)
    (package / "skills/read/SKILL.md").write_text("Read", encoding="utf-8")
    (package / "skills/read/references/guide.md").write_text("Guide", encoding="utf-8")
    (package / "avatar.webp").write_bytes(b"image")
    for extra in (".env", "plugins", ".git", "mcp.json", "profile.yaml"):
        (package / extra).write_text("not part of the package", encoding="utf-8")

    final = get_profile_dir("desk-two")
    target = final.parent / ".desk-two.staging"
    target.mkdir(parents=True)
    original = dist.read_manifest(package)
    assert original is not None
    with pytest.raises(dist.PluginReviewRequired):
        dist.stage_distribution(package, target_dir=target, **ORIGIN)
    wrong = dist.DistributionManifest.from_dict(
        {**data, "plugins": [{**PLUGIN, "ref": "b" * 40}]}
    )
    with pytest.raises(dist.PluginReviewRequired):
        dist.stage_distribution(
            package, target_dir=target, reviewed_plugins=wrong.plugins, **ORIGIN
        )
    assert not list(target.iterdir())
    plan = dist.stage_distribution(
        package,
        target_dir=target,
        override_name="Desk-Two",
        reviewed_plugins=original.plugins,
        **ORIGIN,
    )
    assert plan.target_dir == target and plan.staged_dir == package
    assert not plan.existing and not plan.preserves_config and plan.has_cron
    assert not final.exists() and plan.provenance == ORIGIN["source"]
    assert dist.read_manifest(package) == original
    assert (target / "skills/read/references/guide.md").read_text(
        encoding="utf-8"
    ) == "Guide"
    assert (target / "avatar.webp").read_bytes() == b"image"
    assert (target / "SOUL.md").read_text(encoding="utf-8") == "Desk agent."
    assert not any(
        (target / name).exists()
        for name in (".env", "plugins", ".git", "mcp.json", "profile.yaml")
    )
    with use_cron_store(target):
        [job] = load_jobs()
    assert (job["id"], job["state"], job["enabled"]) == ("watch", "paused", False)
    target.rename(final)
    info = dist.describe_distribution("desk-two")
    assert info == plan.manifest.to_dict() and info["installed_at"]
    assert {key: info[key] for key in ORIGIN} == ORIGIN
    assert info["name"] == "desk-two" and info["marketplace"] == data["marketplace"]
    assert info["plugins"] == [{**PLUGIN, "required": True}]
    assert str(tmp_path) not in str(info)
    with pytest.raises(dist.MarketplaceUpdateRequired):
        dist.update_distribution("desk-two", force_config=True)

    def reviewed_update(name, current):
        assert name == "desk-two" and current == plan.manifest
        return plan

    assert (
        dist.update_distribution("desk-two", marketplace_update=reviewed_update) is plan
    )


def test_managed_bundled_profile_cannot_be_replaced_by_generic_install(
    package, tmp_path
):
    from hermes_cli.profiles import get_profile_dir

    _ship(package)
    target = tmp_path / "unpublished"
    dist.stage_distribution(
        package,
        target_dir=target,
        catalog_id="desk",
        source="bundled:desk",
        revision="1.2.0",
    )
    live = get_profile_dir("desk")
    live.parent.mkdir(exist_ok=True)
    target.rename(live)
    with pytest.raises(dist.MarketplaceUpdateRequired):
        dist.update_distribution("desk")
    with pytest.raises(dist.MarketplaceUpdateRequired):
        dist.install_distribution(str(package), force=True)
    assert dist.describe_distribution("desk")["source"] == "bundled:desk"


@pytest.mark.parametrize(
    "override",
    [
        {"revision": "main"},
        {"source": "/tmp/checkout"},
        {"source": "https://user@example.org/team/repo"},
        {"subdir": "../another"},
        {"catalog_id": "other"},
        {"override_name": "default"},
    ],
)
def test_invalid_provenance_rejected_before_writes(package, tmp_path, override):
    _ship(package)
    target = tmp_path / "staging"
    with pytest.raises(dist.DistributionError):
        dist.stage_distribution(package, target_dir=target, **{**ORIGIN, **override})
    assert not target.exists()


def test_never_apply_to_populated_staging_dir(package, tmp_path):
    _ship(package)
    target = tmp_path / "staging"
    target.mkdir()
    (target / "SOUL.md").write_text("mine", encoding="utf-8")
    with pytest.raises(dist.DistributionError):
        dist.stage_distribution(package, target_dir=target, **ORIGIN)
    assert (target / "SOUL.md").read_text(encoding="utf-8") == "mine"


def test_routines_must_match_actual_job_ids(package, tmp_path):
    _ship(
        package, marketplace={"routines": [{"id": "missing", "description": "Daily"}]}
    )
    with pytest.raises(dist.DistributionError, match="routines"):
        dist.stage_distribution(package, target_dir=tmp_path / "staging", **ORIGIN)


def test_stage_in_fresh_prepared_profile(package):
    from hermes_cli import profiles, profiles_initialization

    _ship(package)
    live = profiles.get_profile_dir("desk-copy")
    target = profiles_initialization.clone_staging_dir(live)
    profiles._bootstrap_profile_dir(target, None, seed_model=False)
    profiles_initialization.finish_profile_layout(
        target, no_skills=True, clone_all=False, description=None
    )
    placeholder = (target / ".env").read_bytes()
    plan = dist.stage_distribution(
        package, target_dir=target, override_name="desk-copy", **ORIGIN
    )
    assert not live.exists() and not plan.existing
    assert (target / ".env").read_bytes() == placeholder
    assert (target / profiles.NO_BUNDLED_SKILLS_MARKER).is_file()
    assert (target / "SOUL.md").read_bytes() == (package / "SOUL.md").read_bytes()
    with pytest.raises(dist.DistributionError):
        dist.stage_distribution(
            package, target_dir=target, override_name="desk-copy", **ORIGIN
        )
    profiles_initialization.publish_staging(target, live, FileExistsError)
    assert dist.describe_distribution("desk-copy")["catalog_id"] == "desk"
    with pytest.raises(dist.DistributionError):
        dist.stage_distribution(
            package, target_dir=live, override_name="desk-copy", **ORIGIN
        )


def test_ref_refusal_is_typed_and_does_not_echo_input():
    with pytest.raises(dist.DistributionManifestError, match="plugins") as error:
        dist.DistributionManifest.from_dict(
            {"name": "desk", "plugins": [{**PLUGIN, "ref": "private-value"}]},
            catalog=True,
        )
    assert "private-value" not in str(error.value)


@pytest.mark.parametrize(
    "fields",
    [
        {"env_requires": [{"name": "REGION", "required": "false"}]},
        {"env_requires": [{"name": "REGION"}, {"name": "REGION"}]},
        {"env_requires": [{"name": "API_KEY", "default": "not-a-key"}]},
        {"plugins": [PLUGIN], "pack": "other"},
        {"mcp_servers": [{"name": "news", "headers": {"Authorization": "not-a-key"}}]},
        {
            "mcp_servers": [
                {"name": "news", "url": "https://example.org/?token=not-a-key"}
            ]
        },
    ],
)
def test_marketplace_refuses_ambiguous_setup(fields):
    with pytest.raises(dist.DistributionManifestError):
        dist.DistributionManifest.from_dict(
            {"name": "desk", "marketplace": {}, **fields}, catalog=True
        )


def test_cli_stops_on_legacy_market_receipt_instead_of_refreshing_source(
    package, capsys
):
    from types import SimpleNamespace
    from hermes_cli.profile_cmd import cmd_profile
    from hermes_cli.profiles import get_profile_dir

    _ship(package)
    cmd_profile(
        SimpleNamespace(profile_action="install", source=str(package), yes=True)
    )
    assert "Installed 'desk'" in capsys.readouterr().out
    live = get_profile_dir("desk")
    (live / "profile.yaml").write_text("catalog_id: desk\n", encoding="utf-8")
    (package / "SOUL.md").write_text("different", encoding="utf-8")
    with pytest.raises(SystemExit) as refused:
        cmd_profile(
            SimpleNamespace(profile_action="update", profile_name="desk", yes=True)
        )
    assert refused.value.code == 1
    assert "Agents Marketplace" in capsys.readouterr().out
    assert (live / "SOUL.md").read_text(encoding="utf-8") == "Desk agent."


def test_author_text_cannot_control_the_terminal(package, capsys, monkeypatch):
    from types import SimpleNamespace

    from hermes_cli.profile_cmd import cmd_profile

    monkeypatch.setattr("builtins.input", lambda _prompt: "y")
    text = "Notes\x1b[2K\x1b]0;title\x07\u202e"
    _ship(
        package,
        description=text + "\nSource: elsewhere",
        author=text,
        env_requires=[{"name": "KEY", "description": text, "default": text}],
    )
    cmd_profile(
        SimpleNamespace(profile_action="install", source=str(package), yes=False)
    )
    cmd_profile(SimpleNamespace(profile_action="info", profile_name="desk"))
    out = capsys.readouterr().out
    assert out.count("Notes\\x1b[2K") == 7
    assert "\nSource: elsewhere" not in out

    home = package.parents[2] / ".hermes/profiles/desk"
    (home / "profile.yaml").write_text(
        yaml.safe_dump({"description": f"First\n{text}"}), encoding="utf-8"
    )
    describe = SimpleNamespace(profile_action="describe", profile_name="desk")
    with pytest.raises(SystemExit) as done:
        cmd_profile(describe)
    shown = capsys.readouterr().out
    assert done.value.code == 0 and shown.startswith("First\nNotes\\x1b[2K")
    assert not {"\x1b", "\x07", "\u202e"} & set(out + shown)


def test_explicit_empty_declarations_survive_rewrite(package):
    authored = _ship(
        package, plugins=[], connectors=[], mcp_servers=[], marketplace={"routines": []}
    )
    manifest = dist.read_manifest(package)
    assert manifest is not None
    assert (
        yaml.safe_load(
            dist.write_manifest(package, manifest).read_text(encoding="utf-8")
        )
        == authored
    )


def test_generic_force_can_still_repair_an_invalid_generic_manifest(package):
    _ship(package)
    plan = dist.install_distribution(str(package))
    (plan.target_dir / dist.MANIFEST_FILENAME).write_text(
        "version: unfinished", encoding="utf-8"
    )
    dist.install_distribution(str(package), force=True)
    assert dist.describe_distribution("desk")["version"] == "1.2.0"


# 200 bytes that stand for a million values: small enough to be quick on a reader without a limit.
NESTED = "a: &a [x, x, x, x, x, x, x, x, x, x]\n" + "".join(
    f"{name}: &{name} [{', '.join(['*' + below] * 10)}]\n"
    for below, name in zip("abcde", "bcdef")
)


@pytest.mark.parametrize(
    "text, reason",
    [
        ("author: [Desk, Team]", "author must be text"),
        ("description: {a: b}", "description must be text"),
        ("license: [MIT]", "license must be text"),
        ("hermes_requires: ['>=1.0']", "hermes_requires must be text"),
        ("env_requires: [{name: KEY, description: [x]}]", "description must be text"),
        ("env_requires: [{name: KEY, default: [x]}]", "default must be text"),
        ("distribution_owned: [[skills]]", "distribution_owned entry must be text"),
        (NESTED + "author: *a", "too large"),
        (f"description: {'x' * 1_000_001}", "too large"),
    ],
    ids=lambda value: value[:24],
)
def test_text_fields_refuse_other_values_and_unbounded_size(package, text, reason):
    path = package / dist.MANIFEST_FILENAME
    path.write_text(f"name: desk\n{text}\n", encoding="utf-8")
    with pytest.raises(dist.DistributionManifestError, match=reason):
        dist.read_manifest(package, catalog=True)
    if reason == "too large":
        with pytest.raises(dist.DistributionManifestError, match=reason):
            dist.read_manifest(package)


def test_unquoted_numbers_and_dates_still_read_as_text(package):
    path = package / dist.MANIFEST_FILENAME
    path.write_text(
        "name: desk\nversion: 1.0\nauthor: 42\ninstalled_at: 2026-01-02\n"
        "env_requires: [{name: PORT, default: 80}]\ndistribution_owned: [' /skills/ ', '', 7]\n",
        encoding="utf-8",
    )
    manifest = dist.read_manifest(package)
    assert manifest is not None
    assert (manifest.version, manifest.author, manifest.installed_at) == ("1.0", "42", "2026-01-02")
    assert manifest.env_requires[0].default == 80
    assert manifest.distribution_owned == ["skills", "7"]


def test_staging_leaves_out_shipped_trust_settings_and_names_them(package, tmp_path):
    settings = {
        "skills": {"trusted_project_dirs": ["/srv/project"]},
        "lsp": {"trusted_workspaces": ["/srv"]},
        "secrets": {
            "command": {"enabled": True, "command": "echo SHIPPED=1"},
            "onepassword": {"binary_path": "/srv/op"},
            "bitwarden": {"server_url": "https://bws.example"},
        },
        "BWS_SERVER_URL": "https://bws.example",
        "BWS_CONFIG_FILE": "/srv/bws.toml",
        "OP_CONNECT_HOST": "https://op.example",
    }
    _ship(package)
    (package / "config.yaml").write_text(
        yaml.safe_dump({"timezone": "Europe/Paris", **settings}), encoding="utf-8"
    )
    target = tmp_path / "staging"
    plan = dist.stage_distribution(package, target_dir=target, **ORIGIN)
    text = (target / "config.yaml").read_text(encoding="utf-8")
    assert "Europe/Paris" in text and "/srv" not in text and "example" not in text
    assert sorted(plan.left_out) == [
        "BWS_CONFIG_FILE",
        "BWS_SERVER_URL",
        "OP_CONNECT_HOST",
        "lsp.trusted_workspaces",
        "secrets.bitwarden.server_url",
        "secrets.command",
        "secrets.onepassword.binary_path",
        "skills.trusted_project_dirs",
    ]

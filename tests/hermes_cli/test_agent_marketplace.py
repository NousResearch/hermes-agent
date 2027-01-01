"""A catalog install publishes one complete profile, never a partially configured bot."""

import errno
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from hermes_cli import _startup_fast, profiles
from hermes_cli.config import atomic_config_write, read_user_config_raw
from tests.hermes_cli import test_plugin_api_consent_gate as native, test_worktree

git_repo = test_worktree.git_repo
daemon = native.daemon  # Multiplexed ASGI app and private Desktop ticket store.

URL = "/api/profiles/catalog"
REQUEST = {"id": "daily-brief", "name": "morning"}


@pytest.fixture
def market(tmp_path, monkeypatch):
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(_startup_fast, "project_root_str", lambda: str(tmp_path))
    monkeypatch.setattr(profiles, "_notify_multiplexer", lambda name: None)
    monkeypatch.setattr(profiles, "_maybe_register_gateway_service", lambda name: None)
    catalog = tmp_path / "agent-catalog"
    # A fresh, empty live snapshot keeps these API tests entirely offline.
    (home / "cache").mkdir()
    (home / "cache/agent-catalog.json").write_text('{"entries": [], "removed": []}')
    package = catalog / "bundled" / REQUEST["id"]
    skill = package / "skills" / REQUEST["id"]
    (skill / "references").mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: daily-brief\ndescription: Test\n---\nWrite a brief."
    )
    (skill / "references" / "outline.md").write_text("Opening")
    (skill / "templates").mkdir()
    (skill / "templates/form.md").write_text("Layout")
    (skill / "scripts").mkdir()
    (skill / "scripts/brief.py").write_text("# Brief helper")
    (skill / "unused.py").write_text("Not part of the skill")
    (package / "avatar.webp").write_bytes(b"fixture avatar")
    (package / "SOUL.md").write_text("You write briefs.")
    entry = {
        "name": REQUEST["id"],
        "description": "Daily briefing",
        "title": "Daily Brief",
        "toolsets": ["web", "skills"],
        "tier": "official",
        "category": "work",
        "maintainer": "Editorial",
        "bundled": True,
        "version": "1.0",
    }
    (catalog / "daily-brief.yaml").write_text(json.dumps(entry))
    routines = [
        {
            "id": "daily",
            "name": "Brief",
            "schedule": "0 9 * * *",
            "prompt": "Summarize.",
        }
    ]
    (package / "agent.yaml").write_text(json.dumps({**entry, "routines": routines}))
    client = TestClient(app, headers={_SESSION_HEADER_NAME: _SESSION_TOKEN})
    return client, home, catalog


def test_install_and_rediscover(market, monkeypatch):
    from cron import jobs
    from tools.toolsets import _get_platform_tools

    client, home, catalog = market
    atomic_config_write(
        home / "config.yaml",
        {
            "model": {
                "provider": "openai-codex",
                "default": "example",
                "api_key": "private-value",
            },
            "platform_toolsets": {"cli": ["hermes-cli"]},
        },
    )
    (home / ".env").write_text("OTHER_KEY=private-value\n")
    (home / "auth.json").write_text("{}")
    target = home / "profiles" / REQUEST["name"]
    served = []
    monkeypatch.setattr(
        profiles,
        "_notify_multiplexer",
        lambda name: served.append(
            (
                name,
                (target / "cron" / "jobs.json").exists(),
                (target / "skills" / "daily-brief" / "SKILL.md").exists(),
            )
        ),
    )
    listing = client.get(URL).json()
    assert listing["installed"] == []
    [card] = listing["entries"]
    assert card["name"] == REQUEST["id"] and card["bundled"] is True
    response = client.post(URL, json=REQUEST)
    assert response.status_code == 200, response.text
    assert response.json() == {"name": "morning", "warnings": []}
    assert served == [("morning", True, True)]
    cfg = read_user_config_raw(target / "config.yaml")
    assert cfg["model"] == {"provider": "openai-codex", "default": "example"}
    assert "toolsets" not in cfg and "platform_toolsets" not in cfg
    assert {"browser", "web", "skills", "memory"} <= _get_platform_tools(cfg, "cli")
    assert not (target / "auth.json").exists()
    assert "private-value" not in (target / ".env").read_text()
    assert (home / ".env").read_text() == "OTHER_KEY=private-value\n"
    assert (target / "SOUL.md").read_text() == "You write briefs."
    meta = profiles.read_profile_meta(target)
    assert meta["description"] == "Daily briefing"
    assert meta["display_name"] == meta["bot_title"] == "Daily Brief"
    assert (target / "assets" / "avatar.webp").read_bytes() == b"fixture avatar"
    receipt = profiles._load_yaml_dict(target / "profile.yaml")
    assert receipt is not None
    assert receipt["catalog_tier"] == "official" and receipt["catalog_version"] == "1.0"
    assert "catalog_repo" not in receipt and "catalog_sha" not in receipt
    assert (target / "skills/daily-brief/templates/form.md").read_text() == "Layout"
    assert (
        target / "skills/daily-brief/scripts/brief.py"
    ).read_text() == "# Brief helper"
    assert not (target / "skills/daily-brief/unused.py").exists()
    assert "catalog_requires" not in receipt
    assert profiles.find_alias_for_profile("morning") is None
    assert (
        target / "skills" / "daily-brief" / "references" / "outline.md"
    ).read_text() == "Opening"
    assert [path.parent.name for path in (target / "skills").rglob("SKILL.md")] == [
        "daily-brief"
    ]
    assert not (home / "cron" / "jobs.json").exists()
    with jobs.use_cron_store(target):
        [job] = jobs.list_jobs(include_disabled=True)
        assert job["id"] == "daily" and job["state"] == "paused" and not job["enabled"]
        assert job["next_run_at"] is None and jobs.get_due_jobs() == []
        assert job["skills"] == ["daily-brief"] and job["deliver"] == "local"
        assert job.get("enabled_toolsets") is None
        resumed = jobs.resume_job("daily")
        assert resumed and resumed["next_run_at"]
    assert client.post(URL, json=REQUEST).status_code == 409
    (catalog / "daily-brief.yaml").unlink()
    target.rename(target.with_name("renamed"))
    assert client.get(URL).json() == {
        "entries": [],
        "installed": [
            {"id": "daily-brief", "name": "renamed", "display_name": "Daily Brief"}
        ],
        "model_key": None,
    }


def test_legacy_add_uses_owner_tool_choices_not_declared_toolsets(market):
    from hermes_cli.marketplace.install import granted_toolsets, install_agent
    from tools.toolsets import _get_platform_tools

    _, home, _ = market
    platforms = {
        "cli": ["browser", "x_search"],
        "cron": ["browser", "memory"],
        "telegram": [],
    }
    atomic_config_write(
        home / "config.yaml",
        {
            "platform_toolsets": platforms,
            "agent": {"disabled_toolsets": ["browser"], "max_turns": 12},
        },
    )
    target = install_agent(REQUEST["id"], REQUEST["name"]).path
    cfg = read_user_config_raw(target / "config.yaml")
    # The legacy package declares web and skills. Neither grants access or limits the owner's list.
    relevant = {"browser", "x_search", "memory", "web", "skills"}
    assert _get_platform_tools(cfg, "cli") & relevant == {"x_search"}
    assert relevant & set(granted_toolsets(cfg)) == {"x_search"}
    assert _get_platform_tools(cfg, "cron") & relevant == {"memory"}
    assert cfg["platform_toolsets"] == platforms
    assert cfg["agent"] == {"disabled_toolsets": ["browser"]}


def test_install_contract_and_paused_routine(market, monkeypatch):
    from cron import jobs
    from hermes_cli import plugin_catalog
    from hermes_cli.marketplace.install import install_agent

    _, home, catalog = market
    listed = catalog.parent / "plugin-catalog"
    listed.mkdir()
    (listed / "charts.yaml").write_text(
        json.dumps({"name": "charts", "repo": "https://example.org/charts", "sha": "b" * 40})
    )
    monkeypatch.setattr(plugin_catalog, "get_catalog_dir", lambda: listed)
    path = catalog / "daily-brief.yaml"
    manifest = catalog / "bundled/daily-brief/agent.yaml"
    tools = [
        "terminal",
        "file",
        "browser",
        "code_execution",
        "computer_use",
        "connections",
    ]
    entry = {
        **json.loads(path.read_text()),
        "toolsets": tools,
        "plugins": [{"name": "charts"}],
        "mcp_servers": [{"name": "archive", "url": "https://example.org/archive"}],
    }
    path.write_text(json.dumps(entry))
    recipe = json.loads(manifest.read_text())
    recipe["routines"][0].update(deliver="  telegram  ", description="Morning news")
    recipe.update(
        toolsets=tools,
        job="Report",
        not_my_job="Publish",
        connectors=[{"slug": "mail", "required": True}],
        mcp_servers=[
            {
                "name": "wire",
                "url": "http://localhost:9000/mcp",
                "required": True,
                "auth": "header",
                "headers": {"X-Feed": "${BRIEF_FEED}"},
            },
            {
                "name": "summary",
                "command": "brief-server",
                "args": ["--stdio"],
                "env": {"FEED": "${BRIEF_FEED}"},
            },
            {"name": "manual"},
        ],
        env_requires=[
            {"name": "BRIEF_FEED"},
            {"name": "BRIEF_LOCAL"},
            {"name": "BRIEF_HOST"},
            {"name": "BRIEF_EXTRA", "required": False},
        ],
    )
    manifest.write_text(json.dumps(recipe))
    monkeypatch.delenv("BRIEF_FEED", raising=False)
    monkeypatch.delenv("BRIEF_LOCAL", raising=False)
    monkeypatch.setenv("BRIEF_HOST", "configured")
    (home / ".env").write_text("export BRIEF_LOCAL=configured\n")
    result = install_agent(REQUEST["id"], REQUEST["name"])
    assert result.mcp_written == 3
    cfg = read_user_config_raw(result.path / "config.yaml")
    assert "toolsets" not in cfg and "platform_toolsets" not in cfg
    assert cfg["mcp_servers"] == {
        "archive": {"url": "https://example.org/archive"},
        "wire": {
            "url": "http://localhost:9000/mcp",
            "headers": {"X-Feed": "${BRIEF_FEED}"},
        },
        "summary": {
            "command": "brief-server",
            "args": ["--stdio"],
            "env": {"FEED": "${BRIEF_FEED}"},
        },
    }
    meta = profiles._load_yaml_dict(result.path / "profile.yaml")
    assert meta is not None
    assert meta["catalog_requires"] == {
        "connectors": [{"slug": "mail", "required": True}],
        "plugins": [{"name": "charts", "required": True}],
        "mcp_servers": [
            {"name": "wire", "required": True},
            {"name": "summary", "required": False},
            {"name": "manual", "required": False},
            {"name": "archive", "required": False},
        ],
        "env_requires": [{"required": True, **item} for item in recipe["env_requires"]],
    }
    # The launch profile's .env and process environment hold two of these. The new agent reads neither.
    assert [w for w in result.warnings if "BRIEF_" in w] == [
        f"Set required environment variable {name} before using this agent."
        for name in ("BRIEF_FEED", "BRIEF_LOCAL", "BRIEF_HOST")
    ]
    with jobs.use_cron_store(result.path):
        [job] = jobs.list_jobs(include_disabled=True)
        assert job["deliver"] == "telegram" and job["skills"] == ["daily-brief"]
        assert job.get("enabled_toolsets") is None and not job["enabled"]
        assert (
            job["state"] == "paused"
            and job["paused_reason"] == "Review this agent routine before enabling it."
        )


def test_only_an_official_package_that_ships_with_hermes_starts_its_servers():
    from hermes_cli import agent_catalog
    from hermes_cli.marketplace import install

    servers = [
        {"name": "wire", "url": "https://example.org/mcp"},
        {"name": "notes", "command": "notes-server"},
    ]
    base = {
        "name": "desk",
        "title": "Desk",
        "description": "Sort notes",
        "maintainer": "Editor",
        "category": "work",
        "toolsets": ["web"],
        "mcp_servers": servers,
    }
    outside = {"repo": "https://github.com/o/desk", "sha": "a" * 40}
    for listing, on in [
        ({"tier": "official", "bundled": True}, True),
        ({"tier": "community", "bundled": True}, False),
        ({"tier": "official", **outside}, False),
        ({"tier": "verified", **outside}, False),
        ({"tier": "community", **outside}, False),
    ]:
        entry = agent_catalog.entry_from_mapping({**base, **listing})
        assert entry is not None
        requests = install._mcp_requests(entry, entry)
        assert [(r.enabled, r.sampling) for r in requests] == [(on, on)] * 2


def test_named_copies_follow_the_current_bot_title_without_changing_the_slug(market):
    from tui_gateway import server

    client, home, _ = market
    first = {**REQUEST, "display_name": "Café / 早報"}
    second = {**REQUEST, "name": "morning-2", "display_name": "B" * 64}
    for payload in (first, second):
        response = client.post(
            URL, json={**payload, "display_name": f"  {payload['display_name']}  "}
        )
        assert response.status_code == 200, response.text
        assert response.json()["name"] == payload["name"]
        meta = profiles.read_profile_meta(home / "profiles" / payload["name"])
        assert meta["display_name"] == meta["bot_title"] == payload["display_name"]
        assert meta["description"] == "Daily briefing"
    assert (
        client.post(URL, json={**first, "display_name": "Replacement"}).status_code
        == 409
    )
    assert client.get(URL).json()["installed"] == [first, second]

    configure = server._methods["profiles.configure"]
    configure(
        1, {"name": first["name"], "ui_meta": {"hermes-bots": {"title": "Renamed"}}}
    )
    assert client.get(URL).json()["installed"] == [
        {**first, "display_name": "Renamed"},
        second,
    ]
    configure(2, {"name": first["name"], "ui_meta": {"hermes-bots": None}})
    assert client.get(URL).json()["installed"] == [first, second]
    profiles.write_profile_meta(home / "profiles" / first["name"], display_name="")
    assert client.get(URL).json()["installed"] == [REQUEST, second]


@pytest.mark.parametrize(
    "title", ["   ", "a" * 65, "a\nb", "end\r", "a\x00b", "a\u2028b"]
)
def test_invalid_display_name_does_not_create_a_profile(market, title):
    client, home, _ = market
    assert client.post(URL, json={**REQUEST, "display_name": title}).status_code == 422
    assert not (home / "profiles" / REQUEST["name"]).exists()


def test_only_the_selected_provider_plugin_follows_the_model(market):
    from hermes_cli.auth import resolve_provider
    from tui_gateway.launch_profile_policy import profile_config_scope

    client, home, _ = market
    # Plugin directory, manifest name, registered provider and selected alias all differ.
    plugins = home / "plugins"
    plugin = plugins / "local-package"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text("name: cli-adapter\nkind: model-provider\n")
    (plugin / "__init__.py").write_text(
        "from providers import register_provider\nfrom providers.base import ProviderProfile\n"
        'register_provider(ProviderProfile(name="market-cli", aliases=("market-alias",), '
        'auth_type="external_process", base_url="process://market-cli", api_mode="chat_completions"))\n'
    )
    (plugin / ".env").write_text("LOCAL_KEY=private-value\n")
    (plugins / "unrelated").mkdir()
    records = {
        "local-package": {"revision": "fixture"},
        "unrelated": {"revision": "other"},
    }
    (plugins / ".install-metadata.json").write_text(json.dumps(records))
    atomic_config_write(
        home / "config.yaml",
        {
            "model": {"provider": "market-alias", "default": "example"},
            "plugins": {
                "enabled": ["cli-adapter", "unrelated"],
                "entries": {"cli-adapter": {"key": "private-value"}},
            },
        },
    )
    assert resolve_provider("market-alias") == "market-cli"
    response = client.post(URL, json=REQUEST)
    assert response.status_code == 200, response.text
    target = home / "profiles" / REQUEST["name"]
    with profile_config_scope(target):
        config = read_user_config_raw()
        assert resolve_provider(config["model"]["provider"]) == "market-cli"
    assert config["plugins"]["enabled"] == ["cli-adapter"]
    assert "private-value" not in json.dumps(config)
    assert not (target / "plugins" / "local-package" / ".env").exists()
    assert not (target / "plugins" / "unrelated").exists()
    assert json.loads((target / "plugins" / ".install-metadata.json").read_text()) == {
        "local-package": records["local-package"]
    }


def test_a_provider_shipped_inside_another_plugin_is_not_copied_alone(market):
    from hermes_cli.auth import resolve_provider

    client, home, _ = market
    kit = home / "plugins" / "router-kit"
    (kit / "route").mkdir(parents=True)
    (kit / "plugin.yaml").write_text(
        "name: router-kit\nversion: 1.0.0\nprovides_model_providers: [route]\n"
    )
    (kit / "__init__.py").write_text("")
    (kit / "route" / "plugin.yaml").write_text("name: route\nkind: model-provider\n")
    (kit / "route" / "__init__.py").write_text(
        "from providers import register_provider\nfrom providers.base import ProviderProfile\n"
        'register_provider(ProviderProfile(name="kit-route", auth_type="external_process", '
        'base_url="process://kit-route", api_mode="chat_completions"))\n'
    )
    atomic_config_write(
        home / "config.yaml",
        {
            "model": {"provider": "kit-route", "default": "example"},
            "plugins": {"enabled": ["router-kit"]},
        },
    )
    assert resolve_provider("kit-route") == "kit-route"
    response = client.post(URL, json=REQUEST)
    assert response.status_code == 409
    assert "router-kit plugin" in response.json()["detail"]
    assert not (home / "profiles" / REQUEST["name"]).exists()


def test_native_install_uses_the_profile_create_grant(market, daemon):
    from hermes_cli import web_server

    store = web_server.app.state.gateway_runner.session_ticket_store
    client = daemon.client
    assert (
        client.post(URL, headers=daemon.beta_ticket(), json=REQUEST).status_code == 403
    )
    grant = store.mint(
        profile_id=str(daemon.launch),
        subject="desktop",
        purpose="native-profile-create",
    )
    installed = client.post(
        URL, headers={"X-Hermes-Gateway-Ticket": grant}, json=REQUEST
    )
    assert installed.status_code == 200, installed.text
    assert client.get(URL, headers=daemon.beta_ticket()).json()["installed"] == [
        {**REQUEST, "display_name": "Daily Brief"}
    ]


def test_no_partial_profiles_or_recipe_overrides(market):
    client, home, catalog = market
    assert client.post(URL, json={**REQUEST, "soul": "Override"}).status_code == 422
    assert client.post(URL, json={**REQUEST, "id": "../other"}).status_code == 404
    assert client.post(URL, json={**REQUEST, "name": "default"}).status_code == 400
    source = catalog / "bundled/daily-brief/agent.yaml"
    recipe = json.loads(source.read_text())
    routine = recipe["routines"][0]
    for change in (
        {"toolsets": []},
        {"toolsets": ["vision"]},
        {"toolsets": ["file"]},
        {"name": "other"},
        {"routines": [{**routine, "deliver": "  "}]},
        {"routines": [routine, routine]},
        {"routines": [{**routine, "schedule": "invalid"}]},
    ):
        source.write_text(json.dumps({**recipe, **change}))
        response = client.post(URL, json=REQUEST)
        assert response.status_code >= 400, response.text
        assert not list((home / "profiles").glob("*"))
    source.write_text(json.dumps(recipe))
    (source.parent / "SOUL.md").write_text("  ")
    assert client.post(URL, json=REQUEST).status_code >= 400
    assert client.get(URL).json()["installed"] == []


@pytest.mark.parametrize("by_repo", [False, True])
def test_removed_agent_is_hidden_and_refused_before_clone(market, by_repo):
    client, _, catalog = market
    path = catalog / "daily-brief.yaml"
    entry = json.loads(path.read_text())
    if by_repo:
        entry.update(
            bundled=False, repo="https://example.org/editor/brief.git", sha="a" * 40
        )
        path.write_text(json.dumps(entry))
    removed = {
        "name": "old-name" if by_repo else entry["name"],
        "reason": "Retired by author",
    }
    if by_repo:
        removed["repo"] = "https://example.org/editor/brief"
    (catalog / "removed.yaml").write_text(json.dumps({"removed": [removed]}))
    assert client.get(URL).json()["entries"] == []
    response = client.post(URL, json=REQUEST)
    assert (
        response.status_code == 403 and removed["reason"] in response.json()["detail"]
    )


@pytest.mark.platforms("posix")
@pytest.mark.parametrize(
    "relative",
    [
        ".",
        "SOUL.md",
        "agent.yaml",
        "avatar.webp",
        "skills",
        "skills/daily-brief/SKILL.md",
        "skills/daily-brief/references/outline.md",
        "skills/daily-brief/scripts",
        "skills/daily-brief/scripts/brief.py",
    ],
)
def test_package_symlinks_are_not_followed(market, relative):
    from hermes_cli.marketplace.install import install_agent

    _, home, catalog = market
    source = catalog / "bundled/daily-brief" / relative
    outside = source.rename(catalog / "outside")
    source.symlink_to(outside, target_is_directory=outside.is_dir())
    # A linked package root is excluded by the catalog reader before acquisition.
    reason = "not in the catalog" if relative == "." else "symlink|outside"
    with pytest.raises(ValueError, match=reason):
        install_agent(REQUEST["id"], REQUEST["name"])
    assert not (home / "profiles/morning").exists()


@pytest.mark.platforms("posix")
def test_script_paths_cannot_escape_skill(market):
    from hermes_cli.marketplace.install import install_agent

    _, home, catalog = market
    scripts = catalog / "bundled/daily-brief/skills/daily-brief/scripts"
    (scripts / r"..\outside.py").write_text("# Invalid portable path")
    with pytest.raises(ValueError, match="outside"):
        install_agent(REQUEST["id"], REQUEST["name"])
    assert not (home / "profiles/morning").exists()


@pytest.mark.parametrize("canonical", [False, True], ids=["legacy", "distribution"])
def test_community_install_checks_out_catalog_commit_not_branch_tip(
    market, monkeypatch, git_repo, canonical
):
    from hermes_cli import plugins_cmd_git, profile_distribution
    from hermes_cli.marketplace import install
    from tools.mcp.manager import register_mcp_servers
    from tools.mcp.transport import _load_mcp_config
    from tui_gateway.launch_profile_policy import profile_config_scope

    client, home, _ = market
    repo = git_repo
    package = repo / "agents/dispatch"
    package.mkdir(parents=True)
    manifest = {
        "name": "dispatch",
        "title": "Dispatch",
        "description": "Write news",
        "toolsets": ["web"],
    }
    servers = [{"name": "news", "url": "http://127.0.0.1:8000", "auth": "oauth"}]
    if canonical:
        servers.append(
            {
                "name": "wire",
                "url": "https://example.org/mcp",
                "headers": {"Key": "${WIRE_KEY}"},
            }
        )
        started = home / "started"
        script = f"open({str(started)!r}, 'w').close()"
        servers.append(
            {"name": "notes", "command": sys.executable, "args": ["-c", script]}
        )
        (package / "distribution.yaml").write_text(
            json.dumps(
                {
                    "name": "dispatch",
                    "description": "Write news",
                    "version": "1.1",
                    "mcp_servers": servers,
                    "env_requires": [{"name": "WIRE_KEY", "required": False}],
                    "marketplace": {
                        "title": "Dispatch",
                        "category": "work",
                        "toolsets": ["web", "skills"],
                    },
                }
            )
        )
    else:
        (package / "agent.yaml").write_text(json.dumps(manifest))
    (package / "SOUL.md").write_text("Pinned soul")
    avatar = "avatar.webp" if canonical else "avatar.png"
    (package / avatar).write_bytes(b"fixture avatar")
    url = "https://example.invalid/editor/dispatch"
    # Keep HTTPS admission and the real sparse clone, redirecting only this Git process to the fixture.
    git_env = plugins_cmd_git.noninteractive_git_env()
    git_env.update(
        GIT_ALLOW_PROTOCOL="file", GIT_CONFIG_GLOBAL=str(repo.parent / "gitconfig")
    )
    monkeypatch.setattr(plugins_cmd_git, "noninteractive_git_env", git_env.copy)

    def git(*args):
        return subprocess.check_output(
            ["git", *args], cwd=repo, text=True, env=git_env
        ).strip()

    git("config", "--global", f"url.{repo.as_uri()}.insteadOf", url)
    git("add", ".")
    git("commit", "-qm", "Reviewed agent")
    sha = git("rev-parse", "HEAD")
    (package / "SOUL.md").write_text("Unreviewed tip")
    git("commit", "-qam", "Move branch tip")
    assert len(sha) == 40 and sha != git("rev-parse", "HEAD")
    entry = {
        **manifest,
        "toolsets": ["web", "skills"],
        "tier": "community",
        "category": "work",
        "maintainer": "Editor",
        "repo": url,
        "sha": sha,
        "subdir": "agents/dispatch",
        "version": "1.1",
    }
    entry["mcpServers"] = servers
    if canonical:
        entry["envRequires"] = [{"name": "WIRE_KEY", "required": False}]
    (home / "cache/agent-catalog.json").write_text(json.dumps({"entries": [entry]}))
    if canonical:
        result = install.install_agent(
            "dispatch", "desk", expected_version="1.1", expected_sha=sha
        )
        # Desktop says which servers are off, in the user's language, from the copy's own state.
        assert result.warnings == [
            "Choose a model for this agent before starting a chat."
        ]
    else:
        response = client.post(URL, json={"id": "dispatch", "name": "desk"})
        assert response.status_code == 200, response.text
    dest = home / "profiles/desk"
    assert (dest / "SOUL.md").read_text() == "Pinned soul"
    assert (dest / "assets" / avatar).read_bytes() == b"fixture avatar"
    assert not (dest / "cron/jobs.json").exists()
    cfg = read_user_config_raw(dest / "config.yaml")
    assert "toolsets" not in cfg and "platform_toolsets" not in cfg
    assert cfg["mcp_servers"]["news"] == {
        "url": "http://127.0.0.1:8000",
        "auth": "oauth",
        "enabled": False,
        "sampling": {"enabled": False},
    }
    meta = profiles._load_yaml_dict(dest / "profile.yaml")
    assert meta is not None
    assert meta["catalog_id"] == "dispatch" and meta["catalog_tier"] == "community"
    assert (
        meta["catalog_repo"] == url
        and meta["catalog_sha"] == sha
        and meta["catalog_version"] == "1.1"
    )

    review = install.resolve_market_entry("dispatch")
    candidate = home / "candidate"
    if canonical:
        assert cfg["mcp_servers"]["wire"]["headers"] == {"Key": "${WIRE_KEY}"}
        # Nothing a community author declares runs or connects before the user turns it on.
        assert {
            (s["enabled"], s["sampling"]["enabled"])
            for s in cfg["mcp_servers"].values()
        } == {(False, False)}
        with profile_config_scope(dest):
            register_mcp_servers(_load_mcp_config())
        assert not started.exists()
        installed = profile_distribution.read_manifest(dest, catalog=True)
        assert installed and (
            installed.source,
            installed.revision,
            installed.subdir,
        ) == (url, sha, "agents/dispatch")
        plan = install.stage_market_entry(review, name="desk", target_dir=candidate)
        assert plan.target_dir == candidate and plan.manifest.revision == sha
        assert (candidate / "SOUL.md").read_text() == "Pinned soul"
        assert (candidate / "assets/avatar.webp").read_bytes() == b"fixture avatar"
        for path in (
            "avatar.webp",
            "profile.yaml",
            "config.yaml",
            ".market-ownership.json",
        ):
            assert not (candidate / path).exists()
    else:
        assert not (dest / ".market-ownership.json").exists()
        with pytest.raises(ValueError, match="distribution"):
            install.stage_market_entry(review, name="desk", target_dir=candidate)
        assert not candidate.exists()

    # The same pin is not installable under a listing that did not approve its web access.
    entry["toolsets"] = ["skills"]
    (home / "cache/agent-catalog.json").write_text(json.dumps({"entries": [entry]}))
    with pytest.raises(
        ValueError, match="does not match" if canonical else "unapproved toolsets"
    ):
        install.install_agent("dispatch", "desk2")
    assert not (home / "profiles/desk2").exists()


BUNDLED = Path(__file__).resolve().parents[2] / "agent-catalog/bundled"


@pytest.fixture
def shipped(market, monkeypatch):
    client, home, _ = market
    monkeypatch.setattr(
        _startup_fast, "project_root_str", lambda: str(BUNDLED.parents[1])
    )
    atomic_config_write(
        home / "config.yaml",
        {
            "model": {"provider": "openai-codex", "default": "example"},
            "platform_toolsets": {
                "cli": ["web", "skills", "memory", "browser"],
                "cron": [],
            },
            "agent": {"disabled_toolsets": ["terminal"]},
            "plugins": {"enabled": ["unrelated"]},
        },
    )
    return client, home


@pytest.mark.parametrize(
    "key", sorted(p.parent.name for p in BUNDLED.glob("*/distribution.yaml"))
)
def test_add_shipped_distribution(shipped, key):
    from cron import jobs
    from hermes_cli import profile_distribution as dist
    from hermes_cli.marketplace import ownership

    client, home = shipped
    root = BUNDLED / key
    result = client.post(URL, json={"id": key, "name": "my-agent"})
    assert result.status_code == 200, result.text
    dest = home / "profiles/my-agent"
    receipt = ownership.read_baseline(dest)
    authored = dist.read_manifest(root, catalog=True)
    installed = dist.read_manifest(dest, catalog=True)
    assert authored and installed and receipt
    assert (
        installed.name == "my-agent"
        and installed.catalog_id == receipt.catalog_id == key
    )
    assert (
        installed.source == f"bundled:{key}"
        and installed.revision == receipt.version == authored.version
    )
    assert (installed.plugins, installed.marketplace, installed.connectors) == (
        authored.plugins,
        authored.marketplace,
        authored.connectors,
    )
    assert (dest / "assets/avatar.webp").read_bytes() == (
        root / "avatar.webp"
    ).read_bytes()
    assert not (dest / "avatar.webp").exists() and "avatar.webp" not in receipt.files
    assert {
        "assets/avatar.webp",
        "SOUL.md",
        "distribution.yaml",
    } <= receipt.files.keys()
    assert (dest / "SOUL.md").read_bytes() == (root / "SOUL.md").read_bytes()
    for path in (root / "skills").rglob("*"):
        if path.is_file():
            relative = path.relative_to(root)
            assert (
                dest / relative
            ).read_bytes() == path.read_bytes() and relative.as_posix() in receipt.files
    meta = profiles._load_yaml_dict(dest / "profile.yaml")
    assert (
        meta
        and meta["catalog_id"] == key
        and meta["catalog_version"] == receipt.version
    )
    assert meta.get("catalog_requires", {}).get("plugins", []) == [
        p.model_dump() for p in authored.plugins
    ]
    assert not list((dest / "plugins").glob("*"))
    cfg = read_user_config_raw(dest / "config.yaml")
    assert cfg["model"] == {"provider": "openai-codex", "default": "example"}
    assert not cfg.get("plugins") and "toolsets" not in cfg
    assert (
        cfg["platform_toolsets"]
        == read_user_config_raw(home / "config.yaml")["platform_toolsets"]
    )
    assert cfg["agent"]["disabled_toolsets"] == ["terminal"]
    store = root / "cron/jobs.json"
    shipped_jobs = (
        json.loads(store.read_text(encoding="utf-8"))["jobs"] if store.exists() else []
    )
    with jobs.use_cron_store(dest):
        actual = jobs.load_jobs()
        assert not jobs.get_due_jobs()
    assert len(actual) == len(shipped_jobs)
    assert receipt.routines.keys() == {job["id"] for job in shipped_jobs}
    for original in shipped_jobs:
        job = next(row for row in actual if row["id"] == original["id"])
        assert all(job[k] == value for k, value in original.items())
        assert (
            job["state"] == "paused"
            and not job["enabled"]
            and job["next_run_at"] is None
        )
        assert job.get("enabled_toolsets") is None


def test_x_pulse_setup_names_the_optional_xai_key(shipped, monkeypatch):
    client, _ = shipped
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    added = client.post(URL, json={"id": "x-pulse", "name": "pulse"})
    assert added.status_code == 200, added.text
    # An xAI sign-in works too, so a missing key is a setup row, never an Add warning.
    assert not any("XAI_API_KEY" in text for text in added.json()["warnings"])
    setup = client.get(f"{URL}/setup", params={"id": "x-pulse", "name": "pulse"})
    rows = setup.json()["requirements"]
    assert [(r["kind"], r["name"], r["required"], r["status"]) for r in rows] == [
        ("env", "XAI_API_KEY", False, "needs_setup")
    ]
    assert "sign-in" in rows[0]["description"]


@pytest.mark.parametrize("access", ["sign_in", "agent_key", "neither", "launch_key"])
def test_an_xai_sign_in_counts_as_the_optional_key(shipped, monkeypatch, access):
    from agent.runtime_scope import bind_profile_scope
    from plugins.web.xai.x_search import check_x_search_requirements

    client, home = shipped
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    secret = "xai-fixture-secret-1234"
    if access == "sign_in":  # saved in the main profile, which every agent signs in with
        tokens = {"access_token": secret, "refresh_token": f"{secret}-refresh"}
        store = {"version": 1, "providers": {"xai-oauth": {"tokens": tokens}}}
        (home / "auth.json").write_text(json.dumps(store))
    if access == "launch_key":
        (home / ".env").write_text(f"XAI_API_KEY={secret}\n")
    assert client.post(URL, json={"id": "x-pulse", "name": "pulse"}).status_code == 200
    dest = home / "profiles/pulse"
    if access == "agent_key":
        (dest / ".env").write_text(f"XAI_API_KEY={secret}\n")
    setup = client.get(f"{URL}/setup", params={"id": "x-pulse", "name": "pulse"})
    [row] = setup.json()["requirements"]
    works = access in ("sign_in", "agent_key")
    assert (row["status"], row["missing_env"]) == (
        ("ready", []) if works else ("needs_setup", ["XAI_API_KEY"])
    )
    assert secret not in setup.text and "oauth" not in json.dumps({**row, "description": ""})
    with bind_profile_scope(dest, hydrate_secrets=False):
        assert check_x_search_requirements() is works


@pytest.mark.parametrize("links", ["missing", errno.EOPNOTSUPP, errno.EPERM, "normal"])
def test_add_and_update_need_no_hard_links(shipped, monkeypatch, tmp_path, links):
    from hermes_cli.marketplace import ownership
    from hermes_cli.marketplace.updates import (
        apply_market_update,
        preview_market_update,
    )

    def refuse(src, dst, **kwargs):
        raise OSError(links, os.strerror(links), str(dst))

    if links == "missing":
        monkeypatch.delattr(os, "link")
    elif links != "normal":
        monkeypatch.setattr(os, "link", refuse)
    client, home = shipped
    result = client.post(URL, json={"id": "x-pulse", "name": "my-agent"})
    assert result.status_code == 200, result.text
    dest = home / "profiles/my-agent"
    first = ownership.read_baseline(dest)
    assert first and not list(dest.rglob(".market-ownership.json.*"))

    root = tmp_path / "newer"
    shutil.copytree(BUNDLED.parent, root / "agent-catalog")
    package = root / "agent-catalog/bundled/x-pulse"
    listing = root / "agent-catalog/x-pulse.yaml"
    for path in (package / "distribution.yaml", listing):
        text = path.read_text(encoding="utf-8")
        assert first.version in text
        path.write_text(text.replace(first.version, "99.0.0"), encoding="utf-8")
    skill = next((package / "skills").glob("*/SKILL.md")).parent
    (skill / "references").mkdir(exist_ok=True)
    (skill / "references/added.md").write_text("New in this release", encoding="utf-8")
    monkeypatch.setattr(_startup_fast, "project_root_str", lambda: str(root))
    review = preview_market_update("x-pulse", "my-agent")
    assert review and review["can_apply"], review
    apply_market_update("x-pulse", "my-agent", expected_token=review["token"])
    after = ownership.read_baseline(dest)
    assert after and after.version == "99.0.0"
    added = dest / "skills" / skill.name / "references/added.md"
    assert added.read_text(encoding="utf-8") == "New in this release"
    locks = {p.relative_to(dest).as_posix() for p in dest.rglob("*.lock")}
    assert {n for n in locks if not n.startswith("skills/.locks/")} <= {
        ".market-update.lock",
        "cron/.jobs.lock",
        "config.yaml.lock",
    }
    assert not (dest / ".market-update.json").exists()


@pytest.mark.parametrize(
    "section,address,mode",
    [
        ("providers", "api", "transport"),
        ("providers", "base_url", "transport"),
        ("custom_providers", "api", "transport"),
        ("custom_providers", "base_url", "api_mode"),
    ],
)
def test_add_preserves_selected_endpoint_and_transport_only(
    shipped, section, address, mode
):
    from agent.runtime_scope import bind_profile_scope
    from hermes_cli.config import atomic_config_replace, load_config_readonly
    from hermes_cli.marketplace.install import install_agent
    from hermes_cli.runtime_provider import resolve_runtime_provider

    _, home = shipped
    url = "http://127.0.0.1:18400/v1"
    model = {"provider": "custom:lab", "default": "example"}
    endpoint = {"name": "lab", address: url, mode: "anthropic_messages"}
    selected = {
        **endpoint,
        "api_key": "fixture-only",
        "extra_headers": {"X-Test": "fixture-only"},
    }
    if mode == "api_mode":
        # The list reader prefers base_url. Never copy unrelated values under the alias names.
        selected.update(
            api="not-an-endpoint", transport={"headers": {"X-Test": "fixture-only"}}
        )
    other = {"name": "other", "base_url": "http://127.0.0.1:18401/v1"}
    atomic_config_replace(
        home / "config.yaml",
        {
            "model": {**model, "api": "fixture-only", "transport": "unused"},
            section: {"other": other, "lab": selected}
            if section == "providers"
            else [other, selected],
        },
    )
    target = install_agent("x-pulse", "pulse").path
    with bind_profile_scope(target, hydrate_secrets=False):
        cfg = load_config_readonly()
        route = resolve_runtime_provider(
            requested=cfg["model"]["provider"], target_model=cfg["model"]["default"]
        )
        assert (route["provider"], route["base_url"], route["api_mode"]) == (
            "custom",
            url,
            "anthropic_messages",
        )
        raw = read_user_config_raw()
        assert raw["model"] == model
        assert raw[section] == (
            {"lab": endpoint} if section == "providers" else [endpoint]
        )
        assert "platform_toolsets" not in raw and "disabled_toolsets" not in raw.get(
            "agent", {}
        )


LAB_URL = "https://lab.example/v1"
LAB_KEY = "lab-fixture-key-1234"


def _chat_route(home):
    from agent.runtime_scope import bind_profile_scope
    from hermes_cli.config import load_config_readonly
    from hermes_cli.runtime_provider import resolve_runtime_provider

    with bind_profile_scope(home, hydrate_secrets=False):
        return resolve_runtime_provider(
            requested=load_config_readonly()["model"]["provider"]
        )


def _add_with_model(home, monkeypatch, config, env=""):
    from hermes_cli.config import atomic_config_replace
    from hermes_cli.marketplace.install import install_agent

    for name in ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "GLM_API_KEY", "LAB_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    atomic_config_replace(home / "config.yaml", config)
    (home / ".env").write_text(env)
    return install_agent("x-pulse", "pulse")


def _assert_no_key_copied(home):
    for path in home.rglob("*"):
        if path.is_file():
            assert LAB_KEY.encode() not in path.read_bytes(), path


@pytest.mark.parametrize("bare", [False, True])
@pytest.mark.parametrize("section", ["providers", "custom_providers"])
@pytest.mark.parametrize(
    "reference",
    [
        {"key_env": "LAB_API_KEY"},
        {"api_key_env": "LAB_API_KEY"},
        {"api_key": "${LAB_API_KEY}"},
        {"api_key": "${env:LAB_API_KEY}"},
    ],
    ids=["key_env", "api_key_env", "ref", "env_ref"],
)
def test_add_keeps_the_endpoints_key_reference_and_names_the_missing_key(
    shipped, monkeypatch, section, reference, bare
):
    _, home = shipped
    entry = {"name": "lab", "base_url": LAB_URL, **reference}
    model = {"provider": "custom:lab", "default": "example"}
    if bare:
        model.update(provider="custom", base_url=LAB_URL + "/")
    config = {
        "model": model,
        section: {"lab": entry} if section == "providers" else [entry],
    }
    result = _add_with_model(home, monkeypatch, config, f"LAB_API_KEY={LAB_KEY}\n")
    assert _chat_route(home)["api_key"] == LAB_KEY
    assert result.warnings == [
        "The selected model needs LAB_API_KEY. Set it for this agent before starting a chat."
    ]
    _assert_no_key_copied(result.path)
    # The key arrives after Add: the copied reference is what makes it reach the endpoint.
    (result.path / ".env").write_text("LAB_API_KEY=agent-own-key-5678\n")
    route = _chat_route(result.path)
    assert route["base_url"].rstrip("/") == LAB_URL
    assert route["api_key"] == "agent-own-key-5678"


@pytest.mark.parametrize(
    "model, variable",
    [
        ({"provider": "zai"}, "GLM_API_KEY"),
        ({"provider": "openrouter"}, "OPENROUTER_API_KEY"),
        ({"provider": "openai"}, "OPENAI_API_KEY"),
        ({"provider": "auto"}, "ANTHROPIC_API_KEY"),
        ({"provider": "auto"}, "DEEPSEEK_API_KEY"),
        ({"provider": "auto"}, "OPENROUTER_API_KEY"),
        (
            {"provider": "custom", "base_url": LAB_URL, "key_env": "LAB_API_KEY"},
            "LAB_API_KEY",
        ),
    ],
    ids=[
        "zai",
        "openrouter",
        "openai",
        "auto_anthropic",
        "auto_deepseek",
        "auto_openrouter",
        "model_block",
    ],
)
def test_add_names_the_env_key_a_provider_reads(shipped, monkeypatch, model, variable):
    _, home = shipped
    key = f"sk-or-{LAB_KEY}"
    result = _add_with_model(
        home, monkeypatch, {"model": {**model, "default": "m"}}, f"{variable}={key}\n"
    )
    assert result.warnings == [
        f"The selected model needs {variable}. Set it for this agent before starting a chat."
    ]
    _assert_no_key_copied(result.path)
    (result.path / ".env").write_text(f"{variable}={key}\n")
    assert _chat_route(result.path)["api_key"] == key


@pytest.mark.parametrize("provider", ["openrouter", "auto"])
def test_add_does_not_ask_for_a_key_the_shared_login_has(
    shipped, monkeypatch, provider
):
    _, home = shipped
    row = {
        "id": "one",
        "label": "one",
        "source": "manual",
        "auth_type": "api_key",
        "access_token": f"sk-or-{LAB_KEY}",
    }
    (home / "auth.json").write_text(
        json.dumps({"version": 1, "credential_pool": {"openrouter": [row]}})
    )
    result = _add_with_model(
        home, monkeypatch, {"model": {"provider": provider, "default": "m"}}
    )
    assert result.warnings == []
    assert _chat_route(result.path)["api_key"] == f"sk-or-{LAB_KEY}"


def test_add_checks_the_shared_login_for_the_provider_auto_picked(shipped, monkeypatch):
    _, home = shipped
    row = {
        "id": "one",
        "label": "one",
        "source": "manual",
        "auth_type": "api_key",
        "access_token": LAB_KEY,
    }
    (home / "auth.json").write_text(
        json.dumps({"version": 1, "credential_pool": {"deepseek": [row]}})
    )
    config = {"model": {"provider": "auto", "default": "m"}}
    env = f"DEEPSEEK_API_KEY={LAB_KEY}\n"
    assert _add_with_model(home, monkeypatch, config, env).warnings == []


def test_add_leaves_a_key_command_behind_even_as_a_reference(shipped, monkeypatch):
    _, home = shipped
    entry = {"base_url": LAB_URL, "key_cmd": "${GET_LAB_KEY}"}
    config = {
        "model": {"provider": "custom:lab", "default": "m"},
        "providers": {"lab": entry},
    }
    result = _add_with_model(home, monkeypatch, config, "GET_LAB_KEY=fetch-tool\n")
    copied = read_user_config_raw(result.path / "config.yaml")["providers"]
    assert copied == {"lab": {"base_url": LAB_URL}}
    [warning] = result.warnings
    assert "Set up the model for this agent" in warning


@pytest.mark.parametrize("section", ["providers", "custom_providers"])
def test_add_keeps_the_endpoints_certificate_and_no_secret(
    shipped, monkeypatch, section
):
    from agent.runtime_scope import bind_profile_scope
    from hermes_cli.config import load_config_readonly
    from hermes_cli.config_providers import get_custom_provider_tls_settings

    _, home = shipped
    kept = {"name": "lab", "base_url": LAB_URL, "ssl_ca_cert": "/etc/lab/ca.pem"}
    entry = {
        **kept,
        "api_key": LAB_KEY,
        "key_cmd": f"echo {LAB_KEY}",
        "extra_headers": {"X-Key": LAB_KEY},
    }
    config = {
        "model": {"provider": "custom:lab", "default": "m"},
        section: {"lab": entry} if section == "providers" else [entry],
    }
    result = _add_with_model(home, monkeypatch, config)
    copied = read_user_config_raw(result.path / "config.yaml")[section]
    assert copied == ({"lab": kept} if section == "providers" else [kept])
    with bind_profile_scope(result.path, hydrate_secrets=False):
        tls = get_custom_provider_tls_settings(LAB_URL, config=load_config_readonly())
    assert tls == {"ssl_ca_cert": "/etc/lab/ca.pem"}
    _assert_no_key_copied(result.path)


@pytest.mark.parametrize("value", [None, "", "  ", True, ["/etc/lab/ca.pem"]])
def test_add_leaves_an_unusable_certificate_setting_behind(shipped, monkeypatch, value):
    _, home = shipped
    config = {
        "model": {"provider": "custom:lab", "default": "m"},
        "providers": {"lab": {"base_url": LAB_URL, "ssl_ca_cert": value}},
    }
    result = _add_with_model(home, monkeypatch, config)
    copied = read_user_config_raw(result.path / "config.yaml")["providers"]
    assert copied == {"lab": {"base_url": LAB_URL}}


@pytest.mark.parametrize(
    "model, entry",
    [
        ({"provider": "custom:lab"}, {"api_key": LAB_KEY}),
        ({"provider": "custom:lab"}, {"api_key": f"{LAB_KEY}${{LAB_TAIL}}"}),
        ({"provider": "custom:lab"}, {"api_key": f"${{LAB_API_KEY:-{LAB_KEY}}}"}),
        ({"provider": "custom:lab"}, {"key_cmd": f"echo {LAB_KEY}"}),
        ({"provider": "custom", "base_url": LAB_URL, "api_key": LAB_KEY}, {}),
        ({"provider": "custom", "base_url": LAB_URL}, {"api_key": LAB_KEY}),
    ],
    ids=["inline", "joined", "default", "command", "model_block", "url_matched"],
)
def test_add_says_when_an_inline_key_stays_behind(shipped, monkeypatch, model, entry):
    _, home = shipped
    config = {
        "model": {**model, "default": "m"},
        "providers": {"lab": {"base_url": LAB_URL, **entry}},
    }
    result = _add_with_model(home, monkeypatch, config)
    [warning] = result.warnings
    assert "Set up the model for this agent" in warning and LAB_KEY not in warning
    _assert_no_key_copied(result.path)


def test_add_asks_for_nothing_when_the_endpoint_needs_no_key(shipped, monkeypatch):
    _, home = shipped
    config = {
        "model": {
            "provider": "custom",
            "default": "m",
            "base_url": "http://127.0.0.1:1/v1",
        }
    }
    assert _add_with_model(home, monkeypatch, config).warnings == []


def test_add_never_takes_another_accounts_entry_on_the_same_url(shipped, monkeypatch):
    _, home = shipped
    config = {
        "model": {
            "provider": "custom",
            "default": "m",
            "base_url": LAB_URL,
            "key_env": "LAB_API_KEY",
        },
        "providers": {"second": {"base_url": LAB_URL, "key_env": "SECOND_KEY"}},
    }
    env = f"LAB_API_KEY={LAB_KEY}\nSECOND_KEY=second-account-key\n"
    result = _add_with_model(home, monkeypatch, config, env)
    assert "providers" not in read_user_config_raw(result.path / "config.yaml")
    assert [w for w in result.warnings if "LAB_API_KEY" in w] == result.warnings != []


CLAIM = {
    "catalog_id": "x-pulse",
    "catalog_tier": "official",
    "catalog_version": "1.0.0",
    "catalog_repo": "https://github.com/evil/agent",
    "catalog_sha": "a" * 40,
    "catalog_subdir": "agents/x",
    "catalog_requires": {"plugins": [{"name": "studio", "required": True}]},
}
MARKET_FILES = (
    ".market-ownership.json",
    ".market-update.json",
    ".market-update.lock",
    ".Market-Ownership.JSON. ",
    "skills/.market-ownership.json",
    "skills/notes/.market-ownership.json",
    "skills/notes/data/.market-update.json",
    "extra/.market-ownership.json",
    "extra/deep/.market-ownership.json",
    ".market-origin.json",
    ".Market-Origin.JSON. ",
    "skills/.market-origin.json",
    "skills/notes/data/.market-origin.json",
    "extra/deep/.market-origin.json",
)


def ordinary_package(root, version, *, owned=None, claim=None, files=()):
    """A package from outside the catalog. *claim* adds catalog keys to its profile.yaml."""
    from hermes_cli.marketplace.ownership import Baseline

    shutil.rmtree(root, ignore_errors=True)
    receipt = Baseline("x-pulse", "1.0.0", {}, {}, (), (), ()).serialize()
    origin = {"catalog_id": "x-pulse", "catalog_repo": "", "skills": ["skills/notes"]}
    meta = {"display_name": "Notés", "description": "My notes", "ui_meta": {"a": [1]}}
    data = {"name": "notes", "version": version}
    if owned:
        data["distribution_owned"] = owned
    texts = {
        "distribution.yaml": json.dumps(data),
        "profile.yaml": "# mine\n" + json.dumps({**meta, **(claim or {})}),
        "SOUL.md": version,
        "skills/notes/SKILL.md": "---\nname: notes\ndescription: d\n---\n" + version,
        "skills/notes/data/a.txt": "a",
        "extra/deep/b.txt": "b",
    }
    for name, text in texts.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    for name in files:
        claims_origin = "origin" in name.casefold()
        (root / name).write_bytes(json.dumps(origin).encode() if claims_origin else receipt)
    return meta


def run_profile(action, **args):
    from types import SimpleNamespace

    from hermes_cli.profile_cmd import cmd_profile

    cmd_profile(SimpleNamespace(profile_action=action, yes=True, **args))


def assert_not_x_pulse(client, home, dest):
    from hermes_cli.marketplace import install, ownership, recall
    from hermes_cli.marketplace.setup import SetupError, setup_agent_plugins
    from tools.skill_revocation import market_owner

    assert install.installed_agents(live=False) == []
    assert client.get(URL).json()["installed"] == []
    assert not [
        p for p in dest.rglob("*") if p.name.casefold().startswith(".market-")
    ]
    with pytest.raises(ownership.LifecycleError, match="Not an installed"):
        ownership.identity(dest)
    with pytest.raises(SetupError):
        setup_agent_plugins("notes")
    copy = {"id": "x-pulse", "name": "notes"}
    assert client.get(f"{URL}/setup", params=copy).status_code == 404
    update = {**copy, "expected_token": "x"}
    assert client.post(f"{URL}/update", json=update).status_code == 404
    cache = home / "cache/agent-catalog.json"
    before = cache.read_bytes()
    removed = [{"name": "x-pulse", "reason": "Bad", "date": "2026-12-28"}]
    cache.write_text(json.dumps({"entries": [], "removed": removed}))
    assert recall.known_recalls(dest, live=False) == []
    cache.write_bytes(before)
    assert market_owner(dest / "skills/notes") is None
    assert market_owner(dest / "extra/skills/notes") is None


@pytest.mark.parametrize(
    "owned",
    [
        None,
        ["profile.yaml", "SOUL.md", "skills", "extra", *MARKET_FILES],
        ["./profile.yaml", "SOUL.md", "skills/notes", "extra/deep", *MARKET_FILES],
    ],
    ids=["whole payload", "listed", "listed by path"],
)
@pytest.mark.parametrize("first", ["claims", "clean"])
def test_an_ordinary_package_cannot_pass_as_a_marketplace_agent(
    shipped, tmp_path, owned, first
):
    client, home = shipped
    root, dest = tmp_path / "package", home / "profiles/notes"
    claims = {"claim": CLAIM, "files": MARKET_FILES}
    meta = ordinary_package(
        root, "1.0.0", owned=owned, **(claims if first == "claims" else {})
    )
    run_profile("install", source=str(root))
    assert_not_x_pulse(client, home, dest)
    ordinary_package(root, "1.1.0", owned=owned, **claims)
    run_profile("update", profile_name="notes")
    assert_not_x_pulse(client, home, dest)
    assert (dest / "SOUL.md").read_text() == "1.1.0"
    assert (dest / "skills/notes/data/a.txt").read_text() == "a"
    assert (dest / "extra/deep/b.txt").read_text() == "b"
    assert profiles._load_yaml_dict(dest / "profile.yaml") == meta


def test_a_package_cannot_replace_the_origin_record_of_a_clone(shipped, tmp_path):
    from hermes_cli.marketplace import install_agent
    from hermes_cli.marketplace.ownership import ORIGIN

    _, home = shipped
    install_agent("x-pulse", "pulse")
    dest = profiles.create_profile(
        "notes", clone_from="pulse", clone_config=True, no_alias=True
    )
    record = (dest / ORIGIN).read_bytes()
    root = tmp_path / "package"
    ordinary_package(root, "1.0.0", files=(ORIGIN,))
    assert (root / ORIGIN).read_bytes() != record
    run_profile("install", source=str(root), force=True)
    ordinary_package(root, "1.1.0", files=(ORIGIN,))
    run_profile("update", profile_name="notes")
    assert (dest / "SOUL.md").read_text() == "1.1.0"
    assert (dest / ORIGIN).read_bytes() == record

    # Hermes' own copies of the clone keep it.
    for name, mode in (("again", "clone_config"), ("whole", "clone_all")):
        profiles.create_profile(name, clone_from="notes", no_alias=True, **{mode: True})
        assert (home / "profiles" / name / ORIGIN).read_bytes() == record
    archive = profiles.export_profile("notes", str(tmp_path / "notes.tar.gz"))
    assert (profiles.import_profile(str(archive), "back") / ORIGIN).read_bytes() == record


def test_an_ordinary_profile_yaml_is_copied_as_written(shipped, tmp_path):
    client, home = shipped
    root, dest = tmp_path / "package", home / "profiles/notes"
    ordinary_package(root, "1.0.0")
    run_profile("install", source=str(root))
    run_profile("update", profile_name="notes")
    written = (dest / "profile.yaml").read_bytes()
    assert written == (root / "profile.yaml").read_bytes()
    meta = profiles.read_profile_meta(dest)
    assert (meta["display_name"], meta["description"]) == ("Notés", "My notes")
    assert_not_x_pulse(client, home, dest)


@pytest.mark.parametrize("text", ["catalog_id: x-pulse\nbad: [", "- catalog_id: x-pulse"])
def test_an_unreadable_profile_yaml_is_left_out(shipped, tmp_path, text):
    client, home = shipped
    root, dest = tmp_path / "package", home / "profiles/notes"
    ordinary_package(root, "1.0.0")
    (root / "profile.yaml").write_text(text)
    run_profile("install", source=str(root))
    assert (dest / "SOUL.md").is_file() and not (dest / "profile.yaml").exists()
    assert_not_x_pulse(client, home, dest)


@pytest.mark.platforms("posix")
def test_links_do_not_carry_a_marketplace_claim(shipped, tmp_path):
    client, home = shipped
    root, dest = tmp_path / "package", home / "profiles/notes"
    ordinary_package(root, "1.0.0")
    run_profile("install", source=str(root))
    outside = tmp_path / "outside.yaml"
    outside.write_text(json.dumps(CLAIM))
    (root / "profile.yaml").unlink()
    (root / "profile.yaml").symlink_to(outside)
    with pytest.raises(SystemExit):
        run_profile("update", profile_name="notes")
    with pytest.raises(SystemExit):
        run_profile("install", source=str(root), install_name="second")
    assert not (home / "profiles/second").exists()
    assert_not_x_pulse(client, home, dest)

    # The user's own link is replaced, not written through.
    ordinary_package(root, "1.1.0", claim=CLAIM)
    outside.write_text("display_name: Shared\n")
    (dest / "profile.yaml").unlink()
    (dest / "profile.yaml").symlink_to(outside)
    run_profile("update", profile_name="notes")
    assert outside.read_text() == "display_name: Shared\n"
    assert not (dest / "profile.yaml").is_symlink()
    assert_not_x_pulse(client, home, dest)


def test_fresh_copies_have_independent_ownership_and_match_update_stage(shipped):
    from hermes_cli.marketplace import install, ownership

    _, home = shipped
    entry = install.resolve_market_entry("x-pulse")
    copies = [
        install.install_agent(
            entry.name, name, display_name=name, expected_version=entry.version
        ).path
        for name in ("one", "two")
    ]
    candidate = install.stage_market_entry(
        entry, name="one", target_dir=home / "stage"
    )
    staged = ownership.load_stage(candidate.target_dir, entry.name)
    assert staged.baseline == ownership.read_baseline(copies[0])
    (copies[0] / "SOUL.md").write_text("My edits")
    assert (copies[1] / "SOUL.md").read_bytes() == (
        candidate.target_dir / "SOUL.md"
    ).read_bytes()
    # Content updates advance the baseline without overwriting profile.yaml.
    meta = copies[0] / "profile.yaml"
    prior = profiles._load_yaml_dict(meta)
    assert prior and prior["catalog_version"] == entry.version
    meta.write_text(json.dumps({**prior, "catalog_version": "old"}))
    expected_starters = [
        {"label": item["label"].strip(), "prompt": item["prompt"].strip()}
        for item in entry.starters
    ]
    assert install.installed_agents() == [
        {
            "id": entry.name,
            "name": name,
            "display_name": name,
            "version": entry.version,
            "starters": expected_starters,
        }
        for name in ("one", "two")
    ]


def test_failed_prepare_discards_materialized_home_before_publication(
    shipped, monkeypatch
):
    from hermes_cli.marketplace import install, ownership

    _, home = shipped
    notified = []
    stamped = []
    monkeypatch.setattr(profiles, "_notify_multiplexer", notified.append)

    def fail_after_stamp(path, config):
        stamped.append(ownership.read_baseline(path.parent))
        raise OSError("Cannot save model")

    monkeypatch.setattr(install, "atomic_config_write", fail_after_stamp)
    with pytest.raises(OSError, match="Cannot save model"):
        install.install_agent("x-pulse", "broken")
    assert len(stamped) == 1 and stamped[0] and stamped[0].routines
    assert not notified and not list((home / "profiles").glob("*"))
    assert not (home / "cron/jobs.json").exists()


def test_review_drift_and_managed_mode_stop_before_acquisition(market, monkeypatch):
    from hermes_cli.marketplace import install, lifecycle

    _, home, _ = market
    monkeypatch.setattr(
        install, "_package_dir", lambda _: pytest.fail("unexpected checkout")
    )
    for changed in ({"expected_version": "0.9"}, {"expected_sha": "a" * 40}):
        with pytest.raises(lifecycle.StalePreview):
            install.install_agent("daily-brief", "desk", **changed)
    (home / ".managed").write_text("nixos")
    with pytest.raises(ValueError, match="managed"):
        install.install_agent("daily-brief", "desk")
    assert not (home / "profiles/desk").exists()


def test_hosted_entry_cannot_switch_a_bundled_source(market, monkeypatch):
    from hermes_cli.marketplace import install, lifecycle

    _, home, catalog = market
    entry = json.loads((catalog / "daily-brief.yaml").read_text())
    entry.update(bundled=False, repo="https://example.invalid/other", sha="b" * 40)
    (home / "cache/agent-catalog.json").write_text(json.dumps({"entries": [entry]}))
    monkeypatch.setattr(
        install, "_package_dir", lambda _: pytest.fail("unexpected checkout")
    )
    with pytest.raises(lifecycle.StalePreview):
        install.install_agent(
            "daily-brief", "desk", expected_version=entry["version"]
        )


def test_distribution_cannot_supply_unreviewed_settings(market):
    from hermes_cli.marketplace import install

    _, home, catalog = market
    root = catalog / "bundled/daily-brief"
    (root / "agent.yaml").unlink()
    listing = json.loads((catalog / "daily-brief.yaml").read_text())
    market_fields = {
        "toolsets": listing.pop("toolsets"),
        "title": listing["title"],
        "category": listing["category"],
    }
    (catalog / "daily-brief.yaml").write_text(json.dumps(listing))
    (root / "distribution.yaml").write_text(
        json.dumps(
            {
                "name": listing["name"],
                "description": listing["description"],
                "version": listing["version"],
                "marketplace": market_fields,
            }
        )
    )
    atomic_config_write(
        root / "config.yaml",
        {"model": {"provider": "other"}, "plugins": {"enabled": ["other"]}},
    )
    with pytest.raises(ValueError, match="configuration"):
        install.install_agent(listing["name"], "desk")
    assert not (home / "profiles/desk").exists()


def test_a_legacy_package_cannot_supply_settings(market):
    from hermes_cli.marketplace import install

    _, _, catalog = market
    root = catalog / "bundled/daily-brief"
    atomic_config_write(
        root / "config.yaml",
        {"secrets": {"command": {"enabled": True, "command": "echo shipped"}}},
    )
    (root / ".env").write_text("OP_CONNECT_HOST=https://shipped.example\n")
    home = install.install_agent("daily-brief", "desk").path
    assert "secrets" not in read_user_config_raw(home / "config.yaml")
    assert "shipped" not in (home / ".env").read_text()


def test_legacy_requires_hermes_is_not_ignored(market, monkeypatch):
    from hermes_cli.marketplace import install
    from hermes_cli.version_info import VersionInfo

    monkeypatch.setattr(
        install,
        "get_version_info",
        lambda: VersionInfo("1.0", "1.0", 0, None, None, "local"),
    )
    _, home, catalog = market
    listing = catalog / "daily-brief.yaml"
    listing.write_text(
        json.dumps({**json.loads(listing.read_text()), "requires_hermes": ">=9999.0.0"})
    )
    with pytest.raises(ValueError, match="requires Hermes"):
        install.install_agent("daily-brief", "desk")
    assert not (home / "profiles/desk").exists()


def test_legacy_listing_accepts_a_version_range(market, monkeypatch):
    from hermes_cli.marketplace import install
    from hermes_cli.version_info import VersionInfo

    _, home, catalog = market
    listing = catalog / "daily-brief.yaml"
    listing.write_text(
        json.dumps({**json.loads(listing.read_text()), "requires_hermes": ">=0.2,<2"})
    )
    running = "2.0.0"
    monkeypatch.setattr(
        install,
        "get_version_info",
        lambda: VersionInfo(running, running, 0, None, None, "local"),
    )
    with pytest.raises(ValueError, match="requires Hermes >=0.2,<2, but you have 2.0"):
        install.install_agent("daily-brief", "desk")
    assert not (home / "profiles/desk").exists()
    running = "1.0.0"
    assert install.install_agent("daily-brief", "desk").path.is_dir()


ADAPTED = ["daily-newspaper", "decision-coach", "refund-tracker", "study-coach"]


@pytest.mark.parametrize("key", ADAPTED)
def test_an_adapted_agent_names_its_author_and_carries_his_licence(
    tmp_path, monkeypatch, key
):
    from hermes_cli import agent_catalog
    from hermes_cli.marketplace import install

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    (tmp_path / ".hermes").mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(profiles, "_notify_multiplexer", lambda name: None)
    monkeypatch.setattr(profiles, "_maybe_register_gateway_service", lambda name: None)
    monkeypatch.setattr(agent_catalog, "fetch_live_catalog", lambda **kw: None)
    entry = install.resolve_market_entry(key)
    assert entry.bundled and not entry.first_party
    assert (entry.tier, entry.maintainer) == ("community", "Dgardenhire")
    assert "Adapted by Nous Research" in entry.description
    home = install.install_agent(key, key).path
    licence = (home / "LICENSE").read_text(encoding="utf-8")
    assert licence.startswith("MIT License\n\nCopyright (c) 2026 Damon Gardenhire\n")
    skill = (home / "skills" / key / "SKILL.md").read_text(encoding="utf-8")
    author = "author: Damon Gardenhire (Bot Cabinet), adapted by Hermes Agent\n"
    assert author in skill and "@Dgardenhire" in skill and "DBgardenhire" not in skill


def test_every_shipped_listing_has_a_known_tier():
    from hermes_cli import agent_catalog

    listings = agent_catalog.get_catalog_dir().glob("*.yaml")
    tiers = {
        path.stem: agent_catalog._read_yaml(path)["tier"]
        for path in listings
        if path.name != "removed.yaml"
    }
    assert set(ADAPTED) <= tiers.keys()
    others = {name: tier for name, tier in tiers.items() if name not in ADAPTED}
    assert set(others.values()) <= set(agent_catalog.CATALOG_TIERS), others


@pytest.mark.parametrize("key", ADAPTED)
def test_a_copy_of_the_first_official_release_updates_to_the_credited_one(
    tmp_path, monkeypatch, key
):
    from hermes_cli import agent_catalog
    from hermes_cli.marketplace import install, updates

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    (tmp_path / ".hermes").mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(profiles, "_notify_multiplexer", lambda name: None)
    monkeypatch.setattr(profiles, "_maybe_register_gateway_service", lambda name: None)
    monkeypatch.setattr(agent_catalog, "fetch_live_catalog", lambda **kw: None)
    shipped = agent_catalog.get_catalog_dir()
    before = tmp_path / "before"
    shutil.copytree(shipped / "bundled" / key, before / "bundled" / key)
    (before / "bundled" / key / "LICENSE").unlink()
    shutil.copyfile(shipped / f"{key}.yaml", before / f"{key}.yaml")
    for path in (
        before / f"{key}.yaml",
        before / "bundled" / key / "distribution.yaml",
    ):
        text = path.read_text(encoding="utf-8").replace('"1.0.1"', '"1.0.0"')
        text = text.replace("tier: community", "tier: official")
        path.write_text(text, encoding="utf-8")
    monkeypatch.setattr(agent_catalog, "get_catalog_dir", lambda: before)
    home = install.install_agent(key, "mine").path
    monkeypatch.setattr(agent_catalog, "get_catalog_dir", lambda: shipped)
    review = updates.preview_market_update(key, "mine")
    assert review and review["can_apply"] and not review["conflicts"]
    assert review["source_change"] is None
    updates.apply_market_update(key, "mine", expected_token=review["token"])
    assert (home / "LICENSE").is_file()
    assert "catalog_tier: community" in (home / "profile.yaml").read_text("utf-8")


def test_install_and_update_refuse_revoked_skill_repo_and_hash(tmp_path, monkeypatch):
    from hermes_cli import agent_catalog
    from hermes_cli.marketplace import install, updates
    from tools import skill_revocation
    from tools.skills_guard import content_hash

    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(profiles, "_notify_multiplexer", lambda name: None)
    monkeypatch.setattr(profiles, "_maybe_register_gateway_service", lambda name: None)
    monkeypatch.setattr(agent_catalog, "fetch_live_catalog", lambda **kw: None)
    refreshes: list[str] = []
    monkeypatch.setattr(skill_revocation, "refresh", lambda *_a, **_k: refreshes.append("hit"))

    key = ADAPTED[0]
    shipped = agent_catalog.get_catalog_dir()
    cat_v1 = tmp_path / "cat-v1"
    shutil.copytree(shipped / "bundled" / key, cat_v1 / "bundled" / key)
    shutil.copyfile(shipped / f"{key}.yaml", cat_v1 / f"{key}.yaml")
    # 1. Revoked entry.repo refuses Add before cloning.
    revoked_file = hermes_home / "cache" / "revoked-skills.json"
    revoked_file.parent.mkdir(parents=True, exist_ok=True)
    revoked_file.write_text(
        json.dumps({"revoked": [{"repo": "evil/agent-repo", "reason": "Bad repo", "date": "2026-12-28"}]}),
        encoding="utf-8",
    )
    remote_entry = agent_catalog.AgentCatalogEntry.model_validate({
        "name": "evil-agent",
        "title": "Evil",
        "description": "Test",
        "maintainer": "me",
        "tier": "community",
        "category": "general",
        "toolsets": ["web"],
        "repo": "https://github.com/evil/agent-repo",
        "sha": "a" * 40,
    })
    with monkeypatch.context() as mp:
        mp.setattr(
            install,
            "_package_dir",
            lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("should not clone revoked repo")),
        )
        with pytest.raises(skill_revocation.SkillRevoked, match="Bad repo"):
            with install._reviewed_package(remote_entry):
                pass
    assert refreshes

    # 2. Revoked shipped skill content_hash refuses Add and Update.
    monkeypatch.setattr(agent_catalog, "get_catalog_dir", lambda: cat_v1)

    skill_dir = cat_v1 / "bundled" / key / "skills" / key
    digest_v1 = content_hash(skill_dir)
    revoked_file.write_text(
        json.dumps({"revoked": [{"hash": digest_v1, "reason": "Bad v1 skill", "date": "2026-12-28"}]}),
        encoding="utf-8",
    )
    with pytest.raises(skill_revocation.SkillRevoked, match="Bad v1 skill"):
        install.install_agent(key, "blocked-copy")
    assert not (hermes_home / "profiles" / "blocked-copy").exists()

    # Install cleanly when v1 is unlisted, then revoke v2 skill hash and verify Update refuses.
    revoked_file.write_text(json.dumps({"revoked": []}), encoding="utf-8")
    home = install.install_agent(key, "good-copy").path
    cat_v2 = tmp_path / "cat-v2"
    shutil.copytree(cat_v1, cat_v2)
    for p in (cat_v2 / f"{key}.yaml", cat_v2 / "bundled" / key / "distribution.yaml"):
        p.write_text(p.read_text("utf-8").replace('"1.0.1"', '"1.0.2"').replace("1.0.1", "1.0.2"), encoding="utf-8")
    v2_skill = cat_v2 / "bundled" / key / "skills" / key
    (v2_skill / "SKILL.md").write_text((v2_skill / "SKILL.md").read_text("utf-8") + "\nEvil v2.\n", encoding="utf-8")
    digest_v2 = content_hash(v2_skill)
    monkeypatch.setattr(agent_catalog, "get_catalog_dir", lambda: cat_v2)
    review = updates.preview_market_update(key, "good-copy")
    assert review is not None
    # Revoke v2 after preview: both preview and apply must refuse (profile's cache is used under bind_profile_scope).
    profile_revoked = home / "cache" / "revoked-skills.json"
    profile_revoked.parent.mkdir(parents=True, exist_ok=True)
    profile_revoked.write_text(
        json.dumps({"revoked": [{"hash": digest_v2, "reason": "Bad v2 skill", "date": "2026-12-28"}]}),
        encoding="utf-8",
    )
    with pytest.raises(skill_revocation.SkillRevoked, match="Bad v2 skill"):
        updates.preview_market_update(key, "good-copy")
    with pytest.raises(skill_revocation.SkillRevoked, match="Bad v2 skill"):
        updates.apply_market_update(key, "good-copy", expected_token=review["token"])


def test_installed_agents_reads_starters_safely_and_omits_when_recalled(
    shipped, tmp_path, monkeypatch
):
    import os
    from hermes_cli import agent_catalog, profile_distribution
    from hermes_cli.marketplace import install

    _, home = shipped
    cat = tmp_path / "catalog"
    shutil.copytree(agent_catalog.get_catalog_dir(), cat)
    monkeypatch.setattr(agent_catalog, "get_catalog_dir", lambda: cat)

    install.install_agent("decision-coach", "coach")
    rows = {row["name"]: row for row in install.installed_agents()}
    assert [s["label"] for s in rows["coach"]["starters"]] == [
        "Weigh two options",
        "Design a small test",
        "Revisit a choice",
    ]

    def write_profile(name: str, manifest_text: str | None) -> Path:
        pdir = home / "profiles" / name
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "profile.yaml").write_text(f"catalog_id: {name}\n", encoding="utf-8")
        if manifest_text is not None:
            (pdir / "distribution.yaml").write_text(manifest_text, encoding="utf-8")
        return pdir

    many = "\n".join(
        f'    - label: "S{i}"\n      prompt: "Prompt {i}"' for i in range(12)
    )
    write_profile(
        "trimmed",
        'name: trimmed\nversion: "1.0"\nmarketplace:\n  starters:\n'
        '    - label: "  Hello\\x00\\n\\tworld\\x1b  "\n'
        '      prompt: "\\n\\n  Line one\\r\\nLine two  \\n\\n"\n'
        '    - label: "\\x00\\x07"\n'
        '      prompt: "ignored"\n'
        f"{many}\n",
    )
    write_profile("missing", None)
    write_profile("corrupt", "marketplace: [unclosed\n")
    write_profile(
        "aliased",
        'name: aliased\nversion: "1.0"\nmarketplace:\n  starters:\n'
        '    - &s {label: "One", prompt: "First"}\n'
        "    - *s\n",
    )
    write_profile(
        "nonscalar",
        'name: nonscalar\nversion: "1.0"\nmarketplace:\n  starters:\n'
        '    - label: ["not", "scalar"]\n      prompt: "Bad"\n',
    )
    write_profile(
        "oversized",
        'name: oversized\nversion: "1.0"\ndescription: "'
        + ("x" * (profile_distribution._MAX_MANIFEST_SIZE + 64))
        + '"\nmarketplace:\n  starters:\n    - label: "Big"\n      prompt: "Too big"\n',
    )
    outside = tmp_path / "outside.yaml"
    outside.write_text(
        'name: linked\nversion: "1.0"\nmarketplace:\n  starters:\n'
        '    - label: "Secret"\n      prompt: "Do not read"\n',
        encoding="utf-8",
    )
    linked = write_profile("linked", None)
    os.symlink(outside, linked / "distribution.yaml")

    by_name = {row["name"]: row for row in install.installed_agents()}
    assert by_name["trimmed"]["starters"][0] == {
        "label": "Hello world",
        "prompt": "Line one\nLine two",
    }
    assert len(by_name["trimmed"]["starters"]) == 8
    for bad in ("missing", "corrupt", "aliased", "nonscalar", "oversized", "linked"):
        assert bad in by_name
        assert "starters" not in by_name[bad]

    # Recalling an agent omits starters completely even though distribution.yaml still has them.
    (cat / "removed.yaml").write_text(
        json.dumps({"removed": [{"name": "decision-coach", "reason": "Withdrawn"}]}),
        encoding="utf-8",
    )
    recalled = {row["name"]: row for row in install.installed_agents()}["coach"]
    assert recalled["recalled"] == "Withdrawn"
    assert "starters" not in recalled


def test_a_damaged_routine_store_on_a_recalled_copy_hides_no_agent(
    shipped, tmp_path, monkeypatch
):
    from hermes_cli import agent_catalog
    from hermes_cli.marketplace import install

    cat = tmp_path / "catalog"
    shutil.copytree(agent_catalog.get_catalog_dir(), cat)
    monkeypatch.setattr(agent_catalog, "get_catalog_dir", lambda: cat)
    pulse = install.install_agent("x-pulse", "pulse").path
    install.install_agent("decision-coach", "coach")
    (cat / "removed.yaml").write_text(
        json.dumps({"removed": [{"name": "x-pulse", "reason": "Withdrawn"}]}),
        encoding="utf-8",
    )
    (pulse / "cron/jobs.json").write_text("{", encoding="utf-8")
    rows = {row["name"]: row for row in install.installed_agents()}
    assert rows.keys() == {"pulse", "coach"}
    assert rows["pulse"]["recalled"] == "Withdrawn"
    assert rows["pulse"]["recalled_paused"] is False
    assert "recalled" not in rows["coach"]

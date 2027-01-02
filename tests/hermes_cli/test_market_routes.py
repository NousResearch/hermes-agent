"""Agents Marketplace: the authenticated copy, never the browsing profile, owns setup."""

import json
import shutil
import sys
from types import ModuleType
from unittest.mock import Mock

import pytest

from hermes_cli import web_server
from hermes_cli.marketplace import lifecycle
from hermes_constants import get_hermes_home
from tests.hermes_cli import (
    test_agent_marketplace as install,
    test_plugin_api_consent_gate as native,
)

daemon = native.daemon
market = install.market
shipped = install.shipped
CATALOG = "/api/profiles/catalog"
SETUP = CATALOG + "/setup"
UPDATE = CATALOG + "/update"
COPY = {"id": "illustrator", "name": "beta"}
ART = {"name": "art", "ref": "a" * 40, "required": False}
REVIEW = {**COPY, "plugin": ART["name"], "ref": ART["ref"], "phase": "prepare"}


@pytest.fixture
def updates(monkeypatch):
    # Only the server's release selection and update boundary is doubled here.
    module = ModuleType("hermes_cli.marketplace.updates")
    vars(module).update(
        preview_market_update=Mock(return_value=None), apply_market_update=Mock()
    )
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr("hermes_cli.marketplace.updates", module, raising=False)
    return module


def _install(home, plugin=ART):
    home.mkdir(parents=True, exist_ok=True)
    (home / "profile.yaml").write_text(
        "catalog_id: illustrator\ncatalog_version: '0.9'\n"
    )
    (home / "distribution.yaml").write_text(
        json.dumps(
            {
                "name": home.name,
                "version": "1.0",
                "catalog_id": "illustrator",
                "installed_at": "2026-01-01T00:00:00Z",
                "source": "bundled:illustrator",
                "revision": "1.0",
                "plugins": [plugin],
                "env_requires": [{"name": "CANVAS_KEY", "description": "For saving"}],
                "connectors": [{"slug": "cloud", "name": "Cloud storage"}],
                "mcp_servers": [
                    {"name": "brushes", "command": "never-launch", "required": True}
                ],
            }
        )
    )
    lifecycle.record_install(home, home)
    cache = home / "cache"
    cache.mkdir(exist_ok=True)
    (cache / "agent-catalog.json").write_text('{"entries": [], "removed": []}')
    (cache / "plugin-catalog.json").write_text(
        json.dumps(
            {
                "entries": [
                    {
                        "name": "art",
                        "sha": ART["ref"],
                        "repo": "https://github.com/example/art",
                        "title": "Art",
                        "tier": "verified",
                        "description": "For images",
                        "capabilities": {"requires_env": ["ART_KEY"]},
                    }
                ],
                "removed": [],
            }
        )
    )


@pytest.fixture
def agent(daemon, updates):
    _install(daemon.beta)
    (daemon.launch / ".env").write_text("CANVAS_KEY=owner-only\nART_KEY=owner-only\n")
    return daemon


def test_status_reads_receipt_and_only_the_selected_copys_setup(agent, updates):
    response = agent.client.get(SETUP, params=COPY, headers=agent.owner)
    assert response.status_code == 200, response.text
    status = response.json()
    assert status["version"] == "1.0" and status["update"] is None
    (row,) = status["plugins"]
    assert (row["profile"], row["status"], row["missing_env"]) == (
        "beta",
        "missing",
        ["ART_KEY"],
    )
    env, connector, mcp = status["requirements"]
    assert (env["status"], env["missing_env"]) == ("needs_setup", ["CANVAS_KEY"])
    assert connector["title"] == "Cloud storage" and connector["status"] == "unknown"
    assert mcp["kind"] == "mcp" and mcp["required"] and mcp["status"] == "unknown"
    assert (mcp["command"], mcp["url"], mcp["args"]) == ("never-launch", None, [])
    assert "owner-only" not in response.text
    updates.preview_market_update.assert_called_once_with("illustrator", "beta")


def test_setup_shows_what_the_copy_itself_runs_sends_and_can_use(agent):
    """The listing asked for less; the copy has what its own settings give it."""
    copy = {
        "command": "npx",
        "args": ["-y", "brushes@1.2.3", "--name", "two words"],
        "env": {"FEED": "${CANVAS_KEY}", "SAVED": "opaque-value"},
        "enabled": False,
    }
    (agent.beta / "config.yaml").write_text(
        json.dumps(
            {
                "mcp_servers": {"brushes": copy},
                "platform_toolsets": {"cli": ["terminal", "web"]},
            }
        )
    )
    response = agent.client.get(SETUP, params=COPY, headers=agent.owner)
    status = response.json()
    mcp = status["requirements"][2]
    assert (mcp["command"], mcp["args"]) == ("npx", copy["args"])
    assert mcp["env"] == {"FEED": "${CANVAS_KEY}", "SAVED": "***"}
    assert mcp["enabled"] is False
    assert "opaque-value" not in response.text
    assert {"terminal", "web"} <= set(status["toolsets"])
    assert not {"browser", "computer_use"} & set(status["toolsets"])


def test_a_server_the_copy_does_not_have_has_no_state(agent):
    (agent.beta / "config.yaml").write_text("{}")
    status = agent.client.get(SETUP, params=COPY, headers=agent.owner).json()
    assert status["requirements"][2]["enabled"] is None


@pytest.mark.parametrize(
    "tier, bundled, on",
    [("official", True, True), ("community", True, False), ("official", False, False)],
)
def test_a_preview_says_whether_a_new_copys_server_starts_on(
    daemon, updates, monkeypatch, tier, bundled, on
):
    from hermes_cli import agent_catalog

    server = {"name": "wire", "url": "https://notes.example.com/v2/mcp?key=sk-abcdefghijklmnop1234"}
    row = {
        "name": "desk",
        "version": "1.0",
        "tier": tier,
        "bundled": bundled,
        "plugins": [],
        "connectors": [],
        "envRequires": [],
        "mcpServers": [server],
    }
    monkeypatch.setattr(agent_catalog, "catalog_entries_payload", lambda **_: [row])
    (daemon.beta / "SOUL.md").touch()
    response = daemon.client.get(
        SETUP, params={"id": "desk"}, headers=daemon.beta_ticket()
    )
    assert response.status_code == 200, response.text
    (wire,) = response.json()["requirements"]
    assert wire["enabled"] is on
    assert wire["url"].startswith("https://notes.example.com/v2/mcp")
    assert "abcdefghijklmnop" not in response.text


def test_catalog_only_uses_shipped_studio_without_a_copy_or_release_preview(
    daemon, updates
):
    (daemon.beta / "SOUL.md").touch()
    cache = daemon.beta / "cache"
    cache.mkdir(exist_ok=True)
    for catalog in ("agent", "plugin"):
        (cache / f"{catalog}-catalog.json").write_text('{"entries": [], "removed": []}')
    response = daemon.client.get(
        SETUP, params={"id": "game-development-studio"}, headers=daemon.beta_ticket()
    )
    assert response.status_code == 200, response.text
    status = response.json()
    assert status["name"] is None and status["update"] is None
    # This machine's normal tools, which a new copy gets whatever its listing names.
    assert {"terminal", "file"} <= set(status["toolsets"])
    assert status["plugins"] and all(
        p["profile"] == "beta"
        and p["status"] == "preview"
        and p["ref"]
        and p["ref"] == p["catalog_ref"]
        and not p["action"]
        and not p["missing_env"]
        for p in status["plugins"]
    )
    updates.preview_market_update.assert_not_called()


def test_browsing_works_on_a_gateway_that_serves_several_agents(daemon, updates):
    """There a secret read with no profile selected is refused, and the tool list reads one."""
    from agent import secret_scope

    was_active = secret_scope.is_multiplex_active()
    secret_scope.set_multiplex_active(True)
    try:
        response = daemon.client.get(
            SETUP, params={"id": "study-coach"}, headers=daemon.owner
        )
    finally:
        secret_scope.set_multiplex_active(was_active)
    assert response.status_code == 200, response.text
    assert {"terminal", "file"} <= set(response.json()["toolsets"])


def test_browsing_lists_only_tools_the_new_copy_will_have_keys_for(
    daemon, updates, monkeypatch
):
    monkeypatch.delenv("XAI_API_KEY", raising=False)

    def tools(**query):
        response = daemon.client.get(
            SETUP, params={"id": "study-coach", **query}, headers=daemon.owner
        )
        assert response.status_code == 200, response.text
        return response.json()["toolsets"]

    (daemon.launch / ".env").write_text("XAI_API_KEY=owner-only-key\n")
    assert "x_search" not in tools()
    monkeypatch.setenv("XAI_API_KEY", "owner-only-key")
    assert "x_search" not in tools() and "terminal" in tools()
    # A sign-in saved at the root is shared with every agent.
    login = {"tokens": {"access_token": "fixture", "refresh_token": "fixture"}}
    (daemon.launch / "auth.json").write_text(
        json.dumps({"version": 1, "providers": {"xai-oauth": login}})
    )
    assert "x_search" in tools()
    assert [p.name for p in (daemon.launch / "profiles").iterdir()] == ["beta"]


def test_setup_preflight_and_verify_reinspect_without_installing(agent):
    client = agent.client
    row = client.post(SETUP, json=REVIEW, headers=agent.beta_ticket()).json()["plugin"]
    assert row["action"] == "review_install" and row["profile"] == "beta"
    verify = {**REVIEW, "phase": "verify"}
    declined = client.post(
        SETUP, json={**verify, "outcome": "declined"}, headers=agent.owner
    ).json()["plugin"]
    assert declined["attempt"] == "declined" and not declined["ready"]
    assert not (agent.beta / "plugins").exists()
    (agent.beta / ".env").write_text("ART_KEY=copy-only\nCANVAS_KEY=copy-only\n")
    result = client.post(SETUP, json=verify, headers=agent.beta_ticket())
    assert "copy-only" not in result.text
    actual = result.json()["plugin"]
    assert not actual["installed"] and not actual["ready"] and not actual["missing_env"]
    assert (
        client.get(SETUP, params=COPY, headers=agent.owner).json()["requirements"][0][
            "status"
        ]
        == "ready"
    )
    assert (
        client.post(
            SETUP, json={**REVIEW, "ref": "b" * 40}, headers=agent.owner
        ).status_code
        == 409
    )
    assert (
        client.post(
            SETUP, json={**REVIEW, "plugin": "other"}, headers=agent.owner
        ).status_code
        == 404
    )


def test_readback_on_second_copy_cannot_borrow_first_copys_install(agent):
    # Inert filesystem fixture only. No plugin import, enable, install or account calls.
    sibling = agent.beta.parent / "gamma"
    _install(sibling)
    tree = agent.beta / "plugins/art"
    tree.mkdir(parents=True, exist_ok=True)
    (tree / "plugin.yaml").write_text("name: art\nversion: '1'\n")
    (tree / "__init__.py").touch()
    repo = "https://github.com/example/art"
    (tree.parent / ".install-metadata.json").write_text(
        json.dumps(
            {
                "art": {
                    "pinned": True,
                    "source": repo,
                    "revision": ART["ref"],
                    "catalog": {
                        "name": "art",
                        "sha": ART["ref"],
                        "pin": ART["ref"],
                        "repo": repo,
                    },
                }
            }
        )
    )
    (agent.beta / "config.yaml").write_text("plugins: {enabled: [art]}\n")
    (agent.beta / ".env").write_text("ART_KEY=copy-only\n")
    verify = {**REVIEW, "phase": "verify"}
    ready = agent.client.post(SETUP, json=verify, headers=agent.beta_ticket()).json()[
        "plugin"
    ]
    assert (
        ready["ready"]
        and ready["installed"]
        and ready["enabled"]
        and ready["profile"] == "beta"
    )
    other = {**verify, "name": "gamma"}
    assert (
        agent.client.post(SETUP, json=other, headers=agent.beta_ticket()).status_code
        == 403
    )
    actual = agent.client.post(SETUP, json=other, headers=agent.owner).json()["plugin"]
    assert (
        actual["profile"] == "gamma"
        and not actual["installed"]
        and actual["missing_env"] == ["ART_KEY"]
    )


def test_local_edits_are_not_a_new_review_or_a_new_source_of_plugin_pins(
    agent, updates
):
    manifest = agent.beta / "distribution.yaml"
    manifest.write_text(manifest.read_text().replace(ART["ref"], "b" * 40))
    assert agent.client.get(SETUP, params=COPY, headers=agent.owner).status_code == 409
    assert (
        agent.client.post(
            SETUP, json={**REVIEW, "ref": "b" * 40}, headers=agent.owner
        ).status_code
        == 409
    )
    updates.preview_market_update.assert_not_called()


def test_a_recalled_agent_cannot_prepare_setup_after_a_rename(agent):
    moved = agent.beta.rename(agent.beta.parent / "moved")
    renamed = {**COPY, "name": "moved"}
    (moved / "cache/agent-catalog.json").write_text(
        '{"entries": [], "removed": [{"name": "illustrator"}]}'
    )
    status = agent.client.get(SETUP, params=renamed, headers=agent.owner)
    assert status.json()["version"] == "1.0"
    prepared = agent.client.post(
        SETUP, json={**REVIEW, **renamed}, headers=agent.owner
    )
    assert prepared.status_code == 403


def _files(home):
    return {p.relative_to(home): p.read_bytes() for p in home.rglob("*") if p.is_file()}


@pytest.mark.parametrize("how", ["full clone", "import"])
def test_a_copy_under_another_name_opens_its_own_setup(agent, tmp_path, how):
    from hermes_cli import profiles

    (agent.beta / ".env").write_text("CANVAS_KEY=original-only\n")
    if how == "full clone":
        body = {"name": "gamma", "clone_from": "beta", "clone_all": True}
        made = agent.client.post("/api/profiles", json=body, headers=agent.owner)
        assert made.status_code == 200, made.text
    else:
        archive = profiles.export_profile("beta", str(tmp_path / "beta.tar.gz"))
        profiles.import_profile(str(archive), name="gamma")
    copy = agent.beta.parent / "gamma"
    # An export leaves the cache out, and this test has no feed to download it from.
    shutil.copytree(agent.beta / "cache", copy / "cache", dirs_exist_ok=True)
    before = _files(agent.beta)
    (copy / ".env").write_text("CANVAS_KEY=copy-only\nART_KEY=copy-only\n")
    (agent.beta / ".env").unlink()
    del before[(agent.beta / ".env").relative_to(agent.beta)]

    mine = {**COPY, "name": "gamma"}
    response = agent.client.get(SETUP, params=mine, headers=agent.owner)
    assert response.status_code == 200, response.text
    status = response.json()
    assert status["requirements"][0]["status"] == "ready"
    assert [(p["profile"], p["missing_env"]) for p in status["plugins"]] == [
        ("gamma", [])
    ]
    row = agent.client.post(SETUP, json={**REVIEW, **mine}, headers=agent.owner)
    assert row.status_code == 200 and row.json()["plugin"]["profile"] == "gamma"
    assert _files(agent.beta) == before

    # The receipt still has to vouch for the manifest, whatever the copy is called.
    manifest = json.loads((copy / "distribution.yaml").read_text())
    manifest["plugins"] = [{**ART, "ref": "b" * 40}]
    (copy / "distribution.yaml").write_text(json.dumps(manifest))
    changed = agent.client.get(SETUP, params=mine, headers=agent.owner)
    assert changed.status_code == 409


@pytest.mark.parametrize(
    "field, value",
    [("version", "2.0"), ("plugins", []), ("catalog_id", "other"), ("name", "delta")],
)
def test_a_foreign_receipt_or_manifest_is_still_refused(agent, field, value):
    from hermes_cli.marketplace import ownership

    path = agent.beta / "distribution.yaml"
    manifest = {**json.loads(path.read_text()), field: value}
    path.write_text(json.dumps(manifest))

    def status():
        return agent.client.get(SETUP, params=COPY, headers=agent.owner).status_code

    assert status() == 409
    if field == "name":
        return
    # Also when the receipt was made to list those very bytes.
    receipt = agent.beta / ownership.RECEIPT
    data = json.loads(receipt.read_text())
    data["files"]["distribution.yaml"] = ownership.file_print(
        "distribution.yaml", path.read_bytes()
    )
    receipt.write_text(json.dumps(data))
    assert status() in (400, 409)


def test_a_normal_clone_of_an_agent_is_recalled_but_has_no_setup(agent):
    from hermes_cli.marketplace.install import installed_agents
    from tools import skill_revocation

    skill = agent.beta / "skills" / "sketch" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("---\nname: sketch\ndescription: Draws.\n---\nDraw.\n")
    (agent.beta / ".market-ownership.json").unlink()
    lifecycle.record_install(agent.beta, agent.beta)
    mine = agent.beta / "skills" / "mine" / "SKILL.md"
    mine.parent.mkdir()
    mine.write_text("---\nname: mine\ndescription: Mine.\n---\nMine.\n")
    made = agent.client.post(
        "/api/profiles", json={"name": "gamma", "clone_from": "beta"}, headers=agent.owner
    )
    assert made.status_code == 200, made.text
    clone = agent.beta.parent / "gamma"
    assert [row["name"] for row in installed_agents()] == ["beta"]
    status = agent.client.get(
        SETUP, params={**COPY, "name": "gamma"}, headers=agent.owner
    )
    assert status.status_code == 404
    cache = agent.launch / "cache" / "agent-catalog.json"
    cache.parent.mkdir(exist_ok=True)
    cache.write_text('{"entries": [], "removed": [{"name": "illustrator"}]}')
    for home in (agent.beta, clone):
        blocked = skill_revocation.installed_notices(home)
        assert set(blocked) == {home / "skills" / "sketch"}


def test_legacy_setup_keeps_disclosures_without_inventing_authority(daemon, updates):
    (daemon.beta / "profile.yaml").write_text(
        json.dumps(
            {
                "catalog_id": COPY["id"],
                "catalog_version": "0.1",
                "catalog_requires": {
                    "plugins": [ART],
                    "mcp_servers": [{"name": "brushes", "required": True}],
                },
            }
        )
    )
    updates.preview_market_update.side_effect = OSError("unavailable")
    listed = {"name": "art", "sha": ART["ref"], "repo": "https://github.com/example/art"}
    (daemon.beta / "cache").mkdir(exist_ok=True)
    (daemon.beta / "cache/plugin-catalog.json").write_text(
        json.dumps({"entries": [listed], "removed": []})
    )
    status = daemon.client.get(SETUP, params=COPY, headers=daemon.owner).json()
    assert status["version"] == "0.1" and status["update"] is None
    assert (
        status["plugins"][0]["status"] == "unverified"
        and not status["plugins"][0]["ref"]
    )
    assert status["requirements"][0]["name"] == "brushes"
    assert (
        daemon.client.post(SETUP, json=REVIEW, headers=daemon.owner).status_code == 409
    )


def test_new_candidate_only_with_its_exact_review_then_reread_after_apply(
    agent, updates, tmp_path
):
    from dataclasses import asdict
    from hermes_cli.marketplace.dependencies import inspect_dependencies

    # Exercise real lifecycle tokens, plans, receipt updates and dependency inspection.
    # The service double supplies an offline candidate instead of resolving a release.
    stage = tmp_path / "release"
    stage.mkdir()
    plugin = {"name": "brushes", "required": False}
    cache = agent.beta / "cache/plugin-catalog.json"
    cache.write_text(
        cache.read_text()
        .replace('"art"', '"brushes"')
        .replace("example/art", "example/brushes")
    )
    data = json.loads((agent.beta / "distribution.yaml").read_text())
    (stage / "distribution.yaml").write_text(
        json.dumps({**data, "version": "2.0", "revision": "2.0", "plugins": [plugin]})
    )

    def preview(key, name):
        assert get_hermes_home() == agent.beta
        plan = lifecycle.preview_update(agent.beta, stage)
        rows = inspect_dependencies([plugin], profile=name)
        return {
            **asdict(plan),
            "can_apply": True,
            "plugins": [p.to_dict() for p in rows],
        }

    def apply(key, name, *, expected_token, keep_running, accept_source):
        assert get_hermes_home() == agent.beta
        applied = lifecycle.apply_update(
            agent.beta,
            stage,
            expected_token=expected_token,
            keep_running=keep_running,
            accept_source=accept_source,
        )
        return {"name": name, "version": applied.version, "warnings": []}

    updates.preview_market_update.side_effect = preview
    updates.apply_market_update.side_effect = apply
    client = agent.client
    status = client.get(SETUP, params=COPY, headers=agent.owner).json()
    assert (
        status["plugins"][0]["name"] == "art"
        and status["update"]["plugins"][0]["name"] == "brushes"
    )
    request = {**REVIEW, "plugin": "brushes"}
    assert client.post(SETUP, json=request, headers=agent.owner).status_code == 404
    stale = {**COPY, "expected_token": "stale"}
    assert (
        client.post(SETUP, json={**request, **stale}, headers=agent.owner).status_code
        == 409
    )
    assert client.post(UPDATE, json=stale, headers=agent.owner).status_code == 409
    reviewed = {**COPY, "expected_token": status["update"]["token"]}
    assert (
        client.post(SETUP, json={**request, **reviewed}, headers=agent.owner).json()[
            "plugin"
        ]["name"]
        == "brushes"
    )
    response = client.post(UPDATE, json=reviewed, headers=agent.beta_ticket())
    assert response.json() == {"name": "beta", "version": "2.0", "warnings": []}
    updates.preview_market_update.side_effect = OSError("offline")
    current = client.get(SETUP, params=COPY, headers=agent.owner).json()
    assert (
        current["version"] == "2.0"
        and current["plugins"][0]["name"] == "brushes"
        and current["update"] is None
    )


def _ticket(agent, purpose="native-http"):
    store = web_server.app.state.gateway_runner.session_ticket_store
    return {
        "X-Hermes-Gateway-Ticket": store.mint(
            profile_id=str(agent.launch), subject="desktop", purpose=purpose
        )
    }


def test_add_forwards_exact_displayed_release_only_with_create_authority(
    shipped, daemon, updates
):
    client, home = shipped
    key = "game-development-studio"
    card = next(e for e in client.get(CATALOG).json()["entries"] if e["name"] == key)
    payload = {
        "id": key,
        "name": "Fresh",
        "display_name": "Art",
        "expected_version": card["version"],
    }
    assert (
        daemon.client.post(
            CATALOG, json=payload, headers=daemon.beta_ticket()
        ).status_code
        == 403
    )
    assert client.post(CATALOG, json={**payload, "repo": "other"}).status_code == 422
    assert client.post(CATALOG + "?force=true", json=payload).status_code == 400
    for stale in ({"expected_version": "older"}, {"expected_sha": "b" * 40}):
        assert client.post(CATALOG, json={**payload, **stale}).status_code == 409
    fresh = home / "profiles/fresh"
    assert not fresh.exists()
    result = daemon.client.post(
        CATALOG, json=payload, headers=_ticket(daemon, "native-profile-create")
    )
    assert result.json() == {"name": "fresh", "warnings": []}
    assert {
        "id": key,
        "name": "fresh",
        "display_name": "Art",
        "version": card["version"],
        "starters": card["starters"],
    } in client.get(CATALOG).json()["installed"]
    (fresh / "cache").mkdir(exist_ok=True)
    (fresh / "cache/plugin-catalog.json").write_text('{"entries": [], "removed": []}')
    status = client.get(SETUP, params={"id": key, "name": "fresh"}).json()
    assert status["version"] == card["version"] and status["plugins"]
    assert all(
        p["profile"] == "fresh" and not p["installed"] for p in status["plugins"]
    )
    updates.preview_market_update.assert_called_once_with(key, "fresh")


def test_a_model_key_comes_only_from_the_callers_own_profile(daemon, updates, monkeypatch):
    """Two agents on one gateway. Neither the listing nor Add reads the other one's key."""
    from agent import secret_scope

    for name in ("DEEPSEEK_API_KEY", "GLM_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    keys = {
        daemon.launch: ("deepseek", "DEEPSEEK_API_KEY", "launch-own-key-1234"),
        daemon.beta: ("zai", "GLM_API_KEY", "beta-own-key-5678"),
    }
    for home, (provider, name, value) in keys.items():
        model = {"provider": provider, "default": "m", "base_url": "https://models.example/v1"}
        (home / "config.yaml").write_text(json.dumps({"model": model}))
        (home / ".env").write_text(f"{name}={value}\nGLM_BASE_URL=https://models.example/v1\n")
        (home / "cache").mkdir(exist_ok=True)
        (home / "cache/agent-catalog.json").write_text('{"entries": [], "removed": []}')
    client, store = daemon.client, web_server.app.state.gateway_runner.session_ticket_store

    def ticket(home, purpose):
        return {"X-Hermes-Gateway-Ticket": store.mint(profile_id=str(home), subject="desktop", purpose=purpose)}

    was_active = secret_scope.is_multiplex_active()
    secret_scope.set_multiplex_active(True)
    try:
        assert client.get(CATALOG).status_code == 401
        other = client.get(CATALOG, params={"profile": "default"}, headers=ticket(daemon.beta, "native-http"))
        assert other.status_code == 403
        for at, (home, (_, name, value)) in enumerate(keys.items()):
            listing = client.get(CATALOG, headers=ticket(home, "native-http"))
            assert listing.json()["model_key"] == {"name": name}
            body = {"id": "study-coach", "name": f"coach{at}", "use_model_key": True}
            assert client.post(CATALOG, json=body).status_code == 401
            assert client.post(CATALOG, json=body, headers=ticket(home, "native-http")).status_code == 403
            added = client.post(CATALOG, json=body, headers=ticket(home, "native-profile-create"))
            assert added.status_code == 200, added.text
            assert added.json()["warnings"] == []
            saved = (daemon.launch / f"profiles/coach{at}/.env").read_text()
            assert [v for _, _, v in keys.values() if v in saved] == [value]
            assert value not in listing.text + added.text
    finally:
        secret_scope.set_multiplex_active(was_active)


def test_auth_and_receipt_must_both_name_the_selected_copy(agent, updates):
    client = agent.client
    update = {**COPY, "expected_token": "review"}
    for path, body in ((SETUP, REVIEW), (UPDATE, update)):
        assert client.post(path, json=body).status_code == 401
        assert client.post(path, json=body, headers=_ticket(agent)).status_code == 403
        assert (
            client.post(
                path, json=body, headers=_ticket(agent, "native-profile-create")
            ).status_code
            == 401
        )
        assert (
            client.post(
                path, json={**body, "id": "other"}, headers=agent.beta_ticket()
            ).status_code
            == 404
        )
        assert (
            client.post(
                path, json={**body, "force": True}, headers=agent.owner
            ).status_code
            == 422
        )
    assert client.get(SETUP, params=COPY).status_code == 401
    assert client.get(SETUP, params=COPY, headers=_ticket(agent)).status_code == 403
    repeated = SETUP + "?id=illustrator&name=default&name=beta"
    assert client.get(repeated, headers=agent.beta_ticket()).status_code == 403
    assert (
        client.get(
            SETUP, params={**COPY, "profile": "default"}, headers=agent.beta_ticket()
        ).status_code
        == 403
    )
    assert (
        client.get(
            SETUP, params={**COPY, "name": "absent"}, headers=agent.owner
        ).status_code
        == 404
    )
    assert (
        client.post(
            SETUP, json={**REVIEW, "phase": "install"}, headers=agent.owner
        ).status_code
        == 422
    )
    assert client.post(UPDATE, json=COPY, headers=agent.owner).status_code == 422
    assert (
        client.post(
            UPDATE + "?force=true", json=update, headers=agent.owner
        ).status_code
        == 400
    )
    updates.apply_market_update.assert_not_called()
    updates.preview_market_update.assert_not_called()


def test_external_profile_is_refused_before_setup_or_release_reads(agent, updates):
    markers = agent.launch / "profiles_run_elsewhere"
    markers.mkdir(exist_ok=True)
    (markers / "beta.json").write_text("{}")
    response = agent.client.get(SETUP, params=COPY, headers=agent.owner)
    assert response.status_code == 409
    updates.preview_market_update.assert_not_called()


def test_managed_and_isolated_scopes_cannot_change_other_agents(
    agent, updates, monkeypatch
):
    from hermes_cli import isolated_scope

    (agent.beta / ".managed").touch()
    update = {**COPY, "expected_token": "review"}
    assert (
        agent.client.post(UPDATE, json=update, headers=agent.owner).status_code == 409
    )
    monkeypatch.setattr(isolated_scope, "_LAUNCH_PROFILE", "other")
    assert agent.client.get(SETUP, params=COPY, headers=agent.owner).status_code == 403
    assert agent.client.post(CATALOG, json=COPY, headers=agent.owner).status_code == 403
    updates.apply_market_update.assert_not_called()


def test_enabling_market_mcp_server_preserves_sampling_and_profile_scope(
    agent, monkeypatch
):
    import hermes_yaml
    from hermes_cli import mcp_config

    server = {
        "command": "never-launch",
        "args": ["--flag"],
        "enabled": False,
        "sampling": {"enabled": False},
    }
    for home in (agent.beta, agent.launch):
        (home / "config.yaml").write_text(json.dumps({"mcp_servers": {"brushes": server}}))
    probe = Mock(side_effect=AssertionError("must not probe when toggling enabled"))
    monkeypatch.setattr(mcp_config, "probe_or_live_mcp_server", probe)

    res = agent.client.put(
        "/api/mcp/servers/brushes/enabled",
        params={"profile": "beta"},
        json={"enabled": True},
        headers=agent.beta_ticket(),
    )
    assert res.status_code == 200, res.text
    assert res.json() == {"ok": True, "name": "brushes", "enabled": True}

    beta_cfg = hermes_yaml.safe_load((agent.beta / "config.yaml").read_text())
    assert beta_cfg["mcp_servers"]["brushes"]["enabled"] is True
    assert beta_cfg["mcp_servers"]["brushes"]["sampling"] == {"enabled": False}
    launch_cfg = hermes_yaml.safe_load((agent.launch / "config.yaml").read_text())
    assert launch_cfg["mcp_servers"]["brushes"]["enabled"] is False
    probe.assert_not_called()

    status = agent.client.get(SETUP, params=COPY, headers=agent.beta_ticket()).json()
    assert status["requirements"][2]["enabled"] is True


def _seed_plugin(home, *, enabled: bool, capabilities=("conversation.cards",)):
    import hermes_yaml

    tree = home / "plugins/art"
    tree.mkdir(parents=True, exist_ok=True)
    (tree / "plugin.yaml").write_text(
        hermes_yaml.safe_dump(
            {"name": "art", "version": "1", "capabilities": list(capabilities)},
            sort_keys=False,
        )
    )
    (tree / "__init__.py").touch()
    repo = "https://github.com/example/art"
    (tree.parent / ".install-metadata.json").write_text(
        json.dumps(
            {
                "art": {
                    "pinned": True,
                    "source": repo,
                    "revision": ART["ref"],
                    "catalog": {
                        "name": "art",
                        "sha": ART["ref"],
                        "pin": ART["ref"],
                        "repo": repo,
                    },
                }
            }
        )
    )
    key = "enabled" if enabled else "disabled"
    (home / "config.yaml").write_text(json.dumps({"plugins": {key: ["art"]}}))
    (home / ".env").write_text("ART_KEY=copy-only\n")


def test_approve_plugin_grants_and_enables_strictly_for_selected_copy(
    agent, monkeypatch
):
    import hermes_yaml
    from hermes_cli import plugins_activation
    from hermes_cli.config import load_config, save_config

    _seed_plugin(agent.beta, enabled=False)
    (agent.launch / "config.yaml").write_text("{}\n")
    admitted = []

    def admit(enabled, disabled, **_kwargs):
        admitted.append((sorted(enabled), sorted(disabled), get_hermes_home()))
        cfg = load_config()
        cfg.setdefault("plugins", {}).update(
            {"enabled": sorted(enabled), "disabled": sorted(disabled)}
        )
        save_config(cfg)

    monkeypatch.setattr("hermes_cli.plugins_admission.admit_plugin_set_change", admit)
    activated = []
    monkeypatch.setattr(
        plugins_activation,
        "activate_plugin_now",
        lambda name, **kw: activated.append((name, get_hermes_home()))
        or {"gateway_reloaded": True, "activation": None, "restart_required": False},
    )

    before = agent.client.get(SETUP, params=COPY, headers=agent.beta_ticket()).json()
    row = before["plugins"][0]
    assert row["status"] == "disabled" and row["action"] == "review_enable"
    assert row["pending_capabilities"] == ["conversation.cards"]
    assert row["pending_capability_descriptions"]["conversation.cards"]

    approve = {
        **COPY,
        "plugin": "art",
        "ref": ART["ref"],
        "installed_ref": ART["ref"],
        "phase": "approve",
        "capabilities": ["conversation.cards"],
    }
    res = agent.client.post(SETUP, json=approve, headers=agent.beta_ticket())
    assert res.status_code == 200, res.text
    after = res.json()["plugin"]
    assert after["status"] == "ready" and after["enabled"] is True
    assert after["pending_capabilities"] == []
    assert after["attempt"] == "done"
    assert admitted == [(["art"], [], agent.beta)]
    assert activated == [("art", agent.beta)]

    beta_cfg = hermes_yaml.safe_load((agent.beta / "config.yaml").read_text())
    assert "art" in beta_cfg["plugins"]["enabled"]
    assert beta_cfg["plugins"]["entries"]["art"]["granted_capabilities"] == [
        "conversation.cards"
    ]
    assert hermes_yaml.safe_load((agent.launch / "config.yaml").read_text()) == {}


def test_approve_plugin_needs_consent_reports_restart_when_not_reloaded(
    agent, monkeypatch
):
    from hermes_cli import plugins_activation

    _seed_plugin(agent.beta, enabled=True)
    monkeypatch.setattr(
        plugins_activation,
        "activate_plugin_now",
        lambda name, **kw: {
            "gateway_reloaded": False,
            "activation": None,
            "restart_required": True,
        },
    )
    approve = {
        **COPY,
        "plugin": "art",
        "ref": ART["ref"],
        "installed_ref": ART["ref"],
        "phase": "approve",
        "capabilities": ["conversation.cards"],
    }
    res = agent.client.post(SETUP, json=approve, headers=agent.beta_ticket())
    assert res.status_code == 200, res.text
    row = res.json()["plugin"]
    assert row["status"] == "ready" and row["attempt"] == "restart_required"
    assert row["pending_capabilities"] == []


def test_approve_plugin_refuses_invalid_scope_mismatch_managed_or_admission_failure(
    agent, monkeypatch
):
    import hermes_yaml
    from hermes_cli.plugins_admission import AdmissionRefused

    _seed_plugin(agent.beta, enabled=False)
    base = {
        **COPY,
        "plugin": "art",
        "ref": ART["ref"],
        "installed_ref": ART["ref"],
        "phase": "approve",
        "capabilities": ["conversation.cards"],
    }
    client = agent.client
    assert client.post(SETUP, json=base).status_code == 401
    assert client.post(SETUP, json=base, headers=_ticket(agent)).status_code == 403
    assert (
        client.post(
            SETUP,
            json={**REVIEW, "capabilities": ["conversation.cards"]},
            headers=agent.beta_ticket(),
        ).status_code
        == 400
    )
    for bad in (
        {"capabilities": []},
        {"capabilities": ["tools.override"]},
        {"capabilities": ["conversation.cards", "tools.override"]},
        {"capabilities": ["conversation.cards", "conversation.cards"]},
        {"installed_ref": "b" * 40},
        {"capabilities": None},
    ):
        assert (
            client.post(
                SETUP, json={**base, **bad}, headers=agent.beta_ticket()
            ).status_code
            == 409
        )

    def refuse(*args, **kwargs):
        raise AdmissionRefused("blocked by policy")

    monkeypatch.setattr("hermes_cli.plugins_admission.admit_plugin_set_change", refuse)
    assert client.post(SETUP, json=base, headers=agent.beta_ticket()).status_code == 409
    cfg = hermes_yaml.safe_load((agent.beta / "config.yaml").read_text())
    assert "entries" not in cfg.get("plugins", {})

    (agent.beta / ".managed").touch()
    assert client.post(SETUP, json=base, headers=agent.beta_ticket()).status_code == 409
    (agent.beta / ".managed").unlink()

    (agent.beta / "cache/agent-catalog.json").write_text(
        '{"entries": [], "removed": [{"name": "illustrator"}]}'
    )
    assert client.post(SETUP, json=base, headers=agent.beta_ticket()).status_code == 403


def test_catalog_include_entries_false_is_offline_and_validates_query(
    shipped, daemon, monkeypatch
):
    from hermes_cli import agent_catalog
    from hermes_cli.marketplace.install import install_agent

    client, home = shipped
    install_agent("decision-coach", "coach")
    # Default response keeps both installed (with starters) and entries.
    full = client.get(CATALOG)
    assert full.status_code == 200, full.text
    full_body = full.json()
    assert full_body.get("entries")
    assert any(r["name"] == "coach" and len(r["starters"]) == 3 for r in full_body["installed"])

    # include_entries=false skips catalog_entries_payload and live catalog fetches completely.
    monkeypatch.setattr(
        agent_catalog,
        "catalog_entries_payload",
        Mock(side_effect=AssertionError("must not load catalog entries")),
    )
    monkeypatch.setattr(
        agent_catalog,
        "fetch_live_catalog",
        Mock(side_effect=AssertionError("must not fetch live catalog")),
    )
    lite = client.get(CATALOG, params={"include_entries": "false"})
    assert lite.status_code == 200, lite.text
    lite_body = lite.json()
    assert set(lite_body) == {"installed"}
    coach = next(r for r in lite_body["installed"] if r["name"] == "coach")
    assert [s["label"] for s in coach["starters"]] == [
        "Weigh two options",
        "Design a small test",
        "Revisit a choice",
    ]

    # Works with a per-profile native-http ticket as well.
    (daemon.beta / "SOUL.md").touch()
    scoped = daemon.client.get(
        CATALOG,
        params={"include_entries": "false", "profile": "beta"},
        headers=daemon.beta_ticket(),
    )
    assert scoped.status_code == 200, scoped.text
    assert set(scoped.json()) == {"installed"}

    # Unexpected query params and repeated include_entries are rejected; invalid bool is 422.
    assert client.get(CATALOG, params={"force": "true"}).status_code == 400
    assert client.get(CATALOG + "?include_entries=false&include_entries=true").status_code == 400
    assert client.get(CATALOG, params={"include_entries": "maybe"}).status_code == 422
    assert (home / "profiles/coach/distribution.yaml").is_file()


def test_only_prepare_is_bound_to_the_commit_the_catalog_reviews(
    daemon, updates, monkeypatch
):
    from hermes_cli import plugins_activation

    _install(daemon.beta, {"name": "art", "required": False})
    monkeypatch.setattr(
        plugins_activation,
        "activate_plugin_now",
        lambda name, **kw: {"gateway_reloaded": True},
    )

    def check(**fields):
        return daemon.client.post(
            SETUP, json={**REVIEW, **fields}, headers=daemon.beta_ticket()
        )

    (row,) = daemon.client.get(SETUP, params=COPY, headers=daemon.owner).json()["plugins"]
    assert (row["status"], row["ref"]) == ("missing", REVIEW["ref"])
    newer = "d" * 40
    cache = daemon.beta / "cache/plugin-catalog.json"
    cache.write_text(cache.read_text().replace(REVIEW["ref"], newer))
    assert check(phase="prepare").status_code == 409
    assert check(phase="prepare", ref=newer).status_code == 200

    _seed_plugin(daemon.beta, enabled=True)  # installed just before the catalog moved
    verified = check(phase="verify")
    assert verified.status_code == 200, verified.text
    row = verified.json()["plugin"]
    assert (row["status"], row["ref"], row["installed_ref"]) == (
        "needs_consent",
        newer,
        REVIEW["ref"],
    )
    approved = check(
        phase="approve",
        installed_ref=row["installed_ref"],
        capabilities=["conversation.cards"],
    )
    assert approved.status_code == 200, approved.text
    assert approved.json()["plugin"]["status"] == "ready"

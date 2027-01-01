"""GET /v1/skills contract: the handler lists skills through the real find_all_skills."""

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter


def _skills_app() -> web.Application:
    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={}))
    app = web.Application()
    app["api_server_adapter"] = adapter
    app.router.add_get("/v1/skills", adapter._handle_skills)
    return app


@pytest.mark.asyncio
async def test_skills_end_to_end_without_mock(tmp_path, monkeypatch):
    skill_dir = tmp_path / "skills" / "demo-skill"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: demo-skill\ndescription: Demo skill for GET /v1/skills contract test\n---\n\n# Demo Skill\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    async with TestClient(TestServer(_skills_app())) as cli:
        resp = await cli.get("/v1/skills")
        assert resp.status == 200
        data = await resp.json()
    assert data["object"] == "list"
    by_name = {entry["name"]: entry for entry in data["data"]}
    assert by_name["demo-skill"]["description"] == "Demo skill for GET /v1/skills contract test"
    assert "enabled" not in by_name["demo-skill"]


@pytest.mark.asyncio
async def test_include_disabled_lists_disabled_skills_with_enabled_flag(tmp_path, monkeypatch):
    # disabled-skill is disabled by name; the two dup-skill copies share a declared name but
    # have load_name != declared name, so they are only caught by declared-name matching.
    for rel, name in {"live-skill": "live-skill", "disabled-skill": "disabled-skill",
                      "a/dup-skill": "dup-skill", "b/dup-skill": "dup-skill"}.items():
        (tmp_path / "skills" / rel).mkdir(parents=True)
        (tmp_path / "skills" / rel / "SKILL.md").write_text(f"---\nname: {name}\ndescription: {name}\n---\n")
    (tmp_path / "config.yaml").write_text("skills:\n  disabled:\n  - disabled-skill\n  - dup-skill\n")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    async with TestClient(TestServer(_skills_app())) as cli:
        default = await (await cli.get("/v1/skills")).json()
        opted_in = await (await cli.get("/v1/skills?include_disabled=true")).json()

    # Default listing is unchanged: disabled skills stay out and no new key appears.
    assert [s["name"] for s in default["data"]] == ["live-skill"]
    assert all("enabled" not in s for s in default["data"])
    assert {s["name"]: s["enabled"] for s in opted_in["data"]} == {
        "live-skill": True, "disabled-skill": False, "a/dup-skill": False, "b/dup-skill": False}


def test_with_enabled_requires_skip_disabled():
    from tools.skills_tool import find_all_skills
    with pytest.raises(ValueError):
        find_all_skills(with_enabled=True)

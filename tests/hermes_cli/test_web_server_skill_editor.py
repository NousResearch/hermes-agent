"""Tests for the dashboard skill editor endpoints and cron skill attachment.

The Skills page can now create/edit custom skills (SKILL.md) and the Cron
page can attach skills to jobs — closing the "SSH + nano is the only way"
gap for headless/VPS users. These tests pin:

- GET /api/skills/content returns raw SKILL.md (and profile-scopes).
- POST /api/skills creates a skill through the same validated write path
  as the agent's ``skill_manage`` tool (frontmatter validation enforced).
- PUT /api/skills/content rewrites an existing SKILL.md (404 on unknown).
- POST /api/cron/jobs accepts ``skills`` and persists it on the job;
  PUT /api/cron/jobs/{id} can update the list.
"""
import os
import sys
from pathlib import Path

import pytest


SKILL_MD = """---
name: {name}
description: a test skill
---

# {name}

Do the thing.
"""


def _write_skill(skills_dir, name, display_name=None):
    d = skills_dir / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(
        SKILL_MD.format(name=display_name or name), encoding="utf-8"
    )


@pytest.fixture
def isolated_profiles(tmp_path, monkeypatch, _isolate_hermes_home):
    """Isolated default home + one named profile, each with its own skills."""
    from hermes_constants import get_hermes_home
    from hermes_cli import profiles

    default_home = get_hermes_home()
    profiles_root = default_home / "profiles"
    worker_home = profiles_root / "worker_alpha"
    for home in (default_home, worker_home):
        (home / "skills").mkdir(parents=True, exist_ok=True)
        (home / "config.yaml").write_text("{}\n", encoding="utf-8")

    _write_skill(default_home / "skills", "dashboard-skill")
    _write_skill(worker_home / "skills", "worker-skill")

    monkeypatch.setattr(profiles, "_get_default_hermes_home", lambda: default_home)
    monkeypatch.setattr(profiles, "_get_profiles_root", lambda: profiles_root)
    return {"default": default_home, "worker_alpha": worker_home}


@pytest.fixture
def client(monkeypatch, isolated_profiles):
    try:
        from starlette.testclient import TestClient
    except ImportError:
        pytest.skip("fastapi/starlette not installed")

    from hermes_cli.web_server import app, _SESSION_HEADER_NAME, _SESSION_TOKEN

    c = TestClient(app)
    c.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return c


class TestSkillContent:
    def test_get_content_returns_raw_skill_md(self, client, isolated_profiles):
        resp = client.get("/api/skills/content", params={"name": "dashboard-skill"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["name"] == "dashboard-skill"
        assert data["content"].startswith("---")
        assert "Do the thing." in data["content"]

    def test_get_and_update_by_frontmatter_display_name(
        self, client, isolated_profiles
    ):
        skills_dir = isolated_profiles["default"] / "skills"
        _write_skill(skills_dir, "agong-deep-search-trace", "AGong Deep Search Trace")

        resp = client.get(
            "/api/skills/content", params={"name": "AGong Deep Search Trace"}
        )
        assert resp.status_code == 200

        new_content = resp.json()["content"].replace(
            "Do the thing.", "Do the NEW thing."
        )
        resp = client.put(
            "/api/skills/content",
            json={"name": "AGong Deep Search Trace", "content": new_content},
        )
        assert resp.status_code == 200
        skill_md = skills_dir / "agong-deep-search-trace" / "SKILL.md"
        assert "Do the NEW thing." in skill_md.read_text(encoding="utf-8")

    def test_get_content_scopes_to_profile(self, client, isolated_profiles):
        resp = client.get(
            "/api/skills/content",
            params={"name": "worker-skill", "profile": "worker_alpha"},
        )
        assert resp.status_code == 200
        # ...and the worker skill is invisible without the profile param.
        resp = client.get("/api/skills/content", params={"name": "worker-skill"})
        assert resp.status_code == 404


class TestSkillCreate:
    def test_create_writes_skill_md(self, client, isolated_profiles):
        resp = client.post(
            "/api/skills",
            json={"name": "my-new-skill", "content": SKILL_MD.format(name="my-new-skill")},
        )
        assert resp.status_code == 200
        assert resp.json()["success"] is True
        skill_md = isolated_profiles["default"] / "skills" / "my-new-skill" / "SKILL.md"
        assert skill_md.exists()
        assert "Do the thing." in skill_md.read_text(encoding="utf-8")


    def test_create_rejects_missing_frontmatter(self, client, isolated_profiles):
        resp = client.post(
            "/api/skills",
            json={"name": "bad-skill", "content": "no frontmatter here"},
        )
        assert resp.status_code == 400
        assert "frontmatter" in resp.json()["detail"].lower()
        assert not (isolated_profiles["default"] / "skills" / "bad-skill").exists()


    def test_create_rejects_invalid_name(self, client, isolated_profiles):
        resp = client.post(
            "/api/skills",
            json={"name": "../escape", "content": SKILL_MD.format(name="x")},
        )
        assert resp.status_code == 400


class TestSkillUpdate:
    def test_update_rewrites_skill_md(self, client, isolated_profiles):
        new_content = SKILL_MD.format(name="dashboard-skill").replace(
            "Do the thing.", "Do the NEW thing."
        )
        resp = client.put(
            "/api/skills/content",
            json={"name": "dashboard-skill", "content": new_content},
        )
        assert resp.status_code == 200
        skill_md = (
            isolated_profiles["default"] / "skills" / "dashboard-skill" / "SKILL.md"
        )
        assert "Do the NEW thing." in skill_md.read_text(encoding="utf-8")


    def test_update_invalid_frontmatter_400(self, client, isolated_profiles):
        resp = client.put(
            "/api/skills/content",
            json={"name": "dashboard-skill", "content": "broken"},
        )
        assert resp.status_code == 400


class TestSkillSupportingFiles:
    def test_list_read_and_write_a_reference_file(self, client, isolated_profiles):
        skill_dir = isolated_profiles["default"] / "skills" / "dashboard-skill"
        (skill_dir / "references").mkdir()
        (skill_dir / "references" / "api.md").write_text("old detail\n", encoding="utf-8")

        listed = client.get("/api/skills/content", params={"name": "dashboard-skill"}).json()
        assert listed["files"] == ["references/api.md"]
        got = client.get("/api/skills/content", params={"name": "dashboard-skill", "file": "references/api.md"})
        assert got.status_code == 200 and got.json()["content"] == "old detail\n"

        resp = client.put("/api/skills/content", json={
            "name": "dashboard-skill", "file_path": "references/api.md", "content": "new detail\n"})
        assert resp.status_code == 200
        assert (skill_dir / "references" / "api.md").read_text(encoding="utf-8") == "new detail\n"
        assert "Do the thing." in (skill_dir / "SKILL.md").read_text(encoding="utf-8")  # SKILL.md untouched

    def test_paths_outside_the_support_dirs_are_refused(self, client, isolated_profiles):
        (isolated_profiles["default"] / "config.yaml").write_text("secret: 1\n", encoding="utf-8")
        for bad in ("../../config.yaml", "notes.txt"):
            assert client.get("/api/skills/content", params={"name": "dashboard-skill", "file": bad}).status_code == 400
            resp = client.put("/api/skills/content", json={"name": "dashboard-skill", "file_path": bad, "content": "x"})
            assert resp.status_code == 400
        assert (isolated_profiles["default"] / "config.yaml").read_text(encoding="utf-8") == "secret: 1\n"


    def test_a_save_changes_only_what_was_edited(self, client, isolated_profiles, monkeypatch):
        """BOM and mixed line endings survive open + save, and a save the security scan blocks."""
        script = isolated_profiles["default"] / "skills" / "dashboard-skill" / "scripts" / "hi.ps1"
        script.parent.mkdir()
        original = b"\xef\xbb\xbfWrite-Host 'hi'\r\nWrite-Host 'bye'\r\nexit\n"
        script.write_bytes(original)
        where = {"name": "dashboard-skill"}

        text = client.get("/api/skills/content", params={**where, "file": "scripts/hi.ps1"}).json()["content"]
        edit = {**where, "file_path": "scripts/hi.ps1", "content": text.replace("bye", "later")}
        assert client.put("/api/skills/content", json=edit).status_code == 200
        assert script.read_bytes() == original.replace(b"bye", b"later")

        script.write_bytes(original)
        monkeypatch.setattr("tools.skill_manager_tool._security_scan_skill", lambda *_a, **_k: "blocked")
        assert client.put("/api/skills/content", json=edit).status_code == 400
        assert script.read_bytes() == original

    def test_every_listed_file_opens_and_saves(self, client, isolated_profiles):
        """A file the editor cannot open is not offered, and none of them breaks the skill's page."""
        skill_dir = isolated_profiles["default"] / "skills" / "dashboard-skill"
        for name, data in (("references/big.md", b"x" * 150_000), ("references/caf\u00e9.md", b"ok"),
                           ("assets/logo.png", b"\x89PNG"), ("assets/huge.txt", b"x" * (1024 * 1024 + 1)),
                           ("scripts/__pycache__/a.cpython-314.pyc", b"\xff")):
            (skill_dir / name).parent.mkdir(parents=True, exist_ok=True)
            (skill_dir / name).write_bytes(data)
        if sys.platform == "linux":  # other systems refuse or re-encode such a name
            Path(os.fsdecode(os.fsencode(skill_dir / "references") + b"/bad\xff.md")).write_text("x")
        if os.name != "nt":
            (skill_dir / "references" / "link.md").symlink_to(isolated_profiles["default"] / "config.yaml")

        page = client.get("/api/skills/content", params={"name": "dashboard-skill"})
        assert page.status_code == 200 and "Do the thing." in page.json()["content"]
        assert page.json()["files"] == ["references/big.md", "references/caf\u00e9.md"]
        for name in page.json()["files"]:
            got = client.get("/api/skills/content", params={"name": "dashboard-skill", "file": name})
            saved = client.put("/api/skills/content", json={
                "name": "dashboard-skill", "file_path": name, "content": got.json()["content"] + "!"})
            assert (got.status_code, saved.status_code) == (200, 200), saved.text


class TestEditorEndpointsAuth:
    @pytest.mark.parametrize(
        "method,path,kwargs",
        [
            ("get", "/api/skills/content?name=dashboard-skill", {}),
            ("post", "/api/skills", {"json": {"name": "x", "content": "y"}}),
            ("put", "/api/skills/content", {"json": {"name": "x", "content": "y"}}),
        ],
    )
    def test_endpoints_401_without_token(
        self, client, isolated_profiles, method, path, kwargs
    ):
        from hermes_cli.web_server import _SESSION_HEADER_NAME

        client.headers.pop(_SESSION_HEADER_NAME, None)
        resp = getattr(client, method)(path, **kwargs)
        assert resp.status_code == 401


class TestCronJobSkills:
    def test_create_job_with_skills(self, client, isolated_profiles):
        resp = client.post(
            "/api/cron/jobs",
            json={
                "prompt": "do work",
                "schedule": "every 1h",
                "name": "skilled-job",
                "skills": ["dashboard-skill"],
            },
        )
        assert resp.status_code == 200
        job = resp.json()
        assert job["skills"] == ["dashboard-skill"]

        # Round-trip: the list endpoint carries the skills field too.
        listed = client.get("/api/cron/jobs", params={"profile": "default"}).json()
        match = [j for j in listed if j["id"] == job["id"]]
        assert match and match[0]["skills"] == ["dashboard-skill"]

    def test_update_job_skills(self, client, isolated_profiles):
        job = client.post(
            "/api/cron/jobs",
            json={"prompt": "do work", "schedule": "every 1h"},
        ).json()
        assert job.get("skills") in (None, [])

        resp = client.put(
            f"/api/cron/jobs/{job['id']}",
            json={"updates": {"skills": ["dashboard-skill", "worker-skill"]}},
            params={"profile": "default"},
        )
        assert resp.status_code == 200
        assert resp.json()["skills"] == ["dashboard-skill", "worker-skill"]

        # Clearing works too.
        resp = client.put(
            f"/api/cron/jobs/{job['id']}",
            json={"updates": {"skills": []}},
            params={"profile": "default"},
        )
        assert resp.status_code == 200
        assert resp.json()["skills"] == []

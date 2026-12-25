"""GET /api/skills scans the catalog once, and reads the installed plugins' manifests at most once, only
when a skill carries a provider marker."""
from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

from hermes_cli.skill_catalog import installed, provenance
from hermes_cli.skill_catalog.identity import source_id
from hermes_constants import get_hermes_home

MARKER = provenance.MARKER


def _skill(name: str, marker: str | None = None):
    directory = get_hermes_home() / "skills" / name
    directory.mkdir(parents=True)
    (directory / "SKILL.md").write_text(f"---\nname: {directory.name}\ndescription: d\n---\nbody")
    if marker is not None:
        (directory / MARKER).write_text(marker)
    return directory


def _marker(plugin: str = "team-plugin") -> str:
    source = source_id(plugin, "team")
    return json.dumps(dict(schema_version=1, plugin_id=plugin, source=source, identifier=f"{source}:item"))


@pytest.fixture
def calls(monkeypatch):
    from tools import skills_tool
    calls = dict(catalog=0, plugins=0)

    def counted(name, fn):
        def run(*args, **kwargs):
            calls[name] += 1
            return fn(*args, **kwargs)
        return run

    monkeypatch.setattr(skills_tool, "_skill_catalog", counted("catalog", skills_tool._skill_catalog))
    monkeypatch.setattr(installed, "installed_plugins", counted(
        "plugins", lambda: {"team-plugin": SimpleNamespace(capabilities=["skills.catalog"])}))
    return calls


def _get_skills():
    from fastapi.testclient import TestClient
    from hermes_cli import web_server
    client = TestClient(web_server.app, headers={web_server._SESSION_HEADER_NAME: web_server._SESSION_TOKEN})
    response = client.get("/api/skills")
    assert response.status_code == 200
    return {row["name"]: row for row in response.json()}


def test_unmarked_skills_cost_one_catalog_scan_and_no_manifest_read(calls):
    for i in range(5):
        _skill(f"local-{i}")
    assert len(_get_skills()) == 5
    assert calls == dict(catalog=1, plugins=0)


def test_many_marked_skills_share_one_manifest_read(calls):
    for i in range(5):
        _skill(f"team-{i}", _marker())
    _skill("local")
    rows = _get_skills()
    assert [rows[f"team-{i}"]["provenance"] for i in range(5)] == ["provider"] * 5
    assert rows["local"]["provenance"] == "agent"
    assert calls == dict(catalog=1, plugins=1)


def test_a_row_without_a_path_is_still_found_by_load_name(calls):
    _skill("team", _marker())
    row, = installed.extend_installed_rows([dict(name="team")])
    assert row["provenance"] == "provider"
    assert calls["catalog"] == 1


def test_marker_rules_are_unchanged():
    def reference(directory):
        marker = directory / MARKER
        if not (directory / "SKILL.md").is_file():
            return None
        root = get_hermes_home() / "skills"
        if directory == root or any((parent / "SKILL.md").is_file() for parent in directory.parents
                                    if parent != root and parent.is_relative_to(root)):
            return None
        return marker if marker.is_file() or marker.is_symlink() else None

    root = get_hermes_home() / "skills"
    _skill("plain")
    _skill("marked", "{}")
    _skill("category/marked", "{}")
    _skill("marked/templates/nested", "{}")
    (_skill("folder-marker") / MARKER).mkdir()
    (_skill("dangling") / MARKER).symlink_to(root / "gone")
    (_skill("linked") / MARKER).symlink_to(root / "marked" / MARKER)
    (_skill("links-folder") / MARKER).symlink_to(root / "marked")
    (root / "no-skill").mkdir()
    (root / "no-skill" / MARKER).write_text("{}")
    (root / MARKER).write_text("{}")
    folders = [root / os.path.relpath(folder, root) for folder, _d, _f in os.walk(root)] + [root]
    found = {str(d.relative_to(root)) for d in folders if provenance._marker_file(d)}
    assert found == {str(d.relative_to(root)) for d in folders if reference(d)}
    assert found == {"marked", "category/marked", "dangling", "linked", "links-folder"}

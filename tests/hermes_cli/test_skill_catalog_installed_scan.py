"""GET /api/skills scans the catalog once. Only when a skill carries a provider marker does it read the
installed plugins' manifests: once for every marked skill together, and once to discover providers."""
from __future__ import annotations

import json
import os
import sys
from types import ModuleType

import pytest

from hermes_cli import skill_catalog
from hermes_cli.plugins_manifest import PluginManifest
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
    monkeypatch.setattr(provenance, "installed_plugins", counted(
        "plugins", lambda: {"team-plugin": PluginManifest(name="team-plugin", capabilities=["skills.catalog"])}))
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


def test_manifest_reads_do_not_grow_with_the_marked_skills(calls):
    for i in range(5):
        _skill(f"team-{i}", _marker())
    _skill("local")
    rows = _get_skills()
    assert [rows[f"team-{i}"]["provenance"] for i in range(5)] == ["provider"] * 5
    assert rows["local"]["provenance"] == "agent"
    assert calls == dict(catalog=1, plugins=2)  # who owns the marked skills, then provider discovery


def test_the_listing_works_on_a_provenance_module_loaded_before_an_update(monkeypatch):
    """A gateway updated in place keeps the ``provenance`` its skill tools imported at boot, and imports the
    new ``installed`` on the first listing."""
    booted = ModuleType(provenance.__name__)
    vars(booted).update({k: v for k, v in vars(provenance).items() if k != "managed_among"})
    booted.managed = lambda directory: (
        json.loads((directory / MARKER).read_text()) if (directory / MARKER).exists() else None)
    monkeypatch.setitem(sys.modules, provenance.__name__, booted)
    monkeypatch.setattr(skill_catalog, "provenance", booted)
    monkeypatch.setattr(skill_catalog, "installed", installed)  # restored after the import below replaces it
    monkeypatch.delitem(sys.modules, installed.__name__)
    _skill("team", _marker())
    _skill("local")
    assert {name: row["provenance"] for name, row in _get_skills().items()} == {"team": "provider", "local": "agent"}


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

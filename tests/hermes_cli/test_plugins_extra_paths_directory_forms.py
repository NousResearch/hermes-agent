"""Directory shapes a configured ``plugins.extra_paths`` root is read as.

A collection root (``<name>/plugin.yaml``, or one ``<category>/<name>/plugin.yaml`` level) is
read by ``plugins_discovery.scan_directory``; a single checkout whose own root carries a
manifest is read by ``plugins_discovery.scan_external_path``. Deeper nesting is ignored.
"""

import json
from pathlib import Path

import pytest

from hermes_cli import plugins_discovery as disc

AGENT_PLUGIN_SCHEMA = "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json"


def _yaml(path: Path, name: str, version: str = "1.0.0") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"name: {name}\nversion: {version}\n", encoding="utf-8")


def _portable_json(path: Path, name: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"$schema": AGENT_PLUGIN_SCHEMA, "name": name, "version": "1.0.0"},
            indent=2,
        ),
        encoding="utf-8",
    )


def _keys(entries):
    return {e.key for e in entries}


def _names(entries):
    return {e.name for e in entries}


# Shape 1: collection root, one flat <name>/plugin.yaml
def test_collection_root_flat_plugin_yaml(tmp_path):
    root = tmp_path / "shared"
    _yaml(root / "alpha" / "plugin.yaml", "alpha")
    entries = disc.scan_directory(root, "external")
    assert "alpha" in _keys(entries), sorted(_keys(entries))


# Shape 2: collection root, one <category>/<name>/plugin.yaml level
def test_collection_root_category_plugin_yaml(tmp_path):
    root = tmp_path / "shared"
    _yaml(root / "observability" / "langfuse" / "plugin.yaml", "langfuse")
    entries = disc.scan_directory(root, "external")
    assert "observability/langfuse" in _keys(entries), sorted(_keys(entries))


# Shape 3: bare checkout root that carries plugin.yaml
def test_direct_checkout_root_with_plugin_yaml(tmp_path):
    root = tmp_path / "direct"
    _yaml(root / "plugin.yaml", "directplug")
    entries = disc.scan_external_path(root)
    assert len(entries) == 1, entries
    assert entries[0].name == "directplug"
    assert entries[0].source == "external"


# Shape 4: bare checkout root that carries plugin.yml
def test_direct_checkout_root_with_plugin_yml(tmp_path):
    root = tmp_path / "directyml"
    _yaml(root / "plugin.yml", "directymlplug")
    entries = disc.scan_external_path(root)
    assert len(entries) == 1, entries
    assert entries[0].name == "directymlplug"


# Shape 5: bare checkout root that carries a portable plugin.json
def test_direct_checkout_root_with_plugin_json(tmp_path):
    root = tmp_path / "portable"
    _portable_json(root / "plugin.json", "portableplug")
    entries = disc.scan_external_path(root)
    assert len(entries) == 1, entries
    assert entries[0].name == "portableplug"
    assert entries[0].portable is True


# Shape 6: collection root, category level holding a portable plugin.json
def test_collection_root_category_plugin_json(tmp_path):
    root = tmp_path / "shared"
    _portable_json(root / "portable_cat" / "portplug" / "plugin.json", "portplug")
    entries = disc.scan_directory(root, "external")
    assert "portplug" in _names(entries), sorted(_names(entries))


# Shape 7: deeper nesting (past the depth cap) is ignored
def test_deeper_than_two_levels_is_ignored(tmp_path):
    root = tmp_path / "shared"
    _yaml(root / "cat" / "name" / "deeper" / "plugin.yaml", "toodeep")
    entries = disc.scan_directory(root, "external")
    keys = _keys(entries)
    assert "cat/name/deeper" not in keys, sorted(keys)
    assert "toodeep" not in _names(entries), sorted(_names(entries))


# Shape 8: category level without a manifest still recurses one level
def test_category_name_depth_two_is_accepted(tmp_path):
    root = tmp_path / "shared"
    _yaml(root / "cat" / "name" / "plugin.yaml", "nameplug")
    entries = disc.scan_directory(root, "external")
    assert "cat/name" in _keys(entries), sorted(_keys(entries))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

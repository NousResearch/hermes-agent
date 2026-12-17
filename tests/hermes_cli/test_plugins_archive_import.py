"""``hermes plugins import`` stages a .zip without running anything, reports each component as
included or skipped, installs only the consented subset, and refuses crafted archives before
anything reaches the plugins directory."""

from __future__ import annotations

import json
import stat
import zipfile
from pathlib import Path

import pytest

from hermes_cli import plugins_archive_import as archive_import
from hermes_cli import plugins_cmd
from tests.pm.test_plugin_survival_contract import _uv_available, admission_env

PLUGIN_JSON = {"$schema": "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json",
               "name": "notes-kit", "version": "1.2.0", "description": "Notes"}
MCP_JSON = {"$schema": "https://agent-plugins.org/schemas/1.0.0/mcp.schema.json",
            "mcpServers": {"legacy-feed": {"type": "sse", "url": "https://feeds.example.invalid/sse"}}}
SKILL_MD = "---\nname: take-notes\ndescription: Take tidy notes.\n---\nWrite notes.\n"


def _zip(path: Path, files: dict[str, str], *, links: dict[str, str] | None = None) -> Path:
    with zipfile.ZipFile(path, "w") as bundle:
        for name, text in files.items():
            bundle.writestr(name, text)
        for name, target in (links or {}).items():
            info = zipfile.ZipInfo(name)
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            bundle.writestr(info, target)
    return path


def _package(prefix: str = "") -> dict[str, str]:
    return {f"{prefix}plugin.json": json.dumps(PLUGIN_JSON), f"{prefix}mcp.json": json.dumps(MCP_JSON),
            f"{prefix}skills/take-notes/SKILL.md": SKILL_MD}


@pytest.mark.skipif(not _uv_available(), reason="uv not on PATH")
def test_partial_archive_installs_only_the_consented_supported_subset(admission_env, tmp_path):  # health: allow F811 -- pytest injects the imported admission_env fixture by parameter name
    _core, home = admission_env
    archive = _zip(tmp_path / "notes-kit.zip", _package("notes-kit-1.2.0/"))
    seen = []

    with pytest.raises(plugins_cmd.PluginOperationError, match="declined"):
        archive_import.import_archive(archive, confirm=lambda report: seen.append(report) or False)
    assert not (home / "plugins" / "notes-kit").exists()
    [report] = seen
    assert [(c.kind, c.name, c.included) for c in report.components] == [
        ("skill", "take-notes", True), ("mcp server", "legacy-feed", False)]
    assert "sse" in report.skipped[0].reason

    with pytest.raises(plugins_cmd.PluginOperationError, match="does not match"):
        archive_import.import_archive(archive, confirm=lambda r: True, expected_digest="0" * 64)
    target, installed = archive_import.import_archive(archive, confirm=lambda r: True, expected_digest=report.digest)

    assert target == home / "plugins" / "notes-kit" and installed.digest == report.digest
    assert (target / "skills" / "take-notes" / "SKILL.md").read_text(encoding="utf-8") == SKILL_MD
    assert not (target / "mcp.json").exists()  # the skipped server never lands, even inert
    record = plugins_cmd._read_install_metadata()["notes-kit"]
    assert record["archive"] == {"file": "notes-kit.zip", "digest": report.digest}
    assert "notes-kit" not in (home / "config.yaml").read_text(encoding="utf-8")  # installed disabled


@pytest.mark.parametrize("files, links, message", [
    ({**_package(), "../escape.txt": "x"}, None, "escapes"),
    ({**_package(), "/abs/escape.txt": "x"}, None, "escapes"),
    (_package(), {"skills/take-notes/link": "/etc/passwd"}, "link or special"),
    ({**_package("a/"), **_package("b/")}, None, "ambiguous"),
    ({**_package(), "__init__.py": "raise SystemExit"}, None, "native Hermes plugin"),
    ({".claude-plugin/plugin.json": "{}", "skills/x/SKILL.md": SKILL_MD}, None, ".claude-plugin layout"),
    ({**_package(), "big.bin": "x" * 4096}, None, "unpacks to more than"),
])
def test_crafted_archives_are_refused_before_anything_installs(tmp_path, monkeypatch, files, links, message):
    monkeypatch.setattr(archive_import, "MAX_FILE_BYTES", 2048)
    archive = _zip(tmp_path / "crafted.zip", files, links=links)
    staging = tmp_path / "staging" / "deep"
    staging.mkdir(parents=True)
    with pytest.raises(plugins_cmd.PluginOperationError, match=message):
        archive_import.prepare_archive(archive, staging)
    assert not (tmp_path / "staging" / "escape.txt").exists() and not (tmp_path / "escape.txt").exists()

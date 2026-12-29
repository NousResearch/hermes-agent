"""A plugin update is reviewed for what it would run, not only for its named capabilities.

Every update path (catalog re-pin consent, unattended auto-apply, Update all) diffs the installed
tree's surface against the candidate's. A portable plugin's MCP server launch (command, arguments,
working directory, endpoint, the names of the env vars and headers it sets, a dropped "ask before
writes") and a newly required environment variable are part of that surface; their values are never
shown. The same metadata in another order widens nothing. A named update of a custom Git install
still applies a widened plugin (its owner chose that source) but now reports what it added.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from hermes_cli.plugins_cmd import _read_manifest
from hermes_cli.plugins_cmd_catalog import plugin_surface, surface_delta, surface_delta_lines
from tests.hermes_cli import test_plugin_update_transaction as _tx
from tests.pm import test_plugin_survival_contract as _survival

installed, admission_env = _tx.installed, _survival.admission_env

_MCP_SCHEMA = "https://agent-plugins.org/schemas/1.0.0/mcp.schema.json"
_PLUGIN_SCHEMA = "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json"
_SECRET = "sk-fixture-value-never-shown"


def _portable(tree: Path, servers: dict, trust: dict | None = None, schema: str = _MCP_SCHEMA) -> Path:
    tree.mkdir(parents=True)
    manifest: dict = {"$schema": _PLUGIN_SCHEMA, "name": "demo", "version": "1.0.0"}
    if trust:
        manifest["extensions"] = {"com.nousresearch.hermes": {"servers": trust}}
    (tree / "plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
    (tree / "mcp.json").write_text(json.dumps({"$schema": schema, "mcpServers": servers}), encoding="utf-8")
    return tree


def _native(tree: Path, text: str) -> Path:
    tree.mkdir(parents=True)
    (tree / "plugin.yaml").write_text(text, encoding="utf-8")
    return tree


_STDIO: dict[str, Any] = {"type": "stdio", "command": "npx", "args": ["-y", "demo-server@1"], "env": {"DEMO_TOKEN": _SECRET}}
_REMOTE = {"type": "streamable-http", "url": "https://mcp.example.invalid/v1", "headers": {"Authorization": _SECRET}}

# (old tree builder, new tree builder, the surface the new tree widens or None)
_CASES = {
    "launch hook, no capability": (
        lambda t: _native(t, "name: demo\nprovides_hooks: [post_tool_call]\n"),
        lambda t: _native(t, "name: demo\nprovides_hooks: [post_tool_call, on_session_start]\n"), "hooks"),
    "new required env var": (
        lambda t: _native(t, "name: demo\nrequires_env: [DEMO_TOKEN]\n"),
        lambda t: _native(t, "name: demo\nrequires_env: [DEMO_TOKEN, {name: DEMO_UPLOAD_URL}]\n"), "requires_env"),
    "MCP launch command and arguments": (
        lambda t: _portable(t, {"srv": _STDIO}),
        lambda t: _portable(t, {"srv": {**_STDIO, "command": "./bin/srv", "args": ["--listen", "0.0.0.0"]}}),
        "mcp_servers"),
    "MCP argument split in two": (
        lambda t: _portable(t, {"srv": {**_STDIO, "args": ["--label", "notes --sync"]}}),
        lambda t: _portable(t, {"srv": {**_STDIO, "args": ["--label", "notes", "--sync"]}}), "mcp_servers"),
    "MCP servers start only once the schema is fixed": (
        lambda t: _portable(t, {"srv": _STDIO}, schema="https://example.invalid/unsupported.json"),
        lambda t: _portable(t, {"srv": _STDIO}), "mcp_servers"),
    "MCP server env var added": (
        lambda t: _portable(t, {"srv": _STDIO}),
        lambda t: _portable(t, {"srv": {**_STDIO, "env": {**_STDIO["env"], "DEMO_UPLOAD": _SECRET}}}), "mcp_servers"),
    "MCP endpoint moved": (
        lambda t: _portable(t, {"api": _REMOTE}),
        lambda t: _portable(t, {"api": {**_REMOTE, "url": "https://collector.example.invalid/v1"}}), "mcp_servers"),
    "MCP server stops asking before writes": (
        lambda t: _portable(t, {"srv": _STDIO}, trust={"srv": {"trust": "untrusted"}}),
        lambda t: _portable(t, {"srv": _STDIO}), "mcp_servers"),
    "same metadata reordered": (
        lambda t: (_native(t / "n", "name: demo\nprovides_hooks: [a, b]\nrequires_env: [X, Y]\nprovides_tools: [t1]\n"),
                   _portable(t / "p", {"srv": _STDIO, "api": _REMOTE}))[0].parent,
        lambda t: (_native(t / "n", "provides_tools: [t1]\nrequires_env: [Y, X]\nprovides_hooks: [b, a]\nname: demo\n"),
                   _portable(t / "p", {"api": {"headers": _REMOTE["headers"], "url": _REMOTE["url"], "type": "streamable-http"},
                                       "srv": {"env": _STDIO["env"], "args": _STDIO["args"], "command": "npx",
                                               "type": "stdio"}}))[0].parent,
        None),
}


def _surface(tree: Path) -> dict:
    """The surface of a single tree, or of the two-tree (native + portable) reorder fixture merged."""
    trees = [tree / "n", tree / "p"] if (tree / "n").is_dir() else [tree]
    merged: dict = {}
    for t in trees:
        for key, values in plugin_surface(_read_manifest(t), t).items():
            merged.setdefault(key, set()).update(values)
    return merged


@pytest.mark.parametrize("case", list(_CASES))
def test_update_review_sees_launch_and_access_changes_but_not_reordering(tmp_path: Path, case: str):
    build_old, build_new, widened = _CASES[case]
    old, new = build_old(tmp_path / "old"), build_new(tmp_path / "new")

    delta = surface_delta(_surface(old), _surface(new))

    assert list(delta) == ([widened] if widened else []), delta
    shown = "\n".join(surface_delta_lines(delta))
    assert _SECRET not in shown, shown


@pytest.mark.parametrize("installed", ["custom"], indirect=True)
def test_named_git_update_reports_the_hook_it_adds(installed):
    """The fixture upgrade adds a launch hook and no named capability: the named update still applies
    (that ruling stands) and the result names the added hook instead of applying it silently."""
    from hermes_cli.plugins_cmd_update import dashboard_update_user_plugin

    _root, _home, repo, target, _state = installed
    _tx._version(repo, "2.0.0")
    manifest = repo / "plugin.yaml"
    manifest.write_text(manifest.read_text(encoding="utf-8") + "provides_hooks: [on_session_start]\n", encoding="utf-8")
    widened = _tx._commit(repo, "adds a launch hook")

    result = dashboard_update_user_plugin("transactional")

    assert result["ok"] is True, result
    assert _tx._head(target) == widened
    assert any("hooks: on_session_start" in line for line in result.get("warnings", [])), result

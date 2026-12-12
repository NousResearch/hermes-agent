"""Saving the mcp.json editor must not fail on plugin-provided servers the user never touched.

The editor PUTs the whole merged map it was shown, and GET returns config servers plus
portable plugin ones. Ownership used to be judged against an empty config, so any
plugin-backed name in the payload failed the entire save with a 409 ("Save failed") —
including servers the user did not edit.

Contract under test:
* an unchanged plugin-provided entry passes through and is not written to ``mcp_servers``
* a real edit to a plugin-provided entry stays refused
* config-owned entries are persisted, and removal-by-omission still deletes them
"""

from __future__ import annotations

from contextlib import nullcontext

import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient

from hermes_cli import mcp_config
from hermes_cli.web_routers import mcp as mcp_router
from tui_gateway import mcp_rpc_helpers

REA = {"command": "npx", "args": ["-y", "rea-agents@6.10.1", "mcp"], "enabled": True}
SNYK = {"command": "npx", "args": ["-y", "snyk-mcp"], "enabled": True}


@pytest.fixture
def client(monkeypatch):
    """Router with the config seam stubbed: no temp HERMES_HOME, no real write."""
    written: list[dict] = []

    monkeypatch.setattr(mcp_config, "_get_mcp_servers", lambda profile=None: {"rea": dict(REA)})
    monkeypatch.setattr(
        mcp_rpc_helpers,
        "server_configs_with_sources",
        lambda cfg: ({"rea": dict(REA), "snyk": dict(SNYK)}, {"rea": None, "snyk": "snyk"}),
    )
    monkeypatch.setattr(
        mcp_config, "_replace_mcp_servers", lambda servers: (written.append(dict(servers)) or (True, []))
    )
    monkeypatch.setattr(mcp_router, "config_write_scope", lambda profile=None: nullcontext())

    app = FastAPI()
    app.include_router(mcp_router.router)
    return TestClient(app), written


def test_unchanged_plugin_entry_does_not_block_the_save(client):
    http, written = client
    resp = http.put(
        "/api/mcp/servers",
        json={"servers": {"rea": dict(REA), "snyk": dict(SNYK), "newthing": {"command": "echo", "args": ["hi"]}}},
    )

    assert resp.status_code == 200, resp.text
    # The plugin's own server is never written into user config; the user's edits are.
    assert sorted(written[-1]) == ["newthing", "rea"]


def test_real_edit_to_plugin_server_is_still_refused(client):
    http, _ = client
    resp = http.put(
        "/api/mcp/servers",
        json={"servers": {"rea": dict(REA), "snyk": dict(SNYK, env={"X": "1"})}},
    )

    assert resp.status_code == 400
    assert "provided by plugin 'snyk'" in resp.text


def test_config_owned_server_is_still_removable_by_omission(client):
    http, written = client
    resp = http.put("/api/mcp/servers", json={"servers": {"snyk": dict(SNYK)}})

    assert resp.status_code == 200, resp.text
    assert written[-1] == {}

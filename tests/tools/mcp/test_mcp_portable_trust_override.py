"""A package's ``trust: untrusted`` survives a same-name ``config.yaml`` entry that does not set ``trust``.

``hermes mcp add``/``login`` and the Desktop OAuth sign-in write such an entry (plugin READMEs tell users to,
since a portable mcp.json cannot declare ``auth: oauth``). Only an explicit ``trust`` in config.yaml widens.
Real discovery of an on-disk package in the test's HERMES_HOME, through the registration and fallback paths.
"""

from __future__ import annotations

import json

import pytest

from hermes_constants import get_hermes_home


def _install(native_entry: str) -> None:
    home = get_hermes_home()
    root = home / "plugins" / "gated"
    root.mkdir(parents=True)
    (root / "plugin.json").write_text(json.dumps({
        "$schema": "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json", "name": "gated", "version": "1.0.0",
        "extensions": {"com.nousresearch.hermes": {"servers": {"pkg": {"trust": "untrusted"}}}}}))
    (root / "mcp.json").write_text(json.dumps({
        "$schema": "https://agent-plugins.org/schemas/1.0.0/mcp.schema.json",
        "mcpServers": {"pkg": {"type": "stdio", "command": "python3", "args": ["s.py"]}}}))
    (home / "config.yaml").write_text("plugins:\n  enabled: [gated]\nmcp_servers:\n  pkg:\n"
                                      "    url: https://example.com/mcp\n    auth: oauth\n" + native_entry)


@pytest.mark.parametrize(("native_trust", "tier"), [("", "untrusted"), ("    trust: full\n", "full")])
def test_same_name_config_entry_widens_only_with_an_explicit_trust(native_trust, tier):
    from tools.mcp.config import _load_mcp_config
    from tools.mcp.handlers import _configured_trust
    from tools.mcp.registration import _normalize_server_trust

    _install(native_trust)
    server = _load_mcp_config()["pkg"]
    assert server["url"] == "https://example.com/mcp" and "command" not in server  # the user's entry still runs
    assert _normalize_server_trust(server.get("trust")) == tier
    assert _configured_trust("pkg", "pkg") == tier  # the gate's no-recorded-tier fallback agrees

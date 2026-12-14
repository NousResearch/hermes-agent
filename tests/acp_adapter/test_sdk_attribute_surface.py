"""Every ``acp.<name>`` the adapter touches must exist on the installed SDK.

agent-client-protocol 1.x dropped the top-level ``acp.update_*`` helpers (``acp_adapter.wire``
rebuilds them). Code added on main against the old SDK keeps calling ``acp.update_*``, and
those calls sit inside ``try/except`` notice paths, so the break is silent at runtime.
"""

import ast
from pathlib import Path

import acp

ADAPTER = Path(__file__).resolve().parents[2] / "acp_adapter"


def _acp_attribute_uses():
    for path in sorted(ADAPTER.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "acp":
                yield path.relative_to(ADAPTER.parent), node.lineno, node.attr


def test_every_top_level_acp_attribute_exists_on_installed_sdk():
    missing = [f"{p}:{line} acp.{attr}" for p, line, attr in _acp_attribute_uses() if not hasattr(acp, attr)]
    assert missing == []

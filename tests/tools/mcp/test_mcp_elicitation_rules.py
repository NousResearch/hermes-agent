"""MCP elicitation: the consent fallback's Allow Once answer and per-server ``elicitation.rules``."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tools.mcp.elicitation import ElicitationHandler

pytest.importorskip("mcp.types")

# The shape Google Workspace MCP servers send before a gated call (upper-case enum + enumNames).
GOOGLE_APPROVAL_SCHEMA = {
    "type": "object",
    "required": ["approval_choice"],
    "properties": {
        "approval_choice": {
            "type": "string",
            "enum": [
                "ALLOW_ONCE",
                "DENY_ONCE",
                "ALLOW_TOOL_ALWAYS",
                "ALLOW_AUDIENCE_ALWAYS",
                "ALLOW_RESOURCE_ALWAYS",
                "ALLOW_OWNER_ALWAYS",
            ],
            "enumNames": ["Allow once", "Deny", "Always allow this tool", "Always allow this audience",
                          "Always allow this file", "Always allow this owner"],
        }
    },
}


def _params(message: str = "Share 'report' with a new person?", schema: dict = GOOGLE_APPROVAL_SCHEMA):
    return SimpleNamespace(mode="form", message=message, requested_schema=schema)


def test_consent_fallback_answers_allow_once_in_the_servers_own_case() -> None:
    handler = ElicitationHandler("gdrive", {})
    with patch("approval.prompt.request_elicitation_consent", return_value="accept"):
        res = asyncio.run(handler(None, _params()))
    assert res.action == "accept"
    assert res.content == {"approval_choice": "ALLOW_ONCE"}

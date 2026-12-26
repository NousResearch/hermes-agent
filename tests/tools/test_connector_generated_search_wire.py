"""Gateway wire models are generated from the prose-free client OpenAPI document via datamodel-code-generator.

Regenerate with ``python scripts/generate_gateway_wire.py tests/fixtures/gateway_client_openapi.json
> tools/connectors/gateway/generated_wire.py`` after replacing the fixture with a newer export.
"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import hermes_scope
import pytest

from tools.connectors.gateway.client import ConnectorClient
from tools.connectors.gateway.errors import ToolGatewayError
from tools.connectors.gateway.wire import (
    GatewaySkillFileResponse,
    GatewaySkillGuideResponse,
    GatewaySkillNotFoundResponse,
)

REPO = Path(__file__).resolve().parents[2]
GENERATOR = REPO / "scripts" / "generate_gateway_wire.py"
FIXTURE = REPO / "tests" / "fixtures" / "gateway_client_openapi.json"
GENERATED = REPO / "tools" / "connectors" / "gateway" / "generated_wire.py"


class _Response:
    def __init__(self, body):
        self.status_code, self._body, self.text, self.headers = 200, body, json.dumps(body), {}

    def json(self):
        return self._body


class _Transport:
    def __init__(self, *bodies):
        self.bodies, self.sent = list(bodies), []

    def request(self, method, url, *, headers=None, json=None, timeout=None):
        self.sent.append(json)
        return _Response(self.bodies.pop(0))


def _search(tmp_path, body, queries):
    transport = _Transport(body)
    client = ConnectorClient(
        transport=transport,
        endpoint_resolver=lambda: "https://gateway.example",
        header_provider=lambda url: {"Authorization": "Bearer t"},
    )
    with hermes_scope.push_state(home=str(tmp_path)):
        return client.search(queries), transport.sent[0]


def test_search_sends_camel_case_reads_older_and_newer_gateway_replies(tmp_path):
    older_and_newer = {
        "results": [{"index": 0, "tools": ["GMAIL_FIND"], "addedLater": 1}],
        "schemas": {
            "GMAIL_FIND": {"connector": "gmail", "tool": "GMAIL_FIND"},
            "FUTURE_TOOL": {"connector": "future", "tool": "FUTURE_TOOL", "source": "mcp_v2"},
        },
        "knownConnectors": ["gmail", {"connector": "slack", "displayName": "Slack"}],
    }
    found, sent = _search(
        tmp_path,
        older_and_newer,
        [{"use_case": "find contacts", "known_fields": None}, {"useCase": "send mail", "knownFields": "to"}],
    )

    assert json.dumps(sent) == (
        '{"queries": [{"useCase": "find contacts"}, {"useCase": "send mail", "knownFields": "to"}]}'
    )
    assert found["schemas"]["GMAIL_FIND"]["source"] == "composio"
    # Forward compatibility: response enums stay open strings so newer server values never crash older clients.
    assert found["schemas"]["FUTURE_TOOL"]["source"] == "mcp_v2"
    assert found["known_connectors"] == [
        "gmail",
        {"connector": "slack", "connected": None, "description": "", "display_name": "Slack"},
    ]
    for broken in (
        {"results": [{"index": 0, "useCase": None}]},
        {"results": [{"useCase": "find contacts"}]},
        {"schemas": {"X": {"connector": "gmail"}}},
    ):
        with pytest.raises(ToolGatewayError):
            _search(tmp_path, broken, [{"use_case": "find contacts"}])


def test_generated_skills_wire_models_validate_guide_linked_file_and_retired_404():
    guide = GatewaySkillGuideResponse.model_validate(
        {
            "format": 1,
            "name": "gateway:hosted-artifacts",
            "version": "2026-12-24.1",
            "content": "# Skill",
            "linked_files": {"references": ["references/apps.md"], "examples": []},
            "addedLater": True,
        }
    )
    assert guide.format == 1
    assert guide.linked_files.references == ["references/apps.md"]

    linked = GatewaySkillFileResponse.model_validate(
        {
            "format": 1,
            "name": "gateway:hosted-artifacts",
            "version": "2026-12-24.1",
            "content": "# Apps",
            "file": "references/apps.md",
        }
    )
    assert linked.file == "references/apps.md"
    assert GatewaySkillNotFoundResponse.model_validate({"error": "Not found"}).error == "Not found"


_PRIVATE = re.compile(
    r"://|\blocalhost\b|\b\d{1,3}(?:\.\d{1,3}){3}\b|[\w.-]+:\d{2,5}\b|/(?:Users|home|private|tmp|var)/"
    r"|\b(?=[0-9a-f]*[a-f])(?=[0-9a-f]*\d)[0-9a-f]{7,40}\b",
    re.IGNORECASE,
)


def test_generator_is_deterministic_current_and_names_nothing_private(tmp_path):
    renders = [
        subprocess.run(
            [sys.executable, "-I", str(GENERATOR), str(FIXTURE)],
            capture_output=True,
            check=True,
            cwd=tmp_path,
            timeout=120,
            env={**os.environ, "PYTHONHASHSEED": seed},
        ).stdout
        for seed in ("1", "2")
    ]
    assert renders[0] == renders[1] == GENERATED.read_bytes(), "stale: rerun scripts/generate_gateway_wire.py"
    text = renders[0].decode()
    assert "from __future__ import annotations" not in text
    assert _PRIVATE.findall(text) == []


def test_wire_imports_in_a_clean_interpreter_outside_the_checkout(tmp_path):
    probe = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "from tools.connectors.gateway.wire import ConnectorSearchRequest, GatewaySkillGuideResponse; "
        "print(ConnectorSearchRequest.__module__, GatewaySkillGuideResponse.__module__, "
        "sys.modules[ConnectorSearchRequest.__module__].__file__)"
    )
    env = {key: value for key, value in os.environ.items() if not key.startswith("PYTHON")}
    shown = subprocess.run(
        [sys.executable, "-I", "-c", probe, str(REPO)],
        capture_output=True,
        text=True,
        check=True,
        cwd=tmp_path,
        timeout=60,
        env=env,
    ).stdout.split()
    assert shown == ["tools.connectors.gateway.generated_wire", "tools.connectors.gateway.generated_wire", str(GENERATED)]

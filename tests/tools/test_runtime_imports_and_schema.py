"""Connector startup and schema ownership contracts."""
import copy
import os
import subprocess
import sys
from pathlib import Path

from tools import schema_sanitizer

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_connectors_tool_defers_heavy_web_and_mcp_imports():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, tools.connectors.tool as t; "
            "assert hasattr(t, 'manage_connections'); "
            "assert 'fastapi' not in sys.modules, 'fastapi eagerly imported'; "
            "assert 'mcp' not in sys.modules, 'mcp eagerly imported'; "
            "print('OK')",
        ],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(REPO_ROOT),
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "OK" in proc.stdout


def test_schema_sanitizer_equivalence():
    raw_tools = [
        {
            "type": "function",
            "function": {
                "name": "complex_tool",
                "description": "Tests schema normalization",
                "parameters": {
                    "type": "object",
                    "allOf": [{"required": ["a"]}],
                    "properties": {
                        "a": {"anyOf": [{"type": "string"}, {"type": "null"}], "description": "opt"},
                        "nested": {
                            "anyOf": [
                                {"oneOf": [{"type": "integer"}, {"type": "null"}], "default": 3},
                                {"type": "null"},
                            ]
                        },
                        "ref_field": {"$ref": "#/$defs/Item", "default": {"x": 1}},
                        "flag": {"type": "boolean", "required": True},
                        "bare": "string",
                    },
                    "required": ["a"],
                    "$defs": {"Item": {"type": "object", "properties": {"x": {"type": "integer"}}}},
                },
            },
        }
    ]
    snapshot = copy.deepcopy(raw_tools)
    sanitized = schema_sanitizer.sanitize_tool_schemas(raw_tools)
    assert raw_tools == snapshot

    params = sanitized[0]["function"]["parameters"]
    assert "allOf" not in params
    assert params["properties"]["a"] == {"type": "string", "nullable": True, "description": "opt"}
    assert params["properties"]["nested"] == {"type": "integer", "nullable": True, "default": 3}
    assert "default" not in params["properties"]["ref_field"]
    assert params["properties"]["bare"] == {"type": "string"}
    assert set(params["required"]) == {"a", "flag"}


def test_required_remapping_preserves_nested_input():
    params = {"properties": {"bad key": {"type": "string"}}, "required": [{"$ref": "x", "default": 1}]}
    tools = [{"type": "function", "function": {"name": "demo", "parameters": params}}]
    snapshot = copy.deepcopy(tools)
    schema_sanitizer.sanitize_tool_schemas(tools)
    assert tools == snapshot


def test_schema_results_do_not_share_mutable_properties_across_requests():
    params = {"type": "object", "properties": {"choice": {"type": "string", "enum": ["a", "b"]}}}
    tools = [{"type": "function", "function": {"name": "choose", "parameters": params}}]
    first = schema_sanitizer.sanitize_tool_schemas(tools)
    first[0]["function"]["parameters"]["properties"]["choice"]["enum"].append("c")
    second = schema_sanitizer.sanitize_tool_schemas(tools)
    assert second[0]["function"]["parameters"]["properties"]["choice"]["enum"] == ["a", "b"]
    assert params["properties"]["choice"]["enum"] == ["a", "b"]

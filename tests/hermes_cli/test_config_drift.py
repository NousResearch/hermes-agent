"""Runtime configuration tests for delegation.include_tool_trace.

Exercises the real config defaults, YAML config loader, CLI config loader, and
agent.subagents.config reader against temporary config.yaml files rather than
inspecting source text.
"""

from __future__ import annotations

import pytest

from agent.subagents.config import _get_include_tool_trace, _load_config
from hermes_cli.cli_config_load import load_cli_config
from hermes_cli.config import _validate_config_key, load_config
from hermes_cli.config_defaults import DEFAULT_CONFIG


def test_delegation_include_tool_trace_default_is_true(tmp_path, monkeypatch):
    """Default is True across DEFAULT_CONFIG, config loaders, and the delegation reader."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    assert DEFAULT_CONFIG["delegation"]["include_tool_trace"] is True
    assert load_config()["delegation"]["include_tool_trace"] is True
    assert load_cli_config()["delegation"]["include_tool_trace"] is True
    assert _load_config()["include_tool_trace"] is True
    assert _get_include_tool_trace() is True


@pytest.mark.parametrize(
    ("yaml_value", "expected"),
    [
        ("false", False),
        ("true", True),
    ],
)
def test_delegation_include_tool_trace_reads_temp_config_yaml(
    tmp_path, monkeypatch, yaml_value, expected
):
    """Setting delegation.include_tool_trace in a temp config.yaml flows through
    the real delegation config loader and CLI config loader."""
    (tmp_path / "config.yaml").write_text(
        f"delegation:\n  include_tool_trace: {yaml_value}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    assert load_config()["delegation"]["include_tool_trace"] is expected
    assert load_cli_config()["delegation"]["include_tool_trace"] is expected
    assert _load_config()["include_tool_trace"] is expected
    assert _get_include_tool_trace() is expected


def test_delegation_include_tool_trace_recognized_by_config_validation(tmp_path, monkeypatch):
    """hermes config set/get validation recognizes delegation.include_tool_trace."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    is_valid, _notice = _validate_config_key("delegation.include_tool_trace")
    assert is_valid is True

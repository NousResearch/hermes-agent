"""Tool Search evaluation fakes must use the payload passed by ToolRegistry."""

import json
from pathlib import Path

import pytest

from tools import registry as registry_module


@pytest.fixture
def registry(monkeypatch):
    isolated = registry_module.ToolRegistry()
    monkeypatch.setattr(registry_module, "registry", isolated)
    # The live scripts import their siblings as top-level modules.
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "evals" / "tool_search")
    )
    return isolated


@pytest.mark.parametrize(
    "name, args, field, expected",
    [
        (
            "github_create_issue",
            {"repo": "org/project", "title": "Bug", "body": "Details"},
            "issue_url",
            "https://github.com/org/project/issues/42",
        ),
        ("weather_get", {"city": "Tulsa"}, "city", "Tulsa"),
        (
            "translate_text",
            {"text": "Hello", "to": "es"},
            "translated",
            "Hello [translated to es]",
        ),
    ],
)
def test_fake_result_uses_dispatched_arguments(registry, name, args, field, expected):
    from tool_search_livetest import register_fake_tools

    register_fake_tools()
    result = json.loads(registry.dispatch(name, args, task_id="test"))
    assert result[field] == expected

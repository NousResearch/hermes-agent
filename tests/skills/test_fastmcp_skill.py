"""Exercise the optional FastMCP API wrapper without a server or network."""

from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


@pytest.fixture
def api_wrapper(monkeypatch):
    template = Path(__file__).resolve().parents[2] / "optional-skills/mcp/fastmcp/templates/api_wrapper.py"
    monkeypatch.setenv("API_BASE_URL", "https://example.org/v1/")
    monkeypatch.setitem(sys.modules, "fastmcp", SimpleNamespace(FastMCP=lambda name: SimpleNamespace(tool=lambda fn: fn)))
    httpx = MagicMock()
    monkeypatch.setitem(sys.modules, "httpx", httpx)
    return runpy.run_path(str(template))["get_resource"], httpx.Client


def test_resource_id_is_one_path_segment(api_wrapper):
    get_resource, client = api_wrapper
    request = client.return_value.__enter__.return_value.request
    resource_id = "reports/Q1 #2?café%20"

    result = get_resource(resource_id)

    request.assert_called_once_with(
        "GET", "https://example.org/v1/resources/reports%2FQ1%20%232%3Fcaf%C3%A9%2520", params=None)
    assert result["resource_id"] == resource_id


@pytest.mark.parametrize("resource_id", ["", ".", ".."])
def test_resource_id_must_name_a_resource(api_wrapper, resource_id):
    get_resource, client = api_wrapper
    with pytest.raises(ValueError, match="resource_id"):
        get_resource(resource_id)
    client.assert_not_called()

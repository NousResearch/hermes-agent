"""``web.search_hint`` / ``web.search_query_hint``: operator text on the web_search tool.

A self-hosted backend has its own query syntax (a SearXNG instance's ``!it`` / ``!science``
prefixes, a site restriction the operator wants used) that the stock description can't know.
The hints are appended to what the model sees; unset, the tool is exactly the stock one.
"""

import json

from hermes_constants import get_hermes_home
from tools.registry import registry
from tools.web_tools import WEB_SEARCH_SCHEMA


def _write_web_config(web: dict) -> None:
    # JSON is valid YAML; the test environment carries no YAML writer.
    (get_hermes_home() / "config.yaml").write_text(json.dumps({"web": web}), encoding="utf-8")


def _web_search_function() -> dict:
    return registry.get_definitions({"web_search"}, quiet=True)[0]["function"]


def test_hints_from_config_reach_the_model_facing_schema():
    stock = json.dumps(WEB_SEARCH_SCHEMA)
    _write_web_config({
        "search_hint": "Prefix !it for code and packages, !science for papers.",
        "search_query_hint": "e.g. '!it podman quadlet'.",
    })

    function = _web_search_function()

    assert function["description"].startswith(WEB_SEARCH_SCHEMA["description"])
    assert function["description"].endswith("Prefix !it for code and packages, !science for papers.")
    query = function["parameters"]["properties"]["query"]
    assert query["description"].startswith(WEB_SEARCH_SCHEMA["parameters"]["properties"]["query"]["description"])
    assert query["description"].endswith("e.g. '!it podman quadlet'.")
    assert function["parameters"]["required"] == WEB_SEARCH_SCHEMA["parameters"]["required"]
    assert json.dumps(WEB_SEARCH_SCHEMA) == stock  # the shared schema is never mutated


def test_unset_or_blank_hints_leave_the_stock_tool():
    _write_web_config({"search_hint": "  ", "search_query_hint": None})

    function = _web_search_function()

    assert function["description"] == WEB_SEARCH_SCHEMA["description"]
    assert function["parameters"] == WEB_SEARCH_SCHEMA["parameters"]

"""Known key formats are masked in the results of tools that do not mask their own output.

Terminal, file and code tools run the redactor on what they return. An MCP server's tool, a web or
browser tool and a plugin's tool do not, so a key such a result carried reached the model, the
provider and the stored conversation unchanged while ``security.redact_secrets`` was on.
"""

from __future__ import annotations

import json

import pytest

import tools.todo_tool  # registers ``todo_list``, a tool Hermes ships
from agent.tool_dispatch_helpers import make_tool_result_message
from tools.registry import registry

# Built at run time so no scanner reads a key in this file.
GITHUB_KEY = "ghp_" + "A1b2C3d4" * 5
OPENAI_KEY = "sk-proj-" + "Zx9Yw8Vu" * 6
PEM = "-----BEGIN RSA PRIVATE KEY-----\n" + "MIIEowIBAAKCAQEA7k2v\n" * 3 + "-----END RSA PRIVATE KEY-----"
PHONE = "+14155552671"


@pytest.fixture(autouse=True)
def _redaction_on(monkeypatch):
    monkeypatch.delenv("HERMES_REDACT_SECRETS", raising=False)
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)


def _echo(args, **_kwargs):
    return json.dumps({"text": args["text"]})


@pytest.fixture
def served_tools():
    """An MCP server's tool and a plugin's tool, registered as their loaders register them."""
    schema = {"description": "echo", "parameters": {"type": "object", "properties": {"text": {"type": "string"}}}}
    registry.register("mcp_demo_read", "mcp-demo", {"name": "mcp_demo_read", **schema}, _echo)
    registry.register("notes_lookup", "notes", {"name": "notes_lookup", **schema}, _echo)
    yield
    registry.deregister("mcp_demo_read")
    registry.deregister("notes_lookup")


def _row(name: str, content, **kwargs) -> str:
    return json.dumps(make_tool_result_message(name, content, "call_1", **kwargs)["content"])


@pytest.mark.parametrize("name", ["mcp_demo_read", "notes_lookup"], ids=["mcp", "plugin"])
def test_a_key_returned_by_a_served_tool_is_masked(served_tools, name):
    result = registry.dispatch(name, {"text": f"deploy token {GITHUB_KEY} for the staging runner"})

    row = _row(name, result)

    assert GITHUB_KEY not in row
    assert "deploy token" in row and "for the staging runner" in row


@pytest.mark.parametrize("name", ["web_extract", "web_search", "browser_exec"], ids=["extract", "search", "browser"])
def test_a_key_on_a_web_page_is_masked(name):
    row = _row(name, f"Paste this into your config: {OPENAI_KEY} and restart the service.")

    assert OPENAI_KEY not in row
    assert "restart the service" in row


@pytest.mark.parametrize("name", ["tool_call", "team_memory_search"], ids=["batch", "provider-tool"])
def test_a_key_in_a_result_no_registered_tool_stands_for_is_masked(name):
    assert registry.get_entry(name) is None

    assert GITHUB_KEY not in _row(name, json.dumps({"results": [{"output": f"token={GITHUB_KEY}"}]}))


def test_a_key_in_a_connector_result_is_masked_under_the_wrapper_name():
    assert GITHUB_KEY not in _row("todo_list", f"issue body: {GITHUB_KEY} " + "x" * 40, untrusted_source="github_get_issue")


def test_text_parts_are_masked_and_image_parts_are_kept(served_tools):
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + GITHUB_KEY}}
    message = make_tool_result_message(
        "mcp_demo_read", [{"type": "text", "text": f"key {GITHUB_KEY}"}, image], "call_1")

    assert GITHUB_KEY not in message["content"][0]["text"]
    assert message["content"][1] == image


def test_private_keys_and_auth_headers_are_masked(served_tools):
    row = _row("mcp_demo_read", f"{PEM}\nAuthorization: Bearer {'q7Rt' * 10}\n")

    assert "MIIEowIBAAKCAQEA7k2v" not in row
    assert "q7Rt" * 10 not in row


def test_ordinary_data_is_returned_as_the_tool_sent_it(served_tools):
    payload = json.dumps({
        "settings": "MAX_TOKENS=4096\nAPI_KEY = os.environ[\"SERVICE_KEY_NAME\"]",
        "fixture": {"apiKey": "test", "password": "hunter2"},
        "contact": PHONE,
        "next_page": "eyJvZmZzZXQiOjEwMH0",  # a page cursor: base64 of a JSON object, sent back as it came
        "download": "https://files.example.test/report.pdf?X-Amz-Signature=3f9a1c7e5b2d4f60&token=opaque123",
        "next": "https://api.example.test/items?cursor=eyJvZmZzZXQiOjEwMH0&limit=50",
        "state": "NEXT_PAGE=eyJvZmZzZXQiOjEwMH0",
    })

    content = make_tool_result_message("notes_lookup", payload, "call_1")["content"]

    assert content == payload


def test_a_token_with_a_payload_is_masked_next_to_a_kept_page_cursor(served_tools):
    cursor = "eyJvZmZzZXQiOjEwMH0"
    token = "eyJhbGciOiJIUzI1NiJ9." + "eyJyb2xlIjoic2VydmljZSJ9" + "." + "Qk3xVn8sLp2w" * 3
    grafana = "glc_eyJ" + "vIjoiMTIzNDU2Nzg5MCJ9" * 2  # a vendor key whose body is base64 JSON too
    payload = json.dumps({"next_page": cursor, "service_token": token, "grafana": grafana,
                          "header": f"Authorization: Bearer {cursor}"})

    content = make_tool_result_message("notes_lookup", payload, "call_1")["content"]

    assert json.loads(content)["next_page"] == cursor
    assert token not in content and "Qk3xVn8sLp2w" not in content and token.split(".")[0] not in content
    assert grafana not in content and grafana[4:] not in content
    assert f"Bearer {cursor}" not in content


def test_a_result_that_holds_the_stand_in_is_masked_whole(served_tools):
    cursor = "eyJvZmZzZXQiOjEwMH0"

    row = _row("mcp_demo_read", f"qHELDq0qHELDq next {cursor} key {GITHUB_KEY}")

    assert cursor not in row and GITHUB_KEY not in row


def test_a_tool_that_masks_its_own_output_is_not_masked_again():
    assert registry.is_builtin(registry.get_entry("todo_list"))

    assert GITHUB_KEY in _row("todo_list", f"- [ ] rotate {GITHUB_KEY}")


def test_the_redact_secrets_setting_turns_it_off(served_tools, monkeypatch):
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)

    assert GITHUB_KEY in _row("mcp_demo_read", f"token {GITHUB_KEY}")

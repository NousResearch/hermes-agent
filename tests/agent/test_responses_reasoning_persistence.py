"""Regression coverage for persisted Responses API reasoning text."""

from types import SimpleNamespace

import pytest

from hermes_cli.session_export import export_projection, to_legacy_export_dict
from hermes_cli.session_export_html import generate_html_export
from run_agent import AIAgent
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


@pytest.mark.parametrize(
    ("summary", "item_text", "expected"),
    [
        ([], None, "First reasoning block.\nSecond reasoning block."),
        (["   "], None, "First reasoning block.\nSecond reasoning block."),
        (["Reasoning summary."], "Legacy reasoning.", "Reasoning summary."),
        ([], "Legacy reasoning.", "Legacy reasoning."),
    ],
)
def test_responses_reasoning_is_persisted_and_exported(monkeypatch, tmp_path, summary, item_text, expected):
    monkeypatch.setattr("tools.schemas.get_tool_definitions", lambda **_: [])
    agent = AIAgent(
        model="gpt-5-codex",
        api_key="test-token",
        provider="openai-codex",
        base_url="https://chatgpt.com/backend-api/codex",
        quiet_mode=True,
        max_iterations=2,
        skip_context_files=True,
        skip_memory=True,
        persistence=storage_handle(tmp_path),
    )
    reasoning = SimpleNamespace(
        type="reasoning",
        id="rs_test",
        encrypted_content="opaque",
        text=item_text,
        summary=[SimpleNamespace(type="summary_text", text=text) for text in summary],
        content=[
            SimpleNamespace(type="reasoning_text", text="First reasoning block."),
            SimpleNamespace(type="output_text", text="Unrelated text."),
            SimpleNamespace(type="reasoning_text", text="Second reasoning block."),
        ],
    )
    response = SimpleNamespace(
        output=[
            reasoning,
            SimpleNamespace(type="message", content=[SimpleNamespace(type="output_text", text="OK")]),
        ],
        status="completed",
        model="gpt-5-codex",
    )
    monkeypatch.setattr(agent, "_interruptible_api_call", lambda _kwargs: response)

    result = agent.run_conversation("Say OK")
    assert result["final_response"] == "OK"
    stored = agent.persistence.maintenance.export_session(agent.session_id, **export_projection(True))
    session = to_legacy_export_dict(stored)
    assistant = next(message for message in session["messages"] if message["role"] == "assistant")
    assert assistant["reasoning"] == expected
    assert expected in generate_html_export(session)

    replay = agent._build_api_kwargs(result["messages"] + [{"role": "user", "content": "Continue."}])["input"]
    assert [item for item in replay if item.get("type") == "reasoning"] == [{
        "type": "reasoning", "encrypted_content": "opaque",
        "summary": [{"type": "summary_text", "text": text} for text in summary],
    }]

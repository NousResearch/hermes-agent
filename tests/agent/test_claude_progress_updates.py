"""Claude's notes between tool calls reach the chat, live and after a reload.

Newer Claude models write most of those notes as ``thinking`` blocks ("progress updates") where older ones
wrote ``text``. Hermes asked for ``display: "summarized"``, which returns them with nothing that tells them
from reasoning, so with reasoning hidden a long run looked silent from its first tool call to its last.
"""
import json
from types import SimpleNamespace

import anthropic
import pytest

from agent.history_commentary import project_history_commentary
from persistence_assembly import open_persistence, profile_scope
from tests.fakes.providers.anthropic_messages import AnthropicMessagesServer, ApiError, Reply, Text, Thinking, ToolUse
from tests.fixtures.storage_read import conversation

BETA = "thinking-display-updates-2026-08-18"
REASONING = "The TTL is 3600, so the retry path is the suspect."
NOTE = "Tokens in auth.py last an hour. Checking whether session.py refreshes them."


def _claude(*, knows_updates=True):
    """The Messages API as documented: ``updates`` fills only the note and is a 400 without its beta."""
    def respond(request):
        thinking = request["body"].get("thinking") or {}
        display = thinking.get("display")
        if display == "updates" and not (knows_updates and BETA in request["headers"].get("anthropic-beta", "")):
            return ApiError(400, "invalid_request_error",
                            "thinking.adaptive.display: Input should be 'summarized', 'omitted'")
        if any(block.get("type") == "tool_result" for m in request["body"]["messages"]
               for block in m["content"] if isinstance(block, dict)):
            return Reply([Text("The retry path never refreshes the token.")])
        return Reply([Thinking(REASONING if display == "summarized" else "", "sig-reasoning=="),
                      Thinking(NOTE if display in ("summarized", "updates") or thinking.get("type") == "between_tools" else "", "sig-note=="),
                      ToolUse("todo_list", {}, id="toolu_1")])
    return respond


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Run one turn against ``server``; returns what the chat was shown and the stored rows."""
    from run_agent import AIAgent

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    def turn(server, *, model="claude-opus-5-6", reasoning=None, **display):
        (tmp_path / "config.yaml").write_text(json.dumps(
            {"display": display, "auxiliary": {"title_generation": {"enabled": False}}}), encoding="utf-8")
        shown = []
        with open_persistence(profile_scope(home=tmp_path)) as store:
            agent = AIAgent(
                api_key="sk-ant-api03-test", base_url="https://api.anthropic.com", provider="anthropic",
                model=model, api_mode="anthropic_messages", reasoning_config=reasoning or {"enabled": True, "effort": "high"},
                enabled_toolsets=["todo"], quiet_mode=True, skip_context_files=True, skip_memory=True,
                session_id="notes", persistence=store,
                interim_assistant_callback=lambda text, *, already_streamed=False: shown.append((text, len(server.main_requests()))))
            # The production route (native host, SDK, streaming); only the socket's address is the fake's.
            agent._create_request_anthropic_client = lambda *a, **k: anthropic.Anthropic(
                api_key="test", base_url=server.base_url, max_retries=0)
            result = agent.run_conversation("Logins fail after an hour. Find out why.")
            rows = [row for row in conversation(store, "notes") if row["role"] == "assistant"]
        assert result["final_response"] == "The retry path never refreshes the token."
        return shown, rows
    return turn


def test_a_note_shows_while_the_run_works_and_after_a_reload(run):
    with AnthropicMessagesServer(_claude()) as server:
        shown, rows = run(server, show_reasoning=False)
        first, second = server.main_requests()

    assert shown == [(NOTE, 1)]  # before the tool result went back, and once
    reloaded = project_history_commentary(rows)[0]
    assert (reloaded["display_commentary"], reloaded["display_reasoning"]) == ([NOTE], "")
    # Added to the betas the request already carried, and replayed to Claude exactly as it came.
    assert "interleaved-thinking-2025-05-14" in first["headers"]["anthropic-beta"]
    replayed = next(m for m in second["body"]["messages"] if m["role"] == "assistant")["content"]
    assert [(b["thinking"], b["signature"]) for b in replayed if b["type"] == "thinking"] == [
        ("", "sig-reasoning=="), (NOTE, "sig-note==")]


@pytest.mark.parametrize("display", [{"show_reasoning": True}, {"show_reasoning": False, "show_commentary": False}])
def test_showing_reasoning_or_hiding_commentary_keeps_the_summary(run, display):
    with AnthropicMessagesServer(_claude()) as server:
        shown, rows = run(server, **display)
        first = server.main_requests()[0]

    assert first["body"]["thinking"]["display"] == "summarized" and BETA not in first["headers"].get("anthropic-beta", "")
    assert shown == [] and REASONING in rows[0]["reasoning"] and NOTE in rows[0]["reasoning"]


@pytest.mark.parametrize("commentary", [True, False])
def test_notes_with_thinking_off_follow_the_commentary_setting(run, commentary):
    """Sonnet 5.5 turns thinking off with ``between_tools``, which returns the notes with no display value."""
    with AnthropicMessagesServer(_claude()) as server:
        shown, rows = run(server, model="claude-sonnet-5-5", reasoning={"enabled": False}, show_commentary=commentary)
        assert server.main_requests()[0]["body"]["thinking"] == {"type": "between_tools"}

    assert shown == ([(NOTE, 1)] if commentary else [])
    assert NOTE in rows[0]["reasoning"]


def test_an_endpoint_without_the_beta_answers_with_the_summary(run):
    with AnthropicMessagesServer(_claude(knows_updates=False)) as server:
        run(server, show_reasoning=False)
        asked = [r["body"]["thinking"]["display"] for r in server.main_requests()]
        assert asked == ["updates", "summarized", "summarized"]  # refused once, then not asked again on this route


def test_text_that_introduces_no_call_is_not_a_note():
    """A reply cut short can end on a thinking block whose text is the API's own filler."""
    from agent.transports.anthropic import AnthropicTransport

    def notes(**mark):
        reply = SimpleNamespace(stop_reason="max_tokens", **mark, content=[
            SimpleNamespace(type="thinking", thinking=NOTE, signature="a"),
            SimpleNamespace(type="tool_use", id="toolu_1", name="todo_list", input={}),
            SimpleNamespace(type="thinking", signature="b",
                            thinking="This part of the response was interrupted before it finished.")])
        return AnthropicTransport().normalize_response(reply).progress_updates

    assert notes(_thinking_is_progress=True) == [NOTE]
    assert notes() is None  # a request for the reasoning summary

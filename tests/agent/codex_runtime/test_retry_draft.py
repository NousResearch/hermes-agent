"""Regression coverage for replacing partial Codex Responses drafts on retry."""

from types import SimpleNamespace

import httpx
import pytest

from tests.agent.test_run_agent_codex_responses import (
    _build_agent,
    _codex_message_response,
    _LazyCreateStream,
)


@pytest.mark.parametrize("failed_attempts", [0, 1, 2])
def test_codex_transport_retry_discards_only_the_streamed_draft(monkeypatch, failed_attempts):
    """Run the real conversation retry loop over one or two interrupted Responses streams."""
    agent = _build_agent(monkeypatch)
    shown = []
    attempts = []
    agent.stream_delta_callback = shown.append
    agent.stream_draft_reset_callback = lambda: shown.append("reset")

    def create(**kwargs):
        attempts.append(kwargs["stream"])
        attempt = len(attempts)

        def events():
            if attempt <= failed_attempts:
                yield SimpleNamespace(type="response.output_text.delta",
                                      delta=f"Shared opening. Abandoned draft {attempt}.")
                raise httpx.RemoteProtocolError("peer closed connection without sending complete message body")
            yield SimpleNamespace(type="response.output_text.delta", delta="Shared opening.")
            yield SimpleNamespace(type="response.output_text.delta", delta=" Fresh ending.")
            yield SimpleNamespace(type="response.completed", response=_codex_message_response(
                "Shared opening. Fresh ending."))

        return _LazyCreateStream(events)

    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    monkeypatch.setattr(agent, "_interruptible_api_call", lambda kwargs: agent._run_codex_stream(kwargs, client=client))

    result = agent.run_conversation("Write a short paragraph.")

    prefix = []
    for attempt in range(1, failed_attempts + 1):
        prefix.extend([f"Shared opening. Abandoned draft {attempt}.", "reset"])
    assert attempts == [True] * (failed_attempts + 1)
    assert shown == [*prefix, "Shared opening.", " Fresh ending."]
    assert result["completed"]
    assert result["final_response"] == "Shared opening. Fresh ending."
    assert not any("Abandoned draft" in str(message.get("content")) for message in result["messages"])

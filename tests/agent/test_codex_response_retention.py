"""Regression for #179185: response-level cache retention survives the Codex SSE assembler."""

from agent.codex_runtime import _consume_codex_event_stream
from agent.prompt_cache_clock import response_reported_retention


def test_completed_responses_retention_is_preserved_as_display_metadata():
    response = _consume_codex_event_stream(
        [{"type": "response.completed", "response": {
            "status": "completed", "prompt_cache_retention": "24h",
        }}],
        model="gpt-6.3-astra",
    )

    assert response_reported_retention(response) == "24h"

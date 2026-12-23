"""Final send checks for a gateway turn that left hygiene in the background."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.compression_lock_attestation import deferred_session
from agent.turn_api_request import deferred_request_fits
from tests.agent.test_413_compression import _mock_response, _new_test_agent


def test_fresh_fit_after_tools_and_route_change():
    agent = SimpleNamespace(context_compressor=SimpleNamespace(context_length=1000))
    payload = {"messages": [{"role": "user", "content": "small question"}], "max_tokens": 100}
    assert deferred_request_fits(agent, payload, 900)
    assert not deferred_request_fits(agent, payload, 901)
    assert not deferred_request_fits(agent, dict(payload, tools=[{"description": "x" * 5000}]), 20)
    agent.context_compressor.context_length = 500
    assert not deferred_request_fits(agent, payload, 420)
    agent.context_compressor.context_length = None
    assert not deferred_request_fits(agent, payload, 20)


@pytest.mark.parametrize("fits", [False, True])
def test_guarded_turn_defers_before_provider_when_output_no_longer_fits(fits):
    agent = _new_test_agent()
    agent.session_id = "test-deferred"
    agent.context_compressor.context_length = 100000
    agent.context_compressor.threshold_tokens = 85000
    agent.max_tokens = 200 if fits else 100000
    create = agent.client.chat.completions.create
    create.return_value = _mock_response(content="ok", finish_reason="stop")
    token = deferred_session.set(agent.session_id)
    try:
        with (
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("hello")
        if fits:
            create.assert_called_once()
            assert result["completed"]
        else:
            create.assert_not_called()
            assert result["compression_deferred"] and not result["failed"]
    finally:
        deferred_session.reset(token)

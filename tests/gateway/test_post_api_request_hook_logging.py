"""post_api_request hook dispatch failures must be observable (#178312).

``_fire_post_api_request_hook`` is a fail-open boundary: nothing it does may ever
raise into the turn. But "fail-open" must not mean "fail-silent" -- when payload
construction (``_api_response_payload_for_hook`` / ``_usage_summary_for_api_request_hook``
/ ``_moa_reference_metrics_for_hook``), the ``has_hook`` gate, or plugin discovery
raises, the hook never runs and the only observable symptom is missing spans in the
plugin's own sink. Call-level probe: a raising payload builder must surface as a
WARNING on the module logger with the traceback attached, and the turn must survive.
"""

import logging
from types import SimpleNamespace

import pytest

from agent.turn_response_intake import _fire_post_api_request_hook


def _agent(raising: bool) -> SimpleNamespace:
    agent = SimpleNamespace(
        session_id="s1", platform="test", model="m", provider="p", base_url="",
        api_mode="", _last_api_first_chunk_at=None, context_compressor=None,
        assistant_message=SimpleNamespace(content="x", tool_calls=[]),
    )
    if raising:
        def _boom(*_a, **_k):
            raise RuntimeError("payload builder exploded")
        agent._api_response_payload_for_hook = _boom
    else:
        agent._api_response_payload_for_hook = lambda *a, **k: {"ok": True}
    agent._usage_summary_for_api_request_hook = lambda *a, **k: {"tokens": 1}
    return agent


def _call(agent) -> None:
    _fire_post_api_request_hook(
        agent, SimpleNamespace(model="m"), agent.assistant_message, "stop",
        api_messages=[{"role": "user", "content": "hi"}],
        api_call_count=1, api_duration=1.0, api_start_time=0.0,
        api_request_id="req1", effective_task_id="t1", turn_id="turn1",
    )


@pytest.fixture(autouse=True)
def _hook_present(monkeypatch):
    from hermes_cli import lifecycle
    monkeypatch.setattr(lifecycle, "has_hook", lambda _name: True)
    monkeypatch.setattr(lifecycle, "invoke_hook", lambda *_a, **_k: None)


def test_raising_payload_builder_logs_warning_and_does_not_raise(caplog):
    with caplog.at_level(logging.WARNING, logger="agent.turn_response_intake"):
        _call(_agent(raising=True))  # must not raise
    assert any(
        r.levelno == logging.WARNING and "post_api_request hook dispatch failed" in r.message
        and r.exc_info
        for r in caplog.records
    ), [r.getMessage() for r in caplog.records]


def test_healthy_dispatch_is_quiet(caplog):
    with caplog.at_level(logging.WARNING, logger="agent.turn_response_intake"):
        _call(_agent(raising=False))
    assert not [r for r in caplog.records if "post_api_request hook dispatch" in r.message]

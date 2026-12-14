"""Regression coverage for request terminal recovery and observer concurrency."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import pytest

from agent import turn_response_intake
from agent.usage_observer import observe_aux_stream
from hermes_cli import lifecycle
from hermes_cli.plugins import PluginManager


def test_terminal_can_be_delivered_after_payload_preparation_fails(monkeypatch):
    seen = []
    agent = SimpleNamespace(
        api_mode="test",
        base_url="",
        model="test",
        platform="cli",
        provider="test",
        session_id="session",
        _api_response_payload_for_hook=lambda *_args, **_kwargs: {},
        _usage_summary_for_api_request_hook=lambda _response: None,
    )
    response = SimpleNamespace(model="test")
    message = SimpleNamespace(content="valid", tool_calls=[])

    def reject_incomplete_message(_agent, _response):
        raise ValueError("incomplete provider response")

    monkeypatch.setattr(turn_response_intake, "normalize_response_for_agent", reject_incomplete_message)
    monkeypatch.setattr(lifecycle, "has_hook", lambda name: name == "post_api_request")
    monkeypatch.setattr(lifecycle, "invoke_hook", lambda name, **data: seen.append((name, data["api_request_id"])))

    def fire(assistant_message):
        turn_response_intake._fire_post_api_request_hook(
            agent, response, assistant_message, "length", api_messages=[], api_call_count=1,
            api_duration=0.25, api_start_time=1.0, api_request_id="request-1",
            effective_task_id="task", turn_id="turn",
        )

    fire(None)
    fire(message)
    fire(message)

    assert seen == [("post_api_request", "request-1")]


@pytest.mark.parametrize("turn", [{}, {"turn_id": "shared-turn"}])
@pytest.mark.parametrize("hook", ["http_attempt_start", "http_attempt_headers", "http_attempt_end"])
def test_concurrent_attempt_hooks_deliver_distinct_attempt_ids(monkeypatch, hook, turn):
    monkeypatch.setattr("hermes_cli.plugins._resolve_hook_callback_timeout", lambda: 8.0)
    manager = PluginManager()
    started, release = Event(), Event()
    seen = []

    def record(http_attempt_id, **_payload):
        seen.append(http_attempt_id)
        if http_attempt_id == "first":
            started.set()
            assert release.wait(5)

    manager._hooks[hook] = [record]
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(manager.invoke_hook, hook, http_attempt_id="first", **turn)
        try:
            assert started.wait(3)
            manager.invoke_hook(hook, http_attempt_id="second", **turn)
        finally:
            release.set()
        pending.result(timeout=3)

    assert seen == ["first", "second"]


def test_concurrent_auxiliary_streams_each_deliver_a_terminal_event(monkeypatch):
    monkeypatch.setattr("hermes_cli.plugins._resolve_hook_callback_timeout", lambda: 8.0)
    manager = PluginManager()
    started, release = Event(), Event()
    seen = []

    def record(**payload):
        seen.append(payload)
        if len(seen) == 1:
            started.set()
            assert release.wait(5)

    manager._hooks["auxiliary_stream_end"] = [record]
    metadata = {"api_request_id": "shared-request", "turn_id": "shared-turn"}
    first = observe_aux_stream(iter(["first chunk"]), metadata, manager.invoke_hook)
    second = observe_aux_stream(iter(["second chunk"]), metadata, manager.invoke_hook)
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(list, first)
        try:
            assert started.wait(3)
            assert list(second) == ["second chunk"]
        finally:
            release.set()
        assert pending.result(timeout=3) == ["first chunk"]

    assert [event["stream_outcome"] for event in seen] == ["consumed", "consumed"]
    assert seen[0]["auxiliary_stream_id"] != seen[1]["auxiliary_stream_id"]

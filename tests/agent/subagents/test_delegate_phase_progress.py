"""A fan-out's phase rides every child event, so a client can count one phase across delivery groups."""

import threading
import types

from agent.subagents import spawn


def _parent(events):
    return types.SimpleNamespace(
        session_id="root", _session_db=None, provider="custom", base_url="http://127.0.0.1:9/v1",
        api_key="synthetic-unused-key", model="synthetic-model", api_mode="chat_completions", platform="cli",
        providers_allowed=None, providers_ignored=None, providers_order=None, provider_sort=None,
        _delegate_depth=0, _active_children=[], _active_children_lock=threading.Lock(), _print_fn=None,
        thinking_callback=None, request_overrides={}, reasoning_config=None, prefill_messages=None,
        enabled_toolsets=["file"], disabled_toolsets=[], _delegate_spinner=None,
        tool_progress_callback=lambda event, *a, **kw: events.append((event, kw)),
    )


def test_two_delivery_groups_in_one_phase_share_the_phase_count_from_the_first_event(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    (tmp_path / ".hermes").mkdir()
    monkeypatch.setattr("agent.model_metadata.get_model_context_length", lambda *a, **kw: 128000)
    monkeypatch.setattr("agent.context_compressor.get_model_context_length", lambda *a, **kw: 128000)
    monkeypatch.setattr(spawn, "_run_single_child", lambda task_index, goal, child=None, parent_agent=None, **kw: {
        "task_index": task_index, "status": "completed", "summary": "ok", "error": None, "api_calls": 1,
        "duration_seconds": 1})
    monkeypatch.setattr("agent.subagents.routes._resolve_delegation_credentials", lambda *a, **k: {
        "model": "synthetic-model", "provider": "custom", "base_url": "http://127.0.0.1:9/v1",
        "api_key": "synthetic-unused-key", "api_mode": "chat_completions"})
    events = []
    spawn.delegate_task(tasks=[
        {"goal": "review the parser", "group": "parser", "phase": "Review"},
        {"goal": "review the lexer", "group": "lexer", "phase": "Review"},
        {"goal": "review the printer", "group": "lexer", "phase": "Review"},
        {"goal": "write the release note", "phase": "Publish"},
        {"goal": "unphased chore"},
    ], parent_agent=_parent(events))

    requested = {kw["task_index"]: kw for event, kw in events if event == "subagent.spawn_requested"}
    assert len(requested) == 5
    assert len({kw.get("delegation_id") for kw in requested.values()}) == 1 and requested[0].get("delegation_id")
    assert [(requested[i].get("phase"), requested[i].get("phase_count")) for i in range(5)] == [
        ("Review", 3), ("Review", 3), ("Review", 3), ("Publish", 1), (None, None)]
    # Later lifecycle events keep the same identity.
    for event, kw in events:
        if kw.get("task_index") == 1:
            assert (kw.get("phase"), kw.get("phase_count")) == ("Review", 3), event

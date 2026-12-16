"""A /bg or /btw turn that fails without raising publishes ``error: <copy>``, like a raise does.

A failed turn returns ``{"failed": True, "final_response": <copy>, ...}`` instead of raising, and
the side agents used to publish only the copy, so every client drew a failure as an answer.
"""
import asyncio
import contextlib
import threading
from types import SimpleNamespace

import pytest

from agent import side_question
from gateway import session_tui_side
from gateway.session_contract import SessionRef
from gateway.session_runtime_workers import join_authority_work

COPY = "Anthropic didn't respond in time on any of 3 attempts."
FAILED = {"final_response": COPY, "completed": False, "failed": True, "error": "timeout"}
OK = {"final_response": "all done", "completed": True}


def _authority():
    events, published = [], threading.Event()

    def publish(sid, payload, event_type):
        events.append((event_type, payload))
        published.set()

    live = SimpleNamespace(task=None, event_stream=SimpleNamespace(execution={}, publish=publish))
    authority = SimpleNamespace(sessions={"s": live}, pending_stops={}, adopted={},
                                agent=lambda ref: SimpleNamespace(_session_messages=[{"role": "user", "content": "hi"}]))
    authority.runner = SimpleNamespace(_running_agents={}, session_authority=authority,
                                       _persist_active_agents=lambda: None)
    return authority, events, published


def _stub_scope(monkeypatch, prefix, text):
    monkeypatch.setattr(session_tui_side, "_admit", lambda *_: (None, None, text, f"{prefix}_x"))
    monkeypatch.setattr(session_tui_side, "_side_scope", lambda *_: contextlib.nullcontext())
    monkeypatch.setattr(session_tui_side, "_resolve_runtime", lambda *_: ("m", {}))


async def _published(authority, published):
    assert await asyncio.to_thread(published.wait, 10)
    await join_authority_work(authority, 5)


@pytest.mark.asyncio
@pytest.mark.parametrize("result, text", [(FAILED, f"error: {COPY}"), (OK, "all done")])
async def test_background_turn_publishes_error_only_when_it_failed(monkeypatch, result, text):
    authority, events, published = _authority()
    _stub_scope(monkeypatch, "bg", "do it")
    agent = SimpleNamespace(run_conversation=lambda **_kw: result, close=lambda: None)
    monkeypatch.setattr(session_tui_side, "_side_agent", lambda *_a, **_kw: agent)
    await session_tui_side.background(SimpleNamespace(authority=authority), SessionRef("p", "s"), {})
    await _published(authority, published)
    assert events == [("background.complete", {"task_id": "bg_x", "text": text})]


@pytest.mark.asyncio
@pytest.mark.parametrize("result, text", [(FAILED, f"error: {COPY}"), (OK, "all done")])
async def test_btw_turn_publishes_error_only_when_the_fork_failed(monkeypatch, result, text):
    """The real ``answer_side_question`` runs; only the fork it builds is a stub."""
    authority, events, published = _authority()
    _stub_scope(monkeypatch, "btw", "why?")
    fork = SimpleNamespace(run_conversation=lambda **_kw: result)
    monkeypatch.setattr("agent.background_review.build_cache_parity_fork",
                        lambda *_a, **_kw: (fork, {}, False))
    monkeypatch.setattr("agent.background_review.release_cache_parity_fork", lambda *_a, **_kw: None)
    monkeypatch.setattr(side_question, "_side_question_task_config", dict)
    monkeypatch.setattr(side_question, "_answer_via_oneshot",
                        lambda *_a, **_kw: pytest.fail("a failed fork must not fall back to the one-shot"))
    await session_tui_side.btw(SimpleNamespace(authority=authority), SessionRef("p", "s"), {})
    await _published(authority, published)
    assert events == [("btw.complete", {"task_id": "btw_x", "question": "why?", "text": text})]


def test_failed_fork_raises_and_skips_the_oneshot(monkeypatch):
    fork = SimpleNamespace(run_conversation=lambda **_kw: FAILED)
    monkeypatch.setattr("agent.background_review.build_cache_parity_fork", lambda *_a, **_kw: (fork, {}, False))
    monkeypatch.setattr("agent.background_review.release_cache_parity_fork", lambda *_a, **_kw: None)
    monkeypatch.setattr(side_question, "_side_question_task_config", dict)
    monkeypatch.setattr(side_question, "_answer_via_oneshot",
                        lambda *_a, **_kw: pytest.fail("a failed fork must not fall back to the one-shot"))
    with pytest.raises(side_question.SideQuestionFailed, match="3 attempts"):
        side_question.answer_side_question("why?", [], parent_agent=object())


@pytest.mark.parametrize("method, event, extra", [("prompt.background", "background.complete", {}),
                                                  ("prompt.btw", "btw.complete", {"question": "why?"})])
@pytest.mark.parametrize("result, text", [(FAILED, f"error: {COPY}"), (OK, "all done")])
def test_sidecar_publishes_error_only_when_the_turn_failed(tmp_path, monkeypatch, method, event, extra,
                                                           result, text):
    """The per-TUI sidecar (``tui_gateway.methods_prompt``) reports the same as the shared owner."""
    from tui_gateway import server

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    agent = SimpleNamespace(run_conversation=lambda **_kw: result, close=lambda: None, _session_messages=[])
    monkeypatch.setattr("run_agent.AIAgent", lambda **_kw: agent)
    monkeypatch.setattr(server, "_background_agent_kwargs", lambda _agent, _task_id: {})
    monkeypatch.setattr("agent.background_review.build_cache_parity_fork", lambda *_a, **_kw: (agent, {}, False))
    monkeypatch.setattr("agent.background_review.release_cache_parity_fork", lambda *_a, **_kw: None)
    monkeypatch.setattr(side_question, "_side_question_task_config", dict)
    monkeypatch.setattr(side_question, "_answer_via_oneshot",
                        lambda *_a, **_kw: pytest.fail("a failed fork must not fall back to the one-shot"))
    frames, done = [], threading.Event()

    def write(frame):
        if (frame.get("params") or {}).get("type") == event:
            frames.append(frame["params"])
            done.set()
        return True

    monkeypatch.setattr(server, "write_json", write)
    with server._sessions_lock:
        server._sessions["sid"] = {"agent": agent, "session_key": "key", "profile_home": str(tmp_path),
                                   "cwd": str(tmp_path), "history": []}
    try:
        reply = server._methods[method]("rid", {"session_id": "sid", "text": "why?"})
        assert "error" not in reply, reply
        assert done.wait(30), "side worker never published"
    finally:
        with server._sessions_lock:
            server._sessions.pop("sid", None)
    task = reply["result"]["task_id"]
    assert [frame["payload"] for frame in frames] == [{"task_id": task, **extra, "text": text}]


@pytest.mark.parametrize("result, text", [
    ({"failed": True, "final_response": "", "error": "boom"}, "error: boom"),
    ({"failed": True, "final_response": None, "error": "boom"}, "error: boom"),
    ({"failed": False, "final_response": "fine"}, "fine"),
    ({"final_response": ""}, ""),
    ("plain string", "plain string")])
def test_side_result_text_edges(result, text):
    from tui_gateway.methods_prompt import _side_result_text
    assert _side_result_text(result) == text

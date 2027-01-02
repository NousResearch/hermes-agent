"""The warm-cache fork of a prepared summary (``agent.compaction.modes.warm_fork``), without mocks.

A real ``AIAgent`` takes one turn on a loopback provider that reports cached tokens, so its prompt-cache clock is
the one production records. ``maybe_prepare`` then runs the real background pass. The provider is reached under
hosted hostnames through ``HTTP_PROXY``, because a loopback base URL is a local server, which never forks.

A fork replays the chat (its request carries the chat's tools); the standard summary call carries none.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest

from agent.compaction.assembly import _NO_USER_TASK_SENTINEL
from agent.compaction.context_compressor import COMPRESSED_SUMMARY_HAS_USER_TURN_KEY, COMPRESSED_SUMMARY_METADATA_KEY
from agent.compaction.modes import prepared as pc
from tests.fakes.fake_llm_provider import MODEL_ID, FakeLLMServer, Hang, Text, ToolCall

_HOSTED = "http://llm.example.test/v1"
_LOG_HEADING = "## Detailed Session Log (oldest first)"
_FORK_BODY = "## Goal\nShip the fork-written handoff.\n\n## Completed Actions\n1. Read token_lease.py"
_STANDARD_BODY = "## Goal\nShip the standard handoff.\n\n## Completed Actions\n1. Read token_lease.py"
_PAD = " " + "z" * 1200


def _chat(n: int = 30) -> list[dict[str, Any]]:
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": f"row {i}{_PAD}"} for i in range(n)]


def _call(call_id: str, name: str = "read_file") -> dict[str, Any]:
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": call_id, "type": "function", "function": {"name": name, "arguments": "{}"}}]}


class _Session:
    """One real agent whose prompt cache its own first turn warmed."""

    def __init__(self, llm: FakeLLMServer, base_url: str, provider: str, model: str) -> None:
        from run_agent import AIAgent

        self.llm = llm
        self.agent: Any = AIAgent(
            base_url=base_url, api_key="sk-chat", provider=provider, model=model, quiet_mode=True,
            skip_context_files=True, skip_memory=True, enabled_toolsets=["file"],
        )
        cc = self.agent.context_compressor
        self.state = cc.prepared_compaction
        cc.prepared_compaction = None  # the warming turn prepares nothing
        llm.push(Text("warmed", prompt_tokens=19_500, cached_tokens=15_000))
        assert self.agent.run_conversation("warm the cache")["final_response"] == "warmed"
        self.parent = llm.main_requests()[-1]
        llm.requests.clear()
        cc.prepared_compaction = self.state
        cc.context_length, cc.threshold_tokens, cc.tail_token_budget = 40_960, 20_000, 2_500
        cc.protect_first_n, cc.protect_last_n = 3, 5
        cc.update_from_response({"prompt_tokens": 19_500, "completion_tokens": 50, "total_tokens": 19_550})

    def start(self, rows: list[dict[str, Any]]) -> Any:
        thread = pc.maybe_prepare(self.agent, rows, origin="tool-batch")
        assert thread is not None, "expected a pass to start"
        return thread

    def prepare(self, rows: list[dict[str, Any]]) -> Any:
        """Run one pass to its end; the summary it published, or None."""
        thread = self.start(rows)
        thread.join(30)
        assert not thread.is_alive()
        return self.state._entry

    def forks(self) -> list[dict[str, Any]]:
        return self.llm.main_requests()

    def standard(self) -> list[dict[str, Any]]:
        return self.llm.aux_requests()

    def assert_standard_only(self, entry: Any) -> None:
        assert self.forks() == []
        assert len(self.standard()) == 1
        assert entry is not None and "standard handoff" in entry.summary


@pytest.fixture
def warm(fake_llm: FakeLLMServer, hermes_home: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    sessions: list[_Session] = []
    monkeypatch.setenv("HTTP_PROXY", f"http://127.0.0.1:{fake_llm.port}")
    monkeypatch.setenv("NO_PROXY", "")

    def build(*, base_url: str = _HOSTED, provider: str = "custom", model: str = MODEL_ID,
              compression: dict[str, Any] | None = None) -> _Session:
        hermes_home.point_to_llm(fake_llm, extra_config={
            "model": {"provider": provider, "base_url": base_url, "default": model, "context_length": 128_000},
            "auxiliary": {"transient_retries": 0, "compression": compression or {}},
        })
        fake_llm.set_aux_responder(lambda _record: Text(_STANDARD_BODY))
        sessions.append(_Session(fake_llm, base_url, provider, model))
        fake_llm.push(Text(_FORK_BODY))
        return sessions[-1]

    yield build
    for session in sessions:
        session.agent.close()


def test_the_fork_carries_the_standard_instructions_after_the_chats_own_prefix(warm: Callable[..., _Session]) -> None:
    session = warm(compression={"provider": "auto", "timeout": 120})
    rows = _chat()
    entry = session.prepare(rows)
    assert entry is not None and "fork-written handoff" in entry.summary
    assert session.standard() == []

    [request] = session.forks()
    assert request["tools"] == session.parent["tools"]
    assert request["messages"][0] == session.parent["messages"][0]
    assert [m["content"] for m in request["messages"][1:-1]] == [r["content"] for r in rows[:entry.compress_end]]
    query = request["messages"][-1]["content"]
    for part in (_LOG_HEADING, "## Goal", "## Completed Actions", "NEVER include API keys", "TEMPORAL ANCHORING",
                 "The user's latest message, for its language only",
                 "Do not call any tool"):
        assert part in query, part
    assert entry.telemetry["aux_model"] == MODEL_ID


def test_breakpoint_caches_never_fork(warm: Callable[..., _Session]) -> None:
    session = warm(base_url="http://openrouter.ai/api/v1", provider="openrouter", model="anthropic/claude-sonnet-4.6")
    assert "cache_control" in json.dumps(session.parent["messages"])
    entry = session.prepare(_chat())
    assert session.forks() == []
    assert entry is not None and "standard handoff" in entry.summary


@pytest.mark.parametrize("compression", [
    {"provider": "auto", "base_url": "http://summaries.example.test/v1", "api_key": "sk-other"},
    {"provider": "custom", "base_url": "http://summaries.example.test/v1"},
    {"provider": "auto", "key_env": "SUMMARY_KEY"},
    {"provider": "auto", "api_mode": "codex_responses"},
    {"provider": "auto", "reasoning_effort": "low"},
    {"provider": "auto", "extra_body": {"marker": "summaries"}},
    {"provider": "auto", "fallback_chain": [{"provider": "custom", "model": "other"}]},
], ids=lambda c: "+".join(c))
def test_a_compression_setting_of_its_own_gets_the_standard_call(
    warm: Callable[..., _Session], compression: dict[str, Any],
) -> None:
    session = warm(compression=compression)
    session.prepare(_chat())
    assert session.forks() == []
    if "summaries.example.test" in compression.get("base_url", ""):
        [record] = session.llm.requests
        assert record["path"].startswith("http://summaries.example.test/")


@pytest.mark.parametrize("route", [
    {"base_url": "http://10.0.0.5:8000/v1"},
    {"model": "xai/grok-4"},
    {"base_url": "http://api.x.ai/v1", "model": "grok-4"},
], ids=["private-server", "aggregator-grok", "xai"])
def test_a_route_with_one_slot_per_conversation_never_forks(warm: Callable[..., _Session], route: dict[str, str]) -> None:
    session = warm(**route)
    session.assert_standard_only(session.prepare(_chat()))


def _handoff(session: _Session, body: str, *, has_user_turn: bool) -> dict[str, Any]:
    return {"role": "user", "content": session.agent.context_compressor._with_summary_prefix(body),
            COMPRESSED_SUMMARY_METADATA_KEY: True, COMPRESSED_SUMMARY_HAS_USER_TURN_KEY: has_user_turn}


def _agent_work(n: int) -> list[dict[str, Any]]:
    return [row for i in range(n) for row in (
        _call(f"c{i}"), {"role": "tool", "tool_call_id": f"c{i}", "content": f"result {i}{_PAD}"},
        {"role": "assistant", "content": f"step {i} done"})]


def test_the_fork_updates_the_previous_summary(warm: Callable[..., _Session]) -> None:
    session = warm()
    rows = [_handoff(session, "## Goal\nEarlier handoff: port 9443.", has_user_turn=True),
            {"role": "assistant", "content": "Continuing."}, *_chat()]
    entry = session.prepare(rows)
    assert session.standard() == [] and "fork-written handoff" in entry.summary
    query = session.forks()[0]["messages"][-1]["content"]
    assert "PREVIOUS SUMMARY:\n## Goal\nEarlier handoff: port 9443." in query
    assert "You are updating a context compaction summary" in query


@pytest.mark.parametrize("shape", ["runtime-turns", "after-a-handoff"])
def test_a_session_without_a_user_turn_goes_to_the_standard_call(warm: Callable[..., _Session], shape: str) -> None:
    session = warm()
    body = f"## Historical Task Snapshot\n{_NO_USER_TASK_SENTINEL}\n\n{_STANDARD_BODY}"
    session.llm.set_aux_responder(lambda _record: Text(body))
    if shape == "runtime-turns":
        rows = [{**row, "_verification_stop_synthetic": True} if row["role"] == "user" else row for row in _chat()]
    else:
        rows = [_handoff(session, body, has_user_turn=False), *_agent_work(16)]
    session.assert_standard_only(session.prepare(rows))


def _notice(rows: list[dict[str, Any]]) -> str:
    rows[8] = {"role": "user", "content": f"Nudge from the runtime{_PAD}", "_verification_stop_synthetic": True}
    return "[INTERNAL CONTEXT]: Nudge from the runtime"


def _interrupted(rows: list[dict[str, Any]]) -> str:
    result = json.dumps({"output": "completed stage 1\n[Command interrupted]", "exit_code": 130, "error": None})
    rows[8:8] = [{"role": "user", "content": "migrate"}, _call("c1", "terminal"),
                 {"role": "tool", "tool_call_id": "c1", "content": result}, {"role": "assistant", "content": "Stopped."}]
    return "completed stage 1"


def _blank_echo(rows: list[dict[str, Any]]) -> str:
    rows[9:] = [{"role": "user", "content": " "}, *_agent_work(16)]
    return "row 3"


def _api_content_differs(rows: list[dict[str, Any]]) -> str:
    rows[8] = {"role": "user", "content": f"row 8{_PAD}", "api_content": f"recalled memory note{_PAD}"}
    return "row 8"


def _pruned_clarify(rows: list[dict[str, Any]]) -> str:
    clarify_out = json.dumps({
        "outcome": "cancelled",
        "notice": f"User cancelled the clarify prompt — proceed using your own judgment.{_PAD}",
        "responses": [{"question": "Deploy?", "status": "unanswered", "user_response": None}],
    })
    rows[8:8] = [
        {"role": "user", "content": "ask user"},
        _call("c_clarify", "clarify"),
        {"role": "tool", "tool_call_id": "c_clarify", "name": "clarify", "content": clarify_out},
        {"role": "assistant", "content": "Cancelled."},
    ]
    return "ask user"


@pytest.mark.parametrize("edit", [_notice, _interrupted, _blank_echo, _api_content_differs, _pruned_clarify])
def test_rows_the_replay_would_misread_go_to_the_standard_call(
    warm: Callable[..., _Session], edit: Callable[[list[dict[str, Any]]], str],
) -> None:
    session, rows = warm(), _chat()
    substance = edit(rows)
    session.assert_standard_only(session.prepare(rows))
    assert substance in json.dumps(session.standard()[0]["messages"], ensure_ascii=False)


def test_explicit_compression_provider_without_model_uses_standard_call(
    warm: Callable[..., _Session], hermes_home: Any,
) -> None:
    session = warm()
    (hermes_home / "config.yaml").write_text("auxiliary:\n  compression:\n    provider: custom\n", encoding="utf-8")
    session.assert_standard_only(session.prepare(_chat()))


def test_refusal_and_incomplete_responses_never_present_stop_finish_reason() -> None:
    from types import SimpleNamespace
    from agent.compaction.modes.warm_fork import _is_complete_summary
    from agent.side_question_request import _override_incomplete_or_refusal_finish

    chat_msg = SimpleNamespace(finish_reason="stop", tool_calls=[], provider_data={"refusal": "Policy"})
    _override_incomplete_or_refusal_finish({}, chat_msg)
    assert chat_msg.finish_reason == "refusal" and not _is_complete_summary(chat_msg, _FORK_BODY)

    inc_msg = SimpleNamespace(finish_reason="stop", tool_calls=[], provider_data=None)
    _override_incomplete_or_refusal_finish({"status": "incomplete"}, inc_msg)
    assert inc_msg.finish_reason == "incomplete" and not _is_complete_summary(inc_msg, _FORK_BODY)

    resp_ref_msg = SimpleNamespace(finish_reason="stop", tool_calls=[], provider_data=None)
    _override_incomplete_or_refusal_finish(
        {"status": "completed", "output": [{"content": [{"type": "refusal", "refusal": "No"}]}]}, resp_ref_msg,
    )
    assert resp_ref_msg.finish_reason == "refusal" and not _is_complete_summary(resp_ref_msg, _FORK_BODY)


@pytest.mark.parametrize("reply", [
    Text(_FORK_BODY, finish_reason="length"),
    Text(_FORK_BODY, finish_reason="content_filter"),
    Text("I am not able to help with that request, because it conflicts with my rules."),
    ToolCall("read_file", {"path": "x"}, text=_FORK_BODY),
], ids=["cut-off", "filtered", "refused", "tool-call"])
def test_an_incomplete_reply_costs_one_standard_call_and_is_never_kept(warm: Callable[..., _Session], reply: Any) -> None:
    session = warm()
    session.llm.drop_unconsumed()
    session.llm.push(reply)
    entry = session.prepare(_chat())
    assert (len(session.forks()), len(session.standard())) == (1, 1)
    assert "standard handoff" in entry.summary and "fork-written" not in entry.summary


def test_discarding_the_pass_ends_the_fork_and_starts_no_second_request(warm: Callable[..., _Session]) -> None:
    session = warm()
    session.llm.drop_unconsumed()
    session.llm.push(Hang(seconds=20))
    thread = session.start(_chat())
    session.llm.wait_for_requests(1)
    session.state.discard("new chat", "session_reset")
    thread.join(8)
    assert not thread.is_alive(), "the discarded fork kept running"
    assert session.standard() == [] and session.state._entry is None


def test_fork_text_is_redacted_like_any_summary(warm: Callable[..., _Session]) -> None:
    session = warm()
    session.llm.drop_unconsumed()
    secret = "ghp_" + "a1B2c3D4e5F6" * 3
    session.llm.push(Text(f"{_FORK_BODY}\n2. Used {secret}"))
    entry = session.prepare(_chat())
    assert "fork-written handoff" in entry.summary
    assert secret not in entry.summary and secret not in entry.body

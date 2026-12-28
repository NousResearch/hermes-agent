"""Offline contract only: the archive operation is not a shipped provider."""
import json
from types import SimpleNamespace

import httpx
import pytest

from agent.compaction.turn.provider import PrefixAdapter, ProviderCompaction
from agent.transports.chat_completions import ChatCompletionsTransport


class ArchiveTransport(ChatCompletionsTransport):
    """Synthetic archive API using plain chat messages, no Responses fields."""

    def automatic_compaction(self, agent):
        if agent.base_url.rstrip("/") == "https://archive.invalid/v1":
            return ProviderCompaction(prefix=self.archive)

    def archive(self, agent, system):
        def build(rows, trigger):
            return self.build_kwargs(agent.model, rows)

        def compact(rows, body):
            answer = httpx.post(agent.base_url.rstrip("/") + "/archive", json=body).json()
            rows[-1]["archive"] = answer["archive"]
            return rows

        def discard(rows):
            return [{k: v for k, v in row.items() if k != "archive"} for row in rows]

        return PrefixAdapter(build, compact, lambda rows, body: body["messages"][0]["content"] == "ARCHIVED", discard)

    def build_kwargs(self, model, messages, tools=None, **params):
        for i, row in enumerate(messages):
            if row.get("archive"):
                messages = [{"role": "system", "content": row["archive"]}, *messages[i + 1:]]
                break
        return super().build_kwargs(model, messages, tools, **params)


def test_only_complete_turns_are_candidates():
    from agent.compaction.turn.prefix import _closed_boundaries

    ask = {"role": "user", "content": "inspect"}
    final = {"role": "assistant", "content": "done"}
    steer = {**ask, "display_kind": "steer"}
    calls = {"role": "assistant", "tool_calls": [{"id": "A"}, {"id": "B"}]}
    output = {"role": "tool", "tool_call_id": "A", "content": "ok"}
    assert _closed_boundaries([ask, final, steer, final, ask], 4) == [4]
    assert not _closed_boundaries([ask, calls, output, final, ask], 4)
    assert not _closed_boundaries([ask, calls, output, output, final, ask], 5)
    assert _closed_boundaries([ask, calls, output, {**output, "tool_call_id": "B"}, final, ask], 5) == [5]


@pytest.mark.parametrize("supported,repeat", [(True, False), (False, False), (True, True)])
def test_prefix_only_transport(tmp_path, monkeypatch, supported, repeat):
    from agent import context_compressor
    from run_agent import AIAgent

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    agent = AIAgent(model="archive-test", api_mode="chat_completions", provider="custom",
                    base_url="https://archive.invalid/v1", api_key="test-key", quiet_mode=True,
                    skip_context_files=True, skip_memory=True, enabled_toolsets=[])
    agent.context_compressor.context_length = 128000
    if supported:
        agent._transport_cache = {"chat_completions": ArchiveTransport()}
    events = []
    payloads = []

    def send(client, request, **kwargs):
        body = json.loads(request.content)
        payloads.append(body)
        if request.url.path.endswith("/archive"):
            events.append("archive")
            return httpx.Response(200, request=request, json={"archive": "ARCHIVED"})
        if not events or repeat and events == ["overflow", "archive"]:
            events.append("overflow")
            return httpx.Response(400, request=request, json={"error": {
                "type": "invalid_request_error", "code": "context_length_exceeded",
                "message": "maximum context length exceeded"}})
        events.append("answer")
        event = {"id": "test", "model": agent.model, "created": 1, "object": "chat.completion.chunk",
                 "choices": [{"index": 0, "delta": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}]}
        return httpx.Response(200, request=request, headers={"content-type": "text/event-stream"},
                              content="data: " + json.dumps(event) + "\n\ndata: [DONE]\n\n")

    def summarize(**kwargs):
        events.append("local")
        msg = SimpleNamespace(content="## Completed Actions\nArchived the earlier review. " * 10)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")])

    monkeypatch.setattr(context_compressor, "call_llm", summarize)
    monkeypatch.setattr(httpx.Client, "send", send)
    history = [row for i in range(30) for row in (
        {"role": "user", "content": f"review {i}"},
        {"role": "assistant", "content": f"report {i}" + " abc" * 900},
    )]
    result = agent.run_conversation("NEW_ASK", conversation_history=history)
    expected = ["overflow", "archive" if supported else "local", "answer"]
    if repeat:
        expected[2:2] = ["overflow", "local"]
        assert "ARCHIVED" not in str(payloads[-1])
    assert events == expected, result.get("error")
    assert result["final_response"] == "OK"
    assert "context_management" not in str(payloads) and "compaction_trigger" not in str(payloads)
    assert str(payloads[-1]).count("NEW_ASK") == 1
    if supported:
        assert "NEW_ASK" not in str(payloads[1]) and "report 29" in str(payloads[1])
        assert "ARCHIVED" in str(payloads[2]) and "report 0" not in str(payloads[2])
        if not repeat:
            assert "report 0" in str(result["messages"])


def test_growth_exemption_is_scoped_to_verified_selection():
    from copy import deepcopy
    from dataclasses import replace
    from agent.compaction.turn.prefix import PrefixProof, prefix_aborted, provider_rejection
    from agent.compaction.conversation_compression import _salvage_or_refuse_grown_transcript
    from agent.message_metadata import begin_turn_token, current_turn_token, turn_token_scope

    compressor = SimpleNamespace(_compression_working_attempt_generation=17)
    agent = SimpleNamespace(context_compressor=compressor, session_id="proof", _session_db=True)
    original = [{"role": "assistant", "content": "original"}]
    candidate = [{**original[0], "memo": "archive"}]
    with turn_token_scope():
        begin_turn_token(agent)
        proof = PrefixProof(17, current_turn_token(), candidate, deepcopy(candidate), 200, 50, list)
        attempt = SimpleNamespace(prefix_proof=proof, generation=17)

        def accepted(rows):
            return _salvage_or_refuse_grown_transcript(agent, original, rows, original, attempt=attempt)[0]

        assert accepted(candidate) is candidate
        assert accepted(deepcopy(candidate)) is None
        attempt.prefix_proof = replace(proof, after=200)
        assert accepted(candidate) is None
        attempt.prefix_proof = proof
        with provider_rejection(SimpleNamespace(code="context_length_exceeded")):
            compressor._compression_working_attempt_generation = 18
            assert accepted(candidate) is None
            assert prefix_aborted()
        assert not prefix_aborted()  # no cancellation leaking into another rejection
        compressor._compression_working_attempt_generation = 17
        candidate[0]["memo"] = "unverified"
        assert accepted(candidate) is None
        candidate[0]["memo"] = "archive"
        begin_turn_token(agent)
        assert accepted(candidate) is None


class DurableArchive(ArchiveTransport):
    """Use a persisted field for the fixture's non-secret archive reference."""

    def __init__(self, case):
        super().__init__()
        self.case = case

    def archive(self, agent, system):
        base = super().archive(agent, system)

        def compact(rows, body):
            rows = base.compact(rows, body)
            # The memo grows the in-memory estimate. Only the route-private
            # native assistant sidecar survives a SQLite round trip.
            rows[-1]["memo"] = rows[-1].pop("archive")
            rows[-1]["reasoning_details"] = [{"type": "archive.native_assistant", "archive_ref": rows[-1]["memo"]}]
            return rows

        def discard(rows):
            return [{k: v for k, v in row.items() if k not in ("reasoning_details", "memo")} for row in rows]

        return PrefixAdapter(base.build, compact, base.verifies, discard)

    def build_kwargs(self, model, messages, tools=None, **params):
        for i, row in enumerate(messages):
            if ref := next((d["archive_ref"] for d in row.get("reasoning_details") or []
                            if d.get("type") == "archive.native_assistant"), None):
                suffix = messages[i + 1:]
                if self.case == "no_gain" or (self.case == "late_growth" and params):
                    # The late case fits but only the dry run was smaller.
                    suffix = [{k: v for k, v in m.items() if k != "memo"} for m in messages]
                messages = [{"role": "system", "content": ref}, *suffix]
                break
        return super().build_kwargs(model, messages, tools, **params)


@pytest.mark.parametrize("case", [
    "memory", "database", "long_db", "again", "no_gain", "rollback", "long_rollback", "late_growth", "long_again",
])
def test_verified_archive_boundary(tmp_path, monkeypatch, case):
    from contextlib import closing, nullcontext
    from agent import context_compressor
    from agent.compaction.persistence import store
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent
    from tests.fixtures.storage_read import conversation
    from tests.fixtures.storage_seed import seed_messages, seed_session

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    scope = profile_scope(home=tmp_path)
    sid = "archive-test"
    long = case == "memory" or case.startswith("long_")
    durable = case not in ("memory", "no_gain")
    successful = case in ("memory", "database", "long_db")
    events, payloads = [], []
    attempts, boundaries = [], []
    original_commit = store.commit_compaction

    def commit(*args, **kwargs):
        attempts.append("ARCHIVED" in str(args[3]))
        if case.endswith("rollback") and len(attempts) == 1:
            raise OSError("first archive write failed")
        return original_commit(*args, **kwargs)

    def send(client, request, **kwargs):
        if request.url.path == "/api/show":
            return httpx.Response(404, request=request, json={})
        payloads.append(json.loads(request.content))
        if request.url.path.endswith("/archive"):
            events.append("archive")
            return httpx.Response(200, request=request, json={"archive": "ARCHIVED"})
        if (not long and not events) or (case.endswith("again") and events and events[-1] == "archive"):
            events.append("overflow")
            return httpx.Response(400, request=request, json={"error": {
                "type": "invalid_request_error", "code": "context_length_exceeded",
                "message": "maximum context length exceeded"}})
        events.append("answer")
        event = {"id": "test", "model": "archive-test", "created": 1, "object": "chat.completion.chunk",
                 "choices": [{"index": 0, "delta": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}]}
        return httpx.Response(200, request=request, headers={"content-type": "text/event-stream"},
                              content="data: " + json.dumps(event) + "\n\ndata: [DONE]\n\n")

    def summarize(**kwargs):
        events.append("local")
        assert "ORIGINAL10" in str(kwargs["messages"]) and "ARCHIVED" not in str(kwargs["messages"])
        msg = SimpleNamespace(content="## Completed Actions\nArchived the earlier review. " * 10)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")])

    if case.endswith("rollback"):
        monkeypatch.setattr(store, "commit_compaction", commit)
    monkeypatch.setattr(context_compressor, "call_llm", summarize)
    monkeypatch.setattr(httpx.Client, "send", send)
    rows = [m for i in range(30) for m in (
        {"role": "user", "content": f"question{i}"},
        {"role": "assistant", "content": f"ORIGINAL{i}" + " abc" * (2180 if long else 640)},
    )]
    if case == "database":
        rows[3]["codex_reasoning_items"] = [{"type": "compaction", "encrypted_content": "foreign",
                                            "_issuer_kind": "codex_backend", "_issuer_model": "other"}]
    expected = ([] if long else ["overflow"]) + ["archive"]
    if case.endswith("again"):
        expected.append("overflow")
    if not successful:
        expected.append("local")
    for turn in range(2 if durable else 1):
        with closing(open_persistence(scope)) if durable else nullcontext() as db:
            if db and turn == 0:
                seed_session(db, sid, "cli", title="Archive fixture")
                seed_messages(db, sid, *rows)
            if db:
                rows = conversation(db, sid)
            if turn:
                assert ("ARCHIVED" in str(rows)) == successful
                assert str(rows).count("NEW_TOPIC") == 1
            agent = AIAgent(persistence=db, session_id=sid, model="archive-test", api_mode="chat_completions",
                            provider="custom", base_url="https://archive.invalid/v1", api_key="test-key", quiet_mode=True,
                            skip_context_files=True, skip_memory=True, enabled_toolsets=[])
            agent.context_compressor.context_length = 64000
            agent._transport_cache = {"chat_completions": DurableArchive(case)}
            if case.endswith("rollback"):
                agent.event_callback = lambda name, data: boundaries.append(name)
            ask = "FOLLOW_UP" if turn else "NEW_TOPIC NEVER_SEND"
            result = agent.run_conversation(ask, conversation_history=rows)
            expected.append("answer")
            assert events == expected, result.get("error")
            assert result["final_response"] == "OK"
            assert str(payloads[-1]).count(ask) == 1
            assert ("ARCHIVED" in str(payloads[-1])) == successful
            if successful:
                assert "ORIGINAL0" not in str(payloads[-1]) and "ORIGINAL0" in str(result["messages"])
            if case.endswith("rollback"):
                assert attempts == [True, False]
                assert boundaries.count("session:compress") == 1  # only the local commit
    assert "NEW_TOPIC" not in str(payloads[events.index("archive")])
    # Match JSON fields, not words such as "memory" in the system prompt.
    wire = json.dumps(payloads)
    for field in ("context_management", "compaction_trigger", "codex_reasoning_items", "_issuer_kind",
                  "encrypted_content", "input_text", "archive_ref", "memo"):
        assert json.dumps(field) not in wire, field

"""A managed worker's request-ledger names never wedge its write journal.

The worker journals each ``usage.main`` and the owner's receipt refuses the whole write over one bad
name (over 512 characters, say), which left that entry pending and refused every later write of the
worker. These drive the real ``record_response_usage`` of an opted-in agent whose store is a
``RuntimeSessionStore`` receipted by a real owner ``state.db``, then append the next transcript row.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from agent import turn_usage
from agent.runtime_session_store import RuntimeSessionStore
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_session

_ROUTE = ("openrouter", "https://openrouter.ai/api/v1", "anthropic/claude-sonnet-4.6")


def _call(call_id: str, tool: str, **arguments) -> dict:
    return {"id": call_id, "type": "function", "function": {"name": tool, "arguments": json.dumps(arguments)}}


def _request(*pairs) -> list[dict]:
    """A request carrying one assistant turn of the given ``(call, tool body)`` pairs."""
    return [{"role": "user", "content": "go"},
            {"role": "assistant", "content": "", "tool_calls": [call for call, _ in pairs]},
            *({"role": "tool", "tool_call_id": call["id"], "content": body} for call, body in pairs)]


_LOADED = json.dumps({"success": True, "name": "research", "content": "skill body"})
_UNSAFE = {
    "skill_name_513": _request((_call("c-1", "skill_view", name="s" * 513), _LOADED)),
    "skill_name_control_char": _request((_call("c-1", "skill_view", name="re\nsearch"), _LOADED)),
    "failed_skill_view": _request((_call("c-1", "skill_view", name="no-such-skill"),
                                   json.dumps({"success": False, "error": "Skill 'no-such-skill' not found."}))),
    "call_id_513": _request((_call("c" * 513, "web_extract", urls=["u"]), "page")),
    "metadata_over_budget": _request(*((_call(f"c-{i}", "t" * 500), "x") for i in range(1500))),
}


@pytest.fixture()
def worker(tmp_path, monkeypatch):
    """An opted-in agent on a managed worker's store, receipted by the owner's real ``state.db``."""
    from run_agent import AIAgent

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("privacy:\n  local_request_attribution: true\n", encoding="utf-8")
    db = open_persistence(profile_scope(home=tmp_path), eager=True)
    seed_session(db, "s1", "cli")
    scope = dict(epoch=db.runtime.begin_epoch(instance_id="fixture"), execution_id="w", session_id="s1", generation=0)
    db.worker_executions.register(**scope, kind="compute", adoption_secret="secret")
    store = RuntimeSessionStore(lambda method, **p: db.worker_executions.persist_operation(**p), scope,
                                tmp_path / "outbox")
    agent = AIAgent(api_key="k", base_url=_ROUTE[1], provider=_ROUTE[0], api_mode="chat_completions", model=_ROUTE[2],
                    session_id="s1", platform="cli", session_db=store, quiet_mode=True, skip_context_files=True,
                    skip_memory=True, save_trajectories=False, enabled_toolsets=["file"])
    agent._session_db_created = True
    try:
        yield agent, store, db
    finally:
        agent.close()
        store.close()
        db.close()


def _respond(agent, request_messages) -> None:
    usage = SimpleNamespace(prompt_tokens=100, completion_tokens=7, total_tokens=107, completion_tokens_details=None,
                            prompt_tokens_details=SimpleNamespace(cached_tokens=0, cache_write_tokens=0))
    turn_usage.record_response_usage(agent, SimpleNamespace(usage=usage, id=None, model=_ROUTE[2]),
                                     messages=request_messages, api_call_count=1, api_duration=0.1,
                                     compression_attempts=0, max_compression_attempts=3,
                                     request_messages=request_messages)


@pytest.mark.parametrize("case", sorted(_UNSAFE))
def test_unsafe_names_are_left_out_and_the_receipt_and_the_next_append_land(worker, case):
    agent, store, db = worker
    _respond(agent, _UNSAFE[case])
    assert store.failure is None and store.journal["pending"] == []
    holder = raw_holder(db)
    (row,) = holder._read_all("SELECT input_tokens, output_tokens FROM request_usage WHERE session_id='s1'")
    assert tuple(row) == (100, 7)  # the counters land with the request row
    spans = holder._read_all("SELECT tool_call_id, tool_name, skill, connector FROM request_result_spans")
    assert all(len(field) <= 512 and field.isprintable() for span in spans for field in tuple(span))
    assert not any(span["skill"] for span in spans)  # neither an unsafe name nor a failed call's argument
    if case == "metadata_over_budget":
        assert 0 < len(spans) < 1500

    store.append_messages_batch("s1", [{"role": "user", "content": "next turn"}])
    assert store.failure is None
    assert [r["content"] for r in holder._read_all("SELECT content FROM messages WHERE session_id='s1'")] == [
        "next turn"]


def test_a_loaded_skill_is_still_named_and_opting_out_still_records_the_request(worker, tmp_path):
    agent, store, db = worker
    _respond(agent, _request((_call("c-1", "skill_view", name="research"), _LOADED)))
    (tmp_path / "config.yaml").write_text("privacy:\n  local_request_attribution: false\n", encoding="utf-8")
    _respond(agent, _request((_call("c-2", "skill_view", name="research"), _LOADED)))
    assert store.failure is None and store.journal["pending"] == []
    holder = raw_holder(db)
    assert [tuple(r) for r in holder._read_all("SELECT tool_call_id, skill FROM request_result_spans")] == [
        ("c-1", "research")]
    assert len(holder._read_all("SELECT 1 FROM request_usage WHERE session_id='s1'")) == 2

"""The workspace-entry read's walk does not grow with turns (spec 036, SC9 close, supervisor's ruling A).

``p1.get.core``, ``sessions.rows``, ``sessions.rows.listed`` and ``sessions.rows.facts`` read a session's newest
workspace entry by a backward seek of ``messages_edits`` over its ``kind = 'prefix'`` entries, stopping at the first
whose ``prefix_cause`` is ``workspace``. The walk is as long as the prefix entries newer than that one. This pins the
fact the read rests on: a steady turn appends no prefix entry; one appears only when a facet really changes (or a
workspace or git write, which ``update_cwd`` and ``publish_git_metadata`` make on a workspace change).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import pytest

from persistence import ProfileScope, SessionId
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence.conversation.usage import BillingRoute, TokenCounts, UsageDelta
from persistence.sqlite_v2 import _registry
from persistence.sqlite_v2._backend import SQLiteV2Backend

SESSION = SessionId("sess-steady")
MODEL = "model-a"
PROMPT = "You are a steady assistant."
TOOLS = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}]
ROUTE = BillingRoute(model=MODEL, billing_provider="provider-a", billing_base_url="https://a.example", billing_mode="chat")
CONTEXT_ROUTE = {"model": MODEL, "provider": "provider-a", "base_url": "https://a.example", "context_length": 200000}
TURNS = 100


@pytest.fixture(autouse=True)
def _clean_registry():
    yield
    _registry.close_all()


@pytest.fixture
def store(tmp_path: Path) -> Iterator[Any]:
    home = tmp_path / "profile"
    home.mkdir()
    backend = SQLiteV2Backend({ProfileScope(profile_dir=home, name="default").hermes_home_key: home / "state.db"})
    try:
        yield backend.open(ProfileScope(profile_dir=home, name="default"))
    finally:
        backend.close()


def _prefix_counts(store: Any) -> tuple[int, int]:
    """(prefix entries of the session, prefix entries newer than its newest workspace entry)."""
    sql = """SELECT COUNT(*), COUNT(*) FILTER (WHERE seq > COALESCE(
                 (SELECT MAX(seq) FROM messages WHERE session_id = ?1 AND kind = 'prefix' AND prefix_cause = 'workspace'), 0))
             FROM messages WHERE session_id = ?1 AND kind = 'prefix'"""
    return tuple(store.holder().write(lambda conn: conn.execute(sql, (SESSION,)).fetchone()))


def _turn(store: Any, n: int) -> None:
    """One steady turn as the agent loop makes it: the prompt and tools pin rewritten unchanged, the user message, an
    assistant tool call, the tool result, the final answer, and one provider response's usage on the same route."""
    store.sessions.update_system_prompt(SESSION, PROMPT)
    store.sessions.update_tool_pin(SESSION, TOOLS)
    call = {"id": f"call-{n}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
    store.messages.append_batch(SESSION, [
        NewMessage("user", f"question {n}"),
        NewMessage("assistant", "", tool_calls=(call,)),
        NewMessage("tool", f"result {n}", tool_call_id=f"call-{n}"),
        NewMessage("assistant", f"answer {n}"),
    ])
    for response in range(2):
        store.usage.queue_usage(SESSION, UsageDelta(
            tokens=TokenCounts(input_tokens=100 + n, output_tokens=20, cache_read_tokens=50), api_call_count=1,
            estimated_cost_usd=0.001, route=ROUTE, source="cli"))
        # each provider response re-anchors the usage meter (agent/usage_anchor.py persist_usage_anchor)
        store.sessions.patch_model_config(SESSION, {"_usage_anchor": _anchor(n, response), "_context_route": CONTEXT_ROUTE})
    assert store.usage.flush_usage()


def _anchor(n: int, response: int) -> dict:
    return {"prompt_tokens": 1000 + 10 * n + response, "output_tokens": 20, "message_count": 4 * n + response}


def test_a_hundred_steady_turns_append_no_prefix_entry(store: Any):
    store.sessions.create(NewSession(session_id=SESSION, source="cli", model=MODEL, cwd="/work/repo",
                                     system_prompt=PROMPT, model_config={"provider": "provider-a"}))
    store.sessions.update_tool_pin(SESSION, TOOLS)
    generation = store.sessions.update_cwd(SESSION, "/work/repo")
    assert store.sessions.publish_git_metadata(SESSION, "/work/repo", generation, "main", "/work/repo")
    _turn(store, 0)                          # the first provider response settles the billing route
    before = _prefix_counts(store)
    for n in range(1, TURNS + 1):
        _turn(store, n)
    after = _prefix_counts(store)
    assert after == before, f"prefix entries (all, newer than the newest workspace entry): {before} -> {after}"
    config = store.sessions.get(SESSION).model_config      # the anchor writes landed (on the runtime row)
    assert (config["_usage_anchor"], config["_context_route"]) == (_anchor(TURNS, 1), CONTEXT_ROUTE)
    # the walk the four reads make is bounded by the entries after the workspace one: here the git entry only
    assert before[1] == 1


def test_a_real_change_appends_one_prefix_entry_each(store: Any):
    """The other side of the pin: a changed prompt, tools pin or model appends exactly one entry each."""
    store.sessions.create(NewSession(session_id=SESSION, source="cli", model=MODEL, system_prompt=PROMPT))
    _turn(store, 0)
    before = _prefix_counts(store)[0]
    store.sessions.update_system_prompt(SESSION, PROMPT + " Changed.")
    store.sessions.update_tool_pin(SESSION, TOOLS + TOOLS)
    store.sessions.update_model(SESSION, "model-b")
    assert _prefix_counts(store)[0] == before + 3

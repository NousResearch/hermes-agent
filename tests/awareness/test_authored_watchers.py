"""Behaviour contracts for watchers Hermes writes for apps with no built-in one.

A spec naming a tool the shared read classification does not clear is refused when it is saved and
before every tick, without reaching the app; an approved spec feeds the same queue, filter and triage
as a built-in watcher; and the watch-setup turn (a scripted model driving the real tools) ends in a
card, saving nothing until the user approves.
"""

from __future__ import annotations

import json
from datetime import timedelta
from types import SimpleNamespace

import pytest

from awareness import pull
from awareness.consent import WatchAccount, watched_accounts
from awareness.queue import list_changes, take_for_triage, transaction
from awareness.triage import triage_batch
from awareness.watch_specs import SpecRefused, WatchSpec, load_spec, save_spec
from hermes_time import now as hermes_now
from tools.connectors.portal.wire import ConnectorTool
from tools.connectors.read_request import ReadRequest

ACCOUNT = WatchAccount.parse("linear")
LIST = "LINEAR_LIST_LINEAR_ISSUES"
CREATE = "LINEAR_CREATE_LINEAR_ISSUE"
SPEC = {"what": "issues assigned to you", "kind": "issue",
        "list": {"tool": LIST, "args": {"updated_after": "{since}", "first": 50}},
        "items": "data.issues.nodes.*",
        "fields": {"id": "id", "time": "updatedAt", "title": "title", "from": "creator.name",
                   "excerpt": "description", "url": "url"},
        "skip_if": {"creator.isMe": True}}


def _tool(slug: str, facet: str) -> ConnectorTool:
    return ConnectorTool.model_validate({"slug": slug, "name": slug, "description": f"{slug} tool", "facet": facet,
                                         "hints": [], "categories": [], "noAuth": False, "deprecated": False})


@pytest.fixture
def linear(monkeypatch):
    """A hosted Linear account: the Portal lists one read tool and one write tool; reads return ``issues``."""
    from tools.connectors.portal import tools_cache

    listing = SimpleNamespace(tools=[_tool(LIST, "read"), _tool(CREATE, "write")])
    monkeypatch.setattr(tools_cache, "read_tools", lambda app, client=None: listing)
    state = {"issues": [], "calls": []}

    def read(request: ReadRequest, *, connect_mcp: bool = False) -> dict:
        state["calls"].append((request.tool, dict(request.arguments)))
        since = request.arguments.get("updated_after")
        nodes = [i for i in state["issues"] if since is None or i["updatedAt"] >= since]
        return {"response": {"data": {"issues": {"nodes": nodes}}}}

    monkeypatch.setattr(pull, "connector_read", read)
    monkeypatch.setattr("tools.connectors.reads.connector_read", read)
    return state


def _issue(n: int, minutes_ago: int, *, mine: bool = False) -> dict:
    return {"id": f"iss{n}", "title": f"Issue {n}", "description": f"Details of issue {n}", "url": f"https://x/{n}",
            "creator": {"name": "Me" if mine else "Dana", "isMe": mine},
            "updatedAt": (hermes_now() - timedelta(minutes=minutes_ago)).isoformat(timespec="seconds")}


def test_a_spec_naming_a_write_tool_is_refused_at_save_and_at_every_tick(linear):
    bad = WatchSpec.parse({**SPEC, "app": "linear", "list": {"tool": CREATE, "args": {}}})
    with pytest.raises(SpecRefused, match="read-only"):
        save_spec(ACCOUNT, bad)
    assert load_spec(ACCOUNT.key) is None
    # Stored anyway (an allowlist that changed since, a hand-edited database): the tick refuses it unread.
    with transaction() as conn:
        conn.execute("INSERT INTO awareness_watch_specs (account, spec, approved_at) VALUES (?, ?, 'x')",
                     (ACCOUNT.key, bad.to_json()))
    with pytest.raises(pull.WatcherBroken, match="read-only") as broken:
        pull.run_watch_tick(ACCOUNT)
    assert broken.value.failure.value == "refused" and linear["calls"] == []


def test_an_approved_spec_feeds_the_same_queue_filter_and_triage(linear, monkeypatch):
    save_spec(ACCOUNT, WatchSpec.parse({**SPEC, "app": "linear"}))
    linear["issues"] = [_issue(1, 3 * 24 * 60), _issue(2, 10)]
    pull.run_watch_tick(ACCOUNT)  # the first tick is a baseline: only the last two hours are new
    assert [c.item_id.split(":")[0] for c in list_changes(None)] == ["iss2"]
    linear["issues"] += [_issue(3, 0), _issue(4, 0, mine=True)]
    pull.run_watch_tick(ACCOUNT)
    assert linear["calls"][-1][1]["updated_after"]  # the second tick asks only for what changed since
    rows = list_changes(None)
    assert sorted(c.item_id.split(":")[0] for c in rows) == ["iss2", "iss3"]  # the user's own issue is dropped
    assert {c.kind for c in rows} == {"issue"} and rows[0].title.startswith("Issue")

    sent: list = []

    def call(task, *, messages, **kwargs):
        sent.append(messages)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content=json.dumps({"digest": {"0": "an issue", "1": "an issue"}})))], usage=None)

    monkeypatch.setattr("agent.auxiliary_client.call_llm", call)
    batch = take_for_triage()
    assert triage_batch(batch).ok and len(batch) == 2
    assert "Details of issue 3" in json.dumps(sent[0])  # the excerpt reaches triage like a mail snippet


def test_an_authored_watcher_that_fails_three_ticks_in_a_row_pauses(linear, monkeypatch):
    from awareness import watch_jobs
    from cron.jobs import get_job
    from tools.connectors.read_request import ConnectorReadError, Failure

    save_spec(ACCOUNT, WatchSpec.parse({**SPEC, "app": "linear"}))
    job, _ = watch_jobs.start_watching(ACCOUNT)
    monkeypatch.setattr(watch_jobs, "resolve_for_tick", lambda account: (account, None))

    def broken(request, *, connect_mcp=False):
        raise ConnectorReadError(Failure.failed, "Linear answered 500")

    monkeypatch.setattr(pull, "connector_read", broken)
    outputs = [watch_jobs.run_watch_job(job, "linear") for _ in range(3)]
    assert [ok for ok, _ in outputs] == [False, False, False]
    assert "paused" not in outputs[1][1] and "Hermes paused this watcher after 3 failed checks" in outputs[2][1]
    assert get_job(job["id"])["state"] == "paused"


def _scripted_turn(steps: list[tuple[str, dict]]):
    """A scripted model: the tool calls it makes, through the real tool dispatch, in order."""
    from tools.calls import handle_function_call

    seen: list[str] = []

    def run(prompt: str, session_id: str) -> dict:
        for name, args in steps:
            seen.append(handle_function_call(name, args, session_id=session_id, task_id=session_id,
                                             enabled_toolsets=["awareness_authoring"]))
        return {"final_response": "I will watch the issues assigned to you.", "estimated_cost_usd": 0.0}

    return run, seen


def test_the_setup_turn_ends_in_a_card_and_saves_only_on_approve(linear):
    import tools.connectors.tool
    from awareness.watch_setup import setup_from_chat

    linear["issues"] = [_issue(1, 5), _issue(2, 50)]
    run, seen = _scripted_turn([("watch_setup_tools", {}), ("watch_setup_read", {"tool": LIST, "arguments": {}}),
                                ("watch_setup_propose", {"spec": {**SPEC, "list": {"tool": CREATE, "args": {}}}}),
                                ("watch_setup_propose", {"spec": SPEC})])
    cards: list = []
    declined = setup_from_chat(ACCOUNT, lambda c: cards.append(c) or False, run_turn=run)
    assert declined["status"] == "declined" and load_spec(ACCOUNT.key) is None and watched_accounts() == []
    assert CREATE not in seen[0] and LIST in seen[0]  # only the tools that pass the read rule are listed
    assert "read-only" in seen[2] and json.loads(seen[3].split("\n\n", 1)[1].rsplit("\n", 1)[0])["found"] == 2
    card = cards[0]
    assert card.title == "Let Hermes watch Linear?"
    assert card.message.startswith("Hermes will check your Linear for issues assigned to you every 5 minutes. "
                                   "It can only read")
    assert LIST in card.message and "- Issue 1 (Dana)" in card.message

    run, _ = _scripted_turn([("watch_setup_propose", {"spec": SPEC})])
    approved = setup_from_chat(ACCOUNT, lambda c: True, run_turn=run)
    assert approved["status"] == "watching" and load_spec(ACCOUNT.key) is not None
    assert [a.key for a in watched_accounts()] == ["linear"]

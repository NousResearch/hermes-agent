"""A plainly paired tool batch skips the ownership rules, and no request byte may show it.

Each pass is compared with itself under ``plain_run_end`` answering "no" everywhere, which is the full rules for
every batch.
"""
import copy

import pytest
from hypothesis import given, settings, strategies as st

from agent import agent_runtime_helpers
from agent.agent_runtime_helpers import sanitize_api_messages
from session_rules import plain_batches, recovery
from session_rules.plain_batches import plain_run_end
from session_rules.recovery import alias_duplicate_occurrence_wire_ids
from session_rules.turns import repair_message_sequence

PASSES = {
    "live repair": lambda rows: repair_message_sequence(None, rows),
    "store repair": lambda rows: repair_message_sequence(None, rows, store_read=True),
    "alias": alias_duplicate_occurrence_wire_ids,
    "sanitize": sanitize_api_messages,
}


def _call(cid, name="terminal", **over):
    return {"id": cid, "call_id": cid, "response_item_id": f"fc_{cid}", "type": "function",
            "function": {"name": name, "arguments": "{}"}, **over}


def _asks(*calls, **over):
    uids = {call["call_id"]: f"uid-{call['call_id']}" for call in calls}
    return {"role": "assistant", "content": "", "tool_calls": list(calls), "_tool_call_uids": uids,
            "_db_persisted": True, **over}


def _result(cid, name="terminal", **over):
    return {"role": "tool", "tool_call_id": cid, "tool_name": name, "_tool_call_uid": f"uid-{cid}", "content": "ok",
            "_db_persisted": True, **over}


def _user(text="go", **over):
    return {"role": "user", "content": text, "_db_persisted": True, **over}


DONE = {"role": "assistant", "content": "done", "_db_persisted": True}
PLAIN = [_user(), _asks(_call("a"), _call("b")), _result("a"), _result("b"), DONE]
IMAGE = [{"type": "text", "text": "see"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}]

HISTORIES = {
    "plain": PLAIN,
    "plain with an image": [_user(IMAGE), *PLAIN[1:], _user(IMAGE)],
    "one id reused by every turn": PLAIN * 3,
    "one id twice in a batch": [_user(), _asks(_call("a"), _call("a", "read_file")), _result("a"), _result("a", "read_file"), DONE],
    "two calls share an alias": [_user(), _asks(_call("a", response_item_id="fc"), _call("b", response_item_id="fc")), _result("a"), _result("b"), DONE],
    "a call named like the other's alias": [_user(), _asks(_call("a", response_item_id="b"), _call("b")), _result("a"), _result("b"), DONE],
    "two composite ids with one alias": [_user(), _asks(_call("a|fc", response_item_id=None), _call("b|fc", response_item_id=None)), _result("a|fc"), _result("b|fc"), DONE],
    "one id with and without a space": [_user(), _asks(_call(" a", response_item_id=None), _call("a", "read_file")), _result(" a"), _result("a", "read_file"), DONE],
    "result of no call": [_user(), _asks(_call("a")), _result("ghost"), DONE],
    "missing result": [_user(), _asks(_call("a"), _call("b")), _result("a"), DONE],
    "interrupted turn": [_user(), _asks(_call("a")), _user("still there?")],
    "undone back to the call": PLAIN[:2],
    "undone between two results": PLAIN[:3],
    "orphan result at a compacted head": PLAIN[2:],
    "duplicate result": [*PLAIN[:4], _result("b"), DONE],
    "late result behind a system row": [*PLAIN[:4], {"role": "system", "content": "note"}, _result("a"), DONE],
    "steer inside the batch": [*PLAIN[:3], _user("wait", display_kind="steer"), _result("b"), DONE],
    "results out of order": [_user(), _asks(_call("a"), _call("b")), _result("b"), _result("a"), DONE],
    "result under the alias": [_user(), _asks(_call("a")), _result("fc_a"), DONE],
    "result under the composite id": [_user(), _asks(_call("a")), _result("a|fc_a"), DONE],
    "result of another occurrence": [_user(), _asks(_call("a")), _result("a", _tool_call_uid="uid-other"), DONE],
    "result of another tool": [_user(), _asks(_call("a")), _result("a", "write_file"), DONE],
    "recovery notice for a result": [_user(), _asks(_call("a")), _result("a", _projected_orphan=True), DONE],
    "fork joins two assistant rows": [_user(), {**DONE, "content": "first"}, *PLAIN[1:]],
    "provider switch leaves a codex interim": [_user(), _asks(_call("a"), finish_reason="incomplete"), *PLAIN[1:]],
    "bridged tool": [_user(), _asks(_call("a", "tool_call", function={"name": "tool_call", "arguments": '{"calls": [{"name": "x_y", "arguments": {}}]}'})), _result("a", "x_y"), DONE],
    "unanswered call then the same id": [_user(), _asks(_call("a")), _user(), *PLAIN[1:]],
}


def _history(rows):
    return [copy.deepcopy(row) for row in rows]  # one dict per row, also where a sample repeats


def _outcome(run, rows, *, full_rules, monkeypatch):
    rows = _history(rows)
    with monkeypatch.context() as patch:
        if full_rules:
            for owner in (plain_batches, recovery, agent_runtime_helpers):
                patch.setattr(owner, "plain_run_end", lambda *_: 0)
        return run(rows), rows


@pytest.mark.parametrize("run", PASSES.values(), ids=PASSES)
@pytest.mark.parametrize("rows", HISTORIES.values(), ids=HISTORIES)
def test_every_pass_answers_as_its_full_rules_do(rows, run, monkeypatch):
    assert _outcome(run, rows, full_rules=False, monkeypatch=monkeypatch) == _outcome(
        run, rows, full_rules=True, monkeypatch=monkeypatch)


_ID = st.sampled_from(["a", "b", "fc_a", "a|fc_a", " a", "", None])
_NAME = st.sampled_from(["terminal", "terminal", "read_file", "todo", "todo_list"])
_CALL = st.builds(lambda cid, alias, name: {**_call("a", name), "id": cid, "call_id": cid, "response_item_id": alias}, _ID, _ID, _NAME)
_ROW = st.one_of(
    st.builds(_result, _ID, _NAME), st.builds(lambda cid: _result(cid, _tool_call_uid=None), _ID),
    st.builds(lambda cid: _result(cid, _projected_orphan=True), _ID),
    st.builds(lambda calls: {**_asks(), "tool_calls": calls, "_tool_call_uids": {"a": "uid-a", "b": ["uid-b", None]}}, st.lists(_CALL, max_size=3)),
    st.sampled_from([_user(), _user(IMAGE), DONE, {"role": "system", "content": "note"}]))


@settings(deadline=None, max_examples=200)
@given(st.lists(st.one_of(_ROW.map(lambda row: [row]), st.just(PLAIN[1:4])), max_size=8))
def test_generated_histories_answer_as_the_full_rules_do(chunks):
    rows = [row for chunk in chunks for row in chunk]
    for run in PASSES.values():
        with pytest.MonkeyPatch.context() as patch:
            assert _outcome(run, rows, full_rules=False, monkeypatch=patch) == _outcome(
                run, rows, full_rules=True, monkeypatch=patch)


def _ownership_runs(monkeypatch, rows):
    from session_rules import tool_result_order

    settled, original = [], recovery._run_ownership
    monkeypatch.setattr(recovery, "_run_ownership", lambda calls, *rest: (settled.append(1) if calls else None) or original(calls, *rest))
    assert not hasattr(tool_result_order, "_run_ownership"), "the order passes look it up in recovery"
    for run in PASSES.values():
        run(_history(rows))
    return len(settled)


def test_the_cost_of_a_long_chat_is_that_of_its_unusual_batches(monkeypatch):
    assert _ownership_runs(monkeypatch, PLAIN * 50) == 0
    odd = HISTORIES["results out of order"]
    alone = _ownership_runs(monkeypatch, odd)
    assert alone and _ownership_runs(monkeypatch, [*PLAIN * 50, *odd]) == alone


@pytest.mark.parametrize("edit", [
    lambda rows: rows[2].update(tool_call_id="b"),
    lambda rows: rows[2].update(_projected_orphan=True),
    lambda rows: rows[2].update(tool_name="write_file"),
    lambda rows: rows[2].update(_tool_call_uid="uid-other"),
    lambda rows: rows[2].update(role="user"),
    lambda rows: rows[1]["tool_calls"][0].update(call_id="b", id="b"),
    lambda rows: rows[1]["tool_calls"][1].update(response_item_id="a"),
    lambda rows: rows[1]["tool_calls"].pop(),
    lambda rows: rows[1]["_tool_call_uids"].update(a="uid-other"),
    lambda rows: rows.pop(3),
    lambda rows: rows.insert(4, _result("a")),
], ids=["result id", "notice", "tool name", "uid", "role", "call id", "alias", "call dropped", "call uid", "result dropped", "result added"])
def test_an_answer_never_outlives_a_change_to_the_rows_it_was_read_from(edit):
    rows = _history(PLAIN)
    assert plain_run_end(rows, 1) == 4
    edit(rows)
    assert plain_run_end(rows, 1) == 0


def test_a_request_parses_each_stored_result_once(monkeypatch):
    from agent.compaction import assembly

    read, original = [], assembly.is_interrupted_tool_result
    monkeypatch.setattr(assembly, "is_interrupted_tool_result", lambda text: read.append(text) or original(text))
    rows = PLAIN * 5
    assert assembly.canonicalize_replay_history(rows, now=0.0) == rows
    assert len(read) == 10


@pytest.mark.parametrize("keeps", [True, False])
def test_a_request_asks_its_route_once_and_treats_every_call_alike(monkeypatch, keeps):
    from agent.reasoning_params import ReasoningParamsMixin
    from agent.turn_context import build_api_messages
    from tests.agent.test_replay_occurrence_uids import _dummy_agent

    asked = []
    monkeypatch.setattr("agent.transports.chat_completions._model_consumes_thought_signature",
                        lambda *a, **k: asked.append(a) or keeps)
    agent = _dummy_agent()
    agent.base_url = "https://example.invalid/v1"
    agent._should_sanitize_tool_calls = lambda: True
    agent._sanitize_tool_calls_for_strict_api = ReasoningParamsMixin._sanitize_tool_calls_for_strict_api
    signed = [_user(), _asks(_call("a", extra_content={"google": {"thought_signature": "s"}})), _result("a"), DONE]
    rows = [*signed * 30, _user("next")]
    built, _ = build_api_messages(agent, rows, current_turn_user_idx=len(rows) - 1, ext_prefetch_cache="",
                                  plugin_user_context="", active_system_prompt="sys")
    calls = [call for row in built for call in row.get("tool_calls") or ()]
    assert len(calls) == 30 and len(asked) == 1
    assert {"extra_content" in call for call in calls} == {keeps}

"""pending_calls: every unanswered tool-call occurrence, paired by durable uid first, legacy id order second."""

import itertools

import pytest

from agent.subagents.effect_occurrences import pending_calls


def _call(cid, name="write_file"):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": "{}"}}


def _asst(*calls, uids=None, uid=None):
    msg = {"role": "assistant", "content": "", "tool_calls": list(calls)}
    if uids is not None:
        msg["_tool_call_uids"] = uids
    if uid:
        msg["message_uid"] = uid
    return msg


def _tool(cid, content="ok", uid=None, disposition=None):
    msg = {"role": "tool", "tool_call_id": cid, "content": content}
    if uid:
        msg["_tool_call_uid"] = uid
    if disposition:
        msg["effect_disposition"] = disposition
    return msg


def _uids(history):
    return [uid for _call_dict, uid in pending_calls(history)]


def test_reused_ids_unknown_outcomes_and_legacy_order():
    a1, a2 = _call("call_x"), _call("call_x")
    # An answered call never hides a later unanswered call that reuses its id.
    assert [c for c, _ in pending_calls([_asst(a1), _tool("call_x"), _asst(a2)])] == [a2]
    # Unknown outcomes (orphan recovery, interrupt marker) never resolve; a later conclusive result does.
    unknown = [_asst(_call("c1")), _tool("c1", "[Orphan recovery: ...]", disposition="unknown")]
    assert _uids(unknown) == ["c1"]
    assert _uids(unknown + [_tool("c1")]) == []
    interrupted = '{"exit_code": 130, "output": "partial\\n[Command interrupted]"}'
    assert _uids([_asst(_call("c2")), _tool("c2", interrupted)]) == ["c2"]
    # Folded turn repeating an id: results fill occurrences in call order; each occurrence keeps its
    # own monotonic suffix so a later call reusing a completed call's id never inherits its identity.
    f1, f2, f3 = _call("dup"), _call("dup"), _call("dup")
    pending = list(pending_calls([_asst(f1, f2, f3), _tool("dup")]))
    assert [c for c, _ in pending] == [f2, f3] and [u for _, u in pending] == ["dup#2", "dup#3"]
    # Legacy provider-ID reuse after an earlier conclusive call gets a distinct occurrence uid,
    # and appending a literal provider ID matching an earlier generated suffix ("x#2") never
    # inherits that earlier identity.
    assert _uids([_asst(a1), _tool("call_x"), _asst(a2)]) == ["call_x#2"]
    assert _uids([_asst(_call("x")), _tool("x"), _asst(_call("x")), _tool("x"), _asst(_call("x#2"))]) == ["x#2#2"]
    # Appending an explicit durable UID matching an earlier legacy generated suffix ("x#2")
    # must neither shift the earlier occurrence nor inherit its identity.
    assert _uids([
        _asst(_call("x")), _tool("x"), _asst(_call("x")), _tool("x"),
        _asst(_call("y"), uids={"y": "x#2"}),
    ]) == ["x#2#2"]
    # Without per-call UIDs, distinct message UIDs still separate occurrences across history truncation.
    assert _uids([_asst(_call("call_1"), uid="msg-a")]) != _uids([_asst(_call("call_1"), uid="msg-b")])
    # A result never pairs across a user turn, and an earlier answered occurrence is never re-opened.
    assert _uids([_asst(_call("c3")), {"role": "user", "content": "hi"}, _tool("c3")]) == ["c3"]


def test_explicit_uids_are_exact_and_win_over_ids():
    c1, c2 = _call("call_x"), _call("call_x")
    history = [
        _asst(c1, uids={"call_x": "u1"}), _asst(c2, uids={"call_x": "u2"}),
        _tool("call_x", uid="u1"),  # legacy matching would give this to the nearest (c2)
    ]
    assert list(pending_calls(history)) == [(c2, "u2")]
    # A uid naming no occurrence resolves nothing (no id fallback).
    assert _uids([_asst(_call("c"), uids={"c": "uA"}), _tool("c", uid="zzz")]) == ["uA"]
    # Per-occurrence list values on a folded row; a call with no id gets a positional anchor.
    folded = _asst(_call("k"), _call("k"), uids={"k": ["k1", "k2"]})
    assert _uids([folded, _tool("k", uid="k2")]) == ["k1"]
    anon = {"type": "function", "function": {"name": "terminal", "arguments": "{}"}}
    assert _uids([_asst(anon, uid="m9")]) == ["anon:m9:0"]
    # A generated disambiguator must not consume another call's real saved identity.
    mixed = _asst(_call("x"), _call("x"), _call("y"), uids={"y": "x#2"})
    assert _uids([mixed]) == ["x", "x#3", "x#2"]


W1, W2, READ = ("remote_submit", '{"ticket": 1}'), ("remote_submit", '{"ticket": 2}'), ("read_file", '{"path": "a"}')
LOST = '{"error": "connection closed", "outcome_uncertain": true}'


def _siblings(calls, replies, name_key=None, uid=None, items=False):
    """One message whose *calls* all have id ``c``, then *replies* as ``(call, content)`` in the order they were stored."""
    entries = [{"id": "c", "type": "function", "function": {"name": name, "arguments": args}} for name, args in calls]
    if items:
        for n, entry in enumerate(entries):
            entry["response_item_id"] = f"fc_{n}"
    rows = [_asst(*entries, uids={"c": uid} if uid else None)]
    for call, content in replies:
        row = _tool(f"c|fc_{calls.index(call)}" if items else "c", content, uid=uid)
        rows.append({**row, name_key: call[0]} if name_key else row)
    return rows


def _pending(history):
    return [(c["function"]["name"], c["function"]["arguments"]) for c, _ in pending_calls(history)]


@pytest.mark.parametrize("name_key", ["tool_name", "name"])
@pytest.mark.parametrize("uid", [None, "u1"], ids=["no uid", "one uid for both"])
@pytest.mark.parametrize("calls", [(W1, READ), (READ, W1)], ids=["write first", "read first"])
@pytest.mark.parametrize("order", [o for n in (1, 2) for o in itertools.permutations((W1, READ), n)],
                         ids=lambda order: " then ".join(name for name, _ in order))
@pytest.mark.parametrize("written", ["ok", LOST], ids=["write done", "write lost"])
def test_a_named_reply_settles_only_the_sibling_it_names(calls, order, written, uid, name_key):
    history = _siblings(calls, [(call, written if call is W1 else "ok") for call in order], name_key, uid)
    settled = {call for call in order if call is READ or written == "ok"}
    assert _pending(history) == [call for call in calls if call not in settled]


@pytest.mark.parametrize("calls", [(W1, W2), (W2, W1), (W1, READ), (READ, W1)],
                         ids=["two writes", "two writes, swapped", "write first", "read first"])
@pytest.mark.parametrize("order", [(0,), (1,), (0, 1), (1, 0)], ids=str)
@pytest.mark.parametrize("lost", [None, 0, 1], ids=["none lost", "first lost", "second lost"])
def test_a_reply_that_different_siblings_could_own_settles_neither_until_all_are_answered(calls, order, lost):
    history = _siblings(calls, [(calls[i], LOST if i == lost else "ok") for i in order])
    all_done = len(order) == 2 and lost is None
    assert _pending(history) == ([] if all_done else list(calls))


@pytest.mark.parametrize("answered", [0, 1])
def test_a_full_composite_id_names_one_sibling(answered):
    calls = (W1, W2)
    assert _pending(_siblings(calls, [(calls[answered], "ok")], items=True)) == [calls[1 - answered]]

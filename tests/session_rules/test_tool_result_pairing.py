"""Two calls of one assistant message can share an id: neither result may be taken for the other call's."""

import itertools
import json
from pathlib import Path

import pytest

from agent.compaction.context_compressor import ContextCompressor
from agent.subagents.effect_fence import uncertain_calls
from persistence.conversation.messages import ConversationRequest, NewMessage, TranscriptView
from persistence_assembly import open_persistence, profile_scope
from session_rules.tool_result_pairing import UNPAIRED, calls_for_rows
from session_rules.turns import repair_message_sequence
from tests.fixtures.storage_seed import seed_session
from tools.results import archive_pruned_originals, write_pruned_original

WRITE, READ = ("remote_submit", '{"ticket": "T-1"}'), ("read_file", '{"path": "a.md"}')
OTHER_WRITE, OTHER_READ = ("remote_submit", '{"ticket": "T-2"}'), ("read_file", '{"path": "b.md"}')
LOST = json.dumps({"error": "connection closed " * 900, "outcome_uncertain": True})
DONE = json.dumps({"result": "step " * 3000})


def _batch(*calls, uids=None, **ids):
    row = {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": name, "arguments": args}} for name, args in calls]}
    for call, item in zip(row["tool_calls"], ids.get("items", ())):
        call["response_item_id"] = item
    return {**row, "_tool_call_uids": {"c1": uids}} if uids else row


def _result(content="ok", call_id="c1", **fields):
    return {"role": "tool", "tool_call_id": call_id, "content": content, **fields}


@pytest.mark.parametrize("batch, result, label", [
    (_batch(WRITE), _result(), WRITE),
    (_batch(WRITE, READ), _result(tool_name="remote_submit"), WRITE),
    (_batch(WRITE, READ), _result(name="read_file"), READ),
    (_batch(WRITE, OTHER_WRITE, uids=["u1", "u2"]), _result(_tool_call_uid="u1"), WRITE),
    (_batch(WRITE, OTHER_WRITE, items=["fc_1", "fc_2"]), _result(call_id="c1|fc_1"), WRITE),
    (_batch(WRITE, WRITE), _result(), WRITE),
    (_batch(READ, OTHER_READ), _result(tool_name="read_file"), ("read_file", "")),
    (_batch(WRITE, READ), _result(), UNPAIRED),
    (_batch(READ, WRITE), _result(), UNPAIRED),
    (_batch(WRITE, OTHER_WRITE), _result(tool_name="read_file"), UNPAIRED),
], ids=["only call", "write by name", "read by name", "by uid", "by item id", "identical calls", "same tool", "write first", "read first",
        "contradicts both"])
def test_a_result_of_calls_sharing_an_id_is_labelled_only_with_what_is_certain(batch, result, label):
    # An earlier and a later message using the id for one call each stay out of it, and keep their own label.
    rows = [_batch(OTHER_READ), _result(), batch, result, _batch(OTHER_WRITE), _result()]
    assert calls_for_rows(rows)[1::2] == [OTHER_READ, label, OTHER_WRITE]


@pytest.mark.parametrize("named", [True, False], ids=["tool named on the row", "row from an older build"])
@pytest.mark.parametrize("calls", [(WRITE, READ), (READ, WRITE)], ids=["write first", "read first"])
@pytest.mark.parametrize("replies", [r for n in (1, 2) for r in itertools.permutations((0, 1), n)], ids=str)
def test_a_lost_write_stays_uncertain_after_shortening_and_restart(tmp_path, monkeypatch, calls, replies, named):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    rows = [{"role": "user", "content": "go"}, _batch(*calls)]
    for call in (calls[i] for i in replies):  # stored as they finished; one may never have arrived
        rows.append(_result(LOST if call is WRITE else DONE, **({"tool_name": call[0]} if named else {})))
    tail = [{"role": "assistant", "content": "a"}, {"role": "user", "content": "b"}, {"role": "assistant", "content": "c"}]
    compressor = ContextCompressor(model="test/model", quiet_mode=True, config_context_length=200_000)
    shortened = compressor._prune_old_tool_results([*rows, *tail], protect_tail_count=3)[0]
    assert all(len(row["content"]) < 400 for row in shortened if row["role"] == "tool")

    with open_persistence(profile_scope(home=tmp_path)) as store:
        for session, history in (("whole", rows), ("shortened", shortened)):
            seed_session(store, session, "cli")
            for row in history:
                store.messages.append(session, NewMessage.from_live(row))
    with open_persistence(profile_scope(home=tmp_path)) as store:
        whole, short = ([m.as_openai_message() for m in store.messages.read_conversation(
            session, ConversationRequest(view=TranscriptView.DISPLAY))] for session in ("whole", "shortened"))

    assert [call[:2] for call in uncertain_calls(short)] == [call[:2] for call in uncertain_calls(whole)]
    dispositions = [row.get("effect_disposition") for row in short if row["role"] == "tool"]
    assert dispositions == ["unknown" if calls[i] is WRITE else None for i in replies]


@pytest.mark.parametrize("fields", [{"tool_name": "remote_submit"}, {}], ids=["tool named on the row", "row from an older build"])
def test_a_result_is_archived_although_a_call_sharing_its_id_read_an_archive_back(tmp_path, monkeypatch, fields):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    earlier = write_pruned_original("earlier output", "s", "terminal", "c0")
    assert earlier is not None
    rows = [_batch(WRITE, ("read_file", json.dumps({"path": earlier[0]}))), _result(DONE, **fields)]

    _, written, _ = archive_pruned_originals(rows, [rows[0], {**rows[1], "content": "[short]"}], "s")

    assert [Path(path).read_text(encoding="utf-8") for path in written] == [DONE]


@pytest.mark.parametrize("fields", [{"tool_name": "remote_submit"}, {}], ids=["tool named on the row", "row from an older build"])
@pytest.mark.parametrize("read_first", [False, True], ids=["write reply first", "read reply first"])
def test_the_replay_repair_folding_two_messages_that_reuse_an_id_keeps_each_result_its_own(
    tmp_path, monkeypatch, fields, read_first,
):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    earlier = write_pruned_original("earlier output", "s", "terminal", "c0")
    assert earlier is not None
    read_back = ("read_file", json.dumps({"path": earlier[0]}))
    replies = [_result(DONE, _tool_call_uid="u1", **fields),
               _result("earlier output", _tool_call_uid="u2", **({"tool_name": "read_file"} if fields else {}))]
    rows = [{"role": "user", "content": "go"}, _batch(WRITE, uids="u1"), _batch(read_back, uids="u2"),
            *(reversed(replies) if read_first else replies)]
    repair_message_sequence(None, rows)
    assert [len(row["tool_calls"]) for row in rows if row["role"] == "assistant"] == [2]
    [at] = [i for i, row in enumerate(rows) if row["content"] == DONE]

    assert calls_for_rows(rows)[at] == WRITE
    shortened = [{**row, "content": "[short]"} if i == at else row for i, row in enumerate(rows)]
    _, written, _ = archive_pruned_originals(rows, shortened, "s")
    assert [Path(path).read_text(encoding="utf-8") for path in written] == [DONE]


def _named(*ids_and_calls):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": cid, "response_item_id": item, "type": "function", "function": {"name": name, "arguments": args}}
        for cid, item, (name, args) in ids_and_calls]}


def test_a_composite_id_is_looked_up_in_one_order_in_every_process():
    """A set of strings iterates in another order per process; forty ids would not all agree by luck."""
    halves = [calls_for_rows([_named((f"c{n}", f"f{n}", WRITE), (f"d{n}", f"g{n}", READ)), _result(call_id=f"c{n}|g{n}")])[1]
              for n in range(40)]
    assert halves == [WRITE] * 40
    whole = [calls_for_rows([_named((f"c{n}|f{n}", None, WRITE)), _named((f"c{n}", None, READ)), _result(call_id=f"c{n}|f{n}")])[2]
             for n in range(40)]
    assert whole == [WRITE] * 40  # the id exactly as stored beats either half


@pytest.mark.parametrize("item", ["a1", "fc_1", "zz_1"], ids=["item sorts first", "item sorts middle", "item sorts last"])
def test_a_composite_id_names_the_newest_call_carrying_a_part_of_it(item):
    """An older read carries both halves of ``toolu_1|<item>``, a newer write only ``toolu_1``: the newer row owns it,
    whichever half sorts first."""
    older, newer = _named(("toolu_1", item, READ)), _named(("toolu_1", None, WRITE))
    for n in range(40):  # a set of strings iterates in another order per process
        assert calls_for_rows([older, newer, _result(call_id=f"toolu_1|{item}")])[2] == WRITE, n
    exact = _named((f"toolu_1|{item}", None, READ))
    assert calls_for_rows([exact, newer, _result(call_id=f"toolu_1|{item}")])[2] == READ  # the id as stored still wins

"""In-place compaction over a turn that was killed before it finished.

A crash between turn start and the reply leaves a durable ``user;user`` pair. The alternation repair
hands the compressor one dict for both rows, so the commit has to account for two originals behind it.
A turn killed later leaves a tool call with no result; the repair drops that row, and it is still
behind the dict before it.
"""

from types import SimpleNamespace

import pytest

from agent.compaction.conversation_compression_archive import MERGED_DURABLE_ROWS, RETIRED_DURABLE_ROWS, UNNAMED_DURABLE_ROWS
from agent.turn_context import build_api_messages
from persistence.conversation.messages import ConversationRequest
from tests.agent import test_in_place_preflight_rewind as _rewind
from tests.agent.test_in_place_preflight_rewind import _replies_displayed, _resume, _turn
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages

session = _rewind.session  # shared fixture


def _call(call_id, name="read_file"):
    return ("assistant", "", {"tool_calls": [
        {"id": call_id, "type": "function", "function": {"name": name, "arguments": "{}"}}]})


_UNANSWERED = ("user", "U12x this prompt never got a reply", {})
_MERGED = "\n\n".join([_UNANSWERED[1], "U13 please continue with the next step"])
_REPEATED = [("user", "U12x continue", {}), ("assistant", "U12x ok", {})] * 2
# rows the killed turn left -> (expected live U12x contents, expected active tool_call assistant rows)
KILLED_TURN_LEFT = {
    "prompt": ([_UNANSWERED], [_MERGED], 0),  # #125564: user;user, the unanswered prompt must not be sent twice
    "tool_call": ([_UNANSWERED, _call("call_killed", "read_file")], [_MERGED], 0),  # #129123: dropped read-only tool row
    "side_effect_call": ([_UNANSWERED, _call("call_killed", "terminal")], [_UNANSWERED[1]], 1),  # preserved UNKNOWN call
    # Identical durable rows on an id-less reload cannot be named: the watermark path, never a re-clone behind U15.
    "repeated": (_REPEATED, [c for _, c, _ in _REPEATED], 0),
    "benign": ([], [], 0),  # plain alternating history: compaction is unchanged
}


@pytest.mark.parametrize("surface", ["cli", "resume", "gateway"])
@pytest.mark.parametrize("left", list(KILLED_TURN_LEFT))
def test_compaction_over_an_unanswered_prompt_keeps_one_copy_of_every_row(session, surface, left):
    db, agent = session
    cli = SimpleNamespace(conversation_history=[])
    for n in range(1, 13):
        _turn(db, agent, cli, surface, n, 5_000)
    rows, expected, expected_tool_calls = KILLED_TURN_LEFT[left]
    for role, content, fields in rows:
        seed_messages(db, "sid", {"role": role, "content": content, **fields})
    if surface == "cli":  # ACP and the classic CLI restore start from the repaired reload
        cli.conversation_history = conversation(db, "sid", ConversationRequest(repair_alternation=True))
    elif surface == "resume":  # --resume and the TUI load the same history with row ids
        cli.conversation_history = _resume(db)[0]
    # The repair's row counts ride on the live dicts for the commit; the request copy never carries them.
    reload = conversation(db, "sid", ConversationRequest(repair_alternation=True))
    request, _ = build_api_messages(
        agent, reload, current_turn_user_idx=len(reload) - 1,
        ext_prefetch_cache="", plugin_user_context="", active_system_prompt="")
    assert not any({MERGED_DURABLE_ROWS, UNNAMED_DURABLE_ROWS, RETIRED_DURABLE_ROWS} & set(m) for m in request)
    _turn(db, agent, cli, surface, 13, 5_000)
    _turn(db, agent, cli, surface, 14, 200_000)  # real usage over the threshold: the next turn compacts first

    _turn(db, agent, cli, surface, 15, 20_000)

    assert getattr(agent, "_last_compaction_in_place", None) is True
    assert {f"A{n}" for n in range(1, 16)} <= _replies_displayed(db)
    live = [m["content"] for m in conversation(db, "sid") if isinstance(m.get("content"), str)]
    # The rows the killed turn left are live exactly once (an unanswered prompt only as the merged carried copy).
    assert [c for c in live if "U12x" in c] == expected
    with raw_holder(db)._read_ctx() as conn:
        recalled = [row["content"] for row in conn.execute(
            "SELECT content FROM messages WHERE session_id = 'sid' AND (active = 1 OR compacted = 1)").fetchall()]
        live_tool_results = conn.execute(
            "SELECT COUNT(*) FROM messages WHERE session_id = 'sid' AND active = 1 AND role = 'tool'").fetchone()[0]
        live_tool_calls = conn.execute(
            "SELECT COUNT(*) FROM messages WHERE session_id = 'sid' AND active = 1 AND tool_calls IS NOT NULL").fetchone()[0]
    carried = live[next(i for i, c in enumerate(live) if "Numbered steps" in c) + 1:]
    assert [recalled.count(content) for content in carried] == [carried.count(content) for content in carried]
    # No turn here persists a tool result; dropped read-only calls leave 0 tool_calls rows while a
    # preserved side-effecting call stays live once with its replay-only UNKNOWN notice never stored.
    assert live_tool_results == 0
    assert live_tool_calls == expected_tool_calls
    assert [c.split(" ")[0] for c in live[-2:]] == ["U15", "A15"]

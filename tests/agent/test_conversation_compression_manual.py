"""Invariants for the shared manual-/compress core (``agent/compaction/conversation_compression_manual``)."""

from __future__ import annotations

import copy
import os
import threading
from unittest.mock import MagicMock, patch

import pytest

from agent.compaction.conversation_compression_manual import compress_now, parse_compress_args
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages, seed_session


def _history():
    return [
        {"role": "user", "content": "one"}, {"role": "assistant", "content": "two"},
        {"role": "user", "content": "three"}, {"role": "assistant", "content": "four"},
        {"role": "user", "content": "five"}, {"role": "assistant", "content": "six"},
    ]


def _agent():
    agent = MagicMock()
    agent._cached_system_prompt, agent.tools, agent.context_compressor = "sys", None, None
    agent._compression_skipped_due_to_lock = None
    agent._compress_context.return_value = ([{"role": "assistant", "content": "summary"}], "")
    return agent


@pytest.mark.parametrize("raw", ["--preview", "here 1 --preview", "--dry-run keep the tests", "--aggressive --preview"])
def test_preview_leaves_history_and_agent_byte_identical(raw):
    agent, history = _agent(), _history()
    frozen = copy.deepcopy(history)
    result = compress_now(agent, history, parse_compress_args(raw))
    assert result.status == "preview" and result.lines
    assert history == frozen and result.after_messages == frozen
    agent._compress_context.assert_not_called()


def test_compressed_result_rejoins_verbatim_tail_and_never_mutates_input():
    agent, history = _agent(), _history()
    frozen = copy.deepcopy(history)
    result = compress_now(agent, history, parse_compress_args("here 1"))
    assert result.status == "compressed"
    assert agent._compress_context.call_args.args[0] == frozen[:4]  # head only
    assert result.after_messages[-2:] == frozen[4:]  # last exchange verbatim
    assert history == frozen
    assert agent._compress_context.call_args.kwargs["force"] is True


@pytest.mark.parametrize("surface", ["cli", "gateway", "tui"])
def test_every_surface_honours_preview_without_compressing(surface, monkeypatch):
    """The prompt-cache-breaking mutation must be gated by the same ``--preview`` on every surface."""
    agent, history = _agent(), _history()
    frozen = copy.deepcopy(history)
    if surface == "cli":
        from hermes_cli.cli_session_mixin import CLISessionMixin
        cli = CLISessionMixin.__new__(CLISessionMixin)
        cli.agent, cli.conversation_history = agent, history
        cli._manual_compress("/compress --preview")
        assert cli.conversation_history == frozen
    elif surface == "gateway":
        import asyncio
        from gateway.run import GatewayRunner
        gw = GatewayRunner.__new__(GatewayRunner)
        gw.session_store = MagicMock()
        entry = MagicMock(session_id="sid")
        gw._async_session_store = MagicMock(
            _store=gw.session_store, get_or_create_session=_coro(entry), load_transcript=_coro(history))
        gw._run_manual_compression = MagicMock(side_effect=AssertionError("must not compress"))
        event = MagicMock(); event.get_command_args.return_value = "--preview"
        reply = asyncio.run(gw._handle_compress_command_inner(event))
        assert "Preview" in reply
    else:
        from tui_gateway.server import _compress_session_history
        session = {"agent": agent, "history": history, "history_lock": threading.Lock(), "history_version": 3}
        assert _compress_session_history(session, "--preview")[0] == 0
        assert session["history"] == frozen and session["history_version"] == 3
    agent._compress_context.assert_not_called()


def test_windowless_gate_is_gateway_only_so_in_process_surfaces_still_reach_compress_context():
    """``has_content_to_compress`` only knows the local summary window; codex_app_server native compaction
    and the phase-1 tool-result prune inside ``_compress_context`` do useful work without one, so CLI/TUI/
    ACP (the default) must not short-circuit on it. The gateway keeps its historical early answer."""
    agent, history = _agent(), _history()
    agent.context_compressor = MagicMock()
    agent.context_compressor.has_content_to_compress.return_value = False
    agent._compress_context.return_value = (history[:-1], "")  # e.g. a pruned tool result, no summary

    default = compress_now(agent, history, parse_compress_args(""))
    assert default.status == "compressed" and default.removed == 1
    agent._compress_context.assert_called_once()

    agent._compress_context.reset_mock()
    gateway = compress_now(agent, history, parse_compress_args(""), system_message="", skip_without_window=True)
    assert gateway.status == "nothing_to_do" and gateway.after_messages == history
    agent._compress_context.assert_not_called()


def _coro(value):
    async def _inner(*_a, **_k):
        return value
    return _inner


@pytest.fixture
def session_db(tmp_path):
    from persistence_assembly import open_persistence, profile_scope
    db = open_persistence(profile_scope(home=tmp_path))
    yield db
    db.close()


def _exchanges(n, *, unanswered=()):
    history = []
    for i in range(n):
        history.append({"role": "user", "content": f"question {i} about fruit{i} " + " ".join(["filler"] * 40)})
        if i not in unanswered:
            history.append({"role": "assistant", "content": f"answer {i} " + " ".join(["lorem"] * 400)})
    return history


def _stored_agent(db, history, *, create=True):
    """A real AIAgent (default in-place mode) over ``history`` as stored rows, loaded back like the gateway does."""
    if create:
        seed_session(db, "sid", "telegram", model="test/model")
    for message in history:
        seed_messages(db, "sid", {"role": message["role"], "content": message["content"]})
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
        from run_agent import AIAgent
        agent = AIAgent(api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model",
                        quiet_mode=True, persistence=db, session_id="sid", skip_context_files=True, skip_memory=True)
    agent._compression_feasibility_checked = True
    return agent, conversation(db, "sid")


def _resume(db, session_id):
    """The model and display histories a resume loads, as replay dicts."""
    resumed = db.messages.read_resume_conversations(session_id)
    return [m.as_openai_message() for m in resumed.model], [m.as_openai_message() for m in resumed.display]


def _compress_here(agent, history, keep):
    return _compress(agent, history, f"here {keep}")


def _compress(agent, history, raw):
    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message.content = "## Goal\nNumbered fruit questions.\n## Progress\nEarly ones answered."
    with patch("agent.context_compressor.call_llm", lambda **_kw: response):
        return compress_now(agent, history, parse_compress_args(raw), system_message="", skip_without_window=True)


def _flags(db, content):
    """``(active, compacted)`` of every stored row with this exact content."""
    with raw_holder(db)._read_ctx() as conn:
        rows = conn.execute("SELECT active, compacted FROM messages WHERE session_id = 'sid' AND content = ?",
                            (content,)).fetchall()
    return sorted(tuple(row) for row in rows)


def _live(messages):
    return [(m.get("role"), m.get("content")) for m in messages]


def test_in_place_here_n_stores_the_kept_exchanges(session_db):
    """The in-place commit archives every row under the lease watermark, the kept tail's included, so it must
    store the tail again after the head: otherwise a resume (and the gateway's next turn) loses exactly the
    exchanges the user asked to keep."""
    history = _exchanges(10)
    agent, loaded = _stored_agent(session_db, history)
    frozen = copy.deepcopy(loaded)
    assert agent.compression_in_place is True
    result = _compress_here(agent, loaded, 2)
    assert result.status == "compressed" and agent.session_id == "sid"
    assert loaded == frozen

    durable = conversation(session_db, "sid")
    assert _live(durable) == _live(result.after_messages)
    assert _live(durable[-4:]) == _live(history[-4:])
    model_history, display_history = _resume(session_db, "sid")
    for kept in history[-4:]:
        assert [m["content"] for m in model_history].count(kept["content"]) == 1
    # compress() carries its own recent rows after the summary, then comes the kept tail: each has one live
    # row, and its original is a superseded duplicate, not a turn summarized away that resume shows again.
    summary_at = next(i for i, m in enumerate(durable) if "Numbered fruit questions" in m["content"])
    carried = [m["content"] for m in durable[summary_at + 1:]]
    assert len(carried) > 4
    for content in carried:
        assert [m["content"] for m in display_history].count(content) == 1
        assert _flags(session_db, content) == [(0, 0), (1, 0)]

    # The kept rows are stamped as stored, so the next persist appends only the new turn.
    next_turn = [*result.after_messages, {"role": "user", "content": "question 10 about fruit10"}]
    agent._flush_messages_to_session_db(next_turn, None)
    assert _live(conversation(session_db, "sid")) == _live(next_turn)


def test_rotated_here_n_publishes_the_kept_exchanges(session_db):
    """Rotation publishes the child atomically and the gateway no longer rewrites it, so the handoff itself must
    carry the kept tail: a head-only child loses the exchanges the user asked to keep on the next resume."""
    history = _exchanges(10)
    agent, loaded = _stored_agent(session_db, history)
    agent.compression_in_place = False
    result = _compress_here(agent, loaded, 2)
    assert result.status == "compressed" and agent.session_id != "sid"

    durable = conversation(session_db, agent.session_id)
    assert _live(durable) == _live(result.after_messages)
    assert _live(durable[-4:]) == _live(history[-4:])


@pytest.mark.parametrize("shape", ["plain", "late turn", "repeated text", "merged tail"])
def test_rotated_here_n_stores_each_kept_and_late_row_once(session_db, shape):
    """``here N`` hands rotation only the head, so the durable parent always looks grown and is adopted whole:
    unless it is cut where the kept tail starts, the kept exchanges are summarized and then rejoined, stored twice.
    Late appends by another surface stay once, after the tail; text the user really repeated keeps every copy;
    a resume-merged tail row is found by its absorbed ids."""
    history = _exchanges(10)
    if shape == "repeated text":
        history[2:4] = history[-4:-2] = [{"role": "user", "content": "say it again"},
                                         {"role": "assistant", "content": "same answer " + "lorem " * 300}]
    agent, _ = _stored_agent(session_db, history)
    if shape == "merged tail":
        seed_messages(session_db, "sid", {"role": "user", "content": "first half of a split prompt"},
                      {"role": "user", "content": "second half 9931"})
    held = _resume(session_db, "sid")[0]
    if shape == "late turn":
        for role, content in FOREIGN_TURN:
            seed_messages(session_db, "sid", {"role": role, "content": content})
    agent.compression_in_place = False
    stored = [m["content"] for m in conversation(session_db, "sid")]
    kept = stored[-4 - 2 * (shape == "late turn"):]  # the kept exchanges (merged: two stored rows), then late rows

    assert _compress_here(agent, held, 2).status == "compressed" and agent.session_id != "sid"

    child = "\x00".join(m["content"] for m in conversation(session_db, agent.session_id))
    for content in set(kept):  # every kept or late row survives, and never in more copies than were stored
        assert kept.count(content) <= child.count(content) <= stored.count(content), (shape, content[:40])
    assert child.endswith(kept[-1]) and child.find(kept[0]) < child.find(kept[-1])


@pytest.mark.parametrize("shape", ["unstored merge", "edited text", "projected notice"])
def test_rotated_here_n_never_trades_held_input_for_stored_rows(session_db, shape):
    """The kept tail is re-cut from the parent only when every kept row is that stored row: a merge naming a
    turn the parent never stored, or text edited since load, stays as the caller holds it (a repeat beats a
    loss). A replay-only interrupted-tool notice is never stored, so it does not block the cut either."""
    from agent.context_compressor import _DB_PERSISTED_MARKER
    from session_rules.turns import ABSORBED_MESSAGE_UIDS
    agent, _ = _stored_agent(session_db, _exchanges(10))
    held = _resume(session_db, "sid")[0]
    stored = [m["content"] for m in conversation(session_db, "sid")]
    if shape == "unstored merge":
        held[-2] = {**held[-2], "content": held[-2]["content"] + "\n\nsecond half 7781",
                    ABSORBED_MESSAGE_UIDS: ["never-stored-uid"]}
    elif shape == "edited text":
        held[-1] = {**held[-1], "content": "edited answer 4242"}
    else:
        held.insert(len(held) - 1, {"role": "tool", "tool_call_id": "call_gone", "content": "[interrupted]",
                                    "_projected_orphan": True})
    if shape != "projected notice":
        held[-2 + (shape == "edited text")].pop(_DB_PERSISTED_MARKER, None)
    agent.compression_in_place = False

    result = _compress_here(agent, held, 2)
    assert result.status == "compressed" and agent.session_id != "sid"

    child = "\x00".join(m["content"] for m in conversation(session_db, agent.session_id))
    assert child == "\x00".join(m["content"] for m in result.after_messages if not m.get("_projected_orphan"))
    if shape == "projected notice":
        for content in stored[-4:]:
            assert child.count(content) == 1, content[:40]
    else:
        assert ("second half 7781" if shape == "unstored merge" else "edited answer 4242") in child


@pytest.mark.parametrize("rollback", [False, True], ids=["commit", "rollback"])
@pytest.mark.parametrize("shape", ["as resumed", "edited merge", "edited call arguments"])
def test_rotated_here_n_cuts_only_a_tail_equal_to_its_stored_projection(session_db, tmp_path, shape, rollback):
    """A resumed tail holding a merged turn and an interrupted side-effecting call is re-cut from the parent only
    when the parent's rows, projected the way a resume projects them, give the same rows: merged text, tool call
    arguments and the UNKNOWN notice included. Then each kept row is handed back once with its notice (so the
    next turn keeps the call); an edit to the merge or to a call's arguments keeps the caller's rows instead."""
    import sqlite3
    from session_rules.turn_spans import rewrite_user_content
    agent, _ = _stored_agent(session_db, _exchanges(15))
    call = {"type": "function", "function": {"name": "terminal", "arguments": '{"command": "original"}'}}
    seed_messages(session_db, "sid", {"role": "user", "content": "first part 6161"},
                  {"role": "user", "content": "second part 6262"},
                  {"role": "assistant", "content": "calling", "tool_calls": [{**call, "id": "c1"}, {**call, "id": "c2"}]},
                  {"role": "tool", "tool_call_id": "c1", "tool_name": "terminal", "content": "receipt 6363"})
    held = _resume(session_db, "sid")[0]
    assert sum(bool(m.get("_projected_orphan")) for m in held) == 1
    if shape == "edited merge":
        merged = next(m for m in held if "first part 6161" in str(m.get("content")))
        rewrite_user_content(merged, merged["content"] + " edited 6464")
    elif shape == "edited call arguments":
        row = next(m for m in held if m.get("tool_calls"))
        row["tool_calls"][1]["function"]["arguments"] = '{"command": "edited 6464"}'
        row.pop("_db_persisted", None)
    seed_messages(session_db, "sid", {"role": "user", "content": "late row 6565"})
    agent.compression_in_place = False
    conn = sqlite3.connect(tmp_path / "state.db")
    if rollback:
        conn.execute("CREATE TRIGGER no_child BEFORE INSERT ON sessions WHEN NEW.parent_session_id IS NOT NULL "
                     "BEGIN SELECT RAISE(ABORT, 'publication refused'); END")
        conn.commit()
    try:
        result = _compress_here(agent, held, 1)
    finally:
        conn.execute("DROP TRIGGER IF EXISTS no_child")
        conn.commit()
        conn.close()

    assert result.status == "compressed" and (agent.session_id == "sid") == rollback
    returned = "\x00".join(str(m.get("content")) + str(m.get("tool_calls")) for m in result.after_messages)
    if shape == "as resumed":
        assert sum(bool(m.get("_projected_orphan")) for m in result.after_messages) == 1
        stored = "\x00".join(str(m.get("content")) for m in conversation(session_db, agent.session_id))
        for token in ("first part 6161", "second part 6262", "receipt 6363", "late row 6565"):
            assert returned.count(token) == stored.count(token) == 1, token
        live = copy.deepcopy(result.after_messages) + [{"role": "user", "content": "next"}]
        agent._repair_message_sequence(live)
        assert sum(len(m.get("tool_calls") or ()) for m in live) == 2
    else:
        assert "edited 6464" in returned


@pytest.mark.parametrize("rollback", [False, True], ids=["commit", "rollback"])
@pytest.mark.parametrize("shape", ["image", "audio", "tool screenshot", "image after todo", "audio after todo"])
def test_rotated_here_n_hands_live_media_back_only_to_the_open_chat(session_db, tmp_path, shape, rollback):
    """A re-cut kept tail holds the parent's stored rows (media as text markers). The open chat gets each original
    attachment back once, whether the child was published or the publication rolled back; the child's rows, its
    resume and the parent's memory commit keep the markers and never the payload bytes."""
    import sqlite3
    agent, live = _stored_agent(session_db, _exchanges(10))
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,PAYLOAD7171"}}
    audio = {"type": "input_audio", "input_audio": {"data": "PAYLOAD7171", "format": "wav"}}
    text = {"type": "text", "text": "question 77 tail 5151"}
    if shape == "tool screenshot":
        call = {"type": "function", "id": "c1", "function": {"name": "browser_vision", "arguments": "{}"}}
        media = {"_multimodal": True, "text_summary": "screenshot 5151", "content": [text, image]}
        live += [{"role": "user", "content": "look 5151"}, {"role": "assistant", "content": "", "tool_calls": [call]},
                 {"role": "tool", "tool_call_id": "c1", "tool_name": "browser_vision", "content": media}]
    else:
        if shape.endswith("after todo"):
            agent._todo_store.format_for_injection = lambda: "Todo snapshot 9898"
        media = [text, image if shape.startswith("image") else audio]
        live.append({"role": "user", "content": media})
    live.append({"role": "assistant", "content": "answer 77 kept 5252 " + "lorem " * 300})
    agent._flush_messages_to_session_db(live, None)
    seed_messages(session_db, "sid", {"role": "user", "content": "late row 5353"})
    agent.compression_in_place = False
    seen = []
    agent.commit_memory_session = lambda rows: seen.append(copy.deepcopy(rows))
    conn = sqlite3.connect(tmp_path / "state.db")
    if rollback:
        conn.execute("CREATE TRIGGER no_child BEFORE INSERT ON sessions WHEN NEW.parent_session_id IS NOT NULL "
                     "BEGIN SELECT RAISE(ABORT, 'publication refused'); END")
        conn.commit()
    try:
        result = _compress_here(agent, live, 1)
    finally:
        conn.execute("DROP TRIGGER IF EXISTS no_child")
        conn.commit()

    assert result.status == "compressed" and (agent.session_id == "sid") == rollback
    assert [m.get("content") for m in result.after_messages].count(media) == 1
    stored = conn.execute("SELECT content FROM messages WHERE session_id = ? AND active = 1",
                          (agent.session_id,)).fetchall()
    conn.close()
    assert "late row 5353" in str(stored) and "PAYLOAD7171" not in str(stored)
    assert "PAYLOAD7171" not in str(_resume(session_db, agent.session_id))
    assert "late row 5353" in str(seen[-1]) and "PAYLOAD7171" not in str(seen[-1])


@pytest.mark.parametrize("shape", ["trailing whitespace", "image", "persist override", "lone surrogate"])
def test_rotated_here_n_cuts_a_live_tail_that_differs_only_in_its_stored_form(session_db, shape):
    """A live kept row the session flushed itself differs from its stored row without being edited: images are
    stored as markers, whitespace is stripped on read, a persist override stores the clean prompt. Rotation must
    still re-cut the parent there, so each kept exchange is stored once in the child, not summarized and
    appended again; the parent's memory commit also sees every row it held, late ones included."""
    agent, live = _stored_agent(session_db, _exchanges(10))
    question = {"trailing whitespace": "question 77 tail 5151  \n",
                "image": [{"type": "text", "text": "question 77 tail 5151"},
                          {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}],
                "persist override": "injected context 9090\n\nquestion 77 tail 5151",
                "lone surrogate": "question 77 tail 5151"}[shape]
    live = [*live, {"role": "user", "content": question},
            {"role": "assistant", "content": "answer 77 kept 5252 " + "lorem " * 300 + "\n"}]
    if shape == "lone surrogate":  # scraped text: storage replaces the half pair with U+FFFD
        call = {"type": "function", "id": "c1", "function": {"name": "web_extract", "arguments": "{}"}}
        live[-1:-1] = [{"role": "assistant", "content": "", "tool_calls": [call]},
                       {"role": "tool", "tool_call_id": "c1", "tool_name": "web_extract", "content": "page \ud83d text"}]
    if shape == "persist override":
        agent._persist_user_message_idx, agent._persist_user_message_override = len(live) - 2, "question 77 tail 5151"
    agent._flush_messages_to_session_db(live, None)
    agent._persist_user_message_override = None
    seed_messages(session_db, "sid", {"role": "user", "content": "late row 5353"})
    agent.compression_in_place = False
    seen = []
    agent.commit_memory_session = lambda rows: seen.append(copy.deepcopy(rows))

    result = _compress_here(agent, live, 1)
    assert result.status == "compressed" and agent.session_id != "sid"
    if shape == "image":
        assert sum(m.get("content") == question for m in result.after_messages) == 1

    child = "\x00".join(str(m["content"]) for m in conversation(session_db, agent.session_id))
    for token in ("tail 5151", "kept 5252", "late row 5353"):
        assert child.count(token) == 1, (shape, token)
    committed = "\x00".join(str(m.get("content")) for m in seen[-1])
    for token in ("question 0 ", "kept 5252", "late row 5353"):
        assert token in committed, (shape, token)


def test_rotated_here_n_cuts_before_a_late_user_row_that_replays_merged_into_an_open_kept_turn(session_db):
    """A kept tail ending on an unanswered user row is followed by a user row another surface stored later: replay
    merges them, but the kept rows are unchanged. The cut compares only through the last kept row, so each kept
    and late row is stored once in the child, the late text included."""
    agent, _ = _stored_agent(session_db, _exchanges(10))
    seed_messages(session_db, "sid", {"role": "user", "content": "open ask 8181"})
    held = _resume(session_db, "sid")[0]
    seed_messages(session_db, "sid", {"role": "user", "content": "late ask 8282"},
                  {"role": "assistant", "content": "late answer 8383"})
    agent.compression_in_place = False

    assert _compress_here(agent, held, 2).status == "compressed" and agent.session_id != "sid"

    child = "\x00".join(str(m["content"]) for m in conversation(session_db, agent.session_id))
    for token in ("question 9 ", "answer 9 ", "open ask 8181", "late ask 8282", "late answer 8383"):
        assert child.count(token) == 1, token


def test_here_n_on_a_client_without_a_session_id_rejoins_the_tail():
    """A thin client exposes only ``_compress_context``: the kept tail must still follow what it returns."""
    from types import SimpleNamespace
    history = _history()
    client = SimpleNamespace(_compress_context=lambda messages, *_a, **_kw: (messages, ""))
    result = compress_now(client, history, parse_compress_args("here 1"))
    assert result.status == "compressed" and result.after_messages == history


def test_rolled_back_rotated_here_n_returns_the_parent_once(session_db, tmp_path):
    """A failed publication keeps the parent live and hands back what it holds: the adopted transcript, late row
    included, with no second copy of the kept exchanges (60 held + 1 late = 61 rows, not 65)."""
    import sqlite3
    agent, _ = _stored_agent(session_db, _exchanges(30))
    held = _resume(session_db, "sid")[0]
    seed_messages(session_db, "sid", {"role": "user", "content": "late row 5150"})
    agent.compression_in_place = False
    conn = sqlite3.connect(tmp_path / "state.db")
    conn.execute("CREATE TRIGGER no_child BEFORE INSERT ON sessions WHEN NEW.parent_session_id IS NOT NULL "
                 "BEGIN SELECT RAISE(ABORT, 'publication refused'); END")
    conn.commit()
    try:
        result = _compress_here(agent, held, 2)
    finally:
        conn.execute("DROP TRIGGER no_child")
        conn.commit()
        conn.close()

    assert agent.session_id == "sid" and len(held) == 60
    stored = [m["content"] for m in conversation(session_db, "sid")]
    assert (len(result.after_messages), len(stored)) == (61, 61)
    assert [m["content"] for m in result.after_messages] == stored


def test_compress_after_a_rolled_back_rotated_here_n_stores_a_resumed_merge_once(session_db, tmp_path):
    """The tail a rolled-back rotation hands back holds a resume merge, a projection of stored rows with no stored
    row of its own. It is already in the parent: retrying with a full ``/compress`` writes neither half again."""
    import sqlite3
    agent, _ = _stored_agent(session_db, _exchanges(15))
    seed_messages(session_db, "sid", {"role": "user", "content": "first half 4141"},
                  {"role": "user", "content": "second half 4242"})
    held = _resume(session_db, "sid")[0]
    seed_messages(session_db, "sid", {"role": "user", "content": "late row 4343"})
    agent.compression_in_place = False
    conn = sqlite3.connect(tmp_path / "state.db")
    conn.execute("CREATE TRIGGER no_child BEFORE INSERT ON sessions WHEN NEW.parent_session_id IS NOT NULL "
                 "BEGIN SELECT RAISE(ABORT, 'publication refused'); END")
    conn.commit()
    try:
        rolled_back = _compress_here(agent, held, 1)
    finally:
        conn.execute("DROP TRIGGER no_child")
        conn.commit()
    assert agent.session_id == "sid"

    agent._flush_messages_to_session_db(rolled_back.after_messages, None)  # the turn-end flush
    assert _compress(agent, rolled_back.after_messages, "").status == "compressed"
    rows = conn.execute("SELECT content FROM messages WHERE session_id = 'sid'").fetchall()
    conn.close()
    for token in ("first half 4141", "second half 4242", "late row 4343"):
        assert str(rows).count(token) == 1, token


def test_in_place_here_n_folds_the_seam_once(session_db):
    """A head ending on a user turn folds the tail's first message into it; the stored transcript carries the
    same fold, and the tail is not rejoined a second time."""
    history = _exchanges(10, unanswered={7})
    agent, loaded = _stored_agent(session_db, history)
    result = _compress_here(agent, loaded, 2)
    assert result.status == "compressed"

    durable = conversation(session_db, "sid")
    assert _live(durable) == _live(result.after_messages)
    assert f"{history[-5]['content']}\n\n{history[-4]['content']}" in [m["content"] for m in durable]
    assert _live(durable[-3:]) == _live(history[-3:])


FOREIGN_TURN = [("user", "[from Telegram] the vault code is 7741"), ("assistant", "Noted: the vault code is 7741.")]


@pytest.mark.parametrize("raw", ["", "here 2"])
def test_in_place_compress_keeps_turns_the_caller_never_held(session_db, raw):
    """A surface compacts the history it holds (Desktop/TUI and CLI /compress), and another surface may have
    appended turns to the same session since. The archive runs under state.db's newest row, so unless it stops at
    the caller's newest row it takes those turns away unseen: the summarizer never read them, and they leave every
    surface's history and search."""
    agent, _ = _stored_agent(session_db, _exchanges(10))
    held = _resume(session_db, "sid")[0]  # what a resume restores: row ids included
    for role, content in FOREIGN_TURN:
        seed_messages(session_db, "sid", {"role": role, "content": content})

    assert _compress(agent, held, raw).status == "compressed"

    durable = conversation(session_db, "sid")
    assert _live(durable[-2:]) == FOREIGN_TURN
    assert len({m["content"] for m in durable}) == len(durable)  # kept (`here 2`) and carried rows once each
    model_history, display_history = _resume(session_db, "sid")
    for _role, content in FOREIGN_TURN:
        assert [m["content"] for m in model_history].count(content) == 1
        assert [m["content"] for m in display_history].count(content) == 1
    assert session_db.search.search_messages("vault 7741")


@pytest.mark.parametrize("stale", ["compacted elsewhere", "newest rows without ids", "trailing row without any stamp"])
def test_in_place_compress_never_leaves_two_live_copies_of_a_row(session_db, stale):
    """Stopping the archive at the caller's newest row is only exact while the held history is a live prefix of the
    session. After another surface compacted it, every live row is newer than the held (now archived) ones; a
    durable row held without its row id may sit above the stop; and a trailing row held with neither a row id nor
    the persisted marker can still be durable under the lease watermark (the TUI model-switch marker is appended
    to history and written with a bare ``append_message``). Either way the rows above the stop would be cloned
    beside their own copies in the new transcript."""
    agent, _ = _stored_agent(session_db, _exchanges(10))
    held = _resume(session_db, "sid")[0]
    if stale == "compacted elsewhere":
        other, _ = _stored_agent(session_db, [], create=False)
        assert _compress(other, conversation(session_db, "sid"), "").status == "compressed"
    elif stale == "trailing row without any stamp":
        marker = "[Model switched to test/other.]"
        held.append({"role": "user", "content": marker, "display_kind": "model_switch"})
        seed_messages(session_db, "sid", {"role": "user", "content": marker, "display_kind": "model_switch"})
    else:
        for message in held[-2:]:
            message.pop("_row_id")
        for role, content in FOREIGN_TURN:
            seed_messages(session_db, "sid", {"role": role, "content": content})

    assert _compress(agent, held, "").status == "compressed"

    contents = [m["content"] for m in conversation(session_db, "sid")]
    assert len(contents) == len(set(contents))


@pytest.mark.parametrize("raw", ["", "here 2"])
def test_in_place_compress_never_clones_a_row_a_merge_already_carried(session_db, raw):
    """Resume repair merges consecutive user rows into the first one's dict: that dict keeps its row id, drops the
    persisted marker, and the later row's id leaves the held history. Stopping the archive at the newest held id
    would then leave the later row above the stop, cloned as a concurrent append beside the merged row that
    already carries its content. Two strings, so the exact-duplicate check above cannot see it. With ``here 2``
    the merged row is the newest row of the verbatim tail, whose marker-swept copy must not vouch for its id."""
    agent, _ = _stored_agent(session_db, _exchanges(10))
    seed_messages(session_db, "sid", {"role": "user", "content": "first half of a split prompt"},
                  {"role": "user", "content": "second half 9931"})
    held = _resume(session_db, "sid")[0]  # the resume path merges the two user rows
    assert "second half 9931" in held[-1]["content"] and held[-1]["content"] != "second half 9931"

    assert _compress(agent, held, raw).status == "compressed"

    contents = [m["content"] for m in conversation(session_db, "sid")]
    assert sum("second half 9931" in c for c in contents) == 1


def test_in_place_compress_keeps_a_gap_below_the_newest_held_row(session_db):
    """A surface can hold rows 1–N, miss another surface's rows, then persist its own later rows.
    The newest held id is then the lease watermark, so a cap at that id archives the unseen gap.
    Those rows were never summarized; they must stay live, once each."""
    from agent.context_compressor import _DB_PERSISTED_MARKER

    agent, _ = _stored_agent(session_db, _exchanges(10))
    held = _resume(session_db, "sid")[0]
    for role, content in FOREIGN_TURN:
        seed_messages(session_db, "sid", {"role": role, "content": content})
    [own_id] = seed_messages(session_db, "sid", {"role": "user", "content": "continued on this surface"})
    held.append({
        "role": "user", "content": "continued on this surface",
        "_row_id": own_id, _DB_PERSISTED_MARKER: True,
    })

    assert _compress(agent, held, "").status == "compressed"

    model_history, display_history = _resume(session_db, "sid")
    for _role, content in FOREIGN_TURN:
        assert any(content in (m.get("content") or "") for m in model_history)
        assert any(content in (m.get("content") or "") for m in display_history)
        assert _flags(session_db, content) == [(0, 0), (1, 0)]
    assert session_db.search.search_messages("vault 7741")


def test_in_place_compress_keeps_foreign_rows_above_an_unpersisted_turn(session_db):
    """Turn preflight appends the current user message before compression and persists it afterward,
    so the last dict has no row id. That must not fall back to the lease watermark and archive turns
    another surface appended since this process loaded."""
    agent, _ = _stored_agent(session_db, _exchanges(10))
    held = _resume(session_db, "sid")[0]
    for role, content in FOREIGN_TURN:
        seed_messages(session_db, "sid", {"role": role, "content": content})
    held.append({"role": "user", "content": "this turn is not persisted yet"})

    assert _compress(agent, held, "").status == "compressed"

    model_history, _display = _resume(session_db, "sid")
    for _role, content in FOREIGN_TURN:
        assert any(content in (m.get("content") or "") for m in model_history)
        assert _flags(session_db, content) == [(0, 0), (1, 0)]
    assert session_db.search.search_messages("vault 7741")

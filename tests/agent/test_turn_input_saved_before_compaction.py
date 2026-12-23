"""Turn-start compaction must not hold the only copy of the input it was started by.

The summary request can take minutes. The input's row used to be written after it, so a process that died
during the call lost what the user typed: neither the transcript nor the next turn's request had it.
"""

import sqlite3
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.message_metadata import MESSAGE_UID
from agent.turn_context import PreflightCompressionTimedOut
from persistence.conversation.messages import ConversationRequest
from tests.fixtures.storage_read import conversation, transcript_rows

IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}


class Killed(BaseException):
    """Stands for the process dying: nothing after the summary request runs."""


def _reply(content, prompt_tokens=5_000):
    message = SimpleNamespace(content=content, tool_calls=None)
    usage = SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=100, total_tokens=prompt_tokens + 100)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="stop")], model="test/model", usage=usage)


@pytest.fixture(params=[True, False], ids=["in_place", "rotate"])
def chat(request, tmp_path, monkeypatch):
    """A chat whose last answer reported usage over the threshold, so its next turn compacts first."""
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr("agent.title_generator.call_llm", lambda **_kw: _reply("Title"))
    db = open_persistence(profile_scope(home=tmp_path))
    with patch("agent.process_bootstrap.OpenAI"):
        agent = AIAgent(api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1", model="test/model",
                        quiet_mode=True, persistence=db, session_id="sid", skip_context_files=True, skip_memory=True)
    agent.client, agent.tool_delay, agent.save_trajectories = MagicMock(), 0, False
    agent.compression_in_place = request.param
    agent.context_compressor.prepared_compaction = None  # the summary is asked for at turn start, not ahead of it

    def turn(text, summary=None, tokens=5_000, **kwargs):
        history = [m for m in conversation(db, agent.session_id, ConversationRequest(repair_alternation=True))]
        agent.client.chat.completions.create.reset_mock()
        agent.client.chat.completions.create.side_effect = [_reply("answer " + "lorem ipsum " * 300, tokens)]
        with patch("agent.context_compressor.call_llm", summary or (lambda **_kw: _reply("## Goal\nSteps."))):
            return agent.run_conversation(text, conversation_history=history, task_id="sid", **kwargs)

    for n in range(14):
        turn(f"step {n}", tokens=200_000 if n == 13 else 5_000)
    yield SimpleNamespace(db=db, agent=agent, turn=turn, path=tmp_path / "state.db")
    db.close()


def _saved(chat, text):
    """Active rows holding ``text`` as an independent process sees them."""
    with sqlite3.connect(f"file:{chat.path}?mode=ro", uri=True) as conn:
        return [r[0] for r in conn.execute(
            "SELECT content FROM messages WHERE active = 1 AND role = 'user' AND content LIKE ?", (f"%{text}%",))]


def test_input_survives_a_process_killed_during_the_summary(chat):
    seen = []

    def die(**_kw):
        seen.append(_saved(chat, "LIVE ASK"))
        raise Killed

    with pytest.raises(Killed):
        chat.turn("[voice] LIVE ASK", die, persist_user_message="LIVE ASK")

    assert seen == [["LIVE ASK"]]
    (row,) = [r for r in transcript_rows(chat.db, "sid") if r["content"] == "LIVE ASK"]
    assert row["api_content"] == "[voice] LIVE ASK"
    # The next turn sends it once, with nothing between it and the new input lost.
    chat.turn("FOLLOW UP")
    sent = str(chat.agent.client.chat.completions.create.call_args.kwargs["messages"])
    assert sent.count("LIVE ASK") == 1 and sent.count("FOLLOW UP") == 1


@pytest.mark.parametrize("content", ["LIVE ASK", [{"type": "text", "text": "LIVE ASK"}, IMAGE]], ids=["text", "image"])
def test_completed_compaction_keeps_one_row_with_the_sent_context(chat, content):
    with patch("hermes_cli.lifecycle.invoke_hook",
               side_effect=lambda name, **_kw: [{"context": "PLUGIN"}] if name == "pre_llm_call" else []):
        result = chat.turn(content)

    sent = chat.agent.client.chat.completions.create.call_args.kwargs["messages"]
    ask = next(m["content"] for m in reversed(sent) if m["role"] == "user")
    assert str(sent).count("LIVE ASK") == 1 and "PLUGIN" in str(ask)
    if isinstance(content, list):  # the fake model has no vision: the live row, not the wire, holds the part
        assert any(IMAGE in m["content"] for m in result["messages"] if isinstance(m["content"], list))
    rows = [r for r in transcript_rows(chat.db, chat.agent.session_id) if "LIVE ASK" in str(r["content"])]
    assert len(rows) == 1
    assert "PLUGIN" in str(rows[0]["api_content"] or rows[0]["content"])


def test_refused_turn_leaves_no_row_and_a_retry_adds_one(chat):
    def refuse(messages, _system, **_kw):
        assert _saved(chat, "LIVE ASK") == ["LIVE ASK"]
        raise PreflightCompressionTimedOut("too large; the provider call was not sent")

    before = [r["id"] for r in transcript_rows(chat.db, "sid")]
    staged = {"role": "user", "content": "LIVE ASK"}
    chat.agent._pending_cli_user_message = staged
    with patch.object(chat.agent, "_compress_context", refuse):
        result = chat.turn("LIVE ASK")
    assert result["turn_exit_reason"] == "context_compression_timeout"
    assert "refused_turn_boundary_row_id" not in result
    assert [r["id"] for r in transcript_rows(chat.db, "sid")] == before
    assert chat.agent._pending_cli_user_message is staged and not staged.get("_db_persisted")

    chat.turn("LIVE ASK")
    assert len(_saved(chat, "LIVE ASK")) == (1 if chat.agent.compression_in_place else 2)  # parent and child


def test_vetoed_prompt_is_never_written_as_typed(chat):
    during_hook = []

    def veto(name, **_kw):
        if name != "pre_llm_call":
            return []
        during_hook.append(_saved(chat, "LIVE ASK"))
        return [{"action": "block", "message": "no"}]

    with patch("hermes_cli.lifecycle.invoke_hook", side_effect=veto):
        chat.turn("LIVE ASK")
    assert during_hook == [[]] and _saved(chat, "LIVE ASK") == []


def test_worker_names_the_refused_row_for_its_owner():
    """A managed worker's store has no row removal, so the owner needs the address."""
    from agent.turn_context import _withdraw_refused_input

    exc = PreflightCompressionTimedOut("x")
    agent = SimpleNamespace(session_id="sid", persistence=None, _session_db=object(), _current_turn_staged={MESSAGE_UID: "u"},
                            _input_saved_for_compaction=("sid", 7))
    _withdraw_refused_input(agent, exc, None)
    assert exc.unsent_row_id == 7


@pytest.mark.parametrize("chat", [True], indirect=True)
def test_owner_drops_only_the_refused_row_of_a_managed_worker(chat):
    import asyncio

    from gateway.session_managed_worker import _finalize_managed_refusal
    from tests.fixtures.storage_seed import seed_messages

    before = [r["id"] for r in transcript_rows(chat.db, "sid")]
    seed_messages(chat.db, "sid", {"role": "user", "content": "LIVE ASK"})
    row_id = transcript_rows(chat.db, "sid")[-1]["id"]
    owner = SimpleNamespace(persistence=chat.db)
    accepted = {"turn_exit_reason": "context_compression_timeout"}
    asyncio.run(_finalize_managed_refusal(owner, "sid", accepted))  # nothing was saved early: nothing to drop
    assert _saved(chat, "LIVE ASK") == ["LIVE ASK"]
    asyncio.run(_finalize_managed_refusal(owner, "sid", {**accepted, "refused_turn_boundary_row_id": row_id}))
    assert [r["id"] for r in transcript_rows(chat.db, "sid")] == before


@pytest.mark.parametrize("fault", ["rejected", "ack_lost", "ack_lost_unreadable"])
def test_failed_first_save_is_never_summarized_unsaved_nor_written_twice(chat, fault):
    """A save that raised may have committed. The turn's context is injected afterwards, so a blind retry no
    longer matches the stored row: the outcome is read back first, and nothing is summarized until it is known."""
    messages = type(chat.db.messages)
    real_append, real_read = messages.append_batch, messages.read_transcript
    faults, unreadable, at_summary = [fault], [fault == "ack_lost_unreadable"], []

    def append(self, session_id, rows, **kw):
        if faults and any("LIVE ASK" in str(r.content) for r in rows):
            if faults.pop() != "rejected":
                real_append(self, session_id, rows, **kw)
            raise sqlite3.OperationalError("disk I/O error")
        return real_append(self, session_id, rows, **kw)

    def read(self, *a, **kw):
        if not faults and unreadable and unreadable.pop():
            raise sqlite3.OperationalError("disk I/O error")
        return real_read(self, *a, **kw)

    def summary(**_kw):
        at_summary.append(len(_saved(chat, "LIVE ASK")))
        return _reply("## Goal\nSteps.")

    with patch.object(messages, "append_batch", append), patch.object(messages, "read_transcript", read), \
            patch("hermes_cli.lifecycle.invoke_hook",
                  side_effect=lambda name, **_kw: [{"context": "PLUGIN"}] if name == "pre_llm_call" else []):
        chat.turn("LIVE ASK", summary)

    assert not faults
    assert at_summary == [1]  # unreadable: turn start skips, and the loop compacts once the row is known
    rows = [r for r in transcript_rows(chat.db, chat.agent.session_id) if r["content"] == "LIVE ASK"]
    assert len(rows) == 1 and "PLUGIN" in rows[0]["api_content"]


@pytest.mark.parametrize("chat", [True], indirect=True)
def test_turn_start_does_not_compact_an_input_that_stays_unsaved(chat):
    messages, real = type(chat.db.messages), type(chat.db.messages).append_batch

    def refuse(self, session_id, rows, **kw):
        if any("LIVE ASK" in str(r.content) for r in rows):
            raise sqlite3.OperationalError("disk I/O error")
        return real(self, session_id, rows, **kw)

    with patch.object(messages, "append_batch", refuse), \
            patch.object(chat.agent, "_compress_context", wraps=chat.agent._compress_context) as compress:
        chat.turn("LIVE ASK")
    assert "turn_start_threshold" not in [c.kwargs["trigger"] for c in compress.call_args_list]


@pytest.mark.parametrize("chat", [True], indirect=True)
def test_refusal_after_a_committed_pass_keeps_the_input_marked_saved(chat):
    """The pass replaced the row, so nothing is withdrawn; unmarking the staged input would let the CLI's
    close-time flush write a second copy."""
    compress = chat.agent._compress_context

    def commit_then_refuse(messages, system, **kw):
        assert compress(messages, system, **kw)[0] is not messages
        raise PreflightCompressionTimedOut("too large; the provider call was not sent")

    staged = {"role": "user", "content": "LIVE ASK"}
    chat.agent._pending_cli_user_message = staged
    with patch.object(chat.agent, "_compress_context", commit_then_refuse):
        chat.turn("LIVE ASK")
    assert _saved(chat, "LIVE ASK") == ["LIVE ASK"]
    chat.agent._flush_messages_to_session_db([staged])
    assert _saved(chat, "LIVE ASK") == ["LIVE ASK"]


@pytest.mark.parametrize("passes", [1, 2, 3])
@pytest.mark.parametrize("arrives", ["during_summary", "before_lease"])
@pytest.mark.parametrize("chat", [False], indirect=True, ids=["rotate"])
def test_delivery_mirrored_during_compaction_reaches_the_live_chat_unsent(chat, monkeypatch, arrives, passes):
    """The early-save mark names a row of the session it was written in. Counted against a later pass's child it
    hid a cron delivery mirrored into the chat meanwhile: neither summarized nor carried, it stayed behind in a
    closed session."""
    from gateway.mirror import mirror_to_session
    from persistence_assembly import open_persistence, profile_scope

    monkeypatch.setenv("HERMES_HOME", str(chat.path.parent))

    agent, compress, summaries, sessions, mirrored = chat.agent, chat.agent._compress_context, [], [], []

    def mirror():
        if not mirrored:
            assert mirror_to_session("telegram", "1", "CRON BRIEF", role="user", session_id=agent.session_id)
            mirrored.append(transcript_rows(chat.db, agent.session_id)[-1]["message_uid"])

    def summary(**kw):
        summaries.append(str(kw["messages"]))
        mirror()
        return _reply("## Goal\nSteps.")

    def one_pass(messages, system, **kw):
        if arrives == "before_lease":
            mirror()
        agent.context_compressor.tail_token_budget = 7_000 - 3_000 * len(sessions)  # each pass has rows left to fold
        out = compress(messages, system, **kw)
        sessions.append(agent.session_id)
        return out

    def tokens(*_a):
        return 1_000 if len(sessions) >= passes else 200_000 - 15_000 * len(sessions)

    with patch.object(agent, "_compress_context", one_pass), \
            patch("agent.turn_context._preflight_request_tokens", tokens):
        chat.turn("LIVE ASK", summary)

    assert len(summaries) == passes
    assert len({"sid", *sessions}) == passes + 1
    fresh = open_persistence(profile_scope(home=chat.path.parent))
    try:
        rows = [r for r in transcript_rows(fresh, agent.session_id) if r["role"] == "user"]
        live = [m["content"] for m in conversation(fresh, agent.session_id, ConversationRequest())]
    finally:
        fresh.close()
    assert [r["message_uid"] for r in rows if "CRON BRIEF" in r["content"]] == mirrored
    assert sum("CRON BRIEF" in str(c) for c in live) == sum("LIVE ASK" in str(c) for c in live) == 1
    # The next turn reads it: no summary and no request of the running turn carries it.
    assert not any("CRON BRIEF" in s for s in summaries)
    assert "CRON BRIEF" not in str(agent.client.chat.completions.create.call_args.kwargs["messages"])


def _mirror_around_the_save(chat, monkeypatch, before, after=()):
    """Mirror deliveries on both sides of the early save: ``before`` once the history is loaded, ``after`` ahead
    of the first pass. Returns the uids written and the replacements for the hook and ``_compress_context``."""
    from gateway.mirror import mirror_to_session

    monkeypatch.setenv("HERMES_HOME", str(chat.path.parent))
    compress, uids = chat.agent._compress_context, []

    def mirror(roles):
        for role in roles:
            assert mirror_to_session("telegram", "1", f"BRIEF {len(uids)}", role=role, session_id=chat.agent.session_id)
            uids.append(transcript_rows(chat.db, chat.agent.session_id)[-1]["message_uid"])

    def hook(name, **_kw):
        if name == "pre_llm_call":
            mirror(before)
        return []

    def one_pass(*args, **kw):
        if len(uids) == len(before):
            mirror(after)
        return compress(*args, **kw)

    return uids, hook, one_pass


@pytest.mark.parametrize("passes", [1, 2, 3])
@pytest.mark.parametrize("before, after", [
    (["user"], []), (["user", "user"], []), (["user"], ["user"]), (["assistant", "user"], ["user"]),
], ids=["one", "two", "straddling", "mixed_roles"])
def test_delivery_that_landed_before_the_early_save_stays_in_the_live_chat(chat, monkeypatch, before, after, passes):
    """It sits below the saved input, so an id range that keeps it copies the input twice and one that does not
    drops it. The held list never had it: every row the turn did not read must stay, once and unsent."""
    from persistence_assembly import open_persistence, profile_scope

    agent, sessions, summaries, in_place = chat.agent, [], [], chat.agent.compression_in_place
    uids, hook, compress = _mirror_around_the_save(chat, monkeypatch, before, after)

    def one_pass(*args, **kw):
        agent.context_compressor.tail_token_budget = 7_000 - 3_000 * len(sessions)  # each pass has rows left to fold
        out = compress(*args, **kw)
        sessions.append(agent.session_id)
        return out

    def summary(**kw):
        summaries.append(str(kw["messages"]))
        return _reply("## Goal\nSteps.")

    def tokens(*_a):
        return 1_000 if len(sessions) >= passes else 200_000 - 15_000 * len(sessions)

    with patch("hermes_cli.lifecycle.invoke_hook", side_effect=hook), \
            patch.object(agent, "_compress_context", one_pass), \
            patch("agent.turn_context._preflight_request_tokens", tokens):
        result = chat.turn([{"type": "text", "text": "LIVE ASK"}, IMAGE], summary)

    assert len(summaries) == passes
    # Only the pass that met the unread rows commits in place; a rotating chat rotates again after it.
    assert len({"sid", *sessions}) == (1 if in_place else passes)
    assert agent.compression_in_place is in_place
    fresh = open_persistence(profile_scope(home=chat.path.parent))
    try:
        rows = transcript_rows(fresh, agent.session_id)
    finally:
        fresh.close()
    assert [r["message_uid"] for r in rows if "BRIEF" in str(r["content"])] == uids
    assert sum("LIVE ASK" in str(r["content"]) for r in rows) == 1
    assert any(IMAGE in m["content"] for m in result["messages"] if isinstance(m["content"], list))
    assert not any("BRIEF" in s for s in summaries)
    assert "BRIEF" not in str(agent.client.chat.completions.create.call_args.kwargs["messages"])


def _turn_with_history(chat, text, reshape=None, tokens=5_000, error=None):
    """One turn over the reloaded chat; ``reshape`` edits the loaded history as a surface or a repair would."""
    history = conversation(chat.db, chat.agent.session_id, ConversationRequest(repair_alternation=True))
    if reshape:
        reshape(history)
    create = chat.agent.client.chat.completions.create
    create.reset_mock()
    create.side_effect = error or [_reply("answer " + "lorem ipsum " * 300, tokens)] * 3
    with patch("agent.context_compressor.call_llm", lambda **_kw: _reply("## Goal\nSteps.")):
        return chat.agent.run_conversation(text, conversation_history=history, task_id="sid")


def _stands_for_unnamed_rows(history):
    from session_rules.turns import UNNAMED_DURABLE_ROWS

    history[-1][UNNAMED_DURABLE_ROWS] = 1


@pytest.mark.parametrize("shape", ["lost_names", "superseded_drafts"])
def test_rows_the_turn_did_read_are_not_kept_beside_the_unread_delivery(chat, monkeypatch, shape):
    """Counting rows behind a dict took the delivery for a dropped draft, or left summarized rows live."""
    from session_rules.turns import PROVISIONAL_FINISH_REASONS
    from tests.fixtures.storage_seed import seed_messages

    if shape == "superseded_drafts":
        draft = {"role": "assistant", "finish_reason": min(PROVISIONAL_FINISH_REASONS)}
        seed_messages(chat.db, "sid", {"role": "user", "content": "OLD ASK"}, {**draft, "content": "DRAFT 1"},
                      {**draft, "content": "DRAFT 2"}, {"role": "assistant", "content": "FINAL", "finish_reason": "stop"})

    def lose_names(history):
        for m in history[-8:-4] if shape == "lost_names" else ():
            m.pop("message_uid", None)

    loaded = len(transcript_rows(chat.db, "sid"))
    uids, hook, compress = _mirror_around_the_save(chat, monkeypatch, ["user"])
    with patch("hermes_cli.lifecycle.invoke_hook", side_effect=hook), patch.object(chat.agent, "_compress_context", compress):
        _turn_with_history(chat, "LIVE ASK", lose_names)
    rows = transcript_rows(chat.db, chat.agent.session_id)
    assert [r["message_uid"] for r in rows if "BRIEF" in str(r["content"])] == uids
    assert sum("LIVE ASK" in str(r["content"]) for r in rows) == 1
    assert len(rows) < loaded
    old = [r["content"] for r in rows if str(r["content"]).startswith(("step ", "DRAFT"))]
    assert len(old) == len(set(old))


@pytest.mark.parametrize("too_long", [False, True], ids=["fits", "refused"])
def test_a_turn_that_cannot_tell_unread_rows_apart_never_compacts_them(chat, monkeypatch, too_long):
    """The turn-start check is over when the loop measures the request again: the refusal holds for the turn, and
    only for it. A request the provider refuses ends in a notice instead of dropping the delivery."""
    agent, triggers = chat.agent, []
    uids, hook, compress = _mirror_around_the_save(chat, monkeypatch, ["user"])
    refusal = RuntimeError("This model's maximum context length is 1000 tokens. However, your messages resulted in 2000 tokens.")
    refusal.status_code = 400

    def one_pass(messages, system, **kw):
        out = compress(messages, system, **kw)
        triggers.append((kw["trigger"], out[0] is messages, chat.db.coordination.get_compression_lock_holder(session_id="sid")))
        return out

    with patch("hermes_cli.lifecycle.invoke_hook", side_effect=hook), patch.object(agent, "_compress_context", one_pass), \
            patch("agent.turn_context._preflight_request_tokens", side_effect=[200_000] + [1_000] * 20):
        result = _turn_with_history(chat, "LIVE ASK", _stands_for_unnamed_rows, 200_000, refusal if too_long else None)

    assert triggers[0][0] == "turn_start_threshold" and len(triggers) > 1
    assert all(same and holder is None for _, same, holder in triggers)
    assert agent.session_id == "sid"
    assert bool(result.get("compression_deferred")) is too_long and not result.get("compression_exhausted")
    assert bool(result["final_response"])

    def compacted_rows():
        rows = transcript_rows(chat.db, agent.session_id)
        assert [r["message_uid"] for r in rows if "BRIEF" in str(r["content"])] == uids
        assert sum("LIVE ASK" in str(r["content"]) for r in rows) == 1
        return len(rows)

    before = compacted_rows()
    _turn_with_history(chat, "NEXT ASK")
    assert compacted_rows() < before
    assert str(agent.client.chat.completions.create.call_args.kwargs["messages"]).count("BRIEF 0") == 1


def test_history_without_row_names_compacts_as_before(chat):
    """A client that sends its own trimmed history: rows it left out are not deliveries, and nothing is put off."""
    def client_copy(history):
        history[:] = [{"role": m["role"], "content": f"{m['content']} (client)"} for m in history[4:]]

    chat.agent.context_compressor.last_prompt_tokens = 200_000
    with patch.object(chat.agent, "_compress_context", wraps=chat.agent._compress_context) as compress, \
            patch("agent.turn_context._preflight_request_tokens", side_effect=[200_000] + [1_000] * 20):
        _turn_with_history(chat, "LIVE ASK", client_copy)
    assert [c.kwargs["trigger"] for c in compress.call_args_list] == ["turn_start_threshold"]
    assert chat.agent._compaction_put_off is False
    assert sum("COMPACTION" in str(r["content"]) or "## Goal" in str(r["content"])
               for r in transcript_rows(chat.db, chat.agent.session_id)) == 1


@pytest.mark.parametrize("chat", [False], indirect=True, ids=["rotate"])
def test_turn_another_surface_finished_before_the_early_save_is_still_read(chat, monkeypatch):
    """Unlike a one-way delivery, an exchange belongs before the new input, so the rotation adopts it."""
    _uids, hook, compress = _mirror_around_the_save(chat, monkeypatch, ["user", "assistant"])
    with patch("hermes_cli.lifecycle.invoke_hook", side_effect=hook), \
            patch.object(chat.agent, "_compress_context", compress):
        chat.turn("LIVE ASK")
    assert chat.agent.session_id != "sid"
    rows = [str(r["content"]) for r in transcript_rows(chat.db, chat.agent.session_id)]
    order = [next(i for i, c in enumerate(rows) if text in c) for text in ("BRIEF 0", "BRIEF 1", "LIVE ASK")]
    assert order == sorted(order) and sum("LIVE ASK" in c for c in rows) == 1
    sent = str(chat.agent.client.chat.completions.create.call_args.kwargs["messages"])
    assert sent.count("BRIEF 0") == sent.count("BRIEF 1") == 1

"""A prompt that follows an unanswered user row (a delivered notice, an earlier ask) is merged into it
by the alternation repair, so the turn re-anchors on that pre-turn row. ``message.complete.persisted_turn``
must still name the prompt's own committed row and the reply's, on both hosts that publish it, while the
model input and every stored row stay exactly as they were.

Runs a real ``AIAgent`` turn (stub model client, temporary store) with each host's history shape: the TUI
gateway loads stored rows with their row ids, the gateway TurnRunner builds a replay history without them.
"""
import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.context_engine import ContextEngine
from persistence.conversation.messages import ConversationRequest, TranscriptView
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages, seed_session

PROMPT = "please summarise the report"
REPLY = "here is the summary"
EARLIER = [{"role": "user", "content": "earlier ask"}, {"role": "assistant", "content": "earlier reply"}]


def _notice(text):
    return {"role": "user", "content": text, "display_kind": "internal_notification"}


@pytest.fixture()
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("agent.title_generator.maybe_auto_title", lambda *a, **k: None)
    with open_persistence(profile_scope(home=tmp_path)) as handle:
        yield handle


def _agent(store, sid, sent):
    with (patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}),
          patch("model_tools.get_tool_definitions", return_value=[]),
          patch("agent.process_bootstrap.OpenAI"),
          patch("agent.model_metadata.fetch_model_metadata", return_value={})):
        from run_agent import AIAgent
        agent = AIAgent(api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model",
                        quiet_mode=True, persistence=store, session_id=sid, skip_context_files=True,
                        skip_memory=True)

    def create(**kwargs):
        sent.append([(m["role"], m["content"]) for m in kwargs["messages"]])
        reply = SimpleNamespace(content=REPLY, tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=reply, finish_reason="stop")],
                               model="test/model", usage=None)

    agent.client = MagicMock()
    agent.client.chat.completions.create.side_effect = create
    agent._cached_system_prompt = "You are helpful."
    agent.compression_enabled = False
    return agent


def _stored(store, sid):
    return [(r["_row_id"], r["role"], r["content"], r.get("display_kind"), r.get("message_uid"))
            for r in conversation(store, sid, ConversationRequest(view=TranscriptView.ALL, include_row_ids=True))]


def _receipt(host, agent, history, result):
    """The receipt each host publishes on ``message.complete``, through that host's own wrapper."""
    if host == "gateway":
        from gateway.run_turn_runner import _persisted_turn
        return _persisted_turn(agent, history, result, 0)
    from tui_gateway.prompt_turn import _TurnRun, _persisted_turn_receipt
    st = _TurnRun(agent, None, None, False, history=history, compression_count=0, result=result)
    return _persisted_turn_receipt(st, REPLY, "complete")


def _seeded_history(store, host, sid, seeded):
    seed_session(store, sid, "desktop", model="test/model")
    seed_messages(store, sid, *seeded)
    if host == "gateway":
        from gateway.run import _build_gateway_agent_history
        return _build_gateway_agent_history(conversation(store, sid, ConversationRequest(repair_alternation=True)))[0]
    return conversation(store, sid, ConversationRequest(repair_alternation=True, include_row_ids=True))


def _run_turn(store, host, seeded, **turn):
    """Seed the session, run one prompt turn as ``host`` loads it; (receipt, stored before, after, wire)."""
    sid = f"20261221_{host}"
    history = _seeded_history(store, host, sid, seeded)
    before = _stored(store, sid)
    sent = []
    agent = _agent(store, sid, sent)
    result = agent.run_conversation(PROMPT, conversation_history=history, task_id=sid, **turn)
    assert result["final_response"] == REPLY
    return _receipt(host, agent, history, result), before, _stored(store, sid), sent[-1]


HOSTS = pytest.mark.parametrize("host", ["tui", "gateway"])


@HOSTS
@pytest.mark.parametrize("notices", [["[cron] the scheduled report"],
                                     ["[cron] the first report", "[cron] the second report"]])
def test_prompt_merged_into_unanswered_notices_names_its_own_rows(store, host, notices):
    receipt, before, after, wire = _run_turn(store, host, [*EARLIER, *map(_notice, notices)])

    # Every stored row is untouched; the prompt and the reply are two new rows after them.
    assert after[:len(before)] == before
    (prompt_id, *prompt_row), (reply_id, *reply_row) = after[len(before):]
    assert prompt_row[:3] == ["user", PROMPT, None] and reply_row[:3] == ["assistant", REPLY, None]
    # The model still sees one merged user turn, as before the fix.
    assert wire[-1] == ("user", "\n\n".join([*notices, PROMPT]))
    assert receipt == {"row_ids": [prompt_id, reply_id], "user_row_id": prompt_id, "user_row_ids": [prompt_id],
                       "final_assistant_row_id": reply_id, "complete": False}


@HOSTS
def test_prompt_merged_into_an_unanswered_ask_names_the_prompt_not_the_ask(store, host):
    receipt, before, after, wire = _run_turn(store, host, [*EARLIER, {"role": "user", "content": "unanswered ask"}])

    assert after[:len(before)] == before
    (ask_id, *_), (prompt_id, *_), (reply_id, *_) = after[len(before) - 1:]
    assert wire[-1] == ("user", "unanswered ask\n\n" + PROMPT)
    assert receipt["user_row_ids"] == [prompt_id] != [ask_id]
    assert receipt["row_ids"] == [prompt_id, reply_id] and receipt["complete"] is False


@HOSTS
def test_ordinary_turn_receipt_is_unchanged(store, host):
    receipt, before, after, wire = _run_turn(store, host, EARLIER)

    assert after[:len(before)] == before
    (prompt_id, *_), (reply_id, *_) = after[len(before):]
    assert wire[-1] == ("user", PROMPT)
    assert receipt == {"row_ids": [prompt_id, reply_id], "user_row_id": prompt_id, "user_row_ids": [prompt_id],
                       "final_assistant_row_id": reply_id, "complete": True}


@HOSTS
@pytest.mark.parametrize("pending, prompt_kind, shown", [("hidden", "internal_notification", True),
                                                         (None, "hidden", False)])
def test_user_row_ids_follow_the_prompts_own_visibility(store, host, pending, prompt_kind, shown):
    """The row it was merged into may be hidden while the prompt is shown, and the reverse."""
    row = {"role": "user", "content": "unanswered row", **({"display_kind": pending} if pending else {})}
    receipt, before, after, _ = _run_turn(store, host, [*EARLIER, row], persist_user_display_kind=prompt_kind)

    assert after[:len(before)] == before
    (prompt_id, *_), (reply_id, *_) = after[len(before):]
    assert receipt["user_row_id"] == prompt_id and receipt["row_ids"] == [prompt_id, reply_id]
    assert receipt.get("user_row_ids") == ([prompt_id] if shown else None)


class _CompactsAfterTheTool(ContextEngine):
    """Compacts once, when ``armed``: a summary pair, then copies of the turn's rows."""

    name = "compacts-after-the-tool"
    last_prompt_tokens = protect_first_n = protect_last_n = compression_count = 0
    threshold_tokens, context_length = 1_000_000, 2_000_000
    armed = _last_compress_aborted = False
    _last_summary_error = None

    def update_from_response(self, usage):
        pass

    def should_compress(self, prompt_tokens=None):
        return self.armed and not self.compression_count

    def compress(self, messages, current_tokens=None, focus_topic=None, force=False):
        self.compression_count += 1
        start = max(i for i, m in enumerate(messages) if m["role"] == "user")
        return [{"role": "user", "content": "[CONTEXT COMPACTION] summary"}, {"role": "assistant", "content": "ok"},
                *(dict(m) for m in messages[start:])]


@HOSTS
@pytest.mark.parametrize("in_place", [True, False])
@pytest.mark.parametrize("pending", [[], [_notice("[cron] the scheduled report")]])
def test_receipt_names_the_reissued_rows_after_a_mid_turn_compaction(store, host, in_place, pending):
    """Compaction stores the turn again under new row ids. The staged prompt still holds its old id, which
    the live transcript no longer uses, so the receipt must not fall back to it."""
    sid = f"20261221_{host}"
    history = _seeded_history(store, host, sid, [*EARLIER, *pending])
    agent = _agent(store, sid, [])
    engine = agent.context_compressor = _CompactsAfterTheTool()
    agent.compression_enabled, agent.compression_in_place = True, in_place
    agent._disable_streaming, agent.tool_delay, agent.valid_tool_names = True, 0, {"web_search"}
    call = SimpleNamespace(id="c1", type="function", function=SimpleNamespace(name="web_search", arguments="{}"))
    agent.client.chat.completions.create.side_effect = [
        SimpleNamespace(model="test/model", usage=None, choices=[SimpleNamespace(
            finish_reason=reason, message=SimpleNamespace(content=content, tool_calls=calls))])
        for content, calls, reason in ((None, [call], "tool_calls"), (REPLY, None, "stop"))]

    def run_tool(_message, messages, *_args, **_kwargs):
        messages.append({"role": "tool", "name": "web_search", "tool_call_id": "c1", "content": "result"})
        engine.armed = True

    with patch.object(agent, "_execute_tool_calls", side_effect=run_tool):
        result = agent.run_conversation(PROMPT, conversation_history=history, task_id=sid)

    assert engine.compression_count == 1 and (agent.session_id == sid) is in_place
    live = [row[0] for row in _stored(store, agent.session_id)[-4:]]  # prompt, tool call, tool result, reply
    assert _receipt(host, agent, history, result) == {
        "row_ids": live, "user_row_id": live[0], "user_row_ids": live[:1], "final_assistant_row_id": live[-1],
        "complete": False}


@HOSTS
def test_turn_that_never_started_does_not_republish_the_last_receipt(store, host):
    """A cached agent stopped while another process holds the session still carries the last turn's prompt."""
    sid = f"20261221_{host}"
    history = _seeded_history(store, host, sid, [*EARLIER, _notice("[cron] the scheduled report")])
    agent = _agent(store, sid, [])
    first = agent.run_conversation(PROMPT, conversation_history=history, task_id=sid)
    assert _receipt(host, agent, history, first)
    history = first["messages"]
    assert store.coordination.try_acquire_turn_lease(session_id=sid, holder="another process")
    agent._emit_status = lambda *_: setattr(agent, "_interrupt_requested", True)
    second = agent.run_conversation("a second prompt", conversation_history=history, task_id=sid)

    assert second["api_calls"] == 0
    assert _receipt(host, agent, history, second) is None


@HOSTS
@pytest.mark.parametrize("known, late", [([{"role": "user", "content": "unanswered ask"}], []),
                                         ([], [_notice("[cron] arrived during the wait")])])
def test_merged_prompt_is_named_after_the_turn_waited_for_the_session(store, host, known, late):
    """After the wait the turn runs on a reloaded transcript, so the merged row is no dict the host holds."""
    sid = f"20261221_{host}"
    history = _seeded_history(store, host, sid, [*EARLIER, *known])
    seed_messages(store, sid, *late)
    agent = _agent(store, sid, [])
    before = _stored(store, sid)
    assert store.coordination.try_acquire_turn_lease(session_id=sid, holder="another process")
    agent._emit_status = lambda *_: store.coordination.release_turn_lease(session_id=sid, holder="another process")
    result = agent.run_conversation(PROMPT, conversation_history=history, task_id=sid)

    (prompt_id, *_), (reply_id, *_) = _stored(store, sid)[len(before):]
    assert _receipt(host, agent, history, result) == {
        "row_ids": [prompt_id, reply_id], "user_row_id": prompt_id, "user_row_ids": [prompt_id],
        "final_assistant_row_id": reply_id, "complete": False}

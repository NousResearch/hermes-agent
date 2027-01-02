"""The gateway's text-mode vision note (description plus host cache path) is written for the model:
it rides the API-bound user message and its ``api_content`` sidecar, while the durable row keeps the
typed text plus ``@image:<path>`` refs, the form Desktop and Mobile render as a thumbnail."""
from copy import deepcopy
from datetime import UTC, datetime
from types import SimpleNamespace
import json

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner, _build_gateway_agent_history
from gateway.session import SessionSource
from tests.fixtures.storage_read import conversation

STAMP = 1_787_000_000.0


def _runner() -> GatewayRunner:
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(group_sessions_per_user=False)
    runner.adapters = {}
    runner._model = "test-model"
    runner._base_url = ""
    runner._decide_image_input_mode = lambda **_kw: "text"
    return runner


def _vision(outcome):
    async def analyze(image_url, user_prompt):
        if outcome == "raise":
            raise RuntimeError("vision backend down")
        if outcome == "fail":
            return json.dumps({"success": False})
        return json.dumps({"success": True, "analysis": "A red bicycle against a brick wall."})
    return analyze


def _image(tmp_path):
    image = tmp_path / "native-inputs" / "abc" / "upload_photo.jpeg"
    image.parent.mkdir(parents=True, exist_ok=True)
    image.write_bytes(b"\xff\xd8\xff\xe0fake-jpeg")
    return image


async def _prepare(monkeypatch, tmp_path, text, outcome, timestamps=False, **event_fields):
    monkeypatch.setattr("tools.vision_tools.vision_analyze_tool", _vision(outcome))
    monkeypatch.setattr("gateway.run._message_timestamps_enabled", lambda _cfg=None: timestamps)
    image = _image(tmp_path)
    media = event_fields.pop("media", [(str(image), "image/jpeg")])
    source = SessionSource(platform=Platform.LOCAL, chat_id="desk", chat_type="dm", user_id="u1")
    event = MessageEvent(text=text, source=source, message_type=MessageType.PHOTO,
                         media_urls=[m[0] for m in media], media_types=[m[1] for m in media],
                         timestamp=datetime.fromtimestamp(STAMP, tz=UTC), **event_fields)
    runner = _runner()
    model_text = await runner._prepare_inbound_message_text(event=event, source=source, history=[])
    message_text, persist, ts = runner._hmwa_apply_message_timestamp(event, model_text)
    return str(image), message_text, persist, ts


NOTE_MARKERS = {
    "ok": "[The user sent an image~ Here's what I can see",
    "fail": "couldn't quite see it",
    "raise": "something went wrong",
}


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", sorted(NOTE_MARKERS))
@pytest.mark.parametrize("text", ["ios-7 image attached", ""])
async def test_vision_note_rides_model_text_but_not_persisted_content(monkeypatch, tmp_path, outcome, text):
    image, message_text, persist, _ts = await _prepare(monkeypatch, tmp_path, text, outcome)

    assert NOTE_MARKERS[outcome] in message_text and image in message_text
    assert message_text.endswith(text)
    expected = f"{text}\n@image:{image}" if text else f"@image:{image}"
    assert persist == expected
    assert "[The user sent an image" not in persist


@pytest.mark.asyncio
async def test_turn_without_image_persists_model_text_unchanged(tmp_path):
    source = SessionSource(platform=Platform.LOCAL, chat_id="desk", chat_type="dm", user_id="u1")
    event = MessageEvent(text="plain turn", source=source)
    runner = _runner()
    model_text = await runner._prepare_inbound_message_text(event=event, source=source, history=[])
    _, persist, _ = runner._hmwa_apply_message_timestamp(event, model_text)
    assert persist == model_text == "plain turn"


@pytest.fixture
def chat_agent(tmp_path, monkeypatch):
    """The real agent and persistence; only the network call is replaced."""
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent

    captured = []
    sid = "vision-enrichment-replay"
    db = open_persistence(profile_scope(home=tmp_path / "home"))
    monkeypatch.setattr("agent.title_generator.maybe_auto_title", lambda *args, **kwargs: None)

    def respond(kwargs, **unused):
        captured.append(deepcopy(kwargs))
        from openai.types.responses import Response
        return Response.model_validate({
            "id": "resp_test", "object": "response", "created_at": STAMP, "model": "test-model",
            "status": "completed", "output": [{
                "type": "message", "id": "msg_done", "role": "assistant", "status": "completed",
                "phase": "final_answer", "content": [{"type": "output_text", "text": "done", "annotations": []}]}],
            "usage": None, "error": None, "incomplete_details": None, "instructions": None, "metadata": {},
            "parallel_tool_calls": True, "temperature": None, "tool_choice": "auto", "tools": [], "top_p": None,
        })

    def make_agent():
        agent = AIAgent(
            api_key="test-key", base_url="http://127.0.0.1:1/v1", provider="openai-compat",
            model="test-model", api_mode="codex_responses", max_iterations=2,
            enabled_toolsets=[], quiet_mode=True, skip_context_files=True,
            skip_memory=True, save_trajectories=False, session_db=db, persistence=db, session_id=sid,
        )
        agent._cached_system_prompt = "Stable synthetic system prompt."
        monkeypatch.setattr(agent, "_interruptible_streaming_api_call", respond)
        monkeypatch.setattr(agent, "_interruptible_api_call", respond)
        return agent

    yield make_agent, captured, db, sid
    db.close()


def _user_inputs(payload):
    return [item for item in payload["input"] if item.get("role") == "user"]


@pytest.mark.asyncio
@pytest.mark.parametrize("timestamps", [False, True])
@pytest.mark.parametrize("outcome", sorted(NOTE_MARKERS))
@pytest.mark.parametrize("text", ["ios-7 image attached", ""])
async def test_stored_row_is_clean_and_sidecar_replays_byte_identical(
        monkeypatch, tmp_path, chat_agent, outcome, text, timestamps):
    image, message_text, persist, ts = await _prepare(monkeypatch, tmp_path, text, outcome, timestamps)
    make_agent, captured, db, sid = chat_agent
    assert message_text.startswith("[") and (message_text != persist)

    result = make_agent().run_conversation(message_text, conversation_history=[], task_id="t1",
                                           persist_user_message=persist, persist_user_timestamp=ts)
    assert result["completed"]
    first_user = _user_inputs(captured[0])
    assert len(first_user) == 1 and NOTE_MARKERS[outcome] in json.dumps(first_user[0])

    rows = conversation(db, sid)
    user_row = next(row for row in rows if row["role"] == "user")
    assert user_row["content"] == persist
    assert user_row["content"].splitlines()[-1] == f"@image:{image}"
    assert "[The user sent an image" not in user_row["content"]
    assert user_row["api_content"] == message_text

    replay, _observed = _build_gateway_agent_history(rows, inject_timestamps=timestamps)
    assert replay[0]["api_content"] == message_text
    result = make_agent().run_conversation("second question", conversation_history=replay, task_id="t2",
                                           persist_user_message="second question", persist_user_timestamp=STAMP + 30)
    assert result["completed"]
    assert _user_inputs(captured[1])[0] == first_user[0]
    assert captured[1]["input"][:len(captured[0]["input"])] == captured[0]["input"]


@pytest.mark.asyncio
@pytest.mark.parametrize("observed, edited, timestamps", [
    (None, False, False), ("earlier group chatter", False, False), ("earlier group chatter", True, False),
    (None, False, True), (None, True, True),
])
async def test_prepared_picture_survives_gateway_replay(monkeypatch, tmp_path, chat_agent, observed, edited, timestamps):
    from agent.compaction.modes import prepared as pc
    from gateway.run_turn_runner import TurnRunner
    from gateway.turn_context import TurnContext
    from tests.agent.test_prepared_compaction import _grow, _summary_row
    from tests.agent.test_prepared_compaction_saved import _stub_summaries

    image, message, persist, ts = await _prepare(monkeypatch, tmp_path, "bike?", "ok", timestamps)
    make_agent, _, db, sid = chat_agent
    calls, live = [], []

    def build():
        agent = make_agent()
        cc = agent.context_compressor
        cc.context_length, cc.threshold_tokens, cc.tail_token_budget = 40960, 20000, 2500
        cc.protect_first_n, cc.protect_last_n = 0, 5
        _stub_summaries(agent, calls)
        return agent

    first = build()
    finalize = first._apply_persist_user_message_override

    def prepare_before_finalization(rows):
        # Extend the turn far enough to put its user row inside the prepared window.
        live.extend(_grow(deepcopy(rows), 28))
        first.context_compressor.last_prompt_tokens = 19500
        thread = pc.maybe_prepare(first, live, origin="tool-batch")
        assert thread is not None
        thread.join(5)
        finalize(rows)

    monkeypatch.setattr(first, "_apply_persist_user_message_override", prepare_before_finalization)
    source = SessionSource(platform=Platform.LOCAL, chat_id="desk", chat_type="dm", user_id="u1")
    ctx = TurnContext(message=message, source=source, session_id=sid, session_key="local:desk")
    turn = TurnRunner(_runner(), ctx)
    result = turn._run_conversation_with_approval(first, [], observed, persist, ts)
    assert result["completed"] and calls == [True]
    assert "A red bicycle" in live[0]["content"]
    if observed:
        assert observed in live[0]["content"]
    saved = db.sessions.get_model_config_value(sid, pc.SAVED_SUMMARY_KEY)
    entry = pc._from_saved_row(saved)
    assert entry is not None and pc._mismatch(entry, live, sid, entry.compress_start) is None
    first.release_clients()
    stored = conversation(db, sid)
    assert stored[0]["content"] == f"bike?\n@image:{image}"
    if edited:
        stored[0]["content"] = f"bus?\n@image:{image}"
    replay, _ = _build_gateway_agent_history(stored, inject_timestamps=timestamps)
    assert replay[0]["api_content"] == live[0]["api_content"]
    assert replay[0]["message_uid"] == live[0]["message_uid"]
    second = build()
    cc = second.context_compressor
    compressed = cc.compress(_grow(replay, 28), current_tokens=21000)
    assert calls == ([True, False] if edited else [True])
    assert ("INLINE" if edited else "PREPARED") in _summary_row(compressed)["content"]
    assert [len(row) for row in saved["identities"]] == [4] + [3] * (saved["compress_end"] - 1)


def test_an_image_sidecar_sent_without_the_row_stamp_is_restamped_not_dropped():
    """Turned on after the turn, or another stamp: the description stays, under the row's own stamp."""
    from gateway.message_timestamps import format_message_timestamp, render_user_content_with_timestamp
    from hermes_time import get_timezone
    note = "[The user sent an image~ Here's what I can see:\nA red bicycle.]"
    row = {"role": "user", "content": "caption\n@image:/x.png", "timestamp": STAMP,
           "api_content": f"{note}\n\ncaption"}
    stamp = format_message_timestamp(STAMP, tz=get_timezone())
    other = dict(row, api_content=render_user_content_with_timestamp(row["api_content"], STAMP - 3600, tz=UTC))
    no_ref = dict(row, content="caption")  # a relay URL that was never localized gets no @image: ref
    for stored in (row, other, no_ref):
        replay, _ = _build_gateway_agent_history([stored], inject_timestamps=True)
        assert replay[0]["api_content"] == f"{stamp} {note}\n\ncaption"
        assert replay[0]["content"] == f"{stamp} {stored['content']}"
    replay, _ = _build_gateway_agent_history([row], inject_timestamps=False)
    assert replay[0]["api_content"] == row["api_content"]
    for text in ("hi", "```\n@image:/x.png\n```"):  # text rows keep main's drop
        plain = {"role": "user", "content": text, "timestamp": STAMP, "api_content": f"[System note: stale.]\n\n{text}"}
        replay, _ = _build_gateway_agent_history([plain], inject_timestamps=True)
        assert "api_content" not in replay[0]


def test_a_recovery_wrapped_sidecar_replays_its_sent_bytes():
    """Recovery turns now store the durable text; the stamped text they sent sits after the system note."""
    from gateway.message_timestamps import render_user_content_with_timestamp
    from hermes_time import get_timezone
    stamped = render_user_content_with_timestamp("[The user sent an image~ ...]\n\ncaption", STAMP, tz=get_timezone())
    row = {"role": "user", "content": "caption\n@image:/x.png", "timestamp": STAMP,
           "api_content": f"[System note: The previous turn was interrupted.]\n\n{stamped}"}
    replay, _ = _build_gateway_agent_history([row], inject_timestamps=True)
    assert replay[0]["api_content"] == row["api_content"]


@pytest.mark.asyncio
async def test_queued_follow_up_keeps_the_description_on_stamped_replay(monkeypatch, tmp_path, chat_agent):
    """The queued follow-up path (run_turn.py) stores durable_user_text and never stamps its model text."""
    from gateway.run_inbound_media import durable_user_text
    monkeypatch.setattr("tools.vision_tools.vision_analyze_tool", _vision("ok"))
    image = _image(tmp_path)
    source = SessionSource(platform=Platform.LOCAL, chat_id="desk", chat_type="dm", user_id="u1")
    event = MessageEvent(text="and this one?", source=source, message_type=MessageType.PHOTO,
                         media_urls=[str(image)], media_types=["image/jpeg"])
    message = await _runner()._prepare_inbound_message_text(event=event, source=source, history=[])
    make_agent, _captured, db, sid = chat_agent
    assert make_agent().run_conversation(message, conversation_history=[], task_id="t1",
                                         persist_user_message=durable_user_text(event, message))["completed"]
    from gateway.message_timestamps import format_message_timestamp
    from hermes_time import get_timezone
    rows = conversation(db, sid)
    replay, _ = _build_gateway_agent_history(rows, inject_timestamps=True)
    stamp = format_message_timestamp(next(r for r in rows if r["role"] == "user")["timestamp"], tz=get_timezone())
    assert "A red bicycle against a brick wall." in message
    assert replay[0]["api_content"] == f"{stamp} {message}"


@pytest.mark.asyncio
async def test_retry_refuses_the_image_turn_like_a_native_image_turn(monkeypatch, tmp_path):
    """/retry re-sends stored text as a TEXT event: the image and its description would both be gone."""
    from unittest.mock import AsyncMock, MagicMock
    _image_path, message, persist, _ts = await _prepare(monkeypatch, tmp_path, "what is this?", "ok")
    session_entry = SimpleNamespace(session_id="sid", last_prompt_tokens=123)
    facade = SimpleNamespace(
        _store=MagicMock(), get_or_create_session=AsyncMock(return_value=session_entry),
        load_transcript=AsyncMock(return_value=[{"role": "user", "content": persist, "api_content": message},
                                                {"role": "assistant", "content": "a bicycle"}]),
        rewrite_transcript=AsyncMock(return_value=True))
    runner = GatewayRunner.__new__(GatewayRunner)
    runner.session_store, runner._async_session_store, runner._handle_message = facade._store, facade, AsyncMock()
    result = await runner._handle_retry_command(
        MessageEvent(text="/retry", message_type=MessageType.TEXT, source=MagicMock()))
    assert result.startswith("Cannot retry that message safely:")
    runner._handle_message.assert_not_awaited()
    facade.rewrite_transcript.assert_not_awaited()
    # Typed text that only quotes the syntax, and a row stored before this change (note in content), still retry.
    runner._handle_message.return_value = "answer"
    for row in ({"role": "user", "content": "how do I attach one?\n@image:/x.png"},
                {"role": "user", "content": message, "api_content": f"[Mon 2026-12-07 10:00:00 UTC] {message}"}):
        facade.load_transcript.return_value[0] = row
        result = await runner._handle_retry_command(
            MessageEvent(text="/retry", message_type=MessageType.TEXT, source=MagicMock()))
        assert result == "answer" and runner._handle_message.await_args.args[0].text == row["content"]


@pytest.mark.asyncio
async def test_existing_ref_is_not_repeated(monkeypatch, tmp_path):
    image = _image(tmp_path)
    _image_path, _message, persist, _ts = await _prepare(monkeypatch, tmp_path, f"check this\n@image:{image}", "ok")
    assert persist == f"check this\n@image:{image}"


@pytest.mark.asyncio
@pytest.mark.parametrize("extra", ["reply", "video"])
async def test_image_only_turn_with_other_context_has_no_blank_run(monkeypatch, tmp_path, extra):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake-mp4")
    fields = ({"reply_to_message_id": "m1", "reply_to_text": "earlier msg"} if extra == "reply" else
              {"media": [(str(_image(tmp_path)), "image/jpeg"), (str(video), "video/mp4")]})
    image, _message, persist, _ts = await _prepare(monkeypatch, tmp_path, "", "ok", **fields)
    assert "\n\n\n" not in persist and "[The user sent an image" not in persist
    assert persist.endswith(f"\n@image:{image}")


@pytest.mark.parametrize("recovery", ["tool_tail", "resume_pending"])
def test_recovery_turn_keeps_the_durable_text(monkeypatch, recovery):
    """An interrupted-turn recovery wraps the model text but stores the inbound durable form."""
    from gateway.run_turn_runner import TurnRunner
    from gateway.turn_context import TurnContext
    monkeypatch.setattr("gateway.run._is_fresh_gateway_interruption", lambda *a, **k: True)
    entries = {"k1": SimpleNamespace(resume_pending=True, resume_reason="restart_timeout",
                                     last_resume_marked_at=STAMP)} if recovery == "resume_pending" else {}
    runner = SimpleNamespace(session_store=SimpleNamespace(_entries=entries), _delivery_adapter_for=lambda _s: None)
    source = SessionSource(platform=Platform.LOCAL, chat_id="desk", chat_type="dm", user_id="u1")
    note = "[The user sent an image~ Here's what I can see:\nA bike.]\n[If you need a closer look ~]"
    ctx = TurnContext(message=f"{note}\n\ncheck this photo", context_prompt="", history=[], source=source,
                      session_id="s1", session_key="k1", run_generation=1,
                      persist_user_message="check this photo\n@image:/x.png", persist_user_timestamp=STAMP)
    turn = TurnRunner(runner, ctx)
    turn._prepend_pending_note = lambda _attr: None
    tail = [{"role": "tool", "content": "ok"}] if recovery == "tool_tail" else [{"role": "assistant", "content": "hi"}]
    persist, _ts = turn._prepare_turn_message(tail)
    assert persist == "check this photo\n@image:/x.png"
    assert note in ctx.message and ctx.message != f"{note}\n\ncheck this photo"

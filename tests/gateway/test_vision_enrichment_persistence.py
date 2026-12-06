"""The gateway's text-mode vision note (description plus host cache path) is written for the model:
it rides the API-bound user message and its ``api_content`` sidecar, while the durable row keeps the
typed text plus ``@image:<path>`` refs, the form Desktop and Mobile render as a thumbnail."""
from copy import deepcopy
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


async def _prepare(monkeypatch, tmp_path, text, outcome):
    monkeypatch.setattr("tools.vision_tools.vision_analyze_tool", _vision(outcome))
    image = tmp_path / "native-inputs" / "abc" / "upload_photo.jpeg"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"\xff\xd8\xff\xe0fake-jpeg")
    source = SessionSource(platform=Platform.LOCAL, chat_id="desk", chat_type="dm", user_id="u1")
    event = MessageEvent(text=text, source=source, message_type=MessageType.PHOTO,
                         media_urls=[str(image)], media_types=["image/jpeg"])
    runner = _runner()
    model_text = await runner._prepare_inbound_message_text(event=event, source=source, history=[])
    message_text, persist, _ts = runner._hmwa_apply_message_timestamp(event, model_text)
    return str(image), message_text, persist


NOTE_MARKERS = {
    "ok": "[The user sent an image~ Here's what I can see",
    "fail": "couldn't quite see it",
    "raise": "something went wrong",
}


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", sorted(NOTE_MARKERS))
@pytest.mark.parametrize("text", ["ios-7 image attached", ""])
async def test_vision_note_rides_model_text_but_not_persisted_content(monkeypatch, tmp_path, outcome, text):
    image, message_text, persist = await _prepare(monkeypatch, tmp_path, text, outcome)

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
@pytest.mark.parametrize("outcome", ["ok", "fail"])
@pytest.mark.parametrize("text", ["ios-7 image attached", ""])
async def test_stored_row_is_clean_and_sidecar_replays_byte_identical(
        monkeypatch, tmp_path, chat_agent, outcome, text):
    image, message_text, persist = await _prepare(monkeypatch, tmp_path, text, outcome)
    make_agent, captured, db, sid = chat_agent

    result = make_agent().run_conversation(message_text, conversation_history=[], task_id="t1",
                                           persist_user_message=persist, persist_user_timestamp=STAMP)
    assert result["completed"]
    first_user = _user_inputs(captured[0])
    assert len(first_user) == 1 and NOTE_MARKERS[outcome] in json.dumps(first_user[0])

    rows = conversation(db, sid)
    user_row = next(row for row in rows if row["role"] == "user")
    assert user_row["content"] == persist
    assert user_row["content"].splitlines()[-1] == f"@image:{image}"
    assert "[The user sent an image" not in user_row["content"]
    assert user_row["api_content"] == message_text

    replay, _observed = _build_gateway_agent_history(rows, inject_timestamps=False)
    result = make_agent().run_conversation("second question", conversation_history=replay, task_id="t2",
                                           persist_user_message="second question", persist_user_timestamp=STAMP + 30)
    assert result["completed"]
    assert _user_inputs(captured[1])[0] == first_user[0]
    assert captured[1]["input"][:len(captured[0]["input"])] == captured[0]["input"]

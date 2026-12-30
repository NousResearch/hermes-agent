"""GPT-6.3 Astra client ``video_read`` on the OpenAI API Responses wire (agent/transports/video_read.py)."""

import json
from types import SimpleNamespace

from agent.codex_responses_adapter import _chat_messages_to_responses_input, _normalize_codex_response
from agent.media_input import remember_video_frames
from agent.transports.codex import ResponsesApiTransport

_IMG = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,/9j/AAAA"}}
_SOUND = {"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}}


def _turn(clip: str) -> list[dict]:
    remember_video_frames(clip, [_IMG, _IMG])
    return [{"role": "user", "content": [
        {"type": "text", "text": f"what happens?\n\n[Video attached at: {clip} | 4.0s]"},
        {"type": "text", "text": f"[Video frames from {clip} | 2 frames in order, one every 2s from t=0s to t=2.0s; soundtrack attached as audio]"},
        _IMG, _IMG, _SOUND,
    ]}]


def test_openai_api_swaps_the_video_group_for_one_reference_and_declares_the_tool_once(tmp_path):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"\0")
    transport = ResponsesApiTransport()
    kwargs = transport.build_kwargs(
        "gpt-6.3-astra", _turn(str(clip)), tools=[{"type": "function", "function": {"name": "terminal", "parameters": {}}}],
        base_url="https://api.openai.com/v1", provider="openai-api",
    )
    user = next(item for item in kwargs["input"] if item.get("role") == "user")
    types = [part["type"] for part in user["content"]]
    assert types == ["input_text", "input_text", "input_video_reference"]
    assert str(clip) in user["content"][1]["text"]
    assert [t for t in kwargs["tools"] if t.get("type") == "video_read"] == [{"type": "video_read", "execution": "client"}]
    transport.preflight_kwargs(kwargs)

    # The ChatGPT Codex backend 400s the tool: frames group kept, no video_read tool.
    codex = ResponsesApiTransport().build_kwargs(
        "gpt-6.3-astra", _turn(str(clip)), tools=None,
        base_url="https://chatgpt.com/backend-api/codex", is_codex_backend=True, provider="openai-codex",
    )
    user = next(item for item in codex["input"] if item.get("role") == "user")
    assert [p["type"] for p in user["content"]].count("input_image") == 2
    assert not any(t.get("type") == "video_read" for t in codex.get("tools") or [])


def test_a_served_video_read_replays_as_its_original_call_and_output(tmp_path):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"\0")
    call = SimpleNamespace(
        type="video_read_call", id="vrc_1", call_id="call_v1", execution="client", status="completed",
        video_id="v-x", start_seconds=1, end_seconds=2, modalities=["frames"], frames={"fps": 2}, compression=0.05,
    )
    message, finish = _normalize_codex_response(SimpleNamespace(status="completed", output=[call]))
    assert finish == "tool_calls"
    (tool_call,) = message.tool_calls
    assert tool_call.function.name == "video_read"

    record = {"video_id": "v-x", "start": 1, "end": 2, "timestamps": [1.0, 1.5]}
    history = [
        *_turn(str(clip)),
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": "call_v1", "call_id": "call_v1", "type": "function",
            "function": {"name": "video_read", "arguments": tool_call.function.arguments},
        }]},
        {"role": "tool", "tool_call_id": "call_v1", "content": [
            {"type": "text", "text": "[video_read]\nvideo_read result " + json.dumps(record)}, _IMG, _IMG,
        ]},
    ]
    items = _chat_messages_to_responses_input(history, client_video_read=True)
    replayed_call, output = items[-2], items[-1]
    assert replayed_call["type"] == "video_read_call" and replayed_call["id"] == "vrc_1"
    assert replayed_call["call_id"] == output["call_id"] == "call_v1" and replayed_call["compression"] == 0.05
    assert output["type"] == "video_read_call_output" and output["status"] == "completed"
    assert [f["timestamp_seconds"] for f in output["output"]["frames"]] == [1.0, 1.5]

    # Frames gone from saved history: still a valid pair, answered with a short string.
    history[-1] = {"role": "tool", "tool_call_id": "call_v1", "content": history[-1]["content"][0]["text"] + "\n[screenshot]"}
    stale = _chat_messages_to_responses_input(history, client_video_read=True)[-1]
    assert stale["type"] == "video_read_call_output" and isinstance(stale["output"], str)

    # Any other route: a plain function_call pair, never a video item.
    other = _chat_messages_to_responses_input(history)
    assert [i["type"] for i in other[-2:]] == ["function_call", "function_call_output"]


def test_short_video_labels_resolve_against_unmodified_history(tmp_path):
    from agent.image_replay import shorten_attachment_notes
    from agent.transports.video_read import conversation_videos, replace_video_groups
    from gateway.session_ingress_media import capture_native_media

    import os
    source = tmp_path / ("recording.mp4" if os.name == "nt" else "mix | 3.1s] | 2 frames in order, edit.mp4")
    source.write_bytes(b"clip")
    retained = capture_native_media([source])[0]["path"]
    canonical, outgoing = _turn(retained), _turn(retained)
    shorten_attachment_notes(outgoing)
    assert retained not in str(outgoing)
    parts, count = replace_video_groups(outgoing[0]["content"])
    assert count == 1 and conversation_videos(canonical)[parts[-1]["video_id"]] == retained

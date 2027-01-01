"""Native audio stays legal over a whole conversation: request audio budget, non-audio routes, compaction."""

import base64
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from agent import media_input
from agent.vision_message_prep import VisionMessagePrepMixin

# 64 kbps MP3 is priced at 8,000 B/s, so 8 minutes is 3,840,000 raw bytes.
_EIGHT_MIN_MP3 = 8 * 60 * 8_000


def _clip_turn(n: int) -> list[dict]:
    raw = bytes([n]) * _EIGHT_MIN_MP3
    path = f"/clips/clip{n}.mp3"
    return [
        {"role": "user", "content": [
            {"type": "text", "text": f"listen\n\n[Audio attached at: {path} | 8m00s]"},
            {"type": "input_audio", "input_audio": {"data": base64.b64encode(raw).decode("ascii"), "format": "mp3"}},
        ]},
        {"role": "assistant", "content": f"heard clip {n}"},
    ]


def _history(count: int) -> list[dict]:
    return [m for n in range(1, count + 1) for m in _clip_turn(n)]


class _Agent(VisionMessagePrepMixin):
    def __init__(self, provider: str, model: str, api_mode: str):
        self.provider, self.model, self.api_mode = provider, model, api_mode
        self.requested_provider, self.session_id = provider, "s1"

    def _model_supports_vision(self) -> bool:
        return True


@pytest.fixture(autouse=True)
def _route_caps(monkeypatch):
    monkeypatch.setattr("hermes_cli.config.load_config", dict)

    def decide(kind, provider, model, cfg, *, requested_provider="", api_mode="", base_url=None):
        return "native" if model == "gpt-6.3-astra" or kind == "video" else "text"

    monkeypatch.setattr(media_input, "decide_media_input_mode", decide)


def _audio_and_text(messages: list[dict]) -> tuple[int, str]:
    parts = [p for m in messages if isinstance(m.get("content"), list) for p in m["content"]]
    text = "\n".join(p.get("text", "") for p in parts if p.get("type") == "text")
    return sum(p.get("type") == "input_audio" for p in parts), text


def test_request_audio_retired_in_one_batch_under_the_decoded_limit_and_stays_retired():
    agent = _Agent("openai-codex", "gpt-6.3-astra", "codex_responses")
    sent3 = agent._prepare_messages_for_non_vision_model(_history(3))
    count3, text3 = _audio_and_text(sent3)
    # 24 minutes is over OpenAI's 64 MiB of decoded audio: the two oldest go in one batch.
    assert count3 == 1
    assert "[audio omitted: an earlier clip was removed to stay under the request's audio limit; file at /clips/clip1.mp3]" in text3
    assert "file at /clips/clip2.mp3]" in text3
    # Next turn: the retired clips stay retired (cached prefix unchanged), the new clip rides along.
    sent4 = agent._prepare_messages_for_non_vision_model(_history(4))
    count4, _ = _audio_and_text(sent4)
    assert count4 == 2 and sent4[:4] == sent3[:4]


def test_non_audio_route_gets_markers_not_audio():
    agent = _Agent("nous", "anthropic/claude-sonnet-5", "chat_completions")
    sent = agent._prepare_messages_for_non_vision_model(_history(1))
    count, text = _audio_and_text(sent)
    assert count == 0
    assert "[audio omitted: this model does not take audio input; file at /clips/clip1.mp3]" in text


def test_audio_too_large_400_retires_and_retries_once():
    from agent.error_classifier import classify_api_error
    from agent.turn_recovery import recover_after_classification
    from agent.turn_retry_state import TurnRetryState

    class _Err(Exception):
        status_code = 400
        body = {"error": {"message": "Audio exceeds 64 MiB.", "code": "audio_too_large"}}

    err = _Err("Error code: 400 - audio_too_large")
    classified = classify_api_error(err, provider="openai-codex", model="gpt-6.3-astra")
    agent = SimpleNamespace(api_mode="chat_completions", provider="openrouter", model="gpt-6.3-astra", base_url="",
                            session_id="s1", quiet_mode=True, verbose_logging=False, log_prefix="",
                            _vprint=lambda *a, **k: None, _emit_status=lambda *a, **k: None,
                            _recover_with_credential_pool=lambda *a, **k: (False, False))
    api_messages = _history(2)
    retry = TurnRetryState()
    recovered, _ = recover_after_classification(
        agent, err, classified, retry, status_code=400, error_context=None, messages=[], api_messages=api_messages,
    )
    assert recovered and _audio_and_text(api_messages)[0] == 1
    again, _ = recover_after_classification(
        agent, err, classified, retry, status_code=400, error_context=None, messages=[], api_messages=api_messages,
    )
    assert not again


def test_compaction_budget_prices_audio_by_duration():
    from agent.compaction.context_compressor import _estimate_msg_budget_tokens

    # ~600 tokens per minute of audio: an 8-minute clip is thousands of tokens, never ~0.
    assert _estimate_msg_budget_tokens(_clip_turn(1)[0]) >= 4_000


def test_compaction_replaces_stale_audio_and_video_groups_with_one_marker_each():
    from agent.audio_eviction_policy import strip_stale_audio_and_video

    video = [
        {"type": "text", "text": "[Video frames from /v/a.mp4 | 2 frames in order; soundtrack attached as audio]"},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}},
        {"type": "input_audio", "input_audio": {"data": "QUFB", "format": "mp3"}},
    ]
    messages = [{"role": "user", "content": [{"type": "text", "text": "see"}, *video]},
                {"role": "assistant", "content": "ok"}, *_clip_turn(2)]
    out = strip_stale_audio_and_video(messages)
    assert [p["type"] for p in out[0]["content"]] == ["text", "text"]
    assert out[0]["content"][1]["text"] == "[video omitted: removed at context compaction; file at /v/a.mp4]"
    assert out[2] is messages[2] and messages[0]["content"][1]["type"] == "text" and len(messages[0]["content"]) == 5


def _turn(path: str, raw: bytes, label: str = "8m00s") -> dict:
    return {"role": "user", "content": [
        {"type": "text", "text": f"listen\n\n[Audio attached at: {path} | {label}]"},
        {"type": "input_audio", "input_audio": {"data": base64.b64encode(raw).decode("ascii"), "format": "mp3"}},
    ]}


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="needs ffmpeg")
def test_one_high_bitrate_clip_is_budgeted_by_its_real_duration(tmp_path, monkeypatch):
    from agent.audio_eviction_policy import audio_part_seconds, retire_outbound_audio

    monkeypatch.setattr(media_input, "_resolve_ffmpeg_tool", shutil.which)
    clip = tmp_path / "talk.mp3"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=440", "-t", "480",
                    "-b:a", "192k", str(clip)], check=True, stdin=subprocess.DEVNULL)
    parts, skipped = media_input.build_native_media_parts("what is this?", audio_paths=[str(clip)])
    assert skipped == [] and f"[Audio attached at: {clip} | 8m00s]" in parts[0]["text"]

    # 8 minutes at 192 kbps: its bytes look like 24 minutes at 64 kbps, but it fits the 20-minute budget.
    sent, retired = retire_outbound_audio([{"role": "user", "content": parts}], set())
    assert retired == 0 and sent[0]["content"][1]["type"] == "input_audio"
    # Without the probed duration (no hint, another process) the MP3 frame header still prices it right.
    monkeypatch.setattr(media_input, "_KNOWN_DURATIONS", type(media_input._KNOWN_DURATIONS)())
    assert 470 <= audio_part_seconds(parts[1]) <= 490


def test_distinct_clips_with_equal_length_and_silent_ends_are_distinct_occurrences():
    from agent.audio_eviction_policy import retire_outbound_audio

    def clip(fill: int) -> bytes:  # same length, same silent head and tail, different middle
        return b"\0" * 100_000 + bytes([fill]) * 1_000 + b"\0" * 100_000

    a, b = clip(1), clip(2)
    history = [_turn("/c/a.mp3", a), _turn("/c/b.mp3", b), _turn("/c/a-again.mp3", a)]
    retired_keys: set[str] = set()
    sent, retired = retire_outbound_audio(history, retired_keys, budget_seconds=600)

    # 24 minutes over a 10-minute budget: both older clips go, the re-sent copy of A (newest) stays.
    assert retired == 2
    assert [p["type"] for m in sent for p in m["content"]] == ["text", "text", "text", "text", "text", "input_audio"]
    # The latch holds per occurrence: the next request keeps A's newest copy and retires nothing new.
    again, count = retire_outbound_audio(history, retired_keys, budget_seconds=600)
    assert count == 2 and again[2]["content"][1]["type"] == "input_audio"


def test_compaction_dropping_older_copies_keeps_the_surviving_clip():
    """Retired older copies of one recording never retire the newest copy once compaction drops them."""
    from agent.audio_eviction_policy import retire_outbound_audio

    clip = {"type": "input_audio", "input_audio": {"data": "QUJD" * 4000, "format": "mp3"}}

    def turn(n):
        return {"role": "user", "content": [{"type": "text", "text": f"turn {n}"}, dict(clip)]}

    retired: set[str] = set()
    history = [turn(1), turn(2), turn(3)]
    seconds = sum(1 for _ in history)  # every copy costs the same; budget fits exactly one
    from agent.media_input import audio_parts_seconds
    one = next(s for _j, s, _k in audio_parts_seconds(history[0]["content"]))
    _, count = retire_outbound_audio(history, retired, budget_seconds=one * 1.5)
    assert count == 2 and seconds == 3
    compacted = [history[-1]]  # compaction summarised the two older turns away
    out, count = retire_outbound_audio(compacted, retired, budget_seconds=one * 1.5)
    assert count == 0 and out[0]["content"][1]["type"] == "input_audio"


def test_ogg_history_stays_on_gemini_and_omits_cleanly_when_switching_to_non_gemini_route():
    ogg_turn = {
        "role": "user",
        "content": [
            {"type": "text", "text": "listen\n\n[Audio attached at: /clips/voice.ogg | 3.0s]"},
            {"type": "input_audio", "input_audio": {"data": base64.b64encode(b"OggS" + b"\1" * 128).decode("ascii"), "format": "ogg"}},
        ],
    }
    mp3_turn = _turn("/clips/clip.mp3", b"\2" * 8_000, label="1.0s")
    history = [ogg_turn, {"role": "assistant", "content": "heard"}, mp3_turn]

    gemini_agent = _Agent("google-ai-ultra", "gpt-6.3-astra", "chat_completions")
    gemini_sent = gemini_agent._prepare_messages_for_non_vision_model(history)
    assert _audio_and_text(gemini_sent)[0] == 2

    openrouter_agent = _Agent("openrouter", "gpt-6.3-astra", "chat_completions")
    openrouter_sent = openrouter_agent._prepare_messages_for_non_vision_model(history)
    count, text = _audio_and_text(openrouter_sent)
    assert count == 1
    assert "[audio omitted: this provider does not accept ogg audio input; file at /clips/voice.ogg]" in text
    assert openrouter_sent[2]["content"][1]["input_audio"]["format"] == "mp3"

"""Quiet one-shot (``hermes chat -Q -q``) attachments: an audio file or
a video named in the prompt is split from the images and prepared as what it is, as in the interactive
turn. It used to reach the image builder, which sent the file's bytes to the model as an image part."""

import base64
import shutil
import subprocess
from types import SimpleNamespace

import pytest

import cli as cli_module
from agent import media_input as mi
from hermes_cli.gateway_agent import GatewayAgent
from hermes_cli.cli_single_query import _route_single_query_images
from hermes_cli.cli_terminal_input import _collect_query_images

PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")
NATIVE = {"agent": {"image_input_mode": "native", "audio_input_mode": "native", "video_input_mode": "native"}}
TEXT = {"agent": {"image_input_mode": "text", "audio_input_mode": "text", "video_input_mode": "text"}}
needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="needs ffmpeg")


@pytest.fixture
def cli(monkeypatch):
    described = []

    def describe(text, images, *, announce=True):
        described.append([str(p) for p in images])
        return f"[described {len(images)}] {text}"

    monkeypatch.setattr(mi, "prepare_video", lambda path, *, include_audio: mi.PreparedMedia(
        "video", str(path), [{"type": "text", "text": f"{mi.VIDEO_GROUP_LABEL_PREFIX}{path} | 1 frame]"},
                             {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,RlJBTUU="}}],
        f"[Video attached at: {path} | 4s]"))
    monkeypatch.setattr(mi, "prepare_audio", lambda path: mi.PreparedMedia(
        "audio", str(path), [{"type": "input_audio", "input_audio": {"data": "QVVESU8=", "format": "wav"}}],
        f"[Audio attached at: {path} | 3s]"))
    return SimpleNamespace(provider="custom", model="local-model", requested_provider="", agent=None,
                           _preprocess_images_with_vision=describe, described=described)


def _config(monkeypatch, cfg):
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: cfg)


def _files(tmp_path):
    clip, note, image = tmp_path / "clip.mp4", tmp_path / "note.wav", tmp_path / "shot.png"
    clip.write_bytes(b"\x00\x00\x00\x18ftypisom not really a video")
    note.write_bytes(b"RIFF....WAVE not really audio")
    image.write_bytes(PNG)
    return clip, note, image


def _urls(parts):
    return [p["image_url"]["url"] for p in parts if p.get("type") == "image_url"]


def _route(cli, prompt, image=None):
    query, attached = _collect_query_images(prompt, image)
    return query, _route_single_query_images(cli, query, query, attached, [])


def test_a_video_named_in_the_prompt_is_sent_as_its_frames_not_as_an_image(cli, tmp_path, monkeypatch):
    _config(monkeypatch, NATIVE)
    clip, _, _ = _files(tmp_path)
    query, parts = _route(cli, f"{clip} what happens?")
    assert query == "what happens?"
    assert _urls(parts) == ["data:image/jpeg;base64,RlJBTUU="]
    raw = base64.b64encode(clip.read_bytes()).decode("ascii")
    assert raw not in str(parts)
    assert parts[0]["type"] == "text" and f"[Video attached at: {clip} | 4s]" in parts[0]["text"]
    assert parts[1]["text"].startswith(mi.VIDEO_GROUP_LABEL_PREFIX)


def test_an_audio_file_named_in_the_prompt_is_sent_as_audio(cli, tmp_path, monkeypatch):
    _config(monkeypatch, NATIVE)
    _, note, _ = _files(tmp_path)
    _, parts = _route(cli, f"{note} transcribe this")
    assert [p["type"] for p in parts] == ["text", "input_audio"]
    assert _urls(parts) == []


def test_a_model_that_takes_no_video_gets_a_path_note_and_no_image_description_of_the_clip(cli, tmp_path, monkeypatch):
    _config(monkeypatch, TEXT)
    clip, _, _ = _files(tmp_path)
    _, sent = _route(cli, f"{clip} what happens?")
    assert sent == f"[The user attached a video at: {clip}]\n\nwhat happens?"
    assert cli.described == []


def test_a_clip_that_cannot_be_prepared_becomes_a_path_note_beside_the_image(cli, tmp_path, monkeypatch):
    _config(monkeypatch, NATIVE)
    clip, _, image = _files(tmp_path)

    def unavailable(path, *, include_audio):
        raise mi.MediaUnavailable("ffmpeg is not installed, so the clip could not be prepared")

    monkeypatch.setattr(mi, "prepare_video", unavailable)
    _, parts = _route(cli, f"{clip} compare them", str(image))
    assert len(_urls(parts)) == 1
    assert parts[0]["text"].startswith(f"[The user attached a video at: {clip}]\n\n")


def test_a_text_mode_image_beside_a_native_clip_is_described_not_dropped(cli, tmp_path, monkeypatch):
    _config(monkeypatch, {"agent": {**NATIVE["agent"], "image_input_mode": "text"}})
    clip, _, image = _files(tmp_path)
    _, parts = _route(cli, f"{clip} compare them", str(image))
    assert cli.described == [[str(image)]]
    assert parts[0]["text"].startswith("[described 1] compare them") and _urls(parts) == ["data:image/jpeg;base64,RlJBTUU="]


def test_a_route_whose_wire_has_no_audio_part_gets_a_path_note_before_the_agent_exists(cli, tmp_path, monkeypatch):
    _config(monkeypatch, NATIVE)
    _, note, _ = _files(tmp_path)
    cli.api_mode = "anthropic_messages"
    _, sent = _route(cli, f"{note} transcribe this")
    assert sent == f"[The user attached an audio file at: {note}]\n\ntranscribe this"


def test_images_alone_route_as_before(cli, tmp_path, monkeypatch):
    _, _, image = _files(tmp_path)
    _config(monkeypatch, NATIVE)
    _, parts = _route(cli, "what is this?", str(image))
    assert [p["type"] for p in parts] == ["text", "image_url"]
    link = "https://example.com/a.png"
    assert _urls(_route_single_query_images(cli, "see both", "see both", [image], [link]))[1:] == [link]
    _config(monkeypatch, TEXT)
    _, sent = _route(cli, "what is this?", str(image))
    assert sent == "[described 1] what is this?"
    assert _route_single_query_images(cli, "see the link", "see the link", [], ["https://example.com/a.png"]) == "see the link"


def test_quiet_one_shot_registers_the_clip_so_the_gateway_agent_stages_the_file(cli, tmp_path, monkeypatch):
    """Gateway-backed runs stage only files registered with ``set_turn_attachments``; without it the
    clip's frames are dropped and the model gets the bare ``[Video attached at: …]`` line."""
    _config(monkeypatch, NATIVE)
    clip, _, _ = _files(tmp_path)
    staged, ran = [], []

    def call(method, **params):
        staged.append((method, params.get("filename")))
        return {"path": "/owner/cache/1", "mime": "video/mp4"}

    agent = SimpleNamespace(connection=SimpleNamespace(call=call), session_id="s")
    agent.set_turn_attachments = lambda paths: GatewayAgent.set_turn_attachments(agent, paths)
    the_cli = cli_module.HermesCLI.__new__(cli_module.HermesCLI)
    the_cli.session_id, the_cli.agent, the_cli.model, the_cli.provider, the_cli.requested_provider = "s", agent, "local-model", "custom", ""
    the_cli._active_agent_route_signature = None
    the_cli._claim_active_session = lambda *a, **k: True
    the_cli._ensure_runtime_credentials = lambda: True
    the_cli._resolve_turn_agent_config = lambda q: {"signature": None, "model": "local-model", "runtime": {}}
    the_cli._init_agent = lambda **k: True
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    monkeypatch.setattr(cli_module, "_should_seed_interactive", lambda *a, **k: False)
    monkeypatch.setattr(cli_module, "_configure_quiet_agent", lambda a: None)
    monkeypatch.setattr("hermes_cli.observability.shared_metrics_startup.record_cli_one_shot_ready", lambda: None)

    def run(the_cli, effective_query, emitter=None):
        ran.append(GatewayAgent._stage_content_parts(the_cli.agent, effective_query))
        raise SystemExit(0)

    monkeypatch.setattr(cli_module, "_run_quiet_single_query", run)
    with pytest.raises(SystemExit):
        cli_module._run_single_query_mode(the_cli, f"{clip} what happens?", None, True, True)

    assert staged == [("media.attach_bytes", "clip.mp4")]
    assert ran == [("what happens?", [{"path": "/owner/cache/1", "mime": "video/mp4"}])]


@needs_ffmpeg
def test_a_real_clip_goes_out_as_jpeg_frames(tmp_path, monkeypatch):
    monkeypatch.setattr(mi, "_resolve_ffmpeg_tool", shutil.which)
    _config(monkeypatch, NATIVE)
    clip = tmp_path / "clip.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=blue:s=160x90:d=2:r=10", "-pix_fmt", "yuv420p", str(clip)],
                   check=True, stdin=subprocess.DEVNULL)
    plain = SimpleNamespace(provider="custom", model="local-model", requested_provider="", agent=None)
    query, attached = _collect_query_images(f"{clip} what happens?", None)
    parts = _route_single_query_images(plain, query, query, attached, [])
    urls = _urls(parts)
    assert urls and all(u.startswith("data:image/jpeg;base64,") for u in urls)
    assert all(base64.b64decode(u.split(",", 1)[1])[:2] == b"\xff\xd8" for u in urls)

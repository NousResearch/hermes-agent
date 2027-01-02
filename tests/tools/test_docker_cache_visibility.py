"""Agent file hints follow Docker's automatic cache mounts."""

import pytest

from agent.context_references import preprocess_context_references
from gateway.platforms.base import CachedMedia
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import _build_media_placeholder
from gateway.run_inbound import GatewayInboundMixin
from gateway.run_inbound_transcription import GatewayInboundTranscriptionMixin, transcript_note
from terminal_backends import credential_files
from terminal_backends.terminal_scope import bind_terminal_task
from tests.terminal_backends.test_docker_environment import _make_dummy_env, _mock_subprocess_run, docker_env
from tools import terminal_tool
from tools.results import archive_list_for_summary


@pytest.fixture(params=[False, True])
def launch(request, tmp_path, monkeypatch):
    home = tmp_path / "profile"
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_CONTAINER_PERSISTENT", str(request.param).lower())
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    calls = _mock_subprocess_run(monkeypatch)
    env = _make_dummy_env(persistent_filesystem=request.param, persist_across_processes=False)
    args = next(cmd for cmd, _ in calls if cmd[1] == "run")
    with bind_terminal_task("parent"):
        key = terminal_tool._resolve_container_task_id("parent")
        monkeypatch.setattr(terminal_tool, "_active_environments", {key: env})
        yield home, args, request.param


@pytest.mark.parametrize("kind,folder", [
    ("paste", "composer-pastes"), ("binary", "attachments"), ("inline", "attachments"),
    ("document", "cache/documents"), ("pdf", "cache/documents"), ("included", "cache/documents"),
    ("audio", "cache/audio"), ("video", "cache/videos"), ("observed", "cache/documents"),
    ("placeholder", "cache/documents"), ("voice", "cache/audio"), ("failed", "cache/audio"),
    ("summary", "cache/pruned"),
])
def test_cache_hint_follows_launch(launch, kind, folder):
    home, args, persistent = launch
    path = home / folder / ("large.pdf" if kind in {"binary", "pdf"} else "large.txt")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"%PDF-1.0\x00" if path.suffix == ".pdf" else b"included line\n" * (1 if kind == "inline" else 1600))
    raw = str(path)
    event = MessageEvent(text="Check", message_type=MessageType.DOCUMENT, media_urls=[raw],
                         media_types=["application/pdf" if kind == "pdf" else "text/plain"],
                         media_text_inlined=[kind == "included"])
    if kind in {"paste", "binary", "inline"}:
        message = preprocess_context_references(f"Check @file:{path}", cwd=home, context_length=1000).message
        if kind == "inline":
            assert "included line" in message
    elif kind in {"audio", "video"}:
        message = GatewayInboundMixin._prepend_inbound_media_file_notes(
            "Check", [raw] if kind == "audio" else [], [raw] if kind == "video" else [])
    elif kind in {"observed", "placeholder", "voice", "failed", "summary"}:
        render = {
            "observed": CachedMedia(raw, "text/plain", "document", path.name).context_note,
            "placeholder": lambda: _build_media_placeholder(event),
            "voice": lambda: transcript_note("spoken", raw),
            "failed": lambda: GatewayInboundTranscriptionMixin._untranscribed_audio_note(raw),
            "summary": lambda: archive_list_for_summary({f"{folder}/{path.name}"}, []),
        }
        message = render[kind]()
        if kind == "voice":
            assert "spoken" in message
    else:
        message = GatewayInboundMixin._prepend_inbound_document_notes(event, "included line")
        assert "included line" in message
    root = f"/root/.hermes/{folder}"
    assert (f"{path.parent}:{root}:ro" in args) is persistent
    if persistent:
        assert (raw if kind in {"inline", "placeholder"} else f"{root}/{path.name}") in message
    else:
        assert raw not in message and root not in message
        assert not any(hint in message for hint in ("Use read_file", "Read the cached file", "extract the document", "saved at:"))
        assert not message if kind == "summary" else kind == "inline" or "unavailable" in message


def test_skipped_cache_mount_stays_unavailable(tmp_path, monkeypatch):
    home = tmp_path / "profile"
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_CONTAINER_PERSISTENT", "true")
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    _mock_subprocess_run(monkeypatch)
    with monkeypatch.context() as m:
        m.setattr(credential_files, "get_cache_directory_mounts", list)
        env = _make_dummy_env(persistent_filesystem=True, persist_across_processes=False)
    with bind_terminal_task("parent"):
        key = terminal_tool._resolve_container_task_id("parent")
        monkeypatch.setattr(terminal_tool, "_active_environments", {key: env})
        import json
        from agent.subagents.live_log import show_transcript_paths
        from tools.image_generation_tool import _postprocess_image_generate_result

        image = home / 'cache/generated/output.png'
        image.parent.mkdir(parents=True, exist_ok=True)
        image.touch()
        result = json.loads(_postprocess_image_generate_result(json.dumps({'success': True, 'image': str(image)}), task_id='parent'))
        assert 'agent_visible_image' not in result and result['image'] == str(image)
        assert not show_transcript_paths()
        path = home / "attachments" / "large.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("line\n" * 1600)
        message = preprocess_context_references(f"Check @file:{path}", cwd=home, context_length=1000).message
        assert "unavailable" in message and "read_file" not in message

@pytest.mark.asyncio
async def test_voice_without_transcription(launch, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    home, _, persistent = launch
    path = home / "cache/audio/clip.ogg"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"OggS")
    runner = GatewayInboundTranscriptionMixin()
    runner.config = SimpleNamespace(stt_enabled=False)
    monkeypatch.setattr("gateway.run._probe_audio_duration", AsyncMock(return_value="00:04"))
    message, _ = await runner._enrich_message_with_transcription("Check", [str(path)])
    assert "00:04" in message and "Check" in message
    if persistent:
        assert str(path) in message
    else:
        assert str(path) not in message and "unavailable" in message


def test_routed_attachment_note_before_launch(tmp_path, monkeypatch):
    from gateway.run_inbound_media import rehome_inbound_media
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    launch = tmp_path / "profile"
    path = launch / "cache/documents/report.pdf"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"%PDF")
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_CONTAINER_PERSISTENT", "false")
    event = MessageEvent(text=f"[document saved at: {path}]", message_type=MessageType.DOCUMENT,
                         media_urls=[str(path)], media_types=["application/pdf"])
    event._gateway_pending_stt_text = f"[User sent audio: {path}]"
    token = set_hermes_home_override(launch / "profiles/second")
    try:
        rehome_inbound_media(event)
        for note in (event.text, event._gateway_pending_stt_text):
            assert "unavailable" in note and "cache/documents" not in note
    finally:
        reset_hermes_home_override(token)

def test_document_before_first_terminal_call(tmp_path, monkeypatch):
    monkeypatch.setattr(terminal_tool, "_terminal_config_bridge_attempted", False)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CONTAINER_PERSISTENT", "true")
    (tmp_path / "config.yaml").write_text("terminal:\n  backend: docker\n  container_persistent: false\n")
    path = tmp_path / "cache/documents/upload.txt"
    path.parent.mkdir(parents=True)
    path.write_text("sample")
    event = MessageEvent(text="Check", message_type=MessageType.DOCUMENT,
                         media_urls=[str(path)], media_types=["text/plain"])
    message = GatewayInboundMixin._prepend_inbound_document_notes(event, event.text)
    assert "unavailable" in message and "cache/documents" not in message

def test_ssh_root_image_keeps_remote_home(monkeypatch, tmp_path):
    import json
    from types import SimpleNamespace

    from tools import image_generation_tool

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TERMINAL_ENV", "ssh")
    env = SimpleNamespace(_remote_home="/root")
    monkeypatch.setattr(image_generation_tool, "_active_terminal_env", lambda task_id: env)
    image = tmp_path / "cache/generated/output.png"
    image.parent.mkdir(parents=True)
    image.touch()
    result = image_generation_tool._postprocess_image_generate_result(json.dumps({"success": True, "image": str(image)}))
    assert json.loads(result)["agent_visible_image"] == "/root/.hermes/cache/generated/output.png"

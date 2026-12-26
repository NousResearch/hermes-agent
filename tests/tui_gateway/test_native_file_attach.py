"""Tests for direct-to-model audio, video, and PDF routing in TUI/Desktop turns."""
from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agent.native_media_refs import (
    attach_native_media_parts,
    collect_turn_native_media,
    mask_handled_file_refs,
    merge_masked_context_expansion,
    stage_native_media_candidate,
)

_TINY_PDF = b"%PDF-1.4\n1 0 obj << /Type /Catalog >> endobj\ntrailer << /Root 1 0 R >>\n%%EOF\n"
_TINY_WAV = b"RIFF\x24\x00\x00\x00WAVEfmt "
_TINY_MP4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00"


def _make_session() -> dict:
    return {"history_lock": threading.Lock()}


def _make_agent(provider: str = "gemini", model: str = "gemini-2.5-flash", api_mode: str = "") -> SimpleNamespace:
    return SimpleNamespace(
        provider=provider,
        model=model,
        base_url="",
        api_mode=api_mode,
        requested_provider=provider,
    )


def test_staged_audio_video_pdf_attach_natively_and_skip_unreferenced(tmp_path: Path):
    wav = tmp_path / "voice.wav"
    wav.write_bytes(_TINY_WAV)
    mp4 = tmp_path / "demo.mp4"
    mp4.write_bytes(_TINY_MP4)
    pdf = tmp_path / "spec.pdf"
    pdf.write_bytes(_TINY_PDF)
    removed = tmp_path / "removed.mp4"
    removed.write_bytes(_TINY_MP4)
    txt = tmp_path / "notes.txt"
    txt.write_text("hello", encoding="utf-8")

    session = _make_session()
    stage_native_media_candidate(session, "attachments/voice.wav", wav)
    stage_native_media_candidate(session, "attachments/demo.mp4", mp4)
    stage_native_media_candidate(session, "attachments/spec.pdf", pdf)
    stage_native_media_candidate(session, "attachments/removed.mp4", removed)
    stage_native_media_candidate(session, "attachments/notes.txt", txt)
    assert "attachments/notes.txt" not in session["staged_native_media"]

    prompt = "Analyze @file:attachments/voice.wav @file:attachments/demo.mp4 @file:attachments/spec.pdf"
    agent = _make_agent("gemini", "gemini-2.5-flash")
    with patch("hermes_cli.config.load_config", return_value={}):
        parts, notes, handled = collect_turn_native_media(agent, session, prompt, tmp_path)

    assert [p["type"] for p in parts] == ["audio", "video_url", "document"]
    assert parts[0]["mime_type"] == "audio/wav"
    assert parts[1]["video_url"]["url"].startswith("data:video/mp4;base64,")
    assert parts[2]["filename"] == "spec.pdf"
    assert len(notes) == 3
    assert len(handled) == 3
    # Removed chip stays untouched and was never attached
    assert "attachments/removed.mp4" in session["staged_native_media"]

    run_msg = attach_native_media_parts(prompt, parts, notes)
    assert isinstance(run_msg, list)
    assert run_msg[0]["type"] == "text"
    assert "Attached video natively: demo.mp4" in run_msg[0]["text"]
    assert [p["type"] for p in run_msg[1:]] == ["audio", "video_url", "document"]


def test_auxiliary_and_text_modes_fall_back_to_tools(tmp_path: Path):
    mp4 = tmp_path / "demo.mp4"
    mp4.write_bytes(_TINY_MP4)
    wav = tmp_path / "voice.wav"
    wav.write_bytes(_TINY_WAV)
    pdf = tmp_path / "spec.pdf"
    pdf.write_bytes(_TINY_PDF)

    session = _make_session()
    stage_native_media_candidate(session, "attachments/demo.mp4", mp4)
    stage_native_media_candidate(session, "attachments/voice.wav", wav)
    stage_native_media_candidate(session, "attachments/spec.pdf", pdf)

    prompt = "@file:attachments/demo.mp4 @file:attachments/voice.wav @file:attachments/spec.pdf"
    agent = _make_agent("gemini", "gemini-2.5-flash")
    cfg = {"agent": {"video_input_mode": "auxiliary", "audio_input_mode": "auxiliary", "pdf_input_mode": "text"}}
    with patch("hermes_cli.config.load_config", return_value=cfg):
        parts, notes, handled = collect_turn_native_media(agent, session, prompt, tmp_path)

    assert parts == []
    assert notes == []
    assert handled == set()


def test_mixed_native_media_and_code_ref_masking_preserves_original_prompt(tmp_path: Path):
    mp4 = tmp_path / "demo.mp4"
    mp4.write_bytes(_TINY_MP4)
    py_file = tmp_path / "app.py"
    py_file.write_text("print('hi')\n", encoding="utf-8")

    session = _make_session()
    stage_native_media_candidate(session, "demo.mp4", mp4)
    prompt = "Compare @file:demo.mp4 with @file:app.py"
    agent = _make_agent("gemini", "gemini-4-neon")
    with patch("hermes_cli.config.load_config", return_value={}):
        parts, _, handled = collect_turn_native_media(agent, session, prompt, tmp_path)

    assert len(parts) == 1 and parts[0]["type"] == "video_url"
    masked = mask_handled_file_refs(prompt, handled)
    assert "@file:demo.mp4" not in masked
    assert "@file:app.py" in masked

    expanded = f"{masked.strip()}\n\n--- Attached Context ---\n\n📄 @file:app.py\n```python\nprint('hi')\n```"
    merged = merge_masked_context_expansion(prompt, masked, expanded)
    assert merged.startswith(prompt)
    assert "📄 @file:app.py" in merged
    assert "binary file" not in merged


def test_direct_workspace_media_ref_works_and_blocks_traversal(tmp_path: Path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    inside = workspace / "clip.mp4"
    inside.write_bytes(_TINY_MP4)
    outside = tmp_path / "secret.mp4"
    outside.write_bytes(_TINY_MP4)

    session = _make_session()
    agent = _make_agent("gemini", "gemini-2.5-flash")
    with patch("hermes_cli.config.load_config", return_value={}):
        parts_in, _, handled_in = collect_turn_native_media(agent, session, "Watch @file:clip.mp4", workspace)
        parts_out, _, handled_out = collect_turn_native_media(agent, session, "Watch @file:../secret.mp4", workspace)

    assert len(parts_in) == 1 and parts_in[0]["type"] == "video_url"
    assert len(handled_in) == 1
    assert parts_out == []
    assert handled_out == set()


def test_youtube_url_ref_attaches_natively_and_masks_only_youtube(tmp_path: Path):
    session = _make_session()
    agent = _make_agent("gemini", "gemini-2.5-flash")
    prompt = "Watch @url:https://youtu.be/OZ_oCpKYQJ0 and @url:https://example.com"
    with patch("hermes_cli.config.load_config", return_value={}), \
         patch("tools.context.host_feature_enabled", return_value=True), \
         patch("tools.website_policy.check_website_access", return_value=None):
        parts, notes, handled = collect_turn_native_media(agent, session, prompt, tmp_path)

    assert parts == [{"type": "video_url", "video_url": {"url": "https://www.youtube.com/watch?v=OZ_oCpKYQJ0"}}]
    assert len(notes) == 1
    assert "Attached video natively: https://www.youtube.com/watch?v=OZ_oCpKYQJ0" in notes[0]
    assert len(handled) == 1
    masked = mask_handled_file_refs(prompt, handled)
    assert "youtu.be" not in masked
    assert "@url:https://example.com" in masked


def test_youtube_url_ref_skips_when_auxiliary_or_policy_blocked(tmp_path: Path):
    session = _make_session()
    agent = _make_agent("gemini", "gemini-2.5-flash")
    prompt = "Watch @url:https://www.youtube.com/watch?v=OZ_oCpKYQJ0"

    with patch("hermes_cli.config.load_config", return_value={"agent": {"video_input_mode": "auxiliary"}}):
        parts_aux, _, handled_aux = collect_turn_native_media(agent, session, prompt, tmp_path)
    assert parts_aux == []
    assert handled_aux == set()

    with patch("hermes_cli.config.load_config", return_value={}), \
         patch("tools.context.host_feature_enabled", return_value=True), \
         patch("tools.website_policy.check_website_access", return_value={"message": "blocked"}):
        parts_blk, _, handled_blk = collect_turn_native_media(agent, session, prompt, tmp_path)
    assert parts_blk == []
    assert handled_blk == set()


def test_secret_pdf_ref_skips_native_attach_and_leaves_ref_unmasked(tmp_path: Path):
    from agent.native_media_refs import materialize_native_media_records

    secret_pdf = tmp_path / "secret.pdf"
    secret_pdf.write_bytes(b"%PDF-1.4\n(AKIAIOSFODNN7EXAMPLE)\n%%EOF\n")
    clean_pdf = tmp_path / "clean.pdf"
    clean_pdf.write_bytes(b"%PDF-1.4\n(quarterly revenue summary)\n%%EOF\n")

    session = _make_session()
    agent = _make_agent("gemini", "gemini-2.5-flash")
    prompt = "Compare @file:clean.pdf and @file:secret.pdf"

    with patch("hermes_cli.config.load_config", return_value={}):
        parts, notes, handled = collect_turn_native_media(agent, session, prompt, tmp_path)

    assert len(parts) == 1
    assert parts[0]["type"] == "document" and parts[0]["filename"] == "clean.pdf"
    assert len(notes) == 1 and "clean.pdf" in notes[0]
    masked = mask_handled_file_refs(prompt, handled)
    assert "@file:clean.pdf" not in masked
    assert "@file:secret.pdf" in masked

    # Defense-in-depth: direct materialization also rejects a secret-bearing PDF
    mat_parts, mat_skipped = materialize_native_media_records(
        [{"kind": "document", "path": str(secret_pdf), "mime_type": "application/pdf", "filename": "secret.pdf"}]
    )
    assert mat_parts == []
    assert len(mat_skipped) == 1


def test_file_ref_native_media_enforces_aggregate_byte_cap(tmp_path: Path):
    from agent.native_media_refs import resolve_native_media_file_refs

    wav_header = b"RIFF\x24\x00\x00\x00WAVEfmt "
    for name in ("a.wav", "b.wav", "c.wav"):
        (tmp_path / name).write_bytes(wav_header + (b"\x00" * 384))  # 400 bytes each

    prompt = "Listen to @file:a.wav @file:b.wav @file:c.wav"
    flags = {"audio": True, "video": False, "document": False}
    queued, handled = resolve_native_media_file_refs(
        prompt, tmp_path, flags, max_attachments=8, max_total_bytes=900,
    )
    assert [q["filename"] for q in queued] == ["a.wav", "b.wav"]
    masked = mask_handled_file_refs(prompt, handled)
    assert "@file:a.wav" not in masked and "@file:b.wav" not in masked
    assert "@file:c.wav" in masked


def test_collect_turn_native_media_unmasks_span_when_materialization_skips(tmp_path: Path):
    clean_pdf = tmp_path / "clean.pdf"
    clean_pdf.write_bytes(b"%PDF-1.4\n(ok)\n%%EOF\n")
    flaky_pdf = tmp_path / "flaky.pdf"
    flaky_pdf.write_bytes(b"%PDF-1.4\n(ok2)\n%%EOF\n")

    session = _make_session()
    agent = _make_agent("gemini", "gemini-2.5-flash")
    prompt = "Read @file:clean.pdf and @file:flaky.pdf"

    from agent import native_media_refs as nmr
    real_mat = nmr.materialize_native_media_records

    def _skip_flaky(records, **kwargs):
        kept = [r for r in records if r.get("filename") != "flaky.pdf"]
        skipped = [r for r in records if r.get("filename") == "flaky.pdf"]
        parts, more_skipped = real_mat(kept, **kwargs)
        return parts, [*skipped, *more_skipped]

    with patch("hermes_cli.config.load_config", return_value={}),          patch("agent.native_media_refs.materialize_native_media_records", side_effect=_skip_flaky):
        parts, notes, handled = collect_turn_native_media(agent, session, prompt, tmp_path)

    assert len(parts) == 1 and parts[0]["filename"] == "clean.pdf"
    assert len(notes) == 1 and "clean.pdf" in notes[0]
    masked = mask_handled_file_refs(prompt, handled)
    assert "@file:clean.pdf" not in masked
    assert "@file:flaky.pdf" in masked


def test_collect_turn_native_media_split_routes_local_av_to_upstream_and_keeps_pdf_and_youtube(tmp_path: Path):
    from agent.native_media_refs import collect_turn_native_media_split

    mp4 = tmp_path / "clip.mp4"
    mp4.write_bytes(_TINY_MP4)
    wav = tmp_path / "voice.wav"
    wav.write_bytes(_TINY_WAV)
    pdf = tmp_path / "clean.pdf"
    pdf.write_bytes(_TINY_PDF)
    secret_pdf = tmp_path / "secret.pdf"
    secret_pdf.write_bytes(b"%PDF-1.4\n(sk-ant-api03-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA)\n%%EOF\n")

    session = _make_session()
    agent = _make_agent("gemini", "gemini-2.5-flash")
    prompt = (
        "Check @file:clip.mp4 @file:voice.wav @file:clean.pdf @file:secret.pdf "
        "@url:https://youtu.be/dQw4w9WgXcQ"
    )
    with (
        patch("hermes_cli.config.load_config", return_value={}),
        patch("agent.native_media_refs._upstream_media_input_takes", return_value={"audio": True, "video": True}),
    ):
        av_paths, other_parts, other_notes, handled = collect_turn_native_media_split(
            agent, session, prompt, tmp_path
        )

    assert av_paths == [str(wav.resolve()), str(mp4.resolve())]
    assert [p["type"] for p in other_parts] == ["document", "video_url"]
    assert other_parts[0]["filename"] == "clean.pdf"
    assert other_parts[1]["video_url"]["url"] == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    assert len(other_notes) == 2
    masked = mask_handled_file_refs(prompt, handled)
    assert "@file:clip.mp4" not in masked
    assert "@file:voice.wav" not in masked
    assert "@file:clean.pdf" not in masked
    assert "@url:https://youtu.be/dQw4w9WgXcQ" not in masked
    # Secret PDF fails closed and remains unmasked (never attached natively)
    assert "@file:secret.pdf" in masked

    # Important #6: when upstream media_input does NOT recognize an unlisted Gemini model,
    # collect_turn_native_media_split materializes local AV directly instead of dropping it
    with (
        patch("hermes_cli.config.load_config", return_value={}),
        patch("agent.native_media_refs._upstream_media_input_takes", return_value={"audio": False, "video": False}),
    ):
        av_fallback, direct_parts, _, _ = collect_turn_native_media_split(
            agent, session, "Check @file:clip.mp4 @file:voice.wav", tmp_path
        )
    assert av_fallback == []
    assert [p["type"] for p in direct_parts] == ["video_url", "audio"]


def test_staged_native_media_enforces_reference_path_allowlist(tmp_path: Path, monkeypatch):
    """Finding #4: staged_entries must enforce _ensure_reference_path_allowed (e.g. ~/.ssh, skills/.hub),
    not just _is_secret_file_arg, even when cwd is HOME and file.attach staged the path in place."""
    from agent.native_media_refs import resolve_native_media_file_refs

    fake_home = tmp_path / "home"
    ssh_dir = fake_home / ".ssh"
    ssh_dir.mkdir(parents=True)
    ssh_pdf = ssh_dir / "keys.pdf"
    ssh_pdf.write_bytes(_TINY_PDF)

    monkeypatch.setenv("HOME", str(fake_home))
    staged = {
        ".ssh/keys.pdf": {
            "path": str(ssh_pdf),
            "filename": "keys.pdf",
            "kind": "document",
            "mime_type": "application/pdf",
        }
    }
    flags = {"audio": True, "video": True, "document": True}
    queued, spans = resolve_native_media_file_refs(
        "Read @file:.ssh/keys.pdf", fake_home, flags, staged_entries=staged,
    )
    assert queued == []
    assert spans == set()


def test_tui_file_ref_video_persist_preserves_video_group_label_and_mixed_doc_projection(tmp_path: Path):
    """Findings #1 and #6:
    (1) _invoke_agent passes st.routed_attachments (including @file: native_av_paths) to _persist_turn_message
        so VIDEO_GROUP_LABEL_PREFIX and [Video attached at: ...] are NOT stripped on persistence.
    (6) _user_media_display_text preserves [document: ...] and standalone YouTube [video] labels beside video hints."""
    from agent.media_input import VIDEO_GROUP_LABEL_PREFIX
    from tui_gateway import prompt_turn, server
    from tui_gateway.session_history import _user_media_display_text

    mp4 = tmp_path / "clip.mp4"
    mp4.write_bytes(_TINY_MP4)
    video_run_msg = [
        {"type": "text", "text": f"Watch @file:clip.mp4\n\n[Video attached at: {mp4} | 5.0s]"},
        {"type": "document", "mime_type": "application/pdf", "data": "JVBERi0=", "filename": "slides.pdf"},
        {"type": "video_url", "video_url": {"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"}},
        {"type": "text", "text": f"{VIDEO_GROUP_LABEL_PREFIX}{mp4} | 2 frames in order, one every 2.5s; no soundtrack]"},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,/9j/4AAQ"}},
    ]

    captured: dict = {}

    class _FakeAgent:
        provider = "gemini"
        model = "gemini-2.5-flash"
        session_id = "s-av-persist"

        def run_conversation(self, user_message, **kwargs):
            captured["user_message"] = user_message
            captured["persist_user_message"] = kwargs.get("persist_user_message")
            return {"final_response": "ok", "messages": []}

    session = {
        "session_key": "s-av-persist",
        "history": [],
        "history_lock": threading.Lock(),
        "transport": None,
    }
    st = prompt_turn._TurnRun(_FakeAgent(), None, None, receipt_committed=True)
    st.routed_attachments = [str(mp4)]

    with (
        patch.object(server, "_is_bot_mode_session", return_value=False),
        patch.object(server, "_load_interim_assistant_messages", return_value=False),
        patch.object(server, "_adopt_submit_user_row", return_value=None),
        patch.object(server, "_start_usage_ticker", return_value=(threading.Event(), SimpleNamespace(join=lambda: None))),
        patch("agent.media_input._resolve_ffmpeg_tool", return_value=None),
    ):
        server._invoke_agent(
            "s-av-persist", session, st, "Watch @file:clip.mp4", video_run_msg, None, [], None, None,
            persist_run_message=video_run_msg,
        )

    persisted = captured["persist_user_message"]
    assert persisted == video_run_msg
    assert any(
        isinstance(p, dict) and p.get("type") == "text" and p["text"].startswith(VIDEO_GROUP_LABEL_PREFIX)
        for p in persisted
    )

    # Finding #6: _user_media_display_text keeps video hint + [document: slides.pdf] + standalone [video],
    # without duplicating frames inside the video group.
    projected = _user_media_display_text(video_run_msg)
    assert projected is not None
    assert f"[Video attached at: {mp4} | 5.0s]" in projected
    assert "[document: slides.pdf]" in projected
    assert projected.count("[video]") == 1
    assert "data:image/jpeg;base64," not in projected

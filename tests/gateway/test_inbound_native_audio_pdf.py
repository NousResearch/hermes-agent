"""Contract tests for gateway inbound native audio & PDF routing and TurnRunner materialization."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from gateway.run_inbound import GatewayInboundMixin
from gateway.run_turn_runner import TurnRunner
from gateway.session_state import PersistentState

_TINY_PDF = b"%PDF-1.4\n1 0 obj << /Type /Catalog >> endobj\ntrailer << /Root 1 0 R >>\n%%EOF\n"


def test_gateway_inbound_native_audio_pdf_auto_and_spoof_rejection(tmp_path: Path):
    pdf_path = tmp_path / "invoice.pdf"
    pdf_path.write_bytes(_TINY_PDF)
    wav_path = tmp_path / "clip.wav"
    wav_path.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
    spoof_audio = tmp_path / "fake.mp3"
    spoof_audio.write_text("<html>not audio</html>", encoding="utf-8")

    class _FakeRunner(GatewayInboundMixin):
        def __init__(self, provider: str, model: str):
            self._provider = provider
            self._model = model
            self._st = SimpleNamespace(persistent=PersistentState())

        def _resolve_session_agent_runtime(self, *, source, session_key):
            return self._model, {"provider": self._provider, "base_url": "", "requested_provider": self._provider}

        def _session_state(self, session_key):
            return self._st

        def _peek_session_state(self, session_key):
            return self._st

    event = SimpleNamespace(
        media_urls=[str(wav_path), str(pdf_path), str(spoof_audio)],
        media_types=["audio/x-wav", "application/pdf", "audio/mpeg"],
        media_filenames=["clip.wav", "invoice.pdf", "fake.mp3"],
    )
    # Default empty config {} activates native audio & PDF on solstice/gemini-4-neon
    with patch("hermes_cli.config.load_config", return_value={}):
        runner = _FakeRunner("solstice", "gemini-4-neon")
        rem_audio, native_pdfs = runner._route_inbound_native_audio_and_pdfs(
            event, None, "s1", [str(wav_path), str(spoof_audio)]
        )
        # Valid WAV is queued with normalized audio/wav; HTML-spoofed fake.mp3 stays on fallback
        assert rem_audio == [str(spoof_audio)]
        assert native_pdfs == {str(pdf_path)}
        queued = runner._consume_pending_native_media_attachments("s1")
        assert [(q["kind"], q["mime_type"]) for q in queued] == [("audio", "audio/wav"), ("document", "application/pdf")]
        assert runner._consume_pending_native_media_attachments("s1") == []

        # Non-native model leaves both audio_file_paths and PDFs on fallback path
        ds = _FakeRunner("deepseek", "deepseek-chat")
        rem_audio_ds, native_pdfs_ds = ds._route_inbound_native_audio_and_pdfs(
            event, None, "s2", [str(wav_path)]
        )
        assert rem_audio_ds == [str(wav_path)]
        assert native_pdfs_ds == set()

        # Anthropic user-turn PDFs and Gemini 2.5 user-turn audio+PDFs route natively
        ant = _FakeRunner("anthropic", "claude-sonnet-4-5")
        rem_audio_ant, native_pdfs_ant = ant._route_inbound_native_audio_and_pdfs(
            event, None, "s3", [str(wav_path)]
        )
        assert rem_audio_ant == [str(wav_path)]
        assert native_pdfs_ant == {str(pdf_path)}

        g25 = _FakeRunner("gemini", "gemini-2.5-pro")
        rem_audio_25, native_pdfs_25 = g25._route_inbound_native_audio_and_pdfs(
            event, None, "s4", [str(wav_path)]
        )
        assert rem_audio_25 == []
        assert native_pdfs_25 == {str(pdf_path)}


def test_turn_runner_native_media_materialization(tmp_path: Path):
    pdf_path = tmp_path / "doc.pdf"
    pdf_path.write_bytes(_TINY_PDF)
    wav_path = tmp_path / "voice.wav"
    wav_path.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")

    fake_runner = SimpleNamespace(
        _consume_pending_native_image_paths=lambda sid: [],
        _consume_pending_native_media_attachments=lambda sid: [
            {"kind": "audio", "path": str(wav_path), "mime_type": "audio/x-wav", "filename": "voice.wav"},
            {"kind": "document", "path": str(pdf_path), "mime_type": "application/pdf", "filename": "doc.pdf"},
        ],
    )
    tr = object.__new__(TurnRunner)
    tr._runner = fake_runner
    tr._ctx = SimpleNamespace(session_key="s1", message="Check attachments")
    out = tr._native_image_run_message()
    assert isinstance(out, list) and len(out) == 3
    assert out[1]["type"] == "audio" and out[1]["mime_type"] == "audio/wav"
    assert out[2]["type"] == "document" and out[2]["filename"] == "doc.pdf"

    # Missing file at materialization time emits a fallback path note instead of silently vanishing
    missing_runner = SimpleNamespace(
        _consume_pending_native_image_paths=lambda sid: [],
        _consume_pending_native_media_attachments=lambda sid: [
            {"kind": "document", "path": str(tmp_path / "gone.pdf"), "mime_type": "application/pdf", "filename": "gone.pdf"},
        ],
    )
    tr._runner = missing_runner
    tr._ctx = SimpleNamespace(session_key="s1", message="Summarize")
    fb = tr._native_image_run_message()
    assert isinstance(fb, str) and "gone.pdf" in fb and "Summarize" in fb


def test_gateway_native_media_preserves_fallback_notice_api_mode_mime_and_dedupe(tmp_path: Path):
    from gateway.run_inbound_native_media import prepare_inbound_native_audio_and_pdfs

    wav = tmp_path / "a.wav"
    wav.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
    blob_pdf = tmp_path / "cached_blob_no_ext"
    blob_pdf.write_bytes(_TINY_PDF)
    dup_pdf = tmp_path / "dup.pdf"
    dup_pdf.write_bytes(_TINY_PDF)

    calls: list[bool] = []

    class _NoticeRunner(GatewayInboundMixin):
        def __init__(self, provider: str, model: str, api_mode: str = "chat_completions"):
            self._provider = provider
            self._model = model
            self._api_mode = api_mode
            self._pre_agent_fallback_notice = "KEEP_ME"

        def _resolve_session_agent_runtime(self, *, source=None, session_key=None, record_notice: bool = True):
            calls.append(record_notice)
            if record_notice:
                self._pre_agent_fallback_notice = None
            return self._model, {
                "provider": self._provider,
                "base_url": "",
                "requested_provider": self._provider,
                "api_mode": self._api_mode,
            }

    # 1. Text-only message short-circuits without touching runtime resolution or _pre_agent_fallback_notice
    r_text = _NoticeRunner("solstice", "gemini-4-neon")
    empty_event = SimpleNamespace(media_urls=[], media_types=[], media_filenames=[])
    assert prepare_inbound_native_audio_and_pdfs(r_text, empty_event, None, "s-empty", []) == ([], set(), [])
    assert calls == []
    assert r_text._pre_agent_fallback_notice == "KEEP_ME"

    with patch("hermes_cli.config.load_config", return_value={"agent": {"audio_input_mode": "native", "pdf_input_mode": "native"}}):
        # 2. Candidate audio on codex_responses api_mode passes record_notice=False AND respects api_mode gate
        r_codex = _NoticeRunner("google", "gemini-2.5-flash", api_mode="codex_responses")
        evt_wav = SimpleNamespace(media_urls=[str(wav)], media_types=["audio/wav"], media_filenames=["a.wav"])
        rem, pdfs, queued = prepare_inbound_native_audio_and_pdfs(r_codex, evt_wav, None, "s-wav", [str(wav)])
        assert calls == [False]
        assert r_codex._pre_agent_fallback_notice == "KEEP_ME"
        assert rem == [str(wav)] and pdfs == set() and queued == []

        # 3. Parameterized PDF MIME ("application/pdf; charset=binary") on extensionless blob + duplicate URL dedupe
        r_sol = _NoticeRunner("solstice", "gemini-4-neon")
        evt_pdfs = SimpleNamespace(
            media_urls=[str(blob_pdf), str(dup_pdf), str(dup_pdf)],
            media_types=["application/pdf; charset=binary", "application/pdf", "application/pdf"],
            media_filenames=["report.pdf", "dup.pdf", "dup.pdf"],
        )
        rem2, pdfs2, queued2 = prepare_inbound_native_audio_and_pdfs(r_sol, evt_pdfs, None, "s-pdf", [])
        assert rem2 == []
        assert pdfs2 == {str(blob_pdf), str(dup_pdf)}
        assert len(queued2) == 2
        assert [q["path"] for q in queued2] == [str(blob_pdf), str(dup_pdf)]


def test_gateway_inbound_native_video_routing_and_materialization(tmp_path: Path):
    from gateway.run_inbound_native_media import (
        materialize_native_media_parts,
        prepare_inbound_native_media,
    )

    mp4_path = tmp_path / "clip.mp4"
    mp4_path.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00")
    spoof_mp4 = tmp_path / "spoof.mp4"
    spoof_mp4.write_text("<html>not video</html>", encoding="utf-8")

    class _VideoRunner(GatewayInboundMixin):
        def __init__(self, provider: str, model: str):
            self._provider = provider
            self._model = model
            self._st = SimpleNamespace(persistent=PersistentState())

        def _resolve_session_agent_runtime(self, *, source=None, session_key=None, record_notice: bool = True):
            return self._model, {"provider": self._provider, "base_url": "", "requested_provider": self._provider}

        def _session_state(self, session_key):
            return self._st

        def _peek_session_state(self, session_key):
            return self._st

    event = SimpleNamespace(
        media_urls=[str(mp4_path), str(spoof_mp4)],
        media_types=["video/mp4", "video/mp4"],
        media_filenames=["clip.mp4", "spoof.mp4"],
    )

    # Native Gemini route queues valid MP4 directly and leaves spoofed HTML on fallback
    with patch("hermes_cli.config.load_config", return_value={}):
        g25 = _VideoRunner("gemini", "gemini-2.5-flash")
        rem_audio, rem_video, native_pdfs, queued = prepare_inbound_native_media(
            g25, event, None, "sv1", [], [str(mp4_path), str(spoof_mp4)],
        )
        assert rem_audio == []
        assert rem_video == [str(spoof_mp4)]
        assert native_pdfs == set()
        assert [(q["kind"], q["mime_type"]) for q in queued] == [("video", "video/mp4")]
        parts = materialize_native_media_parts(queued)
        assert len(parts) == 1
        assert parts[0]["type"] == "video_url"
        assert parts[0]["video_url"]["url"].startswith("data:video/mp4;base64,")

        # Non-video provider (Anthropic) leaves video on fallback
        ant = _VideoRunner("anthropic", "claude-sonnet-4-6")
        _, rem_video_ant, _, queued_ant = prepare_inbound_native_media(
            ant, event, None, "sv2", [], [str(mp4_path)],
        )
        assert rem_video_ant == [str(mp4_path)]
        assert queued_ant == []

    # Explicit auxiliary mode disables direct video attachment even on Gemini
    with patch("hermes_cli.config.load_config", return_value={"agent": {"video_input_mode": "auxiliary"}}):
        g25 = _VideoRunner("gemini", "gemini-2.5-flash")
        _, rem_video_aux, _, queued_aux = prepare_inbound_native_media(
            g25, event, None, "sv3", [], [str(mp4_path)],
        )
        assert rem_video_aux == [str(mp4_path)]
        assert queued_aux == []


def test_canonical_gateway_local_file_refs_native_media_and_mixed_expansion(tmp_path: Path):
    import asyncio
    from gateway.config import Platform
    from gateway.session_context_refs import turn_references

    mp4_path = tmp_path / "clip.mp4"
    mp4_path.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00")
    wav_path = tmp_path / "voice.wav"
    wav_path.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
    pdf_path = tmp_path / "spec.pdf"
    pdf_path.write_bytes(_TINY_PDF)
    app_path = tmp_path / "app.py"
    app_path.write_text("def hello():\n    return 'world'\n", encoding="utf-8")

    class _LocalRunner(GatewayInboundMixin):
        def __init__(self, provider: str, model: str):
            self._provider = provider
            self._model = model
            self._st = SimpleNamespace(persistent=PersistentState())

        def _resolve_session_agent_runtime(self, *, source, session_key, record_notice=True):
            del source, session_key, record_notice
            return self._model, {"provider": self._provider, "base_url": "", "requested_provider": self._provider}

        def _session_state(self, session_key):
            del session_key
            return self._st

        def _peek_session_state(self, session_key):
            del session_key
            return self._st

        def _adapter_for_source(self, source):
            del source

        def _consume_pending_native_image_paths(self, session_key):
            del session_key
            return []

        async def _inbound_model_context_length(self, source, session_key):
            del source, session_key
            return 128000

    source = SimpleNamespace(platform=Platform.LOCAL, chat_id="local-1")

    async def _run_case(prompt: str, cfg: dict):
        runner = _LocalRunner("gemini", "gemini-2.5-flash")
        event = SimpleNamespace(message_id="msg-1")
        with (
            patch("hermes_cli.config.load_config", return_value=cfg),
            patch("gateway.session_context_refs._inbound_cwd", return_value=str(tmp_path)),
        ):
            expanded = await turn_references(runner, event, source, "local-sess", prompt)
        return runner, expanded

    # 1. All three native media types via @file: on Platform.LOCAL
    runner_all, expanded_all = asyncio.run(
        _run_case("Inspect @file:clip.mp4 @file:voice.wav @file:spec.pdf", {})
    )
    assert isinstance(expanded_all, str)
    assert "binary file, not inlined as text" not in expanded_all
    assert "Attached video natively: clip.mp4" in expanded_all
    assert [q["kind"] for q in runner_all._st.persistent.native_media_attachments] == [
        "video", "audio", "document",
    ]
    ctx_all = SimpleNamespace(session_key="local-sess", message=expanded_all)
    tr_all = TurnRunner(runner_all, ctx_all)
    run_msg_all = tr_all._native_image_run_message()
    assert isinstance(run_msg_all, list)
    assert [p["type"] for p in run_msg_all] == ["text", "video_url", "audio", "document"]
    assert runner_all._st.persistent.native_media_attachments == []

    # 2. Mixed @file:clip.mp4 + @file:app.py preserves code expansion and omits binary stub for clip.mp4
    runner_mix, expanded_mix = asyncio.run(
        _run_case("Compare @file:clip.mp4 with @file:app.py", {})
    )
    assert isinstance(expanded_mix, str)
    assert "binary file, not inlined as text" not in expanded_mix
    assert "def hello():" in expanded_mix
    assert "Attached video natively: clip.mp4" in expanded_mix
    tr_mix = TurnRunner(runner_mix, SimpleNamespace(session_key="local-sess", message=expanded_mix))
    run_msg_mix = tr_mix._native_image_run_message()
    assert isinstance(run_msg_mix, list)
    assert [p["type"] for p in run_msg_mix] == ["text", "video_url"]

    # 3. video_input_mode: auxiliary falls back to normal context-ref binary stub
    runner_aux, expanded_aux = asyncio.run(
        _run_case("Watch @file:clip.mp4", {"agent": {"video_input_mode": "auxiliary"}})
    )
    assert isinstance(expanded_aux, str)
    assert "binary file, not inlined as text" in expanded_aux
    assert runner_aux._st.persistent.native_media_attachments == []


def test_gateway_inbound_secret_pdf_skips_native_attach(tmp_path: Path):
    from gateway.run_inbound_native_media import (
        materialize_native_media_parts_with_skipped,
        prepare_inbound_native_audio_and_pdfs,
    )

    secret_pdf = tmp_path / "creds.pdf"
    secret_pdf.write_bytes(b"%PDF-1.4\n(AKIAIOSFODNN7EXAMPLE)\n%%EOF\n")

    class _PdfRunner(GatewayInboundMixin):
        def _resolve_session_agent_runtime(self, *, source=None, session_key=None, record_notice: bool = True):
            return "gemini-4-neon", {
                "provider": "solstice",
                "base_url": "",
                "requested_provider": "solstice",
                "api_mode": "chat_completions",
            }

    evt = SimpleNamespace(
        media_urls=[str(secret_pdf)],
        media_types=["application/pdf"],
        media_filenames=["creds.pdf"],
    )
    with patch("hermes_cli.config.load_config", return_value={"agent": {"pdf_input_mode": "native"}}):
        rem, native_pdfs, queued = prepare_inbound_native_audio_and_pdfs(_PdfRunner(), evt, None, "s-sec", [])

    assert rem == []
    assert native_pdfs == set()
    assert queued == []

    # Direct materialization also refuses secret PDFs (TOCTOU defense)
    parts, skipped = materialize_native_media_parts_with_skipped(
        [{"kind": "document", "path": str(secret_pdf), "mime_type": "application/pdf", "filename": "creds.pdf"}]
    )
    assert parts == []
    assert len(skipped) == 1


def test_gateway_inbound_native_media_enforces_count_and_aggregate_byte_caps(tmp_path: Path):
    from agent.native_media_refs import materialize_native_media_records
    from gateway.run_inbound_native_media import prepare_inbound_native_media

    wav_header = b"RIFF\x24\x00\x00\x00WAVEfmt "
    clips = []
    for i in range(4):
        clip = tmp_path / f"clip_{i}.wav"
        clip.write_bytes(wav_header + (b"\x00" * 384))  # 400 bytes each
        clips.append(str(clip))

    class _CapRunner(GatewayInboundMixin):
        def _resolve_session_agent_runtime(self, *, source=None, session_key=None, record_notice: bool = True):
            return "gemini-2.5-flash", {
                "provider": "gemini",
                "base_url": "",
                "requested_provider": "gemini",
                "api_mode": "chat_completions",
            }

    evt = SimpleNamespace(
        media_urls=clips,
        media_types=["audio/wav"] * len(clips),
        media_filenames=[f"clip_{i}.wav" for i in range(len(clips))],
    )
    with patch("hermes_cli.config.load_config", return_value={"agent": {"audio_input_mode": "native"}}):
        # Count cap = 2 leaves clips[2:] in remaining_audio
        rem_cnt, _, _, q_cnt = prepare_inbound_native_media(
            _CapRunner(), evt, None, "s-cnt", clips, max_attachments=2,
        )
        assert len(q_cnt) == 2
        assert rem_cnt == clips[2:]

        # Aggregate byte cap = 900 bytes fits two 400-byte clips (800 <= 900) and spills clips[2:]
        rem_bytes, _, _, q_bytes = prepare_inbound_native_media(
            _CapRunner(), evt, None, "s-bytes", clips, max_attachments=8, max_total_bytes=900,
        )
        assert len(q_bytes) == 2
        assert rem_bytes == clips[2:]

    # Defense-in-depth at materialization time enforces both caps too
    all_records = [
        {"kind": "audio", "path": p, "mime_type": "audio/wav", "filename": f"clip_{i}.wav"}
        for i, p in enumerate(clips)
    ]
    mat_parts, mat_skipped = materialize_native_media_records(
        all_records, max_attachments=3, max_total_bytes=900,
    )
    assert len(mat_parts) == 2
    assert [s["path"] for s in mat_skipped] == clips[2:]


def test_turn_references_refusal_does_not_leak_queued_native_media(tmp_path: Path):
    import asyncio
    from gateway.config import Platform
    from gateway.session_context_refs import turn_references

    pdf_path = tmp_path / "spec.pdf"
    pdf_path.write_bytes(_TINY_PDF)
    (tmp_path / ".env").write_text("SECRET=1\n", encoding="utf-8")

    class _LocalRunner(GatewayInboundMixin):
        def __init__(self):
            self._st = SimpleNamespace(persistent=PersistentState())

        def _resolve_session_agent_runtime(self, *, source=None, session_key=None, record_notice: bool = True):
            return "gemini-2.5-flash", {
                "provider": "gemini",
                "base_url": "",
                "requested_provider": "gemini",
                "api_mode": "chat_completions",
            }

        def _session_state(self, session_key):
            return self._st

        async def _inbound_model_context_length(self, source, session_key):
            return 128_000

    runner = _LocalRunner()
    event = SimpleNamespace(message_id="m-refuse")
    source = SimpleNamespace(platform=Platform.LOCAL)

    async def _refuse_inbound(_runner, _source, _sk, text):
        return text, "blocked by context policy"

    with patch("hermes_cli.config.load_config", return_value={}), \
         patch("gateway.session_context_refs._inbound_cwd", return_value=str(tmp_path)), \
         patch("gateway.session_context_refs.inbound_references", side_effect=_refuse_inbound):
        out = asyncio.run(
            turn_references(runner, event, source, "local-refuse", "Check @file:spec.pdf and @file:.env")
        )

    assert out is None
    assert getattr(event, "_gateway_turn_refusal", None)
    assert runner._st.persistent.native_media_attachments == []


def test_confined_turn_refuses_other_profile_native_pdf_ref(tmp_path: Path):
    """A confined turn (#157590) must never natively attach or mask another profile's PDF via @file:."""
    from agent.native_media_refs import resolve_native_media_file_refs

    root = tmp_path / "hermes_root"
    own_home = root / "profiles" / "alice"
    other_home = root / "profiles" / "bob"
    own_home.mkdir(parents=True)
    other_home.mkdir(parents=True)
    secret_pdf = other_home / "secret.pdf"
    secret_pdf.write_bytes(_TINY_PDF)
    own_pdf = own_home / "ok.pdf"
    own_pdf.write_bytes(_TINY_PDF)

    flags = {"video": True, "audio": True, "document": True}
    with patch("hermes_constants.get_default_hermes_root", return_value=root):
        queued_other, spans_other = resolve_native_media_file_refs(
            f"Read @file:{secret_pdf}", root, flags, own_home=own_home,
        )
        assert queued_other == []
        assert spans_other == set()

        queued_own, spans_own = resolve_native_media_file_refs(
            f"Read @file:{own_pdf}", root, flags, own_home=own_home,
        )
        assert len(queued_own) == 1
        assert queued_own[0]["kind"] == "document"
        assert len(spans_own) == 1


def test_prepare_inbound_preserves_authored_native_media_refs_after_inbound_media(tmp_path: Path):
    """authored_reference_context runs before _prepare_inbound_native_media (#165870):
    authored @file: native media must survive _prepare_inbound_native_media while stale
    prior-turn attachments are still cleared at prepare start."""
    import asyncio
    from gateway.config import Platform

    pdf_path = tmp_path / "authored.pdf"
    pdf_path.write_bytes(_TINY_PDF)
    wav_path = tmp_path / "inbound.wav"
    wav_path.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")

    class _PrepRunner(GatewayInboundMixin):
        def __init__(self):
            self._st = SimpleNamespace(persistent=PersistentState(
                native_media_attachments=[{"kind": "document", "path": "/stale/old.pdf", "mime_type": "application/pdf", "filename": "old.pdf"}],
            ))

        def _resolve_session_agent_runtime(self, *, source, session_key, record_notice=True):
            del source, session_key, record_notice
            return "gemini-2.5-flash", {"provider": "gemini", "base_url": "", "requested_provider": "gemini"}

        def _session_state(self, session_key):
            del session_key
            return self._st

        def _peek_session_state(self, session_key):
            del session_key
            return self._st

        def _adapter_for_source(self, source):
            del source

        def _consume_pending_native_image_paths(self, session_key):
            del session_key
            return []

        def _prefix_inbound_sender_context(self, event, source, message_text):
            del event, source
            return message_text

        def _classify_inbound_media(self, event, pending_stt_prepared):
            del event, pending_stt_prepared
            return [], [], [str(wav_path)], []

        def _inbound_original_names(self, event):
            del event
            return {str(wav_path): "inbound.wav"}

        def _prepend_inbound_media_file_notes(self, message_text, audio_paths, video_paths, names):
            del audio_paths, video_paths, names
            return message_text

        def _prepend_inbound_document_notes(self, event, message_text, *, skip_paths=None):
            del event, skip_paths
            return message_text

        def _prepend_inbound_reply_context(self, event, source, message_text):
            del event, source
            return message_text

    runner = _PrepRunner()
    source = SimpleNamespace(platform=Platform.LOCAL, chat_id="local-prep")
    event = SimpleNamespace(
        message_id="msg-prep",
        text="  Inspect @file:authored.pdf",
        media_urls=[str(wav_path)],
        media_types=["audio/wav"],
        media_filenames=["inbound.wav"],
        media_text_inlined=[],
    )
    with (
        patch("hermes_cli.config.load_config", return_value={}),
        patch("gateway.session_context_refs._inbound_cwd", return_value=str(tmp_path)),
        patch("gateway.run_inbound.rehome_inbound_media"),
    ):
        prepared = asyncio.run(
            runner._prepare_inbound_message_text(event=event, source=source, history=[], session_key="s-prep")
        )

    assert isinstance(prepared, str)
    assert "Attached PDF natively: authored.pdf" in prepared
    queued = runner._st.persistent.native_media_attachments
    assert [item["filename"] for item in queued] == ["authored.pdf", "inbound.wav"]

"""Contract tests for gateway inbound native audio & PDF routing and TurnRunner materialization."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from gateway.run_inbound import GatewayInboundMixin
from gateway.run_turn_runner import TurnRunner
from gateway.session_state import PersistentState

_TINY_PDF = b"%PDF-1.4\n1 0 obj << /Type /Catalog >> endobj\ntrailer << /Root 1 0 R >>\n%%EOF\n"


def test_gateway_inbound_native_pdf_auto_and_spoof_rejection(tmp_path: Path):
    from gateway.run_inbound_native_media import prepare_inbound_native_pdfs

    pdf_path = tmp_path / "invoice.pdf"
    pdf_path.write_bytes(_TINY_PDF)
    spoof_pdf = tmp_path / "fake.pdf"
    spoof_pdf.write_text("<html>not a pdf</html>", encoding="utf-8")

    class _FakeRunner(GatewayInboundMixin):
        def __init__(self, provider: str, model: str):
            self._provider = provider
            self._model = model
            self._st = SimpleNamespace(persistent=PersistentState())

        def _resolve_session_agent_runtime(self, *, source, session_key, record_notice: bool = True):
            del record_notice
            return self._model, {"provider": self._provider, "base_url": "", "requested_provider": self._provider}

        def _session_state(self, session_key):
            return self._st

        def _peek_session_state(self, session_key):
            return self._st

    event = SimpleNamespace(
        media_urls=[str(pdf_path), str(spoof_pdf)],
        media_types=["application/pdf", "application/pdf"],
        media_filenames=["invoice.pdf", "fake.pdf"],
    )
    # Default empty config {} activates native PDF on gemini/gemini-4-neon while rejecting HTML-spoofed fake.pdf
    with patch("hermes_cli.config.load_config", return_value={}):
        runner = _FakeRunner("gemini", "gemini-4-neon")
        native_pdfs, queued = prepare_inbound_native_pdfs(runner, event, None, "s1")
        assert native_pdfs == {str(pdf_path)}
        assert [(q["kind"], q["mime_type"]) for q in queued] == [("document", "application/pdf")]

        # Non-native model leaves PDFs on fallback path
        ds = _FakeRunner("deepseek", "deepseek-chat")
        native_pdfs_ds, queued_ds = prepare_inbound_native_pdfs(ds, event, None, "s2")
        assert native_pdfs_ds == set() and queued_ds == []

        # Anthropic and Gemini 2.5 user-turn PDFs route natively
        ant = _FakeRunner("anthropic", "claude-sonnet-4-5")
        native_pdfs_ant, _ = prepare_inbound_native_pdfs(ant, event, None, "s3")
        assert native_pdfs_ant == {str(pdf_path)}

        g25 = _FakeRunner("gemini", "gemini-2.5-pro")
        native_pdfs_25, _ = prepare_inbound_native_pdfs(g25, event, None, "s4")
        assert native_pdfs_25 == {str(pdf_path)}


def test_turn_runner_native_media_materialization(tmp_path: Path):
    pdf_path = tmp_path / "doc.pdf"
    pdf_path.write_bytes(_TINY_PDF)
    wav_path = tmp_path / "voice.wav"
    wav_path.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")

    upstream_media_calls: list[dict] = []

    def _fake_native_media_run_content(_runner, message, imgs, media):
        upstream_media_calls.append(dict(media))
        return [{"type": "text", "text": message}, {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}]

    fake_runner = SimpleNamespace(
        _consume_pending_native_image_paths=lambda sid: [],
        _decide_media_input_modes=lambda source=None, session_key=None: ("native", "native"),
        _consume_pending_native_media_attachments=lambda sid: [
            {"kind": "audio", "path": str(wav_path), "mime_type": "audio/x-wav", "filename": "voice.wav"},
            {"kind": "document", "path": str(pdf_path), "mime_type": "application/pdf", "filename": "doc.pdf"},
        ],
    )
    tr = object.__new__(TurnRunner)
    tr._runner = fake_runner
    tr._ctx = SimpleNamespace(session_key="s1", message="Check attachments")
    with patch("gateway.run_inbound_native_media.native_media_run_content", side_effect=_fake_native_media_run_content):
        out = tr._native_image_run_message()
    assert upstream_media_calls == [{"audio": [str(wav_path)], "video": [], "video_audio": True}]
    assert isinstance(out, list) and len(out) == 3
    assert out[1]["type"] == "input_audio"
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
    from gateway.run_inbound_native_media import prepare_inbound_native_pdfs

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
    r_text = _NoticeRunner("gemini", "gemini-4-neon")
    empty_event = SimpleNamespace(media_urls=[], media_types=[], media_filenames=[])
    assert prepare_inbound_native_pdfs(r_text, empty_event, None, "s-empty") == (set(), [])
    assert calls == []
    assert r_text._pre_agent_fallback_notice == "KEEP_ME"

    with patch("hermes_cli.config.load_config", return_value={"agent": {"pdf_input_mode": "native"}}):
        # 2. Candidate PDF on codex_responses api_mode passes record_notice=False AND respects api_mode gate
        r_codex = _NoticeRunner("google", "gemini-2.5-flash", api_mode="codex_responses")
        evt_pdf = SimpleNamespace(media_urls=[str(dup_pdf)], media_types=["application/pdf"], media_filenames=["dup.pdf"])
        pdfs, queued = prepare_inbound_native_pdfs(r_codex, evt_pdf, None, "s-pdf-codex")
        assert calls == [False]
        assert r_codex._pre_agent_fallback_notice == "KEEP_ME"
        assert pdfs == set() and queued == []

        # 3. Parameterized PDF MIME ("application/pdf; charset=binary") on extensionless blob + duplicate URL dedupe
        r_gem = _NoticeRunner("gemini", "gemini-4-neon")
        evt_pdfs = SimpleNamespace(
            media_urls=[str(blob_pdf), str(dup_pdf), str(dup_pdf)],
            media_types=["application/pdf; charset=binary", "application/pdf", "application/pdf"],
            media_filenames=["report.pdf", "dup.pdf", "dup.pdf"],
        )
        pdfs2, queued2 = prepare_inbound_native_pdfs(r_gem, evt_pdfs, None, "s-pdf")
        assert pdfs2 == {str(blob_pdf), str(dup_pdf)}
        assert len(queued2) == 2
        assert [q["path"] for q in queued2] == [str(blob_pdf), str(dup_pdf)]


def test_gateway_inbound_video_materialization_helper(tmp_path: Path):
    from gateway.run_inbound_native_media import materialize_native_media_parts_with_skipped

    mp4_path = tmp_path / "clip.mp4"
    mp4_path.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00")
    parts, skipped = materialize_native_media_parts_with_skipped(
        [{"kind": "video", "path": str(mp4_path), "mime_type": "video/mp4", "filename": "clip.mp4"}]
    )
    assert skipped == []
    assert len(parts) == 1
    assert parts[0]["type"] == "video_url"
    assert parts[0]["video_url"]["url"].startswith("data:video/mp4;base64,")


def test_canonical_gateway_local_file_refs_native_media_and_mixed_expansion(tmp_path: Path):
    import asyncio
    from gateway.config import Platform
    from gateway.session_context_refs import authored_reference_context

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

        def _resolve_session_agent_runtime(self, *, source, session_key, record_notice=True, user_config=None):
            del source, session_key, record_notice, user_config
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
        event = SimpleNamespace(message_id="msg-1", text=prompt)
        with (
            patch("hermes_cli.config.load_config", return_value=cfg),
            patch("gateway.session_context_refs._inbound_cwd", return_value=str(tmp_path)),
        ):
            result = await authored_reference_context(runner, event, source, "local-sess", prompt)
        assert result is not None
        rendered, attached_ctx = result
        return runner, f"{rendered}{attached_ctx}"

    # 1. All three native media types via @file: on Platform.LOCAL
    runner_all, expanded_all = asyncio.run(
        _run_case("Inspect @file:clip.mp4 @file:voice.wav @file:spec.pdf", {})
    )
    assert isinstance(expanded_all, str)
    assert "binary file, not inlined as text" not in expanded_all
    assert "Attached PDF natively: spec.pdf" in expanded_all
    # Important #5: local AV deferred to upstream media_input does NOT emit a premature "Attached video natively" note
    assert "Attached video natively: clip.mp4" not in expanded_all
    assert [q["kind"] for q in runner_all._st.persistent.native_media_attachments] == [
        "video", "audio", "document",
    ]
    ctx_all = SimpleNamespace(session_key="local-sess", message=expanded_all)
    tr_all = TurnRunner(runner_all, ctx_all)
    routed_av: list[dict] = []

    def _fake_upstream_media(_tr, message, imgs, media):
        routed_av.append(dict(media))
        return [
            {"type": "text", "text": message},
            {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}},
            {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}},
        ]

    with (
        patch("gateway.run_inbound_native_media.native_media_run_content", side_effect=_fake_upstream_media),
        patch("gateway.run_inbound_native_media._settle_video_kind", side_effect=lambda a, v: (a, v)),
        patch.object(runner_all, "_decide_media_input_modes", return_value=("native", "native")),
    ):
        run_msg_all = tr_all._native_image_run_message()
    assert routed_av == [{"audio": [str(wav_path.resolve())], "video": [str(mp4_path.resolve())], "video_audio": True}]
    assert isinstance(run_msg_all, list)
    assert [p["type"] for p in run_msg_all] == ["text", "video_url", "input_audio", "document"]
    assert runner_all._st.persistent.native_media_attachments == []

    # 2. Mixed @file:clip.mp4 + @file:app.py preserves code expansion and omits binary stub for clip.mp4
    runner_mix, expanded_mix = asyncio.run(
        _run_case("Compare @file:clip.mp4 with @file:app.py", {})
    )
    assert isinstance(expanded_mix, str)
    assert "binary file, not inlined as text" not in expanded_mix
    assert "def hello():" in expanded_mix
    tr_mix = TurnRunner(runner_mix, SimpleNamespace(session_key="local-sess", message=expanded_mix))
    with (
        patch("gateway.run_inbound_native_media.native_media_run_content", side_effect=_fake_upstream_media),
        patch("gateway.run_inbound_native_media._settle_video_kind", side_effect=lambda a, v: (a, v)),
        patch.object(runner_mix, "_decide_media_input_modes", return_value=("text", "native")),
    ):
        run_msg_mix = tr_mix._native_image_run_message()
    assert isinstance(run_msg_mix, list)
    assert run_msg_mix[1]["type"] == "video_url"
    # Important #5: video_audio respects audio_input_mode='text' (False, not blind True)
    assert routed_av[-1] == {"audio": [], "video": [str(mp4_path.resolve())], "video_audio": False}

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
        prepare_inbound_native_pdfs,
    )

    secret_pdf = tmp_path / "creds.pdf"
    secret_pdf.write_bytes(b"%PDF-1.4\n(AKIAIOSFODNN7EXAMPLE)\n%%EOF\n")

    class _PdfRunner(GatewayInboundMixin):
        def _resolve_session_agent_runtime(self, *, source=None, session_key=None, record_notice: bool = True):
            return "gemini-4-neon", {
                "provider": "gemini",
                "base_url": "",
                "requested_provider": "gemini",
                "api_mode": "chat_completions",
            }

    evt = SimpleNamespace(
        media_urls=[str(secret_pdf)],
        media_types=["application/pdf"],
        media_filenames=["creds.pdf"],
    )
    with patch("hermes_cli.config.load_config", return_value={"agent": {"pdf_input_mode": "native"}}):
        native_pdfs, queued = prepare_inbound_native_pdfs(_PdfRunner(), evt, None, "s-sec")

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
    from gateway.run_inbound_native_media import prepare_inbound_native_pdfs

    pdfs = []
    padded_pdf = _TINY_PDF + (b"%" * (400 - len(_TINY_PDF)))
    for i in range(4):
        pdf = tmp_path / f"doc_{i}.pdf"
        pdf.write_bytes(padded_pdf)  # 400 bytes each
        pdfs.append(str(pdf))

    class _CapRunner(GatewayInboundMixin):
        def _resolve_session_agent_runtime(self, *, source=None, session_key=None, record_notice: bool = True):
            return "gemini-2.5-flash", {
                "provider": "gemini",
                "base_url": "",
                "requested_provider": "gemini",
                "api_mode": "chat_completions",
            }

    evt = SimpleNamespace(
        media_urls=pdfs,
        media_types=["application/pdf"] * len(pdfs),
        media_filenames=[f"doc_{i}.pdf" for i in range(len(pdfs))],
    )
    with patch("hermes_cli.config.load_config", return_value={"agent": {"pdf_input_mode": "native"}}):
        # Count cap = 2 leaves pdfs[2:] unqueued
        matched_cnt, q_cnt = prepare_inbound_native_pdfs(
            _CapRunner(), evt, None, "s-cnt", max_attachments=2,
        )
        assert len(q_cnt) == 2
        assert matched_cnt == set(pdfs[:2])

        # Aggregate byte cap = 900 bytes fits two 400-byte PDFs (800 <= 900) and spills pdfs[2:]
        matched_bytes, q_bytes = prepare_inbound_native_pdfs(
            _CapRunner(), evt, None, "s-bytes", max_attachments=8, max_total_bytes=900,
        )
        assert len(q_bytes) == 2
        assert matched_bytes == set(pdfs[:2])

    # Defense-in-depth at materialization time enforces both caps too
    all_records = [
        {"kind": "document", "path": p, "mime_type": "application/pdf", "filename": f"doc_{i}.pdf"}
        for i, p in enumerate(pdfs)
    ]
    mat_parts, mat_skipped = materialize_native_media_records(
        all_records, max_attachments=3, max_total_bytes=900,
    )
    assert len(mat_parts) == 2
    assert [s["path"] for s in mat_skipped] == pdfs[2:]


def test_authored_reference_context_refusal_does_not_leak_queued_native_media(tmp_path: Path):
    import asyncio
    from gateway.config import Platform
    from gateway.session_context_refs import authored_reference_context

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

    prompt = "Check @file:spec.pdf and @file:.env"
    runner = _LocalRunner()
    event = SimpleNamespace(message_id="m-refuse", text=prompt)
    source = SimpleNamespace(platform=Platform.LOCAL)

    async def _refuse_inbound(_runner, _source, _sk, text):
        return text, "blocked by context policy"

    with patch("hermes_cli.config.load_config", return_value={}), \
         patch("gateway.session_context_refs._inbound_cwd", return_value=str(tmp_path)), \
         patch("gateway.session_context_refs.inbound_references", side_effect=_refuse_inbound):
        out = asyncio.run(
            authored_reference_context(runner, event, source, "local-refuse", prompt)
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
    inbound_pdf = tmp_path / "inbound.pdf"
    inbound_pdf.write_bytes(_TINY_PDF)
    wav_path = tmp_path / "inbound.wav"
    wav_path.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
    upstream_route_calls: list[tuple[list[str], list[str]]] = []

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

        async def _route_inbound_native_media(self, source, session_key, audio_paths, video_paths, *, settle_video=True):
            del source, session_key, settle_video
            upstream_route_calls.append((list(audio_paths), list(video_paths)))
            return [], []

        def _inbound_original_names(self, event):
            del event
            return {str(wav_path): "inbound.wav", str(inbound_pdf): "inbound.pdf"}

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
        media_urls=[str(wav_path), str(inbound_pdf)],
        media_types=["audio/wav", "application/pdf"],
        media_filenames=["inbound.wav", "inbound.pdf"],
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
    # Upstream _route_inbound_native_media owns inbound chat audio/video, while custom queue holds authored + inbound PDFs
    assert upstream_route_calls == [([str(wav_path)], [])]
    queued = runner._st.persistent.native_media_attachments
    assert [item["filename"] for item in queued] == ["authored.pdf", "inbound.pdf"]


def test_prepare_inbound_delegates_av_to_upstream_and_preserves_hx017(tmp_path: Path, caplog):
    """Covers: (1) inbound chat audio/video goes straight to upstream _route_inbound_native_media on Gemini;
    (2) mixed inbound PDF + video routes PDF natively without duplicating doc notes;
    (3) HX017 WARNING omits raw user paths."""
    import asyncio
    import logging
    from gateway.config import Platform

    clip_mp4 = tmp_path / "clip.mp4"
    clip_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32)
    doc_pdf = tmp_path / "report.pdf"
    doc_pdf.write_bytes(_TINY_PDF)
    route_calls: list[dict] = []
    skipped_doc_paths: list[set[str]] = []

    class _DelegationRunner(GatewayInboundMixin):
        def __init__(self, provider: str, model: str, audio_paths: list[str], video_paths: list[str]):
            self._prov = provider
            self._mod = model
            self._audio = audio_paths
            self._video = video_paths
            self._st = SimpleNamespace(persistent=PersistentState())

        def _resolve_session_agent_runtime(self, *, source, session_key, record_notice=True):
            return self._mod, {"provider": self._prov, "base_url": "", "requested_provider": self._prov}

        def _session_state(self, session_key):
            return self._st

        def _peek_session_state(self, session_key):
            return self._st

        def _adapter_for_source(self, source):
            return None

        def _consume_pending_native_image_paths(self, session_key):
            return []

        def _prefix_inbound_sender_context(self, event, source, message_text):
            return message_text

        def _classify_inbound_media(self, event, pending_stt_prepared):
            return [], [], list(self._audio), list(self._video)

        def _inbound_original_names(self, event):
            return {p: Path(p).name for p in (*self._audio, *self._video, str(doc_pdf))}

        def _prepend_inbound_media_file_notes(self, message_text, audio_paths, video_paths, names):
            notes = [f"[note:{Path(p).name}]" for p in (*audio_paths, *video_paths)]
            return f"{' '.join(notes)} {message_text}".strip()

        def _prepend_inbound_document_notes(self, event, message_text, *, skip_paths=None):
            skipped_doc_paths.append(set(skip_paths or ()))
            return message_text

        def _prepend_inbound_reply_context(self, event, source, message_text):
            return message_text

        async def _route_inbound_native_media(self, source, session_key, audio_paths, video_paths, *, settle_video=True):
            route_calls.append({"audio": list(audio_paths), "video": list(video_paths), "settle_video": settle_video})
            return [], []

    source = SimpleNamespace(platform=Platform.LOCAL, chat_id="c-fb")
    event = SimpleNamespace(
        message_id="m1",
        text="hi",
        media_urls=[str(clip_mp4), str(doc_pdf)],
        media_types=["video/mp4", "application/pdf"],
        media_filenames=["clip.mp4", "report.pdf"],
        media_text_inlined=[],
    )

    # 1. Mixed Gemini inbound video + PDF: upstream owns video, custom owns PDF and skips doc note
    gem_runner = _DelegationRunner("gemini", "gemini-2.5-flash", [], [str(clip_mp4)])
    with patch("hermes_cli.config.load_config", return_value={}), patch("gateway.run_inbound.rehome_inbound_media"):
        asyncio.run(gem_runner._prepare_inbound_message_text(event=event, source=source, history=[], session_key="s-g"))
    assert len(route_calls) == 1
    assert route_calls[0]["video"] == [str(clip_mp4)]
    assert route_calls[0]["settle_video"] is True
    assert skipped_doc_paths == [{str(doc_pdf)}]
    assert [item["filename"] for item in gem_runner._st.persistent.native_media_attachments] == ["report.pdf"]

    # 2. HX017: run_turn_runner WARNING log omits raw missing filename/path
    secret_missing = tmp_path / "very_private_invoice_path.pdf"
    tr = object.__new__(TurnRunner)
    tr._runner = SimpleNamespace(
        _consume_pending_native_image_paths=lambda sid: [],
        _consume_pending_native_media_attachments=lambda sid: [
            {"kind": "document", "path": str(secret_missing), "mime_type": "application/pdf", "filename": "very_private_invoice_path.pdf"},
        ],
    )
    tr._ctx = SimpleNamespace(session_key="s-hx", message="hello")
    with caplog.at_level(logging.WARNING, logger="gateway.run_turn_runner"):
        tr._native_image_run_message()
    assert all("very_private_invoice_path" not in rec.getMessage() for rec in caplog.records if rec.levelno >= logging.WARNING)


def test_gateway_local_av_delegation_respects_media_input_modes_and_reclassified_audio(tmp_path: Path):
    """Finding #2: Platform.LOCAL @file: AV delegates to upstream media_input ONLY when
    _decide_media_input_modes returns 'native'; unlisted Gemini models materialize directly,
    and an audio-only .mp4 reclassified by _settle_video_kind obeys audio_input_mode='text'."""
    import asyncio
    from gateway.config import Platform
    from gateway.session_context_refs import authored_reference_context

    mp4_path = tmp_path / "clip.mp4"
    mp4_path.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00")
    wav_path = tmp_path / "voice.wav"
    wav_path.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")

    class _ModeRunner(GatewayInboundMixin):
        def __init__(self, model: str, modes: tuple[str, str]):
            self._model = model
            self._modes = modes
            self._st = SimpleNamespace(persistent=PersistentState())

        def _resolve_session_agent_runtime(self, *, source=None, session_key=None, record_notice=True, user_config=None):
            del source, session_key, record_notice, user_config
            return self._model, {"provider": "gemini", "base_url": "", "requested_provider": "gemini"}

        def _decide_media_input_modes(self, *, source=None, session_key=None):
            del source, session_key
            return self._modes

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
            return 128_000

    # 1. Unlisted Gemini model: native_user_media_flags=True, upstream media_input=("text", "text").
    #    authored_reference_context emits guidance notes AND TurnRunner materializes directly.
    runner_unlisted = _ModeRunner("gemini-3.5-experimental-unlisted", ("text", "text"))
    source = SimpleNamespace(platform=Platform.LOCAL, chat_id="local-unlisted")
    event = SimpleNamespace(message_id="m-unlisted", text="Check @file:clip.mp4 @file:voice.wav")
    with (
        patch("hermes_cli.config.load_config", return_value={}),
        patch("gateway.session_context_refs._inbound_cwd", return_value=str(tmp_path)),
    ):
        rendered, attached = asyncio.run(
            authored_reference_context(runner_unlisted, event, source, "s-unlisted", event.text)
        )
    expanded = f"{rendered}{attached}"
    assert "Attached video natively: clip.mp4" in expanded
    assert "Attached audio natively: voice.wav" in expanded

    upstream_calls: list[dict] = []
    tr_unlisted = TurnRunner(runner_unlisted, SimpleNamespace(session_key="s-unlisted", message=expanded, source=source))
    with patch(
        "gateway.run_inbound_native_media.native_media_run_content",
        side_effect=lambda _t, _m, _i, media: upstream_calls.append(dict(media)),
    ):
        out_unlisted = tr_unlisted._native_image_run_message()
    assert upstream_calls == []
    assert isinstance(out_unlisted, list)
    assert [p["type"] for p in out_unlisted] == ["text", "video_url", "audio"]

    # 2. Audio-only .mp4 when audio_mode="text" and video_mode="native":
    #    _settle_video_kind moves it to audio -> TurnRunner drops it from native media and adds a path note.
    runner_reclass = _ModeRunner("gemini-2.5-flash", ("text", "native"))
    runner_reclass._st.persistent.native_media_attachments = [
        {"kind": "video", "path": str(mp4_path), "mime_type": "video/mp4", "filename": "clip.mp4"},
    ]
    tr_reclass = TurnRunner(
        runner_reclass, SimpleNamespace(session_key="s-reclass", message="Listen to this", source=source)
    )
    with (
        patch("gateway.run_inbound_native_media._settle_video_kind", return_value=([str(mp4_path)], [])),
        patch(
            "gateway.run_inbound_native_media.native_media_run_content",
            side_effect=lambda _t, _m, _i, media: upstream_calls.append(dict(media)),
        ),
    ):
        out_reclass = tr_reclass._native_image_run_message()
    assert upstream_calls == []
    assert isinstance(out_reclass, str)
    assert f"[Attached audio: clip.mp4 ({mp4_path})]" in out_reclass
    assert out_reclass.endswith("Listen to this")


def test_turn_runner_skipped_pdf_merges_fallback_into_first_text_part_for_image_projection(tmp_path: Path):
    """Finding #7: Mixed image + skipped PDF merges fallback notes into parts[0]['text'] so
    _user_image_display_text still projects @image: refs instead of leaking raw base64."""
    from tui_gateway.session_history import _user_image_display_text

    png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
    img_path = tmp_path / "shot.png"
    img_path.write_bytes(png_bytes)
    missing_pdf = tmp_path / "gone.pdf"

    tr = object.__new__(TurnRunner)
    tr._runner = SimpleNamespace(
        _consume_pending_native_image_paths=lambda sid: [str(img_path)],
        _consume_pending_native_media_attachments=lambda sid: [
            {"kind": "document", "path": str(missing_pdf), "mime_type": "application/pdf", "filename": "gone.pdf"},
        ],
    )
    tr._ctx = SimpleNamespace(session_key="s-mix-skip", message="Check both")
    out = tr._native_image_run_message()
    assert isinstance(out, list)
    assert [p["type"] for p in out] == ["text", "image_url"]
    assert "gone.pdf" in out[0]["text"]
    projected = _user_image_display_text(out)
    assert projected is not None
    assert "data:image/png;base64," not in projected
    assert f"@image:{img_path}" in projected
    assert "gone.pdf" in projected


def test_build_native_turn_message_api_early_return_and_minimal_runner(tmp_path: Path):
    """P0-3: Minimal runners without _consume_pending_native_media_attachments do not raise AttributeError,
    and api_execution list-content early return consumes pending native image paths too."""
    from gateway.session_api_turn import api_execution

    consumed_imgs: list[str] = []
    minimal_runner = SimpleNamespace(
        _consume_pending_native_image_paths=lambda key: consumed_imgs.append(key) or [],
    )
    tr = object.__new__(TurnRunner)
    tr._runner = minimal_runner
    tr._ctx = SimpleNamespace(session_key="s-api-min", message="hello")
    assert tr._native_image_run_message() == "hello"
    assert consumed_imgs == ["s-api-min"]

    api_parts = [{"type": "text", "text": "api prompt"}]
    token = api_execution.set({"content": api_parts})
    try:
        assert tr._native_image_run_message() == api_parts
    finally:
        api_execution.reset(token)
    assert consumed_imgs == ["s-api-min", "s-api-min"]


def test_gateway_native_pdf_and_local_refs_catch_persistence_error(tmp_path: Path):
    """P1-13: PersistenceError during capability probe degrades cleanly without crashing."""
    from gateway.run_inbound_native_media import prepare_inbound_native_pdfs, queue_local_file_ref_native_media
    from persistence.core.errors import StoreUnavailable

    pdf_path = tmp_path / "doc.pdf"
    pdf_path.write_bytes(_TINY_PDF)

    class _FailingRunner(GatewayInboundMixin):
        def _resolve_session_agent_runtime(self, *, source=None, session_key=None, record_notice: bool = True):
            del source, session_key, record_notice
            raise StoreUnavailable("db temporarily unavailable")

    evt = SimpleNamespace(media_urls=[str(pdf_path)], media_types=["application/pdf"], media_filenames=["doc.pdf"])
    assert prepare_inbound_native_pdfs(_FailingRunner(), evt, None, "s-err") == (set(), [])
    assert queue_local_file_ref_native_media(_FailingRunner(), None, "s-err", "Read @file:doc.pdf", str(tmp_path)) == ([], set())


def test_authored_reference_context_sandbox_hidden_host_path_no_duplication(tmp_path: Path):
    """P1-9: When render_reference_chips rewrites an absolute @file: path to basename for sandbox safety,
    authored_reference_context does not duplicate the prompt or leak the raw host path."""
    import asyncio
    from gateway.config import Platform
    from gateway.session_context_refs import authored_reference_context

    pdf_path = tmp_path / "report.pdf"
    pdf_path.write_bytes(_TINY_PDF)

    class _SandboxRunner(GatewayInboundMixin):
        def __init__(self):
            self._st = SimpleNamespace(persistent=PersistentState())

        def _resolve_session_agent_runtime(self, *, source=None, session_key=None, record_notice: bool = True):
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

        async def _inbound_model_context_length(self, source, session_key):
            del source, session_key
            return 128_000

    prompt = f"Summarize @file:{pdf_path}"
    runner = _SandboxRunner()
    event = SimpleNamespace(message_id="m-sandbox", text=prompt)
    source = SimpleNamespace(platform=Platform.LOCAL, chat_id="local-sb")

    with (
        patch("hermes_cli.config.load_config", return_value={}),
        patch("gateway.session_context_refs._inbound_cwd", return_value=str(tmp_path)),
        patch("agent.context_references._agent_visible_path", return_value=None),
    ):
        res = asyncio.run(authored_reference_context(runner, event, source, "s-sb", prompt))
    assert res is not None
    rendered, attached = res
    combined = f"{rendered}{attached}"
    assert rendered == "Summarize report.pdf"
    assert combined.count("Summarize") == 1
    assert str(pdf_path) not in combined
    assert "Attached PDF natively: report.pdf" in attached


def test_reclassified_audio_and_skipped_media_notes_hide_sandbox_host_paths(tmp_path: Path):
    """P2-9: Fallback notes for reclassified audio and skipped media route paths through to_agent_visible_cache_path."""
    missing_pdf = tmp_path / "secret_host_dir" / "gone.pdf"
    mp4_path = tmp_path / "secret_host_dir" / "clip.mp4"
    mp4_path.parent.mkdir()
    mp4_path.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00")

    tr = object.__new__(TurnRunner)
    tr._runner = SimpleNamespace(
        _consume_pending_native_image_paths=lambda sid: [],
        _decide_media_input_modes=lambda source=None, session_key=None: ("text", "native"),
        _consume_pending_native_media_attachments=lambda sid: [
            {"kind": "video", "path": str(mp4_path), "mime_type": "video/mp4", "filename": "clip.mp4"},
            {"kind": "document", "path": str(missing_pdf), "mime_type": "application/pdf", "filename": "gone.pdf"},
        ],
    )
    tr._ctx = SimpleNamespace(session_key="s-hide", message="Check files", source=None)
    with (
        patch("gateway.run_inbound_native_media._settle_video_kind", return_value=([str(mp4_path)], [])),
        patch("gateway.run_inbound_native_media.to_agent_visible_cache_path", return_value=None),
    ):
        out = tr._native_image_run_message()
    assert isinstance(out, str)
    assert "secret_host_dir" not in out
    assert "[Attached audio: clip.mp4 (unavailable in this sandbox)]" in out
    assert "[Attached document: gone.pdf (unavailable in this sandbox)]" in out


def test_gateway_inbound_pdf_single_scan_persistent_state_race_and_no_settle_video(tmp_path: Path):
    """E3.4+H4.2, H5.6, E5.7."""
    import asyncio
    import hashlib
    import inspect
    from gateway.run_inbound_native_media import (
        GatewayInboundNativeMediaMixin,
        materialize_native_media_parts_with_skipped,
        prepare_inbound_native_pdfs,
    )

    # E5.7: unused settle_video kwarg removed
    assert "settle_video" not in inspect.signature(GatewayInboundNativeMediaMixin._route_inbound_native_media).parameters

    pdf_path = tmp_path / "clean.pdf"
    pdf_path.write_bytes(_TINY_PDF)
    scan_calls = 0
    real_scan = __import__("tools.media_io", fromlist=["pdf_has_redacted_text"]).pdf_has_redacted_text

    def _counting_scan(raw, redactor):
        nonlocal scan_calls
        scan_calls += 1
        return real_scan(raw, redactor)

    class _RaceRunner(GatewayInboundMixin):
        def __init__(self):
            self._st = SimpleNamespace(persistent=PersistentState())

        def _resolve_session_agent_runtime(self, *, source=None, session_key=None, record_notice: bool = True):
            del source, session_key, record_notice
            return "gemini-4-neon", {"provider": "gemini", "base_url": "", "requested_provider": "gemini"}

        def _session_state(self, session_key):
            del session_key
            return self._st

        def _peek_session_state(self, session_key):
            del session_key
            return self._st

    runner = _RaceRunner()
    evt = SimpleNamespace(media_urls=[str(pdf_path)], media_types=["application/pdf"], media_filenames=["clean.pdf"])
    with patch("hermes_cli.config.load_config", return_value={"agent": {"pdf_input_mode": "native"}}), \
         patch("agent.native_media_refs.pdf_has_redacted_text", side_effect=_counting_scan):
        matched, queued = prepare_inbound_native_pdfs(runner, evt, None, "s-once")
        assert matched == {str(pdf_path)}
        assert queued[0]["_verified_sha256"] == hashlib.sha256(_TINY_PDF).hexdigest()
        parts, skipped = materialize_native_media_parts_with_skipped(queued)
        assert len(parts) == 1 and skipped == []
    assert scan_calls == 1

    # H5.6: concurrent append during asyncio.to_thread is preserved (no lost update)
    concurrent_item = {"kind": "video", "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ", "mime_type": "video/mp4", "filename": "yt"}

    def _prep_with_concurrent_append(*args, **kwargs):
        runner._st.persistent.native_media_attachments.append(concurrent_item)
        return {str(pdf_path)}, queued

    with patch("gateway.run_inbound_native_media.prepare_inbound_native_pdfs", side_effect=_prep_with_concurrent_append):
        asyncio.run(runner._prepare_inbound_native_pdfs(evt, None, "s-race"))
    assert concurrent_item in runner._st.persistent.native_media_attachments
    assert any(it.get("path") == str(pdf_path) for it in runner._st.persistent.native_media_attachments)

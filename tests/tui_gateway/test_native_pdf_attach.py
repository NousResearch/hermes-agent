"""Contract, profile-scoping, and lifecycle tests for tui_gateway native PDF attachments."""
from __future__ import annotations

import base64
import sys
import threading
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tui_gateway import owner_forward, server
from tui_gateway.contracts.prompt_voice import PdfAttachResult
from tui_gateway.session_auto_continue import _enqueue_prompt
from tui_gateway.session_history import _coerce_message_text

_TINY_PDF = b"%PDF-1.4\n1 0 obj << /Type /Catalog >> endobj\ntrailer << /Root 1 0 R >>\n%%EOF\n"
_TINY_PDF_B64 = base64.b64encode(_TINY_PDF).decode("ascii")


def _make_session(home: Path, sid: str, *, provider: str, model: str) -> dict:
    return {
        "agent": SimpleNamespace(provider=provider, model=model, base_url="", requested_provider=provider),
        "agent_ready": threading.Event(),
        "agent_error": None,
        "attached_images": [],
        "attached_documents": [],
        "cwd": str(home),
        "history": [],
        "history_lock": threading.RLock(),
        "history_version": 0,
        "image_counter": 0,
        "profile_home": str(home),
        "running": False,
        "session_key": sid,
        "transport": None,
    }


def test_pdf_attach_rpc_contract_and_profile_scoped_routing(monkeypatch, tmp_path: Path):
    launch_home = tmp_path / "launch"
    secondary_home = tmp_path / "secondary"
    launch_home.mkdir()
    secondary_home.mkdir()
    (launch_home / "config.yaml").write_text("agent:\n  pdf_input_mode: text\n", encoding="utf-8")
    (secondary_home / "config.yaml").write_text("agent:\n  pdf_input_mode: native\n", encoding="utf-8")

    fake_cli = types.ModuleType("cli")
    fake_cli._IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}
    monkeypatch.setitem(sys.modules, "cli", fake_cli)
    monkeypatch.setattr(server, "_hermes_home", launch_home)
    monkeypatch.setattr("shutil.which", lambda _name: None)

    sid = "pdf-native-profile-test"
    session = _make_session(secondary_home, sid, provider="gemini", model="gemini-4-neon")
    server._sessions[sid] = session
    try:
        # Launch profile sets pdf_input_mode=text, while session's profile_home sets pdf_input_mode=native.
        # @_profile_scoped must resolve secondary_home's config so native attach succeeds without pdftoppm.
        resp = server.handle_request({
            "id": "1",
            "method": "pdf.attach",
            "params": {"session_id": sid, "content_base64": _TINY_PDF_B64, "filename": "quarterly.pdf"},
        })
        assert "result" in resp, resp
        validated = PdfAttachResult.model_validate(resp["result"])
        assert validated.attached is True
        assert validated.native_document is True
        assert validated.path == session["attached_documents"][0]["path"]
        assert validated.filename == "quarterly.pdf"
        assert validated.pages_attached == 0
        assert validated.count == 1
        assert len(session["attached_documents"]) == 1
        assert Path(validated.path).name.startswith("quarterly")

        # image.detach removes the staged PDF using the path returned by pdf.attach and reports combined count=0
        detach_resp = server.handle_request({
            "id": "2",
            "method": "image.detach",
            "params": {"session_id": sid, "path": validated.path},
        })
        assert detach_resp["result"] == {"detached": True, "count": 0}
        assert session["attached_documents"] == []

        # Anthropic & Gemini 2.5 user turns also support native pdf.attach without pdftoppm
        for extra_sid, prov, mod, mode in (
            ("pdf-anthropic-test", "anthropic", "claude-sonnet-4-5", "anthropic_messages"),
            ("pdf-gemini25-test", "gemini", "gemini-2.5-pro", "chat_completions"),
        ):
            s_extra = _make_session(secondary_home, extra_sid, provider=prov, model=mod)
            s_extra["agent"].api_mode = mode
            server._sessions[extra_sid] = s_extra
            try:
                r_extra = server.handle_request({
                    "id": extra_sid,
                    "method": "pdf.attach",
                    "params": {"session_id": extra_sid, "content_base64": _TINY_PDF_B64, "filename": "brief.pdf"},
                })
                assert "result" in r_extra, r_extra
                v_extra = PdfAttachResult.model_validate(r_extra["result"])
                assert v_extra.native_document is True and v_extra.path
            finally:
                server._sessions.pop(extra_sid, None)
    finally:
        server._sessions.pop(sid, None)


def test_attached_documents_lifecycle_owner_forward_unstage_and_queue(tmp_path: Path):
    session = _make_session(tmp_path, "s-life", provider="gemini", model="gemini-4-neon")
    session["attached_documents"] = [{"path": str(tmp_path / "a.pdf"), "filename": "a.pdf", "mime_type": "application/pdf"}]

    refusal = SimpleNamespace(ledger_status="running")
    assert owner_forward.forwardable(refusal, session, "summarize", {}) is False

    # _enqueue_prompt does not merge doc-bearing turns into text-only queued_prompt
    _enqueue_prompt(session, "first", None)
    _enqueue_prompt(session, "second with doc", None, attached_documents=list(session["attached_documents"]))
    assert session["queued_prompt"]["text"] == "first"
    assert len(session["queued_prompts"]) == 1
    assert session["queued_prompts"][0]["attached_documents"][0]["filename"] == "a.pdf"

    # _unstage_refused_images clears both attached_images and attached_documents
    session["attached_images"] = [str(tmp_path / "img.png")]
    dropped = server._unstage_refused_images(session)
    assert dropped == 2
    assert session["attached_images"] == []
    assert session["attached_documents"] == []


def test_route_turn_documents_and_history_projection(tmp_path: Path):
    pdf_path = tmp_path / "deck.pdf"
    pdf_path.write_bytes(_TINY_PDF)
    spoof_path = tmp_path / "spoof.pdf"
    spoof_path.write_text("<html>fake</html>", encoding="utf-8")

    gemini_agent = SimpleNamespace(provider="gemini", model="gemini-4-neon", base_url="", requested_provider="gemini")
    deepseek_agent = SimpleNamespace(provider="deepseek", model="deepseek-chat", base_url="", requested_provider="deepseek")

    with patch("hermes_cli.config.load_config", return_value={"agent": {"pdf_input_mode": "native"}}):
        native_out = server._route_turn_documents(
            gemini_agent,
            "Summarize this",
            [{"path": str(pdf_path), "filename": "deck.pdf", "mime_type": "application/pdf"}],
        )
        assert isinstance(native_out, list)
        assert native_out[0] == {"type": "text", "text": "Summarize this"}
        assert native_out[1]["type"] == "document" and native_out[1]["filename"] == "deck.pdf"

        # Spoofed PDF bytes degrade to path note rather than sending HTML as application/pdf
        spoof_out = server._route_turn_documents(
            gemini_agent,
            "Summarize this",
            [{"path": str(spoof_path), "filename": "spoof.pdf", "mime_type": "application/pdf"}],
        )
        assert isinstance(spoof_out, str) and "spoof.pdf" in spoof_out

        fb_out = server._route_turn_documents(
            deepseek_agent,
            "Summarize this",
            [{"path": str(pdf_path), "filename": "deck.pdf", "mime_type": "application/pdf"}],
        )
        assert isinstance(fb_out, str) and "deck.pdf" in fb_out

    big_b64 = "A" * 400_000
    rendered = _coerce_message_text(
        [{"type": "document", "filename": "a.pdf", "text": big_b64, "data": big_b64}],
        image_urls=False,
    )
    assert rendered.strip() == "[document: a.pdf]"


def test_queued_turn_attachment_isolation_in_admit_and_compute_host(tmp_path: Path, monkeypatch):
    session = _make_session(tmp_path, "s-iso", provider="gemini", model="gemini-4-neon")
    session["agent"].clear_interrupt = lambda: None
    live_img = str(tmp_path / "live.png")
    live_doc = {"path": str(tmp_path / "live.pdf"), "filename": "live.pdf", "mime_type": "application/pdf"}
    queued_doc = {"path": str(tmp_path / "queued.pdf"), "filename": "queued.pdf", "mime_type": "application/pdf"}
    session["attached_images"] = [live_img]
    session["attached_documents"] = [live_doc]

    monkeypatch.setattr(server, "_ensure_active_session_slot", lambda _sid, _sess: None)

    # 1. Queued PDF-only turn must NOT steal live composer images in _admit_prompt_turn
    admitted = server._admit_prompt_turn(
        "s-iso", session, "queued pdf", None, None, None, attached_documents=[queued_doc],
    )
    assert admitted is not None
    images, _agent = admitted
    assert images == []
    assert session["_turn_attached_documents"] == [queued_doc]
    assert session["attached_images"] == [live_img]
    assert session["attached_documents"] == [live_doc]

    # 2. Compute-host turn frame: queued PDF-only does not steal live images, queued image-only does not steal live docs
    frame_pdf = server._compute_host_turn_frame(
        "r1", "s-iso", session, "queued pdf", image_paths=None, attached_documents=[queued_doc],
    )
    assert frame_pdf["attached_images"] == []
    assert frame_pdf["attached_documents"] == [queued_doc]

    frame_img = server._compute_host_turn_frame(
        "r2", "s-iso", session, "queued img", image_paths=[str(tmp_path / "q.png")], attached_documents=None,
    )
    assert frame_img["attached_images"] == [str(tmp_path / "q.png")]
    assert frame_img["attached_documents"] == []

    # 3. agent=None refusal must neither wipe live composer docs nor leave stale _turn_attached_documents
    session["agent"] = None
    monkeypatch.setattr(server, "_emit_terminal_turn_error", lambda *a, **k: None)
    assert server._admit_prompt_turn("s-iso", session, "hi", None, None, None) is None
    assert "_turn_attached_documents" not in session
    assert session["attached_documents"] == [live_doc]
    assert session["attached_images"] == [live_img]

    # 4. Queued text-only turn (queued_prompt_generation set, image_paths=None, attached_documents=None)
    #    must NEVER steal newly staged live composer images or documents.
    session["agent"] = SimpleNamespace(
        provider="gemini", model="gemini-4-neon", base_url="", requested_provider="gemini",
        clear_interrupt=lambda: None,
    )
    session["_queued_prompt_generation"] = 7
    admitted_q = server._admit_prompt_turn(
        "s-iso", session, "queued text only", None, None, None,
        attached_documents=None, queued_prompt_generation=7,
    )
    assert admitted_q is not None
    assert admitted_q[0] == []
    assert session["_turn_attached_documents"] == []
    assert session["attached_images"] == [live_img]
    assert session["attached_documents"] == [live_doc]

    frame_q = server._compute_host_turn_frame(
        "r3", "s-iso", session, "queued text only", queued_prompt_generation=7,
    )
    assert frame_q["attached_images"] == []
    assert frame_q["attached_documents"] == []


def test_reset_retry_persist_history_and_pdf_attach_edge_cases(tmp_path: Path, monkeypatch):
    # 1. /new (_reset_session_agent) clears attached_documents; /retry refuses staged attached_documents with 4018
    doc = {"path": str(tmp_path / "old.pdf"), "filename": "old.pdf", "mime_type": "application/pdf"}
    session = _make_session(tmp_path, "s-edge", provider="gemini", model="gemini-4-neon")
    session["attached_documents"] = [doc]
    session["staged_native_media"] = {"clip.mp4": {"path": str(tmp_path / "clip.mp4"), "kind": "video"}}
    session["history"] = [{"role": "user", "content": "ask"}, {"role": "assistant", "content": "reply"}]

    retry_resp = server._cmd_retry("r-retry", {}, session, "retry", "")
    assert retry_resp.get("error", {}).get("code") == 4018

    with patch.object(server, "_set_session_context", return_value=[]), \
         patch.object(server, "_clear_session_context"), \
         patch.object(server, "_rebuild_session_agent", return_value=session["agent"]), \
         patch.object(server, "_session_info", return_value={}), \
         patch.object(server, "_emit"), \
         patch.object(server, "_restart_slash_worker"):
        server._reset_session_agent("s-edge", session)
    assert session["attached_documents"] == []
    assert session["staged_native_media"] == {}

    # 2. Native-PDF-only persist_user_message drops API-only notes and preserves [document: ...] marker
    from agent.session_persistence import durable_user_row_content
    from session_rules.turns import _durable_content

    run_msg = server._prepend_note(
        [
            {"type": "text", "text": "Summarize this"},
            {"type": "document", "mime_type": "application/pdf", "data": _TINY_PDF_B64, "filename": "report.pdf"},
        ],
        "[System note: The user interrupted your speech mid-sentence.]",
    )
    persist_override = server._build_persist_user_message("Summarize this", [], run_msg)
    assert isinstance(persist_override, list)
    durable_c, _ = durable_user_row_content(
        SimpleNamespace(_persist_user_message_override=persist_override),
        {"role": "user", "content": run_msg},
        run_msg,
        None,
    )
    durable_text = _durable_content(durable_c)
    assert "interrupted your speech" not in durable_text
    assert "Summarize this" in durable_text and "[document: report.pdf]" in durable_text

    # 3. Combined image + native PDF projects without leaking raw base64 image data URLs
    png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
    img_path = tmp_path / "shot.png"
    img_path.write_bytes(png_bytes)
    img_url = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")
    combined_run = [
        {"type": "text", "text": f"Compare\n\n[Image attached at: {img_path}]"},
        {"type": "image_url", "image_url": {"url": img_url}},
        {"type": "document", "mime_type": "application/pdf", "data": _TINY_PDF_B64, "filename": "doc.pdf"},
    ]
    persist_both = server._build_persist_user_message("Compare", [str(img_path)], combined_run)
    projected = server._history_to_messages([{"role": "user", "content": persist_both}], image_urls=True)
    assert "data:image/png;base64," not in projected[0]["text"]
    assert f"@image:{img_path}" in projected[0]["text"]
    assert "[document: doc.pdf]" in projected[0]["text"]

    # 4. pdf.attach returns 5028 (not uncaught exception) on staging error, and works for lazy/compute-host agent=None
    (tmp_path / "config.yaml").write_text(
        "model:\n  provider: anthropic\n  default: claude-sonnet-4-5\nagent:\n  pdf_input_mode: native\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("shutil.which", lambda _name: None)
    session["agent"] = None
    server._sessions["s-edge"] = session
    try:
        with patch.object(server, "_stage_session_file_attachment", side_effect=PermissionError("disk readonly")):
            err_resp = server.handle_request({
                "id": "e1",
                "method": "pdf.attach",
                "params": {"session_id": "s-edge", "content_base64": _TINY_PDF_B64, "filename": "ro.pdf"},
            })
        assert err_resp.get("error", {}).get("code") == 5028

        ok_resp = server.handle_request({
            "id": "e2",
            "method": "pdf.attach",
            "params": {"session_id": "s-edge", "content_base64": _TINY_PDF_B64, "filename": "lazy.pdf"},
        })
        assert ok_resp.get("result", {}).get("native_document") is True
    finally:
        server._sessions.pop("s-edge", None)

    # 5. Concurrent pdf.attach during compute-host submit_turn is preserved (only sent docs are removed)
    doc1 = {"path": str(tmp_path / "d1.pdf"), "filename": "d1.pdf", "mime_type": "application/pdf"}
    doc2 = {"path": str(tmp_path / "d2.pdf"), "filename": "d2.pdf", "mime_type": "application/pdf"}
    race_session = _make_session(tmp_path, "s-race", provider="gemini", model="gemini-4-neon")
    race_session["attached_documents"] = [doc1]

    def _submit_turn(frame, on_complete=None):
        assert frame["attached_documents"] == [doc1]
        race_session["attached_documents"].append(doc2)

    with patch.object(server, "_load_dashboard_process_isolation_config", return_value={"turn_isolation": True}), \
         patch.object(server, "_get_compute_host_supervisor", return_value=SimpleNamespace(submit_turn=_submit_turn)), \
         patch.object(server, "_session_cwd", return_value=str(tmp_path)), \
         patch.object(server, "_context_cwd_is_launch_artifact", return_value=False), \
         patch.object(server, "_session_source", return_value="desktop"), \
         patch.object(server, "_session_auth_user_id", return_value=None):
        res = server._submit_prompt_to_compute_host("r-race", "s-race", race_session, "hello")
    assert "result" in res
    assert race_session["attached_documents"] == [doc2]


def test_route_turn_documents_skips_secret_pdf(tmp_path: Path):
    secret_pdf = tmp_path / "secret.pdf"
    secret_pdf.write_bytes(b"%PDF-1.4\n(AKIAIOSFODNN7EXAMPLE)\n%%EOF\n")
    gemini_agent = SimpleNamespace(provider="gemini", model="gemini-4-neon", base_url="", requested_provider="gemini")

    with patch("hermes_cli.config.load_config", return_value={"agent": {"pdf_input_mode": "native"}}):
        out = server._route_turn_documents(
            gemini_agent,
            "Summarize this",
            [{"path": str(secret_pdf), "filename": "secret.pdf", "mime_type": "application/pdf"}],
        )

    assert isinstance(out, str)
    assert "secret.pdf" in out


def test_pdf_attach_rejects_beyond_per_turn_cap(tmp_path: Path):
    from agent.native_media_refs import MAX_NATIVE_ATTACHMENTS_PER_TURN

    pdf_path = tmp_path / "extra.pdf"
    pdf_path.write_bytes(_TINY_PDF)
    sid = "pdf-cap-test"
    session = _make_session(tmp_path, sid, provider="gemini", model="gemini-4-neon")
    session["attached_documents"] = [
        {"path": str(pdf_path), "filename": f"d{i}.pdf", "mime_type": "application/pdf"}
        for i in range(MAX_NATIVE_ATTACHMENTS_PER_TURN)
    ]
    server._sessions[sid] = session
    try:
        with patch("hermes_cli.config.load_config", return_value={"agent": {"pdf_input_mode": "native"}}):
            resp = server.handle_request({
                "jsonrpc": "2.0",
                "id": 99,
                "method": "pdf.attach",
                "params": {"session_id": sid, "content_base64": _TINY_PDF_B64, "filename": "extra.pdf"},
            })
        assert "error" in resp
        assert resp["error"]["code"] == 4018
        assert len(session["attached_documents"]) == MAX_NATIVE_ATTACHMENTS_PER_TURN
    finally:
        server._sessions.pop(sid, None)


def test_compute_host_forwards_staged_native_media_and_pdf_attach_security_edges(tmp_path: Path):
    """Covers: (1) compute-host frame forwards staged_native_media and ComputeHost._ensure_server_session restores it;
    (2) pdf.attach falls back to pdftoppm for secret-bearing PDFs (never native_document=True);
    (3) pdf.attach unlinks staged file if cap fills concurrently; (4) _route_turn_documents enforces shared caps."""
    import base64
    from agent.native_media_refs import MAX_NATIVE_ATTACHMENTS_PER_TURN
    from tui_gateway.compute_host import ComputeHost

    # 1. Compute-host staged_native_media forwarding + restoration
    staged = {"note.mp3": {"path": str(tmp_path / "note.mp3"), "filename": "note.mp3", "kind": "audio", "mime_type": "audio/mpeg"}}
    sess = _make_session(tmp_path, "s-ch", provider="gemini", model="gemini-4-neon")
    sess["staged_native_media"] = dict(staged)
    frame = server._compute_host_turn_frame("r-ch", "s-ch", sess, "listen to @file:note.mp3")
    assert frame["staged_native_media"] == staged

    host = ComputeHost(heartbeat_secs=0)
    server._sessions["s-ch"] = _make_session(tmp_path, "s-ch", provider="gemini", model="gemini-4-neon")
    server._sessions["s-ch"]["staged_native_media"] = {}
    try:
        ch_sess = host._ensure_server_session(server, frame)
        assert ch_sess["staged_native_media"] == staged
    finally:
        host._executor.shutdown(wait=False)
        server._sessions.pop("s-ch", None)

    # 2. Finding #3: pdf.attach on secret-bearing PDF fails closed with 4017 even when pdftoppm IS installed
    secret_pdf_b64 = base64.b64encode(b"%PDF-1.4\n(ghp_A1b2C3d4E5f6G7h8I9j0) Tj\n%%EOF\n").decode("ascii")
    sid_sec = "pdf-secret-fallback"
    s_sec = _make_session(tmp_path, sid_sec, provider="gemini", model="gemini-4-neon")
    server._sessions[sid_sec] = s_sec
    try:
        with patch("hermes_cli.config.load_config", return_value={"agent": {"pdf_input_mode": "native"}}), \
             patch("shutil.which", return_value="/usr/bin/pdftoppm"), \
             patch("subprocess.run", side_effect=AssertionError("pdftoppm must not run on secret PDF")):
            resp_sec = server.handle_request({
                "jsonrpc": "2.0", "id": 101, "method": "pdf.attach",
                "params": {"session_id": sid_sec, "content_base64": secret_pdf_b64, "filename": "secret.pdf"},
            })
        assert resp_sec.get("error", {}).get("code") == 4017
        assert s_sec["attached_documents"] == []
        assert s_sec["attached_images"] == []
    finally:
        server._sessions.pop(sid_sec, None)

    # 3. Post-stage lock race in pdf.attach unlinks staged file and returns 5028
    sid_race = "pdf-race-unlink"
    s_race = _make_session(tmp_path, sid_race, provider="gemini", model="gemini-4-neon")
    staged_file = tmp_path / "raced.pdf"
    staged_file.write_bytes(_TINY_PDF)

    def _stage_and_fill_cap(*args, **kwargs):
        s_race["attached_documents"] = [
            {"path": str(tmp_path / f"d{i}.pdf"), "filename": f"d{i}.pdf", "mime_type": "application/pdf"}
            for i in range(MAX_NATIVE_ATTACHMENTS_PER_TURN)
        ]
        return str(staged_file), "raced.pdf"

    server._sessions[sid_race] = s_race
    try:
        with patch("hermes_cli.config.load_config", return_value={"agent": {"pdf_input_mode": "native"}}), \
             patch.object(server, "_stage_session_file_attachment", side_effect=_stage_and_fill_cap):
            resp_race = server.handle_request({
                "jsonrpc": "2.0", "id": 102, "method": "pdf.attach",
                "params": {"session_id": sid_race, "content_base64": _TINY_PDF_B64, "filename": "raced.pdf"},
            })
        assert resp_race.get("error", {}).get("code") == 4018
        assert not staged_file.exists()
    finally:
        server._sessions.pop(sid_race, None)

    # 4. _route_turn_documents enforces shared max_attachments and max_total_bytes from @file: siblings
    p1 = tmp_path / "p1.pdf"
    p1.write_bytes(_TINY_PDF)
    gemini_agent = SimpleNamespace(provider="gemini", model="gemini-4-neon", base_url="", requested_provider="gemini")
    with patch("hermes_cli.config.load_config", return_value={"agent": {"pdf_input_mode": "native"}}):
        capped_out = server._route_turn_documents(
            gemini_agent, "Check", [{"path": str(p1), "filename": "p1.pdf", "mime_type": "application/pdf"}],
            max_attachments=0, max_total_bytes=1024,
        )
    assert isinstance(capped_out, str) and "p1.pdf" in capped_out


def test_claim_submit_turn_goal_resume_recognizes_attached_documents(tmp_path: Path):
    """Finding #5: _claim_submit_turn passes media=True when attached_documents is non-empty so
    idle PDF submits with a stale goal_resume token are not silently cancelled."""
    session = _make_session(tmp_path, "s-goal-pdf", provider="gemini", model="gemini-4-neon")
    session["attached_documents"] = [
        {"path": str(tmp_path / "doc.pdf"), "filename": "doc.pdf", "mime_type": "application/pdf"}
    ]
    seen: list[bool] = []

    def _fake_resolve(_sess, _text, _token, *, media=False):
        seen.append(media)
        return "What's in this attachment?" if media else None

    with patch.object(server, "_resolved_resume_text", side_effect=_fake_resolve), \
         patch.object(server, "_lock_in_submit_turn", return_value=(None, {})):
        err, _fields, text = server._claim_submit_turn(
            "r-goal", "s-goal-pdf", session, "stale", {"goal_resume": "tok"}, False, None, None, None, False,
        )
    assert err is None
    assert seen == [True]
    assert text == "What's in this attachment?"


def test_compute_host_prunes_referenced_staged_native_media_only(tmp_path: Path):
    """Finding #8: _submit_prompt_to_compute_host prunes referenced staged_native_media entries
    from the parent while preserving unreferenced and concurrently re-staged entries."""
    sent_entry = {"path": str(tmp_path / "a.pdf"), "filename": "a.pdf", "kind": "document", "mime_type": "application/pdf"}
    kept_entry = {"path": str(tmp_path / "b.pdf"), "filename": "b.pdf", "kind": "document", "mime_type": "application/pdf"}
    raced_old = {"path": str(tmp_path / "c_old.pdf"), "filename": "c_old.pdf", "kind": "document", "mime_type": "application/pdf"}
    raced_new = {"path": str(tmp_path / "c_new.pdf"), "filename": "c_new.pdf", "kind": "document", "mime_type": "application/pdf"}

    session = _make_session(tmp_path, "s-prune", provider="gemini", model="gemini-4-neon")
    session["staged_native_media"] = {
        "a.pdf": dict(sent_entry),
        "b.pdf": dict(kept_entry),
        "c.pdf": dict(raced_old),
    }

    def _submit_turn(frame, on_complete=None):
        assert set(frame["staged_native_media"].keys()) == {"a.pdf", "b.pdf", "c.pdf"}
        # Simulate concurrent re-attach of c.pdf while submit_turn was dispatching
        session["staged_native_media"]["c.pdf"] = dict(raced_new)

    with patch.object(server, "_load_dashboard_process_isolation_config", return_value={"turn_isolation": True}), \
         patch.object(server, "_get_compute_host_supervisor", return_value=SimpleNamespace(submit_turn=_submit_turn)), \
         patch.object(server, "_session_cwd", return_value=str(tmp_path)), \
         patch.object(server, "_context_cwd_is_launch_artifact", return_value=False), \
         patch.object(server, "_session_source", return_value="desktop"), \
         patch.object(server, "_session_auth_user_id", return_value=None):
        res = server._submit_prompt_to_compute_host("r-p", "s-prune", session, "Check @file:a.pdf and @file:c.pdf")

    assert "result" in res
    assert "a.pdf" not in session["staged_native_media"]
    assert session["staged_native_media"]["b.pdf"] == kept_entry
    assert session["staged_native_media"]["c.pdf"] == raced_new


def test_route_turn_documents_fallback_preserves_video_index_zero_and_history_projection(tmp_path: Path):
    """P1-10: Fallback PDF note merges into parts[0]['text'] instead of shifting [Video attached at: ...]
    off index 0, preventing raw base64 video frame leaks during history projection."""
    from agent.media_input import VIDEO_GROUP_LABEL_PREFIX
    from tui_gateway.session_history import _user_media_display_text

    missing_pdf = tmp_path / "gone.pdf"
    mp4 = tmp_path / "clip.mp4"
    mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00")
    video_run = [
        {"type": "text", "text": f"Check clip\n\n[Video attached at: {mp4} | 3.0s]"},
        {"type": "text", "text": f"{VIDEO_GROUP_LABEL_PREFIX}{mp4} | 2 frames in order]"},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,/9j/4AAQ"}},
    ]
    gemini_agent = SimpleNamespace(provider="gemini", model="gemini-4-neon", base_url="", requested_provider="gemini")
    with patch("hermes_cli.config.load_config", return_value={"agent": {"pdf_input_mode": "native"}}):
        out = server._route_turn_documents(
            gemini_agent,
            video_run,
            [{"path": str(missing_pdf), "filename": "gone.pdf", "mime_type": "application/pdf"}],
        )
    assert isinstance(out, list)
    assert len(out) == 3
    assert out[0]["type"] == "text"
    assert "gone.pdf" in out[0]["text"]
    assert f"[Video attached at: {mp4} | 3.0s]" in out[0]["text"]
    assert out[1]["text"].startswith(VIDEO_GROUP_LABEL_PREFIX)
    projected = _user_media_display_text(out)
    assert projected is not None
    assert "data:image/jpeg;base64," not in projected
    assert f"[Video attached at: {mp4} | 3.0s]" in projected


def test_session_supports_native_pdf_honors_pending_model_switch_with_built_agent(tmp_path: Path):
    """P2-8: _session_supports_native_pdf honors pending_model_switch even when agent is already built,
    and checks pending provider before stale model_override provider when agent is None."""
    sess_built = _make_session(tmp_path, "s-pend-built", provider="anthropic", model="claude-sonnet-4-5")
    sess_built["agent"].api_mode = "anthropic_messages"
    sess_built["pending_model_switch"] = {"display_provider": "deepseek", "display_model": "deepseek-chat"}

    sess_lazy = _make_session(tmp_path, "s-pend-lazy", provider="deepseek", model="deepseek-chat")
    sess_lazy["agent"] = None
    sess_lazy["model_override"] = {"provider": "deepseek", "model": "deepseek-chat"}
    sess_lazy["pending_model_switch"] = {"display_provider": "gemini", "display_model": "gemini-2.5-pro"}

    with patch("hermes_cli.config.load_config", return_value={}):
        assert server._session_supports_native_pdf(sess_built) is False
        assert server._session_supports_native_pdf(sess_lazy) is True


def test_pdf_attach_accepts_pdf_15_xref_predictor_12_stream(tmp_path: Path, monkeypatch):
    """P0-5: Ordinary PDF 1.5+ files with /Type /XRef /Filter /FlateDecode /DecodeParms << /Columns 4 /Predictor 12 >>
    attach natively without triggering a false-positive 4017 error."""
    import zlib

    # Minimal valid PDF 1.5 with compressed XRef stream using PNG-Up Predictor 12 (no secrets)
    xref_raw = b"\x02\x01\x00\x00\x00"  # PNG Up filter row (Columns=4 -> 5 bytes per row)
    xref_compressed = zlib.compress(xref_raw)
    pdf_15 = (
        b"%PDF-1.5\n"
        b"1 0 obj << /Type /Catalog >> endobj\n"
        b"2 0 obj << /Type /XRef /Filter /FlateDecode /DecodeParms << /Columns 4 /Predictor 12 >> "
        b"/Length " + str(len(xref_compressed)).encode("ascii") + b" >>\nstream\n"
        + xref_compressed + b"\nendstream\nendobj\n%%EOF\n"
    )
    pdf_15_b64 = base64.b64encode(pdf_15).decode("ascii")

    sid = "pdf-15-xref-ok"
    session = _make_session(tmp_path, sid, provider="gemini", model="gemini-4-neon")
    server._sessions[sid] = session
    monkeypatch.setattr("shutil.which", lambda _name: None)
    try:
        with patch("hermes_cli.config.load_config", return_value={"agent": {"pdf_input_mode": "native"}}):
            resp = server.handle_request({
                "jsonrpc": "2.0",
                "id": 150,
                "method": "pdf.attach",
                "params": {"session_id": sid, "content_base64": pdf_15_b64, "filename": "chrome-print.pdf"},
            })
        assert "result" in resp, resp
        assert resp["result"]["native_document"] is True
        assert resp["result"]["filename"] == "chrome-print.pdf"
    finally:
        server._sessions.pop(sid, None)


def test_pdf_attach_unconditional_redaction_gate_long_handler_and_single_scan(tmp_path: Path, monkeypatch):
    """E2.4+H1.2, E3.4+H4.2, H3.4, E2.5, H3.5:
    - first_page, 16 MiB secret PDF, and non-native model all fail closed with 4017 without running pdftoppm.
    - pdf.attach is in _LONG_HANDLERS and records sha256 so _route_turn_documents skips the 2nd scan.
    - _route_turn_documents sanitizes filenames and masks raw paths in fallback notes.
    - session_history._history_dict_text extracts nested file.filename."""
    import hashlib
    from tui_gateway.session_history import _history_dict_text

    assert "pdf.attach" in server._LONG_HANDLERS

    secret_small = b"%PDF-1.4\n(ghp_A1b2C3d4E5f6G7h8I9j0) Tj\n%%EOF\n"
    secret_small_b64 = base64.b64encode(secret_small).decode("ascii")
    # 16 MiB secret PDF (> 15 MiB native cap, <= 50 MiB attach cap)
    secret_16mb = tmp_path / "big_secret.pdf"
    secret_16mb.write_bytes(b"%PDF-1.4\n(AKIAIOSFODNN7EXAMPLE)\n" + (b"%" * (16 * 1024 * 1024)) + b"\n%%EOF\n")

    fake_cli = types.ModuleType("cli")
    fake_cli._IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}
    fake_cli._resolve_attachment_path = lambda p: Path(p)
    monkeypatch.setitem(sys.modules, "cli", fake_cli)
    monkeypatch.setattr("shutil.which", lambda _name: "/usr/bin/pdftoppm")

    with patch("subprocess.run", side_effect=AssertionError("pdftoppm must not run on secret PDF")):
        # 1. Explicit first_page on native Gemini model
        s1 = _make_session(tmp_path, "s-sec-fp", provider="gemini", model="gemini-4-neon")
        server._sessions["s-sec-fp"] = s1
        try:
            with patch("hermes_cli.config.load_config", return_value={"agent": {"pdf_input_mode": "native"}}):
                r1 = server.handle_request({
                    "id": "fp1", "method": "pdf.attach",
                    "params": {"session_id": "s-sec-fp", "content_base64": secret_small_b64, "first_page": 1},
                })
            assert r1.get("error", {}).get("code") == 4017
        finally:
            server._sessions.pop("s-sec-fp", None)

        # 2. 16 MiB secret PDF via path on native Gemini model
        s2 = _make_session(tmp_path, "s-sec-16mb", provider="gemini", model="gemini-4-neon")
        server._sessions["s-sec-16mb"] = s2
        try:
            with patch("hermes_cli.config.load_config", return_value={"agent": {"pdf_input_mode": "native"}}):
                r2 = server.handle_request({
                    "id": "big1", "method": "pdf.attach",
                    "params": {"session_id": "s-sec-16mb", "path": str(secret_16mb)},
                })
            assert r2.get("error", {}).get("code") == 4017
        finally:
            server._sessions.pop("s-sec-16mb", None)

        # 3. Non-native openai/gpt-4o route
        s3 = _make_session(tmp_path, "s-sec-nonnative", provider="openai", model="gpt-4o")
        server._sessions["s-sec-nonnative"] = s3
        try:
            with patch("hermes_cli.config.load_config", return_value={"agent": {"pdf_input_mode": "text"}}):
                r3 = server.handle_request({
                    "id": "nn1", "method": "pdf.attach",
                    "params": {"session_id": "s-sec-nonnative", "content_base64": secret_small_b64},
                })
            assert r3.get("error", {}).get("code") == 4017
        finally:
            server._sessions.pop("s-sec-nonnative", None)

    # E3.4+H4.2: Clean PDF scanned exactly once across pdf.attach + _route_turn_documents
    scan_calls = 0
    real_scan = __import__("tools.media_io", fromlist=["pdf_has_redacted_text"]).pdf_has_redacted_text

    def _counting_scan(raw, redactor):
        nonlocal scan_calls
        scan_calls += 1
        return real_scan(raw, redactor)

    s_ok = _make_session(tmp_path, "s-once", provider="gemini", model="gemini-4-neon")
    server._sessions["s-once"] = s_ok
    try:
        with patch("hermes_cli.config.load_config", return_value={"agent": {"pdf_input_mode": "native"}}), \
             patch("agent.native_media_refs.pdf_has_redacted_text", side_effect=_counting_scan):
            r_ok = server.handle_request({
                "id": "ok1", "method": "pdf.attach",
                "params": {"session_id": "s-once", "content_base64": _TINY_PDF_B64, "filename": "once.pdf"},
            })
            assert r_ok["result"]["native_document"] is True
            doc = s_ok["attached_documents"][0]
            assert doc["sha256"] == hashlib.sha256(_TINY_PDF).hexdigest()
            routed = server._route_turn_documents(s_ok["agent"], "Read this", [doc])
            assert isinstance(routed, list) and routed[1]["type"] == "document"
        assert scan_calls == 1
    finally:
        server._sessions.pop("s-once", None)

    # E3.4 TOCTOU defense: if bytes change after attach (sha mismatch), _route_turn_documents re-scans and blocks secrets
    tampered = tmp_path / "tampered.pdf"
    tampered.write_bytes(secret_small)
    with patch("hermes_cli.config.load_config", return_value={"agent": {"pdf_input_mode": "native"}}):
        tampered_out = server._route_turn_documents(
            SimpleNamespace(provider="gemini", model="gemini-4-neon", base_url="", requested_provider="gemini"),
            "Read",
            [{"path": str(tampered), "filename": "tampered.pdf", "mime_type": "application/pdf", "sha256": hashlib.sha256(_TINY_PDF).hexdigest()}],
        )
    assert isinstance(tampered_out, str) and "tampered.pdf" in tampered_out

    # E2.5: Sanitize control chars / newlines / brackets and mask host path in fallback notes
    with patch("hermes_cli.config.load_config", return_value={"agent": {"pdf_input_mode": "text"}}), \
         patch("terminal_backends.credential_files.to_agent_visible_cache_path", return_value=None):
        fb = server._route_turn_documents(
            SimpleNamespace(provider="deepseek", model="deepseek-chat", base_url="", requested_provider="deepseek"),
            "Check",
            [{"path": "/private/host/doc.pdf", "filename": "evil\n[injected]\x07.pdf", "mime_type": "application/pdf"}],
        )
    assert "/private/host/doc.pdf" not in fb
    assert "unavailable in this sandbox" in fb
    assert "\n[injected]" not in fb
    assert "\x07" not in fb

    # H3.5: Nested file.filename extraction matches session_rules/turns.py::_media_marker
    assert _history_dict_text({"type": "file", "file": {"filename": "nested.pdf"}}, image_urls=False) == "[document: nested.pdf]"
    assert _history_dict_text({"type": "input_file", "file": {"filename": "in.pdf"}}, image_urls=False) == "[document: in.pdf]"

"""Contract & security tests for read_file native PDF fast-path and tools.media_io."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from agent.delegation_context import DELEGATED_CHILD_ENV_MARKER
from tools.builtin.files import tool as _file_tools  # registers read_file on registry
from tools.media_io import is_valid_audio_bytes, is_valid_pdf_bytes, normalize_audio_mime, read_file_bounded_nofollow
from tools.builtin.files.tracking import _programmatic_read
from tools.registry import registry
from tools.vision_tools_history_budget import _repeat_counts, _repeat_lock

_TINY_PDF = b"%PDF-1.4\n1 0 obj << /Type /Catalog >> endobj\ntrailer << /Root 1 0 R >>\n%%EOF\n"


@pytest.fixture(autouse=True)
def _isolate_repeat_and_read_tracker():
    from tools.builtin.files.tracking import _read_tracker, _read_tracker_lock
    with _repeat_lock:
        _repeat_counts.clear()
    with _read_tracker_lock:
        _read_tracker.clear()
    yield
    with _repeat_lock:
        _repeat_counts.clear()
    with _read_tracker_lock:
        _read_tracker.clear()


def test_read_file_registry_dispatch_execute_code_and_subagent_cap(tmp_path: Path, monkeypatch):
    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(_TINY_PDF)

    _repeat_counts.clear()
    monkeypatch.delenv(DELEGATED_CHILD_ENV_MARKER, raising=False)
    with (
        patch("agent.image_routing._runtime_main", side_effect=lambda k: {"provider": "gemini", "model": "gemini-4-neon", "base_url": "", "requested_provider": "gemini"}.get(k, "")),
        patch("hermes_cli.config.load_config", return_value={"agent": {"pdf_input_mode": "native"}}),
    ):
        # 1. Interactive model dispatch via registry -> native _multimodal envelope
        res = registry.dispatch("read_file", {"path": str(pdf_path), "offset": 1, "limit": 100})
        assert isinstance(res, dict) and res.get("_multimodal") is True
        assert res["content"][1]["type"] == "document"
        assert res["content"][1]["mime_type"] == "application/pdf"

        # 2. execute_code (_programmatic_read=True) -> NEVER returns _multimodal dict
        tok = _programmatic_read.set(True)
        try:
            prog_res = registry.dispatch("read_file", {"path": str(pdf_path), "offset": 1, "limit": 100})
            assert isinstance(prog_res, str)
        finally:
            _programmatic_read.reset(tok)

        # 3. Explicit pagination (offset > 1) -> stays on text extraction
        paged_res = registry.dispatch("read_file", {"path": str(pdf_path), "offset": 2, "limit": 100})
        assert isinstance(paged_res, str)

        # 4. Subagent reserve_embed cap (3): 4th read is refused with JSON error, not _multimodal
        monkeypatch.setenv(DELEGATED_CHILD_ENV_MARKER, "1")
        monkeypatch.setenv("HERMES_SESSION_ID", f"subagent-{tmp_path.name}")
        for _ in range(3):
            ok = registry.dispatch("read_file", {"path": str(pdf_path), "offset": 1, "limit": 100})
            assert isinstance(ok, dict) and ok.get("_multimodal") is True
        refused = registry.dispatch("read_file", {"path": str(pdf_path), "offset": 1, "limit": 100})
        assert isinstance(refused, str)
        parsed_refusal = json.loads(refused)
        assert parsed_refusal.get("success") is False
        assert "3 time(s)" in parsed_refusal.get("error", "")


def test_read_file_rejects_spoofed_pdf_magic_and_media_io_security(tmp_path: Path):
    fake_pdf = tmp_path / "spoofed.pdf"
    fake_pdf.write_text("<html>not a pdf</html>", encoding="utf-8")
    with (
        patch("agent.image_routing._runtime_main", side_effect=lambda k: {"provider": "gemini", "model": "gemini-4-neon", "base_url": "", "requested_provider": "gemini"}.get(k, "")),
        patch("hermes_cli.config.load_config", return_value={"agent": {"pdf_input_mode": "native"}}),
    ):
        res = registry.dispatch("read_file", {"path": str(fake_pdf), "offset": 1, "limit": 100})
        assert isinstance(res, str)

    assert is_valid_pdf_bytes(_TINY_PDF) is True
    assert is_valid_pdf_bytes(b"<html>fake</html>") is False

    # Audio magic validation: reject HTML and UTF-16LE/BE BOMs; accept WAV & AIFF; normalize aliases
    assert is_valid_audio_bytes(b"<html><body>not audio</body></html>") is False
    assert is_valid_audio_bytes(b"\xff\xfeH\x00e\x00l\x00l\x00o\x00") is False
    assert is_valid_audio_bytes(b"\xfe\xff\x00H\x00e\x00l\x00l\x00o\x00") is False
    assert is_valid_audio_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ") is True
    assert is_valid_audio_bytes(b"FORM\x00\x00\x00\x24AIFFCOMM") is True
    assert normalize_audio_mime("audio/x-wav") == "audio/wav"


@pytest.mark.require_symlinks
def test_read_file_bounded_nofollow_refuses_symlinks(tmp_path: Path):
    real_pdf = tmp_path / "real.pdf"
    real_pdf.write_bytes(_TINY_PDF)
    sym_pdf = tmp_path / "link.pdf"
    sym_pdf.symlink_to(real_pdf)
    assert read_file_bounded_nofollow(str(sym_pdf)) is None


def test_read_file_native_pdf_never_bypasses_secret_redaction(tmp_path: Path, monkeypatch):
    import zlib

    secret = "ghp_1234567890abcdefghij1234567890abcd"
    plain_secret_pdf = tmp_path / "plain_secret.pdf"
    plain_secret_pdf.write_bytes(
        b"%PDF-1.4\n1 0 obj << /Type /Catalog >> endobj\n"
        + f"% Token: {secret}\n".encode("ascii")
        + b"%%EOF\n"
    )
    flate_stream = zlib.compress(f"BT ({secret}) Tj ET".encode("ascii"))
    flate_secret_pdf = tmp_path / "flate_secret.pdf"
    flate_secret_pdf.write_bytes(
        b"%PDF-1.4\n1 0 obj << /Filter /FlateDecode >>\nstream\n"
        + flate_stream
        + b"\nendstream\nendobj\n%%EOF\n"
    )
    tj_split_pdf = tmp_path / "tj_secret.pdf"
    tj_split_pdf.write_bytes(
        b"%PDF-1.4\n1 0 obj\nstream\n"
        + zlib.compress(f"BT [({secret[:14]}) -10 ({secret[14:]})] TJ ET".encode("ascii"))
        + b"\nendstream\nendobj\n%%EOF\n"
    )
    clean_pdf = tmp_path / "clean.pdf"
    clean_pdf.write_bytes(_TINY_PDF)

    _repeat_counts.clear()
    monkeypatch.delenv(DELEGATED_CHILD_ENV_MARKER, raising=False)
    with (
        patch("agent.image_routing._runtime_main", side_effect=lambda k: {"provider": "gemini", "model": "gemini-4-neon", "base_url": "", "requested_provider": "gemini"}.get(k, "")),
        patch("hermes_cli.config.load_config", return_value={"agent": {"pdf_input_mode": "native"}}),
    ):
        for secret_pdf in (plain_secret_pdf, flate_secret_pdf, tj_split_pdf):
            res = registry.dispatch("read_file", {"path": str(secret_pdf), "offset": 1, "limit": 100})
            assert isinstance(res, str), f"Secret-bearing PDF {secret_pdf.name} must NOT attach natively"
            assert secret not in res

        clean_res = registry.dispatch("read_file", {"path": str(clean_pdf), "offset": 1, "limit": 100})
        assert isinstance(clean_res, dict) and clean_res.get("_multimodal") is True


def test_pdf_has_redacted_text_closes_encoding_and_filter_bypasses():
    import base64
    import zlib

    from agent.redact import (
        clear_vault_redaction_values,
        redact_sensitive_text,
        register_vault_redaction_value,
    )
    from tools.media_io import pdf_has_redacted_text

    def redactor(t: str) -> str:
        return redact_sensitive_text(t, file_read=True, secret_file=False)
    tok = "ghp_A1b2C3d4E5f6G7h8I9j0"
    raw_def_comp = zlib.compressobj(wbits=-15)
    raw_deflate = raw_def_comp.compress(f"({tok}) Tj".encode()) + raw_def_comp.flush()

    bypasses = {
        "hex": b"%PDF-1.4\n1 0 obj\n<" + tok.encode().hex().encode() + b"> Tj\nendobj\n",
        "utf16be_hex": b"%PDF-1.4\n1 0 obj\n<" + (b"\xfe\xff" + tok.encode("utf-16-be")).hex().encode() + b"> Tj\nendobj\n",
        "line_cont": b"%PDF-1.4\n1 0 obj\n(ghp_\\\nA1b2C3d4E5f6G7h8I9j0) Tj\nendobj\n",
        "octal": b"%PDF-1.4\n1 0 obj\n(ghp\\137A1b2C3d4E5f6G7h8I9j0) Tj\nendobj\n",
        "ignored_bs": b"%PDF-1.4\n1 0 obj\n(g\\hp_A1b2C3d4E5f6G7h8I9j0) Tj\nendobj\n",
        "tj_no_num": b"%PDF-1.4\n1 0 obj\n[(ghp_)(A1b2C3d4E5f6G7h8I9j0)] TJ\nendobj\n",
        "consec_tj": b"%PDF-1.4\n1 0 obj\n(ghp_A1b2) Tj (C3d4E5f6G7h8I9j0) Tj\nendobj\n",
        "flate_utf16be": (
            b"%PDF-1.4\n1 0 obj\n<</Filter/FlateDecode>>\nstream\n"
            + zlib.compress(b"(\xfe\xff" + tok.encode("utf-16-be") + b") Tj")
            + b"\nendstream\nendobj\n"
        ),
        "utf16be_escaped_paren": (
            b"%PDF-1.4\n(\xfe\xff"
            + ("(note) " + tok).encode("utf-16-be").replace(b")", b"\\)")
            + b") Tj\n"
        ),
        "ascii85_flate": (
            b"%PDF-1.4\n1 0 obj\n<</Filter[/ASCII85Decode/FlateDecode]>>\nstream\n"
            + base64.a85encode(zlib.compress(f"({tok}) Tj".encode()), adobe=True)
            + b"\nendstream\nendobj\n"
        ),
        "double_flate": (
            b"%PDF-1.4\n1 0 obj\n<</Filter[/FlateDecode/FlateDecode]>>\nstream\n"
            + zlib.compress(zlib.compress(f"({tok}) Tj".encode()))
            + b"\nendstream\nendobj\n"
        ),
        "raw_deflate": (
            b"%PDF-1.4\n1 0 obj\n<</Filter/FlateDecode>>\nstream\n" + raw_deflate + b"\nendstream\nendobj\n"
        ),
        "asciihex_stream": (
            b"%PDF-1.4\n1 0 obj\n<</Filter/ASCIIHexDecode>>\nstream\n"
            + f"({tok}) Tj".encode().hex().encode()
            + b">\nendstream\nendobj\n"
        ),
        "lzw_fail_closed": b"%PDF-1.4\n1 0 obj\n<</Filter/LZWDecode>>\nstream\n\x80\x01\x02\nendstream\nendobj\n",
        "stream_desync": (
            b"%PDF-1.4\n% comment ending in stream\n1 0 obj\n<</Filter/FlateDecode>>\nstream\n"
            + zlib.compress(f"({tok}) Tj".encode())
            + b"\nendstream\nendobj\n"
        ),
        "encrypt_hex_name": b"%PDF-1.4\ntrailer <</#45ncrypt 2 0 R>>\n",
    }
    for label, payload in bypasses.items():
        assert pdf_has_redacted_text(payload, redactor) is True, f"PDF bypass not caught: {label}"
        # Negative control: decodable filter streams must return False under a no-op redactor
        if label not in ("lzw_fail_closed", "encrypt_hex_name"):
            assert pdf_has_redacted_text(payload, lambda t: t) is False, f"{label} failed closed vacuously"

    register_vault_redaction_value("VaultPassSecret99")
    try:
        vault_pdf = (
            b"%PDF-1.4\n1 0 obj\n<</Filter/FlateDecode>>\nstream\n"
            + zlib.compress(b"(\xfe\xff" + "VaultPassSecret99".encode("utf-16-be") + b") Tj")
            + b"\nendstream\nendobj\n"
        )
        assert pdf_has_redacted_text(vault_pdf, redactor) is True
    finally:
        clear_vault_redaction_values()

    clean_jpeg = (
        b"%PDF-1.4\n1 0 obj\n<</Type/XObject/Subtype/Image/Filter/DCTDecode>>\n"
        b"stream\n\xff\xd8\xff\xe0JFIF\nendstream\nendobj\n"
    )
    clean_flate = (
        b"%PDF-1.4\n1 0 obj\n<</Filter/FlateDecode>>\nstream\n"
        + zlib.compress(b"BT (Hello world 2026) Tj ET")
        + b"\nendstream\nendobj\n"
    )
    assert pdf_has_redacted_text(clean_jpeg, redactor) is False
    assert pdf_has_redacted_text(clean_flate, redactor) is False


@pytest.mark.platforms("posix")
def test_media_io_fifo_nonblocking_refuses_fifo(tmp_path: Path):
    import os
    from tools.media_io import peek_file_header_nofollow

    fifo = tmp_path / "pipe.pdf"
    os.mkfifo(fifo)
    assert peek_file_header_nofollow(str(fifo)) is None
    assert read_file_bounded_nofollow(str(fifo)) is None


def test_try_read_native_pdf_slot_release_deleted_fallback_and_main_loop_guard(tmp_path: Path):
    from tools.builtin.files.tool import _try_read_native_pdf, read_file_tool
    from tools.vision_tools_history_budget import _count_key

    pdf_p = tmp_path / "slot.pdf"
    pdf_p.write_bytes(_TINY_PDF)
    resolved = pdf_p.resolve()
    key = _count_key(str(resolved))
    _repeat_counts.pop(key, None)

    with (
        patch("tools.builtin.files.tool._get_file_ops"),
        patch("tools.builtin.files.tool._file_ops_uses_host_paths", return_value=True),
        patch("agent.image_routing._runtime_main", return_value="gemini-3-flash"),
        patch("agent.native_media_routing.supports_pdf_in_tool_results", return_value=True),
        patch("agent.native_media_routing.decide_pdf_input_mode", return_value="native"),
        patch("tools.vision_tools_history_budget.resolve_repeat_cap", return_value=1),
        patch("tools.media_io.pdf_has_redacted_text", side_effect=RuntimeError("boom")),
    ):
        with pytest.raises(RuntimeError, match="boom"):
            _try_read_native_pdf(str(pdf_p), resolved, 1, "slot-exc")
    assert _repeat_counts.get(key, 0) == 0

    _repeat_counts[key] = 1
    pdf_p.unlink()
    with (
        patch("tools.builtin.files.tool._get_file_ops"),
        patch("tools.builtin.files.tool._file_ops_uses_host_paths", return_value=True),
        patch("agent.image_routing._runtime_main", return_value="gemini-3-flash"),
        patch("agent.native_media_routing.supports_pdf_in_tool_results", return_value=True),
        patch("agent.native_media_routing.decide_pdf_input_mode", return_value="native"),
        patch("tools.vision_tools_history_budget.resolve_repeat_cap", return_value=1),
    ):
        assert _try_read_native_pdf(str(pdf_p), resolved, 1, "slot-gone") is None
    _repeat_counts.pop(key, None)

    pdf_p.write_bytes(_TINY_PDF)
    with (
        patch("tools.builtin.files.tool._get_file_ops"),
        patch("tools.builtin.files.tool._file_ops_uses_host_paths", return_value=True),
        patch("agent.image_routing._runtime_main", return_value="gemini-3-flash"),
        patch("agent.native_media_routing.supports_pdf_in_tool_results", return_value=True),
        patch("agent.native_media_routing.decide_pdf_input_mode", return_value="native"),
        patch("tools.vision_tools_history_budget.resolve_repeat_cap", return_value=0),
    ):
        results = [read_file_tool(str(pdf_p), task_id=f"main-loop-{tmp_path.name}") for _ in range(5)]
    assert all(isinstance(r, dict) and r.get("_multimodal") is True for r in results[:3])
    assert isinstance(results[3], str) and "BLOCKED" in results[3]


def test_is_valid_video_bytes_containers_and_spoof_rejection():
    from tools.media_io import is_valid_video_bytes

    valid_samples = (
        b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00",
        b"\x00\x00\x00\x14ftypqt  \x00\x00\x00\x00",
        b"\x1a\x45\xdf\xa3" + b"\x00" * 16,
        b"RIFF\x24\x00\x00\x00AVI LIST",
        b"\x00\x00\x01\xba" + b"\x00" * 12,
        b"FLV\x01\x05\x00\x00\x00\x09\x00\x00\x00",
        b"OggS" + b"\x00" * 12,
        b"\x47" + b"\x00" * 187 + b"\x47" + b"\x00" * 8,
    )
    for sample in valid_samples:
        assert is_valid_video_bytes(sample) is True

    invalid_samples = (
        b"",
        b"short",
        b"<html>not video</html>",
        b"%PDF-1.4\n1 0 obj\n",
        b"\xff\xfe" + b"\x00" * 16,
        b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00",
        b"\x00\x00\x00\x18ftypavif\x00\x00\x00\x00",
        b"RIFF\x24\x00\x00\x00WAVEfmt ",
    )
    for sample in invalid_samples:
        assert is_valid_video_bytes(sample) is False


def test_extract_pdf_strings_edge_cases_and_dict_delimiters():
    from tools.media_io import _extract_pdf_strings

    buf = (
        b"<< /Type /Page /Kids << 4142 >> >> "
        rb"(hello \) world) "
        rb"(trailing\\) "
        b"<4142> "
        b"<4344>> "
        b"<> "
        b"(unclosed (((( <" + b"secret".hex().encode() + b">"
    )
    assert _extract_pdf_strings(buf) == [
        "hello ) world",
        "trailing\\",
        "AB",
        "secret",
    ]


def test_pdf_has_redacted_text_linear_on_adversarial_unclosed_delimiters():
    import time
    import zlib

    from agent.redact import redact_sensitive_text
    from tools.media_io import pdf_has_redacted_text

    def redactor(t: str) -> str:
        return redact_sensitive_text(t, file_read=True, secret_file=False)
    tok = "ghp_A1b2C3d4E5f6G7h8I9j0"

    unclosed_parens = b"%PDF-1.4\n" + (b"(" * 1_000_000)
    unclosed_hex = b"%PDF-1.4\n" + (b"<A" * 200_000)
    flate_bomb_parens = (
        b"%PDF-1.4\n1 0 obj\n<</Filter/FlateDecode>>\nstream\n"
        + zlib.compress(b"(" * 500_000)
        + b"\nendstream\nendobj\n"
    )
    unclosed_then_hex_secret = (
        b"%PDF-1.4\n" + (b"(" * 200_000) + b"<" + tok.encode().hex().encode() + b">"
    )

    t0 = time.monotonic()
    assert pdf_has_redacted_text(unclosed_parens, redactor) is False
    assert pdf_has_redacted_text(unclosed_hex, redactor) is False
    assert pdf_has_redacted_text(flate_bomb_parens, redactor) is False
    assert pdf_has_redacted_text(unclosed_then_hex_secret, redactor) is True
    elapsed = time.monotonic() - t0
    assert elapsed < 10.0, f"PDF scan took too long ({elapsed:.2f}s)"


def test_pdf_validators_property_never_crash_on_arbitrary_bytes():
    """Structured and arbitrary PDF streams satisfy magic-byte and secret-detection invariants."""
    from hypothesis import example, given, strategies as st
    from tools.media_io import is_valid_pdf_bytes, pdf_has_redacted_text

    @st.composite
    def _structured_pdf_with_secret(draw):
        prefix = draw(st.text(alphabet="abcdefghijklmnopqrstuvwxyz 0123456789", max_size=30))
        secret = "SECRET_MARKER_42"
        use_flate = draw(st.booleans())
        body = f"({prefix} ({secret})) Tj".encode()
        if use_flate:
            import zlib
            return b"%PDF-1.4\n1 0 obj\n<</Filter/FlateDecode>>\nstream\n" + zlib.compress(body) + b"\nendstream\nendobj\n"
        return b"%PDF-1.4\n1 0 obj\nstream\n" + body + b"\nendstream\nendobj\n"

    @given(blob=st.binary(max_size=2048))
    @example(blob=b" %PDF-1.4\n")
    @example(blob=b"\x00%PDF-1.4\n")
    @example(blob=b"%PDF-1.7\n")
    def _check_blob(blob: bytes) -> None:
        assert is_valid_pdf_bytes(blob) is blob.startswith(b"%PDF-")
        assert isinstance(pdf_has_redacted_text(blob, lambda t: t), bool)

    @given(pdf=_structured_pdf_with_secret())
    def _check_structured_secret(pdf: bytes) -> None:
        assert is_valid_pdf_bytes(pdf) is True
        assert pdf_has_redacted_text(pdf, lambda t: t) is False
        assert pdf_has_redacted_text(pdf, lambda t: t.replace("SECRET_MARKER_42", "[REDACTED]")) is True

    _check_blob()
    _check_structured_secret()


def test_pdf_fail_closed_on_indirect_filters_spoofed_image_and_ascii85_bomb():
    from tools.media_io import _decode_ascii85, _extract_pdf_strings, pdf_has_redacted_text

    def noop(t: str) -> str:
        return t

    # Indirect /Filter N 0 R, empty /Filter [], /DecodeParms N 0 R, and >4096-byte truncated dict fail closed
    indirect_filter = b"%PDF-1.4\n1 0 obj\n<< /Filter 5 0 R >>\nstream\nhello\nendstream\nendobj\n"
    empty_filter = b"%PDF-1.4\n1 0 obj\n<< /Filter [] >>\nstream\nhello\nendstream\nendobj\n"
    indirect_parms = b"%PDF-1.4\n1 0 obj\n<< /Filter /FlateDecode /DecodeParms 6 0 R >>\nstream\nhello\nendstream\nendobj\n"
    truncated_dict = b"%PDF-1.4\n1 0 obj\n<< /Filter /FlateDecode " + (b" " * 4200) + b">>\nstream\nhello\nendstream\nendobj\n"
    spoofed_img = b"%PDF-1.4\n1 0 obj\n<< /Filter /ASCII85Decode /Title (<< /Subtype /Image /Filter /DCTDecode >>) >>\nstream\n<~87cURD]j~>\nendstream\nendobj\n"
    bare_cr_stream = b"%PDF-1.4\n1 0 obj\n<< /Filter /ASCII85Decode >>\nstream\r87cURD]j~>\rendstream\nendobj\n"

    assert pdf_has_redacted_text(indirect_filter, noop) is True
    assert pdf_has_redacted_text(empty_filter, noop) is True
    assert pdf_has_redacted_text(indirect_parms, noop) is True
    assert pdf_has_redacted_text(truncated_dict, noop) is True
    # Negative + positive control on Adobe-framed ASCII85 (<~...~>) and bare \r streams
    assert pdf_has_redacted_text(spoofed_img, noop) is False
    assert pdf_has_redacted_text(spoofed_img, lambda t: t.replace("Hello", "[REDACTED]")) is True
    assert pdf_has_redacted_text(bare_cr_stream, noop) is False
    assert pdf_has_redacted_text(bare_cr_stream, lambda t: t.replace("Hello", "[REDACTED]")) is True

    # Balanced nested parens per ISO 32000-1 §7.3.4.2
    assert _extract_pdf_strings(b"(outer (inner) tail)") == ["outer (inner) tail"]

    # Bounded ASCII85 aborts before allocating past max_out on 'z' 4x expansion bombs
    assert _decode_ascii85(b"z" * 100 + b"~>", max_out=32) is None
    assert _decode_ascii85(b"<~z~>", max_out=4) == b"\x00\x00\x00\x00"


def test_read_file_native_pdf_exclusions_symlink_refusal_slot_release_and_mtime_reset(tmp_path: Path, monkeypatch):
    """Covers tail, hosted_scope, non-host backend, secret file arg, redacted-PDF slot release, and mtime loop reset."""
    import os
    from tools.builtin.files.tool import _try_read_native_pdf
    from tools.vision_tools_history_budget import _count_key

    pdf_p = tmp_path / "doc.pdf"
    pdf_p.write_bytes(_TINY_PDF)
    secret_pdf = tmp_path / ".env.pdf"
    secret_pdf.write_bytes(_TINY_PDF)
    rt_patch = patch(
        "agent.image_routing._runtime_main",
        side_effect=lambda k: {"provider": "gemini", "model": "gemini-4-neon", "base_url": "", "requested_provider": "gemini"}.get(k, ""),
    )
    cfg_patch = patch("hermes_cli.config.load_config", return_value={"agent": {"pdf_input_mode": "native"}})

    with rt_patch, cfg_patch:
        # tail (negative offset) -> skips native PDF
        assert _try_read_native_pdf(str(pdf_p), pdf_p, offset=1, task_id="t1", tail=10) is None
        # non-host backend -> skips native PDF
        with patch("tools.builtin.files.tool._file_ops_uses_host_paths", return_value=False):
            assert _try_read_native_pdf(str(pdf_p), pdf_p, offset=1, task_id="t1", tail=None) is None
        # hosted_scope active -> skips native PDF
        with patch("tools.builtin.files.tool._hosted_scope.hosted_scope", return_value="hosted"):
            assert _try_read_native_pdf(str(pdf_p), pdf_p, offset=1, task_id="t1", tail=None) is None
        # secret-looking filename -> skips native PDF
        with patch("tools.builtin.files.tool._is_secret_file_arg", return_value=True):
            assert _try_read_native_pdf(str(secret_pdf), secret_pdf, offset=1, task_id="t1", tail=None) is None
        # redacted PDF in subagent mode releases its reserved repeat slot
        redacted_pdf = tmp_path / "redacted.pdf"
        redacted_pdf.write_bytes(b"%PDF-1.4\n(ghp_A1b2C3d4E5f6G7h8I9j0) Tj\n%%EOF\n")
        monkeypatch.setenv(DELEGATED_CHILD_ENV_MARKER, "1")
        monkeypatch.setenv("HERMES_SESSION_ID", f"rel-{tmp_path.name}")
        assert _try_read_native_pdf(str(redacted_pdf), redacted_pdf, offset=1, task_id="t-sub", tail=None) is None
        assert _repeat_counts.get(_count_key(str(redacted_pdf.resolve())), 0) == 0
        monkeypatch.delenv(DELEGATED_CHILD_ENV_MARKER, raising=False)
        # Main-agent 4-read loop guard resets when file changes on disk (size/mtime)
        tid = f"mtime-{tmp_path.name}"
        for _ in range(3):
            res = _try_read_native_pdf(str(pdf_p), pdf_p, offset=1, task_id=tid, tail=None)
            assert isinstance(res, dict) and res.get("_multimodal") is True
        blocked = _try_read_native_pdf(str(pdf_p), pdf_p, offset=1, task_id=tid, tail=None)
        assert isinstance(blocked, str) and "BLOCKED" in blocked
        pdf_p.write_bytes(_TINY_PDF + b"\n% updated\n")
        st = os.stat(pdf_p)
        os.utime(pdf_p, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
        after_edit = _try_read_native_pdf(str(pdf_p), pdf_p, offset=1, task_id=tid, tail=None)
        assert isinstance(after_edit, dict) and after_edit.get("_multimodal") is True


def test_pdf_redaction_closes_trailing_stream_nested_dict_and_unclosed_tail():
    import zlib
    from tools.media_io import NATIVE_AUDIO_EXT_MIME, NATIVE_VIDEO_EXT_MIME, pdf_has_redacted_text

    tok = "sk-live-SUPERSECRETKEY1234567890"
    redactor = lambda t: t.replace(tok, "[REDACTED]")
    noop = lambda t: t
    secret_stream = zlib.compress(f"BT /F1 12 Tf ({tok}) Tj ET".encode("ascii"))
    clean_stream = zlib.compress(b"BT /F1 12 Tf (Hello safe PDF) Tj ET")

    # 1. Trailing stream\n inside stream body before endstream must not fail open
    trailing_secret = (
        b"%PDF-1.4\n1 0 obj\n<< /Length " + str(len(secret_stream)).encode() + b" /Filter /FlateDecode >>\n"
        b"stream\n" + secret_stream + b"stream\nFAKE\nendstream\nendobj\n%%EOF\n"
    )
    trailing_clean = (
        b"%PDF-1.4\n1 0 obj\n<< /Length " + str(len(clean_stream)).encode() + b" /Filter /FlateDecode >>\n"
        b"stream\n" + clean_stream + b"stream\nFAKE\nendstream\nendobj\n%%EOF\n"
    )
    assert pdf_has_redacted_text(trailing_secret, redactor) is True
    assert pdf_has_redacted_text(trailing_clean, noop) is False

    # 2. Nested sub-dict carrying /Subtype /Image /Filter /DCTDecode must not mask outer /Filter /FlateDecode
    nested_single_secret = (
        b"%PDF-1.4\n1 0 obj\n<< /Meta << /Subtype /Image /Filter /DCTDecode >> /Filter /FlateDecode >>\n"
        b"stream\n" + secret_stream + b"\nendstream\nendobj\n%%EOF\n"
    )
    nested_single_clean = (
        b"%PDF-1.4\n1 0 obj\n<< /Meta << /Subtype /Image /Filter /DCTDecode >> /Filter /FlateDecode >>\n"
        b"stream\n" + clean_stream + b"\nendstream\nendobj\n%%EOF\n"
    )
    nested_array_secret = (
        b"%PDF-1.4\n1 0 obj\n<< /Subtype /Image /Meta << /Filter [/DCTDecode] >> /Filter /FlateDecode >>\n"
        b"stream\n" + secret_stream + b"\nendstream\nendobj\n%%EOF\n"
    )
    dup_filter_pdf = (
        b"%PDF-1.4\n1 0 obj\n<< /Subtype /Image /Filter /DCTDecode /Filter /FlateDecode >>\n"
        b"stream\n" + clean_stream + b"\nendstream\nendobj\n%%EOF\n"
    )
    assert pdf_has_redacted_text(nested_single_secret, redactor) is True
    assert pdf_has_redacted_text(nested_single_clean, noop) is False
    assert pdf_has_redacted_text(nested_array_secret, redactor) is True
    assert pdf_has_redacted_text(dup_filter_pdf, noop) is True  # duplicate /Filter fails closed

    # 3. Truncated PDF missing endstream must still scan the trailing stream
    missing_endstream_secret = (
        b"%PDF-1.4\n1 0 obj\n<< /Filter /FlateDecode >>\nstream\n" + secret_stream + b"\nendobj\n%%EOF\n"
    )
    missing_endstream_clean = (
        b"%PDF-1.4\n1 0 obj\n<< /Filter /FlateDecode >>\nstream\n" + clean_stream + b"\nendobj\n%%EOF\n"
    )
    assert pdf_has_redacted_text(missing_endstream_secret, redactor) is True
    assert pdf_has_redacted_text(missing_endstream_clean, noop) is False

    # 3b. Standard ISO 32000-1 nested /DecodeParms << /Predictor >1 >> and indirect /Predictor fail closed
    pred_stream = zlib.compress(b"\x02hello\x02world")
    pred_dict_pdf = (
        b"%PDF-1.4\n1 0 obj\n<< /Length " + str(len(pred_stream)).encode()
        + b" /Filter /FlateDecode /DecodeParms << /Predictor 12 /Columns 5 >> >>\n"
        b"stream\n" + pred_stream + b"\nendstream\nendobj\n%%EOF\n"
    )
    pred_arr_pdf = (
        b"%PDF-1.4\n1 0 obj\n<< /Length " + str(len(pred_stream)).encode()
        + b" /Filter [/FlateDecode] /DecodeParms [<< /Predictor 12 /Columns 5 >>] >>\n"
        b"stream\n" + pred_stream + b"\nendstream\nendobj\n%%EOF\n"
    )
    pred_indirect_pdf = (
        b"%PDF-1.4\n1 0 obj\n<< /Length " + str(len(pred_stream)).encode()
        + b" /Filter /FlateDecode /DecodeParms << /Predictor 2 0 R >> >>\n"
        b"stream\n" + pred_stream + b"\nendstream\nendobj\n%%EOF\n"
    )
    assert pdf_has_redacted_text(pred_dict_pdf, noop) is True
    assert pdf_has_redacted_text(pred_arr_pdf, noop) is True
    assert pdf_has_redacted_text(pred_indirect_pdf, noop) is True

    # 4. Audio magic rejects AVIF/HEIC ISO BMFF still-image brands; MIME tables stay Gemini-canonical
    assert is_valid_audio_bytes(b"\x00\x00\x00\x1cftypavif\x00\x00\x00\x00") is False
    assert is_valid_audio_bytes(b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00") is False
    assert is_valid_audio_bytes(b"\x00\x00\x00\x18ftypHEIC\x00\x00\x00\x00") is False
    assert NATIVE_VIDEO_EXT_MIME[".wmv"] == "video/wmv"
    assert ".ogv" not in NATIVE_VIDEO_EXT_MIME
    assert NATIVE_AUDIO_EXT_MIME[".oga"] == "audio/ogg"


@pytest.mark.require_symlinks
def test_try_read_native_pdf_windows_symlink_falls_back_to_text_posix_refuses(tmp_path: Path):
    from tools.builtin.files.tool import _try_read_native_pdf

    real_pdf = tmp_path / "real.pdf"
    real_pdf.write_bytes(_TINY_PDF)
    sym_pdf = tmp_path / "link.pdf"
    sym_pdf.symlink_to(real_pdf)

    rt_patch = patch(
        "agent.image_routing._runtime_main",
        side_effect=lambda k: {"provider": "gemini", "model": "gemini-4-neon", "base_url": "", "requested_provider": "gemini"}.get(k, ""),
    )
    cfg_patch = patch("hermes_cli.config.load_config", return_value={"agent": {"pdf_input_mode": "native"}})

    with rt_patch, cfg_patch:
        with patch("tools.builtin.files.tool.facts.os_family", return_value="win32"):
            assert _try_read_native_pdf(str(sym_pdf), sym_pdf, offset=1, task_id="win-sym") is None
        with patch("tools.builtin.files.tool.facts.os_family", return_value="darwin"):
            res = _try_read_native_pdf(str(sym_pdf), sym_pdf, offset=1, task_id="posix-sym")
            assert isinstance(res, str) and "Refused" in res

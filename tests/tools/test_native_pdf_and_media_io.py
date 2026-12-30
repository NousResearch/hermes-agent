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
    from tools.media_io import peek_file_header_and_size_nofollow

    fifo = tmp_path / "pipe.pdf"
    os.mkfifo(fifo)
    assert peek_file_header_and_size_nofollow(str(fifo)) is None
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
        return b"%PDF-1.4\n1 0 obj\n<< >>\nstream\n" + body + b"\nendstream\nendobj\n"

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
    valid_trailing_obj_clean = (
        b"%PDF-1.4\n1 0 obj\n<< /Length " + str(len(clean_stream)).encode() + b" /Filter /FlateDecode >>\n"
        b"stream\n" + clean_stream + b"\nendstream\nendobj\n"
        b"2 0 obj\n<< /Title (Safe trailing object) >>\nendobj\n%%EOF\n"
    )
    assert pdf_has_redacted_text(trailing_secret, redactor) is True
    assert pdf_has_redacted_text(trailing_clean, noop) is True  # mismatched /Length fails closed
    assert pdf_has_redacted_text(valid_trailing_obj_clean, noop) is False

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

    # 3b. PNG predictor (10-15) un-filters cleanly (clean passes, secret caught); TIFF/indirect fail closed
    pred_clean_stream = zlib.compress(b"\x02hello\x02world")
    pred_dict_pdf = (
        b"%PDF-1.4\n1 0 obj\n<< /Length " + str(len(pred_clean_stream)).encode()
        + b" /Filter /FlateDecode /DecodeParms << /Predictor 12 /Columns 5 >> >>\n"
        b"stream\n" + pred_clean_stream + b"\nendstream\nendobj\n%%EOF\n"
    )
    pred_arr_pdf = (
        b"%PDF-1.4\n1 0 obj\n<< /Length " + str(len(pred_clean_stream)).encode()
        + b" /Filter [/FlateDecode] /DecodeParms [<< /Predictor 12 /Columns 5 >>] >>\n"
        b"stream\n" + pred_clean_stream + b"\nendstream\nendobj\n%%EOF\n"
    )
    pred_tiff_pdf = (
        b"%PDF-1.4\n1 0 obj\n<< /Length " + str(len(pred_clean_stream)).encode()
        + b" /Filter /FlateDecode /DecodeParms << /Predictor 2 /Columns 5 >> >>\n"
        b"stream\n" + pred_clean_stream + b"\nendstream\nendobj\n%%EOF\n"
    )
    pred_indirect_pdf = (
        b"%PDF-1.4\n1 0 obj\n<< /Length " + str(len(pred_clean_stream)).encode()
        + b" /Filter /FlateDecode /DecodeParms << /Predictor 2 0 R >> >>\n"
        b"stream\n" + pred_clean_stream + b"\nendstream\nendobj\n%%EOF\n"
    )
    assert pdf_has_redacted_text(pred_dict_pdf, noop) is False
    assert pdf_has_redacted_text(pred_arr_pdf, noop) is False
    assert pdf_has_redacted_text(pred_tiff_pdf, noop) is True
    assert pdf_has_redacted_text(pred_indirect_pdf, noop) is True

    # 4. Audio magic rejects AVIF/HEIC ISO BMFF still-image brands; MIME tables stay Gemini-canonical
    assert is_valid_audio_bytes(b"\x00\x00\x00\x1cftypavif\x00\x00\x00\x00") is False
    assert is_valid_audio_bytes(b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00") is False
    assert is_valid_audio_bytes(b"\x00\x00\x00\x18ftypHEIC\x00\x00\x00\x00") is False
    assert NATIVE_VIDEO_EXT_MIME[".wmv"] == "video/wmv"
    assert ".ogv" not in NATIVE_VIDEO_EXT_MIME
    assert NATIVE_AUDIO_EXT_MIME[".oga"] == "audio/ogg"


def test_native_pdf_symlink_policy_and_api_mode_and_honest_replay_note(tmp_path: Path):
    from tools.builtin.files.tool import (
        _native_pdf_route_enabled,
        _native_pdf_symlink_action,
        _try_read_native_pdf,
    )

    assert _native_pdf_symlink_action(True, True, os_family="win32") == "fallback"
    assert _native_pdf_symlink_action(True, True, os_family="darwin") == "refuse"
    assert _native_pdf_symlink_action(True, True, os_family="linux") == "refuse"
    assert _native_pdf_symlink_action(False, True, os_family="win32") == "refuse"
    assert _native_pdf_symlink_action(False, False, os_family="darwin") == "allow"

    pdf_p = tmp_path / "honest.pdf"
    pdf_p.write_bytes(_TINY_PDF)
    with (
        patch("tools.builtin.files.tool._get_file_ops"),
        patch("tools.builtin.files.tool._file_ops_uses_host_paths", return_value=True),
        patch(
            "agent.image_routing._runtime_main",
            side_effect=lambda k: {
                "provider": "gemini",
                "model": "gemini-4-neon",
                "base_url": "",
                "requested_provider": "gemini",
                "api_mode": "anthropic_messages",
            }.get(k, ""),
        ),
        patch("hermes_cli.config.load_config", return_value={"agent": {"pdf_input_mode": "native"}}),
    ):
        assert _native_pdf_route_enabled(str(pdf_p), pdf_p, 1, "api-mode-gate", None) is False

    with (
        patch("tools.builtin.files.tool._get_file_ops"),
        patch("tools.builtin.files.tool._file_ops_uses_host_paths", return_value=True),
        patch(
            "agent.image_routing._runtime_main",
            side_effect=lambda k: {
                "provider": "gemini",
                "model": "gemini-4-neon",
                "base_url": "",
                "requested_provider": "gemini",
                "api_mode": "",
            }.get(k, ""),
        ),
        patch("hermes_cli.config.load_config", return_value={"agent": {"pdf_input_mode": "native"}}),
    ):
        res = _try_read_native_pdf(str(pdf_p), pdf_p, 1, "honest-note", None)
        assert isinstance(res, dict) and res.get("_multimodal") is True
        note = res["content"][0]["text"]
        assert "not retained in saved history" in note
        assert str(pdf_p) in note


@pytest.mark.platforms("posix")
@pytest.mark.require_symlinks
def test_read_file_tool_posix_symlink_pdf_refused_end_to_end(tmp_path: Path):
    """End-to-end read_file_tool checks the pre-resolve symlink entry on POSIX instead of dereferencing it."""
    from tools.builtin.files.tool import read_file_tool

    real_pdf = tmp_path / "real.pdf"
    real_pdf.write_bytes(_TINY_PDF)
    sym_pdf = tmp_path / "link.pdf"
    sym_pdf.symlink_to(real_pdf)

    with (
        patch("tools.builtin.files.tool._get_file_ops"),
        patch("tools.builtin.files.tool._file_ops_uses_host_paths", return_value=True),
        patch(
            "agent.image_routing._runtime_main",
            side_effect=lambda k: {
                "provider": "gemini",
                "model": "gemini-4-neon",
                "base_url": "",
                "requested_provider": "gemini",
                "api_mode": "",
            }.get(k, ""),
        ),
        patch("hermes_cli.config.load_config", return_value={"agent": {"pdf_input_mode": "native"}}),
    ):
        res = read_file_tool(str(sym_pdf), task_id=f"posix-sym-e2e-{tmp_path.name}")
        assert isinstance(res, str)
        payload = json.loads(res)
        assert "Refused" in payload["error"]


def test_pdf_png_predictor_xref_passes_and_secret_is_caught():
    import zlib
    from tools.media_io import pdf_has_redacted_text

    tok = "ghp_A1b2C3d4E5f6G7h8I9j0"
    redactor = lambda t: t.replace(tok, "[REDACTED]")
    noop = lambda t: t

    # Realistic PDF 1.5+ /Type /XRef with PNG Up predictor (/Predictor 12 /Columns 4)
    xref_rows = b"\x02\x00\x00\x00\x00\x02\x01\x00\x00\x10\x02\x00\x00\x00\x20"
    xref_flate = zlib.compress(xref_rows)
    xref_pdf = (
        b"%PDF-1.5\n1 0 obj << /Type /Catalog >> endobj\n"
        b"2 0 obj << /Type /XRef /W [1 2 1] /Size 3 /Filter /FlateDecode "
        b"/DecodeParms << /Columns 4 /Predictor 12 >> /Length " + str(len(xref_flate)).encode() + b" >>\n"
        b"stream\n" + xref_flate + b"\nendstream\nendobj\n%%EOF\n"
    )
    assert pdf_has_redacted_text(xref_pdf, redactor) is False

    # PNG Up predictor (/Predictor 12 /Columns 8) carrying a split secret across rows
    plain = f"({tok}) Tj   ".encode("ascii")  # 32 bytes = 4 rows x 8 cols
    assert len(plain) == 32
    encoded_rows = bytearray()
    prev = bytes(8)
    for off in range(0, 32, 8):
        row = plain[off : off + 8]
        encoded_rows.append(2)  # PNG Up
        encoded_rows.extend((row[i] - prev[i]) & 0xFF for i in range(8))
        prev = row
    flate_pred_secret = zlib.compress(bytes(encoded_rows))
    secret_pred_pdf = (
        b"%PDF-1.5\n1 0 obj << /Filter /FlateDecode /DecodeParms << /Predictor 12 /Columns 8 >> "
        b"/Length " + str(len(flate_pred_secret)).encode() + b" >>\n"
        b"stream\n" + flate_pred_secret + b"\nendstream\nendobj\n%%EOF\n"
    )
    assert pdf_has_redacted_text(secret_pred_pdf, redactor) is True
    assert pdf_has_redacted_text(secret_pred_pdf, noop) is False

    # PNG Sub predictor (/Predictor 11 /Columns 32) carrying a secret
    sub_row = bytearray([1])
    for i, b in enumerate(plain):
        sub_row.append((b - (plain[i - 1] if i > 0 else 0)) & 0xFF)
    flate_sub = zlib.compress(bytes(sub_row))
    sub_pdf = (
        b"%PDF-1.5\n1 0 obj << /Filter /FlateDecode /DecodeParms << /Predictor 11 /Columns 32 >> "
        b"/Length " + str(len(flate_sub)).encode() + b" >>\n"
        b"stream\n" + flate_sub + b"\nendstream\nendobj\n%%EOF\n"
    )
    assert pdf_has_redacted_text(sub_pdf, redactor) is True
    assert pdf_has_redacted_text(sub_pdf, noop) is False


def test_pdf_extract_strings_unbalanced_repeated_parens_is_sublinear():
    import time
    from tools.media_io import pdf_has_redacted_text

    tok = "ghp_A1b2C3d4E5f6G7h8I9j0"
    redactor = lambda t: t.replace(tok, "[REDACTED]")

    unbalanced = b"%PDF-1.4\n" + (b"((a)" * 10_000)
    escaped_unbalanced = b"%PDF-1.4\n" + (rb"\(\(a)" * 10_000)
    unbalanced_with_secret = unbalanced + b"<" + tok.encode().hex().encode() + b">"

    t0 = time.monotonic()
    assert pdf_has_redacted_text(unbalanced, redactor) is False
    assert pdf_has_redacted_text(escaped_unbalanced, redactor) is False
    assert pdf_has_redacted_text(unbalanced_with_secret, redactor) is True
    elapsed = time.monotonic() - t0
    assert elapsed < 2.0, f"Unbalanced paren scan regressed to O(N^2): {elapsed:.2f}s"


def test_pdf_tounicode_and_differences_custom_fonts_redacted_or_fail_closed():
    from tools.media_io import pdf_has_redacted_text

    def _build_pdf(objs: list[tuple[int, bytes]]) -> bytes:
        out = bytearray(b"%PDF-1.4\n")
        offs: list[int] = []
        for num, body in objs:
            offs.append(len(out))
            out += f"{num} 0 obj\n".encode() + body + b"\nendobj\n"
        xref = len(out)
        out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
        for off in offs:
            out += f"{off:010d} 00000 n \n".encode()
        out += f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
        return bytes(out)

    tok = "ghp_A1b2C3d4E5f6G7h8I9j0"
    redactor = lambda t: t.replace(tok, "[REDACTED]")
    noop = lambda t: t

    # 1. /ToUnicode CMap remapping A..X -> ghp_A1b2C3d4E5f6G7h8I9j0
    bfchars = "\n".join(f"<{0x41 + i:02X}> <{ord(ch):04X}>" for i, ch in enumerate(tok))
    cmap = (
        f"/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n"
        f"1 begincodespacerange\n<00> <FF>\nendcodespacerange\n"
        f"{len(tok)} beginbfchar\n{bfchars}\nendbfchar\nendcmap\nend\nend"
    ).encode()
    glyphs = "".join(chr(0x41 + i) for i in range(len(tok))).encode()
    content = b"BT /F1 12 Tf (" + glyphs + b") Tj ET"
    tounicode_secret_pdf = _build_pdf([
        (1, b"<< /Type /Catalog /Pages 2 0 R >>"),
        (2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>"),
        (3, b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 6 0 R >>"),
        (4, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /ToUnicode 5 0 R >>"),
        (5, f"<< /Length {len(cmap)} >>\nstream\n".encode() + cmap + b"\nendstream"),
        (6, f"<< /Length {len(content)} >>\nstream\n".encode() + content + b"\nendstream"),
    ])
    assert pdf_has_redacted_text(tounicode_secret_pdf, redactor) is True
    assert pdf_has_redacted_text(tounicode_secret_pdf, noop) is False

    # 2. Clean /ToUnicode CMap -> False
    clean_text = "Hello"
    bfchars_clean = "\n".join(f"<{0x41 + i:02X}> <{ord(ch):04X}>" for i, ch in enumerate(clean_text))
    cmap_clean = (
        f"/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n"
        f"1 begincodespacerange\n<00> <FF>\nendcodespacerange\n"
        f"{len(clean_text)} beginbfchar\n{bfchars_clean}\nendbfchar\nendcmap\nend\nend"
    ).encode()
    content_clean = b"BT /F1 12 Tf (ABCDE) Tj ET"
    tounicode_clean_pdf = _build_pdf([
        (1, b"<< /Type /Catalog /Pages 2 0 R >>"),
        (2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>"),
        (3, b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 6 0 R >>"),
        (4, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /ToUnicode 5 0 R >>"),
        (5, f"<< /Length {len(cmap_clean)} >>\nstream\n".encode() + cmap_clean + b"\nendstream"),
        (6, f"<< /Length {len(content_clean)} >>\nstream\n".encode() + content_clean + b"\nendstream"),
    ])
    assert pdf_has_redacted_text(tounicode_clean_pdf, redactor) is False

    # 3. /Encoding /Differences remapping A..X -> ghp_A1b2C3d4E5f6G7h8I9j0
    glyph_names = {
        "_": "/underscore", "0": "/zero", "1": "/one", "2": "/two", "3": "/three",
        "4": "/four", "5": "/five", "6": "/six", "7": "/seven", "8": "/eight", "9": "/nine",
    }
    diffs = " ".join(glyph_names.get(ch, "/" + ch) for ch in tok)
    differences_secret_pdf = _build_pdf([
        (1, b"<< /Type /Catalog /Pages 2 0 R >>"),
        (2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>"),
        (3, b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 6 0 R >>"),
        (4, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding 5 0 R >>"),
        (5, f"<< /Type /Encoding /Differences [65 {diffs}] >>".encode()),
        (6, f"<< /Length {len(content)} >>\nstream\n".encode() + content + b"\nendstream"),
    ])
    assert pdf_has_redacted_text(differences_secret_pdf, redactor) is True
    assert pdf_has_redacted_text(differences_secret_pdf, noop) is False

    # 4. Unverifiable /ToUnicode (extractor fails or unavailable) fails closed
    with patch("tools.media_io._extract_pdf_text_for_redaction", return_value=None):
        assert pdf_has_redacted_text(tounicode_clean_pdf, noop) is True


def test_pdf_closes_embedded_endstream_decodeparms_array_comment_boundary_and_uppercase_video():
    import zlib
    from tools.media_io import is_valid_video_bytes, pdf_has_redacted_text

    tok = "ghp_A1b2C3d4E5f6G7h8I9j0"
    redactor = lambda t: t.replace(tok, "[REDACTED]")
    noop = lambda t: t

    # P0-8a: Stored (level=0) zlib stream containing literal b"endstream" before secret
    stored_secret = zlib.compress(f"BT (endstream) ({tok}) Tj ET".encode("ascii"), level=0)
    stored_clean = zlib.compress(b"BT (endstream) (safe text) Tj ET", level=0)
    assert b"endstream" in stored_secret
    with_len_secret = (
        b"%PDF-1.4\n1 0 obj << /Filter /FlateDecode /Length " + str(len(stored_secret)).encode() + b" >>\n"
        b"stream\n" + stored_secret + b"\nendstream\nendobj\n%%EOF\n"
    )
    with_len_clean = (
        b"%PDF-1.4\n1 0 obj << /Filter /FlateDecode /Length " + str(len(stored_clean)).encode() + b" >>\n"
        b"stream\n" + stored_clean + b"\nendstream\nendobj\n%%EOF\n"
    )
    without_len_secret = (
        b"%PDF-1.4\n1 0 obj << /Filter /FlateDecode /Length 9 0 R >>\n"
        b"stream\n" + stored_secret + b"\nendstream\nendobj\n%%EOF\n"
    )
    assert pdf_has_redacted_text(with_len_secret, redactor) is True
    assert pdf_has_redacted_text(with_len_clean, noop) is False
    # Without inline /Length, truncation at embedded endstream triggers decomp.eof == False -> fail closed
    assert pdf_has_redacted_text(without_len_secret, noop) is True

    # Truncated ASCII85Decode missing ~> fails closed
    trunc_a85 = b"%PDF-1.4\n1 0 obj << /Filter /ASCII85Decode >>\nstream\n<~87cURD]j\nendstream\nendobj\n"
    assert pdf_has_redacted_text(trunc_a85, noop) is True

    # P0-8b: Multi-predictor [1, 2], indirect /DecodeParms [5 0 R], and /Predictor +2 fail closed
    clean_z = zlib.compress(b"hello")
    multi_pred = (
        b"%PDF-1.4\n1 0 obj << /Filter [/FlateDecode /FlateDecode] "
        b"/DecodeParms [<< /Predictor 1 >> << /Predictor 2 >>] >>\n"
        b"stream\n" + zlib.compress(clean_z) + b"\nendstream\nendobj\n"
    )
    indirect_arr = (
        b"%PDF-1.4\n1 0 obj << /Filter [/FlateDecode] /DecodeParms [ 5 0 R ] >>\n"
        b"stream\n" + clean_z + b"\nendstream\nendobj\n"
    )
    plus_pred = (
        b"%PDF-1.4\n1 0 obj << /Filter /FlateDecode /DecodeParms << /Predictor +2 >> >>\n"
        b"stream\n" + clean_z + b"\nendstream\nendobj\n"
    )
    assert pdf_has_redacted_text(multi_pred, noop) is True
    assert pdf_has_redacted_text(indirect_arr, noop) is True
    assert pdf_has_redacted_text(plus_pred, noop) is True

    # P0-8c: 4096-byte comment-boundary '(' cannot swallow stream dict and fail open
    secret_z = zlib.compress(f"({tok}) Tj".encode("ascii"))
    comment_4096_secret = (
        b"%PDF-1.4\n% (" + b"a" * 4096 + b"\n1 0 obj << /Filter /FlateDecode >>\n"
        b"stream\n" + secret_z + b"\nendstream\nendobj\n"
    )
    comment_4096_clean = (
        b"%PDF-1.4\n% (" + b"a" * 4096 + b"\n1 0 obj << /Filter /FlateDecode >>\n"
        b"stream\n" + clean_z + b"\nendstream\nendobj\n"
    )
    comment_10k_unclosed = (
        b"%PDF-1.4\n% " + b"a" * 9000 + b"(" + b"a" * 100 + b"\n1 0 obj << /Filter /FlateDecode >>\n"
        b"stream\n" + secret_z + b"\nendstream\nendobj\n"
    )
    assert pdf_has_redacted_text(comment_4096_secret, redactor) is True
    assert pdf_has_redacted_text(comment_4096_clean, noop) is False
    assert pdf_has_redacted_text(comment_10k_unclosed, noop) is True

    # P2-11: Uppercase ISO BMFF image brands rejected by is_valid_video_bytes
    assert is_valid_video_bytes(b"\x00\x00\x00\x18ftypHEIC\x00\x00\x00\x00") is False
    assert is_valid_video_bytes(b"\x00\x00\x00\x18ftypAVIF\x00\x00\x00\x00") is False


def test_native_media_refs_blocked_in_hosted_scope_and_merge_chip_dedup(tmp_path: Path):
    import threading
    from types import SimpleNamespace
    from hermes_scope import Principal, Scope
    from agent.runtime_scope import bind_state
    from agent.native_media_refs import (
        collect_turn_native_media_split,
        merge_masked_context_expansion,
        resolve_native_media_file_refs,
    )

    pdf = tmp_path / "host_secret.pdf"
    pdf.write_bytes(_TINY_PDF)
    hosted_scope = Scope(
        tenant="t1",
        agent="a1",
        actor=Principal(id="u1"),
        owner=Principal(id="u1"),
        can_administer=False,
    )
    flags = {"audio": True, "video": True, "document": True}
    agent = SimpleNamespace(provider="gemini", model="gemini-4-neon", base_url="", requested_provider="gemini", api_mode="")
    session = {"history_lock": threading.Lock(), "staged_native_media": {}}
    prompt = f"Inspect @file:{pdf.name} and @url:https://youtu.be/dQw4w9WgXcQ"

    with bind_state(hosted_scope):
        queued, spans = resolve_native_media_file_refs(prompt, tmp_path, flags)
        assert queued == [] and spans == set()
        av, parts, notes, split_spans = collect_turn_native_media_split(agent, session, prompt, tmp_path)
        assert av == [] and parts == [] and notes == [] and split_spans == set()

    # P1-9: merge_masked_context_expansion does not duplicate prompt or leak host paths when chips rewrite
    orig = "Compare @file:/host/private/clip.mp4 and @file:/host/private/notes.txt"
    masked = "Compare  and @file:/host/private/notes.txt"
    expanded = "Compare  and notes.txt\n\n--- Attached Context ---\n\n📄 notes.txt (5 tokens)\n```\nhello\n```"
    with patch("agent.context_references._agent_visible_path", return_value=None):
        merged = merge_masked_context_expansion(orig, masked, expanded)
    assert merged.count("Compare") == 1
    assert "/host/private/clip.mp4" not in merged
    assert "/host/private/notes.txt" not in merged
    assert "clip.mp4" in merged and "notes.txt" in merged
    assert "--- Attached Context ---" in merged


def test_pdf_redaction_v5_hardening_and_perf(tmp_path: Path):
    import base64
    import os
    import time
    import zlib
    from tools.media_io import (
        _decode_ascii85,
        pdf_has_redacted_text,
        read_file_bounded_nofollow_checked,
    )

    tok = "ghp_A1b2C3d4E5f6G7h8I9j0"
    redactor = lambda t: t.replace(tok, "[REDACTED]")
    noop = lambda t: t

    # E2.1: Oversized inline /Length fails closed; fake DCTDecode without magic or with embedded obj fails closed
    oversized_len_pdf = (
        b"%PDF-1.4\n1 0 obj << /Length 999999 /Filter /FlateDecode >>\n"
        b"stream\n" + zlib.compress(b"safe") + b"\nendstream\nendobj\n"
    )
    fake_dct_no_magic = (
        b"%PDF-1.4\n1 0 obj << /Subtype /Image /Filter /DCTDecode >>\n"
        b"stream\nnot a real jpeg\nendstream\nendobj\n"
    )
    fake_dct_with_magic_and_obj = (
        b"%PDF-1.4\n1 0 obj << /Subtype /Image /Filter /DCTDecode >>\n"
        b"stream\n\xff\xd8\xff\xe0JFIF\n2 0 obj << /X 1 >> endobj\nendstream\nendobj\n"
    )
    fake_jpx_no_magic = (
        b"%PDF-1.4\n1 0 obj << /Subtype /Image /Filter /JPXDecode >>\n"
        b"stream\nnot jpx\nendstream\nendobj\n"
    )
    valid_jpx = (
        b"%PDF-1.4\n1 0 obj << /Subtype /Image /Filter /JPXDecode >>\n"
        b"stream\n\xff\x4f\xff\x51\x00\x2f\nendstream\nendobj\n"
    )
    unfiltered_embedded_obj = (
        b"%PDF-1.4\n1 0 obj << >>\n"
        b"stream\n2 0 obj\n(" + tok.encode() + b")\nendobj\nendstream\nendobj\n"
    )
    assert pdf_has_redacted_text(oversized_len_pdf, noop) is True
    assert pdf_has_redacted_text(fake_dct_no_magic, noop) is True
    assert pdf_has_redacted_text(fake_dct_with_magic_and_obj, noop) is True
    assert pdf_has_redacted_text(fake_jpx_no_magic, noop) is True
    assert pdf_has_redacted_text(valid_jpx, noop) is False
    assert pdf_has_redacted_text(unfiltered_embedded_obj, noop) is True

    # E2.2 + H1.1: NUL whitespace before stream, PDF Name /Tag /stream, benign closed literal string
    nul_ws_secret = (
        b"%PDF-1.4\n1 0 obj << /Filter /FlateDecode >>\x00\nstream\n"
        + zlib.compress(f"({tok}) Tj".encode()) + b"\nendstream\nendobj\n"
    )
    nul_ws_clean = (
        b"%PDF-1.4\n1 0 obj << /Filter /FlateDecode >>\x00\nstream\n"
        + zlib.compress(b"(safe) Tj") + b"\nendstream\nendobj\n"
    )
    name_token_clean = b"%PDF-1.4\n1 0 obj << /Tag /stream\n /Other 1 >> endobj\n"
    benign_literal_clean = b"%PDF-1.4\n1 0 obj << /Title (Live stream\nschedule) >> endobj\n"
    assert pdf_has_redacted_text(nul_ws_secret, redactor) is True
    assert pdf_has_redacted_text(nul_ws_clean, noop) is False
    assert pdf_has_redacted_text(name_token_clean, noop) is False
    assert pdf_has_redacted_text(benign_literal_clean, noop) is False

    # E2.3: Horizontal PDF whitespace between 'stream' and EOL
    secret_z = zlib.compress(f"({tok}) Tj".encode())
    clean_z = zlib.compress(b"(hello) Tj")
    assert pdf_has_redacted_text(
        b"%PDF-1.4\n1 0 obj << /Filter /FlateDecode >>\nstream \n" + secret_z + b"\nendstream\nendobj\n",
        redactor,
    ) is True
    assert pdf_has_redacted_text(
        b"%PDF-1.4\n1 0 obj << /Filter /FlateDecode >>\nstream\t\r\n" + clean_z + b"\nendstream\nendobj\n",
        noop,
    ) is False

    # E3.1: 4,000 repeated << /Length 1 >>\nstream\na completes in < 50ms (no O(N^2) endstream scan)
    repeated_bad = b"%PDF-1.4\n" + b"<< /Length 1 >>\nstream\na" * 4000
    t0 = time.monotonic()
    assert pdf_has_redacted_text(repeated_bad, noop) is True
    assert (time.monotonic() - t0) < 0.05

    repeated_valid = b"%PDF-1.4\n" + b"<< /Length 1 >>\nstream\na\nendstream\n" * 4000
    t1 = time.monotonic()
    assert pdf_has_redacted_text(repeated_valid, noop) is False
    assert (time.monotonic() - t1) < 0.5

    # E3.2 + H4.1: 2 MiB JPEG /Subtype /Image /Filter /DCTDecode completes in < 100ms and returns False
    jpeg_body = b"\xff\xd8\xff\xe0" + (b"\x42" * (2 * 1024 * 1024))
    jpeg_pdf = (
        b"%PDF-1.4\n1 0 obj << /Subtype /Image /Filter /DCTDecode /Length "
        + str(len(jpeg_body)).encode() + b" >>\nstream\n" + jpeg_body + b"\nendstream\nendobj\n%%EOF\n"
    )
    t2 = time.monotonic()
    assert pdf_has_redacted_text(jpeg_pdf, redactor) is False
    assert (time.monotonic() - t2) < 0.1

    # E3.5: Paeth predictor (14) catches secret & bounded predictor cap rejects > 2 MiB; ASCII85 fast path
    row = f"({tok}) Tj   ".encode("ascii")  # 32 bytes
    paeth_row = bytes([4]) + bytes((row[i] - (row[i - 1] if i > 0 else 0)) & 0xFF for i in range(len(row)))
    paeth_stream = zlib.compress(paeth_row)
    paeth_pdf = (
        b"%PDF-1.5\n1 0 obj << /Filter /FlateDecode /DecodeParms << /Predictor 14 /Columns 32 >> "
        b"/Length " + str(len(paeth_stream)).encode() + b" >>\nstream\n" + paeth_stream + b"\nendstream\nendobj\n"
    )
    assert pdf_has_redacted_text(paeth_pdf, redactor) is True
    assert pdf_has_redacted_text(paeth_pdf, noop) is False

    oversized_pred_raw = (b"\x00" + b"A" * 1024) * 2049  # > 2 MiB unfiltered
    oversized_pred_stream = zlib.compress(oversized_pred_raw)
    oversized_pred_pdf = (
        b"%PDF-1.5\n1 0 obj << /Filter /FlateDecode /DecodeParms << /Predictor 12 /Columns 1024 >> "
        b"/Length " + str(len(oversized_pred_stream)).encode() + b" >>\nstream\n"
        + oversized_pred_stream + b"\nendstream\nendobj\n"
    )
    assert pdf_has_redacted_text(oversized_pred_pdf, noop) is True

    a85_payload = base64.a85encode(b"Hello world!\x00\x00\x00\x00", adobe=True)
    assert _decode_ascii85(a85_payload, max_out=16) == b"Hello world!\x00\x00\x00\x00"
    assert _decode_ascii85(a85_payload, max_out=15) is None
    assert _decode_ascii85(b"<~aazaa~>", max_out=64) is None  # 'z' mid-group rejected
    assert _decode_ascii85(b"<~" + b"z" * 100 + b"~>", max_out=32) is None

    # read_file_bounded_nofollow_checked status contract
    ok_file = tmp_path / "ok.pdf"
    ok_file.write_bytes(b"%PDF-1.4\nhello")
    data, status = read_file_bounded_nofollow_checked(str(ok_file), max_bytes=1024)
    assert data == b"%PDF-1.4\nhello" and status == "ok"

    assert read_file_bounded_nofollow_checked(str(ok_file), max_bytes=4) == (None, "oversize")

    empty_file = tmp_path / "empty.pdf"
    empty_file.write_bytes(b"")
    assert read_file_bounded_nofollow_checked(str(empty_file), max_bytes=1024) == (None, "empty")

    assert read_file_bounded_nofollow_checked(str(tmp_path / "missing.pdf"), max_bytes=1024) == (None, "os_error")

    if hasattr(os, "symlink"):
        sym = tmp_path / "sym.pdf"
        sym.symlink_to(ok_file)
        assert read_file_bounded_nofollow_checked(str(sym), max_bytes=1024) == (None, "not_regular_or_symlink")
    if hasattr(os, "mkfifo"):
        fifo = tmp_path / "pipe.pdf"
        os.mkfifo(fifo)
        assert read_file_bounded_nofollow_checked(str(fifo), max_bytes=1024) == (None, "not_regular_or_symlink")

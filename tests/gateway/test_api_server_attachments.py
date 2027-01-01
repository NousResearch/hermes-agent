"""Contract tests for api_server attachment parsers (pure, no I/O)."""
import base64
import pytest

from gateway.platforms.api_server_attachments import (
    _sniff, classify_attachment, parse_chat_part, parse_responses_part, try_parse_audio_marker)

B64 = base64.b64encode(b"hello").decode()


def test_classify_extension_first_then_mime_then_sniff():
    assert classify_attachment(".HEIC", "", b"") == ("image", "image/heic")
    assert classify_attachment(".bin", "audio/ogg", b"") == ("audio", "audio/ogg")
    assert classify_attachment(".weird", "application/x-unknown", b"\x89PNG\r\n\x1a\n") == ("image", "image/png")
    assert classify_attachment(".xyz", "", b"no magic") == ("document", "application/octet-stream")


def test_classify_ambiguous_image_mime_falls_back_to_document_without_magic():
    assert classify_attachment(".bmp", "image/bmp", b"not a bmp") == ("document", "application/octet-stream")


def test_classify_kind_hint_only_when_inconclusive():
    assert classify_attachment("", "", b"", kind_hint="image") == ("image", "application/octet-stream")
    assert classify_attachment("", "", b"", kind_hint="audio") == ("audio", "application/octet-stream")
    assert classify_attachment("", "", b"", kind_hint="video") == ("video", "application/octet-stream")
    assert classify_attachment("", "image/png", b"", kind_hint="image") == ("image", "image/png")
    assert classify_attachment("", "application/octet-stream", b"", kind_hint="audio") == (
        "audio", "application/octet-stream")
    # MIME beats hint, extension beats hint, sniff beats hint.
    assert classify_attachment("", "audio/mpeg", b"", kind_hint="image") == ("audio", "audio/mpeg")
    assert classify_attachment("", "text/plain", b"", kind_hint="audio") == ("document", "text/plain")
    assert classify_attachment(".png", "", b"", kind_hint="audio") == ("image", "image/png")
    assert classify_attachment("", "", b"\x89PNG\r\n\x1a\n", kind_hint="audio") == ("image", "image/png")
    assert classify_attachment("", "", b"", kind_hint="bogus") == ("document", "application/octet-stream")


def test_sniff_mp3_frame_header_not_utf16_bom():
    assert _sniff(b"\xff\xfb\x90\x00") == ("audio", "audio/mpeg")
    # 0xFF 0xFE is a UTF-16 LE BOM with a reserved bitrate index, not MP3.
    assert _sniff(b"\xff\xfe\x00binary") is None
    assert classify_attachment("", "text/plain", b"\xff\xfe\x00binary") == ("document", "text/plain")


def test_sniff_mp3_layer_bits_accepts_mpeg25_and_rejects_utf16le_text():
    # FF E3 80 00: MPEG-2.5 (version 00) Layer III (layer 01), valid bitrate/sampling.
    assert _sniff(b"\xff\xe3\x80\x00") == ("audio", "audio/mpeg")
    # FF FE 41 00 is UTF-16 LE "A" (layer bits 11, not Layer III), not MP3.
    assert _sniff(b"\xff\xfe\x41\x00") is None
    assert classify_attachment("", "text/plain", b"\xff\xfe\x41\x00") == ("document", "text/plain")


def test_classify_sniff_wins_over_extension_and_mime():
    mp3 = b"ID3\x03\x00\x00\x00\x00\x00\x00"
    jpeg = b"\xff\xd8\xff\xe0\x00\x10JFIF"
    assert classify_attachment(".png", "image/png", mp3) == ("audio", "audio/mpeg")
    assert classify_attachment(".mp3", "audio/mpeg", jpeg) == ("image", "image/jpeg")
    # Ambiguous-extension fallback applies only when sniffing is inconclusive.
    assert classify_attachment(".bmp", "image/bmp", mp3) == ("audio", "audio/mpeg")
    assert classify_attachment(".bmp", "image/bmp", b"not a bmp") == ("document", "application/octet-stream")


@pytest.mark.parametrize(("brand", "expected"), [
    (b"avc1", ("video", "video/mp4")),
    (b"mp41", ("video", "video/mp4")),
    (b"isom", ("video", "video/mp4")),
    (b"M4A ", ("audio", "audio/mp4")),
    (b"M4V ", ("video", "video/mp4")),
    (b"heic", ("image", "image/heic")),
    (b"heix", ("image", "image/heic")),
    (b"hevc", ("image", "image/heic")),
    (b"mif1", ("image", "image/heif")),
    (b"zzzz", ("video", "video/mp4")),
])
def test_sniff_ftyp_major_brands(brand, expected):
    header = b"\x00\x00\x00\x18ftyp" + brand + b"\x00\x00\x00\x00"
    assert _sniff(header) == expected
    assert classify_attachment("", "", header) == expected
    # Sniff beats a conflicting extension too.
    assert classify_attachment(".mp4", "video/mp4", header) == expected


def test_parse_chat_file_base64_and_filename():
    ref = parse_chat_part({"type": "file", "file": {"file_data": B64, "filename": "notes.txt"}})
    assert (ref.source, ref.data, ref.filename) == ("base64", B64, "notes.txt")


def test_parse_chat_file_id_rejected_without_store():
    with pytest.raises(ValueError, match="file_id_not_supported_yet"):
        parse_chat_part({"type": "file", "file": {"file_id": "file_1"}})


def test_parse_chat_file_missing_payload_rejected():
    with pytest.raises(ValueError, match="invalid_content_part"):
        parse_chat_part({"type": "file", "file": {"filename": "x.txt"}})


def test_parse_responses_input_file_url_and_detail_preserved():
    ref = parse_responses_part({"type": "input_file", "file_url": "https://example.com/a.pdf",
                                "filename": "a.pdf", "detail": "high"})
    assert (ref.source, ref.url, ref.detail) == ("url", "https://example.com/a.pdf", "high")


def test_parse_responses_input_file_http_rejected():
    with pytest.raises(ValueError, match="invalid_file_url"):
        parse_responses_part({"type": "input_file", "file_url": "http://example.com/a.pdf"})


def test_parse_responses_input_image_file_id_rejected_without_store():
    with pytest.raises(ValueError, match="file_id_not_supported_yet"):
        parse_responses_part({"type": "input_image", "file_id": "file_1"})


def test_try_parse_audio_marker_only_for_non_native_formats():
    assert try_parse_audio_marker({"type": "input_audio", "input_audio": {"data": B64, "format": "wav"}}) is None
    ref = try_parse_audio_marker({"type": "input_audio", "input_audio": {"data": B64, "format": "ogg"}})
    assert ref is not None and ref.kind_hint == "audio" and ref.source == "base64"

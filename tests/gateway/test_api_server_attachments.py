"""Contract tests for api_server attachment parsers (pure, no I/O)."""
import base64
import pytest

from gateway.platforms.api_server_attachments import (
    classify_attachment, parse_chat_part, parse_responses_part, try_parse_audio_marker)

B64 = base64.b64encode(b"hello").decode()


def test_classify_extension_first_then_mime_then_sniff():
    assert classify_attachment(".HEIC", "", b"") == ("image", "image/heic")
    assert classify_attachment(".bin", "audio/ogg", b"") == ("audio", "audio/ogg")
    assert classify_attachment(".weird", "application/x-unknown", b"\x89PNG\r\n\x1a\n") == ("image", "image/png")
    assert classify_attachment(".xyz", "", b"no magic") == ("document", "application/octet-stream")


def test_classify_ambiguous_image_mime_falls_back_to_document_without_magic():
    assert classify_attachment(".bmp", "image/bmp", b"not a bmp") == ("document", "application/octet-stream")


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

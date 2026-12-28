"""Regression coverage for gateway cache names and WhatsApp bridge media."""

from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from gateway.config import Platform
from gateway.platforms import base
from gateway.platforms.event import MessageType
from plugins.platforms.whatsapp.adapter import WhatsAppAdapter


def _whatsapp_adapter() -> WhatsAppAdapter:
    adapter = WhatsAppAdapter.__new__(WhatsAppAdapter)
    adapter.platform = Platform.WHATSAPP
    return adapter


@pytest.mark.asyncio
async def test_whatsapp_keeps_cached_documents_and_ignores_relative_bridge_paths(monkeypatch, tmp_path):
    local = tmp_path / "report.txt"
    local.write_text("report contents", encoding="utf-8")
    monkeypatch.setattr("plugins.platforms.whatsapp.adapter._cache_dirs", lambda: [str(tmp_path)])

    urls, types = await _whatsapp_adapter()._collect_bridge_media(
        {"mediaUrls": ["report.txt", str(local)], "mime": "text/plain"}, MessageType.DOCUMENT
    )

    assert (urls, types) == ([str(local)], ["text/plain"])


@pytest.mark.asyncio
async def test_whatsapp_cache_error_omits_signed_url(monkeypatch, capsys):
    url = "https://media.example.com/photo.jpg?signature=fixture-secret"
    monkeypatch.setattr(
        "plugins.platforms.whatsapp.adapter.cache_image_from_url",
        AsyncMock(side_effect=ValueError(f"could not fetch {url}")),
    )

    urls, types = await _whatsapp_adapter()._collect_bridge_media(
        {"mediaUrls": [url]}, MessageType.PHOTO
    )

    assert (urls, types) == ([url], ["image/jpeg"])
    assert "fixture-secret" not in capsys.readouterr().out


def test_whatsapp_reads_only_local_documents(tmp_path, capsys):
    local = tmp_path / "report.txt"
    local.write_text("report contents", encoding="utf-8")
    remote = "https://media.example.com/report.txt"

    body, inlined = _whatsapp_adapter()._inject_document_text([remote, str(local)], "please read")

    assert inlined == [False, True]
    assert "report contents" in body
    assert "Failed to read document text" not in capsys.readouterr().out


def test_cache_extension_uses_only_the_final_suffix(tmp_path):
    written = Path(base._write_cache_file(tmp_path, "img", "image/type.jpg", b"bytes"))

    assert written.parent == tmp_path
    assert written.suffix == ".jpg"
    assert written.read_bytes() == b"bytes"


@pytest.mark.parametrize("stem", ["a" * 300, "文" * 150])
def test_long_document_name_is_cached_with_its_extension(monkeypatch, tmp_path, stem):
    monkeypatch.setattr(base, "get_document_cache_dir", lambda: tmp_path)

    written = Path(base.cache_document_from_bytes(b"doc bytes", f"{stem}.pdf"))

    assert written.parent == tmp_path
    assert written.suffix == ".pdf"
    assert len(written.name.encode("utf-8")) <= 96
    assert written.read_bytes() == b"doc bytes"


@pytest.mark.platforms("windows")
def test_document_name_cannot_create_an_alternate_stream(monkeypatch, tmp_path):
    monkeypatch.setattr(base, "get_document_cache_dir", lambda: tmp_path)

    written = Path(base.cache_document_from_bytes(b"doc bytes", "report:notes.txt"))

    assert ":" not in written.name
    assert written.read_bytes() == b"doc bytes"


def test_cached_document_name_keeps_suffix_and_removes_at_sign(monkeypatch, tmp_path):
    monkeypatch.setattr(base, "get_document_cache_dir", lambda: tmp_path)
    short = Path(base.cache_document_from_bytes(b"short", "quarter@team.pdf"))
    long = Path(base.cache_document_from_bytes(b"long", f"quarter@team{'x' * 120}.pdf"))

    assert short.name.endswith("_quarter_team.pdf")
    assert long.parent == tmp_path
    assert long.suffix == ".pdf"
    assert "@" not in long.name
    assert len(long.name.encode("utf-8")) <= 96
    assert long.read_bytes() == b"long"

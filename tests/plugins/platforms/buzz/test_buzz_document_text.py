"""Text documents and the text files inside a .zip reach the agent as content."""

import os
import zipfile
from unittest.mock import AsyncMock

import pytest

from gateway.config import PlatformConfig
from gateway.platforms.base import CachedMedia
from plugins.platforms.buzz import document_text as dt
from tests.gateway._plugin_adapter_loader import load_plugin_adapter

BuzzAdapter = load_plugin_adapter("buzz").BuzzAdapter

SELF_PUBKEY = "b" * 64
SENDER_PUBKEY = "c" * 64
CHANNEL = "11111111-2222-3333-4444-555555555555"


def _zip(tmp_path, name, members):
    path = tmp_path / name
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for member, data in members:
            zf.writestr(member, data)
    return str(path)


def test_zip_inlines_text_members_and_names_the_rest(tmp_path):
    path = _zip(tmp_path, "scripts.zip", [
        ("scripts/setup.ps1", b"\xff\xfe" + 'Write-Host "hola"'.encode("utf-16-le")),
        ("notes.md", b"# Notas\nhola"),
        ("data.csv", b"a,b\n1,2\n"),
        ("logo.png", os.urandom(64)),
    ])

    result = dt.document_text(path, "scripts.zip")

    assert '[Content of scripts.zip/scripts/setup.ps1]:\nWrite-Host "hola"' in result
    assert "[Content of scripts.zip/notes.md]:\n# Notas\nhola" in result
    assert "[Content of scripts.zip/data.csv]:" in result
    assert "not shown as text: logo.png" in result


def test_zip_bomb_shape_is_bounded_by_the_budget(tmp_path):
    path = _zip(tmp_path, "bomb.zip", [("big.txt", b"A" * (5 * 1024 * 1024))])

    result = dt.document_text(path, "bomb.zip")

    assert len(result) <= dt.MAX_TEXT_BYTES + 200
    assert result.rstrip().endswith("[... truncated]")


def test_corrupt_archive_yields_a_note(tmp_path):
    broken = tmp_path / "broken.zip"
    broken.write_bytes(os.urandom(256))

    assert dt.document_text(str(broken), "broken.zip") == "[broken.zip could not be opened as a zip archive]"


def test_encrypted_member_is_listed_and_others_still_inlined(tmp_path):
    path = tmp_path / "mixed.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("secret.txt", b"ciphertext")
        zf.writestr("ok.txt", b"visible")
    raw = bytearray(path.read_bytes())
    raw[raw.index(b"PK\x01\x02") + 8] |= 0x1  # general-purpose flag of the first central-directory entry
    path.write_bytes(raw)

    result = dt.document_text(str(path), "mixed.zip")

    assert "[Content of mixed.zip/ok.txt]:\nvisible" in result
    assert "ciphertext" not in result
    assert "not shown as text: secret.txt" in result


def test_member_names_are_sanitized_and_listing_is_capped(tmp_path):
    members = [(f"f{i}.bin", b"x") for i in range(30)] + [("bad[name]\n.bin", b"x")]
    path = _zip(tmp_path, "names.zip", members)

    result = dt.document_text(path, "na[me].zip")

    assert "bad_name_" not in result  # the 31st name is beyond the 20 listed
    assert "and 11 more" in result
    assert "[na_me_.zip: not shown as text:" in result


def test_plain_documents_decode_utf8_and_cp1252(tmp_path):
    script = tmp_path / "run.sh"
    script.write_bytes(b"echo hola\n")
    ansi = tmp_path / "setup.ps1"
    ansi.write_bytes("Write-Host 'Configuración'".encode("cp1252"))

    assert dt.document_text(str(script), "run.sh") == "[Content of run.sh]:\necho hola\n"
    assert "Configuración" in dt.document_text(str(ansi), "setup.ps1")


def test_binary_text_extension_and_other_types_are_not_inlined(tmp_path):
    fake = tmp_path / "fake.txt"
    fake.write_bytes(b"abc\x00def")
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")

    assert dt.document_text(str(fake), "fake.txt") == "[fake.txt looks binary and was skipped]"
    assert dt.document_text(str(pdf), "doc.pdf") == ""


@pytest.mark.asyncio
async def test_handle_event_dispatches_zip_member_content(tmp_path):
    adapter = BuzzAdapter(PlatformConfig(enabled=True, extra={"relay_url": "https://test.relay"}))
    adapter._self_pubkey = SELF_PUBKEY
    adapter._display_name = "Chip"
    adapter._user_names[SENDER_PUBKEY] = "Sender"
    adapter.set_authorization_check(lambda *_args: True)
    adapter._channel_state[CHANNEL] = {"chat_type": "group", "last_ts": 0, "seen": {}}
    path = _zip(tmp_path, "scripts.zip", [("deploy.sh", b"echo deploying\n")])
    adapter._cache_inbound_attachments = AsyncMock(
        return_value=[CachedMedia(path, "application/zip", "document", "scripts.zip")]
    )
    dispatched = []

    async def capture(**kwargs):
        dispatched.append(kwargs)

    adapter._dispatch_message = capture
    event = {
        "id": "e1", "pubkey": SENDER_PUBKEY, "content": "@Chip look at this", "created_at": 1, "kind": 9,
        "tags": [["h", CHANNEL], [
            "imeta", "url https://test.relay/media/a.zip", "m application/zip", "x " + "a" * 64,
            "size 10", "filename scripts.zip",
        ]],
    }

    await adapter._handle_event(CHANNEL, adapter._channel_state[CHANNEL], event)

    assert "look at this" in dispatched[0]["text"]
    assert "[Content of scripts.zip/deploy.sh]:\necho deploying" in dispatched[0]["text"]

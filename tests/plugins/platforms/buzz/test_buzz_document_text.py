"""Text documents and the text files inside a .zip reach the agent as content."""

import hashlib
import os
import zipfile
from pathlib import Path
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

    result = dt.document_text(path, "scripts.zip")[0]

    assert '[Content of scripts.zip/scripts/setup.ps1]:\nWrite-Host "hola"' in result
    assert "[Content of scripts.zip/notes.md]:\n# Notas\nhola" in result
    assert "[Content of scripts.zip/data.csv]:" in result
    assert "not shown as text: logo.png" in result


def test_unreadable_member_is_listed_and_others_still_inlined(tmp_path):
    path = tmp_path / "mixed.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("good.txt", b"hola")
        zf.writestr("bad.txt", b"CORRUPTME")
    path.write_bytes(path.read_bytes().replace(b"CORRUPTME", b"XORRUPTME"))  # stored bytes no longer match the CRC

    result = dt.document_text(str(path), "mixed.zip")[0]

    assert "[Content of mixed.zip/good.txt]:\nhola" in result
    assert "not shown as text: bad.txt" in result


def test_zip_bomb_shape_is_bounded_by_the_budget(tmp_path):
    path = _zip(tmp_path, "bomb.zip", [("big.txt", b"A" * (5 * 1024 * 1024))])

    result = dt.document_text(path, "bomb.zip")[0]

    assert len(result) <= dt.MAX_TEXT_BYTES + 200
    assert result.rstrip().endswith("[... truncated]")


def test_corrupt_archive_yields_a_note(tmp_path):
    broken = tmp_path / "broken.zip"
    broken.write_bytes(bytes(range(256)))

    assert dt.document_text(str(broken), "broken.zip")[0] == "[broken.zip could not be opened as a zip archive]"


def test_encrypted_member_is_listed_and_others_still_inlined(tmp_path):
    path = tmp_path / "mixed.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("secret.txt", b"ciphertext")
        zf.writestr("ok.txt", b"visible")
    raw = bytearray(path.read_bytes())
    raw[raw.index(b"PK\x01\x02") + 8] |= 0x1  # general-purpose flag of the first central-directory entry
    path.write_bytes(raw)

    result = dt.document_text(str(path), "mixed.zip")[0]

    assert "[Content of mixed.zip/ok.txt]:\nvisible" in result
    assert "ciphertext" not in result
    assert "not shown as text: secret.txt" in result


def test_member_names_are_sanitized_and_listing_is_capped(tmp_path):
    members = [(f"f{i}.bin", b"x") for i in range(30)] + [("bad[name]\n.bin", b"x")]
    path = _zip(tmp_path, "names.zip", members)

    result = dt.document_text(path, "na[me].zip")[0]

    assert "bad_name_" not in result  # the 31st name is beyond the 20 listed
    assert "and 11 more" in result
    assert "[na_me_.zip: not shown as text:" in result


def test_plain_documents_decode_utf8_and_cp1252(tmp_path):
    script = tmp_path / "run.sh"
    script.write_bytes(b"echo hola\n")
    ansi = tmp_path / "setup.ps1"
    ansi.write_bytes("Write-Host 'Configuración'".encode("cp1252"))

    assert dt.document_text(str(script), "run.sh")[0] == "[Content of run.sh]:\necho hola\n"
    assert "Configuración" in dt.document_text(str(ansi), "setup.ps1")[0]


def test_binary_text_extension_and_other_types_are_not_inlined(tmp_path):
    fake = tmp_path / "fake.txt"
    fake.write_bytes(b"abc\x00def")
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")

    assert dt.document_text(str(fake), "fake.txt")[0] == "[fake.txt looks binary and was skipped]"
    assert dt.document_text(str(pdf), "doc.pdf")[0] == ""


def test_non_inflate_compression_methods_are_listed_not_read(tmp_path):
    path = tmp_path / "bz.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_BZIP2) as zf:
        zf.writestr("big.txt", b"A" * (2 * 1024 * 1024))
        zf.writestr("note.md", b"x")

    assert dt.document_text(str(path), "bz.zip") == ("[bz.zip: not shown as text: big.txt, note.md]", False)


def test_hostile_archive_yields_a_note_and_never_raises(tmp_path):
    path = tmp_path / "hostile.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("abcd.txt", b"x")
    raw = bytearray(path.read_bytes())
    central = raw.index(b"PK\x01\x02")
    raw[central + 9] |= 0x08  # flag bit 0x800 (UTF-8 names) in the central directory
    raw[raw.index(b"abcd.txt", central)] = 0xFF  # invalid UTF-8 in the member name
    path.write_bytes(raw)

    assert dt.document_text(str(path), "hostile.zip")[0] == "[hostile.zip could not be opened as a zip archive]"


@pytest.mark.asyncio
async def test_documents_text_survives_unreadable_files_and_flags_inlined_ones(tmp_path):
    good = _zip(tmp_path, "ok.zip", [("a.txt", b"hola")])
    missing = CachedMedia(str(tmp_path / "gone.txt"), "text/plain", "document", "gone.txt")
    attachments = [
        CachedMedia(good, "application/zip", "document", "ok.zip"),
        CachedMedia(str(tmp_path / "x.png"), "image/png", "image", "x.png"),
        missing,
    ]

    text, flags = await dt.documents_text(attachments)

    assert flags == [True, False, False]
    assert "[Content of ok.zip/a.txt]:\nhola" in text
    assert "[gone.txt could not be read]" in text


def test_member_name_is_sanitized_in_its_content_header(tmp_path):
    path = _zip(tmp_path, "n.zip", [("a<b>|c.txt", b"hi")])

    assert "[Content of n.zip/a_b__c.txt]:\nhi" in dt.document_text(path, "n.zip")[0]


@pytest.mark.asyncio
async def test_handle_event_keeps_file_content_untouched_and_marks_it_inlined(tmp_path):
    adapter = BuzzAdapter(PlatformConfig(enabled=True, extra={"relay_url": "https://test.relay"}))
    adapter._self_pubkey = SELF_PUBKEY
    adapter._display_name = "Chip"
    adapter._user_names[SENDER_PUBKEY] = "Sender"
    adapter.set_authorization_check(lambda *_args: True)
    adapter._channel_state[CHANNEL] = {"chat_type": "group", "last_ts": 0, "seen": {}}
    body = "line one\n\n\nsee https://test.relay/media/" + "d" * 64 + ".png\n   indented\n"
    path = _zip(tmp_path, "scripts.zip", [("deploy.sh", body.encode())])
    adapter._cache_inbound_attachments = AsyncMock(
        return_value=[CachedMedia(path, "application/zip", "document", "scripts.zip")]
    )
    adapter._run_cli = AsyncMock(return_value=(1, "", ""))
    adapter._message_handler = AsyncMock()
    adapter.send_reaction = AsyncMock(return_value=True)
    events = []

    async def capture(event):
        events.append(event)

    adapter.handle_message = capture
    event = {
        "id": "e1", "pubkey": SENDER_PUBKEY, "content": "@Chip look", "created_at": 1, "kind": 9,
        "tags": [["h", CHANNEL], [
            "imeta", "url https://test.relay/media/a.zip", "m application/zip", "x " + "a" * 64,
            "size 10", "filename scripts.zip",
        ]],
    }

    await adapter._handle_event(CHANNEL, adapter._channel_state[CHANNEL], event)

    assert f"[Content of scripts.zip/deploy.sh]:\n{body}" in events[0].text
    assert events[0].text.index("[Content of scripts.zip/deploy.sh]") < events[0].text.index("look")
    adapter._run_cli.assert_not_called()
    assert events[0].media_text_inlined == [True]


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

    assert dispatched[0]["text"] == "look at this"
    assert "[Content of scripts.zip/deploy.sh]:\necho deploying" in dispatched[0]["document_text"]
    assert dispatched[0]["media_text_inlined"] == [True]


def test_zip_inspects_fifty_entries_and_counts_the_rest(tmp_path):
    path = _zip(tmp_path, "many.zip", [(f"f{i}.txt", b"x") for i in range(60)])

    result, inlined = dt.document_text(path, "many.zip")

    assert result.count("[Content of ") == 50 and inlined
    assert result.endswith("[many.zip: 10 more entries not inspected]")


def test_zip_note_names_skipped_members_and_counts_the_uninspected(tmp_path):
    path = _zip(tmp_path, "mix.zip", [(f"p{i}.png", b"x") for i in range(5)] + [(f"f{i}.txt", b"x") for i in range(55)])

    result, _ = dt.document_text(path, "mix.zip")

    assert result.count("[Content of ") == 45
    assert result.endswith("[mix.zip: not shown as text: p0.png, p1.png, p2.png, p3.png, p4.png and 10 more]")


@pytest.mark.asyncio
async def test_command_caption_keeps_file_text_out_of_the_command(tmp_path):
    adapter = BuzzAdapter(PlatformConfig(enabled=True, extra={"relay_url": "https://test.relay"}))
    adapter._self_pubkey = SELF_PUBKEY
    adapter._display_name = "Chip"
    adapter._user_names[SENDER_PUBKEY] = "Sender"
    adapter.set_authorization_check(lambda *_args: True)
    adapter._channel_state[CHANNEL] = {"chat_type": "group", "last_ts": 0, "seen": {}}
    path = _zip(tmp_path, "scripts.zip", [("deploy.sh", b"SECRETBODY\n")])
    adapter._cache_inbound_attachments = AsyncMock(
        return_value=[CachedMedia(path, "application/zip", "document", "scripts.zip")]
    )
    adapter._run_cli = AsyncMock(return_value=(1, "", ""))
    adapter._message_handler = AsyncMock()
    adapter.send_reaction = AsyncMock(return_value=True)
    events = []

    async def capture(event):
        events.append(event)

    adapter.handle_message = capture
    event = {
        "id": "e1", "pubkey": SENDER_PUBKEY, "content": "@Chip /whoami", "created_at": 1, "kind": 9,
        "tags": [["h", CHANNEL], [
            "imeta", "url https://test.relay/media/a.zip", "m application/zip", "x " + "a" * 64,
            "size 10", "filename scripts.zip",
        ]],
    }

    await adapter._handle_event(CHANNEL, adapter._channel_state[CHANNEL], event)

    assert events[0].text == "/whoami"
    assert events[0].media_text_inlined == [False]


def test_plain_text_is_read_by_mime_type_when_the_name_has_no_extension(tmp_path):
    path = tmp_path / "attachment.bin"
    path.write_bytes(b"hola")

    assert dt.document_text(str(path), "attachment.bin", "text/plain; charset=utf-8") == ("[Content of attachment.bin]:\nhola", True)
    assert dt.document_text(str(path), "attachment.bin", "application/octet-stream")[0] == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("mime", ["application/zip", "application/x-zip-compressed"])
async def test_imeta_without_filename_opens_the_archive_by_mime_type(tmp_path, monkeypatch, mime):
    import httpx

    payload = Path(_zip(tmp_path, "src.zip", [("deploy.sh", b"echo from-mime\n")])).read_bytes()
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: real_async_client(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, content=payload, headers={"content-length": str(len(payload))})
            ),
            **kwargs,
        ),
    )
    adapter = BuzzAdapter(PlatformConfig(enabled=True, extra={"relay_url": "https://test.relay"}))
    adapter._self_pubkey = SELF_PUBKEY
    adapter._display_name = "Chip"
    adapter._user_names[SENDER_PUBKEY] = "Sender"
    adapter.set_authorization_check(lambda *_args: True)
    adapter._channel_state[CHANNEL] = {"chat_type": "group", "last_ts": 0, "seen": {}}
    adapter._run_cli = AsyncMock(return_value=(1, "", ""))
    dispatched = []

    async def capture(**kwargs):
        dispatched.append(kwargs)

    adapter._dispatch_message = capture
    event = {
        "id": "e1", "pubkey": SENDER_PUBKEY, "content": "@Chip look", "created_at": 1, "kind": 9,
        "tags": [["h", CHANNEL], [
            "imeta", "url https://test.relay/media/a", f"m {mime}", "x " + hashlib.sha256(payload).hexdigest(),
            f"size {len(payload)}",
        ]],
    }

    await adapter._handle_event(CHANNEL, adapter._channel_state[CHANNEL], event)

    assert "echo from-mime" in dispatched[0]["document_text"]
    assert dispatched[0]["media_text_inlined"] == [True]


def test_mime_type_does_not_override_a_usable_file_extension(tmp_path):
    archive = _zip(tmp_path, "doc.odt", [("content.xml", b"<x/>")])
    script = tmp_path / "run.ps1"
    script.write_text("Write-Host hola", encoding="utf-8")

    assert dt.document_text(archive, "doc.odt", "application/zip") == ("", False)
    assert dt.document_text(str(script), "run.ps1", "application/zip") == ("[Content of run.ps1]:\nWrite-Host hola", True)

"""Matrix attachment delivery with active E2EE."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tests.gateway.test_matrix import _make_adapter, _make_fake_mautrix


class NotFound(Exception):
    pass


@pytest.fixture
def delivery(tmp_path):
    modules = _make_fake_mautrix()
    modules["mautrix.errors"] = SimpleNamespace(MNotFound=NotFound)
    adapter = _make_adapter()
    adapter._encryption = True
    client = adapter._client = MagicMock(crypto=object())
    client.state_store.is_encrypted = AsyncMock(return_value=None)
    client.get_state_event = AsyncMock(return_value=object())
    client.upload_media = AsyncMock(return_value="mxc://example.org/doc")
    client.send_message_event = AsyncMock(return_value="$event")
    path = tmp_path / "notes.txt"
    path.write_bytes(b"notes")
    with patch.dict("sys.modules", modules):
        yield client, adapter, str(path)


@pytest.mark.asyncio
@pytest.mark.parametrize("cached", [True, None])
async def test_encrypted_document_keeps_details_in_event(delivery, cached):
    client, adapter, path = delivery
    client.state_store.is_encrypted.return_value = cached
    result = await adapter.send_document("!room:example.org", path)
    assert result.success, result.error
    upload = client.upload_media.await_args
    assert upload.args[0] == b"ciphertext_notes"
    assert upload.kwargs.get("filename") is None
    assert upload.kwargs["mime_type"] == "application/octet-stream"
    event = client.send_message_event.await_args.args[2]
    assert event["body"] == "notes.txt"
    assert event["info"]["mimetype"] == "text/plain"
    assert event["file"]["url"] == "mxc://example.org/doc"
    if cached:
        client.get_state_event.assert_not_awaited()
    else:
        room, event_type = client.get_state_event.await_args.args
        assert (room, str(event_type)) == ("!room:example.org", "m.room.encryption")


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["cache", "server"])
async def test_unresolved_state_stops_before_upload(delivery, failure):
    client, adapter, path = delivery
    lookup = client.state_store.is_encrypted if failure == "cache" else client.get_state_event
    lookup.side_effect = TimeoutError("unavailable")
    result = await adapter.send_document("!room:example.org", path)
    client.upload_media.assert_not_awaited()
    client.send_message_event.assert_not_awaited()
    assert not result.success


@pytest.mark.asyncio
@pytest.mark.parametrize("cached", [False, None])
async def test_unencrypted_document_retains_upload_details(delivery, cached):
    client, adapter, path = delivery
    client.state_store.is_encrypted.return_value = cached
    client.get_state_event.side_effect = NotFound()
    result = await adapter.send_document("!room:example.org", path)
    assert result.success, result.error
    client.upload_media.assert_awaited_once_with(b"notes", mime_type="text/plain", filename="notes.txt", size=5)
    assert client.send_message_event.await_args.args[2]["url"] == "mxc://example.org/doc"
    if cached is False:
        client.get_state_event.assert_not_awaited()

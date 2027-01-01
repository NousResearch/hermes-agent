"""Mattermost literal progress preserves JSON and its native 4000-character cap."""
from unittest.mock import AsyncMock
import pytest
from tests.gateway.test_mattermost import _make_adapter

TEXT = '{"text": "![cat](https://img.example.test/cat.png) ``` @all"}'


@pytest.mark.asyncio
async def test_literal_send_and_edit_preserve_image_json():
    a = _make_adapter()
    a._post_message = AsyncMock(return_value={"id": "post"})
    a._api = AsyncMock(return_value={"id": "post"})
    metadata = {"_literal_text": True, "thread_id": "root"}
    result = await a.send("channel", TEXT, metadata=metadata)
    assert result.success
    posted = a._post_message.await_args.args[1]
    assert TEXT in posted
    assert posted.startswith("````\n")
    result = await a.edit_message("channel", "post", TEXT, metadata=metadata)
    assert result.success
    assert TEXT in a._api.await_args.args[2]["message"]
    assert a.max_message_length_for_chat("channel") == 4000


@pytest.mark.asyncio
async def test_literal_direct_split_receipts_and_native_behavior():
    a = _make_adapter()
    a._post_message = AsyncMock(side_effect=[{"id": "first"}, None])
    result = await a.send("channel", TEXT * 150, metadata={"_literal_text": True})
    assert not result.success and result.raw_response["message_ids"] == ["first"]
    assert all(len(call.args[1]) <= 4000 for call in a._post_message.await_args_list)
    assert a.format_message("![cat](https://img.example.test/cat.png)") == "https://img.example.test/cat.png"

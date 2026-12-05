"""Mattermost must receive original filenames, not URL-encoded display names."""

from email.parser import BytesParser
from email.policy import default

import aiohttp
from aiohttp import web
import pytest

from gateway.config import PlatformConfig
from plugins.platforms.mattermost.adapter import MattermostAdapter, _standalone_send


@pytest.mark.asyncio
@pytest.mark.parametrize("delivery", ["gateway", "standalone"])
@pytest.mark.parametrize("filename", ["登記簿（全部事項）.pdf", "report (final); 100%.pdf"])
async def test_upload_preserves_filename(delivery, filename, tmp_path, unused_tcp_port):
    document = tmp_path / filename
    document.write_bytes(b"%PDF-1.7\nsynthetic document")
    uploads = []
    posts = []

    async def upload(request):
        # Parse the wire headers without URL-decoding filenames, as Mattermost does.
        message = BytesParser(policy=default).parsebytes(
            f"Content-Type: {request.headers['Content-Type']}\r\n\r\n".encode()
            + await request.read()
        )
        fields = {part.get_param("name", header="content-disposition"): part
                  for part in message.iter_parts()}
        uploads.append((fields["files"].get_filename(),
                        fields["files"].get_payload(decode=True),
                        fields["channel_id"].get_payload(decode=True)))
        return web.json_response({"file_infos": [{"id": "uploaded-file"}]})

    async def post(request):
        posts.append(await request.json())
        return web.json_response({"id": "document-post"})

    app = web.Application()
    app.router.add_post("/api/v4/files", upload)
    app.router.add_post("/api/v4/posts", post)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", unused_tcp_port).start()
        config = PlatformConfig(
            enabled=True, token="synthetic-token",
            extra={"url": f"http://127.0.0.1:{unused_tcp_port}", "reply_mode": "off"},
        )
        if delivery == "gateway":
            adapter = MattermostAdapter(config)
            async with aiohttp.ClientSession() as session:
                adapter._session = session
                result = await adapter.send_document("channel-1", str(document))
            assert result.success
        else:
            result = await _standalone_send(
                config, "channel-1", "", media_files=[str(document)],
            )
            assert result["success"]
        assert uploads == [(filename, document.read_bytes(), b"channel-1")]
        assert posts[0]["file_ids"] == ["uploaded-file"]
    finally:
        await runner.cleanup()

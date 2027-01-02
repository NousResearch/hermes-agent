"""Discord's out-of-process sender (cron, ``hermes send``, send_message) waits out a 429 on every POST.

Without the live client there is no discord.py bucket, so ``_standalone_send`` paces itself. Text was
paced (#152012); a forum thread post and an attachment upload were POSTed once, so one 429 dropped
the whole forum post or the attachment. Driven through ``_standalone_send`` against the Discord
stand-in, which answers the first matching POST with a real 429 ``retry_after``.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from plugins.platforms.discord import adapter as discord_adapter
from tests.fakes.platforms.discord_standin import TOKEN, DiscordStandin

_RATE_LIMITED = {"message": "You are being rate limited.", "retry_after": 0.2, "global": False}


@pytest.fixture
def standin(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    st = DiscordStandin().start()
    monkeypatch.setattr(discord_adapter, "_rest_url", lambda path: f"{st.api_base}/{path.lstrip('/')}")
    try:
        yield st
    finally:
        st.stop()


def _send(chat_id, message, media):
    return asyncio.run(discord_adapter._standalone_send(SimpleNamespace(token=TOKEN), chat_id, message,
                                                        media_files=media, caption=None))


def _image(tmp_path):
    path = tmp_path / "chart.png"
    path.write_bytes(b"\x89PNG chart bytes" * 8)
    return str(path), path.stat().st_size


def test_forum_post_with_media_survives_a_429(standin, tmp_path):
    forum = standin.add_text_channel("700000000000000001", "reports")
    forum["type"] = 15  # forum: a post is a new thread with its starter message
    image, size = _image(tmp_path)
    standin.fail("start_thread", _RATE_LIMITED, status=429, times=1)

    result = _send(forum["id"], "nightly report", [(image, False)])

    assert result.get("success") is True, result
    posts = [c for c in standin.calls_of("start_thread") if not c.faulted]
    assert len(posts) == 1  # one thread, re-sent whole after the wait
    assert [f["size"] for f in posts[0].params["_files"]] == [size]
    assert standin.threads_of(forum["id"])[0]["id"] == result["thread_id"]


def test_oversized_429_body_is_read_only_up_to_the_error_limit(standin, tmp_path, monkeypatch):
    import aiohttp

    forum = standin.add_text_channel("700000000000000003", "reports")
    forum["type"] = 15
    standin.fail("start_thread", {**_RATE_LIMITED, "padding": "x" * 24 * 1024}, status=429, times=1)
    pulled = []
    real_read = aiohttp.StreamReader.read

    async def counting_read(self, n=-1):
        chunk = await real_read(self, n)
        pulled.append(len(chunk))
        return chunk

    monkeypatch.setattr(aiohttp.StreamReader, "read", counting_read)

    result = _send(forum["id"], "nightly report", [])

    assert result.get("success") is True, result  # the header's Retry-After still paces the retry
    assert sum(pulled) <= 2 * (8 * 1024 + 1), pulled  # the 24 KiB refusal is never buffered whole


def test_attachment_upload_survives_a_429(standin, tmp_path):
    channel = standin.add_text_channel("700000000000000002", "general")
    image, size = _image(tmp_path)
    standin.fail("create_message", _RATE_LIMITED, status=429, times=1, match=lambda p: bool(p.get("_files")))

    result = _send(channel["id"], "see chart", [(image, False)])

    assert result.get("success") is True and not result.get("warnings"), result
    uploads = [c for c in standin.calls_of("create_message") if not c.faulted and c.params.get("_files")]
    assert [f["size"] for u in uploads for f in u.params["_files"]] == [size]

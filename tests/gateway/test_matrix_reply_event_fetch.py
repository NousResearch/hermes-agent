"""Reply targets must resolve even when the client omits the plain-text fallback.

Modern Matrix clients send m.in_reply_to without the legacy ``> <@user> ...`` body
fallback, so _extract_reply_context falls through to _fetch_reply_target: the
adapter's quote-target cache first (fed by every inbound event and own send — the
only resolver for E2EE targets, since GET /event/ returns m.room.encrypted for
them), GET /event/ second. A miss must degrade to a bare reply, never raise —
inbound events must not be lost to a failed quote fetch.

Fakes mirror the real mautrix surface: HTTPAPI.request returns parsed JSON dicts
and mautrix.client.Client has NO .store attribute — so a test cannot pass against
an API surface that does not exist.
"""

from unittest.mock import AsyncMock

import pytest


class _FakeHTTPAPI:
    """Mirrors mautrix HTTPAPI.request: same params, returns parsed JSON dicts."""

    def __init__(self, result=None, error=None):
        self._result, self._error = result, error
        self.calls = []

    async def request(self, method, path, content=None, headers=None, query_params=None,
                     retry_count=None, metrics_method="", min_iter_size=26214400, sensitive=False):
        self.calls.append((method, path, retry_count))
        if self._error is not None:
            raise self._error
        return self._result


class _FakeClient:
    """Mirrors mautrix.client.Client for this helper: an .api, deliberately no .store
    (verified against mautrix 0.21.1: neither state_store nor sync_store loads message
    events by id)."""

    def __init__(self, api, sent_event_id="$sent"):
        self.api = api
        self._sent_event_id = sent_event_id

    async def send_message_event(self, room_id, event_type, content):
        return self._sent_event_id


def _make_adapter(api=None):
    import os
    os.environ.setdefault("MATRIX_REQUIRE_MENTION", "false")
    os.environ.setdefault("MATRIX_AUTO_THREAD", "false")
    from plugins.platforms.matrix.adapter import MatrixAdapter
    from gateway.config import PlatformConfig

    adapter = MatrixAdapter(PlatformConfig(
        enabled=True, token="syt_test_token",
        extra={"homeserver": "https://matrix.example.org", "user_id": "@hermes:example.org"}))
    adapter._get_display_name = AsyncMock(side_effect=lambda room, uid: uid.split(":")[0].lstrip("@"))
    adapter._client = _FakeClient(api if api is not None else _FakeHTTPAPI(error=AssertionError("no network in cache tests")))
    return adapter


def _source(sender="@alice:example.org", body="the quoted report", msgtype="m.text"):
    return {"sender": sender, "type": "m.room.message",
            "content": {"msgtype": msgtype, "body": body}}


_RELATES = {"m.in_reply_to": {"event_id": "$target"}}


@pytest.mark.asyncio
async def test_inbound_traffic_cached_resolves_quote_without_network():
    adapter = _make_adapter()
    adapter._remember_quote_target("!room:example.org", "@alice:example.org", "$target",
                                    {"msgtype": "m.text", "body": "the quoted report"})
    body, reply_to, text, author_id, author_name = await adapter._extract_reply_context(
        "!room:example.org", "my reply", _RELATES)
    assert (reply_to, text, author_id) == ("$target", "the quoted report", "@alice:example.org")
    assert body == "my reply"
    assert adapter._client.api.calls == []


@pytest.mark.asyncio
async def test_own_sends_are_cached_quote_targets():
    adapter = _make_adapter()
    await adapter._send_room_message("!room:example.org", {"msgtype": "m.text", "body": "cron report"})
    _, _, text, author_id, _ = await adapter._extract_reply_context(
        "!room:example.org", "what report?", {"m.in_reply_to": {"event_id": "$sent"}})
    assert (text, author_id) == ("cron report", "@hermes:example.org")
    assert adapter._client.api.calls == []


@pytest.mark.asyncio
async def test_cache_miss_falls_back_to_event_get_and_caches():
    api = _FakeHTTPAPI(result=_source(body="cron report", sender="@hermes:example.org"))
    adapter = _make_adapter(api)
    _, _, text, author_id, author_name = await adapter._extract_reply_context(
        "!room:example.org", "what report?", _RELATES)
    assert (text, author_id) == ("cron report", "@hermes:example.org")
    method, path, retry = api.calls[0]
    assert path == "/_matrix/client/v3/rooms/%21room%3Aexample.org/event/%24target"
    assert retry == 0  # bounded: no retry-backoff latency piled onto the inbound hot path
    # Successful fetch is cached: quoting the same target again must not re-hit the network.
    await adapter._fetch_reply_target("!room:example.org", "$target")
    assert len(api.calls) == 1


@pytest.mark.asyncio
async def test_encrypted_target_anchors_sender_without_text():
    api = _FakeHTTPAPI(result={"sender": "@alice:example.org", "type": "m.room.encrypted",
                                "content": {"algorithm": "m.megolm.v1.aes-sha2", "ciphertext": "AwQ...."}})
    adapter = _make_adapter(api)
    text, author_id = await adapter._fetch_reply_target("!room:example.org", "$target")
    assert (text, author_id) == (None, "@alice:example.org")


@pytest.mark.asyncio
async def test_fetched_body_with_its_own_fallback_is_restripped():
    api = _FakeHTTPAPI(result=_source(body="> <@old:example.org> older\n\nactual answer"))
    adapter = _make_adapter(api)
    text, _ = await adapter._fetch_reply_target("!room:example.org", "$target")
    assert text == "actual answer"


@pytest.mark.asyncio
async def test_fetch_failure_degrades_to_bare_reply_and_is_not_cached():
    api = _FakeHTTPAPI(error=RuntimeError("M_UNRECOGNIZED"))
    adapter = _make_adapter(api)
    body, reply_to, text, author_id, author_name = await adapter._extract_reply_context(
        "!room:example.org", "unanchored reply", _RELATES)
    assert (reply_to, text, author_id, author_name) == ("$target", None, None, None)
    assert body == "unanchored reply"
    assert ("!room:example.org", "$target") not in adapter._quote_targets
    await adapter._fetch_reply_target("!room:example.org", "$target")
    assert len(api.calls) == 2  # transient miss retries, it does not stick


@pytest.mark.asyncio
async def test_no_client_yields_none():
    adapter = _make_adapter()
    adapter._client = None
    assert await adapter._fetch_reply_target("!room:example.org", "$target") == (None, None)


@pytest.mark.asyncio
async def test_edits_are_not_cached_and_cache_is_bounded(monkeypatch):
    import plugins.platforms.matrix.adapter as ma
    monkeypatch.setattr(ma, "_QUOTE_TARGET_CACHE_MAX", 3)
    adapter = _make_adapter()
    adapter._remember_quote_target("!room:example.org", "@a:b", "$edit",
                                    {"msgtype": "m.text", "body": "edited",
                                     "m.relates_to": {"rel_type": "m.replace", "event_id": "$orig"}})
    assert ("!room:example.org", "$edit") not in adapter._quote_targets
    for i in range(5):
        adapter._remember_quote_target("!room:example.org", "@a:b", f"$e{i}", {"msgtype": "m.text", "body": f"b{i}"})
    assert len(adapter._quote_targets) == 3
    assert ("!room:example.org", "$e0") not in adapter._quote_targets  # oldest evicted
    assert adapter._quote_targets[("!room:example.org", "$e4")] == ("b4", "@a:b")


@pytest.mark.asyncio
async def test_cached_text_is_truncated_at_the_writer():
    adapter = _make_adapter()
    long_body = "x" * 70_000  # Matrix event bodies may reach 65536 bytes
    adapter._remember_quote_target("!room:example.org", "@alice:example.org", "$big",
                                    {"msgtype": "m.text", "body": long_body})
    text, sender = adapter._quote_targets[("!room:example.org", "$big")]
    assert len(text) == 4096
    assert sender == "@alice:example.org"


@pytest.mark.asyncio
async def test_inline_fallback_short_circuits_fetch():
    adapter = _make_adapter()
    body, reply_to, text, author_id, _ = await adapter._extract_reply_context(
        "!room:example.org", "> <@alice:example.org> quoted\n\nreply text", _RELATES)
    assert text == "quoted"
    assert adapter._client.api.calls == []

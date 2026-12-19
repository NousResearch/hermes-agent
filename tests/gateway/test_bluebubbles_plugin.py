"""Tests for the BlueBubbles iMessage gateway adapter."""
import asyncio
import json
import logging
from unittest.mock import AsyncMock

import httpx
import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter


def _make_adapter(monkeypatch, **extra):
    monkeypatch.setenv("BLUEBUBBLES_SERVER_URL", "http://localhost:1234")
    monkeypatch.setenv("BLUEBUBBLES_PASSWORD", "secret")
    from plugins.platforms.bluebubbles.adapter import BlueBubblesAdapter

    cfg = PlatformConfig(
        enabled=True,
        extra={
            "server_url": "http://localhost:1234",
            "password": "secret",
            **extra,
        },
    )
    adapter = BlueBubblesAdapter(cfg)
    adapter.set_authorization_check(lambda *args, **kwargs: True)  # the runner wires one at startup
    return adapter


class TestBlueBubblesConfigLoading:
    def test_apply_env_overrides_bluebubbles(self, monkeypatch):
        monkeypatch.setenv("BLUEBUBBLES_SERVER_URL", "http://localhost:1234")
        monkeypatch.setenv("BLUEBUBBLES_PASSWORD", "secret")
        monkeypatch.setenv("BLUEBUBBLES_WEBHOOK_PORT", "9999")
        monkeypatch.setenv("BLUEBUBBLES_REQUIRE_MENTION", "true")
        monkeypatch.setenv("BLUEBUBBLES_MENTION_PATTERNS", r'["(?i)^amos\\b"]')
        from gateway.config import GatewayConfig, _apply_env_overrides

        config = GatewayConfig()
        _apply_env_overrides(config)
        assert Platform.BLUEBUBBLES in config.platforms
        bc = config.platforms[Platform.BLUEBUBBLES]
        assert bc.enabled is True
        assert bc.extra["server_url"] == "http://localhost:1234"
        assert bc.extra["password"] == "secret"
        assert bc.extra["webhook_port"] == 9999
        assert bc.extra["require_mention"] is True
        assert bc.extra["mention_patterns"] == ["(?i)^amos\\b"]


class TestBlueBubblesHelpers:


    def test_format_message_preserves_underscores_in_identifiers(self, monkeypatch):
        adapter = _make_adapter(monkeypatch)
        text = "Use /api_v2 with FEATURE_FLAG_NAME and config_file.json"
        assert adapter.format_message(text) == text

    def test_strip_markdown_headers(self, monkeypatch):
        adapter = _make_adapter(monkeypatch)
        assert adapter.format_message("## Heading\ntext") == "Heading\ntext"


    def test_init_normalizes_webhook_path(self, monkeypatch):
        adapter = _make_adapter(monkeypatch, webhook_path="bluebubbles-webhook")
        assert adapter.webhook_path == "/bluebubbles-webhook"


    def test_server_url_normalized(self, monkeypatch):
        adapter = _make_adapter(monkeypatch, server_url="http://localhost:1234/")
        assert adapter.server_url == "http://localhost:1234"


class _FakeBlueBubblesRequest:
    def __init__(self, payload, password=None):
        from plugins.platforms.bluebubbles.adapter import _webhook_token_for

        # Default: the callback token registered for the "secret" server password in _make_adapter.
        self.query = {"password": _webhook_token_for("secret") if password is None else password}
        self.headers = {}
        self._body = json.dumps(payload).encode("utf-8")

    async def read(self):
        return self._body


class TestBlueBubblesMentionGating:
    @pytest.mark.asyncio
    async def test_group_message_without_mention_is_acknowledged_and_skipped(self, monkeypatch):
        adapter = _make_adapter(
            monkeypatch,
            require_mention=True,
            send_read_receipts=False,
        )
        handled = []

        async def fake_handle_message(event):
            handled.append(event)

        monkeypatch.setattr(adapter, "handle_message", fake_handle_message)
        response = await adapter._handle_webhook(_FakeBlueBubblesRequest({
            "type": "new-message",
            "data": {
                "guid": "msg-1",
                "text": "casual family chatter",
                "handle": {"address": "+15555550100"},
                "isFromMe": False,
                "isGroup": True,
                "chats": [{"guid": "iMessage;+;group-chat"}],
            },
        }))
        await asyncio.sleep(0)

        assert response.status == 200
        assert handled == []


class TestBlueBubblesWebhookParsing:

    def test_webhook_can_fall_back_to_sender_when_chat_fields_missing(self, monkeypatch):
        adapter = _make_adapter(monkeypatch)
        payload = {
            "data": {
                "guid": "MESSAGE-GUID",
                "text": "hello",
                "handle": {"address": "user@example.com"},
                "isFromMe": False,
            }
        }
        record = adapter._extract_payload_record(payload) or {}
        chat_guid = adapter._value(
            record.get("chatGuid"),
            payload.get("chatGuid"),
            record.get("chat_guid"),
            payload.get("chat_guid"),
            payload.get("guid"),
        )
        chat_identifier = adapter._value(
            record.get("chatIdentifier"),
            record.get("identifier"),
            payload.get("chatIdentifier"),
            payload.get("identifier"),
        )
        sender = (
            adapter._value(
                record.get("handle", {}).get("address")
                if isinstance(record.get("handle"), dict)
                else None,
                record.get("sender"),
                record.get("from"),
                record.get("address"),
            )
            or chat_identifier
            or chat_guid
        )
        if not (chat_guid or chat_identifier) and sender:
            chat_identifier = sender
        assert chat_identifier == "user@example.com"


    def test_extract_payload_record_accepts_list_data(self, monkeypatch):
        adapter = _make_adapter(monkeypatch)
        payload = {
            "type": "new-message",
            "data": [
                {
                    "text": "hello",
                    "chatGuid": "iMessage;-;user@example.com",
                    "chatIdentifier": "user@example.com",
                }
            ],
        }
        record = adapter._extract_payload_record(payload)
        assert record == payload["data"][0]


class TestBlueBubblesGuidResolution:


    @pytest.mark.asyncio
    async def test_participant_only_match_does_not_resolve_to_group(self, monkeypatch):
        """Regression for #24157: contact appearing as a participant in a group
        chat must NOT be selected when no DM with that exact chatIdentifier exists.

        Otherwise an outbound DM reply leaks into the group thread.
        """
        adapter = _make_adapter(monkeypatch)

        async def fake_api_post(path, payload):
            return {
                "data": [
                    {
                        "guid": "iMessage;+;chat0000000000-family-group",
                        "chatIdentifier": "chat0000000000",
                        "participants": [
                            {"address": "user@example.com"},
                            {"address": "+15555550100"},
                        ],
                    }
                ]
            }

        monkeypatch.setattr(adapter, "_api_post", fake_api_post)
        result = await adapter._resolve_chat_guid("user@example.com")
        assert result is None, (
            "participant-only match must not resolve to a group GUID — DM "
            "replies would leak into the group thread"
        )


    @pytest.mark.asyncio
    async def test_unresolved_target_is_not_cached(self, monkeypatch):
        """When no exact match is found, the resolver must NOT cache anything.

        Otherwise a later attempt — after the DM has been created — would
        keep returning the stale ``None`` from cache. Also guards against a
        latent variant of #24157 where a group GUID could be cached under a
        bare address key and persist across calls.
        """
        adapter = _make_adapter(monkeypatch)

        async def fake_api_post(path, payload):
            return {
                "data": [
                    {
                        "guid": "iMessage;+;chat0000000000-family-group",
                        "chatIdentifier": "chat0000000000",
                        "participants": [{"address": "user@example.com"}],
                    }
                ]
            }

        monkeypatch.setattr(adapter, "_api_post", fake_api_post)
        await adapter._resolve_chat_guid("user@example.com")
        assert "user@example.com" not in adapter._guid_cache


class TestBlueBubblesAttachmentDownload:
    """Verify _download_attachment routes to the correct cache helper."""

    def test_download_image_uses_image_cache(self, monkeypatch):
        """Image MIME routes to cache_image_from_bytes."""
        adapter = _make_adapter(monkeypatch)
        import asyncio

        # Mock the HTTP client response
        class MockResponse:
            status_code = 200
            content = b"\x89PNG\r\n\x1a\n"

            def raise_for_status(self):
                pass

        async def mock_get(*args, **kwargs):
            return MockResponse()

        adapter.client = type("MockClient", (), {"get": mock_get})()

        cached_path = None

        async def mock_cache_image(data, ext):
            nonlocal cached_path
            cached_path = f"/tmp/test_image{ext}"
            return cached_path

        monkeypatch.setattr(
            "plugins.platforms.bluebubbles.adapter.cache_image_from_bytes_async",
            mock_cache_image,
        )

        att_meta = {"mimeType": "image/png", "transferName": "photo.png"}
        result = asyncio.get_event_loop().run_until_complete(
            adapter._download_attachment("att-guid-123", att_meta)
        )
        assert result == "/tmp/test_image.png"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("guid, expected_path", [
        (".", None), ("..", None),
        ("../x", "/api/v1/attachment/..%2Fx/download"),
        ("at.0.ABC", "/api/v1/attachment/at.0.ABC/download"),
    ])
    async def test_guid_cannot_leave_attachment_endpoint(self, monkeypatch, guid, expected_path):
        """A webhook guid stays one segment under /api/v1/attachment/ (CodeQL #2494)."""
        adapter = _make_adapter(monkeypatch)
        seen = []

        def answer(request):
            seen.append(request.url.raw_path.decode().split("?")[0])
            return httpx.Response(404)
        adapter.client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
        assert await adapter._download_attachment(guid, {}) is None
        await adapter.client.aclose()
        assert seen == ([expected_path] if expected_path else [])


class TestBlueBubblesAttachmentSend:
    @pytest.mark.asyncio
    async def test_attachment_payload_is_read_before_async_upload(self, monkeypatch, tmp_path):
        adapter = _make_adapter(monkeypatch)
        file_path = tmp_path / "payload.bin"
        payload = b"attachment-payload"
        file_path.write_bytes(payload)

        captured = {}

        async def fake_resolve_chat_guid(chat_id):
            return "iMessage;+;chat-guid"

        class MockResponse:
            def raise_for_status(self):
                pass

            def json(self):
                return {"status": 200, "data": {"guid": "message-guid"}}

        class MockClient:
            async def post(self, url, *, files, data, timeout):
                captured.update(url=url, files=files, data=data, timeout=timeout)
                return MockResponse()

        monkeypatch.setattr(adapter, "_resolve_chat_guid", fake_resolve_chat_guid)
        adapter.client = MockClient()

        result = await adapter._send_attachment(
            "target", str(file_path), filename="payload.bin"
        )

        assert result.success is True
        assert captured["files"]["attachment"] == (
            "payload.bin",
            payload,
            "application/octet-stream",
        )
        assert captured["data"]["chatGuid"] == "iMessage;+;chat-guid"


# ---------------------------------------------------------------------------
# Webhook registration
# ---------------------------------------------------------------------------


class TestBlueBubblesWebhookUrl:
    """_webhook_url property normalises local hosts to 'localhost'."""

    def test_default_host(self, monkeypatch):
        adapter = _make_adapter(monkeypatch)
        # Default webhook_host is 0.0.0.0 → normalized to localhost
        assert "localhost" in adapter._webhook_url
        assert str(adapter.webhook_port) in adapter._webhook_url
        assert adapter.webhook_path in adapter._webhook_url


    def test_register_url_omits_query_when_no_password(self, monkeypatch):
        """If no password is configured, the register URL should be the bare URL."""
        monkeypatch.delenv("BLUEBUBBLES_PASSWORD", raising=False)
        from plugins.platforms.bluebubbles.adapter import BlueBubblesAdapter
        cfg = PlatformConfig(
            enabled=True,
            extra={"server_url": "http://localhost:1234", "password": ""},
        )
        adapter = BlueBubblesAdapter(cfg)
        assert adapter._webhook_register_url == adapter._webhook_url


class TestBlueBubblesWebhookRegistration:
    """Tests for _register_webhook, _unregister_webhook, _find_registered_webhooks."""

    @staticmethod
    def _mock_client(get_response=None, post_response=None, delete_ok=True):
        """Build a tiny mock httpx.AsyncClient."""

        async def mock_get(*args, **kwargs):
            class R:
                status_code = 200
                def raise_for_status(self):
                    pass
                def json(self):
                    return get_response or {"status": 200, "data": []}
            return R()

        async def mock_post(*args, **kwargs):
            class R:
                status_code = 200
                def raise_for_status(self):
                    pass
                def json(self):
                    return post_response or {"status": 200, "data": {}}
            return R()

        async def mock_delete(*args, **kwargs):
            class R:
                status_code = 200 if delete_ok else 500
                def raise_for_status(self_inner):
                    if not delete_ok:
                        raise Exception("delete failed")
            return R()

        return type(
            "MockClient", (),
            {"get": mock_get, "post": mock_post, "delete": mock_delete},
        )()

    # -- _find_registered_webhooks --

    def test_find_registered_webhooks_returns_matches(self, monkeypatch):
        import asyncio
        adapter = _make_adapter(monkeypatch)
        url = adapter._webhook_url
        adapter.client = self._mock_client(
            get_response={"status": 200, "data": [
                {"id": 1, "url": url, "events": ["new-message"]},
                {"id": 2, "url": "http://other:9999/hook", "events": ["message"]},
            ]}
        )
        result = asyncio.get_event_loop().run_until_complete(
            adapter._find_registered_webhooks(url)
        )
        assert len(result) == 1
        assert result[0]["id"] == 1


    # -- _register_webhook --

    def test_register_fresh(self, monkeypatch):
        """No existing webhook → POST creates one."""
        import asyncio
        adapter = _make_adapter(monkeypatch)
        adapter.client = self._mock_client(
            get_response={"status": 200, "data": []},
            post_response={"status": 200, "data": {"id": 42}},
        )
        ok = asyncio.get_event_loop().run_until_complete(
            adapter._register_webhook()
        )
        assert ok is True


    def test_register_reuses_existing(self, monkeypatch):
        """Crash resilience — existing registration is reused, no POST needed."""
        import asyncio
        adapter = _make_adapter(monkeypatch)
        url = adapter._webhook_register_url
        adapter.client = self._mock_client(
            get_response={"status": 200, "data": [
                {"id": 7, "url": url, "events": ["new-message"]},
            ]},
        )

        # Track whether POST was called
        post_called = False
        orig_api_post = adapter._api_post
        async def tracking_post(path, payload):
            nonlocal post_called
            post_called = True
            return await orig_api_post(path, payload)
        adapter._api_post = tracking_post

        ok = asyncio.get_event_loop().run_until_complete(
            adapter._register_webhook()
        )
        assert ok is True
        assert not post_called, "Should reuse existing, not POST again"


    # -- _unregister_webhook --


    def test_unregister_removes_all_duplicates(self, monkeypatch):
        """Multiple orphaned registrations for same URL — all get removed."""
        import asyncio
        adapter = _make_adapter(monkeypatch)
        url = adapter._webhook_register_url
        deleted_ids = []

        async def mock_delete(*args, **kwargs):
            # Extract ID from URL
            url_str = args[0] if args else ""
            deleted_ids.append(url_str)
            class R:
                status_code = 200
                def raise_for_status(self):
                    pass
            return R()

        adapter.client = self._mock_client(
            get_response={"status": 200, "data": [
                {"id": 1, "url": url},
                {"id": 2, "url": url},
                {"id": 3, "url": "http://other/hook"},
            ]},
        )
        adapter.client.delete = mock_delete

        ok = asyncio.get_event_loop().run_until_complete(
            adapter._unregister_webhook()
        )
        assert ok is True
        assert len(deleted_ids) == 2


# ---------------------------------------------------------------------------
# Regression for #34371: BlueBubbles can report helper_connected=False while
# its macOS helper is still attaching during gateway startup.
# ---------------------------------------------------------------------------


class TestBlueBubblesHelperRefresh:
    @staticmethod
    def _enable_private_api(adapter):
        adapter._private_api_enabled = True
        adapter.client = object()

    @pytest.mark.asyncio
    async def test_positive_cache_still_requires_private_api_and_client(
        self, monkeypatch
    ):
        adapter = _make_adapter(monkeypatch)
        adapter._helper_connected = True
        adapter._private_api_enabled = True
        adapter.client = None

        assert await adapter._helper_is_connected() is False

        adapter.client = object()
        adapter._private_api_enabled = False
        assert await adapter._helper_is_connected() is False

    @pytest.mark.asyncio
    async def test_negative_snapshot_refreshes_and_caches_success(self, monkeypatch):
        adapter = _make_adapter(monkeypatch)
        self._enable_private_api(adapter)
        calls = 0

        async def fake_api_get(path):
            nonlocal calls
            calls += 1
            assert path == "/api/v1/server/info"
            return {"data": {"helper_connected": True}}

        monkeypatch.setattr(adapter, "_api_get", fake_api_get)

        assert await adapter._helper_is_connected() is True
        assert await adapter._helper_is_connected() is True
        assert calls == 1

    @pytest.mark.asyncio
    async def test_negative_refresh_is_cooled_down(self, monkeypatch):
        adapter = _make_adapter(monkeypatch)
        self._enable_private_api(adapter)
        results = iter([False, True])
        calls = 0

        async def fake_api_get(path):
            nonlocal calls
            calls += 1
            return {"data": {"helper_connected": next(results)}}

        monkeypatch.setattr(adapter, "_api_get", fake_api_get)

        assert await adapter._helper_is_connected() is False
        assert await adapter._helper_is_connected() is False
        assert calls == 1

        adapter._helper_refresh_after = 0.0
        assert await adapter._helper_is_connected() is True
        assert calls == 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize("error", [
        httpx.ReadTimeout("unavailable"), TimeoutError(), ValueError("bad JSON"),
        RuntimeError("client closed"), AssertionError("client disconnected"),
    ])
    async def test_failed_refresh_is_nonfatal_and_cooled_down(self, monkeypatch, error):
        adapter = _make_adapter(monkeypatch)
        self._enable_private_api(adapter)
        refresh = AsyncMock(side_effect=error)
        monkeypatch.setattr(adapter, "_api_get", refresh)

        assert await adapter._helper_is_connected() is False
        assert await adapter._helper_is_connected() is False
        refresh.assert_awaited_once_with("/api/v1/server/info")
        assert adapter._helper_refresh_after > asyncio.get_running_loop().time()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("info", [None, ["unexpected"], {"data": None}, {"data": ["unexpected"]}])
    async def test_malformed_refresh_is_nonfatal(self, monkeypatch, info):
        adapter = _make_adapter(monkeypatch)
        self._enable_private_api(adapter)
        refresh = AsyncMock(return_value=info)
        monkeypatch.setattr(adapter, "_api_get", refresh)

        assert await adapter._helper_is_connected() is False
        assert await adapter._helper_is_connected() is False
        refresh.assert_awaited_once_with("/api/v1/server/info")

    @pytest.mark.asyncio
    async def test_cancelled_refresh_propagates_without_cooldown(self, monkeypatch):
        adapter = _make_adapter(monkeypatch)
        self._enable_private_api(adapter)

        async def fake_api_get(path):
            raise asyncio.CancelledError

        monkeypatch.setattr(adapter, "_api_get", fake_api_get)

        with pytest.raises(asyncio.CancelledError):
            await adapter._helper_is_connected()

        assert adapter._helper_refresh_after == 0.0
        assert adapter._helper_refresh_lock.locked() is False

    @pytest.mark.asyncio
    async def test_concurrent_refresh_is_single_flight(self, monkeypatch):
        adapter = _make_adapter(monkeypatch)
        self._enable_private_api(adapter)
        entered = asyncio.Event()
        release = asyncio.Event()
        calls = 0

        async def fake_api_get(path):
            nonlocal calls
            calls += 1
            entered.set()
            await release.wait()
            return {"data": {"helper_connected": True}}

        monkeypatch.setattr(adapter, "_api_get", fake_api_get)
        tasks = [
            asyncio.create_task(adapter._helper_is_connected())
            for _ in range(5)
        ]
        await entered.wait()
        release.set()

        assert await asyncio.gather(*tasks) == [True] * 5
        assert calls == 1

    @pytest.mark.asyncio
    async def test_concurrent_negative_refresh_is_single_flight(self, monkeypatch):
        adapter = _make_adapter(monkeypatch)
        self._enable_private_api(adapter)
        entered = asyncio.Event()
        release = asyncio.Event()
        calls = 0

        async def fake_api_get(path):
            nonlocal calls
            calls += 1
            entered.set()
            await release.wait()
            return {"data": {"helper_connected": False}}

        monkeypatch.setattr(adapter, "_api_get", fake_api_get)
        tasks = [
            asyncio.create_task(adapter._helper_is_connected())
            for _ in range(5)
        ]
        await entered.wait()
        release.set()

        assert await asyncio.gather(*tasks) == [False] * 5
        assert calls == 1

    @pytest.mark.asyncio
    async def test_refresh_restores_typing_stop_and_read_receipt(self, monkeypatch):
        adapter = _make_adapter(monkeypatch)
        adapter._private_api_enabled = True
        requests = []

        class Response:
            def raise_for_status(self):
                return None

        class Client:
            async def post(self, url, **kwargs):
                requests.append(("POST", url, kwargs))
                return Response()

            async def delete(self, url, **kwargs):
                requests.append(("DELETE", url, kwargs))
                return Response()

        adapter.client = Client()

        async def fake_api_get(path):
            return {"data": {"helper_connected": True}}

        async def fake_resolve(chat_id):
            return "iMessage;+;chat-123"

        monkeypatch.setattr(adapter, "_api_get", fake_api_get)
        monkeypatch.setattr(adapter, "_resolve_chat_guid", fake_resolve)

        await adapter.send_typing("chat")
        await adapter.stop_typing("chat")
        assert await adapter.mark_read("chat") is True

        assert [method for method, _, _ in requests] == [
            "POST",
            "DELETE",
            "POST",
        ]
        assert requests[0][1].endswith("/typing?password=secret")
        assert requests[1][1].endswith("/typing?password=secret")
        assert requests[2][1].endswith("/read?password=secret")

    @pytest.mark.asyncio
    async def test_http_failure_is_nonfatal_for_typing_and_read(self, monkeypatch):
        adapter = _make_adapter(monkeypatch)
        adapter._private_api_enabled = True
        adapter._helper_connected = True

        class Response:
            def raise_for_status(self):
                raise RuntimeError("server rejected request")

        class Client:
            async def post(self, url, **kwargs):
                return Response()

            async def delete(self, url, **kwargs):
                return Response()

        adapter.client = Client()

        async def fake_resolve(chat_id):
            return "iMessage;+;chat-123"

        monkeypatch.setattr(adapter, "_resolve_chat_guid", fake_resolve)

        await adapter.send_typing("chat")
        await adapter.stop_typing("chat")
        assert await adapter.mark_read("chat") is False

    @pytest.mark.asyncio
    async def test_reply_refresh_runs_once_for_all_chunks(self, monkeypatch):
        adapter = _make_adapter(monkeypatch)
        helper_calls = 0
        payloads = []

        async def fake_helper_is_connected():
            nonlocal helper_calls
            helper_calls += 1
            return True

        async def fake_resolve(chat_id):
            return "iMessage;+;chat-123"

        async def fake_api_post(path, payload):
            payloads.append(payload)
            return {"data": {"guid": f"message-{len(payloads)}"}}

        monkeypatch.setattr(adapter, "_helper_is_connected", fake_helper_is_connected)
        monkeypatch.setattr(adapter, "_resolve_chat_guid", fake_resolve)
        monkeypatch.setattr(adapter, "_api_post", fake_api_post)

        result = await adapter.send(
            "chat",
            "first paragraph\n\nsecond paragraph",
            reply_to="original-message",
        )

        assert result.success is True
        assert helper_calls == 1
        assert len(payloads) == 2
        assert all(payload["method"] == "private-api" for payload in payloads)
        assert all(
            payload["selectedMessageGuid"] == "original-message"
            for payload in payloads
        )


# ---------------------------------------------------------------------------
# Regression for #78183: httpx timeout exceptions stringify to "" which
# defeats _is_timeout_error, causing the plain-text fallback to re-send an
# already-delivered message (duplicate delivery).
# ---------------------------------------------------------------------------

class TestBlueBubblesTimeoutErrorNormalization:
    """When an httpx timeout has an empty string representation, the adapter
    must fall back to the exception type name so the base-layer timeout guard
    can still recognise it."""

    @pytest.mark.asyncio
    async def test_send_read_timeout_produces_matchable_error(self, monkeypatch):
        adapter = _make_adapter(monkeypatch)

        async def fake_resolve(chat_id):
            return "iMessage;+;chat-123"
        monkeypatch.setattr(adapter, "_resolve_chat_guid", fake_resolve)

        async def fake_api_post(path, payload):
            raise httpx.ReadTimeout("")
        monkeypatch.setattr(adapter, "_api_post", fake_api_post)

        result = await adapter.send("chat-1", "hello world")

        assert not result.success
        assert result.error, "error must not be empty"
        assert BasePlatformAdapter._is_timeout_error(result.error), (
            f"_is_timeout_error must recognise {result.error!r}"
        )


    @pytest.mark.asyncio
    async def test_create_chat_for_handle_timeout_produces_matchable_error(
        self, monkeypatch,
    ):
        """Sibling call path — _create_chat_for_handle has the same
        error=str(exc) pattern and must also preserve the exception type."""
        adapter = _make_adapter(monkeypatch)

        async def fake_api_post(path, payload):
            raise httpx.ReadTimeout("")
        monkeypatch.setattr(adapter, "_api_post", fake_api_post)

        result = await adapter._create_chat_for_handle("test@example.com", "hi")

        assert not result.success
        assert result.error
        assert BasePlatformAdapter._is_timeout_error(result.error)

    @pytest.mark.asyncio
    async def test_non_empty_error_string_is_unchanged(self, monkeypatch):
        """A normal exception with a message must keep its original text."""
        adapter = _make_adapter(monkeypatch)

        async def fake_resolve(chat_id):
            return "iMessage;+;chat-123"
        monkeypatch.setattr(adapter, "_resolve_chat_guid", fake_resolve)

        async def fake_api_post(path, payload):
            raise RuntimeError("Server error '500 Internal Server Error'")
        monkeypatch.setattr(adapter, "_api_post", fake_api_post)

        result = await adapter.send("chat-1", "hello world")

        assert not result.success
        assert "500 Internal Server Error" in (result.error or "")



class TestBlueBubblesErrorTextNeverCarriesThePassword:
    """Every REST URL carries ``?password=``; httpx's HTTPStatusError text embeds it (#146420)."""

    @staticmethod
    def _status_error(url):
        response = httpx.Response(401, request=httpx.Request("GET", url))
        return httpx.HTTPStatusError(f"Client error '401 Unauthorized' for url '{url}'",
                                     request=response.request, response=response)

    @pytest.mark.asyncio
    async def test_connect_failure_log_masks_password(self, monkeypatch, caplog):
        adapter = _make_adapter(monkeypatch)

        async def failing_get(path):
            raise self._status_error(adapter._api_url(path))
        monkeypatch.setattr(adapter, "_api_get", failing_get)

        with caplog.at_level(logging.DEBUG, logger="plugins.platforms.bluebubbles.adapter"):
            assert await adapter.connect() is False
        assert "/api/v1/ping?password=***" in caplog.text
        assert "password=secret" not in caplog.text

    @pytest.mark.asyncio
    async def test_send_failure_result_masks_password(self, monkeypatch):
        adapter = _make_adapter(monkeypatch)

        async def fake_resolve(chat_id):
            return "iMessage;+;chat-123"
        monkeypatch.setattr(adapter, "_resolve_chat_guid", fake_resolve)

        async def failing_post(path, payload):
            raise self._status_error(adapter._api_url(path))
        monkeypatch.setattr(adapter, "_api_post", failing_post)

        result = await adapter.send("chat-1", "hello")
        assert not result.success
        assert "401 Unauthorized" in result.error
        assert "password=secret" not in result.error

    @pytest.mark.asyncio
    @pytest.mark.parametrize("path", ["register", "unregister", "upload", "download"])
    async def test_every_rest_failure_masks_password(self, monkeypatch, caplog, tmp_path, path):
        """Real httpx 401s (MockTransport) through each remaining REST path's log line or SendResult."""
        adapter = _make_adapter(monkeypatch)
        listed = [{"id": 7, "url": adapter._webhook_register_url}] if path == "unregister" else []

        def answer(request):
            if request.method == "GET" and request.url.path == "/api/v1/webhook":
                return httpx.Response(200, json={"data": listed})
            return httpx.Response(401)
        adapter.client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
        attachment = tmp_path / "a.txt"
        attachment.write_bytes(b"x")
        calls = {
            "register": adapter._register_webhook,
            "unregister": adapter._unregister_webhook,
            "upload": lambda: adapter._send_attachment("iMessage;-;chat-1", str(attachment)),
            "download": lambda: adapter._download_attachment("att-1", {}),
        }
        with caplog.at_level(logging.DEBUG, logger="plugins.platforms.bluebubbles.adapter"):
            result = await calls[path]()
        await adapter.client.aclose()
        text = caplog.text + str(getattr(result, "error", ""))
        assert "401 Unauthorized" in text
        assert "password=secret" not in text




class TestBlueBubblesCallbackCredential:
    """The registered callback URL never carries the server password, and only its token authenticates."""

    @staticmethod
    def _client(listed, requests):
        def answer(request):
            requests.append(request)
            if request.method == "GET" and request.url.path == "/api/v1/webhook":
                return httpx.Response(200, json={"data": listed})
            return httpx.Response(200, json={"status": 200, "data": {}})
        return httpx.AsyncClient(transport=httpx.MockTransport(answer))

    @staticmethod
    def _registered(requests):
        return [json.loads(r.content)["url"] for r in requests
                if r.method == "POST" and r.url.path == "/api/v1/webhook"]

    @pytest.mark.asyncio
    async def test_registered_url_token_authenticates_but_server_password_does_not(self, monkeypatch):
        from urllib.parse import parse_qs, urlsplit
        adapter = _make_adapter(monkeypatch, webhook_host="192.0.2.20", send_read_receipts=False)
        requests = []
        adapter.client = self._client([], requests)
        assert await adapter._register_webhook() is True
        await adapter.client.aclose()
        [url] = self._registered(requests)
        assert url.startswith("http://192.0.2.20:8645/bluebubbles-webhook?password=")
        import hashlib, hmac
        token = parse_qs(urlsplit(url).query)["password"][0]
        assert token == hmac.new(b"secret", b"bluebubbles-webhook", hashlib.sha256).hexdigest()

        handled = []

        async def fake_handle_message(event):
            handled.append(event)
        monkeypatch.setattr(adapter, "handle_message", fake_handle_message)
        event = {"type": "new-message", "data": {"guid": "m-1", "text": "hi", "isFromMe": False,
                                                    "handle": {"address": "+155****0100"},
                                                    "chats": [{"guid": "iMessage;-;+155****0100"}]}}
        assert (await adapter._handle_webhook(_FakeBlueBubblesRequest(event, password="secret"))).status == 401
        assert (await adapter._handle_webhook(_FakeBlueBubblesRequest(event, password=token))).status == 200
        await asyncio.sleep(0)
        assert len(handled) == 1

    @pytest.mark.asyncio
    async def test_connect_removes_registrations_carrying_the_server_password(self, monkeypatch):
        adapter = _make_adapter(monkeypatch)
        requests = []
        adapter.client = self._client([
            {"id": 1, "url": "http://localhost:8645/bluebubbles-webhook?password=secret"},
            {"id": 2, "url": "http://old-host:9000/hook?password=secret"},
            {"id": 3, "url": "http://other:9999/hook?password=unrelated"},
            {"id": 4, "url": adapter._webhook_register_url},
        ], requests)
        assert await adapter._register_webhook() is True
        await adapter.client.aclose()
        assert sorted(r.url.path for r in requests if r.method == "DELETE") == [
            "/api/v1/webhook/1", "/api/v1/webhook/2"]
        assert self._registered(requests) == []  # id 4 already carries the token: reused

    @pytest.mark.asyncio
    @pytest.mark.parametrize("reuse", [True, False])
    async def test_recovered_listing_drives_cleanup_and_reuse(self, monkeypatch, reuse):
        adapter = _make_adapter(monkeypatch)
        listed = [{"id": 1, "url": "http://old/hook?password=secret"}]
        if reuse:
            listed.append({"id": 2, "url": adapter._webhook_register_url})
        calls = []

        def answer(request):
            calls.append((request.method, request.url.path))
            if len(calls) == 1:
                return httpx.Response(503)
            return httpx.Response(200, json={"status": 200, "data": listed})

        async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as client:
            adapter.client = client
            assert await adapter._register_webhook()
        expected = [("GET", "/api/v1/webhook")] * 2 + [("DELETE", "/api/v1/webhook/1")]
        if not reuse:
            expected.append(("POST", "/api/v1/webhook"))
        assert calls == expected

    @pytest.mark.asyncio
    async def test_unavailable_listing_warns_and_still_registers(self, monkeypatch, caplog):
        adapter = _make_adapter(monkeypatch)
        calls = []

        def answer(request):
            calls.append(request.method)
            return httpx.Response(503 if request.method == "GET" else 200, json={"status": 200})

        async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as client:
            adapter.client = client
            assert await adapter._register_webhook()
        assert calls == ["GET", "GET", "POST"]
        assert "check for stale callbacks" in caplog.text

    @pytest.mark.asyncio
    async def test_failed_removal_does_not_stop_later_ones(self, monkeypatch):
        adapter = _make_adapter(monkeypatch)
        deleted = []

        def answer(request):
            if request.method == "GET":
                return httpx.Response(200, json={"data": [
                    {"id": 1, "url": "http://[bad/hook?password=secret"},
                    {"id": 2, "url": "http://a/hook?password=secret"},
                    {"id": 3, "url": "http://b/hook?password=secret"}]})
            if request.method == "DELETE":
                deleted.append(request.url.path)
                return httpx.Response(404 if request.url.path.endswith("/2") else 200)
            return httpx.Response(200, json={"status": 200, "data": {}})
        adapter.client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
        assert await adapter._register_webhook() is True
        await adapter.client.aclose()
        assert deleted == ["/api/v1/webhook/2", "/api/v1/webhook/3"]

    @pytest.mark.asyncio
    async def test_advertised_url_drops_its_own_password_field(self, monkeypatch, caplog):
        adapter = _make_adapter(monkeypatch, webhook_url="https://h.example/bb?password=secret&x=1#frag")
        requests = []
        adapter.client = self._client([], requests)
        with caplog.at_level(logging.INFO, logger="plugins.platforms.bluebubbles.adapter"):
            assert await adapter._register_webhook() is True
        await adapter.client.aclose()
        [url] = self._registered(requests)
        assert url == f"https://h.example/bb?x=1&password={adapter._webhook_secret}"
        assert "secret" not in caplog.text

    @pytest.mark.asyncio
    @pytest.mark.parametrize("extra, warns", [
        ({"webhook_host": "192.0.2.20"}, True),
        ({"webhook_host": "192.0.2.20", "webhook_url": "https://hermes.example.com/bb"}, False),
        ({"webhook_host": "127.0.0.1"}, False),
        ({"webhook_host": "0.0.0.0", "webhook_url": "http://127.0.0.1:8645/bb"}, False),
    ])
    async def test_advertised_url_is_registered_and_plain_http_remote_warns(self, monkeypatch, caplog, extra, warns):
        adapter = _make_adapter(monkeypatch, **extra)
        requests = []
        adapter.client = self._client([], requests)
        with caplog.at_level(logging.WARNING, logger="plugins.platforms.bluebubbles.adapter"):
            assert await adapter._register_webhook() is True
        await adapter.client.aclose()
        [url] = self._registered(requests)
        if "webhook_url" in extra:
            assert url.startswith(extra["webhook_url"] + "?password=")
        assert ("plain http" in caplog.text) is warns
        assert "secret" not in url and "secret" not in caplog.text

    def test_webhook_url_env_reaches_the_adapter(self, monkeypatch):
        from gateway.config import GatewayConfig
        from plugins.platforms.bluebubbles.gateway_env import ENV_OVERRIDES
        monkeypatch.setenv("BLUEBUBBLES_SERVER_URL", "http://localhost:1234")
        monkeypatch.setenv("BLUEBUBBLES_PASSWORD", "secret")
        monkeypatch.setenv("BLUEBUBBLES_WEBHOOK_URL", " https://hermes.example.com/bb ")
        config = GatewayConfig()
        for step in ENV_OVERRIDES:
            step(config)
        assert config.platforms[Platform.BLUEBUBBLES].extra["webhook_url"] == "https://hermes.example.com/bb"


class TestBlueBubblesGateBeforeDownload:
    """The require_mention gate must run BEFORE attachments are downloaded (review follow-up)."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("text, downloads, handled_count", [
        ("look at this", 0, 0),          # unmentioned group attachment: never fetched
        ("hermes look at this", 1, 1),   # mentioned: fetched and dispatched
    ])
    async def test_unmentioned_group_attachment_is_not_downloaded(
            self, monkeypatch, text, downloads, handled_count):
        adapter = _make_adapter(monkeypatch, require_mention=True, send_read_receipts=False)
        handled = []

        async def fake_handle_message(event):
            handled.append(event)

        download = AsyncMock(return_value="/tmp/cached.jpg")
        monkeypatch.setattr(adapter, "handle_message", fake_handle_message)
        monkeypatch.setattr(adapter, "_download_attachment", download)
        response = await adapter._handle_webhook(_FakeBlueBubblesRequest({
            "type": "new-message",
            "data": {
                "guid": "msg-att-1",
                "text": text,
                "handle": {"address": "+15555550100"},
                "isFromMe": False,
                "isGroup": True,
                "chats": [{"guid": "iMessage;+;group-chat"}],
                "attachments": [{"guid": "att-1", "mimeType": "image/jpeg"}],
            },
        }))
        await asyncio.sleep(0)

        assert response.status == 200
        assert download.await_count == downloads
        assert len(handled) == handled_count


class TestBlueBubblesWebhookPassword:
    @pytest.mark.asyncio
    async def test_whitespace_only_password_is_unset_and_never_matches(self, monkeypatch):
        """A blank password must fail closed, not authenticate a webhook that sends the same blanks."""
        monkeypatch.setenv("BLUEBUBBLES_PASSWORD", "   ")
        from plugins.platforms.bluebubbles.adapter import BlueBubblesAdapter
        adapter = BlueBubblesAdapter(PlatformConfig(enabled=True, extra={"server_url": "http://localhost:1234"}))
        handled = []

        async def fake_handle_message(event):
            handled.append(event)

        monkeypatch.setattr(adapter, "handle_message", fake_handle_message)
        response = await adapter._handle_webhook(_FakeBlueBubblesRequest({
            "type": "new-message",
            "data": {"guid": "msg-ws", "text": "hello", "handle": {"address": "+15555550100"},
                     "isFromMe": False, "chats": [{"guid": "iMessage;-;+15555550100"}]},
        }, password="   "))
        await asyncio.sleep(0)

        assert not adapter.password
        assert response.status == 401
        assert handled == []


class TestBlueBubblesPluginRegistration:
    def test_register_declares_platform_entry_hooks(self):
        """Plugin shape: the former core wiring (_BUILTIN_ADAPTERS row, _send_bluebubbles,
        _setup_bluebubbles) now rides on the registry entry."""
        import plugins.platforms.bluebubbles as plugin
        from plugins.platforms.bluebubbles import adapter as mod

        captured = {}

        class _Ctx:
            def register_platform(self, **kwargs):
                captured.update(kwargs)

        plugin.register(_Ctx())
        assert captured["name"] == "bluebubbles"
        assert captured["label"] == "BlueBubbles (iMessage)"
        assert captured["adapter_factory"] is mod.BlueBubblesAdapter
        assert captured["check_fn"] is mod.check_bluebubbles_requirements
        assert captured["setup_fn"] is mod.interactive_setup
        assert captured["standalone_sender_fn"] is mod._standalone_send
        assert captured["required_env"] == ["BLUEBUBBLES_SERVER_URL", "BLUEBUBBLES_PASSWORD"]
        assert captured["allowed_users_env"] == "BLUEBUBBLES_ALLOWED_USERS"
        assert captured["allow_all_env"] == "BLUEBUBBLES_ALLOW_ALL_USERS"
        assert captured["cron_deliver_env_var"] == "BLUEBUBBLES_HOME_CHANNEL"
        assert captured["emoji"] == "💬"
        assert captured["pii_safe"] is True and captured["allow_update_command"] is True
        assert "BLUEBUBBLES_SERVER_URL/BLUEBUBBLES_PASSWORD" in captured["install_hint"]

    def test_core_wiring_removed(self):
        from gateway.outbound import senders
        import gateway.outbound.send as smt
        from gateway.run import _BUILTIN_ADAPTERS
        from hermes_cli import gateway_setup_wizard as wiz

        assert Platform.BLUEBUBBLES not in _BUILTIN_ADAPTERS
        # Text is not routed straight to a standalone sender (was: not a _TEXT_SENDERS row).
        policy = smt._standalone_send_policy("bluebubbles")
        assert policy is None or not policy.text_direct
        assert not hasattr(senders, "_send_bluebubbles")
        assert all(p["key"] != "bluebubbles" for p in wiz._PLATFORMS)


class TestBlueBubblesAttachmentAuthorization:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("verdict", [False, None])
    async def test_attachment_from_unauthorized_sender_is_not_downloaded(self, monkeypatch, verdict):
        adapter = _make_adapter(monkeypatch, send_read_receipts=False)
        adapter.set_authorization_check(None if verdict is None else (lambda *args, **kwargs: verdict))
        handled = []

        async def fake_handle_message(event):
            handled.append(event)

        download = AsyncMock(return_value="/tmp/cached.jpg")
        monkeypatch.setattr(adapter, "handle_message", fake_handle_message)
        monkeypatch.setattr(adapter, "_download_attachment", download)
        response = await adapter._handle_webhook(_FakeBlueBubblesRequest({
            "type": "new-message",
            "data": {
                "guid": "msg-att-stranger",
                "text": "",
                "handle": {"address": "+155****0199"},
                "isFromMe": False,
                "chats": [{"guid": "iMessage;-;+155****0199"}],
                "attachments": [{"guid": "att-1", "mimeType": "image/jpeg"}],
            },
        }))
        await asyncio.sleep(0)

        assert response.status == 200
        download.assert_not_awaited()
        assert [e.media_urls for e in handled] == [[]]  # still dispatched so the runner can deny/pair

    @pytest.mark.asyncio
    @pytest.mark.parametrize("verdict", [False, None, True])
    async def test_read_receipt_only_for_authorized_senders(self, monkeypatch, verdict):
        adapter = _make_adapter(monkeypatch, send_read_receipts=True)
        adapter.set_authorization_check(None if verdict is None else (lambda *args, **kwargs: verdict))
        mark_read = AsyncMock()

        async def fake_handle_message(event):
            pass

        monkeypatch.setattr(adapter, "handle_message", fake_handle_message)
        monkeypatch.setattr(adapter, "mark_read", mark_read)
        response = await adapter._handle_webhook(_FakeBlueBubblesRequest({
            "type": "new-message",
            "data": {
                "guid": "msg-rr",
                "text": "hello",
                "handle": {"address": "+155****0199"},
                "isFromMe": False,
                "chats": [{"guid": "iMessage;-;+155****0199"}],
            },
        }))
        await asyncio.sleep(0)
        await asyncio.sleep(0)

        assert response.status == 200
        assert mark_read.await_count == (1 if verdict is True else 0)

"""Tests for the LINE platform adapter plugin.

Covers LINE adapter behavior from the PR review:

1. webhook signature verification (HMAC-SHA256, base64) + tampering rejection
2. inbound chat-id resolution for user / group / room sources
3. three-allowlist gating (users / groups / rooms / allow_all)
4. inbound dedup via webhookEventId
5. RequestCache state machine (PENDING → READY → DELIVERED, ERROR)
6. Markdown stripping with URL preservation + LINE-sized chunking
7. inbound media normalization to gateway message types and MIME metadata
8. send routing: reply token preferred → push fallback → batched at 5/call
9. register() metadata + standalone_send shape
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import base64
import json
from pathlib import Path
import tempfile
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tests.gateway._plugin_adapter_loader import load_plugin_adapter

# Load plugins/platforms/line/adapter.py under plugin_adapter_line so it
# cannot collide with sibling platform-plugin tests in the same process.
_line = load_plugin_adapter("line")

verify_line_signature = _line.verify_line_signature
strip_markdown_preserving_urls = _line.strip_markdown_preserving_urls
split_for_line = _line.split_for_line
build_postback_button_message = _line.build_postback_button_message
_resolve_chat = _line._resolve_chat
_allowed_for_source = _line._allowed_for_source
RequestCache = _line.RequestCache
State = _line.State
LineAdapter = _line.LineAdapter
register = _line.register
check_requirements = _line.check_requirements
validate_config = _line.validate_config
_standalone_send = _line._standalone_send
_env_enablement = _line._env_enablement


# ---------------------------------------------------------------------------
# 1. Signature verification
# ---------------------------------------------------------------------------

class TestSignature:

    def _sign(self, body: bytes, secret: str) -> str:
        digest = hmac.new(secret.encode(), body, hashlib.sha256).digest()
        return base64.b64encode(digest).decode()


    def test_wrong_secret_rejected(self):
        body = b'{"events": []}'
        sig = self._sign(body, "secret")
        assert not verify_line_signature(body, sig, "different")


    def test_empty_secret_rejected(self):
        assert not verify_line_signature(b"x", "AAAA", "")


# ---------------------------------------------------------------------------
# 2. Chat-id / source resolution
# ---------------------------------------------------------------------------

class TestSourceResolution:

    def test_user_source(self):
        chat_id, ctype = _resolve_chat({"type": "user", "userId": "U123"})
        assert chat_id == "U123"
        assert ctype == "dm"

    def test_group_source(self):
        chat_id, ctype = _resolve_chat({"type": "group", "groupId": "C456", "userId": "U123"})
        assert chat_id == "C456"
        assert ctype == "group"


# ---------------------------------------------------------------------------
# 3. Three-allowlist gating
# ---------------------------------------------------------------------------

class TestAllowlist:

    def test_allow_all_short_circuits(self):
        for src in [
            {"type": "user", "userId": "Ufoo"},
            {"type": "group", "groupId": "Cfoo"},
            {"type": "room", "roomId": "Rfoo"},
        ]:
            assert _allowed_for_source(src, allow_all=True, user_ids=set(), group_ids=set(), room_ids=set())

    def test_user_in_allowlist_passes(self):
        src = {"type": "user", "userId": "Uok"}
        assert _allowed_for_source(src, allow_all=False, user_ids={"Uok"}, group_ids=set(), room_ids=set())


# ---------------------------------------------------------------------------
# 4. Inbound dedup
# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# 5. RequestCache state machine
# ---------------------------------------------------------------------------

class TestRequestCache:


    def test_set_ready_on_delivered_is_noop(self):
        c = RequestCache()
        rid = c.register_pending("Uchat")
        c.set_ready(rid, "first")
        c.mark_delivered(rid)
        c.set_ready(rid, "second")
        # DELIVERED is terminal — no further mutation
        assert c.get(rid).payload == "first"
        assert c.get(rid).state is State.DELIVERED


# ---------------------------------------------------------------------------
# 6. Markdown stripping + chunking
# ---------------------------------------------------------------------------

class TestMarkdownAndChunking:

    def test_italic_stripped(self):
        assert strip_markdown_preserving_urls("*hello*") == "hello"


    def test_split_long_chunks_at_paragraph_boundary(self):
        text = "para1\n\npara2\n\npara3"
        chunks = split_for_line(text, max_chars=8)
        assert all(len(c) <= 8 for c in chunks), chunks
        assert len(chunks) >= 2

    def test_split_caps_at_five_chunks(self):
        # 1000 paragraphs of 100 chars each — must cap at 5 LINE bubbles.
        text = "\n\n".join(["x" * 100 for _ in range(1000)])
        chunks = split_for_line(text)
        assert len(chunks) <= 5


# ---------------------------------------------------------------------------
# 7. Inbound media normalization
# ---------------------------------------------------------------------------

class TestInboundMedia:

    @pytest.fixture
    def adapter(self, monkeypatch):
        monkeypatch.delenv("LINE_CHANNEL_ACCESS_TOKEN", raising=False)
        monkeypatch.delenv("LINE_CHANNEL_SECRET", raising=False)
        from gateway.config import PlatformConfig

        cfg = PlatformConfig(enabled=True, extra={
            "channel_access_token": "tok",
            "channel_secret": "sec",
        })
        ad = LineAdapter(cfg)
        ad._client = MagicMock()
        ad._client.fetch_content = AsyncMock(return_value=b"line-bytes")
        ad.handle_message = AsyncMock()
        return ad

    def _event(self, msg_type, **message):
        payload = {"type": msg_type, "id": f"{msg_type}-1"}
        payload.update(message)
        return {
            "type": "message",
            "replyToken": "reply-token",
            "source": {"type": "group", "groupId": "Cline", "userId": "Uline"},
            "message": payload,
        }

    def _captured_event(self, adapter):
        adapter.handle_message.assert_awaited_once()
        return adapter.handle_message.await_args.args[0]

    @pytest.mark.parametrize("msg_type, fields", [
        ("location", {"title": "Cafe @file:notes.txt", "address": "see @diff"}),
        ("sticker", {"keywords": ["@file:notes.txt", "@git:3"]}),
    ])
    def test_location_and_sticker_text_carry_no_live_reference(self, adapter, msg_type, fields):
        """A place's title/address and a sticker's keywords are not the sender's words."""
        from agent.context_references import parse_context_references

        asyncio.run(adapter._handle_message_event(self._event(msg_type, **fields)))
        text = self._captured_event(adapter).text
        assert "notes.txt" in text
        assert parse_context_references(text) == []

    def test_image_message_uses_photo_type_and_image_mime(self, adapter):
        with patch.object(
            _line,
            "cache_image_from_bytes_async",
            new=AsyncMock(return_value="/cache/image.jpg"),
        ) as cache:
            asyncio.run(adapter._handle_message_event(self._event("image")))

        cache.assert_awaited_once_with(b"line-bytes", ext=".jpg")
        event = self._captured_event(adapter)
        assert event.message_type is _line.MessageType.PHOTO
        assert event.media_urls == ["/cache/image.jpg"]
        assert event.media_types == ["image/jpeg"]


# ---------------------------------------------------------------------------
# 8. Send routing (reply -> push fallback, batching, system-bypass)
# ---------------------------------------------------------------------------

class TestSendRouting:

    @pytest.fixture
    def adapter(self, monkeypatch):
        monkeypatch.delenv("LINE_CHANNEL_ACCESS_TOKEN", raising=False)
        monkeypatch.delenv("LINE_CHANNEL_SECRET", raising=False)
        from gateway.config import PlatformConfig
        cfg = PlatformConfig(enabled=True, extra={
            "channel_access_token": "tok",
            "channel_secret": "sec",
        })
        ad = LineAdapter(cfg)
        ad._client = MagicMock()
        ad._client.reply = AsyncMock()
        ad._client.push = AsyncMock()
        return ad



    def test_send_caps_messages_per_call_at_five(self, adapter):
        # Build a payload that would naturally split into more than 5 LINE
        # bubbles; the chunker should cap at 5 + truncate.
        big = "\n\n".join(["x" * 4500 for _ in range(20)])
        result = asyncio.run(adapter.send("Uchat", big))
        assert result.success
        call_kwargs = adapter._client.push.call_args
        # call_args is (args, kwargs); for our send the messages are the 2nd positional
        sent_messages = call_kwargs.args[1] if call_kwargs.args else call_kwargs.kwargs.get("messages")
        # Without args, fall back to inspecting the call shape
        if sent_messages is None:
            # We invoked client.push(chat_id, messages) — check first batch
            sent_messages = adapter._client.push.call_args.args[1]
        assert len(sent_messages) <= 5

    def test_format_message_strips_markdown(self, adapter):
        out = adapter.format_message("**bold** [link](https://x.com)")
        assert "**" not in out
        assert "https://x.com" in out


# ---------------------------------------------------------------------------
# 9. Register() metadata + plugin entry points
# ---------------------------------------------------------------------------

class TestRegister:

    class _FakeCtx:
        def __init__(self):
            self.kwargs = None

        def register_platform(self, **kw):
            self.kwargs = kw





    def test_max_message_length_below_line_per_bubble_limit(self):
        ctx = self._FakeCtx()
        register(ctx)
        # LINE per-bubble limit is 5000; we register 4500 to leave headroom.
        assert ctx.kwargs["max_message_length"] <= 5000


class TestSlowLLMPostbackRegression:
    """#106446 — the two reporter reproductions, driven through the real ``send()`` /
    ``_handle_postback_event()`` paths with only the HTTP client mocked."""

    @pytest.fixture
    def adapter(self, monkeypatch):
        monkeypatch.delenv("LINE_CHANNEL_ACCESS_TOKEN", raising=False)
        monkeypatch.delenv("LINE_CHANNEL_SECRET", raising=False)
        from gateway.config import PlatformConfig
        cfg = PlatformConfig(enabled=True, extra={"channel_access_token": "tok", "channel_secret": "sec",
                                                  "allowed_users": ["Uchat-a"]})
        ad = LineAdapter(cfg)
        ad.gateway_runner = SimpleNamespace(
            _profile_name_for_source=lambda source, adapter_profile=None: None,
            _async_profile_scope_for_source=nullcontext, _authorize_source_prepared=AsyncMock(return_value=True))
        ad._client = MagicMock()
        ad._client.reply = AsyncMock()
        ad._client.push = AsyncMock()
        return ad

    def test_repro_a_heartbeat_does_not_become_the_cached_answer(self, adapter):
        # The gateway's periodic heartbeat (stamped ``_interim_send`` by ``_interim_metadata``)
        # arrives while the postback button is PENDING; the real answer follows.
        rid = adapter._cache.register_pending("Uchat")
        adapter._pending_buttons["Uchat"] = rid
        asyncio.run(adapter.send("Uchat", "⏳ Working — 3 min — iteration 1/60, research_market",
                                 metadata={"_interim_send": True}))
        assert adapter._cache.get(rid).state is State.PENDING, "heartbeat must not fill the cache"
        assert adapter._client.push.await_count == 1, "heartbeat lands as a visible bubble"
        asyncio.run(adapter.send("Uchat", "Final answer: task completed"))
        assert adapter._cache.get(rid).payload == "Final answer: task completed"

    def test_repro_b_stale_mapping_does_not_swallow_the_next_answer(self, adapter):
        # A READY entry still mapped to the chat, then a tap on a button whose entry is gone:
        # neither may absorb a later send or leave the chat stuck.
        rid = adapter._cache.register_pending("Uchat")
        adapter._cache.set_ready(rid, "Previous answer")
        adapter._pending_buttons["Uchat"] = rid
        result = asyncio.run(adapter.send("Uchat", "Answer to the NEXT user message"))
        assert result.success and adapter._client.push.await_count == 1, "next answer reaches the wire"
        assert adapter._cache.get(rid).payload == "Previous answer"
        assert "Uchat" not in adapter._pending_buttons
        # Expired button tap: user gets a notice and the dead mapping is dropped.
        adapter._pending_buttons["Uchat"] = "ghost-rid"
        asyncio.run(adapter._handle_postback_event({
            "replyToken": "reply-token", "source": {"type": "user", "userId": "Uchat"},
            "postback": {"data": json.dumps({"action": "show_response", "request_id": "ghost-rid"})}}))
        adapter._client.reply.assert_awaited_once()
        assert adapter._client.reply.await_args.args[1][0]["text"] == adapter.expired_text
        assert "Uchat" not in adapter._pending_buttons

    @staticmethod
    def _tap(adapter, chat_id, rid):
        asyncio.run(adapter._handle_postback_event({
            "replyToken": f"reply-{chat_id}", "source": {"type": "user", "userId": chat_id},
            "postback": {"data": json.dumps({"action": "show_response", "request_id": rid})}}))

    @staticmethod
    def _entry_in(adapter, state):
        rid = adapter._cache.register_pending("Uchat-a")
        if state is State.ERROR:
            adapter._cache.set_error(rid, "private error for A")
        elif state is not State.PENDING:
            adapter._cache.set_ready(rid, "private answer for A")
            if state is State.DELIVERED:
                adapter._cache.mark_delivered(rid)
        return rid

    @pytest.mark.parametrize("state", list(State))
    def test_request_id_from_another_chat_is_treated_as_unknown(self, adapter, state):
        # #38628: a request id is a routing handle — chat B replaying chat A's id
        # must not receive A's cached output nor settle A's entry.
        rid = self._entry_in(adapter, state)
        adapter._pending_buttons["Uchat-a"] = rid
        self._tap(adapter, "Uchat-b", rid)
        adapter._client.push.assert_not_awaited()
        adapter._client.reply.assert_awaited_once()
        assert adapter._client.reply.await_args.args == ("reply-Uchat-b", [{"type": "text", "text": adapter.expired_text}])
        assert adapter._cache.get(rid).state is state
        assert adapter._pending_buttons == {"Uchat-a": rid}

    @pytest.mark.asyncio
    async def test_postback_uses_current_pairing(self, adapter, monkeypatch):
        from gateway.config import GatewayConfig
        from gateway.pairing import PairingStore
        from gateway.run import GatewayRunner

        for key in ("LINE_ALLOWED_USERS", "LINE_ALLOW_ALL_USERS", "GATEWAY_ALLOW_ALL_USERS"):
            monkeypatch.delenv(key, raising=False)
        monkeypatch.setenv("GATEWAY_ALLOWED_USERS", "Uother")
        runner = object.__new__(GatewayRunner)
        runner.config = GatewayConfig()
        runner.adapters = {adapter.platform: adapter}
        store = runner.pairing_store = PairingStore()
        user = "Uchat-a"
        code = store.generate_code("line", user)
        assert code and store.approve_code("line", code)
        assert user in adapter.allowed_users
        adapter.gateway_runner = runner
        source = adapter.build_source(chat_id=user, chat_type="dm", user_id=user)
        assert runner._is_user_authorized_for_source(source)
        rid = self._entry_in(adapter, State.READY)
        adapter._pending_buttons[user] = rid
        button = build_postback_button_message("Working", "Get answer", rid)
        assert store.revoke("line", user)
        assert not runner._is_user_authorized_for_source(source)
        await adapter._dispatch_event({
            "type": "postback", "source": {"type": "user", "userId": user},
            "replyToken": "reply-token", "postback": button["template"]["actions"][0],
        })
        adapter._client.reply.assert_not_awaited()
        adapter._client.push.assert_not_awaited()
        assert adapter._cache.get(rid).state is State.READY
        assert adapter._pending_buttons[user] == rid

    @pytest.mark.asyncio
    @pytest.mark.parametrize("user_id", ["Usender", "Upeer", None])
    async def test_postback_is_judged_as_a_message_from_the_same_source(self, adapter, user_id):
        """Same sender (LINE may omit userId), configured bot flag and routed profile; refused, no answer."""
        adapter.allowed_groups = {"Gchat"}
        adapter.config.extra["bot_users"] = ["Upeer"]
        adapter.gateway_runner._profile_name_for_source = lambda source, adapter_profile=None: "routed"
        adapter.handle_message = AsyncMock()
        origin = {"type": "group", "groupId": "Gchat"} | ({"userId": user_id} if user_id else {})
        rid = adapter._cache.register_pending("Gchat")
        adapter._cache.set_ready(rid, "Group answer")
        tap = {"type": "postback", "source": origin, "replyToken": "reply-token",
               "postback": build_postback_button_message("Working", "Get answer", rid)["template"]["actions"][0]}

        def judged(source):
            return source.user_id, source.chat_id, source.chat_type, source.is_bot, source.profile

        await adapter._dispatch_event({"type": "message", "source": origin, "message": {"type": "text", "text": "hi"}})
        authorize = adapter.gateway_runner._authorize_source_prepared
        authorize.return_value = False
        await adapter._dispatch_event(tap)
        assert judged(authorize.await_args.args[0]) == judged(adapter.handle_message.await_args.args[0].source)
        adapter._client.reply.assert_not_awaited()
        authorize.return_value, runner = True, adapter.gateway_runner
        adapter.gateway_runner = None  # nobody to ask
        await adapter._dispatch_event(tap)
        adapter._client.reply.assert_not_awaited()
        adapter.gateway_runner = runner
        await adapter._dispatch_event(tap)
        adapter._client.reply.assert_awaited_once()
        assert adapter._cache.get(rid).state is State.DELIVERED

    @pytest.mark.asyncio
    async def test_postback_reads_the_launch_allowlist_after_a_hosted_room_starts(self, adapter, monkeypatch):
        """A standalone gateway that also hosts a second profile's room keeps its own allowlist for taps."""
        from agent import secret_scope
        from gateway.config import GatewayConfig
        from gateway.pairing import PairingStore
        from gateway.run import GatewayRunner
        from hermes_constants import get_hermes_home

        (get_hermes_home() / ".env").write_text("LINE_ALLOWED_USERS=Uchat-a\n")
        monkeypatch.setenv("GATEWAY_ALLOWED_USERS", "Uother")  # so the config list alone grants nothing
        monkeypatch.delenv("LINE_ALLOWED_USERS", raising=False)
        runner = adapter.gateway_runner = object.__new__(GatewayRunner)
        runner.config, runner.adapters = GatewayConfig(), {adapter.platform: adapter}
        runner.pairing_store = PairingStore()
        rid = self._entry_in(adapter, State.READY)
        was = secret_scope.is_multiplex_active()
        secret_scope.set_multiplex_active(True)
        try:
            await adapter._dispatch_event({
                "type": "postback", "source": {"type": "user", "userId": "Uchat-a"}, "replyToken": "reply-token",
                "postback": build_postback_button_message("Working", "Get answer", rid)["template"]["actions"][0],
            })
        finally:
            secret_scope.set_multiplex_active(was)
        adapter._client.reply.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_config_outage_during_a_postback_refuses_it_and_handles_the_next_event(self, adapter, monkeypatch):
        """``ConfigBackendUnavailable`` is a ``SystemExit``: it must cost this tap only, not the webhook's later
        events (or the gateway loop). The answer stays available for a tap after the outage."""
        from agent import secret_scope
        from gateway.config import GatewayConfig
        from gateway.run import GatewayRunner
        from hermes_cli import config_backend

        def outage(_path):
            raise config_backend.ConfigBackendUnavailable("remote config backend unreachable")

        runner = adapter.gateway_runner = object.__new__(GatewayRunner)
        runner.config, runner.adapters = GatewayConfig(), {adapter.platform: adapter}
        adapter.handle_message, adapter._client.loading = AsyncMock(), AsyncMock()
        rid = self._entry_in(adapter, State.READY)
        source = {"type": "user", "userId": "Uchat-a"}
        body = json.dumps({"events": [
            {"type": "postback", "source": source, "replyToken": "reply-token",
             "postback": build_postback_button_message("Working", "Get answer", rid)["template"]["actions"][0]},
            {"type": "message", "source": source, "message": {"type": "text", "text": "hi"}},
        ]}).encode()
        signature = base64.b64encode(hmac.new(b"sec", body, hashlib.sha256).digest()).decode()
        monkeypatch.setattr(config_backend, "config_exists", outage)
        was = secret_scope.is_multiplex_active()
        secret_scope.set_multiplex_active(True)
        try:
            response = await adapter._handle_webhook(
                SimpleNamespace(read=AsyncMock(return_value=body), headers={"X-Line-Signature": signature}))
        finally:
            secret_scope.set_multiplex_active(was)
        assert response.status == 200
        adapter._client.reply.assert_not_awaited()
        assert adapter._cache.get(rid).state is State.READY
        adapter.handle_message.assert_awaited_once()

    def test_originating_chat_still_receives_its_cached_answer(self, adapter):
        rid = self._entry_in(adapter, State.READY)
        adapter._pending_buttons["Uchat-a"] = rid
        self._tap(adapter, "Uchat-a", rid)
        assert adapter._client.reply.await_args.args[0] == "reply-Uchat-a"
        assert adapter._client.reply.await_args.args[1][0]["text"] == "private answer for A"
        assert adapter._cache.get(rid).state is State.DELIVERED
        assert "Uchat-a" not in adapter._pending_buttons


class TestPublicUrlFreshness:
    """A long-running gateway keeps the LINE_PUBLIC_URL it read at construction.

    Quick tunnels (ngrok, ``cloudflared`` quick tunnels, a reverse proxy that is
    re-pointed) change their hostname while the process is up. Outbound media URLs
    then name a host that no longer resolves: LINE's own fetch fails silently — no
    delivery error, no log line — so images stop arriving while text keeps working.
    """

    @pytest.fixture
    def adapter(self, monkeypatch):
        monkeypatch.delenv("LINE_CHANNEL_ACCESS_TOKEN", raising=False)
        monkeypatch.delenv("LINE_CHANNEL_SECRET", raising=False)
        monkeypatch.delenv("LINE_HOST", raising=False)
        monkeypatch.setenv("LINE_PUBLIC_URL", "https://first-tunnel.example")
        from gateway.config import PlatformConfig
        cfg = PlatformConfig(enabled=True, extra={"channel_access_token": "tok", "channel_secret": "sec"})
        return LineAdapter(cfg)

    def test_rotated_public_url_is_used_for_media_urls(self, adapter, monkeypatch):
        token = adapter._register_media(__file__)
        assert adapter._media_url(token, "x.png").startswith("https://first-tunnel.example/")
        monkeypatch.setenv("LINE_PUBLIC_URL", "https://second-tunnel.example")
        url = adapter._media_url(token, "x.png")
        assert url.startswith("https://second-tunnel.example/"), url
        assert adapter.public_base_url == "https://second-tunnel.example"

    def test_constructed_value_survives_a_scoped_miss(self, adapter, monkeypatch):
        # A miss (unset env/file) must NOT wipe a value supplied by config: the adapter
        # would then fall back to a localhost URL and every image would 404.
        monkeypatch.delenv("LINE_PUBLIC_URL", raising=False)
        token = adapter._register_media(__file__)
        assert adapter._media_url(token, "x.png").startswith("https://first-tunnel.example/")

    def test_rotated_dotenv_is_used_without_process_env_reload(self, adapter):
        """A tunnel script rewriting .env is seen even though os.environ was never reloaded."""
        from hermes_constants import get_hermes_home
        home = Path(get_hermes_home())
        home.mkdir(parents=True, exist_ok=True)
        env_file = home / ".env"
        saved = env_file.read_bytes() if env_file.exists() else None
        try:
            env_file.write_text("LINE_PUBLIC_URL=https://dotenv-tunnel.example\n", encoding="utf-8")
            token = adapter._register_media(__file__)
            url = adapter._media_url(token, "x.png")
            assert url.startswith("https://dotenv-tunnel.example/"), url
        finally:
            if saved is None:
                env_file.unlink(missing_ok=True)
            else:
                env_file.write_bytes(saved)

    def test_config_public_url_survives_a_scoped_miss(self, monkeypatch):
        """The fallback case initialized from configuration (extra.public_url), not the env."""
        from gateway.config import PlatformConfig
        monkeypatch.delenv("LINE_PUBLIC_URL", raising=False)
        monkeypatch.delenv("LINE_HOST", raising=False)
        cfg = PlatformConfig(enabled=True, extra={
            "channel_access_token": "tok", "channel_secret": "sec",
            "public_url": "https://config-tunnel.example",
        })
        ad = LineAdapter(cfg)
        token = ad._register_media(__file__)
        assert ad._media_url(token, "x.png").startswith("https://config-tunnel.example/")

    def test_send_accepts_a_url_that_appears_after_construction(self, monkeypatch, tmp_path):
        """The media preflight must resolve the URL before refusing on the construction snapshot."""
        from gateway.config import PlatformConfig
        monkeypatch.delenv("LINE_PUBLIC_URL", raising=False)
        monkeypatch.delenv("LINE_HOST", raising=False)
        ad = LineAdapter(PlatformConfig(enabled=True, extra={"channel_access_token": "tok", "channel_secret": "sec"}))
        ad._client = MagicMock()
        ad._send_messages = AsyncMock()
        img = tmp_path / "x.png"
        img.write_bytes(b"\x89PNG\r\n\x1a\n123")
        first = asyncio.run(ad.send_image_file("Uchat", str(img)))
        assert not first.success and "LINE_PUBLIC_URL" in (first.error or "")
        assert ad._send_messages.await_count == 0
        monkeypatch.setenv("LINE_PUBLIC_URL", "https://late-tunnel.example")
        asyncio.run(ad.send_image_file("Uchat", str(img)))
        assert ad._send_messages.await_count == 1
        url = ad._send_messages.await_args.args[1][0]["originalContentUrl"]
        assert url.startswith("https://late-tunnel.example/"), url

    def test_secondary_profile_reads_its_own_dotenv(self, adapter, monkeypatch):
        """A served secondary resolves LINE_PUBLIC_URL from its own profile .env, never the
        launch profile's os.environ."""
        from hermes_cli.profiles import get_profile_dir
        from gateway.config import PlatformConfig
        home = get_profile_dir("work")
        created = not home.exists()
        home.mkdir(parents=True, exist_ok=True)
        try:
            (home / ".env").write_text("LINE_PUBLIC_URL=https://work-tunnel.example\n", encoding="utf-8")
            ad = LineAdapter(PlatformConfig(enabled=True, extra={
                "channel_access_token": "tok", "channel_secret": "sec"}))
            ad._owner_profile = "work"
            token = ad._register_media(__file__)
            url = ad._media_url(token, "x.png")
            assert url.startswith("https://work-tunnel.example/"), url
        finally:
            if created:
                import shutil
                shutil.rmtree(home, ignore_errors=True)
            else:
                (home / ".env").unlink(missing_ok=True)


class TestEnvEnablement:

    def test_returns_none_without_credentials(self, monkeypatch):
        monkeypatch.delenv("LINE_CHANNEL_ACCESS_TOKEN", raising=False)
        monkeypatch.delenv("LINE_CHANNEL_SECRET", raising=False)
        assert _env_enablement() is None


class TestStandaloneSend:

    def test_missing_token_returns_error(self, monkeypatch):
        monkeypatch.delenv("LINE_CHANNEL_ACCESS_TOKEN", raising=False)
        from gateway.config import PlatformConfig
        for extra in ({}, {"channel_access_token": "   "}):  # a blank token never reaches the push API
            result = asyncio.run(_standalone_send(PlatformConfig(enabled=True, extra=extra), "Uchat", "hi"))
            assert "missing token" in result["error"]


class TestPostbackButtonShape:

    def test_template_buttons_structure(self):
        msg = build_postback_button_message("hi", "Tap me", "rid-1")
        assert msg["type"] == "template"
        assert msg["template"]["type"] == "buttons"
        assert msg["template"]["text"] == "hi"
        actions = msg["template"]["actions"]
        assert len(actions) == 1
        assert actions[0]["type"] == "postback"
        data = json.loads(actions[0]["data"])
        assert data == {"action": "show_response", "request_id": "rid-1"}


class TestCheckRequirements:


    def test_rejects_without_secret(self, monkeypatch):
        monkeypatch.setenv("LINE_CHANNEL_ACCESS_TOKEN", "t")
        monkeypatch.delenv("LINE_CHANNEL_SECRET", raising=False)
        assert not check_requirements()
        monkeypatch.setenv("LINE_CHANNEL_SECRET", "   ")
        assert not check_requirements()


class TestValidateConfig:

    def test_validates_from_extra(self):
        from gateway.config import PlatformConfig
        cfg = PlatformConfig(
            enabled=True,
            extra={"channel_access_token": "t", "channel_secret": "s"},
        )
        assert validate_config(cfg)


class TestAdapterInit:

    @pytest.mark.asyncio
    async def test_connect_fails_when_channel_lock_held(self, monkeypatch):
        """``acquire_scoped_lock`` returns ``(acquired, existing)``; a live foreign holder must stop
        connect() before the LINE client is built (the tuple is truthy, so a bare ``if not`` never fired)."""
        import gateway.status as gateway_status
        from gateway.config import PlatformConfig

        monkeypatch.setattr(
            gateway_status, "acquire_scoped_lock",
            lambda scope, identity, metadata=None: (False, {"pid": 4242, "profile": "other"}))
        ad = LineAdapter(PlatformConfig(enabled=True, extra={"channel_access_token": "tok", "channel_secret": "sec"}))
        assert await ad.connect() is False
        assert ad._fatal_error_code == "line_lock"
        assert "other" in ad._fatal_error_message
        assert ad._client is None

    def test_init_from_config_extra(self, monkeypatch):
        for k in ("LINE_CHANNEL_ACCESS_TOKEN", "LINE_CHANNEL_SECRET", "LINE_PORT"):
            monkeypatch.delenv(k, raising=False)
        from gateway.config import PlatformConfig
        cfg = PlatformConfig(
            enabled=True,
            extra={
                "channel_access_token": "tok",
                "channel_secret": "sec",
                "port": 7777,
                "public_url": "https://x.example.com",
                "allowed_users": ["U1", "U2"],
            },
        )
        ad = LineAdapter(cfg)
        assert ad.channel_access_token == "tok"
        assert ad.channel_secret == "sec"
        # A whitespace-only secret reads as unset, so connect fails closed instead of keying HMAC with blanks.
        # So do null and other non-strings, which must not become guessable keys like "None" or "True".
        for blank in ("   ", None, True, 0):
            assert LineAdapter(PlatformConfig(enabled=True, extra={"channel_access_token": "tok",
                                                                   "channel_secret": blank})).channel_secret == ""
            assert LineAdapter(PlatformConfig(enabled=True, extra={"channel_access_token": blank,
                                                                   "channel_secret": "sec"})).channel_access_token == ""
        assert ad.webhook_port == 7777
        assert ad.public_base_url == "https://x.example.com"
        assert ad.allowed_users == {"U1", "U2"}


# ---------------------------------------------------------------------------
# 9. Inbound message-type classification
# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# 10. Dual-stack bind default (NS-603)
# ---------------------------------------------------------------------------

class TestDualStackBind:
    """The LINE webhook server's default bind must serve BOTH IPv4 and IPv6.

    Regression guard for the hosted LINE 502 (NS-603): Fly.io 6PN — the
    private network the edge router reverse-proxies LINE ingest over — is
    IPv6-only (``<app>.internal`` resolves to an ``fdaa:…`` address). The
    adapter used to default to ``host="0.0.0.0"`` (IPv4 only), so the
    router's dial to ``<app>.internal:8646`` hit an address nothing was
    listening on → connection refused → 502 on webhook verification.

    Mirrors gateway/platforms/webhook.py's fix (commit d542894ad):
    ``DEFAULT_HOST = None`` → asyncio binds one socket per address family.
    ``"::"`` is NOT a valid substitute (bindv6only=1 on Fly machines makes
    it IPv6-only, breaking IPv4 loopback health probes).
    """

    def _cfg(self, **extra):
        from gateway.config import PlatformConfig
        base = {"channel_access_token": "tok", "channel_secret": "sec"}
        base.update(extra)
        return PlatformConfig(enabled=True, extra=base)


    def test_empty_host_normalises_to_none(self, monkeypatch):
        monkeypatch.delenv("LINE_HOST", raising=False)
        ad = LineAdapter(self._cfg(host=""))
        assert ad.webhook_host is None


    @pytest.mark.asyncio
    async def test_default_bind_serves_both_families(self, monkeypatch):
        """Behavioural proof: host=None opens v4 AND v6 listening sockets."""
        # Guard: on IPv4-only hosts (CI runners with IPv6 disabled) the
        # dual-stack bind legitimately yields no v6 socket — that's the
        # environment, not a regression. Probe an actual ::1 bind rather
        # than trusting socket.has_ipv6 (compile-time constant).
        import socket as _socket
        if not _socket.has_ipv6:
            pytest.skip("IPv6 not supported by this Python build")
        try:
            _probe = _socket.socket(_socket.AF_INET6, _socket.SOCK_STREAM)
            try:
                _probe.bind(("::1", 0))
            finally:
                _probe.close()
        except OSError:
            pytest.skip("IPv6 stack unavailable on this host (cannot bind ::1)")
        monkeypatch.delenv("LINE_HOST", raising=False)
        ad = LineAdapter(self._cfg(port=0))
        ad._client = MagicMock()
        ad._client.get_bot_user_id = AsyncMock(return_value="Ubot")

        # Skip credential/network preamble — drive the aiohttp bind directly
        # the same way connect() does.
        from aiohttp import web
        ad._app = web.Application()
        ad._runner = web.AppRunner(ad._app)
        await ad._runner.setup()
        site = web.TCPSite(ad._runner, ad.webhook_host, 0)
        try:
            await site.start()
            addrs = list(ad._runner.addresses)
            has_v6 = any(len(a) == 4 for a in addrs)
            has_v4 = any(len(a) == 2 for a in addrs)
            assert has_v4, f"IPv4 bind missing — got {addrs}"
            assert has_v6, (
                f"IPv6 bind missing (the 6PN reachability bug, NS-603) — got {addrs}"
            )
        finally:
            await ad._runner.cleanup()


class TestMediaPublicUrlGuard:
    """Outbound media requires LINE_PUBLIC_URL whenever the bind host is not
    a publicly fetchable address — including the new dual-stack ``None``
    default and the legacy wildcard strings."""

    def _adapter(self, monkeypatch, **extra):
        from gateway.config import PlatformConfig
        monkeypatch.delenv("LINE_HOST", raising=False)
        monkeypatch.delenv("LINE_PUBLIC_URL", raising=False)
        base = {"channel_access_token": "tok", "channel_secret": "sec"}
        base.update(extra)
        return LineAdapter(PlatformConfig(enabled=True, extra=base))




    @pytest.mark.asyncio
    @pytest.mark.platforms("posix")
    @pytest.mark.parametrize("expire", [True, False])
    async def test_deferred_fetch_survives_gateway_media_cleanup(self, monkeypatch, tmp_path, expire):
        real = tmp_path / "real"
        real.mkdir()
        alias = tmp_path / "alias"
        alias.symlink_to(real, target_is_directory=True)
        monkeypatch.setattr(tempfile, "tempdir", str(alias))
        ad = self._adapter(monkeypatch)
        ad.public_base_url = "https://example.org"
        ad._client = MagicMock()
        ad._send_messages = AsyncMock()
        from gateway.platforms import docker_media_paths as media
        monkeypatch.setenv("TERMINAL_ENV", "docker")
        monkeypatch.setattr(media, "_stage_file", lambda path, dest: dest.write_bytes(b"photo"))
        with ExitStack() as cleanup:
            files, _ = await media.stage_docker_media([("/docker/workspace/photo.png", False)], [], cleanup)
            img = files[0][0]
            with patch.object(asyncio.get_running_loop(), "call_later") as schedule:
                await ad.send_image_file("Uchat", img)
        assert img not in ad.staged_media_paths.get()
        assert not Path(img).exists()
        assert ad._send_messages.await_args is not None
        url = ad._send_messages.await_args.args[1][0]["originalContentUrl"]
        request = MagicMock(match_info={"token": url.split("/")[-2]})
        try:
            response = await ad._handle_media(request)
            assert response.status == 200
            retained = Path(response._path)
            assert retained.read_bytes() == b"photo"
            if expire:
                delay, callback, *args = schedule.call_args.args
                assert delay == ad._media_ttl
                callback(*args)
                assert not retained.exists()
        finally:
            await ad.disconnect()
        assert not retained.exists()

    def test_send_image_blocked_without_public_url(self, monkeypatch, tmp_path):
        ad = self._adapter(monkeypatch)
        ad._client = MagicMock()
        img = tmp_path / "x.png"
        img.write_bytes(b"\x89PNG\r\n\x1a\n123")
        result = asyncio.run(ad.send_image_file("Uchat", str(img)))
        assert not result.success
        assert "LINE_PUBLIC_URL" in (result.error or "")


# ---------------------------------------------------------------------------
# Content fetch URL construction (CodeQL #2495)
# ---------------------------------------------------------------------------

class TestFetchContentMessageId:

    def _client_with_recorder(self):
        client = _line._LineClient("tok")
        seen: list[str] = []

        class _Resp:
            status = 200
            async def read(self):
                return b"data"
            async def __aenter__(self):
                return self
            async def __aexit__(self, *a):
                return False

        class _Session:
            def get(self, url, headers=None):
                seen.append(url)
                return _Resp()
            async def __aenter__(self):
                return self
            async def __aexit__(self, *a):
                return False

        client._session = staticmethod(lambda timeout: _Session())
        return client, seen

    def test_numeric_id_fetches_its_content_url(self):
        client, seen = self._client_with_recorder()
        assert asyncio.run(client.fetch_content("325708")) == b"data"
        assert seen == ["https://api-data.line.me/v2/bot/message/325708/content"]

    @pytest.mark.parametrize("bad", ["../../info", "1/../../../v2/bot/info", "1?x=", "1#", "١٢٣", "0123", ""])
    def test_non_numeric_id_is_refused_before_any_request(self, bad):
        client, seen = self._client_with_recorder()
        with pytest.raises(ValueError):
            asyncio.run(client.fetch_content(bad))
        assert seen == []

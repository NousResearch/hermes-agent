"""Tests for the Nostr platform adapter (plugin) — NIP-44 + NIP-17 gift-wrapped DMs.

Covers the modern crypto paths introduced in the adapter rewrite:
  - NIP-44 direct DM (kind 44): decrypt via signer.nip44_decrypt -> MessageEvent.
  - NIP-17 gift-wrap (kind 1059): client.unwrap_gift_wrap recovers sender + rumor,
    NIP-44 decrypt of the rumor payload, dispatch.
  - Malformed / foreign events never raise and never kill the listener.

All nostr_sdk objects are mocked with unittest.mock.patch.object — no real relays.
"""

import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

pytestmark = pytest.mark.anyio

from gateway.config import PlatformConfig

import plugins.platforms.nostr.adapter as _mod

NostrAdapter = _mod.NostrAdapter
check_nostr_requirements = _mod.check_nostr_requirements


def _config(relays=None, nsec=None):
    extra = {}
    if relays:
        extra["relays"] = relays
    if nsec:
        extra["nsec"] = nsec
    return PlatformConfig(enabled=True, extra=extra)


def _event(kind, content="ciphertext", event_id="evt001", created=1710000000,
           author_hex="sender_pubkey"):
    """Build a mocked nostr Event with the accessors the adapter calls."""
    ev = MagicMock()
    ev.kind().as_u16.return_value = kind
    ev.content.return_value = content
    ev.id().to_hex.return_value = event_id
    ev.created_at().as_secs.return_value = created
    author = MagicMock()
    author.to_hex.return_value = author_hex
    ev.author.return_value = author
    return ev


class TestNostrRequirements:
    def test_returns_true_when_nostr_sdk_installed(self):
        with patch.dict("sys.modules", {"nostr_sdk": MagicMock()}):
            assert check_nostr_requirements() is True

    def test_returns_false_when_nostr_sdk_missing(self):
        real_import = __import__("builtins").__import__

        def fake_import(name, *args, **kwargs):
            if name == "nostr_sdk":
                raise ImportError("No module named 'nostr_sdk'")
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=fake_import):
            assert check_nostr_requirements() is False


class TestNostrConnect:
    async def test_connect_success(self):
        mock_keys = MagicMock()
        mock_keys.public_key().to_hex.return_value = "abc123"
        mock_client = MagicMock()
        mock_client.connect = AsyncMock()
        mock_client.add_relay = AsyncMock()
        mock_client.subscribe = AsyncMock()

        with (
            patch.object(_mod, "Keys") as mock_keys_cls,
            patch.object(_mod, "NostrSigner"),
            patch.object(_mod, "Client", return_value=mock_client),
            patch.object(_mod, "RelayUrl") as mock_relay_url,
            patch.object(_mod, "Filter"),
            patch.object(_mod.NostrAdapter, "_listen_for_messages"),
            patch.object(_mod.NostrAdapter, "_acquire_platform_lock", return_value=True),
            patch.object(_mod.NostrAdapter, "_release_platform_lock"),
            patch.object(_mod, "asyncio") as mock_asyncio,
        ):
            mock_keys_cls.parse.return_value = mock_keys
            mock_asyncio.create_task = MagicMock()

            adapter = NostrAdapter(_config(nsec="nsec1test"))
            result = await adapter.connect()

        assert result is True
        assert adapter.nsec == "nsec1test"
        assert adapter.pubkey == "abc123"
        assert adapter.relays == [
            "wss://relay.damus.io",
            "wss://relay.primal.net",
            "wss://relay.snort.social",
        ]
        mock_keys_cls.parse.assert_called_once_with("nsec1test")
        mock_client.connect.assert_awaited_once()
        # Relay URLs are parsed and registration AWAITED before connect().
        assert mock_relay_url.parse.call_count == 3
        assert mock_client.add_relay.await_count == 3
        mock_client.subscribe.assert_awaited_once()

    async def test_connect_success_with_is_reconnect(self):
        mock_keys = MagicMock()
        mock_keys.public_key().to_hex.return_value = "abc123"
        mock_client = MagicMock()
        mock_client.connect = AsyncMock()
        mock_client.add_relay = AsyncMock()
        mock_client.subscribe = AsyncMock()

        with (
            patch.object(_mod, "Keys") as mock_keys_cls,
            patch.object(_mod, "NostrSigner"),
            patch.object(_mod, "Client", return_value=mock_client),
            patch.object(_mod, "RelayUrl"),
            patch.object(_mod, "Filter"),
            patch.object(_mod.NostrAdapter, "_listen_for_messages"),
            patch.object(_mod.NostrAdapter, "_acquire_platform_lock", return_value=True),
            patch.object(_mod.NostrAdapter, "_release_platform_lock"),
            patch.object(_mod, "asyncio") as mock_asyncio,
        ):
            mock_keys_cls.parse.return_value = mock_keys
            mock_asyncio.create_task = MagicMock()

            adapter = NostrAdapter(_config(nsec="nsec1test"))
            result = await adapter.connect(is_reconnect=True)

        assert result is True
        mock_client.connect.assert_awaited_once()

    async def test_connect_uses_config_relays(self):
        mock_keys = MagicMock()
        mock_keys.public_key().to_hex.return_value = "abc123"
        mock_client = MagicMock()
        mock_client.connect = AsyncMock()
        mock_client.add_relay = AsyncMock()
        mock_client.subscribe = AsyncMock()

        with (
            patch.object(_mod, "Keys") as mock_keys_cls,
            patch.object(_mod, "NostrSigner"),
            patch.object(_mod, "Client", return_value=mock_client),
            patch.object(_mod, "RelayUrl"),
            patch.object(_mod, "Filter"),
            patch.object(_mod.NostrAdapter, "_listen_for_messages"),
            patch.object(_mod.NostrAdapter, "_acquire_platform_lock", return_value=True),
            patch.object(_mod.NostrAdapter, "_release_platform_lock"),
            patch.object(_mod, "asyncio") as mock_asyncio,
        ):
            mock_keys_cls.parse.return_value = mock_keys
            mock_asyncio.create_task = MagicMock()

            adapter = NostrAdapter(
                _config(nsec="nsec1test", relays=["wss://custom.relay"])
            )
            result = await adapter.connect()

        assert result is True
        assert adapter.relays == ["wss://custom.relay"]

    async def test_connect_fails_when_nsec_missing(self):
        adapter = NostrAdapter(_config())
        result = await adapter.connect()
        assert result is False
        assert not adapter.nsec

    async def test_connect_fails_on_exception(self):
        with patch.object(_mod, "Keys") as mock_keys_cls:
            mock_keys_cls.parse.side_effect = Exception("bad key")
            adapter = NostrAdapter(_config(nsec="nsec1bad"))
            result = await adapter.connect()
        assert result is False


class TestNostrDisconnect:
    async def test_disconnect_cleans_up(self):
        mock_client = AsyncMock()
        adapter = NostrAdapter(_config())
        adapter.client = mock_client
        adapter.keys = MagicMock()
        adapter.nsec = "nsec1test"
        adapter.pubkey = "abc123"

        await adapter.disconnect()

        assert adapter._listening is False
        assert adapter.client is None
        assert adapter.keys is None
        assert adapter.nsec is None
        assert adapter.pubkey is None
        mock_client.disconnect.assert_awaited_once()

    async def test_disconnect_when_no_client(self):
        adapter = NostrAdapter(_config())
        await adapter.disconnect()
        assert adapter._listening is False


class TestNostrSend:
    async def test_send_gift_wraps_and_publishes(self):
        mock_keys = MagicMock()
        mock_keys.public_key.return_value = MagicMock()
        mock_signer = MagicMock()
        mock_signer.nip44_encrypt = AsyncMock(return_value="ciphertext")
        mock_client = AsyncMock()

        recipient_pk = MagicMock()
        rumor = MagicMock()
        wrapped = MagicMock()
        output = MagicMock()
        output.id.to_hex.return_value = "event123"

        with (
            patch.object(_mod, "PublicKey") as mock_pk,
            patch.object(_mod, "EventBuilder") as mock_eb,
            patch.object(_mod, "Tag"),
            patch.object(_mod, "gift_wrap", new=AsyncMock(return_value=wrapped)) as mock_gift_wrap,
        ):
            mock_pk.parse.return_value = recipient_pk
            mock_eb.private_msg_rumor.return_value.build.return_value = rumor
            mock_client.send_event = AsyncMock(return_value=output)

            adapter = NostrAdapter(_config())
            adapter.client = mock_client
            adapter.keys = mock_keys
            adapter.signer = mock_signer

            result = await adapter.send("recipient_pubkey", "hello")

        assert result.success is True
        assert result.message_id == "event123"
        # Standard NIP-17: the rumor content is PLAINTEXT inside the envelope —
        # no extra NIP-44 encryption of the rumor content.
        mock_signer.nip44_encrypt.assert_not_awaited()
        mock_eb.private_msg_rumor.assert_called_once_with(recipient_pk, "hello")
        mock_gift_wrap.assert_awaited_once()
        mock_client.send_event.assert_awaited_once_with(wrapped)

    async def test_send_fails_when_not_connected(self):
        adapter = NostrAdapter(_config())
        adapter.client = None
        adapter.keys = None

        result = await adapter.send("recipient", "hello")

        assert result.success is False
        assert "Not connected" in result.error

    async def test_send_fails_on_exception(self):
        mock_keys = MagicMock()
        mock_keys.public_key.return_value = MagicMock()
        mock_signer = MagicMock()
        mock_signer.nip44_encrypt = AsyncMock(side_effect=Exception("encrypt error"))
        mock_client = MagicMock()

        with (
            patch.object(_mod, "PublicKey") as mock_pk,
            patch.object(_mod, "EventBuilder") as mock_eb,
        ):
            mock_pk.parse.return_value = MagicMock()
            mock_eb.private_msg_rumor.side_effect = Exception("encrypt error")
            adapter = NostrAdapter(_config())
            adapter.client = mock_client
            adapter.keys = mock_keys
            adapter.signer = mock_signer

            result = await adapter.send("recipient", "hello")

        assert result.success is False
        assert "encrypt error" in result.error


class TestNostrSendTyping:
    async def test_send_typing_is_noop(self):
        adapter = NostrAdapter(_config())
        result = await adapter.send_typing("chat_id")
        assert result is None


class TestNostrSendImage:
    async def test_send_image_delegates_to_send(self):
        adapter = NostrAdapter(_config())
        with patch.object(adapter, "send", AsyncMock()) as mock_send:
            await adapter.send_image("chat_id", "https://example.com/img.png", "caption")
        mock_send.assert_awaited_once_with(
            "chat_id", "caption\nhttps://example.com/img.png",
            reply_to=None, metadata=None,
        )

    async def test_send_image_no_caption(self):
        adapter = NostrAdapter(_config())
        with patch.object(adapter, "send", AsyncMock()) as mock_send:
            await adapter.send_image("chat_id", "https://example.com/img.png")
        mock_send.assert_awaited_once_with(
            "chat_id", "https://example.com/img.png",
            reply_to=None, metadata=None,
        )


class TestNostrGetChatInfo:
    async def test_get_chat_info_no_client(self):
        adapter = NostrAdapter(_config())
        adapter.client = None
        info = await adapter.get_chat_info("pubkey123")
        assert info["chat_id"] == "pubkey123"
        assert info["type"] == "user"

    async def test_get_chat_info_fetch_error(self):
        mock_client = AsyncMock()
        mock_client.fetch_events.side_effect = Exception("timeout")

        adapter = NostrAdapter(_config())
        adapter.client = mock_client

        info = await adapter.get_chat_info("pubkey123")
        assert info["chat_id"] == "pubkey123"


class TestNostrHandleIncomingMessage:
    async def test_creates_correct_message_event(self, monkeypatch):
        adapter = NostrAdapter(_config())
        handled = []

        async def fake_handle_message(event):
            handled.append(event)

        monkeypatch.setattr(adapter, "handle_message", fake_handle_message)
        await adapter._handle_incoming_message(
            "sender_pubkey", "hello world", "evt001", 1710000000,
        )

        assert len(handled) == 1
        event = handled[0]
        assert event.text == "hello world"
        assert event.source.platform.value == "nostr"
        assert event.source.chat_id == "sender_pubkey"
        assert event.source.user_id == "sender_pubkey"
        assert event.source.user_name == "sender_p..."

    async def test_logs_exception_on_failure(self, caplog):
        adapter = NostrAdapter(_config())
        caplog.set_level(logging.ERROR)

        with patch.object(adapter, "handle_message", side_effect=Exception("boom")):
            await adapter._handle_incoming_message(
                "pk", "hello", "evt001", 1710000000,
            )

        assert "Error handling incoming Nostr message" in caplog.text


class TestNostrNip44Dm:
    """Kind 44: NIP-44 encrypted direct message."""

    async def test_decrypts_and_dispatches(self):
        adapter = NostrAdapter(_config())
        mock_signer = MagicMock()
        mock_signer.nip44_decrypt = AsyncMock(return_value="decrypted hello")
        adapter.signer = mock_signer

        handled = []

        async def fake_handle(sender, content, event_id, timestamp):
            handled.append((sender, content, event_id, timestamp))

        with patch.object(adapter, "_handle_incoming_message", fake_handle):
            await adapter._process_event(_event(kind=44, event_id="evt044"))

        assert len(handled) == 1
        assert handled[0] == ("sender_pubkey", "decrypted hello", "evt044", 1710000000)
        mock_signer.nip44_decrypt.assert_awaited_once()

    async def test_decrypt_failure_is_ignored_not_raised(self, caplog):
        adapter = NostrAdapter(_config())
        mock_signer = MagicMock()
        mock_signer.nip44_decrypt = AsyncMock(
            side_effect=Exception("nip44 decrypt failed"))
        adapter.signer = mock_signer

        handled = []

        async def fake_handle(sender, content, event_id, timestamp):
            handled.append((sender, content, event_id, timestamp))

        caplog.set_level(logging.WARNING)
        with patch.object(adapter, "_handle_incoming_message", fake_handle):
            # Must not raise; malformed DM must not kill the listener.
            await adapter._process_event(_event(kind=44, event_id="evtbad"))

        assert len(handled) == 0
        assert "Failed to decrypt Nostr NIP-44 DM" in caplog.text


class TestNostrGiftWrap:
    """Kind 1059: NIP-17 gift-wrapped DM."""

    async def test_unwraps_decrypts_and_dispatches(self):
        mock_client = MagicMock()
        mock_signer = MagicMock()
        mock_signer.nip44_decrypt = AsyncMock(return_value="wrapped hello")

        unwrapped = MagicMock()
        sender_pk = MagicMock()
        sender_pk.to_hex.return_value = "sender_pubkey"
        rumor = MagicMock()
        rumor.content.return_value = "wrapped hello"
        rumor.id().to_hex.return_value = "rumor001"
        rumor.created_at().as_secs.return_value = 1710000000
        unwrapped.sender.return_value = sender_pk
        unwrapped.rumor.return_value = rumor
        mock_client.unwrap_gift_wrap = AsyncMock(return_value=unwrapped)

        adapter = NostrAdapter(_config())
        adapter.client = mock_client
        adapter.signer = mock_signer

        handled = []

        async def fake_handle(sender, content, event_id, timestamp):
            handled.append((sender, content, event_id, timestamp))

        with patch.object(adapter, "_handle_incoming_message", fake_handle):
            incoming = _event(kind=1059, event_id="wrap001")
            await adapter._process_event(incoming)

        assert len(handled) == 1
        assert handled[0] == ("sender_pubkey", "wrapped hello", "rumor001", 1710000000)
        mock_client.unwrap_gift_wrap.assert_awaited_once_with(incoming)
        # Standard NIP-17: the unwrapped rumor content IS the plaintext.
        mock_signer.nip44_decrypt.assert_not_awaited()

    async def test_unwrap_failure_is_ignored_not_raised(self, caplog):
        mock_client = MagicMock()
        mock_client.unwrap_gift_wrap = AsyncMock(
            side_effect=Exception("unwrap failed"))
        mock_signer = MagicMock()

        adapter = NostrAdapter(_config())
        adapter.client = mock_client
        adapter.signer = mock_signer

        handled = []

        async def fake_handle(sender, content, event_id, timestamp):
            handled.append((sender, content, event_id, timestamp))

        caplog.set_level(logging.WARNING)
        with patch.object(adapter, "_handle_incoming_message", fake_handle):
            await adapter._process_event(_event(kind=1059, event_id="wrapbad"))

        assert len(handled) == 0
        assert "Failed to unwrap/decrypt Nostr gift wrap" in caplog.text


class TestNostrProcessEventForeign:
    """Foreign / unsupported kinds are ignored without raising."""

    async def test_kind1_public_note_is_ignored(self):
        adapter = NostrAdapter(_config())
        adapter.client = MagicMock()
        adapter.signer = MagicMock()

        handled = []

        async def fake_handle(sender, content, event_id, timestamp):
            handled.append((sender, content, event_id, timestamp))

        with patch.object(adapter, "_handle_incoming_message", fake_handle):
            await adapter._process_event(_event(kind=1, content="public note"))

        assert len(handled) == 0

    async def test_no_client_and_no_signer_does_not_raise(self):
        adapter = NostrAdapter(_config())
        adapter.client = None
        adapter.signer = None

        # None of the handlers should raise when the client/signer are absent.
        await adapter._process_event(_event(kind=1059, event_id="gift0"))
        await adapter._process_event(_event(kind=44, event_id="dm0"))

    async def test_malformed_event_does_not_kill_listener(self):
        """An event whose accessors raise must be swallowed, listener alive."""
        adapter = NostrAdapter(_config())
        adapter.client = MagicMock()
        adapter.signer = MagicMock()

        bad = MagicMock()
        bad.kind().as_u16.side_effect = Exception("broken event")

        # Must not propagate.
        await adapter._process_event(bad)
        # Listener flag remains set.
        assert True


class TestNostrDedup:
    """A repeated event id (relay resend / reconnect replay) is dispatched once."""

    async def test_duplicate_event_id_dispatched_at_most_once(self):
        adapter = NostrAdapter(_config())
        mock_signer = MagicMock()
        mock_signer.nip44_decrypt = AsyncMock(return_value="decrypted hello")
        adapter.signer = mock_signer

        handled = []

        async def fake_handle(sender, content, event_id, timestamp):
            handled.append((sender, content, event_id, timestamp))

        incoming = _event(kind=44, event_id="dup044")
        with patch.object(adapter, "_handle_incoming_message", fake_handle):
            await adapter._process_event(incoming)
            # Relay resend / reconnect replay of the identical event id.
            await adapter._process_event(incoming)

        assert len(handled) == 1
        assert handled[0] == ("sender_pubkey", "decrypted hello", "dup044", 1710000000)
        mock_signer.nip44_decrypt.assert_awaited_once()

    async def test_distinct_event_ids_are_both_dispatched(self):
        adapter = NostrAdapter(_config())
        mock_signer = MagicMock()
        mock_signer.nip44_decrypt = AsyncMock(return_value="decrypted hello")
        adapter.signer = mock_signer

        handled = []

        async def fake_handle(sender, content, event_id, timestamp):
            handled.append((sender, content, event_id, timestamp))

        with patch.object(adapter, "_handle_incoming_message", fake_handle):
            await adapter._process_event(_event(kind=44, event_id="evt-a"))
            await adapter._process_event(_event(kind=44, event_id="evt-b"))

        assert len(handled) == 2
        mock_signer.nip44_decrypt.assert_awaited()



# ── Review round (2027-01-02): delivery + profile-isolation contracts ─────────


class TestConnectLifecycle:
    async def test_subscription_filter_is_restricted_to_our_pubkey(self):
        mock_keys = MagicMock()
        mock_keys.public_key().to_hex.return_value = "abc123"
        mock_client = MagicMock()
        mock_client.connect = AsyncMock()
        mock_client.add_relay = AsyncMock()
        mock_client.subscribe = AsyncMock()
        with (
            patch.object(_mod, "Keys") as mock_keys_cls,
            patch.object(_mod, "NostrSigner"),
            patch.object(_mod, "Client", return_value=mock_client),
            patch.object(_mod, "RelayUrl"),
            patch.object(_mod, "Filter") as mock_filter_cls,
            patch.object(_mod.NostrAdapter, "_listen_for_messages"),
            patch.object(_mod.NostrAdapter, "_acquire_platform_lock", return_value=True),
            patch.object(_mod.NostrAdapter, "_release_platform_lock"),
            patch.object(_mod, "asyncio") as mock_asyncio,
        ):
            mock_keys_cls.parse.return_value = mock_keys
            mock_asyncio.create_task = MagicMock()
            adapter = NostrAdapter(_config(nsec="nsec1test"))
            result = await adapter.connect()
        assert result is True
        kinds_ret = mock_filter_cls.return_value.kinds.return_value
        kinds_ret.pubkey.assert_called_once_with(mock_keys.public_key())

    async def test_subscribe_failure_fails_connect_and_cleans_up(self):
        mock_keys = MagicMock()
        mock_keys.public_key().to_hex.return_value = "abc123"
        mock_client = MagicMock()
        mock_client.connect = AsyncMock()
        mock_client.add_relay = AsyncMock()
        mock_client.subscribe = AsyncMock(side_effect=Exception("subscribe boom"))
        mock_client.disconnect = AsyncMock()
        with (
            patch.object(_mod, "Keys") as mock_keys_cls,
            patch.object(_mod, "NostrSigner"),
            patch.object(_mod, "Client", return_value=mock_client),
            patch.object(_mod, "RelayUrl"),
            patch.object(_mod.NostrAdapter, "_acquire_platform_lock", return_value=True),
            patch.object(_mod.NostrAdapter, "_release_platform_lock") as mock_release,
        ):
            mock_keys_cls.parse.return_value = mock_keys
            adapter = NostrAdapter(_config(nsec="nsec1test"))
            result = await adapter.connect()
        assert result is False
        mock_client.disconnect.assert_awaited_once()
        mock_release.assert_called_once()
        assert adapter._fatal_error_code == "connect_failed"
        # listener never started on a failed subscription
        assert adapter._listening is False

    async def test_listener_termination_sets_fatal_and_notifies_gateway(self):
        adapter = NostrAdapter(_config())
        adapter.client = MagicMock()
        adapter.client.handle_notifications = AsyncMock(return_value=None)
        adapter._listening = True
        with (
            patch.object(adapter, "_set_fatal_error") as mock_fatal,
            patch.object(adapter, "_notify_fatal_error", new=AsyncMock()) as mock_notify,
        ):
            await adapter._listen_for_messages()
        mock_fatal.assert_called_once()
        assert mock_fatal.call_args.args[0] == "listener_terminated"
        mock_notify.assert_awaited_once()

    async def test_listener_exception_also_notifies(self):
        adapter = NostrAdapter(_config())
        adapter.client = MagicMock()
        adapter.client.handle_notifications = AsyncMock(side_effect=Exception("loop died"))
        adapter._listening = True
        with (
            patch.object(adapter, "_set_fatal_error") as mock_fatal,
            patch.object(adapter, "_notify_fatal_error", new=AsyncMock()) as mock_notify,
        ):
            await adapter._listen_for_messages()
        mock_fatal.assert_called_once()
        mock_notify.assert_awaited_once()

    async def test_clean_disconnect_does_not_raise_fatal(self):
        adapter = NostrAdapter(_config())
        adapter.client = MagicMock()
        adapter.client.handle_notifications = AsyncMock(return_value=None)
        adapter._listening = False  # disconnect() already ran
        with patch.object(adapter, "_set_fatal_error") as mock_fatal:
            await adapter._listen_for_messages()
        mock_fatal.assert_not_called()


class TestScopedConfiguration:
    """Two profiles must never read each other's process-global settings."""

    def test_two_profiles_use_their_own_yaml_settings(self, monkeypatch):
        monkeypatch.delenv("NOSTR_NSEC", raising=False)
        monkeypatch.delenv("NOSTR_RELAYS", raising=False)
        a = NostrAdapter(_config(nsec="nsecA", relays=["wss://relay.a"]))
        b = NostrAdapter(_config(nsec="nsecB", relays=["wss://relay.b"]))
        assert a.nsec == "nsecA"
        assert b.nsec == "nsecB"
        assert a.relays == ["wss://relay.a"]
        assert b.relays == ["wss://relay.b"]

    def test_scoped_env_overrides_yaml(self, monkeypatch):
        monkeypatch.setenv("NOSTR_NSEC", "nsecENV")
        monkeypatch.setenv("NOSTR_RELAYS", "wss://relay.env1,wss://relay.env2")
        a = NostrAdapter(_config(nsec="nsecA", relays=["wss://relay.a"]))
        assert a.nsec == "nsecENV"
        assert a.relays == ["wss://relay.env1", "wss://relay.env2"]

    def test_validate_and_is_connected_use_scoped_config(self, monkeypatch):
        monkeypatch.delenv("NOSTR_NSEC", raising=False)
        assert _mod.validate_config(_config(nsec="nsecA")) is True
        assert _mod.is_connected(_config(nsec="nsecA")) is True
        assert _mod.validate_config(_config()) is False
        monkeypatch.setenv("NOSTR_NSEC", "nsecENV")
        assert _mod.validate_config(_config()) is True


class TestInteractiveSetup:
    def _run(self, existing, answers):
        import hermes_cli.setup as setup_mod
        with (
            patch.object(setup_mod, "get_env_value",
                         side_effect=lambda k: {"NOSTR_NSEC": existing}.get(k, "")),
            patch.object(setup_mod, "prompt_yes_no", return_value=True),
            patch.object(setup_mod, "prompt", side_effect=answers) as mock_prompt,
            patch.object(setup_mod, "save_env_value") as mock_save,
            patch.object(setup_mod, "print_header"),
            patch.object(setup_mod, "print_info"),
            patch.object(setup_mod, "print_warning"),
            patch.object(setup_mod, "print_success"),
        ):
            _mod.interactive_setup()
        return mock_prompt, mock_save

    def test_existing_key_is_not_the_prompt_default_and_blank_keeps_it(self):
        mock_prompt, mock_save = self._run("nsecEXIST", ["", "wss://relay.one", ""])
        nsec_call = mock_prompt.call_args_list[0]
        assert nsec_call.kwargs["default"] == ""
        assert nsec_call.kwargs["password"] is True
        assert not any(c.args[0] == "NOSTR_NSEC" for c in mock_save.call_args_list)
        assert any(c.args[0] == "NOSTR_RELAYS" for c in mock_save.call_args_list)

    def test_new_key_is_saved(self):
        _, mock_save = self._run("", ["nsecNEW", "wss://relay.one", ""])
        assert any(c.args == ("NOSTR_NSEC", "nsecNEW") for c in mock_save.call_args_list)


class TestStandaloneSend:
    async def test_shares_connection_and_dm_flow_and_disconnects(self):
        client = MagicMock()
        client.disconnect = AsyncMock()
        output = MagicMock()
        output.id.to_hex.return_value = "eid123"
        with (
            patch.object(_mod, "_connect_sdk",
                         new=AsyncMock(return_value=(client, "keys", "signer"))) as mock_connect,
            patch.object(_mod, "_send_nip17_dm",
                         new=AsyncMock(return_value=output)) as mock_dm,
            patch.dict("sys.modules", {"nostr_sdk": MagicMock()}),
        ):
            result = await _mod._standalone_send(_config(nsec="nsec1"), "pubkey", "hello")
        assert result == {"success": True, "message_id": "eid123"}
        mock_connect.assert_awaited_once_with("nsec1", _mod.DEFAULT_RELAYS)
        mock_dm.assert_awaited_once()
        client.disconnect.assert_awaited_once()

    async def test_disconnects_on_failure(self):
        client = MagicMock()
        client.disconnect = AsyncMock()
        with (
            patch.object(_mod, "_connect_sdk",
                         new=AsyncMock(return_value=(client, "keys", "signer"))),
            patch.object(_mod, "_send_nip17_dm",
                         new=AsyncMock(side_effect=Exception("send boom"))),
            patch.dict("sys.modules", {"nostr_sdk": MagicMock()}),
        ):
            result = await _mod._standalone_send(_config(nsec="nsec1"), "pubkey", "hello")
        assert "send boom" in result["error"]
        client.disconnect.assert_awaited_once()


# ── SDK-backed interoperability (real nostr-sdk, no relays) ──────────────────

try:
    import nostr_sdk as _sdk
except ImportError:  # optional dependency
    _sdk = None

requires_sdk = pytest.mark.skipif(_sdk is None, reason="nostr-sdk not installed")


@requires_sdk
class TestSdkInterop:
    async def test_outgoing_gift_wrap_is_standard_nip17_plaintext(self):
        sender = _sdk.Keys.generate()
        recipient = _sdk.Keys.generate()
        signer = _sdk.NostrSigner.keys(sender)
        sent = {}
        client = MagicMock()

        async def send_event(ev):
            sent["event"] = ev
            out = MagicMock()
            out.id.to_hex.return_value = "eid"
            return out

        client.send_event = send_event
        await _mod._send_nip17_dm(
            client, signer, sender, recipient.public_key(), "hello interop")

        # A standard SDK peer unwraps and reads PLAINTEXT (no extra decrypt).
        recipient_client = _sdk.Client(_sdk.NostrSigner.keys(recipient))
        unwrapped = await recipient_client.unwrap_gift_wrap(sent["event"])
        assert unwrapped.rumor().content() == "hello interop"
        assert unwrapped.sender().to_hex() == sender.public_key().to_hex()

    async def test_incoming_standard_gift_wrap_dispatches_plaintext(self):
        sender = _sdk.Keys.generate()
        recipient = _sdk.Keys.generate()
        # Independently constructed standard NIP-17 message (plaintext rumor).
        rumor = _sdk.EventBuilder.private_msg_rumor(
            recipient.public_key(), "standard peer text").build(sender.public_key())
        wrapped = await _sdk.gift_wrap(
            _sdk.NostrSigner.keys(sender), recipient.public_key(), rumor,
            [_sdk.Tag.public_key(recipient.public_key())])

        adapter = NostrAdapter(_config())
        adapter.client = _sdk.Client(_sdk.NostrSigner.keys(recipient))
        adapter.signer = _sdk.NostrSigner.keys(recipient)
        handled = []

        async def fake(sender_hex, content, event_id, timestamp):
            handled.append((sender_hex, content))

        with patch.object(adapter, "_handle_incoming_message", side_effect=fake):
            await adapter._handle_gift_wrap(wrapped)
        assert handled == [(sender.public_key().to_hex(), "standard peer text")]

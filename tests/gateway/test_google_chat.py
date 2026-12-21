"""
Tests for Google Chat platform adapter.

Covers: platform registration, env config loading, adapter init, connect
validation, Pub/Sub callback routing (message / membership / card / error),
outbound send with typing patch-in-place and chunking, attachment send paths,
SSRF guard on attachment download, supervisor reconnect, and authorization
(including the user_id_alt email match for GOOGLE_CHAT_ALLOWED_USERS).

Note: the Google libraries may not be installed in the test environment.
We shim the imports at module load so collection doesn't fail.
"""

import asyncio
import contextlib
import html
import json
import os
import sys
import types
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent.i18n import t

from gateway.config import Platform, PlatformConfig, load_gateway_config

# Platform uses _missing_() for dynamic members, so "google_chat" is
# resolvable via Platform("google_chat") even without a static
# GOOGLE_CHAT attribute on the enum class.
_GC = Platform("google_chat")


# ---------------------------------------------------------------------------
# Mock the google-* packages if they are not installed
# ---------------------------------------------------------------------------

class _FakeHttpError(Exception):
    """Stand-in for googleapiclient.errors.HttpError with .resp.status."""

    def __init__(self, status=500, content=b"", reason=""):
        self.resp = MagicMock()
        self.resp.status = status
        self.content = content
        self.reason = reason
        super().__init__(f"HTTP {status}: {reason or 'error'}")


def _ensure_google_mocks():
    """Install mock google-* modules so GoogleChatAdapter can be imported."""
    if "google.cloud.pubsub_v1" in sys.modules and hasattr(
        sys.modules["google.cloud.pubsub_v1"], "__file__"
    ):
        return  # Real libraries installed, use them.

    # --- google.cloud.pubsub_v1 ---
    google = MagicMock()
    google_cloud = MagicMock()
    pubsub_v1 = MagicMock()
    pubsub_v1.SubscriberClient = MagicMock
    pubsub_v1.types.FlowControl = MagicMock

    # --- google.api_core.exceptions ---
    gax = MagicMock()
    gax.NotFound = type("NotFound", (Exception,), {})
    gax.PermissionDenied = type("PermissionDenied", (Exception,), {})
    gax.Unauthenticated = type("Unauthenticated", (Exception,), {})

    # --- google.oauth2.service_account ---
    oauth2 = MagicMock()
    oauth2.Credentials.from_service_account_info = MagicMock(return_value=MagicMock())
    oauth2.Credentials.from_service_account_file = MagicMock(return_value=MagicMock())

    # --- google_auth_httplib2 + httplib2 ---
    httplib2 = MagicMock()
    httplib2.Http = MagicMock()
    google_auth_httplib2 = MagicMock()
    google_auth_httplib2.AuthorizedHttp = MagicMock()

    # --- googleapiclient ---
    gapi = MagicMock()
    gapi_discovery = MagicMock()
    gapi_discovery.build = MagicMock()
    gapi_errors = MagicMock()
    gapi_errors.HttpError = _FakeHttpError
    gapi_http = MagicMock()
    gapi_http.MediaFileUpload = MagicMock

    modules = {
        "google": google,
        "google.cloud": google_cloud,
        "google.cloud.pubsub_v1": pubsub_v1,
        "google.api_core": MagicMock(exceptions=gax),
        "google.api_core.exceptions": gax,
        "google.oauth2": MagicMock(service_account=oauth2),
        "google.oauth2.service_account": oauth2,
        "google_auth_httplib2": google_auth_httplib2,
        "httplib2": httplib2,
        "googleapiclient": gapi,
        "googleapiclient.discovery": gapi_discovery,
        "googleapiclient.errors": gapi_errors,
        "googleapiclient.http": gapi_http,
    }
    for name, mod in modules.items():
        sys.modules.setdefault(name, mod)


_ensure_google_mocks()


# Patch the availability flag before importing, so the adapter doesn't bail
# out at the "missing deps" gate during construction.
#
# Note on imports: Teams' test suite uses
# ``tests.gateway._plugin_adapter_loader.load_plugin_adapter`` to load
# its adapter under a unique ``plugin_adapter_<name>`` module name. That
# helper assumes the plugin is a single ``adapter.py`` file with no
# companion modules — it does not set ``__package__`` on the loaded
# module, so any relative import (e.g. our adapter's ``from .oauth import``)
# raises ``ImportError: attempted relative import with no known parent
# package``.
#
# Our google_chat plugin has a companion ``oauth.py`` module (the
# OAuth helper for native attachment delivery), so we need a real package
# context. The fully-qualified package import below resolves correctly
# because ``plugins/__init__.py`` and ``plugins/platforms/__init__.py``
# exist as regular packages on disk. The conftest anti-pattern guard
# (which targets bare ``import adapter`` / ``from adapter import …`` and
# ``sys.path.insert`` into ``plugins/platforms/``) does not flag this
# fully-qualified form.
import plugins.platforms.google_chat.adapter as _gc_mod

_gc_mod.GOOGLE_CHAT_AVAILABLE = True

from gateway.platforms.event import MessageEvent, MessageType, ProcessingOutcome
from gateway.session_envelope import restore_native, snapshot_native
from plugins.platforms.google_chat.adapter import (
    GoogleChatAdapter,
    _is_google_owned_host,
    _mime_for_message_type,
    _redact_sensitive,
)


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


def _base_config(**extra):
    cfg = PlatformConfig(enabled=True)
    cfg.extra.update({
        "project_id": "test-project",
        "subscription_name": "projects/test-project/subscriptions/test-sub",
        "service_account_json": "/tmp/fake-sa.json",
    })
    cfg.extra.update(extra)
    return cfg


@pytest.fixture()
def adapter(tmp_path):
    """Build an adapter with its loop captured and Chat client mocked.

    Redirects the persistent thread-count store to a tmp file so tests
    don't pollute (or read state from) the developer's real
    ~/.hermes/google_chat_thread_counts.json.
    """
    from plugins.platforms.google_chat.adapter import _ThreadCountStore
    a = GoogleChatAdapter(_base_config())
    a._loop = asyncio.get_event_loop_policy().new_event_loop()
    a._chat_api = MagicMock()
    a._subscriber = MagicMock()
    a._credentials = MagicMock()
    a._project_id = "test-project"
    a._subscription_path = "projects/test-project/subscriptions/test-sub"
    a._new_authed_http = MagicMock(return_value=MagicMock())
    a.handle_message = AsyncMock()
    # Replace the production store (which would write to ~/.hermes/...)
    # with a tmp-path one so tests can roundtrip without side effects.
    a._thread_count_store = _ThreadCountStore(
        tmp_path / "google_chat_thread_counts.json"
    )
    yield a
    try:
        a._loop.close()
    except Exception:
        pass


def _make_pubsub_message(data: dict, *, attributes=None):
    """Build a Mock Pub/Sub Message with ack/nack trackers."""
    msg = MagicMock()
    msg.data = json.dumps(data).encode("utf-8")
    msg.attributes = attributes or {}
    msg.ack = MagicMock()
    msg.nack = MagicMock()
    return msg


def _make_chat_envelope(text="hello", sender_email="u@example.com", sender_type="HUMAN",
                       msg_name=None, thread_name=None, attachments=None,
                       slash_command=None):
    """Build a realistic Google Chat CloudEvents-style envelope body."""
    msg = {
        "name": msg_name or "spaces/S/messages/M.M",
        "sender": {
            "name": "users/12345",
            "email": sender_email,
            "displayName": "User Name",
            "type": sender_type,
        },
        "text": text,
        "argumentText": text,
        "thread": {"name": thread_name or "spaces/S/threads/T"},
        "space": {"name": "spaces/S", "spaceType": "DIRECT_MESSAGE"},
    }
    if attachments is not None:
        msg["attachment"] = attachments
    if slash_command is not None:
        msg["slashCommand"] = slash_command

    return {
        "chat": {
            "messagePayload": {
                "space": msg["space"],
                "message": msg,
            }
        }
    }


# ===========================================================================
# Platform registration + requirements
# ===========================================================================




# ===========================================================================
# Env-var config loading
# ===========================================================================


class TestEnvConfigLoading:
    _ENV_VARS = (
        "GOOGLE_CHAT_PROJECT_ID",
        "GOOGLE_CLOUD_PROJECT",
        "GOOGLE_CHAT_SUBSCRIPTION_NAME",
        "GOOGLE_CHAT_SUBSCRIPTION",
        "GOOGLE_CHAT_HTTP_EVENTS_URL",
        "GOOGLE_CHAT_HTTP_EVENTS_AUDIENCE",
        "GOOGLE_CHAT_HTTP_EVENTS_SERVICE_ACCOUNT_EMAIL",
        "GOOGLE_CHAT_SERVICE_ACCOUNT_JSON",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "GOOGLE_CHAT_HOME_CHANNEL",
        "GOOGLE_CHAT_HOME_CHANNEL_NAME",
    )

    def _clean_env(self, monkeypatch):
        for v in self._ENV_VARS:
            monkeypatch.delenv(v, raising=False)


    def test_missing_subscription_does_not_enable(self, monkeypatch):
        self._clean_env(monkeypatch)
        monkeypatch.setenv("GOOGLE_CHAT_PROJECT_ID", "p")
        # No subscription.
        cfg = load_gateway_config()
        assert _GC not in cfg.platforms

    def test_multiplex_scoped_profile_never_borrows_process_env(
        self, monkeypatch, tmp_path
    ):
        """Under multiplex a scoped profile sees ONLY its own Google Chat
        settings, and the ADC branch fails closed instead of authenticating
        as the default profile's service account (#73439)."""
        from agent.secret_scope import (
            build_profile_secret_scope,
            set_multiplex_active,
            set_secret_scope,
        )

        self._clean_env(monkeypatch)
        monkeypatch.setenv("GOOGLE_CHAT_PROJECT_ID", "default-proj")
        monkeypatch.setenv("GOOGLE_CHAT_SUBSCRIPTION_NAME", "default-sub")
        monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "/secrets/default.json")
        monkeypatch.setenv("GOOGLE_CHAT_BOOTSTRAP_SPACES", "spaces/DEFAULT")
        profile_home = tmp_path / "beta"
        profile_home.mkdir()
        (profile_home / ".env").write_text(
            "GOOGLE_CHAT_PROJECT_ID=beta-proj\nGOOGLE_CHAT_SUBSCRIPTION_NAME=beta-sub\n"
        )
        set_multiplex_active(True)
        token = set_secret_scope(build_profile_secret_scope(profile_home))
        try:
            seed = _gc_mod._env_enablement() or {}
            beta = GoogleChatAdapter(
                PlatformConfig(enabled=True, extra={"project_id": "beta-proj", "subscription_name": "beta-sub"})
            )
            with pytest.raises(ValueError, match="ADC skipped"):
                beta._load_sa_credentials()
        finally:
            from agent.secret_scope import reset_secret_scope

            reset_secret_scope(token)
            set_multiplex_active(False)
        assert seed["project_id"] == "beta-proj"
        assert "service_account_json" not in seed
        assert beta._bootstrap_spaces == ""

    def test_multiplex_default_profile_constructs_unscoped(self, monkeypatch):
        """The default profile's adapter is built OUTSIDE any scope while
        multiplex is active (gateway startup/reconnect); it must keep reading
        its own process env instead of raising UnscopedSecretError."""
        from agent.secret_scope import set_multiplex_active

        self._clean_env(monkeypatch)
        monkeypatch.setenv("GOOGLE_CHAT_BOOTSTRAP_SPACES", "spaces/DEFAULT")
        set_multiplex_active(True)
        try:
            default = GoogleChatAdapter(_base_config())
        finally:
            set_multiplex_active(False)
        assert default._bootstrap_spaces == "spaces/DEFAULT"


# ===========================================================================
# Pure helpers
# ===========================================================================


class TestHelpers:
    def test_mime_image_maps_to_photo(self):
        assert _mime_for_message_type("image/png") == MessageType.PHOTO

    def test_mime_audio_maps_to_audio(self):
        assert _mime_for_message_type("audio/ogg") == MessageType.AUDIO


class TestRedactSensitive:
    def test_redacts_subscription_path(self):
        out = _redact_sensitive("error on projects/proj-a/subscriptions/sub-b please")
        assert "proj-a" not in out
        assert "sub-b" not in out
        assert "please" in out  # surrounding text preserved

    def test_redacts_topic_path(self):
        out = _redact_sensitive("publisher on projects/p/topics/t")
        assert "projects/p/topics/t" not in out
        assert "<redacted>" in out

    def test_redacts_service_account_email(self):
        out = _redact_sensitive("bot@my-project-123.iam.gserviceaccount.com is the principal")
        assert "bot" not in out
        assert "my-project-123" not in out
        assert "principal" in out


class TestGoogleOwnedHost:
    @pytest.mark.parametrize("url", [
        "https://chat.googleapis.com/v1/x",
        "https://www.googleapis.com/upload/chat/v1/x",
        "https://drive.google.com/file/d/abc",
        "https://lh3.googleusercontent.com/photo.jpg",
    ])
    def test_accepts_google_hosts(self, url):
        assert _is_google_owned_host(url) is True


# ===========================================================================
# Config validation (inside connect())
# ===========================================================================


class TestValidateConfig:

    def test_missing_subscription_raises(self):
        cfg = PlatformConfig(enabled=True)
        cfg.extra["project_id"] = "p"
        a = GoogleChatAdapter(cfg)
        with pytest.raises(ValueError, match="SUBSCRIPTION"):
            a._validate_config()


    def test_subscription_project_mismatch_rejected(self):
        cfg = _base_config(
            subscription_name="projects/other-proj/subscriptions/s",
            project_id="my-proj",
        )
        a = GoogleChatAdapter(cfg)
        with pytest.raises(ValueError, match="does not match"):
            a._validate_config()


class TestHttpEventIngress:
    def test_cached_google_auth_request_reuses_successful_get_response(self, monkeypatch):
        now = [100.0]
        calls = []

        class Response:
            status = 200

        response = Response()

        def raw_request(**kwargs):
            calls.append(kwargs)
            return response

        monkeypatch.setattr(_gc_mod.time, "monotonic", lambda: now[0])
        request = _gc_mod._CachedGoogleAuthRequest(raw_request, ttl_seconds=300)

        assert request("https://www.googleapis.com/oauth2/v1/certs") is response
        assert request("https://www.googleapis.com/oauth2/v1/certs") is response
        assert len(calls) == 1

        now[0] += 301
        assert request("https://www.googleapis.com/oauth2/v1/certs") is response
        assert len(calls) == 2


    def test_verify_google_id_token_uses_cached_request_and_configured_audience(self, monkeypatch):
        request = object()
        captured = {}

        monkeypatch.setattr(_gc_mod, "_get_google_id_token_request", lambda: request)

        class FakeIdToken:
            @staticmethod
            def verify_oauth2_token(token, req, audience):
                captured.update(token=token, request=req, audience=audience)
                return {"email": "bot@example.test"}

        monkeypatch.setitem(sys.modules, "google.oauth2.id_token", FakeIdToken)
        monkeypatch.setattr(sys.modules["google.oauth2"], "id_token", FakeIdToken, raising=False)

        assert _gc_mod._verify_google_id_token("signed-token", "https://callback.example/events") == {
            "email": "bot@example.test"
        }
        assert captured == {
            "token": "signed-token",
            "request": request,
            "audience": "https://callback.example/events",
        }


    @pytest.mark.asyncio
    async def test_dispatch_http_event_routes_message_payload(self, adapter):
        envelope = _make_chat_envelope(text="hello from http")

        result = await adapter.dispatch_http_event(envelope)

        assert result == {}
        adapter.handle_message.assert_awaited_once()
        event = adapter.handle_message.await_args.args[0]
        assert event.text == "hello from http"
        assert event.source.chat_id == "spaces/S"


class TestConnectModes:
    @pytest.mark.asyncio
    async def test_connect_http_mode_skips_pubsub_subscriber(self, tmp_path, monkeypatch):
        cfg = PlatformConfig(enabled=True)
        cfg.extra.update({
            "http_events_url": "https://example.test/google-chat/events",
            "service_account_json": "{}",
        })
        a = GoogleChatAdapter(cfg)
        a._thread_count_store._path = tmp_path / "google_chat_thread_counts.json"
        monkeypatch.setattr(_gc_mod, "_load_google_modules", lambda: True)
        monkeypatch.setattr(a, "_load_sa_credentials", MagicMock(return_value=MagicMock()))
        monkeypatch.setattr(_gc_mod, "build_service", MagicMock(return_value=MagicMock()))
        subscriber_client = MagicMock()
        monkeypatch.setattr(_gc_mod, "pubsub_v1", MagicMock(SubscriberClient=subscriber_client))
        a._resolve_bot_user_id = AsyncMock(return_value=None)

        assert await a.connect() is True
        subscriber_client.assert_not_called()
        assert a._subscription_path is None
        assert a._supervisor_task is None
        assert a.is_connected is True
        await a.disconnect()


# ===========================================================================
# _chunk_text
# ===========================================================================




# ===========================================================================
# _on_pubsub_message — event routing
# ===========================================================================


class TestOnPubsubMessage:
    """Pub/Sub callback routing. The callback runs in a thread and dispatches
    to the asyncio loop; here we assert ack/nack behaviour and that
    handle_message is scheduled only for MESSAGE events."""

    def test_shutting_down_nacks(self, adapter):
        adapter._shutting_down = True
        msg = _make_pubsub_message({"whatever": 1})
        adapter._on_pubsub_message(msg)
        msg.nack.assert_called_once()
        msg.ack.assert_not_called()


    def test_membership_created_caches_bot_user_id(self, adapter, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        adapter._bot_user_id = None
        envelope = {
            "chat": {
                "membershipPayload": {
                    "space": {"name": "spaces/S"},
                    "membership": {"member": {"name": "users/BOT_ID", "type": "BOT"}},
                }
            }
        }
        msg = _make_pubsub_message(
            envelope,
            attributes={"ce-type": "google.workspace.chat.membership.v1.created"},
        )
        adapter._on_pubsub_message(msg)
        assert adapter._bot_user_id == "users/BOT_ID"
        msg.ack.assert_called_once()


    def test_relay_flat_bot_sender_is_filtered_end_to_end(self, adapter):
        """Format 3 end-to-end: a relay envelope declaring sender_type=BOT
        flows through ``_extract_message_payload`` → ``_on_pubsub_message``
        and is dropped by the BOT self-filter without dispatch. This is
        the actual security contract (the unit tests on
        ``_extract_message_payload`` only assert the intermediate dict
        shape; this test asserts the dispatch is suppressed).
        """
        envelope = {
            "event_type": "MESSAGE",
            "sender_email": "bot@bots.example.com",
            "sender_display_name": "HermesBot",
            "sender_type": "BOT",
            "text": "reply from bot",
            "space_name": "spaces/RELAY",
            "message_name": "spaces/RELAY/messages/M.M",
        }
        msg = _make_pubsub_message(envelope)
        with patch.object(adapter, "_submit_on_loop") as submit:
            adapter._on_pubsub_message(msg)
            submit.assert_not_called()
        msg.ack.assert_called_once()


    def test_callback_exception_does_not_escape(self, adapter):
        env = _make_chat_envelope(text="hola")
        msg = _make_pubsub_message(env)
        with patch.object(
            adapter, "_submit_on_loop", side_effect=RuntimeError("boom")
        ):
            # Must not re-raise (would trigger Pub/Sub infinite redelivery).
            adapter._on_pubsub_message(msg)
        msg.ack.assert_called_once()


class TestExtractMessagePayload:
    """Three Pub/Sub envelope formats are accepted.

    The Workspace Add-ons format (current default) was already exercised
    by the rest of TestOnPubsubMessage; these tests pin the contract for
    the two alternative formats so the multi-format helper does not
    regress when operators have non-standard Chat app configurations.

    Patterns adapted from PR #14965 by @ArnarValur.
    """

    def test_native_chat_api_format_extracts_msg_and_space(self):
        """Format 2: top-level ``message`` + ``space`` + ``type=MESSAGE``.

        Used by Chat apps configured WITHOUT the Workspace Add-ons
        wrapper — events arrive directly from the Chat API publisher.
        """
        envelope = {
            "type": "MESSAGE",
            "message": {
                "name": "spaces/S/messages/M.M",
                "sender": {
                    "name": "users/12345",
                    "email": "alice@example.com",
                    "displayName": "Alice",
                    "type": "HUMAN",
                },
                "text": "hello",
                "argumentText": "hello",
                "thread": {"name": "spaces/S/threads/T"},
            },
            "space": {"name": "spaces/S", "spaceType": "DIRECT_MESSAGE"},
        }
        result = GoogleChatAdapter._extract_message_payload(envelope, ce_type="")
        assert result is not None
        msg, space, fmt = result
        assert fmt == "native_chat_api"
        assert msg.get("name") == "spaces/S/messages/M.M"
        assert msg.get("sender", {}).get("email") == "alice@example.com"
        assert space.get("name") == "spaces/S"
        assert space.get("spaceType") == "DIRECT_MESSAGE"


    def test_relay_flat_format_synthesizes_chat_api_shape(self):
        """Format 3: flat fields from a custom Cloud Run relay.

        Some self-hosted setups put a relay in front of Pub/Sub to keep
        GCP credentials off the Hermes host. The relay flattens Chat
        events into top-level ``sender_email`` / ``text`` / ``space_name``
        / etc. The helper synthesizes a Chat-API-shaped ``message`` dict
        so downstream code (``_dispatch_message`` →
        ``_build_message_event``) consumes it without branching.
        """
        envelope = {
            "event_type": "MESSAGE",
            "sender_email": "bob@example.com",
            "sender_display_name": "Bob",
            "text": "ping",
            "space_name": "spaces/RELAY",
            "thread_name": "spaces/RELAY/threads/T1",
            "message_name": "spaces/RELAY/messages/M.M",
        }
        result = GoogleChatAdapter._extract_message_payload(envelope)
        assert result is not None
        msg, space, fmt = result
        assert fmt == "relay_flat"
        # Synthesized to look like the canonical Chat API shape so
        # _build_message_event reads it the same way as format 1/2.
        assert msg["text"] == "ping"
        assert msg["argumentText"] == "ping"
        assert msg["sender"]["email"] == "bob@example.com"
        assert msg["sender"]["displayName"] == "Bob"
        assert msg["sender"]["type"] == "HUMAN"
        # Resource name is unknown for relay events; helper synthesizes
        # a deterministic surrogate so dedup keys stay stable across
        # at-least-once redelivery.
        assert msg["sender"]["name"].startswith("users/relay-")
        assert msg["thread"]["name"] == "spaces/RELAY/threads/T1"
        assert msg["name"] == "spaces/RELAY/messages/M.M"
        assert space["name"] == "spaces/RELAY"


# ===========================================================================
# _build_message_event — payload parsing
# ===========================================================================


class TestBuildMessageEvent:
    @pytest.mark.asyncio
    async def test_dm_first_message_in_thread_is_main_flow(self, adapter):
        """Google Chat DMs spawn a fresh thread per top-level user
        message in the input box. The FIRST message in any new thread
        is treated as 'main flow' — thread_id is NOT propagated to the
        source so all top-level messages share one DM session and the
        agent retains continuity. The thread is still cached for
        outbound reply placement."""
        env = _make_chat_envelope(text="hola", thread_name="spaces/S/threads/T1")
        msg = env["chat"]["messagePayload"]["message"]
        event = await adapter._build_message_event(msg, env)
        assert event is not None
        assert event.text == "hola"
        assert event.source.chat_id == "spaces/S"
        # First message in this thread → main-flow → no thread_id on source.
        assert event.source.thread_id is None
        # Identity convention (post-#14965 absorption): the sender's email
        # is the canonical ``user_id``; the Chat resource name moves to
        # ``user_id_alt`` for traceability and Chat-API operations.
        assert event.source.user_id == "u@example.com"
        assert event.source.user_id_alt == "users/12345"
        # Cache MUST be empty for main-flow so outbound bot reply lands
        # at top-level (Chat creates a separate thread for it). If we
        # cached the user's auto-thread name and replied with thread.name
        # set, Chat would show the pair as an expandable thread under
        # the user's message instead of two adjacent top-level cards.
        assert "spaces/S" not in adapter._last_inbound_thread
        # Counter populated for next-time decision (persisted store).
        assert adapter._thread_count_store.get(
            "spaces/S", "spaces/S/threads/T1"
        ) == 1

    @pytest.mark.asyncio
    async def test_dm_second_message_in_same_thread_is_side_thread(self, adapter):
        """If we've SEEN a thread before (count > 0), the user explicitly
        re-engaged it (clicked 'Reply in thread' on a prior message).
        Isolate to its own session so old top-level chatter doesn't
        leak in.

        Without this isolation the bug Ramón reported reappears: he
        opens a new thread, says 'Hola!', asks 'dime los mensajes
        anteriores' and the bot answers with messages from OTHER
        threads — because all DM threads were sharing one session."""
        env1 = _make_chat_envelope(text="primera vez", thread_name="spaces/S/threads/T1")
        msg1 = env1["chat"]["messagePayload"]["message"]
        event1 = await adapter._build_message_event(msg1, env1)
        assert event1.source.thread_id is None  # first time = main flow

        env2 = _make_chat_envelope(text="segunda vez", thread_name="spaces/S/threads/T1")
        msg2 = env2["chat"]["messagePayload"]["message"]
        event2 = await adapter._build_message_event(msg2, env2)
        # Second time same thread = user re-engaged → isolated session.
        assert event2.source.thread_id == "spaces/S/threads/T1"


    @pytest.mark.asyncio
    async def test_group_keeps_thread_id_on_source(self, adapter):
        """In group spaces, threads are real conversational containers —
        keep thread_id on the source from the FIRST message so different
        threads get isolated sessions (Telegram forum / Discord thread
        parity)."""
        env = _make_chat_envelope(text="ping", thread_name="spaces/G/threads/T1")
        env["chat"]["messagePayload"]["space"]["spaceType"] = "SPACE"
        env["chat"]["messagePayload"]["message"]["space"]["spaceType"] = "SPACE"
        msg = env["chat"]["messagePayload"]["message"]
        event = await adapter._build_message_event(msg, env)
        assert event.source.chat_type == "group"
        assert event.source.thread_id == "spaces/G/threads/T1"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("verdict, fetched", [(True, 1), (False, 0), (None, 0)])
    async def test_attachments_are_downloaded_only_for_authorized_senders(self, adapter, verdict, fetched):
        adapter.set_authorization_check(None if verdict is None else (lambda *args, **kwargs: verdict))
        adapter._download_attachment = AsyncMock(return_value=("/tmp/cached.pdf", "application/pdf"))
        env = _make_chat_envelope(text="see attached", attachments=[{"contentName": "x.pdf"}])
        msg = env["chat"]["messagePayload"]["message"]

        event = await adapter._build_message_event(msg, env)

        assert adapter._download_attachment.await_count == fetched
        assert len(event.media_urls) == fetched  # still built so the runner can deny/pair

    @pytest.mark.asyncio
    async def test_attachment_check_carries_the_dispatched_thread(self, adapter):
        """A thread-scoped multiplex route must resolve the same profile for the attachment gate as for
        dispatch, so the check sees the source's thread_id."""
        seen = []
        adapter.set_authorization_check(lambda *args, **kwargs: seen.append(kwargs.get("thread_id")) or True)
        adapter._download_attachment = AsyncMock(return_value=("/tmp/cached.pdf", "application/pdf"))
        env = _make_chat_envelope(text="see attached", thread_name="spaces/G/threads/T1",
                                  attachments=[{"contentName": "x.pdf"}])
        env["chat"]["messagePayload"]["space"]["spaceType"] = "SPACE"
        env["chat"]["messagePayload"]["message"]["space"]["spaceType"] = "SPACE"
        msg = env["chat"]["messagePayload"]["message"]

        event = await adapter._build_message_event(msg, env)

        assert seen == [event.source.thread_id] == ["spaces/G/threads/T1"]


QUOTED = "spaces/S/messages/Q.Q"
OFFER = "I did not restart anything. Tell me if you want the SSH vector check, and I will run it."


def _quote_reply(text="you can run it", quote_text=OFFER, sender="Ziggy", kind="REPLY", name=QUOTED):
    """A message quote-replying another, as ``spaces.messages.list`` returns it."""
    env = _make_chat_envelope(text=text)
    msg = env["chat"]["messagePayload"]["message"]
    q = {"name": name, "lastUpdateTime": "2026-11-25T22:28:10.123456Z", "quoteType": kind}
    if quote_text is not None or sender is not None:
        q["quotedMessageSnapshot"] = {k: v for k, v in (("sender", sender), ("text", quote_text)) if v is not None}
    msg["quotedMessageMetadata"] = q
    return msg, env


class TestQuotedReply:
    """Chat's "Quote in reply" fills the event's reply fields, so the gateway prepends its
    ``[Replying to ...]`` pointer (as for Telegram and Discord replies)."""

    @staticmethod
    def _get(adapter):
        return adapter._chat_api.spaces.return_value.messages.return_value.get

    def _quoted_is(self, adapter, sender_id, display="Ziggy", text=OFFER):
        adapter._bot_user_id = "users/app"
        self._get(adapter).return_value.execute.return_value = {
            "name": QUOTED, "text": text, "sender": {"name": sender_id, "displayName": display}}

    @pytest.mark.asyncio
    async def test_a_quote_of_our_message_fills_the_reply_fields(self, adapter):
        self._quoted_is(adapter, "users/app")
        msg, env = _quote_reply()
        event = await adapter._build_message_event(msg, env)
        assert event.text == "you can run it"
        assert event.reply_to_message_id == QUOTED
        assert event.reply_to_text == OFFER
        assert event.reply_to_author_name == "Ziggy"
        assert event.reply_to_author_id == "users/app"
        assert event.reply_to_is_own_message is True
        self._get(adapter).assert_called_once_with(name=QUOTED)

    @pytest.mark.asyncio
    async def test_a_learned_display_name_needs_no_second_fetch(self, adapter):
        self._quoted_is(adapter, "users/app")
        await adapter._build_message_event(*_quote_reply())
        msg, env = _quote_reply("/approve", quote_text="Something else.", name="spaces/S/messages/R.R")
        event = await adapter._build_message_event(msg, env)
        assert event.reply_to_is_own_message is True
        assert event.reply_to_text == "Something else."
        assert self._get(adapter).call_count == 1

    @pytest.mark.asyncio
    async def test_a_quote_of_someone_elses_message_is_not_ours(self, adapter):
        self._quoted_is(adapter, "users/12345", display="User Name", text="turn the vent off")
        event = await adapter._build_message_event(*_quote_reply("see above", "turn the vent off", "User Name"))
        assert event.reply_to_is_own_message is False
        assert event.reply_to_text == "turn the vent off"

    @pytest.mark.asyncio
    async def test_an_empty_snapshot_is_filled_from_the_message(self, adapter):
        self._quoted_is(adapter, "users/app")
        event = await adapter._build_message_event(*_quote_reply(quote_text="", sender=None))
        assert (event.reply_to_text, event.reply_to_author_name) == (OFFER, "Ziggy")

    @pytest.mark.asyncio
    async def test_a_failed_fetch_keeps_the_snapshot_and_the_message(self, adapter):
        self._get(adapter).return_value.execute.side_effect = RuntimeError("<HttpError 403>")
        event = await adapter._build_message_event(*_quote_reply())
        assert (event.text, event.reply_to_message_id, event.reply_to_text) == ("you can run it", QUOTED, OFFER)
        assert event.reply_to_is_own_message is False

    @pytest.mark.asyncio
    async def test_a_slow_fetch_is_cut_short(self, adapter):
        import threading
        release = threading.Event()  # the fetch hangs until the test lets it go
        self._get(adapter).return_value.execute.side_effect = lambda **_: release.wait(timeout=30)
        adapter._QUOTE_FETCH_TIMEOUT = 0.1
        try:
            event = await asyncio.wait_for(adapter._build_message_event(*_quote_reply()), 5)
        finally:
            release.set()
        assert event.reply_to_text == OFFER
        assert event.reply_to_is_own_message is False

    @pytest.mark.asyncio
    async def test_a_forward_and_no_quote_are_left_alone(self, adapter):
        event = await adapter._build_message_event(*_quote_reply(kind="FORWARD"))
        assert event.reply_to_message_id is None
        env = _make_chat_envelope(text="hello")
        event = await adapter._build_message_event(env["chat"]["messagePayload"]["message"], env)
        assert event.reply_to_message_id is None
        assert event.reply_to_is_own_message is False
        self._get(adapter).assert_not_called()

    @pytest.mark.asyncio
    async def test_malformed_metadata_is_ignored(self, adapter):
        for q in ("spaces/x", {"name": ""}, {"name": "spaces/x"}):
            msg, env = _quote_reply()
            msg["quotedMessageMetadata"] = q
            event = await adapter._build_message_event(msg, env)
            assert event.reply_to_message_id is None
            assert event.text == "you can run it"

    @pytest.mark.asyncio
    async def test_the_gateway_prepends_the_pointer(self, adapter):
        from gateway.run_inbound import GatewayInboundMixin
        self._quoted_is(adapter, "users/app")
        event = await adapter._build_message_event(*_quote_reply())
        text = GatewayInboundMixin._prepend_inbound_reply_context(event, event.source, event.text)
        assert text == f'[Replying to your previous message: "{OFFER}"]\n\nyou can run it'


# ===========================================================================
# send() — text, patch-in-place, chunking, error handling
# ===========================================================================


class TestSend:
    @pytest.mark.asyncio
    async def test_text_send_creates_message(self, adapter):
        adapter._create_message = AsyncMock(
            return_value=type("R", (), {"success": True, "message_id": "m/1",
                                        "error": None})()
        )
        result = await adapter.send("spaces/S", "hola")
        adapter._create_message.assert_called()
        assert result.success is True

    @pytest.mark.asyncio
    async def test_create_message_passes_messageReplyOption_when_thread_set(self, adapter):
        """Critical Google Chat API quirk: when messages.create is called
        with body.thread.name set BUT WITHOUT messageReplyOption query
        param, Google SILENTLY ignores the thread and creates a new
        thread. From official docs: 'Default. Starts a new thread.
        Using this option ignores any thread ID or threadKey that's
        included.'

        This test pins down the messageReplyOption=
        REPLY_MESSAGE_FALLBACK_TO_NEW_THREAD parameter so a future
        refactor doesn't silently regress threading. (The user-visible
        symptom of regression: bot replies land at top-level instead of
        inside the user's thread.)"""
        # Capture the kwargs handed to .create() — this is what hits
        # Google's API. The mock chain is: spaces() -> messages() ->
        # create(**kwargs) -> .execute(...).
        create_call = MagicMock()
        create_call.return_value.execute = MagicMock(
            return_value={"name": "spaces/S/messages/M"}
        )
        adapter._chat_api.spaces.return_value.messages.return_value.create = create_call

        body = {
            "text": "respuesta",
            "thread": {"name": "spaces/S/threads/USER_THREAD"},
        }
        await adapter._create_message("spaces/S", body)
        kwargs = create_call.call_args.kwargs
        assert kwargs.get("parent") == "spaces/S"
        assert kwargs.get("body") == body
        assert kwargs.get("messageReplyOption") == "REPLY_MESSAGE_FALLBACK_TO_NEW_THREAD"


    @pytest.mark.asyncio
    async def test_with_typing_card_patches_instead_of_creating(self, adapter):
        adapter._typing_messages["spaces/S"] = "spaces/S/messages/THINK"
        adapter._patch_message = AsyncMock(
            return_value=type("R", (), {"success": True,
                                        "message_id": "spaces/S/messages/THINK",
                                        "error": None})()
        )
        adapter._create_message = AsyncMock()
        result = await adapter.send(
            "spaces/S", "hola",
            metadata={"thread_id": "spaces/S/threads/T"},
        )
        adapter._patch_message.assert_awaited_once()
        adapter._create_message.assert_not_called()
        assert result.success is True
        # After patch, the typing slot holds the consumed sentinel so the
        # base class's _keep_typing loop cannot post a fresh marker that
        # the cleanup pass would later delete and tombstone.
        from plugins.platforms.google_chat.adapter import _TYPING_CONSUMED_SENTINEL
        assert adapter._typing_messages["spaces/S"] == _TYPING_CONSUMED_SENTINEL


    @pytest.mark.asyncio
    async def test_send_clarify_posts_choice_card(self, adapter):
        adapter._create_message = AsyncMock(
            return_value=type(
                "R",
                (),
                {"success": True, "message_id": "m/1", "error": None, "raw_response": None},
            )()
        )

        result = await adapter.send_clarify(
            "spaces/S",
            "Pick a demo",
            ["Simple", "Capability test"],
            "clarify123",
            "session-key",
        )

        assert result.success is True
        body = adapter._create_message.await_args.args[1]
        card = body["cardsV2"][0]
        assert card["cardId"] == "clarify-clarify123"
        buttons = card["card"]["sections"][0]["widgets"][1]["buttonList"]["buttons"]
        assert buttons[0]["text"] == "Simple"
        assert buttons[0]["onClick"]["action"]["function"] == "hermes_clarify"
        assert {"key": "choice", "value": "Simple"} in buttons[0]["onClick"]["action"]["parameters"]
        assert buttons[-1]["text"] == t("platform.google_chat.clarify.other_button")
        assert adapter._clarify_state["clarify123"] == "session-key"

        long_choice = "Wrap the output in <b>bold</b> tags & a <br> after every paragraph"
        await adapter.send_clarify("spaces/S", "Format?", [long_choice, "Plain"], "clarify124", "sk")
        widgets = adapter._create_message.await_args.args[1]["cardsV2"][0]["card"]["sections"][0]["widgets"]
        text = widgets[0]["textParagraph"]["text"]
        assert "1. Wrap the output in &lt;b&gt;bold&lt;/b&gt; tags &amp; a &lt;br&gt; after" in text
        assert [b["text"] for b in widgets[1]["buttonList"]["buttons"]][:2] == ["1", "2"]
        # The card's Markdown pass must not fold a literal ``**bold**`` option into ``*bold*``.
        pair = [f"Write the markdown token {tok} literally in the output file" for tok in ("**bold**", "*bold*")]
        await adapter.send_clarify("spaces/S", "Format?", pair, "clarify125", "sk")
        text = adapter._create_message.await_args.args[1]["cardsV2"][0]["card"]["sections"][0]["widgets"][0][
            "textParagraph"]["text"]
        listed = [html.unescape(ln.split(". ", 1)[1]) for ln in text.splitlines() if ln[:2] in ("1.", "2.")]
        assert listed == pair


# ===========================================================================
# send_typing / stop_typing
# ===========================================================================


class TestTypingLifecycle:


    @pytest.mark.asyncio
    async def test_send_typing_concurrent_calls_create_only_one_card(self, adapter):
        """When _keep_typing fires send_typing twice in flight (the
        first call slow, the second arriving before the first stores
        its msg_id), only ONE create should hit the API. Without this
        guard the second call would create a duplicate card → orphan
        'Hermes is thinking…' stuck in chat. Race fix via
        _typing_card_inflight Event.
        """
        call_count = 0
        first_call_started = asyncio.Event()
        release_first_call = asyncio.Event()

        async def _slow_create(chat_id, body):
            nonlocal call_count
            call_count += 1
            first_call_started.set()
            await release_first_call.wait()
            return type("R", (), {"success": True,
                                  "message_id": f"spaces/S/messages/CARD_{call_count}",
                                  "error": None})()

        adapter._create_message = _slow_create

        # Fire two send_typing tasks concurrently (mimics _keep_typing
        # firing while a previous tick is still in-flight).
        t1 = asyncio.create_task(adapter.send_typing("spaces/S"))
        await first_call_started.wait()
        t2 = asyncio.create_task(adapter.send_typing("spaces/S"))
        # Give t2 a moment to bail out via the in-flight check.
        await asyncio.sleep(0.05)
        # Release the first call to complete.
        release_first_call.set()
        await asyncio.gather(t1, t2)

        assert call_count == 1
        assert adapter._typing_messages["spaces/S"] == "spaces/S/messages/CARD_1"

    @pytest.mark.asyncio
    async def test_send_typing_survives_caller_cancellation(self, adapter):
        """base.py's _keep_typing wraps send_typing in
        asyncio.wait_for(timeout=1.5). When the create-API call takes
        longer than 1.5s, wait_for cancels the awaiter — but the create
        itself MUST complete and the msg_id MUST land in the slot,
        otherwise the next tick spawns a SECOND card (orphan).

        This test simulates that: cancel the awaiter while the create
        is in flight. The shielded background task should still
        populate the slot.
        """
        first_call_started = asyncio.Event()
        release_first_call = asyncio.Event()

        async def _slow_create(chat_id, body):
            first_call_started.set()
            await release_first_call.wait()
            return type("R", (), {"success": True,
                                  "message_id": "spaces/S/messages/CARD_X",
                                  "error": None})()

        adapter._create_message = _slow_create

        task = asyncio.create_task(adapter.send_typing("spaces/S"))
        await first_call_started.wait()
        # Simulate wait_for timeout cancelling the awaiter.
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        # The shielded background create is still running. Release it.
        release_first_call.set()
        # Give the background task time to complete + record.
        for _ in range(20):
            await asyncio.sleep(0.05)
            if "spaces/S" in adapter._typing_messages:
                break
        # Slot SHOULD be populated despite the cancellation.
        assert adapter._typing_messages.get("spaces/S") == "spaces/S/messages/CARD_X"

    @pytest.mark.asyncio
    async def test_orphan_typing_cards_reaped_on_completion(self, adapter):
        """If a background send_typing task created a card AFTER send()
        already populated the slot (race), the orphan id is tracked in
        _orphan_typing_messages. on_processing_complete must patch each
        orphan to a benign marker so users don't see stuck
        'Hermes is thinking…' messages."""
        from plugins.platforms.google_chat.adapter import _TYPING_CONSUMED_SENTINEL
        adapter._orphan_typing_messages["spaces/S"] = [
            "spaces/S/messages/ORPHAN1",
            "spaces/S/messages/ORPHAN2",
        ]
        adapter._typing_messages["spaces/S"] = _TYPING_CONSUMED_SENTINEL
        adapter._patch_message = AsyncMock(
            return_value=type("R", (), {"success": True,
                                        "message_id": "x",
                                        "error": None})()
        )
        event = MagicMock()
        event.source = MagicMock()
        event.source.chat_id = "spaces/S"
        await adapter.on_processing_complete(event, ProcessingOutcome.SUCCESS)
        # Both orphans patched (typing_messages cleared too).
        assert adapter._patch_message.await_count == 2
        patched_ids = [
            call.args[0] for call in adapter._patch_message.call_args_list
        ]
        assert "spaces/S/messages/ORPHAN1" in patched_ids
        assert "spaces/S/messages/ORPHAN2" in patched_ids
        assert "spaces/S" not in adapter._orphan_typing_messages

    @pytest.mark.asyncio
    async def test_stop_typing_is_noop_for_live_card(self, adapter):
        """Anti-tombstone: stop_typing leaves a real msg_id in place so
        send() can patch it. Deleting would create a "Message deleted by
        its author" tombstone."""
        adapter._typing_messages["spaces/S"] = "spaces/S/messages/THINK"
        delete_mock = MagicMock()
        delete_mock.return_value.execute = MagicMock(return_value={})
        adapter._chat_api.spaces.return_value.messages.return_value.delete = delete_mock

        await adapter.stop_typing("spaces/S")
        # Slot retained, no API delete fired.
        assert adapter._typing_messages["spaces/S"] == "spaces/S/messages/THINK"
        delete_mock.assert_not_called()


    @pytest.mark.asyncio
    async def test_on_processing_complete_patches_stranded_card(self, adapter):
        """CANCELLED path: send() never ran. Patch the typing card with a
        benign final state instead of deleting (no tombstone)."""
        adapter._typing_messages["spaces/S"] = "spaces/S/messages/THINK"
        adapter._patch_message = AsyncMock(
            return_value=type("R", (), {"success": True,
                                        "message_id": "spaces/S/messages/THINK",
                                        "error": None})()
        )
        event = MagicMock()
        event.source = MagicMock()
        event.source.chat_id = "spaces/S"
        await adapter.on_processing_complete(event, ProcessingOutcome.CANCELLED)
        adapter._patch_message.assert_awaited_once()
        # Patched with a final-state label, not deleted.
        args, _kwargs = adapter._patch_message.call_args
        assert "interrupted" in args[1]["text"].lower()
        assert "spaces/S" not in adapter._typing_messages


# ===========================================================================
# edit_message / delete_message — required by gateway tool-progress + streaming
# ===========================================================================


class TestEditMessage:

    @pytest.mark.asyncio
    async def test_edit_message_truncates_overlong_text(self, adapter):
        adapter._patch_message = AsyncMock(
            return_value=type("R", (), {"success": True, "message_id": "m",
                                        "error": None})()
        )
        long_text = "x" * 9000
        await adapter.edit_message("spaces/S", "spaces/S/messages/M", long_text)
        sent = adapter._patch_message.call_args[0][1]["text"]
        # Truncated to MAX_MESSAGE_LENGTH (4000) with ellipsis.
        assert len(sent) <= 4000




# ===========================================================================
# Native attachment delivery via user OAuth
#
# Google Chat's media.upload endpoint hard-rejects bot/SA auth, so the
# adapter calls it through a SEPARATE user-authed Chat API client built
# from a refresh token the user grants once via /setup-files.
# These tests cover:
#   - _send_file falls back to text notice when no user creds present
#   - _send_file does the two-step upload + create-with-attachment when
#     user creds ARE present
#   - the /setup-files slash command intercepts before the agent
#   - 401/403 from media.upload triggers a clean fallback (token revoked)
# ===========================================================================


class TestNativeAttachmentDelivery:

    @pytest.mark.asyncio
    async def test_send_file_two_step_native_upload_when_user_oauth_ready(self, adapter, tmp_path):
        """With user creds, _send_file calls media.upload then
        messages.create with the attachmentDataRef — both via the
        user-authed Chat client."""
        f = tmp_path / "report.pdf"
        f.write_bytes(b"%PDF-fake")

        upload_call = MagicMock()
        upload_call.return_value.execute = MagicMock(
            return_value={"attachmentDataRef": {"resourceName": "ref-abc"}}
        )
        create_call = MagicMock()
        create_call.return_value.execute = MagicMock(
            return_value={"name": "spaces/S/messages/MID"}
        )
        adapter._user_chat_api = MagicMock()
        adapter._user_chat_api.media.return_value.upload = upload_call
        adapter._user_chat_api.spaces.return_value.messages.return_value.create = create_call
        adapter._user_credentials = MagicMock(valid=True)
        adapter._consume_typing_card_with_text = AsyncMock(return_value=None)

        result = await adapter._send_file(
            "spaces/S", str(f), caption="caption",
            mime_hint="application/pdf",
            thread_id="spaces/S/threads/T",
        )

        assert result.success is True
        upload_call.assert_called_once()
        create_call.assert_called_once()
        # Verify the messages.create body referenced the attachment ref.
        body_passed = create_call.call_args.kwargs["body"]
        assert body_passed["attachment"][0]["attachmentDataRef"] == {
            "resourceName": "ref-abc"
        }


class TestSetupFilesSlashCommand:
    @pytest.mark.asyncio
    async def test_slash_command_intercepted_before_agent(self, adapter):
        """/setup-files is bot-side admin, not agent input. The dispatch
        path must short-circuit and not call handle_message."""
        adapter.set_authorization_check(lambda *_args, **_kwargs: True)
        adapter._handle_setup_files_command = AsyncMock(return_value=True)
        adapter._build_message_event = AsyncMock(
            return_value=MessageEvent(
                text="/setup-files",
                message_type=MessageType.TEXT,
                source=adapter.build_source(
                    chat_id="spaces/S",
                    chat_name="DM",
                    chat_type="dm",
                    user_id="users/1",
                    user_name="Ramón",
                    thread_id="spaces/S/threads/T",
                ),
                raw_message={},
                message_id="spaces/S/messages/M",
            )
        )
        await adapter._dispatch_message({}, {})
        adapter._handle_setup_files_command.assert_awaited_once()
        adapter.handle_message.assert_not_called()


class TestUserOAuthHelper:
    @staticmethod
    def _assert_private_json_file(path, expected):
        assert json.loads(path.read_text(encoding="utf-8")) == expected
        assert list(path.parent.glob(f"{path.stem}.tmp.*")) == []
        if os.name != "nt":
            assert (path.stat().st_mode & 0o777) == 0o600


    def test_sanitize_email_lowercases_and_replaces_unsafe_chars(self):
        """Path components must be filesystem-safe across users.
        ``a@B.com`` and ``A@b.com`` must collapse to the same key, and
        path-traversal characters must NOT escape into the filename."""
        from plugins.platforms.google_chat.oauth import _sanitize_email
        assert _sanitize_email("Ramon@NTTData.com") == "ramon@nttdata.com"
        assert _sanitize_email("user+tag@x.io") == "user_tag@x.io"
        # Slashes are stripped (path separator); dots inside names are
        # preserved for the .com / .json suffix UX. The resulting filename
        # is harmless when joined onto a directory.
        assert _sanitize_email("../etc/passwd") == ".._etc_passwd"
        assert _sanitize_email("") == "_unknown_"


    def test_load_user_credentials_per_email_returns_none_when_missing(
        self, tmp_path, monkeypatch
    ):
        """A user who has not authorized has no token file; load returns
        ``None`` and never throws — same contract as the legacy path."""
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        from plugins.platforms.google_chat.oauth import load_user_credentials
        assert load_user_credentials("nobody@example.com") is None

    def test_list_authorized_emails_lists_per_user_files(
        self, tmp_path, monkeypatch
    ):
        """``list_authorized_emails`` enumerates the per-user dir; the
        legacy file is intentionally excluded (its owner is unknown)."""
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        users_dir = tmp_path / "google_chat_user_tokens"
        users_dir.mkdir(parents=True)
        (users_dir / "alice@example.com.json").write_text("{}")
        (users_dir / "bob@example.com.json").write_text("{}")
        # Legacy file should NOT appear in the list.
        (tmp_path / "google_chat_user_token.json").write_text("{}")

        from plugins.platforms.google_chat.oauth import list_authorized_emails
        assert list_authorized_emails() == [
            "alice@example.com", "bob@example.com",
        ]


    def test_store_client_secret_writes_private_json(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        src = tmp_path / "client_secret.json"
        payload = {"installed": {"client_id": "cid", "client_secret": "secret"}}
        src.write_text(json.dumps(payload), encoding="utf-8")

        from plugins.platforms.google_chat.oauth import (
            _client_secret_path,
            store_client_secret,
        )

        store_client_secret(str(src))

        self._assert_private_json_file(_client_secret_path(), payload)


class TestPerUserAttachmentRouting:
    """The bot must use the *requesting user's* OAuth token when sending
    an attachment, not the first user who happened to have one stored.
    Backward compat: when no per-user token exists, fall back to a legacy
    single-user token; only when both are missing does the user see the
    setup-instructions notice."""


    @pytest.mark.asyncio
    async def test_send_file_uses_per_user_token_when_sender_known(
        self, adapter, tmp_path, monkeypatch
    ):
        """sender_email maps to a per-user file → that user's API client
        is built and used for the upload, NOT the legacy fallback."""
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        users_dir = tmp_path / "google_chat_user_tokens"
        users_dir.mkdir(parents=True)
        (users_dir / "alice@example.com.json").write_text(json.dumps({
            "type": "authorized_user",
            "client_id": "cid", "client_secret": "csec",
            "refresh_token": "rtok", "token": "atok",
        }))
        adapter._last_sender_by_chat["spaces/S"] = "alice@example.com"

        per_user_api = MagicMock()
        per_user_api.media.return_value.upload.return_value.execute.return_value = {
            "attachmentDataRef": {"resourceName": "ref-alice"}
        }
        per_user_api.spaces.return_value.messages.return_value.create.return_value.execute.return_value = {
            "name": "spaces/S/messages/MID",
            "thread": {"name": "spaces/S/threads/T"},
        }
        # Force legacy path NOT to be picked even if per-user breaks.
        adapter._user_chat_api = MagicMock()
        adapter._user_credentials = MagicMock(valid=True)
        adapter._consume_typing_card_with_text = AsyncMock(return_value=None)

        from plugins.platforms.google_chat import oauth as helper
        with patch.object(
            helper, "load_user_credentials",
            return_value=MagicMock(valid=True),
        ), patch.object(
            helper, "build_user_chat_service", return_value=per_user_api,
        ):
            f = tmp_path / "doc.pdf"
            f.write_bytes(b"%PDF")
            result = await adapter._send_file(
                "spaces/S", str(f), caption=None,
                mime_hint="application/pdf",
            )

        assert result.success is True
        # Per-user client was used; legacy was untouched.
        per_user_api.media.return_value.upload.assert_called_once()
        adapter._user_chat_api.media.assert_not_called()
        # Cache populated for next call.
        assert "alice@example.com" in adapter._user_chat_api_by_email


    @pytest.mark.asyncio
    async def test_setup_files_revoke_drops_only_that_user(
        self, adapter, tmp_path, monkeypatch
    ):
        """Per-user revoke clears alice's slot; bob and the legacy
        fallback both keep working. Alice's choice to revoke must not
        knock out unrelated users."""
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        adapter._user_chat_api_by_email["alice@example.com"] = MagicMock()
        adapter._user_creds_by_email["alice@example.com"] = MagicMock()
        adapter._user_chat_api_by_email["bob@example.com"] = MagicMock()
        adapter._user_creds_by_email["bob@example.com"] = MagicMock()
        legacy_api = MagicMock()
        legacy_creds = MagicMock()
        adapter._user_chat_api = legacy_api
        adapter._user_credentials = legacy_creds
        adapter._create_message = AsyncMock(
            return_value=type("R", (), {"success": True, "message_id": "m",
                                        "error": None})()
        )

        from plugins.platforms.google_chat import oauth as helper
        with patch.object(helper, "revoke") as rev:
            await adapter._handle_setup_files_command(
                chat_id="spaces/S",
                thread_id=None,
                raw_text="/setup-files revoke",
                sender_email="alice@example.com",
            )

        # Helper called with alice's email
        assert rev.call_args.args[0] == "alice@example.com"
        assert "alice@example.com" not in adapter._user_chat_api_by_email
        assert "bob@example.com" in adapter._user_chat_api_by_email
        # Legacy fallback survives an unrelated user's revoke.
        assert adapter._user_chat_api is legacy_api
        assert adapter._user_credentials is legacy_creds


    async def _arrives(self, adapter, email, msg_name, *, drop_sender=False):
        """Build the MessageEvent of a message *email* writes in space S (records it as latest)."""
        body = _make_chat_envelope(text="hi", sender_email=email, msg_name=msg_name)["chat"]["messagePayload"]
        body["space"]["spaceType"] = "SPACE"
        if drop_sender:
            del body["message"]["sender"]
        return await adapter._build_message_event(body["message"], body)

    @contextlib.contextmanager
    def _tokens(self, adapter, tmp_path, monkeypatch):
        """Every account has a per-user token, plus a legacy one; yields the accounts whose token
        uploaded a file, in order ("legacy" for the legacy token)."""
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        used = []

        def _api_for(creds):
            api = MagicMock()
            api.media.return_value.upload.side_effect = lambda **_: used.append(creds.email) or MagicMock(
                execute=MagicMock(return_value={"attachmentDataRef": {"resourceName": "ref"}}))
            api.spaces.return_value.messages.return_value.create.return_value.execute.return_value = {
                "name": "spaces/S/messages/OUT"}
            return api

        legacy = _api_for(MagicMock(email="legacy"))
        adapter._user_chat_api, adapter._user_credentials = legacy, MagicMock(valid=True)
        adapter._refresh_or_none = AsyncMock(side_effect=lambda creds, *_: creds)
        adapter._consume_typing_card_with_text = AsyncMock(return_value=None)
        adapter.send_typing = AsyncMock()
        from plugins.platforms.google_chat import oauth as helper
        with patch.object(helper, "load_user_credentials",
                          side_effect=lambda email: MagicMock(valid=True, email=email)), \
                patch.object(helper, "build_user_chat_service", side_effect=_api_for):
            yield used

    async def _send_report(self, adapter, tmp_path):
        (tmp_path / "report.pdf").write_bytes(b"%PDF")
        return await adapter.send_document("spaces/S", str(tmp_path / "report.pdf"))

    async def _reply_accounts(self, adapter, tmp_path, monkeypatch, alice_email, *, raw_message=True,
                              drop_sender=False):
        """Alice's turn through the real per-event path; bob writes in the same space before the
        turn returns a file."""
        (tmp_path / "report.pdf").write_bytes(b"%PDF")

        async def _handler(event):
            await self._arrives(adapter, "bob@example.com", "spaces/S/messages/B.B")
            return f"Here is the report.\nMEDIA:{tmp_path / 'report.pdf'}"

        del adapter.handle_message  # the real per-event path, not the fixture stub
        adapter.set_message_handler(_handler)
        with self._tokens(adapter, tmp_path, monkeypatch) as used:
            event = await self._arrives(adapter, alice_email, "spaces/S/messages/A.A", drop_sender=drop_sender)
            if not raw_message:
                event.raw_message = None  # a turn no Chat message started
            await adapter.handle_message(event)
            await asyncio.gather(*list(adapter._session_tasks.values()), return_exceptions=True)
        return used

    @pytest.mark.asyncio
    async def test_attachment_reply_keeps_the_askers_token_after_a_later_sender(
        self, adapter, tmp_path, monkeypatch
    ):
        """A file produced for alice's turn is uploaded with alice's token even
        when bob writes in the same space while that turn is still running."""
        assert await self._reply_accounts(
            adapter, tmp_path, monkeypatch, "alice@example.com") == ["alice@example.com"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("drop_sender", [False, True], ids=["no-email", "no-sender"])
    async def test_asker_without_email_never_gets_another_senders_token(
        self, adapter, tmp_path, monkeypatch, drop_sender
    ):
        """No per-user key for the asker: the legacy token, never bob's."""
        assert await self._reply_accounts(
            adapter, tmp_path, monkeypatch, "", drop_sender=drop_sender) == ["legacy"]

    @pytest.mark.asyncio
    async def test_turn_without_a_chat_message_keeps_the_latest_sender(self, adapter, tmp_path, monkeypatch):
        """A turn no Chat message started has no asker to bind: the space's latest sender."""
        assert await self._reply_accounts(
            adapter, tmp_path, monkeypatch, "alice@example.com", raw_message=False) == ["bob@example.com"]

    @pytest.mark.asyncio
    async def test_busy_session_inline_dispatch_uses_its_own_sender(self, adapter, tmp_path, monkeypatch):
        """A command answered inline while the session is busy sends with its sender's token."""
        async def _handler(event):
            await self._arrives(adapter, "carol@example.com", "spaces/S/messages/C.C")
            await self._send_report(adapter, tmp_path)

        del adapter.handle_message
        adapter.set_message_handler(_handler)
        with self._tokens(adapter, tmp_path, monkeypatch) as used:
            bob = await self._arrives(adapter, "bob@example.com", "spaces/S/messages/B.B")
            bob.text = "/status"
            adapter._active_sessions[adapter._event_session_key(bob)] = asyncio.Event()
            await adapter.handle_message(bob)
        assert used == ["bob@example.com"]

    @pytest.mark.asyncio
    async def test_pending_message_drained_after_a_turn_uses_its_own_sender(self, adapter, tmp_path, monkeypatch):
        """The adapter drains a pending message from the finished turn's task: the drained
        turn's file uses its own sender's token, not the earlier turn's."""
        (tmp_path / "report.pdf").write_bytes(b"%PDF")
        adapter.set_message_handler(AsyncMock(return_value=f"Here is the report.\nMEDIA:{tmp_path / 'report.pdf'}"))
        with self._tokens(adapter, tmp_path, monkeypatch) as used:
            alice = await self._arrives(adapter, "alice@example.com", "spaces/S/messages/A.A")
            bob = await self._arrives(adapter, "bob@example.com", "spaces/S/messages/B.B")
            await self._arrives(adapter, "carol@example.com", "spaces/S/messages/C.C")

            with _gc_mod._turn_sender_bound(alice.raw_message):  # base ``_drain_after``, in the finished task
                await asyncio.create_task(adapter._process_message_background(bob, adapter._event_session_key(bob)))
        assert used == ["bob@example.com"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("recovered", [False, True])
    async def test_each_shared_drain_row_uses_its_own_sender(self, adapter, tmp_path, monkeypatch, recovered):
        """One shared-session drain task runs the rows of several senders: each row's files use
        the token of the sender who admitted it, not the drain opener's."""
        from gateway.session_ingress import _adapter_turn
        with self._tokens(adapter, tmp_path, monkeypatch) as used:
            alice = await self._arrives(adapter, "alice@example.com", "spaces/S/messages/A.A")
            bob = await self._arrives(adapter, "bob@example.com", "spaces/S/messages/B.B")
            await self._arrives(adapter, "carol@example.com", "spaces/S/messages/C.C")
            if recovered:
                runner = MagicMock(config=types.SimpleNamespace(multiplex_profiles=False))
                runner._adapter_for_source.return_value = adapter
                runner.session_store._generate_session_key.return_value = "route"
                bob = restore_native(snapshot_native(runner, bob))
            else:
                bob._admission_raw = bob.raw_message

            async def _drain():  # the drain task the opener's turn started
                with _adapter_turn(adapter, bob):
                    await self._send_report(adapter, tmp_path)

            with _gc_mod._turn_sender_bound(alice.raw_message):
                await asyncio.create_task(_drain())
        assert used == ["bob@example.com"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("follower,expected", [("bob@example.com", "legacy"),
                                                   ("alice@example.com", "alice@example.com"),
                                                   (None, "alice@example.com")])  # carry-over text
    async def test_in_band_follow_up_reply_gets_no_other_users_token(
            self, adapter, tmp_path, monkeypatch, follower, expected):
        """A follow-up the runner drains in-band is answered from the opener's task: unless both came
        from one sender, neither the opener's nor the latest sender's token may upload what follows."""
        from gateway.run_busy import GatewayBusySessionMixin
        runner = MagicMock(_intake_adapter_for=MagicMock(return_value=adapter))
        with self._tokens(adapter, tmp_path, monkeypatch) as used:
            alice = await self._arrives(adapter, "alice@example.com", "spaces/S/messages/A.A")
            bob = await self._arrives(adapter, follower or "alice@example.com", "spaces/S/messages/B.B")
            bob.raw_message = bob.raw_message if follower else None

            async def _opener_turn():
                with _gc_mod._turn_sender_bound(alice.raw_message):
                    with GatewayBusySessionMixin._follow_up_turn_event(
                            runner, bob.source, "k", alice.source, bob, bob.text):
                        pass
                    await self._send_report(adapter, tmp_path)

            await asyncio.create_task(_opener_turn())
        assert used == [expected]


# ===========================================================================
# Persistent thread-count store (restart-safe side-thread heuristic)
# ===========================================================================


class TestThreadCountStore:
    def test_missing_file_returns_zero_counts(self, tmp_path):
        from plugins.platforms.google_chat.adapter import _ThreadCountStore
        store = _ThreadCountStore(tmp_path / "nonexistent.json")
        store.load()
        assert store.get("spaces/X", "spaces/X/threads/T") == 0

    def test_corrupt_json_treated_as_empty(self, tmp_path):
        """A garbage file shouldn't crash the adapter — log warn, treat
        as fresh, move on. The next incr() will overwrite."""
        from plugins.platforms.google_chat.adapter import _ThreadCountStore
        path = tmp_path / "counts.json"
        path.write_text("not valid json {")
        store = _ThreadCountStore(path)
        store.load()
        assert store.get("spaces/X", "spaces/X/threads/T") == 0
        # Next write should overwrite cleanly.
        prev = store.incr("spaces/X", "spaces/X/threads/T")
        assert prev == 0
        # File now has valid JSON.
        import json
        data = json.loads(path.read_text())
        assert data == {"spaces/X": {"spaces/X/threads/T": 1}}


# ===========================================================================
# Inbound attachment download SSRF guard
# ===========================================================================


class TestAttachmentSSRFGuard:

    @pytest.mark.asyncio
    async def test_drive_file_with_resource_name_uses_bot_path(self, adapter, tmp_path, monkeypatch):
        """Drag-and-drop chat uploads ALSO carry source=DRIVE_FILE but
        come with attachmentDataRef.resourceName — bot media.download_media
        works against those. Regression test for the original bug where
        we skipped them all (left users with 'I don't see any PDF')."""
        attachment = {
            "source": "DRIVE_FILE",
            "contentType": "application/pdf",
            "name": "spaces/S/messages/M/attachments/A",
            "attachmentDataRef": {
                "resourceName": "spaces/S/messages/M/attachments/A",
            },
        }

        # Patch the inner _fetch_media path by hijacking asyncio.to_thread
        # — return some bytes directly, no need to walk the full
        # google-api-client mock chain.
        async def _fake_to_thread(fn, *args, **kwargs):
            return b"%PDF-fake"

        monkeypatch.setattr(asyncio, "to_thread", _fake_to_thread)
        from plugins.platforms.google_chat import adapter as gc_mod
        monkeypatch.setattr(
            gc_mod,
            "cache_document_from_bytes_async",
            AsyncMock(return_value=str(tmp_path / "out.pdf")),
        )

        path, mime = await adapter._download_attachment(attachment)
        assert path == str(tmp_path / "out.pdf")
        assert mime == "application/pdf"


# ===========================================================================
# Outbound thread routing (anti-top-level fallback in DMs)
# ===========================================================================


class TestOutboundThreadRouting:

    def test_resolve_falls_back_to_cached_thread_for_dm(self, adapter):
        """In DMs the source.thread_id is None, so the metadata passed
        to send() lacks a thread. Without the cache fallback, replies
        would land at top-level (visually disconnected from the user's
        thread)."""
        adapter._last_inbound_thread["spaces/X"] = "spaces/X/threads/CACHED"
        result = adapter._resolve_thread_id(
            reply_to=None,
            metadata=None,
            chat_id="spaces/X",
        )
        assert result == "spaces/X/threads/CACHED"

    def test_resolve_cron_delivery_does_not_fall_back_to_cached_thread(self, adapter):
        """A cron delivery carries job_id in its metadata and must post as a
        new top-level message, never as a reply to the last inbound thread."""
        adapter._last_inbound_thread["spaces/X"] = "spaces/X/threads/CACHED"
        result = adapter._resolve_thread_id(
            reply_to=None,
            metadata={"job_id": "cron_123"},
            chat_id="spaces/X",
        )
        assert result is None

    def test_resolve_cron_delivery_with_explicit_thread_still_uses_it(self, adapter):
        """An explicit thread in cron metadata wins over the no-fallback rule;
        only the implicit _last_inbound_thread cache is bypassed for cron."""
        adapter._last_inbound_thread["spaces/X"] = "spaces/X/threads/STALE"
        result = adapter._resolve_thread_id(
            reply_to=None,
            metadata={"job_id": "cron_123", "thread_id": "spaces/X/threads/EXPLICIT"},
            chat_id="spaces/X",
        )
        assert result == "spaces/X/threads/EXPLICIT"

    def test_resolve_cron_delivery_with_reply_to_thread_still_uses_it(self, adapter):
        """A reply_to thread resource name still routes a cron delivery there."""
        adapter._last_inbound_thread["spaces/X"] = "spaces/X/threads/STALE"
        result = adapter._resolve_thread_id(
            reply_to="spaces/X/threads/EXPLICIT",
            metadata={"job_id": "cron_123"},
            chat_id="spaces/X",
        )
        assert result == "spaces/X/threads/EXPLICIT"

    def test_resolve_interactive_dm_with_metadata_still_falls_back(self, adapter):
        """Non-cron metadata (e.g. platform event routing) keeps the DM
        fallback — job_id is the only marker that means 'automated delivery'."""
        adapter._last_inbound_thread["spaces/X"] = "spaces/X/threads/CACHED"
        result = adapter._resolve_thread_id(
            reply_to=None,
            metadata={"user_id": "u1"},
            chat_id="spaces/X",
        )
        assert result == "spaces/X/threads/CACHED"


# ===========================================================================
# Send file delegation (voice/video/animation route through send_document)
# ===========================================================================




# ===========================================================================
# Outbound retry (transient API failure handling)
# ===========================================================================


class TestOutboundRetry:
    """Outbound message creation retries on transient failures.

    Without retry, a single 503/429 from Google's Chat REST API drops the
    user-visible reply. The retry wrapper handles 429/5xx/timeout/connection
    errors with exponential backoff + jitter; permanent errors (auth,
    client errors) bubble up on the first attempt.

    Pattern lifted from PR #14965 by @ArnarValur.
    """

    @pytest.mark.asyncio
    async def test_retries_on_503_then_succeeds(self, adapter, monkeypatch):
        """A 503 from messages.create triggers backoff + retry.

        On the second attempt the call succeeds, so the user sees the
        reply with no visible failure. The wrapper's sleep is patched
        out so the test runs instantly.
        """
        from plugins.platforms.google_chat import adapter as gc_mod
        async def _no_sleep(*_a, **_kw):
            return None
        monkeypatch.setattr(gc_mod.asyncio, "sleep", _no_sleep)

        # First attempt 503, second attempt OK.
        execute = MagicMock()
        execute.execute.side_effect = [
            _FakeHttpError(status=503, reason="Service unavailable"),
            {"name": "spaces/S/messages/M", "thread": {"name": "spaces/S/threads/T"}},
        ]
        adapter._chat_api.spaces.return_value.messages.return_value.create.return_value = execute

        result = await adapter._create_message("spaces/S", {"text": "hi"})

        assert result.success is True
        assert result.message_id == "spaces/S/messages/M"
        # Two execute() calls — initial + one retry.
        assert execute.execute.call_count == 2


class TestFormatMessage:
    """Markdown→Chat dialect conversion + invisible Unicode stripping.

    `format_message` runs on EVERY outbound message, so the regex
    behavior is the safety surface. Tests cover happy paths, code-block
    protection, edge cases the LLM emits in practice (URLs with parens,
    unmatched syntax, mixed bold+italic), and the Unicode strip's
    interaction with composite emoji.

    Pattern lifted from PR #14965 by @ArnarValur.
    """

    def test_bold_double_asterisk_to_single(self):
        """**bold** → *bold* (Chat's bold syntax uses single asterisks)."""
        out = GoogleChatAdapter.format_message("hello **world**")
        assert out == "hello *world*"


    def test_markdown_link_to_chat_anglebracket(self):
        """[text](url) → <url|text> (Slack-style anglebracket links)."""
        out = GoogleChatAdapter.format_message("see [docs](https://example.com)")
        assert out == "see <https://example.com|docs>"

    def test_header_to_bold_at_line_start_only(self):
        """# Title → *Title* but only at line-start; mid-line `#` untouched."""
        out = GoogleChatAdapter.format_message("# Heading\nbody with # mid-line hash")
        assert out == "*Heading*\nbody with # mid-line hash"


    def test_strips_zwj_and_variation_selector(self):
        """ZWJ (U+200D) + Variation Selector 16 (U+FE0F) get stripped.

        These appear in composite emoji like 👨‍👩‍👧 (family) — Chat's
        restricted font can't render them and shows tofu. Stripping
        means the underlying base emoji renders cleanly even if the
        composite breaks; better than tofu boxes.
        """
        # Family emoji: man + ZWJ + woman + ZWJ + girl.
        src = "hello \U0001f468‍\U0001f469‍\U0001f467 world"
        out = GoogleChatAdapter.format_message(src)
        assert "‍" not in out  # ZWJ gone
        # Base codepoints survive (man, woman, girl).
        assert "\U0001f468" in out
        assert "\U0001f469" in out
        assert "\U0001f467" in out


class TestADCFallback:
    """When no SA JSON is configured, fall back to Application Default Credentials.

    Critical for Cloud Run / GCE / GKE deploys where workload identity
    means key files are unnecessary and a security risk to manage.
    Pattern lifted from PR #14965.
    """


    def test_load_credentials_raises_when_no_sa_and_adc_unavailable(
        self, adapter, monkeypatch
    ):
        """ADC failure surfaces a useful error pointing at the two fixes."""
        adapter.config.extra.pop("service_account_json", None)
        monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
        monkeypatch.delenv("GOOGLE_CHAT_SERVICE_ACCOUNT_JSON", raising=False)

        def _boom(*_a, **_kw):
            raise Exception("no credentials")
        google_pkg = sys.modules.get("google") or types.SimpleNamespace()
        fake_auth_module = types.SimpleNamespace(default=_boom)
        monkeypatch.setattr(google_pkg, "auth", fake_auth_module, raising=False)
        monkeypatch.setitem(sys.modules, "google", google_pkg)
        monkeypatch.setitem(sys.modules, "google.auth", fake_auth_module)

        with pytest.raises(ValueError) as ei:
            adapter._load_sa_credentials()
        msg = str(ei.value).lower()
        assert "default credentials" in msg or "adc" in msg
        assert "google_chat_service_account_json" in msg




# ===========================================================================
# Supervisor reconnect (backoff + fatal)
# ===========================================================================


class TestSupervisorReconnect:
    @pytest.mark.asyncio
    async def test_unauthenticated_status_does_not_guess_credential_cause(
        self, adapter
    ):
        """An auth rejection may have causes other than a revoked SA key."""
        adapter._subscriber.subscribe.side_effect = (
            _gc_mod.gax_exceptions.Unauthenticated("request rejected")
        )

        await adapter._run_supervisor()

        assert adapter.fatal_error_code == "pubsub_auth"
        assert adapter.fatal_error_message == (
            "Pub/Sub authentication failed; check service-account credentials and gateway logs"
        )

    @pytest.mark.asyncio
    async def test_fatal_after_max_retries(self, adapter, monkeypatch):
        """Simulate 10+ failing subscribe() calls and assert fatal error set."""
        # Stub out sleep so the test doesn't actually wait minutes.
        async def _instant(*args, **kwargs):
            return None
        monkeypatch.setattr(
            "plugins.platforms.google_chat.adapter.asyncio.sleep", _instant
        )

        def _fail(*args, **kwargs):
            raise RuntimeError("stream died")
        adapter._subscriber.subscribe = _fail

        # Keep the test fast — run supervisor until it exhausts retries.
        await adapter._run_supervisor()
        assert adapter.has_fatal_error is True
        assert adapter.fatal_error_code == "pubsub_reconnect_exhausted"


# ===========================================================================
# Authorization: email-path check via user_id_alt
# ===========================================================================


class TestAuthorizationEmailMatch:
    """`GOOGLE_CHAT_ALLOWED_USERS=email` matches naturally without a bridge.

    Post-#14965 absorption: the adapter sets ``source.user_id =
    sender_email`` directly, so the generic allowlist match in
    ``_is_user_authorized`` finds it without any platform-specific
    code path. Pinning here so the bridge can never silently come
    back without a test failing.
    """

    def test_allowlist_matches_when_user_id_is_email(self, monkeypatch, tmp_path):
        """Email allowlist match — the canonical case.

        The adapter assigns ``user_id = sender_email`` so the generic
        check_ids path picks it up. No platform-specific bridge needed.
        """
        from pathlib import Path

        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        from gateway.config import GatewayConfig
        from gateway.run import GatewayRunner
        from gateway.session import SessionSource
        from hermes_cli.plugins import discover_plugins

        monkeypatch.setenv("GOOGLE_CHAT_ALLOWED_USERS", "alice@example.com")
        # Plugin platforms become available during the normal gateway startup
        # discovery pass.  This unit test constructs GatewayRunner directly,
        # so perform that lifecycle step explicitly before testing auth.
        discover_plugins()
        cfg = GatewayConfig()
        runner = GatewayRunner(cfg)
        runner.pairing_store = MagicMock()
        runner.pairing_store.is_approved = MagicMock(return_value=False)

        source = SessionSource(
            platform=_GC,
            chat_id="spaces/S",
            chat_type="dm",
            user_id="alice@example.com",       # post-swap: email is canonical
            user_name="Alice",
            user_id_alt="users/12345",         # resource name moves to alt
        )
        assert runner._is_user_authorized(source) is True


# ===========================================================================
# Cron scheduler registry (regression guard from /review)
#
# After the generic-plugin-interface migration, Google Chat no longer lives in
# the hardcoded ``_KNOWN_DELIVERY_PLATFORMS`` / ``_HOME_TARGET_ENV_VARS`` sets
# in ``cron/scheduler.py``.  It earns cron delivery via
# ``PlatformEntry.cron_deliver_env_var``, which the scheduler consults through
# ``_is_known_delivery_platform`` and ``_resolve_home_env_var``.  The tests
# below check that public resolver behavior, not the hardcoded sets.
# ===========================================================================


class TestCronSchedulerRegistry:
    def _ensure_registered(self):
        """Force the plugin system to register the Google Chat adapter.

        The adapter's ``register(ctx)`` is only invoked during plugin
        discovery; module-level import alone does not register it.  We call
        discover + manually invoke the register hook so the resolver sees
        ``cron_deliver_env_var``.
        """
        from gateway.platform_registry import platform_registry
        if platform_registry.get("google_chat") is not None:
            return
        # Discover first so the plugin is loaded at all.
        try:
            from hermes_cli.plugins import discover_plugins
            discover_plugins()
        except Exception:
            pass
        if platform_registry.get("google_chat") is not None:
            return
        # Fallback: construct a minimal ctx and call register directly.
        from plugins.platforms.google_chat.adapter import register as _register
        class _Ctx:
            class _M:
                name = "google_chat-platform"
            manifest = _M()
            _manager = type("_Mgr", (), {"_plugin_platform_names": set()})()
            def register_platform(self, **kwargs):
                from gateway.platform_registry import PlatformEntry
                entry = PlatformEntry(source="plugin", **kwargs)
                platform_registry.register(entry)
        _register(_Ctx())

    def test_google_chat_is_known_delivery_platform(self):
        self._ensure_registered()
        from cron.scheduler_delivery import _is_known_delivery_platform

        assert _is_known_delivery_platform("google_chat") is True


# ── _standalone_send (out-of-process cron delivery) ──────────────────────


class _FakeAiohttpResponse:
    def __init__(self, status: int, payload, text_body: str = ""):
        self.status = status
        self._payload = payload
        self._text = text_body or (str(payload) if payload is not None else "")

    async def json(self):
        return self._payload

    async def text(self):
        return self._text

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return None


class _FakeAiohttpSession:
    def __init__(self, scripts):
        self._scripts = list(scripts)
        self.calls: list[tuple[str, dict]] = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return None

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        if not self._scripts:
            raise AssertionError(f"No scripted response for POST {url}")
        return self._scripts.pop(0)


def _install_fake_aiohttp(monkeypatch, session):
    fake_aiohttp = types.SimpleNamespace(
        ClientSession=lambda timeout=None, **kwargs: session,
        ClientTimeout=lambda total=None: None,
    )
    monkeypatch.setitem(sys.modules, "aiohttp", fake_aiohttp)


def _install_fake_google_auth_transport(monkeypatch):
    fake_request_module = types.SimpleNamespace(Request=lambda: object())
    monkeypatch.setitem(sys.modules, "google.auth.transport", types.SimpleNamespace(requests=fake_request_module))
    monkeypatch.setitem(sys.modules, "google.auth.transport.requests", fake_request_module)


class TestGoogleChatStandaloneSend:

    @pytest.mark.asyncio
    async def test_standalone_send_refreshes_token_and_posts_message(
        self, monkeypatch, tmp_path
    ):
        sa_file = tmp_path / "sa.json"
        sa_file.write_text(json.dumps({
            "type": "service_account",
            "client_email": "bot@example.iam.gserviceaccount.com",
            "private_key": "fake",
            "token_uri": "https://example/token",
        }))
        monkeypatch.setenv("GOOGLE_CHAT_SERVICE_ACCOUNT_JSON", str(sa_file))

        fake_creds = MagicMock()
        fake_creds.token = "the-token"
        fake_creds.refresh = MagicMock(return_value=None)

        original = _gc_mod.service_account.Credentials.from_service_account_info
        _gc_mod.service_account.Credentials.from_service_account_info = MagicMock(
            return_value=fake_creds
        )
        try:
            _install_fake_google_auth_transport(monkeypatch)
            send_resp = _FakeAiohttpResponse(200, {"name": "spaces/AAA/messages/MMM"})
            session = _FakeAiohttpSession([send_resp])
            _install_fake_aiohttp(monkeypatch, session)

            result = await _gc_mod._standalone_send(
                PlatformConfig(enabled=True, extra={}),
                "spaces/AAAA-BBBB",
                "hello cron",
            )
        finally:
            _gc_mod.service_account.Credentials.from_service_account_info = original

        assert result == {
            "success": True,
            "message_id": "spaces/AAA/messages/MMM",
        }
        fake_creds.refresh.assert_called_once()
        assert len(session.calls) == 1
        url, kwargs = session.calls[0]
        assert url == "https://chat.googleapis.com/v1/spaces/AAAA-BBBB/messages"
        assert kwargs["headers"]["Authorization"] == "Bearer the-token"
        assert kwargs["json"] == {"text": "hello cron"}


@pytest.mark.parametrize("move", ("delete", "rename"))
def test_bot_id_cache_skips_a_deleted_or_renamed_profile_home(adapter, tmp_path, monkeypatch, move):
    """The bot-id cache write is best-effort: a dead profile home is skipped, never recreated (#155595 U3)."""
    import hermes_constants
    from tests.fixtures.dead_profile_home import dead_named_home

    home = dead_named_home(tmp_path, move)
    monkeypatch.setattr(hermes_constants, "get_hermes_home", lambda: home)
    adapter._save_cached_bot_id("users/123")  # never raises
    assert not home.exists()


@pytest.mark.parametrize("move", ("delete", "rename"))
def test_thread_count_store_skips_a_deleted_or_renamed_profile_home(tmp_path, move):
    """Counts stay in memory; the write never recreates the home (#155595 U3)."""
    from plugins.platforms.google_chat.adapter import _ThreadCountStore
    from tests.fixtures.dead_profile_home import dead_named_home

    home = dead_named_home(tmp_path, move)
    store = _ThreadCountStore(home / "google_chat_thread_counts.json")
    assert store.incr("spaces/a", "spaces/a/threads/t") == 0  # never raises
    assert store.incr("spaces/a", "spaces/a/threads/t") == 1
    assert not home.exists()

"""Google Chat supervisor reconnect: backoff and fatal-error classification.

Split out of ``test_google_chat.py`` to keep that file under the FILE_LINES
ratchet; the shared google-mock shim and adapter fixture live in the main
module (imported below for their side effects).
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

# Importing the main module installs the google-* mocks and pins
# GOOGLE_CHAT_AVAILABLE before the adapter import; ``_gc_mod`` is the adapter
# module under test.
from tests.gateway.test_google_chat import _base_config, _gc_mod
from plugins.platforms.google_chat.adapter import GoogleChatAdapter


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
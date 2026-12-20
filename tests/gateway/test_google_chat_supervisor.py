"""Google Chat supervisor reconnect: backoff and fatal-error classification.

Split out of ``test_google_chat.py`` to keep that file under the FILE_LINES
ratchet; the shared google-mock shim and adapter fixture live in the main
module (imported below for their side effects).
"""

import asyncio
import contextlib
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
    async def test_budget_exhaustion_degrades_to_slow_probing_and_keeps_retrying(
        self, adapter, monkeypatch
    ):
        """Exhausting the reconnect budget is not fatal: the supervisor keeps
        probing at the slow cadence forever instead of stopping for good.

        Regression for the qqbot bug class — after MAX_RECONNECT_ATTEMPTS the
        old code set a non-retryable ``pubsub_reconnect_exhausted`` fatal and
        returned, leaving the bot permanently dark until a human intervened.
        """
        from plugins.platforms.google_chat import adapter as gc_mod

        budget = gc_mod.GoogleChatAdapter._MAX_RECONNECT_ATTEMPTS
        slow_probe = gc_mod.GoogleChatAdapter._SLOW_PROBE_INTERVAL
        budget_exhausted = asyncio.Event()
        scheduled_delays: list[float] = []

        class _RecordingRandom:
            """Records each backoff's pre-jitter upper bound; skips the jitter."""

            def uniform(self, _low, high):
                scheduled_delays.append(high)
                if high >= slow_probe:
                    budget_exhausted.set()
                return high

            def random(self):
                return 0.0

        monkeypatch.setattr(gc_mod, "random", _RecordingRandom())

        _real_sleep = asyncio.sleep

        async def _instant(_delay, *_a, **_kw):
            # Yield once per backoff step: the supervisor no longer returns
            # after the budget, so without a yield its probe loop would never
            # hand control back to this test.
            await _real_sleep(0)

        monkeypatch.setattr(gc_mod.asyncio, "sleep", _instant)

        def _fail(*args, **kwargs):
            raise RuntimeError("stream died")
        adapter._subscriber.subscribe = _fail

        task = asyncio.create_task(adapter._run_supervisor())
        try:
            await asyncio.wait_for(budget_exhausted.wait(), timeout=10)
            supervisor_still_alive = not task.done()
        finally:
            adapter._shutting_down = True
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

        # The old give-up behavior: no fatal, and the supervisor kept probing.
        assert supervisor_still_alive
        assert adapter.has_fatal_error is False
        # The full backoff budget was consumed before degrading, and the
        # degraded cadence is the slow-probe interval (not further growth).
        assert len(scheduled_delays) >= budget
        assert scheduled_delays[-1] == slow_probe
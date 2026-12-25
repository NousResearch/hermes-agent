"""Reconnect resilience for the official Feishu/Lark WebSocket client.

Why this exists
---------------
``lark_oapi.ws.Client`` reconnects on its own (``_receive_message_loop`` →
``_reconnect`` → ``_try_connect``).  In that loop:

* endpoint discovery (``_get_conn_url``) does a synchronous
  ``requests.post(...)`` with **no timeout**, so a stalled network blocks the
  websocket event loop indefinitely;
* when the server pushes ``ReconnectCount = -1`` (the default), the SDK
  retries forever with no upper bound;
* when the SDK does give up (``ServerUnreachableException``) or hits a
  terminal ``ClientException``, the exception is raised inside a fire-and-forget
  task no one awaits — the websocket thread stays alive but dead, and the
  gateway never notices.

In all three cases the gateway process stays "healthy" from systemd's point of
view: the main asyncio loop keeps ticking (or is idle-waiting), so
``WatchdogSec`` never fires and the bot silently stops receiving messages until
someone restarts it.

What this module does
---------------------
``FeishuWSReconnectGuard`` wraps the SDK client *instance* (no third-party code
is modified) so that:

1. every reconnect attempt is bounded by ``asyncio.wait_for`` (default 30s);
2. the blocking endpoint-discovery HTTP POST gets a ``(connect, read)`` timeout
   (default 10s / 20s) by swapping the ``requests`` reference held by
   ``lark_oapi.ws.client`` — only that module is affected;
3. failures are counted; a successful connect resets the counter;
4. after ``max_consecutive_failures`` in a row the process exits via
   ``os._exit(1)`` so systemd's ``Restart=always`` can bring up a fresh
   gateway (injectable via ``exit_fn`` for tests);
5. reconnect progress/failures are reported to systemd via
   ``sd_notify(STATUS=...)`` so ``systemctl status`` shows the stall without
   digging through the journal.
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any, Callable, Optional, Tuple

logger = logging.getLogger(__name__)

#: Upper bound for a single reconnect attempt (discovery POST + WS handshake).
DEFAULT_ATTEMPT_TIMEOUT = 30.0
#: (connect, read) timeout injected into the SDK's endpoint-discovery POST.
DEFAULT_HTTP_TIMEOUT: Tuple[float, float] = (10.0, 20.0)
#: How many consecutive failed attempts before exiting for a systemd restart.
DEFAULT_MAX_CONSECUTIVE_FAILURES = 5
#: Pause before retrying after the SDK's own reconnect loop gives up.
DEFAULT_RETRY_DELAY = 30.0


def _notify_status(status: str) -> None:
    """Best-effort ``sd_notify(STATUS=...)``; never raises."""
    try:
        from gateway.systemd_notify import notify

        notify(f"STATUS={status}")
    except Exception:
        logger.debug("[Feishu] sd_notify STATUS update failed", exc_info=True)


class _RequestsProxy:
    """Proxy over ``requests`` that defaults ``post`` to a bounded timeout."""

    def __init__(self, module: Any, timeout: Tuple[float, float]):
        self._module = module
        self._timeout = timeout

    def post(self, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("timeout") is None:
            kwargs["timeout"] = self._timeout
        return self._module.post(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._module, name)


def install_http_timeout(
    ws_client_module: Any, timeout: Tuple[float, float] = DEFAULT_HTTP_TIMEOUT
) -> Callable[[], None]:
    """Bound the ``requests.post`` calls made by ``lark_oapi.ws.client``.

    Returns a restore callable.  Only the module-level ``requests`` reference
    inside ``lark_oapi.ws.client`` is swapped, so other users of ``requests``
    in the process are unaffected.
    """
    original = getattr(ws_client_module, "requests", None)
    if original is None:
        return lambda: None
    if isinstance(original, _RequestsProxy):
        return lambda: None  # already installed process-wide

    proxy = _RequestsProxy(original, timeout)
    ws_client_module.requests = proxy

    def restore() -> None:
        try:
            if getattr(ws_client_module, "requests", None) is proxy:
                ws_client_module.requests = original
        except Exception:
            logger.debug(
                "[Feishu] Failed to restore requests module patch", exc_info=True
            )

    return restore


class FeishuWSReconnectGuard:
    """Bound Feishu WebSocket reconnect attempts and self-heal on failure."""

    def __init__(
        self,
        client: Any,
        *,
        attempt_timeout: float = DEFAULT_ATTEMPT_TIMEOUT,
        max_consecutive_failures: int = DEFAULT_MAX_CONSECUTIVE_FAILURES,
        retry_delay: float = DEFAULT_RETRY_DELAY,
        exit_fn: Optional[Callable[[int], Any]] = None,
        status_fn: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._client = client
        self.attempt_timeout = max(0.1, float(attempt_timeout))
        self.max_consecutive_failures = max(1, int(max_consecutive_failures))
        self.retry_delay = max(0.0, float(retry_delay))
        self._exit_fn = exit_fn or os._exit
        self._status_fn = status_fn or _notify_status
        self.consecutive_failures = 0
        self.total_attempts = 0
        self.exit_triggered = False
        self._installed = False
        self._originals: dict[str, Any] = {}

    # ------------------------------------------------------------------ hooks
    def install(self) -> bool:
        """Wrap ``_try_connect``/``_reconnect`` on the client instance."""
        if self._installed:
            return False
        original_try_connect: Any = getattr(self._client, "_try_connect", None)
        original_reconnect: Any = getattr(self._client, "_reconnect", None)
        if not callable(original_try_connect) or not callable(original_reconnect):
            logger.warning(
                "[Feishu] lark_oapi ws client lacks _try_connect/_reconnect; "
                "cannot bound reconnect attempts (SDK API changed?)"
            )
            return False

        self._originals = {
            "_try_connect": original_try_connect,
            "_reconnect": original_reconnect,
        }
        guard = self

        async def bounded_try_connect(cnt: int) -> bool:
            guard.total_attempts += 1
            attempt = cnt + 1
            guard._emit_status(f"Feishu WebSocket reconnecting (attempt {attempt})")
            try:
                ok = await asyncio.wait_for(
                    original_try_connect(cnt), timeout=guard.attempt_timeout
                )
            except asyncio.CancelledError:
                raise
            except asyncio.TimeoutError:
                guard._record_failure(
                    f"reconnect attempt {attempt} timed out after {guard.attempt_timeout:g}s"
                )
                return False
            except Exception as exc:
                # Terminal SDK errors (ClientException, ...) would otherwise kill
                # the reconnect task silently.  Count them and let the reconnect
                # wrapper decide whether to keep trying or exit for a restart.
                guard._record_failure(f"reconnect attempt {attempt} raised: {exc}")
                return False

            if ok:
                guard._record_success(attempt)
            else:
                guard._record_failure(f"reconnect attempt {attempt} failed")
            return ok

        async def bounded_reconnect() -> None:
            while True:
                try:
                    return await original_reconnect()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    guard._record_failure(f"SDK reconnect loop gave up: {exc}")
                    await asyncio.sleep(guard.retry_delay)

        try:
            setattr(self._client, "_try_connect", bounded_try_connect)
            setattr(self._client, "_reconnect", bounded_reconnect)
        except Exception:
            logger.warning(
                "[Feishu] Could not install reconnect guard on lark_oapi ws client",
                exc_info=True,
            )
            return False
        self._installed = True
        return True

    def uninstall(self) -> None:
        if not self._installed:
            return
        for name, original in self._originals.items():
            try:
                setattr(self._client, name, original)
            except Exception:
                logger.debug("[Feishu] Failed to restore %s", name, exc_info=True)
        self._originals = {}
        self._installed = False

    # --------------------------------------------------------------- internal
    def _emit_status(self, status: str) -> None:
        try:
            self._status_fn(status)
        except Exception:
            logger.debug("[Feishu] status callback failed", exc_info=True)

    def _record_success(self, attempt: int) -> None:
        was_failing = self.consecutive_failures > 0
        self.consecutive_failures = 0
        if was_failing:
            logger.info("[Feishu] WebSocket reconnect succeeded on attempt %d", attempt)
            self._emit_status("Feishu WebSocket reconnected")

    def _record_failure(self, reason: str) -> None:
        self.consecutive_failures += 1
        logger.error(
            "[Feishu] WebSocket %s (consecutive failures: %d/%d)",
            reason,
            self.consecutive_failures,
            self.max_consecutive_failures,
        )
        self._emit_status(
            f"Feishu WebSocket reconnect failing: {reason} "
            f"({self.consecutive_failures}/{self.max_consecutive_failures})"
        )
        if self.consecutive_failures >= self.max_consecutive_failures:
            self._exit_for_restart(reason)

    def _exit_for_restart(self, reason: str) -> None:
        if self.exit_triggered:
            return
        self.exit_triggered = True
        logger.critical(
            "[Feishu] WebSocket reconnect failed %d consecutive times (%s); "
            "exiting so systemd can restart the gateway",
            self.consecutive_failures,
            reason,
        )
        self._emit_status("Feishu WebSocket reconnect exhausted; exiting for restart")
        try:
            self._exit_fn(1)
        except Exception:
            logger.debug("[Feishu] exit_fn raised", exc_info=True)

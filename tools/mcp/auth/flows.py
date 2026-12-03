from __future__ import annotations

import asyncio
import contextvars
import logging
import secrets
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator
from urllib.parse import parse_qs, urlparse

from mcp.shared.auth import OAuthMetadata
from pydantic import AnyHttpUrl

logger = logging.getLogger(__name__)

DEVICE_GRANT = "urn:ietf:params:oauth:grant-type:device_code"


class DeviceOAuthMetadata(OAuthMetadata):
    authorization_endpoint: AnyHttpUrl | None = None
    device_authorization_endpoint: AnyHttpUrl


@contextmanager
def contextvar_set(var: contextvars.ContextVar, value) -> Iterator[None]:
    token = var.set(value)
    try:
        yield
    finally:
        var.reset(token)


def exception_message(exc: BaseException) -> str:
    return str(exc) or type(exc).__name__


@dataclass
class DashboardOAuthFlow:
    flow_id: str
    server_name: str
    hermes_home: str
    redirect_uri: str
    reconnect_live: bool = False
    persist_config: bool = True
    created_at: float = field(default_factory=time.time)
    status: str = "starting"
    authorization_url: str | None = None
    error: str | None = None
    tools: list[dict] = field(default_factory=list)
    discovery_error: str = ""
    cancelled: bool = field(default=False, init=False)
    expected_state: str | None = field(default=None, init=False)
    _callback: tuple[str, str | None, str | None] | None = field(default=None, init=False, repr=False)
    _callback_error: str | None = field(default=None, init=False, repr=False)
    _authorization_ready: threading.Event = field(default_factory=threading.Event, init=False, repr=False)
    _callback_ready: threading.Event = field(default_factory=threading.Event, init=False, repr=False)
    _worker_done: threading.Event = field(default_factory=threading.Event, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    async def publish_authorization_url(self, url: str) -> None:
        state = parse_qs(urlparse(url).query).get("state", [None])[0]
        if not state:
            raise ValueError("OAuth authorization URL did not include state")
        with self._lock:
            if self.cancelled:
                raise RuntimeError("OAuth flow already ended: cancelled by user")
            if self.status in {"approved", "error"}:
                self._reopen_ended_attempt()
            self.expected_state = state
            self.authorization_url = url
            self.status = "authorization_required"
            self._authorization_ready.set()

    def _reopen_ended_attempt(self) -> None:
        logger.info(
            "MCP OAuth: dashboard flow %s for '%s' ended (%s); re-minting for the next attempt",
            self.flow_id,
            self.server_name,
            self.status,
        )
        self.authorization_url = None
        self.expected_state = None
        self._callback = None
        self._callback_error = None
        self._callback_ready.clear()
        self.error = None
        self.status = "starting"

    async def wait_for_authorization_url(self, timeout: float = 30.0) -> str:
        if not await asyncio.to_thread(self._authorization_ready.wait, timeout):
            raise TimeoutError("Timed out waiting for MCP authorization URL")
        if not self.authorization_url:
            raise RuntimeError(self.error or "MCP OAuth flow ended before authorization")
        return self.authorization_url

    def deliver_callback(
        self, *, code: str | None, state: str | None, error: str | None, iss: str | None = None
    ) -> None:
        with self._lock:
            if self._callback_ready.is_set():
                raise ValueError("OAuth callback already received")
            if self.expected_state is None or state is None or not secrets.compare_digest(self.expected_state, state):
                raise ValueError("OAuth callback state mismatch")
            if error:
                self._callback_error = error
            elif code:
                self._callback = (code, state, iss)
            else:
                self._callback_error = "OAuth callback did not include code or error"
            self._callback_ready.set()

    async def wait_for_callback(self, timeout: float = 300.0) -> tuple[str, str | None, str | None]:
        if not await asyncio.to_thread(self._callback_ready.wait, timeout):
            raise TimeoutError("Timed out waiting for MCP OAuth callback")
        if self._callback_error:
            raise RuntimeError(f"OAuth authorization failed: {self._callback_error}")
        if self._callback is None:
            raise RuntimeError(
                f"MCP OAuth flow for '{self.server_name}' ended without an authorization code "
                f"(status={self.status}, error={self.error!r})"
            )
        return self._callback

    def mark_approved(self) -> None:
        with self._lock:
            if self.status == "error":
                raise RuntimeError("OAuth flow already ended")
            self.status = "approved"
            self.error = None

    def mark_error(self, error: str, *, cancelled: bool = False) -> None:
        with self._lock:
            self.cancelled = self.cancelled or cancelled
            if self.status in {"approved", "error"}:
                return
            self.status = "error"
            self.error = error or "MCP OAuth flow failed before the callback was received (empty error message)"
            if self._callback is None and self._callback_error is None:
                self._callback_error = self.error
            self._authorization_ready.set()
            self._callback_ready.set()

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "flow_id": self.flow_id,
                "server_name": self.server_name,
                "status": self.status,
                "authorization_url": self.authorization_url,
                "error": self.error,
            }

    def mark_worker_done(self) -> None:
        self._worker_done.set()

    @property
    def worker_done(self) -> bool:
        return self._worker_done.is_set()


_current_dashboard_flow: contextvars.ContextVar[DashboardOAuthFlow | None] = contextvars.ContextVar(
    "mcp_dashboard_oauth_flow", default=None
)


def dashboard_oauth_flow(flow: DashboardOAuthFlow):
    return contextvar_set(_current_dashboard_flow, flow)


def get_dashboard_oauth_flow() -> DashboardOAuthFlow | None:
    return _current_dashboard_flow.get()

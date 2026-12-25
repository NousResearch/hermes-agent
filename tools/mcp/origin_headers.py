"""Scope, mint and stamp ``X-Origin-*`` headers for control-plane tool calls.

Split out of :mod:`tools.mcp.handlers` so the transport file gains one optional
parameter instead of an attestation dependency. The contract itself — preimage,
HMAC, field semantics — lives in :mod:`gateway.origin_attestation`.

Scoping is deliberately narrow: only the control-plane MCP server, and only the
tool call that submits a job. Every other MCP server on the host sees exactly the
traffic it saw before, and an attestation is never spent on a call the plane
does not read headers for.

Why a request hook instead of ``client.headers``: the ``httpx.AsyncClient`` behind
an MCP HTTP transport is long-lived and shared by every conversation the gateway
serves. Writing this turn's identity onto it would attach one conversation's
address to another conversation's call — a misroute, which is the exact failure
the header channel exists to prevent. The MCP SDK builds and sends its own
``Request`` objects, so a per-request ``headers=`` argument is not reachable from
the tool handler either; the ``request`` event hook is the one place that sees
each individual POST.

Why the headers ride an attribute and not a ``ContextVar``: for Streamable HTTP
the POST is issued by the session task the SDK spawned when the session opened,
not by the task that runs the tool call, so a ``ContextVar`` set in the handler is
invisible to the hook. The handler therefore publishes the headers on the server
object for the duration of one call, under a per-server lock, and clears them in
a ``finally`` — a stale attestation on the next call is a misroute, so the slot is
never left populated.
"""

from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from typing import Any, Mapping, Optional

from gateway.origin_attestation import build_origin_headers

logger = logging.getLogger(__name__)

# Only these MCP servers ever receive origin headers. Overridable for renamed
# deployments and tests via a comma-separated env var.
DEFAULT_ORIGIN_SERVERS = frozenset({"control-plane"})
ORIGIN_SERVERS_ENV = "HERMES_ORIGIN_ATTESTATION_SERVERS"

# The dispatching tool, and the op that actually creates a job. The plane reads
# the headers at `agents.job_submit`; minting on anything else would spend a
# single-use attestation for nothing.
ORIGIN_TOOL_NAMES = frozenset({"jsbc_call"})
ORIGIN_OPS = frozenset({"agents.job_submit"})

# Attribute the tool handler publishes this call's headers on, and the lock that
# keeps two attested calls from interleaving on one server.
_PENDING_ATTR = "_pending_origin_headers"
_LOCK_ATTR = "_origin_call_lock"

_ORIGIN_HEADER_PREFIX = "x-origin-"


def _origin_servers() -> frozenset:
    raw = (os.environ.get(ORIGIN_SERVERS_ENV) or "").strip()
    if not raw:
        return DEFAULT_ORIGIN_SERVERS
    return frozenset(part.strip() for part in raw.split(",") if part.strip())


def _extract_op(args: Optional[Mapping[str, Any]]) -> str:
    if not isinstance(args, Mapping):
        return ""
    op = args.get("op")
    return op.strip() if isinstance(op, str) else ""


def should_mint_origin(
    server_name: str,
    tool_name: str,
    args: Optional[Mapping[str, Any]] = None,
) -> bool:
    """Whether this specific outbound call should carry an origin attestation.

    ``args`` is consulted for the *op name only* — routing identity itself is
    never taken from tool arguments, which is the whole point of the channel.
    """
    if server_name not in _origin_servers():
        return False
    if tool_name not in ORIGIN_TOOL_NAMES:
        return False
    return _extract_op(args) in ORIGIN_OPS


def mint_origin_headers_for_call(
    server_name: str,
    tool_name: str,
    args: Optional[Mapping[str, Any]] = None,
) -> dict[str, str]:
    """Return freshly minted headers for this call, or ``{}``.

    Never raises. A fresh nonce is minted per call; the result is single-use and
    must not be cached.
    """
    try:
        if not should_mint_origin(server_name, tool_name, args):
            return {}
        headers = build_origin_headers()
        if headers:
            logger.debug(
                "origin attestation: minted %d X-Origin-* headers for %s/%s",
                len(headers),
                server_name,
                tool_name,
            )
        else:
            logger.warning(
                "origin attestation: scoped to mint for %s/%s but built 0 headers"
                " — an attested control plane will refuse this submit",
                server_name,
                tool_name,
            )
        return headers
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning(
            "origin attestation: mint failed for %s/%s (%s)"
            " — an attested control plane will refuse this submit",
            server_name,
            tool_name,
            exc,
            exc_info=True,
        )
        return {}


@asynccontextmanager
async def origin_call_scope(server: Any, headers: Optional[Mapping[str, str]]):
    """Publish *headers* for the one tool call made inside this block.

    Holding the per-server lock for the lifetime of an attested call is what
    makes a single pending slot safe when ``supports_parallel_tool_calls`` lets
    ordinary calls overlap: two conversations dispatching at once would otherwise
    be able to swap attestations (one job's result delivered to the other's
    conversation) or lose one entirely. Only attestable calls — a job submit —
    are serialised; everything else keeps running in parallel.
    """
    if not headers:
        yield
        return
    lock = getattr(server, _LOCK_ATTR, None)
    if lock is None:
        # No await between getattr and setattr: cannot race inside one loop.
        lock = asyncio.Lock()
        setattr(server, _LOCK_ATTR, lock)
    async with lock:
        setattr(server, _PENDING_ATTR, dict(headers))
        try:
            yield
        finally:
            setattr(server, _PENDING_ATTR, None)


def make_origin_request_hook(server: Any):
    """Build an ``httpx`` request hook that stamps the per-call headers.

    Reads the slot :func:`origin_call_scope` publishes for the call in flight.
    Only the JSON-RPC ``tools/call`` POST is stamped: an ``initialize`` handshake
    or a session GET must not spend a single-use attestation. Any ``X-Origin-*``
    value already on the request is scrubbed first so a retried request object
    cannot carry the previous conversation's address.
    """

    async def _stamp_origin_headers(request) -> None:
        try:
            pending = getattr(server, _PENDING_ATTR, None)
            if not pending:
                return
            if request.method.upper() != "POST":
                return
            try:
                body = request.content or b""
            except Exception:  # health: allow BLE001 -- httpx raises RequestNotRead for an unread streaming body; unreadable means "not a tools/call"
                body = b""
            if b'"tools/call"' not in body:
                return
            for name in [
                key
                for key in request.headers
                if key.lower().startswith(_ORIGIN_HEADER_PREFIX)
            ]:
                del request.headers[name]
            for name, value in pending.items():
                request.headers[name] = value
        except Exception as exc:  # pragma: no cover - never break a call
            logger.warning(
                "origin attestation: header injection failed (%s)"
                " — request will go out unattested",
                exc,
                exc_info=True,
            )

    return _stamp_origin_headers

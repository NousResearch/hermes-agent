"""Single-port ingress for the API server and the Webapp.

A self-hosted Hermes deployment normally exposes two HTTP listeners: the API
server (``8642`` by default) and the Webapp/dashboard listener (``9120``). A
reverse proxy or tunnel usually exposes one hostname and port per upstream, so
operators either publish two hostnames or put a path router in front of Hermes.

This module is that router, as a small asyncio TCP proxy. It inspects the first
HTTP request line (and the credential headers) to choose an upstream, then
forwards bytes unchanged in both directions, so WebSocket upgrades and streaming
responses keep working.

Run it next to an existing gateway::

    python -m hermes_cli.single_port --api 127.0.0.1:8642 --web 127.0.0.1:9120

Routing rules, in order:

* ``/health`` and ``/v1/*`` go to the API server.
* API-credential requests (``Authorization: Bearer ...`` or ``X-Api-Key``) for
  ``/api/sessions``, ``/api/jobs``, ``/api/cron/*``, ``/api/model/*`` and
  ``/api/platforms`` go to the API server.
* everything else, including browser ``/api/sessions`` with cookies, goes to the
  Webapp.

``/api/sessions`` exists on both surfaces; splitting by credential is what keeps
the browser UI from receiving 401s while native clients still reach the API.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import sys
from collections.abc import Iterable, Mapping
from urllib.parse import urlsplit

logger = logging.getLogger("hermes.single_port")

DEFAULT_API = "127.0.0.1:8642"
DEFAULT_WEB = "127.0.0.1:9120"
DEFAULT_LISTEN = "127.0.0.1:9125"

API_PATHS = ("/health", "/v1/")
API_CREDENTIAL_PATHS = (
    "/api/sessions",
    "/api/jobs",
    "/api/cron/",
    "/api/model/",
    "/api/platforms",
)

_HEADER_LIMIT = 64 * 1024


def parse_request_line(line: bytes) -> tuple[str, str] | None:
    """``(method, request-target)`` from a request line, or None when malformed."""
    try:
        parts = line.decode("latin-1").split(" ")
    except UnicodeDecodeError:  # latin-1 never fails, kept for clarity
        return None
    if len(parts) < 2 or not parts[0] or not parts[1]:
        return None
    return parts[0], parts[1]


def parse_headers(block: bytes) -> dict[str, str]:
    """Lower-cased header map from an HTTP header block (last value wins)."""
    headers: dict[str, str] = {}
    for raw in block.split(b"\r\n")[1:]:
        if not raw:
            continue
        name, sep, value = raw.partition(b":")
        if not sep:
            continue
        headers[name.decode("latin-1").strip().lower()] = value.decode(
            "latin-1"
        ).strip()
    return headers


def has_api_credential(headers: Mapping[str, str]) -> bool:
    """True when the request carries a Bearer token or an X-Api-Key."""
    authorization = headers.get("authorization", "").strip()
    if authorization.lower().startswith("bearer ") and authorization[7:].strip():
        return True
    return bool(headers.get("x-api-key", "").strip())


def _matches(path: str, prefix: str) -> bool:
    """Exact match, or a directory prefix (``/v1/`` matches ``/v1/models``)."""
    return path == prefix or (prefix.endswith("/") and path.startswith(prefix))


def route_target(
    target: str,
    headers: Mapping[str, str],
    *,
    api_paths: Iterable[str] = API_PATHS,
    api_credential_paths: Iterable[str] = API_CREDENTIAL_PATHS,
) -> str:
    """Return ``"api"`` or ``"web"`` for one request target and its headers."""
    if target.startswith(("http://", "https://")):
        path = urlsplit(target).path or "/"
    else:
        path = target.split("?", 1)[0] or "/"
    if any(_matches(path, prefix) for prefix in api_paths):
        return "api"
    if has_api_credential(headers):
        if any(_matches(path, prefix) for prefix in api_credential_paths):
            return "api"
    return "web"


async def _pump(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    except (ConnectionError, asyncio.CancelledError):
        pass
    finally:
        with contextlib.suppress(Exception):
            writer.close()


class SinglePortRouter:
    """TCP path router: one listener, two HTTP upstreams."""

    def __init__(
        self,
        listen: tuple[str, int],
        api: tuple[str, int],
        web: tuple[str, int],
        *,
        api_paths: Iterable[str] = API_PATHS,
        api_credential_paths: Iterable[str] = API_CREDENTIAL_PATHS,
    ) -> None:
        self.listen = listen
        self.api = api
        self.web = web
        self.api_paths = tuple(api_paths)
        self.api_credential_paths = tuple(api_credential_paths)
        self._server: asyncio.AbstractServer | None = None

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle, *self.listen)
        logger.info(
            "single-port ingress on %s:%d -> api %s:%d web %s:%d",
            *self.listen,
            *self.api,
            *self.web,
        )

    @property
    def port(self) -> int:
        """The bound port (useful when ``listen`` used port 0)."""
        sockets = getattr(self._server, "sockets", None)
        assert sockets
        return int(sockets[0].getsockname()[1])

    async def serve_forever(self) -> None:
        if self._server is None:
            await self.start()
        assert self._server is not None
        async with self._server:
            await self._server.serve_forever()

    async def close(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def _handle(
        self, client_reader: asyncio.StreamReader, client_writer: asyncio.StreamWriter
    ) -> None:
        try:
            header = await asyncio.wait_for(
                client_reader.readuntil(b"\r\n\r\n"), timeout=30
            )
        except (TimeoutError, asyncio.IncompleteReadError, ConnectionError):
            client_writer.close()
            return
        if len(header) > _HEADER_LIMIT:
            client_writer.close()
            return
        first_line = header.split(b"\r\n", 1)[0]
        request = parse_request_line(first_line)
        if request is None:
            client_writer.close()
            return
        _method, target = request
        upstream = (
            self.api
            if route_target(
                target,
                parse_headers(header),
                api_paths=self.api_paths,
                api_credential_paths=self.api_credential_paths,
            )
            == "api"
            else self.web
        )
        try:
            upstream_reader, upstream_writer = await asyncio.open_connection(*upstream)
        except OSError as exc:
            logger.warning("upstream %s:%d unavailable: %s", *upstream, exc)
            client_writer.close()
            return
        try:
            upstream_writer.write(header)
            await upstream_writer.drain()
            async with asyncio.TaskGroup() as group:
                group.create_task(_pump(client_reader, upstream_writer))
                group.create_task(_pump(upstream_reader, client_writer))
        finally:
            with contextlib.suppress(Exception):
                upstream_writer.close()
            with contextlib.suppress(Exception):
                client_writer.close()


def _address(value: str) -> tuple[str, int]:
    host, sep, port = value.rpartition(":")
    if not sep or not host:
        raise argparse.ArgumentTypeError(f"expected host:port, got {value!r}")
    try:
        return host, int(port)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid port in {value!r}") from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Single-port ingress for the Hermes API server and Webapp"
    )
    parser.add_argument("--listen", type=_address, default=_address(DEFAULT_LISTEN))
    parser.add_argument("--api", type=_address, default=_address(DEFAULT_API))
    parser.add_argument("--web", type=_address, default=_address(DEFAULT_WEB))
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(message)s"
    )
    router = SinglePortRouter(args.listen, args.api, args.web)
    try:
        asyncio.run(router.serve_forever())
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())

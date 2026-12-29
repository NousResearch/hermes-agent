"""The gateway's internal RoomLink listener: the api_server's own room handlers, and nothing else.

Every request must present a room grant. There is no API key here, so nothing else can pass: the
api_server's "no key configured" allowance (tests, manual wiring) is closed by ``_check_auth``.
"""
from __future__ import annotations

import asyncio

from aiohttp import web

from gateway.config import PlatformConfig
from gateway.hosted_room_peer import ROOM_LINK_ROUTES
from gateway.platforms import api_server
from gateway.platforms.api_server_config_guard import config_unavailable_middleware
from gateway.platforms.api_server_room_grants import _room_grant_error_response


@web.middleware
async def _grant_required(request: web.Request, handler):
    if not api_server._room_grants._room_grant_token(request):
        return _room_grant_error_response(_openai_error=api_server._openai_error)
    return await handler(request)


class RoomLinkAdapter(api_server.APIServerAdapter):
    #: ``session_api_turn.check_api_settings``: sessions of a switched-off api_server stay off.
    room_turns_only = True

    def __init__(self, runner) -> None:
        super().__init__(PlatformConfig(enabled=True, extra={
            "key": "", "host": "127.0.0.1", "port": 0, "cors_origins": ""}))
        self.gateway_runner = runner

    def _check_auth(self, request: web.Request) -> web.Response:
        return self._auth_failed_response()

    def _write_runtime_status_safe(self, context: str, **kwargs) -> None:
        """Not a platform: ``api_server`` must not show as connected in the gateway status."""

    def _http_route_table(self) -> list[tuple]:
        return [row for row in super()._http_route_table() if row[:2] in ROOM_LINK_ROUTES]

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        self._app = web.Application(client_max_size=api_server.MAX_REQUEST_BYTES, middlewares=[
            _grant_required, config_unavailable_middleware, self._make_profile_prefix_middleware(),
            api_server.body_limit_middleware, api_server.security_headers_middleware])
        for method, path, handler in self._http_route_table():
            self._app.router.add_route(method, path, handler)
            self._app.router.add_route(method, f"/p/{{profile}}{path}", handler)
        self._runner = web.AppRunner(self._app)
        await self._runner.setup()
        self._site = web.TCPSite(self._runner, self._host, 0)
        await self._site.start()
        self._port = self._runner.addresses[0][1]
        self._mark_connected()
        self._track_background_task(asyncio.create_task(self._sweep_orphaned_runs()))
        return True

"""Meeting-notes routes: a read-only inventory of the profile's capture, hosted and joining-bot routes.

Read-only by contract (see ``speech.meetings.inventory``): no plugin loads, device probes, network,
config writes or recording. Auth is the shared session-token middleware every ``/api/*`` route uses.
"""

from typing import Optional

from fastapi import APIRouter, Request

from hermes_cli.web_routers._common import config_scoped_to_thread, http_failure
from hermes_cli.web_server_surface import surface
from speech.meetings.inventory import build_inventory, request_is_same_device

router = APIRouter()


@router.get("/api/meetings/routes")
async def get_meeting_routes(request: Request, profile: Optional[str] = None):
    """Which meeting routes this profile has: local capture vs hosted processing vs joining bot, with
    destinations, permissions and daemon disclosure. Only built-in Local Whisper on the requesting
    device is reported private; starting any route stays with that route's own consent flow."""
    client_host = request.client.host if request.client else None
    same_device = request_is_same_device(client_host, request.headers, surface(request.app.state))
    with http_failure("Meeting route inventory failed", 500, detail="Meeting route inventory failed."):
        return await config_scoped_to_thread(
            profile, lambda: build_inventory(profile=profile, same_device=same_device))

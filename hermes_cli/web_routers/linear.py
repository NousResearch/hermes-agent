"""Linear routes — live issue previews for Linear links in chat."""

import asyncio
import weakref
from typing import Optional

from fastapi import APIRouter, HTTPException

from hermes_cli import linear_issue_preview as _linear_issue_preview
from hermes_cli.web_routers._common import config_scoped_to_thread

router = APIRouter()

# Issue previews share the default executor with every other dashboard route, and a visible
# message can hold dozens of issue links. At most this many lookups hold a worker thread at once,
# so a slow or unreachable Linear never starves the rest of the dashboard.
LINEAR_ISSUE_MAX_CONCURRENT = 4
# One semaphore per event loop: an asyncio primitive is bound to the loop that first waits on it.
_linear_issue_slots: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]" = (
    weakref.WeakKeyDictionary()
)


def _linear_issue_semaphore() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    slots = _linear_issue_slots.get(loop)
    if slots is None:
        slots = asyncio.Semaphore(LINEAR_ISSUE_MAX_CONCURRENT)
        _linear_issue_slots[loop] = slots
    return slots


@router.get("/api/linear/issue")
async def linear_issue_preview_route(workspace: str = "", identifier: str = "", profile: Optional[str] = None):
    """Live state + hover-card metadata for a Linear issue link in chat.

    Resolved inside the requesting profile's home + secret scope with its ``LINEAR_API_KEY`` or the
    hosted Linear connector; cached and coalesced per profile in ``hermes_cli.linear_issue_preview``.
    400 on a malformed reference, 404 when the issue does not exist, belongs to another workspace,
    or Linear is not connected, 429 when Linear rate-limits or the preview budget is spent (with no
    earlier preview to answer from), 502 when Linear cannot answer.
    """
    try:
        _linear_issue_preview.validate_issue_ref(workspace, identifier)
        async with _linear_issue_semaphore():
            return await config_scoped_to_thread(
                profile, lambda: _linear_issue_preview.get_issue_preview(workspace, identifier)
            )
    except _linear_issue_preview.LinearPreviewError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.detail)

"""Contracts: ``preview.servers.*``, the Preview's dev-server controls (handlers in
``tui_gateway/methods_preview_servers.py``, logic in ``tools/preview_servers/``).

Every call names a folder (``cwd``); the backend resolves its checkout, so two lanes of one
repository are two separate server sets on two separate ports.
"""

from __future__ import annotations

from pydantic import Field

from .base import Params, Result, WireEnum
from .registry import method


class PreviewServerState(WireEnum):
    starting = "starting"
    ready = "ready"
    failed = "failed"


class PreviewRecipe(Result):
    """A launch command found in the checkout's project files; ``approved`` = the user ran it before."""

    id: str
    command: str
    cwd: str
    source: str
    approved: bool


class PreviewServer(Result):
    """``tools/preview_servers/servers.py::_row``."""

    id: str
    recipe_id: str
    command: str
    cwd: str
    url: str
    port: int
    lane: str
    state: PreviewServerState
    error: str = ""
    process_id: str
    exit_code: int | None = None
    log_tail: str = ""


class PreviewServersParams(Params):
    cwd: str
    profile: str | None = None


class PreviewServersResult(Result):
    checkout: str
    lane: str
    recipes: list[PreviewRecipe] = Field(default_factory=list)
    servers: list[PreviewServer] = Field(default_factory=list)


method("preview.servers.list", params=PreviewServersParams, result=PreviewServersResult,
       doc="The folder's checkout, its lane name, the launch commands its project files name and the servers "
           "started there. Reads only; nothing runs.")


class PreviewServersStartParams(Params):
    cwd: str
    recipe_id: str
    approve: bool = False
    profile: str | None = None


class PreviewServersStartResult(Result):
    """``approval_required`` = the command was never approved here: show ``recipe`` and resend with
    ``approve: true``. Otherwise ``server`` is the started (or already running) server."""

    approval_required: bool = False
    recipe: PreviewRecipe | None = None
    server: PreviewServer | None = None


method("preview.servers.start", params=PreviewServersStartParams, result=PreviewServersStartResult,
       doc="Start an approved launch command in the folder's checkout on that lane's own port.")


class PreviewServersRestartParams(Params):
    cwd: str
    server_id: str
    profile: str | None = None


class PreviewServersRestartResult(Result):
    server: PreviewServer


method("preview.servers.restart", params=PreviewServersRestartParams, result=PreviewServersRestartResult,
       doc="Stop and relaunch one server this checkout started.")


class PreviewServersStopParams(Params):
    cwd: str
    server_id: str | None = None
    profile: str | None = None


class PreviewServersStopResult(Result):
    stopped: int


method("preview.servers.stop", params=PreviewServersStopParams, result=PreviewServersStopResult,
       doc="Stop one server, or every server started for this checkout; never another lane's or chat's process.")

"""Owner-authenticated transport for signed jobs from saved gateway links."""
from __future__ import annotations

import asyncio
import contextvars
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI, HTTPException, Request, Response

from agent.runtime_scope import bind_profile_scope
from hermes_cli.profile_env import is_process_home
from hermes_cli.web_deps import late
from hermes_cli.web_server_profiles import _resolve_profile_dir
from tui_gateway.launch_profile_policy import activate_multi_profile_hosting


@asynccontextmanager
async def _lifespan(app: FastAPI):
    app.state.device_workers = None
    try:
        yield
    finally:
        workers = app.state.device_workers
        del app.state.device_workers
        if workers is not None:
            await workers.shutdown()


router = APIRouter(lifespan=_lifespan)
_require_token = late("_require_token")


def _prepare(profile: str):
    home = _resolve_profile_dir(profile)
    if not is_process_home(home):
        activate_multi_profile_hosting()
    with bind_profile_scope(home):
        from gateway.cluster import routes  # health: allow PLC0415 -- keep the tool stack off dashboard cold start
        return routes, contextvars.copy_context()


async def _body(request: Request, limit: int) -> bytes:
    length = request.headers.get("content-length", "0")
    if not length.isdecimal() or len(length) > 10 or int(length) > limit:
        raise HTTPException(400, "Invalid worker request length")
    expected = int(length)
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > expected:
            raise HTTPException(400, "Invalid worker request length")
        body.extend(chunk)
    if len(body) != expected:
        raise HTTPException(400, "Invalid worker request length")
    return bytes(body)


@router.get("/api/delegation/devices/worker/{path:path}")
@router.post("/api/delegation/devices/worker/{path:path}")
async def worker(request: Request, path: str, profile: str | None = None) -> Response:
    _require_token(request)
    if not profile or profile != profile.strip() or len(request.query_params.getlist("profile")) != 1:
        raise HTTPException(400, "Worker requests require one explicit profile")
    raw = request.scope.get("raw_path")
    if raw is not None and not raw.endswith(b"/worker/" + path.encode()):
        raise HTTPException(404)
    routes, context = await asyncio.to_thread(_prepare, profile)
    state = request.app.state
    if not hasattr(state, "device_workers"):
        raise HTTPException(503, "Device listener unavailable")
    if state.device_workers is None:
        state.device_workers = routes.ClusterRoutes(runner=getattr(state, "gateway_runner", None))
    workers = state.device_workers
    body = await _body(request, routes.MAX_BODY_BYTES)
    try:
        reply = await asyncio.create_task(workers.dispatch(request.method, path, request.headers, body), context=context)
    except routes.Rejected as exc:
        return Response(status_code=exc.status)
    return Response(reply.body, status_code=reply.status, headers=reply.headers, media_type="application/json")
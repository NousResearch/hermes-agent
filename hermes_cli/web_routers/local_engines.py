"""Local-engine dashboard routes: every registered engine's availability, status and models, plus the
per-engine actions (start/stop, load, eject, activate, add/remove a model).

Slow actions are jobs of kind ``engine-action`` in the local-models job table, so the pane's existing
poller (``/api/local-models/jobs``) shows them. Engines are profile-scoped (a plugin registers into the
profile that loaded it), so every engine lookup happens inside ``_config_profile_scope(profile)`` — and a
job body re-enters that scope itself, because the worker thread does not inherit the request's.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Any, Callable, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from agent.local_engine import EngineBusy, EngineUnavailable, LocalEngine
from agent.local_engine_registry import BUILTIN, engines, get_engine, qualify
from hermes_cli import config as config_mod
from hermes_cli.web_routers._common import _config_profile_scope
from hermes_cli.web_routers.local_models import (
    ServerActionBody, _SERVER_START_FAILED, _assign_default, _ensure_server, _finish, _job, _set_runtime_enabled,
    _spawn_job, _step,
)

logger = logging.getLogger(__name__)

router = APIRouter()

_JOB_KIND = "engine-action"


class AddModelBody(BaseModel):
    values: dict[str, Any] = {}


def _engine_or_404(name: str) -> LocalEngine:
    engine = get_engine(name)
    if engine is None:
        raise HTTPException(status_code=404, detail=f"unknown engine {name}")
    return engine


def _call_engine(profile: Optional[str], name: str, call: Callable[[LocalEngine], Any]) -> Any:
    """``call(engine)`` inside the profile scope, with the engine's user-facing errors as HTTP statuses."""
    with _config_profile_scope(profile):
        engine = _engine_or_404(name)
        try:
            return call(engine)
        except EngineBusy as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (EngineUnavailable, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except NotImplementedError as exc:
            raise HTTPException(status_code=400, detail=f"{name} does not support this action") from exc
        except Exception as exc:  # health: allow BLE001 -- plugin engine code: name it instead of a bare 500
            logger.exception("local engine %s call failed", name)
            raise HTTPException(status_code=500, detail=f"{name} failed: {exc}") from exc


def _engine_job(name: str, model_id: Optional[str], profile: Optional[str], thread: str,
                action: Callable[[dict[str, Any], LocalEngine], None]) -> dict[str, str]:
    """Spawn an ``engine-action`` job running ``action(job, engine)`` in ``profile``'s scope."""
    with _config_profile_scope(profile):
        _engine_or_404(name)
    job = _job(_JOB_KIND, name if model_id is None else qualify(name, model_id), model_id=model_id)

    def _run() -> None:
        # Worker threads do not inherit the request's profile scope; plugin engines live in it.
        with _config_profile_scope(profile):
            action(job, _engine_or_404(name))

    _spawn_job(job, thread, _run, fail_msg=f"engine {name} action failed: %s")
    return {"job_id": job["job_id"]}


def _guarded(fn: Callable[[], Any]) -> tuple[Any, str | None]:
    """``(fn(), None)``, or ``(None, message)`` — one failing engine call must not hide the rest."""
    try:
        return fn(), None
    except Exception as exc:  # health: allow BLE001 -- engine code is plugin code; the list never 500s
        logger.warning("local engine call failed: %s", exc, exc_info=True)
        return None, str(exc) or type(exc).__name__


def _engine_entry(engine: LocalEngine) -> dict[str, Any]:
    availability, e1 = _guarded(lambda: dataclasses.asdict(engine.availability()))
    status, e2 = _guarded(lambda: dataclasses.asdict(engine.status()))
    models, e3 = _guarded(lambda: [
        {**dataclasses.asdict(m), "qualified_id": qualify(engine.name, m.id)} for m in engine.list_models()
    ])
    form, e4 = _guarded(engine.add_model_form)
    entry: dict[str, Any] = {
        "name": engine.name, "display_name": engine.display_name,
        "availability": availability, "status": status, "models": models or [],
        "can_add_models": form is not None,
    }
    error = next((e for e in (e1, e2, e3, e4) if e), None)
    if error is not None:
        entry["error"] = error
    return entry


@router.get("/api/local-models/engines")
def local_engines(profile: Optional[str] = None):
    with _config_profile_scope(profile):
        return {"engines": [_engine_entry(engine) for engine in engines()]}


@router.post("/api/local-models/engines/{name}/server")
def local_engine_server(name: str, body: ServerActionBody, profile: Optional[str] = None):
    action = (body.action or "").strip().lower()
    if action not in ("start", "stop"):
        raise HTTPException(status_code=400, detail="action must be 'start' or 'stop'")
    verb = "Starting" if action == "start" else "Stopping"

    def _run(job: dict[str, Any], engine: LocalEngine) -> None:
        _step(job, action, f"{verb} {engine.display_name}")
        message = getattr(engine, action)()
        _finish(job, message or f"{engine.display_name} {action} done")

    return _engine_job(name, None, profile, f"lr-engine-{action}", _run)


@router.post("/api/local-models/engines/{name}/models/{model_id:path}/load")
def local_engine_load(name: str, model_id: str, profile: Optional[str] = None):
    def _run(job: dict[str, Any], engine: LocalEngine) -> None:
        _step(job, "loading", f"Loading {model_id}")
        _finish(job, engine.load(model_id) or f"{model_id} loaded")

    return _engine_job(name, model_id, profile, "lr-engine-load", _run)


@router.post("/api/local-models/engines/{name}/models/{model_id:path}/activate")
def local_engine_activate(name: str, model_id: str, profile: Optional[str] = None):
    qualified = qualify(name, model_id)

    def _run(job: dict[str, Any], engine: LocalEngine) -> None:
        if engine.name == BUILTIN:
            # Same as /activate: a llama.cpp default needs the managed server up and the runtime enabled.
            _ensure_server(job, config_mod.load_config(), model_id, fail_detail=_SERVER_START_FAILED,
                           skip_msg="activate rescan check skipped")
            _set_runtime_enabled(True)
        _assign_default(job, qualified)
        _finish(job, f"{qualified} is the default for new chats")

    return _engine_job(name, model_id, profile, "lr-engine-activate", _run)


@router.post("/api/local-models/engines/{name}/models/{model_id:path}/eject")
def local_engine_eject(name: str, model_id: str, profile: Optional[str] = None):
    message = _call_engine(profile, name, lambda engine: engine.eject(model_id))
    return {"ok": True, "message": message}


@router.get("/api/local-models/engines/{name}/add-model-form")
def local_engine_add_model_form(name: str, profile: Optional[str] = None):
    form = _call_engine(profile, name, lambda engine: engine.add_model_form())
    return {"form": None if form is None else dataclasses.asdict(form)}


@router.post("/api/local-models/engines/{name}/models")
def local_engine_add_model(name: str, body: AddModelBody, profile: Optional[str] = None):
    def _add(engine: LocalEngine) -> dict[str, Any]:
        model = engine.add_model(body.values)
        return {**dataclasses.asdict(model), "qualified_id": qualify(engine.name, model.id)}

    return {"model": _call_engine(profile, name, _add)}


@router.delete("/api/local-models/engines/{name}/models/{model_id:path}")
def local_engine_remove_model(name: str, model_id: str, profile: Optional[str] = None):
    message = _call_engine(profile, name, lambda engine: engine.remove_model(model_id))
    return {"ok": True, "message": message}

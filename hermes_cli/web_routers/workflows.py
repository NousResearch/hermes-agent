"""The Desktop workflow editor and its run controls."""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Any, Literal

from hermes_cli.web_models import CronJobCreate
from hermes_cli.web_server_cron import _create_cron_job_sync
from hermes_cli.web_server_profiles import _resolve_profile_dir
from hermes_cli.workflows.runner import dispatch, start
from hermes_cli.workflows.schedule import prepare
from hermes_cli.workflows.store import Conflict, Store
from hermes_constants import get_hermes_home

router = APIRouter(prefix="/api/workflows")


class RunInput(BaseModel):
    """JSON input for a manual run. An omitted payload becomes null."""
    payload: Any = None


class Schedule(BaseModel):
    """A schedule expression accepted by Hermes cron."""
    schedule: str


class Control(BaseModel):
    """A run-level action or a decision for a specific Approval step."""
    action: Literal["approve", "reject", "pause", "resume", "cancel"]
    step: str | None = None


def _store(profile: str | None) -> Store:
    """Resolve the request's profile, using the effective home for an implicit selector."""
    home = get_hermes_home() if profile in (None, "", "current") else _resolve_profile_dir(profile)
    return Store(home)


def _fail(exc):
    """Translate missing records, stale controls and invalid input into their HTTP responses."""
    if isinstance(exc, KeyError):
        raise HTTPException(404, "Workflow or run not found") from exc
    if isinstance(exc, Conflict):
        raise HTTPException(409, str(exc)) from exc
    raise HTTPException(422, str(exc)) from exc


@router.get("")
def definitions(profile: str | None = None):
    """List saved workflow definitions in the selected profile."""
    return _store(profile).definitions()


@router.put("")
def save(document: dict, profile: str | None = None):
    """Validate and save the definition that future runs will use."""
    try:
        return _store(profile).save(document)
    except ValueError as exc:
        _fail(exc)


@router.delete("/{workflow}")
def delete(workflow: str, profile: str | None = None):
    """Delete a saved definition while retaining its run history."""
    try:
        _store(profile).delete(workflow)
    except (KeyError, ValueError) as exc:
        _fail(exc)
    return {"deleted": workflow}


@router.get("/{workflow}/runs")
def history(workflow: str, profile: str | None = None):
    """List recent run summaries for one definition ID."""
    try:
        return _store(profile).history(workflow)
    except ValueError as exc:
        _fail(exc)


@router.post("/{workflow}/runs", status_code=202)
def run(workflow: str, body: RunInput, profile: str | None = None):
    """Admit a manual run and return its durable snapshot before background execution."""
    try:
        return start(_store(profile).root.parent, workflow, body.payload, "manual")[0]
    except (KeyError, ValueError) as exc:
        _fail(exc)


@router.get("/runs/{run_id}")
def detail(run_id: str, profile: str | None = None):
    """Return the run's frozen definition, node checkpoints and session references."""
    try:
        return _store(profile).read(run_id)
    except (KeyError, ValueError) as exc:
        _fail(exc)


@router.post("/runs/{run_id}/control")
def control(run_id: str, body: Control, profile: str | None = None):
    """Persist an operator decision and wake a worker if the run becomes runnable."""
    store = _store(profile)
    try:
        state = store.request(run_id, body.action, body.step)
        if state["status"] == "queued":
            dispatch(store.root.parent, run_id)
        return state
    except (KeyError, ValueError) as exc:
        _fail(exc)


@router.post("/{workflow}/schedule", status_code=201)
def schedule(workflow: str, body: Schedule, profile: str | None = None):
    """Register a standard no-agent cron job that admits runs of a saved workflow."""
    try:
        filename = prepare(_store(profile).root.parent, workflow, body.schedule)
    except (KeyError, ValueError) as exc:
        _fail(exc)
    return _create_cron_job_sync(CronJobCreate(
        name=f"Workflow · {workflow}", schedule=body.schedule, script=filename,
        no_agent=True, deliver="local"), profile)

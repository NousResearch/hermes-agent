"""The Desktop workflow editor and its run controls."""

from cron.jobs import parse_schedule
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field
from typing import Annotated, Any, Literal

from hermes_cli.web_host_terminal import request_allowed as host_terminal_allowed
from hermes_cli.web_models import CronJobCreate
from hermes_cli.web_server_cron import (
    _call_cron_for_profile,
    _create_cron_job_sync,
    _mutate_cron_for_profile,
)
from hermes_cli.active_sessions import _FileLock
from hermes_cli.web_server_profiles import _resolve_profile_dir
from hermes_cli.workflows.blocks import catalog
from hermes_cli.workflows.channels import channel_catalog
from hermes_cli.workflows.graph import PLUGIN_KINDS, parse
from hermes_cli.workflows.runner import dispatch, start
from hermes_cli.workflows.schedule import launcher_name, prepare
from hermes_cli.workflows.steps import import_script
from hermes_cli.workflows.store import Conflict, Store
from hermes_constants import get_hermes_home

router = APIRouter(prefix="/api/workflows")


class RunInput(BaseModel):
    """JSON input for a manual run. An omitted payload becomes null."""

    payload: Any = None
    trigger: str | None = None


class PinnedOutput(BaseModel):
    """Substitute a JSON output and its selected connection during an editor test."""

    port: str
    output: Any


class TestRunInput(RunInput):
    """An editor draft and optional inputs specific to one test run."""

    document: dict | None = None
    through: str | None = None
    pins: dict[str, PinnedOutput] = Field(default_factory=dict)


class Schedule(BaseModel):
    """A schedule expression accepted by Hermes cron."""

    schedule: str


class Control(BaseModel):
    """A run-level action or a decision for a specific Approval step."""

    action: Literal["approve", "reject", "pause", "resume", "cancel"]
    step: str | None = None
    iteration: int | None = Field(default=None, ge=0, strict=True)
    iteration_path: list[Annotated[int, Field(ge=0, strict=True)]] | None = Field(
        default=None, max_length=80
    )


def _store(profile: str | None) -> Store:
    """Resolve the request's profile, using the effective home for an implicit selector."""
    home = (
        get_hermes_home()
        if profile in (None, "", "current")
        else _resolve_profile_dir(profile)
    )
    return Store(home)


def _fail(exc):
    """Translate missing records, stale controls and invalid input into their HTTP responses."""
    if isinstance(exc, KeyError):
        raise HTTPException(404, "Workflow or run not found") from exc
    if isinstance(exc, Conflict):
        raise HTTPException(409, str(exc)) from exc
    raise HTTPException(422, str(exc)) from exc


def _can_author_scripts(request: Request) -> bool:
    """Use the existing host execution boundary for inline workflow code."""
    if getattr(request.state, "native_http_principal", None):
        return True
    from hermes_cli.web_server import _require_token
    from hermes_cli.web_server_surface import dashboard_workflows_enabled

    if dashboard_workflows_enabled(request.app.state):
        _require_token(request)
        return True
    return host_terminal_allowed(request.app.state)


def _refuse_script_author() -> None:
    """Explain how to open the editor from a session with host execution access."""
    raise HTTPException(
        403,
        "Editing scripts, channels or plugin blocks requires a local Desktop connection or an authorized browser editor",
    )


@router.get("/channels")
def workflow_channels(profile: str | None = None):
    """List configured messaging platforms without exposing addresses or credentials."""
    return channel_catalog(_store(profile).root.parent)


@router.get("/blocks")
def workflow_blocks(profile: str | None = None):
    """List descriptive fields only. Plugin code stays in the host."""
    return catalog(_store(profile).root.parent)


@router.get("")
def definitions(profile: str | None = None):
    """List saved workflow definitions in the selected profile."""
    return _store(profile).definitions()


@router.put("")
def save(document: dict, request: Request, profile: str | None = None):
    """Validate and save the definition that future runs will use."""
    try:
        if not _can_author_scripts(request):
            graph = parse(document)
            if any(
                step["kind"] in PLUGIN_KINDS | {"channel"}
                or (step["kind"] == "script" and "source" in step.get("config", {}))
                for step in graph.steps.values()
            ):
                _refuse_script_author()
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
        return start(
            _store(profile).root.parent,
            workflow,
            body.payload,
            "manual",
            trigger=body.trigger,
        )[0]
    except (KeyError, ValueError) as exc:
        _fail(exc)


@router.post("/{workflow}/test-runs", status_code=202)
def test_run(
    workflow: str, body: TestRunInput, request: Request, profile: str | None = None
):
    """Start an editor test; unsaved drafts use the host script editor's authorization."""
    if body.document is not None and not _can_author_scripts(request):
        raise HTTPException(
            403,
            "Workflow draft testing requires a local Desktop connection or an authorized Webapp",
        )
    store = _store(profile)
    try:
        state = store.admit_test(
            workflow,
            body.document,
            body.payload,
            body.through,
            {key: pin.model_dump() for key, pin in body.pins.items()},
            trigger=body.trigger,
        )
    except (KeyError, ValueError) as exc:
        _fail(exc)
    dispatch(store.root.parent, state["id"])
    return state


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
        state = store.request(
            run_id,
            body.action,
            body.step,
            iteration=body.iteration,
            iteration_path=body.iteration_path,
        )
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
    return _create_cron_job_sync(
        CronJobCreate(
            name=f"Workflow · {workflow}",
            schedule=body.schedule,
            script=filename,
            no_agent=True,
            deliver="local",
        ),
        profile,
    )


def _saved_schedule(store: Store, workflow: str, trigger: str) -> str:
    """Read the schedule from the saved trigger the operator is applying."""
    step = parse(store.definition(workflow)).steps.get(trigger)
    if step is None or step["kind"] != "schedule":
        raise KeyError(trigger)
    return step["config"]["schedule"].strip()


def _schedule_status(job: dict | None, expression: str) -> dict | None:
    """Compare the scheduler's normalized display without exposing its full job config."""
    if job is None:
        return None
    try:
        matches = job.get("schedule_display") == parse_schedule(expression)["display"]
    except ValueError:
        matches = False
    return {
        "id": job["id"],
        "enabled": job["enabled"],
        "schedule_display": job.get("schedule_display"),
        "matches": matches,
    }


def _linked_schedule(profile: str | None, filename: str) -> dict | None:
    """Find the one operator-managed cron job using this trigger's launcher."""
    jobs = [
        job
        for job in _call_cron_for_profile(profile, "list_jobs", include_disabled=True)
        if job.get("no_agent") and job.get("script") == filename
    ]
    if len(jobs) > 1:
        raise Conflict(
            "This trigger has multiple jobs. Keep one in Scheduled Jobs before applying changes."
        )
    return jobs[0] if jobs else None


@router.get("/{workflow}/schedule/{trigger}")
def schedule_details(workflow: str, trigger: str, profile: str | None = None):
    """Read the installed job separately from the saved workflow draft."""
    try:
        expression = _saved_schedule(_store(profile), workflow, trigger)
        installed = _linked_schedule(profile, launcher_name(workflow, trigger))
        return _schedule_status(installed, expression)
    except (KeyError, ValueError) as exc:
        _fail(exc)


@router.put("/{workflow}/schedule/{trigger}")
def apply_schedule(workflow: str, trigger: str, profile: str | None = None):
    """Create or update the job without duplicating it on retries."""
    store = _store(profile)
    try:
        store.definition(workflow)
        with _FileLock(store.root / ".triggers.lock"):
            expression = _saved_schedule(store, workflow, trigger)
            filename = prepare(store.root.parent, workflow, expression, trigger=trigger)
            existing = _linked_schedule(profile, filename)
            if existing is not None:
                status = _schedule_status(existing, expression)
                if status is not None and status["matches"]:
                    return existing
                return _mutate_cron_for_profile(
                    profile, "update_job", existing["id"], {"schedule": expression}
                )
            return _create_cron_job_sync(
                CronJobCreate(
                    name=f"Workflow · {workflow} · {trigger}",
                    schedule=expression,
                    script=filename,
                    no_agent=True,
                    deliver="local",
                ),
                profile,
            )
    except (KeyError, ValueError) as exc:
        _fail(exc)


@router.get("/{workflow}/scripts/{step_id}")
def script_source(
    workflow: str, step_id: str, request: Request, profile: str | None = None
):
    """Read only a file already referenced by a saved Script step in this profile."""
    if not _can_author_scripts(request):
        _refuse_script_author()
    store = _store(profile)
    try:
        document = store.definition(workflow)
        step = next(
            (node for node in document["scenario"]["steps"] if node["id"] == step_id),
            None,
        )
        if (
            step is None
            or step["kind"] != "script"
            or "file" not in step.get("config", {})
        ):
            raise KeyError(step_id)
        return import_script(store.root.parent, step["config"]["file"])
    except FileNotFoundError as exc:
        raise HTTPException(
            404, "The script file is missing from this profile"
        ) from exc
    except (KeyError, ValueError) as exc:
        _fail(exc)

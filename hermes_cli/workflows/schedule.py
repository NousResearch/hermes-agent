"""Connect saved workflows to the existing no-agent cron scheduler."""

from pathlib import Path
import hashlib
import json

from utils.files import atomic_write_text
from .graph import identifier, json_text
from .store import Store


def launcher_name(workflow: str, trigger: str | None = None) -> str:
    """Keep one stable scheduler launcher for each workflow trigger."""
    if trigger is None:
        return f"hermes-workflow-{identifier(workflow)}.py"
    key = hashlib.sha256(
        json_text([identifier(workflow), identifier(trigger)]).encode()
    ).hexdigest()[:32]
    return f"hermes-workflow-trigger-{key}.py"


def launcher_targets(home: Path) -> dict[str, dict]:
    """Index installed launcher names by their saved workflow and entry node."""
    targets = {}
    for document in Store(home).definitions():
        workflow = document["id"]
        target = {"id": workflow, "name": document["name"]}
        targets[launcher_name(workflow)] = target
        for step in document["scenario"]["steps"]:
            if step["kind"] == "schedule":
                targets[launcher_name(workflow, step["id"])] = {
                    **target,
                    "trigger": step["id"],
                }
    return targets


def prepare(
    home: Path, workflow: str, schedule: str, *, trigger: str | None = None
) -> str:
    """Validate the schedule and return the profile-local cron launcher filename.

    The same workflow can reuse its generated launcher across cron jobs.
    The launcher derives the owner home from its installed location.
    """
    from cron.jobs import parse_schedule

    workflow = identifier(workflow)
    parse_schedule(schedule)
    Store(home).definition(workflow)
    scripts = home / "scripts"
    scripts.mkdir(mode=0o700, parents=True, exist_ok=True)
    filename = launcher_name(workflow, trigger)
    trigger_arg = f", trigger={trigger!r}" if trigger is not None else ""
    body = (
        "# Hermes Workflows schedule entry point\n"
        "from pathlib import Path\n"
        "from hermes_cli.workflows.schedule import admit_scheduled\n"
        f"admit_scheduled(Path(__file__).resolve().parent.parent, {workflow!r}{trigger_arg})\n"
    )
    path = scripts / filename
    if path.is_symlink():
        raise ValueError(
            f"Existing script {filename} conflicts with this workflow schedule"
        )
    try:
        existing = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        atomic_write_text(path, body, create_mode=0o600, fsync_dir=True)
    else:
        if existing != body:
            raise ValueError(
                f"Existing script {filename} conflicts with this workflow schedule"
            )
    return filename


def admit_scheduled(home: Path, workflow: str, *, trigger: str | None = None) -> None:
    """Commit a queued run and print its ID for the cron job's output.

    The launcher can then exit. The owning gateway picks up the run on a
    maintenance tick, including after a restart.
    """
    run, _created = Store(home).admit(workflow, None, "schedule", trigger=trigger)
    print(json.dumps({"workflow": workflow, "run_id": run["id"]}))

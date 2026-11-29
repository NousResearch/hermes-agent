"""Connect saved workflows to the existing no-agent cron scheduler."""

from pathlib import Path
import json

from utils.files import atomic_write_text
from .graph import identifier
from .store import Store


def prepare(home: Path, workflow: str, schedule: str) -> str:
    """Validate the schedule and return the profile-local cron launcher filename.

    The same workflow can reuse its generated launcher across cron jobs.
    The launcher derives the owner home from its installed location.
    """
    from cron.jobs import parse_schedule

    workflow = identifier(workflow)
    parse_schedule(schedule)
    store = Store(home)
    if not any(doc["id"] == workflow for doc in store.definitions()):
        raise KeyError(workflow)
    scripts = home / "scripts"
    scripts.mkdir(mode=0o700, parents=True, exist_ok=True)
    filename = f"hermes-workflow-{workflow}.py"
    body = ("# Hermes Workflows schedule entry point\n"
            "from pathlib import Path\n"
            "from hermes_cli.workflows.schedule import admit_scheduled\n"
            f"admit_scheduled(Path(__file__).resolve().parent.parent, {workflow!r})\n")
    path = scripts / filename
    if path.is_symlink():
        raise ValueError(f"Existing script {filename} conflicts with this workflow schedule")
    try:
        existing = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        atomic_write_text(path, body, create_mode=0o600, fsync_dir=True)
    else:
        if existing != body:
            raise ValueError(f"Existing script {filename} conflicts with this workflow schedule")
    return filename


def admit_scheduled(home: Path, workflow: str) -> None:
    """Commit a queued run and print its ID for the cron job's output.

    The launcher can then exit. The owning gateway picks up the run on a
    maintenance tick, including after a restart.
    """
    run, _created = Store(home).admit(workflow, None, "schedule")
    print(json.dumps({"workflow": workflow, "run_id": run["id"]}))

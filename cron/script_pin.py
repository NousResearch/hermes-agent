from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path
from typing import Any, NamedTuple, Optional, TypedDict

from hermes_constants import get_hermes_home

APPROVED_SCRIPTS = "approved_scripts"
SCRIPT_FIELDS = ("script", "monitor_script")
_HELD = "Held for approval: "

ScriptSeen = tuple[str, str, Optional[str]]


class ScriptPin(TypedDict):
    name: str
    sha256: Optional[str]


def script_path(script: str) -> Path:
    path = Path(script).expanduser()
    return path if path.is_absolute() else get_hermes_home() / "scripts" / path


def scripts_seen(job: dict[str, Any]) -> tuple[ScriptSeen, ...]:
    seen: list[ScriptSeen] = []
    for key in SCRIPT_FIELDS:
        if not job.get(key):
            continue
        try:
            path = script_path(job[key])
            with path.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
        except (OSError, ValueError):
            path, digest = job[key], None
        seen.append((key, str(path), digest))
    return tuple(seen)


def _same_file(one: str, other: str) -> bool:
    try:
        return one == other or script_path(one).resolve() == script_path(other).resolve()
    except (OSError, ValueError, RuntimeError):
        return False


def _pins(job: dict[str, Any]) -> dict[str, ScriptPin]:
    pins = job.get(APPROVED_SCRIPTS) or {}
    return {key: pin for key, pin in pins.items() if job.get(key) and _same_file(pin["name"], job[key])}


def pins_for(job: dict[str, Any], seen: Iterable[ScriptSeen], keys: Iterable[str] = SCRIPT_FIELDS,
             ) -> dict[str, ScriptPin]:
    wanted = set(keys)
    return {key: {"name": job[key], "sha256": digest} for key, _path, digest in seen if key in wanted}


def pins_after_edit(before: dict[str, Any], after: dict[str, Any], seen: Iterable[ScriptSeen],
                    ) -> dict[str, ScriptPin]:
    replaced = {key for key in SCRIPT_FIELDS if after.get(key) != before.get(key)}
    return pins_for(after, seen, replaced | _pins(before).keys())


def moved_pins(before: dict[str, Any], after: dict[str, Any]) -> dict[str, ScriptPin]:
    return {key: {**pin, "name": after[key]} for key, pin in _pins({**after, APPROVED_SCRIPTS: _pins(before)}).items()}


def renewed_pins(job: dict[str, Any]) -> dict[str, ScriptPin]:
    pinned = _pins(job)
    return pins_for(job, scripts_seen(job), pinned) if pinned else {}


def _on_disk(script: str) -> bool:
    try:
        return script_path(script).exists()
    except (OSError, ValueError):
        return False


def changed_since_approval(job: dict[str, Any]) -> tuple[str, ...]:
    pinned = _pins(job)
    if not pinned:
        return ()
    return tuple(key for key, _path, digest in scripts_seen(job)
                 if key in pinned and digest != pinned[key]["sha256"]
                 and (digest is not None or _on_disk(job[key])))


class Hold(NamedTuple):
    what: str
    how_to_approve: str

    @property
    def error(self) -> str:
        return f"{_HELD}{self.what} {self.how_to_approve}"


def hold_reason(job: dict[str, Any]) -> Optional[Hold]:
    changed = changed_since_approval(job)
    if not changed:
        return None
    names = " and ".join(dict.fromkeys(job[key] for key in changed))
    command = f"hermes cron resume {job['id']}"
    how = (f"It is paused. To approve the new version and run the job, use `{command} --run-now`." if runs_once(job)
           else f"To approve the new version, ask Hermes to resume this job, or run `{command}`. "
                "If the approved version comes back, the job runs again.")
    return Hold(f"{names} changed after you approved it.", how)


def skipped_run_notice(job: dict[str, Any], error: Optional[str]) -> Optional[str]:
    if not (error or "").startswith(_HELD):
        return None
    return f"⏸️ Cron '{job.get('name') or job['id']}' skipped a run: {error.removeprefix(_HELD)}"


def runs_once(job: dict[str, Any]) -> bool:
    return job["schedule"]["kind"] == "once"


def last_run_was_held(job: dict[str, Any]) -> bool:
    return (job.get("last_error") or "").startswith(_HELD)

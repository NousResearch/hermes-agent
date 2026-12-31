"""`Services.cron`: its host side, served as the `ctx.cron` facade, and its SDK adapter.

Every call binds the plugin's owning profile and its cron store, then runs the `cronjob` tool's own
action, so prompt checks, delivery resolution and scheduler registration match `hermes cron`. A job
belongs to the plugin whose ID it stores under `OWNER`; every other job reads as unknown.
"""

import json
import threading
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from pathlib import Path
from typing import TYPE_CHECKING

from .adapters import _names, _rebuilt, _sdk_error

if TYPE_CHECKING:
    from hermes_cli.plugins_context import PluginContext
    from hermes_sdk.services import CronJob
    from .activation import Registrar

JsonRecord = dict[str, object]

OWNER = "owner_plugin"

# One per profile and plugin, since a plugin's dashboard backend holds a context of its own.
_NAMING: dict[tuple[str, str], threading.Lock] = {}


def _record(job: Mapping[str, object]) -> JsonRecord:
    from cron.jobs import get_cron_output_dir

    skills = job.get("skills")
    return {
        "id": str(job["id"]),
        "name": str(job.get("name") or ""),
        "prompt": str(job.get("prompt") or ""),
        "schedule": str(job.get("schedule_display") or ""),
        "skills": [str(skill) for skill in skills] if isinstance(skills, list) else [],
        "deliver": str(job.get("deliver") or "local"),
        "state": str(job.get("state") or ""),
        "next_run_at": job.get("next_run_at"),
        "last_run_at": job.get("last_run_at"),
        "last_status": job.get("last_status"),
        "timezone": job.get("timezone"),
        "output_dir": str(get_cron_output_dir() / str(job["id"])),
        "paused_reason": job.get("paused_reason"),
    }


def _check(reply: object) -> None:
    """Raise the cron tool's refusal: `RuntimeError` when the job was saved anyway, else `ValueError`."""
    if not isinstance(reply, dict):
        raise RuntimeError("Unexpected reply from the cron tool")
    if reply.get("success") is False or "error" in reply:
        message = str(reply.get("error") or "The cron change was refused")
        raise RuntimeError(message) if reply.get("job_saved") else ValueError(message)


class HostCron:
    """Cron jobs one plugin created, in the profile owning that plugin."""

    def __init__(self, ctx: "PluginContext", home: Callable[[], Path]) -> None:
        self._ctx = ctx
        self._home = home

    def _bound(self) -> AbstractContextManager[None]:
        from cron.plugin_api import _home_scope

        return _home_scope(self._home())

    def _owned(self, job_id: str) -> JsonRecord:
        from cron.jobs import get_job

        job = get_job(job_id) if isinstance(job_id, str) else None
        if job is None or job.get(OWNER) != self._ctx.plugin_id:
            raise LookupError(f"This plugin has no cron job {job_id!r}")
        return _record(job)

    def scheduling_allowed(self) -> bool:
        return self._ctx.cron_agent_scheduling_allowed()

    def _require_scheduling(self) -> None:
        if self._ctx.current_cron_execution() is not None and not self.scheduling_allowed():
            raise PermissionError("Scheduled runs in this profile may not create cron jobs (cron.allow_agent_scheduling)")

    def get(self, job_id: str) -> JsonRecord | None:
        with self._bound():
            try:
                return self._owned(job_id)
            except LookupError:
                return None

    def list_jobs(self) -> list[JsonRecord]:
        from cron.jobs import list_jobs

        with self._bound():
            return [_record(job) for job in list_jobs(include_disabled=True) if job.get(OWNER) == self._ctx.plugin_id]

    def create(
        self,
        schedule: str,
        prompt: str,
        name: str | None = None,
        deliver: str | None = None,
        skills: Sequence[str] = (),
        repeat: int | None = None,
        paused: bool = False,
        paused_reason: str | None = None,
        timezone: str | None = None,
        enabled_toolsets: Sequence[str] | None = None,
    ) -> JsonRecord:
        from tools.cronjob_tools import cronjob

        self._require_scheduling()
        with self._bound():
            reply = json.loads(cronjob(
                "create", _owner_plugin=self._ctx.plugin_id, schedule=schedule, prompt=prompt, name=name, deliver=deliver, skills=list(_names(skills)), repeat=repeat,
                paused=paused, paused_reason=paused_reason, timezone=timezone,
                enabled_toolsets=None if enabled_toolsets is None else list(_names(enabled_toolsets)),
            ))
            job_id = reply.get("job_id") if isinstance(reply, dict) else None
            _check(reply)
            return self._owned(str(job_id))

    def ensure_named(
        self,
        name: str,
        schedule: str,
        prompt: str,
        deliver: str | None = None,
        skills: Sequence[str] = (),
        repeat: int | None = None,
        enabled_toolsets: Sequence[str] | None = None,
    ) -> JsonRecord:
        from cron.jobs import list_jobs
        from hermes_sdk.services import CronAmbiguousError

        if not isinstance(name, str) or not name or name != name.strip():
            raise ValueError(f"A job name must be non-empty with no leading or trailing whitespace, got {name!r}")
        self._require_scheduling()
        with _NAMING.setdefault((str(self._home()), self._ctx.plugin_id), threading.Lock()), self._bound():
            found = [job for job in list_jobs(include_disabled=True)
                     if job.get(OWNER) == self._ctx.plugin_id and job.get("name") == name]
            if len(found) > 1:
                raise CronAmbiguousError(f"This plugin has {len(found)} cron jobs named {name!r}")
            if found:
                self._register(found[0])
                return _record(found[0])
            return self.create(
                schedule, prompt, name=name, deliver=deliver, skills=skills, repeat=repeat, enabled_toolsets=enabled_toolsets,
            )

    @staticmethod
    def _register(job: dict[str, object]) -> None:
        """Give an active job's trigger to the scheduler again, in case an earlier attempt failed."""
        from cron.scheduler import CronSchedulerRegistrationError
        from cron.scheduler_provider import effective_cron_scheduler

        if not job.get("enabled", True):
            return
        try:
            effective_cron_scheduler().register_job(job)
        except Exception as error:  # health: allow BLE001 -- an external scheduler plugin may raise anything
            raise RuntimeError(str(CronSchedulerRegistrationError(job, error))) from error

    def preview_next_run(self, schedule: str, timezone: str | None = None) -> str | None:
        from cron.jobs import compute_next_run, parse_schedule
        from cron.jobs_time import normalize_timezone

        if not isinstance(schedule, str):
            raise ValueError("schedule must be a string")
        with self._bound():
            zone = normalize_timezone(timezone)
            return compute_next_run(parse_schedule(schedule, timezone=zone), timezone=zone)

    def delivery_platforms(self, job_id: str | None = None) -> list[str] | None:
        if job_id is None and self._ctx.current_cron_execution() is None:
            return None
        with self._bound():
            platforms = self._ctx.cron_delivery_platforms(job_id)
        return None if platforms is None else list(platforms)

    def update(
        self,
        job_id: str,
        name: str | None = None,
        schedule: str | None = None,
        prompt: str | None = None,
        deliver: str | None = None,
        skills: Sequence[str] | None = None,
        repeat: int | None = None,
    ) -> JsonRecord:
        from tools.cronjob_tools import cronjob

        with self._bound():
            self._owned(job_id)
            _check(json.loads(cronjob(
                "update", job_id=job_id, name=name, schedule=schedule, prompt=prompt, deliver=deliver,
                skills=None if skills is None else list(_names(skills)), repeat=repeat,
            )))
            return self._owned(job_id)

    def pause(self, job_id: str, reason: str | None = None) -> JsonRecord:
        from tools.cronjob_tools import cronjob

        with self._bound():
            self._owned(job_id)
            _check(json.loads(cronjob("pause", job_id=job_id, reason=reason)))
            return self._owned(job_id)

    def resume(self, job_id: str) -> JsonRecord:
        from tools.cronjob_tools import cronjob

        with self._bound():
            self._owned(job_id)
            _check(json.loads(cronjob("resume", job_id=job_id, _owner_plugin=self._ctx.plugin_id)))
            return self._owned(job_id)

    def remove(self, job_id: str) -> None:
        from tools.cronjob_tools import cronjob

        with self._bound():
            self._owned(job_id)
            _check(json.loads(cronjob("remove", job_id=job_id)))


def _cron_job(row: Mapping[str, object]) -> "CronJob":
    from hermes_sdk.services import CronJob

    skills = row.get("skills")
    return _rebuilt(CronJob, {**row, "skills": tuple(str(s) for s in skills) if isinstance(skills, (list, tuple)) else ()})


class _Cron:
    def __init__(self, ctx: "Registrar", check: Callable[[], None]) -> None:
        self._ctx = ctx
        self._check = check

    def list(self) -> "tuple[CronJob, ...]":
        self._check()
        return tuple(_cron_job(row) for row in self._ctx.cron.list_jobs())

    def get(self, job_id: str) -> "CronJob | None":
        self._check()
        row = self._ctx.cron.get(job_id)
        return None if row is None else _cron_job(row)

    def create(
        self,
        schedule: str,
        prompt: str,
        *,
        name: str | None = None,
        deliver: str | None = None,
        skills: Sequence[str] = (),
        repeat: int | None = None,
        paused: bool = False,
        paused_reason: str | None = None,
        timezone: str | None = None,
        enabled_toolsets: Sequence[str] | None = None,
    ) -> "CronJob":
        self._check()
        return _cron_job(self._ctx.cron.create(
            schedule, prompt, name=name, deliver=deliver, skills=_names(skills), repeat=repeat, paused=paused,
            paused_reason=paused_reason, timezone=timezone,
            enabled_toolsets=None if enabled_toolsets is None else _names(enabled_toolsets),
        ))

    def ensure_named(
        self,
        name: str,
        schedule: str,
        prompt: str,
        *,
        deliver: str | None = None,
        skills: Sequence[str] = (),
        repeat: int | None = None,
        enabled_toolsets: Sequence[str] | None = None,
    ) -> "CronJob":
        from hermes_sdk.services import CronAmbiguousError

        self._check()
        with _sdk_error(CronAmbiguousError):
            return _cron_job(self._ctx.cron.ensure_named(
                name, schedule, prompt, deliver=deliver, skills=_names(skills), repeat=repeat,
                enabled_toolsets=None if enabled_toolsets is None else _names(enabled_toolsets),
            ))

    def preview_next_run(self, schedule: str, *, timezone: str | None = None) -> str | None:
        self._check()
        return self._ctx.cron.preview_next_run(schedule, timezone)

    def delivery_platforms(self, job_id: str | None = None) -> tuple[str, ...] | None:
        self._check()
        platforms = self._ctx.cron.delivery_platforms(job_id)
        return None if platforms is None else tuple(platforms)

    @property
    def agent_scheduling_allowed(self) -> bool:
        self._check()
        return bool(self._ctx.cron.scheduling_allowed())

    def update(
        self,
        job_id: str,
        *,
        name: str | None = None,
        schedule: str | None = None,
        prompt: str | None = None,
        deliver: str | None = None,
        skills: Sequence[str] | None = None,
        repeat: int | None = None,
    ) -> "CronJob":
        self._check()
        return _cron_job(self._ctx.cron.update(
            job_id, name=name, schedule=schedule, prompt=prompt, deliver=deliver,
            skills=None if skills is None else _names(skills), repeat=repeat,
        ))

    def pause(self, job_id: str, *, reason: str | None = None) -> "CronJob":
        self._check()
        return _cron_job(self._ctx.cron.pause(job_id, reason=reason))

    def resume(self, job_id: str) -> "CronJob":
        self._check()
        return _cron_job(self._ctx.cron.resume(job_id))

    def remove(self, job_id: str) -> None:
        self._check()
        self._ctx.cron.remove(job_id)

"""`Services.cron`: its host side, served as the `ctx.cron` facade, and its SDK adapter.

Every call binds the plugin's owning profile and its cron store, then runs the `cronjob` tool's own
action, so prompt checks, delivery resolution and scheduler registration match `hermes cron`. A job
belongs to the plugin whose ID it stores under `OWNER`; every other job reads as unknown.
"""

import json
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from pathlib import Path
from typing import TYPE_CHECKING

from .adapters import _rebuilt

if TYPE_CHECKING:
    from hermes_cli.plugins_context import PluginContext
    from hermes_sdk.services import CronJob
    from .activation import Registrar

JsonRecord = dict[str, object]

OWNER = "owner_plugin"


def _record(job: Mapping[str, object]) -> JsonRecord:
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
    }


def _names(skills: Sequence[str]) -> tuple[str, ...]:
    """``skills`` as names; a bare string is one name, not a sequence of letters."""
    return (skills,) if isinstance(skills, str) else tuple(skills)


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
    ) -> JsonRecord:
        from cron.plugin_api import agent_scheduling_allowed
        from tools.cronjob_tools import cronjob

        home = self._home()
        if self._ctx.current_cron_execution() is not None and not agent_scheduling_allowed(home=home):
            raise PermissionError("Scheduled runs in this profile may not create cron jobs (cron.allow_agent_scheduling)")
        with self._bound():
            reply = json.loads(cronjob(
                "create", _owner_plugin=self._ctx.plugin_id, schedule=schedule, prompt=prompt, name=name, deliver=deliver, skills=list(_names(skills)), repeat=repeat,
            ))
            job_id = reply.get("job_id") if isinstance(reply, dict) else None
            _check(reply)
            return self._owned(str(job_id))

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
            _check(json.loads(cronjob("resume", job_id=job_id)))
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

    def create(
        self,
        schedule: str,
        prompt: str,
        *,
        name: str | None = None,
        deliver: str | None = None,
        skills: Sequence[str] = (),
        repeat: int | None = None,
    ) -> "CronJob":
        self._check()
        return _cron_job(self._ctx.cron.create(
            schedule, prompt, name=name, deliver=deliver, skills=_names(skills), repeat=repeat,
        ))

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

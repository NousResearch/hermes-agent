"""Preview what Run now will do, without running anything.

Builds the same ``cron/run_manifest.py`` manifest the scheduler records when it starts the agent,
from the same resolvers (model, provider, toolsets, workdir, delivery), and sets it beside the
setup the job's last scheduled and last manual attempts actually ran with. Nothing here starts a
session, connects an MCP server, resolves credentials or writes the store.
"""

from __future__ import annotations

from typing import Any

from cron.executions import latest_manifest_digests
from cron.jobs import is_job_runnable
from cron.run_manifest import RunManifest, build_manifest, requested_provider
from cron.scheduler import (
    _load_cron_job_config,
    _resolve_cron_disabled_toolsets,
    _resolve_cron_enabled_toolsets,
    _resolve_job_workdir,
)


def preview_run(job: dict) -> dict[str, Any]:
    """The manifest a manual run of *job* would start with, and how it compares.

    ``matches_last_scheduled`` is None until a scheduled attempt has recorded its setup. A job
    the scheduler would refuse (no model, unreadable toolset config) reports ``error`` with the
    scheduler's own message instead of a manifest, because the run would fail the same way."""
    job_id = str(job["id"])
    recorded = latest_manifest_digests(job_id)
    result: dict[str, Any] = {
        "job_id": job_id,
        "paused": not is_job_runnable(job),
        "manifest": None,
        "error": None,
        "last_scheduled_digest": recorded["scheduled"],
        "last_manual_digest": recorded["manual"],
        "matches_last_scheduled": None,
    }
    if job.get("no_agent"):
        # The script is the whole run: no model and no agent tools are involved.
        manifest = build_manifest(job, model="", provider="", enabled=(), withheld=(),
                                  workdir=_resolve_job_workdir(job, job_id))
        return _with_manifest(result, manifest, recorded)
    try:
        jc = _load_cron_job_config(job, job_id, str(job.get("name") or job_id))
        manifest = build_manifest(
            job, model=jc.model,
            provider=requested_provider(job, jc.cron_default_provider, jc.model_cfg),
            enabled=_resolve_cron_enabled_toolsets(job, jc.cfg),
            withheld=_resolve_cron_disabled_toolsets(jc.cfg),
            workdir=_resolve_job_workdir(job, job_id),
        )
    except RuntimeError as exc:
        result["error"] = str(exc)
        return result
    return _with_manifest(result, manifest, recorded)


def _with_manifest(result: dict[str, Any], manifest: RunManifest, recorded: dict) -> dict[str, Any]:
    result["manifest"] = manifest.as_dict()
    if recorded["scheduled"]:
        result["matches_last_scheduled"] = recorded["scheduled"] == manifest.digest
    return result

"""Share one routine as a reviewed, self-contained copy.

``build_share`` turns a stored job into a versioned template that carries what the routine
DOES (prompt, schedule, zone, run knobs) and DECLARES what it needs (skills, toolsets, model),
while everything that binds it to its author is left behind: delivery targets and the origin
chat, local paths (workdir, scripts, interpreter), private endpoints, chained job ids and all
run data. Credential-shaped text and the author's home path are masked in the prompt.

``plan_import`` reads a template on the recipient's side: it checks the declared needs against
this profile and refuses a model the recipient has not set up unless they choose one. The
import itself goes through the normal create path, so a copy is a new, independent, PAUSED job:
later edits on either side never reach the other.
"""
from __future__ import annotations

import json
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from ruamel.yaml.error import YAMLError

import hermes_yaml as yaml
from agent.redact import redact_credential_shapes
from cron.jobs import parse_schedule
from hermes_time import now as _hermes_now

SHARE_FORMAT = "hermes-routine"
SHARE_VERSION = 1

# Copied verbatim: what the routine does and when.
_SHARED_FIELDS = ("name", "prompt", "timezone", "grace_minutes", "catch_up", "wrap_response",
                  "reasoning_effort")
# Each binds the routine to its author's machine, accounts or chats; never leaves it.
_WITHHELD_FIELDS = ("deliver", "failure_deliver", "origin", "workdir", "script", "monitor_script",
                    "monitor_url", "interpreter", "base_url", "context_from", "attach_to_session")
_MASKED_TEXT_FIELDS = ("name", "prompt")


class ShareError(ValueError):
    """The job cannot be shared, or the file is not a routine this Hermes can read."""


def _schedule_text(schedule: Any) -> str:
    """The schedule as a string ``parse_schedule`` accepts on the recipient's side."""
    if isinstance(schedule, str):
        return schedule
    if not isinstance(schedule, dict):
        raise ShareError("the job has no schedule")
    kind = schedule.get("kind")
    if kind == "cron" and schedule.get("expr"):
        # The author's own words ("every monday 9am") read better in review; keep them when
        # they still parse to the same expression.
        display = str(schedule.get("display") or "")
        with suppress(ValueError):
            if display and parse_schedule(display).get("expr") == schedule["expr"]:
                return display
        return str(schedule["expr"])
    if kind == "interval" and schedule.get("minutes"):
        return f"every {int(schedule['minutes'])}m"
    if kind == "once" and schedule.get("run_at"):
        return str(schedule["run_at"])
    raise ShareError(f"unsupported schedule {schedule!r}")


def _mask(text: str) -> str:
    masked = redact_credential_shapes(text, force=True, redact_url_credentials=True)
    home = str(Path.home())
    return masked.replace(home, "~") if len(home) > 1 else masked


def _declared_skills(job: dict[str, Any]) -> list[str]:
    skills = job.get("skills")
    if skills is None:
        skills = [job["skill"]] if job.get("skill") else []
    elif isinstance(skills, str):
        skills = [skills]
    return [str(s).strip() for s in skills if str(s).strip()]


def build_share(job: dict[str, Any]) -> dict[str, Any]:
    """The shareable template for *job* (a stored cron record)."""
    if job.get("no_agent"):
        raise ShareError("a script-only routine cannot be shared: its script stays on this machine")
    routine: dict[str, Any] = {"schedule": _schedule_text(job.get("schedule"))}
    redacted = []
    for key in _SHARED_FIELDS:
        value = job.get(key)
        if value is None or value == "":
            continue
        if key in _MASKED_TEXT_FIELDS:
            masked = _mask(str(value))
            if masked != value:
                redacted.append(key)
            value = masked
        routine[key] = value
    times = (job.get("repeat") or {}).get("times")
    if times:
        routine["repeat"] = times

    requires: dict[str, Any] = {}
    if skills := _declared_skills(job):
        requires["skills"] = skills
    if toolsets := job.get("enabled_toolsets"):
        requires["toolsets"] = list(toolsets)
    if job.get("model") or job.get("provider"):
        requires["model"] = {k: job[k] for k in ("model", "provider") if job.get(k)}

    return {
        "format": SHARE_FORMAT,
        "version": SHARE_VERSION,
        "shared_at": _hermes_now().isoformat(timespec="seconds"),
        "routine": routine,
        "requires": requires,
        "withheld": [key for key in _WITHHELD_FIELDS if job.get(key) not in (None, "", [], {})],
        "redacted": redacted,
    }


def dump_share(template: dict[str, Any]) -> str:
    return yaml.safe_dump(template, sort_keys=False, allow_unicode=True, width=100)


@dataclass(frozen=True)
class SharedRoutine:
    routine: dict[str, Any]
    requires: dict[str, Any]
    withheld: tuple[str, ...]
    redacted: tuple[str, ...]
    shared_at: str


def load_share(text: str) -> SharedRoutine:
    """Parse and validate a template; raises ShareError naming what is wrong."""
    try:
        data = yaml.safe_load(text)
    except YAMLError as exc:
        raise ShareError(f"not a readable routine file: {exc}") from exc
    if not isinstance(data, dict) or data.get("format") != SHARE_FORMAT:
        raise ShareError(f"not a shared routine (expected format: {SHARE_FORMAT})")
    version = data.get("version")
    if not isinstance(version, int) or version > SHARE_VERSION or version < 1:
        raise ShareError(f"routine file version {version!r} is newer than this Hermes reads "
                         f"(up to {SHARE_VERSION}); update Hermes first")
    routine, requires = data.get("routine"), data.get("requires") or {}
    if not isinstance(routine, dict) or not isinstance(requires, dict):
        raise ShareError("the routine file is missing its routine section")
    if not str(routine.get("schedule") or "").strip():
        raise ShareError("the routine has no schedule")
    if not str(routine.get("prompt") or "").strip() and not requires.get("skills"):
        raise ShareError("the routine has neither a prompt nor skills")
    unknown = set(routine) - set(_SHARED_FIELDS) - {"schedule", "repeat"}
    if unknown:
        # A field this format never carries (a delivery target, a path) is refused, not dropped:
        # the file was hand-edited and the recipient should see why.
        raise ShareError(f"the routine carries fields a shared copy may not: {', '.join(sorted(unknown))}")
    return SharedRoutine(routine=routine, requires=requires,
                         withheld=tuple(data.get("withheld") or ()),
                         redacted=tuple(data.get("redacted") or ()),
                         shared_at=str(data.get("shared_at") or ""))


def _skill_installed(name: str) -> bool:
    from agent.skill_bundles import resolve_bundle_command_key
    from agent.skill_utils import normalize_skill_lookup_name
    from tools.skills_tool import skill_view

    if resolve_bundle_command_key(name.lstrip("/")):
        return True
    try:
        result = json.loads(skill_view(normalize_skill_lookup_name(name), preprocess=False))
    except (json.JSONDecodeError, TypeError):
        return False
    return bool(result.get("success"))


def _authenticated_providers() -> list[str]:
    from hermes_cli.model_switch import get_authenticated_provider_slugs
    return get_authenticated_provider_slugs()


@dataclass(frozen=True)
class ImportPlan:
    model: Optional[str]
    provider: Optional[str]
    model_source: str  # "declared" | "chosen" | "default"
    missing_skills: tuple[str, ...]
    binding_error: Optional[str]


def plan_import(shared: SharedRoutine, *, model: Optional[str] = None, provider: Optional[str] = None,
                use_default_model: bool = False) -> ImportPlan:
    """Resolve the recipient's bindings. A declared model is kept only when its provider is set
    up here; otherwise the recipient must choose (``model``/``provider``) or take their default."""
    missing = tuple(s for s in shared.requires.get("skills") or () if not _skill_installed(str(s)))
    authed = _authenticated_providers()
    if model or provider:
        if provider and provider not in authed:
            return ImportPlan(model, provider, "chosen", missing,
                              f"provider {provider!r} is not set up in this profile")
        return ImportPlan(model, provider, "chosen", missing, None)
    if use_default_model:
        return ImportPlan(None, None, "default", missing, None)
    declared = shared.requires.get("model") or {}
    if not declared:
        return ImportPlan(None, None, "default", missing, None)
    want_model, want_provider = declared.get("model"), declared.get("provider")
    if want_provider and want_provider in authed:
        return ImportPlan(want_model, want_provider, "declared", missing, None)
    label = " on ".join(str(p) for p in (want_model, want_provider) if p)
    reason = (f"provider {want_provider!r} is not set up here" if want_provider
              else "no provider was declared, so it cannot be checked here")
    return ImportPlan(None, None, "declared", missing,
                      f"the routine asks for {label}, but {reason}; choose a model with "
                      "--model/--provider, or --default-model to use this profile's default")


def create_kwargs(shared: SharedRoutine, plan: ImportPlan, *, deliver: Optional[str] = None,
                  name: Optional[str] = None) -> dict[str, Any]:
    """Arguments for the cronjob ``create`` action: a new, paused job bound to the recipient."""
    routine = shared.routine
    kwargs: dict[str, Any] = {k: routine[k] for k in _SHARED_FIELDS if k in routine}
    kwargs.update(
        schedule=str(routine["schedule"]),
        repeat=routine.get("repeat"),
        skills=list(shared.requires.get("skills") or []) or None,
        enabled_toolsets=list(shared.requires.get("toolsets") or []) or None,
        model=plan.model, provider=plan.provider,
        deliver=deliver or "local",
        paused=True,
        paused_reason="imported from a shared routine: review it, then resume",
    )
    if name:
        kwargs["name"] = name
    return kwargs

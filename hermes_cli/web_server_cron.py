"""Dashboard cron helpers: per-profile scheduler I/O, job validation/normalisation, cron fire and
gateway forwarding.
"""

import asyncio
import contextlib
import logging
import inspect
import re
from fastapi import HTTPException
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from cron.job_definition import PausedDraftConflict, create_paused_draft
from hermes_cli.config import cfg_get
from hermes_cli.web_models import CronJobCreate

# Same logger the code used before extraction (record parity).
_log = logging.getLogger("hermes_cli.web_server")


def _cron_optional_text(value: Any, *, strip_trailing_slash: bool = False) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    if strip_trailing_slash:
        text = text.rstrip("/")
    return text or None


def _cron_string_list(value: Any, *, keep_empty: bool = False) -> Optional[list[str]]:
    """Trim a list-shaped form field. Empty collapses to None ("clear") unless ``keep_empty``."""
    if isinstance(value, str):
        raw_items = re.split(r"[\n,]", value)
    elif isinstance(value, (list, tuple)):
        raw_items = value
    else:
        return None
    items = [str(item).strip() for item in raw_items if str(item).strip()]
    return items if items or keep_empty else None


def _keep_zero_tool_allowlist(updates: dict[str, Any], existing: dict[str, Any]) -> None:
    """Drop an ``enabled_toolsets: None`` that would widen a stored zero-tool allowlist.

    The dashboard's toolset picker cannot render an explicit empty allowlist: it shows the same
    empty selection for "no restriction" and for "nothing allowed", and always saves the former
    as None. Merging that onto a stored ``[]`` hands the job every tool — exactly what a
    zero-tool allowlist exists to prevent (#148886). A non-empty stored allowlist stays
    clearable from the same picker, because the user can see and uncheck it.
    """
    if "enabled_toolsets" in updates and updates["enabled_toolsets"] is None \
            and existing.get("enabled_toolsets") == []:
        updates.pop("enabled_toolsets")


def _normalize_dashboard_cron_script(value: Any, profile_home: Path) -> Optional[str]:
    """Validate a dashboard-selected cron script against the profile sandbox."""
    text = _cron_optional_text(value)
    if not text:
        return None
    scripts_root = (profile_home / "scripts").resolve()
    raw_path = Path(text).expanduser()
    candidate = raw_path.resolve() if raw_path.is_absolute() else (scripts_root / raw_path).resolve()
    try:
        relative = candidate.relative_to(scripts_root)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"script must be inside {scripts_root}") from exc
    if not candidate.exists():
        raise HTTPException(status_code=400, detail=f"script does not exist: {candidate}")
    if not candidate.is_file():
        raise HTTPException(status_code=400, detail=f"script is not a file: {candidate}")
    return str(relative)


def _validate_dashboard_cron_effective_job(job: dict[str, Any]) -> None:
    prompt = _cron_optional_text(job.get("prompt"))
    script = _cron_optional_text(job.get("script"))
    skills = _cron_string_list(job.get("skills")) or _cron_string_list(job.get("skill"))
    if job.get("no_agent"):
        if not script:
            raise HTTPException(status_code=400, detail="no_agent=True requires a script")
        return
    if not (prompt or skills or script):
        raise HTTPException(status_code=400, detail="agent cron jobs require a prompt, skill, or script")


def _validate_dashboard_cron_inbox(job: dict[str, Any]) -> None:
    """Refuse an ``inbox`` target on a script-only job, as the agent tool does: a ``no_agent`` fire
    writes no run session for the Inbox to file, so every fire would fail delivery. Checked on the
    job as it will be stored, since either field may be the one a save changes."""
    from cron.inbox import script_job_error
    error = script_job_error(bool(job.get("no_agent")), job.get("deliver"), job.get("failure_deliver"))
    if error:
        raise HTTPException(status_code=400, detail=error)


def _validate_dashboard_cron_security(
    profile: str, effective: dict[str, Any], updates: Optional[dict[str, Any]] = None,
) -> None:
    """Prompt-scan and credential-safety guards the agent tool path applies
    (``tools/cronjob_tools.py``). A dashboard-created or -edited job must not
    bypass them.

    ``updates=None`` (create, blueprint instantiate) validates every field
    present. A mapping scopes the prompt/deliver checks to touched fields —
    mirroring the tool's update path — while ``base_url`` always checks the
    EFFECTIVE pair so an unrelated edit cannot leave an unsafe
    provider+endpoint combination schedulable. A ``pinned`` update is resolved
    into ``updates`` here (popped, provider/model written), so the pair checked
    is the pair ``update_job`` stores.

    The base_url check reads ``providers:`` and stored secrets, so it runs in the
    OWNING profile's config+secret scope: the launch profile's same-named provider
    must not vouch for an endpoint that would receive another profile's key.
    """
    from hermes_cli.web_server_profiles import _config_profile_scope
    from cron.job_args import (
        _normalize_deliver_param, _validate_bot_chat_deliver, _validate_cron_base_url)
    from cron.prompt_scan import _scan_cron_prompt

    def _touched(key: str) -> bool:
        return updates is None or key in updates

    prompt = _cron_optional_text(effective.get("prompt"))
    with _config_profile_scope(profile):
        if updates and "pinned" in updates:
            # Resolve ``pinned`` into provider/model HERE, in the owning profile's scope, so
            # update_job stores exactly the pair checked below instead of re-resolving it unscoped.
            from cron.jobs import _apply_pin_update
            _apply_pin_update(effective, updates)
            effective = {**effective, **updates}
        base_url_error = _validate_cron_base_url(effective.get("provider"), effective.get("base_url"))
    error = (
        (_touched("prompt") and prompt and _scan_cron_prompt(prompt))
        or base_url_error
        or (_touched("deliver") and _validate_bot_chat_deliver(
            _normalize_deliver_param(effective.get("deliver"))))
        or (_touched("failure_deliver") and _validate_bot_chat_deliver(
            _normalize_deliver_param(effective.get("failure_deliver")))))
    if error:
        raise HTTPException(status_code=400, detail=error)


def _validate_dashboard_cron_context_from(refs: Optional[list[str]], profile_name: str) -> None:
    for ref in refs or ():
        # "self" (the continuity toggle) resolves to the job's own id at run time — it can't be
        # validated against the store (create precedes the job's existence).
        if isinstance(ref, str) and ref.strip().lower() == "self":
            continue
        if not _call_cron_for_profile(profile_name, "get_job", ref):
            raise HTTPException(
                status_code=400,
                detail=f"context_from job '{ref}' not found in profile '{profile_name}'")


def _cron_profile_dicts(*, include_run_elsewhere: bool = False) -> list[dict[str, Any]]:
    """Minimal profile records (callers only consume ``name``); avoids ``list_profiles()``,
    whose config parsing, gateway probes and skill counts are GIL pressure on large pools."""
    from hermes_cli.web_server_profiles import _fallback_profile_dicts
    from hermes_cli import profiles as profiles_mod
    try:
        return [
            {"name": name, "path": str(home), "is_default": name == "default"}
            for name, home in profiles_mod.profiles_to_serve(multiplex=True, include_standalone=True, include_parked=True,
                                                             include_run_elsewhere=include_run_elsewhere)]
    except Exception:
        _log.exception("Failed to list profiles for cron dashboard; falling back to directory scan")
        return _fallback_profile_dicts(profiles_mod)


def _cron_default_profile() -> str:
    """Profile to target when a cron request carries no explicit ``profile``.

    A desktop pool backend runs one process per profile, but these endpoints route storage through
    the profiles tree via ``_cron_profile_home`` — a hardcoded "default" would write a non-default
    profile's job into ~/.hermes. ``custom`` (HERMES_HOME outside the profiles tree) has no
    profile-dir equivalent, so it keeps the legacy "default" fallback.
    """
    try:
        from hermes_cli.profiles import get_active_profile_name
        name = get_active_profile_name()
    except Exception:
        return "default"
    return "default" if name in ("default", "custom") else name


def _cron_profile_home(profile: Optional[str]) -> tuple[str, Path]:
    """Resolve a profile query value to (profile_name, HERMES_HOME). A profile a plugin runs
    elsewhere answers 409 to every request that resolves its profile here: each cron request (an
    omitted profile is the backend's own), and a session or file request that names the profile.
    A session or file request with no profile uses the backend's own home and does not ask here."""
    from hermes_cli import profiles as profiles_mod
    raw = (profile or _cron_default_profile()).strip() or "default"
    try:
        canon = profiles_mod.normalize_profile_name(raw)
        profiles_mod.validate_profile_name(canon)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if not profiles_mod.profile_exists(canon):
        raise HTTPException(status_code=404, detail=f"Profile '{canon}' does not exist.")
    from hermes_cli.profiles_run_elsewhere import run_elsewhere_for_home
    home = profiles_mod.get_profile_dir(canon)
    if (elsewhere := run_elsewhere_for_home(home)) is not None:  # by home: the name may be a link to a marked one
        raise HTTPException(status_code=409, detail=elsewhere.message())
    return canon, home


def _uses_external_scheduler(heartbeat_age: Optional[float]) -> bool:
    """Whether the scoped home is configured to use an external scheduler and nothing here shows the
    built-in ticker in its place: it runs whenever the host has several profiles
    (``effective_cron_scheduler``), and a recent stamp shows it standing in for an unavailable provider.
    Never loads the provider: listing jobs must not run plugin code or reach its service."""
    from cron.scheduler_provider import cron_registry_profile_count
    from hermes_cli.config import cfg_get, load_config
    from hermes_cli.config_backend import ConfigBackendUnavailable
    from hermes_cli.cron import _ticker_age_is_fresh
    from plugins.cron_providers import _BUILTIN_PROVIDER_NAMES
    try:
        name = str(cfg_get(load_config(), "cron", "provider", default="") or "").strip()
    except (ConfigBackendUnavailable, OSError, ValueError, TypeError, AttributeError):
        _log.debug("Could not determine cron.provider for the jobs list", exc_info=True)
        return False  # resolve_cron_scheduler() runs the built-in ticker here too
    return (name not in _BUILTIN_PROVIDER_NAMES and not _ticker_age_is_fresh(heartbeat_age)
            and cron_registry_profile_count() <= 1)


def _annotate_cron_job(
    job: dict[str, Any], profile: str, home: Path, heartbeat_age: Optional[float] = None,
    external_scheduler: bool = False,
) -> dict[str, Any]:
    return {
        **job,
        "profile": profile,
        "profile_name": profile,
        "hermes_home": str(home),
        "is_default_profile": profile == "default",
        # Seconds since this profile's ticker last iterated (None = never/unknown): a
        # `next_run_at` parked in the past is only explained by a scheduler that stopped
        # ticking, so the dashboard can date it (#114309).
        "scheduler_heartbeat_age_s": heartbeat_age,
        # Configured to use an external scheduler. Whether that holds the next run is not known here.
        "external_scheduler": external_scheduler}


@contextlib.contextmanager
def _cron_store_scope(home: Path):
    """Point HERMES_HOME and the cron.jobs store at one profile's home for the block.

    The dashboard is a single process inspecting many profiles; cron.jobs' execution-context
    override keeps these calls from retargeting a concurrent desktop ticker's load/save.
    """
    from cron import jobs as cron_jobs
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    token = set_hermes_home_override(str(home))
    try:
        with cron_jobs.use_cron_store(home):
            yield cron_jobs
    finally:
        reset_hermes_home_override(token)


def _call_cron_for_profile(target_profile: Optional[str], func_name: str, *args, **kwargs):
    """Run a cron.jobs helper against the selected profile's cron directory."""
    profile_name, home = _cron_profile_home(target_profile)
    with _cron_store_scope(home) as cron_jobs:
        if func_name == "create_paused_draft":
            result = create_paused_draft(*args, **kwargs)
        elif func_name == "create_job":
            from cron.scheduler import create_job_with_scheduler_registration
            result = create_job_with_scheduler_registration(*args, **kwargs)
        else:
            result = getattr(cron_jobs, func_name)(*args, **kwargs)
        heartbeat_age = cron_jobs.get_ticker_heartbeat_age()
        external = isinstance(result, (list, dict)) and bool(result) and _uses_external_scheduler(heartbeat_age)
    if isinstance(result, list):
        return [_annotate_cron_job(j, profile_name, home, heartbeat_age, external) for j in result]
    if isinstance(result, dict):
        return _annotate_cron_job(result, profile_name, home, heartbeat_age, external)
    return result


def _notify_cron_provider_for_profile(target_profile: Optional[str]) -> None:
    """Best-effort provider reconcile against one profile's job store; a no-op on a multi-profile
    host, whose effective scheduler is the built-in ticker (the external registry is unscoped)."""
    try:
        _profile_name, home = _cron_profile_home(target_profile)
        from cron.scheduler_provider import effective_cron_scheduler
        with _cron_store_scope(home):
            effective_cron_scheduler().on_jobs_changed()
    except Exception:
        _log.debug("Cron provider reconciliation failed for profile %s", target_profile, exc_info=True)


def _cron_rbac_policy_for_profile(target_profile: Optional[str]):
    """Active toolset_rbac policy in the target profile's config scope (None = gating off)."""
    try:
        from hermes_cli.web_server_profiles import _config_profile_scope
        from gateway.toolset_access import load_policy_from_config
        from hermes_cli.config import load_config
        profile_name, _home = _cron_profile_home(target_profile)
        with _config_profile_scope(profile_name):
            return load_policy_from_config(load_config() or {})
    except Exception:
        _log.warning("toolset_rbac policy unavailable; denying cron dashboard action", exc_info=True)
        from gateway.toolset_access import deny_policy
        return deny_policy()


def dashboard_cron_actor(request: Any):
    """Verified login subject of a dashboard cron request (Req 10c/17); unverified without login."""
    from gateway.toolset_access import actor_subject_from_request
    return actor_subject_from_request(request)


_MUTATING_JOB_FUNCS = frozenset({"update_job", "pause_job", "resume_job", "remove_job", "cancel_job_run"})


def _authorize_cron_mutation(target_profile: Optional[str], func_name: str, args: tuple, kwargs: dict, actor: Any) -> None:
    """Requirement 10c gate for every dashboard cron store mutation (HTTPx403 on deny)."""
    from gateway.toolset_access import (
        AccessSubject, cron_actor_stamp, cron_creation_origin, cron_write_allowed)
    policy = _cron_rbac_policy_for_profile(target_profile)
    if policy is None:
        return
    if not isinstance(actor, AccessSubject):
        actor = AccessSubject("tui", "", False, "no-login")
    job = None
    if func_name in _MUTATING_JOB_FUNCS:
        job_id = args[0] if args else kwargs.get("job_id")
        job = _call_cron_for_profile(target_profile, "get_job", job_id)
    if not cron_write_allowed(policy, actor, job):
        raise HTTPException(status_code=403, detail="cron write denied for this subject")
    stamp = cron_actor_stamp(actor)
    if func_name == "create_job":
        kwargs["last_modified_by"] = stamp
        if not kwargs.get("origin"):
            kwargs["origin"] = cron_creation_origin(actor)
    elif func_name == "update_job":
        if len(args) > 1 and isinstance(args[1], dict):
            args = (args[0], {**args[1], "last_modified_by": stamp}, *args[2:])
        elif isinstance(kwargs.get("updates"), dict):
            kwargs["updates"] = {**kwargs["updates"], "last_modified_by": stamp}
    return args, kwargs


def _mutate_cron_for_profile(target_profile: Optional[str], func_name: str, *args, actor: Any = None, **kwargs):
    """Apply a cron store mutation and reconcile its scheduler provider."""
    from gateway.toolset_access import cron_actor_scope
    auth = _authorize_cron_mutation(target_profile, func_name, args, kwargs, actor)
    if auth is not None:
        args, kwargs = auth
    with cron_actor_scope(actor):
        result = _call_cron_for_profile(target_profile, func_name, *args, **kwargs)
    if result:
        _notify_cron_provider_for_profile(target_profile)
    return result


def _find_cron_job_profile(job_id: str) -> Optional[str]:
    for profile in _cron_profile_dicts():
        name = str(profile.get("name") or "")
        if not name:
            continue
        jobs = _call_cron_for_profile(name, "list_jobs", True)
        if any(j.get("id") == job_id or j.get("name") == job_id for j in jobs):
            return name
    return None


async def _run_cron_dashboard_io(func, *args, **kwargs):
    """Run cron dashboard profile/job I/O outside the FastAPI event loop."""
    from starlette.concurrency import run_in_threadpool
    if inspect.iscoroutinefunction(func):
        raise TypeError("_run_cron_dashboard_io only accepts sync callables")
    result = await run_in_threadpool(func, *args, **kwargs)
    if inspect.isawaitable(result):
        raise TypeError("_run_cron_dashboard_io sync callable returned an awaitable")
    return result


def _raise_if_cron_registration_error(e: Exception) -> None:
    """Re-raise a cron partial failure (job saved, external scheduler registration failed) as
    HTTP 424 with the structured envelope. Shared by every dashboard cron-create surface."""
    from cron.scheduler import CronSchedulerRegistrationError
    if isinstance(e, CronSchedulerRegistrationError):
        raise HTTPException(status_code=424, detail=e.to_dict()) from e


def _create_cron_job_sync(body: CronJobCreate, profile: Optional[str] = None, draft_id: Optional[str] = None,
                          actor: Any = None):
    try:
        profile_name, profile_home = _cron_profile_home(profile)
        script = _normalize_dashboard_cron_script(body.script, profile_home)
        skills = _cron_string_list(body.skills)
        context_from = _cron_string_list(body.context_from)
        _validate_dashboard_cron_context_from(context_from, profile_name)
        no_agent = bool(body.no_agent)
        # Finite repeat: non-positive counts are a client error (the core chokepoint
        # would silently make them unlimited — indistinguishable from omission);
        # everything else (int, 'forever'/'once'/'3') coerces through the shared
        # normalize_repeat_value, the same validation the CLI uses.
        repeat = body.repeat
        if repeat is not None:
            if isinstance(repeat, int) and not isinstance(repeat, bool) and repeat < 1:
                raise HTTPException(
                    status_code=400, detail="repeat must be a positive integer")
            from cron.jobs import normalize_repeat_value
            repeat = normalize_repeat_value(repeat)
        _validate_dashboard_cron_effective_job(
            {"prompt": body.prompt, "skills": skills, "script": script, "no_agent": no_agent})
        _validate_dashboard_cron_inbox({"no_agent": no_agent, "deliver": _cron_optional_text(body.deliver)})
        _validate_dashboard_cron_security(profile_name, {
            "prompt": body.prompt,
            "provider": _cron_optional_text(body.provider),
            "base_url": _cron_optional_text(body.base_url, strip_trailing_slash=True),
            "deliver": _cron_optional_text(body.deliver) or "local",
        })
        return _mutate_cron_for_profile(
            profile_name,
            "create_paused_draft" if draft_id else "create_job",
            **({"draft_id": draft_id} if draft_id else {}),
            prompt=body.prompt or "",
            schedule=body.schedule,
            name=body.name,
            repeat=body.repeat,
            deliver=_cron_optional_text(body.deliver) or "local",
            skills=skills,
            model=_cron_optional_text(body.model),
            provider=_cron_optional_text(body.provider),
            base_url=_cron_optional_text(body.base_url, strip_trailing_slash=True),
            script=script,
            context_from=context_from,
            # [] is an explicit zero-tool allowlist, not "unrestricted" (#82010/#148886).
            enabled_toolsets=_cron_string_list(body.enabled_toolsets, keep_empty=True),
            workdir=_cron_optional_text(body.workdir),
            no_agent=no_agent,
            timezone=_cron_optional_text(body.timezone),
            grace_minutes=body.grace_minutes,
            wrap_response=body.wrap_response,
            **({key: getattr(body, key) for key in ("paused", "paused_reason", "catch_up")
               if key in body.model_fields_set}),
            actor=actor)
    except HTTPException:
        raise
    except PausedDraftConflict as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    except Exception as e:
        _raise_if_cron_registration_error(e)
        _log.exception("POST /api/cron/jobs failed")
        raise HTTPException(status_code=400, detail=str(e))


def _fire_cron_job_for_profile(profile: str, job_id: str, *, force: bool = False) -> bool:
    """Run ONE due cron job for ``profile`` via the scheduler provider's ``fire_due``.

    DEPRECATED for NAS webhook fires — superseded by :func:`_forward_cron_fire_to_gateway`, since
    fires must run in the GATEWAY process (it owns the live adapters; the standalone path here
    cannot serve relay-fronted platforms or E2EE rooms). Retained for the dashboard trigger path
    and external callers on the web_deps late-binding seam; do not add new uses.
    """
    _profile_name, home = _cron_profile_home(profile)
    from cron.scheduler_provider import effective_cron_scheduler, provider_fire_due_accepts, provider_supports_force_fire
    with _cron_store_scope(home):
        provider = effective_cron_scheduler()
        if force:
            if not provider_supports_force_fire(provider):
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"Cron provider '{getattr(provider, 'name', 'custom')}' "
                        "does not support atomic forced firing of paused jobs"))
            return bool(provider.fire_due(job_id, adapters=None, loop=None, force=True))
        # Off-tick run-now: never stamp next_run_at as the occurrence (#104790); third-party
        # providers without the kwarg keep the legacy call.
        if provider_fire_due_accepts(provider, "manual"):
            return bool(provider.fire_due(job_id, adapters=None, loop=None, manual=True))
        return bool(provider.fire_due(job_id, adapters=None, loop=None))


def _profile_env_value(home: Path, key: str) -> str:
    """One value from a profile's own secret scope (``""`` when absent): ``build_profile_secret_scope``
    expands ``${VAR}`` references the way that profile's gateway does, so a templated
    ``API_SERVER_PORT=${PORT}`` is the port it listens on, not the literal template (#137080)."""
    from agent.secret_scope import build_profile_secret_scope

    return build_profile_secret_scope(home).get(key, "")


def _gateway_listener(profile: str, home: Path) -> tuple[bool, str, Path]:
    """``(multiplex, listener profile, listener home)`` of the gateway api_server serving *profile*.

    In multiplex mode only the DEFAULT profile's api_server is bound and exposes per-profile
    mirrors under ``/p/<profile>/…``, so a non-default profile's listener is the default home (a
    secondary's own API_SERVER_PORT is a port nothing listens on) — except for a profile marked
    ``gateway.standalone: true``, which runs its own gateway and listener.
    """
    multiplex = False
    try:
        # The live default gateway's own record, else the explicit flag — never the merged default:
        # an unset gateway.multiplex_profiles is settled by the gateway at boot, not by this process.
        from hermes_cli.gateway_multiplex_mode import default_gateway_multiplexes
        multiplex = default_gateway_multiplexes()
    except Exception:  # health: allow BLE001 -- moved from _gateway_fire_endpoint; detection must never fail a request
        _log.debug("gateway api_server: multiplex detection failed; assuming single-profile", exc_info=True)
    if multiplex and profile != "default":
        standalone = False
        try:
            from hermes_cli.profiles import profile_is_standalone
            standalone = profile_is_standalone(home)
        except Exception:  # health: allow BLE001 -- standalone check must never break listener resolution
            _log.debug("gateway api_server: standalone check failed for %s", profile, exc_info=True)
        if not standalone:
            from hermes_constants import get_default_hermes_root
            _log.info(
                "gateway api_server: multiplex gateway; %s is served by the default profile's "
                "listener", profile)
            return True, "default", get_default_hermes_root()
        return False, profile, home
    return multiplex, profile, home


def _listener_api_server_extra(listener_home: Path) -> dict:
    """``platforms.api_server.extra`` of the listener profile's config ({} when unreadable)."""
    from hermes_cli.config import load_config
    try:
        # Profile-scoped read through the CANONICAL loader (managed-scope overlay, ${ENV_VAR}
        # expansion) — never a raw yaml.safe_load (tests/hermes_cli/test_config_read_guard.py).
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override
        token = set_hermes_home_override(str(listener_home))
        try:
            profile_cfg = load_config()
        finally:
            reset_hermes_home_override(token)
        extra = cfg_get(profile_cfg, "platforms", "api_server", "extra", default=None)
        return extra if isinstance(extra, dict) else {}
    except Exception:  # health: allow BLE001 -- moved from _gateway_fire_endpoint; unreadable config falls back to env
        return {}


def _profile_setting(profile: str, home: Path, key: str) -> str:
    """*key* from the process env for the active profile, the profile's own .env otherwise."""
    import os as _os
    return _os.getenv(key, "") if profile == _cron_default_profile() else _profile_env_value(home, key)


def _gateway_api_target(profile: str, home: Path) -> tuple[str, str]:
    """``(loopback base URL, API_SERVER_KEY)`` of the gateway api_server serving *profile*, from one
    listener lookup. The key is the one that listener checks (the api_server's ``_expected_api_key``):
    a multiplexed profile's own key, never the default's; otherwise a usable ``API_SERVER_KEY``,
    which the gateway loads over ``platforms.api_server.extra.key`` (gateway/config_env.py), then
    that configured key. ``""`` when there is none."""
    listener = _gateway_listener(profile, home)
    multiplex, listener_profile, listener_home = listener
    extra = _listener_api_server_extra(listener_home)
    base = _listener_base(profile, listener, extra)
    from hermes_cli.auth import has_usable_secret
    if multiplex and profile != "default":
        # The secret mapping the gateway binds for this profile's requests (its .env plus external
        # secret sources and managed env), which ``_expected_api_key`` reads through get_secret.
        from gateway.run import _load_profile_secret_scope
        key = (_load_profile_secret_scope(home).get("API_SERVER_KEY") or "").strip()
        return base, key if has_usable_secret(key, min_length=16) else ""
    key = _profile_setting(listener_profile, listener_home, "API_SERVER_KEY").strip()
    if has_usable_secret(key, min_length=16):
        return base, key
    configured = extra.get("key")
    return base, configured.strip() if isinstance(configured, str) else ""


def _listener_base(profile: str, listener: tuple[bool, str, Path], extra: dict) -> str:
    """Loopback base URL of *listener* (from :func:`_gateway_listener`) for *profile*.

    Port resolution mirrors the gateway's for the LISTENER-OWNER profile (process env for the active
    profile, the profile's own .env otherwise): ``API_SERVER_PORT`` when ``API_SERVER_KEY`` is
    usable, which the gateway loads over the configured port (gateway/config_env.py), then
    ``platforms.api_server.extra.port`` in its config.yaml (*extra*), then ``API_SERVER_PORT``
    (the adapter's own fallback), then 8642. Loopback is safe: dashboard and gateway share a
    network namespace in every supported deployment.
    """
    from hermes_cli.auth import has_usable_secret
    multiplex, listener_profile, listener_home = listener
    try:
        configured = int(extra.get("port") or 0)
    except (TypeError, ValueError):
        configured = 0
    try:
        env_port = int(_profile_setting(listener_profile, listener_home, "API_SERVER_PORT") or 0)
    except ValueError:
        env_port = 0
    env_key = _profile_setting(listener_profile, listener_home, "API_SERVER_KEY")
    if env_port and has_usable_secret(env_key, min_length=16):
        port = env_port
    else:
        port = configured or env_port or 8642
    if multiplex and profile != "default":
        return f"http://127.0.0.1:{port}/p/{profile}"
    return f"http://127.0.0.1:{port}"


# Covers the gateway's startup wait for a cold-booted fire (gateway/platforms/api_server_fire_startup.py,
# 7s) plus token verification.
_FIRE_HANDOFF_TIMEOUT_SECONDS = 10.0


def _hand_fire_to_gateway(
    profile: str, home: Path, job_id: str, authorization: str, fire_at: Optional[str],
) -> Optional[tuple[int, dict[str, Any]]]:
    """Blocking half of :func:`_forward_cron_fire_to_gateway`: the ``cron-fire`` control-socket verb
    (``gateway/cron_fire.py``) of the gateway serving *profile*."""
    token = authorization[7:].strip() if authorization.startswith("Bearer ") else ""
    params = {"job_id": job_id, "token": token, "home": str(home), **({"fire_at": fire_at} if fire_at else {})}
    return _ask_gateway_cron(profile, home, "cron-fire", params)


def _ask_gateway_cron_checked(
    profile: str,
    home: Path,
    verb: str,
    params: dict,
    *,
    listener_home: Optional[Path] = None,
    actor_subject: Optional[str] = None,
    credential: Optional[str] = None,
) -> tuple[Optional[tuple[int, dict[str, Any]]], bool]:
    """``((status, body) | None, reached)`` from a cron *verb* on the control socket of the gateway
    serving *profile*. ``reached`` is False only when the transport could not connect (zero bytes
    sent), so non-idempotent callers such as ``cron-run-now`` know whether retrying is safe.
    A gateway owner-gate refusal (Req 17) answers 403, never the retryable 503. A forwarded
    ``actor_subject`` rides with the gateway-signed ``actor_subject_token`` minted here from the
    login ``credential`` (Req 21b); the credential is never logged."""
    from gateway.control_socket import query_gateway_control_response
    from gateway.toolset_access import is_owner_refusal
    if listener_home is None:
        _multiplex, _listener_profile, listener_home = _gateway_listener(profile, home)
    if actor_subject is not None:
        from gateway.control_socket import signed_forward_params
        params = signed_forward_params(listener_home, params, actor_subject, credential,
                                       timeout=_FIRE_HANDOFF_TIMEOUT_SECONDS)
    answer, reached, error = query_gateway_control_response(
        listener_home, verb, params=params, timeout=_FIRE_HANDOFF_TIMEOUT_SECONDS,
    )
    if is_owner_refusal(error):
        return (403, {"error": "owner-only action", "job_id": params.get("job_id")}), True
    status, body = (answer or {}).get("status"), (answer or {}).get("body")
    if not isinstance(status, int) or not isinstance(body, dict):
        _log.warning("cron %s hand-off to the gateway serving %s got no answer from its control socket (%s)",
                     verb, profile, listener_home)
        return None, reached
    return (status, body), True


def _ask_gateway_cron(
    profile: str,
    home: Path,
    verb: str,
    params: dict,
    *,
    listener_home: Optional[Path] = None,
    actor_subject: Optional[str] = None,
    credential: Optional[str] = None,
) -> Optional[tuple[int, dict[str, Any]]]:
    """``(status, body)`` from a cron *verb* on the control socket of the gateway serving *profile*;
    None when it does not answer."""
    return _ask_gateway_cron_checked(profile, home, verb, params, listener_home=listener_home,
                                     actor_subject=actor_subject, credential=credential)[0]


def _gateway_discovery_reason(found: Any) -> str:
    return f"gateway_{found.state}:{found.reason_code or 'not_ready'}"


def _run_cron_job_on_gateway(profile: str, job_id: str, *, force: bool, relay: Any = None,
                             actor_subject: Optional[str] = None,
                             credential: Optional[str] = None) -> bool:
    """The dashboard's Run now while the session relay hands this process's chats to the gateway
    (``dashboard.sessions: gateway``): the gateway claims and runs it (its ``cron-run-now`` verb,
    ``gateway/cron_fire.py``), never this process. True when the gateway claimed this run.
    ``actor_subject``: the dashboard login to forward for the gateway owner gate (Req 17); set on
    every HTTP forward, empty without a login, never the webserver's OS user.

    When the target profile's owner home is attach-only (``attach_only_reason(owner_home)``), only
    discover an already-running gateway (never start one): relay if one is answering, otherwise fall
    back to in-process execution, matching ``/api/ws``. Otherwise try the control socket directly
    first; if no listener could be connected (zero bytes sent), ensure/start that profile's gateway
    via ``_resolve_gateway(home, start=True)`` and retry once. If the fast-path request already
    connected to a gateway and timed out or got no valid reply, raise 503 immediately without
    retrying so a manual click cannot run the job twice. Any other unavailable gateway raises 503
    naming the discovery/relay reason and runs nothing in ``serve``."""
    from hermes_cli import web_server_session_relay as session_relay
    from hermes_cli.gateway_runtime import attachable, control_home_for, gateway_profile_home

    profile_name, home = _cron_profile_home(profile)
    owner_home = gateway_profile_home(home)
    params = {"job_id": job_id, "home": str(home), "force": force}
    if actor_subject is not None:
        params["actor_subject"] = actor_subject

    attach_only = session_relay.attach_only_reason(owner_home) is not None
    if attach_only:
        answer, reached = None, False
    else:
        answer, reached = _ask_gateway_cron_checked(profile_name, home, "cron-run-now", params,
                                                    actor_subject=actor_subject, credential=credential)
    if answer is None and not reached:
        found = (
            session_relay._resolve_gateway(home, 0.0, start=False)
            if attach_only
            else session_relay._resolve_gateway(home, start=True)
        )
        if session_relay._local_owner(found):
            return _fire_cron_job_for_profile(profile_name, job_id, force=force)
        if not attachable(found):
            reason = _gateway_discovery_reason(found)
            _log.warning("cron run-now refused for profile %s: %s%s", profile_name, reason,
                         f" ({found.detail})" if getattr(found, "detail", None) else "")
            raise HTTPException(status_code=503, detail=f"gateway_unavailable: {reason}")
        answer = _ask_gateway_cron(
            profile_name, home, "cron-run-now", params,
            listener_home=control_home_for(owner_home, found.endpoint),
            actor_subject=actor_subject, credential=credential,
        )
    if answer is None:
        relay_home = getattr(relay, "home", None)
        same_home = relay_home is None or gateway_profile_home(relay_home) == owner_home
        reason = (
            "control_socket_no_answer"
            if reached
            else (relay.snapshot().get("reason") if relay is not None and same_home else None)
            or "control_socket_no_answer"
        )
        raise HTTPException(status_code=503, detail=f"gateway_unavailable: {reason}")
    status, body = answer
    if status in (200, 202):
        return bool(body.get("claimed"))
    raise HTTPException(status_code=status, detail=str(body.get("error") or "cron run refused by the gateway"))


async def _forward_cron_fire_to_gateway(
    profile: str, job_id: str, authorization: str, *, fire_at: Optional[str] = None,
) -> Optional[tuple[int, dict[str, Any]]]:
    """Hand a Chronos fire callback (same job_id, ``fire_at`` and NAS bearer) to the gateway process.
    ``fire_at`` names the slot, so a retry of a fire this hand-off timed out on (the gateway may
    still run it) loses its claim.

    The dashboard is the hosted deployment's only public HTTP door, but cron execution belongs to
    the GATEWAY process (live adapters → relay-fronted platforms and E2EE rooms work). The hand-off
    uses the gateway's owner-only control socket, which every running gateway binds, never the API
    server channel, so a user switching that channel off cannot stop scheduled jobs. The gateway
    re-verifies the JWT itself.

    Returns ``(status_code, body)``, or ``None`` when the gateway is unreachable (scale-to-zero
    wake, restart, stopped). The caller maps None to 503 so NAS retries (store CAS de-dupes a
    double fire) — unless :func:`_gateway_intentionally_stopped`, in which case it drops the fire
    with 200: retrying into an operator-stopped gateway can never succeed.
    """
    _profile_name, home = _cron_profile_home(profile)
    return await asyncio.to_thread(_hand_fire_to_gateway, _profile_name, home, job_id, authorization, fire_at)


def _gateway_intentionally_stopped(profile: Optional[str]) -> bool:
    """True when the profile's gateway is stopped BY OPERATOR INTENT.

    Reads the durable ``desired_state`` of gateway_state.json, written only by the s6 lifecycle
    commands (``gateway stop`` persists "stopped"; start/restart persist "running") and by boot
    (records a legacy running/draining/degraded as "running"), never in transient windows (crash
    loops, drains, wakes) — so it splits "retry will eventually succeed" from "retry can never
    succeed". Deliberately does NOT fall back to the volatile ``gateway_state`` runtime field: a
    legacy/crashed file must stay on the retryable-503 path. Any resolution or parse failure
    returns False (fail open toward retry).
    """
    import json as _json
    try:
        data = _json.loads((_cron_profile_home(profile)[1] / "gateway_state.json").read_text(encoding="utf-8-sig"))
        return isinstance(data, dict) and data.get("desired_state") == "stopped"
    except Exception:
        return False

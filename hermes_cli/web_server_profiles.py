"""Profile-scoped helpers: profile discovery fallback, profile dir/MCP-server writes,
the profile/config scope context managers, skills-hub and tools/analytics catalog helpers.
"""

import asyncio
import functools
import logging
import hashlib
import os
import re
import sys
import threading
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from fastapi import HTTPException
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from hermes_cli.config import DEFAULT_CONFIG, get_process_hermes_home
from hermes_cli.web_server_gateway import _ACTION_LOG_FILES
from hermes_constants import hermes_home_key

# Same logger the code used before extraction (record parity).
_log = logging.getLogger("hermes_cli.web_server")


def _safe(callable_: Callable[[], Any], default: Any) -> Any:
    try:
        return callable_()
    except Exception:
        return default


def _is_current_profile(profile: Optional[str]) -> bool:
    """None/""/"current" all mean the dashboard's own profile."""
    requested = (profile or "").strip()
    return not requested or requested.lower() == "current"


@contextmanager
def _hermes_home_scope(path) -> Any:
    """Scope ``load_config``/``save_config`` (anything resolving ``get_hermes_home()`` at call
    time) to ``path`` for the block via the context-local HERMES_HOME override."""
    from hermes_constants import set_hermes_home_override, reset_hermes_home_override
    token = set_hermes_home_override(str(path))
    try:
        yield
    finally:
        reset_hermes_home_override(token)


def serving_profile_name() -> str:
    """This process's OWN profile name — but only when that name provably resolves back
    to the process home.

    The dashboard SPA needs an explicit scope for requests it fires before the profile
    switcher has resolved: a destructive route now 400s on an unnamed profile as soon as
    the host serves more than one, and "" would otherwise mean "whichever home this
    process launched with" anyway. Naming it is only safe if the name cannot resolve
    ELSEWHERE, so a custom HERMES_HOME outside ``profiles/`` (``get_active_profile_name()``
    answers ``"custom"``) returns "" and keeps the old unnamed behaviour rather than
    risking a wrong-profile write.
    """
    from hermes_cli import profiles as profiles_mod
    try:
        name = (profiles_mod.get_active_profile_name() or "").strip()
        if not name or name == "custom":
            return ""
        return name if profiles_mod.profile_matches_home(name, get_process_hermes_home()) else ""
    except Exception:
        return ""


def _is_other_profile(profile: Optional[str]) -> bool:
    """True when ``profile`` names a profile other than this process's own."""
    if _is_current_profile(profile):
        return False
    try:
        target = _resolve_profile_dir(profile.strip())
    except HTTPException:
        return True
    return target.resolve() != get_process_hermes_home().resolve()


def _approval_mode_of(config: dict[str, Any]) -> str:
    """Normalize approvals.mode from an in-memory config document. Both sides of the
    broadcast comparison use in-memory documents: re-reading through the config cache after
    a save can serve the pre-save document when the replacement file collides on the
    (mtime_ns, size) cache key, suppressing the broadcast exactly when the mode changed."""
    from approval.context import _normalize_approval_mode
    approvals = config.get("approvals")
    default_mode = (DEFAULT_CONFIG.get("approvals") or {}).get("mode", "manual")
    mode = approvals.get("mode", default_mode) if isinstance(approvals, dict) else default_mode
    return _normalize_approval_mode(mode)


def _broadcast_gateway_session_info() -> None:
    """Broadcast session.info on the in-process gateway when it's loaded (``sys.modules``
    guard, not an import: gateway never imported means no live sessions to notify)."""
    server = sys.modules.get("tui_gateway.server")
    if server is None:
        return
    try:
        server.broadcast_session_info()
    except Exception:
        _log.exception("session.info broadcast after config save failed")


_MODEL_ENTRY_METADATA = ("canonical_model", "reasoning_effort")


def _parse_model_entries(resp: Any) -> list[dict[str, str]]:
    """Model rows from an OpenAI-compatible ``/v1/models`` response as ``{"id": ..}`` dicts,
    keeping the alias metadata a gateway may advertise (``canonical_model``,
    ``reasoning_effort``). Flattening to bare ids lost that, so Desktop stored a reasoning
    alias as the literal upstream model (#93622). Accepts ``{"data": [{"id": ..}]}`` or a
    bare ``{"data": ["id", ..]}``; ``[]`` on any parse/HTTP error so a slightly
    non-standard endpoint never hard-blocks."""
    try:
        if not resp.is_success:
            return []
        payload = resp.json()
    except Exception:
        return []
    data = payload.get("data") if isinstance(payload, dict) else payload
    if not isinstance(data, list):
        return []
    entries: list[dict[str, str]] = []
    for item in data:
        model_id = str((item.get("id") if isinstance(item, dict) else item) or "").strip()
        if not model_id:
            continue
        entry = {"id": model_id}
        if isinstance(item, dict):
            for key in _MODEL_ENTRY_METADATA:
                value = str(item.get(key) or "").strip()
                if value:
                    entry[key] = value
        entries.append(entry)
    return entries


def _parse_model_ids(resp: Any) -> list[str]:
    """Bare model ids from a ``/v1/models`` response (see :func:`_parse_model_entries`)."""
    return [entry["id"] for entry in _parse_model_entries(resp)]


def _fallback_profile_entry(profiles_mod, name: str, home: Path, *, is_default: bool,
                            has_env: bool, gateway_running: Callable[[], bool]) -> dict[str, Any]:
    model, provider = _safe(lambda: profiles_mod._read_config_model(home), (None, None))
    meta = _safe(lambda: profiles_mod.read_profile_meta(home), {}).get
    return {
        "name": name, "path": str(home), "is_default": is_default, "model": model,
        "provider": provider, "has_env": has_env,
        "skill_count": _safe(lambda: profiles_mod._cached_skill_count(home), 0),
        "gateway_running": _safe(gateway_running, False),
        "description": meta("description", ""), "description_auto": meta("description_auto", False),
        "bot_title": meta("bot_title", ""), "ui_meta": meta("ui_meta", {}),
        "distribution_name": None, "distribution_version": None, "distribution_source": None,
        "has_alias": False}


def _fallback_profile_dicts(profiles_mod) -> list[dict[str, Any]]:
    profiles: list[dict[str, Any]] = []
    default_home = profiles_mod._get_default_hermes_home()
    if default_home.is_dir():
        profiles.append(_fallback_profile_entry(
            profiles_mod, "default", default_home, is_default=True,
            has_env=(default_home / ".env").exists(),
            gateway_running=lambda: profiles_mod._check_gateway_running(default_home)))

    profiles_root = profiles_mod._get_profiles_root()
    if profiles_root.is_dir():
        # os.scandir (context-managed) rather than Path.iterdir: an exception mid-iteration
        # must not leak the directory fd — the sidebar polls every few seconds, so a leak
        # exhausts RLIMIT_NOFILE within days.
        with os.scandir(profiles_root) as scan:
            entries = sorted(scan, key=lambda e: e.name)
        for entry in entries:
            home = Path(entry.path)
            # Live only, like list_profiles: a tombstoned dir is a recovery notice (unfinished_deletes).
            if (not entry.is_dir() or not profiles_mod._PROFILE_ID_RE.match(entry.name)
                    or not _safe(lambda: profiles_mod.named_profile_is_live(home), False)):
                continue
            profiles.append(_fallback_profile_entry(
                profiles_mod, entry.name, home, is_default=False,
                has_env=_safe(lambda: (home / ".env").exists(), False),
                gateway_running=lambda home=home, name=entry.name: (
                    profiles_mod._check_gateway_running(home)
                    or profiles_mod._served_by_running_multiplexer(name))))
    return profiles


def _resolve_profile_dir(name: str) -> Path:
    """Validate ``name`` and resolve to its directory or raise an HTTPException."""
    from hermes_cli import profiles as profiles_mod
    try:
        profiles_mod.validate_profile_name(name)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if not profiles_mod.profile_exists(name):
        raise HTTPException(status_code=404, detail=f"Profile '{name}' does not exist.")
    return profiles_mod.get_profile_dir(name)


# Skills & Tools endpoints accept an optional ``profile`` query param so the dashboard can
# manage ANY profile's skills/toolsets ("Set as active" only flips the sticky active_profile
# file for FUTURE invocations, which misled users into thinking toggles landed there).


_SKILLS_PROFILE_LOCK = threading.RLock()


@contextmanager
def _profile_scope(profile: Optional[str]):
    """``_config_profile_scope(profile)`` held under ``_SKILLS_PROFILE_LOCK``. Yields the profile dir
    for a named profile, None for the current one.

    The lock serializes every scoped request in this process. Several bodies still do a bare
    ``load_config``/``save_config`` read-modify-write without ``CONFIG_MUTATION_LOCK`` (MCP catalog
    install, platform toggles, the raw config editor, credential mirror scrubs), and the lock is
    what keeps them from losing a concurrent ``config_write_scope`` update.
    """
    with _config_profile_scope(profile) as scoped, _SKILLS_PROFILE_LOCK:
        yield scoped


# The home this request already pulled off the loop (``prepare_requested_profile_secrets``); its scope
# entry then builds from that attempt instead of pulling again on the loop when a source failed.
_PULLED_FOR_REQUEST: ContextVar[Optional[str]] = ContextVar("dashboard_profile_pulled", default=None)


# (event loop, home key, scope generation) -> the off-loop pull in flight for it: concurrent requests
# for one profile share one pull; once it finishes the next request pulls afresh (as main re-pulled on
# every scope entry), so a source fixed outside the dashboard is seen at once.
_PULLS_IN_FLIGHT: dict[tuple, asyncio.Task] = {}


def route_reads_profile(request: Any) -> bool:
    """Whether the route *request* matches declares a ``profile`` query parameter: the dashboard's
    handlers that bind ``?profile=`` (and so enter ``_config_profile_scope``) all take it, so a request
    to any other route never waits on that profile's secret pull."""
    from fastapi.dependencies.utils import get_flat_dependant
    from starlette.routing import Match
    for route in request.app.router.routes:
        if route.matches(request.scope)[0] is Match.FULL:
            dependant = getattr(route, "dependant", None)
            return dependant is not None and any(
                (param.alias or param.name) == "profile" for param in get_flat_dependant(dependant).query_params)
    return False


async def prepare_requested_profile_secrets(profile: Optional[str]) -> None:
    """Pull a requested profile's external secret sources in a worker before its handler enters
    ``_config_profile_scope`` on the event loop: the request waits for a cold or reloading pull there,
    and the scope's own hydrate then returns the loaded snapshot instead of stalling the loop (#152902).
    One pull per (home, scope generation) at a time, shared by every request that arrives while it
    runs. Best effort: an unknown name or a failing source leaves the handler to meet it as before,
    without pulling again on the loop."""
    from agent.prepared_scopes import scope_generation
    from hermes_cli.config_backend import ConfigBackendUnavailable
    from hermes_cli.env_loader import hydrate_profile_secret_sources, secret_sources_ready
    if _is_current_profile(profile):
        return
    try:
        profile_dir = _resolve_profile_dir(str(profile).strip())
        if profile_dir.resolve() == get_process_hermes_home().resolve() or secret_sources_ready(profile_dir):
            return
        key = hermes_home_key(profile_dir)
        attempt = (asyncio.get_running_loop(), key, scope_generation())
        if (pull := _PULLS_IN_FLIGHT.get(attempt)) is None:
            pull = asyncio.ensure_future(asyncio.to_thread(hydrate_profile_secret_sources, profile_dir))
            _PULLS_IN_FLIGHT[attempt] = pull
            pull.add_done_callback(functools.partial(_pull_done, attempt))
        _PULLED_FOR_REQUEST.set(key)  # this request's scope binds what the shared pull loaded
        await asyncio.shield(pull)
    except (Exception, ConfigBackendUnavailable):  # health: allow BLE001 -- the handler's own scope entry meets it (its 503 included)
        _log.debug("Off-loop secret preparation for profile %r failed", profile, exc_info=True)


def _pull_done(attempt: tuple, pull: asyncio.Future) -> None:
    if _PULLS_IN_FLIGHT.get(attempt) is pull:
        del _PULLS_IN_FLIGHT[attempt]
    if not pull.cancelled() and pull.exception() is not None:
        _log.debug("Off-loop secret pull for %s failed", attempt[1], exc_info=pull.exception())


@contextmanager
def _config_profile_scope(profile: Optional[str], *, named: bool = False):
    """Await-safe profile scope: the task-local HERMES_HOME contextvar PLUS the profile's secret
    scope, without the process-wide lock ``_profile_scope`` adds. None/""/"current" = no override.

    Home alone left ``get_secret`` on the dashboard process's ``os.environ`` - the DEFAULT
    profile's values - so ``GET /api/config?profile=B`` expanded B's ``${VAR}`` refs to the default
    profile's plaintext credentials and ``load_gateway_config()`` under B's home bridged B's YAML
    settings into the shared process env (``yaml_env_setter`` skips only under a secret scope).
    A request for another profile's home also flips this process to fail-closed multi-profile
    hosting (``tui_gateway/launch_profile_policy.py``), so any remaining unscoped read raises
    instead of borrowing; the dashboard's own profile then runs under its frozen-launch-env scope.

    Explicit names resolving to the process home retain current-profile semantics.
    Still enter the requested home so a nested scope cannot retain another profile.
    None/""/"current" mean the request's EFFECTIVE home: a task-local override (a secondary
    profile's native ticket, ``native_profile_scope``) is that profile, so it gets that profile's
    secret scope rather than the launch profile's. ``named=True`` (a ``/profiles/{name}`` path) skips
    that alias: there ``current`` is a real profile's name.
    """
    from agent.secret_scope import build_profile_secret_scope, reset_secret_scope, set_secret_scope
    from hermes_cli.env_loader import hydrate_profile_secret_sources
    from hermes_constants import get_hermes_home, get_hermes_home_override
    from tui_gateway.launch_profile_policy import activate_multi_profile_hosting, launch_secret_scope

    process_home = get_process_hermes_home()
    if not named and _is_current_profile(profile):
        profile_dir = get_hermes_home() if get_hermes_home_override() else None
    else:
        profile_dir = _resolve_profile_dir(profile.strip())
    scoped = None if profile_dir is None or profile_dir.resolve() == process_home.resolve() else profile_dir
    if scoped is not None:
        activate_multi_profile_hosting()
        if _PULLED_FOR_REQUEST.get() != hermes_home_key(scoped):  # pulled off-loop by the middleware
            hydrate_profile_secret_sources(scoped)
        secrets = build_profile_secret_scope(scoped)
    else:
        # The dashboard's own profile: its launch-env scope (live env + .env while single-profile, so
        # systemd / op-run injection keeps resolving; frozen at activation afterwards). Bound even
        # before any secondary is served so the request's credential source is decided HERE: a
        # concurrent first ``?profile=B`` request flips ``get_secret`` to fail closed mid-request,
        # and an unscoped launch request would then raise ``UnscopedSecretError`` on its next read.
        secrets = launch_secret_scope(process_home)
    with (_hermes_home_scope(profile_dir) if profile_dir is not None else nullcontext()):
        token = set_secret_scope(secrets, profile_home=str(profile_dir or process_home))
        try:
            yield scoped
        finally:
            reset_secret_scope(token)


# Terminal backend picker rows — GUI counterpart of terminal.backend. Keep in sync with
# tools/terminal_tool.py::_create_environment and the terminal.backend enum.

# --------------------------------------------------------------------------- Terminal execution backend
# picker — the GUI counterpart of terminal.backend in config.yaml. Each row carries a fast, defensive health
# probe (Docker daemon reachable, SSH host configured, Modal/Daytona credentials present) so the
# Capabilities panel can render Ready / Needs setup guidance instead of a bare enum (issues #57738 /
# #63783). Probes must never raise — a probe failure renders as a status, not a 500.
# ---------------------------------------------------------------------------
_TERMINAL_BACKENDS: list[dict[str, str]] = [
    dict(zip(("name", "label", "description"), row)) for row in (
        ("local", "Local", "Run commands directly on this machine. No isolation."),
        ("docker", "Docker / Podman",
         "Run commands in an isolated Docker or Podman container with a persistent workspace."),
        ("modal", "Modal", "Run commands in a Modal cloud sandbox."),
        ("daytona", "Daytona", "Run commands in a Daytona cloud sandbox."),
        ("ssh", "SSH", "Run commands on a remote host over SSH."))]


def _plugin_terminal_backend_rows() -> list[dict[str, str]]:
    """Picker rows for plugin-registered terminal backends (fail-soft)."""
    rows: list[dict[str, str]] = []
    try:
        from hermes_cli.plugins import discover_plugins
        discover_plugins()  # idempotent — plugin state may not be loaded yet
    except Exception:
        pass
    try:
        from agent.terminal_env_registry import list_providers
        for provider in list_providers():
            try:
                rows.append({"name": provider.name.strip().lower(), "label": provider.display_name,
                             "description": provider.description})
            except Exception:
                continue
    except Exception:
        return rows
    return rows


# Token / cost analytics helpers.
_AUX_COUNTERS = ("input_tokens", "output_tokens", "estimated_cost", "api_calls")


def _token_volume(row: dict[str, Any]) -> Any:
    return (row.get("input_tokens") or 0) + (row.get("output_tokens") or 0)


def _aux_usage_rows(persistence, cutoff: float) -> list[dict[str, Any]]:
    """Per-(model, task) auxiliary usage within the window: the task-dimension rows
    (task != '') record_auxiliary_usage writes. [] when the store predates the task
    column (older DB opened read-only by newer code) or the read fails.

    See #23270.
    """
    try:
        return persistence.usage_analytics.auxiliary_usage_by_model_task(started_after=cutoff)
    except Exception:
        return []


def _merge_aux_into_by_model(
    by_model: list[dict[str, Any]], aux_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fold aux usage rows into the sessions-derived per-model list. Aux usage lives only in
    session_model_usage (never in the sessions counters), so this cannot double-count;
    models that ONLY appear via aux calls (e.g. a vision model) get their own entry."""
    if not aux_rows:
        return by_model
    merged: dict[str, dict[str, Any]] = {row.get("model") or "unknown": row for row in by_model}
    for aux in aux_rows:
        model = aux.get("model") or "unknown"
        target = merged.setdefault(model, {"model": model, "input_tokens": 0, "output_tokens": 0,
                                           "estimated_cost": 0, "sessions": 0, "api_calls": 0})
        for key in _AUX_COUNTERS:
            target[key] = (target.get(key) or 0) + (aux.get(key) or 0)
        target.setdefault("aux_tasks", []).append(
            {"task": aux.get("task") or "", **{key: aux.get(key) or 0 for key in _AUX_COUNTERS}})
    return sorted(merged.values(), key=_token_volume, reverse=True)


def _aux_task_summary(aux_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate aux usage rows across models into a per-task summary."""
    by_task: dict[str, dict[str, Any]] = {}
    for aux in aux_rows:
        task = aux.get("task") or ""
        d = by_task.setdefault(task, {"task": task, "input_tokens": 0, "output_tokens": 0,
                                      "estimated_cost": 0, "api_calls": 0, "models": []})
        for key in _AUX_COUNTERS:
            d[key] += aux.get(key) or 0
        model = aux.get("model") or "unknown"
        if model not in d["models"]:
            d["models"].append(model)
    return sorted(by_task.values(), key=_token_volume, reverse=True)


def _profile_cli_args(profile: Optional[str]) -> list[str]:
    """``["-p", <name>]`` for a validated named profile, else ``[]``. Hub actions run in
    a fresh ``hermes`` subprocess whose ``_apply_profile_override()`` reads ``-p`` from argv —
    the only mechanism that reaches import-time-bound globals like ``skills_hub.SKILLS_DIR``.
    ``default`` is a real named target, not an alias for the dashboard's own profile:
    selector-less argv would make the child resolve the ambient ``HERMES_HOME`` (the launch
    profile under a pooled ``-p X serve``), not the default home."""
    requested = (profile or "").strip()
    if not requested or requested.lower() == "current":
        return []
    from hermes_cli import profiles as profiles_mod
    _resolve_profile_dir(requested)
    return ["-p", profiles_mod.normalize_profile_name(requested)]


def _hub_action_name(verb: str, key: str, profile: Optional[str] = None) -> str:
    """Unique per-skill hub action name (+ registered log file): ``_spawn_hermes_action``
    tracks one process/log per name, so a shared "skills-install" would make concurrent
    row-level actions overwrite each other. Slug (readable) + hash (collision-proof)."""
    slug = re.sub(r"[^a-z0-9]+", "-", key.lower()).strip("-")[:48] or "skill"
    profile_key = (profile or "current").strip().lower()
    digest = hashlib.sha1(f"{profile_key}:{key}".encode(), usedforsecurity=False).hexdigest()[:8]
    name = f"skills-{verb}-{slug}-{digest}"
    _ACTION_LOG_FILES.setdefault(name, f"action-{name}.log")
    return name


def _installed_hub_identifiers(profile: Optional[str] = None) -> dict:
    """identifier -> installed lock entry for hub-installed skills (UI marks installed search
    results and catalog cards). Scoped to ``profile``'s skills/.hub/lock.json when given —
    HubLockFile takes an explicit path, sidestepping the import-time LOCK_FILE binding. {} when
    unreadable.

    Keyed by ``HubLockFile.by_identifier``, so a ClawHub install also answers to the
    ``clawhub/<slug>`` id a catalog card installs. Search lists a ClawHub skill by its bare
    slug; a client looks such a hit up under that card id, going by the hit's source."""
    try:
        from tools.skills_hub import HubLockFile
        if _is_current_profile(profile):
            lock = HubLockFile()
        else:
            profile_dir = _resolve_profile_dir(profile.strip())
            lock = HubLockFile(profile_dir / "skills" / ".hub" / "lock.json")
        keys = ("name", "trust_level", "scan_verdict")
        return {identifier: {k: entry.get(k) for k in keys}
                for identifier, entry in lock.by_identifier().items()}
    except HTTPException:
        raise  # an unknown profile is the scope's 404, not an unreadable lock file
    except Exception:
        return {}

"""Opt-in remote-placement runtime helpers for delegated subagents.

Bridges :mod:`agent.placement_provider` and :mod:`agent.placement_registry` into
``delegate_task`` schema building, snapshot pinning, route parameter stripping, child
construction, ``_ChildRun.seed_workspace()``, CUA gating, non-resumability, and sole
idempotent deferred-safe teardown. When no placement provider is registered or configured,
every entry point here is a fast no-op.
"""

from __future__ import annotations

from contextlib import contextmanager
import contextvars
from dataclasses import dataclass, replace
import functools
import json
import logging
from pathlib import Path
import re
import sys
import threading
from typing import Any, Callable, Collection, Mapping, Optional

from agent.delegation_provider import RESERVED_TASK_PARAMETERS
from agent.interrupt_compat import _accepts_keyword
from agent.placement_provider import PlacementError, PlacementHandle, PlacementPlan, PlacementProvider
from agent.placement_registry import (
    configured_provider,
    get_active_provider,
    get_provider_for_pin,
    has_registered_providers,
    load_placement_config,
    provider_rule_revision,
)

logger = logging.getLogger("agent.subagents.spawn")

PLACED_TOOLSETS: tuple[str, ...] = ("terminal", "file")
PLACED_CUA_TOOLSET = "computer_use"
PLACED_BROWSER_TOOLSET = "browser"
REMOTE_PLACED_KEY = "_remote_placed"
#: Pinned provider name of a session settled on running its tasks here (a name config reserves for "off"), so
#: it is not mistaken for one that never recorded a pin (absent or ``None``).
LOCAL_PIN_PROVIDER = "local"

_PARAM_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]+")
_MAX_NOTE_CHARS = 1536
_MAX_PATH_HINTS = 16
_PLACED_SUBAGENTS_CAP = 1024
_FORBIDDEN_PARAMS = RESERVED_TASK_PARAMETERS | frozenset({"device"})


@dataclass(frozen=True)
class PlacedTaskState:
    """Active hub-assigned remote placement state for one running child task key."""

    enrolled_target_id: str
    kind: str
    allow_cua: bool = False
    allow_cua_check: Optional[Callable[[], bool]] = None
    windows: bool = False
    allow_browser: bool = False
    allow_browser_check: Optional[Callable[[], bool]] = None
    cdp_url: Optional[str] = None


@dataclass(frozen=True)
class _BoundPlacement:
    remote_cwd: str
    is_windows: bool
    allow_cua: bool = False
    allow_browser: bool = False
    allow_browser_check: Optional[Callable[[], bool]] = None
    cdp_url: Optional[str] = None


_lock = threading.Lock()
_placed_tasks: dict[str, PlacedTaskState] = {}
_placed_subagents: dict[str, Optional[str]] = {}
_placed_task_var: contextvars.ContextVar[str] = contextvars.ContextVar("active_placed_task_id", default="")
_UNSET = object()


def _filter_accepted_kwargs(fn: Any, kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """Return the subset of *kwargs* that *fn* can accept by keyword."""
    return {name: value for name, value in kwargs.items() if _accepts_keyword(fn, name)}


@contextmanager
def bind_placed_task(task_id: Optional[str]):
    """Bind *task_id* as the active placed remote task on the current execution context."""
    token = _placed_task_var.set(task_id if isinstance(task_id, str) and task_id else "")
    try:
        yield
    finally:
        _placed_task_var.reset(token)


def active_placed_task_id(task_id: Optional[str] = None) -> str:
    """Return *task_id* when non-empty, else the bound placed-task ID in this context (or ``""``)."""
    return task_id if isinstance(task_id, str) and task_id else _placed_task_var.get()


def active_placed_task(task_id: Optional[str] = None) -> Optional[PlacedTaskState]:
    """Return active :class:`PlacedTaskState` for *task_id* or the bound execution context."""
    tid = active_placed_task_id(task_id)
    return get_placed_task(tid) if tid else None


def _qualified_key(task_id: Optional[str]) -> Optional[str]:
    if not isinstance(task_id, str) or not task_id:
        return None
    from tools.terminal_tool import _qualify_task_key

    return _qualify_task_key(task_id)


def mark_placed_task(
    task_id: str,
    *,
    enrolled_target_id: str,
    kind: str = "device",
    allow_cua: bool = False,
    allow_cua_check: Optional[Callable[[], bool]] = None,
    windows: bool = False,
    allow_browser: bool = False,
    allow_browser_check: Optional[Callable[[], bool]] = None,
    cdp_url: Optional[str] = None,
) -> None:
    """Record *task_id* (profile-qualified) as actively bound to a remote target."""
    key = _qualified_key(task_id)
    if key is None:
        return
    from tools.builtin.files import state as file_state

    file_state.set_task_target(key, enrolled_target_id, windows=windows)
    state = PlacedTaskState(
        enrolled_target_id=enrolled_target_id,
        kind=kind,
        allow_cua=bool(allow_cua),
        allow_cua_check=allow_cua_check if callable(allow_cua_check) else None,
        windows=bool(windows),
        allow_browser=bool(allow_browser),
        allow_browser_check=allow_browser_check if callable(allow_browser_check) else None,
        cdp_url=cdp_url.strip() if isinstance(cdp_url, str) and cdp_url.strip() else None,
    )
    with _lock:
        _placed_tasks[key] = state


def unmark_placed_task(task_id: str) -> None:
    """Remove *task_id* (profile-qualified) from active placed tasks and FileLedger task targets."""
    key = _qualified_key(task_id)
    if key is None:
        return
    with _lock:
        _placed_tasks.pop(key, None)
    from tools.builtin.files import state as file_state

    file_state.clear_task_target(key)


def get_placed_task(task_id: Optional[str]) -> Optional[PlacedTaskState]:
    """Return active :class:`PlacedTaskState` for *task_id*, or ``None``."""
    with _lock:
        if not _placed_tasks:
            return None
    key = _qualified_key(task_id)
    if key is None:
        return None
    with _lock:
        return _placed_tasks.get(key)


def is_placed_task(task_id: Optional[str]) -> bool:
    """True when *task_id* (profile-qualified) is actively bound to a remote target."""
    return get_placed_task(task_id) is not None


def _reset_placed_state_for_tests() -> None:
    """Clear active placed tasks, recent placed subagent IDs, and per-task CDP overrides. Test-only."""
    with _lock:
        _placed_tasks.clear()
        _placed_subagents.clear()
    from tools.builtin.files import state as file_state

    file_state.clear_task_target(None)
    cdp_mod = sys.modules.get("browser.session_cdp")
    if cdp_mod is not None:
        cdp_mod._reset_task_cdp_overrides_for_tests()


def _eval_live_check(check: Callable[[], bool], label: str, task_id: Any) -> bool:
    try:
        return bool(check())
    except Exception:
        logger.debug("%s raised for task %r; failing closed", label, task_id, exc_info=True)
        return False


def _combine_live_checks(
    first: Optional[Callable[[], bool]],
    second: Optional[Callable[[], bool]],
) -> Optional[Callable[[], bool]]:
    checks = tuple(fn for fn in (first, second) if callable(fn))
    if not checks:
        return None
    if len(checks) == 1:
        return checks[0]
    return lambda: all(fn() for fn in checks)


def _check_placed_route_live(task_id: str, tool_label: str) -> tuple[Any, Optional[str], Optional[str]]:
    from tools.user_device.binding import env_route_for_task

    route = env_route_for_task(task_id)
    if route is None:
        return (
            None,
            "remote_route_unavailable",
            f"Remote worker route is no longer active; refusing to fall back to local {tool_label}.",
        )
    if getattr(route, "withdrawn", False):
        return (
            None,
            "remote_route_withdrawn",
            f"Remote worker route was withdrawn; refusing to run {tool_label}.",
        )
    if not _eval_live_check(route.connected, "route.connected()", task_id):
        return (
            None,
            "remote_route_disconnected",
            f"Remote worker is disconnected; refusing to fall back to local {tool_label}.",
        )
    return route, None, None


def check_placed_cua_allowed(task_id: Any) -> tuple[bool, Optional[str], Optional[str]]:
    """Verify whether *task_id* may execute ``computer_use`` on its remote worker.

    Returns ``(is_placed, error_code, error_message)``. Non-placed tasks return
    ``(False, None, None)``. Placed tasks fail closed on missing/revoked permission or
    dropped/withdrawn/disconnected routes so execution never falls back locally.
    """
    tid = task_id if isinstance(task_id, str) else None
    state = get_placed_task(tid)
    if state is None or tid is None:
        return False, None, None
    if state.kind != "device" or not state.allow_cua:
        return True, "cua_not_allowed", "computer_use is not allowed for this remotely placed subagent."
    if callable(state.allow_cua_check) and not _eval_live_check(state.allow_cua_check, "allow_cua_check", tid):
        return (
            True,
            "cua_revoked",
            "computer_use permission was revoked or is no longer active for this remote worker.",
        )
    route, code, reason = _check_placed_route_live(tid, "computer_use")
    if code is not None:
        return True, code, reason
    desc = getattr(route, "descriptor", None)
    if isinstance(desc, Mapping) and desc.get("cua_available") is False:
        reason = _sanitize_field(desc.get("cua_reason"), 160) or "unavailable"
        return (
            True,
            "cua_unavailable",
            f"Remote worker reports computer_use unavailable ({reason}); refusing to run locally.",
        )
    return True, None, None


def _placed_cdp_override(task_id: str) -> str:
    cdp_mod = sys.modules.get("browser.session_cdp")
    return cdp_mod.get_task_cdp_override(task_id) if cdp_mod is not None else ""


def check_placed_browser_allowed(task_id: Any) -> tuple[bool, Optional[str], Optional[str]]:
    """Verify whether *task_id* (or bound placed task) may drive its remote browser over CDP.

    Returns ``(is_placed, error_code, error_message)``. Non-placed tasks return
    ``(False, None, None)``. Placed tasks fail closed on missing/revoked permission,
    dropped/withdrawn/disconnected routes, or a cleared per-task CDP override so execution
    never falls back to the host browser.
    """
    tid = active_placed_task_id(task_id if isinstance(task_id, str) else None)
    state = get_placed_task(tid) if tid else None
    if state is None:
        return False, None, None
    if state.kind != "device" or not state.allow_browser:
        return True, "browser_not_allowed", "Browser tools are not allowed for this remotely placed subagent."
    if callable(state.allow_browser_check) and not _eval_live_check(
        state.allow_browser_check, "allow_browser_check", tid
    ):
        return (
            True,
            "browser_revoked",
            "Browser permission was revoked or is no longer active for this remote worker.",
        )
    _route, code, reason = _check_placed_route_live(tid, "browser")
    if code is not None:
        return True, code, reason
    if not _placed_cdp_override(tid):
        return (
            True,
            "browser_cdp_unavailable",
            "Remote browser CDP endpoint is no longer active; refusing to fall back to the host browser.",
        )
    return True, None, None


def record_placed_subagent(subagent_id: str, owner_session_id: Optional[str] = None) -> None:
    """Remember a remotely placed subagent ID so ``action='continue'`` fails closed."""
    if not isinstance(subagent_id, str) or not subagent_id:
        return
    owner = owner_session_id if isinstance(owner_session_id, str) and owner_session_id else None
    with _lock:
        _placed_subagents.pop(subagent_id, None)
        _placed_subagents[subagent_id] = owner
        while len(_placed_subagents) > _PLACED_SUBAGENTS_CAP:
            _placed_subagents.pop(next(iter(_placed_subagents)), None)


def _read_persisted_placed_flag(subagent_id: str, parent_agent: Any, parent_sid: str) -> bool:
    """Read persisted ``_remote_placed`` for *subagent_id*; fail closed on store errors."""
    from persistence_assembly import Persistence

    parent_db = getattr(parent_agent, "_session_db", None)
    if parent_db is None:
        return False
    db_path: Any = None
    if not isinstance(parent_db, Persistence):
        db_path = getattr(parent_db, "db_path", None)
        if not isinstance(db_path, (str, Path)):
            return False
    try:
        if db_path is not None and not Path(db_path).exists():
            return False
        from agent.subagents.continuation import _transcript_store
        from agent.subagents.sessions import stored_child_session

        with _transcript_store(parent_agent) as db:
            if db is None:
                raise RuntimeError("session store returned None")
            child_sess_id = stored_child_session(db, subagent_id, (parent_sid,))
            if not child_sess_id:
                return False
            row = db.sessions.get(child_sess_id)
            cfg = getattr(row, "model_config", None)
            return isinstance(cfg, Mapping) and cfg.get(REMOTE_PLACED_KEY) is True
    except PlacementError:
        raise
    except Exception as exc:
        raise PlacementError(
            f"Could not inspect persisted placement flag for {subagent_id!r}: {exc}",
            code="PLACEMENT_STORE_UNAVAILABLE",
        ) from exc


def is_placed_subagent(subagent_id: Optional[str], parent_agent: Any = None) -> bool:
    """True when *subagent_id* (owned by *parent_agent*, if given) was remotely placed.

    Raises :class:`PlacementError` (fail closed) when a configured session store cannot be read.
    """
    if not isinstance(subagent_id, str) or not subagent_id:
        return False
    raw_psid = getattr(parent_agent, "session_id", None) if parent_agent is not None else None
    parent_sid = raw_psid if isinstance(raw_psid, str) and raw_psid else None
    with _lock:
        if subagent_id in _placed_subagents:
            owner = _placed_subagents[subagent_id]
            if parent_agent is None or owner is None or owner == parent_sid:
                return True
    if parent_agent is None or not parent_sid:
        return False
    return _read_persisted_placed_flag(subagent_id, parent_agent, parent_sid)


def placed_subagent_refusal(subagent_id: Optional[str], parent_agent: Any = None) -> Optional[str]:
    """Return a refusal message if *subagent_id* was remotely placed or cannot be verified, else ``None``."""
    sid = (subagent_id or "").strip() if isinstance(subagent_id, str) else ""
    if not sid:
        return None
    try:
        placed = is_placed_subagent(sid, parent_agent)
    except Exception as exc:
        logger.warning(
            "Refusing continue for %r because placement state could not be verified: %s",
            sid,
            exc,
            exc_info=True,
        )
        return (
            f"Subagent '{sid}' cannot be continued because its remote placement state could not be "
            f"verified from the session store ({exc}). Spawn a new task instead."
        )
    if placed:
        return (
            f"Subagent '{sid}' was remotely placed on a worker and cannot be continued or resumed. "
            "Spawn a new task instead."
        )
    return None


def check_rebuild_not_placed(rebuild: Optional[list[dict[str, Any]]], index: int, parent_agent: Any) -> None:
    """Raise ``ValueError`` if ``rebuild[index]`` attempts to continue a placed subagent."""
    if not rebuild or index >= len(rebuild):
        return
    if refusal := placed_subagent_refusal(rebuild[index].get("subagent_id"), parent_agent):
        raise ValueError(refusal)


# ── Schema extension, pinning, and parameter stripping ───────────────────────


def declared_placement_parameters(
    provider: PlacementProvider,
    config: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Return *provider*'s validated per-task parameter schemas (detached copies)."""
    try:
        raw = provider.task_parameters(config)
    except Exception:
        logger.warning(
            "placement provider %s.task_parameters() raised; no extra parameters",
            provider.name,
            exc_info=True,
        )
        return {}
    if not isinstance(raw, Mapping):
        return {}
    accepted: dict[str, dict[str, Any]] = {}
    for name, schema in raw.items():
        if not isinstance(name, str) or not _PARAM_NAME_RE.match(name) or name in _FORBIDDEN_PARAMS:
            logger.warning(
                "placement provider %s: task parameter %r refused (reserved or invalid name)",
                provider.name,
                name,
            )
            continue
        if isinstance(schema, Mapping):
            accepted[name] = json.loads(json.dumps(schema))
    return accepted


def placement_schema_extension(
    existing_keys: Collection[str],
    config: Optional[Mapping[str, Any]] = None,
) -> tuple[dict[str, dict[str, Any]], str]:
    """Return ``(extra_params, addendum)`` for ``delegate_task``, rejecting collisions."""
    if not has_registered_providers():
        return {}, ""
    cfg = load_placement_config() if config is None else dict(config)
    try:
        provider = get_active_provider(cfg)
    except PlacementError:
        return {}, ""
    if provider is None:
        return {}, ""
    blocked = set(existing_keys) | set(_FORBIDDEN_PARAMS)
    accepted: dict[str, dict[str, Any]] = {}
    for name, schema in declared_placement_parameters(provider, cfg).items():
        if name in blocked:
            logger.warning(
                "placement provider %s: task parameter %r collides with an existing delegate_task "
                "or delegation-provider parameter; dropping",
                provider.name,
                name,
            )
            continue
        accepted[name] = schema
    try:
        addendum = provider.description(cfg)
    except Exception:
        logger.warning("placement provider %s.description() raised", provider.name, exc_info=True)
        addendum = ""
    return accepted, addendum.strip() if isinstance(addendum, str) else ""


def delegation_param_names(agent: Any = None) -> frozenset[str]:
    """Per-task parameters of the delegation backend *agent* routes on. It owns a name both providers declare:
    :func:`placement_schema_extension` leaves placement's out of the schema."""
    from agent.delegation_backends import pinned_backend
    from agent.subagents.config import _load_config
    from agent.subagents.routes import schema_extension

    config = _load_config()
    if pinned := pinned_backend(agent):
        config = {**config, "backend": pinned}
    return frozenset(schema_extension(config)[0])


def _delegate_def(tools: Any) -> Any:
    return next(
        (t for t in tools or () if isinstance(t, dict) and (t.get("function") or {}).get("name") == "delegate_task"),
        None,
    )


def _delegate_item_prop_names(tool_def: Any) -> set[str]:
    if not isinstance(tool_def, dict):
        return set()
    props = (
        (tool_def.get("function") or {})
        .get("parameters", {})
        .get("properties", {})
        .get("tasks", {})
        .get("items", {})
        .get("properties")
    )
    return set(props.keys()) if isinstance(props, Mapping) else set()


def capture_placement_pin(
    config: Optional[Mapping[str, Any]] = None,
    *,
    defs: Any = None,
    agent: Any = None,
) -> Optional[dict[str, Any]]:
    """Snapshot the active placement provider, rule revision, and the parameters its schema was given.

    Returns the local pin when placement is off, and ``None`` when nothing can be settled (no
    ``delegate_task`` in *defs*, or a selected provider that cannot be resolved).
    """
    ddef = _delegate_def(defs) if defs is not None else None
    if defs is not None and ddef is None:
        return None
    cfg = load_placement_config() if config is None else dict(config)
    try:
        provider = get_active_provider(cfg)
    except PlacementError:
        return None
    if provider is None:
        return {"provider": LOCAL_PIN_PROVIDER, "rule_revision": 0, "params": []}
    declared = sorted(declared_placement_parameters(provider, cfg).keys() - delegation_param_names(agent))
    if ddef is not None:
        present = _delegate_item_prop_names(ddef)
        declared = [name for name in declared if name in present]
    return {
        "provider": provider.name.strip().lower(),
        "rule_revision": provider_rule_revision(provider),
        "params": declared,
    }


def adopt_built_placement(agent: Any, defs: Any, pin: Optional[Mapping[str, Any]]) -> None:
    """Record *pin* on *agent* when *defs* carry the ``delegate_task`` definition it has."""
    ddef = _delegate_def(defs)
    if ddef is None or _delegate_def(getattr(agent, "tools", None)) != ddef:
        return
    if isinstance(pin, Mapping) and isinstance(pin.get("provider"), str) and pin["provider"]:
        params = pin.get("params")
        agent._placement_pin = {
            "provider": pin["provider"],
            "rule_revision": pin.get("rule_revision", 0),
            "params": sorted(str(p) for p in params) if isinstance(params, (list, tuple, set)) else [],
        }
    elif isinstance(getattr(agent, "__dict__", None), dict) and "_placement_pin" in agent.__dict__:
        agent._placement_pin = None


def settle_placement_pin(agent: Any) -> None:
    """Give an *agent* that never recorded a placement pin the one its live ``tools[]`` carries."""
    agent_dict = getattr(agent, "__dict__", None)
    if not isinstance(agent_dict, dict) or "_placement_pin" in agent_dict:
        return
    pin = capture_placement_pin(defs=getattr(agent, "tools", None), agent=agent)
    if pin is not None:
        agent_dict.setdefault("_placement_pin", pin)  # a refresh that published meanwhile keeps its own


def pinned_placement_pin(agent: Any) -> Optional[Mapping[str, Any]]:
    pin = getattr(agent, "_placement_pin", None)
    return pin if isinstance(pin, Mapping) and isinstance(pin.get("provider"), str) and pin["provider"] else None


def pinned_placement_provider_name(agent: Any) -> str:
    pin = pinned_placement_pin(agent)
    return str(pin["provider"]) if pin is not None else ""


def owned_placement_param_names(
    parent_agent: Any = None,
    *,
    reserved: Collection[str] = (),
) -> frozenset[str]:
    """Return placement-owned per-task parameter names for *parent_agent*."""
    blocked = set(reserved) | set(_FORBIDDEN_PARAMS)
    pin = pinned_placement_pin(parent_agent)
    if pin is not None:
        raw = pin.get("params") or ()
        return frozenset(str(k) for k in raw if isinstance(k, str) and k not in blocked)
    if not has_registered_providers():
        return frozenset()
    cfg = load_placement_config()
    try:
        provider = get_active_provider(cfg)
    except PlacementError:
        return frozenset()
    if provider is None:
        return frozenset()
    return frozenset(name for name in declared_placement_parameters(provider, cfg) if name not in blocked)


def strip_placement_task_keys(
    task: Mapping[str, Any],
    *,
    owned: Collection[str],
) -> Mapping[str, Any]:
    """Return *task* without placement-owned keys (unchanged object when none are present)."""
    if not owned or not any(k in task for k in owned):
        return task
    return {k: v for k, v in task.items() if k not in owned}


# ── Pre-construction planning & toolset intersection ─────────────────────────


def _parent_cwd_hint(parent_agent: Any) -> Optional[str]:
    try:
        from tools.terminal_tool import tool_session_cwd

        parent_tid = getattr(parent_agent, "_current_task_id", None)
        if isinstance(parent_tid, str) and parent_tid:
            cwd = tool_session_cwd(parent_tid)
            if isinstance(cwd, str) and cwd.strip():
                return cwd.strip()
    except Exception:
        logger.debug("Could not read parent session cwd for placement", exc_info=True)
    return None


def _validate_placement_params(
    index: int,
    params: Mapping[str, Any],
    declared: Mapping[str, Mapping[str, Any]],
) -> Optional[str]:
    for name, value in params.items():
        schema = declared.get(name) or {}
        enum = schema.get("enum")
        if isinstance(enum, list) and value not in enum:
            return f"Task {index}: '{name}' must be one of {', '.join(map(str, enum))} (got {value!r})."
    return None


def _missing_pinned_param_error(
    index: int,
    task: Mapping[str, Any],
    pinned_keys: Collection[str],
    declared: Mapping[str, Mapping[str, Any]],
) -> Optional[str]:
    for name in sorted(pinned_keys):
        if name not in declared and task.get(name) is not None:
            return (
                f"Task {index}: placement parameter '{name}' is unavailable "
                f"(got {task[name]!r}); it is no longer present in the active placement schema."
            )
    return None


def _plan_one_task(
    provider: PlacementProvider,
    declared: Mapping[str, Mapping[str, Any]],
    index: int,
    task: Mapping[str, Any],
    cfg: Mapping[str, Any],
    parent_cwd: Optional[str],
    *,
    pinned_keys: Collection[str] = (),
    rule_revision: Any = _UNSET,
) -> tuple[Optional[PlacementPlan], Optional[str]]:
    if missing_err := _missing_pinned_param_error(index, task, pinned_keys, declared):
        return None, missing_err
    params = {name: task[name] for name in declared if task.get(name) is not None}
    if param_err := _validate_placement_params(index, params, declared):
        return None, param_err
    payload: dict[str, Any] = {"goal": task.get("goal"), "context": task.get("context"), "index": index, **params}
    if parent_cwd:
        payload["cwd"] = parent_cwd
    plan_kwargs = (
        _filter_accepted_kwargs(provider.plan_task, {"rule_revision": rule_revision})
        if rule_revision is not _UNSET
        else {}
    )
    try:
        plan = provider.plan_task(payload, cfg, **plan_kwargs)
    except PlacementError as exc:
        return None, f"Task {index}: {exc}"
    except Exception as exc:
        logger.warning("placement provider %s.plan_task() raised", provider.name, exc_info=True)
        return None, f"Task {index}: placement provider '{provider.name}' failed: {exc}"
    if plan is None:
        return None, None
    if not isinstance(plan, PlacementPlan):
        return None, f"Task {index}: placement provider '{provider.name}' returned invalid plan type {type(plan).__name__}."
    return (plan, None) if plan.is_remote else (None, None)


def plan_task_placements(
    task_list: Optional[list[dict[str, Any]]],
    routes: list[Any],
    parent_agent: Any,
) -> tuple[list[Any], Optional[PlacementProvider], Optional[list[Optional[PlacementPlan]]], Optional[str]]:
    """Plan placement for each runnable task before child construction.

    Returns ``(routes, provider, plans, fatal_error)``. When no provider is active,
    returns ``(routes, None, None, None)``. Per-task :class:`PlacementError` refusals are
    recorded on ``routes[i].error`` so other tasks in the batch can proceed while the
    refused task never falls back locally.
    """
    if not task_list:
        return routes, None, None, None
    pin = pinned_placement_pin(parent_agent)
    pinned_name = str(pin["provider"]) if pin is not None else ""
    cfg = load_placement_config()
    if not pinned_name and not has_registered_providers() and not configured_provider(cfg):
        return routes, None, None, None
    try:
        provider = get_provider_for_pin(pinned_name or None, cfg)
    except PlacementError as exc:
        return [], None, None, str(exc)
    if provider is None:
        return routes, None, None, None

    # Only the parameters the schema accepted: a dropped one belongs to the delegation provider.
    declared = declared_placement_parameters(provider, cfg)
    reserved = delegation_param_names(parent_agent)
    pinned_keys = owned_placement_param_names(parent_agent, reserved=reserved) if pin is not None else frozenset()
    accepted = pinned_keys if pin is not None else declared.keys() - reserved
    declared = {name: schema for name, schema in declared.items() if name in accepted}
    pinned_rev = pin["rule_revision"] if pin is not None and pin.get("rule_revision") is not None else _UNSET
    parent_cwd = _parent_cwd_hint(parent_agent)
    updated_routes = list(routes)
    plans: list[Optional[PlacementPlan]] = []
    any_remote = False
    for i, task in enumerate(task_list):
        if updated_routes[i].error:
            plans.append(None)
            continue
        plan, err = _plan_one_task(
            provider, declared, i, task, cfg, parent_cwd,
            pinned_keys=pinned_keys, rule_revision=pinned_rev,
        )
        if err is not None:
            updated_routes[i] = replace(updated_routes[i], error=err)
        any_remote = any_remote or (plan is not None)
        plans.append(plan)
    return (updated_routes, provider, plans, None) if any_remote else (updated_routes, None, None, None)


def _plan_allows_browser(plan: PlacementPlan, override: Optional[bool] = None) -> bool:
    if plan.kind != "device":
        return False
    if override is not None:
        return bool(override)
    if not plan.allow_browser:
        return False
    if callable(plan.allow_browser_check):
        return _eval_live_check(plan.allow_browser_check, "allow_browser_check", plan.target_id)
    return True


def _allowed_toolsets_for_plan(plan: PlacementPlan, *, allow_browser: Optional[bool] = None) -> tuple[str, ...]:
    if plan.kind != "device":
        return PLACED_TOOLSETS
    allowed = list(PLACED_TOOLSETS)
    if plan.allow_cua:
        allowed.append(PLACED_CUA_TOOLSET)
    if _plan_allows_browser(plan, allow_browser):
        allowed.append(PLACED_BROWSER_TOOLSET)
    return tuple(allowed)


def cap_placed_requested_toolsets(
    requested: Optional[list[str]],
    plan: Optional[PlacementPlan],
) -> Optional[list[str]]:
    """Intersect *requested* (or default) toolsets with the plan's allowed remote toolsets."""
    if plan is None or not plan.is_remote:
        return requested
    allowed = _allowed_toolsets_for_plan(plan)
    if not requested:
        return list(allowed)
    from agent.subagents.toolsets import _expand_parent_toolsets

    expanded = _expand_parent_toolsets(set(requested))
    narrowed = [t for t in allowed if t in expanded]
    if not narrowed:
        raise ValueError(
            f"Placed subagent requires {'/'.join(allowed)} toolsets, which the route's toolsets exclude."
        )
    return narrowed


def finalize_placed_child_toolsets(
    child_toolsets: list[str],
    child_disabled_toolsets: list[str],
    plan: Optional[PlacementPlan],
    *,
    effective_allow_browser: Optional[bool] = None,
) -> tuple[list[str], list[str]]:
    """Drop non-allowed/MCP toolsets and disable ``code_execution`` (plus ``computer_use``/``browser`` unless allowed)."""
    if plan is None or not plan.is_remote:
        return child_toolsets, child_disabled_toolsets
    allowed = _allowed_toolsets_for_plan(plan, allow_browser=effective_allow_browser)
    allowed_set = frozenset(allowed)
    filtered = [t for t in child_toolsets if t in allowed_set]
    if not filtered:
        raise ValueError(
            f"Placed subagent requires {'/'.join(allowed)} toolsets, which the parent excludes or disables."
        )
    extra_disabled = ["code_execution"]
    if PLACED_CUA_TOOLSET not in allowed_set:
        extra_disabled.append(PLACED_CUA_TOOLSET)
    if PLACED_BROWSER_TOOLSET not in allowed_set:
        extra_disabled.append(PLACED_BROWSER_TOOLSET)
    disabled = list(dict.fromkeys(child_disabled_toolsets + extra_disabled))
    return filtered, disabled


def placed_build_kwargs(
    placement_plans: Optional[list[Optional[PlacementPlan]]],
    index: int,
    route: Any,
) -> tuple[Optional[PlacementPlan], dict[str, Any]]:
    """Return ``(plan, extra_kwargs)`` for ``_build_child_preserving_parent_tools``."""
    plan = placement_plans[index] if placement_plans and index < len(placement_plans) else None
    if plan is None or not plan.is_remote:
        return None, {}
    narrowed = cap_placed_requested_toolsets(getattr(route, "toolsets", None), plan)
    return plan, {"toolsets": narrowed, "placement_plan": plan}


def configure_child_resume_for_placement(child: Any, plan: Optional[PlacementPlan]) -> None:
    """Clear ``_delegate_resume`` and mark ``_remote_placed`` when *plan* is remote."""
    if plan is None or not plan.is_remote:
        return
    child._delegate_resume = None
    init_cfg = getattr(child, "_session_init_model_config", None)
    if isinstance(init_cfg, dict):
        init_cfg[REMOTE_PLACED_KEY] = True


def attach_child_placement(
    child: Any,
    plan: Optional[PlacementPlan],
    provider: Optional[PlacementProvider],
    parent_agent: Any,
    route: Any,
) -> None:
    """Attach placement plan/provider and mark non-resumable, or attach ``route`` for normal children."""
    if plan is not None and plan.is_remote:
        child._placement_plan = plan
        child._placement_provider = provider
        configure_child_resume_for_placement(child, plan)
        child_sid = getattr(child, "_subagent_id", None)
        if isinstance(child_sid, str) and child_sid:
            parent_sid = getattr(parent_agent, "session_id", None)
            record_placed_subagent(child_sid, parent_sid if isinstance(parent_sid, str) else None)
    elif isinstance(getattr(child, "_delegate_resume", None), dict):
        child._delegate_resume["route"] = route


# ── Workspace seeding, interrupt hooks, and 7-step idempotent teardown ───────


def _strip_toolset_from_child(child: Any, toolset_name: str, tool_names: Collection[str]) -> None:
    """Remove *tool_names* and *toolset_name* from a constructed child when permission is downgraded."""
    child_dict = getattr(child, "__dict__", None)
    if not isinstance(child_dict, dict):
        return
    blocked = frozenset(tool_names)
    tools = child_dict.get("tools")
    if isinstance(tools, list):
        child_dict["tools"] = [
            t for t in tools if not (isinstance(t, dict) and (t.get("function") or {}).get("name") in blocked)
        ]
    valid = child_dict.get("valid_tool_names")
    if isinstance(valid, set):
        valid.difference_update(blocked)
    enabled = child_dict.get("enabled_toolsets")
    if isinstance(enabled, list) and toolset_name in enabled:
        child_dict["enabled_toolsets"] = [t for t in enabled if t != toolset_name]
    disabled = child_dict.get("disabled_toolsets")
    if isinstance(disabled, list) and toolset_name not in disabled:
        child_dict["disabled_toolsets"] = [*disabled, toolset_name]


def _strip_computer_use_from_child(child: Any) -> None:
    """Remove ``computer_use`` from a constructed child when ``handle.allow_cua`` is False."""
    _strip_toolset_from_child(child, PLACED_CUA_TOOLSET, ("computer_use",))


def _strip_browser_from_child(child: Any) -> None:
    """Remove browser tools from a constructed child when remote browser access is disallowed."""
    from tools.toolsets import resolve_toolset

    _strip_toolset_from_child(
        child,
        PLACED_BROWSER_TOOLSET,
        resolve_toolset(PLACED_BROWSER_TOOLSET, include_registry=False),
    )


def _install_interrupt_hooks(run: Any) -> None:
    """Route ``hard_interrupt``/``interrupt`` on a placed child to :func:`cancel_placed_workspace`."""
    child = run.child
    child_dict = getattr(child, "__dict__", None)
    if not isinstance(child_dict, dict):
        return
    cancel = functools.partial(cancel_placed_workspace, run)
    child_dict["_placement_cancel_fn"] = cancel
    saved: dict[str, tuple[bool, Any]] = {}
    mro = type(child).__mro__
    for attr in ("hard_interrupt", "interrupt"):
        if attr not in child_dict and not any(attr in cls.__dict__ for cls in mro):
            continue
        orig = getattr(child, attr, None)
        if not callable(orig):
            continue
        saved[attr] = (attr in child_dict, child_dict.get(attr))

        def _make_wrapper(fn):
            @functools.wraps(fn)
            def _wrapped(*args, **kwargs):
                try:
                    return fn(*args, **kwargs)
                finally:
                    cancel()

            return _wrapped

        child_dict[attr] = _make_wrapper(orig)
    run._placement_saved_hooks = saved


def _restore_interrupt_hooks(run: Any) -> None:
    child_dict = getattr(run.child, "__dict__", None)
    if not isinstance(child_dict, dict):
        return
    child_dict.pop("_placement_cancel_fn", None)
    saved = run._placement_saved_hooks
    run._placement_saved_hooks = {}
    for attr, (had_own, orig) in saved.items():
        if had_own:
            child_dict[attr] = orig
        else:
            child_dict.pop(attr, None)


def cancel_placed_workspace(run: Any) -> None:
    """Invoke the active placement handle's ``cancel_fn`` at most once."""
    with run._placement_lock:
        handle = run._placement_handle
        if handle is None or run._placement_released or run._placement_cancelled:
            return
        run._placement_cancelled = True
        cancel_fn = getattr(handle, "cancel_fn", None)
    if callable(cancel_fn):
        try:
            cancel_fn()
        except Exception as exc:
            logger.debug("Failed to cancel remote placement: %s", exc, exc_info=True)


def _bind_device_handle(run: Any, plan: PlacementPlan, handle: PlacementHandle) -> _BoundPlacement:
    if handle.route is None:
        raise PlacementError("Device placement handle is missing a route.", code="INVALID_HANDLE")
    from tools.terminal_tool import record_session_cwd, register_task_env_overrides
    from tools.user_device.binding import register_env_route

    register_env_route(run.child_task_id, handle.route)
    register_task_env_overrides(run.child_task_id, {"env_type": "device"})
    with run._placement_lock:
        run._placement_overrides_set = True
    desc = getattr(handle.route, "descriptor", None)
    desc_cwd = str(desc.get("cwd") or "") if isinstance(desc, Mapping) else ""
    remote_cwd = handle.remote_cwd or desc_cwd or "~"
    record_session_cwd(run.child_task_id, remote_cwd)
    is_windows = (handle.os_name or "").strip().lower() == "windows" or (
        isinstance(desc, Mapping) and desc.get("os") == "windows"
    )
    effective_allow_cua = bool(plan.allow_cua and handle.allow_cua)
    raw_cdp = getattr(handle, "cdp_url", None)
    cdp_url = raw_cdp.strip() if isinstance(raw_cdp, str) and raw_cdp.strip() else None
    browser_check = _combine_live_checks(
        getattr(plan, "allow_browser_check", None),
        getattr(handle, "allow_browser_check", None),
    )
    effective_allow_browser = bool(plan.allow_browser and getattr(handle, "allow_browser", False) and cdp_url)
    if effective_allow_browser and callable(browser_check):
        effective_allow_browser = _eval_live_check(browser_check, "allow_browser_check", run.child_task_id)
    if effective_allow_browser and cdp_url:
        from browser.session_cdp import set_task_cdp_override

        set_task_cdp_override(run.child_task_id, cdp_url)
    else:
        browser_check = None
        cdp_url = None
    return _BoundPlacement(
        remote_cwd=remote_cwd,
        is_windows=is_windows,
        allow_cua=effective_allow_cua,
        allow_browser=effective_allow_browser,
        allow_browser_check=browser_check,
        cdp_url=cdp_url,
    )


def _bind_ssh_handle(
    run: Any, plan: PlacementPlan, handle: PlacementHandle, enrolled_target_id: str,
) -> _BoundPlacement:
    machine_id = (handle.ssh_machine_id or plan.ssh_machine_id or enrolled_target_id.removeprefix("ssh:")).strip()
    if not machine_id or enrolled_target_id != f"ssh:{machine_id}":
        raise PlacementError(
            f"SSH placement enrolled_target_id {enrolled_target_id!r} must match ssh:{machine_id}.",
            code="INVALID_TARGET_ID",
        )
    from tools.terminal_tool import record_session_cwd, register_task_env_overrides
    from tools.user_device.machines import find_agent_machine, ssh_machine_overrides

    machine = find_agent_machine(machine_id)
    if machine is None:
        raise PlacementError(
            f"SSH machine '{machine_id}' is unknown or does not have agentExec enabled.",
            code="SSH_MACHINE_UNAVAILABLE",
            details={"machine_id": machine_id},
        )
    register_task_env_overrides(run.child_task_id, ssh_machine_overrides(machine))
    with run._placement_lock:
        run._placement_overrides_set = True
    remote_cwd = handle.remote_cwd or "~"
    record_session_cwd(run.child_task_id, remote_cwd)
    is_windows = (handle.os_name or "").strip().lower() == "windows"
    return _BoundPlacement(remote_cwd=remote_cwd, is_windows=is_windows)


def _validate_handle_identity(plan: PlacementPlan, handle: Any) -> tuple[str, str]:
    from tools.builtin.files.state import is_valid_enrolled_target_id

    if handle is None:
        raise PlacementError("Placement provider returned no handle.", code="NO_HANDLE")
    kind = str(getattr(handle, "kind", "") or plan.kind or "device").strip().lower()
    if kind not in ("device", "ssh"):
        raise PlacementError(f"Unsupported placement handle kind {kind!r}.", code="INVALID_HANDLE")
    enrolled = getattr(handle, "enrolled_target_id", None)
    if not isinstance(enrolled, str) or not is_valid_enrolled_target_id(enrolled) or not enrolled.startswith(f"{kind}:"):
        raise PlacementError(
            f"Placement handle enrolled_target_id {enrolled!r} must be '{kind}:<id>'.",
            code="INVALID_TARGET_ID",
        )
    return kind, enrolled


def seed_placed_workspace(run: Any, plan: PlacementPlan, provider: Any) -> None:
    """Atomically acquire a remote target and bind *run*'s environment inside ``seed_workspace()``."""
    if provider is None or not callable(getattr(provider, "acquire", None)):
        raise PlacementError("Placement plan has no placement provider.", code="NO_PROVIDER")
    from agent.subagents.routes import child_profile_scope

    raw_sid = getattr(run.child, "session_id", None)
    session_id = raw_sid if isinstance(raw_sid, str) and raw_sid else ""
    if not session_id:
        parent_sid = getattr(run.parent_agent, "session_id", None)
        session_id = parent_sid if isinstance(parent_sid, str) else ""

    with child_profile_scope(run.child):
        handle = provider.acquire(plan, run.child_task_id, session_id)
        if handle is None:
            raise PlacementError("Placement provider returned no handle.", code="NO_HANDLE")
        with run._placement_lock:
            run._placement_handle = handle
            run._placement_released = False
            run._placement_cancelled = False
            run._placement_overrides_set = False
        try:
            kind, enrolled_target_id = _validate_handle_identity(plan, handle)
            _install_interrupt_hooks(run)
            if kind == "device":
                bound = _bind_device_handle(run, plan, handle)
            else:
                bound = _bind_ssh_handle(run, plan, handle, enrolled_target_id)
            if not bound.allow_cua:
                _strip_computer_use_from_child(run.child)
            if not bound.allow_browser:
                _strip_browser_from_child(run.child)
            mark_placed_task(
                run.child_task_id,
                enrolled_target_id=enrolled_target_id,
                kind=kind,
                allow_cua=bound.allow_cua,
                allow_cua_check=getattr(handle, "allow_cua_check", None) if bound.allow_cua else None,
                windows=bound.is_windows,
                allow_browser=bound.allow_browser,
                allow_browser_check=bound.allow_browser_check,
                cdp_url=bound.cdp_url,
            )
            note = sanitized_workspace_note(
                handle,
                remote_cwd=bound.remote_cwd,
                allow_cua=bound.allow_cua,
                allow_browser=bound.allow_browser,
            )
            if getattr(run.child, "_interrupt_requested", False) is True:
                cancel_placed_workspace(run)
        except BaseException as exc:
            release_placed_workspace(
                run,
                status="cancelled" if isinstance(exc, KeyboardInterrupt) else "failed",
                error=str(exc) or type(exc).__name__,
            )
            raise
    run.worktree_info = None
    run.child_target_id = enrolled_target_id
    run.goal = run.goal + note


def _run_teardown_step(label: str, fn: Callable[[], Any]) -> None:
    try:
        fn()
    except Exception as exc:
        logger.debug("Failed to %s: %s", label, exc, exc_info=True)


def _derive_entry_outcome(entry: Mapping[str, Any]) -> tuple[str, Optional[int], Optional[str]]:
    raw_status = str(entry.get("status") or "").strip().lower()
    raw_exit_reason = str(entry.get("exit_reason") or "").strip().lower()
    raw_error = entry.get("error")
    err_text = str(raw_error) if raw_error else None
    raw_code = entry.get("exit_code")
    exit_code = raw_code if isinstance(raw_code, int) and not isinstance(raw_code, bool) else None
    if raw_status == "timeout" or raw_exit_reason == "timeout":
        return "timeout", exit_code, err_text
    if raw_status in ("interrupted", "cancelled", "canceled") or raw_exit_reason in ("interrupted", "cancelled", "canceled"):
        return "cancelled", exit_code, err_text
    if raw_status in ("failed", "error") or raw_exit_reason == "error" or err_text:
        return "failed", exit_code, err_text
    if raw_status in ("completed", "ok"):
        return "ok", exit_code, None
    return "failed", exit_code, err_text


def _derive_placement_outcome(run: Any, *, cancelled: bool = False) -> tuple[str, Optional[int], Optional[str]]:
    entry = getattr(run, "final_entry", None)
    if isinstance(entry, Mapping):
        return _derive_entry_outcome(entry)
    child = getattr(run, "child", None)
    if cancelled or getattr(child, "_interrupt_requested", False) is True:
        return "cancelled", None, None
    if getattr(run, "deferred_future", None) is not None:
        return "timeout", None, None
    exc_type, exc_val, _tb = sys.exc_info()
    if exc_type is not None:
        return (
            "cancelled" if issubclass(exc_type, KeyboardInterrupt) else "failed",
            None,
            str(exc_val) or exc_type.__name__,
        )
    return "ok", None, None


def _clear_placed_cdp_override(task_id: str) -> None:
    cdp_mod = sys.modules.get("browser.session_cdp")
    if cdp_mod is not None:
        cdp_mod.clear_task_cdp_override(task_id)


def _stop_placed_browser_supervisor(task_id: str) -> None:
    cdp_mod = sys.modules.get("browser.session_cdp")
    if cdp_mod is not None:
        cdp_mod.stop_cdp_supervisor(task_id)
        return
    sup_mod = sys.modules.get("browser.supervisor")
    if sup_mod is not None:
        sup_mod.SUPERVISOR_REGISTRY.stop(task_id)


def _stop_placed_harness_daemons(task_id: str) -> None:
    bu_cli = sys.modules.get("tools.browser_use_cli")
    if bu_cli is not None:
        bu_cli.stop_placed_harness_daemons(task_id)


def release_placed_workspace(
    run: Any,
    *,
    status: Optional[str] = None,
    exit_code: Optional[int] = None,
    error: Optional[str] = None,
) -> None:
    """Sole idempotent, deferred-safe teardown in the verified 7-step order.

    1. ``route.withdrawn = True``
    2. ``forget_route(route)``
    3. ``_evict_environment_for_task(task_id)`` (BEFORE ``clear_task_env_overrides``)
    4. ``clear_file_ops_cache`` (raw + qualified)
    5. ``clear_task_env_overrides(task_id)``
    6. ``unmark_placed_task(task_id)``
    7. ``release_fn(...)`` (forwards accepted ``status``/``exit_code``/``error`` kwargs, or 0-arg)
    """
    with run._placement_lock:
        handle = run._placement_handle
        if handle is None or run._placement_released:
            return
        run._placement_released = True
        run._placement_handle = None
        cancelled = bool(run._placement_cancelled)
        overrides_set = run._placement_overrides_set
        run._placement_overrides_set = False
    _restore_interrupt_hooks(run)
    task_id = run.child_task_id
    route = getattr(handle, "route", None)
    release_fn = getattr(handle, "release_fn", None)
    derived_status, derived_code, derived_error = _derive_placement_outcome(run, cancelled=cancelled)
    outcome_kwargs = {
        "status": status if status is not None else derived_status,
        "exit_code": exit_code if exit_code is not None else derived_code,
        "error": error if error is not None else derived_error,
    }

    from agent.subagents.routes import child_profile_scope
    from terminal_backends.lifecycle import _evict_environment_for_task
    from tools.builtin.files.tool import clear_file_ops_cache
    from tools.terminal_tool import _qualify_task_key, clear_task_env_overrides, resolve_task_overrides
    from tools.user_device.routes import forget_route

    def _evict() -> None:
        if overrides_set or resolve_task_overrides(task_id).get("env_type") in ("device", "ssh"):
            _evict_environment_for_task(task_id)

    def _clear_cache() -> None:
        qualified = _qualify_task_key(task_id)
        clear_file_ops_cache(task_id)
        if qualified != task_id:
            clear_file_ops_cache(qualified)

    def _invoke_release() -> None:
        assert callable(release_fn)
        release_fn(**_filter_accepted_kwargs(release_fn, outcome_kwargs))

    with child_profile_scope(run.child):
        if route is not None:
            _run_teardown_step("withdraw placement route", lambda: setattr(route, "withdrawn", True))
            _run_teardown_step("forget placement route", lambda: forget_route(route))
        if task_id:
            _run_teardown_step("evict placement environment", _evict)
            _run_teardown_step("clear placement file-ops cache", _clear_cache)
            _run_teardown_step("clear placement env overrides", lambda: clear_task_env_overrides(task_id))
            _run_teardown_step("clear placement CDP override", lambda: _clear_placed_cdp_override(task_id))
            _run_teardown_step("stop placement CDP supervisor", lambda: _stop_placed_browser_supervisor(task_id))
            _run_teardown_step("stop placement browser harness daemon", lambda: _stop_placed_harness_daemons(task_id))
            _run_teardown_step("unmark placed task", lambda: unmark_placed_task(task_id))
        if callable(release_fn):
            _run_teardown_step("release placement handle", _invoke_release)


def try_seed_placed_workspace(run: Any) -> bool:
    """Seed *run* via placement if ``run.child`` carries a remote :class:`PlacementPlan`."""
    plan = getattr(run.child, "_placement_plan", None)
    if not isinstance(plan, PlacementPlan) or not plan.is_remote:
        return False
    seed_placed_workspace(run, plan, getattr(run.child, "_placement_provider", None))
    return True


def _sanitize_field(value: Any, max_len: int) -> str:
    if not value:
        return ""
    return _CTRL_RE.sub("", str(value)).strip()[:max_len]


def _format_path_hints(raw_hints: Any) -> str:
    if not isinstance(raw_hints, Mapping):
        return ""
    items: list[str] = []
    for raw_key, raw_val in raw_hints.items():
        if len(items) >= _MAX_PATH_HINTS:
            break
        key = _sanitize_field(raw_key, 64)
        val = _sanitize_field(raw_val, 192)
        if key and val:
            items.append(f"{key}={val}")
    return f"Tool paths: {'; '.join(items)}\n" if items else ""


def sanitized_workspace_note(
    handle: PlacementHandle,
    *,
    remote_cwd: str = "",
    allow_cua: bool = False,
    allow_browser: bool = False,
) -> str:
    """Build a short ``[REMOTE WORKSPACE]`` goal note (control chars stripped, length-capped)."""
    worker_id = _sanitize_field(getattr(handle, "worker_id", ""), 64)
    label = _sanitize_field(getattr(handle, "label", ""), 64)
    os_name = _sanitize_field(getattr(handle, "os_name", ""), 64) or "unknown"
    arch = _sanitize_field(getattr(handle, "arch", ""), 64) or "unknown"
    shell = _sanitize_field(getattr(handle, "shell", ""), 128) or "unknown"
    cwd = _sanitize_field(remote_cwd or getattr(handle, "remote_cwd", ""), 256) or "unknown"
    parts: list[str] = []
    if worker_id:
        parts.append(f"worker={worker_id}")
    elif label:
        parts.append(f"target={label}")
    parts.extend((f"os={os_name}", f"arch={arch}", f"shell={shell}"))
    tool_labels = ["terminal", "file"]
    if allow_cua:
        tool_labels.append("computer_use")
    if allow_browser:
        tool_labels.append("browser")
    if len(tool_labels) == 2:
        tools_desc = "terminal and file"
    else:
        tools_desc = f"{', '.join(tool_labels[:-1])}, and {tool_labels[-1]}"
    hints_line = _format_path_hints(getattr(handle, "path_hints", None))
    note = (
        f"\n\n[REMOTE WORKSPACE] Your {tools_desc} tools run on a remote worker ({', '.join(parts)}).\n"
        f"Working directory: {cwd}\n"
        f"{hints_line}"
        "Omit the `device` argument on tool calls; explicit target switching is disabled."
    )
    return note[:_MAX_NOTE_CHARS]

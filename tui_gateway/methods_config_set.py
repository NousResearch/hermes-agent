"""``config.set`` — one JSON-RPC method, dispatched on ``key`` through ``_CONFIG_SETTERS``. Bodies
are rebound onto server.py's globals (method_ctx.bind_module) and reference them bare. Each
``_set_*`` takes ``(rid, params, key, value, session)`` and returns the JSON-RPC envelope.
Keys match exactly except ``details_mode.<section>`` (prefix) and ``_DISPLAY_TOGGLE_KEYS``.
"""

import contextlib
import os

from agent.reasoning_effort import session_effort_wire
from hermes_cli.config_backend import ConfigWriteError
from hermes_constants import INDICATOR_STYLES
from speech.voice.live_engines import VOICE_CHAT_MODES

from .method_ctx import HandlerRegistry, bind_module

_registry = HandlerRegistry()
method = _registry.method
_profile_scoped = _registry.profile_scoped


# ── shared helpers

class ManagedKeyError(ConfigWriteError):
    """A write to a key the administrator's managed scope pins (the next load would reinstate it).
    Raised before anything is saved; ``config.set`` answers it with 4030."""


def _refuse_managed_keys(*key_paths: str) -> None:
    """Refuse the whole write when the managed scope pins any of these exact dotted leaves, with
    the refusal ``hermes config set`` prints for the same key."""
    from hermes_cli.config_store import managed_key_refusal
    for key_path in key_paths:
        if msg := managed_key_refusal(key_path, "set"):
            raise ManagedKeyError(msg, code="config_key_managed")


def _refuse_managed_model_pick(reasoning_effort: str = "", result=None) -> None:
    """A persisting /model pick writes persist_model_selection's whole plan (model.default/provider/
    base_url/api_mode always; context_length and stale credential keys cleared only when the route
    changed), plus agent.reasoning_effort when ``--reasoning`` parses: refused whole before anything
    is switched or persisted. Without ``result`` (before resolution, or a pick queued mid-turn): the
    always-written keys. With the resolved ``result``: its exact plan, conditional clears included."""
    from hermes_cli import managed_scope
    from hermes_constants import parse_reasoning_effort
    if not managed_scope.managed_config_keys():
        return
    plan = ["default", "provider", "base_url", "api_mode"]
    if result is not None:
        from hermes_cli.config import read_user_config_raw
        from hermes_cli.model_switch import model_selection_config_updates
        plan = list(model_selection_config_updates(result, read_user_config_raw().get("model")))
    effort_key = ("agent.reasoning_effort",) if parse_reasoning_effort(reasoning_effort or None) else ()
    _refuse_managed_keys(*(f"model.{key}" for key in plan), *effort_key)


def _write_display_sections(*, sections=None, drop_sections=(), **display_fields) -> None:
    """Persist ``display.<field>`` + ``display.sections`` edits as ONE atomic keyed patch, refused
    as a whole when any key is managed or locked."""
    _refuse_managed_keys(*(f"display.{field}" for field in display_fields),
                         *(f"display.sections.{name}" for name in (*(sections or {}), *drop_sections)))
    sets = {f"display.{field}": v for field, v in display_fields.items()}
    sets.update({f"display.sections.{name}": v for name, v in (sections or {}).items()})
    _write_config_changes(sets, tuple(f"display.sections.{name}" for name in drop_sections))


def _emit_session_info(sid: str, session: dict) -> None:
    agent = session.get("agent")
    if agent is not None:
        _emit("session.info", sid, _session_info(agent, session))


def _emit_all_session_info() -> None:
    for sid, sess in list(_sessions.items()):
        _emit_session_info(sid, sess)


def _word(value) -> str:
    return str(value or "").strip().lower()


def _raw_word(value) -> str:
    """Like ``_word`` but only None is blank: falsy non-strings (0, False, []) keep their text."""
    return ("" if value is None else str(value)).strip().lower()


def _kv(rid, key, value, **extra):
    return _ok(rid, {"key": key, "value": value, **extra})


def _cfgset_await_agent(session, rid):
    """Wait for an in-progress agent build; the error envelope if it failed, else None."""
    init_err = _wait_agent(session, rid)
    if init_err:
        return init_err
    return _err(rid, 5032, "agent initialization failed") if session.get("agent") is None else None


def _cfgset_model_ok(rid, key, value, warning="", confirm_message="", scope="session", **extra):
    """Model-switch envelope; ``confirm_required`` follows ``confirm_message`` (canonical; ``warning``
    is its legacy alias on the deferred path)."""
    return _kv(rid, key, value, warning=warning, confirm_required=bool(confirm_message),
               confirm_message=confirm_message, scope=scope, **extra)


def _normalize_display_reasoning_effort(raw_effort) -> str:
    """Normalize a reasoning effort string or config dict into its ``session.info`` wire value
    (``"none"``, a valid effort level, or ``""`` when unset/unrecognized)."""
    from hermes_constants import parse_reasoning_effort
    if isinstance(raw_effort, str) and raw_effort.strip().lower() == "off":
        return "none"
    parsed = parse_reasoning_effort(raw_effort)
    if not isinstance(parsed, dict):
        return ""
    return "none" if parsed.get("enabled") is False else str(parsed.get("effort", "") or "")


def _pending_session_effort(
    reasoning_effort: str, pending_switch: dict, pending_provider: str,
    provider: str, model: str, agent,
) -> tuple[str, str]:
    """Overlay a queued switch's ``display_reasoning_effort`` and compute ``reasoning_effort_wire``
    for the effective route (dropping the old agent's api_mode/base_url when switching providers)."""
    pending_effort = str(pending_switch.get("display_reasoning_effort") or "").strip().lower()
    if pending_effort:
        reasoning_effort = "none" if pending_effort in {"none", "off", "false", "disabled"} else pending_effort
    effective_provider = pending_provider or provider
    same_route = not pending_provider or pending_provider == provider
    api_mode = getattr(agent, "api_mode", None) if same_route else None
    base_url = getattr(agent, "base_url", None) if same_route else None
    return reasoning_effort, session_effort_wire(reasoning_effort, effective_provider, model, api_mode, base_url)


def _replace_or_append_reasoning_flag(raw: str, effort: str) -> str:
    """Update ``--reasoning <level>`` in a stashed ``/model`` command string, or append it."""
    tokens = str(raw or "").split()
    out: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        is_reasoning_flag = tok == "--reasoning" or (
            len(tok) == 10 and tok[0] in "\u2012\u2013\u2014\u2015" and tok[1:] == "reasoning")
        if is_reasoning_flag and i + 1 < len(tokens):
            i += 2
            continue
        out.append(tok)
        i += 1
    out.extend(["--reasoning", effort])
    return " ".join(out)


def _sync_pending_model_switch_reasoning(session: dict | None, parsed: dict) -> bool:
    """Keep a queued mid-turn model switch in sync when the user adjusts reasoning effort afterwards.

    Replaces the dict under ``history_lock`` rather than mutating in place so an in-flight
    compute-host turn frame retains the snapshot it sent and ``_on_compute_host_turn_done``
    preserves this updated pick (``is sent_switch`` is False)."""
    if not isinstance(session, dict):
        return False
    effort = _normalize_display_reasoning_effort(parsed)
    lock = session.get("history_lock") or contextlib.nullcontext()
    with lock:
        pending = session.get("pending_model_switch")
        if not isinstance(pending, dict):
            return False
        updated = dict(pending)
        updated["display_reasoning_effort"] = effort
        raw = str(pending.get("raw") or "").strip()
        if raw and effort:
            from hermes_cli.model_switch import parse_model_switch_args
            if not parse_model_switch_args(raw).is_reset:
                updated["raw"] = _replace_or_append_reasoning_flag(raw, effort)
        session["pending_model_switch"] = updated
    return True


def _stash_pending_model_switch(rid, key, value, session, confirmed, parsed, sid=""):
    """No live swap while a turn streams (agent.switch_model() mutates fields the worker thread
    reads every iteration): stash the pick so turn settle (or the next turn start) applies it.
    Selection guards run HERE (the only moment a confirm round-trip is possible; an unconfirmed
    stashed pick is dropped when applied) — on a warning nothing is stashed."""
    from hermes_cli.model_switch import resolve_persist_behavior
    # A persisting pick that writes a pinned key is refused NOW, not acked and dropped at turn start.
    # resolve_persist_behavior, not --global alone: persist_switch_by_default counts. Only the keys it
    # always writes: a conditional clear depends on the route resolved at turn start, where
    # _apply_model_switch checks the exact plan before anything is switched or saved.
    if not getattr(parsed, "is_reset", False) and resolve_persist_behavior(
            parsed.is_global, parsed.is_session, is_once=parsed.is_once, explicit_provider=parsed.explicit_provider):
        _refuse_managed_model_pick(getattr(parsed, "reasoning_effort", ""))
    try:
        pending_model = parsed.model_input
    except Exception:
        pending_model = str(value)
    pending_provider = (getattr(parsed, "explicit_provider", "") or "").strip()
    is_reset = getattr(parsed, "is_reset", False)
    pending_effort = "" if is_reset else _normalize_display_reasoning_effort(getattr(parsed, "reasoning_effort", ""))
    if is_reset:  # `/model reset` queued: show the default it adopts, not the word "reset"
        pending_model, pending_provider = _config_model_target()
        pending_model = pending_model or str(value)
    if not confirmed and not is_reset:
        # A bare pick resolves against the live provider at turn start; guard on that same provider
        # here, or a provider-keyed price check passes now and drops the queued pick later.
        agent = session.get("agent")
        guard_provider = pending_provider or (getattr(agent, "provider", "") or "").strip()
        pending_warning = _pending_switch_selection_warning(pending_model, guard_provider, agent)
        if pending_warning is not None:
            return _cfgset_model_ok(rid, key, pending_model, pending_warning, pending_warning, deferred=False)
    # display_*: _session_info shows the user's pick while pending, not the live old model.
    with session.get("history_lock") or contextlib.nullcontext():
        session["pending_model_switch"] = {
            "raw": value, "confirm_expensive_model": confirmed,
            "display_model": pending_model, "display_provider": pending_provider,
            "display_reasoning_effort": pending_effort}
    if sid:
        _emit_session_info_for_session(sid, session)  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
    return _cfgset_model_ok(rid, key, pending_model, deferred=True)


def _cfgset_guarded(fn):
    """Setter whose uncaught exception becomes ``_err(rid, 5001, str(e))``. A config backend's
    refusal (locked key, refused value) passes through to ``config.set``'s 4002 answer, like the
    unguarded setters'."""
    from hermes_cli.config_backend import ConfigWriteError

    def setter(rid, params, key, value, session):
        try:
            return fn(rid, params, key, value, session)
        except (ConfigWriteError, SessionNotOwned):
            raise
        except Exception as e:
            return _err(rid, 5001, str(e))
    return setter


# ── per-key handlers

@_cfgset_guarded
def _set_model(rid, params, key, value, session):
    """Live/deferred model switch; see _apply_model_switch and _apply_pending_model_switch."""
    if not value:
        return _err(rid, 4002, "model value required")
    confirmed = bool(params.get("confirm_expensive_model", False))
    if session:
        from hermes_cli.model_switch import parse_model_switch_args
        sid = params.get("session_id", "")
        parsed_flags = parse_model_switch_args(value)
        # Compute-host sessions ALWAYS defer, busy or idle. Their live agent is in
        # the child process — the direct path below would build a SECOND agent in
        # the server, switch that copy, and leave the child (which handles every
        # turn) on the old model: checkmark shows the pick, requests keep the old
        # model. The stash crosses the boundary in the turn frame and the child's
        # turn thread applies it (_apply_pending_model_switch).
        if session.get("running") or session.get("_compute_host_active"):
            return _stash_pending_model_switch(rid, key, value, session, confirmed, parsed_flags, sid=sid)
        explicit_provider = parsed_flags.explicit_provider
        failed_agent_init = session.get("agent") is None and session.get("agent_error") is not None
        failed_ready = session.get("agent_ready") if failed_agent_init else None
        if failed_agent_init:
            if failed_ready is None:
                return _err(rid, 5032, session.get("agent_error") or "agent initialization failed")
            if not failed_ready.wait(timeout=30.0):
                return _err(rid, 5032, AGENT_STILL_STARTING)
        failed_agent_init = (
            failed_agent_init and session.get("agent") is None and session.get("agent_error") is not None
            and session.get("agent_ready") is failed_ready and failed_ready.is_set())
        # session.create schedules the build ~50 ms later, so a pick that names a provider (Desktop always
        # does) can land while it is in flight. Applying it with agent=None only writes ``model_override``,
        # which the build (kwargs already captured) never sees: the session announced and ran the old model.
        # Wait for an in-flight build so the pick switches the real agent; a not-yet-started build keeps the
        # override-only path (the first build reads it).
        build_in_flight = bool(
            session.get("agent") is None and session.get("agent_build_started")
            and session.get("agent_error") is None
            and session.get("agent_ready") is not None and not session["agent_ready"].is_set())
        if (session.get("agent") is None and (not explicit_provider.strip() or build_in_flight)
                and not failed_agent_init):
            _start_agent_build(sid, session)
            if init_err := _cfgset_await_agent(session, rid):
                return init_err
        with _session_profile_runtime_scope(session):
            result = _apply_model_switch(sid, session, value, confirm_expensive_model=confirmed,
                                         parsed_flags=parsed_flags)
        if failed_agent_init and not result.get("confirm_required"):
            _restart_completed_failed_agent_build(sid, session, failed_ready)
            if init_err := _cfgset_await_agent(session, rid):
                return init_err
            with _session_profile_runtime_scope(session):
                _persist_live_session_runtime(session)
    else:
        # --once keeps its specific 5001; other sessionless model sets 4001 so
        # --global cannot persist profile defaults before session.create (#106397:
        # an older Desktop client sent a fresh-draft pick this way).
        from hermes_cli.model_switch import parse_model_switch_args
        if parse_model_switch_args(str(value)).is_once:
            result = _apply_model_switch("", {"agent": None}, value, confirm_expensive_model=confirmed)
        else:
            # One string for every client: the Ink TUI (dashboard /chat, `hermes --tui`) has no
            # Settings; the dashboard has a Models page; only the Desktop has Settings -> Models.
            return _err(rid, 4001, "config.set model requires a live session; to change the "
                        "profile default run /setup, or use the Models page (dashboard) / "
                        "Settings -> Models (Desktop)")
    return _kv(rid, key, result["value"], warning=result["warning"],
               confirm_required=result.get("confirm_required", False),
               confirm_message=result.get("confirm_message", ""), scope=result.get("scope", "session"))


_FAST_WORDS = {"fast": "fast", "on": "fast", "normal": "normal", "off": "normal",
               "auto": "auto", "cold": "cold", "ultrafast": "ultrafast", "ultra": "ultrafast"}


def _set_fast(rid, params, key, value, session):
    raw = _word(value)
    agent = session.get("agent") if session else None
    if agent is not None:
        current_tier = getattr(agent, "service_tier", None)
    elif session is not None and session.get("create_service_tier_override") is not None:
        current_tier = session["create_service_tier_override"] or None  # pre-build pin beats global
    else:
        current_tier = _load_service_tier()
    from agent.fast_mode import STATIC_TIERS, service_tier_word
    if raw == "status":
        return _kv(rid, key, service_tier_word(current_tier))
    nv = _FAST_WORDS.get(raw, ("normal" if current_tier in STATIC_TIERS else "fast") if raw in {"", "toggle"} else None)
    if nv is None:
        return _err(rid, 4002, f"unknown fast mode: {value}")
    overrides = None
    if nv in ("fast", "ultrafast"):
        from hermes_cli.models import resolve_fast_mode_overrides
        if agent is not None:
            target_model = getattr(agent, "model", None)
        else:  # a pre-build session may carry a picked model (desktop draft): validate against THAT
            session_override = (session or {}).get("model_override") or {}
            target_model = (isinstance(session_override, dict) and session_override.get("model")) or _resolve_model()
        if not target_model:
            return _err(rid, 4002, "fast mode is not available without a selected model")
        overrides = resolve_fast_mode_overrides(target_model, provider=getattr(agent, "provider", None),
                                                base_url=getattr(agent, "base_url", None),
                                                tier="ultrafast" if nv == "ultrafast" else None)
        if overrides is not None and nv == "ultrafast":
            from agent.codex_service_tiers import ultrafast_offered
            if not ultrafast_offered(target_model, provider=getattr(agent, "provider", None),
                                     base_url=getattr(agent, "base_url", None),
                                     access_token=getattr(agent, "api_key", None)):
                overrides = None
        if overrides is None:
            return _err(rid, 4002, f"{nv} mode is not available for this model")
    if session is not None:
        # Session-scoped like `reasoning` (global = `--global` / Settings → Model): writing config.yaml
        # here flipped fast mode for every surface. The create override survives rebuilds; "" pins normal.
        session["create_service_tier_override"] = {"fast": "priority", "normal": ""}.get(nv, nv)
    else:
        _write_config_key("agent.service_tier", nv)
    if agent is not None:
        agent.service_tier = {"fast": "priority", "normal": None}.get(nv, nv)
        current_overrides = {k: v for k, v in (getattr(agent, "request_overrides", {}) or {}).items()
                             if k not in ("service_tier", "speed")}
        agent.request_overrides = {**current_overrides, **(overrides or {})}
        _persist_live_session_runtime(session)
        _emit_session_info(params.get("session_id", ""), session)
    return _kv(rid, key, nv)


def _set_busy(rid, params, key, value, session):
    if _word(value) in {"", "status"}:
        return _kv(rid, key, _load_busy_input_mode())
    return _set_word(rid, params, key, value, session)


def _set_verbose(rid, params, key, value, session):
    cycle = ["off", "new", "all", "verbose"]
    if value and value != "cycle":
        nv = str(value).strip().lower()
        if nv not in cycle:
            return _err(rid, 4002, f"unknown verbose mode: {value}")
    else:
        cur = session.get("tool_progress_mode", _load_tool_progress_mode()) if session else _load_tool_progress_mode()
        nv = cycle[((cycle.index(cur) if cur in cycle else 2) + 1) % len(cycle)]
    _write_config_key("display.tool_progress", nv)
    if session:
        session["tool_progress_mode"] = nv
        if session.get("agent") is not None:
            session["agent"].verbose_logging = nv == "verbose"
    return _kv(rid, key, nv)


def _set_focus(rid, params, key, value, session):
    # /verbose focus: enabling stashes the configured tool_progress mode and pins it "off"; disabling restores.
    from hermes_cli.focus_view import FOCUS_TOOL_PROGRESS_MODE, normalize_tool_progress_mode, resolve_focus_arg
    d_f = _display_cfg()
    cur_focus = bool(d_f.get("focus_view", False))
    action, target = resolve_focus_arg(str(value or ""), cur_focus)
    if action == "usage":
        return _err(rid, 4002, f"unknown focus value: {value} (use on|off|status)")
    if action == "status" or target is None:
        return _kv(rid, key, "on" if cur_focus else "off", tool_progress=_load_tool_progress_mode())
    updates = {}
    if target:
        saved = (cur_focus and d_f.get("focus_saved_tool_progress")) or _load_tool_progress_mode()
        updates["display.focus_saved_tool_progress"] = normalize_tool_progress_mode(saved)
        effective = FOCUS_TOOL_PROGRESS_MODE
    else:
        effective = normalize_tool_progress_mode(d_f.get("focus_saved_tool_progress") or "all")
    updates.update({"display.tool_progress": effective, "display.focus_view": bool(target)})
    _write_config_keys(updates)  # one write: a refused key leaves focus fully as it was
    if session:
        session["focus_view"] = bool(target)
        session["tool_progress_mode"] = effective
        if session.get("agent") is not None:
            with contextlib.suppress(Exception):
                session["agent"].tool_progress_mode = effective
    return _kv(rid, key, "on" if target else "off", tool_progress=effective)


def _set_approval_mode(rid, params, key, value, session):
    return _set_word(rid, params, "approvals.mode", value, session)  # legacy alias reports the real key


@_cfgset_guarded
def _set_yolo(rid, params, key, value, session):
    # scope="session" (default; Shift+Tab) toggles ONLY this session's flag; scope="global"
    # (Shift+click the zap) flips persistent approvals.mode between "off" and "manual".
    scope = _word(params.get("scope") or "session")
    raw = _word(value)
    # A mistyped "off" must not toggle approvals off.
    if raw and raw not in _BOOL_WORDS:  # ty: ignore[unresolved-reference]  # rebound from server.py
        from approval.yolo import YOLO_USAGE
        return _err(rid, 4002, YOLO_USAGE)  # ty: ignore[unresolved-reference]  # rebound from server.py
    if scope == "global":
        from approval.context import _normalize_approval_mode
        appr = _load_cfg().get("approvals")
        appr = appr if isinstance(appr, dict) else {}
        enable = _BOOL_WORDS.get(raw, _normalize_approval_mode(appr.get("mode", "manual")) != "off")
        _write_config_key("approvals.mode", "off" if enable else "manual")  # binary: no "smart" restore
        _emit_all_session_info()  # reflect the flip in every live indicator
    elif session:
        from approval.yolo import toggle_session_yolo
        # Row id prefers the agent's session_id: after compression the key can still name the ended parent (#20001).
        row_id = getattr(session.get("agent"), "session_id", None) or session["session_key"]

        def persist(on):
            with _session_db(session) as db, _persistence_for(db) as persistence:
                if persistence is not None:
                    persistence.sessions.set_yolo(row_id, on)
        enable = toggle_session_yolo(session["session_key"], _BOOL_WORDS.get(raw), persist=persist)
        _emit_session_info(params.get("session_id", ""), session)
    else:
        enable = _BOOL_WORDS.get(raw, not is_truthy_value(os.environ.get("HERMES_YOLO_MODE")))
        if enable:
            os.environ["HERMES_YOLO_MODE"] = "1"
        else:
            os.environ.pop("HERMES_YOLO_MODE", None)
    return _kv(rid, key, "1" if enable else "0", scope=scope if scope == "global" else "session")


# /reasoning display words: (accepted inputs, reported value, display field, sections.thinking,
# session show_reasoning or None). full/clamp mirror the CLI's reasoning_full toggle.
_REASONING_DISPLAY_WORDS = (
    ({"show", "on"}, "show", {"show_reasoning": True}, "expanded", True),
    ({"hide", "off"}, "hide", {"show_reasoning": False}, "hidden", False),
    ({"full", "all"}, "full", {"reasoning_full": True}, "expanded", None),
    ({"clamp", "collapse", "short"}, "clamp", {"reasoning_full": False}, "collapsed", None))


def _reasoning_route(session) -> tuple:
    """``(provider, model, base_url, api_mode)`` a reasoning level lands on: the session's live
    agent, else config.yaml's model block."""
    agent = session.get("agent") if isinstance(session, dict) else None
    if agent is not None and getattr(agent, "model", None):
        return (getattr(agent, "provider", None), agent.model,
                getattr(agent, "base_url", None), getattr(agent, "api_mode", None))
    override = (session or {}).get("model_override")
    if isinstance(override, dict) and override.get("model"):
        return (override.get("provider"), override["model"], override.get("base_url"), override.get("api_mode"))
    try:
        from hermes_cli.config import load_config_readonly
        model_cfg = (load_config_readonly() or {}).get("model") or {}
    except (OSError, ValueError):
        model_cfg = {}
    if not isinstance(model_cfg, dict):
        model_cfg = {"default": model_cfg}
    return (model_cfg.get("provider"), model_cfg.get("default") or model_cfg.get("model"),
            model_cfg.get("base_url"), None)


@_cfgset_guarded
def _set_reasoning(rid, params, key, value, session):
    from hermes_constants import parse_reasoning_effort
    arg = _word(value)
    scope = _word(params.get("scope"))
    for words, reported, fields, thinking, show in _REASONING_DISPLAY_WORDS:
        if arg in words:
            _write_display_sections(sections={"thinking": thinking}, **fields)
            if show is not None and session:
                session["show_reasoning"] = show
            return _kv(rid, key, reported)
    parsed = parse_reasoning_effort(arg)
    from hermes_cli.reasoning_persistent import persistent_rejection
    refusal = persistent_rejection(arg, *_reasoning_route(session)) if arg == "persistent" else None
    if parsed is None or refusal:
        return _err(rid, 4002, refusal or f"unknown reasoning value: {value}")
    if scope == "global" or session is None:
        _write_config_key("agent.reasoning_effort", arg)
        if session is not None:
            # /new is a full conversation boundary: session-scoped runtime overrides (/model, /reasoning,
            # /fast) do NOT carry forward — the fresh agent re-derives model/provider, reasoning, and
            # service tier from config.yaml (#48055, #23131). Session pins are cleared below so a rebuild
            # can't resurrect them. (Global process state is still never touched — see the
            # cross-session-contamination note in _apply_model_switch.)
            session.pop("create_reasoning_override", None)
    else:  # session-scoped like the gateway's `/reasoning <level>`; a menu pick must not rewrite the global
        session["create_reasoning_override"] = parsed
    pending_updated = _sync_pending_model_switch_reasoning(session, parsed)
    if session and session.get("agent") is not None:
        session["agent"].reasoning_config = parsed
        _persist_live_session_runtime(session)
        _emit_session_info(params.get("session_id", ""), session)
    elif pending_updated and session:
        _emit_session_info_for_session(params.get("session_id", ""), session)  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
    return _kv(rid, key, arg)


def _word_setters() -> dict:
    """key -> (normaliser, accepted words, error template, apply(word)); the reported value is the
    accepted word. Built per call: the specs reference server.py globals (rebound at install)."""
    return {
        "busy": (_word, {"queue", "steer", "interrupt"}, "unknown busy mode: {value}",
                 lambda w: _write_config_key("display.busy_input_mode", w)),
        "approvals.mode": (_word, _APPROVAL_MODES, "unknown approval mode: {value}; pick one of manual|smart|off",
                           lambda w: (_write_config_key("approvals.mode", w), _emit_all_session_info())),
        "details_mode": (_word, _DETAIL_MODES, "unknown details_mode: {value}", lambda w: _write_display_sections(
            sections={section: w for section in _DETAIL_SECTION_NAMES}, details_mode=w)),
        # thinking_mode also keeps details_mode aligned (compat bridge).
        "thinking_mode": (_word, {"collapsed", "truncated", "full"}, "unknown thinking_mode: {value}", lambda w: (
            _write_config_keys({"display.thinking_mode": w,
                                "display.details_mode": "expanded" if w == "full" else "collapsed"}))),
        # 'light'/'dark' pin beats background auto-detection (xterm.js hosts misreport OSC 11).
        "theme": (_word, {"auto", "light", "dark"}, "unknown theme value: {value} (use auto|light|dark)",
                  lambda w: _write_config_key("display.tui_theme", w)),
        # _raw_word: 0/False/[] keep their text so the error names what was sent.
        "indicator": (_raw_word, INDICATOR_STYLES, "unknown indicator: {raw!r}; pick one of " + "|".join(INDICATOR_STYLES),
                      lambda w: _write_config_key("display.tui_status_indicator", w)),
        # Which engine the desktop voice button mounts; applies to the NEXT conversation.
        "voice.voice_chat_mode": (_word, set(VOICE_CHAT_MODES),
                                  "unknown voice chat mode: {value}; pick " + "|".join(VOICE_CHAT_MODES),
                                  lambda w: _write_config_key("voice.voice_chat_mode", w))}


def _set_word(rid, params, key, value, session):
    norm, allowed, err, apply = _word_setters()[key]
    raw = norm(value)
    if raw not in allowed:
        return _err(rid, 4002, err.format(value=value, raw=raw))
    apply(raw)
    return _kv(rid, key, raw)


def _set_details_section(rid, params, key, value, session):
    # `details_mode.<section>` -> `display.sections.<section>`; empty clears the override (frontend
    # then applies built-in section defaults before the global details_mode).
    section = key.split(".", 1)[1]
    if section not in _DETAIL_SECTION_NAMES:
        return _err(rid, 4002, f"unknown section: {section}")
    nv = _word(value)
    if nv and nv not in _DETAIL_MODES:
        return _err(rid, 4002, f"unknown details_mode: {value}")
    _write_display_sections(sections={section: nv} if nv else None, drop_sections=() if nv else (section,))
    return _kv(rid, key, nv)


def _toggle_setters() -> dict:
    """key -> (normaliser, cfg key, alias word -> value, flipped(current), report). ``""``/``toggle``
    flips the current value; an alias word maps directly; anything else is 4002. Built per call:
    the specs reference server.py globals (rebound at install)."""
    def on_off(v):
        return "on" if v else "off"
    return {
        # density/battery are on/off/toggle booleans on display.<field>.
        "density": (_word, "display.tui_compact", {"on": True, "off": False},
                    lambda: not bool(_display_cfg().get("tui_compact", False)), on_off),
        "battery": (_word, "display.battery",
                    {"on": True, "true": True, "yes": True, "off": False, "false": False, "no": False},
                    lambda: not bool(_display_cfg().get("battery", False)), on_off),
        # Ink's /timestamps: the classic CLI's display.timestamps (the shared owner's setter too).
        "timestamps": (_word, "display.timestamps", _BOOL_WORDS,
                       lambda: not bool(_display_cfg().get("timestamps", False)), on_off),
        "statusbar": (_word, "display.tui_statusbar", {"on": "top", **{m: m for m in _STATUSBAR_MODES}},
                      lambda: "top" if _coerce_statusbar(_display_cfg().get("tui_statusbar", "top")) == "off" else "off",
                      lambda v: v),
        # _raw_word: falsy non-strings (0, False) reach the alias map as themselves (-> 'off'), not toggle.
        "mouse": (_raw_word, "display.mouse_tracking", _MOUSE_TRACKING_ALIASES,
                  lambda: "all" if _display_mouse_tracking(_display_cfg()) == "off" else "off", lambda v: v)}


def _set_toggle(rid, params, key, value, session):
    norm, cfg_key, aliases, flipped, report = _toggle_setters()[key]
    raw = norm(value)
    nv = flipped() if raw in {"", "toggle"} else aliases.get(raw)
    if nv is None:
        return _err(rid, 4002, f"unknown {key} value: {value}")
    _write_config_key(cfg_key, nv)
    return _kv(rid, key, report(nv))


def _set_cwd(rid, params, key, value, session):
    raw = str(value or "").strip()
    if not raw:
        return _err(rid, 4002, "cwd required")
    cwd = os.path.abspath(os.path.expanduser(raw))
    if not os.path.isdir(cwd):
        return _err(rid, 4002, f"working directory does not exist: {raw}")
    _write_config_key("terminal.cwd", cwd)
    # ``TERMINAL_CWD`` belongs to the launch process. Keep launch-profile updates live, but never
    # publish an explicit or session-bound secondary profile's cwd into that process-wide carrier.
    if Path(get_hermes_home()).resolve() == Path(_hermes_home).resolve():
        os.environ["TERMINAL_CWD"] = cwd
    return _kv(rid, "terminal.cwd", cwd, cwd=cwd, branch=git_probe.branch(cwd))


@_cfgset_guarded
def _set_prompt(rid, params, key, value, session):
    _refuse_managed_keys("custom_prompt")
    _write_config_changes({}, ("custom_prompt",)) if value == "clear" else _write_config_changes({"custom_prompt": value})
    return _kv(rid, key, "" if value == "clear" else value)


@_cfgset_guarded
def _set_personality(rid, params, key, value, session):
    _refuse_managed_keys("display.personality")  # persist_personality writes it without this check
    pname, new_prompt = _validate_personality(str(value or ""), _load_cfg_raw())
    # Persists via hermes_cli.personality (single owner), never the user-owned system prompt.
    from hermes_cli.personality import persist_personality
    persist_personality(pname)
    history_reset, info = _apply_personality_to_session(params.get("session_id", ""), session, new_prompt, pname)
    return _kv(rid, key, str(value or "none"), history_reset=history_reset,
               **({"info": info} if info is not None else {}))


@_cfgset_guarded
def _set_skin(rid, params, key, value, session):
    _write_config_key("display.skin", value)
    # Every surface repaints; sync the watcher baseline so the poll loop doesn't re-broadcast.
    _broadcast_global_event("skin.changed", resolve_skin())
    _note_skin_broadcast()
    return _kv(rid, key, value)


def _set_display_toggle(rid, params, key, value, session):
    on = _BOOL_WORDS.get(str(value).strip().lower())
    if on is None:
        return _err(rid, 4002, f"{key} takes true or false")
    _write_config_key(key, on)
    return _kv(rid, key, on)


def _set_daybreak(rid, params, key, value, session):
    """``agent.daybreak``: profile-wide like the native owner's (gateway/session_tui_config.py). Every turn
    reads it (prompt_turn._sync_agent_daybreak); requests check eligibility (agent/codex_service_tiers.py)."""
    on = _BOOL_WORDS.get(str(value).strip().lower())
    if on is None:
        return _err(rid, 4002, f"{key} takes true or false")
    _write_config_key("agent.daybreak", on)
    return _kv(rid, key, on)


# ── dispatch

_CONFIG_SETTERS = {
    "model": _set_model, "fast": _set_fast, "busy": _set_busy, "verbose": _set_verbose, "focus": _set_focus,
    "approval_mode": _set_approval_mode, "approvals.mode": _set_word, "yolo": _set_yolo,
    "reasoning": _set_reasoning, "details_mode": _set_word, "thinking_mode": _set_word,
    "density": _set_toggle, "battery": _set_toggle, "timestamps": _set_toggle, "theme": _set_word,
    "statusbar": _set_toggle, "mouse": _set_toggle, "indicator": _set_word, "voice.voice_chat_mode": _set_word,
    "cwd": _set_cwd, "terminal.cwd": _set_cwd, "workdir": _set_cwd,
    "prompt": _set_prompt, "personality": _set_personality, "skin": _set_skin, "daybreak": _set_daybreak}

# Keys whose sessionless branch writes a different, wider scope than the session branch (config.yaml's
# agent.* for every surface, the process env every later child inherits). A non-empty session_id this
# backend no longer holds (reaped / re-minted) is a stale session, not "no session": it answers 4001 so
# the client resumes, never the global write. An explicit scope="global" is still honoured.
_SESSION_SCOPED_KEYS = frozenset({"model", "fast", "yolo", "reasoning"})


@method("config.set")
@_profile_scoped
def _(rid, params: dict) -> dict:
    key, value = params.get("key", ""), params.get("value", "")
    session = _sessions.get(params.get("session_id", ""))
    if session is None and params.get("session_id") and key in _SESSION_SCOPED_KEYS \
            and _word(params.get("scope")) != "global":
        return _sess_nowait(params, rid)[1]
    handler = _CONFIG_SETTERS.get(key)
    if handler is None and key.startswith("details_mode."):
        handler = _set_details_section
    elif handler is None and key in _DISPLAY_TOGGLE_KEYS:
        handler = _set_display_toggle
    if handler is None:
        return _err(rid, 4002, f"unknown config key: {key}")
    from hermes_cli.config_backend import ConfigWriteError
    try:
        return handler(rid, params, key, value, session)
    except ManagedKeyError as exc:  # administrator-pinned (`hermes config set` refuses it too): nothing saved
        return _err(rid, 4030, str(exc))
    except ConfigWriteError as exc:  # a locked key or a value the config backend refused: nothing saved
        return _err(rid, 4002, str(exc))


def register(server) -> None:
    bind_module(globals(), server, skip=("_",))

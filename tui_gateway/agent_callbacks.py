"""Agent callback wiring: child-session live mirror, per-session agent callbacks, personality
overlay, background/preview agent kwargs, agent reset. Bodies are rebound onto server.py's
globals at install time (method_ctx.bind_module), so they reference server.py globals bare."""

from __future__ import annotations

import json

import contextlib
import threading

from .method_ctx import bind_module


# Child-session live mirror: a delegated child's activity reaches the gateway only as
# relayed ``subagent.*`` events on the PARENT sid; translate them into native stream
# events on the CHILD sid (write_json routes by sid) so its own window is not silent.
# Both dicts are keyed on (profile_home, child key): stored ids are timestamps that exist in
# several profiles' stores, and a child runs under its PARENT's profile — a bare-key hit let
# profile B's lazy resume bind to A's in-flight run and receive its mirror (#120212).
_child_mirrors: dict[tuple[str | None, str], dict] = {}
_child_mirrors_lock = threading.Lock()
# Child sids with a run in flight (refreshed per relayed event, popped on complete) so a
# lazy watch resume reports running=true during a silent long tool.
_active_child_runs: dict[tuple[str | None, str], float] = {}
# Anything quiet this long lost its completion event — don't pin "running".
_CHILD_RUN_STALE_S = 3600.0
_CHILD_DELTA_EVENTS = {"subagent.thinking": "reasoning.delta", "subagent.text": "message.delta",
                       "subagent.start": "message.delta"}


def _child_run_active(child_key: str, profile_home) -> bool:
    """``profile_home`` is the caller's resolved home (Path / str / None = launch profile), never omitted."""
    ts = _active_child_runs.get((str(profile_home) if profile_home else None, child_key))
    return ts is not None and (time.time() - ts) < _CHILD_RUN_STALE_S


def _mirror_subagent_to_child(event_type: str, payload: dict, profile_home) -> None:
    child_key = str(payload.get("child_session_id") or "")
    if not child_key:
        return
    key = (str(profile_home) if profile_home else None, child_key)
    # Liveness registry first: accurate with no window open (one opened mid-run knows busy).
    if event_type == "subagent.complete":
        _active_child_runs.pop(key, None)
    else:
        _active_child_runs[key] = time.time()
    # Mirror only into a live watch session of the OWNING profile that is NOT upgraded to a full
    # agent (an upgraded one owns a real native stream). Either way drop state so a reopened
    # window starts fresh.
    live = _find_live_session_by_key(child_key, key[0])
    if live is None or live[1].get("agent") is not None:
        with _child_mirrors_lock:
            _child_mirrors.pop(key, None)
        return
    csid = live[0]
    text = str(payload.get("text") or "")
    with _child_mirrors_lock:
        st = _child_mirrors.setdefault(key, {"seq": 0, "open_tool": None, "started": False})
        if not st["started"]:
            st["started"] = True
            _emit("message.start", csid)
        # thinking/text/start (the child's goal, as a one-time header) are plain deltas.
        if event_type in _CHILD_DELTA_EVENTS:
            if text:
                mapped = _CHILD_DELTA_EVENTS[event_type]
                if mapped == "reasoning.delta" and not _session_show_reasoning(csid):
                    return
                _emit(mapped, csid, {"text": f"{text}\n" if event_type == "subagent.start" else text})
            return
        if event_type not in ("subagent.tool", "subagent.complete"):
            return
        if st["open_tool"]:
            open_tool = st["open_tool"]
            st["open_tool"] = None
            if _tool_progress_enabled(csid) or _tool_lifecycle_required_for_ui(str(open_tool.get("name") or "")):
                _emit("tool.complete", csid, open_tool)
        if event_type == "subagent.tool":
            st["seq"] += 1
            tool_name = str(payload.get("tool_name") or "tool")
            tool = {"name": tool_name,
                    "tool_id": f"submirror:{child_key}:{st['seq']}", "args": {}}
            if preview := str(payload.get("tool_preview") or payload.get("text") or ""):
                tool["preview"] = preview
            if not _tool_progress_enabled(csid) and not _tool_lifecycle_required_for_ui(tool_name):
                return
            st["open_tool"] = tool
            _emit("tool.start", csid, tool)
        else:
            summary = str(payload.get("summary") or payload.get("text") or "")
            # A completed child may summarize an HTTP response. Preserve its success
            # verdict so Desktop does not mistake "HTTP 200 OK" for a provider failure.
            terminal = {"text": summary}
            if payload.get("status") == "completed":
                terminal["status"] = "complete"
            _emit("message.complete", csid, terminal)
            _child_mirrors.pop(key, None)


def _agent_presentation_enabled(sid: str, *, diagnostic: bool) -> bool:
    from gateway.warning_notifications import warning_notifications_enabled
    with _sessions_lock:
        session = _sessions.get(sid)
    # Callback workers do not necessarily inherit the turn's ContextVars. The
    # existing agent latch follows the same serialized turn across those threads.
    if getattr((session or {}).get("agent"), "_mute_notification_reply", False):
        return False
    if not diagnostic:
        return True
    with _session_profile_runtime_scope(session or {}):
        # Sole TUI policy read for agent callbacks; sinks below call this instead of re-deriving it.
        return warning_notifications_enabled("tui", getattr((session or {}).get("agent"), "_notification_config", None))


def _agent_status_update(sid: str, kind: str, text: str | None = None) -> None:
    from agent.conversation_compression import compaction_status_kind
    from gateway.warning_notifications import is_warning_status
    if not _agent_presentation_enabled(sid, diagnostic=is_warning_status(kind, text if text is not None else kind)):
        return
    _status_update(sid, compaction_status_kind(kind, text), None if text is None else str(text))


def _agent_thinking_update(sid: str, text: str) -> None:
    from gateway.warning_notifications import DiagnosticText
    # Wait notices and the quiet spinner share this callback with diagnostics.
    # They are not reasoning blocks; display.show_reasoning must not swallow them.
    if not _agent_presentation_enabled(sid, diagnostic=isinstance(text, DiagnosticText)):
        return
    _emit("thinking.delta", sid, {"text": text})


def _agent_notice_update(sid: str, notice) -> None:
    from gateway.warning_notifications import is_diagnostic_notice
    if not _agent_presentation_enabled(sid, diagnostic=is_diagnostic_notice(notice)):
        return
    _emit("notification.show", sid,
          {"text": notice.text, "level": notice.level, "kind": notice.kind,
           "ttl_ms": notice.ttl_ms, "key": notice.key, "id": notice.id})


def _emit_reasoning_delta(sid: str, text: str) -> None:
    if not _session_show_reasoning(sid):
        return
    _emit("reasoning.delta", sid, {"text": text, **({"verbose": True} if _session_verbose(sid) else {})})


# Callbacks that fire only while a turn is really doing something. The cross-client lease handoff
# reads their progress to separate a long turn from a wedged one, so they are its only heartbeat.
_PROGRESS_CALLBACK_NAMES = (
    "tool_start_callback", "tool_complete_callback", "tool_progress_callback", "tool_gen_callback",
    "thinking_callback", "reasoning_callback", "status_callback",
)


def _touch_turn_progress(sid: str) -> None:
    """Refresh the chat's durable turn marker from real progress. Best effort by contract.

    A failure only costs the handoff its evidence, which reads as "unknown" and refuses a takeover,
    so this can never turn a heartbeat problem into a lease problem.
    """
    try:
        # This module's functions are rebound into server's globals, but the heartbeat is a plain
        # module-level function: read the registry from its owner rather than rely on that rebind.
        from tui_gateway.server import _sessions
        session = _sessions.get(sid)
        if not session:
            return
        key = session.get("_active_turn_marker_key")
        if not key:
            return
        # Scope the refresh to this turn's immutable marker token: a superseded runtime's turn is still
        # emitting progress events, but it must not refresh (or revive) the NEWER owner's marker for the
        # same stored session key. Falling back to the process identity (no token) can only refresh a
        # marker this very process wrote.
        token = session.get("_active_turn_marker_token")
        # ``_session_home`` lives in a module whose bodies are rebound onto server's globals, so it
        # is not callable from here; resolve the same value explicitly (profile home first).
        from hermes_constants import get_hermes_home
        from tui_gateway.turn_marker import touch_turn_marker
        touch_turn_marker(session.get("profile_home") or get_hermes_home(), str(key),
                          identity={"turn_token": str(token)} if token else None)
    except Exception:
        import logging
        logging.getLogger(__name__).debug("turn progress heartbeat failed sid=%s", sid, exc_info=True)


def _with_progress_heartbeat(sid: str, callback):
    def wrapped(*args, **kwargs):
        _touch_turn_progress(sid)
        return callback(*args, **kwargs)

    return wrapped


def _agent_cbs(sid: str) -> dict:
    # Late import: bind_module rebinds this function to server.py's globals and skips plain imports.
    from tui_gateway.theme_bridge import theme_request

    def _read_block(method: str, timeout: int):
        # read_terminal / read_preview (desktop GUI): server request like clarify; the preview
        # read gets longer since a URL tab extracts text from a live page.
        return lambda start=None, count=None: _ask(
            method, sid, {k: v for k, v in (("start", start), ("count", count)) if v is not None},
            timeout=timeout)

    callbacks = {
        "tool_start_callback": lambda tc_id, name, args: _on_tool_start(sid, tc_id, name, args),
        "tool_complete_callback": lambda tc_id, name, args, result: _on_tool_complete(sid, tc_id, name, args, result),
        "tool_result_metadata_callback": lambda tc_id, name, args, result: _prepare_tool_result_metadata(
            sid, tc_id, name, args, result),
        "tool_progress_callback": lambda event_type, name=None, preview=None, args=None, **kwargs: _on_tool_progress(
            sid, event_type, name, preview, args, **kwargs),
        "tool_gen_callback": lambda name: _tool_progress_enabled(sid) and _emit("tool.generating", sid, {"name": name}),
        "thinking_callback": lambda text: _agent_thinking_update(sid, text),
        # Affection reaction (ily / <3 / good bot) → hearts; core-detected so TUI/desktop share it.
        "reaction_callback": lambda kind: _emit("reaction", sid, {"kind": kind}),
        "reasoning_callback": lambda text: _emit_reasoning_delta(sid, text),
        "status_callback": lambda kind, text=None: _agent_status_update(sid, kind, text),
        # Credits/notice spine: AgentNotice → notification.show; recovery → notification.clear.
        "notice_callback": lambda n: _agent_notice_update(sid, n),
        "notice_clear_callback": lambda key, scope=None: _emit(
            "notification.clear", sid, {"key": key, **({"scope": scope} if scope else {})}),
        "clarify_callback": lambda questions: _clarify_block(sid, questions),
        "read_terminal_callback": _read_block("terminal.read", 30),
        "read_preview_callback": _read_block("preview.read", 45),
        # drive_preview / annotate_preview (desktop GUI): same budget as the preview read it ends with.
        # The probe ladder lives in server.py (_preview_action_request) so an
        # absent renderer fails fast instead of burning 45s per action (#94272).
        "drive_preview_callback": lambda payload: _preview_action_request(sid, dict(payload)),
        # read_window_below (desktop GUI): main process enumerates native windows.
        "read_window_below_callback": lambda: _ask("window.read", sid, {}, timeout=30),
        # manage_connections card. Fire-and-forget: the tool thread waits on its own operation
        # (tools/connectors/run.py), and the card drives it through connection.respond by op_id.
        "connection_callback": lambda payload: _emit("connection.request", sid, dict(payload)) and None,
        # tour (desktop GUI): renderer drives driver.js and answers the ``tour`` request.
        "tour_callback": lambda payload: _tour_request(sid, payload),
        # set_theme (desktop GUI): theme.apply with the tour probe ladder, or a theme.pick card.
        "theme_callback": lambda payload: theme_request(sid, payload),
        "setup_beat_callback": lambda payload: _setup_beat_request(sid, payload)}

    # Interim assistant commentary (text alongside tool calls), gated on display.interim_assistant_
    # messages; _run_prompt_submit overwrites it per turn and clears it so a stale closure can't fire.
    if _load_interim_assistant_messages():
        callbacks["interim_assistant_callback"] = lambda text, *, already_streamed=False: _emit(
            "message.interim", sid, {"text": str(text), "already_streamed": bool(already_streamed)})

    for _name in _PROGRESS_CALLBACK_NAMES:
        _cb = callbacks.get(_name)
        if callable(_cb):
            callbacks[_name] = _with_progress_heartbeat(sid, _cb)
    return callbacks

def _apply_project_workspace(task_id: str, path: str, _name: str = "") -> bool:
    """Intentional workspace move from the project_* tools: re-anchor the live session's cwd
    and push session.info. The ONLY auto-cwd path — an explicit tool call, never a `cd`.
    False when no live session owns *task_id* (the tool then reports ``moved: false``)."""
    if not path:
        return False
    # task_id is the durable session_key; _sessions (and desktop event routing) key by sid.
    key = str(task_id or "")
    with _sessions_lock:
        sid, session = (key, _sessions[key]) if key in _sessions else next(
            ((s, c) for s, c in _sessions.items()
             if c.get("session_key") == key or getattr(c.get("agent"), "session_id", None) == key),
            ("", None))
    resolved = os.path.abspath(os.path.expanduser(str(path)))
    if session is None or not os.path.isdir(resolved):
        return False
    # explicit switch supersedes a settle-adopted cwd
    session.update(cwd=resolved, explicit_cwd=True, cwd_from_settle=False)
    _register_session_cwd(session)
    _persist_session_cwd_and_schedule_git_meta(session, resolved)
    try:
        agent = session.get("agent")
        info = _session_info(agent, session) if agent is not None else {
            "cwd": resolved, "branch": git_probe.branch(resolved),
            "project": _project_info_for_cwd(resolved), "lazy": True,
            "desktop_contract": DESKTOP_BACKEND_CONTRACT}
        _emit("session.info", sid, info)
    except Exception:
        logger.debug("failed to emit session.info after project workspace move", exc_info=True)
    return True


def _wire_callbacks(sid: str):
    from tools.terminal_tool import set_sudo_password_callback
    from terminal_backends.sudo import get_sudo_prompt_command
    from gateway.run import _redact_approval_command
    from tools.skills_tool import set_secret_capture_callback
    from tools.project_tools import set_project_workspace_callback

    def secret_cb(env_var, prompt, metadata=None):
        pl = {"prompt": prompt, "env_var": env_var, **({"metadata": metadata} if metadata else {})}
        # One process-global callback, so the closure sid is just the last session wired,
        # not the owner. Ask the UI session bound by _set_session_context: the same
        # record whose profile scope the value is saved into. No bound owner: skip.
        from gateway.session_context import get_session_env

        owner_sid = get_session_env("HERMES_UI_SESSION_ID")
        # Credential admission is fenced to a live runtime. owner_sid is a ContextVar copied onto
        # the worker's thread at spawn: a background/btw/preview worker outlives its session, and
        # the close path's `_clear_pending` cancels only requests ALREADY open — it cannot fence
        # one created afterward. Without a session here the request would register, wait 300s for
        # a client that never reconnects, and any late answer would settle into the saver with no
        # owner to revalidate (andrexibiza P2, #121471). A parked reconnectable record also keeps
        # `write_json` off the stdio fallback — there is no `session.resume` for a closed sid.
        if owner_sid and _sessions.get(owner_sid) is None:
            logger.info("secret prompt for %s refused: its UI session is closed", owner_sid)
            val = ""
        else:
            val = _ask("secret", owner_sid, pl) if owner_sid else ""
        if not val:
            return {"success": True, "stored_as": env_var, "validated": False, "skipped": True, "message": "skipped"}
        from hermes_cli.config import save_env_value_secure
        return {**save_env_value_secure(env_var, val), "skipped": False, "message": "ok"}

    set_sudo_password_callback(lambda: _ask(
        "sudo", sid, {"command": _redact_approval_command(get_sudo_prompt_command())}, timeout=120))
    set_project_workspace_callback(_apply_project_workspace)
    set_secret_capture_callback(secret_cb)
    # External password-manager unlock: the renderer shows a masked master-password card; the
    # answer is consumed by the manager CLI on stdin and only a session token stays in memory.
    from agent.vault_backends.unlock import (set_code_prompt_callback, set_current_session_id,
                                             set_save_login_prompt_callback, set_unlock_prompt_callback)
    from tui_gateway import server_requests

    # ``_ask`` folds "nobody answered" into "" like a decline; these send directly and keep them apart.
    set_current_session_id(sid)  # an unlock made on this turn belongs to this session (released with it)
    set_unlock_prompt_callback(lambda backend, display_name: _vault_answer(server_requests.send(
        "vault.unlock_prompt", sid, {"backend": backend, "display_name": display_name}, timeout=120)))

    def save_login_cb(origin, site):
        return _save_login_from(_vault_answer(server_requests.send(
            "vault.save_login", sid, {"origin": origin, "site": site}, timeout=180)))

    set_save_login_prompt_callback(save_login_cb)
    set_code_prompt_callback(lambda site, hint: _vault_answer(server_requests.send(
        "vault.code", sid, {"site": site, "hint": hint}, timeout=180)))


def _vault_answer(result: dict | None) -> str:
    """The card's ``value`` from one ``vault.*`` server request (unlock, save login, one-time code).

    An answered empty value is the user's decline. Raises VaultPromptUnavailable when NO renderer
    answered at all (a client build without the card, an error response, a timeout, cancelled before
    delivery), so the tool reports the limitation instead of blaming the user for a card that never
    appeared (#135420)."""
    from agent.vault_backends.unlock import VaultPromptUnavailable

    if result is None:
        raise VaultPromptUnavailable
    value = result.get("value")
    return value if isinstance(value, str) else ""


def _save_login_from(raw: str):
    """The save-login card's JSON answer (identifier + password), straight to the vault store.
    None = the user was asked and declined."""
    try:
        data = json.loads(raw) if raw else None
    except ValueError:
        return None
    return data if isinstance(data, dict) and data.get("password") else None


def _available_personalities(cfg: dict | None = None) -> dict:
    """Built-ins + user overrides, via hermes_cli.personality (single owner)."""
    from hermes_cli.personality import available_personalities
    return available_personalities(_load_cfg() if cfg is None else cfg)


def _validate_personality(value: str, cfg: dict | None = None) -> tuple[str, str]:
    """(name, prompt) for a requested personality or ValueError; like resolve_personality but
    via the module-level _available_personalities so tests keep a single patch point."""
    from hermes_cli.personality import normalize_personality_name, render_personality_prompt
    if not (name := normalize_personality_name(value)):
        return "", ""
    personalities = _available_personalities(cfg)
    if name not in personalities:
        names = ", ".join(f"`{n}`" for n in sorted(personalities))
        raise ValueError(f"Unknown personality: `{str(value).strip()}`.\n\nAvailable: `none`, {names}")
    return name, render_personality_prompt(personalities[name])


def _prompt_text(value) -> str:
    """Normalize config prompt values from YAML for AIAgent (hermes_cli.personality owns this)."""
    from hermes_cli.personality import prompt_text
    return prompt_text(value)


def _apply_personality_to_session(
    sid: str, session: dict, new_prompt: str, personality: str = "") -> tuple[bool, dict | None]:
    """Apply a personality change without resetting history: the ephemeral system prompt is
    updated in place (appended at API-call time, so prompt-cache hits survive) plus a pivot
    marker so the model stops pattern-matching its earlier tone. Returns (False, info)."""
    if not session:
        return False, None
    session["personality"] = personality
    if not (agent := session.get("agent")):
        return False, None
    agent.ephemeral_system_prompt = new_prompt or None
    marker = (
        "[System: The user has changed the assistant's personality. "
        "From this point forward, adopt the following persona and respond "
        f"accordingly: {new_prompt}]"
        if new_prompt else
        "[System: The user has cleared the personality overlay. "
        "From this point forward, respond in your normal default style.]")
    # Like the model-switch marker: role=user so strict providers accept it mid-conversation,
    # but `display_kind` keeps it out of the `truncate_before_user_ordinal` addressing space
    # (untagged, every rewind would land one turn early and hard-delete the difference).
    # Untagged, it counts as a real user turn on the gateway side while no client counts it, so every later
    # rewind resolves one turn too early and `replace_messages` hard-deletes the difference (#82756).
    with session["history_lock"]:
        session["history"].append({"role": "user", "content": marker, "display_kind": "personality_switch"})
        session["history_version"] = int(session.get("history_version", 0)) + 1
    info = _session_info(agent)
    _emit("session.info", sid, info)
    return False, info


def _cfg_max_turns(cfg: dict, default: int | None = None) -> int:
    """Foreground agents use the shared default; background tasks pass their separate 25-turn budget."""
    from hermes_cli.config import DEFAULT_CONFIG, cfg_get, resolve_turn_limit as _resolve_turn_limit
    if default is None:
        default = _resolve_turn_limit(cfg_get(DEFAULT_CONFIG, "agent", "max_turns"))
    # Env override wins; resolve_turn_limit makes "none"/"unlimited"/0 first-class spellings.
    if env_val := os.environ.get("HERMES_TUI_MAX_TURNS"):
        return _resolve_turn_limit(env_val, default=default)
    raw = (cfg.get("agent") or {}).get("max_turns")
    if raw is None:
        raw = cfg.get("max_turns")
    return default if raw is None else _resolve_turn_limit(raw, default=default)


def _parse_tui_skills_env() -> list[str]:
    raw = os.environ.get("HERMES_TUI_SKILLS", "")
    return list(dict.fromkeys(p.strip() for p in raw.replace("\n", ",").split(",") if p.strip()))


def _load_fallback_model():
    """Configured fallback chain via the shared ``get_fallback_chain`` (parity with
    HermesCLI/gateway: ``fallback_providers`` first, legacy ``fallback_model`` merged after)."""
    from hermes_cli.fallback_config import get_fallback_chain
    return get_fallback_chain(_load_cfg())


def _load_prefill_messages() -> list:
    """Configured prefill messages, resolved like the CLI (env > ``prefill_messages_file`` > legacy
    ``agent.*``). Desktop/TUI agents never run the CLI bootstrap, so without this the setting was
    ignored there (#60456). Relative paths resolve against the active profile home, per call."""
    from hermes_cli.cli_config_load import _load_prefill_messages as _load, _resolve_prefill_messages_file
    from hermes_constants import get_hermes_home
    return _load(_resolve_prefill_messages_file(_load_cfg()), get_hermes_home())


def _sync_agent_fallback_with_config(sid: str, session: dict) -> None:
    """Adopt ``fallback_providers`` edits into the cached agent at turn start.

    Desktop/TUI chats keep one agent across turns, and ``_make_agent`` reads the chain once: a chat
    opened before ``hermes fallback add`` kept an empty chain forever and a provider-quota 429 ended in
    a provider error with a healthy fallback configured (#95066). Same per-turn contract the messaging
    gateway applies to its cached agents (``GatewayRunner._refresh_fallback_model``): the config is
    read fail-closed, so a torn/invalid config.yaml keeps the agent's last known-good chain instead of
    ``_load_cfg()``'s fail-open ``{}`` reading as "chain removed" and wiping it. Never blocks the turn.
    """
    agent = session.get("agent")
    if agent is None:
        return
    try:
        from gateway.run import GatewayRunner
        from hermes_cli.config_effective import load_user_config_effective
        from hermes_cli.fallback_config import get_fallback_chain
        chain = get_fallback_chain(load_user_config_effective(_active_config_path(), fail_closed=True))
    except Exception as e:
        logger.warning("fallback chain sync skipped for %s (keeping current chain): %s", sid, e)
        return
    GatewayRunner._apply_fallback_chain_to_agent(agent, chain)


def _background_agent_kwargs(agent, task_id: str) -> dict:
    cfg = _load_cfg()

    def g(name, default=None):
        return getattr(agent, name, default)

    # Don't rehydrate a deliberately empty fallback chain.
    if hasattr(agent, "_fallback_chain"):
        fallback = agent._fallback_chain or []
    else:
        fallback = (agent._fallback_model if hasattr(agent, "_fallback_model")
                    else _load_fallback_model())
    # Detached tasks declare platform="tui" (no UI sid for renderer-routed events), so resolve
    # toolsets against it — never GUI schema they can't use.
    return {
        **{k: g(k) or None for k in ("base_url", "api_key", "provider", "api_mode", "acp_command",
                                     "acp_args", "ephemeral_system_prompt")},
        **{k: g(k) for k in ("providers_allowed", "providers_ignored", "providers_order", "provider_sort",
                             "provider_data_collection", "openrouter_min_coding_score")},
        "model": g("model") or _resolve_model(), "max_iterations": _cfg_max_turns(cfg, 25),
        "enabled_toolsets": g("enabled_toolsets") or _load_enabled_toolsets("tui"),
        "disabled_toolsets": g("disabled_toolsets") or _load_disabled_toolsets(),
        "quiet_mode": True, "verbose_logging": False,
        "provider_require_parameters": g("provider_require_parameters", False), "session_id": task_id,
        "reasoning_config": g("reasoning_config") or _load_reasoning_config(str(g("model", "") or "")),
        "service_tier": g("service_tier") or _load_service_tier(),
        "request_overrides": dict(g("request_overrides", {}) or {}),
        # The side agent persists into the PARENT's store: a named-profile chat's ``bg_*`` rows
        # belong to that profile's state.db, not the launch handle.
        "platform": "tui", "session_db": getattr(agent, "_session_db", None) or _get_db(), "fallback_model": fallback,
        "side_agent": True}


def _ephemeral_preview_agent_kwargs(agent, task_id: str) -> dict:
    return {**_background_agent_kwargs(agent, task_id),
            "enabled_toolsets": ["terminal", "file"], "session_db": None, "skip_memory": True}


@contextlib.contextmanager
def _side_agent_session_db(parent_db):
    """A side agent's OWN reference on the parent's store for the duration of its turn.
    Handing the parent's object across is not enough: the parent releases its reference from
    ``AIAgent.close()`` / a session reset, and when it was the last holder the store closes
    under the still-running background turn (the delegated-child path opens its own reference
    the same way, ``agent/subagents/spawn._open_child_session_db``). Released on exit."""
    if not _is_handle(parent_db):
        yield parent_db
        return
    from persistence_assembly import open_persistence
    with open_persistence(parent_db.scope, eager=True) as db:
        yield db


def _preview_restart_history(messages: list[dict] | None, max_messages: int = 24,
                             max_tool_chars: int = 1200) -> list[dict]:
    """Distill recent parent history for the ephemeral preview-restart agent (else it guesses
    app/cwd/port from the bare URL): last ``max_messages`` back to the last user turn, tool
    results truncated to ``max_tool_chars``. ``messages`` is a snapshot the caller owns (the
    legacy session's history taken under its ``history_lock``, or the owner's stored transcript)."""
    history = list(messages or [])
    if not history:
        return []
    last_user = next((i for i in range(len(history) - 1, -1, -1) if history[i].get("role") == "user"), None)
    start = max(0, len(history) - max_messages)
    if last_user is not None:
        start = min(start, last_user)
    trimmed: list[dict] = []
    for msg in history[start:]:
        if not isinstance(msg, dict) or msg.get("role") not in ("user", "assistant", "tool", "system"):
            continue
        copy = {k: v for k, v in msg.items() if k != "reasoning"}
        content = copy.get("content")
        if msg.get("role") == "tool" and isinstance(content, str) and len(content) > max_tool_chars:
            copy["content"] = content[:max_tool_chars] + f"\n... (truncated, original {len(content)} chars)"
        trimmed.append(copy)
    return trimmed


def _preview_tool_result_preview(name: str, result: str) -> str:
    try:
        data = json.loads(result)
    except Exception:
        data = None
    if not isinstance(data, dict):
        return ""
    if name == "terminal":
        if output := str(data.get("output") or "").strip():
            return output[-1200:]
        if data.get("session_id"):
            return f"Background process started: {data.get('session_id')}"
        if data.get("exit_code") is not None:
            return f"terminal exited with code {data.get('exit_code')}"
    return str(data.get("error") or "").strip()[:1200]


def _preview_restart_callbacks(parent: str, task_id: str) -> dict:
    started_at: dict[str, float] = {}

    def progress(message: str, level: str = "info") -> None:
        if text := str(message or "").strip():
            _emit("preview.restart.progress", parent, {"task_id": task_id, "level": level, "text": text})

    def tool_start(tool_call_id: str, name: str, args: dict) -> None:
        started_at[tool_call_id] = time.time()
        ctx = _tool_ctx(name, args)
        progress(f"Running {name}{f': {ctx}' if ctx else ''}")

    def tool_complete(tool_call_id: str, name: str, _args: dict, result: str) -> None:
        duration_s = time.time() - started_at.get(tool_call_id, time.time())
        summary = _tool_summary(name, result, duration_s) or f"Finished {name}{f' in {_fmt_tool_duration(duration_s)}' if duration_s else ''}"
        output = _preview_tool_result_preview(name, result)
        progress(summary + (f"\n{output}" if output else ""))

    def tool_progress(event_type: str, name: str | None = None, preview: str | None = None, **_kwargs) -> None:
        if preview or name:
            progress(str(preview) if preview else f"{event_type.replace('.', ' ')}: {name}")

    _restart_status = _restart_status_factory(parent, progress)
    return {
        "tool_start_callback": tool_start, "tool_complete_callback": tool_complete,
        "tool_progress_callback": tool_progress,
        "tool_gen_callback": lambda name: progress(f"Preparing {name}"),
        "status_callback": _restart_status}


def _restart_status_factory(parent: str, progress):
    """Restart-panel status rows: automatic warnings honor the TUI policy like the main agent's sink."""
    def _restart_status(kind, text=None):
        from gateway.warning_notifications import is_warning_status
        message = text if text is not None else kind
        if is_warning_status(kind, message) and not _agent_presentation_enabled(parent, diagnostic=True):
            return
        progress(message)
    return _restart_status


def _rebuild_session_agent(sid: str, session: dict, **kwargs):
    """Prepare and install a replacement on the session's profile, then transfer DB ownership.

    An unscoped _make_agent defaults to the launch store: named-profile Bot Chat turns then disappear
    from the profile's replay even though they were successfully written to another database (#104079).
    """
    old_agent = session.get("agent")
    profile_home = session.get("profile_home")
    session_db, persistence = getattr(old_agent, "_session_db", None), getattr(old_agent, "persistence", None)
    # No live agent to inherit from (rebuild before the deferred build ran): open the profile's store the
    # same FAIL-CLOSED way _start_agent_build does rather than letting _make_agent reach for the launch db.
    opened = session_db is None and bool(profile_home)
    scopes = _bind_build_profile_scopes(profile_home)
    try:
        # Resolve fallible config before allocating a replacement or moving its handle.
        config_model_seen = _config_model_target()
        if opened:
            session_db = _open_profile_session_db(profile_home)
            persistence = _persistence_beside(session_db)
        # A rebuild is not a conversation boundary (/new pops the pins before calling us): carry the
        # session's /model, /reasoning and /fast picks, else config_model_seen below hides the
        # reversion from the per-turn sync.
        if "model_override" not in kwargs and isinstance(session.get("model_override"), dict):
            kwargs["model_override"] = session["model_override"]
        for pin, kwarg in (("create_reasoning_override", "reasoning_config_override"),
                           ("create_service_tier_override", "service_tier_override")):
            if kwarg not in kwargs and session.get(pin) is not None:
                kwargs[kwarg] = session[pin]
        agent = _make_agent(sid, session["session_key"], session_db=session_db, persistence=persistence, **kwargs)
    except BaseException:
        if opened and session_db is not None:
            with contextlib.suppress(Exception):
                session_db.close()
            _release_persistence(persistence)
        raise
    finally:
        if scopes is not None:
            _release_build_profile_scopes(scopes)
    # Only a DEDICATED handle carries ownership; the shared launch handle outlives every agent and
    # _transfer_db_to_agent refuses it.
    with _sessions_lock:
        # session.close claimed this record (``_pop_session_by_id``) while _make_agent ran: its teardown
        # already closed the agent it saw, so one installed now is never closed (#49852).
        closed_midbuild = bool(session.get("_closing"))
        if not closed_midbuild:
            # The replacement inherits the raw spawning ids: processes started before a compression rotation keep
            # their old owner, and the reapers' notify keepalive (and close's kill set) match on it.
            if inherited := set(getattr(old_agent, "_process_owner_task_ids", ())):
                agent._process_owner_task_ids = {*inherited, *getattr(agent, "_process_owner_task_ids", ())}
            session.update(agent=agent, config_model_seen=config_model_seen)
            owned = opened or bool(getattr(old_agent, "_owns_session_db", False))
            if owned and _transfer_db_to_agent(agent, session_db):
                if old_agent is not None:
                    old_agent._owns_session_db = False
            elif opened:
                with contextlib.suppress(Exception):
                    session_db.close()
                _release_persistence(persistence)
    if closed_midbuild:
        with contextlib.suppress(Exception), _session_profile_runtime_scope(session):
            if hasattr(agent, "close"):
                agent.close()
        if opened:
            with contextlib.suppress(Exception):
                session_db.close()
            _release_persistence(persistence)
        raise RuntimeError("session was closed while its agent was being rebuilt")
    return agent


def _reset_session_agent(sid: str, session: dict) -> dict:
    updates = dict(
        attached_images=[], queued_prompt=None,
        _queued_prompt_generation=int(session.get("_queued_prompt_generation", 0)) + 1,
        edit_snapshots={}, image_counter=0, running=False, show_reasoning=_load_show_reasoning(),
        tool_progress_mode=_load_tool_progress_mode(), tool_started_at={})
    tokens = _set_session_context(session["session_key"])
    try:
        # /new is a full conversation boundary: session-scoped runtime overrides (/model,
        # /reasoning, /fast) do NOT carry forward and the pins are cleared so a rebuild can't
        # resurrect them. Global process state is never touched (see _apply_model_switch).
        for k in ("model_override", "create_reasoning_override", "create_service_tier_override", "one_turn_model_restore"):
            session.pop(k, None)
        new_agent = _rebuild_session_agent(
            sid, session, session_id=session["session_key"],
            platform_override=_session_source(session),
            context_cwd_is_launch_artifact=_context_cwd_is_launch_artifact(session))
    finally:
        _clear_session_context(tokens)
    session.update(updates)
    session.pop("queued_prompts", None)
    with session["history_lock"]:
        session["history"] = []
        session["history_version"] = int(session.get("history_version", 0)) + 1
    info = _session_info(new_agent, session)
    _emit("session.info", sid, info)
    _restart_slash_worker(sid, session)
    return info


def register(server) -> None:
    """Publish this module's helpers + handlers onto ``server``, rebound to its globals."""
    bind_module(globals(), server, skip=("_",))

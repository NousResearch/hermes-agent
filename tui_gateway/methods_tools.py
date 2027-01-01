"""Tools & system / slash / insights / rollback / plugins / cron / skills / MCP JSON-RPC handlers.

Rebound onto server.py's globals at install time (``method_ctx.bind_module``), so
bodies reference server globals bare (``_ok``, ``_err``, ``_sessions``, ...).
Helper names must not collide with server.py's own (``_cmd_`` / ``_toolset_`` / ``_mcp_`` prefixes).
"""

import contextlib
import sys
from pathlib import Path
from session_rules.automation import DEFAULT_MAX_TURNS

from .method_ctx import HandlerRegistry, bind_module

_registry = HandlerRegistry()
method = _registry.method
_profile_scoped = _registry.profile_scoped


# ─── Shared helpers ──────────────────────────────────────────────────────────
def _profile_scoped_rpc(
    fail_code: int, *, required=(), catch_resolve: bool = True, prefix: str = "",
    scoped: bool = True, live_session: bool = False,
):
    """Wrap a handler body with the optional ``profile`` runtime scope. Order: ``required``
    params (4063 ``<key> required``) → ``live_session`` resolution via ``_sess`` (waits for the
    agent build; body gets ``session`` as 3rd arg) → profile (4064 when its dir is missing) → body;
    body exceptions become ``fail_code`` (``prefix`` + message). ``catch_resolve`` also maps
    resolve-time exceptions to ``fail_code``; mcp.servers.* let them propagate to dispatch().
    ``scoped=False`` ignores ``profile``.

    The scope is the same home + secret + terminal composition a turn binds
    (``_session_profile_runtime_scope``), not HERMES_HOME alone: these bodies read config.yaml,
    whose ``${VAR}`` refs (``config_env_refs._env_ref_lookup``) and the MCP probe's own header/env
    interpolation resolve through ``get_secret`` — with only the home bound they read plain
    ``os.environ``, i.e. the launch profile's values, so ``mcp.servers.test`` for a secondary
    reported green against the default profile's token (or the literal placeholder). External
    sources are hydrated first (the requested profile may never have been served in this process)."""

    def deco(body):
        def handler(rid, params: dict) -> dict:
            for key, present in required:
                if not present(params.get(key)):
                    return _err(rid, 4063, f"{key} required")
            args = (rid, params)
            if live_session:
                session, err = _sess(params, rid)
                if err:
                    return err
                args = (rid, params, session)
            scope = contextlib.nullcontext()
            if scoped:
                # _profile_home is the ONE resolver: it registers the served home (flipping this
                # process to fail-closed multi-profile hosting) and answers None for the launch
                # profile, which then binds its own scope once multiplexing is active.
                profile = _str_arg(params, "profile")
                try:
                    try:
                        home = _profile_home(profile)
                    except ProfileUnavailableError:
                        return _err(rid, 4064, f"profile '{profile}' not found")
                    scope = _session_profile_runtime_scope({"profile_home": str(home) if home else None})
                except Exception as e:
                    if not catch_resolve:
                        raise
                    return _err(rid, fail_code, str(e))
            try:
                with scope:
                    return body(*args)
            except (ProfileUnavailableError, SessionNotOwned):
                raise  # dispatch answers both: 4064 (a body binding ``profile`` itself), 4090 (chat taken)
            except Exception as e:
                return _err(rid, fail_code, f"{prefix}{e}")
        handler.__doc__ = body.__doc__
        return handler
    return deco


def _guarded(fail_code: int, prefix: str = "", *, live_session: bool = False):
    """Body exceptions → ``_err(rid, fail_code, prefix + str(e))``; no profile scope. ``live_session``
    resolves the session first and calls ``body(rid, params, session)``."""
    return _profile_scoped_rpc(fail_code, prefix=prefix, scoped=False, live_session=live_session)


def _rpc(name: str, fail_code: int, prefix: str = "", *, live_session: bool = False):
    """``@method(name)`` + ``_guarded``."""
    return lambda body: method(name)(_guarded(fail_code, prefix, live_session=live_session)(body))


def _scoped_rpc(name: str, fail_code: int = 5024, **kw):
    """``@method(name)`` + ``_profile_scoped_rpc`` (optional ``profile`` HERMES_HOME scope)."""
    return lambda body: method(name)(_profile_scoped_rpc(fail_code, **kw)(body))


def _str_arg(params: dict, key: str) -> str:
    return str(params.get(key) or "").strip()


def _tools_mod(module: str):
    """Deferred module import for one-liner bodies (startup budget: never import at load)."""
    import importlib
    return importlib.import_module(module)


_stripped = lambda v: bool(str(v or "").strip())
_NAME = (("name", _stripped),)
_NAME_SESSION = (("name", _stripped), ("session_id", _stripped))


def _mcp_rpc(name: str, required=_NAME):
    """mcp.servers.* contract: profile scope, ``required`` params (default ``name``), body errors → 5024,
    profile-resolve errors propagate to dispatch()."""
    return _scoped_rpc(f"mcp.servers.{name}", required=required, catch_resolve=False)


def _mcp_server_rows():
    config_servers = _tools_mod("hermes_cli.mcp_config")._get_mcp_servers()
    return _tools_mod("tui_gateway.mcp_rpc_helpers").server_configs_with_sources(config_servers)


def _mcp_named_server(rid, params):
    """(name, servers, None) for a configured server, else (name, servers, 4064 error)."""
    name, servers = _str_arg(params, "name"), _mcp_server_rows()[0]
    return name, servers, None if name in servers else _err(rid, 4064, f"server '{name}' not found")


def _mcp_plugin_write_error(rid, name: str, plugins: dict):
    if (plugin := plugins.get(name)) is not None:
        return _err(rid, 4090, f"server '{name}' is provided by plugin '{plugin}' and cannot be modified")
    from hermes_cli.config_backend import ConfigIgnoredError, user_config_ignored  # before .env
    return _err(rid, 4001, str(ConfigIgnoredError())) if user_config_ignored() else None


def _mcp_config_server_or_error(rid, params):
    name, servers, err = _mcp_named_server(rid, params)
    if err:
        return name, servers, err
    return name, servers, _mcp_plugin_write_error(rid, name, _mcp_server_rows()[1])


def _busy_error(rid, session, cmd: str):
    if session.get("running"):
        return _err(rid, 4009, busy_message(cmd, bool(session.get("_manual_compress_active"))))
    return None


def _session_key_or_err(rid, session, module: str, label: str):
    """(session_key, module, None) for the /goal and /loop managers, else (None, None, error):
    4001 without a session/key, 5030 when ``module`` fails to import."""
    if not session:
        return None, None, _err(rid, 4001, "no active session")
    if not (sid_key := session.get("session_key") or ""):
        return None, None, _err(rid, 4001, "no session key")
    try:
        return sid_key, _tools_mod(module), None
    except Exception as exc:
        return None, None, _err(rid, 5030, f"{label} unavailable: {exc}")


def _user_turn_indices(session):
    """(history, indices of user-originated turns) minus ephemeral scaffolding. Call under history_lock."""
    is_user = _tools_mod("session_rules.turns").user_originated_turn_view
    history = _history_without_ephemeral_scaffolding(session.get("history", []))
    return history, [i for i, m in enumerate(history) if is_user(m) is not None]


def _rewind_prelude(rid, session, cmd: str, empty_msg: str):
    """Under history_lock: re-check busy, then (history, user_indices, None) or (None, None, error)."""
    if busy := _busy_error(rid, session, cmd):
        return None, None, busy
    history, user_indices = _user_turn_indices(session)
    if not user_indices:
        return None, None, _err(rid, 4018, empty_msg)
    return history, user_indices, None


def _rewind_or_err(rid, session, keep: int, value_err: tuple, fail_prefix: str, **kw):
    """``_rewind_active_session_history`` → (result, None); ValueError → ``value_err`` (code, prefix),
    other exceptions → 5008 ``fail_prefix`` + message."""
    try:
        return _rewind_active_session_history(session, keep, **kw), None
    except SessionNotOwned as exc:
        return None, _session_not_owned_err(rid, exc)
    except ValueError as exc:
        return None, _err(rid, value_err[0], f"{value_err[1]}{exc}")
    except Exception as exc:
        return None, _err(rid, 5008, f"{fail_prefix}{exc}")


def _exec_out(rid, output: str) -> dict:
    """command.dispatch display-only result."""
    return _ok(rid, {"type": "exec", "output": output})


def _capture_run_kwargs(timeout: int) -> dict:
    """Shared captured-text subprocess.run kwargs: UTF-8 + lossy decode (non-UTF-8 child output must
    not crash the gateway thread on Windows), no stdin, no console flash under the desktop parent."""
    return dict(
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
        stdin=subprocess.DEVNULL, creationflags=_tools_mod("hermes_cli._subprocess_compat").windows_hide_flags())


def _captured_exec(rid, cmd, timeout: int, *, on_result, timeout_err: tuple, fail_code: int,
                   shell: bool = False, env: dict | None = None) -> dict:
    """Run ``cmd`` captured (see ``_capture_run_kwargs``) and hand the CompletedProcess to
    ``on_result``; TimeoutExpired → ``timeout_err`` (code, message), other errors → ``fail_code``."""
    try:
        return on_result(subprocess.run(cmd, cwd=os.getcwd(), shell=shell, env=env, **_capture_run_kwargs(timeout)))
    except subprocess.TimeoutExpired:
        return _err(rid, *timeout_err)
    except Exception as e:
        return _err(rid, fail_code, str(e))


def _joined_output(r) -> str:
    """stdout + stderr of a CompletedProcess, non-empty parts only, newline-joined and stripped."""
    return "\n".join(p for p in (r.stdout or "", r.stderr or "") if p).strip()


def _session_toolsets(session) -> tuple:
    """``(enabled, disabled)`` a session's read-back RPCs must reflect: the live agent's sets once built,
    else what that session's profile would build with — ``_load_enabled_toolsets`` under the session's
    profile scope, the same read ``_build_agent``/``_refresh_live_sessions`` make and the key
    ``profiles.configure`` pins. A session whose agent is not built yet (``session.create`` with no
    prompt) otherwise read back as "everything enabled" (#117977). ``None`` = all toolsets.
    No session → the launch profile's config."""
    agent = session.get("agent") if session else None
    if agent is not None:
        return getattr(agent, "enabled_toolsets", None), getattr(agent, "disabled_toolsets", None)
    with _session_profile_runtime_scope(session or {}):
        return _load_enabled_toolsets(_resolve_agent_platform(_session_source(session))), _load_disabled_toolsets()


def _toolset_rows(params: dict, *, with_tools: bool) -> list[dict]:
    toolsets = _tools_mod("tools.toolsets")
    session = _sessions.get(params.get("session_id", ""))
    enabled = set(_session_toolsets(session)[0] or [])
    items = []
    for name in sorted(toolsets.get_all_toolsets().keys()):
        if info := toolsets.get_toolset_info(name):
            row = {
                "name": name, "description": info["description"], "tool_count": info["tool_count"],
                "enabled": name in enabled if enabled else True}
            if with_tools:
                row["tools"] = info["resolved_tools"]
            items.append(row)
    return items


# ─── System / process ────────────────────────────────────────────────────────
@method("system.battery")
def _(rid, params: dict) -> dict:
    """Host battery for the status bar. Always resolves; ``available: false`` = no battery or read failed."""
    try:
        battery = _tools_mod("agent.battery")
        batt = battery.read_battery()
        return _ok(rid, {
            "available": batt.available, "percent": batt.percent, "plugged": batt.plugged,
            "category": battery.battery_category(batt)})
    except Exception:
        return _ok(rid, {"available": False, "percent": None, "plugged": None, "category": "dim"})


# One-expression handlers: name → (fail_code, payload builder(params)).
_SIMPLE_RPCS = {
    # Session-scoped view of the background process registry (desktop status stack).
    "process.stop": (5010, lambda params: {"killed": _tools_mod("terminal_backends.process_registry").process_registry.kill_all(source="process.stop")}),
    # Re-read ``~/.hermes/.env`` (CLI ``/reload`` parity); built agents keep their pool, ``/new`` resolves fresh.
    "reload.env": (5015, lambda params: {"updated": int(_tools_mod("hermes_cli.config").reload_env())}),
    "plugins.list": (5032, lambda params: {"plugins": [
        {"name": n, "version": getattr(i, "version", "?"), "enabled": getattr(i, "enabled", True)}
        for n, i in _tools_mod("hermes_cli.plugins").get_plugin_manager()._plugins.items()]}),
    "tools.list": (5031, lambda params: {"toolsets": _toolset_rows(params, with_tools=True)}),
    "toolsets.list": (5032, lambda params: {"toolsets": _toolset_rows(params, with_tools=False)}),
    "agents.list": (5033, lambda params: {"processes": [
        {"session_id": p["session_id"], "command": p["command"][:80], "status": p["status"], "uptime": p["uptime_seconds"]}
        for p in _tools_mod("terminal_backends.process_registry").process_registry.list_sessions()]}),
}
for _name, (_code, _build) in _SIMPLE_RPCS.items():
    # Look the builder up at call time: bind_module rebinds the table's lambdas onto server globals.
    _rpc(_name, _code)(lambda rid, params, _n=_name: _ok(rid, _SIMPLE_RPCS[_n][1](params)))
del _name, _code, _build
_rpc("process.list", 5010, live_session=True)(
    lambda rid, params, session: _ok(rid, {"processes": _session_processes(session)}))


@_rpc("process.kill", live_session=True, fail_code=5010)
def _(rid, params: dict, session) -> dict:
    """Kill ONE background process, scoped to the caller's session (unlike process.stop's kill_all)."""
    proc_id = str(params.get("process_id") or "")
    if not proc_id:
        return _err(rid, 4012, "process_id required")
    registry = _tools_mod("terminal_backends.process_registry").process_registry
    proc = registry.get(proc_id)
    if proc is None or not _owns_process(session, proc, _session_process_keys(session)):  # ty: ignore[unresolved-reference]  # bound by server.py
        return _err(rid, 4044, f"no such process: {proc_id}")
    return _ok(rid, registry.kill_process(proc_id))


def _refresh_live_sessions(home=None, *, preserve_prefix: bool = False,
                           plugin_note: tuple[str, str] | None = None) -> None:
    """Rebuild live sessions' cached tool snapshots from the registry and push session.info (agents
    never re-read the registry). The MCP pool is process-global, so refreshing only the requester
    would leave sibling sessions on stale tools until /new — and a request without a resolvable
    session_id (desktop passes ``activeSessionId ?? undefined``) would refresh nothing while still
    answering "reloaded". ``enabled_override`` re-resolves toolsets so a server enabled this session
    (config or a just-installed plugin) is in the session's ``tool_call`` scope.

    ``home``: only sessions of that profile home (a session with no ``profile_home`` belongs to the
    launch home). ``preserve_prefix``: append-only rebuild inside a live conversation. ``plugin_note``:
    ``(plugin_key, text)`` queued once per session for its next tool result or turn
    (``agent/plugin_live_notes.py``)."""
    from agent.onboarding_session import carry_onboarding_toolset
    from hermes_constants import hermes_home_key
    want = hermes_home_key(home) if home is not None else None
    with _sessions_lock:
        live = [(sid, sess) for sid, sess in _sessions.items() if sess.get("agent") is not None and (
            want is None or hermes_home_key(sess.get("profile_home") or get_process_hermes_home()) == want)]
    refresh = _tools_mod("agent.tool_snapshot").refresh_agent_mcp_tools
    for sid, sess in live:
        agent = sess["agent"]
        try:
            with _session_profile_runtime_scope(sess):
                enabled = carry_onboarding_toolset(_load_enabled_toolsets(getattr(agent, "platform", None)), agent)
                disabled = _load_disabled_toolsets()
                refresh(agent, enabled_override=enabled, disabled_override=disabled,
                        quiet_mode=True, preserve_prefix=preserve_prefix)
        except Exception as _exc:
            logger.warning("Failed to refresh cached agent tools (session %s): %s", sid, _exc)
        if plugin_note:
            _tools_mod("agent.plugin_live_notes").queue_plugin_notice(agent, *plugin_note)
        _emit("session.info", sid, _session_info(agent, sess))


def refresh_plugin_sessions(home, plugin_key: str, note: str) -> None:
    """A plugin just went live in ``home``: append its MCP tools to that profile's open chats (deferred
    behind tool_search, so the model-facing tool array is unchanged) and queue ``note``, replacing an
    older one for ``plugin_key``, for their next tool result or turn. Called by
    ``hermes_cli.plugins_activation.load_and_go_live``."""
    _refresh_live_sessions(home, preserve_prefix=True, plugin_note=(plugin_key, note) if note else None)


@_rpc("reload.mcp", 5015)
def _(rid, params: dict) -> dict:
    session = _sessions.get(params.get("session_id", ""))
    if isinstance(session, dict):
        target_home = session.get("profile_home") or None
    else:
        from tui_gateway.ws_legacy_fallback import connection_profile_home
        target_home = connection_profile_home() or None
    # Owner-only control surface (design §3/§7): the target profile's policy decides, the
    # identity comes from the calling dashboard login — never from the target profile.
    from tui_gateway.rbac_owner_gate import OWNER_ONLY_CODE, OWNER_ONLY_MESSAGE, owner_denied
    if owner_denied(session if isinstance(session, dict) else None, profile_home=target_home):
        return _err(rid, OWNER_ONLY_CODE, OWNER_ONLY_MESSAGE)
    slash_confirm = _tools_mod("approval.slash_confirm")
    with _session_profile_runtime_scope({"profile_home": target_home}, hydrate_secrets=False):
        consent = slash_confirm.mcp_reload_choice(params)
        refusal = slash_confirm.mcp_reload_refusal(consent)
    if refusal is not None:
        return _ok(rid, refusal)
    if session and _session_uses_compute_host(session):
        try:
            ack = _get_compute_host_supervisor().reload_mcp(
                str(params.get("session_id") or ""), request_id=f"reload-mcp-{rid}")
        except Exception as exc:
            return _err(rid, 5019, f"compute-host reload_mcp failed: {exc}")
        if (resp := _compute_host_ack_error(rid, ack, 5019, "compute-host reload_mcp failed")) is not None:  # ty: ignore[unresolved-reference]  # rebound from server.py
            return resp
        # The host's reply is its own reload.mcp response: an error, or the result whose note says what
        # did not connect.
        host = ack.get("response") or {}
        if isinstance(host.get("error"), dict):
            detail = host["error"].get("message") or "unknown error"
            return _err(rid, 5019, f"compute-host reload_mcp failed: {detail}")  # ty: ignore[unresolved-reference]  # rebound from server.py
        result = host.get("result") or {}
        with _session_profile_runtime_scope({"profile_home": target_home}, hydrate_secrets=False):  # ty: ignore[unresolved-reference]  # rebound from server.py
            opted_out, line = slash_confirm.mcp_reload_opt_out(consent)  # saved: the client's opted_out line
        message = "\n".join(filter(None, (result.get("message"), "" if opted_out else line)))
        return _ok(rid, {"status": "reloaded", "turn_isolation": True, "host_ack": ack,
                         **({"message": message} if message else {}),
                         **({"unavailable": result["unavailable"]} if result.get("unavailable") else {}),
                         **({"opted_out": True} if opted_out else {})})
    _mcp_agent, _mcp_lifecycle, _mcp_discovery = (
        _tools_mod("agent.tool_snapshot"), _tools_mod("tools.mcp.runtime"), _tools_mod("tools.mcp.manager"))
    from hermes_constants import hermes_home_key
    global _mcp_reload_gen, _mcp_reload_loaded_rev, _mcp_reload_loaded_scope
    req_rev = str(params.get("rev") or "")
    refresh_home = target_home or get_process_hermes_home()
    target_scope_key = hermes_home_key(refresh_home)

    def _refresh_session_agent() -> None:
        _refresh_live_sessions(refresh_home)

    def _do_full_reload() -> None:
        global _mcp_reload_gen, _mcp_reload_loaded_rev, _mcp_reload_loaded_scope
        with _session_profile_runtime_scope({"profile_home": target_home}):
            loaded = _compute_mcp_rev()
            for _ in range(_MCP_RELOAD_MAX_PASSES):
                _mcp_discovery.retry_mcp_connections_now()
                _mcp_discovery.reconcile_mcp_servers_with_config()
                if not req_rev:
                    _mcp_lifecycle.wake_disconnected_mcp_servers()
                from tools.mcp.runtime import refresh_live_mcp_server_tools  # health: allow PLC0415 -- keep mcp lazy on startup
                refresh_live_mcp_server_tools()
                _mcp_agent.reprobe_tool_availability()
                after = _compute_mcp_rev()
                if after == loaded:
                    break
                loaded = after
            else:
                # The config moved on every pass, so the servers may hold an older one than any rev read
                # here: report none, and the config watcher reloads the rev it sees next.
                loaded = ""
        _refresh_session_agent()
        _mcp_reload_loaded_rev = loaded
        _mcp_reload_loaded_scope = target_scope_key
        _mcp_reload_gen += 1

    if _mcp_reload_lock.acquire(blocking=False):
        try:
            _do_full_reload()
        finally:
            _mcp_reload_lock.release()
        with _session_profile_runtime_scope({"profile_home": target_home}):
            return _finish_reload(rid, consent, coalesced=False)
    gen_before = _mcp_reload_gen
    with _mcp_reload_lock:
        # Only the config watcher's rev requests coalesce. A rev-less one (/reload mcp, Desktop, the CLI)
        # may have been asked for after the edit the finished reload never read, and only its own pass
        # wakes disconnected servers.
        coalesced = (
            bool(req_rev)
            and req_rev == _mcp_reload_loaded_rev
            and _mcp_reload_gen > gen_before
            and _mcp_reload_loaded_scope == target_scope_key
        )
        _refresh_session_agent() if coalesced else _do_full_reload()
    with _session_profile_runtime_scope({"profile_home": target_home}):
        return _finish_reload(rid, consent, coalesced=coalesced)


# ─── Command catalog / dispatch ──────────────────────────────────────────────
def _notify_catalog_refreshed() -> None:
    """Tell connected clients to refetch ``commands.catalog`` after a background rescan changed it."""
    _broadcast_global_event("skills.changed", {})  # ty: ignore[unresolved-reference]  # rebound from server.py


@_rpc("commands.catalog", 5020)
def _(rid, params: dict) -> dict:
    """Registry-backed slash metadata, categorized, no aliases (shared builder in command_discovery). Skill
    discovery is bound to the calling session's profile and workspace (``_completion_cwd``: its record,
    else the cwd a new session would be seeded with) so project-local skills register for the repo the
    session is actually in (#114359); a session-less draft is bound to ``params['profile']`` (#124651) and
    an unknown profile is 4064 like ``complete.slash`` — never a launch-profile palette.
    Every loader (quick, plugin, skill) runs inside the scope."""
    from tui_gateway.command_discovery import command_catalog, standalone_desktop_catalog
    scope = _session_home_scope(_sessions.get(params.get("session_id", "")), cwd=_completion_cwd(params),
                                profile=params.get("profile"))
    return _ok(rid, standalone_desktop_catalog(command_catalog(
        load_cfg=_load_cfg, module_loader=_tools_mod, scope=scope, on_refresh=_notify_catalog_refreshed)))


@method("cli.exec")
def _(rid, params: dict) -> dict:
    """Run `python -m hermes_cli.main` with argv; capture stdout/stderr (non-interactive only)."""
    # Owner-only control surface (design §3/§7): a headless CLI run executes `config set`,
    # tools/vault/skills/plugins verbs as the gateway process's own OS user — a second path
    # around the D2-gated config.set / tools.configure / shell.exec surfaces. The gate sits
    # before the blocklist: that list is a UX hint, not a permission boundary. cli.exec has
    # no session and no profile scope, so the launch policy decides (the CLI run inherits
    # the launch env it executes under).
    from tui_gateway.rbac_owner_gate import OWNER_ONLY_CODE, OWNER_ONLY_MESSAGE, owner_denied
    if owner_denied():
        return _err(rid, OWNER_ONLY_CODE, OWNER_ONLY_MESSAGE)
    argv = params.get("argv", [])
    if not isinstance(argv, list) or not all(isinstance(x, str) for x in argv):
        return _err(rid, 4003, "argv must be list[str]")
    hint = _cli_exec_blocked(argv)
    if hint:
        return _ok(rid, {"blocked": True, "hint": hint, "code": -1, "output": ""})
    # Same-interpreter re-exec: ambient PYTHONPATH must survive the env factory's
    # Hermes-owned strip (no-boot-through-venv).
    _compat = _tools_mod("hermes_cli._subprocess_compat")
    return _captured_exec(
        rid, [sys.executable, "-P", "-m", "hermes_cli.main", *argv], min(int(params.get("timeout", 240)), 600),
        on_result=lambda r: _ok(rid, {
            "blocked": False, "code": r.returncode, "output": (_joined_output(r) or "(no output)")[:48_000]}),
        timeout_err=(5016, "cli.exec: timeout"), fail_code=5017,
        env=_compat.restore_ambient_pythonpath(hermes_subprocess_env(inherit_credentials=True)))


@_rpc("command.resolve", 5012)
def _(rid, params: dict) -> dict:
    r = _tools_mod("hermes_cli.commands").resolve_command(params.get("name", ""))
    if r:
        return _ok(rid, {"canonical": r.name, "description": r.describe(), "category": r.category})
    return _err(rid, 4011, f"unknown command: {params.get('name')}")


# command.dispatch stages. Each takes (rid, params, session, name, arg) and
# returns a JSON-RPC envelope, or None to fall through to the next stage.


def _dispatch_quick(rid, params, session, name, arg):
    quick = _load_cfg().get("quick_commands", {}) or {}
    qc = quick.get(_tools_mod("hermes_cli.commands").registered_command_key(quick, name))  # exact spelling first
    if qc is None:
        return None
    if qc.get("type") == "exec":
        # Owner-only control surface (design §3/§7): an exec quick command is shell execution
        # outside the D2-gated shell.exec (4005). The snippet comes from config, but running
        # it can write config/state or launch processes, so the owner definition gates it.
        from tui_gateway.rbac_owner_gate import OWNER_ONLY_CODE, OWNER_ONLY_MESSAGE, owner_denied
        if owner_denied(session):
            return _err(rid, OWNER_ONLY_CODE, OWNER_ONLY_MESSAGE)
        if refused := _tools_mod("hermes_cli.profiles_run_elsewhere").run_elsewhere_refusal():
            return _err(rid, 4018, refused)  # the backend a plugin runs elsewhere starts this profile's commands
        # Sanitized env: the TUI server process holds every API key in os.environ.
        env = _tools_mod("terminal_backends.local").build_subprocess_env()
        r = subprocess.run(qc.get("command", ""), shell=True, env=env, **_capture_run_kwargs(30))  # noqa: S604 -- quick_commands are user-authored shell snippets from config, never model input
        output = _tools_mod("agent.redaction.cut").hidden_head(
            _joined_output(r), 4000, _tools_mod("agent.redact").redact_sensitive_text)
        if r.returncode != 0:
            return _err(rid, 4018, output or f"quick command failed with exit code {r.returncode}")
        return _exec_out(rid, output)
    return _ok(rid, {"type": "alias", "target": qc.get("target", "")}) if qc.get("type") == "alias" else None


@contextlib.contextmanager
def _session_home_scope(session, cwd: str | None = None, profile: str | None = None):
    """Bind HERMES_HOME and the logical cwd to the session for the block.

    Skill/bundle/quick-command resolution is home-keyed (``skills.external_dirs``, ``skill-bundles/``,
    ``quick_commands`` all live in the profile's config/home); nothing upstream of these RPC handlers
    binds it, so an unscoped call resolves against the launch profile (#110695). Project-local skills
    are cwd-keyed (``find_project_root`` reads the session-bound cwd first): these RPCs run on the socket
    thread with no session context, where the terminal scope resolves a placeholder ``terminal.cwd`` to
    ``$HOME`` and no project skill ever registers or dispatches (#114359). ``cwd`` overrides the session
    record (a session-less catalog request binds the workspace a new session would be seeded with).
    ``profile`` scopes a session-less call (a Desktop draft names its rail-selected profile) (#124651)."""
    hc = _tools_mod("hermes_constants")
    rc = _tools_mod("agent.runtime_cwd")
    profile_home = session.get("profile_home") if session else None
    if not session and profile:
        profile_home = str(_profile_home(profile) or "") or None
    cwd = cwd or (str(session.get("cwd") or "") if session else "")
    token = hc.set_hermes_home_override(profile_home) if profile_home else None
    cwd_token = rc.set_session_cwd(cwd) if cwd else None
    try:
        yield
    finally:
        if cwd_token is not None:
            rc.reset_session_cwd(cwd_token)
        if token is not None:
            hc.reset_hermes_home_override(token)


def _profile_skill_command(session: dict, base: str) -> bool | None:
    """True when ``/base`` is a skill of the session profile.

    False when the scan succeeded and it is not. None when the scan raised —
    callers must not treat that as "not a skill". Fail-open sends the command to
    the slash worker, which ok-replies the loading banner and drops the prompt.
    """
    try:
        with _session_home_scope(session):
            return f"/{base}" in _tools_mod("agent.skill_commands").get_interactive_skill_commands()
    except Exception:
        return None


_SKILL_WORKER_REFUSED = "skill command refused before process: /"


def _skill_dispatch_or_refuse(rid, sid, base, arg):
    """Return command.dispatch's directive, or a hard error. Never an ok banner."""
    dispatched = _methods["command.dispatch"](rid, {"name": base, "arg": arg, "session_id": sid})
    if "error" in dispatched or (dispatched.get("result") or {}).get("type"):
        return dispatched
    return _err(rid, 4018, f"skill command: use command.dispatch for /{base}")


def _worker_refused_skill(exc: BaseException) -> bool:
    return _SKILL_WORKER_REFUSED in str(exc)


def _is_registry_command(base: str) -> bool:
    """True when ``base`` is a built-in the slash worker may still run.

    Skill auto-registration skips names that collide with the registry, so a
    built-in cannot be the skill whose prompt the worker would drop.
    """
    try:
        return _tools_mod("hermes_cli.commands").resolve_command(base) is not None
    except Exception:
        return False


def _dispatch_plugin(rid, params, session, name, arg):
    with contextlib.suppress(Exception):
        if (output := _dispatch_plugin_in_profile_scope(
                name, arg, session, params.get("session_id", ""), _str_arg(params, "profile") or None)) is not None:
            return _ok(rid, {"type": "plugin", "output": output})
    return None


def _bundle_key_for(name: str):
    """Skill-bundle key for ``name`` when it is NOT a registry command; None otherwise / on failure."""
    try:
        if _tools_mod("hermes_cli.commands").resolve_command(name) is None:
            return _tools_mod("agent.skill_bundles").resolve_bundle_command_key(name)
        return None
    except Exception:
        return None


def _dispatch_bundle(rid, params, session, name, arg):
    bundle_key = _bundle_key_for(name)
    if bundle_key is None:
        return None
    bundles = _tools_mod("agent.skill_bundles")
    try:
        bundle_result = bundles.build_bundle_invocation_message(
            bundle_key, arg, task_id=session.get("session_key", "") if session else "",
            platform=_resolve_session_platform())
    except Exception as exc:
        return _err(rid, 4018, f"bundle dispatch failed: {exc}")
    if not bundle_result:
        return _err(rid, 4018, f"failed to load bundle: {bundle_key}")
    msg, loaded_names, missing = bundle_result
    bundle_name = bundles.get_skill_bundles().get(bundle_key, {}).get("name", bundle_key.lstrip("/"))
    notice = f"⚡ Loading bundle: {bundle_name} ({len(loaded_names)} skills)"
    notice += f"\nSkipped missing skills: {', '.join(missing)}" if missing else ""
    # UIs render `display`, never `message`: the expanded body is model-facing scaffolding.
    return _ok(rid, {"type": "send", "message": msg, "notice": notice, "display": _skill_scaffold_projection(msg)})


def _dispatch_skill(rid, params, session, name, arg):
    with contextlib.suppress(Exception):
        sc = _tools_mod("agent.skill_commands")
        cmds, key = sc.get_interactive_skill_commands(), f"/{name}".lower()
        if key in cmds:
            # Stacked leading /skill tokens (up to 5, cli.py + gateway parity, #74705): the
            # first token matched above; consume any further leading skill tokens from `arg`,
            # then build one invocation that loads every skill over the remaining instruction.
            extra_keys, user_instruction = sc.split_stacked_skill_commands(arg, interactive=True)
            if extra_keys:
                stacked = sc.build_stacked_skill_invocation_message(
                    [key, *extra_keys], user_instruction,
                    task_id=session.get("session_key", "") if session else "")
                if stacked:
                    msg, loaded_names, missing = stacked
                    notice = f"⚡ Loading {len(loaded_names)} stacked skills: {', '.join(loaded_names)}"
                    if missing:
                        notice += f"\nSkipped missing skills: {', '.join(missing)}"
                    return _ok(rid, {
                        "type": "skill", "message": msg, "name": cmds[key].get("name", name),
                        "notice": notice, "display": _skill_scaffold_projection(msg)})
            msg = sc.build_skill_invocation_message(
                key, user_instruction,
                task_id=session.get("session_key", "") if session else "")
            if msg:  # UIs render `display`, never `message`.
                return _ok(rid, {
                    "type": "skill", "message": msg, "name": cmds[key].get("name", name),
                    "display": _skill_scaffold_projection(msg)})
        if notice := sc.revoked_command_notice(name):
            return _err(rid, 5031, notice)  # ty: ignore[unresolved-reference]  # rebound from server.py
    return None


# Built-ins that queue onto _pending_input in the CLI; the TUI slash worker has no
# reader for that queue, so they are handled here and return a structured payload.


def _cmd_queue(rid, params, session, name, arg):
    return _ok(rid, {"type": "send", "message": arg}) if arg else _err(rid, 4004, "usage: /queue <prompt>")


def _prompt_builtin(module: str, fn: str, kw: str = ""):
    """/learn, /plan, /init: submit ``module.fn(arg)`` as a normal turn (the live agent does the work)."""

    def cmd(rid, params, session, name, arg):
        build = getattr(_tools_mod(module), fn)
        msg = build(**{kw: arg}) if kw else build(arg)
        return _ok(rid, {"type": "send", "message": msg, "display": _skill_scaffold_projection(msg)})  # ty: ignore[unresolved-reference]  # rebound from server.py
    return cmd


_cmd_learn = _prompt_builtin("agent.learn_prompt", "build_learn_prompt")
_cmd_plan = _prompt_builtin("agent.plan_prompt", "build_plan_prompt")


def _cmd_init(rid, params, session, name, arg):
    """/init: build the AGENTS.md prompt against the SESSION's active directory, then submit it
    as a normal turn (the live agent does the scan and the write). The desktop app launches the
    backend from the home directory, so a process-cwd fallback scans and updates the HOME's
    AGENTS.md instead of the workspace attached to the session."""
    from hermes_cli.init_command import build_init_prompt_for_cwd
    from tools.terminal_tool import get_session_cwd

    skey = session.get("session_key") if session else None
    cwd = None
    with contextlib.suppress(Exception):  # no record → the builder's ladder decides
        cwd = get_session_cwd(skey) if skey else None
    if not (cwd and os.path.isdir(cwd)):  # a deleted project/removed worktree must not win
        cwd = _session_cwd(session) if session else None
    msg = build_init_prompt_for_cwd(extra=arg, cwd=cwd, session_key=skey)
    return _ok(rid, {"type": "send", "message": msg, "display": _skill_scaffold_projection(msg)})  # ty: ignore[unresolved-reference]  # rebound from server.py


def _cmd_moa(rid, params, session, name, arg):
    # One prompt through the default MoA preset, then restore the prior model (whole-session
    # switching goes through the model picker).
    try:
        moa = _tools_mod("hermes_cli.moa_config")
        if not arg:
            return _err(rid, 4004, moa.moa_usage())
        if not session:
            return _err(rid, 4001, "no active session")
        preset = moa.normalize_moa_config(_load_cfg().get("moa") or {})["default_preset"]
        # Record the live identity for post-turn restore, then swap the agent's client in
        # place: session["model_override"] alone never switches an already-built agent.
        agent = session.get("agent")
        # See #53444.
        session["moa_one_shot_restore"] = {
            "override": session.get("model_override"), "model": getattr(agent, "model", None),
            "provider": getattr(agent, "provider", None)}
        if agent is not None:
            try:  # persist_override=False: turn-scoped, never persist the MoA provider to config.yaml
                _apply_model_switch(
                    params.get("session_id", ""), session, f"{preset} --provider moa",
                    confirm_expensive_model=False, pin_session_override=True, persist_override=False,
                    count_switch=False)
            except Exception:
                session.pop("moa_one_shot_restore", None)
                raise
        else:  # lazy/fresh session: the override is consumed by the first build
            session["model_override"] = {
                "provider": "moa", "model": preset, "base_url": "moa://local",
                "api_key": "moa-virtual-provider", "api_mode": "chat_completions"}
        notice = f"MoA one-shot queued with preset {preset}; previous model will be restored after this turn."
        return _ok(rid, {"type": "send", "notice": notice, "message": arg})
    except SessionNotOwned as exc:
        return _session_not_owned_err(rid, exc)
    except Exception as exc:
        return _err(rid, 5030, f"moa unavailable: {exc}")


def _cmd_focus(rid, params, session, name, arg):
    # Display-only; routed through the config.set branch Ink uses so both surfaces share one state machine.
    fv = _tools_mod("hermes_cli.focus_view")
    display = _load_cfg().get("display")
    display = display if isinstance(display, dict) else {}
    action, target = fv.resolve_focus_arg(arg, cur := bool(display.get("focus_view", False)))
    if action == "usage":
        return _err(rid, 4004, "usage: /verbose focus [on|off|status]")
    if action == "status":
        saved = display.get("focus_saved_tool_progress") or _load_tool_progress_mode()
        return _exec_out(rid, fv.format_focus_status(cur, saved))
    res = _methods["config.set"](
        rid, {"key": "focus", "value": "on" if target else "off", "session_id": params.get("session_id", "")})
    if "error" in res:
        return res
    tool_progress = (res.get("result") or {}).get("tool_progress") or "all"
    return _exec_out(rid, fv.format_focus_toggle_message(bool(target), tool_progress))


def _cmd_retry(rid, params, session, name, arg):
    if not session:
        return _err(rid, 4001, "no active session to retry")
    if busy := _busy_error(rid, session, "retry"):
        return busy
    cc = _tools_mod("session_rules.turns")
    with session["history_lock"]:
        if busy := _busy_error(rid, session, "retry"):
            return busy
        if session.get("attached_images") or session.get("attached_media"):
            return _err(rid, 4018, "retry cannot safely reconstruct or combine attached media")
        history, user_indices, err = _rewind_prelude(rid, session, "retry", "no previous user message to retry")
        if err:
            return err
        _prefix, live_view = cc.history_before_user_originated_turn(history, user_indices[-1])
        try:
            content = cc.retryable_user_text(live_view.get("content"))
        except ValueError as exc:
            return _err(rid, 4018, str(exc))
        rewound, err = _rewind_or_err(
            rid, session, len(user_indices) - 1, (4018, ""), "retry: failed to persist history: ", require_retryable=True)
        if err:
            return err
        content = cc.retryable_user_text(rewound[1].get("content"))
    _tui_model_friction("retry", session)
    return _ok(rid, {"type": "send", "message": content})


def _cmd_steer(rid, params, session, name, arg):
    if not arg:
        return _err(rid, 4004, "usage: /steer <prompt>")
    shown = f"{arg[:80]}{'...' if len(arg) > 80 else ''}"
    # An idle agent still accepts steer(), but nothing drains it until the NEXT turn's pre-API
    # drain, which splices it after whatever tool row is newest (#64578). Idle → a normal message.
    if not (session and session.get("running")):
        return _ok(rid, {"type": "send", "message": arg, "notice": f"No agent running; sent as next turn: {shown}"})
    agent = session.get("agent")
    if agent and hasattr(agent, "steer"):
        with contextlib.suppress(Exception):
            if agent.steer(arg):
                return _exec_out(rid, f"⏩ Steer queued — arrives after the next tool call: {shown}")
    return _ok(rid, {"type": "send", "message": arg})  # turn still building / steer refused: next-turn message


def _cmd_goal(rid, params, session, name, arg):
    with _session_profile_runtime_scope(session or {}):
        sid_key, goals, err = _session_key_or_err(rid, session, "hermes_cli.goals", "goals")
        if err:
            return err
        try:
            max_turns = int((_load_cfg().get("goals") or {}).get("max_turns", DEFAULT_MAX_TURNS) or DEFAULT_MAX_TURNS)
        except Exception:
            max_turns = DEFAULT_MAX_TURNS
        mgr = goals.GoalManager(session_id=sid_key, default_max_turns=max_turns)
        from hermes_cli.goal_command import dispatch_goal_command
        result = dispatch_goal_command(
            mgr, arg, authorize_gate=lambda: None,
            last_user_message=goals.last_user_message_from_db(sid_key),
        )
        if result.error:
            return _err(rid, 4004, result.output)
        if not result.prompt:
            return _exec_out(rid, result.output)
        payload = {"type": "send", "notice": result.output, "message": result.prompt}
        if not result.kickoff:
            from hermes_cli.goal_command import resume_token
            payload["goal_resume"] = resume_token(mgr.state, result.prompt)
            payload["notice"] += "\nContinuing now — taking the next step."
            payload["display"] = f"/goal {arg.strip() or 'resume'}"
        return _ok(rid, payload)


def _cmd_loop(rid, params, session, name, arg):
    sid_key, loops, err = _session_key_or_err(rid, session, "hermes_cli.loops", "loops")
    if err:
        return err
    from hermes_cli.heartbeat import HeartbeatManager  # /loop's controls also reach the session's /heartbeat
    result = loops.dispatch_loop_command(loops.LoopManager(session_id=sid_key), arg,
                                         heartbeat=HeartbeatManager(session_id=sid_key))
    output = result.get("output") or ""
    if result.get("created"):
        with contextlib.suppress(Exception):
            if loops.goal_blocks_loop_tick(sid_key):
                output += ("\nNote: an active /goal is driving this session — loop "
                           "wakeups defer until the goal finishes, pauses, or parks.")
    return _exec_out(rid, output)


def _cmd_undo(rid, params, session, name, arg):
    if not session:
        # /undo [N]: back up N user turns (default 1), soft-delete the truncated rows on disk, and prefill
        # the composer with the text of the user message we backed up to so it can be edited and
        # resubmitted. N=1 is the Claude-Code-style single-step undo; /undo 3 backs up three user turns at
        # once. See issue #21910.
        return _err(rid, 4001, "no active session to undo")
    if busy := _busy_error(rid, session, "undo"):
        return busy
    if not (session_key := session.get("session_key", "")):
        return _err(rid, 4001, "no session key for undo")
    arg_str = (arg or "").strip()
    try:
        n = max(int(arg_str.split()[0]), 1) if arg_str else 1
    except (ValueError, IndexError):
        return _err(rid, 4004, f"undo: invalid count {arg_str!r} — use /undo or /undo N")
    with session["history_lock"]:
        _history, user_indices, err = _rewind_prelude(rid, session, "undo", "no user messages to undo")
        if err:
            return err
        turns_undone = min(n, len(user_indices))
        rewound, err = _rewind_or_err(rid, session, len(user_indices) - turns_undone, (4004, "undo: "), "undo: ")
        if err:
            return err
        active, live_view, rewound_count = rewound
        target_text = _tools_mod("session_rules.turns").flatten_message_text(live_view.get("content"))
    # Notify memory providers (same hook /branch fires) with rewound=True so cached per-turn state invalidates.
    agent = session.get("agent")
    if agent is not None:
        # See #6672 + #21910.
        mm = getattr(agent, "_memory_manager", None)
        for step in (
            lambda: mm is not None and mm.on_session_switch(
                session_key, parent_session_id="", reset=False, rewound=True),
            lambda: hasattr(agent, "_invalidate_system_prompt") and agent._invalidate_system_prompt(),
            lambda: hasattr(agent, "_last_flushed_db_idx") and setattr(agent, "_last_flushed_db_idx", len(active)),
        ):
            # The session's profile scope: a multiplexed manager refuses a hook naming no profile (#140058).
            with contextlib.suppress(Exception), _session_profile_runtime_scope(session):
                step()
    _tui_model_friction("undo", session, turns_undone)
    turn_word = "turn" if turns_undone == 1 else "turns"
    notice = f"↶ Undid {turns_undone} {turn_word} ({rewound_count} message(s)). Edit and resubmit, or send a new message."
    if hint := _tools_mod("tui_gateway.checkpoints").undo_rollback_hint_for(session, live_view, active):
        notice += "\n" + hint["text"]
    return _ok(rid, {"type": "prefill", "message": target_text, "notice": notice})


def _is_snapshot_restore(arg: str) -> bool:
    """``/backup snapshot restore|rewind ...``: the args after ``/backup``."""
    words = arg.lower().split(maxsplit=2) if arg else []
    return len(words) > 1 and words[0] == "snapshot" and words[1] in {"restore", "rewind"}


def _cmd_snapshot(rid, params, session, name, arg):
    if not _is_snapshot_restore(arg):
        return None
    return _exec_out(
        rid, "/backup snapshot restore is blocked in the TUI because it changes config/state on disk "
        "while the live agent has cached settings. Run it in the classic CLI, then restart the TUI.")


def _cmd_compress(rid, params, session, name, arg):
    if not session:
        return _err(rid, 4001, "no active session to compress")
    if busy := _busy_error(rid, session, "compress"):
        return busy
    sid = params.get("session_id", "")
    if _session_uses_compute_host(session):
        status, text = _compute_host_slash(sid, session, "compress", f"/{name}" + (f" {arg}" if arg else ""))
        if status in {"failed", "rejected"}:
            return _err(rid, 5019 if status == "failed" else 4009, text)
        if status == "pending":
            return _ok(rid, {"type": "exec", "status": "pending", "output": text})
        return _exec_out(rid, text)
    try:
        output = _compress_live_with_feedback(sid, session, session["agent"], arg, snapshot_kwargs=True)
        return _exec_out(rid, output)
    except CompressionBusy as exc:  # a turn won the race after the unlocked pre-check above
        return _err(rid, 4009, str(exc))
    except SessionNotOwned as exc:
        return _session_not_owned_err(rid, exc)
    except Exception as exc:
        _tools_mod("agent.compaction.conversation_compression").finalize_context_engine_compression_notification(
            session["agent"], committed=False)
        return _err(rid, 5009, f"compress failed: {exc}")


# ─── /memory + /skills write-approval review ─────────────────────────────────
# The review surface (pending / approve / reject / diff / approval) is owned by the shared handler
# hermes_cli/write_approval_commands.handle_pending_subcommand, which the classic CLI and the
# messaging gateway already reach. Desktop/TUI clients normally get it through slash.exec ->
# _SlashWorker (a private HermesCLI), but command.dispatch is their FALLBACK stage — with no
# route here, a failed worker turned every /memory into the routing refusal "not a quick/
# plugin/bundle/skill command: memory", so staged writes had no review path at all.
#
# The store must resolve under the SAME home as the command, which is why these run inside the
# dispatcher's `_session_home_scope(session)` block: `load_on_disk_store()` reads the profile's
# MEMORY.md/USER.md and its memory char limits (see the scope note on `_session_home_scope`,
# #110695).
_MEMORY_USAGE = ("Unknown /memory subcommand. "
                 "Use: pending, approve <id>, reject <id>, approval <on|off>.")
_SKILLS_USAGE = ("Unknown /skills subcommand here. "
                 "Use: pending, approve <id>, reject <id>, diff <id>, approval <on|off>. "
                 "(Search/install/browse are terminal-side.)")


def _pending_subcommand_store(session):
    """Memory store for the session's own profile: the live agent's store when there is one, else a
    freshly loaded on-disk store — mirroring cli.py's /memory handler and the gateway's (Desktop/TUI
    sessions have no long-lived agent store). ``None`` when even that fails, which the shared handler
    reports as "memory store unavailable" instead of claiming the write was applied."""
    if session:
        with contextlib.suppress(Exception):
            store = getattr(session.get("agent"), "_memory_store", None)
            if store is not None:
                return store
    with contextlib.suppress(Exception):
        return _tools_mod("tools.memory_tool").load_on_disk_store()
    return None


def _write_approval_mode_setter(subsystem: str):
    """Persist ``<subsystem>.write_approval`` into the SESSION's profile config (this runs inside
    ``_session_home_scope``, so ``_write_config_key`` writes the right profile's config.yaml)."""
    return lambda enabled: _write_config_key(f"{subsystem}.write_approval", bool(enabled))


def _run_pending_review(rid, subsystem: str, arg: str, session, *, unknown: str):
    from hermes_cli.write_approval_commands import handle_pending_subcommand
    from approval import write_approval as wa
    out = handle_pending_subcommand(
        subsystem, (arg or "").split(),
        memory_store=_pending_subcommand_store(session) if subsystem == wa.MEMORY else None,
        set_mode_fn=_write_approval_mode_setter(subsystem))
    return _exec_out(rid, out if out is not None else unknown)


def _cmd_memory(rid, params, session, name, arg):
    """/memory — review staged memory writes, approve/reject them, toggle the gate."""
    return _run_pending_review(rid, "memory", arg, session, unknown=_MEMORY_USAGE)


def _cmd_skills(rid, params, session, name, arg):
    """/skills write-approval subcommands only; the hub subcommands stay with the slash worker.

    Returns None (falls through to the routing refusal, unchanged behaviour) for anything outside
    the review surface — ``search``/``install``/``browse``/``inspect`` are the CLI skills hub's,
    never a staged-write review. The allowlist mirrors the registry-declared review slice
    (``CommandDef("skills", desktop_subcommands=...)`` in hermes_cli/commands.py)."""
    sub = (arg or "").split()
    commands = _tools_mod("hermes_cli.commands")
    allowed = getattr(commands.resolve_command("skills"), "desktop_subcommands", None) or ()
    if not sub or sub[0].lower() not in allowed:
        return None
    from approval import write_approval as wa
    # The gate being off must not strand writes that are already staged (gateway parity): still
    # answer when a pile exists, and point at the toggle when there is nothing to review.
    if (sub[0].lower() not in {"approval", "mode"} and not wa.write_approval_enabled(wa.SKILLS)
            and wa.pending_count(wa.SKILLS) == 0):
        return _exec_out(rid, "Skill write approval is off (skills.write_approval). "
                              "Enable it with /skills approval on, then review staged writes "
                              "with /skills pending.")
    return _run_pending_review(rid, "skills", arg, session, unknown=_SKILLS_USAGE)


_SLASH_BUILTINS = {
    "queue": _cmd_queue, "q": _cmd_queue, "learn": _cmd_learn, "plan": _cmd_plan, "init": _cmd_init,
    "moa": _cmd_moa, "focus": _cmd_focus, "retry": _cmd_retry, "steer": _cmd_steer, "goal": _cmd_goal,
    "loop": _cmd_loop, "undo": _cmd_undo, "backup": _cmd_snapshot,
    "compress": _cmd_compress, "compact": _cmd_compress,
    "memory": _cmd_memory, "skills": _cmd_skills}

@method("command.dispatch")
def _(rid, params: dict) -> dict:
    name, arg = _resolve_name(params.get("name", "").lstrip("/")), params.get("arg", "")
    if retired := _tools_mod("hermes_cli.commands").retired_command_notice(name):
        return _exec_out(rid, retired)  # renamed: runs nothing, not even a same-named quick command
    session = _sessions.get(params.get("session_id", ""))

    # Stage order is load-bearing: quick > plugin > bundle > skill > built-in. One home binding
    # around the whole loop: the routing guard (``_profile_skill_command``) and the stages
    # must resolve against the SAME profile or a secondary-only skill is routed here and then
    # not found (#110695).
    stages = (_dispatch_quick, _dispatch_plugin, _dispatch_bundle, _dispatch_skill, _SLASH_BUILTINS.get(name))
    with _session_home_scope(session, profile=_str_arg(params, "profile") or None):
        for stage in filter(None, stages):
            res = stage(rid, params, session, name, arg)
            if res is not None:
                if name in _SESSION_CONTROL_SLASHES and "error" not in res:
                    _publish_session_control_snapshot(params.get("session_id", ""), session)
                return res
    return _err(rid, 4018, f"not a quick/plugin/bundle/skill command: {name}")


def _slash_worker_for(rid, sid: str, session: dict):
    """(worker, None) — the session's slash worker, spawned on first use — or (None, 5030 error)."""
    if worker := session.get("slash_worker"):
        return worker, None
    # slash.exec runs on the RPC pool: two concurrent commands could both see slash_worker=None
    # and each fork a full MCP-fleet worker (the loser leaks). Serialize first-use spawn.
    with _sessions_lock:
        spawn_lock = session.setdefault("_slash_spawn_lock", threading.Lock())
    with spawn_lock:
        if worker := session.get("slash_worker"):
            return worker, None
        agent = session.get("agent")
        try:
            worker = _SlashWorker(
                session["session_key"], getattr(agent, "model", _resolve_model()),
                profile_home=session.get("profile_home"), provider=getattr(agent, "provider", None) or None,
                base_url=getattr(agent, "base_url", None) or None)
            _attach_worker(sid, session, worker)
        except Exception as e:
            logger.warning("slash worker start failed for %s", sid, exc_info=True)
            return None, _err(rid, 5030, f"slash worker start failed: {e}")
    return worker, None


def _cmd_exec_session(params, rid):
    # Only the shared owner runs a command's agent with explicit files.
    if params.get("attachments") is not None:
        return None, _err(rid, 4000, "slash.exec attachments are not supported by this backend")  # ty: ignore[unresolved-reference]  # method_ctx binds server globals
    return _sess_nowait(params, rid)  # ty: ignore[unresolved-reference]  # method_ctx binds server globals


_STATUS_READ_WORDS = frozenset({"status", "show", "?"})
_REASONING_SAVE_TOGGLES = frozenset({"show", "hide", "on", "off", "full", "all", "clamp", "collapse", "short"})
_CONFIG_TOGGLE_TARGETS = frozenset({"on", "enable", "enabled", "true", "yes", "1",
                                    "off", "disable", "disabled", "false", "no", "0", "toggle"})
_PET_READ_SUBS = frozenset({"list", "gallery", "browse", "all"})
# ``/memory|/skills approval <on|off>`` (``mode`` is the back-compat alias) persist
# ``<subsystem>.write_approval`` — the config key the D2-gated ``config.set`` owns.
_WRITE_APPROVAL_WORDS = frozenset({"approval", "mode"})
# ``/skills <action>`` hub actions that write the profile's skills tree (the D2-gated
# ``skills.manage`` class: install/update/uninstall/reset, snapshot import/export, publish).
_SKILLS_HUB_WRITES = frozenset({"install", "update", "uninstall", "reset", "publish", "snapshot"})
_TOOLS_CONFIG_WRITES = frozenset({"disable", "enable"})  # tools.configure class


def _worker_lane_config_write(base: str, arg: str) -> bool:
    """Whether the slash worker's run of ``/base <arg>`` persists profile config or session state.

    The worker is a full HermesCLI: several of its command handlers persist from the worker
    process — ``/personality X`` (display.personality), ``/model --global`` (the model route),
    ``/model --runtime`` (model.openai_runtime + the ~/.codex migration), ``/model X --reasoning
    persistent`` (agent.reasoning_effort) and the display/behavior toggles below — exactly the
    writes the D2-gated ``config.set`` owns. ``/tools disable|enable`` writes the platform
    toolset pin (``tools.configure``), ``/skills`` hub writes (incl. ``tap add|remove`` ->
    ``skills/.hub/taps.json``), ``/plugins update`` and ``/login`` (auth store + model-route
    settle -> ``model.default``/``model.base_url``) change the profile's capabilities or route
    (``skills.manage`` / ``plugins.manage``), ``/memory|/skills approval`` flips a
    write-approval gate, ``/mcp`` is the add/remove manager and ``/reload mcp`` is the gated
    ``reload.mcp``. ``/yolo`` persists the session row's approval bypass
    (``model_config.yolo_mode``), which re-arms on every resume. Read-only and explicitly
    session-scoped forms stay open.
    Fail closed: an unreadable persistence decision counts as a write."""
    if base == "login":
        return True  # signs in (auth store) and settles the model route into config: no read form
    if base == "personality" and arg.strip():
        return True
    if base == "yolo":
        return True  # every form mutates the session row's approval bypass; there is no read form
    if base == "skin":
        return bool(arg.strip())  # bare /skin only lists
    if base == "verbose":
        return _worker_lane_verbose_focus_write(arg)
    if base == "model":
        if not arg.strip():
            return False
        from hermes_cli.codex_runtime_switch import runtime_flag_args
        if runtime_flag_args(arg) is not None:
            return True
        from hermes_cli.model_switch import parse_model_switch_args, resolve_persist_behavior
        parsed = parse_model_switch_args(arg)
        if getattr(parsed, "errors", ()):
            return False  # malformed flags never reach the worker's switch either
        if parsed.is_global or (parsed.reasoning_effort or "").strip().lower() == "persistent":
            return True
        try:
            return bool(resolve_persist_behavior(
                parsed.is_global, parsed.is_session, is_once=parsed.is_once,
                explicit_provider=parsed.explicit_provider))
        except Exception:
            return True
    # ``/statusbar battery|indicator`` persists display.battery / display.tui_status_indicator;
    # the bare /statusbar toggle is an in-memory bar visibility flip only. (The retired
    # /battery//indicator spellings never reach the worker: slash.exec answers the rename notice.)
    if base in {"statusbar", "sb"}:
        sub, _, rest = arg.strip().partition(" ")
        if sub not in {"battery", "indicator"}:
            return False  # unknown sub / bare: usage line or the in-memory toggle
        return rest.strip().lower() not in _STATUS_READ_WORDS if rest.strip() else True
    if base == "reasoning":
        word = arg.strip().split(maxsplit=1)[0].lower() if arg.strip() else ""
        if word in _REASONING_SAVE_TOGGLES:
            return True  # the display toggles save unconditionally
        return "--global" in arg.lower()  # a bare level is session-scoped; bare /reasoning only reads
    if base == "fast":
        return "--global" in arg.lower()  # session-scoped tiers and bare/status stay session-only
    if base == "wake":
        word = arg.strip().lower()
        return word in _CONFIG_TOGGLE_TARGETS or not word  # bare /wake toggles and persists
    if base == "pet":
        return arg.strip().lower() not in _PET_READ_SUBS  # list/gallery/browse/all only read
    if base == "busy":
        return arg.strip().lower() in {"queue", "steer", "interrupt"}  # the modes persist display.busy_input_mode
    if base in {"timestamps", "footer"}:
        word = arg.strip().lower()
        return word in _CONFIG_TOGGLE_TARGETS or not word
    if base == "autoprune":
        # on|off|later|snooze decide; bare and ``status`` only read.
        return arg.strip().lower() in _CONFIG_TOGGLE_TARGETS | {"later", "snooze"}
    # The shared write-approval gate: ``/memory approval|mode <on|off>`` (``/skills`` in the
    # branch below keeps its hub actions) writes ``memory.write_approval`` via ``save_config_value``.
    if base == "memory":
        parts = arg.strip().split()
        return len(parts) >= 2 and parts[0].lower() in _WRITE_APPROVAL_WORDS
    if base == "skills":
        parts = arg.strip().split()
        if not parts:
            return False  # bare /skills prints the hub help
        head = parts[0].lower()
        if head in _WRITE_APPROVAL_WORDS:
            return len(parts) >= 2  # the gate toggle; a bare ``/skills approval`` prints the state
        if head == "tap":
            # ``/skills tap add|remove`` writes skills/.hub/taps.json (TapsManager); bare
            # ``/skills tap`` and ``tap list`` only read the taps.
            return len(parts) >= 2 and parts[1].lower() != "list"
        return head in _SKILLS_HUB_WRITES
    if base == "tools":
        # ``/tools disable|enable <name...>`` writes the platform toolset pin and resets the
        # session (the gated ``tools.configure`` write); bare/list only render.
        parts = arg.strip().split()
        return len(parts) >= 2 and parts[0].lower() in _TOOLS_CONFIG_WRITES
    if base == "plugins":
        # ``/plugins update`` installs plugin updates and ``/plugins auto-update on|off`` writes
        # the auto-update config (the gated ``plugins.manage`` class); bare / list only render.
        parts = arg.strip().split()
        if not parts:
            return False
        head = parts[0].lower()
        if head == "update":
            return len(parts) == 1  # a named update is a usage line in the worker
        return head == "auto-update" and len(parts) >= 2 and parts[1].lower() in {"on", "off"}
    if base == "mcp":
        return True  # the bare command opens the add/remove manager: no read-only invocation
    # ``/reload mcp`` never reaches the worker: the live route answers it through the gated
    # ``reload.mcp`` RPC (methods_slash._format_live_reload_output); bare ``/reload`` and
    # ``/reload skills`` only reload .env / rescan skills in the worker process (no write).
    return False


def _worker_lane_verbose_focus_write(arg: str) -> bool:
    """/verbose: the registry's own /focus parse decides (single owner, no drift).

    A ``set`` form (bare = toggle, on/off words) writes ``display.focus_view`` unless the
    worker happens to be idempotent — fail closed on that unknown. ``status`` and an
    unknown word print without writing. A bare ``/verbose`` cycles and takes the focus key
    back when focus view was on, so it counts as a write too."""
    if not arg.strip():
        return True  # the cycle conditionally rewrites the focus key
    word, _, rest = arg.strip().partition(" ")
    if word.lower() == "focus":
        from hermes_cli.focus_view import resolve_focus_arg
        return resolve_focus_arg(rest, False)[0] == "set"
    return word.lower() in {"off", "new", "all", "verbose"}


@method("slash.exec")
def _(rid, params: dict) -> dict:
    session, err = _cmd_exec_session(params, rid)
    if err:
        return err
    cmd = params.get("command", "").strip()
    if not cmd:
        return _err(rid, 4004, "empty command")
    # Skill/bundle and _PENDING_INPUT_COMMANDS must NOT reach the slash worker. Plugin
    # commands also bypass it but return normal slash.exec output (TUI keeps the pager path).
    parts = cmd.lstrip("/").split(maxsplit=1)
    base = (parts[0] if parts else "").lower()
    arg = parts[1] if len(parts) > 1 else ""
    sid = params.get("session_id", "")
    if retired := _tools_mod("hermes_cli.commands").retired_command_notice(base):
        return _ok(rid, {"output": retired})  # renamed: runs nothing, no slash worker
    # Owner-only control surface (design §3/§7), live half: the live route answers /reasoning
    # and /yolo in-process (they change the LIVE agent through the gated config.set writer),
    # so the worker lane's gate below would never see them and a member's run would only see
    # config.set's refusal echoed as ordinary output text. The same classifier decides what
    # is a write; benign and read-only live commands stay open.
    if live_slash_command(base) and _worker_lane_config_write(base, arg):
        from tui_gateway.rbac_owner_gate import OWNER_ONLY_CODE, OWNER_ONLY_MESSAGE, owner_denied
        if owner_denied(session, profile_home=(session or {}).get("profile_home")):
            return _err(rid, OWNER_ONLY_CODE, OWNER_ONLY_MESSAGE)
    live_output = _live_slash_command_output(sid, session, base, arg)
    if live_output is not None:
        return _ok(rid, {"output": live_output or "(no output)"})
    if base in _WORKER_BLOCKED_COMMANDS and _is_snapshot_restore(arg):
        return _err(rid, 4018, "snapshot restore mutates live config/state; use command.dispatch for /backup snapshot restore")
    # Pending-input built-ins route straight to command.dispatch (some clients fail the
    # error-then-retry fallback); bundles go the same way under their resolved key.
    with _session_home_scope(session):  # a secondary-only bundle must route too (#110695)
        target = base if base in _PENDING_INPUT_COMMANDS else _bundle_key_for(base)
    if target is not None:
        return _methods["command.dispatch"](rid, {"name": target.lstrip("/"), "arg": arg, "session_id": sid})
    # Recognized skills keep the 4018 gate so clients command.dispatch. A scan
    # exception must not fail open into the worker: return the dispatch payload
    # (or a hard error) here, or the loading banner swallows the prompt.
    skill_hit = _profile_skill_command(session, base)
    if skill_hit is True:
        return _err(rid, 4018, f"skill command: use command.dispatch for /{base}")
    if skill_hit is None:
        dispatched = _skill_dispatch_or_refuse(rid, sid, base, arg)
        # A built-in cannot collide with a skill slug, so the worker may still
        # run it. Anything else might be the skill the scan failed to see.
        if (dispatched.get("result") or {}).get("type") or not _is_registry_command(base):
            return dispatched
    if base:
        try:
            plugin_output = _dispatch_plugin_in_profile_scope(base, arg, session, params.get("session_id", ""))
            if plugin_output is not None:
                return _ok(rid, {"output": plugin_output or "(no output)"})
        except Exception as e:
            return _ok(rid, {"output": f"Plugin command error: {e}"})
    # Owner-only control surface (design §3/§7): the worker is a full CLI subprocess whose
    # /personality, /model, /yolo and the display/behavior toggles (see the classifier)
    # persist profile config or the session's approval bypass straight from the worker
    # process — the same writes the D2-gated config.set / approvals gates own.
    # Gate at the one worker entry, BEFORE the subprocess starts (the live mirror below runs
    # after the worker has already written). Benign and read-only commands stay open. The policy
    # consulted is the SESSION's profile (its ``profile_home``), never the launch profile: a
    # multiplex host runs sessions of several profiles through this one handler.
    from tui_gateway.rbac_owner_gate import OWNER_ONLY_CODE, OWNER_ONLY_MESSAGE, owner_denied
    if _worker_lane_config_write(base, arg) and owner_denied(
            session, profile_home=(session or {}).get("profile_home")):
        return _err(rid, OWNER_ONLY_CODE, OWNER_ONLY_MESSAGE)
    worker, err = _slash_worker_for(rid, sid, session)
    if err:
        return err
    # A transcript-writing slash (/model X, /compress) claims the chat BEFORE the worker runs: the worker's CLI
    # writes the session row first, and the live mirror's gate would refuse only after that.
    from hermes_cli.codex_runtime_switch import runtime_flag_args  # `/model --runtime` only writes config
    writes = base in {"compress", "compact"} or (base == "model" and bool(arg.strip()) and runtime_flag_args(arg) is None)
    try:
        with _transcript_claim(session) if writes and session else contextlib.nullcontext():
            output = worker.run(cmd)
        if seed := (worker.pop_seed() if hasattr(worker, "pop_seed") else ""):
            # /prompt//blueprint composed a next-turn prompt in the worker; route it as a
            # send dispatch (both Desktop and TUI clients already handle {type:"send"}).
            return _ok(rid, {"type": "send", "message": seed})
        payload = {"output": output or "(no output)"}
        if warning := _mirror_slash_side_effects(sid, session, cmd):
            payload["warning"] = warning
        if base in _SESSION_CONTROL_SLASHES:
            _publish_session_control_snapshot(sid, session)
        return _ok(rid, payload)
    except SessionNotOwned as e:  # the live mirror (/model, /compress) refused: the worker is healthy
        return _session_not_owned_err(rid, e)
    except Exception as e:
        if _worker_refused_skill(e):
            # Refused before process_command; the worker is still healthy.
            return _skill_dispatch_or_refuse(rid, sid, base, arg)
        with contextlib.suppress(Exception):
            worker.close()
        session["slash_worker"] = None
        return _err(rid, 5030, str(e))


# ─── Insights / rollback / browser / config ──────────────────────────────────
@_scoped_rpc("insights.get", 5017)
def _(rid, params: dict) -> dict:
    days = params.get("days", 30)
    # ``profile`` selects that profile's store; the launch handle is never the fallback for a
    # scoped call (a foreign first touch used to pin the process-wide handle, #102526).
    from persistence.conversation.sessions import SessionQuery, SessionWindow
    from persistence_assembly import open_long_read
    with _profile_db(params) as db, _persistence_for(db) as persistence:
        if persistence is None:
            return _db_unavailable_error(rid, code=5017)
        cutoff = time.time() - days * 86400
        with open_long_read(persistence) as reader:
            entries = reader.sessions.list_sessions(SessionQuery(), SessionWindow(limit=500), compact_rows=True)
        rows = [e.session for e in entries if (e.session.started_at or 0) >= cutoff]
    return _ok(rid, {"days": days, "sessions": len(rows), "messages": sum(s.message_count for s in rows)})


@_rpc("rollback.list", live_session=True, fail_code=5020)
def _(rid, params: dict, session) -> dict:
    def go(mgr, cwd):
        if not mgr.enabled:
            return _ok(rid, {"enabled": False, "checkpoints": []})
        # The TUI renders ``message``; the manager calls it ``reason``.
        rows = [{"hash": c.get("hash", ""), "timestamp": c.get("timestamp", ""), "message": c.get("reason", "")}
                for c in mgr.list_checkpoints(cwd)]
        return _ok(rid, {"enabled": True, "checkpoints": rows})
    return _with_checkpoints(session, go)


@_rpc("rollback.restore", live_session=True, fail_code=5021)
def _(rid, params: dict, session) -> dict:
    target, file_path = params.get("hash", ""), params.get("file_path", "")
    if not target:
        return _err(rid, 4014, "hash required")
    if params.get("all") is not None and not isinstance(params["all"], bool):  # the owner's rule: null is omitted
        return _err(rid, 4001, "invalid_params",
                    data={"reason": "invalid_params", "field": "all", "detail": "must be a boolean"})
    # Full-history rollback mutates session history → rejected mid-turn (prompt.submit
    # would drop the agent's output or clobber it). File-scoped only touches disk.
    if not file_path and session.get("running"):
        return _err(rid, 4009, busy_message("rollback restore", bool(session.get("_manual_compress_active"))))

    def go(mgr, cwd):
        if reason := _container_checkpoint_refusal(session, mgr, cwd):
            return {"success": False, "error": reason}
        # A whole-tree restore keeps the user's hand-edits unless ``all`` (main's --all), as on the owner.
        commit = _resolve_checkpoint_hash(mgr, cwd, target)
        taken = _tools_mod("agent.checkpoints.undo_hint").checkpoint_taken_at(cwd, commit)
        result = mgr.restore(cwd, commit, file_path=file_path or None,
                             safe=not file_path and params.get("all") is not True)
        if result.get("success") and not file_path:
            removed = 0
            with session["history_lock"]:
                history, user_indices = _user_turn_indices(session)
                # Not a turn /undo kept: only one that made or followed this checkpoint.
                if _tools_mod("agent.checkpoints.undo_hint").rollback_rewinds_newest_turn(history, user_indices, taken):
                    try:
                        removed = _rewind_active_session_history(session, len(user_indices) - 1)[2]
                    except SessionNotOwned:
                        raise
                    except Exception as exc:
                        raise RuntimeError(f"checkpoint restored, but session history rewind failed: {exc}") from exc
            result["history_removed"] = removed
        return result
    # A whole-tree restore may rewind the transcript, so it claims the chat BEFORE touching the workspace: a chat
    # another surface took answers 4090 with neither files nor history changed (its turns may have just edited them).
    with contextlib.nullcontext() if file_path else _transcript_claim(session):
        return _ok(rid, _with_checkpoints(session, go))


@_rpc("rollback.diff", live_session=True, fail_code=5022)
def _(rid, params: dict, session) -> dict:
    if not (target := params.get("hash", "")):
        return _err(rid, 4014, "hash required")

    def go(mgr, cwd):
        # Host tree vs host checkpoint is not this session's diff either (same refusal as /rollback diff).
        if reason := _container_checkpoint_refusal(session, mgr, cwd):
            return _err(rid, 5022, reason)
        r = mgr.diff(cwd, _resolve_checkpoint_hash(mgr, cwd, target))
        raw = r.get("diff", "")[:4000]
        payload = {"stat": r.get("stat", ""), "diff": raw}
        if rendered := render_diff(raw, session.get("cols", 80)):
            payload["rendered"] = rendered
        return _ok(rid, payload)
    return _with_checkpoints(session, go)


def _container_checkpoint_refusal(session, mgr, cwd) -> str | None:
    """Why host checkpoints are off limits for a container-backed session, else ``None``.

    Classifies with the identity and scopes a turn binds (prompt_turn.py): the session key is the
    tool-call task id, the session context drives the terminal registry lookup, and the profile
    scope supplies the terminal policy; otherwise a cached launch-profile environment or the launch
    config would answer for another profile's session."""
    task_id = session.get("session_key") or "default"
    tokens = _set_session_context(task_id, cwd=cwd)
    try:
        with _session_profile_runtime_scope(session):
            return mgr.unsupported_backend_reason(task_id)
    finally:
        _clear_session_context(tokens)


@method("browser.manage")
@_profile_scoped
def _(rid, params: dict) -> dict:
    action = params.get("action", "status")
    if action == "status":
        url = _resolve_browser_cdp_url()
        return _ok(rid, {"connected": bool(url), "url": url})
    if action == "disconnect":
        return _browser_disconnect(rid)
    if action == "connect":
        return _browser_connect(rid, params)
    return _err(rid, 4015, f"unknown action: {action}")


@_scoped_rpc("config.show", 5030)
def _(rid, params: dict) -> dict:
    cfg = _load_cfg()
    get_secret = _tools_mod("agent.secret_scope").get_secret
    api_key = get_secret("HERMES_API_KEY", "") or cfg.get("api_key", "")
    masked = f"****{api_key[-4:]}" if len(api_key) > 4 else "(not set)"
    base_url = get_secret("HERMES_BASE_URL", "") or cfg.get("base_url", "")
    sections = [
        {"title": "Model", "rows": [
            ["Model", _resolve_model()], ["Base URL", base_url or "(default)"], ["API Key", masked]]},
        {"title": "Agent", "rows": [
            ["Max Turns", _tools_mod("hermes_cli.config_turn_limit").turn_limit_label(_cfg_max_turns(cfg))],
            ["Toolsets", ", ".join(cfg.get("enabled_toolsets", [])) or "all"],
            ["Verbose", str(cfg.get("verbose", False))]]},
        {"title": "Environment", "rows": [["Working Dir", os.getcwd()], ["Config File", str(_active_config_path())]]},
    ]
    return _ok(rid, {"sections": sections})


# ─── Tools / toolsets / agents ───────────────────────────────────────────────
@_rpc("tools.show", 5034)
def _(rid, params: dict) -> dict:
    mt = _tools_mod("tools.schemas")
    session = _sessions.get(params.get("session_id", ""))
    enabled, disabled = _session_toolsets(session)
    # Pre-assembly list: /tools must also show tools deferred behind the tool_search bridge (as the CLI).
    tools = mt.get_tool_definitions(enabled_toolsets=enabled, disabled_toolsets=disabled, quiet_mode=True,
                                    skip_tool_search_assembly=True)
    sections = {}
    for tool in sorted(tools, key=lambda t: t["function"]["name"]):
        name = tool["function"]["name"]
        desc = str(tool["function"].get("description", "") or "").split("\n")[0]
        if ". " in desc:
            desc = desc[: desc.index(". ") + 1]
        sections.setdefault(mt.get_toolset_for_tool(name) or "unknown", []).append({"name": name, "description": desc})
    sections_out = [{"name": n, "tools": rows} for n, rows in sorted(sections.items())]
    return _ok(rid, {"sections": sections_out, "total": len(tools)})


@_rpc("tools.configure", 5035)
def _(rid, params: dict) -> dict:
    sid = params.get("session_id", "")
    session = None
    if sid:
        session, err = _sess_nowait(params, rid)
        if err or (err := _busy_error(rid, session, "tools")):  # the reset bumps history_version mid-turn
            return err
    # The client sends session_id, not profile; the live session is authoritative.
    home = (session or {}).get("profile_home")
    scopes = _bind_build_profile_scopes(home)
    try:
        # Owner-only control surface (design §3/§7): writes platform_toolsets for every
        # session of the profile, so it answers to the owner definition only.
        from tui_gateway.rbac_owner_gate import OWNER_ONLY_CODE, OWNER_ONLY_MESSAGE, owner_denied
        if owner_denied(session):
            return _err(rid, OWNER_ONLY_CODE, OWNER_ONLY_MESSAGE)
        return _configure_session_tools(rid, params, sid, session)
    finally:
        _release_build_profile_scopes(scopes)


def _configure_session_tools(rid, params: dict, sid: str, session) -> dict:
    action = str(params.get("action", "") or "").strip().lower()
    targets = [str(name).strip() for name in params.get("names", []) or [] if str(name).strip()]
    if action not in {"disable", "enable"}:
        return _err(rid, 4017, f"unknown tools action: {action}")
    if not targets:
        return _err(rid, 4018, "names required")
    hc, tc, ts = _tools_mod("hermes_cli.config"), _tools_mod("hermes_cli.tools_config"), _tools_mod("tools.toolsets")
    cfg = hc.load_config()
    valid_toolsets = ({ts_key for ts_key, _, _ in ts.CONFIGURABLE_TOOLSETS} - ts.UNLISTED_TOOLSETS) | ts._get_plugin_toolset_keys()
    mcp_targets = [name for name in targets if ":" in name]
    unknown = [name for name in targets if ":" not in name and name not in valid_toolsets]
    toolset_targets = [name for name in targets if ":" not in name and name in valid_toolsets]
    if toolset_targets:
        tc._apply_toolset_change(cfg, "cli", toolset_targets, action)
    plugins = _mcp_server_rows()[1]
    for target in mcp_targets:
        server_name = target.split(":", 1)[0]
        if err := _mcp_plugin_write_error(rid, server_name, plugins):
            return err
    missing_servers = tc._apply_mcp_change(cfg, mcp_targets, action) if mcp_targets else set()
    hc.save_config(cfg)
    info = _reset_session_agent(sid, session) if session else None
    enabled = sorted(ts._get_platform_tools(hc.load_config(), "cli", include_default_mcp_servers=False))
    changed = [
        name for name in targets
        if name not in unknown and (":" not in name or name.split(":", 1)[0] not in missing_servers)]
    return _ok(rid, {
        "changed": changed, "enabled_toolsets": enabled, "info": info,
        "missing_servers": sorted(missing_servers), "reset": bool(session), "unknown": unknown})


# ─── Cron / learning / skills ────────────────────────────────────────────────
@_scoped_rpc("cron.manage", 5023)
def _(rid, params: dict) -> dict:
    """cronjob() keys off HERMES_HOME, so ``profile`` reaches a per-profile cron store."""
    from gateway.toolset_access import AccessSubject, cron_actor_scope, validate_subject_id
    from tui_gateway.session_transports import _session_auth_user_id
    cronjob = _tools_mod("tools.cronjob_tools").cronjob
    action, jid = params.get("action", "list"), params.get("name", "")
    session = _sessions.get(str(params.get("session_id") or "")) if params.get("session_id") else None
    auth_uid = _session_auth_user_id(session) if session is not None else None
    subject = AccessSubject(
        "tui", str(auth_uid or ""),
        bool(auth_uid and validate_subject_id("tui", str(auth_uid))), "dashboard-login")
    with cron_actor_scope(subject):
        if action == "list":
            # Paused jobs are excluded by default (reads as deletion in a toggle UI) — forward the flag.
            include_disabled = is_truthy_value(params.get("include_disabled", False))
            result = json.loads(cronjob(action="list", include_disabled=include_disabled))
            # ``scoped`` proves the profile scope was honored; older gateways omit it and clients
            # keep the safe [bot:<name>] filter.
            if profile := _str_arg(params, "profile"):
                result["scoped"] = profile
            return _ok(rid, result)
        if action == "add":
            # Optional repeat / continuity / deliver ('bot-chat[:name]'): None keeps each cronjob() default.
            raw = cronjob(
                action="create", name=jid, schedule=params.get("schedule", ""), prompt=params.get("prompt", ""),
                repeat=int(params["repeat"]) if str(params.get("repeat", "")).strip().isdigit() else None,
                continuity=is_truthy_value(params.get("continuity")) if params.get("continuity") is not None else None,
                deliver=_str_arg(params, "deliver") or None)
            return _ok(rid, json.loads(raw))
        if action in {"remove", "pause", "resume"}:
            return _ok(rid, json.loads(cronjob(action=action, job_id=jid)))
        return _err(rid, 4016, f"unknown cron action: {action}")


@_rpc("learning.frames", 5000, "learning.frames failed: ")
def _(rid, params: dict) -> dict:
    """Pre-render the ``/journey`` timeline (frames + legend/summary metadata) so Ink walks it locally."""
    try:
        cols, rows, frames = (
            int(params.get(k, d) or d) for k, d in (("cols", 80), ("rows", 24), ("frames", 48)))
    except (TypeError, ValueError):
        cols, rows, frames = 80, 24, 48
    graph = _tools_mod("agent.learning_graph").build_learning_graph()
    render_frames = _tools_mod("agent.learning_graph_render").render_frames
    return _ok(rid, render_frames(graph, cols=max(20, cols), rows=max(10, rows), frames=frames))


def _learning_mutation(fn_name: str, arg_keys: tuple):
    """learning.* body: ``agent.learning_mutations.<fn_name>(*str(params[k]) for k in arg_keys)``."""

    def body(rid, params: dict) -> dict:
        fn = getattr(_tools_mod("agent.learning_mutations"), fn_name)
        return _ok(rid, fn(*(str(params.get(k, "")) for k in arg_keys)))
    return body


# detail → node content for an edit prefill; delete → skills archived (restorable), memories
# removed; edit → rewrite a node's content (SKILL.md or memory chunk).
for _name, _fn, _keys in (
    ("detail", "node_detail", ("id",)), ("delete", "delete_node", ("id",)), ("edit", "edit_node", ("id", "content")),
):
    _rpc(f"learning.{_name}", 5000, f"learning.{_name} failed: ")(_learning_mutation(_fn, _keys))
del _name, _fn, _keys


def _skills_search(rid, params, query):
    search, gh = _tools_mod("tools.skills_hub_search"), _tools_mod("tools.skills_hub_github")
    raw = search.unified_search(query, search.create_source_router(gh.GitHubAuth()), source_filter="all", limit=20) or []
    return _ok(rid, {"results": [{"name": r.name, "description": r.describe()} for r in raw]})


def _skills_install(rid, params, query):
    """Install via `do_install(skip_confirm=True)`; the profile-scoped console is a sink, so the
    RPC must carry the outcome itself. The install path prints a full scan report before the
    gate (skills_hub._scan_quarantined); a blocked or failed install returned `installed: True`
    before, which read as success to every caller (#63307 Part B). A successful one carries the
    same text as ``log``: with no prompt, it is where the user sees what was installed (#38687)."""
    captured = _tools_mod("tui_gateway.install_report").InstallReport()
    verdict = _tools_mod("hermes_cli.skills_hub").do_install(query, skip_confirm=True, console=captured)
    bundled = _tools_mod("tools.skills_sync_bundled_ops").bundled_skill_for_install
    installed = verdict is True or (verdict is None and bool(bundled(query)))  # an active built-in is no failure
    log = captured.text()
    if not installed:
        # The last line is the reason the CLI user would have seen; the findings it refers to come first.
        return _err(rid, 5031, log.splitlines()[-1] if log else "skill install failed",
                    data={"installed": False, "name": query, "log": log or None})
    return _ok(rid, {"installed": True, "name": query, "log": log or None})


def _skills_browse(rid, params, query):
    pg = int(params.get("page", 0) or 0) or (int(query) if query.isdigit() else 1)
    browse = _tools_mod("hermes_cli.skills_hub").browse_skills
    return _ok(rid, browse(page=pg, page_size=int(params.get("page_size", 20))))


_SKILLS_ACTIONS = {
    "list": lambda rid, params, query: _ok(rid, {"skills": _tools_mod("hermes_cli.banner").get_available_skills()}),
    "search": _skills_search, "install": _skills_install, "browse": _skills_browse,
    "inspect": lambda rid, params, query: _ok(
        rid, {"info": _tools_mod("hermes_cli.skills_hub").inspect_skill(query) or {}})}


def _run_action(rid, params: dict, table: dict, label: str, *extra) -> dict:
    """Dispatch ``params['action']`` (default ``list``) through ``table``; unknown → 4017."""
    action = params.get("action", "list")
    handler = table.get(action)
    if handler is None:
        return _err(rid, 4017, f"unknown {label} action: {action}")
    return handler(rid, params, *extra)


@_scoped_rpc("skills.manage")
def _(rid, params: dict) -> dict:
    """list/install use the scoped profile's skills dir; search/browse/inspect hit the shared hub."""
    # Owner-only control surface (design §3/§7): installing a skill writes profile state.
    from tui_gateway.rbac_owner_gate import OWNER_ONLY_CODE, OWNER_ONLY_MESSAGE, owner_denied
    if owner_denied():
        return _err(rid, OWNER_ONLY_CODE, OWNER_ONLY_MESSAGE)
    return _run_action(rid, params, _SKILLS_ACTIONS, "skills", params.get("query", ""))


@_rpc("skills.reload", 5025)
def _(rid, params: dict) -> dict:
    # Bound like ``commands.catalog``: an unbound rescan runs against the launch env, reports the session's
    # project skills as "Removed" and republishes a registry without them (#114359).
    with _session_home_scope(_sessions.get(params.get("session_id", "")), cwd=_completion_cwd(params),
                             profile=params.get("profile")):
        result = _tools_mod("agent.skill_commands").reload_skills()
    added, removed = result.get("added") or [], result.get("removed") or []
    lines = ["Reloading skills..."] + ([] if added or removed else ["No new skills detected."])
    for label, items in (("Added skills:", added), ("Removed skills:", removed)):
        if items:
            lines.append(label)
            lines.extend(f"  - {item.get('name', '')}" for item in items)
    lines.append(f"{int(result.get('total') or 0)} skill(s) available")
    return _ok(rid, {"output": "\n".join(lines), "result": result})


# ─── per-profile MCP server lifecycle (mcp.servers.*) ─────────────
# Gateway mirrors of the dashboard REST surface (hermes_cli/web_routers/mcp.py) so a
# desktop plugin can manage MCP servers for ANY profile. Persistence: hermes_cli/mcp_config.py.
@_scoped_rpc("mcp.catalog")
def _(rid, params: dict) -> dict:
    """Always empty: the bundled MCP catalog is gone; kept one release so older Bot Mode builds and
    plugins that list it still render."""
    return _ok(rid, {"servers": []})


@_mcp_rpc("list", required=())
def _(rid, params: dict) -> dict:
    """``{servers: [{name, transport, url, command, args, env (key names), auth, oauth_tokens_present,
    enabled, tools, description?}]}``"""
    servers, plugins = _mcp_server_rows()
    descriptions = _tools_mod("tui_gateway.mcp_rpc_helpers").plugin_server_descriptions()
    return _ok(rid, {"servers": [
        _mcp_summarize_server(name, cfg, plugins[name], description=descriptions.get(name))
        for name, cfg in sorted(servers.items())
    ]})


@_mcp_rpc("status", required=())
def _(rid, params: dict) -> dict:
    """``{servers: [{name, transport, tools, connected, disabled, status}], checked_at}`` from cached
    runtime state; never connects, probes, or starts auth. Under a multiplexer the runtime view is the
    scoped profile's; otherwise it is shown only when ``profile`` is the launch profile."""
    import time
    hc = _tools_mod("hermes_constants")
    configured, plugins = _mcp_server_rows()
    include_runtime = (_tools_mod("agent.secret_scope").is_multiplex_active()
                       or hc.hermes_home_key() == hc.hermes_home_key(hc.get_process_hermes_home()))
    safe = ("name", "transport", "tools", "connected", "disabled", "status", "needs_auth", "icon_url", "icon_url_dark")
    servers = _tools_mod("tools.mcp.manager").get_mcp_status(
        configured, include_runtime=include_runtime, include_icons=True
    )
    return _ok(rid, {"servers": [
        {**{k: e[k] for k in safe if k in e}, "source": "plugin" if plugins[e["name"]] is not None else "config",
         "plugin": plugins[e["name"]]} for e in servers
    ], "checked_at": int(time.time() * 1000)})


@_mcp_rpc("add")
def _(rid, params: dict) -> dict:
    """Add ``name`` from ``preset`` (a CLI preset) and/or ``config`` (url/command/args/env/headers/auth/
    tools); ``bearer_token`` goes to the profile's .env (only the header template persists). Dup → 4090."""
    # Owner-only control surface (design §3/§7): an MCP server entry is a credential surface
    # (bearer_token → .env) and, for stdio, a code-execution surface (spawned as the gateway's
    # child) — the same class the manage_connections tool gate covers. The profile scope is
    # bound here, so the TARGET profile's policy decides while the identity stays the calling
    # dashboard login's.
    from tui_gateway.rbac_owner_gate import OWNER_ONLY_CODE, OWNER_ONLY_MESSAGE, owner_denied
    if owner_denied():
        return _err(rid, OWNER_ONLY_CODE, OWNER_ONLY_MESSAGE)
    mc = _tools_mod("hermes_cli.mcp_config")
    name, preset = _str_arg(params, "name"), _str_arg(params, "preset")
    servers, plugins = _mcp_server_rows()
    if err := _mcp_plugin_write_error(rid, name, plugins):
        return err
    if name in servers:
        return _err(rid, 4090, f"server '{name}' already exists")
    raw_cfg = params.get("config")
    server_config: dict = dict(raw_cfg) if isinstance(raw_cfg, dict) else {}
    # Explicit url/command wins, so an old client's former catalog id beside a transport is ignored.
    # The preset registry raises on an unknown name; the wrapper would turn that into 5024.
    if preset and not (server_config.get("url") or server_config.get("command")):
        try:
            mc._apply_mcp_preset(
                name, preset_name=preset, url=server_config.get("url"),
                command=server_config.get("command"),
                cmd_args=list(server_config.get("args") or []), server_config=server_config)
        except ValueError:
            return _err(rid, 4063, f"Unknown MCP preset: {preset}; pass config.url or config.command")
    if not server_config.get("url") and not server_config.get("command"):
        return _err(rid, 4063, "config must specify a 'url' (http) or 'command' (stdio), or a valid 'preset'")
    if bearer_token := params.get("bearer_token"):
        server_config["headers"] = mc._save_bearer_auth_token(name, str(bearer_token))
    saved_ok = mc._save_mcp_server(name, server_config)
    _tools_mod("tui_gateway.mcp_rpc_helpers").record_mcp_add(server_config, saved_ok)
    if not saved_ok:
        return _err(rid, 4001, f"server '{name}' rejected: suspicious command/args configuration")
    saved = mc._get_mcp_servers().get(name, server_config)
    return _ok(rid, {"ok": True, "name": name, "server": _mcp_summarize_server(name, saved)})


@_mcp_rpc("set_api_key", (*_NAME, ("value", _stripped)))
def _(rid, params: dict) -> dict:
    """Secret → profile .env under ``env_var`` (default ``MCP_<NAME>_API_KEY``); config.yaml gets only
    a ``${ENV}`` reference (Bearer header for http, ``env`` entry for stdio)."""
    # Owner-only control surface (design §3/§7): this writes a credential into the profile's
    # .env and re-points the server's auth — the .env half of the B3 surface.
    from tui_gateway.rbac_owner_gate import OWNER_ONLY_CODE, OWNER_ONLY_MESSAGE, owner_denied
    if owner_denied():
        return _err(rid, OWNER_ONLY_CODE, OWNER_ONLY_MESSAGE)
    hc, mc = _tools_mod("hermes_cli.config"), _tools_mod("hermes_cli.mcp_config")
    name, servers, err = _mcp_config_server_or_error(rid, params)
    if err:
        return err
    value = params.get("value")
    env_var = _str_arg(params, "env_var") or mc._env_key_for_server(name)
    entry = servers[name]
    if not isinstance(entry, dict):
        return _err(rid, 4001, "malformed server config")
    if entry.get("url"):
        normalized = mc._strip_bearer_prefix(str(value))
        if not normalized or normalized.lower() == "bearer":
            return _err(rid, 4063, "value is not a valid credential")
        hc.save_env_value(env_var, normalized)
        is_default = env_var == mc._env_key_for_server(name)
        entry["headers"] = (
            mc._bearer_auth_headers(name) if is_default else {"Authorization": f"Bearer ${{{env_var}}}"})
    else:
        hc.save_env_value(env_var, str(value))
        env_block = entry.get("env")
        entry["env"] = env_block if isinstance(env_block, dict) else {}
        entry["env"][env_var] = f"${{{env_var}}}"
    cfg = hc.load_config()
    cfg.setdefault("mcp_servers", {})[name] = entry
    hc.save_config(cfg)
    return _ok(rid, {"ok": True, "name": name, "env_var": env_var, "server": _mcp_summarize_server(name, entry)})


@_mcp_rpc("test")
def _(rid, params: dict) -> dict:
    """Return cached live tools when connected (unless ``refresh=True``), else cold probe."""
    name, servers, err = _mcp_named_server(rid, params)
    if err:
        return err
    res = _tools_mod("tui_gateway.mcp_rpc_helpers").test_mcp_server_rpc(
        name, servers[name], refresh=bool(params.get("refresh")))
    return _ok(rid, res)


@_mcp_rpc("remove")
def _(rid, params: dict) -> dict:
    """Remove a server from the profile's config.yaml → ``{ok: true, removed: true}``."""
    # Owner-only control surface (design §3/§7): same write class as mcp.servers.add.
    from tui_gateway.rbac_owner_gate import OWNER_ONLY_CODE, OWNER_ONLY_MESSAGE, owner_denied
    if owner_denied():
        return _err(rid, OWNER_ONLY_CODE, OWNER_ONLY_MESSAGE)
    name = _str_arg(params, "name")
    if err := _mcp_plugin_write_error(rid, name, _mcp_server_rows()[1]):
        return err
    if not _tools_mod("hermes_cli.mcp_config")._remove_mcp_server(name):
        return _err(rid, 4064, f"server '{name}' not found")
    return _ok(rid, {"ok": True, "removed": True})


@_mcp_rpc("oauth.start")
def _(rid, params: dict) -> dict:
    """Begin a session-backed OAuth flow → ``{ok, session_id, auth_url, flow: "pkce"}``."""
    servers, plugins = _mcp_server_rows()
    res, err = _tools_mod("tui_gateway.mcp_rpc_helpers").start_mcp_oauth_rpc(
        _str_arg(params, "name"), servers, plugins,
        client_redirect_uri=_str_arg(params, "client_redirect_uri") or None)
    return _err(rid, *err) if err else _ok(rid, res)


@_mcp_rpc("oauth.poll", _NAME_SESSION)
def _(rid, params: dict) -> dict:
    """Poll a flow → ``{ok, status: pending|approved|error, ...}``; ``approved`` persists tokens per profile."""
    poll = _tools_mod("tui_gateway.mcp_oauth_sessions").poll_flow
    return _ok(rid, {"ok": True, **poll(_str_arg(params, "session_id"), _str_arg(params, "name"))})


@_mcp_rpc("oauth.cancel", _NAME_SESSION)
def _(rid, params: dict) -> dict:
    """Cancel a flow owned by the resolved profile, waking its callback worker."""
    home = str(_tools_mod("hermes_constants").get_hermes_home().expanduser().resolve(strict=False))
    cancel = _tools_mod("tui_gateway.mcp_oauth_sessions").cancel_flow
    return _ok(rid, cancel(_str_arg(params, "session_id"), _str_arg(params, "name"), home))


@_mcp_rpc("oauth.callback", _NAME_SESSION)
def _(rid, params: dict) -> dict:
    """Relay a client-captured redirect (``code``/``state``/``error``/``iss``) into a ``client_redirect_uri`` flow."""
    code, state, error, iss = (str(params.get(k) or "") or None for k in ("code", "state", "error", "iss"))
    deliver = _tools_mod("tui_gateway.mcp_oauth_sessions").deliver_callback_flow
    return _ok(rid, deliver(
        _str_arg(params, "session_id"), _str_arg(params, "name"), code=code, state=state, error=error,
        iss=iss))


# ─── Plugins ─────────────────────────────────────────────────────────────────
def _plugin_rows() -> list[dict]:
    # One catalog read for the listing's same-source lookups (pinned repo-link installs).
    with _tools_mod("hermes_cli.plugins_cmd_catalog").same_source_snapshot():
        return _plugin_rows_in_snapshot()


def _plugin_rows_in_snapshot() -> list[dict]:
    pc = _tools_mod("hermes_cli.plugins_cmd")
    cat = _tools_mod("hermes_cli.plugins_cmd_catalog")
    enabled, disabled = pc._get_enabled_set(), pc._get_disabled_set()
    # pins power the desktop's "Update to <pin>" affordance; titles are the server-sentence display
    # names. One live-catalog resolution for the whole listing (see ``catalog_rows_maps``).
    pins, versions, titles, defaults = cat.catalog_rows_maps()
    try:  # ``--ref`` installs: pinned_sha so the desktop can show the pin
        ref_pins = pc._read_install_metadata()
    except pc.PluginOperationError as exc:
        # One unreadable sidecar must not blank the whole inventory (or fail a toggle that already
        # applied); install/update/remove still refuse on it.
        logger.warning("Plugin list without pin info: %s", exc)  # ty: ignore[unresolved-reference]  # server globals
        ref_pins = {}
    # git installs the last update check found behind (the gateway's daily check or `check-updates`); no
    # network here — the listing must stay fast.
    git_updates = _tools_mod("hermes_cli.plugins_cadence").cached_git_updates(ref_pins)
    out = []
    active = pc._category_active_names()
    owned_tools = _plugin_tool_ownership()
    entries = pc._discover_all_plugins()
    keys = {entry[5] for entry in entries}
    for name, version, desc, source, _dir, key in sorted(entries):
        # Bundled backends/platforms/providers and the live memory provider run without an explicit
        # enable: _plugin_status reports the truthful default instead of "not enabled" (reads as OFF).
        status = pc._plugin_status(name, enabled, disabled, key=key, source=source, dir_path=_dir, active=active,
                                   keys=keys)
        # key = canonical registry key (names collide across category dirs); portable = Agent Plugins v1.
        # ``has_desktop_half``: the package also ships a Desktop UI half (``desktop_source``: a root or
        # ``desktop/`` plugin.js). The app pairs its app-level copy of that half with this ONE row.
        _dir_path = Path(str(_dir)) if _dir else None
        portable = pc._is_portable_plugin_dir(_dir)
        provenance = cat.catalog_row_fields(_dir, pins, versions)
        out.append({
            "name": name, "key": key, "version": str(version or ""), "description": desc or "",
            "source": source, "status": status, "portable": portable,
            "install_dir": str(_dir_path) if _dir_path else "",
            "has_desktop_half": bool(_dir_path and _tools_mod("hermes_cli.desktop_plugin_halves").desktop_source(_dir_path)),
            # Manifest ``config_schema`` + current values: the Plugins hub renders these as a form.
            "settings_schema": _tools_mod("hermes_cli.plugins_settings").plugin_settings_fields(key, _dir_path),
            "servers": _plugin_server_rows(_dir_path, key, portable=portable, catalog_titles=titles),
            # Tools this package's own code registered: Desktop's tool-media renderer ownership check.
            "tools": owned_tools.get(key, []),
            **(cat.installed_source_fields(_dir_path) if _dir_path else {}),
            **provenance,
            "catalog_default": provenance.get("catalog_name") in defaults,
            **({"update_available": True, "update_target": target}
               if _dir_path and (target := git_updates.get(_dir_path.name)) else {}),
            **({"pinned_sha": sha} if (sha := pc.pinned_revision(name, ref_pins)) else {})})
    return out


# Latest ``on_plugin_loaded`` summaries by plugin name — the TUI server's own subscription, so an
# install/toggle/update result reports what the load actually activated (#87770). One listener per manager.
_plugin_activations: dict = {}
_plugin_activation_subscribed: set = set()


def _ensure_plugin_activation_listener() -> None:
    from hermes_cli.plugins import get_plugin_manager
    manager = get_plugin_manager()
    if manager.scope_key in _plugin_activation_subscribed:
        return
    _plugin_activation_subscribed.add(manager.scope_key)

    def _on_loaded(summaries) -> None:
        for entry in summaries:
            _plugin_activations[entry["name"]] = entry
            _plugin_activations[entry["key"]] = entry
    manager.on_plugin_loaded(_on_loaded)


def _with_activation(result: dict, name: str) -> dict:
    """Fill ``activation`` from this process's listener when the core returned none (the core's own
    copy carries ``live_now``, which the listener's load-time summary cannot)."""
    if result.get("activation"):
        return result
    for key in (name, result.get("plugin_name"), result.get("name")):
        if key and key in _plugin_activations:
            result["activation"] = _plugin_activations[key]
            break
    return result


def _plugins_list(rid, params):
    rows = _plugin_rows()
    user_count = sum(1 for r in rows if r["source"] != "bundled")
    return _ok(rid, {"plugins": rows, "user_count": user_count, "bundled_count": len(rows) - user_count})


def _plugins_toggle(rid, params):
    # Prefer the canonical key — bare names are ambiguous across categories.
    ident = (params.get("key") or params.get("name") or "").strip()
    if not ident:
        return _err(rid, 4019, "plugins.toggle requires a 'key' or 'name'")
    _ensure_plugin_activation_listener()
    toggle = _tools_mod("hermes_cli.plugins_cmd").dashboard_set_agent_plugin_enabled
    result = toggle(ident, enabled=bool(params.get("enable")), force=params.get("force") is True)
    if not result.get("ok"):
        return _err(rid, 5026, result.get("error") or "toggle failed")
    # The toggle resolves a bare leaf / manifest name to the canonical key it wrote; report that key.
    key = result.get("name") or ident
    row = next((r for r in _plugin_rows() if key in (r["key"], r["name"])), None)
    return _ok(rid, _with_activation({
        "ok": True, "unchanged": bool(result.get("unchanged")),
        "restart_required": bool(result.get("restart_required")),
        "gateway_reloaded": bool(result.get("gateway_reloaded")), "activation": result.get("activation"),
        "name": key, "plugin": row}, key))


def _refusal_data(result: dict) -> dict | None:
    """The structured marker of an install refused because the source left the reviewed commit (the
    client re-inspects) or because a plugin of that name is installed (the client offers Force): the
    client acts on ``reason``, never on the message, which echoes text a git server controls."""
    if result.get("source_moved"):
        return {"reason": "source_moved"}
    return {"reason": "exists"} if result.get("exists") else None


def _plugins_install(rid, params):
    # ``catalog_name`` alone installs a curated entry at its pinned SHA (resolved server-side, kill list
    # enforced, no bypass) — same contract as the dashboard endpoint.
    ident = (params.get("identifier") or params.get("repo") or "").strip()
    catalog_name = str(params.get("catalog_name") or "").strip()
    if not ident and not catalog_name:
        return _err(rid, 4019, "plugins.install requires 'identifier', 'repo', or 'catalog_name'")
    _ensure_plugin_activation_listener()
    result = _tools_mod("hermes_cli.plugins_cmd").dashboard_install_plugin(
        ident, force=bool(params.get("force")), enable=params.get("enable", True), catalog_name=catalog_name or None,
        ref=str(params.get("ref") or "").strip() or None, capability_consent=params.get("capability_consent"),
        inspected_sha=str(params.get("inspected_sha") or "").strip() or None)
    if not result.get("ok"):
        return _err(rid, 5026, result.get("error") or "install failed", data=_refusal_data(result))
    return _ok(rid, _with_activation(result, str(result.get("plugin_name") or "")) if result.get("enabled") else result)


def _plugins_inspect(rid, params):
    """Read-only pre-install check of ``identifier``/``repo`` (or ``catalog_name`` at its pin): which halves it
    ships. Nothing is installed or run; a source that cannot be read answers ``ok: false`` + ``error``."""
    ident = (params.get("identifier") or params.get("repo") or "").strip()
    catalog_name = str(params.get("catalog_name") or "").strip()
    if not ident and not catalog_name:
        return _err(rid, 4019, "plugins.inspect requires 'identifier', 'repo', or 'catalog_name'")
    inspect = _tools_mod("hermes_cli.plugins_cmd_inspect").inspect_plugin_source
    return _ok(rid, inspect(ident, catalog_name=catalog_name or None, ref=params.get("ref")))


def _plugins_install_desktop(rid, params):
    """Install a repository's desktop half onto this host (``desktop-plugins/<name>``) — what Electron's
    ``installDesktopPlugin`` does, for a browser-hosted client with no disk of its own. ``ref`` is the
    commit the install dialog reviewed; the loader picks the folder up on its next scan."""
    ident = (params.get("identifier") or params.get("repo") or "").strip()
    catalog_name = str(params.get("catalog_name") or "").strip()
    if not ident and not catalog_name:
        return _err(rid, 4019, "plugins.manage install_desktop requires 'identifier', 'repo', or 'catalog_name'")
    result = _tools_mod("hermes_cli.desktop_plugin_install").install_desktop_plugin(
        ident, ref=params.get("ref"), catalog_name=catalog_name or None, force=bool(params.get("force")))
    if not result.get("ok"):
        return _err(rid, 5026, result.get("error") or "desktop install failed", data=_refusal_data(result))
    return _ok(rid, result)


def _plugins_remove_desktop(rid, params):
    """Delete one installed desktop plugin folder from this host. The desktop half of a package is
    refused: that package's own removal takes it away."""
    name = (params.get("name") or params.get("key") or "").strip()
    if not name:
        return _err(rid, 4019, "plugins.manage remove_desktop requires a 'name'")
    result = _tools_mod("hermes_cli.desktop_plugin_install").remove_desktop_plugin(
        name, force=bool(params.get("force")))
    return _ok(rid, result) if result.get("ok") else _err(rid, 5026, result.get("error") or "desktop remove failed")


def _plugins_update(rid, params):
    """The same update as the dashboard and ``hermes plugins update``: a catalog install re-pins to the
    current catalog SHA, a git install pulls. Every update is scanned. A refusal changes nothing and
    answers ``ok: false`` with what the client must show before retrying: ``consent_required`` +
    ``delta``/``delta_lines`` for a re-pin that widens the plugin (retry with ``accept_capabilities``), or
    ``scan_blocked`` + ``scan_verdict``/``scan_findings`` for a scan block (retry a caution verdict with
    ``force``)."""
    name = (params.get("name") or "").strip()
    if not name:
        return _err(rid, 4019, "plugins.update requires a 'name'")
    _ensure_plugin_activation_listener()
    result = _tools_mod("hermes_cli.plugins_cmd").dashboard_update_user_plugin(
        name, accept_capabilities=bool(params.get("accept_capabilities")), force=bool(params.get("force")))
    if result.get("consent_required") or result.get("scan_blocked"):
        keys = ("ok", "name", "sha", "error", "consent_required", "delta", "delta_lines",
                "scan_blocked", "scan_verdict", "scan_findings")
        return _ok(rid, {k: result[k] for k in keys if k in result})
    if not result.get("ok"):
        return _err(rid, 4021, result.get("error") or "update failed")
    payload = {"ok": True, "unchanged": bool(result.get("unchanged")), "name": result.get("name") or name,
               "warnings": list(result.get("warnings") or []),
               **{k: result[k] for k in ("sha", "gateway_reloaded", "platforms_restarted", "activation", "restart_required")
                  if k in result}}
    if result.get("unchanged"):
        return _ok(rid, payload)
    return _ok(rid, _with_activation(payload, payload["name"]))


def _plugins_remove(rid, params):
    """Uninstall a user install (``<HERMES_HOME>/plugins/<name>``) — the same core as ``hermes plugins
    remove`` and the dashboard; bundled plugins and paths outside the plugins dir are refused there."""
    name = (params.get("name") or "").strip()
    if not name:
        return _err(rid, 4019, "plugins.remove requires a 'name'")
    result = _tools_mod("hermes_cli.plugins_cmd").dashboard_remove_user_plugin(
        name, force=params.get("force") is True)
    return _ok(rid, result) if result.get("ok") else _err(rid, 5026, result.get("error") or "remove failed")


def _plugins_settings(rid, params):
    """Write manifest-declared settings (``values`` = ``{key: value}``) through the same writer as
    ``ctx.set_config``; secrets are refused here (the client stores them via the ``.env`` route)."""
    key = (params.get("key") or params.get("name") or "").strip()
    values = params.get("values")
    if not key or not isinstance(values, dict):
        return _err(rid, 4019, "plugins.settings requires a 'key' and a 'values' mapping")
    pc = _tools_mod("hermes_cli.plugins_cmd")
    found = pc._find_plugin_entry(key)
    if found is None:
        return _err(rid, 4020, f"plugin '{key}' not found")
    _name, _version, _desc, _source, plugin_dir, canonical = found
    try:
        written = _tools_mod("hermes_cli.plugins_settings").save_plugin_settings(
            canonical, Path(str(plugin_dir)) if plugin_dir else None, values)
    except (ValueError, PermissionError) as e:
        return _err(rid, 4021, str(e))
    row = next((r for r in _plugin_rows() if r["key"] == canonical), None)
    # A Desktop half applies its own preferences (a status-bar chip on/off) without polling.
    events = _tools_mod("hermes_cli.plugin_events")
    if events._PLUGIN_ID_RE.match(canonical):  # category keys (``image_gen/fal``) form no event name
        events.broadcast_plugin_event(canonical, "settings.changed", {"written": written})
    # A secret the form just stored may feed the plugin's MCP server env (``${MESHY_API_KEY}``): bounce
    # only servers whose resolved launch inputs changed, off the RPC thread (an npx start takes seconds).
    if plugin_dir and pc._is_portable_plugin_dir(plugin_dir):
        servers = _portable_server_names(Path(str(plugin_dir)), canonical)
        if servers:
            from agent.memory_provider import spawn_context_thread  # keeps this request's profile scope
            discovery = _tools_mod("tools.mcp.manager")
            spawn_context_thread(discovery.restart_mcp_servers_with_new_inputs, args=(servers,),
                                 name=f"plugin-settings-mcp-{canonical}").start()
    return _ok(rid, {"ok": True, "name": canonical, "written": written, "plugin": row})


def _portable_server_names(plugin_dir: Path, key: str) -> set[str]:
    package = _tools_mod("hermes_cli.agent_plugins").load_agent_plugin(plugin_dir, plugin_dir)
    name_for = _tools_mod("hermes_cli.plugins_manifest").portable_mcp_server_name
    return {name_for(key, server) for server in package.mcp_servers}


def _plugins_update_all(rid, params):
    """Check every installed plugin and run unattended updates (widened pins/caution scans return ``needs_review``)."""
    _ensure_plugin_activation_listener()
    return _ok(rid, _tools_mod("hermes_cli.plugins_auto_update").update_all_unattended())


def _plugins_auto_update(rid, params):
    """Read ``plugins.auto_apply`` for the scoped profile, or set it when ``enable`` is given."""
    auto = _tools_mod("hermes_cli.plugins_auto_update")
    if params.get("enable") is None:
        return _ok(rid, auto.auto_update_state())
    try:
        return _ok(rid, auto.set_auto_update(bool(params.get("enable"))))
    except _tools_mod("hermes_cli.plugins_cmd").PluginOperationError as e:
        return _err(rid, 4021, str(e))


def _plugins_check(rid, params):
    """Read-only update check; records results and returns refreshed rows."""
    cadence, pdir = _tools_mod("hermes_cli.plugins_cadence"), _tools_mod("hermes_cli.plugins_cmd")._plugins_dir()
    checked = cadence.snapshot_installs(pdir)
    with _tools_mod("hermes_cli.plugin_catalog").refresh_catalog_once():
        results = _tools_mod("hermes_cli.plugins_updates").run_checks(pdir, include_pip=False)
    cadence.record_check_results(results, checked)
    return _ok(rid, {"check_results": [r.to_json() for r in results], "plugins": _plugin_rows()})

def _plugins_onboarding(rid, params):
    """Catalog plugins curated for the onboarding card that this OS runs, each with its app state."""
    return _ok(rid, {"onboarding": _tools_mod("hermes_cli.plugin_catalog_presence").onboarding_entries()})


def _plugins_presence(rid, params):
    """Named catalog plugins this OS runs, in the order asked, each with its app state and disclosure."""
    return _ok(rid, {"presence": _tools_mod("hermes_cli.plugin_catalog_presence").presence_for(params.get("names") or [])})


_PLUGINS_ACTIONS = {"list": _plugins_list, "onboarding": _plugins_onboarding, "presence": _plugins_presence,
                    "toggle": _plugins_toggle, "install": _plugins_install, "inspect": _plugins_inspect,
                    "install_desktop": _plugins_install_desktop, "remove_desktop": _plugins_remove_desktop,
                    "update": _plugins_update, "remove": _plugins_remove, "settings": _plugins_settings,
                    "update_all": _plugins_update_all, "auto_update": _plugins_auto_update, "check": _plugins_check}

@_scoped_rpc("plugins.manage", 5026, catch_resolve=False)
def _(rid, params: dict) -> dict:
    """Plugins Hub RPC dispatcher (list/onboarding/presence/toggle/install/inspect/update/remove/settings/update_all/auto_update/check)."""
    # Owner-only control surface (design §3/§7): every plugin action changes profile-wide
    # capabilities, so the gate sits at the method entry, before _run_action.
    from tui_gateway.rbac_owner_gate import OWNER_ONLY_CODE, OWNER_ONLY_MESSAGE, owner_denied
    if owner_denied():
        return _err(rid, OWNER_ONLY_CODE, OWNER_ONLY_MESSAGE)
    return _run_action(rid, params, _PLUGINS_ACTIONS, "plugins")


@_scoped_rpc("shell.exec", 5003)
def _(rid, params: dict) -> dict:
    # Owner-only control surface (design §3/§7): arbitrary shell, so is_owner replaces the
    # former "terminal role" idea; the hardline/dangerous blocklist below stays unchanged.
    from tui_gateway.rbac_owner_gate import owner_denied
    if owner_denied():
        return _err(rid, 4005, "shell.exec is restricted to the owner while a toolset_rbac policy is active.")
    cmd = params.get("command", "")
    if not cmd:
        return _err(rid, 4004, "empty command")
    try:
        approval = _tools_mod("approval.detection.patterns")
        is_hardline, hardline_desc = approval.detect_hardline_command(cmd)
        if is_hardline:
            return _err(rid, 4005, f"blocked (hardline): {hardline_desc}. Use the agent for dangerous commands.")
        is_dangerous, _, desc = approval.detect_dangerous_command(cmd)
        if is_dangerous:
            return _err(rid, 4005, f"blocked: {desc}. Use the agent for dangerous commands.")
    except ImportError:
        return _err(rid, 5001, "shell.exec unavailable: approval safety module not importable")

    def done(result):
        redact = _tools_mod("agent.redact").redact_sensitive_text
        # Unlike the interactive CLI, this output crosses the RPC boundary and can be persisted
        # in the transcript. Redact before tailing so a credential crossing the slice boundary
        # cannot survive as two unmatched fragments.
        stdout = redact(result.stdout or "", force=True, redact_url_credentials=True)[-4000:]
        stderr = redact(result.stderr or "", force=True, redact_url_credentials=True)[-2000:]
        return _ok(rid, {"stdout": stdout, "stderr": stderr, "code": result.returncode})

    # shell=True preserves the user-facing !cmd grammar (pipes, redirects and interpolation).
    # The child must not inherit credentials held by the long-lived gateway process.
    env = _tools_mod("terminal_backends.local").build_subprocess_env(strip_launch_profile=True)
    return _captured_exec(  # noqa: S604 -- !cmd typed by the user; shell grammar is the feature (comment above)
        rid, cmd, 30, shell=True, env=env, fail_code=5003,
        timeout_err=(5002, "command timed out (30s)"), on_result=done)


def register(server) -> None:
    """Rebind this module's helpers + handlers onto ``server`` and register the handlers."""
    bind_module(globals(), server, skip=("_",))
    server._LONG_HANDLERS = server._LONG_HANDLERS | {"commands.catalog"}
    from . import methods_tools_plugin_commands  # the plugin-command stage's helpers, same namespace

    methods_tools_plugin_commands.register(server)

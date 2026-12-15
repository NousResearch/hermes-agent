"""TUI agent_factory seam; functions bind to the server namespace at registration."""

from __future__ import annotations

from tui_gateway import user_device_sidecar
from tui_gateway.transport import current_transport

from .method_ctx import bind_module

def _env_model_seed() -> str:
    """The launch-scoped model seed (``hermes --tui -m``, hosted provisioning); "" when unset."""
    return (os.environ.get("HERMES_MODEL", "") or os.environ.get("HERMES_INFERENCE_MODEL", "")).strip()


def _resolve_model() -> str:
    if env := _env_model_seed():
        return env
    m = _load_cfg().get("model", "")
    if isinstance(m, dict):
        return str(m.get("default", "") or "").strip()
    if isinstance(m, str) and m:
        return m.strip()
    # No env seed / config preference: the cost-safe silent default (cache-only read), never an unpicked flagship.
    with contextlib.suppress(Exception):
        from hermes_cli.models import get_preferred_silent_default_model
        return get_preferred_silent_default_model()
    # Data-only module (no heavy imports), so this holds when the lookup above fails.
    from hermes_cli.models_catalog_static import PREFERRED_SILENT_DEFAULT_MODEL
    return PREFERRED_SILENT_DEFAULT_MODEL


def _resolve_session_platform() -> str:
    """``HERMES_DESKTOP=1`` without ``HERMES_DESKTOP_TERMINAL`` → "desktop" (chat panel; the agent then
    suggests TUI-only slash commands), else "tui" (embedded terminal pane or standalone ``hermes --tui``)."""
    desktop = is_truthy_value(os.environ.get("HERMES_DESKTOP"))
    return "desktop" if desktop and not is_truthy_value(os.environ.get("HERMES_DESKTOP_TERMINAL")) else "tui"


def _resolve_session_source(explicit: str | None) -> str:
    """Session DB ``source``: an explicit caller value (plugin session tagged ``"telegram"``) is never
    rewritten; only empty/None falls back to the env-resolved platform."""
    return explicit or _resolve_session_platform()


def _resolve_agent_platform(source: str | None) -> str:
    return _resolve_session_source(source)


def _config_model_target() -> tuple[str, str]:
    """(model, provider) selected by config.yaml — and ONLY config: the HERMES_MODEL launch seed fed into
    the per-turn sync would be replayed as a /model switch and persisted globally, or pin the session so
    dashboard/CLI model changes never reach an open chat. Empty model = "no preference" → no-op sync."""
    cfg_model = _load_cfg().get("model")
    if isinstance(cfg_model, dict):
        provider = str(cfg_model.get("provider") or "").strip()
        return str(cfg_model.get("default", "") or "").strip(), "" if provider.lower() == "auto" else provider
    return (cfg_model.strip() if isinstance(cfg_model, str) else ""), ""


def _resolve_startup_runtime() -> tuple[str, str | None]:
    model = _resolve_model()
    if explicit_provider := os.environ.get("HERMES_TUI_PROVIDER", "").strip():
        return model, explicit_provider
    if not (explicit_model := _env_model_seed()):
        return model, None
    with contextlib.suppress(Exception):
        from hermes_cli.model_switch import resolve_startup_model_route
        from hermes_cli.models import detect_static_provider_for_model
        full_cfg = _load_cfg()
        cfg = full_cfg.get("model") or {}
        current_provider = ((str(cfg.get("provider") or "").strip().lower() if isinstance(cfg, dict) else "")
                            or os.environ.get("HERMES_INFERENCE_PROVIDER", "").strip().lower() or "auto")
        # Same owner as HermesCLI/oneshot: ``custom:<name>:<model>`` selects that provider (#73943).
        if route := resolve_startup_model_route(
                explicit_model, current_provider=current_provider,
                user_providers=full_cfg.get("providers"), custom_providers=full_cfg.get("custom_providers")):
            return route.model, route.provider
        if detected := detect_static_provider_for_model(explicit_model, current_provider):
            provider, detected_model = detected
            return detected_model, provider
    return model, None


def _is_routable_provider(provider: str) -> bool:
    with contextlib.suppress(Exception):
        from hermes_cli.runtime_provider import is_routable_provider
        return is_routable_provider(provider)
    return False


def _overrides_have_routable_provider(overrides: dict) -> bool:
    """Whether persisted runtime overrides still name a routable provider (renamed/removed → "Unknown
    provider" at agent init). Empty = NOT routable, so the caller falls back to the session's picked model."""
    provider = str(overrides.get("provider_override") or "").strip()
    if not provider:
        provider = str((overrides.get("model_override") or {}).get("provider") or "").strip()
    return bool(provider) and _is_routable_provider(provider)


def _parse_model_config(raw, *, quiet: bool = False) -> dict:
    """A row's ``model_config`` (dict or JSON text) as a dict; ``{}`` when absent/invalid."""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            if not quiet:
                raise
            logger.debug("failed to parse stored session model_config", exc_info=True)
    return {}


# Explicit session-override legs stamped into a row's ``model_config``. Each leg is cleared
# independently: going global (or ``/model reset``) on one leg must not leave a stale marker
# pinning that leg on resume, and must not drop the other leg's deliberate pin.
_SESSION_OVERRIDE_LEGS = ("model", "reasoning")


def _explicit_override_legs(model_config: dict) -> set:
    """Legs carrying an explicit session-scoped pick. The marker is ``{"model": true,
    "reasoning": true}`` (either leg alone); the legacy ``true`` form means both."""
    marker = (model_config or {}).get("session_override")
    if marker is True:
        return set(_SESSION_OVERRIDE_LEGS)
    if isinstance(marker, dict):
        return {leg for leg in _SESSION_OVERRIDE_LEGS if marker.get(leg)}
    return set()


def _row_has_explicit_override(row: dict | None) -> bool:
    """True when the row carries an EXPLICIT session-scoped model/reasoning pick (written by
    ``config.set model|reasoning --session`` or the slash mirror). Bot Mode plumbing and
    canonical sessions normally always follow the profile's current config; an explicit leg
    is the one sanctioned exception: a deliberate per-session pin that must survive idle
    reaping and apply on resume."""
    if not row:
        return False
    return bool(_explicit_override_legs(_parse_model_config(row.get("model_config"), quiet=True)))


def _rewrite_session_row_config(session: dict | None, mutate) -> bool:
    """Read-modify-write the live session row's ``model_config`` through the profile-owning
    store. ``mutate(config)`` returns the model column to write (or None to keep it), or
    False to leave the row untouched. Best-effort: a write failure must never break the
    in-memory switch that already happened."""
    session_key = str((session or {}).get("session_key") or "").strip()
    if not session_key:
        return False
    try:
        from persistence.conversation.sessions import ReplaceSessionConfig
        with _session_db(session) as db, _persistence_for(db) as persistence:
            if persistence is None:
                return False
            row = persistence.sessions.get(session_key)
            if row is None:
                return False
            config = _parse_model_config(row.model_config, quiet=True)
            model = mutate(config)
            if model is False:
                return False
            persistence.sessions.replace_session_config(
                session_key, ReplaceSessionConfig(config, model or None))
            return True
    except Exception:
        logger.debug("failed to rewrite session row override", exc_info=True)
        return False


def _persist_session_row_override(session: dict | None, patch: dict, model: str = "") -> bool:
    """Persist an explicit session-scoped model/reasoning pick into the session row's
    ``model_config``, stamped with the leg(s) the patch carries so
    ``_stored_session_runtime_overrides`` honors them on resume even for Bot Mode
    plumbing/canonical sessions."""
    legs = {leg for leg, keys in (("model", ("model", "provider")),
                                  ("reasoning", ("reasoning_config",)))
            if any(key in patch for key in keys)}
    if not legs:
        return False

    def mutate(config):
        # Merge only what the patch actually knows: a blank provider/reasoning must not
        # clobber the fuller runtime ``_persist_live_session_runtime`` writes.
        config.update({k: v for k, v in patch.items() if v})
        config["session_override"] = {
            leg: True for leg in _SESSION_OVERRIDE_LEGS
            if leg in legs or leg in _explicit_override_legs(config)}
        return model or None

    return _rewrite_session_row_config(session, mutate)


def _clear_session_row_override(session: dict | None, *legs: str) -> bool:
    """Drop explicit-override leg(s) from the session row (a global pick or ``/model
    reset``): the leg follows the profile again on resume. The other leg's pin, and the
    stored runtime values themselves, stay: a non-exempt row still resumes its runtime."""
    drop = {leg for leg in legs if leg in _SESSION_OVERRIDE_LEGS}
    if not drop:
        return False

    def mutate(config):
        remaining = _explicit_override_legs(config) - drop
        if remaining == _explicit_override_legs(config):
            return False
        if remaining:
            config["session_override"] = {
                leg: True for leg in _SESSION_OVERRIDE_LEGS if leg in remaining}
        else:
            config.pop("session_override", None)
        return None

    return _rewrite_session_row_config(session, mutate)


def _record_model_pick_scope(session: dict | None, result: dict, parsed) -> None:
    """Stamp or clear the row marker for an applied user ``/model`` pick, by its scope:
    session stamps the model leg (and the reasoning leg when ``--reasoning`` rode along),
    global/reset clears them, ``--once`` and an unconfirmed pick touch nothing."""
    if not isinstance(session, dict) or result.get("confirm_required"):
        return
    legs = ("model", "reasoning") if getattr(parsed, "reasoning_effort", "") else ("model",)
    if getattr(parsed, "is_reset", False) or result.get("scope") == "global":
        _clear_session_row_override(session, *legs)
    elif result.get("scope") == "session":
        patch = {"model": result.get("value") or "",
                 "provider": str(getattr(parsed, "explicit_provider", "") or "")
                 or str(getattr(session.get("agent"), "provider", "") or "")}
        if "reasoning" in legs:
            from hermes_constants import parse_reasoning_effort
            if parsed_reasoning := parse_reasoning_effort(parsed.reasoning_effort):
                patch["reasoning_config"] = parsed_reasoning
        _persist_session_row_override(session, patch, model=result.get("value") or "")


def _row_follows_profile(row: dict | None) -> bool:
    """Whether a stored row is a canonical Bot Chat whose runtime follows the member profile's config.
    Identity is the persisted ``follow_profile_config`` marker; the bare title compare stays ONLY here as
    the legacy fallback for rows written before the marker existed."""
    if not row:
        return False
    model_config = _parse_model_config(row.get("model_config"), quiet=True)
    return bool(model_config.get("follow_profile_config") or str(row.get("title") or "").strip() == "Bot Chat")


def _stored_session_runtime_overrides(row: dict | None) -> dict:
    """Runtime fields persisted with a stored session (model column, ``billing_provider``, JSON ``model_config``):
    resume restores the model/provider/reasoning THAT chat used, not the global pick. Plugin-owned Bot-Mode
    sessions normally rebuild from the member profile's CURRENT config (a stale provider pin left room bots
    "out of Nous credits" after a profile switch). A canonical Bot Chat may instead restore an explicit
    composer pick while the profile model it diverged from remains unchanged. An EXPLICIT
    per-session pick (``session_override`` legs, written by ``config.set model|reasoning
    --session``) beats every exemption, leg by leg: only the picked leg(s) restore."""
    if not row:
        return {}
    model_config = _parse_model_config(row.get("model_config"), quiet=True)
    _row_title = str(row.get("title") or "").strip()
    room_plumbing = model_config.get("room_plumbing") or (row.get("hidden") and _row_title.startswith("Group:"))
    composer_profile = model_config.get("composer_override_profile")
    composer_profile_matches = isinstance(composer_profile, dict) and (
        str(composer_profile.get("model") or "").strip(),
        str(composer_profile.get("provider") or "").strip(),
    ) == _config_model_target()
    exempt = bool(room_plumbing or (_row_follows_profile(row) and not composer_profile_matches))
    explicit_legs = _explicit_override_legs(model_config)
    if exempt and not explicit_legs:
        return {}
    overrides: dict = {}
    # Canonical model + route readers shared with CLI --resume: the pick, not a fallback that rewrote the
    # billing column; then nested ``gateway_runtime`` before the TUI's top-level keys, then a routable
    # ``billing_provider`` (#125942).
    from persistence.gateway.routing import resume_route
    model, route = resume_route(model_config, model=row.get("model"), billing_provider=row.get("billing_provider"),
                                billing_base_url=row.get("billing_base_url"))
    provider, base_url, api_mode = (str(value or "").strip() for value in (route.provider, route.base_url, route.api_mode))
    service_tier = str(model_config.get("service_tier") or "").strip()
    reasoning_config = model_config.get("reasoning_config")
    from hermes_cli.runtime_provider import is_foreign_provider_endpoint
    if is_foreign_provider_endpoint(provider, base_url):
        # The endpoint and its wire belong to the provider this chat left; resolve the stored one's own.
        base_url = api_mode = ""
    # Heal a stale provider persisted by an older build (renamed/removed custom provider → "Unknown provider"):
    # recover ``custom:<name>`` from the stored base_url, then from the entry serving the model; else drop it.
    if provider and not _is_routable_provider(provider):
        healed = None
        try:
            from hermes_cli.runtime_provider import canonical_custom_identity
            healed = canonical_custom_identity(base_url=base_url or None, model=model or None)
        except Exception:
            logger.debug("custom provider identity recovery failed", exc_info=True)
        if healed:
            logger.info("healed stale session provider %r to %r", provider, healed)
            provider = healed
            base_url = ""  # the healed identity owns a registered endpoint; the snapshot URL must not override it
        else:
            # The route is gone with its endpoint and wire: on the default provider they would send
            # that provider's credentials to the stored URL.
            provider = base_url = api_mode = ""
    if model:
        # Same dict-shaped override live /model switches use, so a DB-restored session keeps custom endpoint
        # metadata across resume and rebuilds (/new). Raw api_key is never persisted/restored.
        overrides["model_override"] = {
            "model": model, "provider": provider or None, "base_url": base_url or None, "api_mode": api_mode or None}
    if provider:
        overrides["provider_override"] = provider
    if isinstance(reasoning_config, dict):
        overrides["reasoning_config_override"] = reasoning_config
    if service_tier:  # None = "inherit the profile" at _make_agent; "" = real override "no priority tier"
        overrides["service_tier_override"] = "" if service_tier.lower() == "normal" else service_tier
    if exempt:
        # Only the explicitly picked leg(s) beat the exemption; the rest of the stored
        # runtime (incl. tier) still follows the profile.
        keep = ({"model_override", "provider_override"} if "model" in explicit_legs else set()) | (
            {"reasoning_config_override"} if "reasoning" in explicit_legs else set())
        overrides = {k: v for k, v in overrides.items() if k in keep}
    return overrides


def _scoped_session_provider(agent, session: dict) -> str:
    """The entry an agent on the ``custom`` adapter runs, resolved in the session's own profile: clients
    reuse this identity for new chats without the endpoint or key, and callers need not be bound to it."""
    with _profile_build_scope(session.get("profile_home") or _hermes_home):
        return _runtime_model_config(agent).get("provider") or "custom"


def _session_route_view(agent):
    """The agent as the SESSION's own route: a voice turn's route and a turn-scoped provider fallback both
    leave the live fields on another model until the next turn restores the primary, so a settings save in
    between must persist the primary snapshot, never the route standing in for it."""
    from agent.voice_turn_route import _SessionRuntimeView, session_runtime_view
    view = session_runtime_view(agent)
    primary = getattr(agent, "_primary_runtime", None)
    if getattr(agent, "_provider_fallback_active", False) is True and isinstance(primary, dict) and primary.get("model"):
        view = _SessionRuntimeView(view, {"snapshot": primary, "reasoning_config": getattr(view, "reasoning_config", None)})
    return view


def _runtime_model_config(agent, existing: dict | None = None) -> dict:
    """Merge the agent's CURRENT runtime identity onto the row's persisted ``model_config``. Falsy agent
    attributes DELETE the key rather than skip the write: resume reads provider/endpoint from this JSON
    (model column written separately), so a stale provider would route the resumed chat to the wrong endpoint."""
    config = dict(existing or {})
    agent = _session_route_view(agent)
    attr = lambda k: str(getattr(agent, k, "") or "").strip()
    model, base_url = attr("model"), attr("base_url")
    from hermes_cli.runtime_provider_custom import session_provider_identity
    provider = session_provider_identity(attr("provider"), attr("requested_provider"), base_url, model)
    reasoning_config = getattr(agent, "reasoning_config", None)
    live = {
        "model": model, "provider": provider, "base_url": base_url, "api_mode": attr("api_mode"),
        # An empty dict is still a real (present) reasoning config.
        "reasoning_config": reasoning_config if isinstance(reasoning_config, dict) else None,
        "service_tier": getattr(agent, "service_tier", None),
    }
    for key, value in live.items():
        if value or isinstance(value, dict):
            config[key] = value
        else:
            config.pop(key, None)
    if isinstance(nested := config.get("gateway_runtime"), dict) and nested.get("provider"):
        # Resume reads the nested route first, and its model before the top-level pick: an older CLI or
        # gateway route left in place would undo this pick on reopen, so it takes the live pair too.
        config["gateway_runtime"] = {k: v for k, v in (
            ("provider", provider), ("base_url", base_url), ("api_mode", attr("api_mode")), ("model", model)) if v}
    return config


def _persist_live_session_runtime(session: dict | None) -> None:
    """Persist active session runtime so future resumes restore the same footer."""
    live = _live_session_agent_db(session)
    if live is None or session is None:
        return
    agent, session_key, db = live
    from persistence.conversation.sessions import ReplaceSessionConfig
    try:
        with _persistence_for(db) as persistence:
            row = persistence.sessions.get(session_key)
            model_config = _runtime_model_config(agent, row.model_config if row is not None else None)
            if isinstance(composer_profile := session.get("composer_override_profile"), dict):
                model_config["composer_override_profile"] = composer_profile
            elif "composer_override_profile" in session:
                model_config.pop("composer_override_profile", None)
            if (tier_override := session.get("create_service_tier_override")) is not None:
                # agent.service_tier is None for explicit normal; without this the distinction is erased on every persist.
                model_config["service_tier"] = tier_override or "normal"
            model = str(model_config.get("model") or "").strip()
            persistence.sessions.replace_session_config(session_key, ReplaceSessionConfig(model_config, model or None))
    except Exception:
        logger.debug("failed to persist live session runtime", exc_info=True)

def _load_approval_mode() -> str:
    """Effective ``approvals.mode`` via the gate's own ``_get_approval_mode`` (a raw re-read missed the
    managed overlay and ``${VAR}`` expansion)."""
    from approval.context import _get_approval_mode
    mode = _get_approval_mode()
    return mode if mode in _APPROVAL_MODES else "manual"


def _coerce_statusbar(raw) -> str:
    if raw is False:
        return "off"
    return s if isinstance(raw, str) and (s := raw.strip().lower()) in _STATUSBAR_MODES else "top"


_MOUSE_TRACKING_ALIASES = {
    "0": "off", "1": "all", "all": "all", "any": "all", "button": "buttons", "buttons": "buttons",
    "click": "buttons", "false": "off", "full": "all", "no": "off", "off": "off", "on": "all",
    "scroll": "wheel", "true": "all", "wheel": "wheel", "yes": "all",
}


def _display_mouse_tracking(display: dict) -> str:
    """display.mouse_tracking → ``off|wheel|buttons|all`` (bools: True → all, False → off); ``wheel`` (DEC
    1000+1006) is the tmux-friendly subset without hover events. Legacy ``tui_mouse`` only when ``mouse_tracking`` is absent."""
    if not isinstance(display, dict):
        return "all"
    raw = display.get("mouse_tracking") if "mouse_tracking" in display else display.get("tui_mouse", True)
    if isinstance(raw, str):
        return _MOUSE_TRACKING_ALIASES.get(raw.strip().lower(), "all")
    return "off" if raw is False or raw == 0 else "all"


def _load_reasoning_config(model: str = "") -> dict | None:
    """Via the shared chokepoint :func:`hermes_constants.resolve_reasoning_config` (per-model override >
    global ``agent.reasoning_effort``; YAML False = disabled).

    Closes #21256.
    """
    from hermes_constants import resolve_reasoning_config
    return resolve_reasoning_config(_load_cfg(), model)


def _load_service_tier() -> str | None:
    from agent.fast_mode import parse_service_tier

    return parse_service_tier((_load_cfg().get("agent") or {}).get("service_tier", ""))


def _load_provider_routing() -> dict:
    """OpenRouter ``provider_routing`` prefs (gateway/CLI parity — without them OpenRouter picks an effectively random provider)."""
    with contextlib.suppress(Exception):
        return _load_cfg().get("provider_routing", {}) or {}
    return {}


def _load_show_reasoning() -> bool:
    # Fallback True — keep in sync with DEFAULT_CONFIG display.show_reasoning (no DEFAULT_CONFIG merge here).
    return bool(_display_cfg().get("show_reasoning", True))


def _load_memory_notifications() -> str:
    """``display.memory_notifications`` (``off`` / ``on`` default / ``verbose``; bool normalized) — gates the
    "💾 Self-improvement review" summary (gateway/CLI parity)."""
    raw = _display_cfg().get("memory_notifications")
    if isinstance(raw, bool):
        return "on" if raw else "off"
    return str(raw).lower() if raw else "on"


_TOOL_PROGRESS_MODES = frozenset({"off", "new", "all", "verbose"})


def _load_tool_progress_mode() -> str:
    env = os.environ.get("HERMES_TUI_TOOL_PROGRESS", "").strip().lower()
    if env in _TOOL_PROGRESS_MODES:
        return env
    raw = _display_cfg().get("tool_progress", "all")
    if isinstance(raw, bool):
        return "all" if raw else "off"
    mode = str(raw or "all").strip().lower()
    return mode if mode in _TOOL_PROGRESS_MODES else "all"


def _gui_surface_toolsets(platform: str) -> set[str]:
    """Toolsets that exist because of the CLIENT (off ``_HERMES_CORE_TOOLS``; this is the one gate).
    ``platform`` is the SESSION's source, never a process env var: the desktop may drive a URL/cloud
    backend where ``HERMES_DESKTOP`` is unset (AGENTS.md surface rule)."""
    from tools.toolsets import CLIENT_SURFACE_TOOLSETS
    return set(CLIENT_SURFACE_TOOLSETS) if platform == "desktop" else {"project"}


def _with_session_toolsets(selection, platform: str) -> list[str]:
    """*selection* plus the client surface's toolsets the session carries whatever its config says.

    The fold-in happens after ``_get_platform_tools`` already subtracted ``agent.disabled_toolsets``,
    so the same subtraction is applied to the fold-in itself — otherwise ``disabled_toolsets:
    [project]`` is a no-op on desktop/TUI, the only surfaces where the client toolsets exist
    (#54433). ``desktop_ui`` is kept regardless: it is the client's own control surface, not a
    model toolset."""
    fold_in = _gui_surface_toolsets(platform) - set(selection)
    disabled = set(_load_disabled_toolsets() or [])
    if disabled:
        fold_in -= disabled - {"desktop_ui"}
    return [*selection, *sorted(fold_in)]


def _tui_notice(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def _resolve_explicit_toolsets(explicit: list[str], validate_toolset) -> list[str] | None | bool:
    """Resolve a HERMES_TUI_TOOLSETS pin: list, None for "all", False when nothing was valid."""
    built_in = [name for name in explicit if validate_toolset(name)]
    unresolved = [name for name in explicit if name not in built_in]
    if unresolved:
        try:
            from hermes_cli.plugins import discover_plugins
            discover_plugins()
            plugin_valid = [name for name in unresolved if validate_toolset(name)]
        except Exception:
            plugin_valid = []
        built_in.extend(plugin_valid)
        unresolved = [name for name in unresolved if name not in plugin_valid]
    if any(name in {"all", "*"} for name in built_in):
        if ignored := [name for name in explicit if name not in {"all", "*"}]:
            _tui_notice(f"[tui] HERMES_TUI_TOOLSETS=all enables every toolset; ignoring additional entries: {', '.join(ignored)}")
        return None
    if not unresolved:
        return built_in
    try:  # (enabled, disabled) MCP server names from raw config; both empty on any failure
        from hermes_cli.config import read_raw_config
        from tools.mcp.models import mcp_server_enabled
        raw_cfg = read_raw_config()
        mcp_servers = raw_cfg.get("mcp_servers") if isinstance(raw_cfg.get("mcp_servers"), dict) else {}
        mcp_names, mcp_disabled = set(), set()
        for name, server_cfg in mcp_servers.items():
            if isinstance(server_cfg, dict):
                on = mcp_server_enabled(server_cfg)
                (mcp_names if on else mcp_disabled).add(str(name))
    except Exception:
        mcp_names, mcp_disabled = set(), set()
    mcp_valid = [name for name in unresolved if name in mcp_names]
    disabled = [name for name in unresolved if name in mcp_disabled]
    unknown = [name for name in unresolved if name not in mcp_names and name not in mcp_disabled]
    if unknown:
        _tui_notice(f"[tui] ignoring unknown HERMES_TUI_TOOLSETS entries: {', '.join(unknown)}")
    if disabled:
        _tui_notice("[tui] ignoring disabled MCP servers in HERMES_TUI_TOOLSETS "
                    f"(set enabled: true in config.yaml to use): {', '.join(disabled)}")
    return (built_in + mcp_valid) or False


def _load_enabled_toolsets(platform: str | None = None) -> list[str] | None:
    """The agent's toolsets for this session (None = all): an explicit HERMES_TUI_TOOLSETS pin; else the
    coding posture (coding_context collapses to coding toolset + enabled MCP servers in a code workspace);
    else the configured CLI toolsets. Client-surface toolsets fold in here — only this surface can answer them.
    An explicitly saved EMPTY list (``platform_toolsets.cli: []`` that resolves to nothing) is a
    zero-tool state and returns [] — never None, which would mean unrestricted (#82010)."""
    session_platform = platform or _resolve_session_platform()
    explicit = [item.strip() for item in os.environ.get("HERMES_TUI_TOOLSETS", "").split(",") if item.strip()]
    fallback_notice = None
    if not explicit:
        with contextlib.suppress(Exception):
            from agent.coding_context import coding_selection
            selection = coding_selection(platform=session_platform)
            if selection is not None:
                return sorted(_with_session_toolsets(selection, session_platform))
    try:
        from tools.toolsets import validate_toolset
    except Exception:
        validate_toolset = None
    if explicit and validate_toolset is not None:
        resolved = _resolve_explicit_toolsets(explicit, validate_toolset)
        if not isinstance(resolved, bool):
            # An operator pin replaces the surface fold-in.
            return resolved
        fallback_notice = "[tui] no valid HERMES_TUI_TOOLSETS entries; using configured CLI toolsets"
    try:
        from hermes_cli.config import load_config
        from hermes_cli.tools_config import _platform_toolsets_explicitly_saved
        from tools.toolsets import _get_platform_tools
        cfg = load_config()
        # include_default_mcp_servers=True is the runtime variant (the agent must be able to call
        # default MCP servers); the config-editing variant would silently drop MCP tools from the TUI.
        # Passing ``False`` here is the config-editing variant — used when we need to persist a toolset list
        # without baking in implicit MCP defaults. Using the wrong variant at agent creation time makes MCP
        # tools silently missing from the TUI. See PR #3252 for the original design split.
        enabled = _get_platform_tools(cfg, "cli", include_default_mcp_servers=True)
        if fallback_notice is not None:
            _tui_notice(fallback_notice)
        if enabled:
            return sorted(_with_session_toolsets(enabled, session_platform))
        # An explicitly saved list that resolves to nothing (``platform_toolsets.cli: []`` with no
        # enabled MCP servers) is an explicit zero-tool state, not "no filter": fail closed with []
        # instead of None (#82010). The client-surface fold-in must not resurrect tools the user
        # explicitly switched off, so [] is returned bare. Only an ABSENT/unset key keeps the
        # None = "no restriction" default below.
        if _platform_toolsets_explicitly_saved(cfg, "cli"):
            return []
        return None
    except Exception:
        if fallback_notice is not None:
            _tui_notice("[tui] no valid HERMES_TUI_TOOLSETS entries and configured CLI toolsets could not be loaded; enabling all toolsets")
        return None


def _load_disabled_toolsets() -> list[str] | None:
    """``agent.disabled_toolsets`` from config.yaml, or ``None``.

    The classic CLI (``cli_init_mixin``) and the messaging gateway both forward this list to
    AIAgent, where ``get_tool_definitions`` strips the named toolsets even out of composite
    defaults like ``hermes-cli`` (#17309). The desktop/TUI gateway historically dropped it, so
    e.g. ``disabled_toolsets: [browser]`` silently had no effect on Desktop — the only consumer
    was ``_get_platform_tools``'s name-level subtraction, which can't reach inside a composite
    default toolset (#44499).
    """
    try:
        from agent.skill_utils import parse_config_string_list

        from hermes_cli.config import load_config

        agent_cfg = load_config().get("agent") or {}
        disabled = parse_config_string_list(agent_cfg.get("disabled_toolsets"))
        return [str(ts) for ts in disabled] or None
    except Exception:
        return None


def _session_tool_progress_mode(sid: str) -> str:
    return str(_sessions.get(sid, {}).get("tool_progress_mode", "all") or "all")


def _session_verbose(sid: str) -> bool:
    return _session_tool_progress_mode(sid) == "verbose"


def _session_show_reasoning(sid: str) -> bool:
    """Session display flag. Missing means the config default, not hidden."""
    session = _sessions.get(sid) or {}
    if "show_reasoning" in session:
        return bool(session["show_reasoning"])
    return _load_show_reasoning()


def _tool_progress_enabled(sid: str) -> bool:
    return _session_tool_progress_mode(sid) != "off"


_TOOL_LIFECYCLE_UI_TOOLS = frozenset({
    "clarify", "manage_connections", "setup_mcp",
    "image_generate", "manage_catalog", "delegate_task", "setup_beat", "set_theme",
    # File edits are the turn's deliverable — the diff card the user reviews.
    "edit_file", "patch", "write_file",
})


def _tool_lifecycle_required_for_ui(name: str) -> bool:
    """Interactive UI / card surfaces, not optional chrome.

    Desktop renders these from the tool-call part itself, so suppressing the
    lifecycle hides the turn's deliverable entirely (`isCardTool` /
    `isFileEditTool` in apps/desktop/src/lib/tool-render-class.ts must stay in
    sync with `_TOOL_LIFECYCLE_UI_TOOLS`): clarify / connection cards are
    consent surfaces, image_generate / manage_catalog / delegate_task draw the
    thing the user asked for, and file edits are the diff the user reviews.
    The start and complete guards both consult this set, so a card's
    `tool.complete` can never arrive without its `tool.start`.
    """
    return name in _TOOL_LIFECYCLE_UI_TOOLS

def _resolve_runtime_with_fallback(resolve_kwargs: dict | None = None) -> _RuntimeFallbackResolution:
    """Resolve the primary runtime or one complete provider/model fallback. Provider-only fallback entries
    are skipped so the unavailable primary model can never leak into a different runtime."""
    from hermes_cli.auth import AuthError
    from hermes_cli.runtime_provider import resolve_runtime_provider
    try:
        return _RuntimeFallbackResolution(resolve_runtime_provider(**(resolve_kwargs or {})), None, False)
    except AuthError as primary_exc:
        for entry in _load_fallback_model() or []:
            fb_provider = str(entry.get("provider") or "").strip() if isinstance(entry, dict) else ""
            fb_model = str(entry.get("model") or "").strip() if isinstance(entry, dict) else ""
            if not fb_provider or not fb_model:
                continue
            try:
                from hermes_cli.fallback_config import effective_runtime_provider, fallback_entry_runtime_kwargs
                runtime = resolve_runtime_provider(**fallback_entry_runtime_kwargs(entry))
                # Named custom entries resolve to the bare "custom" billing class; keep the configured
                # identity so the session/UI shows the provider name, matching the manual-switch path (#98739).
                runtime["provider"] = effective_runtime_provider(entry, runtime)
                from hermes_cli.auth import primary_failure_wording
                logging.getLogger(__name__).warning(
                    "Primary %s (%s), falling back to %s model %s",
                    primary_failure_wording(primary_exc)[0], primary_exc, fb_provider, fb_model)
                return _RuntimeFallbackResolution(runtime, fb_model, True)
            except Exception:
                continue
        raise


def _resolve_agent_model_runtime(model_override, provider_override) -> tuple[str, dict]:
    """(model, runtime) for a new agent; a per-session override (/model switch or a resumed row's persisted
    runtime) wins over global config/env. Older rows stored the resolved provider "custom" (no named entry
    matches) — recover the identity from the persisted base_url or the rebuild fails "No LLM provider
    configured". Persisted base_url/api_key/api_mode are honored only for the original runtime, never a fallback."""
    if isinstance(model_override, dict) and model_override.get("model"):
        model = str(model_override.get("model") or "")
        requested_provider = model_override.get("provider") or provider_override or None
        override_base_url = model_override.get("base_url")
        resolve_kwargs = {}
        provider_norm = str(requested_provider or "").strip().lower()
        # An empty provider names no route either; once the main slot targets another model it 404s (#132648).
        if provider_norm == "custom":
            from hermes_cli.runtime_provider import canonical_custom_identity
            if recovered := canonical_custom_identity(base_url=override_base_url or None, model=model or None):
                requested_provider = recovered
        elif not provider_norm and _config_model_target()[0] != model:
            from hermes_cli.runtime_provider_custom import empty_provider_identity
            requested_provider = empty_provider_identity(override_base_url, model) or requested_provider
        if provider_norm == "custom" and override_base_url:
            # Failing identity recovery, still hand base_url to the direct-alias branch so pool/env credentials resolve.
            resolve_kwargs["explicit_base_url"] = override_base_url
        resolve_kwargs.update(requested=requested_provider, target_model=model or None)
        overrides = {k: model_override.get(k) for k in ("base_url", "api_key", "api_mode")}
        if not provider_norm and requested_provider:
            # The healed entry supplies its own endpoint and wire; the row's may be stamps from misrouted turns.
            overrides["base_url"] = overrides["api_mode"] = None
    else:
        model, requested_provider = _resolve_startup_runtime()
        if isinstance(model_override, str) and model_override:
            model = model_override
        if provider_override:
            requested_provider = provider_override
        resolve_kwargs = {"requested": requested_provider, "target_model": model or None}
        overrides = {}
    resolution = _resolve_runtime_with_fallback(resolve_kwargs)
    if resolution.used_fallback:
        if not resolution.selected_model:
            raise RuntimeError("Auth fallback resolved without a model")
        # Same pre-agent switch the messaging gateway surfaces (#74349); _make_agent pops it onto the
        # agent's one-shot notice so the TUI/Desktop user sees which provider actually answered.
        from hermes_cli.fallback_config import pre_agent_fallback_notice
        # requested_provider=None means resolve_runtime_provider read the persisted config provider;
        # ``model: <id>`` (string shorthand) names no provider.
        cfg_model = _load_cfg().get("model")
        primary_provider = requested_provider or (cfg_model.get("provider") if isinstance(cfg_model, dict) else None)
        resolution.runtime["_fallback_notice"] = pre_agent_fallback_notice(
            primary_provider, model, resolution.runtime.get("provider"), resolution.selected_model)
        return resolution.selected_model, resolution.runtime
    from hermes_cli.local_runtime.endpoint import LLAMACPP_ALIASES
    alias = str(requested_provider or "").strip().lower() in LLAMACPP_ALIASES
    if alias or resolution.runtime.get("source") == "local-runtime":
        # The alias names the server that serves it now: the live supervisor's, or a configured
        # ``providers.llamacpp`` entry's. A row's loopback URL from an earlier boot never replaces it.
        overrides.pop("base_url", None)
    if alias:
        # A pick's key belongs to the address the pick resolved; the server that serves the alias
        # now is called with the key resolved for it.
        overrides.pop("api_key", None)
    resolution.runtime.update({k: v for k, v in overrides.items() if v})
    if any(overrides.values()):
        _rederive_per_model_route(model, resolution.runtime)
    return model, resolution.runtime


def _rederive_per_model_route(model: str, runtime: dict) -> None:
    """A row's persisted api_mode/base_url were written for whichever model the session last ran. Providers
    that pick the wire per model (OpenCode Zen/Go, Nous, profiles with api_mode_for_model) must re-derive both from the target model,
    or a resumed opencode-go session keeps a MiniMax-era anthropic_messages route (and its /v1-stripped or
    other-family relay URL) for a chat_completions model like deepseek-v4-flash-vision-exp (#96066)."""
    from hermes_cli.model_switch import model_derived_api_mode
    from hermes_cli.models import normalize_opencode_base_url
    provider = str(runtime.get("requested_provider") or runtime.get("provider") or "")
    api_mode = model_derived_api_mode(provider, model)
    if api_mode is None:
        return
    runtime["api_mode"] = api_mode
    runtime["base_url"] = normalize_opencode_base_url(provider, api_mode, runtime.get("base_url"))


def _startup_system_prompt(cfg: dict, task_id: str) -> str:
    """Config ephemeral system prompt + HERMES_TUI_SKILLS preload block. Hard-fails only when EVERY requested
    skill is missing (cli.py parity): a typo'd name must not auto-block the Kanban task."""
    from hermes_cli.personality import resolve_ephemeral_system_prompt
    system_prompt = resolve_ephemeral_system_prompt(cfg)
    startup_skills = _parse_tui_skills_env()
    if not startup_skills:
        return system_prompt
    from agent.skill_commands import build_preloaded_skills_prompt, format_missing_skills
    skills_prompt, loaded_skills, missing_skills = build_preloaded_skills_prompt(startup_skills, task_id=task_id)
    if missing_skills:
        if not loaded_skills:
            raise ValueError(format_missing_skills(missing_skills))
        logger.warning("Skipping %s. Continuing with: %s. List available skills with `hermes skills list`.",
                       format_missing_skills(missing_skills), ", ".join(loaded_skills))
    if skills_prompt:
        system_prompt = "\n\n".join(part for part in (system_prompt, skills_prompt) if part).strip()
    return system_prompt


def _make_agent(
    sid: str, key: str, session_id: str | None = None, session_db=None,
    model_override: dict | str | None = None, provider_override: str | None = None,
    reasoning_config_override: dict | None = None, service_tier_override: str | None = None,
    platform_override: str | None = None, context_cwd_is_launch_artifact: bool | None = None,
    cwd_override: str | None = None, auth_user_id: str | None = None, persistence=None):
    # AC-4 test seam: dead unless armed by the isolated certify harness.
    from tui_gateway.synthetic_turn import maybe_build_synthetic_agent
    synthetic = maybe_build_synthetic_agent(session_id or key, model_override)
    if synthetic is not None:
        return synthetic
    from agent.onboarding_session import onboarding_toolsets
    from run_agent import AIAgent
    # MCP discovery runs in a daemon thread (a dead server can't freeze the shell); the agent snapshots its tool
    # list once, so briefly wait for in-flight discovery. Dashboard /api/ws uses mcp_startup; TUI stdio uses entry.
    for _mod in ("hermes_cli.mcp_startup", "tui_gateway.entry"):
        with contextlib.suppress(Exception):
            importlib.import_module(_mod).wait_for_mcp_discovery()
    cfg = _load_cfg()
    # Load hooks alongside the same profile config used to construct this agent.
    from agent.shell_hooks import register_from_config
    register_from_config(cfg)
    system_prompt = _startup_system_prompt(cfg, session_id or key)
    model, runtime = _resolve_agent_model_runtime(model_override, provider_override)
    fallback_notice = runtime.pop("_fallback_notice", None)
    _pr = _load_provider_routing()
    platform = _resolve_agent_platform(platform_override)
    ignore_rules = is_truthy_value(os.environ.get("HERMES_IGNORE_RULES"))
    with _sessions_lock:
        session = _sessions.get(sid)
    # Built for the user's computer a Desktop connection declared (tui_gateway/user_device_sidecar.py).
    with user_device_sidecar.build_scope(sid, (session or {}).get("transport") or current_transport()):
        agent = AIAgent(
            model=model, max_iterations=_cfg_max_turns(cfg), provider=runtime.get("provider"),
            requested_provider=runtime.get("requested_provider"),
            base_url=runtime.get("base_url"), api_key=runtime.get("api_key"), api_mode=runtime.get("api_mode"),
            acp_command=runtime.get("command"), acp_args=runtime.get("args"),
            credential_pool=runtime.get("credential_pool"), quiet_mode=True,
            verbose_logging=False,  # DEBUG agent logging; independent of tool_progress_mode
            reasoning_config=(
                reasoning_config_override if reasoning_config_override is not None else _load_reasoning_config(str(model or ""))),
            service_tier=service_tier_override if service_tier_override is not None else _load_service_tier(),
            enabled_toolsets=onboarding_toolsets(_load_enabled_toolsets(platform),
                                                 session_db if session_db is not None else _get_db(), session_id or key,
                                                 persistence=persistence if session_db is not None else _launch_persistence()),
            disabled_toolsets=_load_disabled_toolsets(),
            # OpenRouter provider_routing prefs (gateway + CLI parity).
            providers_allowed=_pr.get("only"), providers_ignored=_pr.get("ignore"), providers_order=_pr.get("order"),
            provider_sort=_pr.get("sort"), provider_require_parameters=_pr.get("require_parameters", False),
            provider_data_collection=_pr.get("data_collection"), platform=platform, session_id=session_id or key,
            cwd=cwd_override,
            # The dashboard login identity reaches memory providers as the runtime user, like a gateway user id.
            # Builds that run before the record exists (branch, eager resume, compute host) pass it explicitly.
            user_id=auth_user_id if auth_user_id is not None else _session_auth_user_id(session),
            session_db=session_db if session_db is not None else _get_db(),
            persistence=persistence if session_db is not None else _launch_persistence(),
            ephemeral_system_prompt=system_prompt or None,
            checkpoints_enabled=_resolve_checkpoints_enabled(cfg),
            pass_session_id=is_truthy_value(os.environ.get("HERMES_TUI_PASS_SESSION_ID")),
            skip_context_files=ignore_rules, skip_memory=ignore_rules, fallback_model=_load_fallback_model(),
            # The resolved provider's request body (a custom entry's extra_body), as the CLI/cron/gateway pass it.
            request_overrides=runtime.get("request_overrides"),
            prefill_messages=_load_prefill_messages() or None, **_agent_cbs(sid))
    if context_cwd_is_launch_artifact is None:
        context_cwd_is_launch_artifact = _context_cwd_is_launch_artifact(session)
    agent._context_cwd_is_launch_artifact = bool(context_cwd_is_launch_artifact)
    if fallback_notice:
        # Emitted once at the start of the next turn via _emit_pending_fallback_notice -> status_callback.
        agent._pending_fallback_notice = fallback_notice
    return agent


def register(server):
    bind_module(globals(), server)

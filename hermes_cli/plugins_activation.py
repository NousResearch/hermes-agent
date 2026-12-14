"""Mid-run plugin activation: what a just-loaded plugin does NOW vs next session (#87770).

One seam for every surface: ``PluginManager.on_plugin_loaded`` fires with one
:func:`plugin_activation_summary` per loaded plugin. Gateway handlers (slash commands, transform hooks,
platform callbacks) are live as soon as the plugin loads; portable MCP servers and skills go live in
the open chats of the plugin's profile (:func:`load_and_go_live`; MCP tools are deferred behind
tool_search, so the cached prompt prefix is unchanged); Python tools and system-prompt sections stay
deferred to the next session (prompt-cache invariant, same as ``/skills install``).
:func:`activate_plugin_now` is what the install / enable / update surfaces call after a successful
config or tree change.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.error import HTTPError

logger = logging.getLogger(__name__)

_GO_LIVE_LOCK = threading.Lock()

# Hooks the gateway consults per inbound/outbound message: live as soon as the registry holds them.
_GATEWAY_TRANSFORM_HOOKS = frozenset({
    "transform_llm_output", "transform_tool_result", "transform_terminal_output", "pre_gateway_dispatch",
    "gateway_platform_event", "pre_command",
})


def plugin_activation_summary(manager: Any, plugin_key: str) -> dict[str, Any]:
    """``{name, key, activated_now: {kind: [names]}, deferred: {kind: [names]}}`` for one loaded plugin,
    read from what it actually registered (ownership ledger + handler registries), not from what its
    manifest promises. Keys appear only when non-empty.

    ``activated_now``: ``gateway_commands`` (slash names), ``gateway_transforms`` / ``hooks`` (hook names),
    ``callbacks`` (platforms with a ``register_platform_handler`` factory / Slack action ids), ``locales``
    (``<lang>.<surface>`` language-pack layers).
    ``deferred``: ``tools`` (tool names; next session), ``prompt`` (section ids; next session),
    ``mcp_servers`` (the plugin's mcp.json server names exactly as registered; until ``mcp.reload``)."""
    loaded = manager._plugins.get(plugin_key)
    manifest = getattr(loaded, "manifest", None)
    name = getattr(manifest, "name", None) or plugin_key
    regs = [r for r in manager._ownership_ledger.get(plugin_key, []) if getattr(r, "active", True)]
    kinds: dict[str, list[str]] = {}
    for reg in regs:
        kinds.setdefault(reg.kind, []).append(str(reg.key))
    now: dict[str, list[str]] = {}
    if kinds.get("command"):
        now["gateway_commands"] = sorted(kinds["command"])
    hooks = set(kinds.get("hook", ()))
    if hooks & _GATEWAY_TRANSFORM_HOOKS:
        now["gateway_transforms"] = sorted(hooks & _GATEWAY_TRANSFORM_HOOKS)
    if hooks - _GATEWAY_TRANSFORM_HOOKS:
        now["hooks"] = sorted(hooks - _GATEWAY_TRANSFORM_HOOKS)
    callbacks = sorted(platform for platform, factories in list(manager._platform_handler_factories.items())
                       if any(plugin == name for _f, plugin in factories))
    callbacks += [f"slack:{a}" for a in kinds.get("slack_action_handler", ())]
    if callbacks:
        now["callbacks"] = callbacks
    if kinds.get("locale"):  # language-pack layers: the i18n caches reset on registration, so live at once
        now["locales"] = sorted(kinds["locale"])
    load_error = ""
    if getattr(manifest, "kind", None) == "model-provider":
        # providers/ discovery owns these and the forced sweep re-scans them: an updated tree serves new
        # sessions once it imported; a failed import leaves the previous version serving (#153300).
        from providers import plugin_load_error
        load_error = plugin_load_error(Path(getattr(manifest, "path", None) or name).name)
        if not load_error:
            now["provider"] = [name]
    deferred: dict[str, list[str]] = {}
    tools = sorted(set(kinds.get("tool", ())) | set(getattr(loaded, "tools_registered", None) or ())
                   | set(getattr(manifest, "provides_tools", None) or ()))
    if tools:
        deferred["tools"] = tools
    if kinds.get("system_prompt_section"):
        deferred["prompt"] = sorted(kinds["system_prompt_section"])
    servers = sorted(set(kinds.get("portable_mcp", ())) | {
        s for s, owner in list(manager._portable_mcp_server_plugins.items()) if owner == plugin_key})
    if servers:
        deferred["mcp_servers"] = servers
    summary = {"name": name, "key": plugin_key, "activated_now": now, "deferred": deferred}
    if load_error:
        summary["load_error"] = load_error
    # Read in the process that loaded the plugin (for a gateway answer, the gateway): a dependency
    # installed after it booted is not importable there until it restarts.
    from hermes_cli.plugins_loader import missing_python_dependencies
    if missing := missing_python_dependencies(manifest):
        summary["missing_dependencies"] = missing
    return summary


def activation_summaries(manager: Any) -> list[dict[str, Any]]:
    """One summary per loaded (non-deferred-platform, non-errored) plugin — the ``on_plugin_loaded`` payload."""
    out = []
    for key, loaded in list(manager._plugins.items()):
        if getattr(loaded, "deferred", False) or getattr(loaded, "error", None):
            continue
        out.append(plugin_activation_summary(manager, key))
    return out


def dependency_blocked_summaries(manager: Any) -> list[dict[str, Any]]:
    """Plugins that failed to load in this process while a declared Python dependency is not
    importable here, as ``{name, key, activated_now: {}, deferred: {}, missing_dependencies}``. A
    plugin importing a just-installed dependency at load time fails in a process booted before the
    install; without this entry the caller would read "loaded nothing, needs nothing" instead of
    "restart". Never part of the ``on_plugin_loaded`` payload: nothing of these plugins loaded."""
    from hermes_cli.plugins_loader import missing_python_dependencies
    out = []
    for key, loaded in list(manager._plugins.items()):
        manifest = getattr(loaded, "manifest", None)
        if getattr(loaded, "error", None) and (missing := missing_python_dependencies(manifest)):
            out.append({"name": getattr(manifest, "name", None) or key, "key": key, "activated_now": {},
                        "deferred": {}, "missing_dependencies": missing})
    return out


def find_activation(summaries: Optional[list[dict[str, Any]]], name: str) -> Optional[dict[str, Any]]:
    """The summary for ``name`` (manifest name, canonical key, or bare leaf of the key)."""
    for entry in summaries or ():
        key = str(entry.get("key") or "")
        if name in (entry.get("name"), key, key.rsplit("/", 1)[-1]):
            return entry
    return None


def _plugin_load_failed(manager: Any, name: str) -> bool:
    """``name`` (matched as :func:`find_activation` does) was discovered and its load raised. A
    deferred bundled platform or a plugin that is disabled or not enabled also has no activation
    summary, and its placeholder's ``.error`` names that reason, but nothing failed there, so only
    ``load_failed`` counts. Read under the discovery lock of the pass it judges."""
    for key, loaded in list(manager._plugins.items()):
        manifest_name = getattr(getattr(loaded, "manifest", None), "name", None)
        if name in (manifest_name, key, key.rsplit("/", 1)[-1]) and getattr(loaded, "load_failed", False):
            return True
    return False


def activate_plugin_now(name: str, *, in_process: bool = True, restart_mcp: frozenset[str] = frozenset()) -> dict[str, Any]:
    """After an install/enable/update: load the plugin in THIS process (so ``on_plugin_loaded``
    subscribers here — the TUI/Desktop server — see it), connect its MCP servers and hand them plus
    its skills to the open chats of this profile (:func:`load_and_go_live`), and nudge the running
    gateway to load it too over its control socket so live adapters re-wire their handlers. A caller
    in another process (``hermes plugins install``) passes ``in_process=False``; the running Desktop /
    dashboard backend is then asked to do the in-process half (:func:`notify_serve_backend`). Never raises.

    Returns ``{"gateway_reloaded": bool, "activation": summary | None, "restart_required": bool}``,
    plus ``platforms_restarted`` (platform names) when the gateway rebuilt adapters of an updated
    platform plugin from its new code. ``activation.live_now.dashboard_apis`` names the plugins whose
    dashboard API routes were remounted from updated code; ``activation.dashboard_api_failed`` those
    whose updated API did not load (the previous version keeps serving).
    ``activation.live_now`` lists what is usable in open chats now; ``activation.deferred`` what waits
    for the next session. ``restart_required`` is True when no gateway answered (old gateway, not
    running), or when this process or the gateway cannot import the plugin's Python dependencies
    (``activation.missing_dependencies``; ``activation.missing_in`` names which: ``gateway`` and/or
    ``backend``, the Desktop / dashboard process): a running process never switches to the dependency
    generation an enable just installed, so only restarting that process loads them. ``backend_error``,
    when present, reports a separate dashboard / Desktop activation failure even if the gateway
    reloaded successfully. ``restart_mcp`` names MCP servers to reconnect here and in the gateway even
    though their launch inputs are unchanged (the code they run changed: a reload from disk); the
    ones reconnected here are ``mcp_restarted``. ``mcp_unrestarted`` names those still running their
    old process here or in the gateway (a connection borrowed from another profile with the same
    launch route, or a reconnect that failed); they make ``restart_required`` True."""
    from hermes_constants import get_hermes_home
    activation: Optional[dict[str, Any]] = load_and_go_live(name) if in_process else None
    restarted, unrestarted = _restart_mcp_servers(restart_mcp) if in_process and restart_mcp else ([], [])
    backend = None
    if not in_process:
        backend = notify_serve_backend(name, Path(get_hermes_home()))
        activation = (backend or {}).get("activation")
    # Only a reload names servers: every other caller keeps the plain verb an older gateway answers.
    answer = reload_running_gateway(restart_mcp=restart_mcp) if restart_mcp else reload_running_gateway()
    reloaded = bool(answer and answer.get("reloaded"))
    gateway_activation = find_activation((answer or {}).get("activations"), name) if reloaded else None
    gaps = {"gateway": (gateway_activation or {}).get("missing_dependencies") or [],
            "backend": (activation or {}).get("missing_dependencies") or []}
    if reloaded and activation is None:
        activation = gateway_activation
    missing = sorted({*gaps["gateway"], *gaps["backend"]})
    if missing:
        activation = {**(activation or {"name": name, "key": name}), "missing_dependencies": missing,
                      "missing_in": [process for process, deps in gaps.items() if deps]}
    if gateway_error := (gateway_activation or {}).get("load_error"):
        # The gateway's own import result decides what the gateway serves, whatever this process loaded.
        now = {k: v for k, v in ((activation or {}).get("activated_now") or {}).items() if k != "provider"}
        activation = {**(activation or gateway_activation), "activated_now": now, "load_error": gateway_error}
    if reloaded and restart_mcp:  # a gateway that did not answer for its MCP servers did not restart them
        unrestarted = [*unrestarted, *(answer or {}).get("mcp_unrestarted", restart_mcp)]
    unrestarted = sorted(set(unrestarted))
    result = {"gateway_reloaded": reloaded, "activation": activation,
              "restart_required": not reloaded or bool(missing) or bool(unrestarted)}
    if reloaded and (answer or {}).get("platforms_restarted"):
        # The gateway rebuilt these adapters from the plugin's new code: no restart is owed for them.
        result["platforms_restarted"] = list((answer or {})["platforms_restarted"])
    if backend and backend.get("error"):
        result["backend_error"] = backend["error"]
    if restarted:
        result["mcp_restarted"] = restarted
    if unrestarted:
        result["mcp_unrestarted"] = unrestarted
    return result


def _restart_mcp_servers(names: frozenset[str]) -> tuple[list[str], list[str]]:
    """Reconnect *names* in this process (a connected server keeps the code it started with):
    ``(restarted, still on the old process)``. Never raises."""
    try:
        from tools.mcp.manager import mcp_servers_borrowed, restart_mcp_servers_with_new_inputs
        return restart_mcp_servers_with_new_inputs(set(names), force=True), mcp_servers_borrowed(set(names))
    except Exception:
        logger.warning("MCP servers %s were not restarted after a plugin reload", sorted(names), exc_info=True)
        return [], sorted(names)


CODE_SKEW_REFUSAL = ("Hermes itself was updated under this running process, so it does not load new plugin "
                     "code; restart it to load the plugin as it is on disk: hermes gateway restart")


def reload_from_disk(name: str) -> dict[str, Any]:
    """Load plugin ``name``'s files as they are on disk now (an in-place edit, a pull, a same-version
    commit), with no download, reinstall or restart: the activation an update runs after it moved the
    files (:func:`activate_plugin_now`), under the plugin's update lock so it never loads a tree an
    update is replacing. ``{"ok": True, "name": <key>, **activation}``, or ``{"ok": False, "error"}``
    when it is refused (unknown, bundled or pip-installed, or Hermes was updated under this process:
    new plugin code must not load into a pre-update process, the same rule the auto-update tick keeps).
    Whether the reload took is the plugin row's ``load_state`` read afterwards, never this reply.

    The activation re-reads every installed plugin, so it holds every installed plugin's update lock
    (a busy one refuses: nothing changed), drops their bytecode (an edit that keeps a file's size and
    timestamp would otherwise import the old ``.pyc``), and reconnects the plugin's own MCP servers,
    whose connected processes keep running the code they started with."""
    from contextlib import ExitStack

    from gateway.code_skew import detect_code_skew
    from hermes_cli import plugins_cmd
    from hermes_cli.plugins import get_plugin_manager
    from hermes_cli.plugins_auto_update import plugin_update_lock
    from hermes_cli.plugins_cmd_update import _clear_plugin_bytecode
    from hermes_cli.plugins_revision import UNTRACKED_SOURCES

    found = plugins_cmd._find_plugin_entry(name)
    if found is None:
        return {"ok": False, "error": f"Plugin '{name}' is not installed."}
    source, key = found[3], found[5]
    if source in UNTRACKED_SOURCES:
        return {"ok": False, "error": f"Plugin '{key}' is {'part of Hermes' if source == 'bundled' else 'pip-installed'}; "
                                     "it loads new code when the process that runs it restarts."}
    if detect_code_skew() is not None:
        return {"ok": False, "error": CODE_SKEW_REFUSAL}
    servers = frozenset(server for server, owner in list(get_plugin_manager()._portable_mcp_server_plugins.items())
                        if owner == key)
    # The install targets the updater locks (a category plugin's leaf, never its category directory),
    # one per lock name, in lock-name order.
    root = plugins_cmd._plugins_dir().resolve()
    targets = {Path(entry[4]).name: Path(entry[4]) for entry in plugins_cmd._discover_all_plugins()
               if entry[4] and Path(entry[4]).resolve().is_relative_to(root)}
    trees = [targets[lock_name] for lock_name in sorted(targets)]
    try:
        with ExitStack() as locks:
            for tree in trees:  # one order for every reload, so two never wait on each other
                locks.enter_context(plugin_update_lock(tree))
            for tree in trees:
                _clear_plugin_bytecode(tree)
            return {"ok": True, "name": key, **activate_plugin_now(key, restart_mcp=servers)}
    except plugins_cmd.PluginOperationError as exc:  # another updater holds one of them
        return {"ok": False, "error": str(exc)}


def reload_running_gateway(*, restart_mcp: frozenset[str] = frozenset()) -> Optional[dict[str, Any]]:
    """Ask the gateway serving this profile (its own socket, else the multiplexer's for a served
    secondary) to force plugin re-discovery, so an enable loads and a disable unloads in the running
    gateway now (and to reconnect the ``restart_mcp`` servers). The ``reload-plugins`` answer, or None
    when no gateway answered."""
    try:
        from gateway.control_socket import reload_gateway_plugins
        from hermes_constants import get_default_hermes_root, get_hermes_home
        home = Path(get_hermes_home())
        extra: dict[str, Any] = {"restart_mcp": restart_mcp} if restart_mcp else {}
        answer = reload_gateway_plugins(home, **extra)
        if answer is None:
            root = Path(get_default_hermes_root())
            if root.resolve() != home.resolve():  # a served secondary: the multiplexer's socket
                answer = reload_gateway_plugins(root, profile_home=home, **extra)
        return answer
    except Exception:
        logger.debug("gateway reload-plugins nudge failed", exc_info=True)
        return None


def gateway_reload_hint(answer: Optional[dict[str, Any]], name: str) -> str:
    """One honest sentence after disabling plugin ``name``, a change only the gateway's re-discovery
    applies (an open session stops running its commands at once). Callbacks the plugin already
    wired into platform adapters outlive a reload (the plugin guide), so a restart still ends those."""
    if answer and answer.get("reloaded"):
        return (f"The running gateway reloaded its plugins and unloaded {name}; platform hooks it already "
                "wired up stay until a gateway restart (hermes gateway restart).")
    if answer is not None:  # a gateway answered and refused: say so, with its reason
        return (f"The running gateway refused to reload its plugins: {answer.get('error') or 'no reason given'}.\n"
                "Only the saved config changed; restart the gateway serving this profile to apply it:\n"
                "  hermes gateway restart")
    return ("No running gateway answered. If one is running, restart it for this to take effect:\n"
            "  hermes gateway restart")


def load_and_go_live(name: str) -> Optional[dict[str, Any]]:
    """Force-rediscover plugins in THIS process under the caller's profile scope, connect ``name``'s
    MCP servers and hand them (and its skills) to this profile's open chats with a turn note. Returns
    the activation summary with ``live_now: {mcp_servers, skills}``; ``deferred`` then keeps only what
    waits for the next session (Python ``tools``, ``prompt``). None when the plugin did not load, except
    a load that failed on a dependency this process cannot import: that returns the
    :func:`dependency_blocked_summaries` entry, so the caller asks for a restart."""
    # A forced rediscovery unloads every plugin before it loads them again, which drops their server
    # configs, skills and liveness declarations for the length of the pass. Two installs finishing
    # together (one card, two rows) each go live; the second one's pass must not run while the first
    # reads or connects, or the first plugin comes up with no tools. One go-live at a time.
    with _GO_LIVE_LOCK:
        return _go_live(name)[0]


def go_live_outcome(name: str) -> tuple[Optional[dict[str, Any]], bool]:
    """:func:`load_and_go_live` plus whether the plugin's load failed in that same pass (discovery
    raised, or the plugin was found with a load error). False when no summary is expected, such as a
    deferred bundled platform."""
    with _GO_LIVE_LOCK:
        return _go_live(name)


def _go_live(name: str) -> tuple[Optional[dict[str, Any]], bool]:
    from hermes_cli.plugins_activation_live import connect_plugin_mcp, live_notice, plugin_skills
    try:
        from hermes_cli.plugins import _join_background_discovery, get_plugin_manager
        _join_background_discovery()
        manager = get_plugin_manager()
        # Other forced passes (a reload-plugins verb, the dashboard) do not take the go-live lock, so the
        # reads share the discovery lock with the pass that produced them.
        with manager._discovery_lock:
            manager.discover_and_load(force=True)
            activation = find_activation(activation_summaries(manager), name)
            blocked = None if activation else find_activation(dependency_blocked_summaries(manager), name)
            failed = activation is None and _plugin_load_failed(manager, name)
            portable = manager.get_portable_mcp_servers()
            skills = plugin_skills(activation["key"]) if activation else []
    except Exception:
        logger.debug("in-process plugin reload after change to %r failed", name, exc_info=True)
        return None, True
    remount = _remount_dashboard_apis()
    if activation is None:
        return blocked, failed
    servers = connect_plugin_mcp(activation, portable)
    live_now: dict[str, Any] = {"mcp_servers": servers, "skills": skills}
    if remount["remounted"]:
        live_now["dashboard_apis"] = remount["remounted"]
    activation["live_now"] = live_now
    if remount["failed"]:
        activation["dashboard_api_failed"] = remount["failed"]
    activation["deferred"] = {k: v for k, v in (activation.get("deferred") or {}).items() if k != "mcp_servers"}
    import sys
    server = sys.modules.get("tui_gateway.server")  # loaded == this process hosts chats
    note = live_notice(activation)
    if server is not None and (servers or note):
        from hermes_constants import get_hermes_home
        try:
            server.refresh_plugin_sessions(Path(get_hermes_home()), activation["key"], note)
        except Exception:
            logger.warning("open chats were not refreshed after activating %r", name, exc_info=True)
    return activation, False


def _remount_dashboard_apis() -> dict[str, list[str]]:
    """In the process hosting the dashboard app: remount the ``/api/plugins/<name>/`` routes of every
    plugin whose dashboard code changed (the plugin just updated), so they serve the new version now.
    ``{"remounted": [names], "failed": [names]}``; empty lists anywhere else. Never raises."""
    import sys
    if "hermes_cli.web_server" not in sys.modules:
        return {"remounted": [], "failed": []}
    from hermes_cli.web_server_plugin_remount import remount_updated_plugin_apis
    return remount_updated_plugin_apis()


def _serve_backend_record():
    """The host-owner record, else the Desktop child's (a Desktop-only box has no host owner)."""
    from gateway import host_rendezvous as hr
    for role in (hr.ROLE_SERVE, hr.ROLE_DESKTOP_SERVE):
        record = hr.read_record(role)
        if record is not None and record.port and hr.record_token_is_consistent(record):
            return record
    return None


def notify_serve_backend(name: str, home: Path) -> Optional[dict[str, Any]]:
    """Ask the running dashboard / Desktop backend (``hermes serve``, found through its host record) to
    run :func:`load_and_go_live` for ``name`` in ``home``. None when no backend is discovered;
    ``{"ok": False, "error": ...}`` when the attempt fails. Never raises."""
    try:
        import json
        import urllib.request
        from gateway import host_rendezvous as hr
        from hermes_cli.url_utils import format_url_host
        record = _serve_backend_record()
        if record is None:
            return None
        token = hr.read_token(record.role)
        request = urllib.request.Request(
            f"http://{format_url_host(hr.dial_host(record))}:{record.port}"
            "/api/dashboard/agent-plugins/activate",
            data=json.dumps({"name": name, "home": str(home)}).encode("utf-8"), method="POST",
            headers={"Content-Type": "application/json", "X-Hermes-Session-Token": token})
        with urllib.request.urlopen(request, timeout=60) as response:
            result = json.loads(response.read().decode("utf-8"))
            if not isinstance(result, dict):
                raise ValueError("Invalid backend activation response")
            return result
    except HTTPError as exc:
        error = f"HTTP {exc.code}"
        exc.close()
    except Exception as exc:  # health: allow BLE001 -- best-effort boundary; tracebacks can expose credentials
        error = type(exc).__name__
    # Response bodies and exception messages can contain credentials or private URLs.
    logger.warning("serve backend activation for %r failed: %s", name, error)
    return {"ok": False, "error": error}


def _gateway_present() -> bool:
    """A gateway runs for this profile (its own, or the multiplexer serving it from the root), or a
    gateway service is installed for it."""
    from gateway.status import get_running_pid
    from hermes_cli.gateway import _installed_service_kind
    from hermes_constants import get_default_hermes_root, get_hermes_home
    homes = {Path(get_hermes_home()).resolve(), Path(get_default_hermes_root()).resolve()}
    return (any(get_running_pid(home / "gateway.pid", cleanup_stale=False) for home in homes)
            or _installed_service_kind() is not None)


_RESTART_LINES = {"gateway": "  hermes gateway restart",
                  "backend": "  quit and reopen the Hermes desktop app (or restart hermes dashboard)"}


def dependency_restart_hint(missing: list[str], processes: list[str]) -> str:
    """What to do when running processes cannot import a plugin's dependencies: one restart line per
    process that reported the gap (``gateway`` / ``backend``), never one that can already import them."""
    from hermes_cli.plugins_loader import installed_in_selected_environment
    deps = ", ".join(missing)
    restart = "\n".join(_RESTART_LINES[p] for p in processes)
    if installed_in_selected_environment(missing):
        return (f"Its Python dependencies ({deps}) were installed after the running gateway or dashboard "
                "started, and a running process never switches dependency environments. Restart them to "
                f"load the plugin:\n{restart}")
    return f"Its Python dependencies ({deps}) are not installed. Run hermes pm repair, then restart:\n{restart}"


def report_activation(console, name: str) -> None:
    """After a CLI install/enable: load *name* where it can go live now (:func:`activate_plugin_now`)
    and print :func:`activation_hint`, or nothing when there is nothing to say."""
    if hint := activation_hint(activate_plugin_now(name, in_process=False)):
        console.print(f"[dim]{hint}[/dim]")


def activation_hint(result: dict[str, Any]) -> str:
    """One honest sentence for CLI surfaces from an :func:`activate_plugin_now` result; empty when
    there is nothing to say."""
    act = result.get("activation") or {}
    live = act.get("live_now") or {}
    connected = [s for s in live.get("mcp_servers") or () if s.get("connected")]
    lines = []
    if connected or live.get("skills"):
        tools = sum(len(s.get("tools") or ()) for s in connected)
        lines.append(f"Live in open chats now: {tools} MCP tools, {len(live.get('skills') or ())} skills.")
    lines.extend(f"MCP server {s['name']} not connected: {s.get('error') or 'unknown error'}"
                 for s in live.get("mcp_servers") or () if not s.get("connected"))
    has_activation_details = bool(lines)
    if result.get("backend_error"):
        lines.insert(0, f"Dashboard / Desktop backend activation failed: {result['backend_error']}. "
                     "Restart that backend to load the plugin.")
    if missing := act.get("missing_dependencies"):
        return "\n".join([*lines, dependency_restart_hint(missing, act.get("missing_in") or [])])
    if failed := act.get("dashboard_api_failed"):
        lines.append(f"The updated dashboard API of {', '.join(failed)} failed to load; "
                     "the previous version keeps serving.")
    if error := act.get("load_error"):
        return "\n".join([*lines, f"The updated provider plugin failed to load ({error}); "
                                  "the previous version keeps serving."])
    if not result.get("gateway_reloaded"):
        # Live in open chats, or no gateway runs or is installed for this profile (first-time setup):
        # a messaging gateway that starts later loads it at boot, so a restart applies to nothing.
        if has_activation_details or not _gateway_present():
            return "\n".join(lines)
        return "\n".join([*lines, "Restart the gateway for the plugin to take effect:\n  hermes gateway restart"])
    now, deferred = act.get("activated_now") or {}, act.get("deferred") or {}
    parts = []
    if now:
        now_labels = {"provider": "model provider (new sessions use this version)"}
        parts.append("active in the running gateway now: " + ", ".join(now_labels.get(k, k) for k in sorted(now)))
    if deferred:
        labels: dict[str, str] = {"tools": "tools (next session)", "prompt": "system prompt (next session)",
                                  "mcp_servers": "MCP servers (next session)"}
        parts.append("deferred: " + ", ".join(labels.get(k, k) for k in sorted(deferred)))
    if restarted := result.get("platforms_restarted"):
        parts.append("platform adapters restarted on the new version: " + ", ".join(restarted))
    if not parts:
        if result.get("backend_error"):
            return "\n".join([*lines, "Gateway reloaded plugins."])
        return "\n".join([*lines, "Gateway reloaded plugins; nothing of this plugin needs a session or restart."])
    return "\n".join([*lines, "Gateway reloaded plugins — " + "; ".join(parts) + "."])

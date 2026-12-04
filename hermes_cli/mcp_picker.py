"""Minimal interactive `/mcp` CLI picker (server list -> server actions -> tool checklist).

Pure state/action helpers stay separate from terminal I/O so both interactive terminals and
contract tests drive the same state machine.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass, replace
from typing import Callable, Literal, Sequence

logger = logging.getLogger(__name__)

ServerStatus = Literal["ready", "auth_required", "parked", "disabled", "failed"]
ViewMode = Literal["servers", "detail", "tools"]


@dataclass(frozen=True)
class PickerTool:
    name: str
    description: str
    enabled: bool = True
    destructive: bool = False


@dataclass(frozen=True)
class PickerServer:
    name: str
    transport: Literal["http", "stdio"]
    target: str
    status: ServerStatus
    plugin: str | None = None
    auth_mode: Literal["none", "bearer", "oauth"] = "none"
    enabled: bool = True
    tool_count: int = 0
    tools: tuple[PickerTool, ...] = ()

    @property
    def display_title(self) -> str:
        return f"plugin:{self.plugin}:{self.name}" if self.plugin else self.name

    @property
    def enabled_tool_count(self) -> int:
        if self.tools:
            return sum(1 for t in self.tools if t.enabled)
        return self.tool_count


@dataclass(frozen=True)
class PickerState:
    mode: ViewMode = "servers"
    servers: tuple[PickerServer, ...] = ()
    selected_server_idx: int = 0
    selected_action_idx: int = 0
    selected_tool_idx: int = 0
    filter_text: str = ""
    filtering: bool = False
    status_line: str = ""


def filtered_servers(state: PickerState) -> list[PickerServer]:
    query = state.filter_text.strip().lower()
    if not query:
        return list(state.servers)
    return [
        srv
        for srv in state.servers
        if query in srv.display_title.lower() or query in srv.target.lower() or query in srv.status.lower()
    ]


def current_server(state: PickerState) -> PickerServer | None:
    rows = filtered_servers(state)
    if not rows:
        return None
    idx = max(0, min(state.selected_server_idx, len(rows) - 1))
    return rows[idx]


def server_actions(srv: PickerServer) -> list[tuple[str, str]]:
    """Return the minimal context-sensitive action list for one MCP server."""
    if not srv.enabled or srv.status == "disabled":
        return [("enable", "Enable"), ("back", "Back")]
    if srv.status == "auth_required":
        return [("authenticate", "Authenticate"), ("disable", "Disable"), ("back", "Back")]
    if srv.status in ("parked", "failed"):
        return [("reconnect", "Reconnect"), ("disable", "Disable"), ("back", "Back")]
    total = len(srv.tools) or srv.tool_count
    count_label = f" ({srv.enabled_tool_count}/{total} enabled)" if total else ""
    actions: list[tuple[str, str]] = [
        ("tools", f"View tools{count_label}"),
        ("reconnect", "Reconnect"),
        ("disable", "Disable"),
    ]
    if srv.auth_mode == "oauth":
        actions.append(("deauthenticate", "Deauthenticate"))
    actions.append(("back", "Back"))
    return actions


def replace_server(servers: tuple[PickerServer, ...], updated: PickerServer) -> tuple[PickerServer, ...]:
    return tuple(updated if s.name == updated.name else s for s in servers)


def format_padded_column(text: str, width: int, *, style_prefix: str = "", style_suffix: str = "") -> str:
    """Pad plain text BEFORE wrapping in ANSI codes so selected rows never shift left."""
    plain = text if len(text) <= width else text[: max(1, width - 1)] + "…"
    padded = f"{plain:<{width}}"
    return f"{style_prefix}{padded}{style_suffix}" if style_prefix else padded


def _derive_status(enabled: bool, runtime_row: dict | None, *, auth_mode: str, has_tokens: bool) -> ServerStatus:
    if not enabled:
        return "disabled"
    if runtime_row:
        if runtime_row.get("needs_auth"):
            return "auth_required"
        if runtime_row.get("connected"):
            return "ready"
        raw = str(runtime_row.get("status") or "").lower()
        if "park" in raw:
            return "parked"
        if "fail" in raw or "error" in raw:
            return "failed"
    if auth_mode == "oauth" and not has_tokens:
        return "auth_required"
    return "ready"


def load_picker_servers() -> tuple[PickerServer, ...]:
    """Snapshot all configured + plugin MCP servers and their live runtime status."""
    from agent.redact import redact_sensitive_text
    from hermes_cli.mcp_config import _get_mcp_servers, _oauth_tokens_present, server_configs_with_sources
    from tools.mcp.discovery import get_mcp_status
    from tools.mcp.state import mcp_server_enabled

    servers_cfg, plugins = server_configs_with_sources(_get_mcp_servers())
    runtime_rows = {row["name"]: row for row in get_mcp_status(servers_cfg, include_runtime=True)}

    items: list[PickerServer] = []
    for name in sorted(servers_cfg):
        cfg = servers_cfg[name]
        is_http = bool(cfg.get("url"))
        raw_target = str(cfg.get("url") or cfg.get("command") or "")
        if not is_http and isinstance(cfg.get("args"), list) and cfg["args"]:
            raw_target = f"{raw_target} {' '.join(str(a) for a in cfg['args'])}"
        target = redact_sensitive_text(raw_target, force=True, redact_url_credentials=True)
        auth = str(cfg.get("auth") or "").lower()
        auth_mode: Literal["none", "bearer", "oauth"] = (
            "oauth" if auth == "oauth" else ("bearer" if cfg.get("headers") else "none")
        )
        enabled = mcp_server_enabled(cfg)
        rt = runtime_rows.get(name)
        status = _derive_status(
            enabled,
            rt,
            auth_mode=auth_mode,
            has_tokens=_oauth_tokens_present(name) if auth_mode == "oauth" else False,
        )
        items.append(
            PickerServer(
                name=name,
                transport="http" if is_http else "stdio",
                target=target,
                status=status,
                plugin=plugins.get(name),
                auth_mode=auth_mode,
                enabled=enabled,
                tool_count=int(rt.get("tools") or 0) if rt else 0,
            )
        )
    return tuple(items)


def load_server_tools(server_name: str) -> tuple[tuple[PickerTool, ...], str | None]:
    """Read live-first tools for ``server_name`` overlaid with current include/exclude filters."""
    from hermes_cli.mcp_config import _get_mcp_servers, probe_or_live_mcp_server, server_configs_with_sources
    from tools.mcp.schema import matches_name_filter

    servers_cfg, _plugins = server_configs_with_sources(_get_mcp_servers())
    cfg = servers_cfg.get(server_name)
    if not isinstance(cfg, dict):
        return (), f"Server '{server_name}' not found."
    res = probe_or_live_mcp_server(server_name, cfg, refresh=False)
    if not res.get("ok"):
        return (), str(res.get("error") or f"Could not read tools for '{server_name}'.")
    tools_cfg = cfg.get("tools") if isinstance(cfg.get("tools"), dict) else {}
    include_raw = tools_cfg.get("include")
    exclude_raw = tools_cfg.get("exclude")
    include_set = {str(p) for p in include_raw} if isinstance(include_raw, list) else None
    exclude_set = {str(p) for p in exclude_raw or []} or None

    rows: list[PickerTool] = []
    for entry in res.get("tools") or []:
        tname = str(entry.get("name") or "")
        if not tname:
            continue
        if include_set is not None:
            enabled = matches_name_filter(tname, include_set)
        elif exclude_set:
            enabled = not matches_name_filter(tname, exclude_set)
        else:
            enabled = True
        ann = entry.get("annotations") if isinstance(entry.get("annotations"), dict) else {}
        rows.append(
            PickerTool(
                name=tname,
                description=str(entry.get("description") or "").splitlines()[0][:64] if entry.get("description") else "",
                enabled=enabled,
                destructive=bool(ann.get("destructiveHint")),
            )
        )
    return tuple(rows), None


def _reconcile_live_session(live_agent=None) -> None:
    """Apply config changes to the live MCP runtime and optional active agent."""
    try:
        from agent.tool_snapshot import refresh_agent_mcp_tools, reprobe_tool_availability
        from tools.mcp.runtime import reconcile_mcp_servers_with_config, refresh_live_mcp_server_tools

        reconcile_mcp_servers_with_config()
        refresh_live_mcp_server_tools()
        reprobe_tool_availability()
        if live_agent is not None:
            refresh_agent_mcp_tools(live_agent, quiet_mode=True)
    except Exception:
        logger.debug("MCP picker live reconcile skipped", exc_info=True)


def persist_tool_toggle(server_name: str, tools: Sequence[PickerTool], *, live_agent=None) -> str:
    """Persist updated tool checkboxes for a config or plugin server and hot-reconcile."""
    from hermes_cli.mcp_config import save_mcp_server_tools_filter

    disabled = [t.name for t in tools if not t.enabled]
    if not disabled:
        save_mcp_server_tools_filter(server_name, include=None, exclude=None)
    elif len(disabled) == len(tools):
        save_mcp_server_tools_filter(server_name, include=[], exclude=None)
    else:
        save_mcp_server_tools_filter(server_name, include=None, exclude=disabled)
    _reconcile_live_session(live_agent)
    enabled_count = len(tools) - len(disabled)
    return f"Saved {server_name}: {enabled_count}/{len(tools)} tools enabled"


def execute_server_action(server_name: str, action: str, *, live_agent=None) -> str:
    """Run one server-level action (enable, disable, reconnect, authenticate, deauthenticate)."""
    from types import SimpleNamespace

    from hermes_cli.mcp_config import cmd_mcp_login, save_mcp_server_enabled
    from tools.mcp.auth.coordinator import get_manager
    from tools.mcp.discovery import retry_mcp_connections_now
    from tools.mcp.runtime import reconnect_mcp_server, wake_disconnected_mcp_servers

    if action == "enable":
        save_mcp_server_enabled(server_name, True)
        retry_mcp_connections_now()
        _reconcile_live_session(live_agent)
        return f"Enabled '{server_name}'"
    if action == "disable":
        save_mcp_server_enabled(server_name, False)
        _reconcile_live_session(live_agent)
        return f"Disabled '{server_name}'"
    if action == "reconnect":
        retry_mcp_connections_now()
        if not reconnect_mcp_server(server_name):
            wake_disconnected_mcp_servers()
        _reconcile_live_session(live_agent)
        return f"Reconnected '{server_name}'"
    if action == "deauthenticate":
        get_manager().remove(server_name)
        _reconcile_live_session(live_agent)
        return f"Cleared OAuth tokens for '{server_name}'"
    if action == "authenticate":
        cmd_mcp_login(SimpleNamespace(name=server_name, flow=None))
        _reconcile_live_session(live_agent)
        return f"Authenticated '{server_name}'"
    return ""


def _status_plain_and_style(status: ServerStatus) -> tuple[str, str]:
    table: dict[ServerStatus, tuple[str, str]] = {
        "ready": ("● connected", "\x1b[32m"),
        "auth_required": ("⚠ needs sign-in", "\x1b[33m"),
        "parked": ("⏸ parked", "\x1b[35m"),
        "disabled": ("○ disabled", "\x1b[2m"),
        "failed": ("✖ failed", "\x1b[31m"),
    }
    return table[status]


def render_frame_lines(state: PickerState) -> list[str]:
    """Render one frame as ANSI lines with plain-width padding before colorization."""
    bold, dim, blue, green, red, cyan, reset = (
        "\x1b[1m",
        "\x1b[2m",
        "\x1b[94m",
        "\x1b[32m",
        "\x1b[31m",
        "\x1b[36m",
        "\x1b[0m",
    )
    rule = f"{dim}{'─' * 76}{reset}"
    srv = current_server(state)
    lines = [rule]

    if state.mode == "detail" and srv is not None:
        st_text, st_color = _status_plain_and_style(srv.status)
        target_label = "URL:" if srv.transport == "http" else "Command:"
        lines.extend([
            f"{bold}{srv.display_title}{reset}",
            f"{dim}MCP server{reset}",
            "",
            f"{format_padded_column('Status:', 9)}{st_color}{st_text}{reset}",
            f"{format_padded_column(target_label, 9)}{srv.target}",
        ])
        if srv.plugin:
            lines.append(f"{format_padded_column('Plugin:', 9)}{srv.plugin}")
        lines.append("")
        acts = server_actions(srv)
        idx = max(0, min(state.selected_action_idx, len(acts) - 1))
        for i, (_, label) in enumerate(acts):
            if i == idx:
                lines.append(f"{blue}› {label}{reset}")
            else:
                lines.append(f"  {label}")
        lines.extend(["", f"{dim}↑/↓ to navigate · Enter to select · Esc to go back{reset}"])

    elif state.mode == "tools" and srv is not None:
        lines.extend([
            f"{bold}{srv.display_title}{reset}  {dim}› Tools ({srv.enabled_tool_count}/{len(srv.tools)} enabled){reset}",
            f"{dim}Changes apply immediately with zero reconnects{reset}",
            "",
        ])
        idx = max(0, min(state.selected_tool_idx, max(0, len(srv.tools) - 1)))
        for i, tool in enumerate(srv.tools):
            sel = i == idx
            caret = f"{blue}›{reset} " if sel else "  "
            box = f"{green}[✔]{reset}" if tool.enabled else f"{dim}[ ]{reset}"
            name_col = format_padded_column(
                tool.name,
                24,
                style_prefix=blue if sel else ("" if tool.enabled else dim),
                style_suffix=reset if (sel or not tool.enabled) else "",
            )
            tag = f" {red}destructive{reset}" if tool.destructive else ""
            lines.append(f"{caret}{box} {name_col} {dim}{tool.description}{reset}{tag}")
        lines.extend(["", f"{dim}↑/↓ to navigate · Space/Enter to toggle · Esc to go back{reset}"])

    else:
        rows = filtered_servers(state)
        lines.extend([
            f"{bold}MCP servers{reset}",
            f"{dim}Manage configured and plugin MCP servers{reset}",
            "",
        ])
        if state.filtering or state.filter_text:
            lines.extend([f"{cyan}/ {state.filter_text}{'▌' if state.filtering else ''}{reset}", ""])
        if not rows:
            lines.append(f"  {dim}No MCP servers found.{reset}")
        else:
            name_width = max(18, min(32, max(len(r.display_title) for r in rows) + 2))
            for i, row in enumerate(rows):
                sel = i == state.selected_server_idx
                caret = f"{blue}›{reset} " if sel else "  "
                name_col = format_padded_column(
                    row.display_title,
                    name_width,
                    style_prefix=blue if sel else "",
                    style_suffix=reset if sel else "",
                )
                st_text, st_color = _status_plain_and_style(row.status)
                st_col = format_padded_column(st_text, 17, style_prefix=st_color, style_suffix=reset)
                tools_col = (
                    f"{row.enabled_tool_count}/{len(row.tools) or row.tool_count} tools"
                    if row.status == "ready" and (row.tools or row.tool_count)
                    else ""
                )
                lines.append(f"{caret}{name_col} {st_col} {dim}{tools_col}{reset}")
        lines.extend(["", f"{dim}↑/↓ to navigate · Enter to select · / to filter · Esc/q to close{reset}"])

    if state.status_line:
        lines.extend(["", rule, f"{cyan}↳ {state.status_line}{reset}"])
    return lines


def _read_raw_key() -> str:
    import termios
    import tty

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
        if ch == "\x1b":
            seq = sys.stdin.read(2) if sys.stdin.isatty() else ""
            if seq == "[A":
                return "UP"
            if seq == "[B":
                return "DOWN"
            return "ESC"
        return ch
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def _step_filter_key(state: PickerState, key: str) -> tuple[PickerState, bool]:
    if key == "\x03":
        return state, True
    if key in ("\r", "\n", "ESC"):
        return replace(state, filtering=False, selected_server_idx=0), False
    if key in ("\x7f", "\b"):
        return replace(state, filter_text=state.filter_text[:-1], selected_server_idx=0), False
    if len(key) == 1 and key.isprintable():
        return replace(state, filter_text=state.filter_text + key, selected_server_idx=0), False
    return state, False


def _step_move(state: PickerState, srv: PickerServer, rows: list[PickerServer], delta: int) -> PickerState:
    if state.mode == "servers":
        return replace(state, selected_server_idx=(state.selected_server_idx + delta) % len(rows))
    if state.mode == "detail":
        acts = server_actions(srv)
        return replace(state, selected_action_idx=(state.selected_action_idx + delta) % len(acts))
    if state.mode == "tools" and srv.tools:
        return replace(state, selected_tool_idx=(state.selected_tool_idx + delta) % len(srv.tools))
    return state


def _step_back(state: PickerState) -> PickerState:
    if state.mode == "tools":
        return replace(state, mode="detail", selected_tool_idx=0)
    if state.mode == "detail":
        return replace(state, mode="servers", selected_action_idx=0)
    if state.filter_text:
        return replace(state, filter_text="", selected_server_idx=0)
    return state


def _step_detail_enter(
    state: PickerState,
    srv: PickerServer,
    *,
    live_agent,
    load_servers_fn: Callable[[], tuple[PickerServer, ...]],
    load_tools_fn: Callable[[str], tuple[tuple[PickerTool, ...], str | None]],
    run_action_fn: Callable[..., str],
) -> PickerState:
    acts = server_actions(srv)
    idx = max(0, min(state.selected_action_idx, len(acts) - 1))
    act_key = acts[idx][0]
    if act_key == "back":
        return replace(state, mode="servers", selected_action_idx=0)
    if act_key == "tools":
        loaded_tools, err = load_tools_fn(srv.name)
        if err:
            return replace(state, status_line=err)
        if not loaded_tools:
            return replace(state, status_line=f"No tools reported by '{srv.display_title}'.")
        updated_srv = replace(srv, tools=loaded_tools, tool_count=len(loaded_tools))
        return replace(
            state,
            mode="tools",
            selected_tool_idx=0,
            servers=replace_server(state.servers, updated_srv),
            status_line="",
        )
    msg = run_action_fn(srv.name, act_key, live_agent=live_agent)
    refreshed = load_servers_fn()
    new_idx = next((i for i, s in enumerate(refreshed) if s.name == srv.name), 0)
    return replace(state, servers=refreshed, selected_server_idx=new_idx, selected_action_idx=0, status_line=msg)


def _step_picker_key(
    state: PickerState,
    key: str,
    *,
    live_agent,
    load_servers_fn: Callable[[], tuple[PickerServer, ...]],
    load_tools_fn: Callable[[str], tuple[tuple[PickerTool, ...], str | None]],
    run_action_fn: Callable[..., str],
    save_tools_fn: Callable[..., str],
) -> tuple[PickerState, bool]:
    if state.filtering:
        return _step_filter_key(state, key)
    if key == "\x03" or (key in ("q", "ESC") and state.mode == "servers" and not state.filter_text):
        return state, True
    if key == "/" and state.mode == "servers":
        return replace(state, filtering=True), False
    if key == "ESC":
        return _step_back(state), False

    rows = filtered_servers(state)
    srv = current_server(state)
    if srv is None:
        return state, False
    if key in ("UP", "k"):
        return _step_move(state, srv, rows, -1), False
    if key in ("DOWN", "j"):
        return _step_move(state, srv, rows, 1), False
    if state.mode == "tools" and key in (" ", "\r", "\n") and srv.tools:
        idx = max(0, min(state.selected_tool_idx, len(srv.tools) - 1))
        updated_tools = tuple(replace(t, enabled=not t.enabled) if i == idx else t for i, t in enumerate(srv.tools))
        msg = save_tools_fn(srv.name, updated_tools, live_agent=live_agent)
        updated_srv = replace(srv, tools=updated_tools, tool_count=len(updated_tools))
        return replace(state, servers=replace_server(state.servers, updated_srv), status_line=msg), False
    if key in ("\r", "\n"):
        if state.mode == "servers":
            return replace(state, mode="detail", selected_action_idx=0, status_line=""), False
        if state.mode == "detail":
            return _step_detail_enter(
                state,
                srv,
                live_agent=live_agent,
                load_servers_fn=load_servers_fn,
                load_tools_fn=load_tools_fn,
                run_action_fn=run_action_fn,
            ), False
    return state, False


def run_mcp_picker(
    *,
    live_agent=None,
    read_key: Callable[[], str] | None = None,
    load_servers_fn: Callable[[], tuple[PickerServer, ...]] = load_picker_servers,
    load_tools_fn: Callable[[str], tuple[tuple[PickerTool, ...], str | None]] = load_server_tools,
    run_action_fn: Callable[..., str] = execute_server_action,
    save_tools_fn: Callable[..., str] = persist_tool_toggle,
) -> int:
    """Run the minimal interactive `/mcp` picker in the current terminal."""
    if read_key is None and not (sys.stdin.isatty() and sys.stdout.isatty()):
        from hermes_cli.mcp_config import cmd_mcp_list

        cmd_mcp_list(None)
        return 0

    key_reader = read_key or _read_raw_key
    state = PickerState(servers=load_servers_fn())

    while True:
        sys.stdout.write("\x1b[2J\x1b[H" + "\n".join(render_frame_lines(state)) + "\n")
        sys.stdout.flush()
        try:
            key = key_reader()
        except (KeyboardInterrupt, EOFError):
            break
        state, should_exit = _step_picker_key(
            state,
            key,
            live_agent=live_agent,
            load_servers_fn=load_servers_fn,
            load_tools_fn=load_tools_fn,
            run_action_fn=run_action_fn,
            save_tools_fn=save_tools_fn,
        )
        if should_exit:
            break
    return 0

"""Minimal interactive `/mcp` CLI picker built on ``hermes_cli.curses_ui``.

Server list (with ``/`` search) -> context-sensitive server actions -> tool checklist.
"""

from __future__ import annotations

import logging
import re
import sys
import unicodedata
from dataclasses import dataclass
from typing import Callable, Literal, Sequence

logger = logging.getLogger(__name__)

ServerStatus = Literal["connected", "configured", "connecting", "lazy", "auth_required", "parked", "disabled", "failed"]

_ANSI_ESCAPE_RE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])")


def sanitize_display_text(text: str, *, max_chars: int | None = None) -> str:
    """Strip terminal escape sequences and control/bidi characters from untrusted MCP display text."""
    cleaned = _ANSI_ESCAPE_RE.sub("", str(text or ""))
    first_line = cleaned.splitlines()[0] if cleaned else ""
    safe = "".join(
        " " if ch == "\t" else ch
        for ch in first_line
        if unicodedata.category(ch) not in ("Cc", "Cf")
    ).strip()
    if max_chars is not None and len(safe) > max_chars:
        return safe[: max(1, max_chars - 1)] + "…"
    return safe


@dataclass(frozen=True)
class PickerTool:
    name: str
    display_name: str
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
    has_tokens: bool = False

    @property
    def display_title(self) -> str:
        raw = f"plugin:{self.plugin}:{self.name}" if self.plugin else self.name
        return sanitize_display_text(raw, max_chars=48)


def format_padded_column(text: str, width: int) -> str:
    """Pad plain text to an exact visible width before styling."""
    plain = text if len(text) <= width else text[: max(1, width - 1)] + "…"
    return f"{plain:<{width}}"


def server_actions(srv: PickerServer) -> list[tuple[str, str]]:
    """Return the minimal context-sensitive action list for one MCP server."""
    if not srv.enabled or srv.status == "disabled":
        return [("enable", "Enable"), ("back", "Back")]
    if srv.status == "auth_required":
        return [("authenticate", "Authenticate"), ("disable", "Disable"), ("back", "Back")]
    if srv.status in ("parked", "failed"):
        acts: list[tuple[str, str]] = [("reconnect", "Reconnect"), ("disable", "Disable")]
        if srv.auth_mode == "oauth":
            acts.insert(1, ("authenticate", "Authenticate"))
        acts.append(("back", "Back"))
        return acts

    count_label = f" ({srv.tool_count} live)" if srv.status == "connected" and srv.tool_count else ""
    actions: list[tuple[str, str]] = [
        ("tools", f"View tools{count_label}"),
        ("reconnect", "Reconnect"),
        ("disable", "Disable"),
    ]
    if srv.auth_mode == "oauth":
        if srv.has_tokens:
            actions.append(("deauthenticate", "Deauthenticate"))
        else:
            actions.append(("authenticate", "Authenticate"))
    actions.append(("back", "Back"))
    return actions


def _derive_status(
    enabled: bool,
    runtime_row: dict | None,
    *,
    has_tokens: bool,
    explicit_oauth: bool,
) -> ServerStatus:
    if not enabled:
        return "disabled"
    if runtime_row:
        if runtime_row.get("needs_auth"):
            return "auth_required"
        if runtime_row.get("connected"):
            return "connected"
        raw = str(runtime_row.get("status") or "").lower()
        if "park" in raw:
            return "parked"
        if "fail" in raw or "error" in raw:
            return "failed"
        if "connect" in raw:
            return "connecting"
        if "lazy" in raw:
            return "lazy"
        if "config" in raw:
            return "configured"
    if explicit_oauth and not has_tokens:
        return "auth_required"
    return "configured"


def _status_display(status: ServerStatus) -> tuple[str, str | None]:
    table: dict[ServerStatus, tuple[str, str | None]] = {
        "connected": ("● connected", "green"),
        "configured": ("◦ configured", "dim"),
        "connecting": ("◐ connecting", "yellow"),
        "lazy": ("◦ lazy", "dim"),
        "auth_required": ("⚠ needs sign-in", "yellow"),
        "parked": ("⏸ parked", "yellow"),
        "disabled": ("○ disabled", "dim"),
        "failed": ("✖ failed", "red"),
    }
    return table[status]


def load_picker_servers() -> tuple[PickerServer, ...]:
    """Snapshot all configured + plugin MCP servers and their live runtime status."""
    from agent.redact import redact_sensitive_text
    from hermes_cli.mcp_config import _get_mcp_servers, _oauth_tokens_present, server_configs_with_sources
    from tools.mcp.manager import get_mcp_status
    from tools.mcp.models import mcp_server_enabled

    servers_cfg, plugins = server_configs_with_sources(_get_mcp_servers())
    runtime_rows = {row["name"]: row for row in get_mcp_status(servers_cfg, include_runtime=True)}

    items: list[PickerServer] = []
    for name in sorted(servers_cfg):
        cfg = servers_cfg[name]
        is_http = bool(cfg.get("url"))
        raw_target = str(cfg.get("url") or cfg.get("command") or "")
        if not is_http and isinstance(cfg.get("args"), list) and cfg["args"]:
            raw_target = f"{raw_target} {' '.join(str(a) for a in cfg['args'])}"
        target = sanitize_display_text(
            redact_sensitive_text(raw_target, force=True, redact_url_credentials=True),
            max_chars=96,
        )
        raw_auth = str(cfg.get("auth") or "").lower().strip()
        has_headers = bool(cfg.get("headers"))
        explicit_oauth = raw_auth == "oauth"
        auth_mode: Literal["none", "bearer", "oauth"] = (
            "oauth"
            if explicit_oauth or (is_http and not has_headers)
            else ("bearer" if has_headers else "none")
        )
        has_tokens = _oauth_tokens_present(name) if auth_mode == "oauth" else False
        enabled = mcp_server_enabled(cfg)
        rt = runtime_rows.get(name)
        status = _derive_status(enabled, rt, has_tokens=has_tokens, explicit_oauth=explicit_oauth)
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
                has_tokens=has_tokens,
            )
        )
    return tuple(items)


def load_server_tools(
    server_name: str, *, read_tools: Callable[[str, float], dict] | None = None,
) -> tuple[tuple[PickerTool, ...], str | None]:
    """Read live-first tools for ``server_name`` overlaid with current include/exclude filters."""
    from hermes_cli.mcp_config import (
        PROBE_GRACE_SECONDS, _get_mcp_servers, probe_connect_timeout,
        probe_or_live_mcp_server, server_configs_with_sources,
    )
    from tools.mcp.schema import matches_name_filter

    servers_cfg, _plugins = server_configs_with_sources(_get_mcp_servers())
    cfg = servers_cfg.get(server_name)
    if not isinstance(cfg, dict):
        return (), f"Server '{server_name}' not found."
    try:
        if read_tools is not None:
            res = read_tools(server_name, probe_connect_timeout(cfg) + PROBE_GRACE_SECONDS)
        else:
            res = probe_or_live_mcp_server(server_name, cfg)
    except Exception as exc:
        logger.debug("MCP picker tool probe failed for '%s'", server_name, exc_info=True)
        return (), sanitize_display_text(str(exc), max_chars=120) or f"Could not read tools for '{server_name}'."
    if not res.get("ok"):
        return (), sanitize_display_text(
            str(res.get("error") or f"Could not read tools for '{server_name}'."),
            max_chars=120,
        )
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
                display_name=sanitize_display_text(tname, max_chars=36),
                description=sanitize_display_text(str(entry.get("description") or ""), max_chars=64),
                enabled=enabled,
                destructive=bool(ann.get("destructiveHint")),
            )
        )
    return tuple(rows), None


def persist_tool_selection(
    server_name: str,
    tools: Sequence[PickerTool],
    chosen: set[int],
    *,
    on_reload: Callable[[], None] | None = None,
) -> str:
    """Persist checklist selection preserving existing filter mode/globs, then notify live session."""
    from hermes_cli.mcp_config import _get_mcp_servers, save_mcp_server_tools_filter, server_configs_with_sources
    from hermes_cli.tools_config_mcp import _apply_mcp_checklist, _mcp_match_filter

    servers_cfg, _plugins = server_configs_with_sources(_get_mcp_servers())
    cfg = servers_cfg.get(server_name) or {}
    tools_cfg = dict(cfg.get("tools") or {}) if isinstance(cfg.get("tools"), dict) else {}
    include_raw, exclude_raw = tools_cfg.get("include"), tools_cfg.get("exclude")
    include_set = {str(p) for p in include_raw} if isinstance(include_raw, list) else None
    exclude_set = {str(p) for p in exclude_raw or []} or None
    tool_names = [t.name for t in tools]
    _apply_mcp_checklist(server_name, tools_cfg, tool_names, chosen, include_set, exclude_set, _mcp_match_filter())
    save_mcp_server_tools_filter(
        server_name,
        include=tools_cfg.get("include"),
        exclude=tools_cfg.get("exclude"),
    )
    if on_reload is not None:
        on_reload()
    return f"Saved {server_name}: {len(chosen)}/{len(tools)} tools enabled"


def _act_enable(server_name: str, on_reload: Callable[[], None] | None) -> str:
    from hermes_cli.mcp_config import save_mcp_server_enabled

    save_mcp_server_enabled(server_name, True)
    if on_reload is not None:
        on_reload()
    return f"Enabled '{server_name}'"


def _act_disable(server_name: str, on_reload: Callable[[], None] | None) -> str:
    from hermes_cli.mcp_config import save_mcp_server_enabled

    save_mcp_server_enabled(server_name, False)
    if on_reload is not None:
        on_reload()
    return f"Disabled '{server_name}'"


def _act_reconnect(server_name: str, on_reload: Callable[[], None] | None) -> str:
    if on_reload is not None:
        from tools.mcp.runtime import reconnect_mcp_server

        reconnect_mcp_server(server_name)
        on_reload()
        return f"Reconnected '{server_name}'"
    from hermes_cli.mcp_config import _get_mcp_servers, probe_or_live_mcp_server, server_configs_with_sources

    servers_cfg, _plugins = server_configs_with_sources(_get_mcp_servers())
    cfg = servers_cfg.get(server_name)
    if not isinstance(cfg, dict):
        raise KeyError(f"Server '{server_name}' not found")
    res = probe_or_live_mcp_server(server_name, cfg, refresh=True)
    if not res.get("ok"):
        raise RuntimeError(sanitize_display_text(str(res.get("error") or "Reconnect failed"), max_chars=120))
    return f"Connected to '{server_name}' ({len(res.get('tools') or [])} tools)"


def _act_authenticate(server_name: str, on_reload: Callable[[], None] | None) -> str:
    from hermes_cli.mcp_config import _get_mcp_servers, _reauth_oauth_server, server_configs_with_sources, stored_sign_in

    servers_cfg, plugins = server_configs_with_sources(_get_mcp_servers())
    cfg = servers_cfg.get(server_name)
    if not isinstance(cfg, dict):
        raise KeyError(f"Server '{server_name}' not found")
    had_sign_in = stored_sign_in(server_name)
    if not _reauth_oauth_server(server_name, cfg, persist_config=plugins.get(server_name) is None):
        if on_reload is not None and had_sign_in and not stored_sign_in(server_name):
            on_reload()  # the user gave up the previous sign-in: this chat's connection drops it too
        raise RuntimeError(f"Authentication did not complete for '{server_name}'")
    if on_reload is not None:
        on_reload()
    return f"Authenticated '{server_name}'"


def _act_deauthenticate(server_name: str, on_reload: Callable[[], None] | None) -> str:
    from tools.mcp.auth.coordinator import get_manager

    get_manager().remove(server_name)
    if on_reload is not None:
        on_reload()
    return f"Cleared OAuth tokens for '{server_name}'"


_ACTION_HANDLERS: dict[str, Callable[[str, Callable[[], None] | None], str]] = {
    "enable": _act_enable,
    "disable": _act_disable,
    "reconnect": _act_reconnect,
    "authenticate": _act_authenticate,
    "deauthenticate": _act_deauthenticate,
}


def execute_server_action(
    server_name: str,
    action: str,
    *,
    on_reload: Callable[[], None] | None = None,
) -> str:
    """Dispatch one server-level action via table lookup."""
    handler = _ACTION_HANDLERS.get(action)
    if handler is None:
        raise ValueError(f"Unknown MCP picker action: {action!r}")
    return handler(server_name, on_reload)


def build_server_radio_rows(servers: Sequence[PickerServer]) -> tuple[list[list[tuple[str, str | None]]], list[str]]:
    """Build curses_radiolist rich rows with aligned plain-width columns and search labels."""
    if not servers:
        return [], []
    name_width = max(18, min(36, max(len(s.display_title) for s in servers) + 2))
    rows: list[list[tuple[str, str | None]]] = []
    labels: list[str] = []
    for srv in servers:
        st_text, st_style = _status_display(srv.status)
        tools_suffix = f"  {srv.tool_count} tools" if srv.status == "connected" and srv.tool_count else ""
        rows.append([
            (format_padded_column(srv.display_title, name_width) + " ", None),
            (format_padded_column(st_text, 16), st_style),
            (tools_suffix, "dim"),
        ])
        labels.append(f"{srv.display_title} {st_text} {srv.target}")
    return rows, labels


def _server_detail_description(srv: PickerServer, status_line: str) -> str:
    st_text, _ = _status_display(srv.status)
    target_label = "URL:" if srv.transport == "http" else "Command:"
    lines = [
        f"Status:  {st_text}",
        f"{target_label:<8} {srv.target}",
    ]
    if srv.plugin:
        lines.append(f"Plugin:  {sanitize_display_text(srv.plugin, max_chars=48)}")
    if status_line:
        lines.append(f"-> {sanitize_display_text(status_line, max_chars=120)}")
    return "\n".join(lines)


def _run_server_detail(
    srv: PickerServer,
    *,
    on_reload: Callable[[], None] | None,
    radiolist_fn: Callable[..., int],
    checklist_fn: Callable[..., set[int]],
    load_servers_fn: Callable[[], tuple[PickerServer, ...]],
    load_tools_fn: Callable[[str], tuple[tuple[PickerTool, ...], str | None]],
    run_action_fn: Callable[..., str],
    save_tools_fn: Callable[..., str],
) -> tuple[tuple[PickerServer, ...], str]:
    status_line = ""
    current = srv
    servers = load_servers_fn()
    while True:
        acts = server_actions(current)
        choice = radiolist_fn(
            f"{current.display_title} — MCP server",
            [label for _, label in acts],
            selected=0,
            cancel_returns=-1,
            description=_server_detail_description(current, status_line),
        )
        if choice < 0 or choice >= len(acts):
            return servers, status_line
        act_key = acts[choice][0]
        if act_key == "back":
            return servers, status_line
        if act_key == "tools":
            loaded_tools, err = load_tools_fn(current.name)
            if err:
                status_line = sanitize_display_text(err, max_chars=120)
                continue
            if not loaded_tools:
                status_line = f"No tools reported by '{current.display_title}'."
                continue
            tool_labels = [
                f"{format_padded_column(t.display_name, 26)} {t.description}"
                + (" [destructive]" if t.destructive else "")
                for t in loaded_tools
            ]
            pre_selected = {i for i, t in enumerate(loaded_tools) if t.enabled}
            chosen = checklist_fn(
                f"{current.display_title} › Tools ({len(pre_selected)}/{len(loaded_tools)} enabled)",
                tool_labels,
                pre_selected,
                cancel_returns=pre_selected,
            )
            if chosen != pre_selected:
                try:
                    status_line = save_tools_fn(current.name, loaded_tools, chosen, on_reload=on_reload)
                except (KeyError, PermissionError, ValueError, RuntimeError, OSError) as exc:
                    status_line = sanitize_display_text(str(exc), max_chars=120) or "Failed to save tool selection."
            continue

        try:
            status_line = run_action_fn(current.name, act_key, on_reload=on_reload)
        except (KeyError, PermissionError, ValueError, RuntimeError, OSError) as exc:
            status_line = sanitize_display_text(str(exc), max_chars=120) or f"Action '{act_key}' failed."
            continue
        servers = load_servers_fn()
        refreshed = next((s for s in servers if s.name == current.name), None)
        if refreshed is None:
            return servers, status_line
        current = refreshed


class MCPChatMenu:
    """Drive the picker's two menu callbacks through the active slash-command panel."""

    def __init__(self, prompt: Callable[..., str | None]):
        self.prompt = prompt

    def radio(self, title, items, *, selected, cancel_returns, description=None, **kwargs):
        from hermes_cli.curses_ui import radio_item_plain

        labels = [radio_item_plain(item).strip() for item in items]
        picked = self._choose(title, labels, description or "", selected)
        return cancel_returns if picked is None else picked

    def checklist(self, title, items, selected, *, cancel_returns):
        chosen = set(selected)
        picked = 0
        while True:
            labels = [f"[{'x' if i in chosen else ' '}] {label}" for i, label in enumerate(items)]
            detail = f"{len(chosen)}/{len(items)} selected. Toggle tools, then apply to save."
            picked = self._choose(title, labels, detail, picked, checklist=True)
            if picked is None:
                return cancel_returns
            if picked == len(items):
                return chosen
            chosen.symmetric_difference_update({picked})

    def _choose(self, title, labels, detail, selected, *, checklist=False):
        # The modal has single-digit shortcuts and no scrolling. Keep each page small.
        size = 5
        start = selected // size * size
        while True:
            end = min(start + size, len(labels))
            choices = [(f"item-{i}", labels[i], "") for i in range(start, end)]
            if start:
                choices.append(("prev", "Previous page", ""))
            if end < len(labels):
                choices.append(("next", "Next page", ""))
            if checklist:
                choices.append(("apply", "Apply", "Save tool selection"))
            page_title = f"{title} ({start + 1}–{end}/{len(labels)})" if len(labels) > size else title
            result = self.prompt(title=page_title, detail=detail, choices=choices)
            if result == "next":
                start += size
            elif result == "prev":
                start -= size
            elif result == "apply":
                return len(labels)
            else:
                return next((i for i in range(start, end) if result == f"item-{i}"), None)


def run_mcp_picker(
    *,
    on_reload: Callable[[], None] | None = None,
    radiolist_fn: Callable[..., int] | None = None,
    checklist_fn: Callable[..., set[int]] | None = None,
    load_servers_fn: Callable[[], tuple[PickerServer, ...]] = load_picker_servers,
    load_tools_fn: Callable[[str], tuple[tuple[PickerTool, ...], str | None]] = load_server_tools,
    run_action_fn: Callable[..., str] = execute_server_action,
    save_tools_fn: Callable[..., str] = persist_tool_selection,
) -> int:
    """Run the minimal interactive `/mcp` picker using ``hermes_cli.curses_ui``."""
    if radiolist_fn is None and not (sys.stdin.isatty() and sys.stdout.isatty()):
        from hermes_cli.mcp_config import cmd_mcp_list

        cmd_mcp_list(None)
        return 0

    from hermes_cli.curses_ui import curses_checklist, curses_radiolist

    radio = radiolist_fn or curses_radiolist
    check = checklist_fn or curses_checklist

    servers = load_servers_fn()
    if not servers:
        print("  No MCP servers configured. Add one with: hermes mcp add <name> <url>")
        return 0

    selected_name = servers[0].name
    status_line = ""
    while True:
        rows, search_labels = build_server_radio_rows(servers)
        selected_idx = next((i for i, s in enumerate(servers) if s.name == selected_name), 0)
        desc = f"-> {sanitize_display_text(status_line, max_chars=120)}" if status_line else None
        picked = radio(
            "MCP servers (configured & plugin)",
            rows,
            selected=selected_idx,
            cancel_returns=-1,
            description=desc,
            searchable=True,
            search_labels=search_labels,
        )
        if picked < 0 or picked >= len(servers):
            break
        selected_name = servers[picked].name
        servers, status_line = _run_server_detail(
            servers[picked],
            on_reload=on_reload,
            radiolist_fn=radio,
            checklist_fn=check,
            load_servers_fn=load_servers_fn,
            load_tools_fn=load_tools_fn,
            run_action_fn=run_action_fn,
            save_tools_fn=save_tools_fn,
        )
        if not servers:
            break
    return 0

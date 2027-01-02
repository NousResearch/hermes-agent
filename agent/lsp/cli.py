"""``hermes lsp`` CLI subcommand: status / list / install / install-all / restart / which.

Handlers live here (not in ``hermes_cli/main.py``) so the LSP module ships self-contained.
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Optional

_STATUS_MARKERS = {"installed": "✓", "missing": "·", "manual-only": "?"}

# (name, help, optional (flag, add_argument kwargs), handler(args)) — order defines the help listing.
_SUBCOMMANDS = [
    ("status", "Show LSP service status",
     ("--json", {"action": "store_true", "help": "Emit machine-readable JSON"}),
     lambda a: _cmd_status(getattr(a, "json", False))),
    ("list", "List supported language servers",
     ("--installed-only", {"action": "store_true", "help": "Only show servers whose binary is currently available"}),
     lambda a: _cmd_list(getattr(a, "installed_only", False))),
    ("install", "Install a server binary", ("server", {"help": "Server id (e.g. pyright, gopls)"}),
     lambda a: _cmd_install(a.server)),
    ("install-all", "Install every server with a known auto-install recipe",
     ("--include-manual", {"action": "store_true", "help": "Even attempt servers marked manual-install (best effort)"}),
     lambda a: _cmd_install_all(getattr(a, "include_manual", False))),
    ("restart", "Tear down running LSP clients (next edit re-spawns)", None, lambda a: _cmd_restart()),
    ("which", "Print binary path for a server", ("server", {"help": "Server id"}), lambda a: _cmd_which(a.server)),
    ("inspect", "Show a file's disk diagnostics, plus an editor's own inspections with --editor-mcp",
     ("file", {"help": "File to inspect"}), lambda a: _cmd_inspect(a.file, getattr(a, "editor_mcp", None))),
]
_COMMANDS = {name: handler for name, _, _, handler in _SUBCOMMANDS}


def register_subparser(subparsers: argparse._SubParsersAction) -> None:
    """Wire the ``hermes lsp`` subcommand tree into the main argparse."""
    parser = subparsers.add_parser(
        "lsp",
        help="Language Server Protocol management",
        description="Manage the LSP layer that powers post-write semantic diagnostics in write_file/patch.",
    )
    sub = parser.add_subparsers(dest="lsp_command")
    for name, help_text, arg, _handler in _SUBCOMMANDS:
        p = sub.add_parser(name, help=help_text)
        if arg is not None:
            p.add_argument(arg[0], **arg[1])
        if name == "inspect":
            p.add_argument("--editor-mcp", metavar="NAME", default=None,
                           help="Also read this mcp_servers entry's editor inspections (read-only tools only)")
    parser.set_defaults(func=run_lsp_command)


def run_lsp_command(args: argparse.Namespace) -> int:
    """Top-level dispatcher for ``hermes lsp <subcommand>``."""
    sub = getattr(args, "lsp_command", None) or "status"
    try:
        handler = _COMMANDS.get(sub)
        if handler is None:
            sys.stderr.write(f"unknown lsp subcommand: {sub}\n")
            return 2
        return handler(args)
    except KeyboardInterrupt:
        return 130


def _all_servers() -> list:
    """Config-declared servers (``lsp.servers.<id>.extensions``) ahead of the built-in registry."""
    from agent.lsp.servers import SERVERS, custom_servers
    from hermes_cli.config import load_config_readonly
    try:
        lsp_cfg = load_config_readonly().get("lsp") or {}
    except Exception:
        lsp_cfg = {}
    return [*custom_servers(lsp_cfg.get("servers") if isinstance(lsp_cfg, dict) else None), *SERVERS]


def _status_for(server_id: str) -> str:
    """``installed`` / ``missing`` / ``manual-only`` for the cwd, from the install recipe and
    ``servers.resolve_command`` (staged dir, Hermes-managed tools, PATH; nothing is installed).  It does
    not read ``lsp.servers.<id>.command`` pins or workspace trust, so the running service can differ."""
    from agent.lsp.install import detect_status
    from agent.lsp.servers import SERVERS
    custom = next((s for s in _all_servers() if s.server_id == server_id and s not in SERVERS), None)
    if custom is not None:  # no install recipe: installed iff the configured command resolves
        return "installed" if _resolved_command(server_id, custom) else "manual-only"
    status = detect_status(_recipe_pkg_for(server_id))
    # A server with alternative binaries (emmylua_ls for Lua) is installed when any of them resolves.
    return "installed" if status != "installed" and _resolved_command(server_id) else status


def _resolved_command(server_id: str, srv=None) -> Optional[str]:
    """The binary ``srv`` (default: the built-in ``server_id``) would start in the cwd right now."""
    from agent.lsp.servers import SERVERS, resolve_command
    srv = srv or next((s for s in SERVERS if s.server_id == server_id), None)
    command = resolve_command(srv, os.getcwd()) if srv is not None else None
    return command[0] if command else None


def _cmd_status(emit_json: bool) -> int:
    from agent.lsp import get_service
    from agent.lsp.servers import UNTRUSTED_SAFE_SERVERS
    servers = _all_servers()
    svc = get_service()
    info = svc.get_status() if svc is not None else {"enabled": False}
    if emit_json:
        import json
        registry = [{"server_id": s.server_id, "extensions": list(s.extensions), "description": s.description,
                     "binary_status": _status_for(s.server_id)} for s in servers]
        sys.stdout.write(json.dumps({"service": info, "registry": registry}, indent=2) + "\n")
        return 0

    out = ["LSP Service", "===========", f"  enabled:         {info.get('enabled', False)}"]
    if svc is not None:
        out += [f"  wait_mode:       {info.get('wait_mode')}",
                f"  wait_timeout:    {info.get('wait_timeout')}s",
                f"  install_strategy:{info.get('install_strategy')}"]
        if info.get("install_strategy") != "auto":
            out.append("    missing servers are not downloaded: run `hermes lsp install <id>`, "
                       "or set lsp.install_strategy: auto")
        clients = info.get("clients") or []
        out.append(f"  active clients:  {len(clients)}" if clients else "  active clients:  none")
        out += [f"    - {c['server_id']:20s} state={c['state']:10s} root={c['workspace_root']}" for c in clients]
        broken = info.get("broken") or []
        if broken:
            out.append(f"  broken pairs:    {len(broken)}")
            out += [f"    - {b}" for b in broken]
        if disabled := info.get("disabled_servers"):
            out.append(f"  disabled in cfg: {', '.join(disabled)}")
        if untrusted := info.get("untrusted_skipped"):
            out.append(f"  untrusted skips: {len(untrusted)} (add the workspace to lsp.trusted_workspaces)")
            out += [f"    - {sid:20s} root={root}" for sid, root in untrusted]
    # Sidecar gaps the registry table can't show (bash-language-server -> shellcheck).
    if backend_warnings := _backend_warnings():
        out += ["", "Backend warnings", "================"] + [f"  ! {line}" for line in backend_warnings]
    out += ["", "Registered Servers", "=================="]
    for s in servers:
        status = _status_for(s.server_id)
        ext_summary = ", ".join(list(s.extensions)[:5])
        if len(s.extensions) > 5:
            ext_summary += f", … (+{len(s.extensions) - 5})"
        out.append(f"  {_STATUS_MARKERS.get(status, ' ')} {s.server_id:24s} [{status:11s}] {ext_summary}")
        if s.description:
            gate = "" if s.server_id in UNTRUSTED_SAFE_SERVERS else "  [trusted workspaces only]"
            out.append(f"      {s.description}{gate}")
    sys.stdout.write("\n".join(out) + "\n")
    return 0


def _cmd_list(installed_only: bool) -> int:
    for s in _all_servers():
        status = _status_for(s.server_id)
        if not (installed_only and status != "installed"):
            sys.stdout.write(f"{s.server_id:24s} [{status:11s}] {','.join(s.extensions)}\n")
    return 0


def _cmd_install(server_id: str) -> int:
    from agent.lsp.install import try_install, INSTALL_RECIPES
    pkg = _recipe_pkg_for(server_id)
    if _status_for(server_id) == "installed":
        sys.stdout.write(f"{server_id} already installed\n")
        return 0
    sys.stdout.write(f"installing {server_id} (pkg={pkg}) ...\n")
    sys.stdout.flush()
    bin_path = try_install(pkg, "auto")
    if bin_path is not None:
        sys.stdout.write(f"installed: {bin_path}\n")
        return 0
    manual = (INSTALL_RECIPES.get(pkg) or {}).get("strategy") == "manual"
    sys.stderr.write(f"{server_id}: this server requires a manual install. See documentation.\n" if manual
                     else f"{server_id}: install failed (see logs).\n")
    return 1


def _cmd_install_all(include_manual: bool) -> int:
    from agent.lsp.servers import SERVERS
    from agent.lsp.install import try_install, INSTALL_RECIPES
    rc = 0
    for s in SERVERS:
        pkg = _recipe_pkg_for(s.server_id)
        recipe = INSTALL_RECIPES.get(pkg)
        if recipe is None or (recipe.get("strategy") == "manual" and not include_manual):
            continue
        if _status_for(s.server_id) == "installed":
            sys.stdout.write(f"  {s.server_id:24s} already installed\n")
            continue
        sys.stdout.write(f"  installing {s.server_id} (pkg={pkg}) ... ")
        sys.stdout.flush()
        path = try_install(pkg, "auto")
        sys.stdout.write(f"ok ({path})\n" if path else "FAILED\n")
        rc = rc if path else 1
    return rc


def _cmd_restart() -> int:
    from agent.lsp import shutdown_service
    shutdown_service()
    sys.stdout.write("LSP service shut down. Next edit will respawn clients.\n")
    return 0


def _cmd_which(server_id: str) -> int:
    from agent.lsp.install import INSTALL_RECIPES, _existing_binary
    resolved = _existing_binary((INSTALL_RECIPES.get(server_id) or {}).get("bin", server_id)) or _resolved_command(server_id)
    if resolved:
        sys.stdout.write(resolved + "\n")
        return 0
    sys.stderr.write(f"{server_id}: not installed\n")
    return 1


def _cmd_inspect(file: str, editor_mcp: Optional[str]) -> int:
    """Disk LSP diagnostics for ``file``; with ``editor_mcp`` also that editor's own inspections."""
    from agent.lsp import editor_inspections, get_service
    from agent.lsp.servers import find_server_for_file
    abs_path = os.path.abspath(file)
    if not os.path.isfile(abs_path):
        sys.stderr.write(f"not a file: {file}\n")
        return 2
    rel_path = os.path.relpath(abs_path)
    server = find_server_for_file(abs_path, _all_servers())
    svc = get_service()
    lsp_diags = None  # None = no disk verdict: say so instead of printing an empty (clean-looking) block
    if server is None:
        label = "no language server for this file type"
    elif svc is None or not svc.enabled_for(abs_path):
        label = f"{server.server_id} not running here (LSP disabled, not a git workspace, or server missing)"
    else:
        label, lsp_diags = server.server_id, svc.get_diagnostics_sync(abs_path, delta=False)
    editor = _editor_inspection(editor_mcp, abs_path, rel_path) if editor_mcp else None
    print(editor_inspections.render(rel_path, lsp_diags, editor, lsp_label=label))
    return 0


def _editor_inspection(name: str, abs_path: str, rel_path: str):
    """Call the named server's read-only inspection tool for one file; any failure is 'unavailable'."""
    import asyncio
    from agent.lsp.editor_inspections import READ_TOOLS, from_host_reply, tool_arguments, unavailable
    from hermes_cli.mcp_config import (_get_mcp_servers, _redact_probe_exception, _resolve_mcp_server_config,
                                       probe_connect_timeout)
    config = _get_mcp_servers().get(name)
    if not isinstance(config, dict):
        return unavailable(name, "no mcp_servers entry with this name")
    from tools.mcp.connection import _ensure_mcp_sdk
    if not _ensure_mcp_sdk():
        return unavailable(name, "the mcp Python SDK is not installed")
    from tools.mcp.manager import _connect_server
    from tools.mcp.models import mcp_field
    from tools.mcp.runtime import _ensure_mcp_loop, _run_on_mcp_loop, _stop_mcp_loop_if_idle
    config = _resolve_mcp_server_config(config)
    timeout = probe_connect_timeout(config)

    async def _ask():
        server = await asyncio.wait_for(_connect_server(name, config), timeout=timeout)
        try:
            tool = next((t for t in READ_TOOLS if t in {x.name for x in server._tools}), None)
            if tool is None or server.session is None:
                return unavailable(name, f"server exposes no {' or '.join(READ_TOOLS)} tool")
            result = await asyncio.wait_for(server.session.call_tool(tool, tool_arguments(tool, abs_path, rel_path)),
                                            timeout=timeout)
            text = "".join(getattr(c, "text", "") for c in result.content or [])
            if mcp_field(result, "is_error", "isError", False):
                return unavailable(name, f"{tool} failed: {text[:200]}")
            return from_host_reply(name, tool, text)
        finally:
            await server.shutdown()

    _ensure_mcp_loop()
    try:
        return _run_on_mcp_loop(_ask(), timeout=timeout + 5)
    except Exception as exc:  # connection refused, timeout, SDK missing: the host did not answer
        import logging
        logging.getLogger("agent.lsp.cli").debug("editor inspection via %s failed", name, exc_info=True)
        detail = str(_redact_probe_exception(exc)).splitlines()[0][:160] if str(exc) else type(exc).__name__
        return unavailable(name, f"could not reach the server: {detail}")
    finally:
        _stop_mcp_loop_if_idle()


# server_id → install-recipe key, where the two differ.
_RECIPE_ALIASES = {
    "vue-language-server": "@vue/language-server",
    "astro-language-server": "@astrojs/language-server",
    "dockerfile-ls": "dockerfile-language-server-nodejs",
    "typescript": "typescript-language-server",
}


def _recipe_pkg_for(server_id: str) -> str:
    """Map a registry ``server_id`` to its install-recipe package key."""
    return _RECIPE_ALIASES.get(server_id, server_id)


def _backend_warnings() -> list:
    """Notes about missing sidecar tools that make a server spawn fine but emit nothing (e.g. shellcheck)."""
    import shutil
    from agent.lsp.install import _existing_binary
    if _existing_binary("bash-language-server") is not None and shutil.which("shellcheck") is None:
        return ["bash-language-server is installed but shellcheck is missing — "
                "diagnostics will be empty (apt: shellcheck, brew: shellcheck, scoop: shellcheck)."]
    return []

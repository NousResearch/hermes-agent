"""Fast read-only path for ``hermes tools list``.

Bypasses ``hermes_cli.tools_config`` (~55 ms: ``nous_subscription``, ``auth``,
``credential_pool``, ``agent.redact``) and, when called pre-import via
``try_fast_tools_list``, skips ``env_loader``/dotenv setup when no env files,
overlays, external secret sources, container routing, or pending update debt
exist.

Delegates all toolset resolution, platform filtering, and plugin projection to
the canonical owners (``tools.toolsets``, ``hermes_cli.config.load_config``,
``hermes_cli.toolset_scope``) and falls back immediately if
``hermes_cli.tools_config`` or ``hermes_cli.tools_config_mcp`` is already
imported (preserving test monkeypatch seams) or if the platform is not built-in.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any


def _parse_fast_tools_list_argv(argv: list[str]) -> str | None:
    """Parse unambiguous ``['tools', 'list', (--platform <p>)?]`` -> platform, else None."""
    if len(argv) < 2 or argv[0] != "tools" or argv[1] != "list":
        return None
    platform = "cli"
    idx = 2
    while idx < len(argv):
        token = argv[idx]
        if token == "--platform":
            if idx + 1 >= len(argv) or not argv[idx + 1] or argv[idx + 1].startswith("-"):
                return None
            platform = argv[idx + 1]
            idx += 2
        elif token.startswith("--platform="):
            platform = token.split("=", 1)[1]
            if not platform:
                return None
            idx += 1
        else:
            return None
    return platform


def _disabled_entry_tools(name: str) -> set[str]:
    from tools.toolsets import _apply_toolset_selection  # health: allow PLC0415 -- only imported when agent.disabled_toolsets is non-empty

    universe: set[str] = set()
    _apply_toolset_selection(universe, [name], quiet_mode=True, disable=False)
    kept = set(universe)
    _apply_toolset_selection(kept, [name], quiet_mode=True, disable=True)
    return universe - kept


def _toolsets_partially_stripped(
    config: dict[str, Any], enabled_toolsets: set[str],
) -> dict[str, tuple[list[str], list[str], str]]:
    """Mirror ``tools_config.toolsets_partially_stripped`` without importing ``tools_config``."""
    raw_disabled = (config.get("agent") or {}).get("disabled_toolsets")
    if not raw_disabled:
        return {}
    from agent.skill_utils import parse_config_string_list  # health: allow PLC0415 -- only needed when agent.disabled_toolsets is configured
    from tools.toolsets import _apply_toolset_selection, resolve_toolset, validate_toolset  # health: allow PLC0415 -- canonical toolset resolver

    disabled = [n.strip() for n in parse_config_string_list(raw_disabled) if n.strip()]
    if not disabled:
        return {}
    report: dict[str, tuple[list[str], list[str], str]] = {}
    for name in sorted(enabled_toolsets):
        tools = set(resolve_toolset(name)) if validate_toolset(name) else set()
        by: dict[str, set[str]] = {}
        for entry in disabled:
            kept = set(tools)
            _apply_toolset_selection(kept, [entry], quiet_mode=True, disable=True)
            if tools - kept:
                by[entry] = tools - kept
        if by:
            entries = sorted(by)
            clears = all(_disabled_entry_tools(e) <= tools for e in entries)
            hint = (
                f"run `hermes tools enable {name}` to restore"
                if clears
                else f"remove {', '.join(entries)} from agent.disabled_toolsets to restore"
            )
            report[name] = (sorted(set().union(*by.values())), entries, hint)
    return report


def _effective_configurable_toolsets():
    """Mirror ``tools_config._get_effective_configurable_toolsets`` without importing ``tools_config``."""
    from tools.toolsets import CONFIGURABLE_TOOLSETS, UNLISTED_TOOLSETS, _projected_plugin_toolsets  # health: allow PLC0415 -- canonical toolset definitions

    result = [row for row in CONFIGURABLE_TOOLSETS if row[0] not in UNLISTED_TOOLSETS]
    seen = {ts_key for ts_key, _, _ in CONFIGURABLE_TOOLSETS}
    try:
        projected = _projected_plugin_toolsets()
        if projected is None:
            from hermes_cli.plugins import discover_plugins, get_plugin_toolsets  # health: allow PLC0415 -- only when projection cache unavailable

            discover_plugins()
        for entry in projected[0] if projected is not None else get_plugin_toolsets():
            if entry[0] not in seen:
                seen.add(entry[0])
                result.append(entry)
    except Exception:  # health: allow BLE001 S110 -- matches tools_config._get_effective_configurable_toolsets
        pass
    return result


def _print_tools_list_fast(
    enabled_toolsets: set[str],
    mcp_servers: dict[str, Any],
    platform: str,
    stripped: dict[str, tuple[list[str], list[str], str]],
) -> None:
    """Print the exact same output as ``tools_config_mcp._print_tools_list``."""
    from hermes_cli.cli_output import print_info  # health: allow PLC0415 -- lightweight CLI formatter
    from hermes_cli.colors import Colors, color  # health: allow PLC0415 -- canonical ANSI colors
    from hermes_cli.toolset_scope import toolset_allowed_for_platform  # health: allow PLC0415 -- canonical platform scope rules
    from tools.toolsets import CONFIGURABLE_TOOLSETS  # health: allow PLC0415 -- canonical builtin toolset list

    effective_all = _effective_configurable_toolsets()
    effective = [(k, label, desc) for (k, label, desc) in effective_all if toolset_allowed_for_platform(k, platform)]
    builtin_keys = {ts_key for ts_key, _, _ in CONFIGURABLE_TOOLSETS}

    def _print_rows(entries) -> None:
        for ts_key, label in entries:
            status = color("✓ enabled", Colors.GREEN) if ts_key in enabled_toolsets else color("✗ disabled", Colors.RED)
            print(f"  {status}  {ts_key}  {color(label, Colors.DIM)}")
            if stripped and ts_key in stripped and ts_key in enabled_toolsets:
                tools_removed, by, hint = stripped[ts_key]
                print(
                    color(
                        f"      ⚠ {', '.join(tools_removed)} removed by agent.disabled_toolsets: {', '.join(by)} ({hint})",
                        Colors.YELLOW,
                    )
                )

    print(f"Built-in toolsets ({platform}):")
    _print_rows((k, label) for k, label, _ in effective if k in builtin_keys)

    plugin_entries = [(k, label) for k, label, _ in effective if k not in builtin_keys]
    if plugin_entries:
        print()
        print(f"Plugin toolsets ({platform}):")
        _print_rows(plugin_entries)

    if mcp_servers:
        print()
        print("MCP servers:")
        for srv_name, srv_cfg in mcp_servers.items():
            tools_cfg = srv_cfg.get("tools") or {}
            exclude, include = tools_cfg.get("exclude") or [], tools_cfg.get("include")
            if isinstance(include, list):
                print_info(f"{srv_name}  [include only: {', '.join(include) or '(none)'}]")
            elif exclude:
                print_info(f"{srv_name}  [excluded: {color(', '.join(exclude), Colors.YELLOW)}]")
            else:
                print_info(f"{srv_name}  {color('all tools enabled', Colors.DIM)}")


def run_tools_list_fast(args: Any) -> bool:
    """Execute ``hermes tools list`` without importing ``hermes_cli.tools_config``.

    Returns True when handled, or False to let the canonical
    ``tools_config.tools_disable_enable_command`` handle it (e.g. when a test
    already imported/monkeypatched ``tools_config`` or for plugin/unknown platforms).
    """
    if "hermes_cli.tools_config" in sys.modules or "hermes_cli.tools_config_mcp" in sys.modules:
        return False

    platform = getattr(args, "platform", None)
    if platform is None:
        platform = "cli"
    from tools.toolsets import PLATFORMS, _get_platform_tools  # health: allow PLC0415 -- canonical toolset resolver

    if platform not in PLATFORMS:
        return False

    from hermes_cli.config import load_config  # health: allow PLC0415 -- already imported by tools.toolsets

    config = load_config()
    enabled = _get_platform_tools(config, platform, include_default_mcp_servers=False)
    stripped = _toolsets_partially_stripped(config, enabled)
    _print_tools_list_fast(enabled, config.get("mcp_servers") or {}, platform, stripped)
    return True


def try_fast_tools_list(argv: list[str]) -> bool:
    """Answer unambiguous local ``hermes tools list`` before ``main.py``'s heavy import wall."""
    platform = _parse_fast_tools_list_argv(argv)
    if platform is None:
        return False
    if "hermes_cli.tools_config" in sys.modules or "hermes_cli.tools_config_mcp" in sys.modules:
        return False

    from hermes_cli.main_subcommands import (  # health: allow PLC0415 -- shared pre-import safety gate
        can_use_preimport_local_query,
        emit_passive_runtime_warning,
    )

    if can_use_preimport_local_query() is None:
        return False

    from tools.toolsets import PLATFORMS  # health: allow PLC0415 -- confirm built-in platform before emitting passive warning

    if platform not in PLATFORMS:
        return False
    emit_passive_runtime_warning()
    return run_tools_list_fast(SimpleNamespace(tools_action="list", platform=platform))

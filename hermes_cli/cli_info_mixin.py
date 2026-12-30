"""Informational views and reload flows for the interactive CLI: banner, help, tools, usage,
insights, MCP/skills reload, bang shell.

Mixin split out of ``cli.py``; bound onto ``HermesCLI`` via the MRO. cli.py-internal symbols are
imported LAZILY inside each method — the mixin never imports ``cli`` at module load time (cycle).
"""

from __future__ import annotations

import concurrent.futures
import logging
import os
import shutil
import threading
import time
from typing import Any, NamedTuple

from agent.i18n import t
from hermes_constants import is_termux as _is_termux_environment
from rich.markup import escape as _escape
from utils import base_url_hostname

from approval.slash_confirm import MCP_RELOAD_GATE, mcp_reload_choice, mcp_reload_opt_out
from hermes_cli.cli_modal_mixin import _gated_confirm
from hermes_cli.colors import Colors as _Colors

CONFIG_WATCH_INTERVAL = 5.0  # seconds between config.yaml stat() calls
SKIN_WATCH_INTERVAL = 5.0  # fallback poll when fsnotify is unavailable

_TOOL_PROGRESS_CYCLE = ["off", "new", "all", "verbose"]
# Raw ANSI (not Rich markup): _cprint routes through prompt_toolkit's renderer, while Rich markup
# written to stdout gets mangled by patch_stdout's StdoutProxy ('?[33mTool progress: NEW?[0m', #2262).
_TOOL_PROGRESS_STYLES = {
    "off": _Colors.DIM,
    "new": _Colors.YELLOW,
    "all": _Colors.GREEN,
    "verbose": f"{_Colors.BOLD}{_Colors.GREEN}",
}


def _tool_progress_label(mode: str) -> str:
    """Localized ``Tool progress: MODE — detail`` line for /verbose ("" for an unknown mode)."""
    style = _TOOL_PROGRESS_STYLES.get(mode)
    if style is None:
        return ""
    return f"{style}{t(f'cli.verbose.label_{mode}')}{_Colors.RESET} — {t(f'cli.verbose.detail_{mode}')}"


def _reload_mcp_choices() -> list[tuple[str, str, str]]:
    """(id, label, hint) rows for the /reload mcp confirm modal, in the active language."""
    return [
        ("once", t("cli.reload_mcp.choice_once"), t("cli.reload_mcp.choice_once_hint")),
        ("always", t("cli.reload_mcp.choice_always"), t("cli.reload_mcp.choice_always_hint")),
        ("cancel", t("cli.reload_mcp.choice_cancel"), t("cli.reload_mcp.choice_cancel_hint"))]


# /help section headers: the category ids are load-bearing for gateway help and the registry, so
# they stay identifiers and are only localized at render time.
_HELP_SECTION_KEYS = {
    "Session": "session",
    "Configuration": "configuration",
    "Tools & Skills": "tools_skills",
    "Info": "info",
    "Exit": "exit",
    "Context": "context",
    "Background & Automation": "background_automation",
}


def _help_section_title(category: str) -> str:
    slug = _HELP_SECTION_KEYS.get(category)
    return t(f"cli.help.section_{slug}") if slug else category


def _ascii_box(title: str, width: int) -> None:
    """Print the kawaii ``+---+ | title | +---+`` header used by /tools and /toolsets."""
    pad = width - len(title)
    print("+" + "-" * width + "+")
    print("|" + " " * (pad // 2) + title + " " * (pad - pad // 2) + "|")
    print("+" + "-" * width + "+")


def _toolset_map(tools, availability, get_toolset_for_tool) -> dict:
    """tool name → toolset id, including tools of unavailable toolsets (banner snapshot)."""
    tmap = {tool["function"]["name"]: get_toolset_for_tool(tool["function"]["name"]) for tool in tools}
    for item in availability.get("unavailable_toolsets", []):
        for name in item.get("tools", []):
            tmap.setdefault(name, item.get("id", item.get("name", "")))
    return tmap


def _skill_line(item: dict) -> str:
    nm = item.get("name", "")
    desc = item.get("description", "")
    return f"    - {nm}: {desc}" if desc else f"    - {nm}"


class BannerPlan(NamedTuple):
    """What the welcome banner draws, shared by startup (``show_banner``) and ``/clear`` so the two
    cannot drift apart."""
    store: Any  # the gateway session store, or None off the gateway
    inventory: dict | None  # a gateway session's tools: its snapshot, never this process's registry
    ctx_len: int | None
    banner_kw: dict | None  # build_welcome_banner's common kwargs; None → the compact banner


def startup_info(cli) -> dict:
    """Before the first agent exists, show the opened session's model without changing launch flags."""
    from hermes_cli.gateway_tools_notify import gateway_store
    store = gateway_store(cli)
    snapshot = (store.current or {}) if store is not None else {}
    if snapshot and snapshot.get("stored_session_id") == cli.session_id and getattr(cli, "agent", None) is None:
        info = snapshot.get("info") or {}
        if info.get("provider") == "auto":  # a routing policy, not a provider name
            return {**info, "provider": None}
        return info
    return {}


def banner_plan(cli, console) -> BannerPlan:
    """The welcome banner's plan. The compact banner (``banner_kw`` None) is for a narrow terminal,
    ``display.compact``, or a gateway session with no snapshot yet."""
    from agent.compaction.context_accounting import agent_context_marker
    from agent.compaction.ui.display import context_snapshot
    from hermes_cli.gateway_tools_notify import gateway_store
    store = gateway_store(cli)
    inventory = store.banner_inventory() if store is not None else None
    agent = getattr(cli, "agent", None)
    meter = context_snapshot(agent) if agent is not None else None
    ctx_len = (meter.context_window or None) if meter is not None else None
    if cli.compact or shutil.get_terminal_size().columns < 80 or (store is not None and inventory is None):
        return BannerPlan(store, inventory, ctx_len, None)
    info = startup_info(cli)
    return BannerPlan(store, inventory, ctx_len, dict(
        console=console, model=info.get("model") or cli.model, cwd=os.getenv("TERMINAL_CWD", os.getcwd()),
        enabled_toolsets=cli.enabled_toolsets, session_id=cli.session_id, context_length=ctx_len,
        provider=info.get("provider") or cli.provider, context_marker=agent_context_marker(agent) if agent is not None else ""))


class CLIInfoMixin:
    """Informational views and reload flows for the interactive CLI: banner, help, tools, usage,
    insights, MCP/skills reload, bang shell."""

    def _show_gateway_banner(self, build_welcome_banner, inventory, banner_kw):
        """Main's banner from the gateway session's snapshot (the TUI banner's data): the CLI
        enumerates nothing, MCP servers included (the gateway connects them; a local probe would
        run plugin discovery). The canonical id shows as main's 8-character label (display only)."""
        from hermes_cli.gateway_session_store import session_label
        build_welcome_banner(
            tools=inventory["tools"], get_toolset_for_tool=inventory["get_toolset_for_tool"],
            availability=inventory["availability"], skills_by_category=inventory["skills_by_category"],
            mcp_status=inventory["mcp_status"],
            **{**banner_kw, "cwd": inventory["cwd"] or banner_kw["cwd"],
               "context_length": inventory["context_length"] or banner_kw["context_length"],
               "session_id": session_label(self.session_id)})

    def _print_gateway_tool_warnings(self, lines):
        """Main's ``_show_tool_availability_warnings`` lines, computed by the gateway that resolved
        this session's tools."""
        if lines:
            self._console_print()
            for line in lines:
                self._console_print(line)

    def show_banner(self):
        """Display the welcome banner in Claude Code style."""
        from cli import _build_compact_banner, get_tool_definitions, logger
        from hermes_cli.banner import build_welcome_banner
        self.console.clear()
        store, gateway_inventory, ctx_len, banner_kw = banner_plan(self, self.console)
        on_gateway = store is not None  # its tools come from the gateway: never enumerated here

        # Auto-compact for narrow terminals — the full banner needs ~80 columns to avoid wrapping.
        if banner_kw is None:
            self._console_print(_build_compact_banner())
            self._show_status()
        else:
            # Warm-launch fast path: replay last launch's tool panel when the snapshot fingerprint
            # (config.yaml + .env + checkout rev + toolsets) is unchanged, skipping the ~0.5-0.9s
            # cold get_tool_definitions walk. The agent's REAL tool list is still computed fresh at
            # first message; a background refresh re-verifies the snapshot so drift self-heals.
            from hermes_cli.banner import (
                compute_toolset_availability, load_banner_snapshot, save_banner_snapshot)
            try:
                snapshot = load_banner_snapshot(self.enabled_toolsets)
            except Exception:
                snapshot = None

            if gateway_inventory is not None:
                self._show_gateway_banner(build_welcome_banner, gateway_inventory, banner_kw)
            elif snapshot is not None:
                self._defer_tool_warnings = True
                toolset_map = snapshot["toolset_map"]
                build_welcome_banner(
                    tools=snapshot["tools"],
                    get_toolset_for_tool=lambda name: toolset_map.get(name),
                    availability=snapshot["availability"],
                    skills_by_category=snapshot.get("skills_by_category"),
                    **banner_kw)

                def _refresh_banner_snapshot() -> None:
                    try:
                        from tools.schemas import get_toolset_for_tool
                        tools = get_tool_definitions(
                            enabled_toolsets=self.enabled_toolsets,
                            disabled_toolsets=self.disabled_toolsets, quiet_mode=True)
                        availability = compute_toolset_availability(self.enabled_toolsets)
                        tmap = _toolset_map(tools, availability, get_toolset_for_tool)
                        save_banner_snapshot(tools, self.enabled_toolsets, availability, tmap)
                    except Exception:
                        logger.debug("banner snapshot refresh failed", exc_info=True)

                threading.Thread(
                    target=_refresh_banner_snapshot, name="banner-snapshot-refresh", daemon=True,
                ).start()
            else:
                # Cold path: compute live, then persist the snapshot for the next launch.
                from tools.schemas import get_toolset_for_tool
                tools = get_tool_definitions(enabled_toolsets=self.enabled_toolsets,
                                             disabled_toolsets=self.disabled_toolsets, quiet_mode=True)
                availability = compute_toolset_availability(self.enabled_toolsets)
                build_welcome_banner(tools=tools, availability=availability, **banner_kw)
                try:
                    tmap = _toolset_map(tools, availability, get_toolset_for_tool)
                    save_banner_snapshot(tools, self.enabled_toolsets, availability, tmap)
                except Exception:
                    logger.debug("banner snapshot save failed", exc_info=True)

        # Tool discovery is deferred on the Termux bare prompt path (warnings show once tools
        # init). On the snapshot fast path the check walks every check_fn (~180ms) — run it in
        # the background and let its output land above the prompt (patch_stdout-safe).
        tool_warnings = (gateway_inventory or {}).get("tool_availability_warnings")
        if isinstance(tool_warnings, list):
            self._print_gateway_tool_warnings(tool_warnings)
        elif not on_gateway and os.environ.get("HERMES_DEFER_AGENT_STARTUP") != "1":
            if getattr(self, "_defer_tool_warnings", False):
                threading.Thread(
                    target=self._show_tool_availability_warnings,
                    name="tool-availability-warnings",
                    daemon=True).start()
            else:
                self._show_tool_availability_warnings()

        if warning := startup_info(self).get("config_warning"):
            self._console_print(_escape(warning))  # ty: ignore[missing-attribute]  # HermesCLI supplies the printer

        # Low context warning — tied to the runtime guard so guidance cannot drift.
        from agent.model_metadata import MINIMUM_CONTEXT_LENGTH
        from agent.process_transport import is_local_server
        if ctx_len and ctx_len < MINIMUM_CONTEXT_LENGTH:
            self._console_print()
            self._console_print(f"[yellow]{t('cli.banner.context_too_low', tokens=f'{ctx_len:,}')}[/]")
            self._console_print(f"[dim]   {t('cli.banner.context_minimum', tokens=f'{MINIMUM_CONTEXT_LENGTH:,}')}[/]")
            base_url = getattr(self, "base_url", "") or ""
            from urllib.parse import urlparse as _urlparse
            try:
                _port = _urlparse(base_url if "://" in base_url else f"//{base_url}").port
            except ValueError:
                _port = None
            if _port == 11434 or "ollama" in base_url_hostname(base_url):
                fix = t("cli.banner.fix_ollama", tokens=str(MINIMUM_CONTEXT_LENGTH))
            elif _port == 1234:
                fix = t("cli.banner.fix_lm_studio")
            elif is_local_server(base_url, getattr(self, "provider", None)):  # llama.cpp / vLLM / any local server — not Ollama
                fix = t("cli.banner.fix_local_server",
                        tokens_k=str(MINIMUM_CONTEXT_LENGTH // 1000), tokens=str(MINIMUM_CONTEXT_LENGTH))
            else:
                fix = t("cli.banner.fix_config")
            self._console_print(f"[dim]   {fix}[/]")

        from hermes_cli.model_switch import is_nous_hermes_non_agentic
        if is_nous_hermes_non_agentic(getattr(self, "model", "") or ""):
            self._console_print()
            self._console_print(f"[bold yellow]{t('cli.banner.hermes_models_not_agentic')}[/]")
            self._console_print(f"[dim]   {t('cli.banner.hermes_models_lack_tools')}[/]")
            self._console_print(f"[dim]   {t('cli.banner.hermes_models_switch_hint')}[/]")

        # Project-local skills one-liner: trusted → count; untrusted-with-skills → point at
        # `hermes skills trust`. Never raises.
        try:
            from agent.skill_utils import (
                get_project_skills_dirs, get_untrusted_project_skills_root, iter_skill_index_files)
            _proj_dirs = get_project_skills_dirs()
            if _proj_dirs:
                _n = sum(sum(1 for _ in iter_skill_index_files(d, "SKILL.md")) for d in _proj_dirs)
                if _n:
                    self._console_print(f"[dim]{t('cli.banner.project_skills_loaded', count=str(_n))}[/]")
            else:
                _untrusted = get_untrusted_project_skills_root()
                if _untrusted is not None:
                    _root, _n = _untrusted
                    self._console_print(
                        f"[yellow]{t('cli.banner.project_skills_untrusted', count=str(_n), root=str(_root))}[/]")
        except Exception:
            logger.debug("project skills banner notice failed", exc_info=True)

        self._console_print()

    def _fast_command_available(self) -> bool:
        try:
            from hermes_cli.models import model_supports_fast_mode
        except Exception:
            return False
        agent = getattr(self, "agent", None)
        def route(field):
            return getattr(agent, field, None) or getattr(self, field, None)
        return model_supports_fast_mode(route("model"), provider=route("provider"), base_url=route("base_url"))

    def _command_available(self, slash_command: str) -> bool:
        if slash_command == "/fast":
            return self._fast_command_available()
        return True

    def show_help(self, arg: str = ""):
        """Display help. Bare /help shows categorized core commands with the skill list collapsed
        to one line; /help skills lists all skill commands; /help <query> filters by substring."""
        from cli import (
            ChatConsole, _BOLD, _DIM, _RST, _accent_hex, _cprint, _session_skill_commands,
            _termux_example_image_path, get_skill_bundles)
        from hermes_cli.commands import COMMAND_REGISTRY, HELP_SESSION_SUBGROUPS

        arg = (arg or "").strip()
        skill_commands = _session_skill_commands(self)

        def _row(cmd: str, desc: str, width: int = 15) -> None:
            ChatConsole().print(
                f"    [bold {_accent_hex()}]{cmd:<{width}}[/] [dim]-[/] {_escape(desc)}")

        # /help skills — the full list, kept out of the default view so core commands don't
        # scroll off screen.
        if arg.lower() in ("skills", "skill"):
            from hermes_cli import gateway_plugin_commands
            if skill_commands:
                _cprint(f"\n  ⚡ {_BOLD}{t('cli.help.skill_commands')}{_RST} "
                        f"({t('cli.help.n_installed', count=str(len(skill_commands)))}):")
                for cmd, info in sorted(skill_commands.items()):
                    _row(cmd, info['description'], 22)
            else:
                _cprint(f"\n  {t('cli.help.no_skill_commands')}")
            # Skills whose name is a built-in command never get a /<name> (agent.skill_commands guard).
            for note in gateway_plugin_commands.skill_notes(self):
                _cprint(f"    {_DIM}⚠ {note}{_RST}")
            _cprint("")
            return

        query = arg.lower() if arg else ""

        default_header = t("cli.help.header")
        try:
            from hermes_cli.skin_engine import get_active_help_header
            header = get_active_help_header(default_header)
        except Exception:
            header = default_header
        header = ((header or "").strip() or default_header)[:55]
        _cprint(f"\n{_BOLD}+{'-' * 55}+{_RST}")
        _cprint(f"{_BOLD}|{header:^55}|{_RST}")
        _cprint(f"{_BOLD}+{'-' * 55}+{_RST}")

        def _section(title: str, rows) -> None:
            """Print available/matching rows under a `── title ──` header (omitted if empty)."""
            printed_header = False
            for cmd, desc in rows:
                if not self._command_available(cmd):
                    continue
                if query and query not in cmd.lower() and query not in desc.lower():
                    continue
                if not printed_header:
                    _cprint(f"\n  {_BOLD}── {_help_section_title(title)} ──{_RST}")
                    printed_header = True
                _row(cmd, desc)

        # Rows come straight from the registry so descriptions resolve through the localized
        # ``CommandDef.describe()`` accessor (names/aliases stay identifiers).
        by_category: dict[str, list[tuple[str, str]]] = {}
        for cmd_def in COMMAND_REGISTRY:
            if cmd_def.gateway_only:
                continue
            desc = cmd_def.describe()
            rows = by_category.setdefault(cmd_def.category, [])
            rows.append((f"/{cmd_def.name}", t("cli.help.usage_suffix", description=desc, command=cmd_def.name,
                                              args=cmd_def.args_hint) if cmd_def.args_hint else desc))
            for alias in cmd_def.aliases:
                rows.append((f"/{alias}", t("cli.help.alias_suffix", description=desc, command=cmd_def.name)))

        for category, commands in by_category.items():
            if category != "Session":
                _section(category, commands)
                continue
            # The oversized Session category renders as sub-groups
            # (Session / Context / Background & Automation).
            sub_of = {f"/{n}": sub for sub, names in HELP_SESSION_SUBGROUPS.items() for n in names}
            buckets: dict[str, list[tuple[str, str]]] = {"Session": []}
            for _sub in HELP_SESSION_SUBGROUPS:
                buckets[_sub] = []
            for cmd, desc in commands:
                buckets[sub_of.get(cmd, "Session")].append((cmd, desc))
            for _sub in ("Session", *HELP_SESSION_SUBGROUPS.keys()):
                _section(_sub, buckets.get(_sub) or [])

        # Skill commands collapse to a one-line pointer by default so 60+ entries don't bury the
        # core reference; filter mode includes matching skill commands inline.
        if query:
            matched_skills = [
                (cmd, info) for cmd, info in sorted(skill_commands.items())
                if query in cmd.lower() or query in (info.get("description", "").lower())]
            if matched_skills:
                _cprint(f"\n  ⚡ {_BOLD}{t('cli.help.skill_commands')}{_RST} "
                        f"({t('cli.help.matching_query', query=arg)}):")
                for cmd, info in matched_skills:
                    _row(cmd, info['description'], 22)
        elif skill_commands:
            _cprint(
                f"\n  ⚡ {_BOLD}{t('cli.help.skill_commands')}{_RST}: "
                f"{t('cli.help.n_installed', count=str(len(skill_commands)))} "
                f"— {_DIM}/help skills{_RST} {t('cli.help.to_list_them')}")

        _bundles_now = get_skill_bundles()
        if _bundles_now and not query:
            _cprint(f"\n  ▣ {_BOLD}{t('cli.help.skill_bundles')}{_RST} "
                    f"({t('cli.help.n_installed', count=str(len(_bundles_now)))}):")
            for cmd, info in sorted(_bundles_now.items()):
                skill_count = len(info.get("skills", []))
                desc = info.get("description") or t("cli.help.load_n_skills", count=str(skill_count))
                ChatConsole().print(
                    f"    [bold {_accent_hex()}]{cmd:<22}[/] [dim]-[/] "
                    f"{_escape(desc)} [dim]({t('cli.help.n_skills', count=str(skill_count))})[/]")

        quick_commands = self.config.get("quick_commands", {})
        if quick_commands and not query:
            _cprint(f"\n  ⚡ {_BOLD}{t('cli.help.quick_commands')}{_RST} "
                    f"({t('cli.help.n_configured', count=str(len(quick_commands)))}):")
            for name, qcmd in sorted(quick_commands.items()):
                _row('/' + name, qcmd.get("description", qcmd.get("type", "")), 22)

        if query:
            _cprint(f"\n  {_DIM}{t('cli.help.filtered_by', query=arg)}{_RST}\n")
            return

        _cprint(f"\n  {_DIM}{t('cli.help.tip_line')}{_RST}")
        _cprint(f"  {_DIM}{t('cli.help.multiline_hint')}{_RST}")
        _cprint(f"  {_DIM}{t('cli.help.draft_editor_hint')}{_RST}")
        if _is_termux_environment():
            _cprint(f"  {_DIM}{t('cli.help.attach_image_hint', path=_termux_example_image_path())}{_RST}\n")
        else:
            _cprint(f"  {_DIM}{t('cli.help.paste_image_hint')}{_RST}\n")

    def show_tools(self):
        """Display available tools with kawaii ASCII art."""
        from hermes_cli.gateway_tools import session_tools
        remote = session_tools()  # the gateway session's catalog (its MCP + plugin tools included)
        if remote is not None:
            tools, get_toolset_for_tool = remote
        else:
            from cli import get_tool_definitions
            from tools.schemas import get_toolset_for_tool
            # Pre-assembly list: /tools is a discovery surface, so it must show the full catalog
            # including tools deferred behind the tool_search bridge (users verify MCP installs here).
            tools = get_tool_definitions(enabled_toolsets=self.enabled_toolsets,
                                         disabled_toolsets=self.disabled_toolsets, quiet_mode=True,
                                         skip_tool_search_assembly=True)
        if not tools:
            print(t("cli.tools.none_available"))
            return

        print()
        _ascii_box(t("cli.tools.header"), 78)
        print()

        toolsets: dict[str, list] = {}
        for tool in sorted(tools, key=lambda item: item["function"]["name"]):
            name = tool["function"]["name"]
            toolset = get_toolset_for_tool(name) or "unknown"
            desc = tool["function"].get("description", "").split("\n")[0]
            # First sentence: split on ". " (period+space) so "e.g." / "v2.0" stay intact.
            if ". " in desc:
                desc = desc[:desc.index(". ") + 1]
            toolsets.setdefault(toolset, []).append((name, desc))

        for toolset in sorted(toolsets.keys()):
            print(f"  [{toolset}]")
            for name, desc in toolsets[toolset]:
                print(f"    * {name:<20} - {desc}")
            print()

        print(f"  {t('cli.tools.total', count=str(len(tools)))}")
        print()

    def show_toolsets(self):
        """Display available toolsets with kawaii ASCII art."""
        from hermes_cli.cli_info_lines import toolsets_lines
        print("\n".join(toolsets_lines(self.enabled_toolsets)))

    def _handle_whoami_command(self):
        """Display slash-command access for the local CLI surface."""
        import getpass
        try:
            user_name = getpass.getuser() or "?"
        except Exception:
            user_name = "?"
        print()
        print(f"  {t('cli.whoami.you_label'):<15} {t('cli.whoami.you_value')}")
        print(f"  {t('cli.whoami.user_label'):<15} {user_name}")
        print(f"  {t('cli.whoami.tier_label'):<15} {t('cli.whoami.tier_value')}")
        print(f"  {t('cli.whoami.slash_commands_label'):<15} {t('cli.whoami.slash_commands_value')}")
        print()

    def _busy_inline_command(self, text: str, has_images: bool, names: tuple) -> bool:
        """True when ``text`` is a slash command in ``names`` typed while the agent is running.

        Such commands MUST bypass the normal ``_pending_input`` → ``process_loop`` path: the loop
        is blocked inside ``self.chat()`` for the whole run, so by the time the queued command is
        pulled, ``_agent_running`` has flipped back to False and it would be delivered as a
        next-turn message. Dispatching inline on the UI thread acts mid-run (``agent.steer()`` is
        thread-safe; ``/bg`` / ``/btw`` start their side session without touching the foreground turn).
        """
        from cli import _looks_like_slash_command
        if not text or has_images or not _looks_like_slash_command(text):
            return False
        if not getattr(self, "_agent_running", False):
            return False
        try:
            from hermes_cli.commands import resolve_command
            cmd = resolve_command(text.split(None, 1)[0].lower().lstrip('/'))
            return bool(cmd and cmd.name in names)
        except Exception:
            return False

    def _should_handle_steer_command_inline(self, text: str, has_images: bool = False) -> bool:
        """Return True when /steer or /queue should be dispatched immediately while the agent is
        running. Queued raw, ``/queue <prompt>`` only re-enqueued itself after the turn and
        ``/queue list|rm|edit`` could not inspect the queue until it had already drained."""
        return self._busy_inline_command(text, has_images, ("steer", "queue"))

    def _should_handle_background_command_inline(
        self, text: str, has_images: bool = False) -> bool:
        """Return True when /bg, /btw or /pause should be dispatched while the agent runs (their
        ``CommandDef`` entries declare ``busy_policy="dispatch"``; the classic CLI honours it here)."""
        return self._busy_inline_command(text, has_images, ("bg", "btw", "pause"))

    def _should_handle_stop_command_inline(self, text: str, has_images: bool = False) -> bool:
        """Return True when /stop should be dispatched while the agent runs: its ``CommandDef`` declares
        ``busy_policy="interrupt_then_dispatch"``, and queued it would only run after the turn it stops."""
        return self._busy_inline_command(text, has_images, ("stop",))

    def _quick_command(self, name: str) -> tuple[str, dict] | None:
        """The ``quick_commands`` entry ``/name`` runs → ``(key, entry)``; the typed spelling first
        (report_now ≠ report-now). Idle dispatch tries it before any plugin command, so a quick command
        owns its name mid-turn too, where it never dispatches beside the turn."""
        from hermes_cli.commands import registered_command_key
        quick = self.config.get("quick_commands", {}) or {}
        key = registered_command_key(quick, name)
        return None if key is None else (key, quick[key])

    def _should_handle_plugin_command_inline(self, text: str, has_images: bool = False) -> bool:
        """True for a plugin command registered with ``busy_policy="dispatch"`` typed while the agent
        runs (a side thread beside the turn); any other plugin command, or a quick command shadowing
        one (:meth:`_quick_command`), still waits for the turn."""
        from cli import _looks_like_slash_command
        if not text or has_images or not getattr(self, "_agent_running", False) or not _looks_like_slash_command(text):
            return False
        name = text.split(None, 1)[0].lstrip("/").lower()
        if self._quick_command(name) is not None:
            return False
        from hermes_cli import gateway_plugin_commands
        try:
            return gateway_plugin_commands.runs_mid_turn(self, name)
        except Exception:  # health: allow BLE001 -- an unreadable registry keeps main's queueing
            return False

    def _run_plugin_command_beside_turn(self, text: str) -> None:
        """Run ``text`` (a mid-turn plugin command) on a thread of its own, never the UI thread: its
        handler (on the gateway: a ``slash.exec`` with no deadline) may ask a choice through the
        clarify panel, which the UI thread must stay free to draw and answer. Several may run at once,
        each holding its own Ctrl+C wait (``gateway_connection.hold_wait``)."""
        from agent.memory_provider import spawn_context_thread
        spawn_context_thread(self.process_command, args=(text,), name="hermes-plugin-command").start()

    def handle_bang_shell(self, text: str) -> bool:
        """Run a ``!<command>`` submission. Returns True when it was handled.

        Dispatched from the input loop BEFORE slash routing and before anything is queued for the
        agent, so a bang command never becomes a turn: nothing touches ``conversation_history``,
        zero tokens, role alternation / prompt caching untouched by construction
        (tests/hermes_cli/test_bang_shell_mode.py). Returns False when the text is not a bang command or
        bang mode is disabled for this context (gateway/cron), so the caller routes normally.
        """
        from cli import _rich_text_from_ansi
        from hermes_cli.bang_shell import (
            USAGE_HINT, bang_shell_enabled, check_bang_approval, is_bang_command,
            parse_bang_command, resolve_bang_cwd, run_bang_command)

        if not is_bang_command(text):
            return False
        if not bang_shell_enabled():
            # Gateway / cron / API: no composer, no human at a keyboard, and those users already
            # have shells — route normally rather than becoming remote execution.
            return False

        command = parse_bang_command(text)
        if not command:  # bare `!` — show what the feature does
            self._console_print(f"[dim]{USAGE_HINT}[/]")
            return True

        approval = check_bang_approval(command)
        if not approval.get("approved"):
            message = approval.get("message") or t(
                "cli.shell.command_denied",
                reason=approval.get("description") or t("cli.shell.flagged_as_dangerous"))
            self._console_print(f"[bold red]{_escape(str(message))}[/]")
            return True

        exit_code = run_bang_command(
            command,
            cwd=resolve_bang_cwd(getattr(self, "session_id", None)),
            writer=lambda line: self._console_print(_rich_text_from_ansi(line)))
        if exit_code:
            self._console_print(f"[dim]{t('cli.shell.exited', code=str(exit_code))}[/]")
        sync_resume = getattr(self, "_sync_program_resume", None)
        if callable(sync_resume):
            sync_resume(force=True)
        return True

    def _cmd_platforms(self, cmd: str) -> None:
        """``/platforms [list]`` shows status; pause/resume act on a running gateway's adapter."""
        from hermes_cli.cli_info_lines import platforms_verb_notice
        if notice := platforms_verb_notice(" ".join(cmd.split()[1:])):
            print(f"  {notice}")
            return
        self._show_gateway_status()

    def _show_gateway_status(self):
        """Show status of the gateway and connected messaging platforms."""
        from hermes_cli.cli_info_lines import platforms_lines
        print("\n".join(platforms_lines()))

    def _print_random_tip(self) -> None:
        """Best-effort discovery tip (startup + /clear); never raises."""
        try:
            from hermes_cli.tips import get_random_tip
            _tip = get_random_tip()
            try:
                from hermes_cli.skin_engine import get_active_skin
                _tip_color = get_active_skin().get_color("banner_dim", "#B8860B")
            except Exception:
                _tip_color = "#B8860B"
            self._console_print(f"[dim {_tip_color}]{t('cli.tip_line', tip=_tip)}[/]")
        except Exception:
            pass

    def _toggle_verbose(self):
        """Cycle tool progress mode: off → new → all → verbose → off.

        Tool-progress display is INDEPENDENT of global DEBUG logging: this never changes
        ``self.verbose`` or the agent's ``verbose_logging`` / ``quiet_mode`` (those belong to
        ``-v`` and ``/verbose-logging``).
        """
        try:
            idx = _TOOL_PROGRESS_CYCLE.index(self.tool_progress_mode)
        except ValueError:
            idx = 2  # default to "all"
        self._apply_tool_progress_mode(_TOOL_PROGRESS_CYCLE[(idx + 1) % len(_TOOL_PROGRESS_CYCLE)])

    def _handle_verbose_command(self, cmd_original: str) -> None:
        """``/verbose`` cycles; ``/verbose off|new|all|verbose`` sets the level; ``/verbose focus
        [on|off|status]`` toggles focus view (one "how much detail do I see" command)."""
        from cli import _cprint
        _name, word, rest = (cmd_original.strip().split(maxsplit=2) + ["", ""])[:3]
        word = word.lower()
        if not word:
            return self._toggle_verbose()
        if word in _TOOL_PROGRESS_CYCLE:
            return self._apply_tool_progress_mode(word)
        if word == "focus":
            return self._handle_focus_command(f"/focus {rest}".strip())
        _cprint(f"  {t('cli.verbose.usage')}")

    def _apply_tool_progress_mode(self, mode: str) -> None:
        """Make *mode* the live tool-progress mode and print its label (the /verbose write path)."""
        from cli import _cprint, save_config_value
        self.tool_progress_mode = mode

        # /verbose is the explicit tool-progress control, so cycling it takes ownership of the
        # mode back from focus view (else a "focus" badge + hidden-line counts would show while
        # tool lines visibly print). Display-only state change.
        if getattr(self, "_focus_view_enabled", False):
            self._focus_view_enabled = False
            self._focus_saved_tool_progress = None
            self._focus_hidden_lines = 0
            self._focus_last_counted_tool = None
            from hermes_cli.focus_view import FOCUS_CONFIG_KEY
            save_config_value(FOCUS_CONFIG_KEY, False)  # reports its own failure and returns False

        if self.agent:
            self.agent.reasoning_callback = self._current_reasoning_callback()
            # Sync the live agent so tool_executor rendering reflects the new mode this turn.
            self.agent.tool_progress_mode = self.tool_progress_mode

        _cprint(_tool_progress_label(self.tool_progress_mode))

    def _handle_usage_command(self, cmd_original: str):
        """Dispatch `/usage [reset [--force]]`: bare `/usage` is the classic display; `reset`
        redeems one banked Codex rate-limit reset credit (refuses unless exhausted or --force)."""
        parts = cmd_original.split()
        args = [p.lower() for p in parts[1:]]
        if args and args[0] == "reset":
            self._usage_reset(force="--force" in args[1:])
            return
        if args:
            print(f"  {t('cli.usage.unknown_subcommand', args=' '.join(parts[1:]))}")
            return
        self._show_usage()

    def _account_usage_view(self) -> tuple[list[str], list[str], bool, Any]:
        """``(plan-limit lines, Nous section lines, nous_route, Nous dollar model or None)`` for `/usage`, from
        one Nous account read. On a gateway session the owner answers for the route the session runs
        (``session.account_usage``): this process's provider/base_url pair is not that route once /model or a
        fallback moved the provider (the launch base_url stays). Off the gateway, the CLI's own route."""
        from agent.billing_links import is_nous_inference_route
        from hermes_cli.gateway_client import GatewayClientError
        from hermes_cli.gateway_side import connection_for
        if (connection := connection_for(self)) is not None:
            try:
                view = connection.call("session.account_usage", session_id=self.session_id, timeout=25) or {}
            except GatewayClientError:
                return [], [], False, None  # a failed read says nothing about the route: no Nous CTA
            from agent.billing_usage import usage_model_from_wire
            return (list(view.get("lines") or []), list(view.get("nous_lines") or []), view.get("nous_route") is True,
                    usage_model_from_wire(view.get("nous_usage")))
        from agent.account_usage_nous import nous_usage_view
        provider, base_url = self._agent_or_self("provider") or "", self._agent_or_self("base_url") or ""
        nous_route = is_nous_inference_route(provider, base_url)
        nous_lines, usage = nous_usage_view(nous_route=nous_route,
                                            credits_state=getattr(self.agent, "_credits_state", None) if self.agent else None)
        return self._local_account_limit_lines(), nous_lines, nous_route, usage

    def _print_usage_account_blocks(self) -> bool:
        """`/usage`'s account blocks: the active provider's limits, then the Nous section whenever Nous is
        signed in (its own heading off a Nous route), then the `/billing topup` CTA on a Nous route only. True if
        anything printed."""
        lines, nous_lines, nous_route, usage = self._account_usage_view()
        shown = self._print_account_limits(lines)
        if not nous_route:
            return self._print_account_limits(nous_lines) or shown
        # The Nous route keeps main's two-bar balance block and its call to action.
        if self._print_nous_balance(usage, nous_lines):
            self._print_usage_cta()
            return True
        return shown

    def _agent_or_self(self, name: str):
        """Provider-ish attribute from the live agent, falling back to the CLI's own value."""
        return (getattr(self.agent, name, None) if self.agent else None) or getattr(self, name, None)

    def _usage_reset(self, force: bool = False):
        """`/usage reset [--force]` — redeem one banked Codex reset credit."""
        if str(self._agent_or_self("provider") or "").strip().lower() != "openai-codex":
            print(f"  {t('cli.usage.reset_wrong_provider')}")
            print(f"  {t('cli.usage.reset_switch_hint')}")
            return
        from agent.account_usage import redeem_codex_reset_credit

        print(f"  {t('cli.usage.checking_reset_credits')}")
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as _pool:
            try:
                result = _pool.submit(
                    redeem_codex_reset_credit, base_url=self._agent_or_self("base_url"),
                    api_key=self._agent_or_self("api_key"), force=force,
                ).result(timeout=45.0)
            except concurrent.futures.TimeoutError:
                print(f"  {t('cli.usage.codex_timeout')}")
                return
        print(f"  {result.message}")

    def _show_context_breakdown(self, cmd_original: str = ""):
        """`/context [all]` — 5×20 glyph grid (cell ≈ 1% of the window) plus an estimated
        per-category table; `all` appends per-skill / per-toolset costs. Read-only: same chars/4
        engine as the desktop popover (agent.compaction.ui.display) — no provider calls, no cache impact."""
        from hermes_cli.gateway_side import connection_for
        if (connection := connection_for(self)) is not None:
            return self._show_gateway_context_breakdown(connection)
        if not self.agent:
            print(f"  {t('cli.shared.no_active_agent')}")
            return

        args = cmd_original.split(maxsplit=1)[1].strip().lower() if " " in cmd_original else ""
        expanded = args in {"all", "full", "details"}

        from agent.compaction.ui.display import (
            compute_context_details, compute_session_context_breakdown,
            render_context_breakdown_lines)
        try:
            payload = compute_session_context_breakdown(self.agent, self.conversation_history)
        except Exception as e:
            print(f"  {t('cli.context.compute_failed', error=str(e))}")
            return

        details = None
        if expanded:
            try:
                details = compute_context_details(self.agent)
            except Exception:
                details = {"skills": [], "toolsets": []}

        from agent.context_file_sources import context_file_sources_for_agent, render_context_file_lines
        try:
            file_lines = render_context_file_lines(context_file_sources_for_agent(self.agent))
        except Exception:
            file_lines = []

        print()
        print(f"  {t('cli.context.header', model=payload.get('model') or self.model)}")
        print()
        for line in render_context_breakdown_lines(payload, details=details, grid=True) + ([""] + file_lines if file_lines else []):
            print(f"  {line}")
        print()

    def _show_gateway_context_breakdown(self, connection):
        """Main's ``/context`` grid and table over the gateway agent's own breakdown
        (``session.context_breakdown``): the session's prompt, tools and transcript live there."""
        from agent.compaction.ui.display import render_context_breakdown_lines
        from agent.context_file_sources import render_context_file_lines
        from hermes_cli.gateway_client import GatewayClientError
        try:
            payload = connection.call("session.context_breakdown", session_id=self.session_id)
        except GatewayClientError as e:
            print(f"  {t('cli.context.compute_failed', error=str(e))}")
            return
        if not payload.get("categories"):
            print(f"  {t('cli.shared.no_active_agent')}")
            return
        file_lines = render_context_file_lines(payload.get("context_files") or [])
        print()
        print(f"  {t('cli.context.header', model=payload.get('model') or self.model)}")
        print()
        for line in render_context_breakdown_lines(payload, grid=True) + (["", *file_lines] if file_lines else []):
            print(f"  {line}")
        print()

    def _show_usage(self):
        """Rate limits + session token usage (when a live agent exists) + Nous credits.

        The Nous credits block is agent-independent (portal fetch), so it runs even with no live
        agent — the TUI's /usage slash-worker resumes the session WITHOUT building an agent.
        """
        from cli import datetime, format_duration_compact

        def _credits_or(fallback: str) -> None:
            # Account limits (e.g. Codex subscription windows) need only the configured provider
            # plus on-disk credentials, so they render without a live agent too (#42904).
            if not self._print_usage_account_blocks():
                print(fallback)

        if not self.agent:
            # A resumed session before its first turn: its saved cache window still says live or cold.
            from agent.prompt_cache_clock import render_prompt_cache_state
            if cache_state := render_prompt_cache_state(self._status_bar_cache_warm_until(None)):
                print(f"  {t('cli.usage.label_prompt_cache'):<17} {cache_state}")
            _credits_or(t("cli.shared.no_active_agent"))
            return
        agent = self.agent
        calls = agent.session_api_calls
        if calls == 0:
            _credits_or(t("cli.usage.no_api_calls"))
            return

        rl_state = agent.get_rate_limit_state()
        if rl_state and rl_state.has_data:
            from agent.rate_limit_tracker import format_rate_limit_display
            print()
            print(format_rate_limit_display(rl_state))
            print()

        input_tokens = getattr(agent, "session_input_tokens", 0) or 0
        output_tokens = getattr(agent, "session_output_tokens", 0) or 0
        reasoning_tokens = getattr(agent, "session_reasoning_tokens", 0) or 0
        from agent.compaction.ui.display import context_snapshot
        meter = context_snapshot(agent)
        last_prompt = meter.prompt_tokens if meter is not None else 0
        ctx_len = meter.context_window if meter is not None else 0
        pct = meter.percent if meter is not None else 0
        elapsed = format_duration_compact((datetime.now() - self.session_start).total_seconds())

        def _label_row(key: str, value: str) -> None:
            # Labels are re-padded here (not in the catalog) so translated widths still align.
            print(f"  {t(key):<26} {value}")

        print(f"  {t('cli.usage.header_session')}")
        print(f"  {'─' * 40}")
        _label_row("cli.usage.label_model", str(agent.model))
        _label_row("cli.usage.label_input_tokens", f"{input_tokens:>10,}")
        _label_row("cli.usage.label_output_tokens", f"{output_tokens:>10,}")
        if reasoning_tokens:
            _label_row("cli.usage.label_reasoning_subset", f"{reasoning_tokens:>10,}")
        _label_row("cli.usage.label_prompt_tokens_total", f"{agent.session_prompt_tokens:>10,}")
        _label_row("cli.usage.label_completion_tokens", f"{agent.session_completion_tokens:>10,}")
        _label_row("cli.usage.label_total_tokens", f"{agent.session_total_tokens:>10,}")
        _label_row("cli.usage.label_api_calls", f"{calls:>10,}")
        _label_row("cli.usage.label_session_duration", f"{elapsed:>10}")
        print(f"  {'─' * 40}")
        mark = "~" if meter is not None and meter.estimated else ""
        from agent.compaction.context_accounting import agent_context_suffix
        pin_suffix = agent_context_suffix(agent)  # " (pinned)" / " (fallback)"
        print(f"  {t('cli.usage.label_current_context'):<17} {mark}{last_prompt:,} / {ctx_len:,} ({mark}{pct}%){pin_suffix}")
        print(f"  {t('cli.usage.label_messages'):<17} {len(self.conversation_history)}")
        print(f"  {t('cli.usage.label_compressions'):<17} {meter.compression_count if meter is not None else 0}")
        from agent.prompt_cache_clock import render_prompt_cache_state
        if cache_state := render_prompt_cache_state(getattr(agent, "prompt_cache_warm_until", None)):
            print(f"  {t('cli.usage.label_prompt_cache'):<17} {cache_state}")

        self._print_usage_account_blocks()

        if self.verbose:
            logging.getLogger().setLevel(logging.DEBUG)
            for noisy in ('openai', 'openai._base_client', 'httpx', 'httpcore', 'asyncio', 'hpack', 'grpc', 'modal'):
                logging.getLogger(noisy).setLevel(logging.WARNING)
        else:
            logging.getLogger().setLevel(logging.INFO)

    def _local_account_limit_lines(self) -> list[str]:
        """This process's route's provider account limits: the live agent's, else the CLI's configured
        provider (the TUI/Desktop slash-worker runs without an agent). Off-thread with a hard timeout so
        slow provider APIs don't hang the prompt; failures are non-fatal. Lazy import: pulls the
        OpenAI SDK chain."""
        provider = self._agent_or_self("provider")
        if not provider:
            return []
        from agent.account_usage import account_limit_lines
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as _pool:
            try:
                return _pool.submit(
                    account_limit_lines, provider, base_url=self._agent_or_self("base_url"),
                    api_key=self._agent_or_self("api_key"),
                ).result(timeout=10.0)
            except concurrent.futures.TimeoutError:
                return []
            except Exception:  # a provider's own fetch or render: /usage still prints the rest
                logging.getLogger(__name__).debug("account limits for /usage failed", exc_info=True)
                return []

    def _print_account_limits(self, lines: list[str]) -> bool:
        """The provider account limits block of `/usage`; True if anything printed."""
        if not lines:
            return False
        print()
        for line in lines:
            print(f"  {line}")
        return True

    def _show_insights(self, command: str = "/insights"):
        """Show usage insights and analytics from session history (`--days N` / `N`, `--source`)."""
        parts = command.split()
        days = 30
        source = None
        i = 1
        while i < len(parts):
            if parts[i] == "--days" and i + 1 < len(parts):
                try:
                    days = int(parts[i + 1])
                except ValueError:
                    print(f"  {t('gateway.insights.invalid_days', value=parts[i + 1])}")
                    return
                i += 2
            elif parts[i] == "--source" and i + 1 < len(parts):
                source = parts[i + 1]
                i += 2
            else:
                if parts[i].isdigit():
                    days = int(parts[i])
                i += 1

        from types import SimpleNamespace
        from hermes_cli.main_agent_cmds import cmd_insights

        cmd_insights(SimpleNamespace(days=days, source=source))

    def _check_config_mcp_changes(self) -> None:
        """Detect mcp_servers changes in config.yaml (polled from process_loop every
        CONFIG_WATCH_INTERVAL seconds) and react.

        Default (``mcp.auto_reload_on_config_change: true``) auto-triggers ``_reload_mcp()``.
        When opted out it only notifies and points at ``/reload mcp`` — every reload rebuilds the
        tool surface and INVALIDATES the provider prompt cache (next message re-sends the full
        prefix), so silent reloads are wrong when external tooling rewrites config.yaml often.

        Instead it notifies the user that the config changed and that they can apply it with ``/reload mcp``
        — while warning that ``/reload mcp`` rebuilds the tool surface and **invalidates the provider prompt
        cache** (the next message re-sends the full input prefix, expensive on long-context / high-reasoning
        models). See #1474.
        """
        from hermes_cli.config_backend import config_version_or_none, read_config_doc

        now = time.monotonic()
        if now - self._last_config_check < CONFIG_WATCH_INTERVAL:
            return
        self._last_config_check = now

        from hermes_cli.config import get_config_path as _get_config_path
        cfg_path = _get_config_path()
        sig = config_version_or_none(cfg_path)
        if sig is None:
            return
        if sig == self._config_sig:
            return  # unchanged — fast path

        self._config_sig = sig
        try:
            new_cfg = read_config_doc(cfg_path) or {}
        except Exception:
            return

        # Expand ${VAR} templates so the comparison matches the init snapshot (populated from the
        # deep-merged + expanded config); otherwise any save_config_value() rewrite of an
        # unrelated key would false-positive on "${POWERMEM_API_KEY}" vs its expanded value.
        from hermes_cli.config import _expand_env_vars
        new_mcp = _expand_env_vars(new_cfg.get("mcp_servers") or {})
        if new_mcp == self._config_mcp_servers:
            return  # some other section was edited

        # Read the toggle from the config just parsed so the user can flip it in the same edit;
        # missing key means default-on.
        _mcp_cfg = new_cfg.get("mcp")
        _auto = _mcp_cfg.get("auto_reload_on_config_change", True) if isinstance(_mcp_cfg, dict) else True
        self._config_mcp_servers = new_mcp

        if not _auto:
            print()
            print(t("cli.mcp_watch.changed_reload_skipped"))
            print(f"   {t('cli.mcp_watch.not_applied_run')}")
            print("     /reload mcp")
            print(f"   {t('cli.mcp_watch.cache_note')}")
            return

        # Separate thread so a hung MCP server can't block process_loop (freezing the TUI).
        print()
        print(t("cli.mcp_watch.changed_reloading"))
        threading.Thread(target=self._reload_mcp, daemon=True).start()

    def _check_skin_reload(self) -> None:
        """Detect skin changes and hot-reload the TUI style.

        Primary path is event-driven: a daemon fsnotify thread (watchfiles /
        notify backend, started by ``_start_skin_watcher``) sets
        ``_skin_dirty`` on config/skin writes, and this idle-tick check does
        no stat and no parse until the flag is set. When fsnotify is
        unavailable (or its thread died) it falls back to interval polling
        every SKIN_WATCH_INTERVAL seconds.

        Tracks ``display.skin`` in config.yaml AND the active skin file's
        ``(mtime_ns, size)`` — an external rewrite of the same-named skin
        (e.g. a theme-sync script regenerating ``sync-theme.yaml``) reloads
        without a name switch. A per-window pin (``/skin NAME --window``)
        overrides the default: only the pinned skin's file is followed and
        config.yaml changes are ignored. Activation mirrors the
        ``/skin`` handler: ``set_active_skin()`` + accent reset + TUI repaint.
        """
        watcher = getattr(self, "_skin_watcher_thread", None)
        dirty = getattr(self, "_skin_dirty", None)
        if dirty is not None and watcher is not None and watcher.is_alive():
            if not dirty.is_set():
                return  # no fsnotify event — no stat, no parse
            dirty.clear()
        else:
            now = time.monotonic()
            if now - getattr(self, "_last_skin_check", 0.0) < SKIN_WATCH_INTERVAL:
                return
            self._last_skin_check = now

        from hermes_cli.config_backend import read_config_doc
        from hermes_cli.skin_engine import user_skin_file_signature

        override = getattr(self, "_session_skin_override", None)
        if override is not None:
            # Pinned window: follow only the override skin's file; a default
            # change in config.yaml must not yank this window off its skin.
            new_skin = override
        else:
            try:
                from hermes_cli.config import get_config_path as _get_config_path
                new_cfg = read_config_doc(_get_config_path()) or {}
            except Exception:
                return
            display = new_cfg.get("display") or {}
            new_skin = display.get("skin", "default")
            if not isinstance(new_skin, str) or not new_skin.strip():
                new_skin = "default"
            else:
                new_skin = new_skin.strip()

        sig = (new_skin, user_skin_file_signature(new_skin))
        if not hasattr(self, "_skin_sig"):
            self._skin_sig = sig
            return  # first sighting baselines silently — never a startup notice
        if sig == self._skin_sig:
            return  # unchanged — fast path
        self._skin_sig = sig

        from hermes_cli.skin_engine import list_skins
        if new_skin not in {s["name"] for s in list_skins()}:
            print()
            print(t("cli.skin_watch.unknown_skin", name=new_skin))
            return

        try:
            from cli import _ACCENT
            from hermes_cli.skin_engine import set_active_skin
            set_active_skin(new_skin)
            _ACCENT.reset()
            _repaint = getattr(self, "_apply_tui_skin_style", None)
            if callable(_repaint):
                _repaint()
        except Exception:
            logging.getLogger(__name__).warning("skin watcher reload failed", exc_info=True)
            return
        print()
        print(t("cli.skin_watch.changed", name=new_skin))

    def _start_skin_watcher(self) -> None:
        """Spawn the daemon fsnotify thread driving ``_check_skin_reload``.

        Watches config.yaml and ``skins/*.yaml`` via watchfiles (Rust notify
        backend: inotify / FSEvents / ReadDirectoryChanges — no polling).
        The thread only sets the ``_skin_dirty`` event; activation stays on
        the UI thread in the idle tick, where prompt_toolkit style mutation
        is safe. Missing watchfiles, a missing skins dir, or any watcher
        failure leaves the event path armed but idle, and the check falls
        back to interval polling — startup never fails because of this.
        """
        thread = getattr(self, "_skin_watcher_thread", None)
        if thread is not None and thread.is_alive():
            return
        try:
            from watchfiles import watch as _watch
        except ImportError:
            logging.getLogger(__name__).debug(
                "watchfiles unavailable — skin reload uses interval polling")
            return
        try:
            from hermes_cli.config import get_config_path as _get_config_path
            from hermes_constants import get_hermes_home
            cfg_path = str(_get_config_path())
            skins_dir = str(get_hermes_home() / "skins")
            os.makedirs(skins_dir, exist_ok=True)
        except Exception:
            logging.getLogger(__name__).debug(
                "skin watcher paths unresolvable — using interval polling",
                exc_info=True)
            return
        dirty = getattr(self, "_skin_dirty", None)
        if dirty is None:
            dirty = threading.Event()
            self._skin_dirty = dirty

        def _wanted(_change, path):
            return path == cfg_path or (
                path.endswith(".yaml") and path.startswith(skins_dir + os.sep))

        def _loop():
            try:
                for _changes in _watch(cfg_path, skins_dir, watch_filter=_wanted):
                    dirty.set()
            except Exception:
                logging.getLogger(__name__).warning(
                    "skin watcher stopped — falling back to interval polling",
                    exc_info=True)

        thread = threading.Thread(target=_loop, name="skin-watch", daemon=True)
        thread.start()
        self._skin_watcher_thread = thread

    def _confirm_and_reload_mcp(self, cmd_original: str = "") -> None:
        """Interactive /reload mcp — confirm (Approve Once / Always Approve / Cancel, gated by
        ``approvals.mcp_reload_confirm``, default on), then reload. The config watcher's
        auto-reload calls ``_reload_mcp`` directly. Reloading invalidates the provider prompt cache
        (tool schemas are baked into the system prompt), hence the warning. A word typed after it
        (``/reload mcp now|always|cancel``) is that answer, as on the gateway; "always" is saved once the
        reload has run."""
        typed = (cmd_original.split(maxsplit=2) + ["", ""])[2]
        choice = mcp_reload_choice({"answer": typed})
        if choice == "cancel":
            print(t("cli.modal.cancelled", command="reload mcp", unchanged=t("cli.reload_mcp.unchanged")))
            return
        if choice is None:
            choice = _gated_confirm(
                self, "reload mcp", MCP_RELOAD_GATE,
                title=t("cli.reload_mcp.title"),
                detail=t("cli.reload_mcp.detail"),
                choices=_reload_mcp_choices(),
                unchanged=t("cli.reload_mcp.unchanged"))
        if choice is None:
            return
        with self._busy_command(self._slow_command_status(cmd_original)):
            self._reload_mcp()
        # The gateway's own rule and words: saved, the prompt is now off; not saved, it stays on.
        if line := mcp_reload_opt_out(choice)[1]:
            print(f"  {line}")

    def _reload_gateway_mcp(self, connection):
        """``/reload mcp`` on the shared gateway: the gateway owns the MCP servers and the session's
        agent, so it reconciles them with config and refreshes its agents (``reload.mcp``); main's
        "Agent updated" line then counts the tools the gateway session now loads."""
        from hermes_cli.gateway_client import GatewayClientError
        if not self._command_running:
            print(t("cli.reload_mcp.reloading"))
        try:
            result = connection.call("reload.mcp", session_id=self.session_id, confirm=True)
            snapshot = connection.call("session.resume", session_id=self.session_id) or {}
        except GatewayClientError as e:
            print(f"  {t('gateway.reload_mcp.failed', error=str(e))}")
            return
        print(f"  {result.get('message') or ''}".rstrip())
        connection.state(self.session_id).adopt_snapshot(snapshot)
        info = snapshot.get("info") or {}
        count = info.get("tool_count")
        if not isinstance(count, int):
            count = sum(len(names or []) for names in (info.get("tools") or {}).values())
        print(f"  {t('cli.reload_mcp.agent_updated', count=str(count))}")

    def _reload_mcp(self):
        """Reload MCP servers: disconnect all, re-read config.yaml, reconnect, then refresh the
        agent's tool list so the model sees the updated tools on the next turn."""
        from hermes_cli.gateway_side import connection_for
        if (connection := connection_for(self)) is not None:
            return self._reload_gateway_mcp(connection)
        try:
            from tools.mcp.manager import get_mcp_manager
            from tools.mcp.runtime import connected_mcp_server_names
            from agent.tool_snapshot import reprobe_tool_availability
            from tools.registry import registry
            mgr = get_mcp_manager()
            old_servers = connected_mcp_server_names()
            if not self._command_running:
                print(t("cli.reload_mcp.reloading"))

            mgr.retry_connections_now()
            reconciled = mgr.reconcile() or {}
            woken = mgr.wake_disconnected()
            mgr.refresh_tools()
            reprobe_tool_availability()
            connected_servers = connected_mcp_server_names()
            new_tools = [
                tool_name
                for name in sorted(connected_servers)
                for tool_name in registry.get_tool_names_for_toolset(f"mcp-{name}")
            ]
            restarted_names = (
                (set(reconciled.get("added") or ()) & old_servers)
                | (set(woken) & connected_servers)
            )
            # English labels are model-facing (the [IMPORTANT: …] note below); the printed lines
            # resolve their own localized key per bucket.
            diff = {
                "Added": connected_servers - old_servers - restarted_names,
                "Removed": old_servers - connected_servers,
                "Reconnected": restarted_names}
            for label, key in (("Reconnected", "cli.reload_mcp.reconnected"), ("Added", "cli.reload_mcp.added"),
                               ("Removed", "cli.reload_mcp.removed")):
                if diff[label]:
                    print(f"  {t(key, names=', '.join(sorted(diff[label])))}")
            if not connected_servers:
                print(f"  {t('gateway.reload_mcp.none_connected')}")
            else:
                print(f"  {t('cli.reload_mcp.tools_available', tools=str(len(new_tools)), servers=str(len(connected_servers)))}")

            # Route through the shared helper so this path stays in lockstep with the TUI RPC /
            # gateway reload / late-binding paths (name-diff, thread-safe, additive-preserving so
            # memory-provider and context-engine tools survive the rebuild).
            if self.agent is not None:
                from agent.tool_snapshot import refresh_agent_mcp_tools
                # Pick up servers ENABLED in config this session: enabled_toolsets was resolved at
                # startup, so merge now-connected names in (unless `all`/`*` is pinned) so a
                # freshly-added server isn't filtered out. Mirrors startup (see __init__).
                enabled_override = None
                et = self.enabled_toolsets
                if et and "all" not in et and "*" not in et:
                    merged = list(et)
                    for _name in sorted(connected_servers):
                        if _name not in merged:
                            merged.append(_name)
                    enabled_override = merged
                refresh_agent_mcp_tools(self.agent, enabled_override=enabled_override, quiet_mode=True)
                if enabled_override is not None:
                    self.enabled_toolsets = enabled_override

            from agent.plugin_live_notes import queue_plugin_notice
            from tools.mcp.schema import format_mcp_reconcile_notice
            notice = format_mcp_reconcile_notice(
                added=list(diff.get("Added") or ()),
                removed=list(diff.get("Removed") or ()),
                restarted=list(diff.get("Reconnected") or ()),
                tool_count=len(new_tools),
            )
            if self.agent is not None:
                queue_plugin_notice(self.agent, "mcp:reconcile", notice)

            print(f"  {t('cli.reload_mcp.agent_updated', count=str(len(self.agent.tools if self.agent else [])))}")
        except Exception as e:
            print(f"  {t('gateway.reload_mcp.failed', error=str(e))}")

    def _reload_skills(self) -> None:
        """Reload skills: rescan ~/.hermes/skills/ and queue a note for the next user turn.

        Skills are invoked at runtime (``/skill-name``, ``skills_list``, ``skill_view``), not from
        the system prompt, so this does NOT clear the prompt cache. If anything was added/removed
        a one-shot note is prepended to the NEXT user message (``_pending_skills_reload_note``,
        same pattern as ``_pending_model_switch_note``) — nothing is written to
        conversation_history, so message alternation stays intact.
        """
        try:
            from hermes_cli.gateway_tools import process_view
            if not self._command_running:
                print(t("cli.reload_skills.reloading"))
            view = process_view()
            if view is not None:  # the gateway session's rescan (its plugin skills too): nothing is scanned here
                result = (view.connection.call("skills.reload", session_id=view.session_id) or {}).get("result") or {}
                from hermes_cli.gateway_plugin_commands import invalidate
                invalidate(self)  # /help, completion and dispatch read the rescanned list
            else:
                from agent.skill_commands import reload_skills
                result = reload_skills()
            added = result.get("added", [])      # [{"name", "description"}, ...]
            removed = result.get("removed", [])
            total = result.get("total", 0)

            if not added and not removed:
                print(f"  {t('gateway.reload_skills.no_new')}")
                print(f"  {t('cli.reload_skills.total', count=str(total))}")
                return

            if added:
                print(f"  {t('cli.reload_skills.added_header')}")
                for item in added:
                    print(f"  {_skill_line(item)}")
            if removed:
                print(f"  {t('cli.reload_skills.removed_header')}")
                for item in removed:
                    print(f"  {_skill_line(item)}")
            print(f"  {t('cli.reload_skills.total', count=str(total))}")

            # Same shape as the system prompt's skill catalog (``    - name: description``).
            sections = ["[USER INITIATED SKILLS RELOAD:"]
            if added:
                sections += ["", "Added Skills:", *(_skill_line(item) for item in added)]
            if removed:
                sections += ["", "Removed Skills:", *(_skill_line(item) for item in removed)]
            sections += ["", "Use skills_list to see the updated catalog.]"]
            self._pending_skills_reload_note = "\n".join(sections)
        except Exception as e:
            print(f"  {t('gateway.reload_skills.failed', error=str(e))}")

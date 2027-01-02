"""Slash command registry for the Hermes CLI and gateway.

Every consumer -- CLI help, gateway dispatch, Telegram BotCommands, Slack
subcommand mapping, autocomplete -- derives from ``COMMAND_REGISTRY``. To add a
command, append a ``CommandDef``; to add an alias, set ``aliases=("short",)``.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Optional

from utils import is_truthy_value
from agent.i18n import t
from hermes_constants import INDICATOR_STYLES, display_hermes_home

logger = logging.getLogger(__name__)


def _localized(key: str, default: str) -> str:
    """``t(key)`` with *default* when no catalog (not even ``en``) carries the key."""
    value = t(key)
    return default if value == key else value


# Category identifiers -> ``slash.category.<slug>`` (identifiers stay English; labels are localized
# only at render time via ``category_label``).
_CATEGORY_SLUGS: dict[str, str] = {
    "Session": "session", "Configuration": "configuration", "Info": "info",
    "Tools & Skills": "tools_skills", "Plugins": "plugins", "Exit": "exit",
    "Context": "context", "Background & Automation": "background_automation",
}


def category_label(category: str) -> str:
    """Localized label for a registry category / help sub-group identifier."""
    slug = _CATEGORY_SLUGS.get(category)
    return _localized(f"slash.category.{slug}", category) if slug else category


@dataclass(frozen=True)
class CommandDef:
    """Definition of a single slash command."""
    name: str                          # canonical name without slash: "background"
    description: str                   # human-readable description
    category: str                      # "Session", "Configuration", etc.
    aliases: tuple[str, ...] = ()      # alternative names: ("bg",)
    gateway_aliases: tuple[str, ...] = ()  # messaging-only compatibility names: ("clear",)
    args_hint: str = ""                # argument placeholder: "<prompt>", "[name]"
    # ``args_hint`` alternatives owned by a folded slash-access key (FOLDED_PERMISSION_FORMS):
    # ((key, alternative), ...). Restricted help drops an alternative its caller's grants lack.
    folded_hints: tuple[tuple[str, str], ...] = ()
    subcommands: tuple[str, ...] = ()  # tab-completable subcommands
    cli_only: bool = False             # only available in CLI
    gateway_only: bool = False         # only available in gateway/messaging
    gateway_config_gate: str | None = None  # config dotpath; truthy overrides cli_only for gateway
    # Mid-run (agent busy) gateway behavior (gateway/run.py Guard-2 dispatcher): "dispatch" = run
    # while busy (normal handler or the ``busy_handler`` variant); "reject" = refuse mid-run
    # (generic "Agent is running" unless ``busy_handler`` names a reject message);
    # "interrupt_then_dispatch" = interrupt first (/stop, /new, /reset; Guard 1, platforms/base.py).
    busy_policy: str = "reject"
    busy_handler: str | None = None  # key of a special mid-run handler in Guard-2 table
    # Key in ``hermes_cli.slash_exec.EXECUTORS`` (a string, not a callable: keeps this module
    # import-light for the gateway).
    execute: str | None = None
    argument_mode: str | None = None  # desktop composer: options|text|mixed; None inferred
    # Desktop availability: None = offered; "hidden" = runs but out of the popover; else a reason.
    desktop: str | None = None
    # Desktop subcommand scope.  When set, the desktop surface only offers
    # (completion) and forwards (exec) these subcommands — the first argument
    # token must be one of them.  Use when a command family mixes desktop-
    # relevant review actions with CLI-hub mutations (e.g. /skills install),
    # so offering the command doesn't widen the whole family.
    desktop_subcommands: tuple[str, ...] | None = None
    # Desktop offers only the bare form: its argument forms act on another surface (e.g.
    # /suggestions accepts into a messaging chat). A separate flag, never a ``desktop_subcommands``
    # holding ``""``: Desktop builds released before it filter empty entries and read the
    # remaining list as a deny-all. Clients that do not know the flag ignore it and keep the
    # command; the shared gateway refuses its arguments anyway (gateway/session_commands.py).
    desktop_bare_only: bool = False

    def describe(self) -> str:
        """Localized description (``slash.<name>.description``); ``description`` is the English source."""
        return _localized(f"slash.{self.name}.description", self.description)


VALID_BUSY_POLICIES: frozenset[str] = frozenset({"dispatch", "reject", "interrupt_then_dispatch"})


COMMAND_REGISTRY: list[CommandDef] = [
    # Session
    CommandDef("start", "Acknowledge platform start pings without a reply", "Session",
               gateway_only=True, busy_policy="dispatch", busy_handler="start", desktop="messaging"),
    CommandDef("new", "Start a new session (fresh session ID + history)", "Session",
               aliases=("reset",), gateway_aliases=("clear",), args_hint="[name]",
               busy_policy="interrupt_then_dispatch", busy_handler="new"),
    CommandDef("topic", "Enable or inspect Telegram DM topic sessions", "Session",
               gateway_only=True, args_hint="[off|help|session-id]", desktop="messaging"),
    CommandDef("clear", "Clear screen and start a new session", "Session",
               cli_only=True, desktop="terminal"),
    CommandDef("redraw", "Force a full UI repaint (recovers from terminal drift)", "Session",
               cli_only=True, desktop="terminal"),
    CommandDef("history", "Show conversation history", "Session",
               cli_only=True),
    CommandDef("save", "Export the current conversation (bare /save shows usage)", "Session",
               args_hint="<json|md|html> [filename] [redact] [overwrite]"),
    CommandDef("retry", "Retry the last message (resend to agent)", "Session"),
    CommandDef("prompt", "Compose your next prompt in $EDITOR (markdown), then send it", "Session",
               cli_only=True, args_hint="[initial text]", aliases=("compose",), desktop="terminal"),
    CommandDef("undo", "Back up N user turns and re-prompt (default 1)", "Session",
               args_hint="[N]"),
    CommandDef("rewind", "Rewind to an earlier prompt to edit & resend it, or fork from there (Esc Esc)",
               "Session", cli_only=True, args_hint="[N | fork N]", desktop="terminal"),
    CommandDef("title", "Set a title for the current session", "Session", args_hint="[name]"),
    CommandDef("handoff", "Hand off this session to a messaging platform (Telegram, Discord, etc.)", "Session",
               args_hint="<platform>", cli_only=True, argument_mode="options"),
    CommandDef("branch", "Branch the current session (new thread on Discord/Telegram/Slack/Matrix; --here stays here)",
               "Session", aliases=("fork",), args_hint="[--here] [name]"),
    CommandDef("worktree", "Show, list, create, or prune isolated git worktrees", "Session",
               cli_only=True, args_hint="[new [--anyway] [name]|list|prune [--dry-run]]",
               subcommands=("new", "list", "prune"), desktop="terminal"),
    CommandDef("compress", "Compress conversation context (add 'here [N]' to keep recent N turns; --preview shows what would happen)", "Session",
               aliases=("compact",), args_hint="[here [N] | focus topic | --preview|--dry-run]"),
    CommandDef("rollback", "List or restore filesystem checkpoints (restores keep your hand-edits; --all overrides)", "Session",
               args_hint="[number] [--all]"),
    CommandDef("backup", "State snapshots and shareable profile archives (snapshot, export, import)", "Session",
               cli_only=True,
               args_hint="[snapshot [list|create [label]|restore <id>|prune [N]] | export [profile] [-o out.tar.gz] | import <archive.tar.gz> [--name <name>]]",
               subcommands=("snapshot", "export", "import"), argument_mode="mixed",
               desktop_subcommands=("export", "import")),
    CommandDef("stop", "Interrupt the running turn and stop this session's background subagents and processes",
               "Session",
               busy_policy="interrupt_then_dispatch", busy_handler="stop"),
    CommandDef("discard", "Drop a turn lost when Hermes restarted so this chat's queue runs again", "Session",
               busy_policy="dispatch", desktop="terminal"),
    CommandDef("pause", "Pause new work globally (emergency stop); '/pause off' resumes", "Session",
               args_hint="[reason | off]", busy_policy="dispatch"),
    CommandDef("approve", "Approve a pending dangerous command", "Session",
               gateway_only=True, args_hint="[N|all] [session|always]", busy_policy="dispatch"),
    CommandDef("deny", "Deny a pending dangerous command (optionally with a reason)", "Session",
               gateway_only=True, args_hint="[all] [reason]", busy_policy="dispatch"),
    CommandDef("bg", "Run a prompt in a separate background session", "Session",
               args_hint="<prompt>", busy_policy="dispatch"),
    CommandDef("btw", "Ask a side question about the current conversation without interrupting it", "Session",
               args_hint="<question>", busy_policy="dispatch"),
    CommandDef("agents", "Show active agents and running tasks", "Session",
               aliases=("tasks",), args_hint="[--all]", busy_policy="dispatch"),
    CommandDef("journey", "Open the learning journey timeline",
               "Session", aliases=("learning", "memory-graph"), cli_only=True,
               args_hint="[list|delete <id>|edit <id>]", subcommands=("list", "delete", "edit")),
    CommandDef("queue", "Queue a prompt for the next turn, or list/edit/rm/move/clear queued prompts", "Session",
               aliases=("q",), args_hint="[<prompt>|list|edit N <prompt>|rm N|move A B|clear]",
               subcommands=("list", "edit", "rm", "move", "clear", "add"),
               busy_policy="dispatch", busy_handler="queue"),
    CommandDef("steer", "Inject a message after the next tool call without interrupting", "Session",
               aliases=("s",), args_hint="<prompt>", busy_policy="dispatch", busy_handler="steer"),
    CommandDef("goal", "Set a standing goal Hermes works on across turns until achieved", "Session",
               args_hint="[text | -- <text> | draft <text> | show | add <criterion> | remove <N|all> | subgoals | gate add <cmd> | pause | resume [N] | continue [N] | clear | status | wait <pid> | unwait]",
               folded_hints=(("goal-add", "add <criterion>"), ("goal-add", "remove <N|all>"), ("goal-add", "subgoals")),
               argument_mode="mixed", busy_policy="dispatch", busy_handler="goal"),
    CommandDef("refine", "Review this conversation now and save lessons to memory/skills", "Session",
               args_hint="[focus instructions]"),
    CommandDef("review", "Spawn an independent subagent to review the work just discussed (PR, code, docs)", "Session",
               args_hint="[review instructions]"),
    CommandDef("loop", "Re-run a prompt on a recurring interval in this session", "Session",
               args_hint="[interval] <prompt> [--times N] [--forever] [--later] [--until <condition>]"
                         " | status | pause | resume | stop",
               argument_mode="mixed", busy_policy="dispatch", busy_handler="loop"),
    CommandDef("plan", "Write a markdown implementation plan to .hermes/plans/ without executing anything", "Session",
               args_hint="[task]"),
    CommandDef("moa", "Run one prompt through the default Mixture of Agents preset, then restore your model", "Session",
               args_hint="<prompt>", busy_policy="reject", busy_handler="moa"),
    CommandDef("status", "Show session, model, token, and context info", "Session",
               busy_policy="dispatch"),
    CommandDef("context", "Show detailed context window view with usage gauge, category breakdown, compression stats, and throughput", "Session",
               aliases=("ctx",), args_hint="[all]", subcommands=("all",), busy_policy="dispatch"),
    CommandDef("whoami", "Show your slash command access (admin / user)", "Info"),
    CommandDef("profile", "Show active profile name and home directory", "Info",
               busy_policy="dispatch", execute="profile"),
    CommandDef("sethome", "Set this chat as the home channel", "Session",
               gateway_only=True, desktop="messaging"),
    CommandDef("resume", "Browse previous sessions or resume one", "Session",
               args_hint="[name|id|number | all | full | search <query>]", argument_mode="mixed"),

    # Configuration
    CommandDef("config", "Show current configuration", "Configuration",
               cli_only=True),
    CommandDef("model", "Switch model (session-scoped; --global to persist)", "Configuration",
               args_hint="[model|reset] [--provider name] [--reasoning level] [--global|--session] [--refresh] | --runtime [auto|codex_app_server]",
               folded_hints=(("model-runtime", "--runtime [auto|codex_app_server]"),),
               busy_policy="reject", busy_handler="model", desktop="hidden"),
    CommandDef("personality", "Set a predefined personality", "Configuration",
               args_hint="[name]", argument_mode="options"),
    CommandDef("statusbar", "Toggle the context/model status bar", "Configuration",
               cli_only=True, aliases=("sb",), desktop="terminal",
               args_hint=f"[battery [on|off|status] | indicator [{'|'.join(INDICATOR_STYLES)}]]",
               subcommands=("battery", "indicator")),
    CommandDef("timestamps", "Toggle [HH:MM] timestamps on messages and /history", "Configuration",
               cli_only=True, args_hint="[on|off|status]",
               subcommands=("on", "off", "status"), aliases=("ts",)),
    CommandDef("diff", "Show git changes in the working directory", "Info",
               args_hint="[staged|all|session] [--stat] [path...]",
               subcommands=("staged", "all", "session")),
    CommandDef("verbose", "Cycle tool progress display: off -> new -> all -> verbose",
               "Configuration", cli_only=True, gateway_config_gate="display.tool_progress_command",
               args_hint="[off|new|all|verbose]",
               subcommands=("off", "new", "all", "verbose", "focus"),
               busy_policy="dispatch", desktop="terminal"),
    CommandDef("footer", "Toggle gateway runtime-metadata footer on final replies",
               "Configuration", args_hint="[on|off|status]", subcommands=("on", "off", "status"),
               busy_policy="dispatch", desktop="terminal"),
    CommandDef("mute", "Silence this chat (no replies) until you send /mute again",
               "Session", gateway_only=True, args_hint="[duration]",
               busy_policy="dispatch", desktop="messaging"),
    CommandDef("yolo", "Toggle YOLO mode (skip all dangerous command approvals)",
               "Configuration", busy_policy="dispatch"),
    CommandDef("approvals", "Show or set the persistent dangerous-command approval mode",
               "Configuration", args_hint="[manual|smart|off|preapproved]",
               subcommands=("manual", "smart", "off", "preapproved")),
    CommandDef("reasoning", "Manage reasoning effort and display", "Configuration",
               args_hint="[level|show|hide|full|clamp] [--global]",
               subcommands=("none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra", "show", "hide", "on", "off", "full", "clamp", "--global")),
    CommandDef("fast", "Fast mode — OpenAI Priority Processing / Anthropic Fast Mode (normal/fast/auto/cold/ultrafast)", "Configuration",
               args_hint="[normal|fast|auto|cold|ultrafast|status] [--global]",
               subcommands=("normal", "fast", "auto", "cold", "ultrafast", "ultra", "status", "on", "off", "--global"),
               desktop="advanced"),
    CommandDef("skin", "Show or change the display skin/theme", "Configuration",
               cli_only=True, args_hint="[name]", argument_mode="options"),
    CommandDef("voice", "Toggle voice mode", "Configuration",
               args_hint="[on|off|tts|status]", subcommands=("on", "off", "tts", "status"),
               desktop="composer-voice"),
    CommandDef("wake", "Toggle the 'Hey Hermes' wake word listener", "Configuration",
               cli_only=True, args_hint="[on|off|status]", subcommands=("on", "off", "status")),
    CommandDef("busy", "Control how messages behave while Hermes is working", "Configuration",
               args_hint="[queue|steer|interrupt|status]",
               subcommands=("queue", "steer", "interrupt", "status"),
               busy_policy="dispatch", desktop="terminal"),
    CommandDef("autoprune", "Turn automatic pruning of old sessions on or off", "Configuration",
               args_hint="[on|off|later|status]", subcommands=("on", "off", "later", "status"),
               busy_policy="dispatch", execute="autoprune", argument_mode="options"),

    # Tools & Skills
    CommandDef("tools", "Manage tools: /tools [list|disable|enable] [name...]", "Tools & Skills",
               args_hint="[list|disable|enable] [name...]", cli_only=True, argument_mode="options",
               desktop="terminal"),
    CommandDef("mcp", "Manage MCP servers and tools interactively", "Tools & Skills",
               cli_only=True, desktop="terminal"),
    CommandDef("mail", "Claim and manage Hermes Mail inbox, approvals, held mail, and calendar", "Tools & Skills",
               args_hint="[status|claim|calendar]", subcommands=("status", "claim", "calendar"),
               cli_only=True, desktop="settings"),
    CommandDef("toolsets", "List available toolsets", "Tools & Skills",
               cli_only=True, desktop="terminal"),
    CommandDef("skills", "Search, install, inspect, or manage skills",
               "Tools & Skills", cli_only=True,
               gateway_config_gate="skills.write_approval",
               subcommands=("search", "browse", "inspect", "install", "audit",
                            "pending", "approve", "reject", "diff", "approval"),
               # Desktop exposes only the write-approval review slice — the
               # same surface the gateway handler offers.  The hub mutations
               # (search/browse/inspect/install/audit) run a full interactive
               # CLI hub that must not be reachable from a desktop exec
               # (#98330 review).
               desktop_subcommands=("pending", "approve", "reject", "diff",
                                    "approval")),
    CommandDef("memory", "Review pending memory writes / toggle the approval gate",
               "Tools & Skills", args_hint="[pending|approve|reject|approval] [id|on|off]",
               folded_hints=(("memory approval", "on|off"),),
               subcommands=("pending", "approve", "reject", "approval")),
    CommandDef("bundles", "List skill bundles (aliases /<name> for multiple skills)",
               "Tools & Skills", execute="bundles"),
    CommandDef("pet", "Toggle or adopt a petdex mascot (/pet, /pet list, /pet <slug>)",
               "Tools & Skills", cli_only=True, args_hint="[toggle|list|scale <n>|hatch <description>|<slug>]",
               subcommands=("toggle", "list", "scale", "off", "hatch")),
    CommandDef("learn", "Learn a reusable skill from anything you describe (dirs, URLs, this chat, notes)",
               "Tools & Skills", args_hint="<what to learn from>"),
    CommandDef("init", "Generate or update AGENTS.md project instructions from a repo scan",
               "Tools & Skills", args_hint="[notes]"),
    CommandDef("cron", "Manage scheduled tasks", "Tools & Skills",
               cli_only=True, args_hint="[subcommand]",
               subcommands=("list", "add", "create", "edit", "pause", "resume", "run", "remove"),
               desktop="terminal"),
    CommandDef("suggestions", "Review suggested automations (accept/dismiss)",
               "Tools & Skills", aliases=("suggest",), args_hint="[accept|dismiss N | catalog]",
               subcommands=("accept", "dismiss", "catalog", "clear"),
               # A shared-gateway session runs only the bare read: accept/catalog schedule cron
               # jobs that deliver to a messaging chat.
               desktop_bare_only=True),
    CommandDef("blueprint", "Set up an automation from a blueprint template",
               "Tools & Skills", aliases=("bp",), args_hint="[name] [slot=value ...]"),
    CommandDef("curator", "Background skill maintenance (status, run, pin, archive, list-archived)",
               "Tools & Skills", args_hint="[subcommand]",
               subcommands=("status", "run", "pause", "resume", "pin", "unpin", "restore", "list-archived"),
               desktop="advanced"),
    CommandDef("kanban", "Multi-profile collaboration board (tasks, links, comments)",
               "Tools & Skills", args_hint="[subcommand]",
               subcommands=("init", "boards", "create", "list", "ls", "show", "assign",
                            "reclaim", "reassign", "diagnostics", "diag", "link", "unlink",
                            "claim", "comment", "complete", "edit", "block", "unblock",
                            "archive", "tail", "dispatch", "stats", "notify-subscribe",
                            "notify-list", "notify-unsubscribe", "log", "runs",
                            "heartbeat", "assignees", "context", "specify", "gc"),
               busy_policy="dispatch", desktop="advanced"),
    CommandDef("reload", "Reload .env (terminal), MCP servers (mcp) or the skills list (skills)", "Tools & Skills",
               args_hint="[mcp|skills]", subcommands=("mcp", "skills"), desktop="advanced"),
    CommandDef("browser", "Connect browser tools to your live Chromium-family browser via CDP", "Tools & Skills",
               cli_only=True, args_hint="[connect|disconnect|status]",
               subcommands=("connect", "disconnect", "status")),
    CommandDef("plugins", "List installed plugins and their status",
               "Tools & Skills", cli_only=True, desktop="terminal", args_hint="[update|auto-update [on|off]]",
               subcommands=("update", "auto-update")),

    # Info
    CommandDef("help", "Show available commands (/help skills lists skill commands, /help <text> filters)", "Info", busy_policy="dispatch",
               execute="gateway_help", args_hint="[<page>|skills|<filter>]",
               folded_hints=(("help-pages", "<page>"),)),
    CommandDef("palette", "Open the fuzzy command palette (also Ctrl+P)", "Info",
               cli_only=True, busy_policy="dispatch"),
    CommandDef("restart", "Gracefully restart the gateway after draining active runs", "Session",
               gateway_only=True, busy_policy="dispatch", desktop="hidden"),
    CommandDef("usage", "Show token usage and rate limits; `reset` redeems a banked Codex limit reset", "Info",
               args_hint="[reset [--force]]"),
    CommandDef("login", "Sign in with a Nous account (keeps your connectors)", "Info",
               busy_policy="dispatch", desktop="settings"),
    CommandDef("billing", "Your Nous balance and plan; `topup` adds credits, `upgrade` changes your plan", "Info",
               args_hint="[topup|upgrade]", subcommands=("topup", "upgrade")),
    CommandDef("insights", "Show usage insights and analytics", "Info",
               args_hint="[days]", desktop="advanced"),
    CommandDef("platforms", "Show messaging platform status; pause or resume a failing platform's reconnects", "Info",
               args_hint="[list|pause <name>|resume <name>]", subcommands=("list", "pause", "resume"),
               desktop="terminal"),
    CommandDef("copy", "Copy the last assistant response to clipboard", "Info",
               cli_only=True, args_hint="[number]", desktop="terminal"),
    CommandDef("paste", "Attach clipboard image from your clipboard", "Info",
               cli_only=True, desktop="terminal"),
    CommandDef("image", "Attach a local image file for your next prompt", "Info",
               cli_only=True, args_hint="<path>", desktop="terminal"),
    CommandDef("update", "Update Hermes Agent to the latest version", "Info",
               busy_policy="dispatch", desktop="terminal"),
    CommandDef("version", "Show Hermes Agent version", "Info", aliases=("v",),
               busy_policy="dispatch", execute="version"),
    CommandDef("debug", "Debug report (versions, config keys, error counts; no log text): shows the privacy notice; /debug upload shares links",
               "Info",
               args_hint="[upload|nous upload|local]"),

    # Exit
    CommandDef("quit", "Exit the CLI (use --delete to also remove session history)", "Exit",
               cli_only=True, aliases=("exit",), args_hint="[--delete]", desktop="terminal")]


# Distinguishes ``mixed`` (subcommands plus free-text) from ``options``; no subcommands => ``text``.
_PROSE_HINTS = ("<prompt>", "[text", "instructions", "[interval]", "<what")


def infer_argument_mode(cmd: CommandDef) -> str | None:
    """Composer mode: explicit on the CommandDef, else inferred from its args."""
    if cmd.argument_mode in {"options", "text", "mixed"}:
        return cmd.argument_mode
    hint = (cmd.args_hint or "").strip()
    if cmd.subcommands:
        prose = hint and any(token in hint.lower() for token in _PROSE_HINTS)
        return "mixed" if prose else "options"
    return "text" if hint else None


def command_desktop_meta(cmd: CommandDef) -> dict[str, object]:
    """Wire shape for ``commands.catalog`` — reads the CommandDef, nothing else. A bare-only
    command reports no argument mode, so picking it commits the chip instead of opening an
    argument step whose every choice the exec gate refuses."""
    mode = None if cmd.desktop_bare_only else infer_argument_mode(cmd)
    meta: dict[str, object] = {"argument_mode": mode, "desktop": cmd.desktop}
    if cmd.desktop_subcommands is not None:
        meta["desktop_subcommands"] = list(cmd.desktop_subcommands)
    if cmd.desktop_bare_only:
        meta["desktop_bare_only"] = True
    return meta


def desktop_surface_registry() -> dict[str, str | None]:
    """``/name`` (and every alias) -> ``desktop`` disposition for EVERY registry command.

    Offered built-ins (no ``desktop=`` value) map to ``None``: the desktop needs their names
    too, or offline it cannot tell ``/context`` from a skill command and files it under
    Skills / routes it down the extension path until the live catalog warms up.

    The desktop app reads this live from ``commands.catalog``; the copy committed at
    ``apps/desktop/src/lib/desktop-slash-registry.json`` (``scripts/dump_desktop_slash_registry.py``)
    is its offline fallback before the catalog answers, so the registry stays the ONLY place a
    command's desktop disposition is authored. A test on each side fails when the two drift.
    """
    return {
        f"/{key}": cmd.desktop or None
        for cmd in COMMAND_REGISTRY
        for key in (cmd.name, *cmd.aliases)
    }


# Retired name -> the invocation that replaced it. A retired name runs nothing on any surface
# (CLI, gateway, TUI, Desktop): it answers ``commands.retired`` and stays reserved, so no skill,
# plugin or prefix expansion can take it over. Keys are normalized names (hyphen spelling).
RETIRED_COMMANDS: dict[str, str] = {
    "set-home": "sethome",
    "platform": "platforms",
    "gateway": "platforms",
    "snapshot": "backup snapshot",
    "snap": "backup snapshot",
    "export": "backup export",
    "import": "backup import",
    "sessions": "resume",
    "session": "resume",
    "switch": "resume",
    "reload-mcp": "reload mcp",
    "reload-skills": "reload skills",
    "focus": "verbose focus",
    "battery": "statusbar battery",
    "indicator": "statusbar indicator",
    "egress": "status",
    "codex-runtime": "model --runtime",
    "hatch": "pet hatch",
    "generate-pet": "pet hatch",
    "subgoal": "goal add",
    "commands": "help",
    "topup": "billing topup",
    "subscription": "billing upgrade",
    "upgrade": "billing upgrade",
    "heartbeat": "loop … --later --forever",
    "hb": "loop … --later --forever",
    "proactive": "loop",
}


def normalize_command_name(name: str) -> str:
    """Lookup key for a typed command name: no slash, lowercase, ``_`` spelled ``-``.
    Telegram cannot send ``-``, so ``/set_home`` and ``/set-home`` are one command."""
    return name.strip().lstrip("/").lower().replace("_", "-")


# Every name and alias (normalized) -> its CommandDef.
_COMMAND_LOOKUP: dict[str, CommandDef] = {
    normalize_command_name(key): cmd for cmd in COMMAND_REGISTRY for key in (cmd.name, *cmd.aliases)}


def resolve_command(name: str) -> CommandDef | None:
    """Resolve a command name or alias (leading slash optional, ``_`` = ``-``) to its CommandDef."""
    return _COMMAND_LOOKUP.get(normalize_command_name(name))


def registered_command_key(names: Iterable[str], name: str) -> str | None:
    """The key *names* (quick or plugin command names) registered for typed *name*: the exact spelling,
    then the case-insensitive one, then the ``_``/``-`` match, where a hyphen-spelled key wins a
    collision. Exact-first keeps ``report-now`` and ``report_now`` two commands; the TS twin is
    ``apps/shared/src/slash.ts::registeredSlashKey``."""
    bare = name.strip().lstrip("/")
    keys = [key for key in names if isinstance(key, str)]
    if bare in keys:
        return bare
    hyphen = normalize_command_name(bare)
    folded = [key for key in keys if normalize_command_name(key) == hyphen]
    return next((key for key in folded if key.lower() == bare.lower()),
                next((key for key in folded if key.lower() == hyphen), folded[0] if folded else None))


def retired_command(name: str | None) -> str | None:
    """Replacement invocation for a retired command name, else None."""
    return RETIRED_COMMANDS.get(normalize_command_name(name)) if name else None


def retired_command_notice(name: str | None) -> str | None:
    """The one localized line every surface answers a retired name with, else None."""
    replacement = retired_command(name)
    if replacement is None:
        return None
    return t("commands.retired", old=normalize_command_name(name or ""), new=replacement)


def retired_command_notices() -> dict[str, str]:
    """``/old`` -> its localized notice, for clients that resolve names before asking the backend."""
    return {f"/{old}": t("commands.retired", old=old, new=new) for old, new in RETIRED_COMMANDS.items()}


def _build_gateway_command_lookup() -> dict[str, CommandDef]:
    """Gateway-visible names -> CommandDef, including messaging-only aliases."""
    lookup: dict[str, CommandDef] = {}
    for cmd in COMMAND_REGISTRY:
        if cmd.cli_only and not cmd.gateway_config_gate:
            continue
        for name in (cmd.name, *cmd.aliases, *cmd.gateway_aliases):
            lookup[normalize_command_name(name)] = cmd
    return lookup


_GATEWAY_COMMAND_LOOKUP: dict[str, CommandDef] = _build_gateway_command_lookup()


def resolve_gateway_command(name: str) -> CommandDef | None:
    """Resolve a command with messaging-platform semantics (#40123).

    Messaging surfaces have no terminal screen to clear, so the CLI-only
    ``/clear`` re-maps to ``/new`` there (via ``gateway_aliases``); CLI
    resolution (``resolve_command``) keeps ``/clear`` as the screen clear.
    """
    return _GATEWAY_COMMAND_LOOKUP.get(normalize_command_name(name))


def _build_description(cmd: CommandDef) -> str:
    """CLI-facing localized description including the usage hint."""
    if not cmd.args_hint:
        return cmd.describe()
    return t("slash.shared.usage_suffix", description=cmd.describe(), name=cmd.name, args_hint=cmd.args_hint)


def build_commands_by_category() -> dict[str, dict[str, str]]:
    """Localized ``{category: {"/command": description}}`` (excludes gateway_only).

    Built per call so a ``display.language`` change applies without a restart; category keys are
    the registry identifiers -- render them with ``category_label``.
    """
    grouped: dict[str, dict[str, str]] = {}
    for cmd in COMMAND_REGISTRY:
        if cmd.gateway_only:
            continue
        entries = {f"/{cmd.name}": _build_description(cmd)}
        for alias in cmd.aliases:
            entries[f"/{alias}"] = t("slash.shared.alias_for", description=cmd.describe(), name=cmd.name)
        grouped.setdefault(cmd.category, {}).update(entries)
    return grouped


def build_commands() -> dict[str, str]:
    """Localized flat ``{"/command": description}`` (excludes gateway_only)."""
    flat: dict[str, str] = {}
    for entries in build_commands_by_category().values():
        flat.update(entries)
    return flat


# ``COMMANDS`` / ``COMMANDS_BY_CATEGORY`` resolve lazily through the module ``__getattr__`` below so
# every ``from hermes_cli.commands import COMMANDS`` sees the active language.
_LAZY_LOCALIZED_TABLES = {"COMMANDS": build_commands, "COMMANDS_BY_CATEGORY": build_commands_by_category}

# Subcommands lookup: "/cmd" -> ["sub1", ...]; explicit ``subcommands`` first (in
# registry order), then pipe patterns in args_hint ("[on|off|status]") as fallback.
SUBCOMMANDS: dict[str, list[str]] = {
    f"/{_cmd.name}": list(_cmd.subcommands) for _cmd in COMMAND_REGISTRY if _cmd.subcommands}

_PIPE_SUBS_RE = re.compile(r"[a-z]+(?:\|[a-z]+)+")
for _cmd in COMMAND_REGISTRY:
    _m = _PIPE_SUBS_RE.search(_cmd.args_hint) if _cmd.args_hint else None
    if _m and f"/{_cmd.name}" not in SUBCOMMANDS:
        SUBCOMMANDS[f"/{_cmd.name}"] = _m.group(0).split("|")


# /help sub-groups for the large "Session" category (category itself is load-bearing for gateway
# help, so commands are not re-tagged); unlisted Session commands fall under the base header.
HELP_SESSION_SUBGROUPS: dict[str, tuple[str, ...]] = {
    "Context": ("compress", "compact", "context", "ctx", "status"),
    "Background & Automation": (
        "bg", "btw", "agents", "tasks", "queue", "q", "steer", "s", "goal",
        "refine", "loop", "moa", "journey", "learning", "memory-graph")}

# All names + aliases the gateway dispatches. Config-gated commands are
# included; their handler checks the gate at runtime.
GATEWAY_KNOWN_COMMANDS: frozenset[str] = frozenset(
    name for cmd in COMMAND_REGISTRY if not cmd.cli_only or cmd.gateway_config_gate
    for name in (cmd.name, *cmd.aliases, *cmd.gateway_aliases))


def is_gateway_known_command(name: str | None) -> bool:
    """True if ``name`` is a built-in or plugin gateway slash command (plugins looked
    up lazily); decides whether the gateway emits ``command:<name>`` hooks."""
    if not name:
        return False
    return name in GATEWAY_KNOWN_COMMANDS or any(
        plugin_name == name for plugin_name, _d, _h in _iter_plugin_command_entries())


def is_command_on_input(name: str | None) -> bool:
    """True when a typed ``name`` must reach the gateway as a command, never as chat: a gateway
    command or alias, a plugin command, or a retired name (the gateway answers its rename notice).
    The rule every adapter's input normalizer (``!cmd``, Slack ``/hermes <cmd>``) uses; menus list
    the registry, never retired names."""
    return is_gateway_known_command(name) or retired_command(name) is not None


# Commands with explicit mid-run handling (busy_policy != "reject"). Kept
# under its historical name for introspection/tests; the real bypass set is
# every resolvable command (see should_bypass_active_session).
ACTIVE_SESSION_BYPASS_COMMANDS: frozenset[str] = frozenset(
    cmd.name for cmd in COMMAND_REGISTRY if cmd.busy_policy != "reject")


def is_interrupt_then_dispatch(command_name: str | None) -> bool:
    """Guard 1 (gateway/platforms/base.py) routes these through the cancel-handoff path."""
    cmd = resolve_gateway_command(command_name) if command_name else None
    return cmd is not None and cmd.busy_policy == "interrupt_then_dispatch"


def should_bypass_active_session(command_name: str | None) -> bool:
    """True for any gateway-resolvable or retired slash command (a retired one is answered mid-run
    with its rename notice, never queued as text): every recognized command is dispatched mid-run
    (Guard-2 handler or the "busy" catch-all), never queued — gateway.run's safety net discards
    command text reaching the pending queue, so a queued mid-run /model (or /reasoning, /voice,
    /insights, /title, /resume, /retry, /undo, /compress, /usage, /reload, /sethome, /reset,
    /clear) would silently interrupt the agent AND get discarded — a zero-char response. See issue
    #5057 / PRs #6252, #10370, #4665. ACTIVE_SESSION_BYPASS_COMMANDS remains the subset with
    explicit Level-2 handlers; the rest fall through to the catch-all.

    See #10370, #4665, #5057, #6252.
    """
    if not command_name:
        return False
    return resolve_gateway_command(command_name) is not None or retired_command(command_name) is not None


def _resolve_config_gates() -> set[str]:
    """Canonical names of commands whose ``gateway_config_gate`` dotpath is truthy in
    config.yaml (empty set on any error)."""
    gated = [c for c in COMMAND_REGISTRY if c.gateway_config_gate]
    if not gated:
        return set()
    try:
        from hermes_cli.config import cfg_get, read_raw_config
        cfg = read_raw_config()
    except Exception:
        return set()
    return {cmd.name for cmd in gated
            if is_truthy_value(cfg_get(cfg, *cmd.gateway_config_gate.split(".")), default=False)}


def _is_gateway_available(cmd: CommandDef, config_overrides: set[str] | None = None) -> bool:
    """Not ``cli_only``, or its config gate is truthy (*config_overrides* from
    ``_resolve_config_gates()`` avoids re-reading config per command)."""
    if not cmd.cli_only:
        return True
    if not cmd.gateway_config_gate:
        return False
    overrides = config_overrides if config_overrides is not None else _resolve_config_gates()
    return cmd.name in overrides


# Forms folded into another command that keep their own slash-access key (gateway.slash_access):
# key -> the invocation a user-facing list names it by. Their descriptions are ``slash.folded.<key>``.
FOLDED_PERMISSION_FORMS: dict[str, str] = {
    "goal-add": "/goal add|remove|subgoals", "model-runtime": "/model --runtime",
    "status-egress": "/status (egress)", "help-pages": "/help <page>",
    "reload-mcp": "/reload mcp", "reload-skills": "/reload skills",
    "memory approval": "/memory approval", "skills approval": "/skills approval"}
def _hint_for(cmd: CommandDef, allowed_set: Optional[set]) -> str:
    """``cmd``'s usage hint, minus the ``folded_hints`` alternatives ``allowed_set`` (a restricted
    caller) holds no grant for, with the ``|`` separator beside each one."""
    hint = cmd.args_hint
    for key, alternative in cmd.folded_hints:
        if allowed_set is not None and key not in allowed_set:
            alt = re.escape(alternative)
            hint = re.sub(rf"(?<![^\s\[|]){alt}\s*\|\s*|\s*\|\s*{alt}(?![^\s\]|])", "", hint, count=1)
    return hint


def gateway_help_lines(allowed: Optional[Iterable[str]] = None) -> list[str]:
    """Generate gateway help text lines from the registry.

    ``allowed`` (canonical names) restricts the catalog to what the caller may run -- the
    gateway passes a non-admin's slash-access floor + ``user_allowed_commands`` so /help never
    advertises admin-only commands the dispatcher would then refuse.
    """
    overrides = _resolve_config_gates()
    allowed_set = None if allowed is None else set(allowed)
    lines: list[str] = []
    for cmd in COMMAND_REGISTRY:
        if not _is_gateway_available(cmd, overrides):
            continue
        if allowed_set is not None and cmd.name not in allowed_set:
            continue
        hint = _hint_for(cmd, allowed_set)
        args = f" {hint}" if hint else ""
        alias_parts = [f"`/{a}`" for a in (*cmd.aliases, *cmd.gateway_aliases)]
        alias_note = t("slash.shared.alias_note", aliases=", ".join(alias_parts)) if alias_parts else ""
        lines.append(f"`/{cmd.name}{args}` -- {cmd.describe()}{alias_note}")
    # A restricted caller granted a folded form alone sees that form, never its parent's other actions.
    lines += [f"`{form}` -- {t(f'slash.folded.{key}', home=display_hermes_home())}"
              for key, form in FOLDED_PERMISSION_FORMS.items()
              if allowed_set is not None and key in allowed_set]
    return lines


def _iter_plugin_command_entries() -> list[tuple[str, str, str]]:
    """(name, description, args_hint) for ``PluginContext.register_command`` slash commands.
    Lazy so importing this module never forces plugin discovery."""
    try:
        from hermes_cli.plugins import get_plugin_commands
        commands = get_plugin_commands() or {}
    except Exception:
        return []
    return [(name, str(meta.get("description") or t("slash.shared.plugin_default_desc", name=name)),
             str(meta.get("args_hint") or "").strip())
            for name, meta in commands.items() if isinstance(name, str) and isinstance(meta, dict)]


def __getattr__(name):  # PEP 562 — COMMANDS / COMMANDS_BY_CATEGORY are built per call so labels follow the active language
    localized = _LAZY_LOCALIZED_TABLES.get(name)
    if localized is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return localized()

"""Subcommand parser registry and lightweight top-level ``--help`` builder.

Single source of truth for:
1. ``_build_cli_parser()`` in ``hermes_cli/main.py`` (full argparse tree, in exact help order).
2. ``build_single_subcommand_parser()`` (builds only the targeted built-in subcommand's parser,
   saving ~100 ms of unrelated subcommand module imports on every CLI invocation).
3. ``build_fast_help_parser()`` / ``print_fast_help()`` (answers bare ``hermes --help`` / ``-h``
   before the heavy config/logging/subcommand import wall; guarded by
   ``tests/hermes_cli/test_fast_cli_paths.py`` for byte-for-byte parity with
   ``_build_cli_parser()``).

Keep module top-level imports stdlib-only so importing this file on the ``--help`` fast path
stays under ~1 ms.
"""

from __future__ import annotations

import importlib
import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hermes_cli._startup_fast import project_root_str

logger = logging.getLogger("hermes_cli.main")


@dataclass(frozen=True)
class SubcommandSpec:
    """Descriptor for one subparser registration in ``_build_cli_parser()``."""

    commands: tuple[str, ...]
    module: str
    builder: str
    handler_kwargs: tuple[tuple[str, str], ...] = ()
    default_func: str | None = None
    optional: bool = False
    needs_parser: bool = False
    after_plugins: bool = False


# Registration ORDER is the ``hermes --help`` order; keep it stable.
SUBCOMMAND_SPECS: tuple[SubcommandSpec, ...] = (
    SubcommandSpec(("model",), "hermes_cli.subcommands.model", "build_model_parser", (("cmd_model", "cmd_model"),)),
    SubcommandSpec(("moa",), "hermes_cli.subcommands.moa", "build_moa_parser"),
    SubcommandSpec(("fallback",), "hermes_cli.subcommands.fallback", "build_fallback_parser"),
    SubcommandSpec(("worktree",), "hermes_cli.subcommands.worktree", "build_worktree_parser"),
    SubcommandSpec(("browser",), "hermes_cli.subcommands.browser", "build_browser_parser"),
    SubcommandSpec(("secrets",), "hermes_cli.subcommands.secrets", "build_secrets_parser"),
    # OUTBOUND egress firewall; ``hermes proxy`` (gateway group) is the INBOUND one.
    SubcommandSpec(("egress",), "hermes_cli.subcommands.egress", "build_egress_parser"),
    SubcommandSpec(("migrate",), "hermes_cli.subcommands.migrate", "build_migrate_parser"),
    SubcommandSpec(("codex-runtime",), "hermes_cli.subcommands.codex_runtime", "build_codex_runtime_parser"),
    SubcommandSpec(
        ("gateway", "proxy"),
        "hermes_cli.subcommands.gateway",
        "build_gateway_parser",
        (("cmd_gateway", "cmd_gateway"), ("cmd_proxy", "cmd_proxy"), ("cmd_gateway_enroll", "cmd_gateway_enroll")),
    ),
    SubcommandSpec(("lsp",), "agent.lsp.cli", "register_subparser", optional=True),
    SubcommandSpec(("setup",), "hermes_cli.subcommands.setup", "build_setup_parser", (("cmd_setup", "cmd_setup"),)),
    SubcommandSpec(("whatsapp",), "hermes_cli.subcommands.whatsapp", "build_whatsapp_parser", (("cmd_whatsapp", "cmd_whatsapp"),)),
    SubcommandSpec(("whatsapp-cloud",), "hermes_cli.subcommands.whatsapp", "build_whatsapp_cloud_parser", (("cmd_whatsapp_cloud", "cmd_whatsapp_cloud"),)),
    SubcommandSpec(("slack",), "hermes_cli.subcommands.slack", "build_slack_parser", (("cmd_slack", "cmd_slack"),)),
    SubcommandSpec(("send",), "hermes_cli.send_cmd", "register_send_subparser"),
    SubcommandSpec(("login",), "hermes_cli.subcommands.login", "build_login_parser", (("cmd_login", "cmd_login"),)),
    SubcommandSpec(("logout",), "hermes_cli.subcommands.logout", "build_logout_parser", (("cmd_logout", "cmd_logout"),)),
    SubcommandSpec(("auth",), "hermes_cli.subcommands.auth", "build_auth_parser", (("cmd_auth", "cmd_auth"),)),
    SubcommandSpec(("status",), "hermes_cli.subcommands.status", "build_status_parser", (("cmd_status", "cmd_status"),)),
    SubcommandSpec(("pause", "resume"), "hermes_cli.subcommands.pause", "build_pause_parser"),
    SubcommandSpec(("cron",), "hermes_cli.subcommands.cron", "build_cron_parser", (("cmd_cron", "cmd_cron"),)),
    SubcommandSpec(("webhook",), "hermes_cli.subcommands.webhook", "build_webhook_parser", (("cmd_webhook", "cmd_webhook"),)),
    SubcommandSpec(("peer",), "hermes_cli.subcommands.peer", "build_peer_parser"),
    SubcommandSpec(("portal",), "hermes_cli.portal_cli", "add_parser"),
    SubcommandSpec(("kanban",), "hermes_cli.kanban", "build_parser", default_func="cmd_kanban"),
    SubcommandSpec(("project",), "hermes_cli.projects_cmd", "build_parser", default_func="cmd_project"),
    SubcommandSpec(("hooks",), "hermes_cli.subcommands.hooks", "build_hooks_parser", (("cmd_hooks", "cmd_hooks"),)),
    SubcommandSpec(("doctor",), "hermes_cli.subcommands.doctor", "build_doctor_parser", (("cmd_doctor", "cmd_doctor"),)),
    SubcommandSpec(("verify",), "hermes_cli.subcommands.verify", "build_verify_parser", (("cmd_verify", "cmd_verify"),)),
    SubcommandSpec(("security",), "hermes_cli.subcommands.security", "build_security_parser", (("cmd_security", "cmd_security"),)),
    SubcommandSpec(("approvals",), "hermes_cli.subcommands.approvals", "build_approvals_parser", (("cmd_approvals", "cmd_approvals"),)),
    SubcommandSpec(("dump",), "hermes_cli.subcommands.dump", "build_dump_parser", (("cmd_dump", "cmd_dump"),)),
    SubcommandSpec(("debug",), "hermes_cli.subcommands.debug", "build_debug_parser", (("cmd_debug", "cmd_debug"),)),
    SubcommandSpec(("backup",), "hermes_cli.subcommands.backup", "build_backup_parser", (("cmd_backup", "cmd_backup"),)),
    SubcommandSpec(("checkpoints",), "hermes_cli.subcommands.checkpoints", "build_checkpoints_parser"),
    SubcommandSpec(("import",), "hermes_cli.subcommands.import_cmd", "build_import_cmd_parser", (("cmd_import", "cmd_import"),)),
    SubcommandSpec(("cloud",), "hermes_cli.subcommands.cloud", "build_cloud_parser"),
    SubcommandSpec(("config",), "hermes_cli.subcommands.config", "build_config_parser", (("cmd_config", "cmd_config"),)),
    SubcommandSpec(("skin",), "hermes_cli.subcommands.skin", "build_skin_parser", (("cmd_skin", "cmd_skin"),)),
    SubcommandSpec(("console",), "hermes_cli.subcommands.console", "build_console_parser", (("cmd_console", "cmd_console"),)),
    SubcommandSpec(("pairing",), "hermes_cli.subcommands.pairing", "build_pairing_parser", (("cmd_pairing", "cmd_pairing"),)),
    SubcommandSpec(("skills",), "hermes_cli.subcommands.skills", "build_skills_parser", (("cmd_skills", "cmd_skills"),)),
    SubcommandSpec(("bundles",), "hermes_cli.subcommands.bundles", "build_bundles_parser"),
    SubcommandSpec(("plugins",), "hermes_cli.subcommands.plugins", "build_plugins_parser", (("cmd_plugins", "cmd_plugins"),)),
    # Plugin CLI commands register right here in _build_cli_parser().
    SubcommandSpec(("curator",), "hermes_cli.subcommands.curator", "build_curator_parser", after_plugins=True),
    SubcommandSpec(("pets",), "hermes_cli.subcommands.pets", "build_pets_parser", after_plugins=True),
    SubcommandSpec(("clipboard",), "hermes_cli.subcommands.clipboard", "build_clipboard_parser", after_plugins=True),
    SubcommandSpec(("journey", "learning", "memory-graph"), "hermes_cli.subcommands.journey", "build_journey_parser", after_plugins=True),
    SubcommandSpec(("memory",), "hermes_cli.subcommands.memory", "build_memory_parser", (("cmd_memory", "cmd_memory"),), after_plugins=True),
    SubcommandSpec(("tools",), "hermes_cli.subcommands.tools", "build_tools_parser", (("cmd_tools", "cmd_tools"),), after_plugins=True),
    SubcommandSpec(("computer-use",), "hermes_cli.subcommands.computer_use", "build_computer_use_parser", after_plugins=True),
    SubcommandSpec(("mcp",), "hermes_cli.subcommands.mcp", "build_mcp_parser", (("cmd_mcp", "cmd_mcp"),), after_plugins=True),
    SubcommandSpec(("connectors", "connector-transfer"), "hermes_cli.subcommands.connectors", "build_connectors_parser", after_plugins=True),
    SubcommandSpec(("sessions",), "hermes_cli.subcommands.sessions", "build_sessions_parser", (("cmd_sessions", "cmd_sessions_lazy"),), after_plugins=True),
    SubcommandSpec(("insights",), "hermes_cli.subcommands.insights", "build_insights_parser", (("cmd_insights", "cmd_insights"),), after_plugins=True),
    SubcommandSpec(("usage",), "hermes_cli.subcommands.usage", "build_usage_parser", after_plugins=True),
    SubcommandSpec(("monitoring",), "hermes_cli.subcommands.monitoring", "build_monitoring_parser", (("cmd_monitoring", "cmd_monitoring"),), after_plugins=True),
    SubcommandSpec(("vault",), "hermes_cli.subcommands.vault", "build_vault_parser", after_plugins=True),
    SubcommandSpec(("update",), "hermes_cli.subcommands.update", "build_update_parser", (("cmd_update", "cmd_update"),), after_plugins=True),
    SubcommandSpec(("uninstall",), "hermes_cli.subcommands.uninstall", "build_uninstall_parser", (("cmd_uninstall", "cmd_uninstall"),), after_plugins=True),
    SubcommandSpec(("acp",), "hermes_cli.subcommands.acp", "build_acp_parser", (("cmd_acp", "cmd_acp"),), after_plugins=True),
    SubcommandSpec(("profile",), "hermes_cli.subcommands.profile", "build_profile_parser", (("cmd_profile", "cmd_profile"),), after_plugins=True),
    SubcommandSpec(("completion",), "hermes_cli.subcommands.completion", "build_completion_parser", (("cmd_completion", "cmd_completion"),), needs_parser=True, after_plugins=True),
    SubcommandSpec(
        ("dashboard", "serve"),
        "hermes_cli.subcommands.dashboard",
        "build_dashboard_parser",
        (("cmd_dashboard", "cmd_dashboard"), ("cmd_dashboard_register", "cmd_dashboard_register")),
        after_plugins=True,
    ),
    SubcommandSpec(("webapp",), "hermes_cli.subcommands.webapp", "build_webapp_parser", (("cmd_webapp", "cmd_webapp"),), after_plugins=True),
    # "desktop" is canonical (Hermes-Setup.exe tells users to run it, so it
    # must be the name --help shows); "gui" is a deprecated alias.
    SubcommandSpec(("desktop", "gui"), "hermes_cli.subcommands.gui", "build_gui_parser", (("cmd_gui", "cmd_gui"),), after_plugins=True),
    SubcommandSpec(("logs",), "hermes_cli.subcommands.logs", "build_logs_parser", (("cmd_logs", "cmd_logs"),), after_plugins=True),
    SubcommandSpec(("prompt-size",), "hermes_cli.subcommands.prompt_size", "build_prompt_size_parser", (("cmd_prompt_size", "cmd_prompt_size"),), after_plugins=True),
)

SINGLE_SUBCOMMAND_SPECS: dict[str, SubcommandSpec] = {
    cmd: spec
    for spec in SUBCOMMAND_SPECS
    if not spec.needs_parser
    for cmd in spec.commands
}

# Exact top-level help entries (in registration order, excluding ``chat`` which
# ``build_top_level_parser()`` registers and ``login`` which is intentionally hidden).
# Verified byte-for-byte against ``_build_cli_parser()`` by test_fast_cli_paths.py.
TOP_LEVEL_HELP_ENTRIES: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("model", (), "Select default model and provider"),
    ("moa", (), "Configure Mixture of Agents provider/model slots"),
    ("fallback", (), "Manage fallback providers (tried when the primary model fails)"),
    ("worktree", (), "Audit and reclaim accumulated git worktrees and merged branches"),
    ("browser", (), "Real-profile browsing helpers (close a browser locking its profile)"),
    ("secrets", (), "Manage external secret sources (Bitwarden, 1Password)"),
    ("egress", (), "Manage the iron-proxy egress credential-injection firewall"),
    ("migrate", (), "Move over from another agent, or migrate retired models and deprecated settings"),
    ("codex-runtime", (), "Manage the optional codex app-server runtime (migrate MCP config)"),
    ("gateway", (), "Messaging gateway management"),
    ("proxy", (), "Local OpenAI-compatible proxy to OAuth providers"),
    ("lsp", (), "Language Server Protocol management"),
    ("setup", (), "Interactive setup wizard"),
    ("whatsapp", (), "Set up WhatsApp integration"),
    ("whatsapp-cloud", (), "Set up WhatsApp Business Cloud API integration"),
    ("slack", (), "Slack integration helpers (manifest generation, etc.)"),
    ("send", (), "Send a message to a configured platform (scripts, cron jobs, CI)."),
    ("logout", (), "Clear authentication for an inference provider"),
    ("auth", (), "Manage pooled provider credentials"),
    ("status", (), "Show status of all components"),
    ("pause", (), "Emergency stop: pause cron/kanban dispatch and new gateway turns"),
    ("resume", (), "Lift the emergency stop set by `hermes pause`"),
    ("cron", (), "Cron job management"),
    ("webhook", (), "Manage dynamic webhook subscriptions"),
    ("peer", (), "Bot-to-bot DMs across machines (peer Hermes gateways)"),
    ("portal", (), "Set up Nous Portal (login, model pick, Tool Gateway); see also `portal info`"),
    ("kanban", (), "Multi-profile collaboration board (tasks, links, comments)"),
    ("project", (), "Manage projects (named, multi-folder workspaces)"),
    ("hooks", (), "Inspect and manage shell-script hooks"),
    ("doctor", (), "Check configuration and dependencies"),
    ("verify", (), "Detect a project's run recipe and smoke-test it"),
    ("security", (), "Supply-chain audit (OSV.dev) for venv, plugins, and MCP servers"),
    ("approvals", (), "Approval-prompt tools (mine history into allowlist proposals)"),
    ("dump", (), "Dump setup summary for support/debugging"),
    ("debug", (), "Debug tools — upload logs and system info for support"),
    ("backup", (), "Back up Hermes home directory to a zip file"),
    ("checkpoints", (), "Inspect / prune / clear ~/.hermes/checkpoints/"),
    ("import", (), "Restore a Hermes backup from a zip file"),
    ("cloud", (), "Move this Hermes into a Hermes Cloud agent"),
    ("config", (), "View and edit configuration"),
    ("skin", (), "List, switch, and tweak skins"),
    ("console", (), "Open the safe Hermes command console"),
    ("pairing", (), "Manage DM pairing codes for user authorization"),
    ("skills", (), "Search, install, configure, and manage skills"),
    ("bundles", (), "Create, list, and manage skill bundles (aliases for multiple skills)"),
    ("plugins", (), "Manage and validate plugins"),
    ("curator", (), "Background skill maintenance (curator) — status, run, pause, pin"),
    ("pets", (), "Browse, install, and select petdex animated pets"),
    ("clipboard", (), "Read this machine's clipboard (device-local)"),
    ("journey", ("learning", "memory-graph"), "Timeline of learned skills + memories over time"),
    ("memory", (), "Configure external memory provider"),
    ("tools", (), "Configure which tools are enabled per platform"),
    ("computer-use", (), "Manage the Computer Use (cua-driver) backend (macOS/Windows/Linux)"),
    ("mcp", (), "Manage MCP server connections"),
    ("connectors", (), "Manage hosted app connectors and their accounts"),
    ("connector-transfer", (), "Process a Desktop file transfer from standard input"),
    ("sessions", (), "Manage session history (list, rename, export, prune, delete)"),
    ("insights", (), "Show usage insights and analytics"),
    ("usage", (), "Show account rate-limit windows (the /usage block) without starting a session"),
    ("monitoring", (), "Inspect gateway monitoring (health & diagnostics export)"),
    ("vault", (), "Manage the local encrypted autofill vault (add/list/rm credentials)"),
    ("update", (), "Update Hermes Agent to the latest version"),
    ("uninstall", (), "Uninstall Hermes Agent"),
    ("acp", (), "Run Hermes Agent as an ACP (Agent Client Protocol) server"),
    ("profile", (), "Manage profiles — multiple isolated Hermes instances"),
    ("completion", (), "Print shell completion script (bash, zsh, or fish)"),
    ("dashboard", (), "Start the web UI dashboard (deprecated)"),
    ("serve", (), "Start the Hermes backend server (headless; powers the desktop app and remote backends)"),
    ("webapp", (), "Open the Hermes Desktop workspace in a browser"),
    ("desktop", ("gui",), "Build and launch the native desktop app"),
    ("logs", (), "View and filter Hermes log files"),
    ("prompt-size", (), "Show a byte breakdown of the system prompt + tool schemas"),
)


def _apply_spec(spec: SubcommandSpec, parser: Any, subparsers: Any, main_mod: Any) -> None:
    """Import and invoke one subcommand parser builder, honouring main_mod monkeypatches."""
    try:
        # Check main_mod.__dict__ first so tests monkeypatching main.build_<cmd>_parser still win.
        builder = main_mod.__dict__.get(spec.builder)
        if builder is None:
            builder = getattr(importlib.import_module(spec.module), spec.builder)
        kwargs = {kw: getattr(main_mod, attr) for kw, attr in spec.handler_kwargs}
        if spec.needs_parser:
            kwargs["parser"] = parser
        built = builder(subparsers, **kwargs)
        if spec.default_func is not None and built is not None:
            built.set_defaults(func=getattr(main_mod, spec.default_func))
    except Exception as exc:  # health: allow BLE001 -- optional subcommand (lsp) must not break CLI
        if not spec.optional:
            raise
        logger.debug("%s CLI registration failed: %s", spec.commands[0], exc)


def register_all_subcommands(parser: Any, subparsers: Any, main_mod: Any, register_plugins_fn: Any) -> None:
    """Register every built-in subcommand (and plugin CLI commands in their canonical slot)."""
    plugins_registered = False
    for spec in SUBCOMMAND_SPECS:
        if spec.after_plugins and not plugins_registered:
            register_plugins_fn(subparsers)
            plugins_registered = True
        _apply_spec(spec, parser, subparsers, main_mod)
    if not plugins_registered:
        register_plugins_fn(subparsers)


def build_single_subcommand_parser(command: str, main_mod: Any) -> tuple[Any, Any] | None:
    """Build top-level + ONE built-in subcommand parser, or None if full tree is required."""
    spec = SINGLE_SUBCOMMAND_SPECS.get(command)
    if spec is None and command != "chat":
        return None
    from hermes_cli._parser import build_top_level_parser  # health: allow PLC0415 -- deferred parser import

    parser, subparsers, chat_parser = build_top_level_parser()
    chat_parser.set_defaults(func=main_mod.cmd_chat)
    if spec is not None:
        _apply_spec(spec, parser, subparsers, main_mod)
    return parser, subparsers


def build_fast_help_parser() -> Any:
    """Build top-level parser with lightweight stub subcommands for ``hermes --help``."""
    from hermes_cli._parser import build_top_level_parser  # health: allow PLC0415 -- deferred parser import

    parser, subparsers, _chat_parser = build_top_level_parser()
    lsp_available = os.path.isfile(os.path.join(project_root_str(), "agent", "lsp", "cli.py"))
    for name, aliases, help_text in TOP_LEVEL_HELP_ENTRIES:
        if name == "lsp" and not lsp_available:
            continue
        if aliases:
            subparsers.add_parser(name, aliases=aliases, help=help_text)
        else:
            subparsers.add_parser(name, help=help_text)
    return parser


def print_fast_help() -> None:
    """Print top-level ``hermes --help`` without importing subcommand/config/logging graphs."""
    build_fast_help_parser().print_help()


# Lazy re-exports for ``hermes_cli/main.py`` resolved via PEP 562 ``__getattr__``.
# Stored here so main.py stays below its line-count ratchet while exposing every
# legacy/test-patched attribute on demand.
MAIN_LAZY_EXPORTS: dict[str, tuple[str, ...]] = {
    "hermes_cli.model_setup_flows": (
        "_model_flow_openrouter", "_model_flow_nous", "_model_flow_openai_codex",
        "_model_flow_xai_oauth", "_model_flow_qwen_oauth", "_model_flow_minimax_oauth",
        "_model_flow_custom", "_model_flow_azure_foundry", "_model_flow_named_custom",
        "_model_flow_kimi", "_model_flow_stepfun", "_model_flow_bedrock",
        "_model_flow_vertex", "_model_flow_api_key_provider", "_model_flow_anthropic",
        "_model_flow_moa", "_model_flow_ai_gateway", "_model_flow_plugin_provider",
        "_is_profile_plugin_flow_provider", "_profile_model_setup_flow",
    ),
    "hermes_cli.model_setup_flows_local": ("_model_flow_local",),
    "hermes_cli.main_agent_cmds": (
        "cmd_acp", "cmd_insights", "cmd_memory", "cmd_monitoring", "cmd_skills", "cmd_tools",
    ),
    "hermes_cli.main_platform_setup": ("cmd_slack", "cmd_whatsapp", "cmd_whatsapp_cloud"),
    "hermes_cli.main_ignored_config": ("run_command",),
    "hermes_cli.main_dashboard": (
        "_attach_to_host_backend", "_finalize_update_output", "_find_stale_dashboard_pids",
        "_install_hangup_protection", "_is_electron_packaged_web_dist",
        "_maybe_setup_dashboard_auth_interactively", "_start_dashboard_server",
        "_dashboard_validate_serve_args", "_read_ssh_session_token_file",
        "_report_dashboard_status", "_resolve_dashboard_web_dist",
        "_route_named_profile_dashboard", "_respawn_dashboard_processes",
    ),
    "hermes_cli.main_provider_setup": (
        "_GENERIC_API_KEY_PROVIDERS", "_aux_config_menu", "_build_provider_picker_rows",
        "_clear_stale_openai_base_url", "_is_profile_api_key_provider",
        "_model_choice_save_count", "_named_custom_provider_map",
        "_offer_reasoning_after_pick", "_prompt_main_reasoning_effort",
        "_prompt_provider_choice", "_remove_custom_provider",
    ),
    "hermes_cli.old_updater_main": (
        "ShimQuarantineError", "_BYTECODE_FINGERPRINT_FILE", "_desktop_stamp_path",
        "_detect_broken_lazy_refresh_imports", "_expected_windows_pe_machines",
        "_hermes_exe_shims", "_insert_python_pin", "_interpreter_scripts_dir",
        "_load_installable_optional_extras", "_parse_pe_machine",
        "_quarantine_running_hermes_exe", "_repair_broken_lazy_refresh_imports",
        "_resolve_install_target_python", "_restore_quarantined_exes",
        "_run_install_with_heartbeat", "_run_package_only_install",
        "_run_quarantined_install", "_run_with_idle_timeout", "_self",
        "_verify_console_scripts_installed", "_verify_core_dependencies_installed",
        "_web_ui_build_needed", "_windows_native_machine",
        "_windows_shim_in_process_chain", "_write_web_ui_build_stamp",
    ),
    "hermes_cli.main_install_repair": (
        "_cleanup_quarantined_exes", "_recover_update_debts_on_startup",
        "_UPDATE_REEXEC_ENV", "_clear_lazy_refresh_incomplete_marker",
        "_clear_marker_file", "_clear_update_incomplete_marker",
        "_is_termux_env", "_is_windows", "_is_windows_npm_path",
        "_lazy_refresh_marker_path", "_pytest_owns_live_checkout",
        "_reexec_dependency_sync_off_windows_shim", "_resolve_node_runtime_npm",
        "_resolve_update_branch", "_update_marker_path", "_venv_scripts_dir",
    ),
    "hermes_cli.main_desktop": (
        "cmd_gui", "_desktop_build_needed", "_desktop_dist_exists",
        "_desktop_macos_relaunchable_fixup", "_desktop_packaged_executable",
        "_install_rebuilt_desktop_app", "_installed_desktop_apps",
    ),
    "hermes_cli.main_web_build": (
        "_sweep_stale_bytecode_if_checkout_changed", "_build_web_ui",
        "_nixos_build_env", "_record_bytecode_fingerprint", "_run_npm_install_deterministic",
    ),
    "hermes_cli.main_tui_launch": (
        "_bypass_chat_launch", "_launch_tui", "_pin_kanban_board_env",
        "_refuse_unforwarded_tui_flags", "_resolve_use_tui", "_sync_bundled_skills_quietly",
    ),
    "hermes_cli.subcommands.dashboard": ("build_dashboard_parser", "build_serve_parser"),
    "hermes_cli.subcommands.sessions": ("build_sessions_parser", "cmd_sessions_lazy"),
}
MAIN_LAZY_ALIASES: dict[str, tuple[str, str]] = {
    "_apply_in_dir": ("hermes_cli.main_resume_args", "apply_in_dir"),
    "_is_desktop_owned_backend": ("hermes_cli.process_identity", "is_desktop_owned_backend"),
}


def _read_git_head_sha_fast(repo_root: Path) -> str | None:
    """Resolve git HEAD SHA from ``.git`` files without spawning git (reftable -> None)."""
    git_dir = repo_root / ".git"
    try:
        if git_dir.is_file():
            for line in git_dir.read_text(encoding="utf-8-sig", errors="replace").splitlines():
                key, _, value = line.partition(":")
                if key.strip() == "gitdir" and value.strip():
                    git_dir = (repo_root / value.strip()).resolve()
                    break
        common_dir = git_dir
        commondir_file = git_dir / "commondir"
        if commondir_file.is_file():
            rel = commondir_file.read_text(encoding="utf-8-sig", errors="replace").strip()
            if rel:
                common_dir = (git_dir / rel).resolve()
        head = (git_dir / "HEAD").read_text(encoding="utf-8-sig", errors="replace").strip()
        if not head:
            return None
        if not head.startswith("ref:"):
            return head if len(head) >= 7 else None
        ref = head.split(":", 1)[1].strip()
        ref_path = git_dir / ref
        if not ref_path.is_file():
            ref_path = common_dir / ref
        if ref_path.is_file():
            sha = ref_path.read_text(encoding="utf-8-sig", errors="replace").strip()
            return sha if len(sha) >= 7 else None
        packed = common_dir / "packed-refs"
        if packed.is_file():
            for line in packed.read_text(encoding="utf-8-sig", errors="replace").splitlines():
                if not line or line.startswith(("#", "^")):
                    continue
                parts = line.split(" ", 1)
                if len(parts) == 2 and parts[1].strip() == ref:
                    sha = parts[0].strip()
                    return sha if len(sha) >= 7 else None
    except OSError:
        return None
    return None


def _profile_name_for_bootstrap(home: Path, default_root: Path) -> str | None:
    try:
        resolved_home = home.resolve()
        resolved_root = default_root.resolve()
    except OSError:
        return None
    if resolved_home == resolved_root:
        return "default"
    profiles_dir = resolved_root / "profiles"
    if resolved_home.parent == profiles_dir and resolved_home.name:
        return resolved_home.name
    return None


def boot_bootstrap_already_settled(root: Path | None = None) -> bool:
    """True when this revision's boot-bootstrap record is already complete with no owed steps.

    Used by strictly local read-only queries (``config get``, ``skills list``, ``tools list``)
    to avoid paying ~32 ms for ``pm.install`` import + ``git rev-parse HEAD`` when maintenance
    for this exact checkout revision has already succeeded. Always returns False if
    ``hermes_cli.boot_bootstrap`` is already loaded (preserving test monkeypatches) or if any
    condition is uncertain.
    """
    if "hermes_cli.boot_bootstrap" in sys.modules:
        return False
    try:
        from hermes_constants import get_default_hermes_root, get_hermes_home  # health: allow PLC0415 -- lightweight home helpers
        from pm.environments import install_state_dir  # health: allow PLC0415 -- already loaded by hermes_bootstrap

        install_dir = Path(root) if root is not None else Path(project_root_str())
        if (install_dir / ".git").exists():
            identity = _read_git_head_sha_fast(install_dir)
        else:
            stamp_path = install_dir / "install-stamp.json"
            if not stamp_path.is_file():
                return False
            stamp = json.loads(stamp_path.read_text(encoding="utf-8-sig"))
            identity = stamp.get("commit") or stamp.get("tag")
            if not isinstance(identity, str) or len(identity) < 7:
                return False
        if not identity:
            return False
        profile_name = _profile_name_for_bootstrap(get_hermes_home(), get_default_hermes_root())
        if not profile_name:
            return False
        rec_path = install_state_dir(install_dir) / "bootstrap" / f"{profile_name}.json"
        if not rec_path.is_file():
            return False
        record = json.loads(rec_path.read_text(encoding="utf-8-sig"))
        if not isinstance(record, dict) or record.get("schemaVersion") != 1:
            return False
        if record.get("identity") != identity:
            return False
        results = record.get("results")
        if not isinstance(results, dict) or not results:
            return False
        for step_result in results.values():
            if not isinstance(step_result, dict):
                return False
            if step_result.get("owed") or step_result.get("failed_step") or step_result.get("ok") is False:
                return False
        return True
    except Exception:  # health: allow BLE001 -- fail safe: run full maybe_run_boot_bootstrap on any uncertainty
        return False


_PREIMPORT_BLOCKING_ENV_VARS = (
    "HERMES_CONFIG_BACKEND",
    "HERMES_IGNORE_USER_CONFIG",
    "HERMES_SAFE_MODE",
    "HERMES_DEPLOYMENT",
    "HERMES_MANAGED_DIR",
    "OSC7577_TOKEN",
)


def can_use_preimport_local_query() -> Path | None:
    """Return ``HERMES_HOME`` when a pre-import local read-only CLI query is 100% safe, else None.

    Shared fail-closed gate for ``config get``, ``skills list``, and ``tools list``:
    - No NixOS container routing or sticky non-default profile override.
    - Local file backend only (no remote backend, safe mode, deployment, managed dir, or token env).
    - No ``.env`` / ``.op.env`` / system managed overlay files on disk.
    - No ``secrets:`` top-level external secret-source section in ``config.yaml``.
    - Current revision's ``boot_bootstrap`` is already settled with no owed/failed steps (so any
      checkout revision change falls back to full ``main.py``, which runs both maintenance and
      ``_sweep_stale_bytecode_if_checkout_changed``).
    - No pending update debt (fleet restart artifacts or paused gateway records).
    """
    from hermes_cli._startup_fast import (  # health: allow PLC0415 -- lightweight stdlib-only helpers
        active_profile_may_override_home,
        container_mode_may_be_active,
    )

    if container_mode_may_be_active():
        return None
    if any(os.environ.get(name) for name in _PREIMPORT_BLOCKING_ENV_VARS):
        return None

    from hermes_constants import get_default_hermes_root, get_hermes_home, profile_layout_root  # health: allow PLC0415 -- lightweight home helpers

    default_root = get_default_hermes_root()
    hermes_home_env = os.environ.get("HERMES_HOME", "").strip()
    expanded_home_env = Path(hermes_home_env).expanduser() if hermes_home_env else None
    if (
        (expanded_home_env is None or profile_layout_root(expanded_home_env) == expanded_home_env)
        and active_profile_may_override_home(str(default_root))
    ):
        return None

    home = get_hermes_home()
    root = Path(project_root_str())
    overlay_candidates = (
        home / ".env",
        home / ".op.env",
        root / ".env",
        Path("/etc/hermes/.env"),
        Path("/etc/hermes/config.yaml"),  # config-reader: ok — existence probe for system managed overlay
    )
    if any(p.exists() for p in overlay_candidates):
        return None

    if not boot_bootstrap_already_settled(root):
        return None

    from hermes_cli.main_install_repair import (  # health: allow PLC0415 -- stdlib-only debt probes
        _has_paused_gateway_records,
        _has_pending_fleet_restart_artifacts,
    )

    if _has_pending_fleet_restart_artifacts() or _has_paused_gateway_records():
        return None

    from hermes_cli.config_backend import config_exists, config_may_have_top_level_key  # health: allow PLC0415 -- cheap backend-routed existence + line scan without YAML parse

    cfg_path = home / "config.yaml"
    if config_exists(cfg_path) and config_may_have_top_level_key(cfg_path, "secrets"):
        return None
    return home


def emit_passive_runtime_warning() -> None:
    """Emit the passive PM runtime verdict on stderr (mirrors ``main.py``; ~0.1 ms)."""
    try:
        from hermes_cli.venv_sync import check_runtime  # health: allow PLC0415 -- already loaded by hermes_bootstrap
        from pm.paths import install_root  # health: allow PLC0415 -- already loaded by hermes_bootstrap

        problem = check_runtime(install_root())
        if problem:
            print(f"⚠ {problem}", file=sys.stderr)
    except Exception:  # health: allow BLE001 -- passive warning never blocks CLI execution
        logger.debug("pm startup check failed", exc_info=True)

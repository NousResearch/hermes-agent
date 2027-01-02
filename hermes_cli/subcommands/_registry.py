"""Typed lazy subcommand registry for the ``hermes`` CLI parser.

Each entry pairs canonical command names/aliases with one explicit typed
registration function ``(subparsers, parser, handlers) -> None`` that lazily
imports only its own subcommand module. Registration order is the exact
``hermes --help`` order; plugin CLI commands attach immediately after
``plugins`` during full parser builds.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from typing import Callable, NamedTuple

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CliHandlers:
    """Explicit typed handlers injected from ``hermes_cli.main`` into subcommand builders."""

    cmd_acp: Callable
    cmd_approvals: Callable
    cmd_auth: Callable
    cmd_backup: Callable
    cmd_completion: Callable
    cmd_config: Callable
    cmd_console: Callable
    cmd_cron: Callable
    cmd_dashboard: Callable
    cmd_dashboard_register: Callable
    cmd_debug: Callable
    cmd_doctor: Callable
    cmd_dump: Callable
    cmd_gateway: Callable
    cmd_gateway_enroll: Callable
    cmd_gui: Callable
    cmd_hooks: Callable
    cmd_import: Callable
    cmd_insights: Callable
    cmd_kanban: Callable
    cmd_login: Callable
    cmd_logout: Callable
    cmd_logs: Callable
    cmd_mcp: Callable
    cmd_memory: Callable
    cmd_model: Callable
    cmd_monitoring: Callable
    cmd_pairing: Callable
    cmd_plugins: Callable
    cmd_profile: Callable
    cmd_project: Callable
    cmd_prompt_size: Callable
    cmd_proxy: Callable
    cmd_security: Callable
    cmd_setup: Callable
    cmd_skills: Callable
    cmd_skin: Callable
    cmd_slack: Callable
    cmd_status: Callable
    cmd_tools: Callable
    cmd_uninstall: Callable
    cmd_update: Callable
    cmd_verify: Callable
    cmd_webapp: Callable
    cmd_webhook: Callable
    cmd_whatsapp: Callable
    cmd_whatsapp_cloud: Callable


RegisterFn = Callable[[argparse._SubParsersAction, argparse.ArgumentParser, CliHandlers], None]


class SubcommandEntry(NamedTuple):
    names: tuple[str, ...]
    register: RegisterFn


def _reg_model(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.subcommands.model import build_model_parser

    build_model_parser(sp, cmd_model=h.cmd_model)


def _reg_moa(sp, _p, _h: CliHandlers) -> None:
    from hermes_cli.subcommands.moa import build_moa_parser

    build_moa_parser(sp)


def _reg_fallback(sp, _p, _h: CliHandlers) -> None:
    from hermes_cli.subcommands.fallback import build_fallback_parser

    build_fallback_parser(sp)


def _reg_worktree(sp, _p, _h: CliHandlers) -> None:
    from hermes_cli.subcommands.worktree import build_worktree_parser

    build_worktree_parser(sp)


def _reg_browser(sp, _p, _h: CliHandlers) -> None:
    from hermes_cli.subcommands.browser import build_browser_parser

    build_browser_parser(sp)


def _reg_secrets(sp, _p, _h: CliHandlers) -> None:
    from hermes_cli.subcommands.secrets import build_secrets_parser

    build_secrets_parser(sp)


def _reg_egress(sp, _p, _h: CliHandlers) -> None:
    from hermes_cli.subcommands.egress import build_egress_parser

    build_egress_parser(sp)


def _reg_migrate(sp, _p, _h: CliHandlers) -> None:
    from hermes_cli.subcommands.migrate import build_migrate_parser

    build_migrate_parser(sp)


def _reg_codex_runtime(sp, _p, _h: CliHandlers) -> None:
    from hermes_cli.subcommands.codex_runtime import build_codex_runtime_parser

    build_codex_runtime_parser(sp)


def _reg_gateway(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.subcommands.gateway import build_gateway_parser

    build_gateway_parser(
        sp, cmd_gateway=h.cmd_gateway, cmd_proxy=h.cmd_proxy, cmd_gateway_enroll=h.cmd_gateway_enroll
    )


def _reg_lsp(sp, _p, _h: CliHandlers) -> None:
    try:
        from agent.lsp.cli import register_subparser

        register_subparser(sp)
    except Exception:
        logger.debug("LSP CLI registration failed", exc_info=True)


def _reg_setup(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.subcommands.setup import build_setup_parser

    build_setup_parser(sp, cmd_setup=h.cmd_setup)


def _reg_whatsapp(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.subcommands.whatsapp import build_whatsapp_parser

    build_whatsapp_parser(sp, cmd_whatsapp=h.cmd_whatsapp)


def _reg_whatsapp_cloud(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.subcommands.whatsapp import build_whatsapp_cloud_parser

    build_whatsapp_cloud_parser(sp, cmd_whatsapp_cloud=h.cmd_whatsapp_cloud)


def _reg_slack(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.subcommands.slack import build_slack_parser

    build_slack_parser(sp, cmd_slack=h.cmd_slack)


def _reg_send(sp, _p, _h: CliHandlers) -> None:
    from hermes_cli.send_cmd import register_send_subparser

    register_send_subparser(sp)


def _reg_login(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.subcommands.login import build_login_parser

    build_login_parser(sp, cmd_login=h.cmd_login)


def _reg_logout(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.subcommands.logout import build_logout_parser

    build_logout_parser(sp, cmd_logout=h.cmd_logout)


def _reg_auth(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.subcommands.auth import build_auth_parser

    build_auth_parser(sp, cmd_auth=h.cmd_auth)


def _reg_status(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.subcommands.status import build_status_parser

    build_status_parser(sp, cmd_status=h.cmd_status)


def _reg_pause(sp, _p, _h: CliHandlers) -> None:
    from hermes_cli.subcommands.pause import build_pause_parser

    build_pause_parser(sp)


def _reg_cron(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.subcommands.cron import build_cron_parser

    build_cron_parser(sp, cmd_cron=h.cmd_cron)


def _reg_webhook(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.subcommands.webhook import build_webhook_parser

    build_webhook_parser(sp, cmd_webhook=h.cmd_webhook)


def _reg_peer(sp, _p, _h: CliHandlers) -> None:
    from hermes_cli.subcommands.peer import build_peer_parser

    build_peer_parser(sp)


def _reg_portal(sp, _p, _h: CliHandlers) -> None:
    from hermes_cli.portal_cli import add_parser

    add_parser(sp)


def _reg_kanban(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.kanban_parser import build_parser

    build_parser(sp).set_defaults(func=h.cmd_kanban)


def _reg_project(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.projects_cmd import build_parser

    build_parser(sp).set_defaults(func=h.cmd_project)


def _reg_hooks(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.subcommands.hooks import build_hooks_parser

    build_hooks_parser(sp, cmd_hooks=h.cmd_hooks)


def _reg_doctor(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.subcommands.doctor import build_doctor_parser

    build_doctor_parser(sp, cmd_doctor=h.cmd_doctor)


def _reg_verify(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.subcommands.verify import build_verify_parser

    build_verify_parser(sp, cmd_verify=h.cmd_verify)


def _reg_security(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.subcommands.security import build_security_parser

    build_security_parser(sp, cmd_security=h.cmd_security)


def _reg_approvals(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.subcommands.approvals import build_approvals_parser

    build_approvals_parser(sp, cmd_approvals=h.cmd_approvals)


def _reg_dump(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.subcommands.dump import build_dump_parser

    build_dump_parser(sp, cmd_dump=h.cmd_dump)


def _reg_debug(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.subcommands.debug import build_debug_parser

    build_debug_parser(sp, cmd_debug=h.cmd_debug)


def _reg_backup(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.subcommands.backup import build_backup_parser

    build_backup_parser(sp, cmd_backup=h.cmd_backup)


def _reg_checkpoints(sp, _p, _h: CliHandlers) -> None:
    from hermes_cli.subcommands.checkpoints import build_checkpoints_parser

    build_checkpoints_parser(sp)


def _reg_import(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.subcommands.import_cmd import build_import_cmd_parser

    build_import_cmd_parser(sp, cmd_import=h.cmd_import)


def _reg_cloud(sp, _p, _h: CliHandlers) -> None:
    from hermes_cli.subcommands.cloud import build_cloud_parser

    build_cloud_parser(sp)


def _reg_config(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.subcommands.config import build_config_parser

    build_config_parser(sp, cmd_config=h.cmd_config)


def _reg_skin(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.subcommands.skin import build_skin_parser

    build_skin_parser(sp, cmd_skin=h.cmd_skin)


def _reg_console(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.subcommands.console import build_console_parser

    build_console_parser(sp, cmd_console=h.cmd_console)


def _reg_pairing(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.subcommands.pairing import build_pairing_parser

    build_pairing_parser(sp, cmd_pairing=h.cmd_pairing)


def _reg_skills(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.subcommands.skills import build_skills_parser

    build_skills_parser(sp, cmd_skills=h.cmd_skills)


def _reg_bundles(sp, _p, _h: CliHandlers) -> None:
    from hermes_cli.subcommands.bundles import build_bundles_parser

    build_bundles_parser(sp)


def _reg_machines(sp, _p, _h: CliHandlers) -> None:
    from hermes_cli.subcommands.machines import build_machines_parser

    build_machines_parser(sp)


def _reg_plugins(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.subcommands.plugins import build_plugins_parser

    build_plugins_parser(sp, cmd_plugins=h.cmd_plugins)


def _reg_curator(sp, _p, _h: CliHandlers) -> None:
    from hermes_cli.subcommands.curator import build_curator_parser

    build_curator_parser(sp)


def _reg_pets(sp, _p, _h: CliHandlers) -> None:
    from hermes_cli.subcommands.pets import build_pets_parser

    build_pets_parser(sp)


def _reg_clipboard(sp, _p, _h: CliHandlers) -> None:
    from hermes_cli.subcommands.clipboard import build_clipboard_parser

    build_clipboard_parser(sp)


def _reg_journey(sp, _p, _h: CliHandlers) -> None:
    from hermes_cli.subcommands.journey import build_journey_parser

    build_journey_parser(sp)


def _reg_memory(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.subcommands.memory import build_memory_parser

    build_memory_parser(sp, cmd_memory=h.cmd_memory)


def _reg_tools(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.subcommands.tools import build_tools_parser

    build_tools_parser(sp, cmd_tools=h.cmd_tools)


def _reg_computer_use(sp, _p, _h: CliHandlers) -> None:
    from hermes_cli.subcommands.computer_use import build_computer_use_parser

    build_computer_use_parser(sp)


def _reg_mcp(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.subcommands.mcp import build_mcp_parser

    build_mcp_parser(sp, cmd_mcp=h.cmd_mcp)


def _reg_connectors(sp, _p, _h: CliHandlers) -> None:
    from hermes_cli.subcommands.connectors import build_connectors_parser

    build_connectors_parser(sp)


def _reg_mail(sp, _p, _h: CliHandlers) -> None:
    from hermes_cli.subcommands.mail import build_mail_parser

    build_mail_parser(sp)


def _reg_sessions(sp, _p, _h: CliHandlers) -> None:
    from hermes_cli.subcommands.sessions import build_sessions_parser, cmd_sessions_lazy

    build_sessions_parser(sp, cmd_sessions=cmd_sessions_lazy)


def _reg_insights(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.subcommands.insights import build_insights_parser

    build_insights_parser(sp, cmd_insights=h.cmd_insights)


def _reg_usage(sp, _p, _h: CliHandlers) -> None:
    from hermes_cli.subcommands.usage import build_usage_parser

    build_usage_parser(sp)


def _reg_monitoring(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.subcommands.monitoring import build_monitoring_parser

    build_monitoring_parser(sp, cmd_monitoring=h.cmd_monitoring)


def _reg_vault(sp, _p, _h: CliHandlers) -> None:
    from hermes_cli.subcommands.vault import build_vault_parser

    build_vault_parser(sp)


def _reg_version(sp, _p, _h: CliHandlers) -> None:
    # Sets the ``--version`` flag, so both spellings run the same code. Third-party installers
    # (Harbor) run this one and fail the whole install when it does not exit 0.
    sp.add_parser("version", help="Show version and exit (same as --version)").set_defaults(version=True)


def _reg_update(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.subcommands.update import build_update_parser

    build_update_parser(sp, cmd_update=h.cmd_update)


def _reg_uninstall(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.subcommands.uninstall import build_uninstall_parser

    build_uninstall_parser(sp, cmd_uninstall=h.cmd_uninstall)


def _reg_acp(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.subcommands.acp import build_acp_parser

    build_acp_parser(sp, cmd_acp=h.cmd_acp)


def _reg_profile(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.subcommands.profile import build_profile_parser

    build_profile_parser(sp, cmd_profile=h.cmd_profile)


def _reg_completion(sp, parser, h: CliHandlers) -> None:
    from hermes_cli.subcommands.completion import build_completion_parser

    build_completion_parser(sp, cmd_completion=h.cmd_completion, parser=parser)


def _reg_dashboard(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.subcommands.dashboard import build_dashboard_parser

    build_dashboard_parser(sp, cmd_dashboard=h.cmd_dashboard, cmd_dashboard_register=h.cmd_dashboard_register)


def _reg_webapp(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.subcommands.webapp import build_webapp_parser

    build_webapp_parser(sp, cmd_webapp=h.cmd_webapp)


def _reg_gui(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.subcommands.gui import build_gui_parser

    build_gui_parser(sp, cmd_gui=h.cmd_gui)


def _reg_logs(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.subcommands.logs import build_logs_parser

    build_logs_parser(sp, cmd_logs=h.cmd_logs)


def _reg_prompt_size(sp, _p, h: CliHandlers) -> None:
    from hermes_cli.subcommands.prompt_size import build_prompt_size_parser

    build_prompt_size_parser(sp, cmd_prompt_size=h.cmd_prompt_size)


SUBCOMMAND_ENTRIES: tuple[SubcommandEntry, ...] = (
    SubcommandEntry(("model",), _reg_model),
    SubcommandEntry(("moa",), _reg_moa),
    SubcommandEntry(("fallback",), _reg_fallback),
    SubcommandEntry(("worktree",), _reg_worktree),
    SubcommandEntry(("browser",), _reg_browser),
    SubcommandEntry(("secrets",), _reg_secrets),
    # OUTBOUND egress firewall; ``hermes proxy`` (gateway group) is the INBOUND one.
    SubcommandEntry(("egress",), _reg_egress),
    SubcommandEntry(("migrate",), _reg_migrate),
    SubcommandEntry(("codex-runtime",), _reg_codex_runtime),
    SubcommandEntry(("gateway", "proxy"), _reg_gateway),
    SubcommandEntry(("lsp",), _reg_lsp),
    SubcommandEntry(("setup",), _reg_setup),
    SubcommandEntry(("whatsapp",), _reg_whatsapp),
    SubcommandEntry(("whatsapp-cloud",), _reg_whatsapp_cloud),
    SubcommandEntry(("slack",), _reg_slack),
    SubcommandEntry(("send",), _reg_send),
    SubcommandEntry(("login",), _reg_login),
    SubcommandEntry(("logout",), _reg_logout),
    SubcommandEntry(("auth",), _reg_auth),
    SubcommandEntry(("status",), _reg_status),
    SubcommandEntry(("pause", "resume"), _reg_pause),
    SubcommandEntry(("cron",), _reg_cron),
    SubcommandEntry(("webhook",), _reg_webhook),
    SubcommandEntry(("peer",), _reg_peer),
    SubcommandEntry(("portal",), _reg_portal),
    SubcommandEntry(("kanban",), _reg_kanban),
    SubcommandEntry(("project",), _reg_project),
    SubcommandEntry(("hooks",), _reg_hooks),
    SubcommandEntry(("doctor",), _reg_doctor),
    SubcommandEntry(("verify",), _reg_verify),
    SubcommandEntry(("security",), _reg_security),
    SubcommandEntry(("approvals",), _reg_approvals),
    SubcommandEntry(("dump",), _reg_dump),
    SubcommandEntry(("debug",), _reg_debug),
    SubcommandEntry(("backup",), _reg_backup),
    SubcommandEntry(("checkpoints",), _reg_checkpoints),
    SubcommandEntry(("import",), _reg_import),
    SubcommandEntry(("cloud",), _reg_cloud),
    SubcommandEntry(("config",), _reg_config),
    SubcommandEntry(("skin",), _reg_skin),
    SubcommandEntry(("console",), _reg_console),
    SubcommandEntry(("pairing",), _reg_pairing),
    SubcommandEntry(("skills",), _reg_skills),
    SubcommandEntry(("bundles",), _reg_bundles),
    SubcommandEntry(("machines",), _reg_machines),
    SubcommandEntry(("plugins",), _reg_plugins),
    SubcommandEntry(("curator",), _reg_curator),
    SubcommandEntry(("pets",), _reg_pets),
    SubcommandEntry(("clipboard",), _reg_clipboard),
    SubcommandEntry(("journey", "learning", "memory-graph"), _reg_journey),
    SubcommandEntry(("memory",), _reg_memory),
    SubcommandEntry(("tools",), _reg_tools),
    SubcommandEntry(("computer-use",), _reg_computer_use),
    SubcommandEntry(("mcp",), _reg_mcp),
    SubcommandEntry(("connectors", "connector-transfer"), _reg_connectors),
    SubcommandEntry(("mail",), _reg_mail),
    SubcommandEntry(("sessions",), _reg_sessions),
    SubcommandEntry(("insights",), _reg_insights),
    SubcommandEntry(("usage",), _reg_usage),
    SubcommandEntry(("monitoring",), _reg_monitoring),
    SubcommandEntry(("vault",), _reg_vault),
    SubcommandEntry(("version",), _reg_version),
    SubcommandEntry(("update",), _reg_update),
    SubcommandEntry(("uninstall",), _reg_uninstall),
    SubcommandEntry(("acp",), _reg_acp),
    SubcommandEntry(("profile",), _reg_profile),
    SubcommandEntry(("completion",), _reg_completion),
    SubcommandEntry(("dashboard", "serve"), _reg_dashboard),
    SubcommandEntry(("webapp",), _reg_webapp),
    # "desktop" is canonical (Hermes-Setup.exe tells users to run it, so it
    # must be the name --help shows); "gui" is a deprecated alias.
    SubcommandEntry(("desktop", "gui"), _reg_gui),
    SubcommandEntry(("logs",), _reg_logs),
    SubcommandEntry(("prompt-size",), _reg_prompt_size),
)

SUBCOMMAND_BY_NAME: dict[str, SubcommandEntry] = {
    name: entry for entry in SUBCOMMAND_ENTRIES for name in entry.names
}

# Every top-level name Hermes' own parser takes; ``main`` registers the last two itself.
BUILTIN_SUBCOMMANDS = frozenset(SUBCOMMAND_BY_NAME) | {"chat", "help"}

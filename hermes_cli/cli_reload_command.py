"""``/reload [mcp|skills]``: bare reloads ``.env``; ``mcp`` and ``skills`` run the MCP-server and
skill-rescan handlers (``/reload-mcp`` and ``/reload-skills`` before they were folded in)."""
from __future__ import annotations

from agent.i18n import t

# subcommand -> CLI handler method; each takes the normalized ``/reload <sub>`` command line.
_SUBCOMMANDS = {
    "mcp": "_confirm_and_reload_mcp",
    "skills": "_cmd_reload_skills",
}


def run_reload_command(cli, cmd: str) -> None:
    """Run ``/reload [subcommand]``; bare reloads ``.env``, an unknown subcommand prints the list."""
    words = cmd.split()
    if len(words) < 2:
        from hermes_cli.config import reload_env
        print(f"  {t('cli.reload.env_reloaded', count=reload_env())}")
        return
    sub = words[1].lower()
    method = _SUBCOMMANDS.get(sub)
    if method is None:
        print("\n".join(f"  {line}" for line in t("commands.reload_usage").splitlines()))
        return
    getattr(cli, method)(" ".join([f"/reload {sub}", *words[2:]]))

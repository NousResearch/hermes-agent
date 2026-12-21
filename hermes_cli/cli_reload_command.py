"""``/reload [env|mcp|skills|now|always]``: bare (or ``now``/``always``) reloads ``.env``, plugins,
MCP servers and skills into the current chat (#159205); ``env`` reloads only ``.env``; ``mcp`` and
``skills`` run the MCP-server and skill-rescan handlers (``/reload-mcp`` and ``/reload-skills``
before they were folded in)."""
from __future__ import annotations

from agent.i18n import t

# subcommand -> CLI handler method; each takes the normalized ``/reload <sub>`` command line.
_SUBCOMMANDS = {
    "mcp": "_confirm_and_reload_mcp",
    "skills": "_cmd_reload_skills",
}


def run_reload_command(cli, cmd: str) -> None:
    """Run ``/reload [env|mcp|skills|now|always]``."""
    words = cmd.split()
    sub = words[1].lower() if len(words) > 1 else ""
    if sub == "env":
        if len(words) > 2:
            print(f"  {t('cli.reload_all.usage')}")
            return
        from hermes_cli.config import reload_env

        print(f"  {t('cli.reload.env_reloaded', count=reload_env())}")
        return
    method = _SUBCOMMANDS.get(sub)
    if method is not None:
        getattr(cli, method)(" ".join([f"/reload {sub}", *words[2:]]))
        return
    cli._confirm_and_reload_chat(cmd)

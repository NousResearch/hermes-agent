"""``/backup snapshot|export|import``: one slash command over the state-snapshot and profile-archive
handlers (``/snapshot``, ``/export`` and ``/import`` before they were folded in)."""
from __future__ import annotations

from agent.i18n import t

# subcommand -> CLI handler method; each takes the command line in its old ``/<name> args`` shape.
_SUBCOMMANDS = {
    "snapshot": "_handle_snapshot_command",
    "export": "_handle_export_command",
    "import": "_handle_import_command",
}


def run_backup_command(cli, cmd: str) -> None:
    """Run ``/backup <subcommand> [args]``; bare or unknown prints the three subcommands."""
    words = cmd.split(maxsplit=2)
    sub = words[1].lower() if len(words) > 1 else ""
    method = _SUBCOMMANDS.get(sub)
    if method is None:
        print("\n".join(f"  {line}" for line in t("commands.backup_usage").splitlines()))
        return
    getattr(cli, method)(" ".join([f"/{sub}", *words[2:]]))

"""Implementation of the ``hermes bundles`` CLI subcommand."""

from __future__ import annotations

import sys
from typing import NoReturn
from typing import List

from rich.console import Console
from rich.table import Table

from hermes_cli.cli_output import line_input

from agent.skill_bundles import (
    _bundles_dir, delete_bundle, get_bundle, list_bundles, reload_bundles, save_bundle, scan_bundles
)
from agent.skill_commands import core_command_slug
from hermes_cli.commands import GATEWAY_KNOWN_COMMANDS, resolve_command


def _console() -> Console:
    return Console()


def _fail(c: Console, message: str) -> NoReturn:
    c.print(message)
    sys.exit(1)


def _builtin_note(name: str) -> tuple[str, bool] | None:
    """``(note, shadowed on every surface)`` when a built-in command takes *name*'s slash command
    first, else None. TUI/Desktop give every registry command precedence; the classic CLI skips
    gateway-only ones and the gateway skips those outside ``GATEWAY_KNOWN_COMMANDS``."""
    taken = core_command_slug(name)
    if taken is None:
        return None
    command = resolve_command(taken)
    if command is None:
        return f"shadowed by retired command /{taken}", True
    if taken not in GATEWAY_KNOWN_COMMANDS:
        return f"shadowed by built-in /{taken} except on messaging platforms", False
    if command.gateway_only:
        return f"shadowed by built-in /{taken} except in the classic CLI", False
    return f"shadowed by built-in /{taken}", True


def _cmd_list(args) -> None:
    c = _console()
    bundles = list_bundles()
    if not bundles:
        c.print(
            f"[dim]No bundles installed yet. Create one with:\n"
            f"  hermes bundles create <name> --skill skill1 --skill skill2[/]\n"
            f"Bundles directory: [bold]{_bundles_dir()}[/]")
        return

    table = Table(title=f"Skill Bundles ({len(bundles)})", show_lines=False)
    table.add_column("Command", style="bold cyan")
    table.add_column("Name", style="bold")
    table.add_column("Skills", justify="right")
    table.add_column("Description")

    for info in bundles:
        command = f"/{info['slug']}"
        if shadow := _builtin_note(info["name"]):
            command += f"\n[yellow]{shadow[0]}[/]"
        table.add_row(
            command,
            info["name"],
            str(len(info.get("skills", []))),
            info.get("description") or "")
    c.print(table)
    c.print(f"\n[dim]Bundles directory: {_bundles_dir()}[/]")


def _cmd_show(args) -> None:
    c = _console()
    info = get_bundle(args.name)
    if not info:
        _fail(c, f"[bold red]Bundle {args.name!r} not found.[/]")
    c.print(f"[bold cyan]/{info['slug']}[/]  [bold]{info['name']}[/]")
    if info.get("description"):
        c.print(f"  {info['description']}")
    c.print(f"  [dim]File: {info['path']}[/]")
    c.print(f"  [bold]Skills ({len(info['skills'])}):[/]")
    for s in info["skills"]:
        c.print(f"    - {s}")
    if info.get("instruction"):
        c.print(f"  [bold]Instruction:[/]\n    {info['instruction']}")


def _cmd_create(args) -> None:
    c = _console()
    name = args.name
    skills: list[str] = list(args.skill or [])
    if not skills:
        # Interactive prompt for skills if none were passed on the CLI.
        c.print(
            "[dim]No skills passed via --skill. Enter one skill name per line.\n"
            "Submit an empty line to finish.[/]")
        try:
            while True:
                line = line_input("skill> ").strip()
                if not line:
                    break
                skills.append(line)
        except (EOFError, KeyboardInterrupt):
            _fail(c, "\n[yellow]Cancelled.[/]")
    if not skills:
        _fail(c, "[bold red]A bundle must reference at least one skill.[/]")

    try:
        path = save_bundle(
            name, skills, description=args.description or "", instruction=args.instruction or "",
            overwrite=bool(args.force))
    except FileExistsError as exc:
        _fail(c, f"[bold red]{exc}[/]\n[dim]Pass --force to overwrite.[/]")
    except ValueError as exc:
        _fail(c, f"[bold red]{exc}[/]")

    c.print(f"[bold green]Created bundle:[/] {path}")
    info = get_bundle(name)
    if info:
        shadow = _builtin_note(info["name"])
        if not (shadow and shadow[1]):
            c.print(
                f"  Invoke with: [bold cyan]/{info['slug']}[/]  "
                f"(loads {len(info['skills'])} skills)")
        if shadow:
            c.print(f"  [yellow]{shadow[0]}[/]")


def _cmd_delete(args) -> None:
    c = _console()
    try:
        path = delete_bundle(args.name)
    except FileNotFoundError as exc:
        _fail(c, f"[bold red]{exc}[/]")
    c.print(f"[bold green]Deleted bundle:[/] {path}")


def _cmd_reload(args) -> None:
    c = _console()
    diff = reload_bundles()
    if diff["added"]:
        c.print(f"[bold green]Added ({len(diff['added'])}):[/]")
        for entry in diff["added"]:
            c.print(f"  + {entry['name']} — {entry.get('description', '')}")
    if diff["removed"]:
        c.print(f"[bold red]Removed ({len(diff['removed'])}):[/]")
        for entry in diff["removed"]:
            c.print(f"  - {entry['name']}")
    if not diff["added"] and not diff["removed"]:
        c.print(f"[dim]No changes. {diff['total']} bundle(s) loaded.[/]")
    else:
        c.print(f"[dim]Total bundles now: {diff['total']}[/]")


_HANDLERS = {
    "list": _cmd_list,
    "show": _cmd_show,
    "create": _cmd_create,
    "delete": _cmd_delete,
    "reload": _cmd_reload,
}


def register_cli(subparser) -> None:
    """Build the ``hermes bundles`` argparse tree."""
    from hermes_cli.subcommands.bundles import attach_bundles_subcommands

    attach_bundles_subcommands(subparser)


def bundles_command(args) -> None:
    """Dispatch ``hermes bundles <subcommand>`` to the right handler."""
    # Ensure a fresh scan when any bundles subcommand runs (never during parser construction).
    scan_bundles()
    handler = _HANDLERS.get(getattr(args, "bundles_action", None)) or _cmd_list
    handler(args)

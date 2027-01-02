"""Offline bundled skill validation for the CLI and /skills."""

import json
from pathlib import Path

from rich.console import Console
from rich.markup import escape
from rich.table import Table


def cli(args) -> bool:
    return do_validate(bundled=args.bundled, json_output=args.json, checks=args.check)


def slash(args, console: Console) -> bool:
    checks = [
        args[i + 1] if i + 1 < len(args) else ""
        for i, arg in enumerate(args)
        if arg == "--check"
    ]
    return do_validate(
        bundled="--bundled" in args,
        json_output="--json" in args,
        checks=checks or None,
        console=console,
    )


def do_validate(
    *,
    bundled: bool = False,
    bundled_dir: Path | None = None,
    json_output: bool = False,
    checks: list[str] | None = None,
    console: Console | None = None,
) -> bool:
    """Run read-only integrity checks against selected skill sources."""
    from tools.bundled_skill_validator import validate_bundled_skills
    from tools.skills_sync import _get_bundled_dir, _get_optional_dir

    c = console or Console()
    try:
        if not bundled:
            raise ValueError("choose a validation scope, e.g. --bundled")
        root = bundled_dir if bundled_dir is not None else _get_bundled_dir()
        issues = validate_bundled_skills(
            root, checks=checks, optional_dir=_get_optional_dir()
        )
    except (ValueError, OSError) as exc:
        if json_output:
            c.file.write(json.dumps({"error": str(exc)}) + "\n")
        else:
            c.print(f"[bold red]Error:[/] {escape(str(exc))}\n")
        return False

    if json_output:
        payload = [
            {
                "severity": issue.severity,
                "code": issue.code,
                "skill": issue.skill,
                "path": issue.path.relative_to(root).as_posix(),
                "line": issue.line,
                "target": issue.target,
                "message": issue.message,
            }
            for issue in issues
        ]
        c.file.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        return True

    if not issues:
        c.print("[bold green]Bundled skill validation passed.[/]\n")
        return True

    c.print(f"[bold yellow]Bundled skill validation found {len(issues)} issue(s).[/]\n")
    table = Table()
    table.add_column("Severity", style="bold")
    table.add_column("Skill", style="cyan")
    table.add_column("Issue")
    table.add_column("Target", style="magenta")
    table.add_column("Location", style="dim")
    for issue in issues:
        table.add_row(
            issue.severity,
            issue.skill,
            issue.code,
            issue.target,
            f"{issue.path.relative_to(root)}:{issue.line}",
        )
    c.print(table)
    c.print()
    return True

"""CLI entrypoint: ``python -m hermes_cli.bundle_migration inspect|migrate ...``."""

from __future__ import annotations

import argparse
import sys

from hermes_cli.bundle_migration.cli import cleanup_source_install_cli


def _add_shared_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--source-root", help="Explicit source checkout directory to inspect/migrate")
    parser.add_argument("--running-app-path", help="Running bundled app path (never removed)")
    parser.add_argument("--bundle-version", help="Running bundle SemVer version for downgrade checks")
    parser.add_argument("--bundle-commit", help="Running bundle git commit SHA for downgrade checks")
    parser.add_argument("--bundle-commit-date", type=int, help="Running bundle commit timestamp (epoch seconds)")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m hermes_cli.bundle_migration")
    sub = parser.add_subparsers(dest="command", required=True)

    inspect_p = sub.add_parser("inspect", help="Read-only inspection of managed source installs")
    _add_shared_args(inspect_p)

    migrate_p = sub.add_parser("migrate", help="Migrate a source install to the running bundled Desktop app")
    _add_shared_args(migrate_p)
    migrate_p.add_argument("--keep-checkout", action="store_true", help="Switch gateway & CLI only; keep checkout folder")
    # Both Desktop paths recheck eligibility; only the warning can authorize a downgrade.
    desktop = migrate_p.add_mutually_exclusive_group()
    desktop.add_argument("--require-compatible", action="store_true", help=argparse.SUPPRESS)
    desktop.add_argument("--confirmed-downgrade", action="store_true", help=argparse.SUPPRESS)
    migrate_p.add_argument("--force-stop", action="store_true", help="Stop a source gateway even with active turns")
    migrate_p.add_argument(
        "--no-reregister-service",
        action="store_true",
        help="Do not re-register gateway service against the bundled runtime",
    )
    migrate_p.add_argument(
        "--repair-dangling-shims",
        action="store_true",
        help=argparse.SUPPRESS,  # internal: retry stale source CLI launchers only (needs --yes --keep-checkout)
    )
    migrate_p.add_argument("-y", "--yes", action="store_true", help="Non-interactive confirmation")
    migrate_p.add_argument("--dry-run", action="store_true", help="Inspect without changing anything")

    args = parser.parse_args(argv)
    return cleanup_source_install_cli(args)


if __name__ == "__main__":
    sys.exit(main())

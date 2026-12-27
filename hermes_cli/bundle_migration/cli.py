"""CLI preview, interactive confirmation, and argument dispatch for bundle migration."""

from __future__ import annotations

import json
from pathlib import Path
import sys

from hermes_cli.bundle_migration.cleanup import migrate_from_source
from hermes_cli.bundle_migration.inspect import inspect_source_install
from hermes_cli.bundle_migration.models import MigrationResult, SourceInstallInspection
from hermes_cli.bundle_migration.state_compat import exit_code_for_result


def _print_dry_run_preview(inspection: SourceInstallInspection, *, keep_checkout: bool, as_json: bool) -> None:
    if as_json:
        payload = {"dry_run": True, "would_delete_checkout": bool(inspection.can_delete_checkout and not keep_checkout)}
        payload.update(inspection.to_dict())
        print(json.dumps(payload))
        return
    if not inspection.found and not inspection.dangling_shims and not inspection.services:
        print("[dry-run] No source install or dangling source artifacts found.")
        return
    print("[dry-run] Planned bundle-safe source migration (no files modified):")
    if inspection.source_root:
        action = "DELETE" if (inspection.can_delete_checkout and not keep_checkout) else "KEEP"
        print(f"  Source checkout: {inspection.source_root} ({action})")
    if inspection.services:
        print(f"  Services to replace: {', '.join(s.identifier for s in inspection.services)}")
    shims = (*inspection.cli_shims, *inspection.dangling_shims)
    if shims:
        print(f"  CLI shims to remove: {', '.join(shims)}")
    if inspection.downgrade_risk.warning:
        print(f"  Warning: {inspection.downgrade_risk.warning}")
    print(f"  User data preserved: {inspection.hermes_home}")


def _confirm_cli_migration(
    inspection: SourceInstallInspection,
    *,
    keep_checkout: bool,
    as_json: bool,
) -> bool:
    """Require explicit interactive ``yes`` confirmation unless ``--yes`` was supplied."""
    if as_json or not sys.stdin.isatty():
        err = "Confirmation required: pass --yes to run source migration non-interactively."
        if as_json:
            print(
                json.dumps(
                    MigrationResult(
                        ok=False,
                        status="refused",
                        source_root=inspection.source_root,
                        deleted_checkout=False,
                        error=err,
                    ).to_dict()
                )
            )
        else:
            print(err, file=sys.stderr)
        return False

    if inspection.source_root:
        will_delete = inspection.can_delete_checkout and not keep_checkout
        verb = "DELETE" if will_delete else "keep"
        print(f"Target source checkout: {inspection.source_root} (will {verb})")
    if inspection.services:
        print(f"Source services to replace: {', '.join(s.identifier for s in inspection.services)}")
    if inspection.downgrade_risk.warning:
        print(f"WARNING: {inspection.downgrade_risk.warning}")
    print(f"User data ({inspection.hermes_home}) will NOT be touched.")
    try:
        reply = input("Type 'yes' to continue: ")
    except (EOFError, KeyboardInterrupt):
        print("\nCancelled.", file=sys.stderr)
        return False
    if reply.strip().lower() != "yes":
        print("Cancelled.", file=sys.stderr)
        return False
    return True


def _repair_dangling_shims_cli(args, *, explicit_src: Path | None, keep_checkout: bool, as_json: bool) -> int:
    """Run ONLY the stale-launcher retry; refuse any combination that could reach the full migration."""
    problems = []
    if not getattr(args, "yes", False):
        problems.append("--yes")
    if not keep_checkout:
        problems.append("--keep-checkout")
    if explicit_src is not None:
        problems.append("no explicit source checkout")
    if getattr(args, "force_stop", False):
        problems.append("no --force-stop")
    if getattr(args, "dry_run", False):
        problems.append("no --dry-run")
    if problems:
        result = MigrationResult(
            ok=False,
            status="refused",
            source_root=None,
            deleted_checkout=False,
            error="--repair-dangling-shims requires " + ", ".join(problems) + "; nothing was changed.",
        )
        print(json.dumps(result.to_dict()) if as_json else f"Error: {result.error}", file=sys.stdout if as_json else sys.stderr)
        return 2
    from hermes_cli.bundle_migration.shim_repair import repair_dangling_source_shims

    result = repair_dangling_source_shims()
    if as_json:
        print(json.dumps(result.to_dict()))
    elif result.ok:
        print(f"Stale CLI launcher repair complete ({result.status}).")
    else:
        print(f"Stale CLI launcher repair did not complete: {result.error or ''}", file=sys.stderr)
    return exit_code_for_result(result)


def cleanup_source_install_cli(args) -> int:
    """Handler shared by ``hermes uninstall --migrate-from-source`` and ``python -m hermes_cli.bundle_migration``."""
    as_json = bool(getattr(args, "json", False))
    running_app = Path(args.running_app_path) if getattr(args, "running_app_path", None) else None
    raw_migrate = getattr(args, "migrate_from_source", None)
    raw_source_root = getattr(args, "source_root", None)
    raw_explicit = raw_migrate if raw_migrate is not None else raw_source_root
    if raw_explicit is not None and not str(raw_explicit).strip():
        err = "Explicit source checkout path cannot be empty."
        if as_json:
            print(
                json.dumps(
                    MigrationResult(
                        ok=False,
                        status="refused",
                        source_root="",
                        deleted_checkout=False,
                        error=err,
                    ).to_dict()
                )
            )
        else:
            print(f"Error: {err}", file=sys.stderr)
        return 2
    explicit_src = Path(raw_explicit) if raw_explicit is not None else None
    commit_date_raw = getattr(args, "bundle_commit_date", None)
    commit_date = int(commit_date_raw) if commit_date_raw is not None else None
    keep_checkout = bool(getattr(args, "keep_checkout", False))

    bundle_version = getattr(args, "bundle_version", None)
    bundle_commit = getattr(args, "bundle_commit", None)

    def _run_inspect() -> SourceInstallInspection:
        return inspect_source_install(
            explicit_source_root=explicit_src,
            running_app_path=running_app,
            bundle_version=bundle_version,
            bundle_commit=bundle_commit,
            bundle_commit_date=commit_date,
        )

    if getattr(args, "repair_dangling_shims", False):
        return _repair_dangling_shims_cli(args, explicit_src=explicit_src, keep_checkout=keep_checkout, as_json=as_json)

    if getattr(args, "inspect_source_migration", False) or getattr(args, "command", None) == "inspect":
        inspection = _run_inspect()
        print(json.dumps(inspection.to_dict()) if as_json else json.dumps(inspection.to_dict(), indent=2))
        return 0

    if getattr(args, "dry_run", False):
        inspection = _run_inspect()
        _print_dry_run_preview(inspection, keep_checkout=keep_checkout, as_json=as_json)
        return 0

    if not getattr(args, "yes", False):
        inspection = _run_inspect()
        if not inspection.found and explicit_src is None and not inspection.dangling_shims and not inspection.services:
            res = MigrationResult(ok=True, status="nothing_to_migrate", source_root=None, deleted_checkout=False)
            print(json.dumps(res.to_dict()) if as_json else "Nothing to migrate.")
            return 0
        if not _confirm_cli_migration(inspection, keep_checkout=keep_checkout, as_json=as_json):
            return 1

    result = migrate_from_source(
        source_root=explicit_src,
        delete_checkout=not keep_checkout,
        require_compatible=bool(getattr(args, "require_compatible", False)),
        confirmed_downgrade=bool(getattr(args, "confirmed_downgrade", False)),
        force_stop=bool(getattr(args, "force_stop", False)),
        re_register_service=not bool(getattr(args, "no_reregister_service", False)),
        running_app_path=running_app,
        bundle_version=bundle_version,
        bundle_commit=bundle_commit,
        bundle_commit_date=commit_date,
    )
    if as_json:
        print(json.dumps(result.to_dict()))
    else:
        if result.ok:
            print(f"Source migration complete ({result.status}).")
        else:
            print(f"Source migration did not complete ({result.status}): {result.error or ''}", file=sys.stderr)
    return exit_code_for_result(result)

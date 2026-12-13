"""User-facing warnings for config defaults that changed after a migration."""

from typing import Any


def warn_default_drift(
    config: dict[str, Any], previous_version: int, results: dict[str, Any], quiet: bool
) -> None:
    """Record and optionally display changed defaults without modifying user config."""
    from hermes_cli.config_migrations import collect_default_drift

    for drift in collect_default_drift(config, previous_version):
        msg = (
            f"  ⚠ {drift['key']} = {drift['value']} (user-set)\n"
            f"    Upstream default changed: {drift['change']}.\n"
            "    Your value may now behave differently than when you set it."
        )
        results["warnings"].append(msg.strip())
        if not quiet:
            print("\n⚠️  Config default changed since your last version:")
            print(msg)
            print("   Keep it if intentional; see docs for the new default.")

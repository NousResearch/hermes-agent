"""``hermes plugins`` subcommand parser."""

from __future__ import annotations

from typing import Callable

from hermes_cli.subcommands._shared import add_json_flag


def build_plugins_parser(subparsers, *, cmd_plugins: Callable) -> None:
    """Attach the ``plugins`` subcommand to ``subparsers``."""
    plugins_parser = subparsers.add_parser(
        "plugins", help="Manage and validate plugins",
        description="Install, update, remove, list, or validate native Hermes plugins "
            "and portable Agent Plugins v1 packages. Portable packages install disabled.")
    plugins_subparsers = plugins_parser.add_subparsers(dest="plugins_action")

    plugins_install = plugins_subparsers.add_parser(
        "install", help="Install a plugin from the curated catalog, a Git URL, or owner/repo")
    plugins_install.add_argument(
        "identifier",
        help="Bare plugin catalog entry name (see `hermes plugins search`), Git URL, or owner/repo "
            "shorthand (e.g. anpicasso/hermes-plugin-chrome-profiles)")
    plugins_install.add_argument(
        "--force", "-f", action="store_true",
        help="Reinstall over an existing plugin (from the same source, your untracked files are kept)")
    plugins_install.add_argument(
        "--ref", metavar="COMMIT_SHA",
        help="Install exactly one immutable 40-character Git commit SHA")
    plugins_install.add_argument(
        "--allow-removed", action="store_true",
        help="DANGEROUS: bypass the catalog removed-plugin blocklist check")
    _install_deps_group = plugins_install.add_mutually_exclusive_group()
    _install_deps_group.add_argument(
        "--no-deps", action="store_true",
        help="Download without dependency consent and leave disabled; cannot replace an active plugin")
    _install_deps_group.add_argument(
        "--yes-deps", action="store_true",
        help="Answer the Python dependency consent question yourself, so non-interactive installs "
             "(SSH automation, CI, Docker entrypoints) finish in one run instead of being refused")
    _install_enable_group = plugins_install.add_mutually_exclusive_group()
    _install_enable_group.add_argument(
        "--enable", action="store_true",
        help="Auto-enable the plugin after install (skip confirmation prompt)")
    _install_enable_group.add_argument(
        "--no-enable", action="store_true",
        help="Install disabled (skip confirmation prompt); enable later with `hermes plugins enable <name>`",
    )

    plugins_search = plugins_subparsers.add_parser(
        "search", help="Search the curated Hermes plugin catalog")
    plugins_search.add_argument(
        "term", nargs="?", default="",
        help="Query matched against entry names, descriptions and declared tools (omit to list the whole catalog)")
    add_json_flag(plugins_search, "Print machine-readable JSON")

    plugins_subparsers.add_parser("browse", help="List every curated plugin catalog entry")

    manifest = plugins_subparsers.add_parser(
        "manifest", help="Update capability lists from a trusted local SDK package (imports Python code)")
    manifest.add_argument("path", help="Directory containing plugin.yaml and __init__.py")
    manifest.add_argument("--check", action="store_true", help="Fail on drift without updating the manifest")

    plugins_validate = plugins_subparsers.add_parser(
        "validate", help="Validate a plugin directory for catalog admission (CI gate)")
    plugins_validate.add_argument("path", help="Path to the plugin directory")
    plugins_validate.add_argument(
        "--install-deps", action="store_true",
        help="Install the plugin's declared Python dependencies (pyproject/python_dependencies) into this "
             "venv before the capability probe, exactly as `plugins install` would — the catalog CI gate")
    plugins_validate.add_argument(
        "--catalog-entry", metavar="ENTRY_YAML",
        help="The plugin-catalog entry being admitted: its maintainer-reviewed scanner findings "
             "(reviewed_scan_findings) apply when the directory is checked out at the entry's sha")
    plugins_validate.add_argument("--require-sdk", action="store_true",
                                  help="Require SDK declarations, SDK-only Hermes imports and matching capability lists")
    add_json_flag(plugins_validate, "Print machine-readable JSON (for CI)")

    plugins_update = plugins_subparsers.add_parser(
        "update", help="Update an installed plugin, or with no name every plugin that has an update")
    plugins_update.add_argument(
        "name", nargs="?", help="Plugin name to update (default: list every plugin with an update and offer them all)")
    plugins_update.add_argument(
        "--yes", "-y", action="store_true",
        help="With no name: update everything listed without the confirmation question (required without a terminal)")
    plugins_update.add_argument(
        "--force", "-f", action="store_true",
        help="Apply the update even when the security scan returns a caution verdict (a dangerous verdict "
             "still blocks). Without it, a terminal asks first")

    plugins_auto = plugins_subparsers.add_parser(
        "auto-update", aliases=["autoupdate"],
        help="Show or set unattended plugin updates (plugins.auto_apply)",
        description=(
            "With auto-update on, the gateway's update check (every plugins.auto_update_check_hours) "
            "applies the catalog and tracked Git updates `hermes plugins update` would apply, through the "
            "same security scan. Updated code loads in new sessions; a widened catalog pin or new "
            "capabilities are never accepted unattended. On by default; `off` turns it off."))
    plugins_auto.add_argument("state", nargs="?", choices=["on", "off"], help="Omit to show the current setting")

    plugins_adopt = plugins_subparsers.add_parser(
        "adopt",
        help="Adopt a self-cloned plugin dir into provenance tracking",
        description=(
            "For plugin dirs you cloned yourself (no install record): read "
            "the git origin URL, write the provenance row, and become a "
            "tracked git install (check-updates + update)."
        ),
    )
    plugins_adopt.add_argument("name", help="Self-cloned plugin directory name")

    plugins_receipts = plugins_subparsers.add_parser(
        "receipts",
        help="Export or restore portable plugin install receipts (identity only)",
        description=(
            "Export the name, origin, revision and desired scope of each tracked Git install, or "
            "reconcile such a file with this machine: same-origin installs are left as they are, a "
            "different origin for the same name is refused, and missing plugins install only with "
            "--apply through the normal install prompts. Secrets, settings and grants never travel."))
    receipts_sub = plugins_receipts.add_subparsers(dest="receipts_action", required=True)
    receipts_export = receipts_sub.add_parser("export", help="Write receipts for this machine's plugins")
    receipts_export.add_argument("-o", "--output", help="File to write (default: stdout)")
    receipts_restore = receipts_sub.add_parser("restore", help="Reconcile a receipts file with this machine")
    receipts_restore.add_argument("file", help="Receipts JSON from `hermes plugins receipts export`")
    receipts_restore.add_argument("--apply", action="store_true",
                                  help="Install the missing plugins (default: show the plan only)")

    plugins_trust = plugins_subparsers.add_parser(
        "trust-update-url",
        help="Confirm a changed plugin update_url into the saved tag",
        description=(
            "The ONLY path that moves a saved update_url tag. When a "
            "plugin's manifest changed its update_url (needs-fixing "
            "mismatch), running this trusts the new url after review. "
            "Never triggered automatically."
        ),
    )
    plugins_trust.add_argument("name", help="Plugin name")

    plugins_check = plugins_subparsers.add_parser(
        "check-updates",
        aliases=["check"],
        help="Check whether installed plugins have updates (read-only)",
        description=(
            "Standard, read-only update check for every installed plugin: "
            "saved-tag update_url feeds (with mismatch protection), git "
            "ls-remote for git installs, and a stateless PyPI probe for "
            "pip entry-point plugins. NEVER mutates anything — apply with "
            "`hermes plugins update <name>`."
        ),
    )
    plugins_check.add_argument(
        "--json",
        action="store_true",
        help="Print machine-readable JSON (the receipt-section shape)",
    )

    plugins_remove = plugins_subparsers.add_parser(
        "remove", aliases=["rm", "uninstall"], help="Remove an installed plugin")
    plugins_remove.add_argument("name", help="Plugin directory name to remove")
    plugins_remove.add_argument(
        "--force", "-f", action="store_true", help="Remove it even while it is running a profile elsewhere")

    plugins_list = plugins_subparsers.add_parser(
        "list", aliases=["ls"], help="List installed plugins")
    plugins_list.add_argument("--enabled", action="store_true", help="Show only enabled plugins")
    plugins_list.add_argument(
        "--user", action="store_true",
        help="Show only user-installed plugins (including git plugins)")
    plugins_list.add_argument("--no-bundled", action="store_true", help="Hide bundled plugins")
    plugins_list.add_argument(
        "--plain", action="store_true",
        help="Print compact plain-text output instead of a Rich table")
    add_json_flag(plugins_list, "Print machine-readable JSON")

    plugins_enable = plugins_subparsers.add_parser("enable", help="Enable a disabled plugin")
    plugins_enable.add_argument("name", help="Plugin name to enable")
    _enable_override_group = plugins_enable.add_mutually_exclusive_group()
    _enable_override_group.add_argument(
        "--allow-tool-override", action="store_true",
        help="Grant this plugin permission to replace built-in tools "
        "(e.g. shell_exec, write_file). Skips the confirmation prompt.")
    _enable_override_group.add_argument(
        "--no-allow-tool-override", action="store_true",
        help="Enable without granting built-in tool override (skip prompt).")

    plugins_disable = plugins_subparsers.add_parser(
        "disable", help="Disable a plugin without removing it")
    plugins_disable.add_argument("name", help="Plugin name to disable")
    plugins_disable.add_argument(
        "--force", "-f", action="store_true", help="Disable it even while it is running a profile elsewhere")

    plugins_capabilities = plugins_subparsers.add_parser(
        "capabilities", help="Show declared vs granted capabilities per plugin",
        description="Show each plugin's declared capabilities (from plugin.yaml) "
            "against what the user has granted. Capabilities are a consent "
            "and audit layer over host API surfaces — NOT a sandbox.")
    plugins_capabilities.add_argument(
        "name", nargs="?", default=None,
        help="Plugin id to inspect (omit to list all plugins with capabilities)")

    plugins_idle = plugins_subparsers.add_parser(
        "idle-tasks", help="List plugin idle tasks (ctx.register_idle_task) or pause/resume one",
        description="Show each plugin idle task's last run, status and next due time in this profile.")
    plugins_idle.add_argument("name", nargs="?", default=None, help="Plugin id (required with --pause/--resume)")
    _idle_toggle = plugins_idle.add_mutually_exclusive_group()
    _idle_toggle.add_argument("--pause", metavar="TASK", help="Stop running TASK until resumed")
    _idle_toggle.add_argument("--resume", metavar="TASK", help="Resume a paused TASK")

    plugins_doctor = plugins_subparsers.add_parser(
        "doctor", help="Validate a plugin with the real runtime contracts")
    plugins_doctor.add_argument(
        "target", nargs="?", default=".",
        help="Plugin path or installed plugin id (default: current directory)")
    plugins_doctor.add_argument(
        "--ci", action="store_true", help="Exit non-zero when validation reports an error")

    plugins_pack = plugins_subparsers.add_parser(
        "pack", help="Declarative, shareable plugin sets (hermes-pack.yaml)",
        description="Install, export, or inspect plugin packs — a single YAML file "
            "pinning a set of plugins to exact commit SHAs, with optional "
            "non-secret config seeds. Installing a pack fans out to ordinary "
            "pinned installs; capability consent stays per-plugin.")
    pack_subparsers = plugins_pack.add_subparsers(dest="pack_action")

    pack_install = pack_subparsers.add_parser(
        "install", help="Review and install a pack from a file path or https URL")
    pack_install.add_argument("source", help="Path to a hermes-pack.yaml file, or an https:// URL")
    pack_install.add_argument(
        "--force", "-f", action="store_true", help="Reinstall plugins that already exist")

    pack_export = pack_subparsers.add_parser(
        "export", help="Emit a pack YAML for the current install on stdout")
    pack_export.add_argument(
        "--enabled-only", action="store_true",
        help="Only include plugins currently in plugins.enabled")
    pack_export.add_argument(
        "--name", default="my-hermes-pack", help="Pack name to embed in the exported YAML")

    pack_show = pack_subparsers.add_parser(
        "show", help="Dry-run: parse and display a pack without installing")
    pack_show.add_argument("source", help="Path to a hermes-pack.yaml file, or an https:// URL")

    plugins_show = plugins_subparsers.add_parser(
        "show", aliases=["info"], help="Show details for a single plugin (including emits/listens)")
    plugins_show.add_argument("name", help="Plugin name or key to show")

    plugins_config = plugins_subparsers.add_parser(
        "config", aliases=["configure", "settings"], help="View and edit a plugin's settings",
        description="Interactive editor for the settings a plugin declares in its manifest "
            "(config_schema and requires_env). Without a terminal, prints them instead.")
    plugins_config.add_argument("name", help="Plugin name or key to configure")

    plugins_parser.set_defaults(func=cmd_plugins)

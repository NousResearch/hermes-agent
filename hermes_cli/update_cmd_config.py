"""Post-``hermes update`` config-schema migration for the active profile and every sibling.
Names are re-imported by ``update_cmd`` (``hermes_cli.update_cmd.<name>`` resolves/monkeypatches);
origin helpers are imported lazily."""

import logging
import sys
from pathlib import Path

from hermes_cli.update_cmd_common import _best_effort

# Log-record parity with the origin module.
logger = logging.getLogger("hermes_cli.update_cmd")


def _reload_config_modules() -> None:
    """Historical updater hook; migration now belongs to fresh completion Python."""
    from hermes_cli._old_updater import stop_for_relaunch
    stop_for_relaunch(incomplete=True)


def _run_config_check_fresh() -> tuple:
    from hermes_cli._old_updater import stop_for_relaunch
    stop_for_relaunch(incomplete=True)


def _run_migrate_config_fresh(*, interactive: bool = False, quiet: bool = False) -> dict:
    from hermes_cli._old_updater import stop_for_relaunch
    stop_for_relaunch(incomplete=True)


def _migrate_sibling_profile_configs(notes: dict[str, list[str]] | None = None,
                                     stopped: dict[str, int] | None = None) -> list[tuple[str, int, int]]:
    """Migrate every SIBLING profile's config.yaml (the shared checkout serves all profiles). Per
    sibling (active skipped): scope via the context-local HERMES_HOME override (never ``os.environ``)
    and run the NON-INTERACTIVE quiet migration — prompt-requiring settings wait for that profile's
    own session. Returns ``[(name, from_version, to_version), ...]``; never raises. *notes* receives
    each migrated sibling's display lines for what quiet mode muted (a reset/removed setting, a
    warning), as the active profile's quiet path re-prints them; *stopped* receives
    ``{name: failed_step}`` for each sibling whose ladder stopped. The tuple shape stays for old updaters.

    91277 Phase 2 (fleet-wide config migration; #20438/#54926/#79048): the shared checkout serves every
    profile, but ``hermes update`` historically migrated only the active profile's config — siblings drifted
    versions until their gateway hit a config the new code couldn't read.

    Enumeration matches pre-update snapshots (#66140): default lives at
    ``_get_default_hermes_home()``, not under ``profiles/``, so a named-profile
    ``hermes update`` still migrates it.
    """
    from hermes_cli.config import check_config_version, get_missing_config_fields, migrate_config
    from hermes_cli.config_migrations import migration_due
    migrated: list[tuple[str, int, int]] = []
    with _best_effort('Sibling profile enumeration failed: %s'):
        from hermes_constants import (
            get_process_hermes_home, reset_hermes_home_override, set_hermes_home_override)
        from hermes_cli.backup import _sibling_profile_homes
        active_home = Path(get_process_hermes_home())
        for name, profile_home in _sibling_profile_homes(active_home):
            if not (profile_home / "config.yaml").is_file():  # config-reader: ok — profile directory discovery marker
                continue  # profile never configured — nothing to migrate
            token = set_hermes_home_override(profile_home)
            try:
                current_ver, latest_ver = check_config_version(raise_on_parse_error=True)
                if not migration_due(current_ver, latest_ver):
                    continue
                results = migrate_config(interactive=False, quiet=True)
                if stopped is not None and results.get("failed_step") is not None:
                    stopped[name] = results["failed_step"]
                after_ver, _ = check_config_version(raise_on_parse_error=True)
                if after_ver > current_ver or (current_ver == latest_ver and results.get("failed_step") is None):
                    migrated.append((name, current_ver, after_ver))
                    if notes is not None:
                        # config_added also lists the new default keys; those are not changes.
                        new_keys = {field["key"] for field in get_missing_config_fields()}
                        notes[name] = [f"ℹ {note}" for note in results["config_added"] if note not in new_keys]
                        notes[name] += [f"⚠️  {warning}" for warning in results["warnings"]]
            except Exception as exc:
                logger.debug("Config migration for profile %s failed: %s", name, exc)
                print(f"  ⚠️  Profile '{name}': config migration failed: {exc}")
                print(f"     Run 'hermes -p {name} config migrate' to retry.")
            finally:
                reset_hermes_home_override(token)
    return migrated


def _restore_snapshot_safety_nets(pre_update_snapshot_id) -> None:
    """Post-migration safety nets (never break an otherwise-good update): restore cron jobs
    emptied by migrations/the desktop scheduler and protected model settings (model.provider /
    model.default / moa:) rewritten by Desktop repair cycles — for the active profile (from
    *pre_update_snapshot_id*) and every sibling profile (against ITS OWN snapshot)."""
    def _cron_line(r):
        return (
            f"cron/jobs.json lost jobs during this update — restored {r['job_count']} job(s) "
            f"from pre-update snapshot {r['snapshot_id']}.")

    def _prompt_line(r):
        return (
            f"cron/jobs.json had agent-job prompt(s) replaced by the job name during this "
            f"update — restored {r['prompts']} prompt(s) from pre-update snapshot "
            f"{r['snapshot_id']}.")

    def _cfg_line(r):
        return (
            f"config.yaml user model settings were rewritten during this update — restored "
            f"{', '.join(r['keys'])} from pre-update snapshot {r['snapshot_id']}.")

    with _best_effort("Cron jobs auto-restore check failed: %s"):
        # Safety net: config-version migrations have been observed to leave cron/jobs.json valid-but-empty,
        # silently dropping every scheduled job (issue #34600). The desktop scheduler can also overwrite
        # with its own small set, causing partial loss (issue #52144). If the live file now has fewer jobs
        # than the pre-update snapshot, restore it and warn loudly.
        from hermes_cli.backup import restore_cron_jobs_if_emptied
        cron_restore = restore_cron_jobs_if_emptied(pre_update_snapshot_id)
        if cron_restore:
            print()
            print(f"  ⚠️  {_cron_line(cron_restore)}")
    with _best_effort("Cron prompt-field auto-restore check failed: %s"):
        # Safety net: a writer in the update's mutation window replaced agent-job prompts
        # with the job NAME while the count stayed identical, so the count-based net above
        # passed it undetected (issue #82990). Restore only the degraded prompt fields.
        from hermes_cli.backup_cron_prompts import restore_cron_prompt_fields_if_degraded
        prompt_restore = restore_cron_prompt_fields_if_degraded(pre_update_snapshot_id)
        if prompt_restore:
            print()
            print(f"  ⚠️  {_prompt_line(prompt_restore)}")
    with _best_effort("Config model-settings auto-restore check failed: %s"):
        from hermes_cli.backup import restore_config_model_settings_if_rewritten
        cfg_restore = restore_config_model_settings_if_rewritten(pre_update_snapshot_id)
        if cfg_restore:
            print()
            print(f"  ⚠️  {_cfg_line(cfg_restore)}")
    with _best_effort('Sibling cron auto-restore check failed: %s'):
        from hermes_cli.backup import restore_cron_jobs_all_profiles
        for _restored in restore_cron_jobs_all_profiles(_LAST_SIBLING_SNAPSHOTS):
            print()
            print(f"  ⚠️  Profile '{_restored['profile']}': {_cron_line(_restored)}")
    with _best_effort('Sibling cron prompt-field auto-restore check failed: %s'):
        from hermes_cli.backup_cron_prompts import restore_cron_prompt_fields_all_profiles
        for _prompt_restored in restore_cron_prompt_fields_all_profiles(_LAST_SIBLING_SNAPSHOTS):
            print()
            print(f"  ⚠️  Profile '{_prompt_restored['profile']}': {_prompt_line(_prompt_restored)}")
    with _best_effort('Sibling config auto-restore check failed: %s'):
        from hermes_cli.backup import restore_config_model_settings_all_profiles
        for _cfg_restored in restore_config_model_settings_all_profiles(_LAST_SIBLING_SNAPSHOTS):
            print()
            print(f"  ⚠️  Profile '{_cfg_restored['profile']}': {_cfg_line(_cfg_restored)}")


def _ask_configure_new_options(*, assume_yes: bool, gateway_mode: bool) -> str:
    """The yes/no answer for "configure new options now?": "y" under --yes, the messenger's reply in
    gateway mode, "auto" (safe migrations only) when non-interactive, else ``input()``."""
    from hermes_cli.update_cmd import _gateway_prompt
    if assume_yes:
        print("  ℹ --yes: auto-applying config migration (skipping API-key prompts).")
        return "y"
    if gateway_mode:
        return _gateway_prompt("Would you like to configure new options now? [Y/n]", "n").strip().lower()
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        print("  ℹ Non-interactive session — applying safe config migrations.")
        return "auto"
    try:
        return input("Would you like to configure them now? [Y/n]: ").strip().lower()
    except EOFError:
        return "n"
    except UnicodeDecodeError:
        # Non-UTF-8 locales / embedded terminals can make input() raise this.
        print(
            "  ⚠ Could not read input (encoding issue). Skipping. "
            "Run 'hermes config migrate' manually to configure.")
        return "n"


def _check_and_apply_config_migration(
    *, assume_yes: bool = False, gateway_mode: bool = False, pre_update_snapshot_id: str | None = None
) -> None:
    """Check/apply config migrations. Runs on EVERY completion path
    (post-pull, venv-repair, Node-deps repair on ``commit_count == 0``) so an interrupted update
    that already pulled code doesn't strand an old config version.

    See #91360.
    """
    from hermes_cli.update_cmd import _migrate_sibling_profile_configs
    from hermes_cli.config import check_config_version, migrate_config
    from hermes_cli.config_migrations import migration_due
    print()
    print("→ Checking configuration for new options...")
    from hermes_cli.config import get_missing_env_vars, get_missing_config_fields
    # A config-check failure must not break an otherwise-successful update.
    try:
        from hermes_cli.config import get_missing_env_vars, get_missing_config_fields
        # Log, point at the manual command, and return. See #91360.
        missing_env = get_missing_env_vars(required_only=True)
        missing_config = get_missing_config_fields()
        current_ver, latest_ver = check_config_version(raise_on_parse_error=True)
    except Exception as exc:
        logger.debug("Config check during update failed: %s", exc)
        print("  ⚠️  Could not check config version.")
        print("     Run 'hermes config migrate' to check manually.")
        return

    # Why this update still owes migration steps (the active profile's stop or failed write, each
    # sibling's stop); one RuntimeError names them all after the safety nets below run.
    owed: list[str] = []
    owed_cause: Exception | None = None
    sibling_stopped: dict[str, int] = {}
    has_new_options = bool(missing_env or missing_config)
    # A current stamp can still owe a STAMP_INDEPENDENT_STEPS step (#150362): applied like a bump.
    due = migration_due(current_ver, latest_ver)
    version_bump_only = not has_new_options and due
    needs_migration = has_new_options or due

    if version_bump_only:
        # Only the format version changed (defaults merge transparently); prompting
        # would look like a no-op on yes — apply silently and say what happened.
        print()
        print(f"  ℹ Updating config format (v{current_ver} → v{latest_ver})…" if current_ver < latest_ver
              else f"  ℹ Applying config steps this v{current_ver} file never received…")
        try:
            _mig_results = migrate_config(interactive=False, quiet=True)
            if _mig_results.get("failed_step") is None:
                print("  ✓ Config format updated (no new settings to configure)")
            else:
                owed.append(f"stopped at v{_mig_results['failed_step']}")
            # quiet=True also mutes steps that RESET/REMOVE a setting; re-surface them so an
            # unattended update never silently changes config (config_added holds only mutations here).
            # In this branch missing_config is empty, so config_added can only contain migration-step
            # mutations, not missing-key listings. See #81946, #86656.
            for _note in _mig_results.get("config_added") or []:
                print(f"  ℹ {_note}")
            for _warn in _mig_results.get("warnings") or []:
                print(f"  ⚠️  {_warn}")
        except Exception as _mig_err:
            print(f"  ⚠️  Config format update failed: {_mig_err}")
            print("     Run 'hermes config migrate' to retry.")
            # Not a silent success: owed, so the caller's guard records ``config_migration``.
            owed.append(f"format v{current_ver} → v{latest_ver} was not written: {_mig_err}")
            owed_cause = _mig_err
    elif needs_migration:
        print()
        # Show WHAT changed, not just a count, for an informed yes/no.
        if missing_env:
            print(f"  ⚠️  {len(missing_env)} new required setting(s) need configuration")
            _print_items(missing_env, "New settings", "name")
        if missing_config:
            print(f"  ℹ️  {len(missing_config)} new config option(s) available")
            _print_items(missing_config, "New options", "key")

        print()
        response = _ask_configure_new_options(assume_yes=assume_yes, gateway_mode=gateway_mode)
        if response in {"", "y", "yes", "auto"}:
            print()
            # Gateway/--yes/non-interactive can't prompt for API keys; still run the
            # non-interactive pass so defaults and version bumps land before the gateway restarts.
            unattended = gateway_mode or assume_yes or response == "auto"
            results = migrate_config(interactive=not unattended, quiet=False)
            if results.get("failed_step") is not None:
                owed.append(f"stopped at v{results['failed_step']}")
            elif results["env_added"] or results["config_added"]:
                print()
                print("✓ Configuration updated!")
            if unattended and missing_env:
                print("  ℹ API keys require manual entry: hermes config migrate")
        else:
            print()
            print("Skipped. Run 'hermes config migrate' later to configure.")
    else:
        print("  ✓ Configuration is up to date")

    # The migration above touched only the active profile; run the same NON-INTERACTIVE
    # migration per sibling home via the context-local HERMES_HOME override (never os.environ).
    with _best_effort('Sibling config migration failed: %s'):
        sibling_notes: dict[str, list[str]] = {}
        for _name, _from_ver, _to_ver in _migrate_sibling_profile_configs(sibling_notes, sibling_stopped):
            if _name in sibling_stopped:  # advanced, then stopped: not an update to report as done
                print(f"  ⚠️  Profile '{_name}': config migration stopped at v{sibling_stopped[_name]}"
                      f" (v{_from_ver} → v{_to_ver} applied)")
            else:
                print(f"  ✓ Profile '{_name}': config format updated (v{_from_ver} → v{_to_ver})")
            for _note in sibling_notes.get(_name, ()):
                print(f"      {_note}")

    _restore_snapshot_safety_nets(pre_update_snapshot_id)
    owed += [f"profile '{name}' stopped at v{step}" for name, step in sibling_stopped.items()]
    if owed:
        # Raised only after the independent sibling sweep and snapshot recovery, so the update
        # receipt records a ``config_migration`` follow-up naming every reason.
        raise RuntimeError(f"config migration {'; '.join(owed)}; "
                           "run `hermes config migrate` to retry the remaining steps") from owed_cause


# {profile: snapshot_id} from this run's pre-update backup, consumed by the per-profile
# safety nets. Module-level because snapshot and restore run far apart in _cmd_update_impl.
_LAST_SIBLING_SNAPSHOTS: dict = {}


def _print_items(items, label, key, fallback_key=None):
    if not items:
        return
    print(f"  {label}:")
    shown = items[:8]
    for it in shown:
        # Defensive: some callers/mocks pass bare name strings.
        if isinstance(it, dict):
            name = it.get(key) or (fallback_key and it.get(fallback_key)) or "?"
            desc = (it.get("description") or "").strip()
        else:
            name, desc = str(it), ""
        print(f"      • {name} — {desc}" if desc else f"      • {name}")
    if len(items) > len(shown):
        print(f"      … and {len(items) - len(shown)} more")

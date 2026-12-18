"""``hermes profile`` command — one handler per action, dispatched by ``PROFILE_ACTIONS``.

Imports from ``hermes_cli.profiles`` stay lazy (inside each handler) so tests can monkeypatch
the module attributes.
"""

from __future__ import annotations

from pathlib import Path
import os
import sys
from typing import NoReturn, Optional
from hermes_cli.profile_env import load_env_file


def _die(msg: str, code: int = 1, *, err: bool = False) -> NoReturn:
    print(msg, file=sys.stderr if err else sys.stdout)
    sys.exit(code)


def _confirm(prompt: str) -> bool:
    """y/N prompt; EOF / Ctrl-C count as "no"."""
    try:
        answer = input(prompt).strip().lower()
    except (EOFError, KeyboardInterrupt):
        answer = ""
    return answer in {"y", "yes"}


def _is_active(p, active: str) -> bool:
    return p.name == active or (active == "default" and p.is_default)


def _env_file_has_key(env_path: Path, key: str) -> bool:
    """True when *key* is assigned in *env_path* (unreadable/mis-encoded file → False, never aborts)."""
    return key in load_env_file(env_path)


def _render_distribution_plan(plan) -> None:
    """Print a human-readable summary of a pending distribution install."""
    from hermes_cli.profile_distribution import MANIFEST_FILENAME
    mf = plan.manifest
    print(f"\nDistribution: {mf.name} v{mf.version}")
    if mf.description:
        print(f"  {mf.description}")
    if mf.author:
        print(f"  Author:   {mf.author}")
    if mf.hermes_requires:
        print(f"  Requires: Hermes {mf.hermes_requires}")
    print(f"  Source:   {plan.provenance}")
    print(f"  Target:   {plan.target_dir}")
    if plan.existing:
        # Updating an existing distribution (dist-owned overwritten, config preserved, user
        # data untouched) vs overwriting a hand-built plain profile (same mechanics, but the
        # user didn't sign up for it).
        if (plan.target_dir / MANIFEST_FILENAME).is_file():
            print("  (profile exists — will overwrite distribution-owned files only)")
        else:
            print(
                "  ⚠ Profile exists but is NOT a distribution.  Installing here will\n"
                "    overwrite its SOUL.md and mcp.json and replace any skill or cron job\n"
                "    of the same name the distribution ships.\n"
                "    Your memories, sessions, auth.json, and .env will be preserved,\n"
                "    but any hand-edits to distribution-owned files will be lost."
            )
    if mf.env_requires:
        print("\n  Env vars:")
        for er in mf.env_requires:
            tag = "required" if er.required else "optional"
            # Shell environment OR the target profile's .env — don't nag about set keys.
            already = os.environ.get(er.name) is not None or (
                plan.target_dir.is_dir() and _env_file_has_key(plan.target_dir / ".env", er.name)
            )
            status = "✓ set" if already else ("needs setting" if er.required else "—")
            line = f"    • {er.name} ({tag}, {status})"
            if er.description:
                line += f" — {er.description}"
            print(line)
    if plan.has_cron:
        print(
            "\n  ⚠ This distribution ships cron jobs.  They will NOT run "
            "automatically — review and enable manually."
        )


def _profile_status(args):
    """Bare ``hermes profile`` — show current profile status."""
    from hermes_constants import display_hermes_home
    from hermes_cli.profiles import format_profile_label, get_active_profile_name, list_profiles
    profile_name = get_active_profile_name()
    dhh = display_hermes_home()
    current = next((p for p in list_profiles() if _is_active(p, profile_name)), None)
    label = format_profile_label(profile_name, current.display_name if current else "")
    print(f"\nActive profile: {label}")
    print(f"Path:           {dhh}")
    if current is not None:
        p = current
        if p.model:
            print(f"Model:          {p.model}" + (f" ({p.provider})" if p.provider else ""))
        print(f"Gateway:        {'running' if p.gateway_running else 'stopped'}")
        print(f"Skills:         {p.skill_count} installed")
        if p.alias_path:
            print(f"Alias:          {p.alias_name or p.name} → hermes -p {p.name}")
    print()


def _profile_list(args):
    from hermes_cli.profiles import format_profile_label, get_active_profile_name, list_profiles
    from hermes_cli.profiles_remove import delete_incomplete_message, unfinished_deletes
    profiles = list_profiles()
    active = get_active_profile_name()
    if not profiles:
        print("No profiles found.")
        return
    print(f"\n {'Profile':<16} {'Model':<28} {'Gateway':<12} {'Alias':<12} {'Distribution'}")
    print(f" {'─' * 15}    {'─' * 27}    {'─' * 11}    {'─' * 11}    {'─' * 20}")
    for p in profiles:
        marker = " ◆" if _is_active(p, active) else "  "
        name = format_profile_label(p.name, p.display_name)
        model = (p.model or "—")[:26]
        gw = "running" if p.gateway_running else "stopped"
        alias = (p.alias_name or p.name) if p.alias_path and not p.is_default else "—"
        dist = f"{p.distribution_name}@{p.distribution_version or '?'}"[:30] if p.distribution_name else "—"
        print(f"{marker}{name:<15} {model:<28} {gw:<12} {alias:<12} {dist}")
    unfinished = unfinished_deletes()
    for canon, _ in unfinished:
        print(f"  {canon:<15} {'—':<28} {'delete incomplete':<12}")
    print()
    for canon, profile_dir in unfinished:
        print(delete_incomplete_message(canon, profile_dir))
    if unfinished:
        print()
    for line in _shared_credential_warnings(profiles):
        print(line)


def _shared_credential_warnings(profiles) -> list:
    """One warning per named profile whose bot credential is byte-identical to the default's
    (typically an old ``--clone`` that copied .env): the collision that parks a multiplexed
    adapter or makes two standalone gateways fight over one bot."""
    from hermes_cli.profile_channels import shared_channel_credentials, shared_credential_warning
    default = next((p for p in profiles if p.is_default), None)
    if default is None:
        return []
    lines = []
    for p in profiles:
        if p.is_default:
            continue
        try:
            shared = shared_channel_credentials(p.path, default.path)
        except Exception:
            continue
        if shared:
            lines.append(shared_credential_warning(p.name, shared))
    return lines + ([""] if lines else [])


def _profile_use(args):
    from hermes_cli.profiles import set_active_profile
    name = args.profile_name
    try:
        set_active_profile(name)
        print("Switched to: default (~/.hermes)" if name == "default" else f"Switched to: {name}")
    except (ValueError, FileNotFoundError) as e:
        _die(f"Error: {e}")


def _print_channel_clone_notice(name: str, made, clone_channels: bool, clone_flag: str) -> None:
    from hermes_cli.profile_channels import format_stripped_notice, shared_credential_warning
    if not clone_channels:
        for line in format_stripped_notice(name, made.channels_left_behind, clone_flag):
            print(line)
        return
    if made.shared_channels:
        print(shared_credential_warning(name, made.shared_channels, made.source_label))


def _print_mirrored(mirrored: dict, launch: str, auth_label: str, *, isolate_hint: bool) -> None:
    """What the new profile took (the bot page's "Share keys & accounts"): keys and model from the launch
    profile, logins from *auth_label* (a clone's source, else the launch profile)."""
    if mirrored.get("env"):
        print(f"Copied API keys from '{launch}' (bot tokens and allowlists left out).")
    if mirrored.get("auth") == "shared":
        hint = " (--isolated-auth copies them)" if isolate_hint else ""
        print(f"Logins and subscriptions are shared with the default profile{hint}.")
    elif mirrored.get("auth"):
        print(f"Copied logins from '{auth_label}' (single-use OAuth logins are not copied).")
    if mirrored.get("model_inherited"):
        print(f"Model inherited from '{launch}'.")


def _refuse_create_args(args, clone_from: Optional[str], cloned: bool) -> None:
    """Flag combinations refused before any create, local or through a gateway."""
    if clone_from is not None and not clone_from.strip():
        # Locally that is the empty-name error; on the wire it would read as "clone the caller".
        _die("Error: profile name cannot be empty")
    if cloned and getattr(args, "no_credentials", False):
        # A clone copies the source's .env/config (and --clone-all its auth.json) by request.
        _die("Error: --no-credentials cannot be combined with --clone / --clone-from / --clone-all "
             "(a clone copies the source's keys); create without cloning instead.", err=True)


def _profile_create(args):
    from hermes_cli.profile_provision import CREATE_REFUSALS, ProfileCreateReceipt, ProfileCreateRequest, provision_profile
    from hermes_cli.profile_provision_gateway import GatewayCreateError, create_through_gateway
    from hermes_cli.profiles import _get_wrapper_dir, _is_wrapper_dir_in_path
    name = args.profile_name
    clone = getattr(args, "clone", False)
    clone_all = getattr(args, "clone_all", False)
    no_alias = getattr(args, "no_alias", False)
    clone_from = getattr(args, "clone_from", None)
    clone_channels = getattr(args, "clone_channels", False)
    sync_imports = getattr(args, "sync_imports", False)
    clone_config = clone or clone_from is not None
    cloned = clone_config or clone_all
    _refuse_create_args(args, clone_from, cloned)
    request = ProfileCreateRequest(
        name=name, clone_from=clone_from, clone_all=clone_all, clone_config=clone_config,
        no_skills=getattr(args, "no_skills", False), description=getattr(args, "description", None),
        clone_channels=clone_channels, sync_imports=sync_imports,
        alias=not no_alias, quiet=False,
        mirror_credentials=not getattr(args, "no_credentials", False),
        share_auth=not getattr(args, "isolated_auth", False))
    try:
        # A gateway serving this terminal makes the profile (one HERMES_TUI_GATEWAY_URL names always
        # does); with none it is made here. Either way the receipt below is read where it was made.
        made = create_through_gateway(request) or ProfileCreateReceipt.of(request, provision_profile(request))
    except (*CREATE_REFUSALS, GatewayCreateError) as e:
        _die(f"Error: {e}")
    print(f"\nProfile '{name}' created at {made.path}")
    source_label = made.source_label
    if cloned:
        if clone_all:
            print(f"Full copy from {source_label} (excluding session history, cron jobs, backups, and snapshots).")
        else:
            print(f"Cloned config, .env, SOUL.md, and skills from {source_label}.")
            if made.cloned_plugins:
                print(f"Cloned installed plugins too: {', '.join(made.cloned_plugins)}.")
            if made.memory_provider:
                print(f"Cloned memory provider config ({made.memory_provider}) too.")
        if sync_imports:
            print(f"Import sources carried over — `hermes -p {name} import-agent --sync` "
                  "keeps pulling the same Claude Code / Codex trees.")
        _print_channel_clone_notice(name, made, clone_channels, "--clone-all" if clone_all else "--clone")
    else:
        # Fresh profiles only: clones already carry the source's (user-curated) skills.
        if made.skills_opted_out:
            print("No bundled skills seeded (--no-skills). Delete .no-bundled-skills in the profile to opt back in.")
        elif made.skills_synced is not None:
            print(f"{made.skills_synced} bundled skills synced.")
        else:
            print(f"⚠ Skills could not be seeded. Run `{name} update` to retry.")
    if not no_alias:
        if made.alias_collision:
            print(f"\n⚠ Cannot create alias '{name}' — {made.alias_collision}")
            print(f"  Choose a custom alias:  hermes profile alias {name} --name <custom>")
            print(f"  Or access via flag:     hermes -p {name} chat")
        elif made.alias_path:
            print(f"Wrapper created: {made.alias_path}")
            if not _is_wrapper_dir_in_path():
                print(f"\n⚠ {_get_wrapper_dir()} is not in your PATH.")
                print("  Add to your shell config (~/.bashrc or ~/.zshrc):")
                print('    export PATH="$HOME/.local/bin:$PATH"')
    _print_mirrored(made.mirrored, made.launch_label, made.source_label,
                    isolate_hint=not getattr(args, "isolated_auth", False) and not getattr(args, "no_credentials", False))
    for warning in made.warnings:
        print(f"⚠ {warning}")
    print("\nNext steps:")
    print(f"  {name} setup              Configure API keys and model")
    print(f"  {name} chat               Start chatting")
    if made.served_now:
        print("  (served now by the running multiplexed gateway — add its bot token and it connects)")
    elif made.served_now is False:
        # The multiplexer did not pick the profile up (older gateway or the signal failed): a restart serves it.
        print("  hermes gateway restart    Serve this profile from the running multiplexed gateway")
    else:
        print(f"  {name} gateway start      Start the messaging gateway")
    if cloned or made.mirrored.get("env"):
        print(f"\n  Edit {made.display_path}/.env for different API keys")
        print(f"  Edit {made.display_path}/SOUL.md for different personality")
    else:
        print(f"\n  ⚠ This profile has no API keys yet. Run '{name} setup' first,")
        print("    or it will inherit keys from your shell environment.")
        print(f"  Edit {made.display_path}/SOUL.md to customize personality")
    print()


def _profile_delete(args):
    from hermes_cli.profiles import delete_profile
    try:
        delete_profile(args.profile_name, yes=getattr(args, "yes", False))
    except (ValueError, FileNotFoundError, RuntimeError) as e:
        _die(f"Error: {e}")


def _describe_target_dir(name: str) -> Path:
    """Profile dir for ``describe``: ``default`` maps to the CURRENT home (get_hermes_home),
    everything else to its named directory."""
    from hermes_cli import profiles as _profiles_mod
    if _profiles_mod.normalize_profile_name(name) == "default":
        from hermes_constants import get_hermes_home as _hh
        return Path(_hh())
    return _profiles_mod.get_profile_dir(name)


def _profile_describe(args):
    from hermes_cli import profiles as _profiles_mod
    all_flag = bool(getattr(args, "all_missing", False))
    auto_flag = bool(getattr(args, "auto", False))
    overwrite_flag = bool(getattr(args, "overwrite", False))
    text_value = getattr(args, "text", None)
    name = getattr(args, "profile_name", None)
    if all_flag and not auto_flag:
        _die("profile describe: --all requires --auto", 2, err=True)
    if all_flag and (text_value or name):
        _die("profile describe: --all is mutually exclusive with a profile name / --text", 2, err=True)
    if not all_flag and not name:
        _die("profile describe: profile name is required (or --all --auto)", 2, err=True)
    if text_value and auto_flag:
        _die("profile describe: --text is mutually exclusive with --auto", 2, err=True)

    # Show current description if no operation requested.
    if name and not text_value and not auto_flag:
        try:
            profile_dir = _describe_target_dir(name)
        except Exception as exc:
            _die(f"Error: {exc}", err=True)
        if not profile_dir.is_dir():
            _die(f"Error: profile '{name}' not found", err=True)
        meta = _profiles_mod.read_profile_meta(profile_dir)
        desc = meta.get("description") or ""
        if not desc:
            print(f"(no description set for '{name}')")
        else:
            tag = "[auto] " if meta.get("description_auto") else ""
            print(f"{tag}{desc}")
        sys.exit(0)

    # --text path: just write the user-authored description.
    if text_value:
        try:
            _profiles_mod.write_profile_meta(_describe_target_dir(name), description=text_value, description_auto=False)
            print(f"Description updated for '{name}'.")
        except Exception as exc:
            _die(f"Error: {exc}", err=True)
        sys.exit(0)

    # --auto path: invoke the LLM describer.
    from hermes_cli import profile_describer as _pd
    if all_flag:
        targets = _pd.list_describable_profiles(missing_only=True)
        if not targets:
            _die("All profiles already have descriptions.", 0)
    else:
        targets = [name]
    ok_count = 0
    for tgt in targets:
        outcome = _pd.describe_profile(tgt, overwrite=overwrite_flag)
        if outcome.ok:
            ok_count += 1
            print(f"Described '{outcome.profile_name}': {outcome.description}")
        else:
            print(f"profile describe {outcome.profile_name}: {outcome.reason}", file=sys.stderr)
    sys.exit(0 if (ok_count > 0 if all_flag else ok_count == 1) else 1)


def _no_profile_error(name: str) -> str:
    """``show``/``alias`` refusal: a delete that did not finish names itself (#141466)."""
    from hermes_cli.profiles import get_profile_dir, normalize_profile_name
    from hermes_cli.profiles_remove import delete_incomplete_message
    missing = f"Profile '{name}' does not exist."
    try:
        return f"Error: {delete_incomplete_message(normalize_profile_name(name), get_profile_dir(name)) or missing}"
    except ValueError:  # not a valid profile id: nothing on disk to describe
        return f"Error: {missing}"


def _profile_show(args):
    name = args.profile_name
    from hermes_cli.profiles import (
        get_profile_dir, profile_exists, _read_config_model, _check_gateway_running,
        _served_by_running_multiplexer, _count_skills, _read_distribution_meta, _wrapper_path,
        find_alias_for_profile, format_profile_label, read_profile_meta,
    )
    if not profile_exists(name):
        _die(_no_profile_error(name))
    profile_dir = get_profile_dir(name)
    model, provider = _read_config_model(profile_dir)
    gw = _check_gateway_running(profile_dir) or _served_by_running_multiplexer(name)
    dist_name, dist_version, dist_source = _read_distribution_meta(profile_dir)
    alias_name = find_alias_for_profile(name)
    display = read_profile_meta(profile_dir).get("display_name", "")
    print(f"\nProfile: {format_profile_label(name, display)}")
    print(f"Path:    {profile_dir}")
    if model:
        print(f"Model:   {model}" + (f" ({provider})" if provider else ""))
    print(f"Gateway: {'running' if gw else 'stopped'}")
    print(f"Skills:  {_count_skills(profile_dir)}")
    print(f".env:    {'exists' if (profile_dir / '.env').exists() else 'not configured'}")
    print(f"SOUL.md: {'exists' if (profile_dir / 'SOUL.md').exists() else 'not configured'}")
    if dist_name:
        print(f"Distribution: {dist_name}@{dist_version or '?'}")
        if dist_source:
            print(f"Installed from: {dist_source}")
        print(f"  (run `hermes profile info {name}` for full manifest)")
    if alias_name:
        print(f"Alias:   {alias_name} → hermes -p {name}  ({_wrapper_path(alias_name)})")
    print()


def _profile_alias(args):
    from hermes_cli.profiles import (
        _get_wrapper_dir, _is_wrapper_dir_in_path, check_alias_collision, create_wrapper_script,
        profile_exists, remove_wrapper_script, validate_alias_name,
    )
    name = args.profile_name
    remove = getattr(args, "remove", False)
    custom_name = getattr(args, "alias_name", None)
    alias_name = custom_name or name
    try:
        validate_alias_name(alias_name)
    except ValueError as exc:
        _die(f"Error: {exc}")
    if remove:  # runs without the profile: an orphan alias outlives it
        exists = profile_exists(name)
        if custom_name and not exists:  # orphan cleanup is `alias <alias> --remove`
            _die(_no_profile_error(name))
        if remove_wrapper_script(alias_name):
            print(f"✓ Removed alias '{alias_name}'")
        elif not exists:
            _die(f"Error: No alias '{alias_name}' and no profile '{name}'. `hermes doctor` lists orphan aliases.")
        else:
            print(f"No alias '{alias_name}' found to remove.")
        return
    if not profile_exists(name):
        _die(_no_profile_error(name))
    collision = check_alias_collision(alias_name)
    if collision:
        _die(f"Error: {collision}")
    wrapper_path = create_wrapper_script(alias_name, target=name if custom_name else None)
    if wrapper_path:
        print(f"✓ Alias created: {wrapper_path}")
        if not _is_wrapper_dir_in_path():
            print(f"⚠ {_get_wrapper_dir()} is not in your PATH.")


def _profile_rename(args):
    from hermes_cli.profiles import normalize_profile_name, rename_profile
    try:
        new_dir = rename_profile(args.old_name, args.new_name)
        if normalize_profile_name(args.old_name) != "default":
            print(f"\nProfile renamed: {args.old_name} → {args.new_name}")
            print(f"Path: {new_dir}\n")
    except (ValueError, FileExistsError, FileNotFoundError) as e:
        _die(f"Error: {e}")


def _profile_migrate_identity(args):
    """Retry the identity migration of a rename that already completed. Exits non-zero when a
    live gateway would not migrate (it still owns the routing index in memory), or when a
    database rejected the rewrite (collision, lock, partial failure)."""
    from hermes_cli.profile_identity import migrate_profile_identity
    try:
        migrated = migrate_profile_identity(args.old_name, args.new_name)
    except (ValueError, FileNotFoundError) as e:
        _die(f"Error: {e}")
    if not migrated:
        _die(f"Error: session identity was not migrated. Restart or stop the gateway, then run:\n"
             f"    hermes profile migrate-identity {args.old_name} {args.new_name}", err=True)
    print(f"✓ Session/routing identity migrated: {args.old_name} → {args.new_name}")


def _profile_purge_identity(args):
    """Retry the identity purge of a delete that already completed. Exits non-zero when a live
    gateway would not purge (it still owns the routing index in memory), or when a database rejected
    the delete (lock, partial failure)."""
    from hermes_cli.profile_identity import purge_profile_identity
    try:
        purged = purge_profile_identity(args.profile_name)
    except ValueError as e:
        _die(f"Error: {e}")
    if not purged:
        _die(f"Error: session identity was not purged. Restart or stop the gateway, then run:\n"
             f"    hermes profile purge-identity {args.profile_name}", err=True)
    print(f"✓ Session/routing identity purged: {args.profile_name}")


def _profile_export(args):
    from hermes_cli.profiles import export_profile, get_profile_export_path
    name = args.profile_name
    try:
        output = args.output or str(get_profile_export_path(name))
        result_path = export_profile(name, output)
        print(f"✓ Exported '{name}' to {result_path}")
    except (ValueError, FileNotFoundError, OSError) as e:
        _die(f"Error: {e}")


def _profile_import(args):
    from hermes_cli.profiles import check_alias_collision, create_wrapper_script, import_profile
    try:
        profile_dir = import_profile(args.archive, name=getattr(args, "import_name", None))
        name = profile_dir.name
        print(f"✓ Imported profile '{name}' at {profile_dir}")
        if not check_alias_collision(name):
            wrapper_path = create_wrapper_script(name)
            if wrapper_path:
                print(f"  Wrapper created: {wrapper_path}")
        print()
    except (ValueError, FileExistsError, FileNotFoundError) as e:
        _die(f"Error: {e}")


def _profile_install(args):
    import tempfile
    from hermes_cli.profile_distribution import DistributionError, install_distribution, plan_install
    try:
        # Preview: stage into a scratch dir, show the manifest, then do the real install.
        # The double-stage avoids any side-effects if the user declines.
        with tempfile.TemporaryDirectory(prefix="hermes_dist_preview_") as tmp:
            plan = plan_install(args.source, Path(tmp), override_name=getattr(args, "install_name", None))
            _render_distribution_plan(plan)
            if not getattr(args, "yes", False) and not _confirm("\nProceed with install? [y/N] "):
                print("Install cancelled.")
                return
        plan = install_distribution(
            args.source, name=getattr(args, "install_name", None), force=getattr(args, "force", False),
            create_alias=getattr(args, "alias", False),
        )
        print(f"\n✓ Installed '{plan.manifest.name}' v{plan.manifest.version}")
        print(f"  Profile path: {plan.target_dir}")
        if plan.manifest.env_requires:
            print(
                f"  Next: copy .env.EXAMPLE to .env and fill in required keys:\n"
                f"    {plan.target_dir}/.env.EXAMPLE"
            )
        if plan.has_cron:
            print(
                "  Cron jobs were included but are NOT scheduled automatically.\n"
                f"  Review them with:  hermes -p {plan.manifest.name} cron list"
            )
        print(f"\n  Use with:      hermes -p {plan.manifest.name} chat")
    except (DistributionError, ValueError) as e:
        _die(f"Error: {e}")


_JOB_CHANGE_NOTES = {
    "new": "new; arrives paused",
    "changed-enabled": "changed; enabled here, so its next run uses the new version",
    "changed-paused": "changed; stays paused",
}


def _render_update_preview(preview) -> None:
    print(f"  Version {preview.old_version} → {preview.new_version}")
    if not preview.files and not preview.jobs:
        print("  No content changes.")
        return
    print("  Changes (applied only if you continue):")
    for status, path in preview.files:
        print(f"    {status:<8} {path}")
    for name, when, kind in preview.jobs:
        print(f"    task     {name} ({when}): {_JOB_CHANGE_NOTES[kind]}")


def _profile_update(args):
    import tempfile
    from hermes_cli.profile_distribution import (
        DistributionError, SourceUnavailableError, apply_update, read_manifest, stage_update,
    )
    from hermes_cli.profiles import get_profile_dir, normalize_profile_name
    try:
        canon = normalize_profile_name(args.profile_name)
        current = read_manifest(get_profile_dir(canon))
        if current is None:
            _die(
                f"Error: Profile '{canon}' is not a distribution (no distribution.yaml). "
                "Only profiles installed via `hermes profile install` can be updated."
            )
        force_config = getattr(args, "force_config", False)
        # One fetch: the preview describes exactly the staged copy that is applied.
        with tempfile.TemporaryDirectory(prefix="hermes_dist_update_") as tmp:
            try:
                plan, preview = stage_update(canon, Path(tmp), force_config=force_config)
            except SourceUnavailableError as e:
                _die(
                    f"Error: Could not fetch the new version from {current.source}: {e}\n"
                    f"  The author may have withdrawn it. Nothing was changed: your installed copy "
                    f"of '{canon}' is unchanged and keeps working."
                )
            print(f"\nUpdate '{canon}' from: {current.source}")
            _render_update_preview(preview)
            if force_config:
                print("  --force-config set: config.yaml WILL be overwritten.")
            else:
                print("  config.yaml will be preserved (pass --force-config to overwrite).")
            print("  User data (memories, sessions, auth, .env) will NOT be touched.")
            if not getattr(args, "yes", False) and not _confirm("\nProceed? [y/N] "):
                print("Update cancelled.")
                return
            apply_update(plan)
        print(f"\n✓ Updated '{plan.manifest.name}' → v{plan.manifest.version}")
        if plan.has_cron:
            print(f"  Cron files were refreshed.  Review with:  hermes -p {plan.manifest.name} cron list")
    except (DistributionError, ValueError) as e:
        _die(f"Error: {e}")


_INDEPENDENT_COPIES = ("  Copies people already installed are independent: they change only when "
                       "their owner runs `hermes profile update`.")


def _render_publish_preview(canon, preview) -> None:
    print(f"\nPublish '{canon}' to {preview.remote} (branch {preview.branch})")
    print(f"  Version {preview.old_version or '(first publication)'} → {preview.new_version}")
    if preview.files:
        print("  Changes at the remote (pushed only if you continue):")
        for status, path in preview.files:
            print(f"    {status:<8} {path}")
    else:
        print("  No content changes since the last publication.")
    if preview.text_diff:
        print("  Persona and skill text changes:")
        for line in preview.text_diff.splitlines():
            if not line.startswith(("diff --git", "index ")):
                print(f"    {line}")
    for name, when, prompt, kind in preview.jobs:
        print(f"  Task '{name}' ({kind}) runs {when}, arrives PAUSED for recipients: {prompt}")
    for name in preview.removed_jobs:
        print(f"  Task '{name}' is no longer published (installed copies keep theirs).")
    print("  Never published: config.yaml, mcp.json, .env, memories, sessions and task delivery targets.")
    print(_INDEPENDENT_COPIES)


def _profile_publish(args):
    import tempfile
    from hermes_cli.profile_distribution import DistributionError, apply_publication, stage_publication
    from hermes_cli.profiles import normalize_profile_name
    try:
        canon = normalize_profile_name(args.profile_name)
        with tempfile.TemporaryDirectory(prefix="hermes_dist_publish_") as tmp:
            preview, tree = stage_publication(canon, Path(tmp), args.remote, args.branch)
            _render_publish_preview(canon, preview)
            if not args.yes and not _confirm("\nPublish? [y/N] "):
                print("Publish cancelled. Nothing was pushed.")
                return
            receipt = apply_publication(canon, preview, tree)
        print(f"\n✓ Published '{canon}' v{receipt['version']} at {receipt['commit'][:12]}")
        print(f"  Install with:  hermes profile install {receipt['remote']}")
    except (DistributionError, ValueError) as e:
        _die(f"Error: {e}\n  Nothing was recorded as published.")


def _profile_withdraw(args):
    from hermes_cli.profile_distribution import (
        DistributionError, read_publication_receipt, withdraw_publication,
    )
    from hermes_cli.profiles import get_profile_dir, normalize_profile_name
    try:
        canon = normalize_profile_name(args.profile_name)
        receipt = read_publication_receipt(get_profile_dir(canon))
        if receipt.get("status") == "published":
            print(f"\nWithdraw '{canon}' v{receipt.get('version')} from {receipt['remote']} "
                  f"(deletes branch {receipt['branch']} there).")
            print("  Copies people already installed are independent: withdrawing does not remove them.")
            if not args.yes and not _confirm("\nWithdraw? [y/N] "):
                print("Withdraw cancelled.")
                return
        withdraw_publication(canon)
        print(f"\n✓ Withdrawn: {receipt['remote']} no longer serves branch {receipt['branch']}.")
        print("  Existing installed copies keep working; new installs from that link now fail.")
    except (DistributionError, ValueError) as e:
        _die(f"Error: {e}\n  The publication is still recorded as live; existing copies are unaffected.")


_INFO_FIELDS = (
    ("description", "Description:  "),
    ("author", "Author:       "),
    ("license", "License:      "),
    ("hermes_requires", "Requires:     Hermes "),
    ("source", "Source:       "),
    ("installed_at", "Installed:    "),
)


def _profile_info(args):
    from hermes_cli.profile_distribution import describe_distribution, DistributionError
    try:
        data = describe_distribution(args.profile_name)
    except (DistributionError, ValueError) as e:
        _die(f"Error: {e}")
    if not data:
        print(f"Profile '{args.profile_name}' is not a distribution (no distribution.yaml).")
        return
    print(f"\nDistribution: {data.get('name')}")
    print(f"Version:      {data.get('version', '?')}")
    for key, label in _INFO_FIELDS:
        if data.get(key):
            print(f"{label}{data[key]}")
    env_reqs = data.get("env_requires") or []
    if env_reqs:
        print("\nEnvironment variables:")
        for er in env_reqs:
            tag = "required" if er.get("required", True) else "optional"
            line = f"  {er['name']} ({tag})"
            if er.get("description"):
                line += f" — {er['description']}"
            print(line)
            if er.get("default") is not None:
                print(f"      default: {er['default']}")
    print()


# Order mirrors the original if/elif chain; None = bare ``hermes profile``.
PROFILE_ACTIONS = {
    None: _profile_status,
    'list': _profile_list,
    'use': _profile_use,
    'create': _profile_create,
    'delete': _profile_delete,
    'describe': _profile_describe,
    'show': _profile_show,
    'alias': _profile_alias,
    'rename': _profile_rename,
    'purge-identity': _profile_purge_identity,
    'migrate-identity': _profile_migrate_identity,
    'export': _profile_export,
    'import': _profile_import,
    'install': _profile_install,
    'update': _profile_update,
    'info': _profile_info,
    'publish': _profile_publish,
    'withdraw': _profile_withdraw,
}


def cmd_profile(args):
    """Profile management — create, delete, list, switch, alias."""
    handler = PROFILE_ACTIONS.get(getattr(args, "profile_action", None))
    if handler is not None:
        return handler(args)

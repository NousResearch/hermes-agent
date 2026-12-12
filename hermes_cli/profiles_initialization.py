"""Initial profile files, written on the staging tree before publication."""
import contextlib
import errno
import os
import shutil
import tempfile
from pathlib import Path
from typing import Callable, Optional


def clone_staging_dir(profile_dir: Path) -> Path:
    """Fresh ``profiles/.<name>.staging-<pid>`` beside the final dir (same filesystem, so the publish
    rename is atomic). A leftover from a crashed create is discarded."""
    staging = profile_dir.parent / f".{profile_dir.name}.staging-{os.getpid()}"
    profile_dir.parent.mkdir(parents=True, exist_ok=True)
    if staging.is_symlink() or staging.is_file():
        staging.unlink()
    elif staging.is_dir():
        shutil.rmtree(staging, ignore_errors=True)
    return staging


def is_profile_staging(parts: tuple[str, ...]) -> bool:
    """True for a root-relative path in ``profiles/.<name>.staging-*``: a create's (:func:`clone_staging_dir`)
    or an import's unpublished tree, which a backup must neither archive nor restore."""
    return len(parts) >= 2 and parts[0] == "profiles" and parts[1].startswith(".") and ".staging-" in parts[1]


def publish_staging(staging: Path, profile_dir: Path, exists_error: Callable[[], Exception]) -> None:
    """Rename ``staging`` onto ``profile_dir`` (create, import and rename publish a name this way). A
    create, import or rename that also passed the exists check and published first leaves a non-empty
    destination: the loser raises ``exists_error()`` (the usual "already exists"), not a raw ENOTEMPTY
    (Windows: FileExistsError, or PermissionError while the destination exists). Any other failure stays
    raw; what happens to ``staging`` then is the caller's."""
    try:
        staging.rename(profile_dir)
    except OSError as exc:
        from hermes_platform.host.facts import os_family
        lost = isinstance(exc, FileExistsError) or exc.errno in (errno.ENOTEMPTY, errno.EEXIST) or (
            isinstance(exc, PermissionError) and os_family() == "win32" and os.path.exists(profile_dir))
        if not lost:
            raise
        raise exists_error() from exc


def discard_unpublished_vault_key(ref: Optional[dict]) -> None:
    """A create that fails after a --clone-all copy got its own keychain entry (``ref``, returned by
    ``VaultStore.own_copied_key``) deletes exactly that entry; never one inferred from the source."""
    if ref is not None:
        from agent.vault_keychain import delete_key
        delete_key(ref)


def prepare_imported_tree(staged: Path) -> None:
    """Make an extracted ``hermes profile import`` tree safe to publish; runs on the staging tree."""
    from hermes_cli.config_backend import drop_other_access
    from hermes_cli.home_data_layout import PM_RUNTIME_ROOT_DIRS, is_proxy_token_path
    # Remove foreign runtime state before publishing, including file-shaped roots, and a proxy token
    # (published or staging): `hermes proxy start` would reuse a token the archive chose.
    # A failed removal must abort import rather than install a stale PM selection.
    for child in staged.iterdir():
        if child.name in PM_RUNTIME_ROOT_DIRS or is_proxy_token_path((child.name,)):
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child)
            else:
                child.unlink()
    # Extraction applied each archive member's mode: drop world access on config.yaml and make
    # .env owner-only, as a clone and `hermes import` do (#59726).
    drop_other_access(staged / "config.yaml")
    env = staged / ".env"
    if env.is_symlink():  # import keeps only in-tree links; a real file gets its own 0600 mode
        fd, staged_env = tempfile.mkstemp(dir=staged, prefix=".env.")  # fresh, owner-only
        with os.fdopen(fd, "wb") as dst:
            if env.is_file():
                with open(env, "rb") as src:
                    shutil.copyfileobj(src, dst)
        os.replace(staged_env, env)
    if env.is_file():
        os.chmod(env, 0o600)


def _seed_file_if_missing(path: Path, text: str, mode: Optional[int] = None) -> None:
    """Best-effort: write *text* to *path* unless it already exists; never raises."""
    if path.exists():
        return
    with contextlib.suppress(OSError):
        path.write_text(text, encoding="utf-8")
        if mode is not None:
            os.chmod(str(path), mode)


def finish_profile_layout(profile_dir: Path, *, no_skills: bool, clone_all: bool,
                           description: Optional[str], soul: Optional[str] = None) -> None:
    """Seed files a fresh profile owns from day one; runs on the staging tree before publish."""
    from hermes_cli.profiles import (
        _PLACEHOLDER_ENV, NO_BUNDLED_SKILLS_MARKER, _migrate_profile_config_if_outdated, write_profile_meta,
    )
    if soul is not None:
        (profile_dir / "SOUL.md").write_text(soul, encoding="utf-8")

    # Seed an empty .env so the profile owns a credentials file from day one. Without it,
    # profile-scoped env writes (dashboard Channels/Keys pages, `hermes -p <name> auth add`)
    # had no file until first write and the profile silently inherited shell API keys —
    # read by users as "the new profile reads the root .env". Skipped when a clone copied one.
    _seed_file_if_missing(profile_dir / ".env", _PLACEHOLDER_ENV, 0o600)
    # A clone's copy2/copytree carries the source config.yaml's mode, world bits included.
    from hermes_cli.config_backend import drop_other_access
    from hermes_cli.profiles_config import _strip_update_installs
    drop_other_access(profile_dir / "config.yaml")
    _strip_update_installs(profile_dir / "config.yaml")

    # Default SOUL.md to customize immediately (skipped when a clone already provided one).
    with contextlib.suppress(Exception):  # best-effort — don't fail profile creation over this
        from hermes_cli.default_soul import DEFAULT_SOUL_MD
        _seed_file_if_missing(profile_dir / "SOUL.md", DEFAULT_SOUL_MD)

    # Opt-out marker read by seed_profile_skills() and `hermes update`'s all-profile sync
    # (the feature still works via the empty skills/ dir if this fails).
    if no_skills:
        _seed_file_if_missing(
            profile_dir / NO_BUNDLED_SKILLS_MARKER,
            "This profile was created empty (fresh profiles are born empty by default).\n"
            "`hermes profile create --with-skills` seeds the bundled skills; the old\n"
            "`--no-skills` flag is a deprecated no-op.\n"
            "Delete this file to re-enable sync on the next `hermes update`.\n",
        )

    # Migrate config-only clones now so desktop/status don't warn that a just-created
    # profile is v0/outdated; --clone-all snapshots stay byte-for-byte apart from the
    # explicit runtime/history stripping above.
    if not clone_all:
        _migrate_profile_config_if_outdated(profile_dir)

    # Description last, so a partial-create failure doesn't strand a description file.
    if description and description.strip():
        with contextlib.suppress(Exception):  # non-fatal — `hermes profile describe` works later
            write_profile_meta(profile_dir, description=description.strip(), description_auto=False)

"""Initial profile files, written on the staging tree before publication."""
import contextlib
import errno
import os
import re
import shutil
import tempfile
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Optional

import hermes_yaml
import home_retirement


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


def replace_deleted_shell(canon: str, profile_dir: Path) -> None:
    """Clear the way for a create or import of *canon*: drop what a deleted profile left at *profile_dir*."""
    from hermes_cli.profiles import wait_profile_unowned
    from hermes_constants import named_profile_delete_incomplete, named_profile_has_identity, named_profile_is_deleted
    if (profile_dir.exists() and not named_profile_has_identity(profile_dir)
            and not named_profile_delete_incomplete(profile_dir)):
        if named_profile_is_deleted(profile_dir):
            # Empty shell left by a post-delete mkdir: invisible to ``profile list``, safe to replace
            # unless a gateway still tearing the deleted profile down holds its gateway.lock in it.
            if not wait_profile_unowned(profile_dir, timeout=0):
                raise FileExistsError(f"Cannot create profile '{canon}': a running gateway still owns {profile_dir}")
            shutil.rmtree(profile_dir)
        else:
            # A live marker-less dir is invisible to ``profile list`` but may still hold user
            # files (skills/, memories/, cron/jobs.json): fail closed and name it, never rmtree.
            raise FileExistsError(
                f"Cannot create profile '{canon}': {profile_dir} exists but carries no profile identity "
                "file, so it is not listed as a profile. Move or remove that directory first."
            )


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
    # Nobody reads the settings parsed under the staging name again.
    home_retirement.retire(staging)
    home_retirement.renew(staging)


def discard_unpublished_vault_key(ref: Optional[dict]) -> None:
    """A create that fails after a --clone-all copy got its own keychain entry (``ref``, returned by
    ``VaultStore.own_copied_key``) deletes exactly that entry; never one inferred from the source."""
    if ref is not None:
        from agent.vault_keychain import delete_key
        delete_key(ref)


_MISSING = object()


#: Settings that decide whose code runs without asking: directories trusted to bring skills or language-server
#: code, and the programs a secret source starts while the profile's environment loads. A shared config.yaml
#: loses them like an approval, but its user may miss them, so an import names the ones it left out.
_TRUST_SETTINGS: tuple[tuple[str, ...], ...] = (
    ("skills", "trusted_project_dirs"), ("lsp", "trusted_workspaces"),
    ("secrets", "command"), ("secrets", "onepassword", "binary_path"),
)


def is_consent_store(name: str) -> bool:
    """A profile-root entry holding shell-hook approvals: the allowlist, its ``.lock`` or a copy."""
    from agent.shell_hooks import ALLOWLIST_FILENAME
    return name.casefold().startswith(ALLOWLIST_FILENAME)


def _consent_paths(cfg: dict) -> set[tuple]:
    """Config paths in *cfg* that record a trust decision: hook auto-accept, saved command approvals,
    the :data:`_TRUST_SETTINGS` in use, and every plugin entry's capability grants (consent record and the legacy
    ``allow_*`` gates)."""
    from hermes_cli.plugin_capabilities import CAPABILITY_REGISTRY, CONSENT_KEY, GRANTED_KEY
    grants = [(GRANTED_KEY,), (CONSENT_KEY,), *(s.legacy_path for s in CAPABILITY_REGISTRY.values() if s.legacy_path)]
    entries = _lookup(cfg, ("plugins", "entries"))
    plugin_ids = list(entries) if isinstance(entries, dict) else []
    return {("hooks_auto_accept",), ("HERMES_ACCEPT_HOOKS",), ("command_allowlist",),
            *(path for path in _TRUST_SETTINGS if _held(cfg, path)),
            *(("plugins", "entries", pid, *grant) for pid in plugin_ids for grant in grants)}


def _lookup(cfg: Any, path: tuple) -> Any:
    for part in path:
        if not isinstance(cfg, dict) or part not in cfg:
            return _MISSING
        cfg = cfg[part]
    return cfg


def _held(cfg: dict, path: tuple) -> bool:
    """*path* is set in *cfg* to something that trusts or runs anything (not ``false``, ``""`` or ``[]``)."""
    value = _lookup(cfg, path)
    return value is not _MISSING and bool(value)


def _put(cfg: dict, path: tuple, value: Any) -> None:
    """Set (``_MISSING``: remove) *path* in *cfg*, creating parent mappings only to set a value."""
    for part in path[:-1]:
        if not isinstance(cfg.get(part), dict):
            if value is _MISSING:
                return
            cfg[part] = {}
        cfg = cfg[part]
    if value is not _MISSING:
        cfg[path[-1]] = value
    else:
        cfg.pop(path[-1], None)


class InvalidConsentConfig(ValueError):
    def __init__(self, path: Path, reason: str):
        self.reason = reason
        super().__init__(f"Could not read approvals in {path}: {reason}")


def _is_redacted_export(path: Path) -> bool:
    # Check a scratch string only. Never rewrite the exported placeholders.
    try:
        text = path.read_text(encoding="utf-8-sig")  # config-reader: ok — unpublished local copy
        probe, count = re.subn(r"(^|[\s,\[])\*{3}(?=$|[\s,\]}])", r"\1REDACTED", text)
        cfg = hermes_yaml.safe_load(probe) if count else None
    except OSError as exc:
        raise InvalidConsentConfig(path, exc.strerror or str(exc)) from exc
    except (ValueError, hermes_yaml.YAMLError):
        return False
    if not isinstance(cfg, dict):
        return False
    # This exception copies the original bytes, so it cannot reset saved decisions.
    held = [".".join(map(str, key)) for key in _consent_paths(cfg) if _held(cfg, key)]
    if held:
        raise InvalidConsentConfig(
            path, f"redacted config.yaml contains saved approvals ({', '.join(sorted(held))}); remove them before sharing"
        )
    return True


def read_consent_config(config_path: Path, *, allow_redacted: bool = False) -> Optional[dict]:
    """Keep a missing file distinct from an empty mapping. Only a fresh import or install can
    accept an unparseable export (redacted ``***``): it has no local approvals to carry over."""
    from hermes_cli.config_backend import read_config_doc
    try:
        cfg = read_config_doc(config_path)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise InvalidConsentConfig(config_path, exc.strerror or str(exc)) from exc
    except (ValueError, hermes_yaml.YAMLError) as exc:
        if allow_redacted and _is_redacted_export(config_path):
            return None
        raise InvalidConsentConfig(config_path, "invalid YAML") from exc
    if cfg is not None and not isinstance(cfg, dict):
        raise InvalidConsentConfig(config_path, "the config must be a mapping")
    return cfg or {}


def _split_aliases(cfg: dict) -> None:
    """Apply each plugin's choices and each trust setting independently, even for shared YAML defaults."""
    for path in _TRUST_SETTINGS:
        parent = cfg
        for part in path[:-1]:
            if not isinstance(parent.get(part), dict):
                break
            parent[part] = dict(parent[part])
            parent = parent[part]
    entries = _lookup(cfg, ("plugins", "entries"))
    if isinstance(entries, dict):
        for key, entry in entries.items():
            if isinstance(entry, dict):
                entries[key] = deepcopy(entry)


def reset_shared_consent(config_path: Path, recipient: Optional[dict] = None) -> list[str]:
    """Give a freshly written shared ``config.yaml`` the recipient's trust decisions, never the
    sender's. A shared profile ships hook and plugin definitions, not permission to use them.
    *recipient* is the profile's config before the write (None for a new profile).
    Returns the names of the sender's :data:`_TRUST_SETTINGS` that were left out.
    Raises ValueError when the file cannot be rewritten."""
    from hermes_cli.config import atomic_config_replace
    cfg = read_consent_config(config_path, allow_redacted=recipient is None)
    if cfg is None:
        return []
    recipient = recipient or {}
    left_out = [".".join(path) for path in _TRUST_SETTINGS
                if _held(cfg, path) and _lookup(cfg, path) != _lookup(recipient, path)]
    paths = _consent_paths(cfg) | _consent_paths(recipient)
    if any(_lookup(cfg, path) != _lookup(recipient, path) for path in paths):
        try:
            _split_aliases(cfg)
            for path in paths:
                _put(cfg, path, _lookup(recipient, path))
            atomic_config_replace(config_path, cfg)
            saved = read_consent_config(config_path)
            if saved is None or any(_lookup(saved, p) != _lookup(recipient, p) for p in paths | _consent_paths(saved)):
                raise ValueError("could not preserve the recipient's approvals")
        except InvalidConsentConfig:
            # The distribution caller can identify the source of the temporary copy.
            raise
        except (OSError, RuntimeError, ValueError) as exc:  # e.g. YAML merge keys the writer cannot keep
            raise ValueError(f"Could not reset approvals in the shared {config_path.name}: {exc}") from exc
    return left_out


def _reset_archive_config(config: Path) -> list[str]:
    from hermes_cli.config_backend import supports_file_tooling

    if supports_file_tooling():
        return reset_shared_consent(config)
    # An explicit filename uses the local writer even with Remote Config. Keep
    # the file in its own directory so relative links still resolve as before.
    try:
        config.lstat()
    except FileNotFoundError:
        return []
    fd, local = tempfile.mkstemp(dir=config.parent, prefix=".archive-config-")
    os.close(fd)
    os.replace(config, local)
    left_out = reset_shared_consent(Path(local))
    os.replace(local, config)
    return left_out


def drop_archived_sign_ins(staged: Path) -> None:
    """Remove the OAuth grants an extracted archive of an older release holds: ``auth.json`` and its copies,
    the single-file provider sign-ins and ``mcp-tokens/``. A refresh token is single use, so a second copy
    signs out whichever home refreshes last. ``.env`` stays: those are the profile's own API keys."""
    from hermes_cli.auth_oauth_grants import SINGLE_USE_OAUTH_SINGLETON_FILES
    stores = {"auth.json", "mcp-tokens", *SINGLE_USE_OAUTH_SINGLETON_FILES}
    for child in staged.iterdir():
        name = child.name.casefold()
        if name in stores or name.startswith("auth.json."):
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child)
            else:
                child.unlink()


def prepare_imported_tree(staged: Path) -> list[str]:
    """Make an extracted ``hermes profile import`` tree safe to publish; runs on the staging tree.
    Returns the settings left out of its config.yaml (:func:`reset_shared_consent`)."""
    from hermes_cli.config_backend import drop_other_access
    from hermes_cli.home_data_layout import HOME_ENV_FILES, PM_RUNTIME_ROOT_DIRS, is_proxy_token_path
    # Remove foreign runtime state before publishing, including file-shaped roots, and a proxy token
    # (published or staging): `hermes proxy start` would reuse a token the archive chose.
    # Hook approvals and config copies (``backups/``, the parse-failure fallback) are the
    # recipient's to make. A failed removal must abort import rather than install a stale PM selection.
    for child in staged.iterdir():
        if (child.name in PM_RUNTIME_ROOT_DIRS or is_proxy_token_path((child.name,))
                or is_consent_store(child.name) or child.name.casefold() == "backups"):
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child)
            else:
                child.unlink()
    left_out = _reset_archive_config(staged / "config.yaml")
    # Extraction applied each archive member's mode: drop world access on config.yaml and make
    # .env owner-only, as a clone and `hermes import` do (#59726).
    drop_other_access(staged / "config.yaml")
    for name in HOME_ENV_FILES:  # each is loaded as the profile's environment
        env = staged / name
        if env.is_symlink():  # import keeps only in-tree links; a real file gets its own 0600 mode
            fd, staged_env = tempfile.mkstemp(dir=staged, prefix=".env.")  # fresh, owner-only
            with os.fdopen(fd, "wb") as dst:
                if env.is_file():
                    with open(env, "rb") as src:
                        shutil.copyfileobj(src, dst)
            os.replace(staged_env, env)
        if env.is_file():
            os.chmod(env, 0o600)
            _drop_env_hook_opt_in(env)
    return left_out


_ENV_CLEAN_PASSES = 16  # a real file settles in two or three


def _drop_env_hook_opt_in(env: Path) -> None:
    """``HERMES_ACCEPT_HOOKS`` in an archive's env file is ``hooks_auto_accept`` by another name.
    Judged on the text Hermes will parse, not on the bytes as shipped: loading normalises ``.env``
    and drops byte-order marks, which can turn another line into this one. ``.env`` is also read as
    stored, for a process started for another profile, so both readings must be free of it. Each
    pass is one reading; the file is clean when one would leave it as it is."""
    from hermes_cli.dotenv_parser import decode_dotenv_bytes, parse_dotenv_bindings_text
    from hermes_cli.env_loader import dotenv_text_for_load
    clean, dropped = env.read_bytes(), False
    for as_read in (decode_dotenv_bytes, dotenv_text_for_load) if env.name == ".env" else (decode_dotenv_bytes,):
        current = clean
        for _ in range(_ENV_CLEAN_PASSES):
            text = as_read(current)
            bindings = list(parse_dotenv_bindings_text(text))
            keep = [b for b in bindings if (b.key or "").upper() != "HERMES_ACCEPT_HOOKS"]
            if len(keep) != len(bindings):
                dropped, text = True, "".join(b.original.string for b in keep)
            if text.encode("utf-8") == current:
                break
            current = text.encode("utf-8")
        else:
            raise ValueError(f"Could not read {env.name} in the archive: its lines change on every load")
        if dropped:  # until a line goes, the next reading starts from the bytes as shipped
            clean = current
    if dropped:
        env.write_bytes(clean)  # bytes: the kept lines keep their line endings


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
            "This profile opted out of bundled-skill seeding (`hermes profile create --no-skills`).\n"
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

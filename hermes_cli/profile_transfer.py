"""Pack this computer's agents (profiles) for a Hermes Cloud machine, which adds them beside its own.

The transfer archive is an uncompressed tar holding ``manifest.json`` and one ``<root>.tar.gz`` per
profile, where ``<root>`` is the profile's id here. Each inner archive holds what ``hermes profile
export`` stages (the same exclusions: universal ones, credential stores, package-manager runtime
dirs; the default profile keeps only its root allow-list), as the user has it: no secret scrub,
because the archive goes to the user's own cloud machine over an authenticated channel, like a
backup, and is deleted here once sent (a token in ``config.yaml`` must still start the bot there).
Added to that:

- every SQLite store of the agent (its chats in ``state.db``, :data:`AGENT_ROOT_DBS`, and any other
  SQLite ``*.db`` the copy would carry), each taken with SQLite's online backup API: a raw copy of a
  live WAL database can be torn;
- its projects, ids kept, out of this host's shared project store
  (:func:`~hermes_cli.projects_db.clone_profile_projects`): the other agents' projects stay here;
- its chat media (:func:`media_dirs`), which saved messages point at by path; the receiver
  rewrites those paths to the profile's new home;
- ``.env``, the profile's API keys, without the names that machine provisions itself
  (:func:`without_host_env`).

Never: ``auth.json`` and other sign-in stores (a refresh token is single use, so a copy would break
the sign-in here; the manifest names those providers so the user can sign in again there), logs,
caches, gateway runtime files. Nothing in the profile itself is changed.

The receiving side is :mod:`hermes_cli.profile_transfer_receive`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import socket
import tarfile
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

MANIFEST = "manifest.json"
FORMAT = 1
#: Each agent's own SQLite stores at its home's root, carried for every agent (the default profile's
#: export allow-list has none of them): chats, holographic memory, verification evidence. Projects
#: live in the host's shared store; the agent's own go as a per-profile ``projects.db`` (see
#: :func:`stage_profile`).
AGENT_ROOT_DBS = ("state.db", "memory_store.db", "verification_evidence.db")
_SQLITE_SIDECARS = (".db-wal", ".db-shm", ".db-journal")
_NAME_MAX = 64
#: Sign-ins the cloud machine provides itself, never listed to redo there.
_HOST_SIGN_INS = frozenset({"nous"})


@dataclass(frozen=True)
class LocalProfile:
    """A profile this computer can send: its id, the name people see, and the sign-ins left behind."""

    name: str
    display_name: str
    sign_ins: tuple[str, ...] = field(default_factory=tuple)

    @property
    def label(self) -> str:
        return self.display_name or self.name


def read_env_text(path: Path) -> str:
    """A ``.env``'s text, decoded the way Hermes loads it (``dotenv_text_for_load``: a BOM, UTF-16,
    a legacy code page), so a file the agent reads fine never aborts its transfer."""
    from hermes_cli.env_loader import dotenv_text_for_load
    return dotenv_text_for_load(path.read_bytes())


def without_host_env(text: str) -> str:
    """*text* (a ``.env``) without the names the receiving machine provisions itself (the Nous
    sign-in, Tool Gateway, Hermes' own switches: ``backup_keep_host.messaging.host_env_key``). The
    pack leaves them out and the receiver drops them again, by this one rule."""
    from hermes_cli.backup_keep_host.messaging import merge_env
    return merge_env(text, "")  # an empty host side: every host-owned line is dropped


def run_id_for(request_key: str) -> str:
    """The id a cloud machine gives the copy started with *request_key* (``import_ops._action_id``
    for its default home): a client that minted the key knows the run, and its Undo, even when the
    reply to the start was lost."""
    return hashlib.sha256(f"default\0{request_key}".encode()).hexdigest()[:32]


def _sign_ins(profile_dir: Path) -> tuple[str, ...]:
    """Provider names with a sign-in in the profile's ``auth.json`` (names only, never values), except
    Nous: the cloud machine is signed in to Nous Portal already."""
    try:
        store = json.loads((profile_dir / "auth.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return ()
    names: set[str] = set()
    for key in ("providers", "credential_pool"):
        section = store.get(key) if isinstance(store, dict) else None
        if isinstance(section, dict):
            names.update(str(name) for name, value in section.items() if value)
    # The cloud agent keeps its own Nous sign-in: only the other providers need signing in to there.
    return tuple(sorted(names - _HOST_SIGN_INS))


def local_profiles() -> list[LocalProfile]:
    """Every profile on this computer, default first."""
    from hermes_cli import profiles
    return [LocalProfile(info.name, info.display_name, _sign_ins(info.path))
            for info in profiles.list_profiles(lazy_skill_count=True)]


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9_-]+", "-", text.strip().lower()).strip("-_")[:_NAME_MAX]


def host_slug() -> str:
    return _slug(socket.gethostname().split(".")[0]) or "computer"


def valid_name(name: str) -> Optional[str]:
    """The canonical id for *name* when it can name a new profile, else None."""
    from hermes_cli.profiles import _canon_valid
    try:
        canon = _canon_valid(name)
    except ValueError:
        return None
    return None if canon == "default" else canon


def suggest_name(profile: LocalProfile, taken: Iterable[str], host: Optional[str] = None) -> str:
    """A free name for *profile* on a machine that has *taken*: its own id when free, else
    ``<id>-<host>`` (the default profile: its display name's slug, else the host's), numbered on."""
    taken = {name.casefold() for name in taken}
    host = host or host_slug()
    if profile.name != "default" and profile.name not in taken:
        return profile.name
    if profile.name == "default":
        base = valid_name(_slug(profile.display_name)) or valid_name(_slug(host)) or "agent"
    else:
        base = valid_name(_slug(f"{profile.name}-{host}")) or profile.name
    candidate, number = base, 2
    while candidate in taken or valid_name(candidate) is None:
        suffix = f"-{number}"
        candidate, number = f"{base[:_NAME_MAX - len(suffix)]}{suffix}", number + 1
    return candidate


def _named_ignore(profile_dir: Path):
    """``export_profile``'s rules for a named profile, plus the root's runtime state."""
    from hermes_cli.home_data_layout import PM_RUNTIME_ROOT_DIRS
    from hermes_cli.profiles import (
        DEFAULT_EXPORT_EXCLUDE_ROOT, _export_credential_entries, _non_exportable_entries, profile_path_is_private)

    def ignore(directory: str, contents: list) -> set:
        ignored = _non_exportable_entries(directory, contents)
        ignored.update(_export_credential_entries(directory, contents))
        rel = Path(directory).relative_to(profile_dir).parts
        ignored.update(entry for entry in contents if profile_path_is_private((*rel, entry)))
        if Path(directory) == profile_dir:
            ignored |= (PM_RUNTIME_ROOT_DIRS | DEFAULT_EXPORT_EXCLUDE_ROOT) & set(contents)
        return ignored

    return ignore


def backup_database(source: Path, target: Path) -> None:
    """Snapshot a SQLite store through the shared backup path (``hermes backup``'s: the store admin's
    ``backup_to``, with its deadline and cleanup); a pack never ships a torn or missing copy."""
    from hermes_cli.backup import _snapshot_db
    if not _snapshot_db(source, target):
        raise OSError(f"Could not take a consistent copy of {source}")


#: Chat media at a profile's root that saved messages point at by path (``@image:<home>/images/...``):
#: prompt images and attachments, uploaded media.
MEDIA_ROOT_DIRS = ("images", "attachments", "media")


def media_dirs() -> tuple[str, ...]:
    """Every durable chat-media directory of a profile, relative to its home: :data:`MEDIA_ROOT_DIRS`
    and the media the gateway delivered or received under ``cache/`` (the subdirs ``hermes backup``
    keeps, ``backup._KEPT_CACHE_SUBDIRS``; the rest of ``cache/`` is regenerable)."""
    from hermes_cli.backup import _KEPT_CACHE_SUBDIRS
    return (*MEDIA_ROOT_DIRS, *(f"cache/{sub}" for sub in sorted(_KEPT_CACHE_SUBDIRS)))


def _is_sqlite(path: Path) -> bool:
    """Whether *path* is a SQLite database (its file header), not a user's file named ``*.db``."""
    try:
        with path.open("rb") as handle:
            return handle.read(16) == b"SQLite format 3\x00"
    except OSError:
        return False


def _without_databases(ignore, found: list[Path]):
    """*ignore* that also leaves out every SQLite store and its sidecars, noting each store the copy
    would have carried in *found*: those are added through :func:`backup_database`, never copied raw."""
    def wrapped(directory: str, contents: list) -> set:
        ignored = set(ignore(directory, contents))
        for entry in contents:
            if entry in ignored:
                continue
            if entry.endswith(_SQLITE_SIDECARS):
                ignored.add(entry)
            elif entry.endswith(".db") and _is_sqlite(Path(directory) / entry):
                found.append(Path(directory) / entry)
                ignored.add(entry)
        return ignored

    return wrapped


def _copy_media(profile_dir: Path, staged: Path) -> None:
    """Chat media the export rules leave out (the default profile's root allow-list, ``cache/`` in
    every profile): a user's files are carried as they are."""
    from hermes_cli.profiles import _non_exportable_entries
    for rel in media_dirs():
        source, target = profile_dir / rel, staged / rel
        if source.is_dir() and not source.is_symlink() and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(source, target, symlinks=True, ignore=_non_exportable_entries)


def stage_profile(name: str, staged: Path) -> Path:
    """A copy of profile *name* at *staged*, ready to archive (see the module docstring)."""
    from hermes_cli.profiles import _default_export_ignore, _existing_profile_dir
    canon, profile_dir = _existing_profile_dir(name)
    ignore = _default_export_ignore(profile_dir) if canon == "default" else _named_ignore(profile_dir)
    found: list[Path] = []
    shutil.copytree(profile_dir, staged, symlinks=True, ignore=_without_databases(ignore, found))
    _copy_media(profile_dir, staged)
    env = profile_dir / ".env"
    if env.is_file():
        fd = os.open(staged / ".env", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            out.write(without_host_env(read_env_text(env)))
    from hermes_cli.projects_db import clone_profile_projects, projects_db_path
    stores = set(found) | {profile_dir / rel for rel in AGENT_ROOT_DBS if (profile_dir / rel).is_file()}
    stores.discard(profile_dir / "projects.db")  # a named agent's pre-shared-store file: superseded
    for source in sorted(stores):
        target = staged / source.relative_to(profile_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        backup_database(source, target)
    legacy = profile_dir / "projects.db"
    if projects_db_path(profile_dir).exists() or not legacy.is_file():
        clone_profile_projects(profile_dir, staged, keep_ids=True)
    else:  # only the pre-shared-store file, already the per-profile form: never create a shared store here
        backup_database(legacy, staged / "projects.db")
    return profile_dir


def pack_profiles(names: list[str], output: Path) -> list[LocalProfile]:
    """Write the transfer archive of profiles *names* to *output*; what it holds, in order."""
    from hermes_cli.archive_safe import make_targz
    from hermes_cli.backup_atomic import _atomic_output_path
    known = {profile.name: profile for profile in local_profiles()}
    chosen = [known[name] for name in dict.fromkeys(names) if name in known]
    missing = [name for name in names if name not in known]
    if missing:
        raise ValueError(f"No such agent on this computer: {', '.join(missing)}")
    if not chosen:
        raise ValueError("Choose at least one agent to copy.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".transfer-pack-", dir=output.parent) as work:
        root = Path(work)
        manifest = {"format": FORMAT, "profiles": []}
        inner: list[Path] = []
        (root / "inner").mkdir()
        for profile in chosen:
            profile_dir = stage_profile(profile.name, root / "stage" / profile.name)
            inner.append(Path(make_targz(str(root / "inner" / profile.name), str(root / "stage"), profile.name,
                                         link_source=profile_dir)))
            shutil.rmtree(root / "stage" / profile.name)
            # Where it lived here: saved messages name its media by these paths, rewritten there.
            homes = sorted({str(profile_dir), str(profile_dir.resolve())})
            manifest["profiles"].append({"root": profile.name, "display_name": profile.display_name,
                                         "sign_ins": list(profile.sign_ins), "homes": homes})
        (root / MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
        # It holds raw .env files: owner-only from creation, published only once complete.
        with _atomic_output_path(output) as partial, \
                tarfile.open(partial, "w", format=tarfile.GNU_FORMAT) as tf:
            tf.add(str(root / MANIFEST), arcname=MANIFEST)
            for path in inner:
                tf.add(str(path), arcname=path.name)
    return chosen

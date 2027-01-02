"""``hermes import --keep-host``: restore a backup over an agent whose host set part of it up.

A Hermes Cloud agent is provisioned by its platform: it is signed in to Nous Portal, its model and
tools route through Nous, its dashboard is gated by the portal's OAuth client, and its scheduler is
tuned for the container. Replacing that agent with someone's local backup must bring over
everything that makes the agent theirs (memory, persona, skills, conversations, jobs, settings, and
their other API keys and logins) while the host-owned pieces stay as the host set them.

This is not a second restore. :class:`KeepHostImport` is a per-member policy that
``hermes import`` applies inside its own checked restore (the traversal and resolved-root checks
included), under the same ``exclusive_maintenance`` reservation, so nothing here writes outside it.

* The root home's ``config.yaml``: the top-level sections in :data:`HOST_CONFIG_KEYS` keep the
  destination's value (or stay absent); every other key comes from the archive. Written with the
  comment-preserving config writer onto the archive's own document.
* The root home's ``.env``: names :func:`host_env_key` matches keep the destination's line.
* ``auth.json`` at the root and at each ``profiles/<name>/``: the destination's Nous Portal rows
  (``providers.nous``, the ``nous`` pool rows, ``active_provider`` when either side used ``nous``);
  every other provider comes from the archive. Merged under the auth-store lock against the live
  store, so a token refresh racing the restore is never rolled back.
* A named profile's ``config.yaml`` and ``.env`` arrive whole: only the root home is the host's.
* ``--messaging-off`` (the Desktop transfer passes it; an undo does not): every messaging bot the
  archive would run, in the root and in each profile, arrives with its ``platforms.<id>.enabled``
  switch off (the flag the Messaging page writes), its token and settings kept, so the source
  computer keeps answering until the user switches the bot over. Written into the same merged
  ``config.yaml`` the restore publishes.
* ``--routines-paused`` (the Desktop transfer passes it; an undo does not): every scheduled job the
  archive brings, in the root and in each profile, arrives paused (``hermes cron pause``'s own
  write, applied to a staged copy of the job store before it is published, so no tick ever sees a
  runnable copy), and its first resume starts at its next future run: occurrences that fell due
  while it was paused belong to the source computer.
* Never taken from the archive: ``shared/nous_auth.json``, ``webapp/`` (the Webapp's sign-in
  state), ``install_id`` and lock files.
* Replace, not merge: in the root home and in every profile the archive carries, a file the archive
  lacks is removed (except the root's ``workspace/``, ``home/`` and non-Hermes dot-entries: HOME's,
  on Hermes Cloud), and the root's ``config.yaml``/``.env``/``auth.json`` keep only their host-owned
  part. Kept: databases (restored page by page, never unlinked under a live reader), logs and the
  host's runtime records. A profile only the destination has is left exactly as it is, except on
  an undo: the undo point lists the profiles the agent had, and one the transfer brought is removed.

The undo point is a full ``hermes backup`` of the destination (memory-provider files outside the
home included), taken under the reservation after the gateway drained, in
``backups/pre-transfer-*.zip`` (the last three are kept). An import that wrote files and did not
finish leaves a marker naming its undo point, and the next keep-host import (a retry) reuses it
instead of backing up a half-restored agent. ``hermes import <undo point> --force --keep-host`` puts
the agent back.

In an s6 container (the image Hermes Cloud runs) the gateway owns the profile, and ``hermes import``
refuses ``state.db`` while it does. :func:`gateway_paused` asks the gateway to drain and exit through
its control socket (the ``pause-for-update`` verb ``hermes update`` uses) with its s6 slot marked
run-once so the supervisor does not bring it back mid-restore, then starts the slot again.
"""

from __future__ import annotations

import copy
import json
import secrets
import shutil
import zipfile
from collections import deque
from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path
from typing import Any, Callable, Optional

from hermes_cli.backup_keep_host.messaging import (
    _env_name,
    _EnvWrite,
    _legacy_flags,
    _merged_env_write,
    host_env_key,
    messaging_off,
)
from hermes_cli.backup_keep_host.undo import (
    _PROFILES_MANIFEST,
    _UNDO_KEEP,
    _UNDO_PREFIX,
    KeepHostRefused,
    _directory_receipt,
    _extend_undo_point,
    _identity_receipt,
    _partial_profiles,
    _profile_names,
    _undo_profiles,
    create_undo_point,
)

import hermes_yaml as yaml
from cron import jobs as cron_jobs
from gateway import control_socket
from gateway.runtime_ownership import OwnershipConflict
from hermes_cli import profiles, profiles_remove, service_manager
from hermes_cli.archive_safe import normalize_archive_parts
from hermes_cli.auth import _auth_store_lock, _load_auth_store, _save_auth_store
from hermes_cli.backup import (
    _import_skipped,
    _is_link_path,
    _iter_backup_files,
    _prune_prefixed_zips,
)
from hermes_cli.backup_members import _write_zip_file, remove_sandbox_file, sandbox_location
from hermes_cli.backup_restore import (
    _apply_restored_file_metadata,
    _auth_restore_target,
    _before_member_publish,
    _extract_member_atomically,
    _memory_store_lock,
    _restored_file_metadata,
)
from hermes_cli.config import _env_write_lock, atomic_config_replace
from hermes_cli.home_data_layout import HOME_ENV_FILES
from hermes_cli.import_record import UNFINISHED_MARKER, record_undo_point
from hermes_cli.profiles import ProfileIdentitySettlementPending, get_profile_dir
from hermes_cli.profiles_remove import _rmtree_make_writable, _rmtree_with_retry
from hermes_cli.service_manager import (
    S6_SERVICE_PREFIX,
    S6Error,
    detect_service_manager,
    get_service_manager,
)
from hermes_constants import (
    _PROFILE_IDENTITY_MARKERS,
    clear_named_profile_deleted,
    mark_named_profile_deleted,
    named_profile_delete_incomplete,
    named_profile_is_deleted,
    profile_name_for_home,
)
from hermes_yaml import YAMLError
from utils import (
    atomic_replace,
    atomic_write_bytes,
    atomic_write_text,
)

# Top-level config.yaml sections the hosting platform provisions. Hermes Cloud seeds the model and
# provider (Nous), the Nous tool gateway routing (web/image_gen/video_gen/tts/stt), the dashboard's
# portal OAuth client (``dashboard.oauth``) and Web Access listener, and the container's scheduler and
# session caps. Keep this ONE list: the import, its docs and the Desktop confirmation name this set.
HOST_CONFIG_KEYS = (
    "model", "providers", "fallback_providers", "fallback", "auxiliary", "nous", "auth",
    "web", "image_gen", "video_gen", "tts", "stt", "dashboard", "webapp", "cron",
    "max_concurrent_sessions", "max_live_sessions",
)

_SHARED_NOUS_STORE = ("shared", "nous_auth.json")
# The machine's identity: a copy would make two installs report as one.
_HOST_ROOT_FILES = frozenset({"install_id"})
# The Webapp's sign-in state (its browser credential, native grants, the Portal callback): the
# host's Web Access, like the ``webapp`` config section.
_HOST_ROOT_DIRS = frozenset({"webapp"})
# Written by the host's running services, so a replace leaves them.
_RUNTIME_ENTRIES = frozenset({
    "logs", "state", "runtime", ".local", "spawn-ledger.json", "channel_directory.json",
    "gateway-starts.log", "plugin-update-checks", "cache",  # Stored tool results can belong to retained databases.
})
_RUNTIME_FILES = frozenset({("cron", "ticker_last_success"), ("cron", "ticker_heartbeat")})
# A skill's or plugin's own *.lock is content; every other lock file is a kernel-lock inode that
# other processes hold, never restored or removed.
_CONTENT_TREES = frozenset({"skills", "plugins"})
_ROOT_HOST_FILES = frozenset({("config.yaml",), (".env",), ("auth.json",)})
# Hermes Cloud runs with HOME set to the Hermes home, so the agent's workspace and the container's
# dotfiles (.ssh, .gitconfig, .config) sit in the root home, and no backup from another machine
# carries them. A replace never removes these root entries; the archive's own copies still land.
# Hermes' own root dot-files (credentials, CLI history) are agent files and are replaced as usual.
_HOME_ENTRIES = frozenset({"workspace", "home"})
_AGENT_DOTFILES = frozenset({*HOME_ENV_FILES, ".anthropic_oauth.json", ".hermes_history"})
_DB_SUFFIXES = (".db", ".db-wal", ".db-shm", ".db-journal")

# The line the dashboard's action status reads the undo point from.
UNDO_POINT_LINE = "Undo point: "
# The line it reads the messaging platforms ``--messaging-off`` switched off from (card names, ", ").
MESSAGING_OFF_LINE = "Messaging switched off: "
# The line it reads how many scheduled jobs ``--routines-paused`` paused from (a count).
ROUTINES_PAUSED_LINE = "Routines paused: "
# The line it reads a gateway that did not start again after the restore from: the files arrived,
# but the agent's bots and scheduled jobs are not running until it does.
GATEWAY_DOWN_LINE = "Gateway did not start again: "
_EXTERNAL = "_external/"
_NOUS = "nous"


def merge_config(archive_cfg: dict[str, Any], host_cfg: dict[str, Any]) -> dict[str, Any]:
    merged = dict(archive_cfg)
    for key in HOST_CONFIG_KEYS:
        if key in host_cfg:
            merged[key] = copy.deepcopy(host_cfg[key])
        else:
            merged.pop(key, None)
    return merged


def merge_auth(archive_store: dict[str, Any], host_store: dict[str, Any]) -> dict[str, Any]:
    """The archive's auth store with the destination's Nous Portal sign-in in place of its own."""
    merged = copy.deepcopy(archive_store)
    for section in ("providers", "credential_pool"):
        raw_ours = host_store.get(section)
        ours: dict[str, Any] = raw_ours if isinstance(raw_ours, dict) else {}
        theirs = merged.get(section)
        if not isinstance(theirs, dict):
            if _NOUS not in ours:
                continue
            theirs = merged[section] = {}
        theirs.pop(_NOUS, None)
        if _NOUS in ours:
            theirs[_NOUS] = copy.deepcopy(ours[_NOUS])
    if _NOUS in (merged.get("active_provider"), host_store.get("active_provider")):
        merged["active_provider"] = host_store.get("active_provider")
    return merged


def _yaml_map(raw: bytes, what: str) -> dict[str, Any]:
    text = raw.decode("utf-8-sig")
    data = yaml.safe_load(text) if text.strip() else None  # config-reader: ok — raw keep-host merge of one file
    if data is not None and not isinstance(data, dict):
        raise ValueError(f"{what} is not a mapping")
    return dict(data or {})


def _auth_store(raw: bytes) -> dict[str, Any]:
    data = json.loads(raw.decode("utf-8-sig") or "{}")
    if not isinstance(data, dict):
        raise ValueError("the backup's auth.json is not an auth store")
    return data


def _live(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return b""


def _home_parts(parts: tuple[str, ...]) -> tuple[str, ...]:
    """``parts`` relative to the profile home they sit in (the root or ``profiles/<name>``)."""
    return parts[2:] if len(parts) >= 3 and parts[0] == "profiles" else parts


def _is_auth_store(parts: tuple[str, ...]) -> bool:
    return parts == ("auth.json",) or (len(parts) == 3 and parts[0] == "profiles" and parts[2] == "auth.json")


def kept_summary(root: Path) -> list[str]:
    """Human lines for what a keep-host restore leaves as the destination has it."""
    try:
        cfg = _yaml_map(_live(root / "config.yaml"), "config.yaml")
        store = _auth_store(_live(root / "auth.json"))
    except (OSError, ValueError) as exc:
        return [f"  (this agent's settings could not be read: {exc})"]
    env = _live(root / ".env").decode("utf-8-sig", "replace")
    names = sorted({n for n in map(_env_name, env.splitlines()) if n and host_env_key(n)})
    signed_in = _NOUS in (store.get("providers") or {})
    return [f"  config.yaml: {', '.join(k for k in HOST_CONFIG_KEYS if k in cfg) or '(none set here)'}",
            f"  .env: {', '.join(names) or '(none set here)'}",
            f"  auth.json: {'its Nous Portal sign-in' if signed_in else '(not signed in to Nous Portal)'}"]


@contextmanager
def _generated_identity(target: Path):
    """Generated identity files have no archive member to fingerprint before publication."""
    staged = target.with_name(f".keep-host-{secrets.token_hex(8)}-{target.name}")
    try:
        yield staged
        if before := _before_member_publish.get():
            before(staged, target)
        atomic_replace(staged, target)
    finally:
        staged.unlink(missing_ok=True)


def _merge_auth_store(target: Path, archive: dict[str, Any], publish_archive: Optional[Callable[[Path], None]],
                      *, profile: bool = False) -> None:
    """``merge_auth`` against the live store under its lock, written by the auth store's writer;
    ``publish_archive`` writes the archive's own bytes when the merge changes nothing (an undo)."""
    store = _auth_restore_target(target)
    if store is None:
        raise OSError("auth.json is hard-linked or cannot be resolved; it was left as it is")
    with _auth_store_lock(target_path=store):
        merged = merge_auth(archive, _load_auth_store(store) if store.exists() else {})
        if publish_archive is not None and merged == archive:
            publish_archive(store)
        else:
            with _generated_identity(store) if profile and not store.exists() else nullcontext(store) as dest:
                _save_auth_store(merged, target_path=dest)


class KeepHostImport:
    """The keep-host policy ``_import_members_exclusive`` applies to each member it has checked,
    plus :meth:`begin` (before the first write) and :meth:`finish` (after the last), all under the
    import's reservation."""

    def __init__(self, root: Path, members: list[str], prefix: str, source: Path, external: Mapping[str, Path],
                 zf: zipfile.ZipFile, messaging_off: bool = False,
                 routines_paused: bool = False):
        self.root, self.source = root, source.resolve()
        # ``--messaging-off``: the bot names switched off, per home, in archive order.
        self.messaging_off = messaging_off
        self.zf = zf
        self.env_members: dict[Path, list[str]] = {}
        self.env_writes: dict[Path, deque[_EnvWrite]] = {}
        self.failed_configs: set[Path] = set()
        self.legacy_members: set[str] = set()
        self.legacy_flags: dict[str, dict[str, Any]] = {}
        self.switched_off: dict[str, list[str]] = {}
        # ``--routines-paused``: the job names paused, per home.
        self.routines_paused = routines_paused
        self.paused: dict[str, list[str]] = {}
        self.rels: set[str] = set()
        self.cron_runtime_members: dict[Path, str] = {}
        self.profiles: set[str] = set()
        self.published_identities: set[str] = set()
        self.external = dict(external)  # undo name -> where an ``_external/`` member is written
        self.undo: Optional[Path] = None
        # The restore's error list (shared with ``run_import``) and the profiles to remove after it.
        self.errors: list[str] = []
        self.tombstoned: list[str] = []
        for member in members:
            if member.startswith(_EXTERNAL):
                continue
            try:
                parts = normalize_archive_parts(member[len(prefix):] if prefix and member.startswith(prefix) else member)
            except ValueError:
                continue  # reported by the import as a blocked traversal
            rel = "/".join(parts)
            if routines_paused and _home_parts(tuple(parts)) in (("cron", "runtime.db"), ("cron", "jobs.json")):
                if rel in self.rels:
                    raise KeepHostRefused(f"Duplicate cron store member: {rel}")
                if parts[-1] == "runtime.db":
                    self.cron_runtime_members[root.joinpath(*parts).parent] = member
            self.rels.add(rel)
            if len(parts) >= 3 and parts[0] == "profiles" and not parts[1].startswith(".") and not self.skips(tuple(parts)):
                self.profiles.add(parts[1])
            if messaging_off and _home_parts(tuple(parts)) == (".env",):
                self.env_members.setdefault(root.joinpath(*parts), []).append(member)
            if messaging_off and _home_parts(tuple(parts)) == ("gateway.json",):
                label = f"profile {parts[1]}" if parts[0] == "profiles" else "root"
                self.legacy_members.add(member)
                self.legacy_flags[label] = _legacy_flags(zf.read(member))
        for directory in self.cron_runtime_members:
            if (directory / "jobs.json").relative_to(root).as_posix() not in self.rels:
                raise KeepHostRefused("A cron runtime has no corresponding job definitions")
        self.new_dirs = {root / "profiles" / n for n in self.profiles if not (root / "profiles" / n).exists()}
        before, introduced, pending = _undo_profiles(zf, prefix)
        # Absence from the snapshot alone says nothing about who added a profile later.
        self.created = (_profile_names(root) & introduced) - before - self.profiles if introduced else set()
        self.created.update(_partial_profiles(root, pending) - before - self.profiles)
        # Where HOME is the Hermes home (the Cloud image), external files land inside it.
        base = root.resolve()
        for target in self.external.values():
            if target.is_relative_to(base):
                self.rels.add(target.relative_to(base).as_posix())

    def homes(self) -> list[Path]:
        """Every profile home the import writes into or removes, reserved for the whole import."""
        return [self.root / "profiles" / name for name in sorted(self.profiles | self.created)]

    def around(self, restore: Callable[..., tuple]) -> Callable[..., tuple]:
        """``restore`` with this policy: the undo point first, the replace after the last write."""
        def run(zf, members, *args, **kwargs):
            self.begin()
            token = _before_member_publish.set(self._record_pending)
            try:
                # Legacy credentials must never precede their archived or generated off switch.
                if self.legacy_members:
                    members = sorted(members, key=self.legacy_members.__contains__)
                result = restore(zf, members, *args, self, **kwargs)
                self.errors = result[2]
                self.errors.extend(self.finish(self.errors))
            except KeyboardInterrupt:
                self._record_ownership(self.errors)
                for problem in self.errors:
                    print(problem)
                raise
            finally:
                _before_member_publish.reset(token)
            return result
        return run

    def refuse_linked_folders(self) -> None:
        """Every folder the archive writes into must be a real folder of this home: through a link the
        restore would land elsewhere, and a backup never carries what is behind one."""
        folders = {Path(rel).parent for rel in self.rels} | {Path("profiles", name, "x") for name in self.created}
        if self.profiles or self.created:  # tombstones are written and cleared outside the profile home
            folders.add(Path("profiles", ".deleted"))
        for folder in {Path(*f.parts[:n]) for f in folders for n in range(1, len(f.parts) + 1)}:
            if _is_link_path(self.root / folder):
                raise KeepHostRefused(f"{folder.as_posix()} is a linked folder; nothing was restored. "
                                      "Replace the link with a real folder, or import without --keep-host")

    def _marker(self) -> Path:
        return self.root / "backups" / UNFINISHED_MARKER

    def _unfinished_undo(self) -> Optional[Path]:
        try:
            undo = Path(self._marker().read_text(encoding="utf-8-sig").strip())
        except (OSError, ValueError):
            return None
        # Undoing the unfinished import itself takes a fresh undo point of the half-restored agent.
        if not undo.name.startswith(_UNDO_PREFIX) or undo.resolve() == self.source or not zipfile.is_zipfile(undo):
            return None
        return undo

    def begin(self) -> None:
        """Take the undo point (or reuse an unfinished import's, adding the files outside the home this
        run replaces that it lacks) and mark the import unfinished."""
        for name in sorted(self.profiles):  # as ``profile create`` does: an unfinished delete is not replaced
            if named_profile_delete_incomplete(self.root / "profiles" / name):
                raise KeepHostRefused(f"profiles/{name} is still being deleted, or its delete was interrupted; "
                                      "nothing was restored. Finish that delete, then try again")
        reused = self._unfinished_undo()
        try:
            self.before = _profile_names(self.root)
            verified = set()
            if reused:
                with zipfile.ZipFile(reused) as previous:
                    verified = _partial_profiles(self.root, _undo_profiles(previous, "")[2])
            self.undo = (_extend_undo_point(reused, self.external, verified & self.before) if reused
                         else create_undo_point(self.root, self.external, self.before, {
                             h.name: _directory_receipt(h) for h in self.new_dirs
                             if f"profile {h.name}" in self.legacy_flags and h.is_dir()}))
            if self.undo is not None:
                atomic_write_text(self._marker(), str(self.undo), mode=0o600)
        except OSError as exc:
            raise KeepHostRefused(f"could not back up this agent first (the undo point): {exc}; "
                                  "nothing was restored") from exc
        if self.undo is None:
            raise KeepHostRefused("could not back up this agent first (the undo point); nothing was restored")
        if reused:
            print("  An earlier transfer into this agent did not finish; its undo point still applies.")
        print(f"{UNDO_POINT_LINE}{self.undo}\n  To put this agent back: hermes import {self.undo} --force --keep-host")
        record_undo_point(self.undo, self.source)

        # Import explicitly recreates these profiles, even after Undo retired them, but only from a
        # finished delete: one that started after the check above (during the undo point) refuses.
        # A failed restore keeps them live; its undo point holds the record, so Undo retires them again.
        for name in sorted(self.profiles):
            home = self.root / "profiles" / name
            # Read before the check: a live profile has no record, so one a delete writes after the
            # check is never cleared. Not closed: a second delete of a retired profile started right
            # here (the reservation recreated its home); that needs a lock shared with profile delete.
            retired = named_profile_is_deleted(home)
            if named_profile_delete_incomplete(home):
                raise KeepHostRefused(f"profiles/{name} began to be deleted; nothing was restored. "
                                      "Finish that delete, then try again")
            if retired:
                clear_named_profile_deleted(home)

    def skips(self, parts: tuple[str, ...]) -> bool:
        """Members the destination keeps its own copy of."""
        home = _home_parts(parts)
        # A paused transfer folds the runtime row into the staged job before publication.
        # Restoring the original DB separately would overwrite that pause in archive order.
        if self.routines_paused and home == ("cron", "runtime.db"):
            return True
        return (parts[-2:] == _SHARED_NOUS_STORE or (len(parts) == 1 and parts[0] in _HOST_ROOT_FILES)
                or parts == (_PROFILES_MANIFEST,)
                or (len(parts) > 1 and parts[0] in _HOST_ROOT_DIRS)
                or (parts[-1].endswith(".lock") and home[0] not in _CONTENT_TREES))

    def publish(self, zf: zipfile.ZipFile, member: str, parts: tuple[str, ...], target: Path,
                mode: Optional[int]) -> bool:
        """Write a host-owned member merged with the destination's copy; False for any other member."""
        if target.parent in self.failed_configs and target.name in (".env", "gateway.json"):
            raise OSError("not restoring bot credentials after config.yaml failed")
        if member in self.legacy_members:
            try:
                self._supply_missing_config(target.parent)
            except (OSError, ValueError, RuntimeError, YAMLError) as exc:
                self.failed_configs.add(target.parent)
                raise OSError(f"withholding gateway.json: {exc}") from exc
        if parts == ("config.yaml",):
            handler = partial(_publish_config, policy=self)
        elif self.messaging_off and _home_parts(parts) == ("config.yaml",):
            handler = partial(_publish_profile_config, policy=self)
        elif self.routines_paused and _home_parts(parts) == ("cron", "jobs.json"):
            label = f"profile {parts[1]}" if parts[0] == "profiles" else "root"
            handler = partial(_publish_jobs, policy=self, label=label)
        elif parts == (".env",) or target in self.env_members:
            handler = self._publish_env
        elif _is_auth_store(parts):
            handler = partial(_publish_auth, profile=len(parts) == 3)
        else:
            return False
        try:
            handler(zf, member, target, mode)
        except (ValueError, RuntimeError, YAMLError) as exc:
            raise OSError(str(exc)) from exc
        return True

    def _dotenv_writes(self, target: Path) -> deque[_EnvWrite]:
        """Plan once in restore order. Each root alias merges against the preceding write."""
        if target not in self.env_writes:
            root = target.parent == self.root
            previous = _live(target) if root else b""
            writes = deque()
            for member in self.env_members[target]:
                raw = self.zf.read(member)
                write = _merged_env_write(raw, previous) if root else _EnvWrite(b"", raw, False)
                writes.append(write)
                previous = write.data
            self.env_writes[target] = writes
        return self.env_writes[target]

    def _publish_env(self, zf: zipfile.ZipFile, member: str, target: Path, mode: Optional[int]) -> None:

        root = target.parent == self.root
        with _env_write_lock(target) if root else nullcontext():
            if self.messaging_off:
                writes = self._dotenv_writes(target)
                # Keep the final write for a config that follows its dotenv.
                write = writes.popleft() if len(writes) > 1 else writes[0]
                if root and _live(target) != write.previous:
                    raise OSError(".env changed during the transfer; retry the import")
            else:
                write = _merged_env_write(zf.read(member), _live(target))
            if write.merged:
                atomic_write_bytes(target, write.data, preserve_owner=True)
            else:
                _extract_member_atomically(zf, member, target, mode, content=write.data)

    def bots_off(self, home: Path, cfg: dict[str, Any]) -> dict[str, Any]:
        """Read the final planned bytes without changing publication order."""
        if not self.messaging_off:
            return cfg
        label = "root" if home == self.root else f"profile {home.name}"
        env = home / ".env"
        # An omitted .env has no publication. Ignore the stale destination copy that
        # success-only cleanup removes, except for the root's retained host assignments.
        if env in self.env_members:
            raw = self._dotenv_writes(env)[-1].data
        elif home == self.root:
            raw = _merged_env_write(b"", _live(env)).data
        else:
            raw = b""
        out, off = messaging_off(cfg, raw, legacy=self.legacy_flags.get(label))
        if off:
            self.switched_off[label] = off
        return out

    def report_messaging_off(self) -> None:
        names = list(dict.fromkeys(name for off in self.switched_off.values() for name in off))
        if not names:
            return
        print(f"{MESSAGING_OFF_LINE}{', '.join(names)}")
        for home, off in sorted(self.switched_off.items()):
            print(f"  {home}: {', '.join(off)} (token and settings kept; turn on on the Messaging page)")

    def report_routines_paused(self) -> None:
        count = sum(len(names) for names in self.paused.values())
        if not count:
            return
        print(f"{ROUTINES_PAUSED_LINE}{count}")
        for home, names in sorted(self.paused.items()):
            print(f"  {home}: {', '.join(names)} (resume on the Routines page)")

    def _pause_routines(self) -> list[str]:
        """Confirm no job the archive brought can fire here. :func:`_publish_jobs` paused them in a
        staged store before it was published, so a tick from outside the gateway never sees a runnable
        copy; this reports a store that somehow holds one. A profile only this agent has is not read."""
        homes = [("root", self.root)] if "cron/jobs.json" in self.rels else []
        homes += [(f"profile {name}", self.root / "profiles" / name) for name in sorted(self.profiles)
                  if f"profiles/{name}/cron/jobs.json" in self.rels]
        problems = []
        for label, home in homes:
            try:
                with cron_jobs.use_cron_store(home):
                    if any(_pausable(cron_jobs, job) for job in cron_jobs.list_jobs(include_disabled=True)):
                        problems.append(f"  {label} scheduled jobs: a copied job is still active")
            except (OSError, ValueError, RuntimeError) as exc:
                problems.append(f"  {label} scheduled jobs: {exc}")
        return problems

    def _record_pending(self, staged: Path, target: Path) -> None:
        """The rename may succeed even if control never reaches record_published."""
        name = target.parent.name
        if (target.parent.parent == self.root / "profiles" and target.name in _PROFILE_IDENTITY_MARKERS
                and name not in self.before and name not in self.published_identities and self.undo is not None):
            _extend_undo_point(self.undo, {}, set(), {name: _identity_receipt(staged, target.name)})

    def record_published(self, parts: tuple[str, ...]) -> None:
        if len(parts) == 3 and parts[0] == "profiles" and parts[2] in _PROFILE_IDENTITY_MARKERS:
            self.published_identities.add(parts[1])

    def _record_ownership(self, problems: list[str]) -> None:
        # Even a failed attempt can have published some identities. Never claim planned writes.
        introduced = self.published_identities - self.before
        failed = self.failed_configs & self.new_dirs
        if not (introduced or failed) or self.undo is None:
            return
        try:
            # A late error can follow the rename. Keep the staged file's receipt when
            # an identity exists; only markerless reservations need a directory receipt.
            live = _profile_names(self.root)
            partial = {home.name: _directory_receipt(home) for home in failed if home.name not in live and home.is_dir()}
            _extend_undo_point(self.undo, {}, introduced & live, partial)
        except (OSError, zipfile.BadZipFile, KeepHostRefused) as exc:
            problems.append(f"  Could not record new profiles; Undo will leave them in place: {exc}")

    def finish(self, errors: list[str]) -> list[str]:
        """After a restore with no errors, clear what the archive lacks; return problems."""
        problems = [] if errors else self._clear_absent_host_files()
        if not errors and not problems:
            try:
                removed = self._prune()
            except OSError as exc:
                problems.append(f"  removing files the backup does not have: {exc}")
            else:
                if removed:
                    print(f"  Removed {removed} file(s) the backup does not have.")
        if not errors and not problems and self.messaging_off:
            problems = self._profiles_without_config_bots_off()
        if not errors and not problems and self.routines_paused:
            problems = self._pause_routines()
        self._record_ownership(problems)
        self.report_messaging_off()
        self.report_routines_paused()
        if not errors and not problems and self.created:
            self._tombstone_created_profiles()
        left = sorted(p.name for p in (self.root / "profiles").glob("*")
                      if p.is_dir() and not p.name.startswith(".") and p.name not in self.profiles | self.created)
        if left:
            print(f"  Left as they are (not in this backup): profile(s) {', '.join(left)}")
        if errors or problems:
            print(f"\n  The restore did not finish. To put this agent back: hermes import {self.undo} --force --keep-host")
            return problems
        self._marker().unlink(missing_ok=True)
        _prune_prefixed_zips(self.root / "backups", _UNDO_PREFIX, _UNDO_KEEP, "pre-transfer backup")
        return []

    def _supply_missing_config(self, home: Path) -> None:
        config = home / "config.yaml"
        rel = config.relative_to(self.root)
        if rel.as_posix() in self.rels:
            return
        kept = merge_config({}, _yaml_map(_live(config), "config.yaml")) if home == self.root else {}
        cfg = self.bots_off(home, kept)
        if cfg:
            with _generated_identity(config) as dest:
                atomic_config_replace(dest, cfg)
            self.record_published(rel.parts)
            self.rels.add(rel.as_posix())

    def _profiles_without_config_bots_off(self) -> list[str]:
        """A profile the archive brings without a config.yaml runs the bots its .env has tokens for."""
        problems = []
        for name in sorted(self.profiles):
            home = self.root / "profiles" / name
            try:
                self._supply_missing_config(home)
            except OSError as exc:
                problems.append(f"  profiles/{name}/config.yaml: {exc}")
        return problems

    def _tombstone_created_profiles(self) -> None:
        """Mark the profiles the undone transfer brought deleted, under the reservation, so nothing
        starts in them; :meth:`remove_created_profiles` removes them once it is released."""
        for name in sorted(self.created):
            mark_named_profile_deleted(self.root / "profiles" / name)
        self.tombstoned = sorted(self.created)

    def remove_created_profiles(self) -> None:
        """Remove tombstoned install profiles through ``hermes profile delete``'s own flow (services,
        multiplexer, identity, the owner wait), after the import released their ``gateway.lock``:
        removing a home whose lock this process holds fails on Windows and frees the lock on POSIX."""
        for name in self.tombstoned:
            home = self.root / "profiles" / name
            try:
                if get_profile_dir(name).resolve() == home.resolve():
                    profiles.delete_profile(name, yes=True)
                else:
                    # Under -p this is a nested copy, not the install's profile of that name.
                    _rmtree_with_retry(home, _rmtree_make_writable)
                print(f"  Removed profile {name} (the transfer brought it).")
            except ProfileIdentitySettlementPending as exc:  # the profile is gone; only its identity is not
                print(f"  Removed profile {name} (the transfer brought it). To finish: {exc.retry_command}")
            except (OSError, RuntimeError, ValueError) as exc:
                self.errors.append(f"  profiles/{name}: {exc}")
        if self.tombstoned and self.errors:
            print(f"\n  The restore did not finish. To put this agent back: hermes import {self.undo} --force --keep-host")

    def _clear_absent_host_files(self) -> list[str]:
        """A host file the archive does not carry keeps only its host-owned part."""
        config, env = self.root / "config.yaml", self.root / ".env"
        steps = [(f"profiles/{name}/auth.json", self.root / "profiles" / name / "auth.json")
                 for name in sorted(self.profiles)]
        problems = []
        for rel, target in [("auth.json", self.root / "auth.json"), *steps, ("config.yaml", config), (".env", env)]:
            if rel in self.rels or (target is not config and not _live(target)):
                continue
            try:
                if target is config:
                    # Even with no config on either side, a transferred .env can start a bot.
                    current = _live(config)
                    kept = merge_config({}, _yaml_map(current, "config.yaml"))
                    merged = self.bots_off(self.root, kept)
                    if current or merged:
                        atomic_config_replace(config, merged)
                elif target is env:
                    with _env_write_lock(env):
                        atomic_write_bytes(env, _merged_env_write(b"", _live(env)).data, preserve_owner=True)
                else:
                    _merge_auth_store(target, {}, None)
            except (OSError, ValueError, RuntimeError, YAMLError) as exc:
                problems.append(f"  {rel}: {exc}")
        return problems

    def _replaceable(self, parts: tuple[str, ...]) -> bool:
        """Whether a destination file the archive lacks goes."""
        if parts[0] == "profiles" and (len(parts) < 3 or parts[1] not in self.profiles):
            return False
        if parts[0] in _HOME_ENTRIES or (parts[0].startswith(".") and parts[0] not in _AGENT_DOTFILES):
            return False
        home = _home_parts(parts)
        return not (parts in _ROOT_HOST_FILES or _is_auth_store(parts) or self.skips(parts)
                    or home[0] in _RUNTIME_ENTRIES or home in _RUNTIME_FILES
                    or parts[-1].endswith(_DB_SUFFIXES) or _import_skipped("/".join(parts)))

    def _prune(self) -> int:
        """Remove what the archive does not carry. The walk is the backup's own: it never enters a
        linked folder and yields regular files only, so nothing behind a link is touched."""
        homes = {self.root, self.root / "profiles", *(self.root / "profiles" / n for n in self.profiles)}
        stale = {path: rel for path, rel in _iter_backup_files(self.root, self.root / "backups" / "none.zip")
                 if rel.as_posix() not in self.rels and self._replaceable(rel.parts)}
        for path, rel in stale.items():
            if sandbox := sandbox_location(path, rel.parts):
                remove_sandbox_file(sandbox)
            else:
                with _memory_store_lock(path):
                    path.unlink(missing_ok=True)
        for folder in sorted({p.parent for p in stale}, key=lambda p: len(p.parts), reverse=True):
            while folder not in homes and folder.is_dir() and not any(folder.iterdir()):
                folder.rmdir()
                folder = folder.parent
        return len(stale)


def _publish_profile_config(zf: zipfile.ZipFile, member: str, target: Path, mode: Optional[int], *,
                            policy: KeepHostImport) -> None:
    """A named profile's config.yaml, whole, with its bots switched off (``--messaging-off``)."""
    archive = _yaml_map(zf.read(member), "the backup's config.yaml")
    _write_config_member(zf, member, target, mode, archive, policy.bots_off(target.parent, archive))


def _publish_config(zf: zipfile.ZipFile, member: str, target: Path, mode: Optional[int], *,
                    policy: KeepHostImport) -> None:
    archive = _yaml_map(zf.read(member), "the backup's config.yaml")
    merged = merge_config(archive, _yaml_map(_live(target), "this agent's config.yaml"))
    _write_config_member(zf, member, target, mode, archive, policy.bots_off(target.parent, merged))


def _write_config_member(zf: zipfile.ZipFile, member: str, target: Path, mode: Optional[int],
                         archive: dict[str, Any], merged: dict[str, Any]) -> None:
    if merged == archive:
        _extract_member_atomically(zf, member, target, mode)
        return
    # The archive's own document (and its comments) with the host's sections written into it.
    with _generated_identity(target) as staged:
        _extract_member_atomically(zf, member, staged, mode)
        atomic_config_replace(staged, merged)


def _pausable(cron_jobs: Any, job: dict[str, Any]) -> bool:
    """A job that could fire: runnable and not finished (a recurring job in error still fires)."""
    return cron_jobs.is_job_runnable(job) and not (
        cron_jobs.is_terminal_job(job) and not cron_jobs._is_recoverable_error_job(job))


def _pause_store(stage: Path) -> tuple[list[str], list[dict[str, Any]]]:
    """Pause every job that could fire in the cron store under *stage* (a home with
    ``cron/jobs.json``) returning the names it paused and the complete records."""
    names = []
    with cron_jobs.use_cron_store(stage):
        # The repairs the receiver's due scan would make (an ``id`` older writers left out):
        # pause_job resolves the store by ``id``.
        rows = cron_jobs.load_jobs()
        if cron_jobs._normalize_due_scan_records(rows):
            cron_jobs.save_jobs(rows, replace=True)
        for job in cron_jobs.list_jobs(include_disabled=True):
            if _pausable(cron_jobs, job):
                cron_jobs.pause_job(job["id"], reason="Paused by the transfer: resume it to run it here",
                                    skip_missed=True)
                names.append(str(job.get("name") or job["id"]))
        rows = cron_jobs.load_jobs()
        if any(_pausable(cron_jobs, job) for job in rows):
            raise ValueError("A staged job is still runnable")
        return names, rows


@contextmanager
def paused_jobs_copy(jobs_file: Path, stage_parent: Path):
    """``(path, names)``: a copy of *jobs_file* with every job that could fire paused, for an
    archive that must never carry a runnable copy (``hermes backup --routines-paused``: a receiver
    older than ``--routines-paused`` restores the jobs as they are). The live store is untouched;
    the copy is removed on exit."""
    stage = stage_parent / f".routines-paused-{secrets.token_hex(4)}"
    staged = stage / "cron" / "jobs.json"
    try:
        staged.parent.mkdir(parents=True)
        from hermes_cli.backup_cron_store import _cron_store_lock
        from hermes_cli.backup_sqlite import _safe_copy_db
        with _cron_store_lock(jobs_file.parent.parent):
            shutil.copyfile(jobs_file, staged)
            runtime = jobs_file.with_name("runtime.db")
            if runtime.is_file() and not _safe_copy_db(runtime, staged.with_name(runtime.name)):
                raise OSError("Cannot snapshot the cron runtime for a paused transfer")
        names, rows = _pause_store(stage)
        # Older receivers need a self-contained jobs.json with the pause and run counters.
        cron_jobs._write_definitions_file(staged, rows)
        yield staged, names
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def routine_stores(files: list[tuple[Path, Path]]) -> list[tuple[Path, Path]]:
    """The ``cron/jobs.json`` of the root and of each profile among a backup's ``(path, rel)``."""
    return [entry for entry in files if _home_parts(entry[1].parts) == ("cron", "jobs.json")]


def write_paused_routines(zf: zipfile.ZipFile, jobs_files: list[tuple[Path, Path]], hermes_root: Path,
                          errors: list[str]) -> int:
    """``hermes backup --routines-paused``: archive each job store with every job that could fire
    paused; how many it paused. The live stores keep running: only the archive's copies are paused."""
    paused = 0
    for abs_path, rel_path in jobs_files:
        try:
            with paused_jobs_copy(abs_path, hermes_root / "backups") as (staged, names):
                _write_zip_file(zf, staged, str(rel_path))
                paused += len(names)
        except (OSError, ValueError) as exc:
            errors.append(f"{rel_path}: {exc}")
    return paused


def _publish_jobs(zf: zipfile.ZipFile, member: str, target: Path, mode: Optional[int], *,
                  policy: KeepHostImport, label: str) -> None:
    """A home's ``cron/jobs.json`` with every job that could fire paused (``--routines-paused``),
    the way ``hermes cron pause`` writes it, in a staged store before the journaled save: the
    home never holds a runnable copy, even for a tick from outside the gateway."""
    stage = target.parent.parent / f".keep-host-jobs-{secrets.token_hex(4)}"
    staged = stage / "cron" / "jobs.json"
    # The owner and mode the restore gives this file without the pause (the store's writer re-creates
    # the staged file 0600 as this process's user).
    owner, file_mode = _restored_file_metadata(target, mode)
    try:
        staged.parent.mkdir(parents=True)
        _extract_member_atomically(zf, member, staged, mode)
        if runtime := policy.cron_runtime_members.get(target.parent):
            _extract_member_atomically(zf, runtime, staged.with_name("runtime.db"), 0o600)
        names, rows = _pause_store(stage)
        # Publish through the store journal so a crash cannot separate the pause from its definition.
        with cron_jobs.use_cron_store(target.parent.parent), cron_jobs._jobs_lock():
            cron_jobs.save_jobs(rows, replace=True)
            _apply_restored_file_metadata(target, owner, file_mode)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    if names:
        policy.paused[label] = names


def _publish_auth(zf: zipfile.ZipFile, member: str, target: Path, mode: Optional[int], *, profile: bool) -> None:
    _merge_auth_store(target, _auth_store(zf.read(member)),
                      lambda store: _extract_member_atomically(zf, member, store, mode), profile=profile)


def _s6_slot(home: Path) -> Optional[str]:
    """The s6 slot whose gateway serves ``home`` and is up; None outside an s6 container."""
    if detect_service_manager() != "s6":
        return None
    slot = f"{S6_SERVICE_PREFIX}{profile_name_for_home(home) or 'default'}"
    try:
        return slot if get_service_manager().is_running(slot) else None
    except Exception as exc:  # health: allow BLE001 -- a failed probe refuses; it never means "not running"
        raise KeepHostRefused(f"could not tell whether the gateway ({slot}) is running: {exc}; "
                              "nothing was restored") from exc


@contextmanager
def gateway_paused(home: Path):
    """Hold the profile's s6-supervised gateway down for the restore, then start it again.

    The gateway drains its in-flight turns and exits (control-socket ``pause-for-update``); its
    slot is marked run-once first (``s6-svc -O``) so s6 does not relaunch it into the restore.
    Outside an s6 container this does nothing: ``hermes import`` keeps refusing a live gateway.
    """

    slot = _s6_slot(home)
    if slot is None:
        yield
        return
    manager = service_manager.S6ServiceManager()
    try:
        manager._run_svc("-O", "pause", slot)
        ack = control_socket.pause_gateway_for_update(home, timeout=8)
        if not (ack and (ack.get("pausing") or ack.get("already_stopping"))):
            raise OwnershipConflict("the gateway did not accept the pause; nothing was restored")
        print(f"Paused the gateway ({slot}) for the restore ...")
        if not profiles_remove.wait_profile_unowned(home, timeout=float(ack.get("drain_timeout") or 30) + 30):
            raise OwnershipConflict("the gateway is still finishing work; nothing was restored. Retry shortly")
        yield
    finally:
        try:
            manager.start(slot)
            print(f"Started the gateway ({slot}) again.")
        except (S6Error, OSError) as exc:
            print(f"{GATEWAY_DOWN_LINE}{slot}: {exc}\n  Start it with: hermes gateway start")


@contextmanager
def keep_host_import(args, zf: zipfile.ZipFile, members: list[str], prefix: str, root: Path,
                     external: Mapping[str, Path]):
    """The :class:`KeepHostImport` ``run_import`` restores with (None without ``--keep-host``), the
    profile's gateway drained around it. :class:`KeepHostRefused` means nothing was written."""
    if not getattr(args, "keep_host", False):
        if getattr(args, "messaging_off", False):
            raise KeepHostRefused("--messaging-off needs --keep-host")
        if getattr(args, "routines_paused", False):
            raise KeepHostRefused("--routines-paused needs --keep-host")
        yield None
        return
    policy = KeepHostImport(root, members, prefix, Path(args.zipfile).expanduser(), external, zf,
                            messaging_off=getattr(args, "messaging_off", False),
                            routines_paused=getattr(args, "routines_paused", False))
    policy.refuse_linked_folders()
    print("\nKeeping what this host set up (--keep-host):")
    print("\n".join(kept_summary(root)))
    with gateway_paused(root):
        yield policy
        policy.remove_created_profiles()

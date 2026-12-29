"""Receive agents (profiles) packed by :mod:`hermes_cli.profile_transfer` beside this machine's own.

Each one becomes a NEW profile under the name the sender chose; nothing that exists here is
replaced or merged into. It is built in a hidden staging directory beside ``profiles/`` and
published with one no-replace rename (:func:`publish_new`), so a name taken meanwhile loses cleanly and leaves nothing; before that rename:

- its messaging bots are switched off: every platform the gateway's own config loader would start
  for it (built-in or plugin, run in that profile's scope) gets ``platforms.<id>.enabled: false``,
  and a second load proves none still would; a bot token answers on one machine at a time, and the
  computer it came from still runs it;
- its scheduled jobs are paused (the transfer's ``_pause_store``), so a routine never runs twice;
- its ``.env`` loses the host-owned names (Nous sign-in, Tool Gateway, Hermes' own switches,
  ``messaging.host_env_key``): this machine provisions those itself;
- a ``multiplex_profiles`` switch from a sender's default profile is dropped.

Once published, the running gateway is asked to serve it now (as ``hermes profile create`` does);
the gateway is never restarted. :func:`remove_profiles` is the undo: the safe profile delete, for
exactly the names a transfer created.
"""

from __future__ import annotations

import contextlib
import io
import logging
import secrets
import json
import os
import shutil
import tarfile
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from hermes_cli.profile_transfer import MANIFEST

Log = Callable[[str], None]
#: Written into each profile a transfer creates: ``<run id>:<random token>``. The token and the
#: directory's identity (device + inode) are also kept in the run's import record; Undo removes a
#: profile only when all three still match, so a copy (clone, export, a profile made again under the
#: name) is never taken for it. Clone, export and transfer packing leave this file out.
MARKER = ".transferred-by"
#: Budgets for one run's archives, checked before anything is written.
MAX_EXPANDED_BYTES = 64 * 1024 ** 3
MAX_MEMBERS = 500_000
MANIFEST_MAX_BYTES = 1024 * 1024
_FREE_MARGIN = 256 * 1024 ** 2
_log = logging.getLogger(__name__)


class NameTaken(ValueError):
    """The name already belongs to an agent on this machine."""


@dataclass
class Received:
    created: list[dict[str, Any]] = field(default_factory=list)
    failed: list[dict[str, str]] = field(default_factory=list)
    messaging_off: dict[str, list[str]] = field(default_factory=dict)
    routines_paused: dict[str, int] = field(default_factory=dict)
    #: Bytes and members this run's archives expand to so far (not reported).
    expanded: int = 0
    members: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {"created": self.created, "failed": self.failed, "messaging_off": self.messaging_off,
                "routines_paused": self.routines_paused}


def machine_profile_names() -> list[str]:
    """Every name a new profile here cannot take: ``default`` and every directory under ``profiles/``
    (a hidden staging dir aside), listed or not: an unlisted leftover still blocks the rename."""
    from hermes_cli.profiles import _get_profiles_root
    root = _get_profiles_root()
    try:
        names = sorted(entry.name for entry in root.iterdir() if not entry.name.startswith("."))
    except FileNotFoundError:
        names = []
    return ["default", *names]


def _taken(canon: str) -> NameTaken:
    return NameTaken(f"This machine already has an agent called {canon}; nothing was written for it.")


def enabled_bots(home: Path) -> dict[str, str]:
    """``{platform id: label}`` for every messaging bot the gateway would start for the profile at
    *home* (:func:`_enabled_bots_here`), judged in a short-lived child process: loading the profile
    imports its plugins (and may start a plugin host), none of which may outlive the judgment in
    this dashboard, nor leave plugin platforms registered process-wide."""
    import subprocess
    import sys

    from hermes_cli._startup_fast import project_root_str
    root = project_root_str()
    done = subprocess.run([sys.executable, "-m", "hermes_cli.profile_transfer_receive", "--enabled-bots", str(home)],
                          cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=180, check=False)
    lines = done.stdout.strip().splitlines()
    if done.returncode != 0 or not lines:
        raise ValueError(f"Could not read which messaging bots it runs: {(done.stderr or '').strip()[-300:]}")
    found = json.loads(lines[-1])
    if not isinstance(found, dict):
        raise ValueError("Could not read which messaging bots it runs.")
    return {str(pid): str(label) for pid, label in found.items()}


def _enabled_bots_here(home: Path) -> dict[str, str]:
    """:func:`enabled_bots` in this process: the gateway's own config loader (``load_gateway_config``)
    in that profile's scope (its home, its ``.env`` as the secret source, its plugins), so built-in
    platforms, platform plugins and every env rule (tokens, ``env_enable_credentials``, legacy
    ``gateway.json``) count exactly as the gateway counts them. Inbound endpoints are not bots."""
    from agent.runtime_scope import bind_state, scope_for_profile
    from gateway.config import load_gateway_config
    from hermes_cli.backup_keep_host.messaging import _NOT_BOTS
    with bind_state(scope_for_profile(home), hydrate_secrets=False, terminal=False):
        config = load_gateway_config()
        from gateway.platform_registry import platform_registry
        found: dict[str, str] = {}
        for platform, platform_config in config.platforms.items():
            pid = getattr(platform, "value", str(platform))
            if not platform_config.enabled or pid in _NOT_BOTS:
                continue
            entry = platform_registry.get(pid)
            found[pid] = str((entry and (getattr(entry, "dashboard_label", "") or entry.label)) or pid.title())
    return found


def _switch_off(cfg: dict[str, Any], pids: list[str]) -> dict[str, Any]:
    """*cfg* with ``platforms.<id>.enabled: false`` for each of *pids*, the switch the Messaging page
    writes, and no ``enabled`` left in any other block the gateway merges (a later one would win)."""
    import copy

    from hermes_cli.backup_keep_host.messaging import _platform_blocks
    out = copy.deepcopy(cfg)
    for pid in pids:
        for block in _platform_blocks(out, pid):
            block.pop("enabled", None)
        if not isinstance(out.get("platforms"), dict):
            out["platforms"] = {}
        if not isinstance(out["platforms"].get(pid), dict):
            out["platforms"][pid] = {}
        out["platforms"][pid]["enabled"] = False
    return out


def _bots_off(home: Path) -> list[str]:
    """Switch off every messaging bot the gateway would start for the staged profile at *home*
    (:func:`enabled_bots`, built-in or plugin), then load it again to prove none still would; the
    labels of the ones switched off. One the config switch cannot stop (an env rule that outvotes
    it) fails this agent: it never arrives with a bot running."""
    from hermes_cli.config import atomic_config_replace
    from hermes_cli.config_backend import config_exists, read_config_doc
    config = home / "config.yaml"
    cfg = (read_config_doc(config) if config_exists(config) else None) or {}
    if not isinstance(cfg, dict):
        raise ValueError("Its config.yaml is not a settings map.")
    bots = enabled_bots(home)
    if not bots:
        return []
    cfg = _switch_off(cfg, sorted(bots))
    atomic_config_replace(config, cfg)
    still = enabled_bots(home)
    # The deployment relay suppresses direct adapters in the first config load.
    # Once it is off, disable newly revealed bots too, then verify once more.
    # A bot seen in both loads is genuinely unswitchable: fail closed as before.
    if still and "relay" in bots and bots.keys().isdisjoint(still):
        atomic_config_replace(config, _switch_off(cfg, sorted(still)))
        bots.update(still)
        still = enabled_bots(home)
    if still:
        raise ValueError(f"Its messaging bots could not be switched off: {', '.join(sorted(still.values()))}.")
    return [bots[pid] for pid in sorted(bots)]


def _pause_routines(home: Path) -> int:
    from hermes_cli.backup_keep_host.policy import _pause_store
    return len(_pause_store(home)) if (home / "cron" / "jobs.json").is_file() else 0


def _drop_host_env(home: Path) -> None:
    from hermes_cli.profile_transfer import read_env_text, without_host_env
    env = home / ".env"
    if not env.is_file():
        return
    text = read_env_text(env)
    kept = without_host_env(text)  # an older sender's pack may still carry them
    if kept != text:
        fd = os.open(env, os.O_WRONLY | os.O_TRUNC)
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            out.write(kept)


def _check_budget(inner: tarfile.TarFile, root: str, result: Received, target_dir: Path) -> None:
    """Refuse (before writing) an agent whose archive would take the run past its expanded-size or
    member budget, or past the free space where it is extracted."""
    size = count = 0
    for member in inner:
        count += 1
        size += max(member.size, 0)
        if result.members + count > MAX_MEMBERS or result.expanded + size > MAX_EXPANDED_BYTES:
            raise ValueError(f"The transfer's archive for {root} is larger than one transfer may unpack.")
    free = shutil.disk_usage(target_dir).free
    if size + _FREE_MARGIN > free:
        raise ValueError(f"Not enough free space for {root}: it needs {size // 2**20} MB, "
                         f"{free // 2**20} MB are free.")
    result.expanded += size
    result.members += count


def _extract_one(outer: tarfile.TarFile, root: str, staging_root: Path, result: Received) -> Path:
    """The tree of *root*'s inner archive, extracted under *staging_root* within the run's budget."""
    from hermes_cli.archive_safe import safe_extract_targz
    member = outer.getmember(f"{root}.tar.gz")
    if member.size + _FREE_MARGIN > shutil.disk_usage(staging_root).free:
        raise ValueError(f"Not enough free space to receive {root}.")
    source = outer.extractfile(member) if member.isfile() else None
    if source is None:
        raise ValueError(f"The transfer holds no agent {root}.")
    inner = staging_root / ".inner.tar.gz"
    with source, inner.open("wb") as out:
        shutil.copyfileobj(source, out)
    with tarfile.open(inner, "r:gz") as listed:
        _check_budget(listed, root, result, staging_root)
    tree = staging_root / "tree"
    tree.mkdir()
    safe_extract_targz(inner, tree, allow_symlinks=True)
    inner.unlink()
    dirs = [entry for entry in tree.iterdir() if entry.is_dir() and not entry.is_symlink()]
    if len(dirs) != 1 or len(list(tree.iterdir())) != 1:
        raise ValueError(f"The transfer's archive for {root} must hold exactly one folder.")
    return dirs[0]


def _rename_noreplace(src: Path, dst: Path) -> bool:
    """``renameat2(RENAME_NOREPLACE)`` where the kernel and filesystem have it: True once renamed,
    FileExistsError when *dst* exists in any form (an empty dir too), False where unsupported."""
    import ctypes
    import errno
    import sys
    if not sys.platform.startswith("linux"):
        return False
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        renameat2 = libc.renameat2
    except (OSError, AttributeError):
        return False
    at_fdcwd, rename_noreplace = -100, 1
    if renameat2(at_fdcwd, os.fsencode(src), at_fdcwd, os.fsencode(dst), rename_noreplace) == 0:
        return True
    err = ctypes.get_errno()
    if err in (errno.ENOSYS, errno.EINVAL, errno.ENOTSUP, getattr(errno, "EOPNOTSUPP", errno.ENOTSUP)):
        return False
    raise OSError(err, os.strerror(err), str(dst))


def publish_new(staging: Path, profile_dir: Path, exists_error: Callable[[], Exception]) -> None:
    """Publish *staging* as *profile_dir* only if nothing is there, not even an empty directory made
    after the name check (a plain rename would replace that): a no-replace rename where the OS has one,
    else a refusal when the destination exists at all, then ``publish_staging``'s rename and race rules."""
    from hermes_cli.profiles_initialization import publish_staging
    try:
        if _rename_noreplace(staging, profile_dir):
            return
    except FileExistsError as exc:
        raise exists_error() from exc
    if os.path.lexists(profile_dir):
        raise exists_error()
    publish_staging(staging, profile_dir, exists_error)


def _own_chats(staged: Path, source: str, canon: str) -> None:
    """Stamp the copied chats with the agent's new name: a chat stays resumable only by the profile
    its ``profile_name`` names (or none), and the copy still names its source profile. The same rekey
    ``hermes profile rename`` runs, on the staged copy's own store, which nothing serves yet.

    Routing already under the new name's namespace is another source agent's (a multiplexed gateway
    records every agent it serves in one store: copying ``default`` as ``main`` finds the source's
    own ``main`` there); it is dropped first, never mistaken for a collision with this agent."""
    from persistence_assembly import open_persistence, profile_scope, store_exists
    scope = profile_scope(home=staged)
    if source == canon or not store_exists(scope):
        return
    store = open_persistence(scope)
    try:
        store.profile_identity.purge_profile(canon, routes_only=True)
        store.profile_identity.rekey_profile(source, canon)
    finally:
        store.close()


def _hold_cache_media(staged: Path, hold: Path) -> list[tuple[Path, str]]:
    """Set aside the chat media under the staged ``cache/`` (the kept subdirs of
    :func:`~hermes_cli.profile_transfer.media_dirs`) before the import's cleanup drops ``cache/``."""
    from hermes_cli.profile_transfer import media_dirs
    held: list[tuple[Path, str]] = []
    for rel in media_dirs():
        source = staged / rel
        if rel.startswith("cache/") and source.is_dir() and not source.is_symlink():
            target = hold / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            source.rename(target)
            held.append((target, rel))
    return held


def _restore_cache_media(held: list[tuple[Path, str]], staged: Path) -> None:
    for source, rel in held:
        target = staged / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        source.rename(target)


def _windows_file_pairs(staged_dir: Path, old_dir: str, new_dir: Path) -> dict[str, str]:
    """``{<old_dir>\\a\\b.png: <new_dir>/a/b.png}`` for every file under *staged_dir*."""
    if not staged_dir.is_dir() or staged_dir.is_symlink():
        return {}
    pairs: dict[str, str] = {}
    for path in staged_dir.rglob("*"):
        if path.is_file() and not path.is_symlink():
            parts = path.relative_to(staged_dir).parts
            pairs["\\".join((old_dir, *parts))] = str(new_dir.joinpath(*parts))
    return pairs


def _rehome_media(staged: Path, homes: list[str], published: Path) -> None:
    """Point what the copied store says about the sender's home at the profile's new home,
    *published*: its chats' media paths (``@image:<old home>/images/...`` and the other
    :func:`~hermes_cli.profile_transfer.media_dirs`; only paths under a media directory of a home
    the sender listed change, the media came with it) in every stored copy of a message, and the
    home its frozen config credentials were stamped by, so a resumed chat runs there."""
    from persistence_assembly import open_persistence, profile_scope, store_exists

    from hermes_cli.profile_transfer import media_dirs
    scope = profile_scope(home=staged)
    if not homes or not store_exists(scope):
        return
    # The home as the cloud machine will resolve it (``profile_scope`` resolves symlinks): a frozen
    # credential reference naming the unresolved path is refused there.
    published = published.parent.resolve() / published.name
    pairs: dict[str, str] = {}
    for home in homes:
        base = str(home).rstrip("/\\")
        for rel in media_dirs():
            for sep in ("/", "\\"):
                pairs[f"{base}{sep}{rel.replace('/', sep)}{sep}"] = f"{published / rel}{os.sep}"
            if "\\" in base:
                # A Windows home written with ``/`` (bare, or in a ``file:///C:/...`` URI) moves by its
                # directory. Written with ``\\``, each file the transfer brought is named whole: the
                # new home separates with ``/`` all along, and where a path ends in free text (a space
                # in a folder name, the next path) is only known from the files themselves.
                forward = f"{base.replace(chr(92), '/')}/{rel}/"
                pairs[forward] = pairs[f"/{forward}"] = f"{published / rel}{os.sep}"
                pairs.update(_windows_file_pairs(staged / rel, f"{base}\\{rel.replace('/', chr(92))}", published / rel))
    # The staged copy's own store, which nothing serves yet (published only after this).
    store = open_persistence(scope)
    try:
        store.profile_identity.rehome_paths(pairs, {str(home): str(published) for home in homes})
    finally:
        store.close()


def receive_one(outer: tarfile.TarFile, root: str, name: str, result: Received, log: Log, run_id: str = "",
                persist: Optional[Callable[[Received], None]] = None, homes: Optional[list[str]] = None) -> None:
    """Add the transfer's agent *root* here as profile *name* (see the module docstring). Its entry
    (name and marker token, ``pending``) is in *result* and *persist*ed BEFORE it is published, so
    an Undo after this process dies mid-publish still finds it; it loses ``pending`` once published,
    and is dropped again when publishing fails (nothing was written)."""
    from hermes_cli import profiles
    from hermes_cli.gateway_multiplex_served import notify_multiplexer_profiles_changed
    from hermes_cli.profile_provision import _create_lock
    from hermes_cli.profiles_initialization import prepare_imported_tree
    from hermes_constants import clear_named_profile_deleted
    canon = profiles._canon_valid(name)
    if canon == "default":
        raise NameTaken("default is this machine's own agent; choose another name.")
    profile_dir = profiles.get_profile_dir(canon)
    if os.path.lexists(profile_dir):
        raise _taken(canon)
    profile_dir.parent.mkdir(parents=True, exist_ok=True)
    with _create_lock(canon), tempfile.TemporaryDirectory(
            prefix=f".{canon}.staging-", dir=profile_dir.parent, ignore_cleanup_errors=True) as staging_root:
        staged = _extract_one(outer, root, Path(staging_root), result)
        held = _hold_cache_media(staged, Path(staging_root) / "media-hold")
        prepare_imported_tree(staged)  # drops cache/ (runtime state) as a profile import does
        _restore_cache_media(held, staged)
        _drop_host_env(staged)  # before the bots are judged: the host's own switches never count
        off, paused = _bots_off(staged), _pause_routines(staged)
        profiles._strip_multiplex_flag(staged / "config.yaml")
        _own_chats(staged, root, canon)
        _rehome_media(staged, list(homes or []), profile_dir)
        token = secrets.token_hex(16)
        (staged / MARKER).write_text(f"{run_id}:{token}", encoding="utf-8")
        entry: dict[str, Any] = {"root": root, "name": canon, "token": token, "identity": None, "pending": True}
        result.created.append(entry)
        try:
            if persist is not None:
                persist(result)
            publish_new(staged, profile_dir, lambda: _taken(canon))  # the name check that counts
        except BaseException:
            result.created.remove(entry)
            raise
    clear_named_profile_deleted(profile_dir)
    identity = profile_dir.stat()
    entry["identity"] = [identity.st_dev, identity.st_ino]
    del entry["pending"]
    if off:
        result.messaging_off[canon] = off
    if paused:
        result.routines_paused[canon] = paused
    log(f"Added {canon}" + (f" (bots switched off: {', '.join(off)})" if off else "")
        + (f" ({paused} routine(s) paused)" if paused else ""))
    notify_multiplexer_profiles_changed(canon)  # served now; the periodic rescan is the fallback


def read_manifest(outer: tarfile.TarFile) -> dict[str, Any]:
    member = outer.getmember(MANIFEST)
    if member.size > MANIFEST_MAX_BYTES:
        raise ValueError("The transfer's list of agents is too large.")
    source = outer.extractfile(member)
    manifest = json.loads(source.read(MANIFEST_MAX_BYTES + 1)) if source is not None else None
    if not isinstance(manifest, dict) or not isinstance(manifest.get("profiles"), list):
        raise ValueError("The transfer has no readable list of agents.")
    return manifest


def receive_profiles(archive: Path, wanted: list[tuple[str, str]], log: Log, *,
                     on_change: Optional[Callable[[Received], None]] = None, run_id: str = "",
                     result: Optional[Received] = None) -> Received:
    """Add each ``(root, name)`` of *wanted* from the transfer *archive* into *result* (a caller's
    own, so what was added survives an error after it). One that fails is listed in ``failed`` and
    leaves nothing; the ones before and after it are still added."""
    result = Received() if result is None else result
    with tarfile.open(archive, "r:") as outer:
        entries = [entry for entry in read_manifest(outer)["profiles"] if isinstance(entry, dict)]
        roots = {str(entry.get("root")) for entry in entries}
        homes = {str(entry.get("root")): [str(h) for h in entry.get("homes") or [] if isinstance(h, str)]
                 for entry in entries if isinstance(entry.get("homes"), list)}
        for root, name in wanted:
            try:
                if root not in roots:
                    raise ValueError(f"The transfer holds no agent {root}.")
                receive_one(outer, root, name, result, log, run_id, on_change, homes.get(root))
            except Exception as exc:  # health: allow BLE001 -- one agent's failure (a malformed config.yaml too) stays its own; logged
                if not isinstance(exc, (OSError, ValueError, KeyError, tarfile.TarError)):
                    _log.exception("Adding transferred agent %s failed", name)
                result.failed.append({"root": root, "name": name, "error": str(exc) or type(exc).__name__})
                log(f"Could not add {name}: {exc}")
            if on_change is not None:
                on_change(result)
    return result


def _created_by(profile_dir: Path, run_id: str, entry: dict[str, Any]) -> bool:
    """The profile at *profile_dir* is the very one run *run_id* created (*entry*, its record): the
    marker holds that run's token and the directory is the one it published, not a copy. An entry
    recorded just before publishing (the run stopped before it noted the directory) is matched by
    its marker alone: the token is secret to this run, and clone, export and packing leave it out."""
    try:
        marker = (profile_dir / MARKER).read_text(encoding="utf-8-sig").strip()
        identity = profile_dir.stat()
    except OSError:
        return False
    token = str(entry.get("token") or "")
    if not token or marker != f"{run_id}:{token}":
        return False
    recorded = entry.get("identity")
    return recorded is None or [identity.st_dev, identity.st_ino] == list(recorded)


def remove_profiles(created: list[dict[str, Any]], log: Log, run_id: str = "") -> tuple[list[str], list[dict[str, str]]]:
    """Delete exactly the profiles run *run_id* created (*created*, its record entries), through the
    safe profile delete; ``(removed, failed)``. A name already gone counts as removed; one that now
    holds any other profile (renamed away, cloned or made again since) is left alone, listed as failed."""
    from hermes_cli import profiles
    removed: list[str] = []
    failed: list[dict[str, str]] = []
    for entry in created:
        name = str(entry.get("name"))
        profile_dir = profiles.get_profile_dir(name)
        if not profile_dir.exists():
            removed.append(name)
            continue
        if not _created_by(profile_dir, run_id, entry):
            failed.append({"name": name, "error": "This agent is no longer the one the transfer added; it was kept."})
            log(f"Kept {name}: not the agent this transfer added")
            continue
        printed = io.StringIO()
        try:
            with contextlib.redirect_stdout(printed):
                profiles.delete_profile(name, yes=True)
            removed.append(name)
            log(f"Removed {name}")
        except (OSError, ValueError, RuntimeError) as exc:
            if not profile_dir.exists():  # its files are gone; only bookkeeping lagged
                removed.append(name)
                log(f"Removed {name} ({exc})")
                continue
            failed.append({"name": name, "error": str(exc)})
            log(f"Could not remove {name}: {exc}")
    return removed, failed


if __name__ == "__main__":  # the child :func:`enabled_bots` runs: ``--enabled-bots <home>``
    import sys as _sys
    if len(_sys.argv) == 3 and _sys.argv[1] == "--enabled-bots":
        print(json.dumps(_enabled_bots_here(Path(_sys.argv[2]))))
    else:
        raise SystemExit("usage: python -m hermes_cli.profile_transfer_receive --enabled-bots <home>")

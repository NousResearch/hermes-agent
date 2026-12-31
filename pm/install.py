"""ensure(): make the installed state match the lockfile for a package,
and hand back its composed environment."""

from __future__ import annotations

import json
import logging
import os
import shutil
import threading
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from pm import paths
from pm.artifact_mirror import resolve_artifacts
from pm.downloader import DownloadPaused, ProgressFn
from pm.environments import remember_inherited_path
from pm.filesystem import native, remove_tree, retry_held
from pm.lock import Facts, Lockfile
from pm.lookup import shared
from pm.nix_admission import REMEDY as NIX_REMEDY, NixPackage, nix_package
from pm.package import (
    InstallBusy, InstallError, Package, Runner, StatePackage, application_control_remedy, compose_env,
    denied_entry_remedy, denied_store_entry,
)
from pm.plugin_inputs import Candidates, Members, PluginInput, Selection, StagedUpdate
from pm.registry import get_package, walk
from pm.store import (Store, current_target, digest_matches, entry_component, fetch_entry_name,
                      matching_tree_digest, merge_tree, tree_digest)

LOG = logging.getLogger(__name__)

# ``progress(stage, done, total, label)`` reports download/unpack/verify;
# multi-archive labels follow lockfile order.


def _prepare_artifacts(package, store, scratch, artifacts, version, target, *,
                       progress=None, pause_event=None, download_progress=None):
    def tick(done, total, ranges):
        if progress is not None:
            active = next(reversed(ranges))
            index = next(i for i, artifact in enumerate(artifacts) if artifact["url"] == active)
            label = f"{index + 1}/{len(artifacts)}" if len(artifacts) > 1 else ""
            progress("download", done, total, label)
        if download_progress is not None:
            download_progress(done, total, ranges)

    staged = scratch / "tree"
    archives = store.fetch_many(artifacts, scratch, progress=tick, pause_event=pause_event)
    for index, archive in enumerate(archives):
        if pause_event is not None and pause_event.is_set():
            raise DownloadPaused("install paused")
        if progress is not None:
            label = f"{index + 1}/{len(artifacts)}" if len(artifacts) > 1 else ""
            progress("unpack", 0, 0, label)
        # unpack empties its destination; extract additional archives separately.
        destination = staged if index == 0 else scratch / f"extra-{index}"
        package.unpack(archive, destination, target)
        if index:
            merge_tree(destination, staged)
    package.stage(store, staged, version, target)
    return staged


def _lockfile() -> Lockfile:
    return Lockfile(paths.lockfile_path())


def _facts() -> Facts:
    return Facts(paths.facts_path())


def _store() -> Store:
    return Store(paths.store_root())


def _heal_exec_bit(binary: Path, *, heal: bool = True) -> bool:
    """Store entries staged from archives that drop the exec bit sit at 0644 and fail every
    launch with PermissionError. Modes are not part of the pinned digest, so restore it in place;
    an entry we cannot chmod (sealed store), or may not (``heal=False``), is treated as not
    installed."""
    if os.name == "nt" or os.access(binary, os.X_OK):
        return True
    if not heal:
        return False
    try:
        binary.chmod(binary.stat().st_mode | 0o111)
    except OSError:
        return False
    return os.access(binary, os.X_OK)


def _installed_location(package: Package, lockfile: Lockfile, target: str, *,
                        verify: bool = False, allow_outdated: bool = False,
                        roots: tuple[Path, ...] | None = None, heal: bool = True,
                        root_facts: dict[Path, Facts] | None = None):
    """Prefer the current pin. An explicit read may retain a prior PM install. ``heal=False``
    keeps the lookup read-only (scripts/tool_store_pins.py asks it about a store it must not touch).
    ``root_facts`` maps each root to its already-read facts, for a caller looking up many packages."""
    search_roots = dict.fromkeys(roots if roots is not None else (paths.store_root(), paths.writable_store_root()))
    primary = paths.store_root() if root_facts is None else None
    fallback = None
    for root in search_roots:
        store = Store(root)
        if root_facts is not None:
            if root not in root_facts:
                root_facts[root] = Facts(root / "facts.json")
            facts = root_facts[root]
        else:
            facts = _facts() if root == primary else Facts(root / "facts.json")
        # Every row may hold the exact pin, but only the selected (first) row may be the outdated
        # fallback, never an older pin another install keeps; a later root's fallback still
        # replaces it, as before.
        outdated = None
        for index, fact in enumerate(facts.variants(package.name)):
            chosen = facts.selected(package.name, fact)
            if not chosen.installed(package.name, None, store.root):
                continue
            binary = package.binary(store.entry(fact["entry"]), target)
            if binary is not None and not binary.is_file():
                continue
            if binary is not None and target == shared("target", current_target) and not _heal_exec_bit(binary, heal=heal):
                continue
            if verify and not _entry_verified(package, fact, store, target):
                continue
            if chosen.installed(package.name, lockfile.version(package.name), store.root,
                                _identity(lockfile, package.name, target)):
                return chosen, store
            if (allow_outdated and index == 0 and fact.get("target") == target
                    and fact.get("artifacts") and fact.get("digest")):
                outdated = chosen, store
        fallback = outdated or fallback
    return fallback


@dataclass(frozen=True)
class InstalledPackage:
    path: Path
    version: str
    binary: Path | None


def installed_package(name: str, *, allow_outdated: bool = False) -> InstalledPackage | None:
    """Read the selected PM entry without installing or changing its facts."""
    package = get_package(name)
    if package.internal:
        raise ValueError(f"{name} is internal PM tooling, not an application package")
    target = current_target()
    if package.native_abi_reason(target):
        return None
    location = _installed_location(package, _lockfile(), target, allow_outdated=allow_outdated)
    if location is None:
        return None
    facts, store = location
    fact = facts.get(name)
    entry = store.entry(fact["entry"])
    binary = package.binary(entry, target)
    # Callers execute and compare these paths outside PM: the ordinary spelling, not the store's.
    return InstalledPackage(Path(native(entry)), fact["version"],
                            Path(native(binary)) if binary is not None else None)


def uv_launcher(name: str) -> Path | None:
    """PM's installed ``uv``/``uvx`` for a user-declared MCP stdio ``command:``, so a bare
    ``uvx`` server runs the packaged uv, never the user's. Read-only; Hermes's own Python
    work still goes through PM operations, not this executable."""
    if name not in ("uv", "uvx"):
        raise ValueError(f"{name!r} is not a uv launcher")
    package = get_package("uv")
    target = current_target()
    location = _installed_location(package, _lockfile(), target)
    if location is None:
        return None
    facts, store = location
    binary = package.binary(store.entry(facts.get("uv")["entry"]), target)
    launcher = binary.with_name(name + binary.suffix) if binary is not None else None
    return Path(native(launcher)) if launcher is not None and launcher.is_file() else None


def _identity(lockfile: Lockfile, name: str, target: str):
    """The identity the lock currently pins for `name` on `target`:
    (target, tuple(artifact sha256s)) — or None when the lock pins no
    artifacts (nothing digest-bound to compare)."""
    artifacts = resolve_artifacts(lockfile.artifacts(name, target), target)
    if not artifacts:
        return None
    return (target, tuple(a["sha256"] for a in artifacts))


def lazy_installs_allowed() -> bool:
    """Policy: may pm install things on demand right now?

    HERMES_DISABLE_LAZY_INSTALLS is an internal bridge var set by the
    official Docker image and the hermetic test harness. The user-facing
    setting is security.allow_lazy_installs in config.yaml; a config
    system that fails to load counts as ALLOWED only when hermes_cli is
    genuinely absent (bootstrap) — config errors fail closed.
    """
    import os

    if os.environ.get("HERMES_DISABLE_LAZY_INSTALLS", "").strip().lower() in (
        "1",
        "true",
        "yes",
    ):
        return False
    try:
        from hermes_cli.config import cfg_get, load_config_readonly, require_readable_config_before_write
    except ModuleNotFoundError as exc:
        return exc.name == "hermes_cli.config" or "hermes_cli.config".startswith(f"{exc.name}.")
    except ImportError:
        return False
    try:
        # The normal loader falls back to defaults on invalid YAML. A broken
        # security policy must not grant permission to acquire dependencies.
        require_readable_config_before_write()
        return cfg_get(load_config_readonly(), "security", "allow_lazy_installs", default=True) is True
    except Exception:
        return False


def enabled_extras() -> list[str]:
    """The venv extras recorded in the installed state."""
    fact = Facts(paths.runtime_facts_path()).get("venv") or _facts().get("venv") or {}
    return list(fact.get("extras", []))


def is_installed(name: str) -> bool:
    package, target = get_package(name), current_target()
    return package.native_abi_reason(target) is None and _installed_location(package, _lockfile(), target) is not None


def sealed() -> bool:
    """Sealed = bundled LAYOUT only: the store sits beside the bundle
    manifest and is read-only as shipped."""
    return (paths.store_root().parent / "manifest.json").is_file()


def _refuse_lazy(name: str, what: str) -> InstallError:
    from pm import receipt

    error = InstallError(
        name,
        f"not installed and lazy installs are disabled: {what}",
        "enable security.allow_lazy_installs or run `hermes pm install`",
    )
    receipt.record_refusal("lazy-install", str(error))
    return error


def _remove_entry(store: Store, entry_name: str, *, attempts: int = 5) -> None:
    """Remove a replaced or failed entry, retrying transient Windows holds.

    Corruption may leave a file where the directory belonged. Failure
    must propagate so recovery never claims to have removed surviving bytes.
    """
    import time

    entry = store.entry(entry_component(entry_name))
    for attempt in range(attempts):
        try:
            if entry.is_symlink() or not entry.is_dir():
                entry.unlink(missing_ok=True)
            else:
                remove_tree(entry)
            return
        except FileNotFoundError:
            return
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.2 * (attempt + 1))


_SET_ASIDE_PREFIX = ".reclaim-"


def _discard_entry(store: Store, entry_name: str) -> None:
    """Drop a tree a finished publish or restore left behind as garbage.

    A running Hermes process can keep the replaced interpreter's DLLs mapped
    far past the retry window, and failing here reports a completed install
    as broken (#124807). Windows still allows renaming a tree with mapped
    images, so it moves to a `.reclaim-*` name: its slot is free for the next
    publish, no restore ever picks it up, and the next install or
    `hermes pm gc` deletes it once the hold is gone.
    """
    import uuid

    try:
        _remove_entry(store, entry_name)
        return
    except OSError as e:
        error = e
    try:
        store.entry(entry_name).rename(store.entry(f"{_SET_ASIDE_PREFIX}{uuid.uuid4().hex}"))
    except OSError:
        LOG.warning("could not remove or set aside %s: %s", entry_name, error)
        return
    LOG.warning("%s is still in use (%s); set aside for the next install or `hermes pm gc`",
                entry_name, error)


def _reclaim_set_aside(store: Store) -> int:
    """Delete set-aside trees whose hold is gone; the caller holds the store lock."""
    removed = 0
    for item in sorted(store.root.glob(f"{_SET_ASIDE_PREFIX}*")):
        try:
            _remove_entry(store, item.name, attempts=1)
        except OSError:
            continue
        removed += 1
    return removed


def _remove_downloads(store: Store, artifacts: list[dict]) -> None:
    """Release this package's archives after publication, under its store lock."""
    for artifact in artifacts:
        _discard_entry(store, fetch_entry_name(artifact["sha256"]))


def _entry_verified(package: Package, fact: dict, store: Store, target: str) -> bool:
    """Explicit installs re-check realized bytes; startup keeps its cheap facts check."""
    entry = store.entry(fact["entry"])
    try:
        return not package.verify(entry, target) and digest_matches(entry, fact.get("digest"))
    except OSError:
        return False


def _restore_previous_entry(store: Store, entry, previous) -> None:
    """Keep both versions recoverable until the restore rename succeeds."""
    import uuid

    displaced = store.entry(f".displaced-{uuid.uuid4().hex}")
    had_entry = entry.exists() or entry.is_symlink()
    if had_entry:
        retry_held(lambda: entry.rename(displaced))
    try:
        retry_held(lambda: previous.rename(entry))
    except BaseException:
        if had_entry:
            retry_held(lambda: displaced.rename(entry))
        raise
    if had_entry:
        _discard_entry(store, displaced.name)


def _carry_over_untracked(facts, package, entry, previous_entry) -> bool:
    """Copy user-installed files a republish's tarball does not contain into the
    fresh entry (#162474).

    Carry-over applies only to a published entry whose fact row proves it was
    realized and no longer matches its recorded digest: a directory without a
    fact (an unproven or foreign tree) is replaced wholesale, and an entry that
    still matches its digest keeps only what the tarball ships — a pruned
    archive must not carry its removed files as user content. Paths the tarball
    ships stay authoritative; symlinks copy as symlinks, never resolved.
    ``facts`` is None for a stage, which has no commit point and skips
    carry-over. The copy stays inside the store until the discard, so a failure
    rolls back cleanly. A per-item copy failure is logged and skipped, never
    raised: the unreadable content stays in the set-aside tree, so nothing is
    lost and a broken carry-over never aborts a completed republish.
    Returns whether anything was carried.
    """
    if not previous_entry.is_dir() or facts is None:
        return False
    entry_name = previous_entry.name.removeprefix(".previous-").removeprefix("stage-")
    row = next((fact for fact in facts.variants(package.name) if fact.get("entry") == entry_name),
               None)
    if row is None or digest_matches(previous_entry, row.get("digest")):
        return False

    preserved: list[Path] = []

    def carry(relative: Path) -> None:
        try:
            source = previous_entry / relative
            if relative == Path(".pm-stage-pin.json"):
                return
            if source.is_symlink():
                (entry / relative.parent).mkdir(parents=True, exist_ok=True)
                if not (entry / relative).exists() and not (entry / relative).is_symlink():
                    os.symlink(os.readlink(source), entry / relative)
                    preserved.append(relative)
                return
            if not (entry / relative).exists() and not (entry / relative).is_symlink():
                (entry / relative.parent).mkdir(parents=True, exist_ok=True)
                if source.is_dir():
                    shutil.copytree(source, entry / relative, symlinks=True)
                else:
                    shutil.copy2(source, entry / relative)
                preserved.append(relative)
                return
            if source.is_dir() and (entry / relative).is_dir():
                for child in sorted(source.iterdir()):
                    carry(relative / child.name)
        except OSError as e:
            LOG.warning("%s: could not carry over %s across republish: %s",
                        package.name, relative, e)

    for item in sorted(previous_entry.iterdir()):
        carry(Path(item.name))
    if preserved:
        LOG.info("%s: preserved user-installed content across republish: %s",
                 package.name, ", ".join(str(relative) for relative in preserved))
    return True


@contextmanager
def _publish_entry(package, store, staged, entry, previous_entry, target):
    """Keep rollback live through the caller's native facts commit, if any."""
    kept_live = False
    if entry.exists() or entry.is_symlink():
        try:
            retry_held(lambda: entry.rename(previous_entry))
        except OSError as rename_error:
            try:
                matches_staged = (not package.verify(entry, target)
                                  and tree_digest(entry) == tree_digest(staged))
            except OSError:
                raise rename_error
            if not matches_staged:
                raise
            LOG.warning("%s entry is in use but already matches the staged bytes; keeping it live",
                        package.name)
            kept_live = True
    try:
        if not kept_live:
            store.publish(staged, entry.name)
        reason = package.verify(entry, target)
        if reason:
            raise InstallError(package.name, f"published entry failed verification: {reason}",
                               application_control_remedy(target, reason))
        yield
    except BaseException:
        if previous_entry.exists():
            _restore_previous_entry(store, entry, previous_entry)
        raise
    if previous_entry.exists():
        _discard_entry(store, previous_entry.name)


def _settle_previous_entry(package, store, entry, previous_entry, previous, target) -> None:
    """Finish or undo a publication an earlier install left behind."""
    if not previous_entry.exists():
        return
    # Facts commit last. Stages have no host-side commit record, so
    # an interrupted stage always restores its prior usable bytes.
    if (previous and previous.get("entry") == entry.name
            and _entry_verified(package, previous, store, target)):
        _discard_entry(store, previous_entry.name)
    else:
        _restore_previous_entry(store, entry, previous_entry)


def _settle_previous_entry_naming_lockout(package, store, entry, previous_entry, previous, target) -> None:
    """``_settle_previous_entry``; it renames the entry too, so a lockout names the same fix."""
    try:
        _settle_previous_entry(package, store, entry, previous_entry, previous, target)
    except PermissionError as e:
        if (denied := denied_store_entry(e, store.root)) is None:
            raise
        raise InstallError(package.name, f"could not settle an interrupted install: {e}",
                           denied_entry_remedy(denied)) from e


def _entry_current(package, lockfile, facts, store, entry, previous, version, pin, target) -> bool:
    if facts is not None:
        return previous is not None and facts.installed(
            package.name, version, store.root, _identity(lockfile, package.name, target)
        ) and _entry_verified(package, previous, store, target)
    try:
        recorded = (entry / ".pm-stage-pin.json").read_text(encoding="utf-8-sig")
    except OSError:
        recorded = None
    return recorded == pin and not package.verify(entry, target)


def _refresh_recorded_env(package, facts, store, entry, previous, target, *, select=False) -> None:
    """An entry's env is derived from the package code, not its bytes: when the code changes it (a
    variable renamed or retired), re-record it so stores installed earlier match what admission
    compares against. The recorded digest still vouches for the bytes, so nothing is re-fetched.
    ``select`` re-records it regardless, making this pin the store's selection again. In the shared
    writable store a pin this checkout does not own yet is re-recorded too: depending on a row makes
    it an owner, or another checkout's upgrade drops the row and gc deletes the entry (#149497).
    A build-owned store (``prepare_tools``) keeps its facts byte-identical on a hit."""
    from pm.lock import install_owner

    env = package.env(entry, target)
    unclaimed = (install_owner() not in (previous.get("owners") or ())
                 and store.root == Store(paths.writable_store_root()).root)
    if select or unclaimed or facts.env_for(package.name, store.root) != env:
        facts.record(package.name, previous["version"], previous["entry"], env, store.root,
                     target=previous.get("target"), artifacts=previous.get("artifacts"),
                     digest=previous.get("digest"))


def _refresh_found_env(package, location, target, operation) -> None:
    """:func:`_refresh_recorded_env` for an entry ``ensure`` found installed: `hermes update` skips
    installed defaults, so no install would re-record it. Only the writable store is re-recorded, under
    its install lock (a sealed store's facts ship with the artifact)."""
    from pm.lock import install_owner

    facts, store = location
    found = facts.get(package.name)
    entry = store.entry(found["entry"])
    # A checkout using an entry another one recorded claims it, so that one's deletion leaves
    # it in place (#149497).
    claimed = install_owner() in (found.get("owners") or ())
    if ((claimed and facts.env_for(package.name, store.root) == package.env(entry, target))
            or store.root != Store(paths.writable_store_root()).root):
        return
    with nullcontext() if operation is not None else store.install_lock():
        # A fresh read: ``facts`` is the caller's per-checkout view, and reloading it would hand
        # the caller whatever another checkout selected last.
        shared = Facts(facts.path)
        previous = next((row for row in shared.variants(package.name)
                         if row["entry"] == entry.name), None)
        if previous is None:
            return
        _refresh_recorded_env(package, shared.selected(package.name, previous), store, entry,
                              previous, target)


def _copy_verified_source(
    package, lockfile, copy_from, staged, version, target, *, source_verified: bool = False
) -> str:
    source_facts, source_store = copy_from
    source = source_facts.get(package.name)
    if not source_verified and (
        not source_facts.installed(package.name, version, source_store.root,
                                   _identity(lockfile, package.name, target))
        or not _entry_verified(package, source, source_store, target)
    ):
        raise InstallError(package.name, "bundled copy source failed verification")
    shutil.copytree(source_store.entry(source["entry"]), staged, symlinks=True)
    copied_digest = matching_tree_digest(staged, source["digest"])
    if copied_digest is None:
        raise InstallError(package.name, "copied bytes do not match the bundled source")
    return copied_digest


def _log_repair(package, previous, version, artifacts) -> None:
    """Work item 6: replacing an ESTABLISHED fact is a repair — log it,
    no transaction system, no receipt file."""
    if not previous or "entry" not in previous:
        return
    old_artifact = (previous.get("artifacts") or ["?"])[0]
    old = f"{previous.get('version', '?')}/{str(old_artifact)[:12]}"
    new = f"{version}/{artifacts[0]['sha256'][:12]}" if artifacts else version
    LOG.info("repair: %s re-realized %s -> %s", package.name, old, new)


def _install(
    package: Package,
    lockfile: Lockfile,
    facts: Facts | None,
    store: Store,
    target: str,
    progress=None,
    pause_event: threading.Event | None = None,
    download_progress: ProgressFn | None = None,
    *,
    copy_from: tuple[Facts, Store] | None = None,
    _lock_held: bool = False,
    _fresh_copy: bool = False,
    _source_verified: bool = False,
    _commit_lock: threading.Lock | None = None,
) -> Path:
    """Realize one pin. Host installs commit facts; cross-target stages carry a marker."""
    version = lockfile.version(package.name)
    if version is None:
        raise InstallError(
            package.name, "not in the lockfile", "add it with `hermes pm lock --bump`"
        )

    reason = package.missing_reason(target) or package.native_abi_reason(target)
    if reason is not None:
        raise InstallError(package.name, f"unavailable on {target}: {reason}", "none")

    entry_name = package.store_entry(version, target)
    entry = store.entry(entry_name)
    if getattr(package, "pin_only", False):
        return entry
    entry_component(entry_name)
    artifacts = resolve_artifacts(lockfile.artifacts(package.name, target), target)
    pin = json.dumps({"target": target, "sha256": [a["sha256"] for a in artifacts]})
    commit_guard = _commit_lock if _commit_lock is not None else nullcontext()

    with nullcontext() if _lock_held else store.install_lock():
        if pause_event is not None and pause_event.is_set():
            raise DownloadPaused("install paused")
        with commit_guard:
            if facts is not None:
                facts.reload()
            previous = facts.get(package.name) if facts is not None else None
            if facts is not None:
                previous = next((row for row in facts.variants(package.name)
                                 if row["entry"] == entry_name), previous)
            selected_facts = facts.selected(package.name, previous) if previous is not None else facts
            previous_entry = store.entry(f".previous-{'stage-' if facts is None else ''}{entry_name}")
            _settle_previous_entry_naming_lockout(package, store, entry, previous_entry, previous, target)
            _reclaim_set_aside(store)
            source_digest = (
                (copy_from[0].get(package.name) or {}).get("digest") if copy_from is not None else None
            )
            digest_stale = bool(source_digest) and (previous or {}).get("digest") != source_digest
            if (not _fresh_copy and not digest_stale
                    and _entry_current(package, lockfile, selected_facts, store, entry, previous, version, pin, target)):
                if facts is not None:
                    # A hit on another pin's history row re-selects it: build admission and the
                    # staged-store prune read the selected row, not this lock's pin.
                    _refresh_recorded_env(package, selected_facts, store, entry, previous, target,
                                          select=(facts.get(package.name) or {}).get("entry") != entry_name)
                _remove_downloads(store, artifacts)
                return entry
        if not artifacts:
            raise InstallError(
                package.name,
                f"no artifact for {target} in the lockfile",
                "run `hermes pm lock --bump` for this package",
            )
        with store.scratch() as scratch:
            staged = scratch / "tree"
            try:
                copied_digest: str | None = None
                if copy_from is not None:
                    copied_digest = _copy_verified_source(
                        package, lockfile, copy_from, staged, version, target,
                        source_verified=_source_verified,
                    )
                else:
                    staged = _prepare_artifacts(package, store, scratch, artifacts, version, target,
                                                progress=progress, pause_event=pause_event,
                                                download_progress=download_progress)
                if pause_event is not None and pause_event.is_set():
                    raise DownloadPaused("install paused")
                if progress is not None:
                    progress("verify", 0, 0, "")
                reason, remedy = package.verify(staged, target), ""
                repaired = False
                if reason:
                    repaired = True
                    reason, remedy = package.repair_staged_verification(staged, target, reason)
                if reason:
                    raise InstallError(
                        package.name,
                        f"staged entry failed verification: {reason}",
                        remedy or application_control_remedy(target, reason),
                    )
                if facts is None:
                    (staged / ".pm-stage-pin.json").write_text(pin, encoding="utf-8")
                with commit_guard:
                    if facts is not None and _commit_lock is not None:
                        facts.reload()
                    with _publish_entry(package, store, staged, entry, previous_entry, target):
                        # Carry user content into the entry before the digest is
                        # recorded: the fact must vouch for the realized tree,
                        # or the next install republishes it forever.
                        carried = _carry_over_untracked(facts, package, entry, previous_entry)
                        if facts is not None:
                            final_digest = (
                                copied_digest
                                if copied_digest is not None and not repaired and not carried
                                else tree_digest(entry)
                            )
                            facts.record(
                                package.name, version, entry_name, package.env(entry, target), store.root,
                                target=target, artifacts=[a["sha256"] for a in artifacts],
                                digest=final_digest,
                            )
                    _remove_downloads(store, artifacts)
            except (InstallError, DownloadPaused):
                raise
            except Exception as e:
                denied = denied_store_entry(e, store.root)
                raise InstallError(package.name, f"install failed: {e}",
                                   denied_entry_remedy(denied) if denied is not None else "") from e

        _log_repair(package, previous, version, artifacts)
    return entry


def stage_only(
    name: str, target: str, progress=None, *,
    pause_event: threading.Event | None = None,
    download_progress: ProgressFn | None = None,
) -> Path:
    """Realize a cross-target pin without host facts or an executable Runner."""
    return _install(get_package(name), _lockfile(), None, _store(), target,
                    progress=progress, pause_event=pause_event, download_progress=download_progress)


class _InstallOperation:
    """Validity lasts only while this operation holds the publication lock."""

    def __init__(self) -> None:
        self.stack = ExitStack()
        self.store: Store | None = None
        self.checked: set[tuple[str, str | None, str, str]] = set()

    def lock(self) -> Store:
        if self.store is None:
            self.store = Store(paths.writable_store_root())
            self.stack.enter_context(self.store.install_lock())
        return self.store

    def close(self) -> None:
        self.checked.clear()
        self.store = None
        self.stack.close()


@contextmanager
def _install_operation():
    operation = _InstallOperation()
    try:
        yield operation
    finally:
        operation.close()


def ensure(
    name: str,
    *,
    base_env: Optional[dict] = None,
    explicit: bool = False,
    verify: bool = True,
    progress=None,
    pause_event: threading.Event | None = None,
    download_progress: ProgressFn | None = None,
    _operation: _InstallOperation | None = None,
) -> Runner:
    """``explicit`` marks a deliberate install command (`hermes pm
    install`, `hermes pm bundle`) — those ARE the remedy the lazy-install
    policy names, so the policy does not apply to them.

    ``verify`` re-hashes an already-recorded entry and repairs it when the
    bytes moved. A deliberate install keeps that check. Shell activation
    and the source-build tail (moments after the install/update's own PM
    step) pass ``False``. It trusts the recorded digest, the same check
    startup uses, because hashing every tool tree costs seconds per call.

    ``progress(stage, done, total, label)`` reports the slow parts of an
    install to a UI, including ordered multi-archive labels.
    """
    if isinstance(get_package(name), StatePackage):
        if _operation is not None:
            # Python construction can provision tools itself. Drop both the
            # lock and its validity before entering that independent operation.
            _operation.close()
        sync_venv(explicit=explicit)
        return Runner(name, compose_env([], base=base_env))

    lockfile = _lockfile()
    target = current_target()
    chain = walk([name])
    checked = _operation.checked if _operation is not None else set()
    if _operation is not None:
        _operation.lock()
    missing = []
    for package in chain:
        if reason := package.native_abi_reason(target):
            raise InstallError(package.name, reason, "select a compatible package")
        identity = (package.name, lockfile.version(package.name), target,
                    json.dumps(_identity(lockfile, package.name, target), sort_keys=True))
        if identity in checked:
            continue
        location = _installed_location(package, lockfile, target, verify=explicit and verify)
        if location is None:
            missing.append(package)
        else:
            _refresh_found_env(package, location, target, _operation)
            checked.add(identity)
    if missing and not explicit and not lazy_installs_allowed():
        raise _refuse_lazy(name, ", ".join(p.name for p in missing))
    if missing:
        store = _operation.lock() if _operation is not None else Store(paths.writable_store_root())
        facts = _facts() if store.root == _store().root else Facts(store.root / "facts.json")
        for package in missing:
            # Publication may change entries; do not carry observations across it.
            checked.clear()
            _install(package, lockfile, facts, store, target, progress=progress,
                     pause_event=pause_event, download_progress=download_progress,
                     _lock_held=_operation is not None)
    return Runner(name, env_for(name, base_env=base_env))


def _store_snapshot() -> tuple[tuple[Path, ...], dict[Path, Facts]]:
    """Share installed facts within a single lookup (and one ``one_store_lookup`` block), never across commands."""
    primary = paths.store_root()
    roots = tuple(dict.fromkeys((primary, paths.writable_store_root())))
    # Only consult the writable fallback when a package misses the primary.
    return roots, {primary: shared("facts", _facts)}


def env_for(*names: str, base_env: Optional[dict] = None) -> dict[str, str]:
    """Composed env of already-installed packages only. Never installs,
    never raises on missing packages — they contribute nothing."""
    lockfile = shared("lockfile", _lockfile)
    target = shared("target", current_target)
    known = []
    for name in names:
        try:
            walk([name])
        except KeyError:
            continue
        known.append(name)
    diffs: list[dict] = []
    # One deps-first walk over every name: walking each name alone repeats a shared
    # dependency after an earlier dependent (node after npm, again for pnpm), and the
    # repeat would put node's bundled npm ahead of the pinned one on PATH.
    packages = [package for package in walk(known) if not package.internal]
    if not packages:
        return compose_env(diffs, base=base_env)
    roots, root_facts = _store_snapshot()
    for package in packages:
        location = _installed_location(package, lockfile, target, roots=roots, root_facts=root_facts)
        if location:
            facts, store = location
            diffs.append(facts.env_for(package.name, store.root))
    return compose_env(diffs, base=base_env)


def _runtime_state_matches(fact: dict, stamp: str, *, project_root: Path | None = None) -> bool:
    if not isinstance(fact, dict) or fact.get("stamp") != stamp:
        return False
    from pm.environments import selected_venv

    try:
        environment = selected_venv(paths.repo_root() if project_root is None else project_root)
    except (OSError, RuntimeError, ValueError):
        return False
    recorded = fact.get("environment")
    if recorded is not None and (not isinstance(recorded, str) or Path(recorded).resolve() != environment):
        return False
    return (environment / "pyvenv.cfg").is_file()


def _member_inputs(plugins: PluginInput | None) -> dict:
    """The ``plugin_dirs`` argument of the venv package; empty means config discovery."""
    from pm.publication import candidate_members

    if isinstance(plugins, Candidates):
        return {"plugin_dirs": candidate_members(plugins.dirs)}
    if isinstance(plugins, Members):
        return {"plugin_dirs": plugins.dirs}
    if plugins is None:
        return {}
    raise TypeError(f"{type(plugins).__name__} changes plugin state; only a sync may carry it")


def _extra_key(name: str) -> str:
    """The PEP 685 name uv matches an extra by (``foo_bar`` is ``foo-bar``)."""
    import re

    return re.sub(r"[-_.]+", "-", name).lower()


def _still_declared(package, recorded: list[str]) -> list[str]:
    """The recorded extras this tree still declares.

    An extra the source removed (``hindsight``) would otherwise ride the ledger
    into every later ``uv sync`` and fail it with "Extra is not defined". Only
    recorded extras are pruned; an explicitly requested unknown extra still fails.
    Membership uses PEP 685 names (uv matches ``foo_bar`` to ``foo-bar``); the
    recorded spelling is what reaches uv.
    """
    from pm.features import declared_extras

    root = package.project_root()
    if not (root / "pyproject.toml").is_file():
        return list(recorded)
    declared = {_extra_key(extra) for extra in declared_extras(root)}
    return [extra for extra in recorded if _extra_key(extra) in declared]


def _carried(package, recorded: list[str]) -> list[str]:
    """The recorded extras a sync carries forward: still declared and not dropped by the user
    (`hermes pm install --without NAME`). An explicit request still enables a declined extra."""
    from pm.extras import declined_extras

    refused = declined_extras(package.project_root())
    return [extra for extra in _still_declared(package, recorded) if _extra_key(extra) not in refused]


def venv_is_current(*, extras: list[str] | None = None, plugins: Members | Candidates | None = None,
                    project_root: Path | None = None) -> bool:
    """Probe the requested union without changing recorded dependency state."""
    from pm.environments import runtime_facts_path
    from pm.packages import Venv

    root = paths.repo_root() if project_root is None else Path(project_root).absolute()
    if project_root is None or root.resolve() == paths.repo_root().resolve():
        if (package := nix_package()) is not None:
            return not package.missing(extras or (), *_nix_members(plugins, extras))
    package = get_package("venv") if project_root is None else Venv(root)
    fact = Facts(runtime_facts_path(root), strict=True).get("venv")
    if fact is None:
        fact = Facts(paths.facts_path(), strict=True).get("venv")
    if fact is None:
        return False
    if (not isinstance(fact, dict) or not isinstance(fact.get("stamp"), str) or not fact["stamp"]
            or not isinstance(fact.get("extras"), list)
            or any(not isinstance(extra, str) for extra in fact["extras"])):
        raise ValueError("invalid recorded dependency state")
    enabled = sorted(set(_carried(package, fact["extras"])) | set(extras or []))
    stamp = package.expected_stamp(enabled, **_member_inputs(plugins))
    return _runtime_state_matches(fact, stamp, project_root=root)


def _feature_policy(extras: Optional[list[str]], *, repair: bool) -> tuple[list[str] | None, list[str] | None]:
    """Refuse extras this platform or a frozen bundle cannot carry; return (shipped, frozen)."""
    from pm.features import read_features

    if extras:
        from pm.extras import extra_supported
        unsupported = [extra for extra in extras
                       if not extra_supported(extra, importable=lambda _: False)]
        if unsupported:
            raise InstallError("venv", f"extras {unsupported} are not supported by this Python/platform",
                               "choose a supported provider; no dependency environment was changed")
    shipped = read_features()
    frozen = shipped
    # Without a frozen declaration, explicit source setup needs no policy
    # read: the config loader initializes/chmods unrelated user state.
    if frozen is not None and not repair and lazy_installs_allowed():
        frozen = None
    if frozen is not None and extras:
        outside = sorted(set(extras) - set(frozen))
        if outside:
            raise _refuse_lazy(
                "venv",
                f"extras {outside} are outside this bundle's frozen feature "
                "set (security.allow_lazy_installs is false)",
            )
    return shipped, frozen


@contextmanager
def _venv_install_lock(*, patient: bool):
    """Hold the dependency lock, or refuse when an impatient caller would queue."""
    from pm import receipt
    from hermes_cli.runtime_state import INSTALL_LOCK_TIMEOUT_SECONDS, runtime_lock

    # Holding this lock means rebuilding the whole dependency environment, which takes tens of
    # seconds on a bundle. Only an install the user asked for may queue for it; an opportunistic
    # one (a lazy extra at first use, the only non-explicit caller) refuses instead of holding
    # a sibling profile's backend off its port behind a rebuild it did not request.
    with runtime_lock(paths.repo_root(), timeout=None if patient else INSTALL_LOCK_TIMEOUT_SECONDS) as held:
        if not held:
            error = InstallBusy(
                "venv",
                f"another Hermes process is installing dependencies (waited {INSTALL_LOCK_TIMEOUT_SECONDS:.0f}s)",
                "retry in a moment, or run `hermes pm install` to install explicitly",
            )
            receipt.record_refusal("install-busy", str(error))
            raise error
        yield


def _publication(plugins: PluginInput | None):
    """Snapshot a plugin state change under the held lock, or None for member-only inputs."""
    from pm.publication import PluginSelection, StagedPlugin

    if isinstance(plugins, Selection):
        return PluginSelection(dict(plugins.data))
    if isinstance(plugins, StagedUpdate):
        return StagedPlugin(dict(plugins.data))
    return None


def _publish_unbuilt(change, reason: str) -> None:
    """A plugin change that builds nothing: a disabled plugin's code, or any change on a Nix package."""
    from pm import receipt
    from hermes_cli.runtime_state import finish_publication, recover_publication

    try:
        change.publish(paths.repo_root())
        finish_publication(paths.repo_root())
    except BaseException:
        recover_publication(paths.repo_root())
        raise
    receipt.record_venv_rebuild(False, reason)


def _target_selection(package, fact: dict, *, extras, inputs: dict, repair: bool, shipped, frozen):
    """Return (enabled extras, expected stamp, package inputs) this sync must reach."""
    if repair:
        if fact and (not isinstance(fact.get("extras"), list)
                     or any(not isinstance(extra, str) for extra in fact["extras"])
                     or not isinstance(fact.get("stamp"), str) or not fact["stamp"]):
            raise InstallError("venv", "recorded dependency selection is incomplete; refusing to change its graph")
        if fact:
            enabled = list(fact["extras"])
        else:
            from pm.extras import pre_pm_baseline

            # Nothing recorded yet: a tree still on its main-era venv restores that venv's extras.
            enabled = frozen if frozen is not None else pre_pm_baseline(package.project_root()) or ["all"]
        stamp = fact.get("stamp") or package.expected_stamp(enabled, plugin_dirs=[])
        return enabled, stamp, {"repair": True}
    # The first writable generation replaces, rather than layers on,
    # the payload. Retain its extras until a recorded selection owns them.
    enabled = sorted(set(_carried(package, fact.get("extras", shipped or []))) | set(extras or []))
    return enabled, package.expected_stamp(enabled, **inputs), inputs


def _commit_selection(package, facts: Facts, change, *, enabled: list[str], stamp: str, inputs: dict,
                      current: bool, repair: bool, explicit: bool, skip_invalid_secondary: bool = False) -> None:
    """Build (unless current), publish the plugin change, then record the selection."""
    from pm import receipt
    from hermes_cli.runtime_state import finish_publication, recover_publication

    try:
        result = {} if current else (package.apply(enabled, explicit=explicit,
                                                   skip_invalid_secondary=skip_invalid_secondary, **inputs) or {})
        if not repair and package.expected_stamp(enabled, **inputs) != stamp:
            raise ValueError("Dependency inputs changed while preparing publication; retry.")
        if change is not None:
            change.publish(paths.repo_root())
        if not current:
            if result.get("environment") is not None:
                from pm.environments import flush_before_selecting
                flush_before_selecting()
            facts.record_state("venv", stamp, enabled, **result)
        if change is not None:
            finish_publication(paths.repo_root())
        receipt.record_venv_rebuild(not current, "already in sync" if current else "")
    except BaseException:
        recover_publication(paths.repo_root())
        raise


def _refuse_declined(package, extras: Optional[list[str]], *, explicit: bool) -> None:
    """A lazy install (first use of a feature) never re-adds an extra the user dropped."""
    if not extras or explicit:
        return
    from pm.extras import declined_extras, declined_reasons, install_hint

    refused = declined_extras(package.project_root())
    dropped = [extra for extra in extras if _extra_key(extra) in refused]
    if dropped:
        reasons = declined_reasons(package.project_root())
        why = "; ".join(f"an update left {extra!r} out because {reasons[_extra_key(extra)]}" for extra in dropped
                        if _extra_key(extra) in reasons)
        raise InstallError("venv", why or f"extras {dropped} were removed with `hermes pm install --without`",
                           "run `" + "`, `".join(install_hint(extra) for extra in dropped) + "` to enable them again")


def _without_new_declines(package, extras: Optional[list[str]], automatic) -> Optional[list[str]]:
    """*extras* minus the *automatic* entries the user has declined, read under the dependency lock.

    An automatic entry (configured-platform repair, the main-era venv carry, a container's shipped
    baseline) was chosen before this sync took the lock, from a decline record a concurrent
    `hermes pm install --without NAME` may since have changed; only the lock-held read counts.
    """
    if not extras or not automatic:
        return extras
    from pm.extras import declined_extras

    refused = declined_extras(package.project_root())
    derived = {_extra_key(extra) for extra in automatic}
    return [extra for extra in extras if _extra_key(extra) not in derived or _extra_key(extra) not in refused]


def decline_extras(names: list[str]) -> None:
    """Record ``hermes pm install --without NAME`` for extras, under the dependency lock: an
    in-flight `--extra NAME` sync clears its decline before releasing it, so an unlocked write
    landing mid-sync would be erased."""
    if not names:
        return
    from pm.extras import record_declined_extras

    with _venv_install_lock(patient=True):
        record_declined_extras(add=names, project_root=paths.repo_root())


def _nix_members(plugins: PluginInput | None, extras):
    """(members judged whole, enabled members judged only on what *extras* add) for a call that
    changes no selection: it asks about the plugins it names (Members replace discovery, as in a
    build), and an enabled plugin it does not name is not its doing (see _nix_changed_members).
    """
    from pm.publication import candidate_members

    named = plugins.dirs if isinstance(plugins, (Candidates, Members)) else ()
    if isinstance(plugins, Members) or not extras:
        return named, ()
    asked = {Path(directory).resolve() for directory in named}
    return named, [directory for directory in candidate_members() if Path(directory).resolve() not in asked]


def _nix_changed_members(change):
    """The members a plugin change adds or replaces.

    A plugin that was already enabled is not this change's doing: one the package cannot satisfy
    (enabled by hand, or before a package downgrade) must not keep every other plugin from being
    enabled or disabled, itself included.
    """
    from collections.abc import Mapping
    from pm.publication import candidate_members

    if isinstance(change.members, Mapping):  # a staged update: only the plugin being replaced
        target = change.target.resolve()
        return {identity: source for identity, source in change.members.items() if Path(identity).resolve() == target}
    before = {Path(directory).resolve() for directory in candidate_members()}
    return [directory for directory in change.members if Path(directory).resolve() not in before]


def _sync_nix(nix: NixPackage, extras, *, plugins: PluginInput | None, repair: bool) -> None:
    """sync_venv on a Nix package, under the held dependency lock (see pm.nix_admission).

    The environment is the package's store closure, so no generation is built and no dependency
    state is recorded. A plugin change is published when that closure already satisfies what it
    brings in; a missing package refuses it by name.
    """
    from pm import receipt
    from pm.publication import StagedPlugin

    if repair:
        raise InstallError("venv", "this install's dependency environment is part of its Nix package",
                           "rebuild or reinstall the package")
    if unavailable := nix.unavailable(extras or ()):
        raise InstallError("venv", "this Nix package cannot provide " + ", ".join(unavailable), "nothing was changed")
    change = _publication(plugins)
    members, enabled = (_nix_changed_members(change), ()) if change is not None else _nix_members(plugins, extras)
    lacking = nix.missing(extras or (), members, enabled)
    if lacking:
        raise InstallError("venv", "the Nix package's dependency environment lacks " + ", ".join(lacking), NIX_REMEDY)
    if change is None:
        receipt.record_venv_rebuild(False, "nix package")
    else:
        _publish_unbuilt(change, "inactive plugin" if isinstance(change, StagedPlugin) and not change.active
                         else "nix package")


def _sync_locked(extras, *, package, plugins, repair: bool, explicit: bool, shipped, frozen,
                 evict_incompatible_plugins: bool) -> None:
    """sync_venv's body under the held dependency lock."""
    from pm import receipt
    from pm.publication import StagedPlugin

    change = _publication(plugins)
    if isinstance(change, StagedPlugin) and not change.active:
        _publish_unbuilt(change, "inactive plugin")
    elif evict_incompatible_plugins:
        from pm.plugin_eviction import sync_evicting

        facts = Facts(paths.runtime_facts_path())
        fact = facts.get("venv") or _facts().get("venv") or {}
        sync_evicting(package, facts, fact, extras=extras, shipped=shipped, frozen=frozen, explicit=explicit)
    else:
        inputs = {"plugin_dirs": change.members} if change is not None else _member_inputs(plugins)
        facts = Facts(paths.runtime_facts_path(), strict=repair)
        fact = facts.get("venv") or _facts().get("venv") or {}
        enabled, stamp, inputs = _target_selection(package, fact, extras=extras, inputs=inputs,
                                                   repair=repair, shipped=shipped, frozen=frozen)
        current = not repair and _runtime_state_matches(fact, stamp)
        if not current and not repair and not explicit and not lazy_installs_allowed():
            raise _refuse_lazy("venv", str(extras) if extras else "venv out of sync")
        receipt.record_feature_list(enabled)
        _commit_selection(package, facts, change, enabled=enabled, stamp=stamp, inputs=inputs,
                          current=current, repair=repair, explicit=explicit)


def sync_venv(extras: Optional[list[str]] = None, *, explicit: bool = False,
              plugins: PluginInput | None = None, repair: bool = False,
              evict_incompatible_plugins: bool = False, automatic: Optional[list[str]] = None,
              carried: Optional[list[str]] = None) -> None:
    """Make the venv match uv.lock + the enabled extras. Extras union into
    the installed state (one ledger); no-op when the stamp already matches.
    ``repair`` restores the recorded dependency graph into a fresh generation,
    bypassing both that shortcut and config discovery. It cannot add features.
    ``explicit`` marks a deliberate install command (`hermes pm install`,
    `hermes update`) — those are the remedy the lazy-install policy points
    at, so the policy does not apply to them. ``plugins`` names the one
    source of plugin members (see pm.plugin_inputs); None discovers them from config.
    ``evict_incompatible_plugins`` is the update's contract: a discovered plugin that
    keeps the environment from building is disabled instead of failing the sync
    (see pm.plugin_eviction). ``automatic`` names the entries of ``extras`` Hermes chose
    on the user's behalf: one the user declined is left out, and none of them opts a
    declined extra back in; every other requested extra does (``--extra NAME``).
    ``carried`` names the automatic entries this sync carries over from a pre-PM venv:
    one that keeps the environment from building is left out, recorded and reported
    (see pm.carried_extras).

    Lazy installs OFF = the frozen feature set: when
    security.allow_lazy_installs is false AND the bundle's
    enabled-features.json exists, the feature list is FROZEN to that file
    — requested extras outside it are refused, and plugin members are
    never installed (the bundle IS the install).

    Receipt contract: EVERY outcome writes a receipt. ``begin`` fires
    BEFORE the frozen/lazy refusals (a refusal is a recorded ``failed``
    outcome, not a silent raise); finalize runs in FINALLY — no-op syncs
    ("ok" with ``venv_rebuild`` false) and refusals ("failed") both get
    a receipt. Plugin selection data is discovered and published by the worker
    under this lock; no executable transaction phases cross the process boundary."""
    from pm.environments import refuse_dependency_change

    refuse_dependency_change()  # before the receipt: nothing of this install is touched
    from pm import receipt
    from pm.extras import current_name

    if extras:
        extras = [current_name(extra) for extra in extras]
    token = receipt.begin("sync")
    outcome = "failed"
    try:
        if repair and (extras is not None or plugins is not None):
            raise ValueError("repair restores the recorded environment; it cannot change features or plugins")
        if evict_incompatible_plugins and (repair or plugins is not None or not explicit):
            raise ValueError("only an explicit sync of the discovered plugin selection may disable plugins")
        if carried and (repair or plugins is not None or not set(carried) <= set(extras or ())):
            raise ValueError("carried extras belong to a feature sync of the discovered selection")
        from hermes_cli.runtime_state import recover_publication

        if (nix := nix_package()) is not None:
            with _venv_install_lock(patient=explicit or repair):
                recover_publication(paths.repo_root())
                _sync_nix(nix, extras, plugins=plugins, repair=repair)
            outcome = "ok"
            return
        shipped, frozen = _feature_policy(extras, repair=repair)
        package = get_package("venv")
        from functools import partial
        sync = partial(_sync_locked, package=package, plugins=plugins, repair=repair, explicit=explicit,
                       shipped=shipped, frozen=frozen, evict_incompatible_plugins=evict_incompatible_plugins)
        automatic = [*(automatic or ()), *(carried or ())]  # a carried extra is automatic too
        with _venv_install_lock(patient=explicit or repair):
            if not repair:
                from pm.carried_extras import with_pre_pm_baseline

                extras, carried, automatic = with_pre_pm_baseline(package, extras, carried=carried,
                                                                   automatic=automatic, plugins=plugins)
            extras = _without_new_declines(package, extras, automatic)
            _refuse_declined(package, extras, explicit=explicit)
            recover_publication(paths.repo_root())
            try:
                sync(extras)
            except Exception as failure:
                from pm.carried_extras import BUILD_VERDICTS, failing_carried, record_left_out, refuse_transient

                if not carried or not extras or not isinstance(failure, BUILD_VERDICTS):
                    raise
                fact = Facts(paths.runtime_facts_path()).get("venv") or _facts().get("venv") or {}
                failing = failing_carried(package, failure, extras=extras, carried=carried, fact=fact,
                                          shipped=shipped, frozen=frozen, explicit=explicit)
                refuse_transient(failing, failure)
                extras = [extra for extra in extras if extra not in failing]
                sync(extras)
                record_left_out(package, failing)
            derived = {_extra_key(extra) for extra in automatic}
            opted_in = [extra for extra in extras or () if _extra_key(extra) not in derived]
            if opted_in and explicit and not repair:
                from pm.extras import record_declined_extras

                # An explicit request is the opt-back-in. Cleared before the lock is released, or a
                # sync queued behind this one still reads the decline and publishes without the extra.
                record_declined_extras(remove=opted_in, project_root=package.project_root())
        outcome = "ok"
    except BaseException as exc:
        receipt.record_step("dependency-sync", False, f"{type(exc).__name__}: {exc}")
        raise
    finally:
        receipt.finalize(outcome, 0 if outcome == "ok" else 1, token=token)


def drift(*, include_venv: bool = True, venv_current: bool | None = None) -> dict[str, str]:
    """Cheap stamp comparisons of the installed state
    against the lockfile. Maps package names to reasons; empty means healthy. Never
    installs, never touches the network. An install pm has never touched
    (no installed-state file) reports nothing — pm only vouches for what
    it installed. Lockfile packages this build doesn't know (version skew
    during a partial update) are skipped, not fatal. *venv_current* is a
    verdict the caller computed moments ago (the launch's), used instead of
    recomputing the dependency stamp."""
    if not paths.facts_path().is_file() and not paths.runtime_facts_path().is_file():
        return {}
    if nix_package() is not None:
        # The package puts its pinned tools on PATH (runtimeDeps in nix/hermes-agent.nix) and its
        # environment is its closure: a tool PM installed beside it is opt-in, never owed.
        return {}

    problems: dict[str, str] = {}
    lockfile = _lockfile()
    facts = _facts()
    target = current_target()
    for name in lockfile.names():
        try:
            package = get_package(name)
        except KeyError:
            continue
        if package.is_optional(target) or package.internal:
            continue
        if package.missing_reason(target) is not None:
            continue
        if _installed_location(package, lockfile, target) is None:
            problems[name] = "not installed or outdated"
    try:
        venv = get_package("venv")
    except KeyError:
        venv = None
    if include_venv and venv is not None and (paths.runtime_facts_path().is_file() or facts.get("venv") is not None):
        try:
            if not (venv_is_current() if venv_current is None else venv_current):
                problems["venv"] = "out of sync with uv.lock"
        except (OSError, RuntimeError, ValueError) as exc:
            problems["venv"] = str(exc)
    return problems


def check(*, include_venv: bool = True, venv_current: bool | None = None) -> list[str]:
    """Human-readable startup diagnostics. Use drift() for package identities."""
    return [f"{name}: {reason}"
            for name, reason in drift(include_venv=include_venv, venv_current=venv_current).items()]


def _dependents_first(names: list[str]) -> list[str]:
    """*names* with each package moved ahead of the packages it depends on.

    A package that extends its dependency must win on PATH: node's own dir also holds node's
    bundled npm and npx, so with node first every ``npm`` ran that copy, not the pinned npm.
    Unrelated packages keep their order.
    """
    order = list(names)
    for name in names:
        try:
            deps = {package.name for package in walk([name])} - {name}
        except KeyError:
            continue
        positions = [order.index(dep) for dep in deps if dep in order]
        if positions and min(positions) < order.index(name):
            order.remove(name)
            order.insert(min(positions), name)
    return order


def _store_path_dirs() -> list[str]:
    """Composed PATH dirs of all installed (non-internal, on_path) store
    packages, each package ahead of its dependencies (``_dependents_first``),
    deduped. Includes optional packages that are
    *installed* (facts say so) — an installed git/gh must be on PATH even
    though it's not in the root closure. A package whose dependency chain is
    not fully installed contributes nothing: store npm over a missing store
    node would run the user's node, a partial toolchain. Never installs."""

    lockfile = shared("lockfile", _lockfile)
    target = shared("target", current_target)
    # Resolved once per call, not once per package: each resolution walks the install stamp and
    # payload manifest from disk and re-reads facts.json, and every terminal command composes this
    # PATH (~11 ms -> <1 ms).
    roots, root_facts = _store_snapshot()
    locations: dict[str, object] = {}

    def located(package):
        if package.name not in locations:
            locations[package.name] = _installed_location(
                package, lockfile, target, roots=roots, root_facts=root_facts)
        return locations[package.name]

    dirs: list[str] = []
    for name in _dependents_first(lockfile.names()):
        try:
            package = get_package(name)
            chain = walk([name])
        except KeyError:
            continue
        if package.internal:
            continue
        if not getattr(package, "on_path", True):
            continue
        if package.missing_reason(target) is not None:
            continue
        location = located(package)
        if location is None or any(located(dep) is None for dep in chain
                                   if dep.missing_reason(target) is None):
            continue
        facts, store = location
        env = facts.env_for(name, store.root)
        path_dirs = env.get("PATH") or []
        if isinstance(path_dirs, str):
            path_dirs = [path_dirs]
        for directory in path_dirs:
            if directory and native(directory) not in dirs:
                dirs.append(native(directory))
    return dirs


def activate(*, allow_incomplete: bool = False, venv_current: bool | None = None) -> list[str]:
    """Make the installed store usable: put its tool dirs at the FRONT of
    os.environ['PATH'] so reactive `shutil.which('git'|'node'|'ffmpeg'|...)`
    resolves the bundled binaries, never a user copy that sorts earlier.
    Return `check()`'s problems, or an empty list on success, so startup
    callers can report the verdict without checking the store twice.

    Drift still activates every package whose whole chain is installed
    (`_store_path_dirs`): refusing all of them handed every tool to the
    user's PATH copies. A damaged package, and anything depending on it,
    stays off PATH so no toolchain is served half from the store.

    ``allow_incomplete`` is the install-time exception: tools are published
    before the venv sync, so the venv verdict is not computed at all.

    This is the ONE sanctioned global PATH write: PATH is the discovery
    contract every `which` reads, not a tool-specific env leak. Store-first
    unconditionally — pinned bundled versions win on dev machines too.
    """
    import os

    # The venv verdict is discarded here, and computing it imports application
    # config readers (ruamel) that the bare update interpreter does not carry.
    problems = check(include_venv=not allow_incomplete, venv_current=venv_current)
    path = os.environ.get("PATH", "")
    first = store_first_path(path)
    if first != path:
        remember_inherited_path()
        os.environ["PATH"] = first
    return problems


def store_first_path(path: str) -> str:
    """``path`` with the installed store's tool dirs moved to the front, for
    Hermes's own children whose PATH gets other dirs prepended after activate."""
    import os

    dirs = _store_path_dirs()
    if not dirs:
        return path
    store = {d.lower() for d in dirs}
    rest = [p for p in path.split(os.pathsep) if p and p.lower() not in store]
    return os.pathsep.join([*dirs, *rest])

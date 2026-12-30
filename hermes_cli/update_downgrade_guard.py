"""Refuse an update whose target predates the gateway runtime while a state.db already depends on it.

Releases before the gateway cutover know nothing of the runtime ledgers (``session_admissions`` /
``worker_executions``, ``ON DELETE RESTRICT``) and stamp the same ``schema_version``, so moving the
code back under a store that holds ledger rows leaves every session with that history undeletable
there. Downgrading is unsupported: the update refuses before anything moves and names the recovery
point that predates the cutover. Read-only throughout; a store or target it cannot read is never a
reason to refuse, and a target that descends from the running commit is a forward update.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Literal, Optional

# The runtime ledger DDL: a target whose schema sources lack it predates the cutover.
_RUNTIME_SCHEMA_MARKER = "CREATE TABLE IF NOT EXISTS session_admissions"
# Where a tree keeps its state-store modules: the root today, the package once they move into it.
# Literal per-location patterns serve as git pathspecs, fnmatch patterns and Path.glob patterns alike;
# a ``:(glob)**`` pathspec would also match tests/ and is not honoured by ``rev-list --objects``.
STATE_MODULES = ("hermes_state*.py", "hermes_agent/hermes_state*.py", "hermes_agent/hermes_state/*.py")
BACKEND_SCHEMA = "persistence/sqlite/_schema_ddl.py"
SCHEMA_SOURCES = (*STATE_MODULES, BACKEND_SCHEMA)  # the state-store modules and the SQLite backend's schema
# What a clone holds of a target: not its commit, the commit but not every schema object, or all of it.
Presence = Literal["absent", "partial", "complete"]
ROLLBACK_DOCS_URL = "https://hermes-agent.nousresearch.com/docs/getting-started/updating#rolling-back-to-an-older-release"


def saved_state_way_back(blocking_features: tuple[str, ...]) -> str:
    """What to do about a store this build refuses to take over. An unreadable writer stamp blocks no
    feature, and every build with the check refuses it: only a restore helps."""
    back = ("Go back to the release that wrote this saved state to finish or cancel that work, or restore"
            if blocking_features else "Restore")
    return f"{back} the state from before the update: {ROLLBACK_DOCS_URL}"


def _updater_git(git_cmd, root: Path) -> Callable[..., int]:
    import subprocess

    from hermes_cli.update_custody import run_git

    def git(*args: str) -> int:
        try:
            return run_git(git_cmd, list(args), cwd=str(root), capture_output=True, timeout=120).returncode
        except (OSError, subprocess.SubprocessError):
            return -1
    return git


def defines_runtime(sources: Iterable[str]) -> bool:
    """Whether any of a tree's ``SCHEMA_SOURCES`` files defines the runtime ledger. Lazy: stops at
    the first match, so a caller reading sources over the network fetches no more than it needs."""
    return any(_RUNTIME_SCHEMA_MARKER in source for source in sources)


def local_presence(read: Callable[[list[str]], Optional[str]], target_ref: str,
                   paths: Iterable[str] = SCHEMA_SOURCES) -> Presence:
    """Which of ``target_ref``'s commit and ``paths`` objects this clone holds, asked without looking
    any object up. ``read`` runs one git command and returns its stdout, or None when it failed.

    In a partial clone every lookup of a missing object (``cat-file -e``, ``merge-base``,
    ``rev-list --missing=error``) walks all promisor packs before failing, lazy fetch disabled or
    not: tens of seconds on git 2.39-2.43 (#148759). ``--missing=print`` turns lookups off inside
    rev-list and lists a missing object as ``?<oid>``; a missing start commit is ``?<oid>`` on newer
    git and a fatal "bad object" (None here) on older git. With no ``paths`` only the commit is
    asked about: ``--objects`` with an empty pathspec would list the target's whole tree.
    """
    paths = tuple(paths)
    objects = ("--objects", "--sparse") if paths else ()
    listing = read(["rev-list", *objects, "--no-walk", "--missing=print", target_ref, "--", *paths])
    lines = (listing or "").splitlines()
    if listing is None or not lines or lines[0].startswith("?"):
        return "absent"
    return "partial" if any(line.startswith("?") for line in lines) else "complete"


def target_predates_runtime(git_cmd, root: Path, target_ref: str, *,
                            git: Optional[Callable[..., int]] = None,
                            remote: Optional[Callable[[str], Optional[bool]]] = None,
                            read: Optional[Callable[[list[str]], Optional[str]]] = None) -> bool:
    """True when ``target_ref`` does not descend from HEAD and none of its ``SCHEMA_SOURCES`` files
    defines the runtime ledger. The pathspecs keep a blobless partial clone from fetching the whole
    tree. Any git failure proves nothing (False). ``git`` runs one git command and returns its exit
    code; the update check passes its own read-only probe.

    ``remote`` answers the same question for a target whose commit, tree or schema blobs are missing
    locally (True, False, or None when it cannot tell). The update check passes one because it never
    fetches; the updater stays git-only.

    ``read`` (see :func:`local_presence`) lets a caller that never fetches learn what is local
    before any probe looks a missing object up; the updater, which fetches, passes none."""
    git = git or _updater_git(git_cmd, root)
    held = local_presence(read, target_ref) if read is not None else None
    if held == "absent":
        return remote is not None and remote(target_ref) is True
    if git("merge-base", "--is-ancestor", "HEAD", target_ref) == 0:
        return False  # forward update: whatever the target's schema, it was written knowing this one
    # grep can return 1 for unreadable blobs too: establish completeness before trusting no match.
    if held == "partial" or (held is None and git(
            "rev-list", "--objects", "--no-walk", "--sparse", "--missing=error", target_ref, "--", *SCHEMA_SOURCES) != 0):
        return remote is not None and remote(target_ref) is True
    # Exit 1 = no match in a complete local schema; 0 = found; anything else is a git error.
    result = git("grep", "-q", "-F", _RUNTIME_SCHEMA_MARKER, target_ref, "--", *SCHEMA_SOURCES)
    return result == 1 if result in (0, 1) else remote is not None and remote(target_ref) is True


def _has_ledger_rows(db_path: Path) -> bool:
    if not db_path.is_file():
        return False
    from hermes_cli.backup_restore import owner_store_admin
    from persistence.core.admin import AdminUnsupported
    admin = owner_store_admin(db_path)
    # No ledger tables yet, unreadable, or no admin to read them: nothing an older release would trip on.
    return not isinstance(admin, AdminUnsupported) and admin.has_runtime_ledger_rows(db_path)


def _pre_runtime_snapshot(home: Path) -> str | None:
    """Newest quick snapshot of ``home`` holding a state.db from before the runtime ledger. A snapshot taken under the
    other storage provider is passed over: it cannot be restored into this home."""
    from hermes_cli.backup import _quick_snapshot_root
    from persistence import STORE_FAILURES
    from persistence.core.admin import AdminUnsupported
    from persistence_assembly import configured_provider, open_store_admin
    provider = configured_provider(home)
    root = _quick_snapshot_root(home)
    for snap in sorted(root.iterdir(), reverse=True) if root.is_dir() else ():
        db = snap / "state.db"
        if snap.name.startswith(".") or not db.is_file() or configured_provider(snap) != provider:
            continue
        admin = open_store_admin(db, provider=provider)
        if isinstance(admin, AdminUnsupported):
            continue
        try:
            if not admin.has_runtime_ledger_table(db):
                return snap.name
        except STORE_FAILURES:
            continue
    return None


def _named_profile(home: Path) -> str:
    """The ``-p`` name that opens ``home`` (``hermes -p acme update`` passes ``profiles/acme``);
    ``""`` for the default root or a custom HERMES_HOME, which bare ``hermes`` opens."""
    from hermes_cli.profiles import _PROFILE_ID_RE, _get_profiles_root
    parent = _get_profiles_root().resolve()
    resolved = home.resolve()
    named = resolved.parent == parent and _PROFILE_ID_RE.match(resolved.name) and resolved.name != "default"
    return resolved.name if named else ""


def _ledgered_profiles(home: Path | None) -> list[tuple[str, Path]]:
    from hermes_cli.backup import _sibling_profile_homes
    from hermes_constants import get_hermes_home
    from persistence_assembly import profile_scope, store_location

    home = Path(home or get_hermes_home())
    profiles = [(_named_profile(home), home), *_sibling_profile_homes(home)]
    stores = [(name, h, store_location(profile_scope(home=h))) for name, h in profiles]
    return [(name, h) for name, h, db in stores if db is not None and _has_ledger_rows(db)]


def would_refuse(root: Path, target_ref: str, home: Path | None = None, *, git: Callable[..., int],
                 remote: Optional[Callable[[str], Optional[bool]]] = None,
                 read: Optional[Callable[[list[str]], Optional[str]]] = None) -> bool:
    """Whether ``hermes update`` would refuse ``target_ref`` here: the update check's read-only twin of
    :func:`downgrade_refusal`, so a release the updater refuses is never offered as an update.
    The store scan runs first, so ``remote`` is only consulted when some store has runtime history."""
    return bool(_ledgered_profiles(home)) and target_predates_runtime(
        None, root, target_ref, git=git, remote=remote, read=read)


def downgrade_refusal(git_cmd, root: Path, target_ref: str, home: Path | None = None) -> str | None:
    """Why the update must not move to ``target_ref``, or ``None``: refuses only a pre-runtime target
    while this profile's or a sibling profile's state.db holds runtime ledger rows."""
    ledgered = _ledgered_profiles(home)
    if not ledgered or not target_predates_runtime(git_cmd, root, target_ref):
        return None
    lines = [f"✗ Refusing to move this install to {target_ref[:12]}: that release predates the gateway runtime "
             "these session stores now use. Downgrading is unsupported.",
             *(f"  {h / 'state.db'} has gateway runtime history." for _name, h in ledgered),
             "  The older release could not delete or prune those sessions.",
             "  To go back anyway: run `hermes gateway stop`, check out the older release with git, then put back "
             "each store's copy from before the upgrade:"]
    for name, h in ledgered:
        snapshot = _pre_runtime_snapshot(h)
        hermes = f"hermes -p {name}" if name else "hermes"
        lines.append(f"    {h}: run `{hermes}` and enter `/backup snapshot restore {snapshot}`." if snapshot else
                     f"    {h}: no pre-update snapshot predates the upgrade; restore a full backup taken before "
                     f"it with `{hermes} import <backup.zip>`.")
    lines += ["  Sessions created since the upgrade are not in that copy.", f"  Guide: {ROLLBACK_DOCS_URL}"]
    return "\n".join(lines)

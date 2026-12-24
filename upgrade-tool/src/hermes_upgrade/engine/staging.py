"""Ordered virtual filesystem edits. No migration writes an original."""

import hashlib
import os
import shutil
import sqlite3
import stat
from collections.abc import Callable, Iterable, Sequence
from contextlib import closing
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NotRequired, TypedDict

from hermes_upgrade.engine import ownership
from hermes_upgrade.engine.api import (
    CommitAccessError,
    DiscardError,
    EntryInfo,
    ReadOnlyViewError,
    StoreFamilyError,
    StoreLineage,
    StoreMemberReadOnlyError,
    UpgradeError,
    VerificationError,
)
from hermes_upgrade.engine.home import (
    SIDECARS,
    Confined,
    Home,
    Installation,
    StoreFamily,
    StoreName,
    companion,
    family_wal_mode,
    original_read,
    recover_store,
    regular_member,
    remnants,
    removable,
    used_companions,
    wal_mode,
)
from hermes_upgrade.engine.journal import Journal
from hermes_upgrade.lib.fsx import (
    chmod_durable,
    copy_file,
    create_private_file,
    existing_parent,
    private_directory,
    same_filesystem,
    sha256_file,
)

type Kind = Literal['REPLACE', 'CREATE', 'MOVE', 'DELETE', 'CHMOD', 'EXTERNAL', 'ACL']


@dataclass(frozen=True, slots=True)
class VisibleFamily:
    main: Path
    members: dict[str, Path]

_DIRECTORY_ACCESS = os.R_OK | os.W_OK | os.X_OK
_ACCESS_OPTIONS = {'effective_ids': True} if os.access in os.supports_effective_ids else {}


# What Overlay.savepoint never takes back: fixed facts, caches, slot numbers, open connections and the
# grants already applied to live originals.
_PERMANENT = frozenset((
    'work', 'homes', 'names', 'retained_workspaces', 'journal', 'txn', 'withheld', 'carried', 'next_slot',
    'connections', 'read_grants', 'search_grants', 'discard_failure', 'poisoned',
))


def _is_regular(path: Path) -> bool:
    """Whether the entry itself is a regular file; unlike ``is_file``, a failed look is no answer."""
    try:
        return stat.S_ISREG(path.lstat().st_mode)
    except (FileNotFoundError, NotADirectoryError):
        return False


def directory_access(path: Path, access: int, mode: int | None = None) -> bool:
    """Use kernel access checks unless projecting an owned directory's planned chmod."""
    st = path.lstat()
    if not stat.S_ISDIR(st.st_mode) or path.is_junction():
        return False
    if mode is not None and os.name != 'nt' and st.st_uid == os.geteuid() and os.geteuid() != 0:
        if access & os.W_OK and os.statvfs(path).f_flag & os.ST_RDONLY:
            return False
        return (mode >> 6) & access == access
    return os.access(path, access, **_ACCESS_OPTIONS)


class Image(TypedDict):
    size: int
    sha256: str
    kind: NotRequired[str]
    mode: NotRequired[int]
    literal_links: NotRequired[bool]


class ModeChange(TypedDict):
    before: int
    after: int
    dev: int | None
    ino: int | None
    directory: bool


class AclGrant(TypedDict):
    """Windows ACL grant (owner ruling D4): the backup slot holds the prior DACLs as JSON, keyed by
    the POSIX path relative to the grant's target ('.' for the target itself), so the snapshot
    follows the installation when it is moved. ``exclude`` lists held homes below the target, in
    the same relative form: the subtree walk never enters them (D7). ``unsupported`` lists the
    entries whose DACL the parser cannot handle losslessly, decided before the commit intent: they
    are never written and are reported as a best-effort grant failure (HI-03)."""

    sid: str
    subtree: bool
    exclude: NotRequired[list[str]]
    unsupported: NotRequired[list[str]]


class Operation(TypedDict):
    """Bound rename plan. keep_move saves a baseline copy in case the destination is edited;
    pruned marks a superseded backup that inverse must not attempt to restore. directory_ids holds
    the (dev, ino) of every parent directory the operation itself installed; on a CREATE or MOVE it
    is present (possibly empty) and undo removes only a parent it names whose identity still matches.
    tentative marks, in an undo plan, an operation that was never acknowledged (informational: every
    operation's parents are decided by identity).
    ``acl_after`` (from
    the ACL operation's OP_DONE) holds each snapshotted entry's DACL after the grant, so a later
    edit is detected before an undo overwrites it; ``acl_entries`` and ``acl_digest`` (same
    origin) are the snapshot's keys and the SHA-256 of its bytes, against which an undo validates
    the snapshot as complete; ``applied`` (undo plans only) marks an acknowledged operation, whose
    retained pre-image an undo requires. ``verify_published`` (CREATE/REPLACE) asks the commit to
    hash the published file and compare it with ``image`` before acknowledging the operation.
    ``identity`` is the ``[st_dev, st_ino]`` of an entry: the regular file a CREATE or REPLACE
    publishes, the one an in-place REPLACE writes, or the baseline file or directory a MOVE with
    keep_move renames (undo renames that inode back; the copy gives bytes that no longer exist).
    """

    kind: Kind
    path: str
    home: str
    rel: str
    base: str
    stage: str
    backup: str
    parents: list[str]
    dst: NotRequired[str]
    image: NotRequired[Image]
    keep_move: NotRequired[bool]
    pruned: NotRequired[bool]
    force: NotRequired[bool]
    change: NotRequired[ModeChange]
    grant: NotRequired[bool]  # interim CHMOD superseded by a later CHMOD of the same inode
    search_grant: NotRequired[bool]  # applied live before COMMIT_INTENT (Overlay.grant_search)
    before: NotRequired[Image | None]
    file_mode: NotRequired[int | None]
    temporary: NotRequired[str]
    skip_external: NotRequired[bool]
    directory_ids: NotRequired[dict[str, list[int]]]
    read_grant: NotRequired[bool]
    sync_grant: NotRequired[Literal['open', 'close']]
    acl: NotRequired[AclGrant]
    acl_after: NotRequired[dict[str, str]]
    acl_entries: NotRequired[list[str]]
    acl_digest: NotRequired[str]
    applied: NotRequired[bool]
    verify_published: NotRequired[bool]
    tentative: NotRequired[bool]
    owner: NotRequired[tuple[int, int]]
    parent_owner: NotRequired[tuple[int, int]]
    times: NotRequired[tuple[int, int]]
    seal: NotRequired[bool]
    sealed_image: NotRequired[Image]
    # The (st_dev, st_ino) of the regular file whose content ``image`` describes: the stage the
    # commit publishes (or, for an in-place write, the original). Keys the content image when a
    # later pair moves or restricts that inode (EG2-04-COMPOSE; the in-place chain uses it too).
    identity: NotRequired[list[int]]
    empty: NotRequired[bool]
    inplace: NotRequired[bool]
    refused: NotRequired[bool]


def destination(op: Operation) -> Path:
    """Return the MOVE target; reject an incomplete plan rather than guessing a destination."""
    if 'dst' not in op:
        raise UpgradeError('MOVE has no destination')
    return Path(op['dst'])


def endpoints(op: Operation) -> tuple[Path, ...]:
    entry = Path(op['path'])
    return (entry, destination(op)) if op['kind'] == 'MOVE' else (entry,)


def overlap(a: Path, b: Path) -> bool:
    return a.is_relative_to(b) or b.is_relative_to(a)


def _under(path: Path, roots: set[Path]) -> bool:
    return any(path.is_relative_to(p) for p in roots)


def _trace(p: Path, ops: Sequence[Operation], *,
           move_copy_covers: bool = True) -> tuple[Path, Operation | None]:
    """Trace ``p`` back through earlier moves to the first operation that covers its entry.

    ``move_copy_covers=False`` looks through a MOVE that keeps a copy: its undo renames the entry
    itself back, so an edit below its destination still needs its own pre-image (L-1).
    """
    for op in reversed(ops):
        if op['kind'] in ('CHMOD', 'ACL'):  # Metadata alone cannot supply a content pre-image.
            continue
        a = Path(op['path'])
        if op['kind'] == 'MOVE' and p.is_relative_to(b := destination(op)):
            if move_copy_covers and op.get('keep_move'):
                return p, op
            p = a / p.relative_to(b)
        elif p.is_relative_to(a) or str(p) in op['parents']:
            return p, op
    return p, None


def covering(p: Path, ops: Sequence[Operation], *, move_copy_covers: bool = True) -> Operation | None:
    """The earlier operation whose undo restores the entry at ``p``: a MOVE that keeps a copy, or the
    operation that wrote, removed or created ``p`` or an ancestor. None: a baseline entry."""
    return _trace(p, ops, move_copy_covers=move_copy_covers)[1]


def origin(p: Path, ops: Sequence[Operation]) -> Path | None:
    """Trace moves back to a baseline identity; None means the pre-image is already covered."""
    q, op = _trace(p, ops)
    return q if op is None else None


def inode(path: Path) -> tuple[int, int] | None:
    """(st_dev, st_ino) of the regular file ``path`` itself (a link is not followed); else None."""
    try:
        st = path.lstat()
    except OSError:
        return None
    return (st.st_dev, st.st_ino) if stat.S_ISREG(st.st_mode) and st.st_ino else None


def entry_id(path: Path) -> tuple[int, int] | None:
    """(st_dev, st_ino) of the regular file or real directory ``path`` itself (no link or junction)."""
    try:
        st = path.lstat()
    except OSError:
        return None
    if not (stat.S_ISREG(st.st_mode) or (stat.S_ISDIR(st.st_mode) and not path.is_junction())):
        return None
    return (st.st_dev, st.st_ino) if st.st_ino else None


def holds(entry: Path, inodes: set[tuple[int, int]], *, unknown: bool = True) -> bool:
    """The entry ``entry`` is, or contains, a name of one of ``inodes``. No link or junction is
    followed; an entry that cannot be examined counts as ``unknown``."""
    if not inodes:
        return False
    try:
        st = entry.lstat()
    except FileNotFoundError:
        return False
    except OSError:
        return unknown
    if stat.S_ISREG(st.st_mode):
        return (st.st_dev, st.st_ino) in inodes
    if not stat.S_ISDIR(st.st_mode) or entry.is_junction():
        return False
    try:
        with os.scandir(entry) as it:
            children = [Path(e.path) for e in it]
    except OSError:
        return unknown
    return any(holds(child, inodes, unknown=unknown) for child in children)


def _owned(st: os.stat_result) -> bool:
    """Only the owner (or a privileged user, who needs no grant) may change a mode."""
    return st.st_uid == os.geteuid()


def revert_read_grants(grants: Iterable[tuple[Path, ModeChange]]) -> None:
    """Restore originals that a transaction without COMMIT_INTENT gave owner read (Overlay.grant_read).

    Newest first; only the identified inode, and only while it still has the granted mode
    (otherwise the grant never took effect or something else changed it since; left as is).
    """
    for path, change in reversed(list(grants)):
        if path.parent.resolve() != path.parent:
            continue
        try:
            st = path.lstat()
        except (FileNotFoundError, NotADirectoryError):
            continue
        if (stat.S_ISREG(st.st_mode) and (st.st_dev, st.st_ino) == (change['dev'], change['ino'])
                and stat.S_IMODE(st.st_mode) == change['after']):
            chmod_durable(path, change['before'])


def revert_search_grants(grants: Iterable[tuple[Path, ModeChange]]) -> None:
    """Restore directories that a transaction without COMMIT_INTENT gave owner search.

    Newest first; only the identified inode, and only while it still has the granted mode
    (otherwise the grant never took effect, or something else changed it since: left as is).
    """
    for path, change in reversed(list(grants)):
        if path.parent.resolve() != path.parent:
            continue
        try:
            st = path.lstat()
        except (FileNotFoundError, NotADirectoryError):
            continue
        if (stat.S_ISDIR(st.st_mode) and (st.st_dev, st.st_ino) == (change['dev'], change['ino'])
                and stat.S_IMODE(st.st_mode) == change['after']):
            chmod_durable(path, change['before'])


def _identity(path: Path) -> tuple[int, int, int] | None:
    """Entry identity and size of a companion, without following or opening it."""
    try:
        st = path.lstat()
    except FileNotFoundError:
        return None
    return st.st_dev, st.st_ino, st.st_size


def transform(raw: bytes, encoding: str, newline: str) -> bytes:
    if encoding not in ('utf-8', 'utf-8-sig') or newline not in ('\n', '\r\n'):
        raise ValueError('unsupported text transfer')
    return raw.decode(encoding).replace('\r\n', '\n').replace('\r', '\n').replace('\n', newline).encode()


class Overlay:
    def __init__(self, installation: Installation, journal: Journal, txn: str) -> None:
        self.work = installation.root / '.upgrade'
        self.homes = {home.id: home for home in installation.homes}
        # The supported store names, shared by this transaction's views (View._group).
        self.names: dict[tuple[str, str], StoreName | None] = {}
        self.retained_workspaces: set[Path] = set()
        self.journal = journal
        self.txn = txn
        self.withheld: tuple[Path, ...] = ()
        self.ops: list[Operation] = []
        self.raw_moves: list[tuple[Operation, ...]] = []
        self.discard_failure: DiscardError | None = None
        self.next_slot = 0
        self.stage_modes: dict[Path, tuple[Home, ModeChange]] = {}
        self.modes: dict[Path, tuple[Home, ModeChange]] = {}
        self.directory_homes: dict[Path, Home] = {}
        self.chmod_stages: set[Path] = set()
        # Originals given owner read before COMMIT_INTENT (grant_read): physical -> (logical, home, change).
        self.read_grants: dict[Path, tuple[Path, Home, ModeChange]] = {}
        # The error of a read grant that could not be made (View.own_failure).
        self.grant_failure: Exception | None = None
        # Original directories given owner search before COMMIT_INTENT (grant_search).
        self.search_grants: dict[Path, tuple[Home, ModeChange]] = {}
        self.acls: dict[Path, tuple[Home, AclGrant]] = {}
        # Stages of read-granted originals: stage -> (requested final mode, temporary access).
        # The live stage mode is their union until verification applies the requested mode.
        self.stage_requests: dict[Path, tuple[int, int]] = {}
        # Physical pre-images, including files reached through an earlier overlay MOVE.
        self.stages: dict[Path, Path | None] = {}
        self.preimages: dict[Path, tuple[str, int]] = {}
        self.sidecar_deletes: dict[Path, list[Operation]] = {}
        # Companions a store does not use, left beside it: stage -> [(logical, home, physical, identity)].
        self.inactive: dict[Path, list[tuple[Path, Home, Path, tuple[int, int, int] | None]]] = {}
        self.directories: set[Path] = set()
        self.directory_modes: dict[Path, int] = {}
        self.verbatim: set[Path] = set()
        # A verbatim copy of a stage: (source stage, sha256 of the bytes copied from it).
        self.copy_sources: dict[Path, tuple[Path, str]] = {}
        self.text_copies: dict[Path, tuple[Path, bytes, str, str]] = {}
        self.replacements: dict[Path, Path] = {}
        self.stores: set[Path] = set()
        self.connections: dict[Path, sqlite3.Connection] = {}
        # Stages whose published file the commit hashes again before acknowledging it (HI-06).
        self.verify_after_publish: set[Path] = set()
        self.copied_families: dict[Path, dict[str, Path]] = {}
        self.metadata_companions: dict[Path, str] = {}
        self.plain_mains: dict[Path, str] = {}
        self.raw_baselines: dict[Path, VisibleFamily] = {}
        self.store_lineage: dict[Path, tuple[StoreLineage, ...]] = {}
        self.poisoned = False
        # (st_dev, st_ino) of files an earlier transaction of the baseline wrote in place: a later
        # write to one of them is in place too, so the inode its undo writes back into survives
        # (owner ruling DP9 = A; txn.execute fills it from the baseline chain).
        self.carried: set[tuple[int, int]] = set()
        # The ONE in-place stage of each original inode this transaction writes in place, by
        # (st_dev, st_ino) (DP9c): every name of the inode reads and writes it, so publication,
        # the committed fingerprints and recovery see a single image (last write wins).
        self.inplace_ids: dict[tuple[int, int], Path] = {}
        # ``rmdir`` calls left undone before intent: (home id, rel, reason) (dirmeta.capture).
        self.kept: list[tuple[str, str, str]] = []

    def mode(self, p: Path, default: int) -> int:
        physical = self.lookup(p)
        if physical in self.directory_modes:
            return self.directory_modes[physical]
        if physical in self.stage_requests:
            return self.stage_requests[physical][0]
        if p in self.modes:
            return self.modes[p][1]['after']
        if physical in self.read_grants:
            # A read grant is not a change of the step: without a pending chmod, the original mode.
            return self.read_grants[physical][2]['before']
        return default

    def chmod(self, p: Path, home: Home, mode: int, entry: EntryInfo) -> None:
        physical = self.lookup(p)
        if entry.kind == 'dir' and physical is not None:
            self.guard_workspace_mode(p, physical, mode)
        if physical in self.stages:
            assert physical is not None
            if physical in self.directories:
                self.directory_modes[physical] = mode
                return
            if physical in self.stage_requests:
                # Keep the temporary access until verification; record the requested mode.
                access = self.stage_requests[physical][1]
                self.stage_requests[physical] = mode, access
                mode |= access
            physical.chmod(mode)
            self.chmod_stages.add(physical)
            return
        assert entry.mode is not None
        granted = self.grant_search(physical, home, mode, entry)
        if p not in self.modes:
            self.modes[p] = home, ModeChange(before=entry.mode, after=mode, dev=entry.dev,
                                             ino=entry.ino, directory=entry.kind == 'dir')
        change = self.modes[p][1]
        if granted is not None:
            change['before'] = granted  # the live directory now has the granted mode
        change['after'] = mode
        if change['before'] == mode:
            del self.modes[p]

    def grant_search(self, physical: Path | None, home: Home, mode: int, entry: EntryInfo) -> int | None:
        """Apply the release's owner-search repair to an original directory before looking below it.

        A tagged opener chmods its parent directory before it touches any child
        (v1.0.2:hermes_cli/observability/shared_metrics.py:195-218). Nothing below an owned
        directory without owner search can be looked up, so a chmod that grants owner search to
        such an original is applied live, inside the transaction: a durable ``SEARCH_GRANT``
        record (path, identity, mode before and after) precedes the change, and only the owner
        bits of the requested mode are added. The intent carries the grant as its first
        operations (``seal_modes``); without COMMIT_INTENT the abort path and recovery restore
        the mode (``txn.revert_search_grants``), and every undo restores it too. A chmod the
        release could not apply either (another owner, a different inode, a read-only
        filesystem) changes nothing live. Returns the granted mode, or None.
        """
        if (os.name == 'nt' or os.geteuid() == 0 or physical is None or physical in self.search_grants
                or physical in self.stages or physical.is_relative_to(self.work)
                or entry.kind != 'dir' or not mode & stat.S_IXUSR):
            return None
        try:
            st = physical.lstat()
        except (FileNotFoundError, NotADirectoryError):
            return None  # an implicit parent of a staged create: it gets its mode at commit
        before = stat.S_IMODE(st.st_mode)
        if (not stat.S_ISDIR(st.st_mode) or st.st_uid != os.geteuid() or before & stat.S_IXUSR
                or entry.ino not in (None, st.st_ino) or entry.dev not in (None, st.st_dev)
                or os.statvfs(physical).f_flag & os.ST_RDONLY):
            return None
        grant = ModeChange(before=before, after=before | (mode & 0o700), dev=st.st_dev, ino=st.st_ino,
                           directory=True)
        self.journal.append(self.txn, 'SEARCH_GRANT', {'path': str(physical), 'change': grant})
        self.search_grants[physical] = home, grant
        chmod_durable(physical, grant['after'])
        return grant['after']

    def grant(self, p: Path, home: Home, sid: str, subtree: bool) -> None:
        """Record a Windows ACL grant, applied at commit after every rename (owner ruling D4)."""
        if p in self.acls:
            earlier = self.acls[p][1]
            if earlier['sid'] != sid:
                raise UpgradeError(f'conflicting ACL grants: {p}')
            subtree = subtree or earlier['subtree']
        self.acls[p] = home, AclGrant(sid=sid, subtree=subtree)

    def verify_published(self, p: Path) -> None:
        """Flag the staged file at ``p``: the commit compares the published file with its staged
        fingerprint before acknowledging the operation (``verify_published``, HI-06)."""
        s = self.lookup(p)
        if s is None or s not in self.stages or s in self.directories or s in self.stores:
            raise UpgradeError(f'not a staged file: {p}')
        self.verify_after_publish.add(s)

    def seal_acls(self) -> None:
        # Last: grants apply to the committed entries; parents first, as the release walks.
        for p in sorted(self.acls, key=lambda p: (len(p.parts), str(p))):
            home, grant = self.acls[p]
            op = self._op('ACL', p, home)
            # Held homes are physical (resolved) paths, so a profile reached through a link
            # elsewhere under the target is excluded at its real location (D7).
            below = sorted(h.relative_to(p).as_posix() for h in self.withheld
                           if h != p and h.is_relative_to(p))
            op['acl'] = AclGrant(sid=grant['sid'], subtree=grant['subtree'], exclude=below) \
                if grant['subtree'] and below else grant
            self.ops.append(op)

    def guard_workspace_mode(self, logical: Path, physical: Path, mode: int,
                             workspace: Path | None = None) -> None:
        if os.name == 'nt':
            return
        live = {self.work, *self.retained_workspaces, *(Path(op['base']) for op in self.ops)}
        if workspace is not None:
            live.add(workspace)
        if (any(p.is_relative_to(logical) or p.is_relative_to(physical) for p in live)
                and not directory_access(physical, _DIRECTORY_ACCESS, mode)):
            raise UpgradeError(f'mode would block a live upgrade workspace: {logical}')

    def seal_modes(self) -> None:
        # Structural edits have settled. A mixed change grants bits before publication and
        # restricts them after it, so a rename into a repaired parent can run.
        grants = []
        modes = self.modes.copy()
        for p, home in self.directory_homes.items():
            stage = self.lookup(p)
            if stage is None or stage not in self.directory_modes:
                continue
            info = stage.stat()
            before, after = stat.S_IMODE(info.st_mode), self.directory_modes[stage]
            if before != after:
                modes[p] = home, ModeChange(before=before, after=after, dev=info.st_dev,
                                            ino=info.st_ino, directory=True)
        for p in sorted(modes, key=lambda p: len(p.parts), reverse=True):
            home, change = modes[p]
            source = self.lookup(p)
            interim = change['before'] | change['after']
            if (change['directory'] and source is not None and source not in self.directories
                    and interim & 0o700 != change['before'] & 0o700):
                grant = self._op('CHMOD', source, home)
                grant['change'] = ModeChange(**{**change, 'after': interim})
                grant['grant'] = True
                grants.append(grant)
                change = ModeChange(**{**change, 'before': interim})
            if change['before'] != change['after']:
                op = self._op('CHMOD', p, home)
                op['change'] = change
                # An implicit parent is accessible at its private creation mode, but
                # has no inode to ask until the first descendant is published.
                if change['directory'] and not self._readable_mode(source, change['after']):
                    op['seal'] = True
                self.ops.append(op)
        # Order: live search grants (forward replay finds them applied, and every undo restores
        # the original mode after everything below the directory is back), the directories' own
        # grants, owner read for the fsyncs under the modes those leave, live read grants.
        searches = []
        for physical, (home, change) in self.search_grants.items():
            op = self._op('CHMOD', physical, home)
            op['change'] = change
            op['search_grant'] = True
            searches.append(op)
        grants.sort(key=lambda op: len(Path(op['path']).parts))
        self.ops[:0] = self._read_grant_ops()
        self.ops[:0] = [*sorted(searches, key=lambda op: len(Path(op['path']).parts)), *grants,
                        *self._sync_grant_ops(grants)]
        self.ops.sort(key=lambda op: bool(op.get('seal')))

    def release_home(self, home: Home) -> None:
        """Undo the repairs staged for a home that a hold withholds: pending modes and live grants.

        A held home is left byte-identical. A grant's journal record stays; recovery reverts only
        an inode that still has the granted mode, so a grant reverted here is never applied twice.
        """
        for physical, (_, owner, grant) in list(self.read_grants.items()):
            if owner == home:
                revert_read_grants(((physical, grant),))
                del self.read_grants[physical]
        for physical, (owner, grant) in reversed(list(self.search_grants.items())):
            if owner == home:
                revert_search_grants(((physical, grant),))
                del self.search_grants[physical]
        self.modes = {p: v for p, v in self.modes.items() if v[0] != home}

    def _sync_grant_ops(self, grants: Sequence[Operation]) -> list[Operation]:
        """Owner read around the directory fsyncs of the commit renames (POSIX only).

        Every commit rename and unlink syncs the directory holding the entry (lib/fsx.py
        replace, remove_tree), and a POSIX directory can only be opened for that fsync with
        read permission. A directory the user owns but cannot read (e.g. 0300, which the
        release writes into) gets a journaled temporary owner-read grant: an opening CHMOD
        (``sync_grant='open'``) ahead of every rename and a closing CHMOD back to the
        original mode after them, so the pair completes with the mode it found and every undo
        regrants read for the inverse renames before it restores the mode. A pending chmod of
        the same directory closes the grant itself. ``grants`` are the pending owner-bit grants
        that run just before (``seal_modes``): the mode one leaves is the mode found. A directory
        that cannot be read nor granted (another owner) refuses the pair before the intent: never
        a skipped fsync.
        """
        if os.name == 'nt':
            return []
        directories: dict[Path, str] = {}
        for op in self.ops:
            if op['kind'] in ('CHMOD', 'ACL', 'EXTERNAL'):
                continue
            entries = (Path(op['path']), destination(op)) if op['kind'] == 'MOVE' else (Path(op['path']),)
            for entry in entries:
                directories.setdefault(existing_parent(entry.parent), op['home'])
        front = []
        granted = {Path(op['path']): op['change']['after'] for op in grants if 'change' in op}
        for directory, home_id in directories.items():
            if granted.get(directory, 0) & stat.S_IRUSR:
                continue
            try:
                os.close(os.open(directory, os.O_RDONLY | os.O_DIRECTORY))
                continue
            except PermissionError:
                pass
            st = directory.lstat()
            if not stat.S_ISDIR(st.st_mode) or not _owned(st):
                raise UpgradeError(f'cannot sync directory without read permission: {directory}')
            if any(op['kind'] in ('MOVE', 'DELETE', 'REPLACE') and directory.is_relative_to(op['path'])
                   for op in self.ops):
                raise UpgradeError(f'cannot sync a directory the migration also moves: {directory}')
            home = self.homes[home_id]
            mode = granted.get(directory, stat.S_IMODE(st.st_mode))
            change = ModeChange(before=mode, after=mode | stat.S_IRUSR, dev=st.st_dev, ino=st.st_ino,
                                directory=True)
            op = self._op('CHMOD', directory, home)
            op['change'] = change
            op['sync_grant'] = 'open'
            front.append(op)
            pending = next((o for o in self.ops if o['kind'] == 'CHMOD' and Path(o['path']) == directory),
                           None)
            if pending is not None:
                pending['change'] = ModeChange(**{**pending['change'], 'before': change['after']})
                continue
            close = self._op('CHMOD', directory, home)
            close['change'] = ModeChange(**{**change, 'before': change['after'], 'after': mode})
            close['sync_grant'] = 'close'
            self.ops.append(close)
        return front

    @staticmethod
    def _readable_mode(source: Path | None, mode: int) -> bool:
        if source is not None and source.exists():
            return directory_access(source, os.R_OK | os.X_OK, mode)
        return os.name == 'nt' or os.geteuid() == 0 or mode & 0o500 == 0o500

    def check_commit_access(self) -> None:
        """Check every rename and mkdir against the directory state at its operation index."""
        modes: dict[Path, int] = {}
        for i, op in enumerate(self.ops):
            path = Path(op['path'])
            kind = op['kind']
            if kind == 'ACL':
                continue  # Windows only; an entry it cannot change is reported, not refused (D4)
            if kind == 'CHMOD':
                transient = op.get('grant') or op.get('sync_grant') == 'open'
                if not transient:
                    self._check_chmod_target(op, i)  # a grant checks its owner below
                if transient:
                    change = op.get('change')
                    if change is None:
                        raise CommitAccessError(f'missing directory grant: {path}')
                    try:
                        st = path.lstat()
                    except OSError as exc:
                        raise CommitAccessError(f'cannot inspect directory grant: {path}') from exc
                    if st.st_uid != os.geteuid() and os.geteuid() != 0:
                        raise CommitAccessError(f'cannot grant directory permissions: {path}')
                    self._check_directory(path.parent, i, modes, create=False, access=os.X_OK)
                    modes[path] = change['after']
                continue
            if kind == 'REPLACE' and op.get('inplace'):
                # Written through the existing inode: its directory needs search only.
                self._check_directory(path.parent, i, modes, create=False, access=os.X_OK)
            elif kind != 'CREATE':
                self._check_directory(path.parent, i, modes, create=kind == 'EXTERNAL')
            if kind == 'MOVE' and op.get('keep_move'):
                self._check_move_copy(op, i)
            if kind in ('CREATE', 'MOVE'):
                parent = (destination(op) if kind == 'MOVE' else path).parent
                self._check_directory(parent, i, modes, create=True)
            if kind in ('MOVE', 'DELETE') and not op.get('empty'):  # os.rmdir renames nothing
                self._check_structural_directory(op, i, modes)
            if kind != 'EXTERNAL':
                self._check_directory(Path(op['backup']).parent, 0, modes, create=True)
                if kind in ('CREATE', 'REPLACE'):
                    self._check_directory(Path(op['stage']).parent, 0, modes, create=False)

    def _check_chmod_target(self, op: Operation, index: int) -> None:
        """Only the owner (or root) may chmod; a read-only filesystem refuses every mode change."""
        if os.name == 'nt':
            return
        real = self._lookup(Path(op['path']), index)
        if real is None:
            return
        try:
            st = real.lstat()
        except FileNotFoundError:
            return  # an implicit parent: created by the publication itself, owned by us
        except OSError as exc:
            raise CommitAccessError(f'cannot inspect mode target: {op["path"]}') from exc
        if st.st_uid != os.geteuid() and os.geteuid() != 0:
            raise CommitAccessError(f'cannot change the mode of an entry owned by another user: {op["path"]}')
        if os.statvfs(real).f_flag & os.ST_RDONLY:
            raise CommitAccessError(f'cannot change a mode on a read-only filesystem: {op["path"]}')

    def _check_move_copy(self, op: Operation, index: int) -> None:
        """A first MOVE retains a copy of its source: every entry must be copyable before the intent."""
        real = self._lookup(Path(op['path']), index)
        if real is None or real.is_symlink():
            return
        try:
            st = real.lstat()
        except OSError as exc:
            raise CommitAccessError(f'cannot inspect commit pre-image: {op["path"]}') from exc
        if stat.S_ISDIR(st.st_mode):
            self._check_copyable_tree(Path(op['path']), real, index)
            return
        if not stat.S_ISREG(st.st_mode):
            raise CommitAccessError(f'cannot copy commit pre-image (special file): {op["path"]}')
        if not os.access(real, os.R_OK, **_ACCESS_OPTIONS):
            raise CommitAccessError(f'cannot read commit pre-image: {op["path"]}')

    def _check_copyable_tree(self, logical: Path, real: Path, index: int) -> None:
        """Sockets cannot be copied and opening a FIFO blocks: refuse them before the intent.

        Only entries still in the subtree at this operation are copied: one removed, moved away or
        replaced earlier in the pair is gone by then. Access itself is checked by the structural walk.
        """
        pending = [(logical, real)]
        while pending:
            here, directory = pending.pop()
            try:
                entries = list(directory.iterdir())
            except OSError:
                continue  # reported by _check_structural_directory
            for entry in entries:
                if self._lookup(here / entry.name, index) != entry or entry.is_symlink():
                    continue
                kind = entry.lstat().st_mode
                if stat.S_ISDIR(kind):
                    pending.append((here / entry.name, entry))
                elif not stat.S_ISREG(kind):
                    raise CommitAccessError(f'cannot copy commit pre-image (special file): {entry}')

    def _check_structural_directory(self, op: Operation, index: int, modes: dict[Path, int]) -> None:
        if os.name == 'nt':
            return
        path = Path(op['path'])
        real = self._lookup(path, index)
        if real is None or real.is_symlink() or not real.is_dir():
            return
        move = op['kind'] == 'MOVE'
        dest = destination(op) if move else Path(op['backup'])
        if path.parent != dest.parent:
            self._check_directory(path, index, modes, create=False, access=os.W_OK | os.X_OK)
        if not move:
            return
        pending = [real]
        while pending:
            directory = pending.pop()
            logical = path / directory.relative_to(real)
            self._check_directory(logical, index, modes, create=False, access=os.R_OK | os.X_OK)
            # Planning cannot inspect descendants until the grant actually runs.
            # Refuse rather than write intent for a subtree we did not inspect.
            try:
                for entry in directory.iterdir():
                    # Earlier operations may already have removed, replaced or moved this entry
                    # away; it is no longer part of the subtree when this rename runs.
                    if self._lookup(logical / entry.name, index) != entry:
                        continue
                    if not entry.is_symlink() and entry.is_dir():
                        pending.append(entry)
                    elif not entry.is_symlink() and not os.access(entry, os.R_OK, **_ACCESS_OPTIONS):
                        raise CommitAccessError(f'cannot read commit pre-image: {entry}')
            except OSError as exc:
                raise CommitAccessError(f'cannot inspect commit directory: {logical}') from exc

    def _check_directory(self, path: Path, index: int, modes: dict[Path, int], *, create: bool,
                         access: int = _DIRECTORY_ACCESS) -> None:
        """Resolve existing ancestors through earlier operations; new parents are private and writable."""
        for parent in (path, *path.parents):
            original = self._lookup(parent, index)
            try:
                if original is not None and directory_access(original, access, modes.get(original)):
                    access = os.X_OK
                    create = False
                    continue
            except FileNotFoundError:
                if create or self._planned_parent(parent, index):
                    continue
            except OSError as exc:
                raise CommitAccessError(f'cannot access commit directory: {parent}: {exc}') from exc
            if original is None and create:
                continue
            raise CommitAccessError(f'cannot access commit directory: {parent}')

    def _planned_parent(self, path: Path, end: int) -> bool:
        """An implicit directory can itself move before a later operation uses it."""
        for i in range(end - 1, -1, -1):
            op = self.ops[i]
            if op['kind'] in ('CHMOD', 'ACL'):
                continue
            if str(path) in op['parents']:
                return True
            source = Path(op['path'])
            if op['kind'] == 'MOVE' and path.is_relative_to(target := destination(op)):
                path = source / path.relative_to(target)
            elif path.is_relative_to(source):
                return False
        return False

    def lookup(self, p: Path) -> Path | None:
        """Translate a virtual entry through pending renames, writes and tombstones."""
        return self._lookup(p, len(self.ops))

    def _lookup(self, p: Path, end: int) -> Path | None:
        for i in range(end - 1, -1, -1):
            op = self.ops[i]
            if op['kind'] in ('CHMOD', 'ACL', 'EXTERNAL'):
                continue
            a = Path(op['path'])
            if op['kind'] == 'MOVE' and p.is_relative_to(b := destination(op)):
                p = a / p.relative_to(b)
            elif p.is_relative_to(a):
                if op['kind'] in ('REPLACE', 'CREATE'):
                    return Path(op['stage']) / p.relative_to(a)
                return None
        return p

    def private(self, q: Path) -> bool:
        """Whether the physical path ``q`` is the tool's own: its workspace, or the slot of a stage."""
        return q.is_relative_to(self.work) or any(q.is_relative_to(s.parent) for s in self.stages)

    def shared(self, q: Path | None) -> Path | None:
        """The in-place stage of the ORIGINAL regular file ``q``'s inode, reached through another
        name than the one that staged it (a hard link, DP9c); None otherwise."""
        if q is None or not self.inplace_ids or q in self.stages:
            return None
        identity = inode(q)
        return None if identity is None else self.inplace_ids.get(identity)

    def content(self, p: Path) -> Path | None:
        """``lookup`` for reading bytes: every name of an inode written in place reads its stage."""
        q = self.lookup(p)
        return self.shared(q) or q

    def children(self, p: Path) -> set[str]:
        """Reconstruct immediate children through renames, including implicit parents."""
        edits = []
        for op in reversed(self.ops):
            if op['kind'] in ('CHMOD', 'ACL', 'EXTERNAL'):
                continue
            a = Path(op['path'])
            if op['kind'] == 'MOVE':
                b = destination(op)
                if p.is_relative_to(b):
                    p = a / p.relative_to(b)
                    continue
                if b.is_relative_to(p):
                    edits.append((b.relative_to(p).parts[0], True))
            if p.is_relative_to(a):
                names = set()
                break
            if a.is_relative_to(p):
                rel = a.relative_to(p).parts
                if op['kind'] in ('REPLACE', 'CREATE'):
                    edits.append((rel[0], True))
                elif len(rel) == 1:
                    edits.append((rel[0], False))
        else:
            names = {q.name for q in p.iterdir()} if p.is_dir() else set()
        for name, add in reversed(edits):
            (names.add if add else names.discard)(name)
        return names

    def is_dir(self, p: Path) -> bool:
        """Test directories in the virtual tree, including newly created empty parents."""
        for op in reversed(self.ops):
            if op['kind'] in ('CHMOD', 'ACL', 'EXTERNAL'):
                continue
            a = Path(op['path'])
            if str(p) in op['parents']:
                return True
            if op['kind'] == 'MOVE' and p.is_relative_to(b := destination(op)):
                p = a / p.relative_to(b)
            elif p.is_relative_to(a):
                return op['kind'] in ('CREATE', 'REPLACE') and (Path(op['stage']) / p.relative_to(a)).is_dir()
        return p.is_dir()

    def _exists(self, p: Path) -> bool:
        """Test the entry, not its target, for structural operations."""
        q = self.lookup(p)
        if q is not None:
            try:
                q.lstat()
            except (FileNotFoundError, NotADirectoryError):
                pass
            except PermissionError as exc:
                raise CommitAccessError(f'cannot inspect commit entry: {p}') from exc
            else:
                return True
        return self.is_dir(p)

    def _op(self, kind: Kind, p: Path, home: Home, dst: Path | None = None, *,
            inplace: bool = False) -> Operation:
        """Allocate unique replay slots on the same filesystem as the real directory entry. An
        in-place write renames nothing into its target's directory: its slots stay in the workspace."""
        for held in self.withheld:
            for path in (p, dst):
                if path is not None and (path.is_relative_to(held)
                                         or (kind in ('DELETE', 'MOVE') and held.is_relative_to(path))):
                    raise ReadOnlyViewError(f'path overlaps held home: {path}')
        base = self.work / f'txn-{self.txn}'
        device_path = p.parent if p.is_symlink() else p
        if kind not in ('CHMOD', 'ACL') and not inplace and (not p.is_relative_to(self.work.parent)
                                or not same_filesystem(self.work, device_path)):
            if not same_filesystem(device_path, p.parent):
                raise UpgradeError(f'cannot rename a mount point: {p}')
            base = existing_parent(p.parent) / f'.hermes-upgrade-{self.txn}'
            for logical, (_, change) in self.modes.items():
                if change['directory'] and (physical := self.lookup(logical)) is not None:
                    self.guard_workspace_mode(logical, physical, change['after'], base)
        label = 'root' if home.profile is None else 'profile-' + home.profile
        rel = p.relative_to(home.path) if p.is_relative_to(home.path) else Path(p.name)
        slot = Path(label) / str(self.next_slot) / rel
        self.next_slot += 1
        op = Operation(kind=kind, path=str(p), home=home.id, rel=rel.as_posix(), base=str(base),
                       stage=str(base / 'stage' / slot), backup=str(base / 'backup' / slot), parents=[])
        for slot_name in ('stage', 'backup'):
            private_directory(Path(op[slot_name]).parent, create=False)
        if dst is not None:
            op['dst'] = str(dst)
        if kind in ('CREATE', 'MOVE'):
            # Filled by OP_PARENTS at publication; its presence marks parents tracked by identity (EF2).
            op['directory_ids'] = {}
            op['parents'] = self._parents(dst or p)
            for parent in op['parents']:
                # An implicit directory named like a companion would shadow the store's recovery file.
                if self.guard_companion(Path(parent), home):
                    raise self.family_error(Path(parent), home, 'reserved SQLite companion')
            if op['parents'] and (owner := ownership.owner_of(existing_parent((dst or p).parent))):
                op['parent_owner'] = owner
        return op

    def _parents(self, p: Path) -> list[str]:
        missing = []
        for parent in p.parents:
            if self._exists(parent):
                q = self.lookup(parent)
                if q is not None and q.exists() and not q.is_dir():
                    raise NotADirectoryError(parent)
                break
            missing.append(str(parent))
        return missing

    def stage(self, p: Path, home: Home, *, create: bool, store: bool = False,
              copy_from: Path | None = None, directory_mode: int | None = None,
              data: bytes | None = None, preserve_metadata: bool = False,
              family_slot: Path | None = None, inplace: bool = False) -> Path:
        """Copy on first write; aliases of a real file return the same staged path. ``inplace``: the
        commit writes the staged bytes into the existing inode instead of renaming the stage over it."""
        q = self.lookup(p)
        exists = self._exists(p)
        self._guard_copied_member(p, home)
        if create and exists:
            raise FileExistsError(p)
        if not create and not exists:
            raise FileNotFoundError(p)
        if exists and (shared := self.shared(q)) is not None:
            # Another name of an inode this transaction already writes in place: the same stage,
            # so every name ends with the last write (DP9c). A store cannot be in place.
            if store:
                raise UpgradeError(f'a store on a file this migration writes in place: {p}')
            assert q is not None
            self.replacements.setdefault(q, shared)
            q, inplace = shared, True
        elif not inplace and exists and self._carried(self.stages.get(q, q) if q is not None else None):
            if store:
                raise UpgradeError(f'a store on a file an earlier migration wrote in place: {p}')
            inplace = True
        if q is not None and q in self.stages:
            if q.is_dir():
                raise IsADirectoryError(p)
            if self.stages[q] is not None and any(
                op['kind'] == 'REPLACE' and op['stage'] == str(q) and bool(op.get('inplace')) != inplace
                for op in self.ops
            ):
                raise UpgradeError(f'one file written both in place and by replacement: {p}')
            if data is not None:
                self._rewrite(q, data)
            self.text_copies.pop(q, None)
            if q in self.verbatim:
                for existing in self.ops:
                    if existing['stage'] == str(q):
                        existing.pop('times', None)
                        break
            self.verbatim.discard(q)  # A further writable handle no longer promises a verbatim copy.
            return q
        if inplace and (not exists or q is None or q.is_symlink() or not q.is_file() or store):
            raise UpgradeError(f'an in-place write needs an existing regular file: {p}')
        op = self._op('REPLACE' if exists else 'CREATE', p, home, inplace=inplace)
        if inplace:
            assert q is not None
            st = q.stat()
            op['inplace'] = True
            op['identity'] = [st.st_dev, st.st_ino]
        if family_slot is not None:
            op['stage'] = str(family_slot)
        s = Path(op['stage'])
        kind = 'store' if store else 'copy' if exists else 'create'
        if directory_mode is not None:
            kind = 'directory'
            self.directories.add(s)
        self.journal.append(self.txn, 'STAGED', dict(path=str(p), base=op['base'], stage=str(s), kind=kind))
        private_directory(s.parent)
        if exists:
            if q is None or not q.is_file():
                raise IsADirectoryError(p)
            self.grant_read(q, p, home)
            pending = self.modes.get(p)
            # Keep the pre-image copy private until its final mode is applied. The
            # owner-write bit is needed only for the engine's private rewrite.
            mask = (pending[1]['after'] | stat.S_IWUSR) if pending else 0o7777
            digest = copy_file(q, s, writable=True, fingerprint=True, max_mode=mask)
            assert digest is not None
            if data is not None:
                s.write_bytes(data)
            granted = self.read_grants.get(q)
            if granted is not None:
                # The copy has the granted live mode. Keep only the owner bits the grant added
                # to copy and verify it, separate from the requested final mode (the pending
                # chmod, or the pre-grant mode when the step withdrew it).
                grant = granted[2]
                requested = self.modes[p][1]['after'] if p in self.modes else grant['before']
                access = grant['after'] & ~grant['before'] & (stat.S_IRUSR | stat.S_IWUSR)
                if p not in self.modes:
                    access |= stat.S_IWUSR  # the private-rewrite bit, as for any unchanged copy
                self.stage_requests[s] = requested, access
                s.chmod(requested | access)
            if p in self.modes:
                if granted is None:
                    s.chmod(self.modes[p][1]['after'])
                self.stage_modes[s] = self.modes.pop(p)
                self.chmod_stages.add(s)
            self.preimages[s] = digest, granted[2]['before'] if granted else q.stat().st_mode & 0o7777
            self.replacements[q] = s
        elif directory_mode is not None:
            s.mkdir(mode=0o700 if os.name != 'nt' else directory_mode)
            if os.name != 'nt':
                s.chmod(0o700)
                self.directory_modes[s] = directory_mode
                self.directory_homes[p] = home
        elif copy_from is not None:
            source_stat = copy_from.stat() if preserve_metadata else None
            copied = copy_file(copy_from, s, fingerprint=copy_from in self.stages)
            if source_stat is not None:
                shutil.copystat(copy_from, s)
                op['times'] = source_stat.st_atime_ns, source_stat.st_mtime_ns
            self.verbatim.add(s)
            if copy_from in self.stages:
                # The parse exemption covers only the revision copied: the staged source must
                # still hold exactly these bytes when it is itself verified (EF3).
                assert copied is not None
                self.copy_sources[s] = copy_from, copied
        else:
            create_private_file(s)
            if data is not None:
                s.write_bytes(data)
        owner_source = q if exists and q is not None else existing_parent(p.parent)
        owner = ownership.owner_of(owner_source)
        if owner is not None and not inplace:  # an in-place write keeps the inode and its owner
            op['owner'] = owner
        self.ops.append(op)
        self.stages[s] = q if exists else None
        if inplace and (identity := inode(q) if q is not None else None) is not None:
            self.inplace_ids[identity] = s
        return s

    def _carried(self, physical: Path | None) -> bool:
        """The ORIGINAL regular file ``physical`` is an inode the baseline already wrote in place."""
        if physical is None or not self.carried:
            return False
        return inode(physical) in self.carried

    def _rewrite(self, stage: Path, data: bytes) -> None:
        if stage in self.stores:
            raise UpgradeError(f'use store operations to edit an open SQLite stage: {stage.name}')
        mode = stat.S_IMODE(stage.stat().st_mode)
        scratch = stage.parent / f'.write-{self.next_slot}'
        self.next_slot += 1
        scratch.touch(mode=mode & 0o600, exist_ok=False)
        if os.name != 'nt':
            scratch.chmod(mode & 0o600)
        try:
            if os.name != 'nt' and not mode & stat.S_IWUSR:
                raise PermissionError(f'staged file is not writable: {stage}')
            scratch.write_bytes(data)
            if os.name != 'nt':
                scratch.chmod(mode)
            scratch.replace(stage)
        finally:
            scratch.unlink(missing_ok=True)

    def copy(self, src: Path, dst: Path, home: Home, *, preserve_metadata: bool = False) -> None:
        """Record an ordinary CREATE; the verbatim parse exemption is verification-only state."""
        source = self.content(src)
        if self.is_dir(src):
            raise IsADirectoryError(src)
        if source is None or not source.is_file():
            raise FileNotFoundError(src)
        if self.guard_companion(dst, home, source=source):
            return
        self.grant_read(source, src, home)
        stage = self.stage(dst, home, create=True, copy_from=source, preserve_metadata=preserve_metadata)
        if src in self.modes:
            stage.chmod(self.modes[src][1]['after'])

    def copy_text(self, src: Path, dst: Path, home: Home, encoding: str, newline: str) -> None:
        source = self.content(src)
        if source is None:
            raise FileNotFoundError(src)
        self.grant_read(source, src, home)
        raw = source.read_bytes()
        data = transform(raw, encoding, newline)
        self.guard_family_split(src, home, copy_main=True)
        stage = self.stage(dst, home, create=True)
        stage.write_bytes(data)
        self.text_copies[stage] = (source, hashlib.sha256(raw).digest(), encoding, newline)

    def parse_exempt(self, stage: Path) -> bool:
        """A verbatim copy needs no parse check of its own while its source is an original, or a live
        stage that still holds the copied bytes (that stage is verified in the same pass).

        A source rewritten or edited in place after the copy no longer vouches for the copied revision,
        so the copy is then parsed like any other staged document.
        """
        if stage not in self.verbatim:
            return False
        if stage not in self.copy_sources:
            return True
        source, digest = self.copy_sources[stage]
        return source in self.stages and source.is_file() and sha256_file(source) == digest

    def text_verified(self, stage: Path) -> bool:
        if stage not in self.text_copies:
            return False
        source, digest, encoding, newline = self.text_copies[stage]
        # A later edit (including through a moved alias) lives in its own stage.
        source = self.replacements.get(source, source)
        raw = source.read_bytes()
        if hashlib.sha256(raw).digest() != digest:
            return False
        if stage.read_bytes() != transform(raw, encoding, newline):
            raise VerificationError(f'text transfer differs from source: {stage.name}')
        return True

    def remove(self, p: Path, home: Home, *, raw_family: bool = False) -> None:
        """Hide an entry now; preserve the original until commit."""
        if not raw_family:
            self._guard_copied_member(p, home)
            self.guard_companion(p, home)
            self.guard_family_split(p, home)
        if not self._exists(p):
            raise FileNotFoundError(p)
        self.ops.append(self._op('DELETE', p, home))
        self.modes = {q: v for q, v in self.modes.items() if not q.is_relative_to(p)}

    def rmdir(self, p: Path, home: Home) -> None:
        """A DELETE that publishes only an empty directory (``os.rmdir``), rechecked at commit."""
        self.remove(p, home)
        self.ops[-1]['empty'] = True

    def keep(self, home: Home, rel: str, reason: str) -> None:
        """Record an ``rmdir`` the engine leaves undone before intent (one notice per directory)."""
        if all(k[:2] != (home.id, rel) for k in self.kept):
            self.kept.append((home.id, rel, reason))

    def children_before(self, index: int) -> set[str]:
        """Children of an ``empty`` DELETE's directory as the operations before it leave them."""
        p = Path(self.ops[index]['path'])
        ops, self.ops = self.ops, self.ops[:index]
        try:
            return self.children(p)
        finally:
            self.ops = ops

    def move(self, a: Path, b: Path, home: Home, *, raw_family: bool = False) -> None:
        """Schedule an atomic entry rename without following a leaf link."""
        if not raw_family:
            self._guard_copied_member(a, home)
            self.guard_companion(a, home)
            self.guard_family_split(a, home)
            if self.guard_companion(b, home, source=self.lookup(a)):
                return
        if not self._exists(a):
            raise FileNotFoundError(a)
        if self._exists(b):
            raise FileExistsError(b)
        if b.is_relative_to(a) or not same_filesystem(a.parent, b.parent):
            raise UpgradeError(f'invalid MOVE: {a} -> {b}')
        self.ops.append(self._op('MOVE', a, home, b))
        self.modes = {b / q.relative_to(a) if q.is_relative_to(a) else q: v
                      for q, v in self.modes.items()}
        self.directory_homes = {b / q.relative_to(a) if q.is_relative_to(a) else q: h
                                for q, h in self.directory_homes.items()}

    def move_store_raw(self, src: Path, dst: Path, home: Home, companions: dict[str, Path | None]) -> None:
        if companions.keys() - set(SIDECARS):
            raise ValueError('unknown SQLite companion suffix')
        main = self.lookup(src)
        if main in self.stores:
            raise self.family_error(src, home, 'close or discard writable store before moving its family',
                                    writer=True)
        if main is None or not main.is_file() or main.is_symlink():
            raise StoreFamilyError(src.relative_to(home.path).as_posix(), 'out-of-scope')
        pairs = [(src, dst)]
        for suffix in SIDECARS:
            if self._exists(StoreFamily(dst).member(suffix)):
                raise self.family_error(StoreFamily(dst).member(suffix), home,
                                        'destination already has a SQLite companion')
            path = StoreFamily(src).member(suffix)
            if not self._exists(path):
                continue
            member = self.lookup(path)
            if member is None or member.is_symlink() or not member.is_file():
                raise StoreFamilyError(path.relative_to(home.path).as_posix(), 'out-of-scope')
            if suffix not in companions:
                raise self.family_error(path, home, 'missing disposition for SQLite companion')
            if (target := companions[suffix]) is not None:
                pairs.append((path, target))
        for suffix, target in companions.items():
            for other in SIDECARS:
                if target is not None and other != suffix and target == StoreFamily(dst).member(other):
                    raise self.family_error(target, home,
                                            f'SQLite companion {suffix} must keep its own suffix')
        targets = {b for _, b in pairs}
        if len(targets) != len(pairs) or any(
            p != q and p.is_relative_to(q) for p in targets for q in targets
        ):
            raise self.family_error(dst, home, 'overlapping SQLite family destinations')
        previous = self.ops.copy(), self.modes, self.directory_homes, self.next_slot
        for _, b in pairs:
            if self.guard_companion(b, home):
                raise self.family_error(b, home, 'reserved SQLite companion')
        try:
            for a, b in pairs:
                self.move(a, b, home, raw_family=True)
        except Exception:
            self.ops, self.modes, self.directory_homes, self.next_slot = previous
            raise
        self.raw_moves.append(tuple(self.ops[len(previous[0]):]))

    @staticmethod
    def family_error(path: Path, home: Home, detail: str, *, writer: bool = False) -> StoreFamilyError:
        label = path.relative_to(home.path).as_posix() if path.is_relative_to(home.path) else path.name
        return StoreFamilyError(label, 'writer-open' if writer else 'member-changed', detail=detail)

    def _recognized_main(self, path: Path) -> Path | None:
        main = self.lookup(path)
        if main is not None and not main.is_symlink() and main.is_file():
            if main in self.stores or main in self.copied_families:
                return main
            try:
                with main.open('rb') as raw:
                    if raw.read(16) == b'SQLite format 3\0':
                        return main
            except PermissionError:
                # With a companion we cannot prove this unreadable file is safe to split.
                if any(self._exists(StoreFamily(path).member(suffix)) for suffix in SIDECARS):
                    return main
        return None

    def companion_main(self, path: Path) -> Path | None:
        """The recognized main whose companion name this path carries."""
        folded = path.name.casefold()
        for suffix in SIDECARS:
            # Case-insensitive filesystems (APFS, NTFS) name the same companion either way.
            if folded.endswith(suffix) and len(path.name) > len(suffix):
                main = self._recognized_main(path.with_name(path.name[:-len(suffix)]))
                if main is not None:
                    return main
        return None

    def guard_companion(self, path: Path, home: Home, *, data: bytes | None = None,
                        source: Path | None = None, metadata_stage: bool = False) -> bool:
        """Reserve companion names; return True for an identical pre-writer no-op."""
        if (main := self.companion_main(path)) is None:
            return False
        current = self.lookup(path)
        if main not in self.stores and current is not None and not current.is_symlink() and current.is_file():
            if metadata_stage and main not in self.copied_families:
                return True
            if data is not None and current.read_bytes() == data:
                return True
            if source is not None and source.is_file() and sha256_file(current) == sha256_file(source):
                return True
        raise self.family_error(path, home, 'reserved SQLite companion')

    def family_in_use(self, path: Path) -> bool:
        """A recognized main with a present companion: its bytes are not a plain file's."""
        return self._recognized_main(path) is not None and any(
            self._exists(StoreFamily(path).member(suffix)) for suffix in SIDECARS)

    def guard_family_split(self, path: Path, home: Home, *, copy_main: bool = False) -> None:
        main = self._recognized_main(path)
        self._guard_unobserved(path, home)
        if main is not None and (self.sidecar_deletes.get(main) or any(
            self._exists(StoreFamily(path).member(suffix))
            or (main in self.stores and StoreFamily(main).member(suffix).exists()) for suffix in SIDECARS
        )):
            advice = 'use copy_store' if copy_main else 'use move_store_raw or move the containing directory'
            raise self.family_error(path, home, f'cannot split a SQLite family; {advice}')

    def verify_store_publication(self, op: Operation) -> bool:
        """The checkpointed writer must publish as a standalone main."""
        path, stage = Path(op['path']), Path(op['stage'])
        for later in self.ops[self.ops.index(op) + 1:]:
            source = Path(later['path'])
            if later['kind'] == 'MOVE' and path.is_relative_to(source):
                path = destination(later) / path.relative_to(source)
        if self.lookup(path) != stage:
            return False
        home = self.homes[op['home']].path
        label = path.relative_to(home).as_posix() if path.is_relative_to(home) else path.name
        left = {companion(path, '-' + side.name.rpartition('-')[2])
                for side, *_ in self.inactive.get(stage, ())}
        for suffix in SIDECARS:
            # The companions the store does not use stay beside it (check_companions).
            if (side := companion(path, suffix)) not in left and self._exists(side):
                raise StoreFamilyError(label + suffix, 'member-changed',
                                       detail='unexpected published SQLite companion')
        return True

    def discard(self, roots: set[Path], label: str) -> None:
        """Remove an independent set of overlay operations, not the physical slots."""
        if any(overlap(p, h) for p in roots for h in self.withheld):
            raise ReadOnlyViewError(label)
        try:
            self._cancel(roots, label)
        except DiscardError as exc:
            if self.discard_failure is None:
                self.discard_failure = exc
            raise

    def _cancel(self, roots: set[Path], label: str) -> None:
        groups = self._discard_groups()
        for main, sides in groups:
            if any(_under(p, roots) for p in sides) and not _under(main, roots):
                raise DiscardError(label, 'family-member')
        for main, sides in groups:
            if _under(main, roots):
                roots.update(sides)

        edits = [op for op in self.ops if op['kind'] != 'EXTERNAL']

        def container(op: Operation, p: Path, q: Path) -> bool:
            # A directory created by this pair holds later edits without depending on them;
            # everything below it was necessarily staged after it, in its own coordinates.
            return q != p and q.is_relative_to(p) and Path(op['stage']) in self.directories

        if any(q != p and q.is_relative_to(p) and not _under(p, roots) and not container(op, p, q)
               for op in edits for p in endpoints(op) for q in roots):
            raise DiscardError(label, 'dependent-operation')
        dropped = {id(op) for op in edits if any(_under(p, roots) for p in endpoints(op))}
        for group in self.raw_moves:
            if any(id(op) in dropped for op in group):
                if id(group[0]) not in dropped:
                    raise DiscardError(label, 'family-member')
                dropped.update(map(id, group))
        if not dropped and not any(_under(p, roots) for p in (*self.modes, *self.acls)):
            return

        retained = [op for op in edits if id(op) not in dropped]
        outside = {p for op in edits if id(op) in dropped for p in endpoints(op) if not _under(p, roots)}
        dropped_stages = {Path(op['stage']) for op in edits if id(op) in dropped}
        if (any(overlap(p, q) and not container(op, p, q)
                for op in retained for p in endpoints(op) for q in roots | outside)
                or any(overlap(p, q) for p in self.modes if not _under(p, roots) for q in outside)
                or any(stage not in dropped_stages and source in dropped_stages
                       for stage, (source, _, _, _) in self.text_copies.items())):
            raise DiscardError(label, 'dependent-operation')
        self._install_discard(dropped, roots)

    def _discard_groups(self) -> list[tuple[Path, set[Path]]]:
        groups = []
        for op in self.ops:
            stage = Path(op['stage'])
            if (stage not in self.stores and stage not in self.copied_families
                    and stage not in self.sidecar_deletes):
                continue
            main = Path(op['path'])
            sides = {StoreFamily(main).member(suffix) for suffix in SIDECARS}
            sides.update(Path(side['path']) for side in self.sidecar_deletes.get(stage, ()))
            sides.update(self.copied_families.get(stage, {}).values())
            groups.append((main, sides))
        return groups

    def _install_discard(self, dropped: set[int], roots: set[Path]) -> None:
        previous, self.ops = self.ops, []
        self.modes = {p: m for p, m in self.modes.items() if not _under(p, roots)}
        self.directory_homes = {p: h for p, h in self.directory_homes.items() if not _under(p, roots)}
        self.acls = {p: v for p, v in self.acls.items() if not _under(p, roots)}
        self.raw_moves = [group for group in self.raw_moves if id(group[0]) not in dropped]
        for op in previous:
            if id(op) in dropped:
                stage = Path(op['stage'])
                if stage in self.stages:
                    self._unregister_stage(stage)
            else:
                self._retain(op)

    def _discard_stage(self, p: Path) -> None:
        s = self.lookup(p)
        candidates = [op for op in self.ops if op['path'] == str(p) and op['kind'] in ('CREATE', 'REPLACE')]
        if not candidates or s is None:
            return
        op = candidates[0]
        sides = self.sidecar_deletes.get(s, [])
        if not self._independent(op, sides):
            raise UpgradeError(f'cannot discard a structurally edited stage or reused sidecar: {p}')
        pending_mode = self.stage_modes.get(s)
        self._unregister_stage(s)
        if pending_mode is not None:
            self.modes[p] = pending_mode
        # A dropped CREATE may have supplied an implicit parent to a later operation.
        previous, self.ops = self.ops, []
        for current in previous:
            if current is not op and all(current is not side for side in sides):
                self._retain(current)

    def _unregister_stage(self, s: Path) -> None:
        self.close_store(s)
        self.raw_baselines.pop(s, None)
        self.store_lineage.pop(s, None)
        self.stages.pop(s)
        self.replacements = {k: v for k, v in self.replacements.items() if v != s}
        self.inplace_ids = {k: v for k, v in self.inplace_ids.items() if v != s}
        self.stage_modes.pop(s, None)
        self.stage_requests.pop(s, None)
        self.preimages.pop(s, None)
        self.metadata_companions.pop(s, None)
        self.plain_mains.pop(s, None)
        self.sidecar_deletes.pop(s, None)
        self.inactive.pop(s, None)
        self.text_copies.pop(s, None)
        self.stores.discard(s)
        self.verbatim.discard(s)
        self.copy_sources.pop(s, None)
        self.chmod_stages.discard(s)
        self.verify_after_publish.discard(s)
        self.inactive.pop(s, None)
        self.copied_families.pop(s, None)
        self.directories.discard(s)
        self.directory_modes.pop(s, None)

    def _retain(self, op: Operation) -> None:
        if op['kind'] in ('CREATE', 'MOVE'):
            target = Path(op.get('dst', op['path']))
            op['parents'] = self._parents(target)
            if op['parents'] and (owner := ownership.owner_of(existing_parent(target.parent))):
                op['parent_owner'] = owner
            else:
                op.pop('parent_owner', None)
        self.ops.append(op)

    def savepoint(self, p: Path) -> Callable[[], None]:
        """Remember the staged edits; the returned call undoes a failed edit of the file ``p`` since then.

        The operation an earlier pass staged for ``p`` comes back with its bytes and mode, also when
        the failed edit had rewritten its stage already.
        """
        stage = self.content(p)
        if stage in self.stores or self.connections.get(stage) is not None:
            raise UpgradeError(f'no savepoint for an open SQLite store: {p.name}')
        staged = None
        if stage is not None and stage in self.stages and stage not in self.directories:
            staged = stage.read_bytes(), stage.stat()
        ops = [(op, op.copy()) for op in self.ops]
        state = {name: copy(value) for name, value in vars(self).items() if name not in _PERMANENT}
        state['modes'] = {q: (home, change.copy()) for q, (home, change) in self.modes.items()}

        def restore() -> None:
            earlier = {id(op) for op, _ in ops}
            if any(Path(op['path']) != p for op in self.ops if id(op) not in earlier):
                raise UpgradeError(f'cannot undo a failed edit of {p.name}: other edits were staged since')
            self.__dict__.update(state)
            for op, image in ops:
                op.clear()
                op.update(image)
            self.ops = [op for op, _ in ops]
            if staged is None:
                return
            assert stage is not None
            data, st = staged
            try:
                now = stage.stat()
                if (now.st_ino, now.st_mode, now.st_mtime_ns) == (st.st_ino, st.st_mode, st.st_mtime_ns) \
                        and stage.read_bytes() == data:
                    return
                scratch = stage.parent / f'.restore-{self.next_slot}'
                self.next_slot += 1
                create_private_file(scratch)
                scratch.write_bytes(data)
                scratch.chmod(stat.S_IMODE(st.st_mode))
                os.utime(scratch, ns=(st.st_atime_ns, st.st_mtime_ns))
                scratch.replace(stage)
            except OSError as exc:
                raise UpgradeError(f'cannot restore the earlier staged state of {p.name}') from exc

        return restore

    def _independent(self, op: Operation, sides: list[Operation]) -> bool:
        paths = {Path(o['path']) for o in (op, *sides)}
        for later in self.ops[self.ops.index(op) + 1:]:
            if any(later is side for side in sides):
                continue
            endpoints = (Path(later['path']), Path(later.get('dst', later['path'])))
            if any(p.is_relative_to(q) or q.is_relative_to(p) for p in paths for q in endpoints):
                return False
        return True

    def unobserved(self, side: Path) -> bool:
        """Whether staging could not look at this ``-wal``/``-shm`` of a store proved to be in rollback mode.

        SQLite does not use the entry there, so the stage stands and the commit does not compare it.
        It is never "absent": whatever would use it later in the pair must refuse the store.
        """
        return any(p == side and found is None
                   for sides in self.inactive.values() for p, _, _, found in sides)

    def _guard_unobserved(self, main: Path, home: Home) -> None:
        """A family move or copy needs every companion: refuse one staging could not look at."""
        for suffix in SIDECARS:
            if self.unobserved(side := companion(main, suffix)):
                raise self.family_error(side, home, 'SQLite companion cannot be examined')

    def check_companions(self) -> None:
        """Require each companion left beside a store that does not use it to be the entry the stage saw."""
        for _, _, physical, identity in (side for sides in self.inactive.values() for side in sides):
            if identity is not None and _identity(physical) != identity:
                raise VerificationError(f'store companion changed during the upgrade: {physical.name}')

    def switched_companions(self) -> None:
        """Remove the companions a stage's switch to WAL used, as SQLite's last close removes them.

        A rollback-mode store's ``-wal``/``-shm`` stay out of the stage (``store``). Once a step
        switches the stage to WAL (``PRAGMA journal_mode=WAL``), SQLite on the original would open
        that ``-wal`` and map that ``-shm`` from the switch on, and delete both on its last close
        (checkpoint, then unlink): the committed family has none. Runs after the final checkpoint,
        before the fingerprints. A companion the opener could not open, or one that is not a regular
        file, is the caller's refusal (passes.other_store_boundary); reaching here with one is not
        representable and fails the verification rather than publish a result SQLite could not have
        produced.
        """
        for s, sides in list(self.inactive.items()):
            if s not in self.stages or not wal_mode(s, companion(s, '-wal')):
                continue
            left = []
            for side, home, physical, identity in sides:
                if side.name.endswith('-journal'):
                    left.append((side, home, physical, identity))  # idle: WAL mode never uses it
                    continue
                if identity is None:
                    raise VerificationError(
                        f'store switched to WAL beside a companion that cannot be examined: {physical.name}')
                if _identity(physical) != identity or self.lookup(side) != physical:
                    raise VerificationError(f'store companion changed during the upgrade: {physical.name}')
                # SQLite opens a companion as a file and unlinks only a file; a directory (even an
                # empty one) or other entry under that name is never scheduled for deletion.
                if not stat.S_ISREG(physical.lstat().st_mode):
                    raise VerificationError('store switched to WAL beside a companion that is not a '
                                            f'regular file: {physical.name}')
                if not os.access(physical, os.R_OK | os.W_OK,
                                 effective_ids=os.access in os.supports_effective_ids):
                    raise VerificationError(
                        f'store switched to WAL beside a companion SQLite cannot open: {physical.name}')
                self.remove(side, home, raw_family=True)
                self.sidecar_deletes.setdefault(s, []).append(self.ops[-1])
            del self.inactive[s]
            if left:
                self.inactive[s] = left

    def close_store(self, stage: Path) -> None:
        if conn := self.connections.pop(stage, None):
            conn.close()

    def _guard_copied_member(self, path: Path, home: Home) -> None:
        if self._copied_member(path):
            raise StoreFamilyError(path.relative_to(home.path).as_posix(), 'member-changed')

    def _copied_member(self, path: Path) -> bool:
        stage = self.lookup(path)
        return stage is not None and any(
            stage == StoreFamily(main).member(suffix)
            for main, members in self.copied_families.items() for suffix in members
        )

    def copy_store(self, src: Path, dst: Path, home: Home, *, label: str) -> None:
        self._guard_unobserved(src, home)
        family = self.visible_family(src, home, label, grant=True, unused=True)
        if family is None:
            raise FileNotFoundError(label)
        source = family.main
        if source in self.connections:
            raise StoreFamilyError(label, 'writer-open',
                                   detail='close or discard writable store before copying')
        target = StoreFamily(dst)
        if any(self._exists(target.member(s)) for s in ('', *SIDECARS)):
            raise FileExistsError(dst)

        copied: dict[str, Path] = {}
        try:
            main = self.stage(dst, home, create=True, copy_from=source)
            copied[''] = dst
            for suffix, member in family.members.items():
                path = target.member(suffix)
                self.stage(path, home, create=True, copy_from=member,
                           family_slot=StoreFamily(main).member(suffix))
                copied[suffix] = path
        except Exception:
            for path in reversed(copied.values()):
                self._discard_stage(path)
            raise
        del copied['']
        self.copied_families[main] = copied

    def promote_store(self, src: Path, dst: Path, home: Home) -> None:
        candidate = self.lookup(src)
        if (src == dst or candidate is None or candidate not in self.stores
                or self.stages[candidate] is not None):
            raise UpgradeError('expected a distinct new staged SQLite candidate')
        if candidate != next((Path(op['stage']) for op in self.ops if op['path'] == str(src)
                              and op['kind'] == 'CREATE' and self._independent(op, [])), None):
            raise UpgradeError('cannot consume a structurally edited SQLite candidate')
        self._checkpoint_store(candidate)
        plan = copy(self)
        plan.__dict__ = {name: value.copy() if isinstance(value, (dict, set, list)) else value
                         for name, value in vars(self).items()}
        plan.ops = [op.copy() for op in self.ops]
        by_id = {id(old): new for old, new in zip(self.ops, plan.ops, strict=True)}
        plan.sidecar_deletes = {p: [by_id[id(op)] for op in sides]
                                for p, sides in self.sidecar_deletes.items()}
        plan.raw_moves = [tuple(by_id[id(op)] for op in group) for group in self.raw_moves]
        # Do not let planning close or mutate resources still owned by the live overlay.
        plan.connections = {}

        dest = None
        try:
            dest = plan._stage_store(dst, home, raw=True)
            plan._install_candidate(candidate, dest, dst, home)
            plan.discard({src}, src.relative_to(home.path).as_posix())
        finally:
            # Even abandoned plans have durable STAGED cleanup records; never reuse their slots.
            self.next_slot = plan.next_slot
        assert dest is not None
        plan.connections = self.connections
        self.__dict__ = plan.__dict__
        try:
            self.close_store(dest)
        except BaseException:
            self.poisoned = True
            raise

    def _install_candidate(self, candidate: Path, dest: Path, dst: Path, home: Home) -> None:
        op = next((o for o in self.ops if o['stage'] == str(dest)), None)
        if (op is None or op['path'] != str(dst)
                or not self._independent(op, self.sidecar_deletes.get(dest, []))):
            raise UpgradeError(f'cannot promote into a structurally edited store: {dst}')
        if any(s != '-shm' and member.stat().st_size for s, member in StoreFamily(candidate).sidecars()):
            raise VerificationError('candidate still has uncheckpointed SQLite recovery data')
        slot = self._op(op['kind'], dst, home)
        new = Path(slot['stage'])
        self.journal.append(self.txn, 'STAGED',
                            dict(path=str(dst), base=slot['base'], stage=str(new), kind='store'))
        private_directory(new.parent)
        scratch = new.with_name(f'.promote-{self.next_slot}')
        mode = stat.S_IMODE(dest.stat().st_mode)
        copy_file(candidate, scratch, max_mode=mode)
        if os.name != 'nt':
            scratch.chmod(mode)
        scratch.replace(new)
        old = self.stages.pop(dest)
        self.stages[new] = old
        if old is not None and self.replacements.get(old) == dest:
            self.replacements[old] = new
        if dest in self.preimages:
            self.preimages[new] = self.preimages.pop(dest)
        if dest in self.sidecar_deletes:
            self.sidecar_deletes[new] = self.sidecar_deletes.pop(dest)
        if dest in self.inactive:
            self.inactive[new] = self.inactive.pop(dest)
        if dest in self.stage_modes:
            self.stage_modes[new] = self.stage_modes.pop(dest)
        if dest in self.stage_requests:
            self.stage_requests[new] = self.stage_requests.pop(dest)
        self.raw_baselines.pop(dest, None)
        if dest in self.store_lineage:
            self.store_lineage[new] = self.store_lineage.pop(dest)
        self.stores.remove(dest)
        self.stores.add(new)
        if dest in self.chmod_stages:
            self.chmod_stages.remove(dest)
            self.chmod_stages.add(new)
        op['stage'] = str(new)

    def store(self, p: Path, home: Home, *, admit: Callable[[], None], raw: bool = False,
              label: str | None = None, lineage: tuple[StoreLineage, ...] = ()) -> sqlite3.Connection:
        """Let SQLite recover all sidecars on a private copy; tombstone original sidecars together.

        ``admit`` (``View.admit_store``) raises for a store that must be left alone because of a link
        or another name. It runs here, right before staging: a companion that appeared since the plan
        still refuses the store.
        """
        admit()
        s = self._stage_store(p, home, raw=raw, label=label)
        if lineage:
            if self.store_lineage.get(s, lineage) != lineage:
                store = label or p.name
                raise VerificationError(f'conflicting SQLite lineage: {store}',
                                        reason='invalid-foreign-key-schema', store=store)
            self.store_lineage[s] = lineage
        if s not in self.connections:
            c = sqlite3.connect(s, autocommit=True, factory=Confined)
            self.connections[s] = c
            c.execute('PRAGMA foreign_keys=OFF')
            c.execute('PRAGMA temp_store=MEMORY')
        return self.connections[s]

    def _participating(self, main: Path, members: dict[str, Path]) -> tuple[bool, set[str]]:
        try:
            with main.open('rb') as stream:
                header = stream.read(20)
        except OSError as exc:
            raise sqlite3.OperationalError('unable to read database header') from exc
        if len(header) < 20 and header and b'SQLite format 3\0'.startswith(header[:16]):
            raise sqlite3.OperationalError('short SQLite database header')
        wal = wal_mode(main, members.get('-wal', companion(main, '-wal')))
        active = {'-wal', '-shm'} if wal else set()
        journal = members.get('-journal')
        if not wal and journal is not None and journal.stat().st_size > 512:
            with journal.open('rb') as stream:
                if stream.read(8) == b'\xd9\xd5\x05\xf9\x20\xa1\x63\xd7':
                    active.add('-journal')
        return wal, active

    def _file_writable(self, physical: Path, logical: Path) -> bool:
        """Project a pending owner chmod: the release repairs the mode before SQLite opens."""
        pending = self.modes.get(logical)
        if pending is not None and os.name != 'nt' and os.geteuid() != 0:
            st = physical.stat()
            change = pending[1]
            if (st.st_uid == os.geteuid() and change['dev'] in (None, st.st_dev)
                    and change['ino'] in (None, st.st_ino)):
                if os.statvfs(physical).f_flag & os.ST_RDONLY:
                    return False
                return bool(change['after'] & stat.S_IWUSR)
        return os.access(physical, os.W_OK, **_ACCESS_OPTIONS)

    def grant_read(self, physical: Path, logical: Path, home: Home) -> None:
        """Apply the release's owner-read repair to an original before the first read of it.

        The release adds owner read and write to a store member and then reads the header,
        probes and copies (v1.0.2:sqlite_support.py:999-1018). A pending chmod that grants
        owner read to an owned regular original without it does the same here, inside the
        transaction: a ``READ_GRANT`` record (path, identity, mode before and after) is
        durable before the live original changes, then only the owner read/write bits of
        the pending chmod are added. The intent carries the grant ahead of every other file
        operation (``seal_modes``); a transaction without COMMIT_INTENT restores the mode
        (``txn.revert_read_grants``), and so does every undo. A read the release could not
        make either (no pending grant, another owner, a different inode, a read-only
        filesystem) is left to fail as the opener would; it is never treated as readable.
        Only write views call this: a read-only view never starts a grant (review EG2-02).
        A later stage of the original keeps the requested mode apart from the temporary
        access used to copy and verify it (``stage_requests``, review EG2-01).
        """
        if (grant := self._due_grant(physical, logical)) is not None:
            self._grant(physical, logical, home, grant)

    def _due_grant(self, physical: Path, logical: Path) -> ModeChange | None:
        """The grant ``grant_read`` owes, if any. Only looks at the original."""
        if (os.name == 'nt' or ownership.privileged() or physical in self.read_grants
                or physical in self.stages or physical.is_relative_to(self.work)):
            return None
        pending = self.modes.get(logical)
        if pending is None or os.access(physical, os.R_OK, **_ACCESS_OPTIONS):
            return None
        try:
            st = physical.lstat()
        except FileNotFoundError:
            return None
        change = pending[1]
        if (not stat.S_ISREG(st.st_mode) or change['directory'] or st.st_uid != os.geteuid()
                or change['dev'] not in (None, st.st_dev) or change['ino'] not in (None, st.st_ino)
                or not change['after'] & stat.S_IRUSR or os.statvfs(physical).f_flag & os.ST_RDONLY):
            return None
        before = stat.S_IMODE(st.st_mode)
        return ModeChange(before=before, after=before | (change['after'] & (stat.S_IRUSR | stat.S_IWUSR)),
                          dev=st.st_dev, ino=st.st_ino, directory=False)

    def _grant(self, physical: Path, logical: Path, home: Home, grant: ModeChange) -> None:
        try:
            self.journal.append(self.txn, 'READ_GRANT', {'path': str(physical), 'change': grant})
            self.read_grants[physical] = logical, home, grant
            chmod_durable(physical, grant['after'])
        except (OSError, ValueError) as exc:
            self.grant_failure = exc
            raise

    def grant_family_read(self, logical: Path, home: Home, *, unused: bool = False) -> None:
        """grant_read for a store main and every recovery sidecar a reader or stage would copy.

        The -wal/-shm of a store SQLite opens in rollback mode are not read (``family_wal_mode``):
        they keep their stored modes, on which a later switch to WAL is judged; only a forensic copy
        reads them (``unused``). A staged main is read with its private companions only. A main that
        stays unreadable (no repair of its mode is pending) gets no further grant: the opener that
        follows reports it with its own error. A look at an original that fails is a
        ``StoreUnreadableError``; a failure of the grant itself (journal, chmod) keeps its type.
        """
        def repair(physical: Path, name: Path) -> None:
            with original_read():
                grant = self._due_grant(physical, name)
            if grant is not None:
                self._grant(physical, name, home, grant)

        main = self.lookup(logical)
        if main in self.stages:
            return
        if main is not None:
            repair(main, logical)
        try:
            with original_read():
                used = unused or family_wal_mode(logical, self.lookup)
        except PermissionError:
            return
        for suffix in SIDECARS if used else ('-journal',):
            member = companion(logical, suffix)
            physical = self.lookup(member)
            if physical is not None:
                repair(physical, member)

    def _read_grant_ops(self) -> list[Operation]:
        """Carry each pre-intent read grant into the intent and settle the live original's mode.

        The grant operation comes first, so forward replay finds it applied and every undo
        restores the original mode after the original itself is back. An original that stays
        live gets its final mode from the pending chmod (which now starts from the granted
        mode) or, when no chmod remains, from an operation that restores the original mode.
        """
        front = []
        for physical, (_, home, grant) in self.read_grants.items():
            op = self._op('CHMOD', physical, home)
            op['change'] = grant
            op['read_grant'] = True
            front.append(op)
            final: Path | None = physical
            for later in self.ops:
                if (later['kind'] not in ('MOVE', 'REPLACE', 'DELETE')
                        or not final.is_relative_to(a := Path(later['path']))):
                    continue
                if later['kind'] != 'MOVE':
                    final = None  # replaced or deleted: the backup keeps the granted inode
                    break
                final = destination(later) / final.relative_to(a)
            if final is None:
                continue
            settle = next((o for o in self.ops if o['kind'] == 'CHMOD' and not o.get('grant')
                           and Path(o['path']) == final), None)
            if settle is not None:
                settle['change'] = ModeChange(**{**settle['change'], 'before': grant['after']})
            else:
                settle = self._op('CHMOD', final, home)
                settle['change'] = ModeChange(**{**grant, 'before': grant['after'], 'after': grant['before']})
                self.ops.append(settle)
        return front

    def _check_store_access(self, p: Path, family: VisibleFamily | None, members: dict[str, Path],
                            label: str, home: Home) -> None:
        if ownership.privileged():
            return
        for side in members.values():
            # Without a grant the opener is denied as SQLite denies it; refuse before
            # staging rather than poisoning the family with a half-copied stage.
            if not os.access(side, os.R_OK, **_ACCESS_OPTIONS):
                raise sqlite3.OperationalError('unable to open database file')
        main = family.main if family else None
        if main is not None and main not in self.stages and not self._file_writable(main, p):
            raise sqlite3.OperationalError('attempt to write a readonly database')
        wal, participating = self._participating(main, members) if main is not None else (False, set())
        if main is None or not main.stat().st_size:
            participating |= members.keys()  # creating the database writes through an empty -journal
        logical = StoreFamily(p)
        for suffix, side in members.items():
            if suffix in participating and not self._file_writable(side, logical.member(suffix)):
                raise StoreMemberReadOnlyError(label + suffix)
        if wal and {'-wal', '-shm'} <= members.keys():
            # SQLite can use these existing entries; publication still needs a rename.
            return
        parent = p.parent
        while (visible := self.lookup(parent)) is None or not visible.is_dir():
            if parent == parent.parent:
                raise sqlite3.OperationalError('unable to open database file')
            parent = parent.parent
        pending = self.modes.get(parent)
        projected = (pending[1]['before'] | pending[1]['after']) if pending else None
        if visible not in self.directories and not directory_access(visible, os.W_OK | os.X_OK, projected):
            raise sqlite3.OperationalError('unable to open database file')

    def _member(self, path: Path, label: str) -> Path | None:
        """The visible entry at ``path`` as a family member: absent, or a regular file."""
        physical = self.lookup(path)
        return None if physical is None else regular_member(physical, label)

    def visible_family(self, logical: Path, home: Home, label: str, *, grant: bool = False,
                       unused: bool = False) -> VisibleFamily | None:
        """Resolve one logical family before any entry point opens or copies its bytes.

        The members are the entries SQLite uses beside the canonical main (``companion``,
        ``family_wal_mode``): the ``-wal``/``-shm`` of a rollback-mode store are none of its members
        and stay where they are. ``unused`` includes them, for a forensic copy. ``grant`` (write
        views only, EG2-02) applies the pending owner-read repairs first (``grant_family_read``).
        """
        visible = self.lookup(logical)
        if visible is None:
            return None
        if grant:
            self.grant_family_read(logical, home, unused=unused)
        main = regular_member(visible, label)
        if visible in self.stores:
            # SQLite owns the private, adjacent recovery members after open.
            left = {side for side, *_ in self.inactive.get(visible, ())}
            for suffix in SIDECARS:
                side = companion(logical, suffix)
                with original_read():  # no private member: whatever is there now is an original
                    appeared = side not in left and self._member(side, label + suffix) is not None
                if appeared:
                    raise StoreFamilyError(label + suffix, 'member-changed')
            return VisibleFamily(visible, dict(StoreFamily(visible).sidecars()))
        if main is None:
            return None
        try:
            suffixes = SIDECARS if unused else used_companions(logical, self.lookup)
        except PermissionError as exc:
            if os.access(visible, os.R_OK, **_ACCESS_OPTIONS):
                raise  # not the main: a companion that cannot be examined
            # The opener's own failure, as SQLite reports it; never a damaged store.
            raise sqlite3.OperationalError('unable to open database file') from exc
        members = {suffix: member for suffix in suffixes
                   if (member := self._member(companion(logical, suffix), label + suffix)) is not None}
        origin = self.stages.get(visible, visible)
        anchor = visible if visible in self.copied_families else origin
        expected = {suffix: member for suffix in suffixes
                    if anchor is not None and _is_regular(member := companion(anchor, suffix))}
        for suffix in SIDECARS:
            current, original = members.get(suffix), expected.get(suffix)
            if current == original:
                continue
            if current is None and original is not None:
                if anchor is not None and suffix not in self._participating(anchor, expected)[1]:
                    continue
                detail = 'needed SQLite sidecar was removed'
            elif (original is not None and current is not None
                  and sha256_file(current) == sha256_file(original)):
                continue
            else:
                detail = 'SQLite sidecar bytes were edited'
            raise StoreFamilyError(label + suffix, 'member-changed', detail=detail)
        return VisibleFamily(main, members)

    def _remnants(self, p: Path, label: str) -> dict[str, Path]:
        """``remnants`` of an absent or empty main, each proved removable before anything is staged."""
        found = remnants(p, self.lookup)
        for suffix, entry in found.items():
            regular_member(entry, label + suffix)
            if not self.removable(companion(p, suffix)):
                raise StoreMemberReadOnlyError(label + suffix)
        return found

    def removable(self, side: Path) -> bool:
        """Whether SQLite is proved able to unlink the original behind the companion ``side``."""
        entry = self.lookup(side)
        entry = self.stages.get(entry, entry) if entry is not None else None
        pending = self.modes.get(side.parent)
        return entry is None or removable(entry, pending[1]['after'] if pending else None)

    def _stage_store(self, p: Path, home: Home, *, raw: bool, label: str | None = None) -> Path:
        """Copy the recovery sidecars SQLite uses, then optionally normalize the pre-image with SQLite.

        The ``-wal``/``-shm`` of a rollback-mode store are left alone, as SQLite leaves them; the
        commit requires them unchanged (``check_companions``), because the decision rests on them. The
        remnants beside an absent or empty main are deleted without being read, as SQLite unlinks them.
        """
        visible = self.lookup(p)
        label = label or p.relative_to(home.path).as_posix()
        family = self.visible_family(p, home, label, grant=True)
        retired: dict[str, Path] = {}
        members = family.members if family else {}
        if visible not in self.stores:
            retired = self._remnants(p, label)
            if family is None and '-journal' not in retired \
                    and (journal := self._member(companion(p, '-journal'), label + '-journal')) is not None:
                members = {'-journal': journal}  # empty: the first write uses it
            self._check_store_access(p, family, members, label, home)
        fresh = visible not in self.stages
        s = self.stage(p, home, create=not self._exists(p), store=True)
        if s not in self.stores:
            copied = self.copied_families.get(s, {})
            target = StoreFamily(s)
            if not copied:
                for suffix in (suffix for suffix in SIDECARS if suffix not in members | retired):
                    side = companion(p, suffix)
                    if (q := self.lookup(side)) is None:
                        continue
                    try:
                        if (found := _identity(q)) is None:
                            continue
                    except OSError:
                        if suffix == '-journal' or family_wal_mode(p, self.lookup):
                            raise  # every open looks for a journal; WAL mode uses the other two
                        found = None  # not absent: unobserved (``unobserved``)
                    self.inactive.setdefault(s, []).append((side, home, q, found))
            try:
                for suffix in copied:
                    # The copied member already occupies the right slot. Keep
                    # the bytes beside the main; drop only its publish operation.
                    self._discard_stage(companion(p, suffix))
                for suffix, member in members.items():
                    side = companion(p, suffix)
                    if suffix in copied:
                        continue
                    if side in self.modes:
                        # Materialize a pending chmod: a no-op main keeps this replacement,
                        # while a changed main can retire it along with the recovery sidecar.
                        member = self.stage(side, home, create=False)
                    copy_file(member, target.member(suffix), writable=True)
                    self.remove(side, home, raw_family=True)
                    self.sidecar_deletes.setdefault(s, []).append(self.ops[-1])
                for suffix in (suffix for suffix in retired if suffix not in copied):
                    # Never read: the commit renames the original into its backup slot.
                    self.remove(companion(p, suffix), home, raw_family=True)
                    self.sidecar_deletes.setdefault(s, []).append(self.ops[-1])
            except BaseException:
                self.poisoned = True
                raise
            self.copied_families.pop(s, None)
            self.stores.add(s)
            if raw and fresh and family is not None and s in self.preimages:
                self.raw_baselines[s] = family
            if not raw and fresh and s in self.preimages and s in self.sidecar_deletes:
                # Compare like with like: recovery alone is not a migration.
                recover_store(s)
                self.preimages[s] = sha256_file(s), self.preimages[s][1]
        return s

    def _normalize_raw_baseline(self, stage: Path, source: VisibleFamily) -> None:
        if not any(s != '-shm' and p.stat().st_size for s, p in source.members.items()):
            return
        probe = StoreFamily(stage.with_name(stage.name + '.raw-baseline'))
        try:
            copy_file(source.main, probe.main, writable=True)
            for suffix, member in source.members.items():
                copy_file(member, probe.member(suffix), writable=True)
            with closing(sqlite3.connect(probe.main, autocommit=True)) as db:
                db.execute('select count(*) from sqlite_schema').fetchone()
                if db.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone()[0]:
                    raise VerificationError('busy WAL in raw SQLite baseline')
            self.preimages[stage] = sha256_file(probe.main), self.preimages[stage][1]
        except sqlite3.DatabaseError:
            # Damaged originals cannot produce a normalized comparison image.
            # The final store must still verify if the step repaired it.
            return

    def close(self, *, checkpoint: bool = False) -> None:
        """Release all stores, optionally requiring committed, checkpointed results."""
        if checkpoint and self.discard_failure is not None:
            raise self.discard_failure
        if checkpoint and self.poisoned:
            raise VerificationError('incomplete SQLite family edit; transaction cannot commit')
        while self.connections:
            stage = next(reversed(self.connections))
            if not checkpoint:
                self.close_store(stage)
                continue
            self._checkpoint_store(stage)
            if stage in self.raw_baselines:
                self._normalize_raw_baseline(stage, self.raw_baselines.pop(stage))

    def _checkpoint_store(self, stage: Path) -> None:
        conn = self.connections.pop(stage, None)
        if conn is None:
            return
        label = next(op['rel'] for op in self.ops if op['stage'] == str(stage))
        try:
            with closing(conn):
                try:
                    open_transaction = conn.in_transaction
                except sqlite3.ProgrammingError:
                    open_transaction = False  # the step closed it itself: committed work stays
                if open_transaction:
                    raise StoreFamilyError(label, 'checkpoint-failed',
                                           detail='open transaction at stage close')
            # Old statements/callbacks belong to the pass connection, not the checkpoint.
            # Nothing of the step may still hold the family: a busy family is reported at once.
            with closing(sqlite3.connect(stage, autocommit=True, timeout=0)) as db:
                with closing(db.execute('PRAGMA wal_checkpoint(TRUNCATE)')) as cursor:
                    busy, _, _ = cursor.fetchone()
                if busy:
                    raise StoreFamilyError(label, 'checkpoint-failed', detail='busy WAL at stage close')
        except sqlite3.Error as exc:
            raise StoreFamilyError(label, 'checkpoint-failed',
                                   detail=f'cannot checkpoint staged SQLite: {exc}') from exc

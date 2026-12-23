"""One migration, its verification boundary, and replayable rename operations."""

import hashlib
import json
import os
import shutil
import sqlite3
import stat
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, closing, contextmanager, nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from ruamel.yaml import YAMLError

from hermes_upgrade import __version__
from hermes_upgrade.engine import dirmeta, foreign_keys, ownership, winacl
from hermes_upgrade.engine.api import (
    CommitAccessError,
    Evidence,
    HomeView,
    Migration,
    Owed,
    ReadOnlyViewError,
    Reporter,
    Step,
    StoreFamilyError,
    UpgradeError,
    VerificationError,
)
from hermes_upgrade.engine.external import (
    DeclaredView,
    ExternalLocation,
    ExternalStage,
    forward_external,
    still_written,
)
from hermes_upgrade.engine.home import Installation, View, confine, reader
from hermes_upgrade.engine.journal import Journal, canonical
from hermes_upgrade.engine.staging import (
    Image,
    ModeChange,
    Operation,
    Overlay,
    destination,
    directory_access,
    entry_id,
    holds,
    inode,
    origin,
    revert_read_grants,
    revert_search_grants,
)
from hermes_upgrade.engine.versions import index_of
from hermes_upgrade.lib import yamlio
from hermes_upgrade.lib.fsx import (
    chmod_durable,
    copy_file,
    fsync_dir,
    fsync_file,
    mkdir,
    private_directory,
    remove_tree,
    replace,
    sha256_file,
)

if TYPE_CHECKING:
    from hermes_upgrade.engine.recovery import History


class StampGrants:
    """Journaled temporary owner access for listing an owned directory under its final mode.

    A committed fingerprint is taken, replayed and validated under the mode the pair leaves, which
    may lack owner read (a 0300 cache directory the release writes into; ContentGrants does the
    same for the content of a file). The owner may always change that mode, so the engine does,
    durably journaled: a ``STAMP_GRANT`` record (path, identity, mode before and after) precedes
    the chmod adding owner read (and search, for a directory), and ``STAMP_RELEASED`` follows the
    restore of the exact mode found. Every recovery first restores a grant without its release
    (``release_stamp_grants``), before it replays, undoes or validates anything. The recorded
    image keeps the mode found, never the granted one. Another user's entry, a privileged process
    and a read-only filesystem get no grant: the read fails as before.
    """

    def __init__(self, journal: Journal, txn: str) -> None:
        self.journal = journal
        self.txn = txn

    @contextmanager
    def __call__(self, path: Path, st: os.stat_result) -> Iterator[None]:
        need = stat.S_IRUSR | (stat.S_IXUSR if stat.S_ISDIR(st.st_mode) else 0)
        if (os.name == 'nt' or os.geteuid() == 0 or st.st_uid != os.geteuid()
                or st.st_mode & need == need or not (stat.S_ISDIR(st.st_mode) or stat.S_ISREG(st.st_mode))
                or os.statvfs(path).f_flag & os.ST_RDONLY):
            yield
            return
        before = stat.S_IMODE(st.st_mode)
        change = ModeChange(before=before, after=before | need, dev=st.st_dev, ino=st.st_ino,
                            directory=stat.S_ISDIR(st.st_mode))
        record = self.journal.append(self.txn, 'STAMP_GRANT', {'path': str(path), 'change': change})
        try:
            chmod_durable(path, change['after'])
            yield
        finally:
            restore_stamp_grant(path, change)
            self.journal.append(self.txn, 'STAMP_RELEASED', {'grant': record['seq']})


def restore_stamp_grant(path: Path, change: ModeChange) -> None:
    """Put back the mode found, only on the identified inode and only while it has the grant."""
    try:
        st = path.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return
    kind = stat.S_ISDIR if change['directory'] else stat.S_ISREG
    if (kind(st.st_mode) and (st.st_dev, st.st_ino) == (change['dev'], change['ino'])
            and stat.S_IMODE(st.st_mode) == change['after']):
        chmod_durable(path, change['before'])


def release_stamp_grants(journal: Journal) -> None:
    """Restore every journaled stamp grant an interruption left without its release."""
    open_grants: dict[int, dict] = {}
    for r in journal.records:
        if r['type'] == 'STAMP_GRANT':
            open_grants[r['seq']] = r
        elif r['type'] == 'STAMP_RELEASED':
            open_grants.pop(r['data']['grant'], None)
    for seq, r in sorted(open_grants.items(), reverse=True):
        restore_stamp_grant(Path(r['data']['path']), r['data']['change'])
        journal.append(r['txn'], 'STAMP_RELEASED', {'grant': seq})


type Grant = Callable[[Path, os.stat_result], AbstractContextManager[None]]


def _access(path: Path, st: os.stat_result, grant: Grant | None) -> AbstractContextManager[None]:
    return nullcontext() if grant is None else grant(path, st)


type Unreadable = Callable[[Path], Image]
type Identity = tuple[int, int]
# One committed release pair: its operations and the images its TXN_COMMITTED recorded.
type Commit = tuple[Sequence[Operation], Mapping[str, Image | None]]


def stamp(path: Path, known: dict[Path, Image] | None = None, *, modes: bool = True,
          literal_links: bool = True, projected: dict[Path, int] | None = None,
          unreadable: Unreadable | None = None, grant: Grant | None = None) -> Image | None:
    """Fingerprint an entry, reusing verified final file images inside directory fingerprints.

    ``unreadable`` images a file that denies reading (``ContentGrants.reader``); without it
    such a file is the size marker. With ``grant`` (StampGrants) an owned directory without owner
    read or search is listed under a journaled temporary grant; the image records the mode found.
    """
    if known is not None and path in known:
        return known[path]
    if path.is_symlink():
        text = os.readlink(path) if literal_links else str(path.readlink())  # noqa: PTH115 -- literal image
        data = os.fsencode(text)
        kind = 'literal-link' if literal_links else 'link'
        return {'size': len(data), 'sha256': hashlib.sha256(data).hexdigest(), 'kind': kind}
    image: Image
    if path.is_file():
        try:
            image = {'size': path.stat().st_size, 'sha256': sha256_file(path)}
        except PermissionError:
            # Not written by this pair (its own files were read at verification):
            # record what is visible instead of failing the publication or the undo.
            # A file the tool wrote without owner read is hashed under a grant (EG2-04).
            image = unreadable(path) if unreadable is not None else _marker('unreadable', path.stat().st_size)
    elif path.is_dir():
        # Children are stamped inside the grant: without owner search they cannot be reached.
        with _access(path, path.stat(), grant):
            if not directory_access(path, os.R_OK | os.X_OK):
                image = _marker('unreadable-dir')
            else:
                options = dict(modes=modes, literal_links=literal_links, projected=projected,
                               unreadable=unreadable, grant=grant)
                entries = [(p.name, _entry(p, known, **options)) for p in sorted(path.iterdir())]
                image = directory_image(path, entries, literal_links=literal_links)
    else:
        return None
    if modes and os.name != 'nt':
        image['mode'] = projected[path] if projected is not None and path in projected else (
            path.stat().st_mode & 0o7777)
    return image


def _marker(kind: str, size: int = 0) -> Image:
    """An entry another process left that the engine cannot or need not image byte for byte."""
    return {'size': size, 'sha256': hashlib.sha256(kind.encode()).hexdigest(), 'kind': kind}


def _entry(path: Path, known: dict[Path, Image] | None, **options) -> Image | None:
    image = stamp(path, known, **options)
    if image is not None:
        return image
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None  # vanished while listing: still an error for the caller
    # Sockets, FIFOs and devices: kind and name only, never opened.
    image = _marker('other')
    if options.get('modes', True) and os.name != 'nt':
        image['mode'] = stat.S_IMODE(info.st_mode)
    return image


def directory_image(path: Path, entries: list[tuple[str, Image | None]], *, literal_links: bool) -> Image:
    if any(v is None for _, v in entries):
        raise UpgradeError(f'unsupported or vanished directory entry in {path}')
    image = Image(size=sum(v['size'] for _, v in entries if v),
                  sha256=hashlib.sha256(canonical(entries)).hexdigest(), kind='dir')
    if literal_links:
        image['literal_links'] = True
    return image


def sealed_image(overlay: Overlay, path: Path, modes: dict[Path, int], grant: Grant) -> Image | None:
    """Project the full visible subtree before a seal becomes durable.

    An owned directory its present mode does not let the engine list is listed under a journaled
    temporary grant (StampGrants); one that stays unreadable refuses before the intent.
    """
    physical = overlay.lookup(path)
    if not overlay.is_dir(path) or (physical is not None and physical.is_symlink()):
        # A verified stage uses its fingerprint: one without owner read is no longer readable (EG2-04).
        staged = {Path(op['stage']): op['image'] for op in overlay.ops if 'image' in op}
        image = stamp(overlay.shared(physical) or physical, staged) if physical is not None else None
        if image is not None:
            image = image.copy()
        if image and path in modes and 'mode' in image:
            image['mode'] = modes[path]
        return image
    live = physical if physical is not None and physical.is_dir() else None
    with _access(live, live.stat(), grant) if live is not None else nullcontext():
        if live is not None and not directory_access(live, os.R_OK | os.X_OK):
            raise CommitAccessError(f'cannot verify directory descendants: {path}')
        entries = [(name, sealed_image(overlay, path / name, modes, grant))
                   for name in sorted(overlay.children(path))]
    image = directory_image(path, entries, literal_links=True)
    image['mode'] = modes[path] if path in modes else (
        stat.S_IMODE(physical.stat().st_mode) if physical is not None and physical.is_dir() else 0o700)
    return image


def matches(path: Path, expected: Image | None, *, projected: dict[Path, int] | None = None,
            unreadable: Unreadable | None = None, grant: Grant | None = None) -> bool:
    # Old directory hashes recursively omitted modes too.
    literal = (expected is None or expected.get('literal_links') is True
               or expected.get('kind') == 'literal-link')
    return stamp(path, modes=expected is not None and 'mode' in expected, literal_links=literal,
                 projected=projected, unreadable=unreadable, grant=grant) == expected


def crash_op(index: int) -> None:
    """Test hook immediately after the first commit rename and before acknowledgement."""
    if os.environ.get('HERMES_UPGRADE_CRASH_IN_OP') == str(index):
        os._exit(70)


def present(path: Path) -> bool:
    """Test rename state without interpreting a relative or dangling symlink in a backup slot."""
    return path.exists(follow_symlinks=False)


def remove_private_tree(path: Path) -> None:
    """Discard an expendable workspace tree, opening only its own directories."""
    private_directory(path.parent, create=False)
    if os.name != 'nt' and path.is_dir() and not path.is_symlink():
        pending = [path]
        while pending:
            directory = pending.pop()
            mode = stat.S_IMODE(directory.lstat().st_mode)
            if mode & 0o700 != 0o700:
                directory.chmod(mode | 0o700)
            pending.extend(p for p in directory.iterdir() if not p.is_symlink() and p.is_dir())
    remove_tree(path)


def _copy_move_file(source: str | Path, destination: str | Path) -> None:
    src, dst = Path(source), Path(destination)
    info = src.stat()
    if not stat.S_ISREG(info.st_mode):
        # Never open a FIFO (it blocks) or a socket: a typed failure instead of a hang.
        raise UpgradeError(f'cannot copy a special file into the MOVE pre-image: {src}')
    copy_file(src, dst)
    os.utime(dst, ns=(info.st_atime_ns, info.st_mtime_ns))
    fsync_file(dst)


def save_move(path: Path, backup: Path) -> None:
    """Retain the first MOVE pre-image independently of any later edits to its destination."""
    tmp = backup.with_name(backup.name + '.copy')
    remove_private_tree(tmp)
    if path.is_symlink():
        mkdir(tmp.parent)
        info = path.lstat()
        raw = os.readlink(path)  # noqa: PTH115 -- preserve literal link spelling on rollback
        tmp.symlink_to(raw, target_is_directory=path.is_dir())
        if os.utime in os.supports_follow_symlinks:
            os.utime(tmp, ns=(info.st_atime_ns, info.st_mtime_ns), follow_symlinks=False)
        elif os.name == 'nt':
            shutil.copystat(path, tmp, follow_symlinks=False)
    elif path.is_dir():
        shutil.copytree(path, tmp, symlinks=True, copy_function=_copy_move_file)
        for directory, _, _ in tmp.walk(top_down=False):
            fsync_dir(directory)
    else:
        _copy_move_file(path, tmp)
    replace(tmp, backup)


def check_mode(path: Path, change: ModeChange, *, pending: bool = False, identity_only: bool = False) -> bool:
    """Check only the inode we touched, never hash a directory containing the live journal."""
    try:
        st = path.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return False
    mode = stat.S_IMODE(st.st_mode)
    expected_kind = stat.S_ISDIR if change['directory'] else stat.S_ISREG
    return (expected_kind(st.st_mode)
            and (change['ino'] is None or (st.st_dev, st.st_ino) == (change['dev'], change['ino']))
            and (identity_only or mode == change['after'] or (pending and mode == change['before'])))


class UnverifiableContentError(UpgradeError):
    """A file the upgrade wrote without owner read cannot be given owner read to compare it."""


def _grantable(image: Image | None) -> bool:
    """A content image (not a marker) whose recorded mode lacks owner read."""
    return (image is not None and 'kind' not in image and 'mode' in image
            and not image['mode'] & stat.S_IRUSR)


class ContentGrants:
    """Compare the bytes of a file the tool wrote without owner read (review EG2-04).

    An ``unreadable`` marker is no proof of unchanged content, so the intent and the commit
    record the content hash taken at verification. To compare a live file against it, this
    uses the owner-read grant of ``Overlay.grant_read``: a ``READ_GRANT`` (``verify``: true,
    path, identity, mode before and after) is durable before owner read is added, the bytes
    are hashed, the mode is restored (``revert_read_grants``) and ``READ_GRANT_RESTORED``
    closes it. An interrupted grant is restored by the next recovery (``recover_locked``).
    Only files whose recorded image expects exactly this mode and size are granted; any other
    difference already fails the comparison. When no grant can be made (another owner, a
    read-only filesystem, a redirected parent, Windows), the comparison refuses instead of
    accepting the file as unchanged.
    """

    def __init__(self, journal: Journal, txn: str, opening: Callable[[], None] | None = None) -> None:
        self.journal = journal
        self.txn = txn
        self.opening = opening  # runs once before the first grant (e.g. journals ROLLBACK_CHECK)

    def reader(self, expected: Mapping[str, Image | None] | Mapping[Path, Image | None],
               carried: Mapping[Identity, Image] | None = None, *,
               commits: Sequence[Commit] = (), verify_carried: bool = False) -> Unreadable:
        """Image files that deny reading: by ``expected`` path, else by the content their undo
        would replace (``commits``), else by ``carried`` inode identity.

        ``carried`` holds the verified content images of the files the upgrade wrote, keyed by the
        identity journaled with each write (``written_inodes``), so a later MOVE or mode-only chmod
        does not lose them (EG2-04-COMPOSE). A commit records the carried image (same inode and
        size) at the live path and mode; ``verify_carried`` (rollback) hashes such a file under a
        grant instead, so its bytes are compared and a file the upgrade wrote is never accepted
        from a size marker.

        ``commits`` (oldest first, the current pair last) does the same for a path whose undo would
        discard the live file, whatever its inode: an application's atomic save puts a new file at
        a path the upgrade wrote (EG2-04-COMPOSE-REPLACE, ``replaced_content``). The commit records
        the last verified image of that path, not a claim about the new file; rollback then
        accepts the live bytes only when they equal it.
        """
        table = {Path(p): image for p, image in expected.items() if _grantable(image)}
        inodes = dict(carried or {})

        def read(path: Path) -> Image:
            st = path.lstat()
            image = table.get(path)
            if image is not None:
                if _unchanged(st, image):
                    return self._read(path, st)
                if verify_carried:
                    return _marker('unreadable', st.st_size)  # already differs from the image recorded here
            discards, found = replaced_content(path, commits)
            if not discards:
                found = inodes.get((st.st_dev, st.st_ino))
            if verify_carried and (discards or found is not None):
                return self._read(path, st)  # a digest: never equal to a recorded marker
            if found is not None and found['size'] == st.st_size:
                return {'size': found['size'], 'sha256': found['sha256']}
            # Undo keeps this file, or it already differs from the last verified image.
            return _marker('unreadable', st.st_size)
        return read

    def _read(self, path: Path, st: os.stat_result) -> Image:
        mode = stat.S_IMODE(st.st_mode)
        why = None
        if os.name == 'nt':
            why = 'no owner-read grant on Windows'
        elif st.st_uid != os.geteuid():
            why = 'it belongs to another user'
        elif path.parent.resolve() != path.parent:
            why = 'its parent directory is redirected'
        elif os.statvfs(path).f_flag & os.ST_RDONLY:
            why = 'its filesystem is read-only'
        if why is not None:
            raise UnverifiableContentError(
                f'cannot verify {path}: the upgrade wrote it without owner read and cannot grant '
                f'owner read to compare it ({why}); restore owner read on it and retry, or use '
                'rollback --force, which discards any later change')
        change = ModeChange(before=mode, after=mode | stat.S_IRUSR, dev=st.st_dev, ino=st.st_ino,
                            directory=False)
        if self.opening is not None:
            self.opening()
            self.opening = None
        self.journal.append(self.txn, 'READ_GRANT', {'path': str(path), 'change': change, 'verify': True})
        try:
            chmod_durable(path, change['after'])
            digest = sha256_file(path)
        finally:
            revert_read_grants([(path, change)])
            self.journal.append(self.txn, 'READ_GRANT_RESTORED', {'path': str(path)})
        return {'size': st.st_size, 'sha256': digest}


def _unchanged(st: os.stat_result, image: Image) -> bool:
    """The live entry is a regular file with exactly the recorded mode and size."""
    return (stat.S_ISREG(st.st_mode) and stat.S_IMODE(st.st_mode) == image.get('mode')
            and st.st_size == image['size'])


def written_identities(ops: Iterable[Operation]) -> dict[Identity, Image]:
    """Content images of the regular files these operations wrote, by their journaled identity."""
    found: dict[Identity, Image] = {}
    for op in ops:
        image = op.get('image')
        if (op['kind'] in ('CREATE', 'REPLACE') and 'identity' in op and image is not None
                and 'kind' not in image):
            found[op['identity'][0], op['identity'][1]] = image
    return found


def replaced_content(path: Path, commits: Sequence[Commit]) -> tuple[bool, Image | None]:
    """Whether undoing ``commits`` (oldest first) would discard the file now at ``path``, and the last
    content image verified for that path.

    Follows the path back through the MOVEs, as the undo does, to the operation whose inverse puts
    a pre-image (or nothing) in its place. This does not depend on the inode. A file the undo only
    renames back is kept, so its size marker loses nothing: (False, None). (True, None) means that
    no content image was ever verified there, for example a file created after a DELETE.
    """
    image: Image | None = None
    for ops, written in reversed(commits):
        recorded = written.get(str(path))
        if image is None and recorded is not None and 'kind' not in recorded:
            image = recorded
        for op in reversed(ops):
            if op['kind'] in ('CHMOD', 'EXTERNAL', 'ACL'):
                continue
            source = Path(op['path'])
            if op['kind'] == 'MOVE' and path.is_relative_to(dst := destination(op)):
                path = source / path.relative_to(dst)
            elif path.is_relative_to(source):
                own = op.get('image')
                if op['kind'] == 'CREATE' and path != source and own is not None and own.get('kind') == 'dir':
                    continue  # undo refuses to remove a created directory that is not empty
                if (image is None and op['kind'] in ('CREATE', 'REPLACE') and path == source
                        and own is not None and 'kind' not in own):
                    image = own
                # Also a file put at the source of a MOVE: the inverse rename finds both ends.
                return True, image
    return False, None


def open_seals(seals: dict[Path, ModeChange], *, committed: bool = False) -> None:
    """Reopen acknowledged seals under the intent that also requires re-sealing them."""
    for path in sorted(seals, key=lambda p: len(p.parts)):
        change = seals[path]
        if path.parent.resolve() != path.parent or not check_mode(path, change, pending=not committed):
            raise UpgradeError(f'changed sealed directory: {path}')
        if not directory_access(path, os.R_OK | os.X_OK):
            chmod_durable(path, change['before'])
        if not directory_access(path, os.R_OK | os.X_OK):
            raise UpgradeError(f'cannot verify sealed directory: {path}')


def close_seals(seals: dict[Path, ModeChange]) -> None:
    """Restore only the identified directories to their committed modes, inside out."""
    for path in sorted(seals, key=lambda p: len(p.parts), reverse=True):
        change = seals[path]
        try:
            path.lstat()
        except PermissionError:
            # Interrupted before opening an enclosing seal: nothing inside was opened.
            continue
        if check_mode(path, change, pending=True) and not check_mode(path, change):
            if path.parent.resolve() != path.parent:
                raise UpgradeError(f'changed sealed directory parent: {path}')
            chmod_durable(path, change['after'])


def parent_scratch(op: Operation) -> Path:
    """Engine-private place, on the operation's filesystem, where missing parents are built."""
    stage = Path(op['stage'])
    return stage.with_name(stage.name + '.parents')


def _install_parents(op: Operation, record: Callable[[dict[str, list[int]]], None] | None) -> None:
    """Publish the operation's missing parents; ``record`` journals their identities first.

    A replay passes the newest OP_PARENTS record, so an attempt interrupted before its outcome was
    journaled is settled before the operation is acknowledged.
    """
    if op['parents']:
        ownership.install_parents(op['parents'], op.get('parent_owner'), parent_scratch(op),
                                  record or (lambda identities: None), op.get('directory_ids'))


def installed_modes(ops: Sequence[Operation]) -> dict[Path, ModeChange | None]:
    """Where each CHMOD's inode ends up after the whole commit, with the mode it must have.

    A grant runs ahead of the structural edits (Overlay.seal_modes), so a later MOVE carries
    its inode to another path: validate it there, never at the pre-MOVE path. A grant's interim
    mode is superseded by the later CHMOD of the same inode; a REPLACE or DELETE of the path
    retires it into a backup. An owner-read grant and an opening sync grant are transient too:
    the CHMOD that settles them (or the replacement) is checked instead, and a seal by its own step.
    """
    targets: dict[Path, ModeChange | None] = {}
    for op in ops:
        p = Path(op['path'])
        if op['kind'] == 'MOVE':
            dst = destination(op)
            targets = {dst / q.relative_to(p) if q.is_relative_to(p) else q: v for q, v in targets.items()}
        elif op['kind'] in ('DELETE', 'REPLACE'):
            targets = {q: v for q, v in targets.items() if not q.is_relative_to(p)}
        elif op['kind'] == 'CHMOD' and not (op.get('grant') or op.get('read_grant') or op.get('seal')
                                            or op.get('sync_grant') == 'open'):
            targets[p] = op.get('change')
    return targets


ACL_NOTICE = 'acl-grant'


def acl_entry(path: Path, rel: str) -> Path:
    """An ACL snapshot key (relative POSIX path, '.' for the target) bound to the current target."""
    return path if rel == '.' else path.joinpath(*PurePosixPath(rel).parts)


def acl_unsupported(op: Operation) -> list[str]:
    """HI-03: before the commit intent, list the entries below an ACL target whose DACL the parser
    cannot handle losslessly (``winacl.supported``). They are journaled with the intent, never
    written, and reported like any entry whose DACL cannot be changed. A DACL that cannot be read
    now is left to the commit, which records it the same way."""
    path = Path(op['path'])
    if not path.exists(follow_symlinks=False):
        return []  # created by this commit: its entries are the engine's own
    acl = winacl.backend()
    work = str(Path(op['base']).parent)
    skip = [str(acl_entry(path, rel)) for rel in op['acl'].get('exclude', ())]
    found = []
    try:
        listed = winacl.entries(str(path), op['acl']['subtree'], work, skip)
    except OSError:
        return []
    for entry, _ in listed:
        try:
            sddl = acl.read(entry)
        except OSError:
            continue
        if not winacl.supported(sddl):
            found.append(Path(entry).relative_to(path).as_posix())
    return found


@dataclass(frozen=True, slots=True)
class AclDone:
    """What an applied ACL operation journals in its OP_DONE.

    ``failed``: the entries (snapshot keys) left without the grant, for the report. ``after``: each
    snapshotted entry's expected DACL after the grant, so a later edit is detected before an undo
    would overwrite it (HI-02); for an entry that was not written (its write failed, or it was
    skipped because it is no longer the snapshotted DACL, or found covered by a DACL that is not the
    grant's whole computed result) that is its snapshotted pre-image, never
    the DACL found (HI-03). ``entries`` and ``digest``: the snapshot's keys and the SHA-256 of its
    bytes, the durable record against which an undo validates the snapshot as complete (HI-02)."""

    failed: list[str]
    after: dict[str, str]
    entries: list[str]
    digest: str


def acl_digest(backup: Path) -> str:
    return hashlib.sha256(backup.read_bytes()).hexdigest()


def forward_acl(op: Operation) -> AclDone:
    """Owner ruling D4. Snapshot every DACL the grant will change into the backup slot (atomically,
    first image wins on replay), then append the ACE where it is missing. An entry whose DACL cannot
    be read, or that the parser cannot handle losslessly (decided before the intent, HI-03, and
    again here should it have changed since), is never written (nothing to restore) and, like an
    entry whose write fails, is left as it was while the commit goes on, as the release only warns
    (v0.22.3 hermes_dir_acl.py:275-310). So is an entry whose DACL is neither its snapshotted
    pre-image nor granted (HI-03: on replay, an edit made since the snapshot): the grant does not
    write over it and does not adopt it as its result. See ``AclDone`` for the result. A changed
    target or a missing or unparsable snapshot is not such a failure: it raises."""
    if 'acl' not in op:
        raise UpgradeError(f'missing ACL metadata: {op["path"]}')
    path, backup = Path(op['path']), Path(op['backup'])
    if path.parent.resolve() != path.parent:
        raise UpgradeError(f'changed ACL target: {path}')
    acl = winacl.backend()
    sid, subtree = op['acl']['sid'], op['acl']['subtree']
    if present(backup):
        try:
            snapshot = json.loads(backup.read_text(encoding='utf-8'))
            prior, failed = snapshot['entries'], list(snapshot['unread'])
        except (ValueError, KeyError, TypeError) as exc:
            raise UpgradeError(f'damaged ACL snapshot: {backup}') from exc
    else:
        prior, failed = {}, []
        unsupported = set(op['acl'].get('unsupported', ()))
        work = str(Path(op['base']).parent)
        skip = [str(acl_entry(path, rel)) for rel in op['acl'].get('exclude', ())]
        for entry, directory in winacl.entries(str(path), subtree, work, skip):
            rel = Path(entry).relative_to(path).as_posix()
            if rel in unsupported:
                failed.append(rel)
                continue
            try:
                sddl = acl.read(entry)
            except OSError:
                failed.append(rel)
                continue
            if not winacl.supported(sddl):
                failed.append(rel)
                continue
            if not winacl.covers(sddl, sid, directory, acl.resolve):
                prior[rel] = [sddl, directory]
        private_directory(backup.parent, create=True)
        tmp = backup.with_name(backup.name + '.tmp')
        with tmp.open('w', encoding='utf-8') as f:
            json.dump({'entries': prior, 'unread': failed}, f, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        replace(tmp, backup)
    after: dict[str, str] = {}
    for rel, (before, directory) in prior.items():
        entry = str(acl_entry(path, rel))
        # Until written, an entry's expected state is its pre-image (HI-03): a failed or skipped
        # write never makes the DACL found the commit's result, so an unforced undo refuses it.
        after[rel] = before
        try:
            current = acl.read(entry)
        except OSError:
            failed.append(rel)  # the release warns and goes on (v1.0.2 hermes_dir_acl.py:200-209)
            continue
        try:
            ours = winacl.covers(current, sid, directory, acl.resolve)
        except ValueError:
            ours = False
        if ours:
            # covers() proves only that a qualifying ACE exists. The DACL is this grant's result
            # (written before a crash, now replayed) only when it is the WHOLE post-image computed
            # from the snapshotted pre-image; anything else covered (an edit made since, which kept
            # the grant) is not adopted: the entry keeps its pre-image expectation, so an unforced
            # undo refuses and the edit is preserved (HI-03, fourth review). It is not reported as a
            # grant failure: the user has the access.
            try:
                result = winacl.granted(before, sid, directory)
            except ValueError:
                result = None
            if result is not None and winacl.same(current, result, acl.resolve):
                after[rel] = current
            continue
        if current != before:
            failed.append(rel)  # changed since the snapshot: not written over, not adopted
            continue
        try:
            expected = winacl.granted(current, sid, directory)
            acl.write(entry, expected)
        except (OSError, ValueError):
            failed.append(rel)
            continue
        try:
            after[rel] = acl.read(entry)  # the OS's own spelling of the result
        except OSError:
            after[rel] = expected
    return AclDone(sorted(set(failed)), after, sorted(prior), acl_digest(backup))


def acl_owed(migration: str, ops: Sequence[Operation], failed: dict[int, list[str]]) -> list[Owed]:
    """One notice per ACL operation that left entries without the user's ACE."""
    owed = []
    for index, rels in sorted(failed.items()):
        op = ops[index]
        names = [op['rel'] if rel == '.' else f'{op["rel"]}/{rel}'.removeprefix('./') for rel in rels]
        names = ['the home directory' if name == '.' else name for name in names]
        sample = ', '.join(names[:3]) + (f' and {len(names) - 3} more' if len(names) > 3 else '')
        owed.append(Owed(migration, op['home'], ACL_NOTICE, (
            f'The current user could not be granted access to {sample}: the Windows access list '
            'could not be read or written. The release only logs this and goes on; a non-elevated '
            'Hermes may be unable to use these entries. To repair, from an elevated prompt run: '
            'icacls "<entry>" /reset /t')))
    return owed


def _check_parent_publication(ops: Sequence[Operation]) -> None:
    """EF2b: refuse before the intent where missing parents could only be published by a rename
    that may replace another process's directory (no exclusive rename on that filesystem)."""
    probed: set[str] = set()
    for op in ops:
        if op['kind'] not in ('CREATE', 'MOVE') or not any(not present(Path(p)) for p in op['parents']):
            continue
        if op['base'] not in probed:  # one workspace per filesystem; probed inside its stage area
            target = destination(op) if op['kind'] == 'MOVE' else Path(op['path'])
            ownership.check_noreplace(parent_scratch(op), target)
            probed.add(op['base'])


def forward_rmdir(path: Path, backup: Path, index: int) -> bool:
    """``HomeView.rmdir`` at publication: ``os.rmdir`` itself, so removal is atomic with emptiness.
    Returns True when the removal was refused (the directory is left); the caller journals that
    outcome, so a refused removal never counts as a baseline pre-image (DP1, third fix round).

    The directory's record (``dirmeta.capture``: mode, times, owner, extended attributes, Windows
    DACL and attributes) is made durable in the backup slot BEFORE the removal; rollback and recovery
    recreate the directory from it. A directory that is no longer an empty real directory here (a
    child arrived after verification, the entry became a link), or whose metadata can no longer be
    captured losslessly, is left exactly as it is, as the native ``rmdir`` refuses and every tagged
    caller catches that; its record is dropped, so the operation is then a no-op for commit, rollback
    and finalize alike. Replay-safe: a crash before the removal repeats it, a crash after it finds
    the path gone."""
    if not present(path):
        if not present(backup):
            raise UpgradeError(f'ambiguous DELETE: {path}')
        return False
    refused = path.is_symlink() or path.is_junction() or not path.is_dir()
    if not refused and not present(backup):
        record, _ = dirmeta.capture(path)
        if record is None:
            refused = True
        else:
            private_directory(backup.parent, create=True)
            tmp = backup.with_name(backup.name + '.tmp')
            remove_tree(tmp)
            with tmp.open('w', encoding='utf-8') as f:
                json.dump(record, f, sort_keys=True)
                f.flush()
                os.fsync(f.fileno())
            replace(tmp, backup)
    if not refused:
        try:
            os.rmdir(path)  # noqa: PTH106 -- refuses a non-empty directory atomically
        except FileNotFoundError:
            pass
        except OSError:
            refused = True
    if refused:
        remove_tree(backup)
        return True
    fsync_dir(path.parent)
    crash_op(index)
    return False


def write_into(path: Path, source: Path) -> None:
    """Write ``source``'s bytes into the EXISTING inode at ``path``: truncate, write, fsync; no rename,
    so the directory's write access is not needed and every hard link sees the bytes."""
    flags = os.O_WRONLY | os.O_TRUNC | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0)
    with source.open('rb') as src, os.fdopen(os.open(path, flags), 'wb') as dst:
        while block := src.read(1024 * 1024):
            dst.write(block)
        dst.flush()
        os.fsync(dst.fileno())


def save_inplace(path: Path, backup: Path) -> None:
    """Durably retain the original bytes and mode before the first in-place write (first image wins)."""
    tmp = backup.with_name(backup.name + '.tmp')
    remove_tree(tmp)
    copy_file(path, tmp)
    replace(tmp, backup)


def forward_inplace(op: Operation, index: int, *, replay: bool, read: Unreadable | None = None) -> None:
    """``HomeView.write_in_place`` at publication. The backup is complete and durable before the first
    byte of the original changes; any interrupted write is then repeated from the stage (forward) or
    undone from the backup (inverse), both into the same inode."""
    path, backup, stage = Path(op['path']), Path(op['backup']), Path(op['stage'])
    if 'image' not in op:
        raise UpgradeError(f'missing commit fingerprint: {path}')
    if path.parent.resolve() != path.parent or path.is_symlink() or not path.is_file():
        raise UpgradeError(f'changed in-place target: {path}')
    if not present(stage):
        if matches(path, op['image'], unreadable=read):
            return
        raise UpgradeError(f'missing commit image: {path}')
    image = op['image']
    if os.name != 'nt' and not stat.S_IMODE(stage.stat().st_mode) & stat.S_IRUSR:
        stage.chmod(stat.S_IRUSR | stat.S_IWUSR)  # engine-private; the image has the final mode
    if replay and stamp(stage, modes=False) != {k: v for k, v in image.items() if k != 'mode'}:
        raise UpgradeError(f'staged content changed: {stage}')
    if not present(backup):
        save_inplace(path, backup)
    if replay and matches(path, image, unreadable=read):
        return  # written before the interruption; its final mode may deny a second write
    write_into(path, stage)
    if 'mode' in image and stat.S_IMODE(path.stat().st_mode) != image['mode']:
        chmod_durable(path, image['mode'])
    crash_op(index)


def forward(op: Operation, index: int, *, replay: bool = True,
            record: Callable[[dict[str, list[int]]], None] | None = None,
            grants: ContentGrants | None = None) -> AclDone | Literal['refused'] | None:
    """Idempotently complete a commit rename, including a REPLACE interrupted after its backup.

    ``record`` receives the identities of the parent directories this operation is about to
    install, before they become visible (see ``ownership.install_parents``). An ACL operation
    returns what its OP_DONE journals (see ``AclDone``); an ``empty`` DELETE whose removal was
    refused returns ``'refused'`` (``forward_rmdir``).
    """
    kind = op['kind']
    path, backup, stage = Path(op['path']), Path(op['backup']), Path(op['stage'])
    if kind == 'EXTERNAL':
        forward_external(op, lambda: crash_op(index))
        return None
    if kind == 'ACL':
        result = forward_acl(op)
        crash_op(index)
        return result
    if kind == 'CHMOD':
        if 'change' not in op:
            raise UpgradeError(f'missing chmod metadata: {path}')
        if path.parent.resolve() != path.parent or not check_mode(path, op['change'], pending=True):
            raise UpgradeError(f'changed chmod target: {path}')
        chmod_durable(path, op['change']['after'])
        if op.get('grant') and not check_mode(path, op['change']):
            raise UpgradeError(f'directory grant did not take effect: {path}')
        crash_op(index)
        return None
    private_directory(stage.parent, create=False)
    private_directory(backup.parent, create=kind != 'CREATE')
    if kind == 'REPLACE' and op.get('inplace'):
        read = grants.reader({path: op['image']}) if grants is not None and 'image' in op else None
        forward_inplace(op, index, replay=replay, read=read)
    elif kind in ('CREATE', 'REPLACE'):
        if 'image' not in op:
            raise UpgradeError(f'missing commit fingerprint: {path}')
        read = grants.reader({stage: op['image'], path: op['image']}) if grants is not None else None
        if present(stage):
            if replay and not matches(stage, op['image'], unreadable=read):
                raise UpgradeError(f'staged content changed: {stage}')
            if kind == 'REPLACE' and not present(backup):
                replace(path, backup)
                crash_op(index)
            if present(path):
                raise UpgradeError(f'unexpected commit destination: {path}')
            _install_parents(op, record)
            if owner := op.get('owner'):
                ownership.apply(stage, owner)  # normally already done before the intent
            replace(stage, path)
            if kind == 'CREATE':
                crash_op(index)
        elif not matches(path, op['image'], unreadable=read):
            raise UpgradeError(f'missing commit image: {path}')
    elif kind == 'MOVE':
        dst = destination(op)
        if present(path) and not present(dst):
            if op.get('keep_move') and not present(backup):
                save_move(path, backup)
            _install_parents(op, record)
            replace(path, dst)
            crash_op(index)
        elif not present(dst) or present(path):
            raise UpgradeError(f'ambiguous MOVE: {path}')
    elif op.get('empty'):
        return 'refused' if forward_rmdir(path, backup, index) else None
    elif present(path) and not present(backup):
        replace(path, backup)
        crash_op(index)
    elif not present(backup) or present(path):
        raise UpgradeError(f'ambiguous DELETE: {path}')
    return None


def _other_names(path: Path, identity: Sequence[int]) -> bool:
    """The inode written in place at ``path`` may have names elsewhere (a single link: only ``path``,
    whose ancestors the commit refreshes anyway)."""
    try:
        st = path.lstat()
    except OSError:
        return True
    return (st.st_dev, st.st_ino) != (identity[0], identity[1]) or st.st_nlink != 1


class LegacySealError(UpgradeError):
    """An interrupted older publication lacks a verifiable subtree image."""


def complete(journal: Journal, txn: str, ops: Sequence[Operation], done: Collection[int],
             watched: dict[str, Image | None], *, replay: bool = True,
             carried: Mapping[Identity, Image] | None = None,
             commits: Sequence[Commit] = ()) -> dict[int, list[str]]:
    """Apply unacknowledged operations, then seal the commit with post-state fingerprints.
    Returns, per ACL operation applied here, the entries it left without the grant (journaled in
    its OP_DONE as ``acl_failed``, beside ``acl_after``, ``acl_entries`` and ``acl_digest``).

    ``carried``: the content images earlier commits wrote, by inode identity (``History.written_inodes``).
    ``commits``: those commits themselves, to follow a path back through them (``History.commits``).

    On the normal path (``replay=False``) the staged fingerprints are trusted for the published
    files (verified stage plus atomic rename); an operation flagged ``verify_published`` is the
    exception: its final path is hashed after the rename and compared with the staged fingerprint
    before the operation is acknowledged, and a mismatch fails the commit (HI-06). A replay
    compares every published file.

    Fingerprints are taken before the seals close and otherwise under the final modes; an owned
    directory they cannot list is read under a journaled temporary grant (StampGrants), released
    before TXN_COMMITTED.
    """
    seals = {Path(op['path']): change for op in ops if op.get('seal') and (change := op.get('change'))}
    if replay:
        for op in ops[:len(done) + 1]:
            path = Path(op['path'])
            change = op.get('change')
            if (op['kind'] == 'CHMOD' and not op.get('grant') and not op.get('sync_grant')
                    and path not in seals
                    and change and change['directory'] and path.is_dir()
                    and not directory_access(path, os.R_OK | os.X_OK, change['after'])):
                raise LegacySealError(f'legacy sealed directory has no verified subtree image: {path}; '
                                      'use recover --rollback')
    begun = {Path(op['path']) for op in ops[:len(done) + 1] if op.get('seal')}
    reopened = {p: seals[p] for p in begun} if replay else {}
    try:
        open_seals(reopened)
        return _complete(journal, txn, ops, done, watched, seals, replay=replay, carried=carried,
                         commits=commits)
    except Exception:
        close_seals(reopened)
        raise


def _complete(journal: Journal, txn: str, ops: Sequence[Operation], done: Collection[int],
              watched: dict[str, Image | None], seals: dict[Path, ModeChange], *, replay: bool,
              carried: Mapping[Identity, Image] | None = None,
              commits: Sequence[Commit] = ()) -> dict[int, list[str]]:
    acl_failed: dict[int, list[str]] = {}
    grant = StampGrants(journal, txn)
    images: dict[Path, Image] = {}
    timestamps: dict[Path, tuple[int, int]] = {}
    external_images: dict[str, Image] = {}
    grant_modes: dict[Path, ModeChange] = {}
    directory_changes: set[Path] = set()
    grants = ContentGrants(journal, txn)
    refused: set[int] = set()

    for i, op in enumerate(ops):
        path = Path(op['path'])
        if op.get('seal'):
            continue
        if i not in done:
            endpoints = (path, destination(op)) if op['kind'] == 'MOVE' else (path,)
            for directory, change in grant_modes.items():
                check = directory
                if op['kind'] == 'MOVE' and directory.is_relative_to(path) and not present(path):
                    check = destination(op) / directory.relative_to(path)
                if op['kind'] == 'DELETE' and path == directory and not present(path):
                    check = Path(op['backup'])
                if op['kind'] == 'CHMOD' and path == directory:
                    continue  # The restriction checks its own before and after modes.
                if any(p.is_relative_to(directory) for p in endpoints) and not check_mode(check, change):
                    raise UpgradeError(f'changed directory grant: {directory}')
        if op['kind'] == 'EXTERNAL':
            if i not in done:
                forward(op, i, replay=replay)
                data: dict = {'index': i}
                if op['parents']:
                    identities = {}
                    for parent in op['parents']:
                        info = Path(parent).lstat()
                        identities[parent] = [info.st_dev, info.st_ino]
                    data['directory_ids'] = identities
                journal.append(txn, 'OP_DONE', data)
            if replay and not still_written(op):
                raise UpgradeError(f'installed external image changed: {path}')
            external_images[op['path']] = op['image']
            continue
        if i in done:
            outcome = bool(op.get('refused'))  # the journaled publication outcome (History)
        else:
            result = forward(op, i, replay=replay, record=lambda identities, i=i: journal.append(
                txn, 'OP_PARENTS', {'index': i, 'directory_ids': identities}), grants=grants)
            if op.get('verify_published') and not matches(path, op.get('image'),
                                                          unreadable=grants.reader({path: op.get('image')})):
                raise UpgradeError(f'published file does not match its staged image: {path}')
            done_data: dict = {'index': i}
            outcome = result == 'refused'
            if outcome:
                # Persisted: a refused rmdir made no pre-image and is no baseline operation.
                done_data['refused'] = True
            elif isinstance(result, AclDone):
                done_data.update(acl_after=result.after, acl_entries=result.entries,
                                 acl_digest=result.digest)
                if result.failed:
                    done_data['acl_failed'] = acl_failed[i] = result.failed
            if 'change' in op and op['change']['ino'] is None:
                # An implicit parent first acquires its identity during commit.
                st = path.lstat()
                done_data.update(dev=st.st_dev, ino=st.st_ino)
            journal.append(txn, 'OP_DONE', done_data)
        if outcome:
            refused.add(i)
        elif op['kind'] == 'MOVE':
            dst = destination(op)
            directory_changes = {dst / p.relative_to(path) if p.is_relative_to(path) else p
                                 for p in directory_changes}
            grant_modes = {dst / p.relative_to(path) if p.is_relative_to(path) else p: change
                           for p, change in grant_modes.items()}
            images = {dst / p.relative_to(path) if p.is_relative_to(path) else p: image
                      for p, image in images.items()}
            timestamps = {dst / p.relative_to(path) if p.is_relative_to(path) else p: times
                          for p, times in timestamps.items()}
        else:
            if op['kind'] == 'DELETE':
                directory_changes = {p for p in directory_changes if not p.is_relative_to(path)}
                images = {p: image for p, image in images.items() if not p.is_relative_to(path)}
                timestamps = {p: times for p, times in timestamps.items() if not p.is_relative_to(path)}
                grant_modes = {p: change for p, change in grant_modes.items() if not p.is_relative_to(path)}
            if 'times' in op:
                timestamps[path] = op['times']
            if 'image' in op:
                images[path] = op['image']
        if op.get('grant') and (change := op.get('change')) is not None:
            grant_modes[path] = change
        elif op['kind'] == 'CHMOD':
            grant_modes.pop(path, None)
        if op.get('sync_grant') == 'close':
            directory_changes.discard(path)  # back to the mode found; listed under a StampGrants grant
        elif op['kind'] == 'CHMOD' and (change := op.get('change')) and change['directory']:
            directory_changes.add(path)
    for path in directory_changes:
        if not directory_access(path, os.R_OK | os.X_OK):
            raise UpgradeError(f'cannot verify sealed directory: {path}')

    known: dict[Path, Image] = {}
    # Files the tool wrote, by their recorded content images (EG2-04).
    read = grants.reader({**watched, **images})
    for path, image in images.items():
        if image.get('kind') == 'dir':
            # Children may have been added after this directory's empty CREATE image.
            if replay and (not path.is_dir() or path.is_symlink() or (
                'mode' in image and path not in directory_changes
                and path.stat().st_mode & 0o7777 != image['mode']
            )):
                raise UpgradeError(f'installed directory changed: {path}')
        else:
            if ((replay or any(path.is_relative_to(p) for p in seals))
                    and not matches(path, image, unreadable=read)):
                raise UpgradeError(f'installed commit image changed: {path}')
            if os.name == 'nt' or 'mode' in image:
                known[path] = image
    # A refused rmdir left the directory untouched: nothing written.
    paths = {op['path'] for i, op in enumerate(ops) if op['kind'] not in ('CHMOD', 'EXTERNAL', 'ACL')
             and i not in refused}
    paths.update(op['dst'] for op in ops if 'dst' in op)
    for path, change in installed_modes(ops).items():
        if change is None or not check_mode(path, change):
            raise UpgradeError(f'installed mode changed: {path}')
    for path, change in grant_modes.items():
        if path not in seals and not check_mode(path, change):
            raise UpgradeError(f'installed directory grant changed: {path}')
    paths.update(p for op in ops if op['kind'] not in ('EXTERNAL', 'ACL') for p in op['parents'])
    changed = tuple(Path(q) for q in paths)
    # Refresh content stamps for previously written entries and their ancestors only. A directory
    # sync grant ends with the mode it found, so it changes nothing to refresh.
    paths.update(p for p in watched if any(op['kind'] == 'CHMOD' and not op.get('sync_grant')
                                          and Path(op['path']).is_relative_to(p) for op in ops))
    paths.update(p for p in watched if any(q.is_relative_to(p) or Path(p).is_relative_to(q) for q in changed))
    # An in-place write changes every name of its inode: refresh the earlier stamps of those names
    # and of every watched directory that contains one (a directory stamp hashes its tree, DP9e).
    inodes = {(op['identity'][0], op['identity'][1]) for op in ops if op.get('inplace')
              and 'identity' in op and _other_names(Path(op['path']), op['identity'])}
    aliases = {p for p in watched if p not in paths and holds(Path(p), inodes, unknown=False)}
    paths.update(aliases)
    paths.update(map(str, seals))
    projected = {p: change['after'] for p, change in seals.items()}
    for op in ops:
        if op.get('seal') and not matches(Path(op['path']), op.get('sealed_image'), projected=projected,
                                          unreadable=read, grant=grant):
            raise UpgradeError(f'installed sealed subtree changed: {op["path"]}')
    for name, image in watched.items():
        path = Path(name)
        if (name not in aliases and any(path.is_relative_to(p) for p in seals)
                and not any(p.is_relative_to(path) or path.is_relative_to(p) for p in changed)
                and not any(op['kind'] == 'CHMOD' and Path(op['path']).is_relative_to(path) for op in ops)
                and not matches(path, image, unreadable=read, grant=grant)):
            raise UpgradeError(f'previously installed image changed: {path}')
    # A file the upgrade wrote keeps its verified content image when a later pair moved it or only
    # changed its mode, never superseded by a marker: found by following the path back through the
    # commits, also when another process replaced the file (EG2-04-COMPOSE-REPLACE), or by the
    # journaled inode identity (EG2-04-COMPOSE). Only the recorded stamps carry; the comparisons
    # above use ``read``.
    record = grants.reader({**watched, **images}, {**(carried or {}), **written_identities(ops)},
                           commits=[*commits, ([op for i, op in enumerate(ops) if i not in refused], {})])
    data = {'written': {p: stamp(Path(p), known, projected=projected or None, unreadable=record, grant=grant)
                        for p in sorted(paths)}}
    for path, times in timestamps.items():
        os.utime(path, ns=(times[0], times[1]), follow_symlinks=False)
        fsync_file(path)
    if external_images:
        data['external_written'] = external_images
    for i, op in enumerate(ops):
        if op.get('seal'):
            forward(op, i, replay=replay)
            if i not in done:
                acknowledgment = {'index': i}
                if seals[Path(op['path'])]['ino'] is None:
                    st = Path(op['path']).lstat()
                    acknowledgment.update(dev=st.st_dev, ino=st.st_ino)
                journal.append(txn, 'OP_DONE', acknowledgment)
    journal.append(txn, 'TXN_COMMITTED', data)
    return acl_failed


class PreexistingStoreDamage(UpgradeError):
    """The original store, not just its staged copy, fails SQLite integrity checking."""


def _integrity_problem(db: sqlite3.Connection) -> str | None:
    """Return SQLite's first diagnostic, including corruption preventing the check from running."""
    try:
        rows = db.execute('PRAGMA integrity_check').fetchall()
    except sqlite3.DatabaseError as exc:
        return str(exc)
    return None if rows == [('ok',)] else str(rows[:1])


def _check_original_integrity(overlay: Overlay, stage: Path) -> None:
    """Classify a staged integrity failure without ever opening the original for writing."""
    original = overlay.stages[stage]
    if original is None:
        return
    try:
        with closing(reader(original, overlay.work / 'probe' / overlay.txn)) as db:
            problem = _integrity_problem(db)
    except sqlite3.DatabaseError as exc:
        problem = str(exc)
    if problem is not None:
        raise PreexistingStoreDamage(f'{original}: damaged before the upgrade: {problem}')


def _verify_store(overlay: Overlay, stage: Path) -> None:
    """Require strict staged integrity and reject only newly introduced foreign-key violations."""
    with closing(confine(sqlite3.connect(stage.as_uri() + '?immutable=1', uri=True, autocommit=True))) as db:
        problem = _integrity_problem(db)
        if problem:
            _check_original_integrity(overlay, stage)
            raise VerificationError(f'{stage.name}: integrity check failed: {problem}')
        found = foreign_keys.violations(db, stage.name)
        lineage = overlay.store_lineage.get(stage, ())
        if not found and not lineage:
            return
        original = overlay.stages[stage]
        if original is None:
            foreign_keys.refuse_new_store(db, found, lineage, stage.name)
        with closing(reader(original, overlay.work / 'probe' / overlay.txn)) as before:
            foreign_keys.compare(before, db, found, lineage, stage.name)


def _verify_document(stage: Path, original: Path | None) -> None:
    """Use the same parser for both images; a previously malformed document is exempt."""
    suffix = stage.suffix.lower()
    if suffix not in ('.json', '.yaml', '.yml'):
        return

    def parse(path: Path) -> None:
        if suffix == '.json':
            json.loads(path.read_bytes())
        else:
            yamlio.load(path.read_text(encoding='utf-8-sig'))

    if original is not None:
        try:
            parse(original)
        except (ValueError, YAMLError):
            return
    parse(stage)


def _can_keep_sidecars(overlay: Overlay, op: Operation) -> bool:
    """Never strand a WAL if a later edit moves its main file or reuses a sidecar name."""
    sides = overlay.sidecar_deletes.get(Path(op['stage']))
    if not sides:
        return True
    main = Path(op['path'])
    return (overlay.lookup(main) == Path(op['stage'])
            and all(overlay.lookup(Path(side['path'])) is None for side in sides))


def _check_published_store(stage: Path, image: Image, label: str) -> None:
    with TemporaryDirectory(dir=stage.parent) as scratch:
        directory = Path(scratch)
        if os.name != 'nt':
            directory.chmod(0o700)
        probe = directory / 'db'
        copy_file(stage, probe, writable=True)
        try:
            with closing(sqlite3.connect(probe, autocommit=True)) as db:
                db.execute('SELECT count(*) FROM sqlite_schema').fetchone()
        except sqlite3.DatabaseError as exc:
            raise StoreFamilyError(label, 'member-changed',
                                   detail='cannot open published SQLite image') from exc
        if sha256_file(probe) != image['sha256']:
            raise StoreFamilyError(label, 'member-changed',
                                   detail='published SQLite image differs from writer')


def verify(overlay: Overlay) -> None:
    """Compare stages with their actual pre-images and durably fingerprint before COMMIT_INTENT."""
    try:
        for i, op in enumerate(overlay.ops):
            if op['kind'] == 'DELETE' and op.get('empty'):
                try:
                    late = overlay.children_before(i)
                except PermissionError:
                    continue  # unlistable: os.rmdir at publication decides, atomically
                if late:
                    raise VerificationError(f'not an empty directory: {op["rel"]}')
        # After the final checkpoint: a stage switched to WAL used its companions (GWB-02).
        overlay.switched_companions()
        for stage, label in overlay.metadata_companions.items():
            if sha256_file(stage) != overlay.preimages[stage][0]:
                raise StoreFamilyError(label, 'member-changed', detail='SQLite companion bytes changed')
        for stage, label in overlay.plain_mains.items():
            if stage not in overlay.stores and sha256_file(stage) != overlay.preimages[stage][0]:
                raise StoreFamilyError(label, 'member-changed',
                                       detail='SQLite main written as a plain file beside its companions; '
                                              'use store() or promote_store')
        for p, original in overlay.stages.items():
            if p.is_symlink() or (p not in overlay.directories and not p.is_file()):
                raise VerificationError(f'invalid staged entry: {p.name}')
            if p in overlay.stores:
                _verify_store(overlay, p)
            if p in overlay.directories:
                if p.is_symlink() or not p.is_dir() or any(p.iterdir()):
                    raise VerificationError(f'not an empty staged directory: {p.name}')
                fsync_dir(p)
                fsync_dir(p.parent)
                continue
            if not overlay.parse_exempt(p) and not overlay.text_verified(p):
                _verify_document(p, original)
            fsync_file(p)
            if p in overlay.preimages:
                _, mode = overlay.preimages[p]
                # Only private copies temporarily gain owner-write. Respect a
                # migration's explicit POSIX mode instead of restoring over it.
                if (not mode & stat.S_IWUSR and p not in overlay.chmod_stages
                        and p not in overlay.stage_requests):
                    if os.name == 'nt':
                        p.chmod(stat.S_IREAD)
                    elif stat.S_IMODE(p.stat().st_mode) == mode | stat.S_IWUSR:
                        chmod_durable(p, mode)
            fsync_dir(p.parent)
        omit = set()
        for op in overlay.ops:
            if op['kind'] in ('REPLACE', 'CREATE'):
                stage = Path(op['stage'])
                image = stamp(stage)
                if image is None:
                    raise VerificationError(f'missing stage: {op["rel"]}')
                requested = overlay.stage_requests.get(stage, (None,))[0]
                if stage in overlay.preimages:
                    digest, mode = overlay.preimages[stage]
                    if (image['sha256'] == digest and (image.get('mode', mode) if requested is None
                                                       else requested) == mode
                            and _can_keep_sidecars(overlay, op)):
                        # Keep the original inode, timestamps and any existing
                        # sidecars as one unit. Never filter CREATE or MOVE.
                        omit.add(op['stage'])
                        omit.update(side['stage'] for side in overlay.sidecar_deletes.get(stage, ()))
                        continue
                if stage in overlay.stores and overlay.verify_store_publication(op):
                    _check_published_store(stage, image, op['rel'])
                if (requested is not None and os.name != 'nt'
                        and stat.S_IMODE(stage.stat().st_mode) != requested):
                    # A read-granted original's stage was copied and verified with temporary owner
                    # access; it commits in the requested mode (EG2-01). The image keeps the hash
                    # of the bytes verified above, taken while the stage was still readable: an
                    # unreadable marker is no proof of unchanged content (EG2-04, ContentGrants).
                    chmod_durable(stage, requested)
                    image = {**image, 'mode': requested}
                op['image'] = image
                if stage in overlay.verify_after_publish:
                    op['verify_published'] = True
                if 'kind' not in image and (identity := inode(stage)) is not None:
                    # The published inode (a rename keeps it) that this content image describes.
                    op.setdefault('identity', list(identity))
                if stage in overlay.chmod_stages and not op.get('inplace'):
                    # An in-place write keeps the inode: the forward applies the image's mode to it.
                    st = stage.stat()
                    mode = stat.S_IMODE(st.st_mode)
                    # No inverse chmod: the rename itself restores the original inode.
                    op['change'] = ModeChange(before=mode, after=mode, dev=st.st_dev,
                                              ino=st.st_ino, directory=stage in overlay.directories)
        overlay.ops = [op for op in overlay.ops if op['stage'] not in omit]
        overlay.check_companions()
    except UpgradeError:
        raise
    except Exception as exc:
        raise VerificationError(str(exc)) from exc


def reason(exc: BaseException) -> str:
    """The text a user sees for a cause; never empty."""
    return str(exc) or type(exc).__name__


@dataclass(slots=True)
class PairFailure:
    cause: BaseException | None = None
    phase: Literal['running', 'ended', 'publication'] = 'running'

    def record(self, cause: BaseException | str) -> None:
        if self.phase == 'publication':
            raise UpgradeError('release pair already committed to publication')
        if self.phase == 'ended':
            raise UpgradeError('release pair ended')
        invalid = None if isinstance(cause, (BaseException, str)) else type(cause).__name__
        if invalid:
            # Never a silent no-op: an optional error forwarded as None still fails the pair.
            cause = UpgradeError(f'invalid fail_pair cause: {cause!r}')
        if self.cause is None:
            self.cause = UpgradeError(cause or 'fail_pair') if isinstance(cause, str) else cause
        elif cause is not self.cause:
            self.cause.add_note(reason(cause) if isinstance(cause, BaseException) else cause)
        if invalid:
            raise TypeError(f'fail_pair cause must be an exception or a string, not {invalid}')

    def check(self) -> None:
        if isinstance(self.cause, Exception):
            raise self.cause
        if self.cause is not None:
            # A requested rollback must not turn into process control.
            error = UpgradeError(reason(self.cause))
            for note in getattr(self.cause, '__notes__', ()):
                error.add_note(note)
            raise error from self.cause


@dataclass(slots=True)
class Context:
    home: HomeView
    homes: Sequence[HomeView]
    source: str
    target: str
    evidence: Evidence
    report_progress: Callable[[int, int], None]
    owed: list[Owed] | None
    held: frozenset[str] = frozenset()
    externals: tuple[ExternalLocation, ...] = ()
    external_stage: ExternalStage | None = None
    pair_failure: PairFailure | None = None

    def fail_pair(self, cause: BaseException | str) -> None:
        if self.pair_failure is None:
            raise UpgradeError('no running release pair')
        self.pair_failure.record(cause)

    def external(self, external_id: str) -> DeclaredView:
        readonly = self.owed is None or self.home.id in self.held
        for entry in self.externals:
            if entry.id == external_id:
                return DeclaredView(entry, self.external_stage, readonly)
        raise KeyError(external_id)

    def progress(self, done: int, total: int) -> None:
        """Forward substep progress without journaling it."""
        self.report_progress(done, total)

    @property
    def root(self) -> HomeView:
        """The root view has the same read/write capability as this unit."""
        return self.homes[0]

    def owe(self, kind: str, message: str, *, id: str | None = None) -> None:
        """Record an obligation only reported if this migration commits."""
        if self.owed is None:
            raise ReadOnlyViewError(self.home.id)
        self.owed.append(Owed(f'{self.source}__{self.target}', self.home.id, kind, message, id=id))


def carried_inodes(baseline: Sequence[Operation]) -> set[tuple[int, int]]:
    """Inodes the baseline chain wrote in place (owner ruling DP9 = A), by the identity journaled when
    each write was staged (DP9b: another inode that later stands at that path is not one of them).
    Only a journal written before identities were recorded falls back to the inode now at the path."""
    found: set[tuple[int, int]] = set()
    for op in baseline:
        if op['kind'] != 'REPLACE' or not op.get('inplace'):
            continue
        if 'identity' in op:
            found.add((op['identity'][0], op['identity'][1]))
        elif (identity := inode(Path(op['path']))) is not None:
            found.add(identity)
    return found


def notice_entries(migration: Migration, readers: Sequence[HomeView], evidence: Evidence,
                   progress: Callable[[int, int], None], held: frozenset[str],
                   externals: tuple[ExternalLocation, ...], stage: ExternalStage | None = None,
                   pair_failure: PairFailure | None = None) -> list[Owed]:
    """Use the same read-only notice context with or without a transaction."""
    owed = []
    for notice in migration.notices:
        for view in readers if notice.scope == 'each-home' else readers[:1]:
            if view.id in held:
                continue
            if notice.entries is not None:
                ctx = Context(view, readers, migration.source, migration.target, evidence,
                              progress, None, held, externals, stage, pair_failure)
                entries = notice.entries(ctx)
            else:
                assert notice.applies is not None
                entries = [(notice.kind, notice.message)] if notice.applies(view) else []
            for kind, message, *member in entries:
                identity = (notice.id, view.id, member[0]) if member else None
                owed.append(Owed(f'{migration.source}__{migration.target}', view.id, kind, message,
                                 identity=identity, id=notice.id))
    return owed


def cleanup_stage(work: Path, journal: Journal, txn: str) -> None:
    """Remove local and external stages, preserving retained baseline backups."""
    remove_tree(work / 'probe' / txn)
    bases = {work / f'txn-{txn}'}
    for r in journal.records:
        if r['txn'] == txn:
            if r['type'] == 'STAGED':
                bases.add(Path(r['data']['base']))
            if r['type'] == 'COMMIT_INTENT':
                bases.update(Path(op['base']) for op in r['data']['operations'])
    for base in bases:
        private_directory(base / 'stage', create=False)
        remove_private_tree(base / 'stage')
        if base.is_dir() and not any(base.iterdir()):
            remove_tree(base)


def later(evidence: Evidence, home: str, datum: str, target: str) -> bool:
    if predicate := getattr(evidence, 'later_than', None):
        return predicate(home, datum, target)
    level = evidence.level(home, datum)
    return level is not None and index_of(level) > index_of(target)


def check_holds(migration: Migration, readers: Sequence[HomeView], holds: dict[str, Owed],
                record: Callable[[Owed], None] | None = None,
                writers: Sequence[View] | None = None, evidence: Evidence | None = None) -> None:
    """The first matching reason wins. Root data is shared: it cannot be withheld safely.

    With the transaction's writable views, a hold's ``repairs`` are staged as chmods first, so
    ``applies`` judges the original as the release repairs it before opening. The owner-read grant
    of such a repair starts here, on the writable view (Overlay.grant_read): the read-only view
    ``applies`` reads through never starts one (EG2-02). A held home's repairs are undone again.
    Repairs belong to the hold's datum: a home whose datum the evidence shows newer than the
    target gets none (and so no read grant either).
    """
    for i, view in enumerate(readers):
        if view.id in holds:
            continue
        for hold in migration.holds:
            if writers is not None and hold.repairs is not None and not (
                hold.datum is not None and evidence is not None
                and later(evidence, view.id, hold.datum, migration.target)
            ):
                for rel, mode in hold.repairs(view).items():
                    writers[i].chmod(rel, mode)
                    writers[i].grant_read(rel)
            message = hold.applies(view)
            if message is None:
                continue
            reason = f'{hold.id}: {message}'
            if writers is not None and (overlay := writers[i].overlay) is not None:
                overlay.release_home(writers[i].home)
            if view.is_root:
                raise UpgradeError(f'cannot upgrade root: {reason}')
            entry = Owed(f'{migration.source}__{migration.target}', view.id, 'held', reason)
            if record:
                record(entry)
            holds[view.id] = entry
            break


def decision(step: Step, ctx: Context) -> Literal['needed', 'not-needed', 'level', 'held']:
    if ctx.home.id in ctx.held:
        return 'held'
    if step.datum is not None and later(ctx.evidence, ctx.home.id, step.datum, ctx.target):
        return 'level'
    return 'needed' if step.needed(ctx) else 'not-needed'


def execute(installation: Installation, migration: Migration, units: Sequence[tuple[Step, int]],
            reporter: Reporter, evidence: Evidence, journal: Journal, watched: History,
            holds: dict[str, Owed], externals: tuple[ExternalLocation, ...], *, last: bool) -> list[Owed]:
    """Apply and verify in isolation; abandon before intent, roll forward after intent."""
    txn = uuid4().hex
    overlay = Overlay(installation, journal, txn)
    overlay.retained_workspaces.update(Path(op['base']) for op in watched.baseline_ops())
    overlay.carried = carried_inodes(watched.baseline_ops())
    external_stage = ExternalStage(installation, overlay)
    views, readers = (tuple(View(h, overlay.work, overlay, readonly=ro) for h in installation.homes)
                      for ro in (False, True))
    journal.append(txn, 'TXN_BEGIN', dict(source=migration.source, target=migration.target,
                                          version=__version__, homes=[h.id for h in views], last=last))
    owed: list[Owed] = []
    checks = []
    total = len(units)
    failure = PairFailure()

    def context(homes: Sequence[HomeView], n: int) -> Context:
        return Context(homes[n], homes, migration.source, migration.target, evidence,
                       reporter.step_progress, None if homes is readers else owed, held,
                       externals, external_stage, failure)

    def record(entry: Owed) -> None:
        journal.append(txn, 'HELD', {'owed': asdict(entry)})

    try:
        check_holds(migration, readers, holds, record, views, evidence)
        held = frozenset(holds)
        owed.extend(holds.values())
        overlay.withheld = tuple(h.path for h in installation.homes if h.id in held)
        for view in views:
            if view.id in held:
                view.readonly = True
        for i, (step, n) in enumerate(units, 1):
            reporter.step_started(i, total, step.title, views[n].id)
            needed = decision(step, context(readers, n)) == 'needed'
            failure.check()
            if needed:
                ctx = context(views, n)
                step.apply(ctx)
                if step.verify:
                    checks.append((step.verify, ctx))
            failure.check()
            journal.append(txn, 'STEP_DONE', dict(step=step.id, home=views[n].id, skipped=not needed))
            reporter.step_finished(i, total, skipped=not needed)
            failure.check()
        owed.extend(Owed(f'{migration.source}__{migration.target}', home_id, 'directory-kept',
                         f'{rel}: left in place; its {reason} cannot be recreated by rollback, so '
                         'the empty directory the release removes was not removed.')
                    for home_id, rel, reason in overlay.kept)
        owed.extend(notice_entries(migration, readers, evidence, reporter.step_progress, held,
                                   externals, external_stage, failure))
        failure.check()
        for view in (*readers, *views):
            view.close()
        overlay.close(checkpoint=True)
        for check, ctx in checks:
            check(ctx)
            failure.check()
        for view in views:
            view.close()
        overlay.close(checkpoint=True)
        verify(overlay)
        ownership.stage_owners(overlay.ops)
        overlay.seal_modes()
        if any(op.get('seal') for op in overlay.ops):
            modes = {Path(op['path']): change['after'] for op in overlay.ops
                     if (change := op.get('change'))
                     and not (op.get('grant') or op.get('read_grant') or op.get('sync_grant'))}
            for op in overlay.ops:
                if op.get('seal'):
                    expected = sealed_image(overlay, Path(op['path']), modes, StampGrants(journal, txn))
                    if expected is None:
                        raise UpgradeError(f'missing seal target: {op["path"]}')
                    op['sealed_image'] = expected
        overlay.seal_acls()
        for op in overlay.ops:
            if op['kind'] == 'ACL' and (unsupported := acl_unsupported(op)):
                op['acl'] = dict(op['acl'], unsupported=unsupported)
        prior = watched.baseline_ops()
        external_stage.seal(prior)
        _mark_keep_moves(overlay, watched)
        overlay.check_commit_access()
        _check_parent_publication(overlay.ops)
        _check_sealed_history(overlay.ops, watched.written, ContentGrants(journal, txn))
        external_paths = [Path(op['path']) for op in prior if op['kind'] == 'EXTERNAL']
        for op in overlay.ops:
            if op['kind'] == 'EXTERNAL':
                continue
            endpoints = (Path(op['path']), Path(op.get('dst', op['path'])))
            if any(p.is_relative_to(q) or q.is_relative_to(p) for p in external_paths for q in endpoints):
                raise UpgradeError(f'home operation overlaps a retained external: {op["rel"]}')
        bases = {overlay.work, *(Path(op['base']) for op in (*watched.baseline_ops(), *overlay.ops))}
        for op in overlay.ops:
            if op['kind'] in ('DELETE', 'MOVE') and any(b.is_relative_to(op['path']) for b in bases):
                raise UpgradeError(f'path contains a live upgrade workspace: {op["rel"]}')
        journal.append(txn, 'VERIFIED', {})
        reporter.committing(len(overlay.ops))
        intent = _commit_intent(overlay, watched, owed)
        failure.check()
        failure.phase = 'publication'
        for view in (*views, *readers):
            view.retire()
    except BaseException as exc:
        failure.phase = 'ended'
        for view in (*views, *readers):
            view.retire()
        overlay.close()
        try:
            # SQLite may discover a broken page during apply/checkpoint, before verification.
            if isinstance(exc, sqlite3.DatabaseError) and getattr(exc, 'sqlite_errorcode', 0) & 255 in (
                sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB,
            ):
                for stage in overlay.stores:
                    _check_original_integrity(overlay, stage)
        finally:
            cleanup_stage(overlay.work, journal, txn)
            if externals:
                remove_tree(external_stage.base)
            granted = 'read'
            try:
                # Newest kind first: a read grant can lie below a directory given owner search.
                revert_read_grants((p, grant) for p, (_, _, grant) in overlay.read_grants.items())
                granted = 'search'
                revert_search_grants((p, change) for p, (_, change) in overlay.search_grants.items())
            except OSError as error:
                # Without TXN_ROLLED_BACK, recovery restores the grants at the next start.
                exc.add_note(f'owner-{granted} grant not restored yet: {error}')
            else:
                journal.append(txn, 'TXN_ROLLED_BACK', {})
        latched = failure.cause
        if (latched is not None and isinstance(exc, Exception) and exc is not latched
                and exc.__cause__ is not latched):
            # The first cause wins; what the step raised afterwards becomes a note.
            if not isinstance(latched, Exception):
                latched = UpgradeError(reason(latched))
            latched.add_note(reason(exc))
            raise latched from exc
        raise
    journal.append(txn, 'COMMIT_INTENT', intent)
    failed = complete(journal, txn, overlay.ops, set(), watched.written, replay=False,
                      carried=watched.written_inodes(), commits=watched.commits())
    return [*dict.fromkeys(owed), *acl_owed(f'{migration.source}__{migration.target}', overlay.ops, failed)]


def _mark_keep_moves(overlay: Overlay, watched: History) -> None:
    """Decide which MOVEs retain a copy before the access check that must cover that copy."""
    previous = watched.baseline_ops()
    for op in overlay.ops:
        if op['kind'] == 'MOVE':
            op['keep_move'] = origin(Path(op['path']), previous) is not None
            # The kept copy holds bytes, not the inode: undo renames this inode back (DP9d). A kept
            # MOVE's source is an untouched baseline entry, so it is the inode the commit renames.
            if op['keep_move'] and (identity := entry_id(Path(op['path']))) is not None:
                op['identity'] = list(identity)
        if op['kind'] != 'EXTERNAL':
            previous.append(op)


def _check_sealed_history(ops: Sequence[Operation], watched: dict[str, Image | None],
                          grants: ContentGrants) -> None:
    """L-2: an earlier commit's image under a new seal is compared before the intent, not after it."""
    seals = [Path(op['path']) for op in ops if op.get('seal')]
    if not seals:
        return
    changed = [Path(q) for op in ops if op['kind'] not in ('CHMOD', 'EXTERNAL', 'ACL')
               for q in (op['path'], *([op['dst']] if 'dst' in op else ()), *op['parents'])]
    read = grants.reader(watched)
    for name, image in watched.items():
        path = Path(name)
        if (any(path.is_relative_to(p) for p in seals)
                and not any(p.is_relative_to(path) or path.is_relative_to(p) for p in changed)
                and not any(op['kind'] == 'CHMOD' and Path(op['path']).is_relative_to(path) for op in ops)
                and not matches(path, image, unreadable=read)):
            raise UpgradeError(f'previously installed image changed: {path}')


def _commit_intent(overlay: Overlay, watched: History, owed: list[Owed]) -> dict:
    _mark_keep_moves(overlay, watched)
    serialized_owed = [{k: v for k, v in asdict(o).items() if k not in ('identity', 'id') or v is not None}
                       for o in dict.fromkeys(owed)]
    return {'operations': overlay.ops, 'owed': serialized_owed}

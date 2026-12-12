"""Declared external files: local stages and replayable, same-directory publication."""

import errno
import hashlib
import os
import stat
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from hermes_upgrade.engine.api import Migration, ReadOnlyViewError, UpgradeError
from hermes_upgrade.engine.home import Installation, reserved
from hermes_upgrade.engine.staging import Image, Operation, Overlay
from hermes_upgrade.lib.fsx import create_private_file, fsync_dir, private_directory, remove_tree


@dataclass(frozen=True, slots=True)
class ExternalLocation:
    id: str
    description: str
    locations: tuple[str, ...]


def declarations(migration: Migration) -> tuple[ExternalLocation, ...]:
    """Evaluate only this migration's declarations, not the global registry at import time."""
    result = {}
    for external in migration.externals:
        paths = external.locations()
        if external.id in result or not paths or any(not p.is_absolute() for p in paths):
            raise UpgradeError(f'external {external.id}: need a unique id and nonempty absolute locations')
        result[external.id] = ExternalLocation(external.id, external.description, tuple(map(str, paths)))
    return tuple(result.values())


def target(path: Path, installation: Installation) -> Path:
    """Follow links (including dangling ones) but never let this API write a home or workspace."""
    real = path.resolve()
    if any(real.is_relative_to(h.path) or h.path.is_relative_to(real) for h in installation.homes):
        raise UpgradeError(f'external destination overlaps an installation home: {real}')
    if any(map(reserved, (*path.parts, *real.parts))):
        raise UpgradeError(f'external destination overlaps a reserved workspace: {real}')
    return real


def file_info(path: Path) -> os.stat_result | None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        raise UpgradeError(f'external destination is not a regular file: {path}')
    return info


def missing_parents(path: Path) -> Iterator[Path]:
    """Yield the absent directory suffix, deepest first; do not hide permission errors."""
    for parent in path.parents:
        try:
            info = parent.lstat()
        except FileNotFoundError:
            yield parent
            continue
        if not stat.S_ISDIR(info.st_mode) or parent.is_junction():
            raise NotADirectoryError(parent)
        break


def image(data: bytes) -> Image:
    return Image(size=len(data), sha256=hashlib.sha256(data).hexdigest())


def _save(path: Path, data: bytes) -> None:
    private_directory(path.parent)
    create_private_file(path)
    with path.open('wb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    fsync_dir(path.parent)


@dataclass(frozen=True, slots=True)
class Edit:
    stage: Path
    backup: Path
    before: Image | None
    mode: int | None


class ExternalStage:
    """Last staged bytes per physical destination, shared by the read-only and writable views."""

    def __init__(self, installation: Installation, overlay: Overlay):
        self.installation = installation
        self.overlay = overlay
        self.edits: dict[Path, Edit] = {}
        self.base = overlay.work / f'txn-{overlay.txn}'

    def write(self, path: Path, data: bytes) -> None:
        if path not in self.edits:
            info = file_info(path)
            old = path.read_bytes() if info is not None else None
            if old == data:
                return
            slot = Path('external') / str(len(self.edits))
            stage = self.base / 'stage' / slot
            backup = self.base / 'backup' / slot
            _save(stage, data)
            if old is not None:
                _save(backup, old)
            mode = stat.S_IMODE(info.st_mode) if info is not None and os.name != 'nt' else None
            self.edits[path] = Edit(stage, backup, None if old is None else image(old), mode)
        else:
            stage = self.edits[path].stage
            if stage.read_bytes() != data:
                stage.write_bytes(data)

    def seal(self, previous: list[Operation]) -> None:
        overlay = self.overlay
        base = self.base
        planned_parents = set()
        for path, changed in self.edits.items():
            stage = changed.stage
            if any(parent in self.edits for parent in path.parents):
                raise UpgradeError(f'external destination is beneath another external file: {path}')
            for op in (*previous, *overlay.ops):
                endpoints = (Path(op['path']), Path(op.get('dst', op['path'])))
                if op['kind'] != 'EXTERNAL' and any(path.is_relative_to(p) or p.is_relative_to(path)
                                                    for p in endpoints):
                    raise UpgradeError(f'external destination overlaps a home operation: {path}')
            data = stage.read_bytes()
            _canonical(path)
            if _current(path) != changed.before:
                raise UpgradeError(f'external destination changed while staging: {path}')
            after = image(data)
            if changed.before == after:
                remove_tree(changed.backup)
                continue
            slot = str(len(overlay.ops))
            parents = [p for p in missing_parents(path) if p not in planned_parents]
            planned_parents.update(parents)
            op = Operation(
                kind='EXTERNAL', path=str(path), home='external', rel=path.name, base=str(base),
                stage=str(stage), backup=str(changed.backup), parents=list(map(str, parents)), image=after,
                before=changed.before, file_mode=changed.mode,
                temporary=str(path.with_name(f'.hermes-upgrade-{overlay.txn}-{slot}.tmp')),
            )
            overlay.journal.append(overlay.txn, 'STAGED', dict(path=str(path), base=str(base),
                                                              stage=str(stage), kind='external'))
            with stage.open('r+b') as stream:
                os.fsync(stream.fileno())
            overlay.ops.append(op)
        backups = self.base / 'backup' / 'external'
        if backups.is_dir() and not any(backups.iterdir()):
            remove_tree(backups)
            if not any(backups.parent.iterdir()):
                remove_tree(backups.parent)


@dataclass(frozen=True, slots=True)
class DeclaredView:
    declaration: ExternalLocation
    stage: ExternalStage | None
    readonly: bool

    @property
    def id(self) -> str:
        return self.declaration.id

    @property
    def locations(self) -> tuple[str, ...]:
        return self.declaration.locations

    def read_bytes(self, index: int = 0) -> bytes | None:
        path = Path(self.locations[index])
        try:
            if self.stage is not None and (real := path.resolve()) in self.stage.edits:
                return self.stage.edits[real].stage.read_bytes()
            return path.read_bytes() if path.is_file() else None
        except OSError:
            return None

    def write_bytes(self, data: bytes) -> None:
        if self.readonly or self.stage is None:
            raise ReadOnlyViewError(self.id)
        path = target(Path(self.locations[0]), self.stage.installation)
        self.stage.write(path, data)


def _canonical(path: Path) -> None:
    if path.resolve() != path:
        raise UpgradeError(f'external path redirected: {path}')


def _current(path: Path) -> Image | None:
    return image(path.read_bytes()) if file_info(path) is not None else None


def still_written(op: Operation) -> bool:
    """Unknown and non-regular entries are not the file we published."""
    path = Path(op['path'])
    try:
        _canonical(path)
        return _current(path) == op['image']
    except (OSError, UpgradeError):
        return False


def _remove_temp(path: Path) -> None:
    _canonical(path.parent)
    try:
        path.unlink()
    except FileNotFoundError:
        return
    fsync_dir(path.parent)


def _crash(point: str) -> None:
    if os.environ.get('HERMES_UPGRADE_CRASH_EXTERNAL') == point:
        os._exit(70)


def _publish(source: Path, desired: Image, current: Image | None, op: Operation,
             after_temp: Callable[[], None]) -> bool:
    path, temporary = Path(op['path']), Path(op['temporary'])
    _canonical(path)
    private_directory(source.parent, create=False)
    data = source.read_bytes()
    if image(data) != desired:
        raise UpgradeError(f'changed external staging file: {source}')
    _remove_temp(temporary)
    mode = op['file_mode']
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_BINARY', 0)
    _crash('before-temp')
    with os.fdopen(os.open(temporary, flags, 0o666 if mode is None else mode), 'wb') as stream:
        _crash('during-temp')
        stream.write(data)
        stream.flush()
        if mode is not None:
            os.fchmod(stream.fileno(), mode)
        os.fsync(stream.fileno())
    after_temp()
    try:
        _canonical(path)
        unchanged = _current(path) == current
    except (OSError, UpgradeError):
        unchanged = False
    if not unchanged:
        if temporary.parent.resolve() == temporary.parent:
            _remove_temp(temporary)
        return False
    os.replace(temporary, path)  # noqa: PTH105 -- no implicit parent creation on rename
    _crash('renamed')
    fsync_dir(path.parent)
    return True


def forward_external(op: Operation, after_temp: Callable[[], None]) -> None:
    path = Path(op['path'])
    _remove_temp(Path(op['temporary']))
    _canonical(path)
    current = _current(path)
    if current == op['image']:
        # A previous invocation may have renamed but not fsynced the directory yet.
        fsync_dir(path.parent)
        return
    if current != op['before']:
        raise UpgradeError(f'external destination changed before commit: {path}')
    for parent in reversed(op['parents']):
        directory = Path(parent)
        if not directory.parent.is_dir():
            raise UpgradeError(f'external ancestor disappeared during commit: {directory.parent}')
        directory.mkdir(parents=True, exist_ok=True)
        fsync_dir(directory.parent)
    if not _publish(Path(op['stage']), op['image'], current, op, after_temp):
        raise UpgradeError(f'external destination changed during commit: {path}')


def inverse_external(op: Operation, *, baseline: bool) -> bool:
    """Undo a publication; False means baseline rollback deliberately left foreign data alone."""
    path, temporary = Path(op['path']), Path(op['temporary'])
    try:
        _remove_temp(temporary)
        _canonical(path)
        current = _current(path)
    except (OSError, UpgradeError):
        if not baseline:
            raise
        return False
    if current == op['before']:
        if path.parent.is_dir():
            fsync_dir(path.parent)
        return True
    if current != op['image']:
        if baseline:
            return False
        raise UpgradeError(f'external destination changed during interrupted commit: {path}')
    if op['before'] is None:
        path.unlink()
        fsync_dir(path.parent)
    else:
        applied = _publish(Path(op['backup']), op['before'], current, op, lambda: None)
        if not applied and not baseline:
            raise UpgradeError(f'external destination changed during interrupted rollback: {path}')
        return applied
    return True


def remove_external_parents(operations: list[Operation]) -> None:
    """After all files have been restored, remove only real, empty directories, deepest first."""
    paths = {Path(p): op.get('directory_ids', {}).get(p)
             for op in operations if op['kind'] == 'EXTERNAL' for p in op['parents']}
    for directory in sorted(paths, key=lambda p: (-len(p.parts), p)):
        try:
            if directory.resolve() == directory and not directory.is_junction():
                info = directory.lstat()
                identity = [info.st_dev, info.st_ino]
                expected = paths[directory]
                if expected is not None and identity != expected:
                    continue
                directory.rmdir()
                fsync_dir(directory.parent)
        except OSError as exc:
            # A shared directory may have acquired another file or been replaced.
            if exc.errno not in (errno.ENOENT, errno.ENOTDIR, errno.ENOTEMPTY, errno.EEXIST,
                                 errno.EACCES, errno.EPERM):
                raise

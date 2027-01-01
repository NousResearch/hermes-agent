"""Preview or link an explicitly trusted, administrator-curated GGUF library."""

import argparse
import hashlib
import os
import stat
import sys
from collections import defaultdict
from pathlib import Path

from hermes_cli.local_runtime import bootstrap
from hermes_cli.local_runtime.sideload import is_companion_file


def _check(path: Path, owner: int, *, directory: bool) -> None:
    info = path.lstat()
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    if not kind(info.st_mode) or info.st_uid != owner or info.st_mode & 0o022:
        raise ValueError(f"unexpected type, owner or write permissions: {path}")
    if not os.access(path, os.R_OK | (os.X_OK if directory else 0)):
        raise ValueError(f"not readable: {path}")


def _library(root: Path, owner: int) -> list[Path]:
    _check(root, owner, directory=True)
    paths = []
    for folder in (root, root / "assets"):
        if folder != root and not os.path.lexists(folder):
            continue
        _check(folder, owner, directory=True)
        for path in sorted(folder.iterdir()):
            if not path.name.endswith(".gguf") or path.name.startswith("."):
                continue
            _check(path, owner, directory=False)
            paths.append(path)
    primary = [path for path in paths if path.parent == root]
    names = {path.name for path in primary if not is_companion_file(path.name, primary)}
    checked = set()
    for name in names:
        match = bootstrap.SPLIT_PART_RE.search(name)
        if not match:
            continue
        part, count = map(int, match.groups())
        stem = name[:match.start()]
        if not 1 <= part <= count or count > len(names):
            raise ValueError(f"invalid or incomplete split: {name}")
        if (stem, count) not in checked:
            if any(f"{stem}-{i:05d}-of-{count:05d}.gguf" not in names for i in range(1, count + 1)):
                raise ValueError(f"incomplete split: {name}")
            checked.add((stem, count))
    if not names:
        raise ValueError("no complete models found")
    return paths


def _duplicates(paths: list[Path]) -> None:
    by_size = defaultdict(dict)
    for path in paths:
        info = path.stat()
        if stat.S_ISREG(info.st_mode):
            by_size[info.st_size].setdefault((info.st_dev, info.st_ino), path)
    total = 0
    for size, candidates in by_size.items():
        if len(candidates) < 2:
            continue
        seen = {}
        for path in candidates.values():
            with path.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            if digest in seen:
                print(f"Duplicate SHA-256 {digest}: {seen[digest]!r} and {path!r}")
                total += size
            else:
                seen[digest] = path
    print(f"Logical duplicate bytes: {total} (not physical savings)")


def _plan(source: Path, target: Path, owner: int, audit: bool, uid: int) -> list[tuple[Path, Path]]:
    paths = _library(source, owner)
    canonical_source, canonical_target = source.resolve(), target.resolve()
    if (canonical_source == canonical_target or canonical_source in canonical_target.parents
            or canonical_target in canonical_source.parents):
        raise ValueError("source and destination must be separate libraries")
    local = []
    for folder in (target, target / 'assets'):
        if os.path.lexists(folder):
            _check(folder, uid, directory=True)
            if audit:
                local.extend(p for p in folder.iterdir() if p.name.endswith('.gguf') and not p.is_symlink())
    if audit:
        _duplicates(paths + local)
    links = []
    for path in paths:
        dest = target / path.relative_to(source)
        if not os.path.lexists(dest):
            links.append((path, dest))
        elif not dest.exists() or not dest.samefile(path):
            raise ValueError(f"destination conflict: {dest}")
    return links


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('library', type=Path)
    parser.add_argument('--owner-uid', type=int, help='trusted library owner UID (default: current user)')
    parser.add_argument('--apply', action='store_true', help='create missing links after preflight')
    parser.add_argument('--audit', action='store_true', help='hash equal-size candidates; may be slow')
    args = parser.parse_args(argv)
    get_uid = getattr(os, 'getuid', None)
    if os.name != 'posix' or get_uid is None:
        parser.error('this helper requires POSIX file ownership and symbolic links')
    uid = get_uid()
    owner = uid if args.owner_uid is None else args.owner_uid
    try:
        links = _plan(args.library.absolute(), bootstrap.models_dir().absolute(), owner, args.audit, uid)
        for path, dest in links:
            print(f"{dest!r} -> {path!r}")
            if args.apply:
                dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                dest.symlink_to(path)
                if not dest.samefile(path):
                    raise ValueError(f"link verification failed: {dest}")
    except (OSError, ValueError) as exc:
        print(f"Cannot link library: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())

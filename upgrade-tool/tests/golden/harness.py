"""Golden stage helpers. Paths are relative to each home; use ["**"] for the whole tree."""

import json
import lzma
from collections import Counter, defaultdict
from functools import cache
from itertools import islice, zip_longest
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from archives import DATA, unpack
from dump import compare_modes, snapshot
from masks import BACKUP, COLUMNS

from hermes_upgrade import RELEASES


def stage(seed: str, release: str, dest: Path) -> Path:
    """Unpack into an empty or absent directory. Return dest/home, not dest."""
    if release not in RELEASES[RELEASES.index(seed) :]:
        raise ValueError(f"no stage {seed}/{release}")
    return unpack(lzma.decompress((DATA / seed / f"{release}.tar.xz").read_bytes()), dest)


def pairs(target: str) -> list[tuple[str, str, str]]:
    """All (seed, predecessor, target) cases in data order."""
    i = RELEASES.index(target)
    return [(seed, RELEASES[i - 1], target) for seed in RELEASES[:i]]


@cache
def expected(seed: str, release: str) -> dict:
    """Session-cached canonical snapshot. Treat this shared result as read-only."""
    with TemporaryDirectory() as dest:
        return snapshot(stage(seed, release, Path(dest)))


def _relative(path: str) -> str:
    parts = path.split("/", 2)
    if len(parts) > 1 and parts[0] == "profiles":
        return parts[2] if len(parts) == 3 else "."
    return path


def _json(value: dict) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def _select(tree: dict, data: list[str], target: str) -> dict:
    selected = {}
    backups = defaultdict(list)
    for path, entry in tree.items():
        relative = _relative(path)
        if not any(PurePosixPath(relative).full_match(pattern) for pattern in data):
            continue
        # Drop unsupported modes on BOTH sides before sorting backup multisets.
        if not compare_modes():
            entry = {k: v for k, v in entry.items() if k != 'mode'}
        if target in BACKUP.targets and BACKUP.pattern.fullmatch(path):
            backups[path.rsplit(".", 1)[0]].append(entry)
        else:
            selected[path, 0] = entry
    # Sort complete entries per home: equal bytes with a different mode or
    # multiplicity still fail. The ordinal is separate from the real path.
    for prefix, entries in backups.items():
        for i, entry in enumerate(sorted(entries, key=_json), 1):
            selected[prefix + ".<timestamp>", i] = entry
    return selected


def _rows(entry: dict, table: str, store: str, target: str) -> Counter[str]:
    rows = entry["tables"].get(table, {}).get("rows", [])
    masks = [m for m in COLUMNS if m.target == target and store in m.stores and m.table == table]
    result = Counter()
    for row in rows:
        for mask in masks:
            if mask.where is None or mask.where in row.items():
                row = {k: v for k, v in row.items() if k != mask.column}
        # JSON, not dict equality: SQLite integer 1 and real 1.0 differ.
        result[_json(row)] += 1
    return result


def _store_diff(path: str, left: dict, right: dict, target: str) -> list[str]:
    diff = []
    a, b = ({(r["type"], r["name"]): r for r in side["sqlite_master"]} for side in (left, right))
    for key in sorted(a.keys() | b.keys()):
        if a.get(key) != b.get(key):
            table = (a.get(key) or b[key])["tbl_name"]
            diff.append(f"{path}::{table} DDL/catalog: actual {a.get(key)!r}, expected {b.get(key)!r}")
    for table in sorted(left["tables"].keys() | right["tables"].keys()):
        actual, wanted = (_rows(side, table, path, target) for side in (left, right))
        for label, delta in (("actual", actual - wanted), ("expected", wanted - actual)):
            if delta:
                sample = ", ".join(islice(delta.elements(), 3))
                diff.append(f"{path}::{table} only {label} ({delta.total()} rows, first 3 max): {sample}")
    return diff


def _entry_diff(path: str, left: dict, right: dict, target: str) -> list[str]:
    diff = []
    if "tables" in left and "tables" in right:
        diff.extend(_store_diff(path, left, right, target))
    elif left.keys() != right.keys():
        return [f"{path}: actual {sorted(left)}, expected {sorted(right)}"]
    for key in sorted(left.keys() - {"tables", "sqlite_master"}):
        a, b = left[key], right[key]
        if a == b:
            continue
        if key == "text":
            lines = zip_longest(a.splitlines(keepends=True), b.splitlines(keepends=True))
            for i, (x, y) in enumerate(lines, 1):
                if x != y:
                    diff.append(f"{path} line {i}: actual {x!r}, expected {y!r}")
                    break
        else:
            diff.append(f"{path} {key}: actual {a!r}, expected {b!r}")
    return diff


def compare(actual_root: Path, seed: str, to_release: str, *, data: list[str]) -> list[str]:
    """Compare selected home-relative POSIX globs in both homes, actual first."""
    target = to_release if seed != to_release else ""
    left = _select(snapshot(actual_root), data, target)
    right = _select(expected(seed, to_release), data, target)
    diff = []
    for key in sorted(left.keys() | right.keys()):
        path, ordinal = key
        if ordinal:
            path += f" #{ordinal}"
        if key not in left or key not in right:
            diff.append(f"{path}: only {'actual' if key in left else 'expected'}")
        else:
            diff.extend(_entry_diff(path, left[key], right[key], target))
    return diff


def assert_matches(actual_root: Path, seed: str, to_release: str, *, data: list[str]) -> None:
    """Raise with the stage and all selected differences."""
    diff = compare(actual_root, seed, to_release, data=data)
    if diff:
        raise AssertionError(f"{seed}/{to_release}:\n" + "\n".join(diff))

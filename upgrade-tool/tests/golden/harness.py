"""Golden stage helpers. Paths are relative to each home; use ["**"] for the whole tree."""

import json
import lzma
from collections import Counter, defaultdict
from functools import cache
from itertools import islice, zip_longest
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import NamedTuple

from archives import DATA, unpack
from dump import compare_modes, snapshot, stage_snapshot
from masks import AUTH, BACKUP, COLUMNS, INSTALL, OPTIONAL, SKILL

from hermes_upgrade import RELEASES


class Lineage(NamedTuple):
    name: str
    seed: str
    kind: str


class Pair(NamedTuple):
    """A triple for existing pytest parametrizations, with a named kind attribute."""

    lineage: str
    from_release: str
    to_release: str

    @property
    def kind(self) -> str:
        return _records()[self.lineage].kind


@cache
def _records() -> dict[str, Lineage]:
    manifest = json.loads((DATA / "manifest.json").read_bytes())
    return {row["name"]: Lineage(**row) for row in manifest["lineages"]}


def lineages(kind: str | None = None) -> list[Lineage]:
    """All positive lineages, optionally restricted to rich or fresh."""
    return [record for record in _records().values() if kind is None or record.kind == kind]


def _archive(lineage: str, release: str) -> bytes:
    if lineage == "negative-duplicate" and release == "0.21.5":
        return (DATA / lineage / "0.21.5.tar.xz").read_bytes()
    record = _records().get(lineage)
    if not record or release not in RELEASES[RELEASES.index(record.seed) :]:
        raise ValueError(f"no stage {lineage}/{release}")
    return (DATA / lineage / f"{release}.tar.xz").read_bytes()


def stage(lineage: str, release: str, dest: Path) -> Path:
    """Unpack into an empty or absent directory. Return dest/home, not dest."""
    return unpack(lzma.decompress(_archive(lineage, release)), dest)


def pairs(target: str, kind: str | None = None) -> list[Pair]:
    """All (lineage, predecessor, target) cases in data order, rich then fresh."""
    i = RELEASES.index(target)
    return [Pair(r.name, RELEASES[i - 1], target) for r in lineages(kind) if r.seed in RELEASES[:i]]


def witnesses(routine_id: str) -> list[Pair]:
    """Published predecessor evidence only, not inferred cases."""
    coverage = json.loads((DATA / "coverage.json").read_bytes())
    return [Pair(*case) for case in coverage.get(routine_id, [])]


@cache
def expected(lineage: str, release: str) -> dict:
    """Session-cached canonical snapshot. Treat this shared result as read-only."""
    tar = lzma.decompress(_archive(lineage, release))
    with TemporaryDirectory() as dest:
        return stage_snapshot(unpack(tar, Path(dest)), tar)


def _relative(path: str) -> str:
    parts = path.split("/", 2)
    if len(parts) > 1 and parts[0] == "profiles":
        return parts[2] if len(parts) == 3 else "."
    return path


def _json(value: dict) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def _masked_text(path: str, target: str, text: str) -> str:
    for mask in (INSTALL, AUTH, SKILL):
        if target not in mask.targets or path not in (mask.path, "profiles/fixture/" + mask.path):
            continue
        if mask is INSTALL and path != mask.path:
            continue
        if match := mask.pattern.search(text):
            for i in reversed(range(1, mask.pattern.groups + 1)):
                text = text[: match.start(i)] + "<volatile>" + text[match.end(i) :]
    return text


def _select(tree: dict, data: list[str], target: str, omit: set[str] | None = None) -> dict:
    selected = {}
    backups = defaultdict(list)
    for path, entry in tree.items():
        relative = _relative(path)
        if not any(PurePosixPath(relative).full_match(pattern) for pattern in data):
            continue
        # Drop unsupported modes on BOTH sides before sorting backup multisets.
        if not compare_modes():
            entry = {k: v for k, v in entry.items() if k != "mode"}
        if "text" in entry:
            entry = {**entry, "text": _masked_text(path, target, entry["text"])}
        if target in BACKUP.targets and BACKUP.pattern.fullmatch(path):
            backups[path.rsplit(".", 1)[0]].append((path, entry))
        else:
            selected[path, 0] = entry
    for prefix, copies in backups.items():
        # Only the middle save was lost to a timestamp collision. Compare both
        # surviving entries, not just the count, against the replay evidence.
        if omit and prefix in omit and len(copies) == 3:
            copies.sort()
            copies.pop(1)
        entries = [entry for _, entry in copies]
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
    reference = expected(seed, to_release)
    record = _records().get(seed)
    target = to_release if record and record.seed != to_release else ""
    left = _select(snapshot(actual_root), data, target)
    omit = {
        m.prefix
        for m in OPTIONAL
        if m.target == target
        and m.lineage == seed
        and (m.prefix + ".<timestamp>", 2) in left
        and (m.prefix + ".<timestamp>", 3) not in left
    }
    right = _select(reference, data, target, omit)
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

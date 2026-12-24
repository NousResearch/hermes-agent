"""Golden stage helpers. Paths are relative to each home; use ["**"] for the whole tree.

fts="logical" (comparisons of a TARGET, never assert_rest_untouched): for a pass that creates
or rebuilds an FTS5 index. The golden index pages were written by the builder's SQLite, the
actual ones by this host's, and FTS5 page bytes differ between SQLite versions. Each FTS5
table's <name>_data then holds its token postings and <name>_idx FTS5's integrity outcomes,
on both sides; schema text, content, _docsize and _config stay exact. A check that could not
run raises FtsCheckUnavailable instead of being compared, and the golden side must have readable
postings: two failures never make an equality.
"""

import json
import lzma
from collections import defaultdict
from datetime import datetime
from functools import cache
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import NamedTuple

from archives import DATA, unpack
from changes import Difference, Owned, changes
from dump import FtsCheckUnavailable, compare_modes, snapshot, stage_snapshot
from masks import AUTH, BACKUP, INSTALL, OPTIONAL, SKILL, STATE, STATE_GENERATORS, Generated
from masks import COLUMNS as COLUMNS

from hermes_upgrade import RELEASES
from hermes_upgrade.passes import plan

# What a Registry of one pass needs from the catalogue when the pass gives a save-result notice.
CATALOGUE = {"notice_rows": plan.NOTICES, "notice_triggers": plan.NOTICE_TRIGGERS}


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


def pass_pairs(pass_id: str, target: str) -> list[Pair]:
    """Eligible DRIVER pass with a completed call in this incoming lineage's log."""
    evidence = json.loads((DATA / "passes.json").read_bytes())
    names = {name for group in evidence[target] if pass_id in group["passes"] for name in group["lineages"]}
    return [p for p in pairs(target) if p.lineage in names]


def witnesses(routine_id: str) -> list[Pair]:
    """Published predecessor evidence only, not inferred cases."""
    coverage = json.loads((DATA / "coverage.json").read_bytes())
    return [Pair(*case) for case in coverage.get(routine_id, [])]


@cache
def expected(lineage: str, release: str, *, fts: str = "bytes") -> dict:
    """Session-cached snapshot, canonical by default. Treat this shared result as read-only."""
    tar = lzma.decompress(_archive(lineage, release))
    with TemporaryDirectory() as dest:
        try:
            tree = stage_snapshot(unpack(tar, Path(dest)), tar, fts=fts)
        except FtsCheckUnavailable as e:
            raise FtsCheckUnavailable(f"golden {lineage}/{release}: {e}") from e
    _readable_reference(tree, f"golden {lineage}/{release}")
    return tree


def _readable_reference(tree: dict, label: str) -> None:
    """A reference index whose postings cannot be read is no reference: raise, never cache it.

    Its integrity outcome may still be a historical SQLITE_CORRUPT* (an index that disagrees with
    its content); that is then compared like any other value, against readable postings.
    """
    for path, entry in tree.items():
        for table, rows in entry.get("tables", {}).items():
            if rows.get("logical") != "fts5 checks":
                continue
            for row in rows["rows"]:
                if row["check"] == "fts5vocab instance" and row["result"] != "ok":
                    raise FtsCheckUnavailable(
                        f"{label}: {path}::{table}: postings unreadable ({row['result']})"
                    )


def _meta(entry: dict) -> dict:
    rows = entry.get("tables", {}).get("state_meta", {}).get("rows", [])
    return {r["key"]: r["value"] for r in rows}


def generated(lineage: str, release: str) -> list[Generated]:
    """Creation sites evidenced by a seed or absent predecessor field, never carryovers."""
    current = expected(lineage, release)
    record = _records().get(lineage)
    prior = (
        {}
        if not record or record.seed == release
        else expected(lineage, RELEASES[RELEASES.index(release) - 1])
    )
    fields = []
    if "install_id" in current and "install_id" not in prior:
        fields.append(Generated("install_id", "UUID hex"))
    for path in ("auth.json", "profiles/fixture/auth.json"):
        if (path not in prior or release in AUTH.targets) and AUTH.pattern.search(
            current.get(path, {}).get("text", "")
        ):
            fields.append(Generated(path, "RFC3339 UTC within run", pointer="/updated_at"))
    for path in STATE:
        now, old = (_meta(tree.get(path, {})) for tree in (current, prior))
        for k, validator in STATE_GENERATORS.items():
            if k in now and k not in old:
                fields.append(Generated(path, validator, table="state_meta", column="value", key=k))
        if "db_file_generation" in now and "db_file_generation" not in old:
            fields.append(Generated(path, "positive integer", pragma="application_id"))
    return fields


def _validate(
    actual: dict, reference: dict, fields: list[Generated], run: tuple[datetime, datetime] | None
) -> None:
    # Only mutate the disposable actual snapshot. Never relax comparison of
    # siblings, missing rows, file formatting, or even an identical stale clock.
    for f in fields:
        entry = actual.get(f.path, {})
        wanted = reference[f.path]
        invalid = f"<invalid: expected {f.validator}>"
        if f.table:
            for row in entry.get("tables", {}).get(f.table, {}).get("rows", []):
                if row.get("key") == f.key and f.column in row:
                    row[f.column] = _meta(wanted)[f.key] if f.valid(row[f.column], run) else invalid
        elif f.pragma:
            settings = entry.get("pragmas", {})
            if f.pragma in settings:
                value = settings[f.pragma]
                settings[f.pragma] = wanted["pragmas"][f.pragma] if f.valid(value, run) else invalid
        elif "text" in entry:
            mask = AUTH if f.pointer else INSTALL
            text = entry["text"]
            match = mask.pattern.search(text)
            if match:
                value = match[1].strip('"')
                replacement = mask.pattern.search(wanted["text"])[1] if f.valid(value, run) else invalid
                entry["text"] = text[: match.start(1)] + replacement + text[match.end(1) :]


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


def _select(
    tree: dict, data: list[str], target: str, omit: set[str] | None = None, *, created: bool = False
) -> dict:
    selected = {}
    backups = defaultdict(list)
    for path, entry in tree.items():
        relative = _relative(path)
        if not any(PurePosixPath(relative).full_match(pattern) for pattern in data):
            continue
        # Drop unsupported modes on BOTH sides before sorting backup multisets.
        if not compare_modes():
            entry = {k: v for k, v in entry.items() if k != "mode"}
        if "text" in entry and not (created and relative in (AUTH.path, INSTALL.path)):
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


def _entry_diff(path: str, left: dict, right: dict, target: str) -> list[str]:
    """Legacy bounded diagnostics; new callers consume differences instead."""
    diff = []
    rows = defaultdict(list)
    settings = []
    for d in changes(path, left, right, target):
        if d.kind.startswith("row_"):
            for i, label in enumerate(("actual", "expected")):
                if (d.kind == "row_missing" and not i) or (d.kind == "row_extra" and i):
                    continue
                rows[d.table, label].append(_json({**d.key, **{k: v[i] for k, v in d.columns.items()}}))
        elif d.kind == "pragma" and d.object_name == "application_id" and path in STATE:
            settings.append(d.format())
        else:
            diff.append(d.format())
    for (table, label), items in sorted(rows.items()):
        sample = ", ".join(items[:3])
        if table == "state_meta" and label == "actual" and settings:
            sample += "; " + settings.pop()
        diff.append(f"{path}::{table} only {label} ({len(items)} rows, first 3 max): {sample}")
    return diff + settings


def _sides(
    actual_root: Path,
    seed: str,
    to_release: str,
    data: list[str],
    *,
    source: bool = False,
    created: bool = False,
    run: tuple[datetime, datetime] | None = None,
    fts: str = "bytes",
) -> tuple[dict, dict, str]:
    reference = expected(seed, to_release, fts=fts)
    record = _records().get(seed)
    target = to_release if record and record.seed != to_release and not source else ""
    actual = snapshot(actual_root, fts=fts)
    if created:
        _validate(actual, reference, generated(seed, to_release), run)
    # Do not let a replay mask swallow a failed creation validator.
    left = _select(actual, data, target, created=created)
    omit = {
        m.prefix
        for m in OPTIONAL
        if m.target == target
        and m.lineage == seed
        and (m.prefix + ".<timestamp>", 2) in left
        and (m.prefix + ".<timestamp>", 3) not in left
    }
    right = _select(reference, data, target, omit, created=created)
    return left, right, "" if created and target == "0.21.1" else target


def _records_diff(sides: tuple[dict, dict, str], *, expand: bool = False) -> list[Difference]:
    left, right, target = sides
    result = []
    for key in sorted(left.keys() | right.keys()):
        path, i = key
        if i:
            path += f" #{i}"
        result.extend(changes(path, left.get(key), right.get(key), target, expand=expand))
    return result


def differences(
    actual_root: Path, lineage: str, release: str, *, data: list[str], fts: str = "bytes"
) -> list[Difference]:
    """Typed uncapped equivalent of compare, ordered by path, object and row key."""
    return _records_diff(_sides(actual_root, lineage, release, data, fts=fts))


def _assert_partition(sides: tuple[dict, dict, str], owned: list[Owned], index: int, label: str) -> None:
    errors = []
    for diff in _records_diff(sides, expand=True):
        selected = diff.partition(owned)[index]
        if selected:
            errors.append(selected.format())
    if errors:
        raise AssertionError(label + ":\n" + "\n".join(errors))


def assert_owned_matches(
    actual_home: Path,
    lineage: str,
    release: str,
    *,
    owned: list[Owned],
    created: bool = False,
    run: tuple[datetime, datetime] | None = None,
    fts: str = "bytes",
) -> None:
    """Check only selected target cells. Supply the UTC run interval for new clocks."""
    sides = _sides(actual_home, lineage, release, ["**"], created=created, run=run, fts=fts)
    _assert_partition(sides, owned, 0, f"owned {lineage}/{release}")


def assert_rest_untouched(
    actual_home: Path, lineage: str, source_release: str, *, owned: list[Owned]
) -> None:
    """Compare all unowned cells to the source, without replay allowances.

    Always byte-exact, FTS pages included: an index this pass does not own was not rewritten,
    so its pages are the source's own bytes whatever this host's SQLite version is.
    """
    sides = _sides(actual_home, lineage, source_release, ["**"], source=True)
    _assert_partition(sides, owned, 1, f"unowned {lineage}/{source_release}")


def compare(
    actual_root: Path, seed: str, to_release: str, *, data: list[str], fts: str = "bytes"
) -> list[str]:
    """Compare selected home-relative POSIX globs in both homes, actual first."""
    left, right, target = _sides(actual_root, seed, to_release, data, fts=fts)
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


def assert_matches(
    actual_root: Path, seed: str, to_release: str, *, data: list[str], fts: str = "bytes"
) -> None:
    """Raise with the stage and all selected differences."""
    diff = compare(actual_root, seed, to_release, data=data, fts=fts)
    if diff:
        raise AssertionError(f"{seed}/{to_release}:\n" + "\n".join(diff))

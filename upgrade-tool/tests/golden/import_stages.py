"""Rebuild the golden archives from published lineages; no release code required."""

import argparse
import json
import lzma
import re
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from archives import DATA, unpack
from dump import canonical, stage_snapshot


def coverage(lineages: Path, releases: list[str]) -> dict:
    """The YES list alone lacks the predecessor addresses in the report."""
    result = {}
    for row in (lineages / "COVERAGE.md").read_text(encoding="utf-8").splitlines():
        if "|YES|" not in row:
            continue
        _, routine, target, _, evidence = row.split("|", 4)
        name, before = evidence.split()[0].split("/")
        if name not in releases or releases[releases.index(before) + 1] != target:
            raise ValueError(f"unexpected witness: {row}")
        result.setdefault(routine, []).append([name, before, target])
    if set(result) != set(json.loads((lineages / "coverage.json").read_bytes())["yes"]):
        raise ValueError("coverage report disagrees with witness list")
    return result


def original(tree: dict) -> bytes:
    """Project the enriched snapshot back to the research dumper's wire format."""
    projected = {}
    for path, entry in tree.items():
        if "tables" in entry:
            tables = {name: {"count": t["count"], "rows": t["rows"]} for name, t in entry["tables"].items()}
            entry = {"sqlite_master": entry["sqlite_master"], "tables": tables, "mode": entry["mode"]}
        projected[path] = entry
    return canonical(projected)


def refresh() -> None:
    """Re-derive only the snapshot fields; reject any change to the original evidence."""
    path = DATA / "manifest.json"
    manifest = json.loads(path.read_bytes())
    stages = {**manifest["stages"], "negative-duplicate": {"0.21.5": manifest["negative-duplicate"]}}
    for name, items in stages.items():
        for release, info in items.items():
            archive = DATA / name / f"{release}.tar.xz"
            tar = lzma.decompress(archive.read_bytes())
            if sha256(tar).hexdigest() != info["tar_sha256"]:
                raise ValueError(f"changed tar: {archive}")
            with TemporaryDirectory() as dest:
                tree = stage_snapshot(unpack(tar, Path(dest)), tar)
            old = info.setdefault("builder_sha256", info["snapshot_sha256"])
            if sha256(original(tree)).hexdigest() != old:
                raise ValueError(f"changed builder snapshot: {archive}")
            dump = canonical(tree)
            info.update(snapshot_bytes=len(dump), snapshot_sha256=sha256(dump).hexdigest())
    path.write_bytes((json.dumps(manifest, indent=2) + "\n").encode())
    print("Verified and refreshed", sum(map(len, stages.values())), "snapshots")


def convert(source: Path) -> tuple[bytes, dict]:
    tar = (source / "home.tar").read_bytes()
    compressed = lzma.compress(tar, format=lzma.FORMAT_XZ, preset=6)
    if lzma.decompress(compressed) != tar:
        raise ValueError(f"compression mismatch: {source}")
    with TemporaryDirectory() as dest:
        tree = stage_snapshot(unpack(tar, Path(dest)), tar)
    dump = canonical(tree)
    builder = original(tree)
    if builder != (source / "snapshot.json").read_bytes():
        raise ValueError(f"snapshot mismatch: {source}")
    return compressed, {
        "tar_sha256": sha256(tar).hexdigest(),
        "snapshot_sha256": sha256(dump).hexdigest(),
        "tar_bytes": len(tar),
        "snapshot_bytes": len(dump),
        "xz_bytes": len(compressed),
        "builder_sha256": sha256(builder).hexdigest(),
    }


def rebuild(lineages: Path, *, overwrite: bool) -> None:
    summary = (lineages / "SUMMARY.md").read_text(encoding="utf-8")
    header = next(line for line in summary.splitlines() if line.startswith("|Seed "))
    releases = header.split("|")[2:-1]
    if (
        not releases
        or len(set(releases)) != len(releases)
        or not all(re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", r) for r in releases)
    ):
        raise ValueError(f"bad release order: {header}")
    records = [
        {"name": prefix + seed, "seed": seed, "kind": kind}
        for kind, prefix in (("rich", ""), ("fresh", "fresh-"))
        for seed in releases
    ]
    sources = [
        lineages / record["name"] / target
        for record in records
        for target in releases[releases.index(record["seed"]) :]
    ]
    stages = {record["name"]: {} for record in records}
    files = {DATA / "coverage.json": (json.dumps(coverage(lineages, releases), indent=2) + "\n").encode()}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for source, (compressed, info) in zip(sources, pool.map(convert, sources), strict=True):
            name, target = source.parent.name, source.name
            stages[name][target] = info
            files[DATA / name / f"{target}.tar.xz"] = compressed
    manifest = {"releases": releases, "lineages": records, "stages": stages}
    negative = lineages / "negative-duplicate" / "0.21.5" / "0.21.5"
    if negative.exists():
        compressed, info = convert(negative)
        files[DATA / "negative-duplicate" / "0.21.5.tar.xz"] = compressed
        manifest["negative-duplicate"] = {
            "seed": "0.21.5",
            "rejected_by": "0.21.6",
            "error": "InvalidUserConfigError",
            **info,
        }
    files[DATA / "manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    # Validate everything before changing anything, including a conflicting manifest.
    for path, content in files.items():
        if path.exists() and not overwrite and path.read_bytes() != content:
            raise FileExistsError(f"{path} differs; use --overwrite to replace it")
    for path, content in files.items():
        if overwrite or not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
    print(f"Verified {len(sources)} stages; {sum(map(len, files.values()))} bytes including manifest")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lineages", type=Path, nargs="?")
    parser.add_argument("--refresh", action="store_true", help="recompute snapshots from local archives")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.refresh and args.lineages is None:
        refresh()
    elif args.lineages and not args.refresh:
        rebuild(args.lineages, overwrite=args.overwrite)
    else:
        parser.error("specify --refresh or a lineage directory")

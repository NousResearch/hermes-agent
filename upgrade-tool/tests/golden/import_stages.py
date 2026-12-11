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
from dump import canonical, snapshot


def convert(source: Path) -> tuple[bytes, dict]:
    tar = (source / "home.tar").read_bytes()
    compressed = lzma.compress(tar, format=lzma.FORMAT_XZ, preset=6)
    if lzma.decompress(compressed) != tar:
        raise ValueError(f"compression mismatch: {source}")
    with TemporaryDirectory() as dest:
        dump = canonical(snapshot(unpack(tar, Path(dest))))
    if dump != (source / "snapshot.json").read_bytes():
        raise ValueError(f"snapshot mismatch: {source}")
    return compressed, {
        "tar_sha256": sha256(tar).hexdigest(),
        "snapshot_sha256": sha256(dump).hexdigest(),
        "tar_bytes": len(tar),
        "snapshot_bytes": len(dump),
        "xz_bytes": len(compressed),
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
    sources = [lineages / seed / target for i, seed in enumerate(releases) for target in releases[i:]]
    stages = {seed: {} for seed in releases}
    files = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for source, (compressed, info) in zip(sources, pool.map(convert, sources), strict=True):
            seed, target = source.parent.name, source.name
            stages[seed][target] = info
            files[DATA / seed / f"{target}.tar.xz"] = compressed
    manifest = {"releases": releases, "stages": stages}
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
    parser.add_argument("lineages", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    rebuild(args.lineages, overwrite=args.overwrite)

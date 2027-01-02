#!/usr/bin/env python3
"""Pack the built dashboard and TUI for a release download.

The archive holds ``hermes_cli/web_dist`` and ``ui-tui/dist``, including each
compiler receipt. Install and update unpack it only when the receipt matches
the checked-out sources.
"""

from __future__ import annotations

import argparse
import hashlib
import tarfile
from pathlib import Path

PRODUCTS = (Path("hermes_cli") / "web_dist", Path("ui-tui") / "dist")


def pack_frontend(root: Path, archive: Path) -> Path:
    root = root.resolve()
    archive = archive.resolve()
    missing = [path.as_posix() for path in PRODUCTS if not (root / path / "hermes-build.json").is_file()]
    if missing:
        raise SystemExit("missing build receipt: " + ", ".join(missing))
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "w:gz") as tar:
        for relative in PRODUCTS:
            tar.add(root / relative, arcname=relative.as_posix())
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    checksum = archive.with_name(archive.name + ".sha256")
    checksum.write_text(f"{digest}  {archive.name}\n", encoding="utf-8")
    return archive


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    packed = pack_frontend(args.source, args.out)
    print(packed)


if __name__ == "__main__":
    main()

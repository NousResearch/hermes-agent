"""Build the dashboard and TUI, then attach them to a draft GitHub release.

Stable and canary publication call this while the release is still a draft.
Immutable releases cannot take the files after they go public. The asset name
uses the tag users install (``vX.Y.Z`` or the canary tag), not the temporary
release-candidate tag.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from hermes_cli.prebuilt_frontend import frontend_asset_name

_pack_spec = importlib.util.spec_from_file_location("pack_frontend", ROOT / "scripts" / "pack_frontend.py")
_pack = importlib.util.module_from_spec(_pack_spec)
_pack_spec.loader.exec_module(_pack)
pack_frontend = _pack.pack_frontend


def _run(command: list[str], *, env: dict[str, str] | None = None) -> None:
    subprocess.run(command, cwd=ROOT, env=env, check=True, timeout=1800)


def build_products() -> None:
    node = os.environ.get("HERMES_NODE") or "node"
    _run([node, "scripts/build/node-deps.mjs", "--source", str(ROOT),
          "--workspace", "ui-tui", "--workspace", "web"])
    _run([node, "scripts/build/tui.mjs", "--source", str(ROOT), "--out", str(ROOT / "ui-tui")])
    _run([node, "scripts/build/web.mjs", "--source", str(ROOT), "--icons", str(ROOT),
          "--out", str(ROOT / "hermes_cli" / "web_dist")])


def upload(release_tag: str, asset_tag: str, archive: Path) -> None:
    repository = os.environ["GITHUB_REPOSITORY"]
    checksum = archive.with_name(archive.name + ".sha256")
    _run(["gh", "release", "upload", release_tag, str(archive), str(checksum),
          "--repo", repository, "--clobber"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-tag", required=True, help="Draft release tag currently on GitHub")
    parser.add_argument("--asset-tag", required=True, help="Tag installers check out")
    parser.add_argument("--skip-build", action="store_true")
    args = parser.parse_args()
    if not args.skip_build:
        build_products()
    archive = ROOT / "dist-frontend" / frontend_asset_name(args.asset_tag)
    pack_frontend(ROOT, archive)
    upload(args.release_tag, args.asset_tag, archive)
    print(f"uploaded {archive.name} to {args.release_tag}")


if __name__ == "__main__":
    main()

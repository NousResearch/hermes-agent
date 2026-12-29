"""Stage and publish Hermes Light's canary packages.

A canary's archive keys every file by its name alone, and full Desktop writes the same feed and
metadata names there, so Light stages its own as ``light-<name>``. Publication then moves each
platform's Light feed separately: a platform whose build, smoke or publication failed stays on its
previous Light, and full Desktop's feeds are never touched.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import traceback
import xml.etree.ElementTree as ET

from hermes_cli.update_channel import artifact_version, is_canary_tag, release_version
from scripts.bundles import release_artifacts
from scripts.releases import channel_page, darwin, handoff, linux, r2, stable
from scripts.releases.channels import R2ChannelStore

PREFIX = "light-"
WINDOWS_FEED = "releases/win32/light/canary/canary.appinstaller"
FEEDS: dict[str, tuple[str, ...]] = {
    "macos": ("releases/darwin/light/canary/canary-mac.yml",),
    "windows": (WINDOWS_FEED,),
    "linux": ("releases/linux/light/canary/canary-linux.yml", "releases/linux/light/canary/canary-linux-arm64.yml"),
}
# What the canary page offers per platform: the architectures of each download and the packages that
# measure it, by the end of their names. Windows offers only its App Installer feed: the smokes run
# the universal bundle that installs, and each architecture's .msix is what a computer downloads.
DOWNLOADS: dict[str, tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...]] = {
    "macos": (("mac", ("arm64",), ("mac-arm64.dmg",)),),
    "windows": (("win", ("x64", "arm64"), ("win-x64.msix", "win-arm64.msix")),),
    "linux": (("linux", ("x64",), ("linux-x86_64.AppImage",)), ("linux", ("arm64",), ("linux-arm64.AppImage",))),
}


@dataclass(frozen=True)
class Target:
    """What one build leg stages: ``packages`` under their own names, ``sidecars`` prefixed."""

    packages: tuple[str, ...]
    sidecars: tuple[str, ...] = ()


TARGETS: dict[str, Target] = {
    "darwin-arm64": Target(("HermesLight-*-mac-arm64.dmg", "HermesLight-*-mac-arm64.zip", "HermesLight-*.blockmap"),
                           ("arm64-canary-mac.yml", "metadata-macos-arm64.json")),
    "win32-x64": Target(("HermesLight-*-win-x64.msix",), ("metadata-windows-x64.json",)),
    "win32-arm64": Target(("HermesLight-*-win-arm64.msix",), ("metadata-windows-arm64.json",)),
    "windows-universal": Target(("HermesLight-*-win.msixbundle",)),
    "linux-x64": Target(("HermesLight-*-linux-x86_64.AppImage",), ("canary-linux.yml",)),
    "linux-arm64": Target(("HermesLight-*-linux-arm64.AppImage",), ("canary-linux-arm64.yml",)),
}


@dataclass(frozen=True)
class Claim:
    """The admitted canary: its tag, the archive its files are staged under, and its commit."""

    tag: str
    archive: str
    commit: str
    public_base: str


def _require_canary(tag: str) -> None:
    if not is_canary_tag(tag):
        raise ValueError(f"Hermes Light publishes only to canary, not {tag!r}")


def stage(claim: Claim, target: str, root: Path) -> dict:
    """Stage one leg's Light files into the canary's archive under the ``light-<target>`` receipt."""
    _require_canary(claim.tag)
    spec = TARGETS[target]
    for name in spec.sidecars:
        shutil.copyfile(root / name, root / f"{PREFIX}{name}")
    # One red platform makes a retry rebuild them all, so the others are already staged.
    return handoff.stage(claim.archive, claim.commit, f"{PREFIX}{target}", root,
                         [*spec.packages, *(f"{PREFIX}{name}" for name in spec.sidecars)], keep_staged=True)


def _fetch(claim: Claim, target: str, root: Path, includes: list[str]) -> list[Path]:
    """Download one leg's receipt-bound files matching ``includes``; returns their local paths."""
    [receipt] = handoff.fetch(claim.archive, claim.commit, [f"{PREFIX}{target}"], root, includes)
    return [root / row["path"] for row in receipt["files"] if (root / row["path"]).is_file()]


def _sidecar(claim: Claim, target: str, name: str, root: Path) -> str:
    [file] = _fetch(claim, target, root / target, [f"{PREFIX}{name}"])
    return file.read_text(encoding="utf-8-sig")


def _publish_macos(claim: Claim, root: Path) -> None:
    legs = root / "legs"
    legs.mkdir()
    [feed_name, _metadata] = TARGETS["darwin-arm64"].sidecars
    (legs / feed_name).write_text(_sidecar(claim, "darwin-arm64", feed_name, root), encoding="utf-8")
    darwin.finalize(tag=claim.tag, dir=str(legs), variant="light", archive=claim.archive)


def _live_windows_version() -> str | None:
    live = R2ChannelStore(*r2.credentials()).get(WINDOWS_FEED)
    return ET.fromstring(live[0]).get("Version", "") if live else None  # noqa: S314 -- our own published feed, read with bucket credentials


def _refuse_older_windows(version: str) -> None:
    """App Installer offers whatever its feed names, so the feed itself must never move back."""
    current = _live_windows_version()
    if current is not None and _quad(version) < _quad(current):
        raise ValueError(f"Refusing to move the Light Windows feed backward from {current} to {version}")


def _quad(version: str) -> tuple[int, ...]:
    parts = tuple(int(part) for part in version.split("."))
    if len(parts) != 4:
        raise ValueError(f"Not a Windows package version: {version!r}")
    return parts


def _publish_windows(claim: Claim, root: Path) -> None:
    rows = [json.loads(_sidecar(claim, f"win32-{arch}", f"metadata-windows-{arch}.json", root)) for arch in ("x64", "arm64")]
    [bundle] = _fetch(claim, "windows-universal", root, ["HermesLight-*-win.msixbundle"])
    release_artifacts.validate_windows_bundle(bundle, rows)
    package = rows[0]
    if package["version"] != stable.canary_windows_version(claim.tag):
        raise ValueError(f"Light Windows packages are {package['version']}, not this canary's version")
    _refuse_older_windows(package["version"])
    release_artifacts.publish_canary_appinstaller(
        root, tag=claim.tag, variant="light", bundle=bundle, identity=package["identity"],
        publisher=package["publisher"], version=package["version"], public_base=claim.public_base)


def _publish_linux(claim: Claim, root: Path) -> None:
    feeds: dict[str, str] = {arch: _sidecar(claim, f"linux-{arch}", TARGETS[f"linux-{arch}"].sidecars[0], root) for arch in linux.ARCHES}
    plans = linux.plan_linux_feeds(feeds, claim.tag, archive=claim.archive, light=True)
    linux.write_feeds(plans, *r2.credentials())


PUBLISHERS: dict[str, Callable[[Claim, Path], None]] = {
    "macos": _publish_macos,
    "windows": _publish_windows,
    "linux": _publish_linux,
}


def _serves(claim: Claim, platform: str) -> bool:
    """Whether the platform's live Light feeds offer this canary, whichever run moved them."""
    if platform == "windows":
        return _live_windows_version() == stable.canary_windows_version(claim.tag)
    store = R2ChannelStore(*r2.credentials())
    live = [store.get(key) for key in FEEDS[platform]]
    return all(feed and f"releases/tag/{claim.archive}/" in feed[0].decode("utf-8-sig") for feed in live)


def _page_packages(claim: Claim, platform: str, version: str) -> list[channel_page.Package]:
    creds, base, bucket = r2.credentials()
    packages = []
    for system, arches, suffixes in DOWNLOADS[platform]:
        keys = [r2.staging_key_for(claim.archive, f"HermesLight-{artifact_version(version)}-{suffix}") for suffix in suffixes]
        heads = [r2.head_object(creds, base, bucket, key, r2.amz_timestamp()) for key in keys]
        if platform != "windows" and None in heads:
            continue  # these keys are the downloads themselves
        sizes = [int(head.header("content-length") or 0) if head else 0 for head in heads]
        packages.append(channel_page.Package(
            "light", system, arches, WINDOWS_FEED if platform == "windows" else keys[0], tuple(sizes) if all(sizes) else ()))
    return packages


def _list_downloads(claim: Claim, html: str) -> str | None:
    """The canary page offering Light on every platform this canary is live on.

    A retry renders the page again without Light. What an earlier run published must not depend on
    this run publishing it again, so only the live feeds and the canary's own tag decide."""
    version = release_version(claim.tag)
    live = [platform for platform in PUBLISHERS if _serves(claim, platform)]
    if not live or not version:
        return html
    packages = tuple(package for platform in live for package in _page_packages(claim, platform, version))
    return channel_page.with_light(html, tag=claim.tag, packages=packages)


def publish(claim: Claim, ready: Mapping[str, bool]) -> dict:
    """Move the Light feed of every ready platform, then list this canary's live ones on its page."""
    _require_canary(claim.tag)
    published: list[str] = []
    failed: list[str] = []
    for platform, publisher in PUBLISHERS.items():
        if not ready.get(platform):
            continue
        try:
            with tempfile.TemporaryDirectory() as directory:
                publisher(claim, Path(directory))
            published.append(platform)
        except Exception as err:  # health: allow BLE001 -- one platform's failure must not hold back the others; main() still exits 1
            print(f"::error::Hermes Light for {platform} was not published: {err}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            failed.append(platform)
    creds, base, bucket = r2.credentials()
    page = linux.refresh_canary_downloads_page(
        creds=creds, base=base, bucket=bucket, tag=claim.tag, rows="Hermes Light",
        insert=lambda html: _list_downloads(claim, html))
    return {"published": sorted(published), "failed": failed,
            "held": sorted(set(PUBLISHERS) - set(published) - set(failed)), "canary_page": page}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=os.environ.get("RELEASE_TAG"))
    parser.add_argument("--archive", default=os.environ.get("RELEASE_ARCHIVE_TAG"))
    parser.add_argument("--commit", default=os.environ.get("RELEASE_COMMIT"))
    parser.add_argument("--public-base", default=os.environ.get("CLOUDFLARE_R2_PUBLIC_URL"))
    commands = parser.add_subparsers(dest="command", required=True)
    staging = commands.add_parser("stage", help="Stage one build leg's Light files")
    staging.add_argument("--target", choices=sorted(TARGETS), required=True)
    staging.add_argument("--root", type=Path, required=True)
    publishing = commands.add_parser("publish", help="Move the Light feeds of every ready platform")
    publishing.add_argument("--ready", nargs="*", choices=sorted(PUBLISHERS), default=[],
                            help="Platforms whose Light builds all staged and passed their install smoke; none only refreshes the page")
    args = parser.parse_args(argv)
    if not (args.tag and args.commit and args.public_base):
        parser.error("--tag, --commit and --public-base are required")
    claim = Claim(tag=args.tag, archive=args.archive or args.tag, commit=args.commit,
                  public_base=args.public_base.rstrip("/"))
    if args.command == "stage":
        stage(claim, args.target, args.root)
        return 0
    result = publish(claim, dict.fromkeys(args.ready, True))
    print(json.dumps(result, sort_keys=True))
    return 1 if result["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

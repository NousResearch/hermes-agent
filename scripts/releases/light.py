"""Stage and publish Hermes Light's packages.

A claim's archive keys every file by its name alone, and full Desktop writes the same feed and
metadata names there, so Light stages its own as ``light-<name>``. Publication then moves each
platform's Light feed separately: a platform whose build, smoke or publication failed stays on its
previous Light, and full Desktop's feeds are never touched.

A canary publishes from its own run (``publish``). A stable release publishes from the sequencer once
it is public (``publish_stable``). A commit build stages its packages and publishes nothing.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import traceback
import xml.etree.ElementTree as ET

from hermes_cli.update_channel import artifact_version, is_canary_tag, is_commit_tag, release_version
from scripts.bundles import release_artifacts
from scripts.releases import channel_page, darwin, handoff, linux, local_agent, r2, stable
from scripts.releases.channels import R2ChannelStore

PREFIX = "light-"
# What a downloads page offers per platform: the architectures of each download and the packages that
# measure it, by the end of their names. Windows offers only its App Installer feed: the smokes run
# the universal bundle that installs, and each architecture's .msix is what a computer downloads.
DOWNLOADS: dict[str, tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...]] = {
    "macos": (("mac", ("arm64",), ("mac-arm64.dmg",)),),
    "windows": (("win", ("x64", "arm64"), ("win-x64.msix", "win-arm64.msix")),),
    "linux": (("linux", ("x64",), ("linux-x86_64.AppImage",)), ("linux", ("arm64",), ("linux-arm64.AppImage",))),
}


@dataclass(frozen=True)
class Target:
    """What one build leg stages: ``packages`` under their own names, the ``feed`` its channel names
    and ``metadata`` prefixed."""

    packages: tuple[str, ...]
    feed: str = ""
    metadata: str = ""

    def sidecars(self, tag: str) -> list[str]:
        """A commit build updates nothing, so it has no feed to stage."""
        feed = "" if is_commit_tag(tag) or not self.feed else self.feed.format(channel=r2.channel_for_tag(tag))
        return [name for name in (feed, self.metadata) if name]


TARGETS: dict[str, Target] = {
    "darwin-arm64": Target(("HermesLight-*-mac-arm64.dmg", "HermesLight-*-mac-arm64.zip", "HermesLight-*-mac-arm64.*.blockmap"),
                           feed="arm64-{channel}-mac.yml", metadata="metadata-macos-arm64.json"),
    "win32-x64": Target(("HermesLight-*-win-x64.msix",), metadata="metadata-windows-x64.json"),
    "win32-arm64": Target(("HermesLight-*-win-arm64.msix",), metadata="metadata-windows-arm64.json"),
    "windows-universal": Target(("HermesLight-*-win.msixbundle",)),
    "linux-x64": Target(("HermesLight-*-linux-x86_64.AppImage",), feed="{channel}-linux.yml"),
    "linux-arm64": Target(("HermesLight-*-linux-arm64.AppImage",), feed="{channel}-linux-arm64.yml"),
}


@dataclass(frozen=True)
class Claim:
    """The admitted claim: its payload tag, the archive its files are staged under, its commit, and
    the claim time a stable release's Windows version comes from."""

    tag: str
    archive: str
    commit: str
    public_base: str
    epoch: int | None = None

    @property
    def channel(self) -> str:
        return r2.channel_for_tag(self.tag)

    @property
    def windows_version(self) -> str:
        return stable.release_windows_version(self.tag, self.epoch)


def windows_feed(channel: str) -> str:
    return f"releases/win32/light/{channel}/{channel}.appinstaller"


def feeds(channel: str) -> dict[str, tuple[str, ...]]:
    """Every feed an installed Light of ``channel`` reads, per platform."""
    return {
        "macos": (f"releases/darwin/light/{channel}/{channel}-mac.yml",),
        "windows": (windows_feed(channel),),
        "linux": tuple(linux.linux_feed_spec(channel, arch, light=True)["key"] for arch in linux.ARCHES),
    }


def stage(claim: Claim, target: str, root: Path) -> dict:
    """Stage one leg's Light files into the claim's archive under the ``light-<target>`` receipt."""
    spec = TARGETS[target]
    sidecars = spec.sidecars(claim.tag)
    for name in sidecars:
        shutil.copyfile(root / name, root / f"{PREFIX}{name}")
    # One red platform makes a retry rebuild them all, so the others are already staged.
    return handoff.stage(claim.archive, claim.commit, f"{PREFIX}{target}", root,
                         [*spec.packages, *(f"{PREFIX}{name}" for name in sidecars)], keep_staged=True)


def check(target: str, root: Path) -> None:
    """Refuse a commit claim's artifact unless it is exactly this target's packages: the leg that made
    it ran unreviewed code, which could add a sidecar the recorder would trust."""
    patterns = TARGETS[target].packages
    found = sorted(root.rglob("*"))
    names = {path.name for path in found}
    wrong = [path.name for path in found
             if path.is_symlink() or not path.is_file() or path.parent != root or path.name.startswith(".")
             or not any(fnmatchcase(path.name, pattern) for pattern in patterns)
             or path.suffix == ".blockmap" and path.name.removesuffix(".blockmap") not in names - {path.name}]
    wrong += [pattern for pattern in patterns
              if not pattern.endswith(".blockmap") and sum(fnmatchcase(name, pattern) for name in names) != 1]
    if wrong:
        raise ValueError(f"Unexpected commit-claim artifact entries for {target}: {', '.join(wrong)}")


def _fetch(claim: Claim, target: str, root: Path, includes: list[str]) -> list[Path]:
    """Download one leg's receipt-bound files matching ``includes``; returns their local paths."""
    [receipt] = handoff.fetch(claim.archive, claim.commit, [f"{PREFIX}{target}"], root, includes)
    return [root / row["path"] for row in receipt["files"] if (root / row["path"]).is_file()]


def _sidecar(claim: Claim, target: str, name: str, root: Path) -> str:
    [file] = _fetch(claim, target, root / target, [f"{PREFIX}{name}"])
    return file.read_text(encoding="utf-8-sig")


def _publish_macos(claim: Claim, root: Path) -> None:
    dmg = None
    if claim.channel == "stable":
        # Checked before the feed moves, like full Desktop's (release_artifacts.StableDownloads).
        receipt = handoff.read_receipt(claim.archive, claim.commit, f"{PREFIX}darwin-arm64")
        [row] = [file for file in receipt["files"] if file["path"].endswith("-mac-arm64.dmg")]
        dmg = release_artifacts.StableDmg.prepare(
            tag=claim.tag, public_base=claim.public_base, source_key=r2.staging_key_for(claim.archive, row["path"]),
            size=row["size"], sha256=row["sha256"], light=True)
    legs = root / "legs"
    legs.mkdir()
    [feed_name, _metadata] = TARGETS["darwin-arm64"].sidecars(claim.tag)
    (legs / feed_name).write_text(_sidecar(claim, "darwin-arm64", feed_name, root), encoding="utf-8")
    darwin.finalize(tag=claim.tag, dir=str(legs), variant="light", archive=claim.archive)
    if dmg is not None:
        dmg.publish()


def _live_windows_version(channel: str) -> str | None:
    live = R2ChannelStore(*r2.credentials()).get(windows_feed(channel))
    return ET.fromstring(live[0]).get("Version", "") if live else None  # noqa: S314 -- our own published feed, read with bucket credentials


def _refuse_older_windows(channel: str, version: str) -> None:
    """App Installer offers whatever its feed names, so the feed itself must never move back."""
    current = _live_windows_version(channel)
    if current is not None and _quad(version) < _quad(current):
        raise ValueError(f"Refusing to move the Light Windows feed backward from {current} to {version}")


def _quad(version: str) -> tuple[int, ...]:
    parts = tuple(int(part) for part in version.split("."))
    if len(parts) != 4:
        raise ValueError(f"Not a Windows package version: {version!r}")
    return parts


def _publish_windows(claim: Claim, root: Path) -> None:
    rows = [json.loads(_sidecar(claim, f"win32-{arch}", f"metadata-windows-{arch}.json", root)) for arch in ("x64", "arm64")]
    package = rows[0]
    if package["version"] != claim.windows_version:
        raise ValueError(f"Light Windows packages are {package['version']}, not {claim.windows_version}")
    _refuse_older_windows(claim.channel, package["version"])
    [bundle] = _fetch(claim, "windows-universal", root, ["HermesLight-*-win.msixbundle"])
    release_artifacts.validate_windows_bundle(bundle, rows)
    if claim.channel == "stable":
        _write_stable_windows_feed(claim, root, bundle.name, package)
        return
    release_artifacts.publish_canary_appinstaller(
        root, tag=claim.tag, variant="light", bundle=bundle, identity=package["identity"],
        publisher=package["publisher"], version=package["version"], public_base=claim.public_base)


def _write_stable_windows_feed(claim: Claim, root: Path, bundle: str, package: Mapping[str, str]) -> None:
    """Point the stable feed at the bundle in this release's archive, which is never pruned."""
    descriptor = root / "stable.appinstaller"
    release_artifacts.write_embedded_appinstaller(
        descriptor, tag=claim.tag, archive=claim.archive, bundle=bundle, identity=package["identity"],
        publisher=package["publisher"], version=package["version"], public_base=claim.public_base, light=True)
    key, body = windows_feed("stable"), descriptor.read_bytes()
    creds, base, bucket = r2.credentials()
    live = R2ChannelStore(creds, base, bucket).get(key)
    if live is None or live[0] != body:
        r2.put_object(creds, base, bucket, key, body, r2.amz_timestamp(), r2.content_type_for(key),
                      {"If-Match": live[1]} if live else {"If-None-Match": "*"})
    release_artifacts._verify_public_bytes(claim.public_base, key, body)


def _publish_linux(claim: Claim, root: Path) -> None:
    if claim.channel == "stable":
        # Linux never gates a stable release, so only the smoke receipt its run left admits its feeds.
        result = linux.publish_stable_record(
            {"state": "published", "lanes": ("light",), "tag": claim.tag, "claim_tag": claim.archive, "commit": claim.commit},
            light=True)
        if not result["published"]:
            raise ValueError("; ".join(result["reasons"]))
        return
    staged: dict[str, str] = {arch: _sidecar(claim, f"linux-{arch}", TARGETS[f"linux-{arch}"].sidecars(claim.tag)[0], root) for arch in linux.ARCHES}
    plans = linux.plan_linux_feeds(staged, claim.tag, archive=claim.archive, light=True)
    linux.write_feeds(plans, *r2.credentials())


PUBLISHERS: dict[str, Callable[[Claim, Path], None]] = {
    "macos": _publish_macos,
    "windows": _publish_windows,
    "linux": _publish_linux,
}


def _serves(claim: Claim, platform: str) -> bool:
    """Whether the platform's live Light feeds offer this release, whichever run moved them."""
    if platform == "windows":
        return _live_windows_version(claim.channel) == claim.windows_version
    store = R2ChannelStore(*r2.credentials())
    live = [store.get(key) for key in feeds(claim.channel)[platform]]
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
            "light", system, arches, windows_feed(claim.channel) if platform == "windows" else keys[0], tuple(sizes) if all(sizes) else ()))
    return packages


def _list_downloads(claim: Claim, html: str) -> str | None:
    """The channel's page offering Light on every platform this release is live on.

    A retry renders the page again without Light. What an earlier run published must not depend on
    this run publishing it again, so only the live feeds and the release's own tag decide."""
    version = release_version(claim.tag)
    live = [platform for platform in PUBLISHERS if _serves(claim, platform)]
    if not live or not version:
        return html
    packages = tuple(package for platform in live for package in _page_packages(claim, platform, version))
    return channel_page.with_light(html, tag=claim.tag, packages=packages)


def publish(claim: Claim, ready: Mapping[str, bool]) -> dict:
    """Move the Light feed of every ready platform, then list this release's live ones on its page."""
    channel = claim.channel  # refuses a commit build before anything is read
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
            level = "error" if gates(platform, channel) else "warning"
            print(f"::{level}::Hermes Light for {platform} was not published: {err}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            failed.append(platform)
    creds, base, bucket = r2.credentials()
    page = linux.refresh_downloads_page(
        creds=creds, base=base, bucket=bucket, tag=claim.tag, rows="Hermes Light",
        insert=lambda html: _list_downloads(claim, html))
    return {"published": sorted(published), "failed": failed,
            "held": sorted(set(PUBLISHERS) - set(published) - set(failed)), "page": page}


def gates(platform: str, channel: str) -> bool:
    """Whether a failed publication of ``platform`` is an error: on stable, Linux is best effort."""
    return channel == "canary" or platform != "linux"


def _stable_agents(claim: Claim) -> tuple[str, ...]:
    """The agents whose full Desktop passed its smoke: a red Linux one never holds the release back."""
    try:
        linux_passed = linux.read_evidence(claim.tag, claim.commit, archive=claim.archive) is not None
    except (OSError, ValueError, r2.R2RequestError) as error:
        print(f"::warning::no Linux agent for {claim.tag}: {error}", file=sys.stderr)
        linux_passed = False
    return local_agent.TARGETS if linux_passed else local_agent.GATED_TARGETS


def publish_stable(record: Mapping, public_base: str) -> dict:
    """Publish a stable release's Light and the agents it downloads, once the release is public.

    Its run could not turn green with a red macOS or Windows Light, so a public release that has the
    ``light`` lane is ready on both. A rerun writes nothing, and no feed moves backward."""
    if record.get("state") != "published" or "light" not in record.get("lanes", ()):
        return {"published": [], "failed": [], "held": sorted(PUBLISHERS), "page": None, "agents": []}
    claim = Claim(tag=record["tag"], archive=record["claim_tag"], commit=record["commit"],
                  public_base=public_base.rstrip("/"), epoch=record["claim_epoch"])
    agents = local_agent.publish(claim.tag, claim.archive, claim.commit, _stable_agents(claim))
    return {**publish(claim, dict.fromkeys(PUBLISHERS, True)), "agents": agents}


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
    checking = commands.add_parser("check", help="Refuse anything but one commit-claim leg's Light packages")
    checking.add_argument("--target", choices=sorted(TARGETS), required=True)
    checking.add_argument("--root", type=Path, required=True)
    publishing = commands.add_parser("publish", help="Move the Light feeds of every ready platform")
    publishing.add_argument("--ready", nargs="*", choices=sorted(PUBLISHERS), default=[],
                            help="Platforms whose Light builds all staged and passed their install smoke; none only refreshes the page")
    args = parser.parse_args(argv)
    if not (args.tag and args.commit and args.public_base):
        parser.error("--tag, --commit and --public-base are required")
    claim = Claim(tag=args.tag, archive=args.archive or args.tag, commit=args.commit,
                  public_base=args.public_base.rstrip("/"))
    if args.command == "check":
        check(args.target, args.root)
        return 0
    if args.command == "stage":
        stage(claim, args.target, args.root)
        return 0
    if not is_canary_tag(claim.tag):
        parser.error("only a canary publishes here; the sequencer publishes stable Light once its release is public")
    # publish-canary ran first, so full Desktop passed on these. Linux agents follow its own feeds (linux.py).
    agents = local_agent.publish(claim.tag, claim.archive, claim.commit, local_agent.GATED_TARGETS)
    result = {**publish(claim, dict.fromkeys(args.ready, True)), "agents": agents}
    print(json.dumps(result, sort_keys=True))
    return 1 if result["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

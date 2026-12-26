"""Validate and conditionally publish macOS update feeds."""
from __future__ import annotations

import re
from typing import Any, Callable

from . import r2 as r2_module
from .semver import compare, is_release_version
from hermes_cli.update_channel import canary_timestamp, is_canary_tag, published_canary_timestamp

ARCHES = ("arm64",)  # Apple Silicon only: no Intel macOS build ships
_HASH_PATTERN = re.compile(r"^[A-Za-z0-9+/]{86}==$")
_TAG_PATTERN = re.compile(
    r"^(?:v|rc\.[1-9]\d*-v|canary\.20\d{6}T\d{6}Z-v)[0-9A-Za-z.+-]+$"
)
_MAX_PREVIOUS_TAGS = 20


def _darwin_feed(channel: str, light: bool = False) -> dict[str, Any]:
    """Legacy URL shape only, not a channel existence registry."""
    if not isinstance(channel, str) or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", channel):
        raise ValueError("Invalid legacy feed path component")
    return {"directory": f"releases/darwin/{'light/' if light else ''}{channel}",
            "channel": channel, "fileName": f"{channel}-mac.yml"}


# ---------------------------------------------------------------------------
# Feed parsing / merging (pure)
# ---------------------------------------------------------------------------

def parse_mac_feed(text: str) -> dict[str, Any]:
    import hermes_yaml as yaml  # lazy: YAML support loads only on the feed path

    feed = yaml.safe_load(text)
    if (
        not isinstance(feed, dict)
        or not is_release_version(str(feed.get("version", "")))
        or not isinstance(feed.get("files"), list)
        or not feed["files"]
    ):
        raise ValueError("Invalid macOS update feed")
    for file_entry in feed["files"]:
        if (
            not isinstance(file_entry, dict)
            or not isinstance(file_entry.get("url"), str)
            or not isinstance(file_entry.get("sha512"), str)
            or not _HASH_PATTERN.match(file_entry["sha512"])
            or not isinstance(file_entry.get("size"), int)
            or isinstance(file_entry.get("size"), bool)
            or file_entry["size"] <= 0
        ):
            raise ValueError("Invalid macOS artifact metadata")
    if feed.get("path") and not any(
        isinstance(f, dict)
        and f.get("url") == feed.get("path")
        and f.get("sha512") == feed.get("sha512")
        for f in feed["files"]
    ):
        raise ValueError("Legacy feed path/hash disagrees with files")
    if "previousTags" in feed:
        prev = feed["previousTags"]
        if not isinstance(prev, dict) or not all(
            isinstance(ver, str)
            and is_release_version(ver)
            and isinstance(tag, str)
            and bool(_TAG_PATTERN.match(tag))
            for ver, tag in prev.items()
        ):
            raise ValueError("Invalid macOS feed previousTags")
    return feed


_MAC_URL_PATTERN = re.compile(
    # Attempt refs (rc.N-vX.Y.Z) key the stable archive, canary tags
    # (canary.<stamp>-vX.Y.Z) a canary's, plain vX.Y.Z tags the rest.
    r"^/releases/tag/(?:v|rc\.[1-9]\d*-v|canary\.20\d{6}T\d{6}Z-v)[0-9A-Za-z.+-]+/[0-9A-Za-z._+-]+\.(zip|dmg)$"
)


def mac_feed_references(text: str) -> list[str]:
    """Every bucket key a published feed references (artifact + .blockmap)."""
    feed = parse_mac_feed(text)
    references: list[str] = []
    for file_entry in feed["files"]:
        # Only our immutable artifact namespace is eligible for publication
        # or pruning; anything else fails loudly instead of half-publishing.
        if not _MAC_URL_PATTERN.match(file_entry["url"]):
            raise ValueError(f"Invalid macOS artifact path: {file_entry['url']}")
        key = file_entry["url"][1:]
        references.extend([key, f"{key}.blockmap"])
    return references


def merge_mac_feeds(legs: dict[str, str], tag: str, light: bool = False,
                    archive: str | None = None) -> dict[str, Any]:
    """Validate the native leg of every ARCHES entry, merge them, and rewrite
    artifact URLs into the immutable per-release tag namespace. `archive` keys
    that namespace (the attempt ref for stable attempts); `tag` stays the
    version identity."""
    import hermes_yaml as yaml  # lazy

    from hermes_cli.update_channel import artifact_version, is_commit_tag, release_version

    version = release_version(tag) or ""
    if not is_release_version(version):
        raise ValueError("Invalid macOS release tag")
    if is_commit_tag(tag):
        raise ValueError("Commit builds have no macOS feed")
    file_version = artifact_version(version)
    selection = _darwin_feed("canary" if is_canary_tag(tag) else "stable", light)
    expected = [f"{arch}-{selection['fileName']}" for arch in ARCHES]
    if sorted(legs.keys()) != sorted(expected):
        raise ValueError("Expected exactly one ARM64 macOS feed")
    files: dict[str, dict[str, Any]] = {}
    first: dict[str, Any] | None = None
    for index, name in enumerate(expected):
        leg = parse_mac_feed(legs[name])
        if str(leg.get("version")) != version:
            raise ValueError(f"Feed version does not match {tag}")
        prefix = f"{'HermesLight' if light else 'HermesBundled'}-{file_version}-mac-{ARCHES[index]}"
        if not any(f.get("url") == f"{prefix}.zip" for f in leg["files"]):
            raise ValueError(f"Missing native ZIP for {ARCHES[index]}")
        for file_entry in leg["files"]:
            if file_entry.get("url") not in (f"{prefix}.zip", f"{prefix}.dmg"):
                raise ValueError(f"Wrong variant or architecture: {file_entry.get('url')}")
            rewritten = {**file_entry, "url": f"/releases/tag/{archive or tag}/{file_entry['url']}"}
            prior = files.get(file_entry["url"])
            if prior is not None and prior != rewritten:
                raise ValueError(f"Conflicting artifact: {file_entry['url']}")
            files[file_entry["url"]] = rewritten
        if first is None:
            first = leg
    assert first is not None
    merged = {**first, "files": list(files.values())}
    if merged.get("path"):
        merged["path"] = f"/releases/tag/{archive or tag}/{merged['path']}"
    text = yaml.safe_dump(merged, width=100000, default_flow_style=False, sort_keys=False)
    mac_feed_references(text)  # publish only a feed that parses back clean
    return {
        "key": f"{selection['directory']}/{selection['fileName']}",
        "text": text,
        "files": merged["files"],
        "tag": tag,
        "version": version,
    }


# ---------------------------------------------------------------------------
# Publication (transport-verified)
# ---------------------------------------------------------------------------

def _carry_previous_tags(
    old_feed: dict[str, Any], old_tag: str, next_version: str
) -> dict[str, str]:
    """Record prior version -> archive tag mappings so clients without a local blockmap
    cache can locate older rc.N-vX.Y.Z / canary blockmaps across tag directories."""
    previous: dict[str, str] = {}
    old_version = str(old_feed["version"])
    if old_version != next_version and _TAG_PATTERN.match(old_tag):
        previous[old_version] = old_tag
    existing = old_feed.get("previousTags")
    if isinstance(existing, dict):
        for ver, tag in existing.items():
            if len(previous) >= _MAX_PREVIOUS_TAGS:
                break
            if ver != next_version and ver not in previous:
                previous[ver] = tag
    return previous


def publish_mac_feed(
    plan: dict[str, Any],
    transport: dict[str, Callable[..., Any]],
) -> None:
    """The transport verifies immutable bytes and conditionally replaces one
    pointer. Downgrade rejection: semver.compare against the live feed."""
    read = transport["read"]
    verify = transport["verify"]
    write = transport["write"]
    live = read(plan["key"])
    publish_text = plan["text"]
    if live:
        old_feed = parse_mac_feed(live["text"])
        next_feed = parse_mac_feed(plan["text"])
        old_url = str(old_feed["files"][0]["url"])
        old_tag = old_url.split("/releases/tag/", 1)[1].split("/", 1)[0]
        old_canary = published_canary_timestamp(old_tag)
        next_canary = canary_timestamp(plan.get("tag"))
        order = (
            (next_canary > old_canary) - (next_canary < old_canary)
            if next_canary is not None and old_canary is not None
            else compare(plan["version"], str(old_feed["version"]))
        )
        if order < 0:
            raise ValueError("Refusing to move the macOS feed backward")
        if order == 0:
            old_core = {k: v for k, v in old_feed.items() if k != "previousTags"}
            next_core = {k: v for k, v in next_feed.items() if k != "previousTags"}
            if old_core != next_core:
                raise ValueError("Refusing to replace published version with different artifacts")
            return
        previous_tags = _carry_previous_tags(old_feed, old_tag, str(plan["version"]))
        if previous_tags:
            import hermes_yaml as yaml  # lazy

            enriched = {**next_feed, "previousTags": previous_tags}
            publish_text = yaml.safe_dump(
                enriched, width=100000, default_flow_style=False, sort_keys=False
            )
            mac_feed_references(publish_text)
    for file_entry in plan["files"]:
        verify(file_entry["url"][1:], file_entry)
    write(plan["key"], publish_text, live["etag"] if live else None)
    published = read(plan["key"])
    if not published or published["text"] != publish_text:
        raise ValueError("macOS feed readback differs from publication")


# ---------------------------------------------------------------------------
# finalize (real signed transport)
# ---------------------------------------------------------------------------

def finalize(tag: str, dir: str, variant: str | None = None, archive: str | None = None,
             verify_bytes: bool = True) -> None:
    """Validate the native legs, verify their streamed bytes, then replace
    the feed pointer (conditional write, then readback).

    ``verify_bytes=False`` (stable promotion of an accepted candidate, whose
    artifacts are already bound by receipt sha256) checks each artifact's
    remote size instead of streaming multi-GB packages back down."""
    if variant and variant != "light":
        raise ValueError("Unknown macOS variant")
    creds, base, bucket = r2_module.credentials()
    now = r2_module.amz_timestamp()
    import os

    legs = {
        name: open(os.path.join(dir, name), encoding="utf-8-sig").read()
        for name in sorted(os.listdir(dir))
        if name.endswith("-mac.yml")
    }
    plan = merge_mac_feeds(legs, tag, variant == "light", archive=archive)

    def read(key: str) -> dict[str, str] | None:
        try:
            response = r2_module.signed_request(
                "GET", f"{base}/{bucket}/{r2_module.encode_key_path(key)}", creds=creds, now=now
            )
        except r2_module.R2RequestError as err:
            if err.status == 404:
                return None  # first publish: no live feed yet
            raise
        if response.status >= 400:
            raise r2_module.R2RequestError("GET", key, response.status)
        etag = response.header("etag")
        if not etag:
            raise ValueError(f"No ETag for {key}")
        return {"text": response.text(), "etag": etag}

    def verify(key: str, file_entry: dict[str, Any]) -> None:
        if not verify_bytes:
            head = r2_module.signed_request(
                "HEAD", f"{base}/{bucket}/{r2_module.encode_key_path(key)}", creds=creds, now=now)
            if str(head.header("content-length")) != str(file_entry["size"]):
                raise ValueError(f"Artifact size mismatch: {key}")
            return
        r2_module.verify_remote_artifact(
            f"{base}/{bucket}/{r2_module.encode_key_path(key)}",
            creds, now, file_entry["size"], file_entry["sha512"],
        )

    def write(key: str, text: str, etag: str | None) -> None:
        r2_module.put_object(
            creds, base, bucket, key, text.encode("utf-8"), now,
            "application/yaml",
            {"If-Match": etag} if etag else {"If-None-Match": "*"},
        )

    publish_mac_feed(plan, {"read": read, "verify": verify, "write": write})
    print(f"OK r2: finalized {tag} -> {plan['key']}")

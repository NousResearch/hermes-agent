"""hermes pm update: resolve the latest versions and re-pin the lockfile.

Each Package subclass declares how to find its own latest via
``latest_versions(target)`` (see pm/package.py); this module is the driver:
it intersects those candidate lists across the targets the package serves,
compares against the lockfile, and (in real mode) re-pins + reinstalls.

Two version styles (``Package.version_style``):

  semver — one shared version across targets (node 26.7.0, uv 0.12.3).
          The update is the highest version every relevant target serves.
  minor  — the lockfile ``version`` field is major.minor; each target's
          exact patch lives in ITS artifact urls. Used when the package
          has no shared release cadence across its sources (ffmpeg's posix
          martin-riedl builds vs win32 BtbN autobuilds drift in patch).
          An update moves to the highest MAJOR.MINOR every relevant target
          serves; within it each target pins its own newest patch.

The ``--check`` command is dry-run only: it hits the upstream indexes (small
HTTP GETs) but never writes the lockfile, the store, or the venv, and never
downloads an artifact. Real ``pm update`` re-pins changed packages
(``pm lock``-style artifact hashing), installs them, then refreshes the
venv (uv sync) — and with the dep legs enabled, uv.lock + pnpm-lock.yaml.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import urllib.request
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional

from pm.network import retry_network


# The context holds no data outside a resolve/pin call, including failed calls.
# Keep the Package hooks unchanged while sharing their nested index requests.
_index_responses: ContextVar[dict | None] = ContextVar("pm_index_responses", default=None)


@contextmanager
def reuse_index_responses() -> Iterator[None]:
    """Share successful index reads only within this resolve or pin operation."""
    token = _index_responses.set({})
    try:
        yield
    finally:
        _index_responses.reset(token)


# ---------------------------------------------------------------------------
# Version parsing / comparison (pure)
# ---------------------------------------------------------------------------

_VERSION_PART_RE = re.compile(r"\d+|[A-Za-z]+")


def version_key(version: str) -> tuple:
    """A sortable key for a version string. Handles dot-separated numerics,
    +suffixes (python's 3.14.7+20260901, git's 2.53.0+3), and plain build
    numbers (llamacpp's 10362). Non-numeric segments sort after numerics so
    a prerelease never beats its release."""
    key = []
    for chunk in version.replace("-", ".").split("."):
        for m in _VERSION_PART_RE.findall(chunk):
            if m.isdigit():
                key.append((0, int(m)))
            else:
                key.append((1, m))
    return tuple(key)


def minor_of(version: str) -> Optional[tuple[int, int]]:
    """(major, minor) of a semver-ish string; None when not 2-part numeric."""
    nums = [int(m) for m in _VERSION_PART_RE.findall(version) if m.isdigit()]
    if len(nums) < 2:
        return None
    return (nums[0], nums[1])


def best_in_minor(versions: list[str], minor: tuple[int, int]) -> Optional[str]:
    """The highest version in `versions` whose major.minor == `minor`."""
    best = None
    for v in versions:
        if minor_of(v) == minor and (best is None or version_key(v) > version_key(best)):
            best = v
    return best


# ---------------------------------------------------------------------------
# Per-target intersection (pure)
# ---------------------------------------------------------------------------


@dataclass
class Resolved:
    """What `pm update` decided for ONE package."""

    name: str
    locked: Optional[str]
    style: str
    version: Optional[str] = None  # lockfile label: full (semver) or X.Y (minor)
    per_target: dict[str, str] = field(default_factory=dict)  # target -> exact version
    reason: str = ""  # "up to date" / "no source" / "no shared minor" / ""
    artifact_updates: dict[str, list[str]] = field(default_factory=dict)

    @property
    def changed(self) -> bool:
        if self.version is None:
            return False
        if self.locked is None:
            return True
        if self.style == "minor":
            return bool(self.artifact_updates) or minor_of(self.version) != minor_of(self.locked)
        return version_key(self.version) > version_key(self.locked)


def resolve_best(
    name: str,
    latest_by_target: dict[str, list[str]],
    locked: Optional[str],
    style: str,
) -> Resolved:
    """Intersect per-target candidate lists into one update decision.

    ``latest_by_target[target]`` is newest-first. Empty candidates for a
    target mean "no auto-update source" — the target is skipped (a missing
    index must not block the others).
    """
    present = {t: vs for t, vs in latest_by_target.items() if vs}
    if not present:
        return Resolved(name, locked, style, reason="no source")

    if style == "minor":
        # Highest major.minor every target has; per-target exact patch.
        minor_sets = [set(minor_of(v) for v in vs if minor_of(v)) for vs in present.values()]
        common = set.intersection(*minor_sets) if len(minor_sets) > 1 else set(minor_sets[0])
        if not common:
            return Resolved(name, locked, style, reason="no shared minor")
        shared_minor = max(common)
        per_target = {
            t: best_in_minor(vs, shared_minor) for t, vs in present.items()
        }
        return Resolved(
            name,
            locked,
            style,
            version=f"{shared_minor[0]}.{shared_minor[1]}",
            per_target=per_target,
        )

    # semver: highest version every target serves.
    sets = [set(vs) for vs in present.values()]
    common = set.intersection(*sets) if len(sets) > 1 else set(sets[0])
    if not common:
        return Resolved(name, locked, style, reason="no shared version")
    version = max(common, key=version_key)
    return Resolved(name, locked, style, version=version, per_target={t: version for t in present})


@reuse_index_responses()
def resolve_package(package, targets: list[str], locked: Optional[str], *, artifacts: dict | None = None) -> Resolved:
    """Resolve versions and detect new artifacts within a shared minor."""
    latest = {
        t: list(package.latest_versions(t, locked=locked) or [])
        for t in targets
    }
    decision = resolve_best(package.name, latest, locked, package.version_style)
    if decision.style == "minor" and decision.version is not None and artifacts is not None:
        for target, version in decision.per_target.items():
            current = artifacts.get(target, artifacts.get("any", []))
            current = current if isinstance(current, list) else [current]
            urls = package.fetch_urls(version, target)
            if urls != [row["url"] for row in current]:
                decision.artifact_updates[target] = urls
        if locked is not None and minor_of(decision.version) == minor_of(locked):
            decision.version = locked
    return decision


# ---------------------------------------------------------------------------
# Upstream index helpers (small GETs; used by package latest_versions())
# ---------------------------------------------------------------------------

_UA = {"User-Agent": "hermes-pm"}


def _github_headers() -> dict:
    """Headers for GitHub API calls. A GH_TOKEN / GITHUB_TOKEN env var lifts
    the unauthenticated 60 req/hr cap to 5000 — a full `pm update --check`
    across every github-sourced package burns the anonymous budget fast."""
    headers = dict(_UA)
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _index_headers(url: str) -> dict:
    from hermes_cli.urllib_security import url_origin

    origin = url_origin(url)
    if origin == ("https", "api.github.com", 443):
        return _github_headers()
    if origin == ("https", "huggingface.co", 443):
        return {**_UA, **_hf_headers()}
    return dict(_UA)


def _get_json(url: str) -> dict | list:
    from hermes_cli.urllib_security import open_credentialed_url

    def request():
        headers = _index_headers(url)
        key = (url, tuple(sorted(headers.items())), "json")
        responses = _index_responses.get()
        if responses is not None and key in responses:
            return responses[key]
        with open_credentialed_url(
            urllib.request.Request(url, headers=headers), timeout=60
        ) as resp:
            result = json.load(resp)
        if responses is not None:
            responses[key] = result
        return result

    return retry_network(request)


def _get_text(url: str, headers: Optional[dict] = None) -> str:
    from hermes_cli.urllib_security import open_credentialed_url

    hdrs = _index_headers(url)
    if headers:
        hdrs.update(headers)

    def request():
        key = (url, tuple(sorted(hdrs.items())), "text")
        responses = _index_responses.get()
        if responses is not None and key in responses:
            return responses[key]
        with open_credentialed_url(
            urllib.request.Request(url, headers=hdrs), timeout=60
        ) as resp:
            result = resp.read().decode("utf-8", "replace")
        if responses is not None:
            responses[key] = result
        return result

    return retry_network(request)


# ── llama.app installer bucket (ggml-org/install.sh) ──────────────────────
# The llama-install.sh installer resolves its build version from
# `.../resolve/latest` (a short tag like b10679) and downloads prebuilt
# llama-app binaries from the HF bucket tree {ARCH}/{OS}/{backend}/{CONFIG}/
# llama-app[.exe].zst. pm does NOT fetch those binaries (CONFIG codes are
# hardware-probe-derived, not precomputable, and the llama.cpp GitHub
# releases are our artifact source) — but the bucket's version index is a
# better "what should we be on" signal than scraping every GitHub release:
# it is the installer's own updater pointer, needs no API token, and is
# not rate-limited. We resolve versions from it and still fetch artifacts
# from the llama.cpp GitHub releases (every bucket tag corresponds 1:1 to
# a GitHub release tag, so a bump always has our per-target assets).

_LLAMA_BUCKET = "ggml-org/install.sh"
_LLAMA_BUCKET_API = f"https://huggingface.co/api/buckets/{_LLAMA_BUCKET}"
_LLAMA_BUCKET_RESOLVE = f"https://huggingface.co/buckets/{_LLAMA_BUCKET}/resolve"


def _hf_headers() -> dict:
    """Optional bearer auth for HF bucket fetches (HF_TOKEN), like the
    installer's own requests."""
    headers = {}
    token = os.environ.get("HF_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def llama_app_latest() -> Optional[str]:
    """The build tag the llama.app installer's `latest` pointer currently
    resolves to — the updater's "next version". Returns the bare build
    number ("10679") or None when unreachable."""
    try:
        text = _get_text(f"{_LLAMA_BUCKET_RESOLVE}/latest", headers=_hf_headers())
    except Exception:
        return None
    # The tag is b<digits> (b10679) — the first digit run is the build
    # number. A \b boundary would fail between the 'b' and the digits.
    m = re.search(r"(\d+)", text)
    return m.group(1) if m else None


def llama_app_bucket_versions() -> list[str]:
    """Build numbers visible in the llama.app bucket, newest-first.

    The HF bucket tree API IGNORES the offset param (verified: every
    offset returns the same first page — the oldest ~1000 paths, sorted
    by path ascending). So the tree can only ever enumerate the OLDEST
    builds, never the newest — the `latest` pointer (llama_app_latest)
    is the authoritative "next version" source. This helper returns what
    the tree CAN see (deduped, sorted by build number descending) as a
    bounded supplement; callers should put llama_app_latest() first.
    """
    versions = []
    seen = set()
    try:
        data = _get_json(f"{_LLAMA_BUCKET_API}/tree?limit=1000&offset=0")
    except Exception:
        return []
    for entry in data or []:
        m = re.match(r"^(b\d+)/", entry.get("path", ""))
        if m:
            tag = m.group(1)[1:]  # strip the leading 'b'
            if tag not in seen:
                seen.add(tag)
                versions.append(int(tag))
    versions.sort(reverse=True)
    return [str(v) for v in versions]


def github_release_tags(repo: str, *, strip_prefix: str = "", include_prereleases: bool = False) -> list[str]:
    """Newest-first release tag names for a GitHub repo (releases, not all
    tags — no drafts, and a rolling 'latest' pseudo-release is skipped).
    ``strip_prefix`` removes a tag prefix (e.g. 'v', 'b'). Only
    version-shaped tags survive the strip — cua-driver's repo also tags
    sandbox/experimental builds (cua-driver-rs-vsandbox-v0.4.3) that must
    never appear as update candidates. ``include_prereleases`` keeps
    releases GitHub flags as prerelease; drafts are always dropped."""
    tags = []
    for page in range(1, 4):  # up to 90 releases — far beyond any cadence
        data = _get_json(f"https://api.github.com/repos/{repo}/releases?per_page=30&page={page}")
        if not data:
            break
        for release in data:
            if release.get("draft") or (release.get("prerelease") and not include_prereleases):
                continue
            tag = release.get("tag_name", "")
            if tag == "latest":
                continue
            if strip_prefix and tag.startswith(strip_prefix):
                tag = tag[len(strip_prefix):]
            if not tag or not tag[0].isdigit():
                continue
            tags.append(tag)
        if len(data) < 30:
            break
    return tags


def npm_dist_tags(name: str) -> dict:
    from pm.index_config import npm_registry

    data = _get_json(f"{npm_registry(os.environ)}-/package/{name}/dist-tags")
    return data if isinstance(data, dict) else {}


def node_latest_versions(target: str | None = None) -> list[str]:
    """Newest-first node versions from nodejs.org's index (strip the 'v').

    Capped at the newest major whose darwin binaries still link against a
    macOS SDK this host's libc++ can satisfy. Node built against an SDK newer
    than the host's references symbols the host libc++ never had (e.g.
    ``__libcpp_verbose_abort`` on macOS 12 with an SDK 15 build), so the
    binary aborts in dyld on every launch and each startup "repair" would
    re-download the same unusable tarball.
    """
    ceiling = node_darwin_major_ceiling() if target is None or target.startswith("darwin") else None
    out = []
    for entry in _get_json("https://nodejs.org/dist/index.json"):
        v = entry.get("version", "")
        v = v.removeprefix("v")
        if re.fullmatch(r"\d+\.\d+\.\d+", v):
            if ceiling is not None and int(v.split(".")[0]) > ceiling:
                continue
            out.append(v)
    return out


_NODE_MAJOR_SDK = (
    # newest major first: (node major, the SDK its darwin build is linked for)
    (26, "15.0"),
    (24, "15.0"),
    (23, "14.0"),
    (22, "11.0"),
)

# The lowest SDK the Node majors above tolerate. The 22 line is always
# covered; only a host below THIS floor is capped.
_NODE_SDK_FLOOR = "11.0"


def node_darwin_major_ceiling() -> int | None:
    """Highest Node major this darwin host can execute, or None when unknown.

    Only darwin is gated, and only below the oldest entry's SDK floor: the
    table above describes Apple's toolchain, every other target (and every
    host new enough for the table's newest line) keeps resolving upstream's
    newest release.
    """
    if sys.platform != "darwin":
        return None
    sdk = _installed_macos_sdk()
    if sdk is None:
        return None
    host = (int(sdk[0]), int(sdk[1]))

    def at_least(required: str) -> bool:
        need = [int(part) for part in required.split(".")[:2]]
        while len(need) < 2:
            need.append(0)
        return host[0] > need[0] or (host[0] == need[0] and host[1] >= need[1])

    if at_least(_NODE_MAJOR_SDK[0][1]):
        return None  # New enough for the newest listed major: no cap at all.
    for major, built_with in _NODE_MAJOR_SDK:
        if at_least(built_with):
            return major
    return None


def _installed_macos_sdk() -> tuple[int, int] | None:
    """Highest MacOSX SDK version on this host (xcrun, then the CLT SDKs)."""
    try:
        raw = subprocess.run(["xcrun", "--show-sdk-version"], capture_output=True,
                             text=True, timeout=30, check=False).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        raw = ""
    if not raw:
        sdk_root = Path(
            subprocess.run(["xcode-select", "-p"], capture_output=True, text=True,
                           timeout=30, check=False).stdout.strip()
            or "/"
        ) / "SDKs"
        names = [p.name for p in sdk_root.glob("MacOSX*.sdk")] if sdk_root.is_dir() else []
        if not names:
            return None
        raw = max(names).removeprefix("MacOSX").removesuffix(".sdk")
    try:
        parts = [int(p) for p in raw.split(".")[:2]]
    except ValueError:
        return None
    if not parts:
        return None
    return (parts[0], parts[1] if len(parts) > 1 else 0)


def martin_riedl_index() -> dict[str, dict[str, str]]:
    """ffmpeg.martin-riedl.de index: target -> {version: epoch}.

    The site has no directory listing or API — the root page is the index,
    and it lists the CURRENT build per platform (both snapshot builds like
    N-126314-g... and release builds like 9.0.1). Parse every
    <epoch>_<semver> download dir; snapshots never match the numeric
    pattern. The epoch is needed to reconstruct the download URL at pin
    time, so the index maps version -> epoch per target."""
    try:
        page = _get_text("https://ffmpeg.martin-riedl.de/")
    except Exception:
        return {}
    out: dict[str, dict[str, str]] = {}
    # /download/<os>/<arch>/<epoch>_<version>/ffmpeg.zip
    for m in re.finditer(
        r"/download/(macos|linux)/(amd64|arm64)/(\d+)_(\d+\.\d+\.\d+)/ffmpeg\.zip",
        page,
    ):
        osname, arch, epoch, version = m.groups()
        target_arch = "x64" if arch == "amd64" else arch
        target = f"{'darwin' if osname == 'macos' else 'linux'}-{target_arch}"
        versions = out.setdefault(target, {})
        if version not in versions or int(epoch) > int(versions[version]):
            versions[version] = epoch
    return out


def martin_riedl_versions(target: str) -> list[str]:
    """Newest-first release versions the martin-riedl index lists for `target`."""
    return list((martin_riedl_index().get(target) or {}).keys())


_BTBN_TAG = re.compile(r"autobuild-(\d{4})-(\d{2})-\d{2}-\d{2}-\d{2}")


def btbn_index() -> dict[str, dict[str, tuple[str, str]]]:
    """Newest retained (month-end) static GPL asset per target/version, as (tag, name).

    BtbN keeps only its 14 newest autobuild tags (about two weeks of
    dailies) plus the last build of each month for two years
    (util/prunetags.sh), so a pin on a daily tag 404s two weeks later. The
    current month's newest tag is still a daily the next build displaces,
    so the newest eligible tag is last month's final build.

    Releases also contain macOS, shared and LGPL builds. Retain target
    identity here so discovery and pinning select the same artifact.
    """
    releases: list[dict] = []
    for page in range(1, 4):
        data = _get_json(f"https://api.github.com/repos/BtbN/FFmpeg-Builds/releases?per_page=30&page={page}")
        if not data:
            break
        releases.extend(data)
        if len(data) < 30:
            break
    out: dict[str, dict[str, tuple[str, str]]] = {}
    newest_month = None
    months_seen: set[tuple[str, str]] = set()
    for release in sorted(releases, key=lambda r: r.get("tag_name", ""), reverse=True):
        if release.get("draft") or release.get("prerelease"):
            continue
        tag = release.get("tag_name", "")
        dated = _BTBN_TAG.fullmatch(tag)
        if not dated:  # `latest` floats
            continue
        month = dated.groups()
        if newest_month is None:
            newest_month = month
        if month == newest_month or month in months_seen:
            continue
        months_seen.add(month)
        for asset in release.get("assets", []):
            name = asset.get("name", "")
            # Windows ships .zip, Linux .tar.xz. `gpl-shared`/`lgpl` differ
            # in the segment after the arch, so requiring "-gpl-<ver>" right
            # after it excludes both.
            m = re.fullmatch(
                r"ffmpeg-n(\d+\.\d+\.\d+)-.+-"
                r"(win|linux)(64|arm64)-gpl-\d+\.\d+\.(?:zip|tar\.xz)",
                name,
            )
            if m:
                version, osname, arch = m.groups()
                os_key = "win32" if osname == "win" else "linux"
                target = f"{os_key}-{'x64' if arch == '64' else 'arm64'}"
                out.setdefault(target, {}).setdefault(version, (tag, name))
    return out


def btbn_versions(target: str) -> list[str]:
    """Release versions with a supported BtbN asset for this target."""
    return list(btbn_index().get(target, {}))


def pbs_versions(minor: str, triple: str) -> list[str]:
    """Return the exact interpreter identity advertised by the newest matching release."""
    for page in range(1, 3):
        data = _get_json(f"https://api.github.com/repos/astral-sh/python-build-standalone/releases?per_page=30&page={page}")
        if not data:
            break
        for release in data:
            if release.get("draft") or release.get("prerelease"):
                continue
            tag = release.get("tag_name", "")
            if not re.fullmatch(r"[0-9]{8}", tag):
                continue
            pattern = rf"cpython-({re.escape(minor)}\.[0-9]+\+{tag})-{re.escape(triple)}-install_only\.tar\.gz"
            for asset in release.get("assets", []):
                match = re.fullmatch(pattern, asset.get("name", ""))
                if match:
                    return [match.group(1)]
        if len(data) < 30:
            break
    return []

"""Preview image tag names: the one place that renders and parses them.

A preview image of a pull request is published to the release repository under
``v<base>-pr<N>-<sha7>`` (slim manifest list) and ``…-desktop`` (desktop manifest list),
plus the single-arch ``…-<arch>`` and ``…-<arch>-desktop`` images. ``<base>`` is the
highest final release reachable from the PR's merge-base with main, ``<N>`` the PR
number and ``<sha7>`` the first seven hex digits of the PR head commit.

The shape is a contract shared with Portal (``tests/fixtures/preview_image_tags.contract.json``):
no name that parses here is a release, attempt, canary or commit-build name.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from hermes_cli.update_channel import STABLE_TAG_RE

# Groups: base X.Y.Z (major at most three digits, so a CalVer tag is never a base), PR number,
# 7-hex commit, arch (single-arch images only), "-desktop". [0-9] because \d also matches
# non-ASCII digits.
PREVIEW_TAG_PATTERN = (
    r"^v((?:0|[1-9][0-9]{0,2})\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*))"
    r"-pr([1-9][0-9]{0,6})-([0-9a-f]{7})(?:-(amd64|arm64))?(-desktop)?$"
)
_PREVIEW_TAG_RE = re.compile(PREVIEW_TAG_PATTERN)
_ARCHES = ("amd64", "arm64")
_SHA_RE = re.compile(r"[0-9a-f]{40}|[0-9a-f]{7}")
_MAX_PR = 9_999_999


class PreviewTagError(ValueError):
    """A name is not a preview tag, or the inputs cannot render one."""


@dataclass(frozen=True)
class PreviewTag:
    tag: str
    base: str
    pr: int
    commit: str
    arch: str | None
    desktop: bool

    @property
    def selectable(self) -> bool:
        """Only the manifest lists (slim and desktop) are offered; single-arch images are not."""
        return self.arch is None


def parse(name: str) -> PreviewTag | None:
    # fullmatch, never match: "$" also matches before a trailing newline.
    match = _PREVIEW_TAG_RE.fullmatch(name)
    if match is None:
        return None
    base, pr, commit, arch, desktop = match.groups()
    return PreviewTag(tag=name, base=base, pr=int(pr), commit=commit, arch=arch, desktop=desktop is not None)


def require_preview(name: str) -> PreviewTag:
    """The parsed tag, or PreviewTagError: the guard before any name is pushed or deleted."""
    tag = parse(name)
    if tag is None:
        raise PreviewTagError(f"not a preview tag: {name!r}")
    return tag


def render(base: str, pr: int, sha: str) -> str:
    """The slim manifest-list tag of PR ``pr`` at head ``sha`` (40 or 7 hex) on release ``base``."""
    if STABLE_TAG_RE.fullmatch(f"v{base}") is None:
        raise PreviewTagError(f"invalid base release {base!r}: expected a final release X.Y.Z")
    if isinstance(pr, bool) or not isinstance(pr, int) or not 1 <= pr <= _MAX_PR:
        raise PreviewTagError(f"invalid PR number {pr!r}: expected an integer from 1 to {_MAX_PR}")
    if _SHA_RE.fullmatch(sha) is None:
        raise PreviewTagError(f"invalid commit SHA {sha!r}: expected 40 or 7 lowercase hex digits")
    return require_preview(f"v{base}-pr{pr}-{sha[:7]}").tag


def family(tag: str) -> tuple[str, ...]:
    """The six names of the preview ``tag`` belongs to: slim and desktop manifest lists, then
    the single-arch images (``<slim>-<arch>`` and ``<slim>-<arch>-desktop``)."""
    preview = require_preview(tag)
    slim = render(preview.base, preview.pr, preview.commit)
    return (
        slim,
        f"{slim}-desktop",
        *(f"{slim}-{arch}{suffix}" for suffix in ("", "-desktop") for arch in _ARCHES),
    )

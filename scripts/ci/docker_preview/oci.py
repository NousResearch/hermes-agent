"""The ``publish/validate`` step: offline checks of the untrusted build artifacts."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

SOURCE_URL = "https://github.com/NousResearch/hermes-agent"
VARIANTS = ("slim", "desktop")
LABEL_REVISION = "org.opencontainers.image.revision"
LABEL_SOURCE = "org.opencontainers.image.source"
LABEL_VERSION = "org.opencontainers.image.version"
LABEL_PR = "com.nousresearch.hermes-agent.preview.pr"
LABEL_VARIANT = "com.nousresearch.hermes-agent.preview.variant"
LABEL_BASE = "com.nousresearch.hermes-agent.preview.base"


class ArchiveRefused(Exception):
    """An artifact is not exactly the image this run built."""


@dataclass(frozen=True)
class Expected:
    pr: int
    head_sha: str
    base: str
    version: str
    variant: str


@dataclass(frozen=True)
class Validated:
    path: Path
    manifest_digest: str
    size: int


def expected_labels(expected: Expected) -> dict[str, str]:
    return {}


def validate_archive(path: Path, expected: Expected) -> Validated:
    return Validated(path, "", 0)


def validate_artifacts(root: Path, variants: list[str], expected: Mapping[str, Expected]) -> dict[str, Validated]:
    return {}


def main(env: Mapping[str, str]) -> int:
    return 0

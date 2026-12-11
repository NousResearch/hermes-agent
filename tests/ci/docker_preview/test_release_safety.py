"""Preview tags share Docker Hub's ``nousresearch/hermes-agent`` with releases. No tag the
repository held on 2026-12-09 parses as a preview, no preview passes any release check, and
people reading the Docker docs are told what a preview tag is.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import pytest

from hermes_cli.update_channel import (
    STABLE_TAG_RE,
    is_canary_tag,
    is_commit_tag,
    published_canary_timestamp,
    published_release_version,
    release_version,
    tag_core,
    tag_kind,
)
from scripts.ci.docker_preview import tags
from scripts.releases.docker import (
    DockerReleaseError,
    is_canary_image_tag,
    require_release_image_tag,
    require_stable_tag,
)
from scripts.releases.versioning import (
    parse_attempt_ref,
    parse_marker_ref,
    version_from_tag,
)

ROOT = Path(__file__).resolve().parents[3]
DOCS = ROOT / "apps/docs/content"
# Every tag name of docker.io/nousresearch/hermes-agent, read anonymously from Docker Hub.
REAL_TAGS_PATH = ROOT / "tests/fixtures/docker_hub_tags.2026-12-09.json"
REAL_TAGS_SHA256 = "5aa2a6489f0496b963df6256f369f5d53b6ae6073e8386956b7569cfc7433362"
REAL_TAGS = json.loads(REAL_TAGS_PATH.read_text(encoding="utf-8"))["names"]
CONTRACT_PATH = ROOT / "tests/fixtures/preview_image_tags.contract.json"
CONTRACT_PREVIEWS = [
    example["tag"]
    for example in json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))["previews"]
]


def test_the_real_tag_list_is_the_one_read_on_2026_12_09():
    assert hashlib.sha256(REAL_TAGS_PATH.read_bytes()).hexdigest() == REAL_TAGS_SHA256
    assert len(REAL_TAGS) == len(set(REAL_TAGS)) == 571


@pytest.mark.parametrize("name", REAL_TAGS)
def test_no_real_docker_hub_tag_is_a_preview(name):
    assert tags.parse(name) is None
    with pytest.raises(tags.PreviewTagError):
        tags.require_preview(name)


RENDERED = [
    tag + suffix
    for base, pr, sha in itertools.product(
        ("0.0.0", "1.0.0", "999.999.999"),
        (1, 1234, 9_999_999),
        ("abcdef1", "1234567", "abcdefa", "0" * 7),
    )
    for tag in [tags.render(base, pr, sha)]
    for suffix in ("", "-desktop")
]


@pytest.mark.parametrize("name", RENDERED)
def test_no_rendered_preview_passes_a_release_check_or_names_a_real_tag(name):
    assert STABLE_TAG_RE.fullmatch(name) is None
    assert version_from_tag(name) is None
    assert parse_attempt_ref(name) is None
    assert parse_marker_ref(name) is None
    assert not is_canary_tag(name)
    assert not is_commit_tag(name)
    assert tag_kind(name) is None
    assert release_version(name) is None
    assert published_release_version(name) is None
    assert published_canary_timestamp(name) is None
    assert tag_core(name) is None
    assert not is_canary_image_tag(name)
    with pytest.raises(DockerReleaseError):
        require_release_image_tag(name)
    with pytest.raises(DockerReleaseError):
        require_stable_tag(name)
    assert name not in REAL_TAGS


@pytest.mark.parametrize("name", CONTRACT_PREVIEWS)
def test_no_contract_preview_passes_a_published_record_or_image_check(name):
    # test_tags.py runs the other release checks over the same names.
    assert published_release_version(name) is None
    assert published_canary_timestamp(name) is None
    assert tag_core(name) is None
    assert not is_canary_image_tag(name)


def test_every_preview_tag_holds_pr_and_a_nonzero_digit():
    # The family other consumers refuse: "-pr" followed by a digit 1-9.
    assert "-pr([1-9]" in tags.PREVIEW_TAG_PATTERN


def lines_of(relative: str) -> list[str]:
    return (DOCS / relative).read_text(encoding="utf-8").splitlines()


def section(lines: list[str], heading: str) -> str:
    """The text from the line ``heading`` up to the next ``## `` heading."""
    start = lines.index(heading)
    end = next(
        (i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")),
        len(lines),
    )
    return "\n".join(lines[start:end])


def test_the_english_docker_page_says_a_preview_tag_is_not_a_release():
    text = " ".join(
        section(
            lines_of("en/user-guide/docker.md"),
            "## Image channels and runtime ownership",
        ).split()
    )
    assert "-prN-" in text
    assert "not a release" in text


def test_the_chinese_docker_page_lists_the_preview_tag_in_its_tag_table():
    rows = [
        line
        for line in lines_of("zh-Hans/user-guide/docker.md")
        if line.startswith("|")
    ]
    assert [row for row in rows if "-prN-" in row.split("|")[1]]


def test_the_official_domains_page_says_which_docker_hub_tags_are_previews():
    bullets = [
        line
        for line in lines_of("en/getting-started/official-domains.md")
        if line.startswith("- **Docker Hub:**")
    ]
    assert len(bullets) == 1
    assert "-pr<N>-" in bullets[0]

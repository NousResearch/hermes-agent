"""Preview tags share Docker Hub's ``nousresearch/hermes-agent`` with releases. No tag the
repository held on 2026-12-09 parses as a preview, and no preview passes a release check.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hermes_cli.update_channel import published_canary_timestamp, published_release_version, tag_core
from scripts.ci.docker_preview import tags
from scripts.releases.docker import is_canary_image_tag

ROOT = Path(__file__).resolve().parents[3]
# Every tag name of docker.io/nousresearch/hermes-agent, read anonymously from Docker Hub.
REAL_TAGS_PATH = ROOT / "tests/fixtures/docker_hub_tags.2026-12-09.json"
REAL_TAGS = json.loads(REAL_TAGS_PATH.read_text(encoding="utf-8"))["names"]
CONTRACT_PATH = ROOT / "tests/fixtures/preview_image_tags.contract.json"
CONTRACT_PREVIEWS = [
    example["tag"]
    for example in json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))["previews"]
]


def test_no_real_docker_hub_tag_is_a_preview():
    assert REAL_TAGS
    assert [name for name in REAL_TAGS if tags.parse(name) is not None] == []


@pytest.mark.parametrize("name", CONTRACT_PREVIEWS)
def test_no_contract_preview_passes_a_published_record_or_image_check(name):
    # test_tags.py runs the other release checks over the same names.
    assert published_release_version(name) is None
    assert published_canary_timestamp(name) is None
    assert tag_core(name) is None
    assert not is_canary_image_tag(name)

"""The preview image tag contract: every fixture example, and the push guard.

The fixture is shared byte-for-byte with Portal; both repositories assert the same
guarantees against their own copy.
"""
import dataclasses
import json
from pathlib import Path

import pytest

from hermes_cli.update_channel import STABLE_TAG_RE, is_canary_tag, is_commit_tag, release_version, tag_kind
from scripts.ci.docker_preview import tags
from scripts.releases.docker import DockerReleaseError, require_release_image_tag
from scripts.releases.versioning import parse_attempt_ref, parse_marker_ref, version_from_tag

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "preview_image_tags.contract.json"
CONTRACT = json.loads(FIXTURE.read_text(encoding="utf-8"))

# Names a looser matcher would take for a preview: re.match plus "$" accepts the trailing
# newline, and \d accepts non-ASCII digits.
ADVERSARIAL = [
    "v0.23.3-pr1234-1a2b3c4\n",
    "v0.23.3-pr1234-1a2b3c4-desktop\n",
    "v0.23.3-pr\u0661234-1a2b3c4",
]


def test_pattern_constant_equals_the_fixture():
    assert tags.PREVIEW_TAG_PATTERN == CONTRACT["pattern"]


@pytest.mark.parametrize("example", CONTRACT["previews"], ids=lambda example: example["tag"])
def test_contract_examples_parse_to_their_fields(example):
    parsed = tags.parse(example["tag"])

    assert parsed is not None
    assert {**dataclasses.asdict(parsed), "selectable": parsed.selectable} == example


@pytest.mark.parametrize("name", CONTRACT["notPreviews"] + ADVERSARIAL)
def test_contract_non_previews_never_parse(name):
    assert tags.parse(name) is None


# Every way a non-preview name could reach a push: a listed name, or render inputs.
SHA = "1a2b3c4" + "deadbeef" * 4 + "d"
RENDER_REFUSALS = [
    ("0.23.3-desktop", 1234, SHA),
    ("2026.5.16", 1234, SHA),
    ("v0.23.3", 1234, SHA),
    ("0.23", 1234, SHA),
    ("0.23.3\n", 1234, SHA),
    # A non-ASCII digit passes the base's release check; only the final parse refuses it.
    ("0.23.1\u0663", 1234, SHA),
    ("0.23.3", 0, SHA),
    ("0.23.3", 10_000_000, SHA),
    ("0.23.3", 1234, SHA.upper()),
    ("0.23.3", 1234, "1A2B3C4"),
    ("0.23.3", 1234, "1a2b3c"),
]
PUSH_ATTEMPTS = [pytest.param("name", name, id=f"name:{name!r}") for name in CONTRACT["notPreviews"] + ADVERSARIAL] + [
    pytest.param("render", args, id=f"render:{args!r}") for args in RENDER_REFUSALS
]
PUSH = {"name": tags.require_preview, "render": lambda args: tags.render(*args)}


@pytest.mark.parametrize(("kind", "value"), PUSH_ATTEMPTS)
def test_no_release_or_alias_name_is_ever_pushable(kind, value):
    with pytest.raises(tags.PreviewTagError):
        PUSH[kind](value)


@pytest.mark.parametrize("example", CONTRACT["previews"], ids=lambda example: example["tag"])
def test_require_preview_returns_the_parsed_tag(example):
    assert tags.require_preview(example["tag"]) == tags.parse(example["tag"])


SLIM = [example for example in CONTRACT["previews"] if example["arch"] is None and not example["desktop"]]


def full_sha(commit):
    """A 40-hex head SHA that starts with the example's 7-hex commit."""
    return (commit + "deadbeef" * 5)[:40]


@pytest.mark.parametrize("example", SLIM, ids=lambda example: example["tag"])
def test_render_round_trips_and_derives_variants(example):
    assert tags.render(example["base"], example["pr"], full_sha(example["commit"])) == example["tag"]
    assert tags.render(example["base"], example["pr"], example["commit"]) == example["tag"]

    slim = example["tag"]
    names = tags.family(slim)
    assert names == (
        slim,
        f"{slim}-desktop",
        f"{slim}-amd64",
        f"{slim}-arm64",
        f"{slim}-amd64-desktop",
        f"{slim}-arm64-desktop",
    )
    listed = {other["tag"] for other in CONTRACT["previews"] if other["tag"].startswith(slim)}
    assert listed <= set(names)
    assert all(tags.family(name) == names for name in names)


@pytest.mark.parametrize("example", CONTRACT["previews"], ids=lambda example: example["tag"])
def test_every_contract_preview_belongs_to_the_family_of_its_slim_tag(example):
    names = tags.family(example["tag"])

    assert names[:1] == (tags.render(example["base"], example["pr"], example["commit"]),)
    assert example["tag"] in names


@pytest.mark.parametrize("name", CONTRACT["notPreviews"] + ADVERSARIAL)
def test_family_refuses_a_name_that_is_not_a_preview(name):
    with pytest.raises(tags.PreviewTagError):
        tags.family(name)


# A SHA whose first seven characters still make a valid tag: only the input check refuses it.
@pytest.mark.parametrize(
    "sha",
    [
        SHA[:10],
        SHA[:39],
        SHA + "e",
        SHA[:7] + SHA[7:].upper(),
        SHA[:7] + "g" * 33,
        SHA[:7] + "\n",
        SHA + "\n",
    ],
)
def test_render_refuses_a_sha_that_is_not_40_or_7_lowercase_hex(sha):
    with pytest.raises(tags.PreviewTagError, match="commit SHA"):
        tags.render("0.23.3", 1234, sha)


# Bases the final name check would also refuse; the input check names the base.
@pytest.mark.parametrize("base", ["0.23.3-desktop", "2026.5.16", "v0.23.3", "0.23", "0.23.3\n", "01.2.3", ""])
def test_render_names_an_invalid_base_release(base):
    with pytest.raises(tags.PreviewTagError, match="base release"):
        tags.render(base, 1234, SHA)


@pytest.mark.parametrize("pr", [0, -1, 10_000_000, True, "1234", 12.0])
def test_render_names_an_invalid_pr_number(pr):
    with pytest.raises(tags.PreviewTagError, match="PR number"):
        tags.render("0.23.3", pr, SHA)


@pytest.mark.parametrize("example", CONTRACT["previews"], ids=lambda example: example["tag"])
def test_no_preview_name_passes_a_release_check(example):
    for name in (example["tag"], *tags.family(example["tag"])):
        assert STABLE_TAG_RE.fullmatch(name) is None
        assert version_from_tag(name) is None
        assert parse_attempt_ref(name) is None
        assert parse_marker_ref(name) is None
        assert not is_canary_tag(name)
        assert not is_commit_tag(name)
        assert tag_kind(name) is None
        assert release_version(name) is None
        with pytest.raises(DockerReleaseError):
            require_release_image_tag(name)

"""Preview tags share Docker Hub's ``nousresearch/hermes-agent`` with releases: people reading the
Docker docs are told what a preview tag is.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DOCS = ROOT / "apps/docs/content"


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

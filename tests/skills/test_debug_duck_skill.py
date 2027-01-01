"""Contract checks for the debug-duck coaching skill.

The skill is prose for the model, so most of it can only be judged by review.
What *can* be pinned mechanically is the contract it promises: refusals stay
self-contained, direct fixes need consent, the scratch path follows the active
profile, retention is never promised on a fixed clock, permissions are
POSIX-scoped, and a stuck user escalates to the hint ladder instead of being
dropped. Every assertion below started as a review finding — keep them that
way instead of snapshotting wording.

Prose checks live here; frontmatter, size, path and related_skills hygiene are
covered repo-wide by tests/skills/test_authoring_standards.py.
"""

import re
from pathlib import Path

import pytest
import hermes_yaml as yaml

REPO = Path(__file__).resolve().parents[2]
SKILL = REPO / "skills/software-development/debug-duck/SKILL.md"
NEGATION = re.compile(r"\b(?:not|never|no|lest)\b|n't\b", re.IGNORECASE)


@pytest.fixture(scope="module")
def body() -> str:
    return SKILL.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def frontmatter(body: str) -> dict:
    assert body.startswith("---")
    end = re.search(r"\n---\s*\n", body[3:])
    assert end, "unclosed frontmatter"
    fm = yaml.safe_load(body[3 : end.start() + 3])
    assert isinstance(fm, dict)
    return fm


def section(body: str, title: str) -> str:
    """Return the text under a `## title` heading, up to the next `## `."""
    m = re.search(
        rf"^## {re.escape(title)}\s*$(.*?)(?=^## |\Z)", body, re.MULTILINE | re.DOTALL
    )
    assert m, f"missing section: {title}"
    return m.group(1)


def sentences(text: str) -> list[str]:
    flat = re.sub(r"\s+", " ", text)
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", flat) if s.strip()]


def test_refusals_do_not_borrow_a_safety_review(body: str) -> None:
    safety = section(body, "Safety First")
    mentions = [s for s in sentences(safety) if "systematic-debugging" in s]
    assert mentions, "safety section should name what it does NOT defer to"
    for s in mentions:
        # Any reference to another skill inside Safety must be a denial of a
        # gate it does not have, never a redirect.
        assert NEGATION.search(s), (
            f"safety section redirects instead of refusing: {s!r}"
        )


def test_coaching_contract_is_scoped_not_absolute(body: str) -> None:
    overview = section(body, "Overview")
    assert re.search(r"(while|in a) coaching[^.]*never fix", overview, re.IGNORECASE), (
        "the never-fix contract must be scoped to coaching, or it contradicts "
        "the gateway answer and the direct-fix route"
    )


def test_direct_fix_route_requires_consent(body: str) -> None:
    when = section(body, "When to Use")
    direct = [
        s
        for s in sentences(when)
        if re.search(r"\bfix it directly\b", s, re.IGNORECASE)
    ]
    assert direct, "the trivial-bug route should still exist"
    for s in direct:
        assert re.search(r"\bask\b", s, re.IGNORECASE), (
            f"direct fix without asking contradicts the coaching contract: {s!r}"
        )


def test_scratch_path_follows_the_active_profile(body: str) -> None:
    logging = section(body, "Session Logging")
    assert "runtime environment section" in logging, (
        "the path must be taken from the session, not assumed"
    )
    for line in logging.splitlines():
        if "~/.hermes/cache/scratch" in line:
            assert re.search(r"never (hardcode|assume)", line, re.IGNORECASE), (
                f"hardcoded default home as instruction: {line.strip()!r}"
            )


def test_no_fixed_retention_promise(body: str) -> None:
    logging = section(body, "Session Logging")
    assert re.search(r"idle-based", logging), "cleanup basis must be stated"
    for s in sentences(logging):
        if re.search(r"\b24\s*h", s, re.IGNORECASE):
            assert re.search(r"\bnot\b|\bnever\b|n't\b", s, re.IGNORECASE), (
                f"fixed retention promise resurrected: {s!r}"
            )


def test_session_log_filename_is_reproducible(body: str) -> None:
    logging = section(body, "Session Logging")
    assert "debug-duck-<id>.md" in logging, "log filename pattern must be defined"
    assert "<session>" not in logging.replace("session's", ""), (
        "placeholder must be defined, not left dangling"
    )
    assert re.search(r"<YYYYMMDD-HHMM>-<symptom-slug>", logging), (
        "a fallback id is needed when the runtime reports none"
    )


def test_permissions_are_posix_scoped_everywhere(body: str) -> None:
    hits = [
        line.strip()
        for line in body.splitlines()
        if "600" in line and "chmod" in line or "mode `600`" in line
    ]
    assert len(hits) >= 2, "expected a permissions rule and a checklist item"
    for line in hits:
        assert "POSIX" in line.upper(), (
            f"permissions demanded unconditionally: {line!r}"
        )


def test_checklist_verification_depends_on_outcome(body: str) -> None:
    checklist = section(body, "Verification Checklist")
    items = [
        line for line in checklist.splitlines() if line.strip().startswith("- [ ]")
    ]
    assert items
    wrong = [i for i in items if "wrong assumption" in i]
    assert wrong, "the lesson item must exist"
    for i in wrong:
        assert re.search(r"skipped|or deliberately", i, re.IGNORECASE), (
            f"checklist demands a wrong assumption on non-bug exits: {i!r}"
        )
    log_items = [i for i in items if "log" in i.lower()]
    for i in log_items:
        assert "Exit Conditions" in i, (
            f"log item must point at the exits instead of always requiring a file: {i!r}"
        )


def test_stuck_signal_escalates_instead_of_aborting(body: str) -> None:
    rules = section(body, "Duck Rules")
    ladder = section(body, "Hint Ladder")
    abort = [
        s
        for s in sentences(rules)
        if re.search(r"drop the duck persona", s, re.IGNORECASE)
    ]
    assert abort, "abort rule must exist"
    for s in abort:
        if "I don't know" in s:
            assert NEGATION.search(s), (
                f"'I don't know' must not trigger the persona drop — that is the "
                f"hint ladder's signal (ladder needs 3 failed questions): {s!r}"
            )
    first_para = ladder.strip().split("\n\n")[0]
    assert "I don't know" in first_para, "ladder trigger must cover the stuck answer"
    assert re.search(r"hint", first_para, re.IGNORECASE)


def test_related_skills_point_at_shipped_skills(frontmatter: dict) -> None:
    related = (frontmatter.get("metadata") or {}).get("hermes", {}).get(
        "related_skills"
    ) or []
    assert related, "related_skills must not be empty"
    for name in related:
        matches = list(REPO.glob(f"skills/**/{name}/SKILL.md"))
        assert matches, f"related skill {name!r} does not ship"
        # The body may not silently narrow the list back to one entry.
        referenced = [
            n for n in related if f"`{n}`" in SKILL.read_text(encoding="utf-8")
        ]
        assert referenced, f"no referenced skill from {related!r} appears in the body"

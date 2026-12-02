"""The skill resolver's pure decision layer — term matching, relevance scoring,
trust levels, and the PyYAML-less frontmatter parser. The baseline put this
module at 53%; the scoring is where the trust-boost for UNTRUSTED (-0.5) makes
an untrusted skill nearly unschedulable, and the boundary rules are what keep
a 'go' tag from matching 'going'.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from autoschedule.intelligence.skill_resolver import SkillResolver
from autoschedule.models import SkillTrustLevel, Task, TaskSource, TaskType


@pytest.fixture
def resolver() -> SkillResolver:
    return SkillResolver()


def _task(**overrides) -> Task:
    kwargs = dict(
        project_id="project_1",
        title="work",
        description="a task needing routing",
        source=TaskSource.MANUAL,
        source_reference="manual:1",
    )
    kwargs.update(overrides)
    return Task.create(**kwargs)


def _match(**overrides):
    from autoschedule.intelligence.skill_resolver import SkillMatch

    kwargs = dict(
        skill_name="skill",
        skill_path=Path("/tmp/skill"),
        relevance_score=0.0,
        trust_level=SkillTrustLevel.BUILTIN_TRUSTED,
        description="generic description",
    )
    kwargs.update(overrides)
    return SkillMatch(**kwargs)


# --- the boundary rules --------------------------------------------------------


def test_short_tags_do_not_score_on_unrelated_words():
    from autoschedule.intelligence.skill_resolver import SkillResolver as R

    assert R._text_mentions("go", "we are going there") is False
    assert R._text_mentions("go", "the algorithm runs") is False
    assert R._text_mentions("r", "for this task") is False
    assert R._text_mentions("go", "use go today") is True


def test_multi_word_terms_match_spelling_variants():
    from autoschedule.intelligence.skill_resolver import SkillResolver as R

    assert R._text_mentions("code-review", "please do a code review") is True
    assert R._text_mentions("code review", "the code_review skill") is True
    assert R._text_mentions("code review", "codereview") is False


def test_empty_or_punctuation_terms_never_match():
    from autoschedule.intelligence.skill_resolver import SkillResolver as R

    assert R._text_mentions("", "anything") is False
    assert R._text_mentions("  ---  ", "anything") is False


# --- relevance scoring -----------------------------------------------------------


def test_tag_and_category_hits_add_exactly_the_documented_amounts(resolver):
    base = resolver._calculate_relevance(_match(tags=[]), _task())
    tagged = resolver._calculate_relevance(_match(tags=["work"]), _task())

    assert tagged - base == pytest.approx(0.2)

    category_only = resolver._calculate_relevance(
        _match(category="routing"), _task(description="routing")
    )
    no_category = resolver._calculate_relevance(
        _match(category="routing"), _task(description="other")
    )

    assert category_only - no_category == pytest.approx(0.3)


def test_untrusted_skill_is_penalized_not_boosted(resolver):
    trusted = resolver._calculate_relevance(
        _match(trust_level=SkillTrustLevel.BUILTIN_TRUSTED), _task()
    )
    untrusted = resolver._calculate_relevance(
        _match(trust_level=SkillTrustLevel.UNTRUSTED), _task()
    )

    # +0.2 vs -0.5: the whole 0.7 spread is a trust DECISION, not a rounding.
    assert untrusted < trusted
    assert trusted - untrusted == pytest.approx(0.7)


def test_the_trust_ladder_is_ordered(resolver):
    task = _task()
    scores = {
        level: resolver._calculate_relevance(_match(trust_level=level), task)
        for level in (
            SkillTrustLevel.BUILTIN_TRUSTED,
            SkillTrustLevel.USER_APPROVED,
            SkillTrustLevel.VERIFIED_THIRD_PARTY,
            SkillTrustLevel.UNKNOWN,
            SkillTrustLevel.UNTRUSTED,
        )
    }

    assert (
        scores[SkillTrustLevel.BUILTIN_TRUSTED]
        > scores[SkillTrustLevel.USER_APPROVED]
        > scores[SkillTrustLevel.VERIFIED_THIRD_PARTY]
        > scores[SkillTrustLevel.UNKNOWN]
        > scores[SkillTrustLevel.UNTRUSTED]
    )


def test_relevance_is_capped_at_one(resolver):
    match = _match(
        tags=["work", "routing", "task", "needing"],
        category="work",
        description="work routing task needing more words",
        trust_level=SkillTrustLevel.BUILTIN_TRUSTED,
    )

    score = resolver._calculate_relevance(
        match, _task(), {"languages": ["skill"], "frameworks": ["skill"]}
    )

    assert score == 1.0


def test_project_language_context_boosts(resolver):
    plain = resolver._calculate_relevance(_match(tags=["python"]), _task())
    contextualized = resolver._calculate_relevance(
        _match(tags=["python"]), _task(), {"languages": ["python"]}
    )

    assert contextualized - plain == pytest.approx(0.3)


# --- fuzzy name matching ----------------------------------------------------------


def test_fuzzy_matching_ignores_separator_spelling(resolver):
    assert resolver._fuzzy_match("code-review", "code_review") is True
    assert resolver._fuzzy_match("Code Review", "code review") is True


def test_fuzzy_matching_rejects_unrelated_names(resolver):
    assert resolver._fuzzy_match("database", "gardening") is False


# --- tag extraction -----------------------------------------------------------------


def test_tags_from_frontmatter_list_and_string(resolver):
    # The method builds a set internally but returns a LIST.
    assert set(resolver._extract_tags("body", {"tags": ["a", "b"]})) == {"a", "b"}
    assert resolver._extract_tags("body", {"tags": "solo"}) == ["solo"]


def test_header_tags_are_lowercased_and_hyphenated(resolver):
    content = "## Getting Started\nprose\n## API Design\nmore\n"

    tags = resolver._extract_tags(content, {})

    assert set(tags) == {"getting-started", "api-design"}


def test_tags_are_deduplicated_across_sources(resolver):
    content = "## Testing\nprose\n"

    tags = resolver._extract_tags(content, {"tags": ["Testing", "other"]})

    # MEASURED: only HEADER tags are lowercased; the frontmatter 'Testing'
    # keeps its case, so the exact-string dedup leaves both spellings —
    # {'Testing', 'testing'}. A case-insensitive merge would be the fix; the
    # behavior (and the double spelling it can produce) is pinned here.
    assert set(tags) == {"Testing", "testing", "other"}


# --- frontmatter parsing (the PyYAML-less fallback) ------------------------------


def test_frontmatter_fallback_parses_flat_keys(resolver, monkeypatch):
    """The venv has no PyYAML — the fallback IS the live path here."""
    monkeypatch.setitem(sys.modules, "yaml", None)

    data = resolver._parse_frontmatter(
        "name: demo\ndescription: 'quoted value'\n# comment\nnot a pair\n"
    )

    assert data["name"] == "demo"
    assert data["description"] == "quoted value"
    assert len(data) == 2  # comments and non-pairs skipped


def test_frontmatter_fallback_parses_inline_lists(resolver, monkeypatch):
    monkeypatch.setitem(sys.modules, "yaml", None)

    data = resolver._parse_frontmatter("tags: [alpha, 'beta', 'gamma', delta]\n")

    assert data["tags"] == ["alpha", "beta", "gamma", "delta"]


def test_frontmatter_fallback_parses_nested_flat(resolver, monkeypatch):
    """MEASURED, NOT THE DOCSTRING: the flat reader parses a nested block as
    PLAT entries ('nested': '', 'child': '1') — the docstring promises {}
    rather than a wrong parse. That is a documented-vs-actual deviation, and
    since the value is harmless for this resolver (it reads only flat keys)
    the behavior is pinned here and the deviation is reported."""
    monkeypatch.setitem(sys.modules, "yaml", None)

    data = resolver._parse_frontmatter("nested:\n  child: 1\n")

    assert data == {"nested": "", "child": "1"}


# --- trust level ----------------------------------------------------------------------


def test_builtin_dir_is_trusted(tmp_path):
    skill_dir = tmp_path / "skills" / "built-in" / "demo"
    skill_dir.mkdir(parents=True)
    resolver = SkillResolver()

    assert (
        resolver._determine_trust_level(skill_dir, {})
        is SkillTrustLevel.BUILTIN_TRUSTED
    )


def test_approval_marker_is_user_approved(tmp_path):
    skill_dir = tmp_path / "elsewhere" / "demo"
    skill_dir.mkdir(parents=True)
    (skill_dir / ".approved").touch()
    resolver = SkillResolver()

    assert (
        resolver._determine_trust_level(skill_dir, {}) is SkillTrustLevel.USER_APPROVED
    )


def test_verified_frontmatter_is_third_party(tmp_path):
    skill_dir = tmp_path / "elsewhere" / "demo"
    skill_dir.mkdir(parents=True)
    resolver = SkillResolver()

    assert (
        resolver._determine_trust_level(skill_dir, {"verified": True})
        is SkillTrustLevel.VERIFIED_THIRD_PARTY
    )


def test_everything_else_is_unknown_not_trusted(tmp_path):
    """The fail-closed default: unknown is the floor, never assumed trusted."""
    skill_dir = tmp_path / "somewhere-unrelated" / "demo"
    skill_dir.mkdir(parents=True)
    resolver = SkillResolver()

    assert resolver._determine_trust_level(skill_dir, {}) is SkillTrustLevel.UNKNOWN

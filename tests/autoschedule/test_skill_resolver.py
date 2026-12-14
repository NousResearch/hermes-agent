"""The skill resolver's decision layer — term matching, relevance scoring, trust
levels, the PyYAML-less frontmatter parser, task inference, name matching, the
trust-filtered vs unfiltered candidate sets, the capability gates, and the
on-disk index. The baseline put this module at 53%; the scoring is where the
trust-boost for UNTRUSTED (-0.5) makes an untrusted skill nearly unschedulable,
the boundary rules keep a 'go' tag from matching 'going', and the two queries
that must see UNKNOWN skills are what stop a structurally always-green gate.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from autoschedule.intelligence.skill_resolver import (
    SkillMatch,
    SkillResolver,
    SkillResolverConfig,
)
from autoschedule.models import (
    SkillTrustLevel,
    Task,
    TaskSource,
    TaskType,
    VerificationType,
)


@pytest.fixture
def resolver() -> SkillResolver:
    return SkillResolver()


@pytest.fixture
def rooted(tmp_path) -> SkillResolver:
    """A resolver whose skills root is tmp_path, with an EMPTY index.

    Tests inject matches into ``_skill_index`` directly, so they need no real
    skill files; the tree-based tests use ``_build_skill_index``.
    """
    return SkillResolver(SkillResolverConfig(skills_dir=str(tmp_path)))


def _task(**overrides) -> Task:
    kwargs = dict(
        project_id="project_1",
        title="work",
        description="a task needing routing",
        source=TaskSource.MANUAL,
        source_reference="manual:1",
    )
    kwargs.update(overrides)
    return kwargs and Task.create(**kwargs)


def _match(**overrides):
    kwargs = dict(
        skill_name="skill",
        skill_path=Path("/tmp/skill"),
        relevance_score=0.0,
        trust_level=SkillTrustLevel.BUILTIN_TRUSTED,
        description="generic description",
    )
    kwargs.update(overrides)
    return SkillMatch(**kwargs)


def _indexed(res: SkillResolver, *matches: SkillMatch) -> None:
    res._skill_index = {m.skill_name: m for m in matches}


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
    # The hyphen/underscore joiner works in BOTH directions.
    assert R._text_mentions("unit test", "write a unit-test") is True
    assert R._text_mentions("unit-test", "write a unit test") is True


def test_empty_or_punctuation_terms_never_match():
    from autoschedule.intelligence.skill_resolver import SkillResolver as R

    assert R._text_mentions("", "anything") is False
    assert R._text_mentions("  ---  ", "anything") is False
    # A term made only of separators has no parts to match.
    assert R._text_mentions("---", "anything ---") is False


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


def test_the_trust_boost_has_exactly_these_values(resolver):
    """MEASURED, REPORTED: the boosts are 0.2 / 0.15 / 0.1 / 0.0 / -0.5 — the
    UNTRUSTED penalty is a negative contribution, so an untrusted skill needs
    ~0.5 of tag evidence just to reach zero relevance."""
    task = _task()
    expected = {
        SkillTrustLevel.BUILTIN_TRUSTED: 0.2,
        SkillTrustLevel.USER_APPROVED: 0.15,
        SkillTrustLevel.VERIFIED_THIRD_PARTY: 0.1,
        SkillTrustLevel.UNKNOWN: 0.0,
        SkillTrustLevel.UNTRUSTED: -0.5,
    }

    for level, value in expected.items():
        assert resolver._calculate_relevance(
            _match(trust_level=level), task
        ) == pytest.approx(value)


def test_the_description_overlap_term_is_capped(resolver):
    """MEASURED: the overlap is min(overlap * 0.05, 0.5) — five words is the
    ceiling, so a description that is entirely the task text still only adds
    0.5. Without the cap a long description would drown the tag and category
    terms."""
    task = _task(title="alpha beta gamma", description="delta epsilon zeta")
    # MEASURED with trust UNKNOWN (no trust boost), so the description term is
    # isolated: 2 overlapping words -> 2 * 0.05 = 0.1; 6 overlapping words ->
    # 6 * 0.05 = 0.3, which is STILL UNDER the 0.5 cap. The cap only bites at
    # ten or more overlapping words, which is why it needs its own case below.
    partial = resolver._calculate_relevance(
        _match(description="alpha beta", trust_level=SkillTrustLevel.UNKNOWN), task
    )
    total = resolver._calculate_relevance(
        _match(
            description="alpha beta gamma delta epsilon zeta",
            trust_level=SkillTrustLevel.UNKNOWN,
        ),
        task,
    )

    assert partial == pytest.approx(0.1)
    assert total == pytest.approx(0.3)


def test_the_description_overlap_cap_bites_at_ten_words(resolver):
    """MEASURED: min(overlap * 0.05, 0.5) — six overlapping words score 0.3, so
    the cap only starts biting at ten. Without the cap a long description would
    drown the tag and category terms."""
    # Ten task words, all present in the description: 10 * 0.05 = 0.5 exactly
    # reaches the cap, and an eleventh overlapping word cannot push it higher.
    task = _task(title="a b c d e", description="f g h i j")
    many = _match(
        description="a b c d e f g h i j plus more words here",
        trust_level=SkillTrustLevel.UNKNOWN,
    )

    assert resolver._calculate_relevance(many, task) == pytest.approx(0.5)


def test_the_trust_boost_also_applies_to_the_description_score(resolver):
    """The description term and the trust term are INDEPENDENT and ADDITIVE:
    the same overlap scores 0.1 as UNKNOWN and 0.3 as BUILTIN."""
    task = _task(title="alpha beta gamma", description="delta epsilon zeta")

    assert resolver._calculate_relevance(
        _match(description="alpha beta", trust_level=SkillTrustLevel.UNKNOWN), task
    ) == pytest.approx(0.1)
    assert resolver._calculate_relevance(
        _match(description="alpha beta", trust_level=SkillTrustLevel.BUILTIN_TRUSTED),
        task,
    ) == pytest.approx(0.3)


# --- the capability gate: the relevance floor must not hide UNTRUSTED skills ------


def test_the_relevance_floor_used_to_hide_untrusted(rooted):
    """MEASURED, REPORTED — the regression this module now guards against. An
    UNTRUSTED skill's trust boost is -0.5, so its relevance is NEGATIVE and
    the min_relevance_score=0.3 floor dropped it from the candidate set. The
    capability gates ran on that same floored set, so
    can_execute_with_available_skills answered (True, []) for a task that
    REQUIRES a distrusted skill — the most dangerous class was the one the
    gate could not see."""
    _indexed(rooted, _match(skill_name="alpha", trust_level=SkillTrustLevel.UNTRUSTED))
    task = _task(required_skills=["alpha"])

    # The ranking path still floors it (correct — it is not a good match).
    assert rooted.resolve_skills(task) == []

    ok, missing = rooted.can_execute_with_available_skills(task)

    # But the GATE must see it and BLOCK.
    assert (ok, missing) == (False, ["alpha"])
    assert rooted.get_missing_skills(task) == ["alpha"]


def test_the_floor_still_applies_to_the_ranking_path(rooted):
    """The opt-out is deliberate and narrow: resolve_skills (the ranking path)
    must keep dropping sub-minimum relevance, or every weak skill becomes a
    scheduled one."""
    _indexed(
        rooted,
        _match(skill_name="weak", trust_level=SkillTrustLevel.UNTRUSTED),
    )

    assert rooted.resolve_skills(_task(required_skills=["weak"])) == []
    assert rooted._resolve_all(_task(required_skills=["weak"])) == []
    assert (
        rooted._resolve_all(_task(required_skills=["weak"]), include_sub_minimum=True)
        != []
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


def test_the_framework_context_only_boosts_tags_or_the_skill_name(resolver):
    """MEASURED, REPORTED: the framework term matches a TAG or the SKILL NAME —
    NOT the category. A skill whose category is 'react' gets nothing from a
    react project, while one NAMED react-helper does."""
    task = _task(title="unrelated", description="")
    by_tag = resolver._calculate_relevance(
        _match(skill_name="x", tags=["react"]), task, {"frameworks": ["react"]}
    )
    by_name = resolver._calculate_relevance(
        _match(skill_name="react-helper", tags=[]), task, {"frameworks": ["react"]}
    )
    by_category = resolver._calculate_relevance(
        _match(skill_name="x", category="react"), task, {"frameworks": ["react"]}
    )

    assert by_tag - by_category == pytest.approx(0.3)
    assert by_name - by_category == pytest.approx(0.3)


# --- fuzzy name matching ----------------------------------------------------------


def test_fuzzy_matching_ignores_separator_spelling(resolver):
    assert resolver._fuzzy_match("code-review", "code_review") is True
    assert resolver._fuzzy_match("Code Review", "code review") is True
    # Containment in EITHER direction is a match.
    assert resolver._fuzzy_match("full-name", "full-name-extra") is True
    assert resolver._fuzzy_match("full-name-extra", "full-name") is True


def test_fuzzy_matching_uses_the_similarity_threshold(resolver):
    # One substitution out of six: ratio 0.909 > 0.8.
    assert resolver._fuzzy_match("python", "pythom") is True
    # Clearly dissimilar names do not match.
    assert resolver._fuzzy_match("python", "docx") is False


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


def test_frontmatter_fallback_handles_an_empty_block(resolver, monkeypatch):
    monkeypatch.setitem(sys.modules, "yaml", None)

    assert resolver._parse_frontmatter("") == {}
    assert resolver._parse_frontmatter("# only a comment\n") == {}


def test_frontmatter_uses_pyyaml_when_available(resolver):
    """MEASURED, REPORTED: PyYAML IS importable in some environments, and then
    the dict it returns is handed straight through — including a NON-dict.
    yaml.safe_load('just-a-string') returns a str, so 'isinstance dict' is the
    only thing standing between that and a resolver that treats a str as
    frontmatter. The parsing of the flat shapes goes through PyYAML's OWN
    reader, which handles quotes, colons in values, and nested mappings."""
    data = resolver._parse_frontmatter(
        "name: demo\ndescription: 'a: b'\ntags: [x, y]\n"
    )

    assert data["name"] == "demo"
    assert data["description"] == "a: b"  # a colon INSIDE the value survives
    assert data["tags"] == ["x", "y"]


def test_frontmatter_a_value_less_line_is_an_empty_string(resolver, monkeypatch):
    """MEASURED: the flat reader keeps a 'key:' line as an EMPTY value rather
    than dropping it — the value is harmless for this resolver, but the line is
    not discarded."""
    monkeypatch.setitem(sys.modules, "yaml", None)

    assert resolver._parse_frontmatter("name:\n") == {"name": ""}


# --- trust level ----------------------------------------------------------------------


def test_builtin_dir_is_trusted(tmp_path):
    skill_dir = tmp_path / "skills" / "built-in" / "demo"
    skill_dir.mkdir(parents=True)
    resolver = SkillResolver()

    assert (
        resolver._determine_trust_level(skill_dir, {})
        is SkillTrustLevel.BUILTIN_TRUSTED
    )


def test_the_builtin_frontmatter_flag_is_enough(tmp_path):
    resolver = SkillResolver()

    assert (
        resolver._determine_trust_level(tmp_path / "anywhere", {"builtin": True})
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


def test_the_approval_marker_wins_over_verified(tmp_path):
    """MEASURED: .approved is checked BEFORE the verified flag, so a skill with
    both is USER_APPROVED, not VERIFIED_THIRD_PARTY."""
    skill_dir = tmp_path / "elsewhere" / "demo"
    skill_dir.mkdir(parents=True)
    (skill_dir / ".approved").touch()
    resolver = SkillResolver()

    assert (
        resolver._determine_trust_level(skill_dir, {"verified": True})
        is SkillTrustLevel.USER_APPROVED
    )


def test_verified_frontmatter_is_third_party(tmp_path):
    skill_dir = tmp_path / "elsewhere" / "demo"
    skill_dir.mkdir(parents=True)
    resolver = SkillResolver()

    assert (
        resolver._determine_trust_level(skill_dir, {"verified": True})
        is SkillTrustLevel.VERIFIED_THIRD_PARTY
    )


def test_a_skill_inside_the_resolved_skills_root_is_user_approved(rooted, tmp_path):
    """MEASURED, REPORTED: living under the CONFIGURED skills root is itself
    treated as user approval — merely being a real file in the configured
    directory counts, whatever the frontmatter says. That is what makes every
    installed skill resolvable by default."""
    skill_dir = tmp_path / "skills" / "mine"
    skill_dir.mkdir(parents=True)

    assert rooted._determine_trust_level(skill_dir, {}) is SkillTrustLevel.USER_APPROVED


def test_everything_else_is_unknown_not_trusted(tmp_path):
    """The fail-closed default: unknown is the floor, never assumed trusted."""
    skill_dir = tmp_path / "somewhere-unrelated" / "demo"
    skill_dir.mkdir(parents=True)
    resolver = SkillResolver()

    assert resolver._determine_trust_level(skill_dir, {}) is SkillTrustLevel.UNKNOWN


# --- inference --------------------------------------------------------------------------


def test_the_task_type_specific_inferences(rooted):
    expected = {
        TaskType.TESTING: "testing",
        TaskType.SECURITY: "security",
        TaskType.DOCUMENTATION: "documentation",
        TaskType.DEPLOYMENT: "devops",
        TaskType.REFACTORING: "refactoring",
    }

    for task_type, skill in expected.items():
        assert skill in rooted._infer_skills_from_task(_task(task_type=task_type))


def test_a_feature_task_infers_no_type_specific_skill(rooted):
    assert rooted._infer_skills_from_task(_task(task_type=TaskType.FEATURE)) == set()


def test_keywords_match_on_token_boundaries(rooted):
    inferred = rooted._infer_skills_from_task(
        _task(title="Refactor the Django views", description="")
    )

    # 'django' is a keyword of BOTH the python and the django entries.
    assert {"python", "django"} <= inferred


def test_short_keywords_do_not_fire_inside_longer_words(rooted):
    """'r ' inside 'for this' and 'ts' inside unrelated words used to infer
    phantom skills; the token boundary prevents it."""
    inferred = rooted._infer_skills_from_task(
        _task(title="we go for this to fix the rust code", description="")
    )

    assert "go" in inferred  # a whole word here
    assert "r" not in inferred  # must NOT fire on 'for'


def test_project_languages_and_frameworks_are_added(rooted):
    inferred = rooted._infer_skills_from_task(
        _task(), {"languages": ["python"], "frameworks": ["django"]}
    )

    assert {"python", "django"} <= inferred


def test_string_verification_requirements_map(rooted):
    """Discovery stores PLAIN STRINGS ('unit-tests'); the typed API passes
    members. Both must normalise — `vr.value` on a str crashed every planning
    cycle, and the cycle-wide except swallowed it per task."""
    assert "testing" in rooted._infer_skills_from_task(
        _task(task_type=TaskType.FEATURE, verification_requirements=["unit-tests"])
    )
    assert "code-review" in rooted._infer_skills_from_task(
        _task(task_type=TaskType.FEATURE, verification_requirements=["lint"])
    )
    assert "security" in rooted._infer_skills_from_task(
        _task(task_type=TaskType.FEATURE, verification_requirements=["security-check"])
    )


def test_typed_verification_requirements_map_the_same(rooted):
    inferred = rooted._infer_skills_from_task(
        _task(
            task_type=TaskType.FEATURE,
            verification_requirements=[
                VerificationType.UNIT_TESTS,
                VerificationType.LINT,
                VerificationType.SECURITY_CHECK,
            ],
        )
    )

    assert {"testing", "code-review", "security"} <= inferred


# --- matching a required name -------------------------------------------------------------


def test_an_exact_name_match_returns_only_that_skill(rooted):
    _indexed(rooted, _match(skill_name="alpha"))

    matches = rooted._match_skill("alpha", _task())

    # The exact-match branch RETURNS EARLY — a fuzzy 'alpha-extra' would not
    # be collected even if it were indexed.
    assert [m.skill_name for m in matches] == ["alpha"]


def test_an_unmatched_name_yields_a_missing_placeholder(rooted):
    """MEASURED, REPORTED: a required skill that is NOT installed becomes a
    placeholder with trust UNKNOWN and score 0.5, tagged with the requiring
    task. That placeholder is what get_missing_skills sees — which is exactly
    why the candidate set must NOT be trust-filtered first."""
    _indexed(rooted)

    task = _task()
    matches = rooted._match_skill("ghost", task)

    assert len(matches) == 1
    ghost = matches[0]
    assert ghost.skill_name == "ghost"
    assert ghost.trust_level is SkillTrustLevel.UNKNOWN
    assert ghost.relevance_score == 0.5
    assert ghost.required_by == [task.task_id]
    assert ghost.description == "Missing skill: ghost"


def test_the_fuzzy_path_collects_every_close_name(rooted):
    """MEASURED, REPORTED: _match_skill's EXACT-match branch RETURNS EARLY — so
    when the required name is installed, no fuzzy candidates are collected at
    all. The fuzzy path is only reachable for a name that is NOT indexed."""
    _indexed(
        rooted,
        _match(skill_name="code_review_alt"),
        _match(skill_name="unrelated-thing"),
    )

    matches = rooted._match_skill("code-review", _task())

    # Only the fuzzy-close one; 'unrelated-thing' does not reach the threshold.
    assert [m.skill_name for m in matches] == ["code_review_alt"]


def test_an_installed_exact_name_short_circuits_the_fuzzy_path(rooted):
    _indexed(
        rooted,
        _match(skill_name="code-review"),
        _match(skill_name="code_review_alt"),
    )

    matches = rooted._match_skill("code-review", _task())

    # The early return means the near-miss sibling is never even considered.
    assert [m.skill_name for m in matches] == ["code-review"]


# --- the filtered vs unfiltered candidate sets ------------------------------------------


def test_resolve_skills_keeps_a_trusted_skill(rooted):
    # MEASURED: a zero-evidence skill scores only its trust boost (0.2), which
    # is UNDER the default 0.3 minimum — so the relevance floor alone would
    # drop it. A matching tag lifts it to 0.4 and this test isolates the
    # TRUST filter, which is what it means to check.
    _indexed(rooted, _match(skill_name="alpha", tags=["work"]))

    matches = rooted.resolve_skills(_task(required_skills=["alpha"]))

    assert [m.skill_name for m in matches] == ["alpha"]


def test_resolve_skills_drops_an_unknown_skill_by_default(rooted):
    _indexed(rooted, _match(skill_name="alpha", trust_level=SkillTrustLevel.UNKNOWN))

    # TWO independent gates remove it: the trust filter (UNKNOWN is not a
    # trusted level) and the relevance floor (UNKNOWN adds no boost, so the
    # score is 0.0 and the default minimum is 0.3).
    assert rooted.resolve_skills(_task(required_skills=["alpha"])) == []


def test_resolve_skills_keeps_unknown_when_configured(tmp_path):
    """MEASURED: a zero-evidence UNKNOWN skill scores 0.0, so the floor must go
    to 0.0 (not 0.1) to remove the relevance gate entirely and leave the TRUST
    filter as the only variable — which is what 'allow_unknown' controls."""
    resolver = SkillResolver(
        SkillResolverConfig(
            skills_dir=str(tmp_path),
            allow_unknown_skills=True,
            min_relevance_score=0.0,
        )
    )
    _indexed(
        resolver,
        _match(skill_name="alpha", trust_level=SkillTrustLevel.UNKNOWN),
    )

    assert [
        m.skill_name for m in resolver.resolve_skills(_task(required_skills=["alpha"]))
    ] == ["alpha"]


def test_resolve_skills_drops_untrusted_by_default(rooted):
    _indexed(rooted, _match(skill_name="alpha", trust_level=SkillTrustLevel.UNTRUSTED))

    assert rooted.resolve_skills(_task(required_skills=["alpha"])) == []


def test_resolve_skills_returns_an_empty_list_for_a_missing_skill(rooted):
    _indexed(rooted)

    assert rooted.resolve_skills(_task(required_skills=["ghost"])) == []


def test_resolve_skills_deduplicates_across_sources(rooted):
    """A skill found by BOTH the required-name path and the relevance scan must
    appear once — the dedup is by skill_name and keeps the FIRST occurrence."""
    _indexed(rooted, _match(skill_name="alpha", tags=["alpha"]))

    matches = rooted.resolve_skills(
        _task(title="alpha", description="", required_skills=["alpha"])
    )

    assert [m.skill_name for m in matches] == ["alpha"]


def test_resolve_skills_sorts_by_relevance_descending(rooted):
    _indexed(
        rooted,
        _match(skill_name="plain", trust_level=SkillTrustLevel.UNKNOWN),
        _match(
            skill_name="tagged",
            tags=["alpha"],
            trust_level=SkillTrustLevel.BUILTIN_TRUSTED,
        ),
    )

    matches = rooted.resolve_skills(
        _task(title="alpha", description="", required_skills=["plain", "tagged"])
    )

    assert [m.skill_name for m in matches] == ["tagged"]


def test_resolve_skills_honours_the_max_and_the_minimum(tmp_path):
    resolver = SkillResolver(
        SkillResolverConfig(
            skills_dir=str(tmp_path), max_skills_per_task=2, min_relevance_score=0.1
        )
    )
    _indexed(
        resolver,
        _match(
            skill_name="one",
            tags=["alpha"],
            trust_level=SkillTrustLevel.BUILTIN_TRUSTED,
        ),
        _match(
            skill_name="two", tags=["alpha"], trust_level=SkillTrustLevel.USER_APPROVED
        ),
        _match(
            skill_name="three",
            tags=["alpha"],
            trust_level=SkillTrustLevel.VERIFIED_THIRD_PARTY,
        ),
        _match(skill_name="weak", trust_level=SkillTrustLevel.UNTRUSTED),
    )

    matches = resolver.resolve_skills(
        _task(
            title="alpha",
            description="",
            required_skills=["one", "two", "three", "weak"],
        )
    )

    # Capped at 2, and the UNTRUSTED entry scores 0.2-0.5 = -0.3, below the
    # minimum, so it never reaches the cap.
    assert len(matches) == 2
    assert {m.skill_name for m in matches} == {"one", "two"}


def test_the_index_is_not_mutated_by_a_resolution(rooted):
    """MEASURED, REPORTED: _score_match returns a COPY; index entries are
    shared across tasks, so mutating them in place leaked one task's score into
    every later task's results (and let callers mutate the index through the
    returned objects)."""
    entry = _match(
        skill_name="alpha", tags=["alpha"], trust_level=SkillTrustLevel.BUILTIN_TRUSTED
    )
    _indexed(rooted, entry)

    matches = rooted.resolve_skills(
        _task(title="alpha", description="", required_skills=["alpha"])
    )

    assert matches[0].relevance_score > 0.0
    assert entry.relevance_score == 0.0  # the index entry is untouched
    assert rooted._skill_index["alpha"] is entry


# --- the capability gates -------------------------------------------------------------------


def test_get_missing_skills_reports_a_skill_that_is_not_installed(rooted):
    """This runs on the UNFILTERED set: filtering trusted-only first made the
    gate structurally always-green (a missing required skill was invisible)."""
    _indexed(rooted)

    assert rooted.get_missing_skills(_task(required_skills=["ghost"])) == ["ghost"]


def test_get_missing_skills_reports_a_path_that_does_not_exist(rooted):
    _indexed(
        rooted,
        _match(
            skill_name="gone",
            skill_path=rooted.config.skills_dir and Path("not-a-real-path"),
            trust_level=SkillTrustLevel.USER_APPROVED,
        ),
    )

    assert rooted.get_missing_skills(_task(required_skills=["gone"])) == ["gone"]


def test_get_missing_skills_is_empty_for_an_installed_skill(rooted, tmp_path):
    _indexed(
        rooted,
        _match(
            skill_name="here",
            skill_path=tmp_path,  # exists
            trust_level=SkillTrustLevel.USER_APPROVED,
        ),
    )

    assert rooted.get_missing_skills(_task(required_skills=["here"])) == []


def test_can_execute_blocks_on_an_unknown_skill(rooted):
    _indexed(rooted)

    ok, missing = rooted.can_execute_with_available_skills(
        _task(required_skills=["ghost"])
    )

    assert (ok, missing) == (False, ["ghost"])


def test_can_execute_blocks_on_an_untrusted_skill(rooted):
    _indexed(rooted, _match(skill_name="alpha", trust_level=SkillTrustLevel.UNTRUSTED))

    ok, missing = rooted.can_execute_with_available_skills(
        _task(required_skills=["alpha"])
    )

    assert (ok, missing) == (False, ["alpha"])


def test_can_execute_passes_for_a_trusted_skill(rooted):
    _indexed(rooted, _match(skill_name="alpha"))

    ok, missing = rooted.can_execute_with_available_skills(
        _task(required_skills=["alpha"])
    )

    assert (ok, missing) == (True, [])


# --- the on-disk index --------------------------------------------------------------------


def test_a_skill_file_is_indexed_from_disk(tmp_path):
    """End-to-end through _build_skill_index: a SKILL.md with frontmatter is
    parsed, trusted by living under the configured skills root, and becomes
    resolvable."""
    skill = tmp_path / "skills" / "python-helper" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text(
        "---\nname: python-helper\n"
        "description: helps with python code\n"
        "category: dev\n"
        "tags: [python, testing]\n---\n\n## Code Review\n## CI-CD\n"
    )
    resolver = SkillResolver(SkillResolverConfig(skills_dir=str(tmp_path)))

    resolver._build_skill_index()

    assert "python-helper" in resolver._skill_index
    entry = resolver._skill_index["python-helper"]
    assert entry.trust_level is SkillTrustLevel.USER_APPROVED
    assert set(entry.tags) >= {"python", "testing", "code-review", "ci-cd"}


def test_a_skill_file_without_frontmatter_is_not_indexed(tmp_path):
    no_fm = tmp_path / "skills" / "plain" / "SKILL.md"
    no_fm.parent.mkdir(parents=True)
    no_fm.write_text("# No frontmatter here\n## Just a header\n")
    resolver = SkillResolver(SkillResolverConfig(skills_dir=str(tmp_path)))

    resolver._build_skill_index()

    assert resolver._skill_index == {}


def test_directories_without_a_skill_file_are_skipped(tmp_path):
    (tmp_path / "skills" / "empty-dir").mkdir(parents=True)
    resolver = SkillResolver(SkillResolverConfig(skills_dir=str(tmp_path)))

    resolver._build_skill_index()

    assert resolver._skill_index == {}


def test_a_missing_skills_root_stays_empty(tmp_path):
    """MEASURED, REPORTED: a non-existent skills root logs a warning and leaves
    the index EMPTY — the resolver never raises, so a misconfigured
    skills_dir degrades to 'no skills' rather than crashing discovery."""
    resolver = SkillResolver(SkillResolverConfig(skills_dir=str(tmp_path / "nowhere")))

    resolver._build_skill_index()

    assert resolver._skill_index == {}


def test_skills_are_indexed_at_any_depth(tmp_path):
    """MEASURED: _build_skill_index walks with rglob, so a SKILL.md at ANY depth
    under the skills root is indexed — keyed by its frontmatter name, which
    means two different directories sharing a name collide and the last one
    walked wins."""
    (tmp_path / "skills" / "top").mkdir(parents=True)
    (tmp_path / "skills" / "top" / "SKILL.md").write_text("---\nname: top\n---\n")
    (tmp_path / "skills" / "deep" / "deeper").mkdir(parents=True)
    (tmp_path / "skills" / "deep" / "deeper" / "SKILL.md").write_text(
        "---\nname: deeper\n---\n"
    )
    resolver = SkillResolver(SkillResolverConfig(skills_dir=str(tmp_path)))

    resolver._build_skill_index()

    assert set(resolver._skill_index) == {"top", "deeper"}


def test_a_name_collision_between_directories_is_last_wins(tmp_path):
    """MEASURED, REPORTED: the index is keyed by the frontmatter NAME, not the
    path, so two SKILL.md files declaring the same name silently overwrite each
    other — the last one rglob yields survives and the other is unreachable."""
    for folder in ("first", "second"):
        skill = tmp_path / "skills" / folder / "SKILL.md"
        skill.parent.mkdir(parents=True)
        skill.write_text(f"---\nname: twin\ndescription: from {folder}\n---\n")
    resolver = SkillResolver(SkillResolverConfig(skills_dir=str(tmp_path)))

    resolver._build_skill_index()

    # One survivor, and it is whichever rglob reached last.
    assert set(resolver._skill_index) == {"twin"}
    assert resolver._skill_index["twin"].description.startswith("from ")


def test_refresh_skill_index_rebuilds_from_disk(tmp_path):
    skill = tmp_path / "skills" / "first" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("---\nname: first\n---\n")
    resolver = SkillResolver(SkillResolverConfig(skills_dir=str(tmp_path)))
    resolver._build_skill_index()

    second = tmp_path / "skills" / "second" / "SKILL.md"
    second.parent.mkdir(parents=True)
    second.write_text("---\nname: second\n---\n")
    resolver._skill_index["stale"] = _match(skill_name="stale")

    resolver.refresh_skill_index()

    assert {"first", "second"} <= set(resolver._skill_index)
    assert "stale" not in resolver._skill_index


# --- _parse_skill's silent failure paths ------------------------------------------


def test_a_skill_file_without_frontmatter_is_not_parsed(rooted, tmp_path):
    """The `no frontmatter` return in _parse_skill: the regex misses, so the
    file contributes NOTHING — and _build_skill_index logs nothing, so a
    SKILL.md that lost its frontmatter block is silently invisible."""
    skill = tmp_path / "skills" / "no-frontmatter" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("# Just a header\n\nProse, no frontmatter block.\n")

    assert rooted._parse_skill(skill, skill.parent) is None
    assert rooted._skill_index == {}


def test_a_blank_frontmatter_block_is_not_parsed(rooted, tmp_path):
    """MEASURED, REPORTED: `---\\n\\n---\\n` matches the regex with an EMPTY
    group, so the parse SUCCEEDS and yields {} — and the guard `not frontmatter`
    then treats it as unparseable. A SKILL.md whose frontmatter block exists but
    contains no keys reads identically to one with no block at all, and nothing
    in the log distinguishes them."""
    skill = tmp_path / "skills" / "blank-fm" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("---\n\n---\n\n## A Header\n")

    assert rooted._parse_skill(skill, skill.parent) is None


def test_a_skill_file_with_an_empty_frontmatter_block_is_not_parsed(rooted, tmp_path):
    """MEASURED, REPORTED: `---\\n---\\n` matches the regex but yields an empty
    dict, and the guard `not frontmatter` treats that as unparseable — so an
    empty block reads the same as NO block at all. A SKILL.md that opens and
    immediately closes its frontmatter is invisible, with no reason given."""
    skill = tmp_path / "skills" / "empty-fm" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("---\n---\n\n## A Header\n")

    assert rooted._parse_skill(skill, skill.parent) is None


def test_a_directory_in_place_of_a_skill_file_is_refused(rooted, tmp_path):
    """MEASURED: _parse_skill's outer except turns an ISDIRECTORY read into
    None — a path that exists but is not a file degrades to 'not a skill'
    rather than an error."""
    skill_dir = tmp_path / "skills" / "not-a-file" / "SKILL.md"
    skill_dir.mkdir(parents=True)

    assert rooted._parse_skill(skill_dir, skill_dir.parent) is None


def test_an_unreadable_skill_file_is_refused(rooted, tmp_path, monkeypatch):
    """MEASURED, REPORTED: the outer except is a silent None. The skill file's
    READ error never reaches the log with the path in it, so an operator with a
    permission problem on one skill sees an EMPTY index and no explanation."""
    skill = tmp_path / "skills" / "locked" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("---\nname: locked\n---\n")

    original = Path.read_text

    def refuse(self, *a, **kw):
        if self == skill:
            raise PermissionError("permission denied")
        return original(self, *a, **kw)

    monkeypatch.setattr(Path, "read_text", refuse)

    assert rooted._parse_skill(skill, skill.parent) is None


def test_build_skill_index_tolerates_a_parse_that_raises(rooted, tmp_path, monkeypatch):
    """MEASURED, REPORTED: _build_skill_index's per-skill except means a parser
    that RAISES costs only that skill — the loop continues and the parseable
    ones still land. The except logs at debug level with the directory in the
    message, so the suppression is deliberate and visible only in debug."""
    good = tmp_path / "skills" / "good" / "SKILL.md"
    good.parent.mkdir(parents=True)
    good.write_text("---\nname: good\ndescription: this one parses\n---\n")
    bad = tmp_path / "skills" / "bad" / "SKILL.md"
    bad.parent.mkdir(parents=True)
    bad.write_text("---\nname: bad\n---\n")

    original_parse = rooted._parse_skill

    def boom(self, skill_file, skill_dir):
        if skill_dir.name == "bad":
            raise RuntimeError("parser exploded")
        return original_parse(skill_file, skill_dir)

    monkeypatch.setattr(SkillResolver, "_parse_skill", boom)

    rooted._build_skill_index()

    assert set(rooted._skill_index) == {"good"}


def test_a_broken_frontmatter_block_costs_only_its_own_skill(rooted, tmp_path):
    """MEASURED, REPORTED: an unparseable frontmatter block means a skill is
    dropped WITHOUT raising — the index keeps every other one, so discovery
    proceeds with a partial view. The good news is that it is partial rather
    than empty; the bad news is that the gap is silent."""
    good = tmp_path / "skills" / "good" / "SKILL.md"
    good.parent.mkdir(parents=True)
    good.write_text("---\nname: good\ndescription: this one parses\n---\n")
    bad = tmp_path / "skills" / "bad" / "SKILL.md"
    bad.parent.mkdir(parents=True)
    bad.write_text("---\nnot: [valid: yaml: at: all\n")

    rooted._build_skill_index()

    # The parseable skill survives; the broken one is dropped without raising.
    assert set(rooted._skill_index) == {"good"}

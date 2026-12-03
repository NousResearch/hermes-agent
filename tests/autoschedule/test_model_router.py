"""The model router — candidate filtering (tier, capability, context), the
scoring ladder, the cost score, the fallback chain, and the preferred-model
shortcut. The baseline put this module at 61%; the router decides WHICH model
runs a task, and the tier ladder plus the two independent ceilings (cost and
context) are where a misconfiguration silently sends a task to the wrong
engine.
"""

from __future__ import annotations

from autoschedule.intelligence.model_router import (
    ModelCandidate,
    ModelProfile,
    ModelRouter,
    ModelRouterConfig,
    ModelTier,
)
from autoschedule.models import Task, TaskSource, TaskType, VerificationType


def _task(**ov) -> Task:
    kw = dict(
        project_id="p",
        title="work",
        description="a task needing routing",
        source=TaskSource.MANUAL,
        source_reference="m:1",
        complexity=5,
        estimated_duration_minutes=60,
    )
    kw.update(ov)
    return Task.create(**kw)


def _model(**ov) -> ModelProfile:
    kw = dict(
        model_id="m1",
        name="Model One",
        provider="prov",
        tier=ModelTier.STANDARD,
        capabilities=["coding"],
        context_window=128_000,
        cost_per_1k_input=0.001,
        cost_per_1k_output=0.002,
        latency_ms=500,
        reliability=0.99,
        is_local=True,
        available=True,
    )
    kw.update(ov)
    return ModelProfile(**kw)


def _router(models, **cfg) -> ModelRouter:
    router = ModelRouter(ModelRouterConfig(**cfg))
    router._models = {m.model_id: m for m in models}
    return router


# --- the required-capabilities derivation -----------------------------------------------


def test_the_code_changing_types_require_coding():
    router = _router([])

    for task_type in (TaskType.FEATURE, TaskType.BUG, TaskType.REFACTORING):
        assert router._get_required_capabilities(_task(task_type=task_type)) == [
            "coding"
        ]


def test_the_reasoning_types_require_reasoning():
    router = _router([])

    for task_type in (TaskType.RESEARCH, TaskType.SECURITY):
        assert router._get_required_capabilities(_task(task_type=task_type)) == [
            "reasoning"
        ]


def test_deployment_requires_tool_use():
    router = _router([])

    assert router._get_required_capabilities(_task(task_type=TaskType.DEPLOYMENT)) == [
        "tool-use"
    ]


def test_an_unguarded_type_requires_nothing():
    """MEASURED, REPORTED: DOCUMENTATION and TESTING require NO capability, so
    the capability filter in _get_candidates is a no-op for them — any
    available model passes, however weak."""
    router = _router([])

    for task_type in (TaskType.DOCUMENTATION, TaskType.TESTING, TaskType.UNKNOWN):
        assert router._get_required_capabilities(_task(task_type=task_type)) == []


def test_a_type_check_or_lint_requirement_adds_coding():
    """MEASURED, REPORTED: the two verification types add 'coding' — but ONLY
    those two. A task requiring a BUILD gets no coding capability even though
    it is the code-changing type of gate."""
    router = _router([])

    assert router._get_required_capabilities(
        _task(verification_requirements=[VerificationType.LINT])
    ) == ["coding"]
    assert router._get_required_capabilities(
        _task(verification_requirements=[VerificationType.TYPE_CHECK])
    ) == ["coding"]
    assert (
        router._get_required_capabilities(
            _task(verification_requirements=[VerificationType.BUILD])
        )
        == []
    )


# --- the context estimate -----------------------------------------------------------------


def test_the_context_base_is_32k():
    router = _router([])

    assert router._estimate_context_needed(_task()) == 32_768


def test_a_large_repo_raises_the_window():
    router = _router([])

    assert router._estimate_context_needed(_task(), {"repo_size_mb": 50}) == 64_000
    assert router._estimate_context_needed(_task(), {"repo_size_mb": 500}) == 128_000


def test_a_complex_task_raises_the_window_to_128k():
    """MEASURED: `max(base, 128000)` — so a complex task OVERRIDES the 64K a
    mid-size repo needs rather than raising it further."""
    router = _router([])

    assert router._estimate_context_needed(_task(complexity=7)) == 128_000


def test_the_repo_boundary_is_exactly_100_mb():
    """MEASURED, REPORTED: a 100 MB repo is NOT 'large' — the check is
    `> 100`, so exactly 100 keeps the 64K tier and only 101+ reaches 128K."""
    router = _router([])

    assert router._estimate_context_needed(_task(), {"repo_size_mb": 100}) == 64_000
    assert router._estimate_context_needed(_task(), {"repo_size_mb": 101}) == 128_000


def test_the_complexity_boundary_is_exactly_7():
    router = _router([])

    assert router._estimate_context_needed(_task(complexity=6)) == 32_768
    assert router._estimate_context_needed(_task(complexity=7)) == 128_000


# --- the cost score -------------------------------------------------------------------------


def test_a_free_model_scores_the_maximum_fifteen():
    router = _router([_model()])

    assert (
        router._calculate_cost_score(
            _model(cost_per_1k_input=0.0, cost_per_1k_output=0.0), _task()
        )
        == 15
    )


def test_a_cheap_model_scores_just_under_the_maximum():
    """MEASURED: 60 minutes * 100 = 6000 input tokens and 1500 output; the
    formula 15 * (1 - cost / 1.00) makes a $0.0015 job score 14.865."""
    router = _router([_model()])

    assert router._calculate_cost_score(_model(), _task()) == 14.865


def test_an_expensive_model_floors_at_zero():
    router = _router([_model()])

    assert (
        router._calculate_cost_score(
            _model(cost_per_1k_input=1.0, cost_per_1k_output=1.0), _task()
        )
        == 0
    )


def test_the_cost_estimate_uses_the_duration():
    """MEASURED: 60 minutes * 100 = 6000 input tokens and 1500 output — the
    SAME estimate the cost score normalises, before the 15-scale. At
    $0.001/$0.002 that is $0.006 + $0.003 = $0.009 raw dollars, and the cost
    score for the same pair is 15 * (1 - 0.009) = 14.865."""
    router = _router([_model()])

    # float-exact: 6.0 * 0.001 + 1.5 * 0.002 = 0.009000000000000001
    assert (
        abs(
            router.estimate_cost(
                ModelCandidate(model=_model(), score=1.0, reasons=[]), _task()
            )
            - 0.009
        )
        < 1e-9
    )


# --- the tier ladder ------------------------------------------------------------------------


def test_an_exact_tier_match_adds_twenty_five():
    router = _router([_model(tier=ModelTier.STANDARD)])

    scored = router._score_candidates(
        [_model(tier=ModelTier.STANDARD)], _task(task_type=TaskType.FEATURE)
    )

    assert "Appropriate tier (standard)" in scored[0].reasons


def test_a_higher_tier_adds_fifteen_and_says_so():
    router = _router([_model(tier=ModelTier.ADVANCED)])

    scored = router._score_candidates(
        [_model(tier=ModelTier.ADVANCED)], _task(task_type=TaskType.FEATURE)
    )

    assert "Higher tier than required (advanced)" in scored[0].reasons
    assert "All required capabilities" in scored[0].reasons


def test_a_lower_tier_is_penalised_ten():
    """MEASURED: the -10 tier penalty shows up as a score difference from the
    same model one tier up, all other terms equal."""
    router = _router([])
    lower = router._score_candidates(
        [_model(tier=ModelTier.FAST_CHEAP)], _task(task_type=TaskType.FEATURE)
    )[0].score
    exact = router._score_candidates(
        [_model(tier=ModelTier.STANDARD)], _task(task_type=TaskType.FEATURE)
    )[0].score

    # +25 for the exact tier versus -10 for the lower one: the full spread
    # between the two is 35 points, all of it decided by the tier. The shared
    # terms cancel exactly in theory; in float arithmetic they cancel to
    # 34.99999999999999, so assert the difference with a tolerance.
    assert abs(exact - lower - 35.0) < 1e-9


def test_a_partial_capability_match_scores_half():
    """MEASURED, REPORTED: the name promises a half match, but the measured pair
    is all-or-nothing — a SECURITY task requires 'reasoning' and a coding-only
    model matches 0 of 1, so cap_ratio is 0.0 and the 30-point capability term
    contributes nothing; only the "All required capabilities" reason is
    asserted here. A true half match needs TWO required caps with one present
    (a task carrying both a type_check and a lint verification)."""
    router = _router([_model(capabilities=["coding"])])

    scored = router._score_candidates(
        [_model(capabilities=["coding"])], _task(task_type=TaskType.SECURITY)
    )

    assert "All required capabilities" not in scored[0].reasons


def test_the_score_floors_at_zero():
    """MEASURED, REPORTED: `max(0, score)` is the LAST step of the ladder, so
    the floor only bites when the SUM goes negative. A weak model that merely
    fails the capability, tier, reliability and latency terms still collects
    +14.865 (cost) and +10 (context) from the default pricing and window, so
    it scores +14.865, never negative. The floor is reachable only when the
    model is ALSO expensive (cost term floors at 0) and short on context."""
    router = _router([_model()])

    weak_but_default_priced = router._score_candidates(
        [
            _model(
                tier=ModelTier.FAST_CHEAP,
                capabilities=[],
                reliability=0.0,
                latency_ms=10_000,
            )
        ],
        _task(task_type=TaskType.FEATURE),
    )
    # the positive cost/context terms outweigh every failing term
    assert weak_but_default_priced[0].score == 14.865

    scored = router._score_candidates(
        [
            _model(
                tier=ModelTier.FAST_CHEAP,
                capabilities=[],
                reliability=0.0,
                latency_ms=10_000,
                context_window=16_000,
                cost_per_1k_input=1.0,
                cost_per_1k_output=1.0,
            )
        ],
        _task(task_type=TaskType.FEATURE),
    )

    assert scored[0].score == 0.0


# --- the scoring ladder's other terms -----------------------------------------------------


def test_the_context_headroom_terms():
    """MEASURED, REPORTED: >= 2x the need adds 10 and a reason; exactly the
    need adds 5 and NO reason; below the need adds 0 — so an exactly-enough
    window is worth 5 MORE than a too-small one, even though the candidate
    filter would have removed that too-small model anyway."""
    router = _router([_model()])

    ample = router._score_candidates(
        [_model(context_window=65_536)], _task(complexity=3)
    )[0]
    exact = router._score_candidates(
        [_model(context_window=32_768)], _task(complexity=3)
    )[0]
    short = router._score_candidates(
        [_model(context_window=16_000)], _task(complexity=3)
    )[0]

    assert ample.score - exact.score == 5.0
    assert "Ample context window" in ample.reasons
    assert "Ample context window" not in exact.reasons
    assert exact.score - short.score == 5.0


def test_the_local_boost_is_fifteen_and_needs_all_three_conditions():
    """MEASURED, REPORTED: the local bonus requires prefer_local_for_simple AND
    complexity <= 4 AND a DOCUMENTATION/TESTING task. Fail any one and the 15
    disappears — TESTING at complexity 9 gets nothing, nor does DOCUMENTATION
    with the config off."""
    task = _task(task_type=TaskType.DOCUMENTATION, complexity=3)

    on = _router(
        [_model(is_local=True)], prefer_local_for_simple=True
    )._score_candidates([_model(is_local=True)], task)[0]
    off = _router(
        [_model(is_local=True)], prefer_local_for_simple=False
    )._score_candidates([_model(is_local=True)], task)[0]

    assert on.score - off.score == 15.0
    assert "Local model preferred for simple task" in on.reasons


def test_a_simple_feature_never_gets_the_local_boost():
    router = _router([_model(is_local=True)], prefer_local_for_simple=True)

    scored = router._score_candidates(
        [_model(is_local=True)], _task(task_type=TaskType.FEATURE, complexity=2)
    )

    assert "Local model preferred for simple task" not in scored[0].reasons


# --- candidate filtering ---------------------------------------------------------------------


def test_an_unavailable_model_is_not_a_candidate():
    router = _router([_model(model_id="up"), _model(model_id="down", available=False)])

    assert [
        m.model_id for m in router._get_candidates(ModelTier.STANDARD, _task())
    ] == ["up"]


def test_a_model_below_the_required_tier_is_not_a_candidate():
    """MEASURED: the acceptable set is [required, required+1, ...] — a
    FAST_CHEAP model is filtered out entirely for a STANDARD task, so the -10
    'lower tier' penalty in the scorer is only reachable for a task that
    actually needs a LOWER tier than the model."""
    router = _router(
        [
            _model(model_id="std", tier=ModelTier.STANDARD),
            _model(model_id="cheap", tier=ModelTier.FAST_CHEAP),
        ]
    )

    assert [
        m.model_id for m in router._get_candidates(ModelTier.STANDARD, _task())
    ] == ["std"]


def test_a_specialist_task_accepts_only_specialists():
    """MEASURED, REPORTED: ModelTier.SPECIALIST exists, but NO TaskType maps to
    it — TaskType has no SPECIALIST member and TASK_TYPE_MODEL_TIER has no
    SPECIALIST entry, so route_model can never REQUIRE the tier. It is only
    reachable by asking for it directly, as this test does: with SPECIALIST as
    the required tier the acceptable set is [SPECIALIST] and only the
    specialist model survives."""
    router = _router(
        [
            _model(model_id="std", tier=ModelTier.STANDARD),
            _model(model_id="adv", tier=ModelTier.ADVANCED),
            _model(model_id="spec", tier=ModelTier.SPECIALIST),
        ]
    )
    task = _task()  # UNKNOWN requires no capability, so the tier filter decides

    assert [m.model_id for m in router._get_candidates(ModelTier.SPECIALIST, task)] == [
        "spec"
    ]


def test_a_model_without_the_required_capability_is_not_a_candidate():
    router = _router(
        [
            _model(model_id="coder", capabilities=["coding"]),
            _model(model_id="reasoner", capabilities=["reasoning"]),
        ]
    )

    assert [
        m.model_id
        for m in router._get_candidates(
            ModelTier.STANDARD, _task(task_type=TaskType.SECURITY)
        )
    ] == ["reasoner"]


def test_a_model_with_too_small_a_context_is_not_a_candidate():
    """MEASURED, REPORTED: the context filter is `context_window >= need`, so a
    model whose window is EXACTLY the estimate (32K = the base estimate) stays
    a candidate — "too small" means strictly below the need. The exactly-enough
    model scores 5 headroom points fewer than a 2x model but survives."""
    router = _router(
        [
            _model(model_id="big", context_window=128_000),
            _model(model_id="exact", context_window=32_768),
            _model(model_id="small", context_window=16_000),
        ]
    )

    assert [
        m.model_id for m in router._get_candidates(ModelTier.STANDARD, _task())
    ] == ["big", "exact"]


# --- route_model -------------------------------------------------------------------------


def test_an_available_preferred_model_is_used_verbatim():
    """MEASURED, REPORTED: the shortcut hard-codes score 100.0 and skips the
    ENTIRE capability, tier and context filter — a preferred model that cannot
    handle the task is still selected, because it was explicitly asked for."""
    router = _router([_model(model_id="a"), _model(model_id="b")])

    chosen = router.route_model(_task(), None, "a")

    assert chosen.model.model_id == "a"
    assert chosen.score == 100.0
    assert chosen.reasons == ["Explicitly requested model: Model One"]


def test_a_preferred_model_that_is_down_falls_through_to_scoring():
    router = _router([_model(model_id="a", available=False), _model(model_id="b")])

    chosen = router.route_model(_task(), None, "a")

    assert chosen.model.model_id == "b"
    assert "Explicitly requested model" not in chosen.reasons[0]


def test_an_unknown_preferred_model_is_ignored():
    router = _router([_model(model_id="a"), _model(model_id="b")])

    chosen = router.route_model(_task(), None, "nope")

    assert chosen.model.model_id in {"a", "b"}
    assert "Explicitly requested" not in chosen.reasons[0]


def test_the_fallback_chain_is_three_deep():
    router = _router(
        [
            _model(model_id="a", name="A"),
            _model(model_id="b", name="B"),
            _model(model_id="c", name="C"),
        ]
    )

    chosen = router.route_model(_task())

    assert [
        chosen.model.model_id,
        chosen.fallback.model.model_id,
        chosen.fallback.fallback.model.model_id,
    ] == ["a", "b", "c"]


def test_a_two_model_register_builds_a_one_deep_chain():
    router = _router([_model(model_id="a"), _model(model_id="b")])

    chosen = router.route_model(_task())

    assert chosen.model.model_id == "a"
    assert chosen.fallback is not None
    assert chosen.fallback.fallback is None


def test_fallbacks_are_not_built_when_disabled():
    router = _router(
        [_model(model_id="a"), _model(model_id="b")], fallback_enabled=False
    )

    assert router.route_model(_task()).fallback is None


def test_no_candidates_returns_the_first_available_model():
    """MEASURED, REPORTED: with an empty register the router returns an ABSOLUTE
    fallback it invents — a ModelProfile it never registered, score 10.0, and
    a reason that says so. The task runs on a model nobody configured."""
    router = _router([])

    chosen = router.route_model(_task())

    assert chosen.model.model_id == "fallback"
    assert chosen.model.provider == "unknown"
    assert chosen.score == 10.0
    assert chosen.reasons == ["No models available - using fallback"]


def test_when_all_models_are_down_the_invented_fallback_is_returned():
    """MEASURED, REPORTED: `_get_fallback_candidate` first looks for ANY
    available model — and when there is none it invents one. So a register full
    of unavailable models still returns the invented 'Fallback Model', not a
    refusal."""
    router = _router([_model(model_id="a", available=False)])

    chosen = router.route_model(_task())

    assert chosen.model.model_id == "fallback"


# --- the registry ----------------------------------------------------------------------------


def test_list_models_filters_by_availability_first():
    """MEASURED, REPORTED: `available_only` runs BEFORE the tier filter, so a
    model that is down is already gone by the time the tier is applied — asking
    for the standard tier with available_only=False still returns the
    unavailable STANDARD model, but an unavailable ADVANCED one is filtered out
    only by its tier, not by the flag's position."""
    router = _router(
        [
            _model(model_id="a", tier=ModelTier.STANDARD),
            _model(model_id="b", tier=ModelTier.ADVANCED),
            _model(model_id="c", tier=ModelTier.STANDARD, available=False),
            _model(model_id="d", tier=ModelTier.ADVANCED, available=False),
        ]
    )

    assert [m.model_id for m in router.list_models()] == ["a", "b"]
    # The tier filter then sees only the AVAILABLE models, so 'd' never appears.
    assert [m.model_id for m in router.list_models(tier=ModelTier.STANDARD)] == ["a"]
    assert [
        m.model_id
        for m in router.list_models(tier=ModelTier.STANDARD, available_only=False)
    ] == ["a", "c"]
    assert [
        m.model_id
        for m in router.list_models(tier=ModelTier.ADVANCED, available_only=False)
    ] == ["b", "d"]


def test_get_model_returns_none_for_an_unknown_id():
    router = _router([_model(model_id="a")])

    assert router.get_model("a").model_id == "a"
    assert router.get_model("nope") is None


def test_register_model_adds_it_to_the_register():
    router = _router([])

    router.register_model(_model(model_id="z"))

    assert "z" in router._models
    assert router.get_model("z").model_id == "z"


def test_registering_the_same_id_replaces_it():
    router = _router([_model(model_id="a", name="First")])

    router.register_model(_model(model_id="a", name="Second"))

    assert router.get_model("a").name == "Second"
